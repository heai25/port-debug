//! SM70+ (Volta/Turing/Ampere; the Switch 2 GPU is SM86) to Maxwell (SM5x) transcoder.
//!
//! Each SM70 instruction is rewritten as one or more Maxwell instruction words, and the result is
//! handed to the existing Maxwell translator (translate.rs), which already handles IO, textures,
//! constant buffers and control flow. Field positions come from Mesa NAK (MIT):
//! `sm70_encode.rs` for the source side and `sm50.rs` for the Maxwell side, cross-checked against
//! the bits translate.rs reads, and against Ocarina of Time's 1050 SM86 programs (encodings NAK
//! does not emit: FSEL, I2FP, ULDC.IDX, P2R/R2P, VOTEU, the scalar texture forms).
//!
//! Register plan: GPRs keep their numbers; uniform registers UR0..UR62 live in R176..R238 (URZ is
//! RZ); R239..R254 are per-instruction scratch. Uniform predicates take predicate registers the
//! program does not use. SM70's convergence barriers (BSSY/BSYNC/BREAK/WARPSYNC) never jump on
//! their own, every jump is an explicit BRA, so in the translator's one-invocation SPIR-V model
//! they are no-ops and are dropped.
//!
//! Not handled yet (the program is still produced, the instruction is reported in `unsupported`
//! and the translator drops the shader as it does for any unsupported instruction): CALL/RET/BRX,
//! 64-bit float, half-float (HADD2 & co.), atomics, surfaces, geometry/mesh IO (ISBERD/ISBEWR,
//! OUT), ISETP.EX, IMAD.HI.

use std::collections::{BTreeMap, BTreeSet};

use crate::sm70::Insn as S;

pub const RZ: u8 = 255;
const PT: u8 = 7;
pub const UR_BASE: u8 = 176;
const URZ: u8 = 63;
const SCRATCH: u8 = 239;
const SCRATCH_N: u8 = 16;
/// Uniform predicates that do not fit in free P registers live in R169..R175 (nonzero = true), the top of the GPR
/// range, used only when no field of any instruction of the program names a register that high (see spill_wrap).
const UPREG: u8 = 169;
const SPILL: u8 = 0x80;
/// Maxwell scheduling word: any value works for the translator, this is a common neutral one.
const SCHED: u64 = 0x001f_c400_fe20_07f0;

pub struct Output {
    /// The shader header as given (v3 or v4) followed by Maxwell code.
    pub code: Vec<u8>,
    pub unsupported: Vec<&'static str>,
    /// SM70 byte offset -> Maxwell byte offset of the first word emitted for it.
    pub map: BTreeMap<u32, u32>,
}

/// Transcode `code_with_header` (shader header of `header_size` bytes, then SM70 code).
/// `cbuf(slot, offset)` reads constant buffer words (BRX jump tables live in bank 1).
pub fn transcode(code_with_header: &[u8], header_size: usize, cbuf: &dyn Fn(u32, u32) -> Option<u32>) -> Output {
    let header = code_with_header.get(..header_size).unwrap_or(&[]).to_vec();
    let code = code_with_header.get(header_size..).unwrap_or(&[]);
    let mut x = X::new(code, cbuf);
    x.scan();
    x.plan_registers();
    let pcs: Vec<u32> = x.reachable.iter().copied().collect();
    for pc in pcs {
        x.first.insert(pc, x.out.len());
        x.tmp = 0;
        let i = x.insn(pc);
        let start = x.out.len();
        let uses = X::pred_uses(&i);
        let mut spilled: Vec<u8> = uses.iter().filter(|&&(v, u)| u && v != PT && x.upred[v as usize] & SPILL != 0).map(|&(v, _)| v).collect();
        spilled.sort_unstable();
        spilled.dedup();
        if spilled.is_empty() {
            x.one(pc, &i);
        } else {
            x.spill_wrap(pc, &i, &uses, &spilled);
        }
        let (g, gn) = i.guard();
        if g != PT || gn {
            let g = x.pred(g, false);
            let keep = std::mem::take(&mut x.self_guarded);
            for (k, w) in x.out[start..].iter_mut().enumerate() {
                if keep.contains(&(start + k)) {
                    continue;
                }
                // keep an existing guard (a BRA whose own condition became its guard)
                if (w.0 >> 16) & 7 == PT as u64 && (w.0 >> 19) & 1 == 0 {
                    w.0 = w.0 & !(0xf << 16) | (g as u64) << 16 | (gn as u64) << 19;
                }
            }
        }
    }
    x.finish(header)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Src {
    Reg(u8),
    Imm(u32),
    Cbuf(u32, u32),
    Bad,
}

#[derive(Clone, Copy, Debug)]
struct Opd {
    src: Src,
    neg: bool,
    abs: bool,
}

impl Opd {
    fn reg(r: u8) -> Opd {
        Opd { src: Src::Reg(r), neg: false, abs: false }
    }
    fn plain(self) -> bool {
        !self.neg && !self.abs
    }
}

/// A Maxwell instruction word under construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct M(u64);

fn m(top: u16) -> M {
    M((top as u64) << 48 | (PT as u64) << 16)
}

impl M {
    fn f(self, lo: u32, n: u32, v: u64) -> M {
        let mask = if n >= 64 { !0 } else { (1u64 << n) - 1 };
        M(self.0 & !(mask << lo) | (v & mask) << lo)
    }
    fn b(self, bit: u32, on: bool) -> M {
        self.f(bit, 1, on as u64)
    }
    fn rd(self, r: u8) -> M {
        self.f(0, 8, r as u64)
    }
    fn ra(self, r: u8) -> M {
        self.f(8, 8, r as u64)
    }
    fn rb(self, r: u8) -> M {
        self.f(20, 8, r as u64)
    }
    fn rc(self, r: u8) -> M {
        self.f(39, 8, r as u64)
    }
    fn cbuf(self, slot: u32, off: u32) -> M {
        self.f(20, 14, (off >> 2) as u64).f(34, 5, slot as u64)
    }
    fn i20(self, v: u32) -> M {
        self.f(20, 19, (v & 0x7ffff) as u64).f(56, 1, (v >> 19 & 1) as u64)
    }
    fn f20(self, v: u32) -> M {
        self.f(20, 19, ((v >> 12) & 0x7ffff) as u64).f(56, 1, (v >> 31) as u64)
    }
}

/// The instruction is the imm20 form `top` (bit 56, the immediate's sign, sits in the top 16 bits).
fn is_imm(w: M, top: u16) -> bool {
    ((w.0 >> 48) as u16 & !0x0100) == top
}

fn fits_i20(v: u32) -> bool {
    let s = v as i32;
    (-(1 << 19)..(1 << 19)).contains(&s)
}

fn fits_f20(v: u32) -> bool {
    v & 0xfff == 0
}

/// Operand B of a Maxwell ALU instruction: register, constant buffer or immediate.
enum B {
    R(u8),
    C(u32, u32),
    I(u32),
}

struct X<'a> {
    code: &'a [u8],
    cbuf: &'a dyn Fn(u32, u32) -> Option<u32>,
    /// indirect jumps: SM70 offset of the BRX/RET -> possible targets
    indirect: BTreeMap<u32, Vec<u32>>,
    /// a predicate the program does not use, for indirect-jump compares
    ptmp: Option<u8>,
    /// words that already carry the instruction's guard (indirect-jump compares)
    self_guarded: BTreeSet<usize>,
    reachable: BTreeSet<u32>,
    out: Vec<M>,
    first: BTreeMap<u32, usize>,
    fix: Vec<(usize, u32)>,
    /// branches to another emitted word (index into out), inside one instruction's expansion
    fix_local: Vec<(usize, usize)>,
    bad: Vec<&'static str>,
    tmp: u8,
    upred: [u8; 8],
    /// a BRA has both a guard and its own condition
    needs_ptmp: bool,
}

impl<'a> X<'a> {
    fn new(code: &'a [u8], cbuf: &'a dyn Fn(u32, u32) -> Option<u32>) -> X<'a> {
        X { code, cbuf, indirect: BTreeMap::new(), ptmp: None, self_guarded: BTreeSet::new(), reachable: BTreeSet::new(), out: Vec::new(), first: BTreeMap::new(), fix: Vec::new(), fix_local: Vec::new(), bad: Vec::new(), tmp: 0, upred: [PT; 8], needs_ptmp: false }
    }

    fn insn(&self, pc: u32) -> S {
        S::from_bytes(&self.code[pc as usize..pc as usize + 16])
    }

    fn word_at(&self, pc: u32) -> Option<S> {
        self.code.get(pc as usize..pc as usize + 16).map(S::from_bytes)
    }

    fn op(i: &S) -> (u16, Option<u16>) {
        let op12 = i.opcode();
        let form = i.form();
        let alu = (1..=7).contains(&form).then(|| i.bits(0, 9) as u16);
        (op12, alu)
    }

    /// Reachable instructions from offset 0, following branches. CALL.REL.NOINC jumps (the
    /// return goes through a register, the caller's R83, not a stack) and the instruction after it
    /// is a return point; RET.REL Rn jumps to one of the return points; BRX to its table entries.
    fn scan(&mut self) {
        // return points: the instruction after every CALL in the code
        let calls: Vec<u32> = (0..self.code.len() as u32 / 16).map(|k| k * 16).filter(|&pc| self.insn(pc).opcode() == 0x944).collect();
        let returns: Vec<u32> = calls.iter().map(|pc| pc + 16).collect();
        let mut work = vec![0u32];
        while let Some(start) = work.pop() {
            let mut pc = start;
            loop {
                if self.reachable.contains(&pc) {
                    break;
                }
                let Some(i) = self.word_at(pc) else { break };
                self.reachable.insert(pc);
                let (op12, _) = Self::op(&i);
                let (g, gn) = i.guard();
                let always = g == PT && !gn && (i.bits(87, 3) as u8 == PT && !i.bit(90));
                if op12 == 0x947 && (g != PT || gn) && (i.bits(87, 3) as u8 != PT || i.bit(90)) {
                    self.needs_ptmp = true;
                }
                match op12 {
                    0x947 | 0x547 => {
                        work.push(i.branch_target(pc as u64) as u32);
                        if always {
                            break;
                        }
                    }
                    0x94d if always => break, // EXIT
                    0x944 => work.push(i.branch_target(pc as u64) as u32),
                    0x950 => {
                        let base = i.branch_target(pc as u64) as u32;
                        let targets: Vec<u32> = returns.iter().map(|&t| t.wrapping_sub(base)).collect();
                        work.extend(&returns);
                        self.indirect.insert(pc, targets);
                        if g == PT && !gn {
                            break;
                        }
                    }
                    0x949 => {
                        let base = i.branch_target(pc as u64) as u32;
                        let values = self.jump_table(pc, i.ra());
                        for &v in &values {
                            work.push(base.wrapping_add(v));
                        }
                        self.indirect.insert(pc, values);
                        if g == PT && !gn {
                            break;
                        }
                    }
                    _ => {}
                }
                pc += 16;
            }
        }
    }

    /// Entries of the jump table a BRX at `pc` reads its target from: the register comes from
    /// LDC Rt, c[slot][Ri + off] a few instructions earlier, and Ri from an index clamped by IMNMX.
    fn jump_table(&mut self, pc: u32, reg: u8) -> Vec<u32> {
        let back = |me: &Self, from: u32, r: u8| -> Option<(u32, S)> {
            (1..=48u32).filter_map(|k| from.checked_sub(16 * k)).map(|p| (p, me.insn(p))).find(|(_, i)| i.rd() == r && !matches!(i.opcode(), 0x947 | 0x94d | 0x941 | 0x945 | 0x918 | 0x91a))
        };
        let debug = std::env::var("SM70_DEBUG").is_ok();
        let Some((lpc, ldc)) = back(self, pc, reg) else {
            if debug {
                eprintln!("sm70x: brx at {pc:#x}: no definition of R{reg}");
            }
            return Vec::new();
        };
        if debug {
            eprintln!("sm70x: brx at {pc:#x}: R{reg} from {:#x} op {:#x}", lpc, ldc.opcode());
        }
        if ldc.opcode() != 0xb82 || ldc.bit(91) {
            self.bad.push("brx (table not found)");
            return Vec::new();
        }
        let (slot, off) = (ldc.bits(54, 5) as u32, ldc.bits(38, 16) as u32);
        // index bound: Ri = SHF/IMAD(idx << 2) with idx = IMNMX(.., n)
        let mut count = 64;
        if let Some((spc, sh)) = back(self, lpc, ldc.ra())
            && let Some((_, mn)) = back(self, spc, sh.ra())
            && mn.bits(0, 9) == 0x017
            && mn.form() == 4
        {
            count = mn.imm32().min(63) + 1;
        }
        let mut out = Vec::new();
        for k in 0..count {
            match (self.cbuf)(slot, off + 4 * k) {
                Some(v) if v % 16 == 0 && (v as usize) < self.code.len() => out.push(v),
                Some(_) if count == 64 => break,
                Some(_) => {}
                None if count == 64 || !out.is_empty() => break, // past the end of the bank
                None => {
                    self.bad.push("brx (jump table not readable)");
                    break;
                }
            }
        }
        if debug && out.is_empty() {
            eprintln!("sm70x: brx at {pc:#x}: table c[{slot}][{off:#x}] x{count} gave no targets");
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Give each uniform predicate a predicate register the program does not use.
    fn plan_registers(&mut self) {
        let mut used = [false; 8];
        let mut uused = [false; 8];
        let pcs: Vec<u32> = self.reachable.iter().copied().collect();
        for pc in pcs {
            let i = self.insn(pc);
            for (v, u) in Self::pred_uses(&i) {
                if u { uused[v as usize] = true } else { used[v as usize] = true }
            }
        }
        let mut free = (0..7u8).filter(|&p| !used[p as usize]);
        for u in 0..7 {
            if uused[u] {
                match free.next() {
                    Some(p) => self.upred[u] = p,
                    // no free P register: kept in a GPR, loaded into a borrowed P around each use (spill_wrap)
                    None if self.top_register() < UPREG => self.upred[u] = SPILL | u as u8,
                    None => self.bad.push("too many predicates (uniform predicates)"),
                }
            }
        }
        if !self.indirect.is_empty() || self.needs_ptmp {
            // none free: indirect jumps save and restore P6 around their compares (indirect_jump)
            self.ptmp = free.next();
        }
    }

    /// The highest register the program names, from the register fields of every reachable instruction.
    fn top_register(&self) -> u8 {
        let pcs: Vec<u32> = self.reachable.iter().copied().collect();
        let mut top = 0;
        for pc in pcs {
            let i = self.insn(pc);
            // 32 is a register only in the register form (1); 64 only in forms 1-5 (forms 2/4 put an immediate and
            // 3/5 a constant at 32..64)
            let form = i.form();
            for lo in [16, 24, 32, 64] {
                if (lo == 32 && form != 1) || (lo == 64 && !(1..=5).contains(&form)) {
                    continue;
                }
                let r = i.bits(lo, 8) as u8;
                if r != RZ {
                    top = top.max(r);
                }
            }
        }
        top
    }

    /// Every predicate an instruction names: (index, uniform predicate?), the guard included (Mesa
    /// sm70_encode.rs field positions). P2R/R2P name the P registers of their mask.
    fn pred_uses(i: &S) -> Vec<(u8, bool)> {
        let mut out = vec![(i.guard().0, false)];
        let (op12, alu) = Self::op(i);
        let uniform_alu = alu.is_some_and(|a| matches!(a, 0x085 | 0x087 | 0x08c | 0x090 | 0x091 | 0x092 | 0x096 | 0x099 | 0x09a | 0x0a4 | 0x0a5 | 0x0bd | 0x0be | 0x0bf));
        let base = alu.map(|a| a & 0x7f);
        let fields: &[u32] = match (op12, base) {
            (0x947 | 0x94d | 0x95b | 0x945 | 0x941 | 0x942, _) => &[87],
            (0x81c | 0x89c, _) => &[68, 77, 81, 84, 87],
            (0x806, _) | (0x886, _) => &[81, 87],
            (0x389 | 0x589 | 0x989 | 0xf89, _) => &[81],
            (0x547, _) => {
                out.push((i.bits(24, 3) as u8, true));
                &[]
            }
            (0x803 | 0x804, _) => {
                let mask = i.imm32() & 0x7f;
                out.extend((0..7u8).filter(|k| mask >> k & 1 == 1).map(|k| (k, false)));
                &[]
            }
            (_, Some(0x07 | 0x08 | 0x09 | 0x0a | 0x17)) => &[87],
            (_, Some(0x0b)) => &[81, 84, 87],
            (_, Some(0x0c)) => &[68, 81, 84, 87],
            (_, Some(0x10)) => &[77, 81, 84, 87],
            (_, Some(0x12)) => &[81, 87],
            (_, Some(0x11)) => &[81],
            _ => &[],
        };
        for &f in fields {
            let up = uniform_alu || matches!(op12, 0x89c) || (op12 == 0x886 && f == 81) || (op12 == 0x81c && f == 68 && i.bit(67));
            out.push((i.bits(f, 3) as u8, up));
        }
        out
    }

    /// An instruction naming uniform predicates that live in GPRs (UPREG + n): save the P registers it does not
    /// use, load each such predicate into one of them (ISETP.NE), translate the instruction with that mapping, store
    /// the predicates back (P2R, so an unwritten one keeps its value) and restore the borrowed P registers (R2P).
    /// A uniform BRA restores before jumping: @!Pb BRA next; R2P; BRA target; next: R2P.
    fn spill_wrap(&mut self, pc: u32, i: &S, uses: &[(u8, bool)], spilled: &[u8]) {
        let busy: u8 = uses.iter().filter(|&&(v, u)| !u && v != PT).fold(0, |m, &(v, _)| m | 1 << v);
        let free: Vec<u8> = (0..7u8).filter(|p| busy >> p & 1 == 0).collect();
        if free.len() < spilled.len() {
            return self.unsupported("too many predicates (uniform predicates)");
        }
        let borrowed: u32 = spilled.iter().zip(&free).fold(0, |m, (_, &b)| m | 1 << b);
        let save = self.scratch(1);
        let guarded = |me: &mut Self, w: M| {
            me.self_guarded.insert(me.out.len());
            me.emit(w);
        };
        guarded(self, m(0x38e8).rd(save).ra(RZ).i20(borrowed));
        for (&u, &b) in spilled.iter().zip(&free) {
            // ISETP.NE.AND Pb, PT, R(UPREG+u), RZ, PT
            guarded(self, m(0x5b60).ra(UPREG + u).rb(RZ).f(3, 3, b as u64).f(0, 3, PT as u64).f(39, 3, PT as u64).f(45, 2, 0).f(49, 3, 5));
            self.upred[u as usize] = b;
        }
        let restore = m(0x38f0).ra(save).i20(borrowed);
        let (op12, _) = Self::op(i);
        if op12 == 0x547 {
            let (g, gn) = i.guard();
            let (c, cn) = (self.pred(i.bits(24, 3) as u8, true), i.bit(27));
            if g != PT || gn {
                self.unsupported("bra.u (guard and spilled uniform predicate)");
            }
            let skip = self.out.len();
            guarded(self, m(0xe240).f(0, 5, 0xf).f(16, 3, c as u64).b(19, !cn));
            guarded(self, restore);
            self.fix.push((self.out.len(), i.branch_target(pc as u64) as u32));
            guarded(self, m(0xe240).f(0, 5, 0xf));
            self.fix_local.push((skip, self.out.len()));
            guarded(self, restore);
        } else {
            self.one(pc, i);
            for (&u, &b) in spilled.iter().zip(&free) {
                guarded(self, m(0x38e8).rd(UPREG + u).ra(RZ).i20(1 << b));
            }
            guarded(self, restore);
        }
        for &u in spilled {
            self.upred[u as usize] = SPILL | u;
        }
    }

    fn pred(&self, p: u8, uniform: bool) -> u8 {
        if p == PT {
            PT
        } else if uniform {
            self.upred[p as usize]
        } else {
            p
        }
    }

    fn ur(u: u8) -> u8 {
        if u == URZ { RZ } else { UR_BASE + u }
    }

    fn scratch(&mut self, n: u8) -> u8 {
        let r = SCRATCH + self.tmp;
        if self.tmp + n > SCRATCH_N {
            self.bad.push("out of scratch registers");
            return SCRATCH;
        }
        self.tmp += n;
        r
    }

    fn emit(&mut self, w: M) {
        self.out.push(w);
    }

    fn mov(&mut self, rd: u8, rs: u8) {
        if rd != rs && rd != RZ {
            self.emit(m(0x5c98).rd(rd).rb(rs).f(39, 4, 0xf));
        }
    }

    fn mov32(&mut self, rd: u8, v: u32) {
        self.emit(m(0x0100).rd(rd).f(20, 32, v as u64).f(12, 4, 0xf));
    }

    /// ALU operands. `uniform`: registers are uniform registers.
    fn alu(&mut self, i: &S, uniform: bool) -> (Opd, Opd, Opd) {
        let reg24 = if uniform { Self::ur(i.bits(24, 6) as u8) } else { i.ra() };
        let reg64 = if uniform { Self::ur(i.bits(64, 6) as u8) } else { i.rc() };
        let reg32 = if uniform { Self::ur(i.bits(32, 6) as u8) } else { i.rb() };
        let s0 = Opd { src: Src::Reg(reg24), neg: i.bit(72), abs: i.bit(73) };
        let slot32_mods = (i.bit(63), i.bit(62));
        let slot64 = Opd { src: Src::Reg(reg64), neg: i.bit(75), abs: i.bit(74) };
        let cbuf = |i: &S| -> Src {
            if !uniform && i.bit(91) {
                Src::Bad
            } else {
                Src::Cbuf(i.bits(54, 5) as u32, i.bits(38, 16) as u32)
            }
        };
        // bits 62/63 are the slot-32 modifiers only for register and constant operands: in the immediate forms
        // (2, 4) they are bits 30/31 of the 32-bit immediate, whose sign is already in the value
        let at32 = |src: Src| match src {
            Src::Imm(_) => Opd { src, neg: false, abs: false },
            _ => Opd { src, neg: slot32_mods.0, abs: slot32_mods.1 },
        };
        let (s1, s2) = match i.form() {
            1 => (at32(Src::Reg(reg32)), slot64),
            2 => (slot64, at32(Src::Imm(i.imm32()))),
            3 => (slot64, at32(cbuf(i))),
            4 => (at32(Src::Imm(i.imm32())), slot64),
            5 => (at32(cbuf(i)), slot64),
            6 => (at32(Src::Reg(Self::ur(i.bits(32, 6) as u8))), slot64),
            7 => (slot64, at32(Src::Reg(Self::ur(i.bits(32, 6) as u8)))),
            _ => (Opd { src: Src::Bad, neg: false, abs: false }, slot64),
        };
        if matches!(s1.src, Src::Bad) || matches!(s2.src, Src::Bad) {
            self.bad.push("bindless constant buffer operand");
        }
        (s0, s1, s2)
    }

    /// The value of `o` (with its modifiers) in a register.
    fn reg_of(&mut self, o: Opd, float: bool) -> u8 {
        let base = match o.src {
            Src::Reg(r) if o.plain() => return r,
            Src::Imm(v) => {
                let v = if float {
                    let v = if o.abs { v & 0x7fff_ffff } else { v };
                    if o.neg { v ^ 0x8000_0000 } else { v }
                } else {
                    let v = if o.abs { (v as i32).unsigned_abs() } else { v };
                    if o.neg { v.wrapping_neg() } else { v }
                };
                if v == 0 {
                    return RZ;
                }
                let s = self.scratch(1);
                self.mov32(s, v);
                return s;
            }
            Src::Reg(r) => r,
            Src::Cbuf(slot, off) => {
                let s = self.scratch(1);
                self.emit(m(0x4c98).rd(s).cbuf(slot, off).f(39, 4, 0xf));
                if o.plain() {
                    return s;
                }
                s
            }
            Src::Bad => return RZ,
        };
        let s = self.scratch(1);
        if float {
            // x + (-0.0) keeps every value, signed zeros included
            self.emit(m(0x3858).rd(s).ra(base).f20(0x8000_0000).b(48, o.neg).b(46, o.abs));
        } else if o.abs {
            self.emit(m(0x5ce0).rd(s).rb(base).f(8, 2, 2).f(10, 2, 2).b(12, true).b(13, true).b(49, true).b(45, o.neg));
        } else {
            self.emit(m(0x5cc0).rd(s).ra(base).rb(RZ).rc(RZ).b(51, true));
        }
        s
    }

    /// Operand B with modifiers already applied, or the modifiers left for the caller (`keep_mods`).
    fn b_of(&mut self, o: Opd, float: bool, keep_mods: bool) -> B {
        if !keep_mods && !o.plain() {
            return B::R(self.reg_of(o, float));
        }
        match o.src {
            Src::Reg(r) => B::R(r),
            Src::Cbuf(s, off) => B::C(s, off),
            Src::Imm(v) if keep_mods => B::I(v),
            Src::Imm(v) => B::I(v),
            Src::Bad => B::R(RZ),
        }
    }

    /// Fill in a Maxwell reg/cbuf/imm20 B operand; `ops` = (reg, cbuf, imm) opcodes.
    fn with_b(&mut self, ops: (u16, u16, u16), b: B, float: bool) -> M {
        match b {
            B::R(r) => m(ops.0).rb(r),
            B::C(s, o) => m(ops.1).cbuf(s, o),
            B::I(v) if (float && fits_f20(v)) || (!float && fits_i20(v)) => {
                let w = m(ops.2);
                if float { w.f20(v) } else { w.i20(v) }
            }
            B::I(v) => {
                let r = self.reg_of(Opd { src: Src::Imm(v), neg: false, abs: false }, float);
                m(ops.0).rb(r)
            }
        }
    }

    fn unsupported(&mut self, what: &'static str) {
        self.bad.push(what);
    }

    fn one(&mut self, pc: u32, i: &S) {
        let (op12, alu) = Self::op(i);
        match op12 {
            // ---- control flow
            0x947 | 0x547 => {
                let uniform = op12 == 0x547;
                let (c, cn) = if uniform { (i.bits(24, 3) as u8, i.bit(27)) } else { (i.bits(87, 3) as u8, i.bit(90)) };
                let c = self.pred(c, uniform);
                let (g, gn) = i.guard();
                let mut w = m(0xe240).f(0, 5, 0xf);
                if c != PT || cn {
                    if g != PT || gn {
                        // Ptmp = guard AND condition, then @Ptmp BRA
                        let Some(p) = self.ptmp else {
                            // no free predicate: @!guard BRA past this one, then BRA on the condition alone
                            self.self_guarded.insert(self.out.len());
                            self.fix.push((self.out.len(), pc + 16));
                            self.emit(m(0xe240).f(0, 5, 0xf).f(16, 3, g as u64).b(19, !gn));
                            self.self_guarded.insert(self.out.len());
                            self.fix.push((self.out.len(), i.branch_target(pc as u64) as u32));
                            self.emit(m(0xe240).f(0, 5, 0xf).f(16, 3, c as u64).b(19, cn));
                            return;
                        };
                        self.self_guarded.insert(self.out.len());
                        self.emit(m(0x5090).f(12, 3, g as u64).b(15, gn).f(29, 3, c as u64).b(32, cn).f(39, 3, PT as u64).f(24, 2, 0).f(45, 2, 0).f(3, 3, p as u64).f(0, 3, PT as u64));
                        self.self_guarded.insert(self.out.len());
                        w = w.f(16, 3, p as u64);
                    } else {
                        w = w.f(16, 3, c as u64).b(19, cn);
                    }
                }
                self.fix.push((self.out.len(), i.branch_target(pc as u64) as u32));
                self.emit(w);
            }
            0x94d => {
                let (c, cn) = (i.bits(87, 3) as u8, i.bit(90));
                let mut w = m(0xe300).f(0, 5, 0xf);
                if c != PT || cn {
                    w = w.f(16, 3, c as u64).b(19, cn);
                }
                self.emit(w);
            }
            0x95b => self.emit(m(0xe330).f(0, 5, 0xf)),
            0x945 | 0x941 | 0x942 | 0x918 | 0x91a | 0x992 | 0x355 | 0x356 | 0x98f | 0x9ab => {} // BSSY BSYNC BREAK NOP DEPBAR MEMBAR BCLEAR BMOV CCTL ERRBAR
            0xb1d | 0x31d => self.emit(m(0xf0a8).ra(RZ).f(39, 3, PT as u64)),
            0x944 => {
                // CALL.REL.NOINC: the return address is passed in a register, so this is a jump
                self.fix.push((self.out.len(), i.branch_target(pc as u64) as u32));
                self.emit(m(0xe240).f(0, 5, 0xf));
            }
            0x950 | 0x949 => self.indirect_jump(pc, i),
            0x958 => self.unsupported("brx (uniform)"),
            // ---- moves, system values, uniform datapath
            0x919 => self.emit(m(0xf0c8).rd(i.rd()).f(20, 8, i.bits(72, 8))),
            0x9c3 => self.emit(m(0xf0c8).rd(Self::ur(i.bits(16, 6) as u8)).f(20, 8, i.bits(72, 8))),
            0x805 => {
                let (rd, sr, wide) = (i.rd(), i.bits(72, 8), i.bit(80));
                for k in 0..1 + wide as u8 {
                    if rd == RZ {
                        break;
                    }
                    if sr == 0xff {
                        self.mov(rd + k, RZ);
                    } else {
                        self.emit(m(0xf0c8).rd(rd + k).f(20, 8, sr + k as u64));
                    }
                }
            }
            0x3c2 | 0x2ca => {
                let d = Self::ur(i.bits(16, 6) as u8);
                self.mov(d, i.ra());
            }
            0xab9 => {
                let d = Self::ur(i.bits(16, 6) as u8);
                let (slot, off) = (i.bits(54, 5) as u32, i.bits(38, 16) as u32);
                let words = match i.bits(73, 3) {
                    4 => 1,
                    5 => 2,
                    _ => {
                        self.unsupported("uldc (sub-word)");
                        1
                    }
                };
                for k in 0..words {
                    if d != RZ {
                        self.emit(m(0x4c98).rd(d + k as u8).cbuf(slot, off + 4 * k).f(39, 4, 0xf));
                    }
                }
            }
            0xabb => {
                let d = Self::ur(i.bits(16, 6) as u8);
                let idx = Self::ur(i.bits(24, 6) as u8);
                let (slot, off) = (i.bits(54, 5) as u32, i.bits(38, 16) as u32);
                self.emit(m(0xef90).rd(d).ra(idx).f(20, 16, off as u64).f(36, 5, slot as u64).f(48, 3, i.bits(73, 3)));
            }
            0xb82 => {
                if i.bit(91) {
                    return self.unsupported("ldc (bindless)");
                }
                let (slot, off) = (i.bits(54, 5) as u32, i.bits(38, 16) as u32);
                self.emit(m(0xef90).rd(i.rd()).ra(i.ra()).f(20, 16, off as u64).f(36, 5, slot as u64).f(44, 2, i.bits(78, 2)).f(48, 3, i.bits(73, 3)));
            }
            0x582 => self.unsupported("ldc (bindless)"),
            0x883 => self.unsupported("up2ur"),
            0x803 => {
                // P2R Rd, PR, Ra, mask
                let mask = i.imm32();
                self.emit(m(0x38e8).rd(i.rd()).ra(i.ra()).i20(mask & 0x7f));
            }
            0x804 => {
                let mask = i.imm32();
                self.emit(m(0x38f0).ra(i.ra()).i20(mask & 0x7f));
            }
            0x806 | 0x886 => {
                let uniform = op12 == 0x886;
                let rd = if uniform { Self::ur(i.bits(16, 6) as u8) } else { i.rd() };
                let vp = self.pred(i.bits(81, 3) as u8, uniform);
                let sp = i.bits(87, 3) as u8;
                self.emit(m(0x50d8).rd(rd).f(45, 3, vp as u64).f(39, 3, sp as u64).b(42, i.bit(90)).f(48, 2, i.bits(72, 2)));
            }
            0x81c | 0x89c => self.plop3(i, op12 == 0x89c),
            0x389 | 0x589 | 0x989 | 0xf89 => {
                let lane_imm = matches!(op12, 0x989 | 0xf89);
                let c_imm = matches!(op12, 0x589 | 0xf89);
                let mut w = m(0xef10).rd(i.rd()).ra(i.ra()).f(48, 3, i.bits(81, 3)).f(30, 2, i.bits(58, 2));
                w = if lane_imm { w.b(28, true).f(20, 5, i.bits(53, 5)) } else { w.rb(i.rb()) };
                w = if c_imm { w.b(29, true).f(34, 13, i.bits(40, 13)) } else { w.rc(i.rc()) };
                self.emit(w);
            }
            0x822 => {
                let ops = i.bits(32, 8);
                let mut packed = 0u64;
                for k in 0..4 {
                    packed |= ((ops >> ((3 - k) * 2)) & 3) << (k * 2);
                }
                self.emit(m(0x50f8).rd(i.rd()).ra(i.ra()).rb(i.rc()).f(28, 8, packed).f(39, 2, i.bits(78, 2)).b(38, i.bit(77)).b(44, i.bit(80)));
            }
            // ---- attributes, interpolation
            0x321 => {
                if i.bit(77) || i.ra() != RZ {
                    return self.unsupported("ald (indexed)");
                }
                self.emit(m(0xefd8).rd(i.rd()).ra(RZ).rc(i.rb()).f(20, 10, i.bits(40, 10)).b(31, i.bit(76)).b(32, i.bit(79)).f(47, 2, i.bits(74, 2)));
            }
            0x322 => {
                if i.bit(77) || i.ra() != RZ {
                    return self.unsupported("ast (indexed)");
                }
                self.emit(m(0xeff0).rd(i.rb()).ra(RZ).rc(i.rc()).f(20, 10, i.bits(40, 10)).b(31, i.bit(76)).b(32, true).f(47, 2, i.bits(74, 2)));
            }
            0x326 => {
                let freq = match i.bits(78, 2) {
                    1 => 2,
                    2 => 3,
                    // SM70 returns the perspective-correct value directly; mode 2 makes the
                    // translator use the interpolated input as is (no w multiply)
                    _ => 2,
                };
                self.emit(m(0xe000).rd(i.rd()).ra(RZ).rb(RZ).rc(i.rb()).f(28, 10, i.bits(64, 8) << 2).f(52, 2, i.bits(76, 2)).f(54, 2, freq).f(47, 3, PT as u64));
            }
            0x526 => self.unsupported("ipa (indexed)"),
            // ---- memory
            0x381 | 0x981 | 0x386 | 0x986 | 0x984 | 0x988 | 0x983 | 0x987 | 0x387 | 0x388 | 0x384 | 0x383 => self.memory(i, op12),
            0x9a8 | 0x3a8 | 0x98e => self.global_atomic(i, op12),
            0x3a9 | 0x9a3 | 0x9a6 | 0x38c | 0x98c | 0x38d | 0xf8c => self.unsupported("atomic"),
            0xb97 | 0xb9b => self.surface(i, op12 == 0xb97),
            0x998 | 0x99a | 0x99c | 0x99e | 0x394 | 0x396 | 0x3a0 | 0x593 | 0x59f => self.unsupported("surface"),
            // ---- textures
            0xb60 | 0x361 | 0xf60 | 0xd61 => self.texture(i, Tex::Sample),
            0xb66 | 0x367 | 0xf66 | 0xd67 => self.texture(i, Tex::Fetch),
            0xb63 | 0x364 | 0xf63 | 0xd64 => self.texture(i, Tex::Gather),
            0xb69 | 0x36a | 0xf69 => self.texture(i, Tex::Lod),
            0xb6f | 0x370 | 0xf6f => self.texture(i, Tex::Query),
            0xb6c | 0x36d | 0xd6d => self.txd(i),
            0x923 | 0x927 | 0x920 => self.unsupported("isberd/isbewr/al2p"),
            0x3c4 => {
                // REDUX: UR destination 16..22, source Ra 24..32, operation 78..81 (3 = SUM and 5 = MAX in the
                // corpus; the order AND OR XOR SUM MIN MAX is assumed), signed 73
                let d = Self::ur(i.bits(16, 6) as u8);
                self.emit(m(0xfa00).rd(d).ra(i.ra()).f(20, 3, i.bits(78, 3)).b(23, i.bit(73)));
            }
            0x3a1 => self.unsupported("match"),
            _ => match alu {
                Some(a) => self.alu_op(i, a),
                None => self.unsupported("(unknown sm70 opcode)"),
            },
        }
    }

    /// RET.REL Rn / BRX Rn: target = base + Rn, one of a known set. For each candidate value:
    /// ISETP.EQ Ptmp = (Rn == value) && guard, then @Ptmp BRA. Falls through when the guard is off.
    fn indirect_jump(&mut self, pc: u32, i: &S) {
        let Some(values) = self.indirect.get(&pc).cloned() else { return };
        let Some(p) = self.ptmp else { return self.indirect_jump_spill(pc, i, values) };
        if values.is_empty() {
            return self.unsupported(if i.opcode() == 0x950 { "ret (no return points)" } else { "brx (empty jump table)" });
        }
        let base = i.branch_target(pc as u64) as u32;
        let (g, gn) = i.guard();
        let reg = i.ra();
        for v in values {
            let (w, extra) = if fits_i20(v) {
                (m(0x3660).i20(v), None)
            } else {
                let s = self.scratch(1);
                (m(0x5b60).rb(s), Some(m(0x0100).rd(s).f(20, 32, v as u64).f(12, 4, 0xf)))
            };
            if let Some(mv) = extra {
                self.self_guarded.insert(self.out.len());
                self.emit(mv);
            }
            self.self_guarded.insert(self.out.len());
            // ISETP.EQ.U32.AND Ptmp, PT, Rn, value, guard
            self.emit(w.ra(reg).f(3, 3, p as u64).f(0, 3, PT as u64).f(39, 3, g as u64).b(42, gn).f(45, 2, 0).f(49, 3, 2));
            self.self_guarded.insert(self.out.len());
            self.fix.push((self.out.len(), base.wrapping_add(v)));
            self.emit(m(0xe240).f(0, 5, 0xf).f(16, 3, p as u64));
        }
        if g == PT && !gn {
            self.emit(m(0xe300).f(0, 5, 0xf));
        }
    }

    /// indirect_jump when every predicate is in use: P6 is saved to a register (P2R), used for the compares, and
    /// restored (R2P) on every way out, before the jump to a target and after the last compare.
    fn indirect_jump_spill(&mut self, pc: u32, i: &S, values: Vec<u32>) {
        if values.is_empty() {
            return self.unsupported(if i.opcode() == 0x950 { "ret (no return points)" } else { "brx (empty jump table)" });
        }
        const P: u8 = 6;
        let base = i.branch_target(pc as u64) as u32;
        let (g, gn) = i.guard();
        let reg = i.ra();
        let save = self.scratch(1);
        let value = self.scratch(1);
        let guarded = |me: &mut Self, w: M| {
            me.self_guarded.insert(me.out.len());
            me.emit(w);
        };
        // P2R save, PR, RZ, 1 << P
        guarded(self, m(0x38e8).rd(save).ra(RZ).i20(1 << P));
        let restore = m(0x38f0).ra(save).i20(1 << P);
        for v in values {
            let w = if fits_i20(v) {
                m(0x3660).i20(v)
            } else {
                guarded(self, m(0x0100).rd(value).f(20, 32, v as u64).f(12, 4, 0xf));
                m(0x5b60).rb(value)
            };
            // ISETP.EQ.U32.AND P6, PT, Rn, value, guard
            guarded(self, w.ra(reg).f(3, 3, P as u64).f(0, 3, PT as u64).f(39, 3, g as u64).b(42, gn).f(45, 2, 0).f(49, 3, 2));
            // @!P6 BRA next compare; R2P restore; BRA target
            let skip = self.out.len();
            guarded(self, m(0xe240).f(0, 5, 0xf).f(16, 3, P as u64).b(19, true));
            guarded(self, restore);
            self.fix.push((self.out.len(), base.wrapping_add(v)));
            guarded(self, m(0xe240).f(0, 5, 0xf));
            self.fix_local.push((skip, self.out.len()));
        }
        guarded(self, restore);
        if g == PT && !gn {
            guarded(self, m(0xe300).f(0, 5, 0xf));
        }
    }

    fn alu_op(&mut self, i: &S, a: u16) {
        let uniform = matches!(a, 0x082 | 0x085 | 0x087 | 0x08c | 0x090 | 0x091 | 0x092 | 0x096 | 0x099 | 0x09a | 0x0a4 | 0x0a5 | 0x0bd | 0x0be | 0x0bf);
        let base = match a {
            0x082 => 0x002,
            0x0a4 => 0x024,
            0x0a5 => 0x025,
            0x0bd => 0x100,
            0x0be => 0x101,
            0x0bf => 0x109,
            x if uniform => x & 0x7f,
            x => x,
        };
        let rd = if uniform { Self::ur(i.bits(16, 6) as u8) } else { i.rd() };
        let (s0, s1, s2) = self.alu(i, uniform);
        let pr = |me: &Self, f: u32| me.pred(i.bits(f, 3) as u8, uniform);
        match base {
            0x002 => {
                // MOV / UMOV: the source is src1
                let src = if uniform && i.form() == 6 { Opd::reg(Self::ur(i.bits(32, 6) as u8)) } else { s1 };
                match src.src {
                    Src::Reg(r) => self.mov(rd, r),
                    Src::Cbuf(s, o) => self.emit(m(0x4c98).rd(rd).cbuf(s, o).f(39, 4, 0xf)),
                    Src::Imm(v) => self.mov32(rd, v),
                    Src::Bad => {}
                }
            }
            0x007 | 0x008 => {
                let a = self.reg_of(s0, false);
                let b = self.b_of(s1, false, false);
                let w = self.with_b((0x5ca0, 0x4ca0, 0x38a0), b, false);
                let p = pr(self, 87);
                self.emit(w.rd(rd).ra(a).f(39, 3, p as u64).b(42, i.bit(90)));
            }
            0x009 => {
                let a = s0;
                let b = self.b_of(s1, true, true);
                let (bneg, babs) = (s1.neg, s1.abs);
                let w = self.with_b((0x5c60, 0x4c60, 0x3860), b, true);
                let (w, ra) = self.float_a(w, a, (48, 46));
                let w = if is_imm(w, 0x3860) { self.fold_imm_mods(w, bneg, babs) } else { w.b(45, bneg).b(49, babs) };
                self.emit(w.rd(rd).ra(ra).f(39, 3, pr(self, 87) as u64).b(42, i.bit(90)).b(44, i.bit(80)));
            }
            0x00a => {
                let b = self.b_of(s1, true, true);
                let w = self.with_b((0x5800, 0x4800, 0x3000), b, true);
                let (w, ra) = self.float_a(w, s0, (43, 54));
                let w = if is_imm(w, 0x3000) { self.fold_imm_mods(w, s1.neg, s1.abs) } else { w.b(53, s1.neg).b(44, s1.abs) };
                self.emit(w.rd(rd).ra(ra).f(39, 3, pr(self, 87) as u64).b(42, i.bit(90)).f(48, 4, i.bits(76, 4)).f(45, 2, i.bits(74, 2)).b(52, true).b(55, i.bit(80)));
            }
            0x00b => {
                let b = self.b_of(s1, true, true);
                let w = self.with_b((0x5bb0, 0x4bb0, 0x36b0), b, true);
                let (w, ra) = self.float_a(w, s0, (43, 7));
                let w = if is_imm(w, 0x36b0) { self.fold_imm_mods(w, s1.neg, s1.abs) } else { w.b(6, s1.neg).b(44, s1.abs) };
                let w = w.ra(ra).f(3, 3, pr(self, 81) as u64).f(0, 3, pr(self, 84) as u64).f(39, 3, pr(self, 87) as u64).b(42, i.bit(90));
                self.emit(w.f(45, 2, i.bits(74, 2)).b(47, i.bit(80)).f(48, 4, i.bits(76, 4)));
            }
            0x00c if i.bit(72) => self.isetp_ex(i, s0, s1, uniform),
            0x00c => {
                let a = self.reg_of(Opd { neg: false, abs: false, ..s0 }, false);
                let b = self.b_of(Opd { neg: false, abs: false, ..s1 }, false, false);
                let w = self.with_b((0x5b60, 0x4b60, 0x3660), b, false);
                let w = w.ra(a).f(3, 3, pr(self, 81) as u64).f(0, 3, pr(self, 84) as u64).f(39, 3, pr(self, 87) as u64).b(42, i.bit(90));
                self.emit(w.f(45, 2, i.bits(74, 2)).b(48, i.bit(73)).f(49, 3, i.bits(76, 3)));
            }
            0x010 => self.iadd3(i, rd, s0, s1, s2, uniform),
            0x011 => self.lea(i, rd, s0, s1, s2),
            0x012 => {
                let pdst = pr(self, 81);
                if pdst != PT && (i.bit(80) || pr(self, 87) != PT || !i.bit(90)) {
                    self.unsupported("lop3 (predicate output with .PAND or a predicate input)");
                }
                let mut lut = i.bits(72, 8) as u32;
                let (mut s1, mut s2) = (s1, s2);
                if !matches!(s2.src, Src::Reg(_)) && matches!(s1.src, Src::Reg(_)) {
                    std::mem::swap(&mut s1, &mut s2);
                    lut = swap_lut_bc(lut);
                }
                let a = self.reg_of(s0, false);
                let c = self.reg_of(s2, false);
                let b1 = if pdst != PT { B::R(self.reg_of(s1, false)) } else { self.b_of(s1, false, false) };
                let w = match b1 {
                    B::R(r) => m(0x5be0).rb(r).f(28, 8, lut as u64),
                    B::C(s, o) => m(0x0200).cbuf(s, o).f(48, 8, lut as u64),
                    B::I(v) if fits_i20(v) => m(0x3c00).i20(v).f(48, 8, lut as u64),
                    B::I(v) => {
                        let r = self.reg_of(Opd { src: Src::Imm(v), neg: false, abs: false }, false);
                        m(0x5be0).rb(r).f(28, 8, lut as u64)
                    }
                };
                let w = w.rd(rd).ra(a).rc(c);
                let w = if matches!(w.0 >> 48, 0x5be0) { w.f(48, 3, pdst as u64).f(36, 2, if pdst != PT { 3 } else { 0 }) } else { w };
                self.emit(w);
            }
            0x013 => {
                let b = self.reg_of(s1, false);
                self.emit(m(0x5ce0).rd(rd).rb(b).f(8, 2, 2).f(10, 2, 2).b(12, true).b(13, true).b(49, true));
            }
            0x016 => {
                if i.bits(72, 3) != 0 {
                    self.unsupported("prmt (mode)");
                }
                let a = self.reg_of(s0, false);
                let c = self.reg_of(s2, false);
                let b = match self.b_of(s1, false, false) {
                    B::I(v) => B::I(v & 0xffff),
                    other => other,
                };
                let w = self.with_b((0x5bc0, 0x4bc0, 0x36c0), b, false);
                self.emit(w.rd(rd).ra(a).rc(c));
            }
            0x017 => {
                let a = self.reg_of(s0, false);
                let b = self.b_of(s1, false, false);
                let w = self.with_b((0x5c20, 0x4c20, 0x3820), b, false);
                self.emit(w.rd(rd).ra(a).f(39, 3, pr(self, 87) as u64).b(42, i.bit(90)).b(48, i.bit(73)));
            }
            0x019 => self.shf(i, rd, s0, s1, s2),
            0x01a => match s1.src {
                Src::Imm(n) => {
                    let a = self.reg_of(s0, false);
                    self.emit(m(0x3800).rd(rd).ra(a).i20(n.min(32) << 8).b(48, i.bit(73)));
                }
                _ => self.unsupported("sgxt (register width)"),
            },
            0x020 => self.fmul(i, rd, s0, s1),
            0x021 => {
                let b = if matches!(i.form(), 2 | 3 | 7) { s2 } else { s1 };
                self.fadd(i, rd, s0, b);
            }
            0x023 => self.ffma(i, rd, s0, s1, s2),
            0x024 => self.imad(i, rd, s0, s1, s2),
            0x025 => self.imad_wide(i, rd, s0, s1, s2),
            0x104 | 0x107 => {
                // F2F / FRND (32-bit only)
                let src = self.b_of(s1, true, true);
                let w = self.with_b((0x5ca8, 0x4ca8, 0x38a8), src, true);
                let w = w.rd(rd).f(8, 2, i.bits(75, 2)).f(10, 2, i.bits(84, 2)).f(39, 2, i.bits(78, 2)).b(42, i.bits(0, 9) == 0x107).b(44, i.bit(80));
                self.emit(self.unary_mods(w, s1));
            }
            0x105 => {
                let src = self.b_of(s1, true, true);
                let w = self.with_b((0x5cb0, 0x4cb0, 0x38b0), src, true);
                let w = w.rd(rd).f(8, 2, i.bits(75, 2)).f(10, 2, i.bits(84, 2)).b(12, i.bit(72)).f(39, 2, i.bits(78, 2)).b(44, i.bit(80));
                self.emit(self.unary_mods(w, s1));
            }
            0x106 | 0x045 => {
                // I2F / I2FP (32-bit)
                let src = self.b_of(s1, false, false);
                let w = self.with_b((0x5cb8, 0x4cb8, 0x38b8), src, false);
                let src_size = if i.bits(0, 9) == 0x045 { 2 } else { i.bits(84, 2) };
                self.emit(w.rd(rd).f(8, 2, i.bits(75, 2)).f(10, 2, src_size).b(13, i.bit(74)).f(39, 2, i.bits(78, 2)));
            }
            0x110..=0x113 | 0x028 | 0x029 | 0x02a | 0x02b => self.unsupported("double precision"),
            0x108 => {
                let a = self.reg_of(Opd { neg: false, abs: false, ..s1 }, true);
                if i.bit(73) {
                    self.unsupported("mufu (f16)");
                }
                self.emit(m(0x5080).rd(rd).ra(a).f(20, 4, i.bits(74, 6)).b(48, s1.neg).b(46, s1.abs));
            }
            0x109 => {
                let b = self.b_of(Opd { neg: false, abs: false, ..s1 }, false, false);
                let w = self.with_b((0x5c08, 0x4c08, 0x3808), b, false);
                self.emit(w.rd(rd).b(40, i.bit(63) && !matches!(i.form(), 2 | 4)));
            }
            0x100 => {
                let b = self.b_of(Opd { neg: false, abs: false, ..s1 }, false, false);
                let w = self.with_b((0x5c30, 0x4c30, 0x3830), b, false);
                self.emit(w.rd(rd).b(40, i.bit(63) && !matches!(i.form(), 2 | 4)).b(48, i.bit(73)).b(41, i.bit(74)));
            }
            0x101 => {
                // BREV: SHR.BREV x, 0
                let a = self.reg_of(s1, false);
                self.emit(m(0x3828).rd(rd).ra(a).i20(0).b(40, true).b(39, true));
            }
            0x030..=0x032 => self.half(i, base, rd),
            0x033 | 0x034 | 0x040 | 0x03e | 0x043 => self.unsupported("half precision (compare, min/max, pack)"),
            0x124 => self.unsupported("out (geometry)"),
            0x148 | 0x15d => {} // WARPSYNC, NANOSLEEP
            0x027 => self.imad_hi(i, rd, s0, s1, s2),
            0x026 => self.unsupported("idp4"),
            0x01b => self.unsupported("bmsk"),
            _ => self.unsupported("(unknown sm70 alu opcode)"),
        }
    }

    /// HADD2 / HMUL2 / HFMA2 (register operands; others go through a register). FP16 operand
    /// fields: src0 24 (neg 72, abs 73, swizzle 74..75), slot 32 (abs 62, neg 63, swizzle 60..61),
    /// slot 64 (abs 83, neg 84, swizzle 81..82); saturate 77, .F32 output 78. Maxwell register
    /// forms: A 8 (swizzle 47, neg 43, abs 44), B 20 (swizzle 28, neg 31, abs 30), C 39
    /// (swizzle 35, neg 30), saturate 32, output mode 49 (0 packed, 1 F32). Swizzle codes agree
    /// (0 H0_H1, 2 H0_H0, 3 H1_H1).
    fn half(&mut self, i: &S, op: u16, rd: u8) {
        #[derive(Clone, Copy)]
        struct H {
            r: u8,
            sw: u64,
            neg: bool,
            abs: bool,
        }
        let get = |me: &mut Self, slot: u32| -> H {
            match slot {
                24 => H { r: i.ra(), sw: i.bits(74, 2), neg: i.bit(72), abs: i.bit(73) },
                64 => H { r: i.rc(), sw: i.bits(81, 2), neg: i.bit(84), abs: i.bit(83) },
                _ => {
                    let (neg, abs, sw) = (i.bit(63), i.bit(62), i.bits(60, 2));
                    match i.form() {
                        1 => H { r: i.rb(), sw, neg, abs },
                        // immediate forms: bits 62/63 belong to the packed halves, not modifiers
                        2 | 4 => H { r: me.reg_of(Opd { src: Src::Imm(i.imm32()), neg: false, abs: false }, false), sw: 0, neg: false, abs: false },
                        3 | 5 => H { r: me.reg_of(Opd { src: Src::Cbuf(i.bits(54, 5) as u32, i.bits(38, 16) as u32), neg: false, abs: false }, false), sw, neg, abs },
                        _ => H { r: Self::ur(i.bits(32, 6) as u8), sw, neg, abs },
                    }
                }
            }
        };
        let a = get(self, 24);
        // src1 sits in slot 32 for forms 1/4/5/6 and in slot 64 for 2/3/7 (then src2 is in slot 32)
        let (b, c) = if matches!(i.form(), 2 | 3 | 7) { (get(self, 64), get(self, 32)) } else { (get(self, 32), get(self, 64)) };
        let (sat, f32) = (i.bit(77), i.bit(78));
        let mode = f32 as u64;
        match op {
            0x030 | 0x032 => {
                // HADD2 a + b (the second source may come in the src2 slot when it is not a register)
                let b = if op == 0x030 && matches!(i.form(), 2 | 3 | 7) { get(self, 32) } else { b };
                let top = if op == 0x030 { 0x5d10 } else { 0x5d08 };
                let (bneg, aneg) = if op == 0x032 { (b.neg ^ a.neg, false) } else { (b.neg, a.neg) };
                self.emit(m(top).rd(rd).ra(a.r).f(47, 2, a.sw).b(43, aneg).b(44, a.abs).rb(b.r).f(28, 2, b.sw).b(31, bneg).b(30, b.abs).b(32, sat).f(49, 2, mode));
            }
            _ => {
                if a.abs || b.abs || c.abs {
                    return self.unsupported("hfma2 (abs)");
                }
                self.emit(m(0x5d00).rd(rd).ra(a.r).f(47, 2, a.sw).rb(b.r).f(28, 2, b.sw).b(31, a.neg ^ b.neg).rc(c.r).f(35, 2, c.sw).b(30, c.neg).b(32, sat).f(49, 2, mode));
            }
        }
    }

    /// Float operand A with its neg/abs bits at `bits` (neg, abs): register in place.
    fn float_a(&mut self, w: M, a: Opd, bits: (u32, u32)) -> (M, u8) {
        let r = match a.src {
            Src::Reg(r) => r,
            _ => self.reg_of(Opd { neg: false, abs: false, ..a }, true),
        };
        (w.b(bits.0, a.neg).b(bits.1, a.abs), r)
    }

    /// An imm20 operand has no modifier bits: fold neg/abs into the immediate's sign.
    fn fold_imm_mods(&mut self, w: M, neg: bool, abs: bool) -> M {
        let mut sign = w.0 >> 56 & 1 == 1;
        if abs {
            sign = false;
        }
        if neg {
            sign = !sign;
        }
        w.b(56, sign)
    }

    fn unary_mods(&self, w: M, o: Opd) -> M {
        if matches!(o.src, Src::Imm(_)) {
            let mut sign = w.0 >> 56 & 1 == 1;
            if o.abs {
                sign = false;
            }
            if o.neg {
                sign = !sign;
            }
            return w.b(56, sign);
        }
        w.b(45, o.neg).b(49, o.abs)
    }

    /// ISETP.EX P, hi_a, hi_b, low_cmp: lt/le/gt/ge = (hi strict-op) || (hi == && low_cmp);
    /// eq = hi == && low_cmp; ne = hi != || low_cmp. Built from Maxwell ISETPs that accumulate
    /// into the destination predicate, then the instruction's own set-op with its accumulator.
    fn isetp_ex(&mut self, i: &S, s0: Opd, s1: Opd, uniform: bool) {
        let d = self.pred(i.bits(81, 3) as u8, uniform);
        if self.pred(i.bits(84, 3) as u8, uniform) != PT {
            return self.unsupported("isetp.ex (second destination)");
        }
        if d == PT {
            return;
        }
        let low = (self.pred(i.bits(68, 3) as u8, uniform), i.bit(71));
        let acc = (self.pred(i.bits(87, 3) as u8, uniform), i.bit(90));
        let signed = i.bit(73);
        let a = self.reg_of(Opd { neg: false, abs: false, ..s0 }, false);
        let b = self.b_of(Opd { neg: false, abs: false, ..s1 }, false, false);
        let isetp = |me: &mut Self, cmp: u64, accp: (u8, bool), op: u64| {
            let w = match b {
                B::R(r) => m(0x5b60).rb(r),
                B::C(sl, of) => m(0x4b60).cbuf(sl, of),
                B::I(v) if fits_i20(v) => m(0x3660).i20(v),
                B::I(v) => {
                    let r = me.reg_of(Opd { src: Src::Imm(v), neg: false, abs: false }, false);
                    m(0x5b60).rb(r)
                }
            };
            me.emit(w.ra(a).f(3, 3, d as u64).f(0, 3, PT as u64).f(39, 3, accp.0 as u64).b(42, accp.1).f(45, 2, op).b(48, signed).f(49, 3, cmp));
        };
        // Maxwell / SM70 int compare codes: 1 lt, 2 eq, 3 le, 4 gt, 5 ne, 6 ge
        match i.bits(76, 3) {
            2 => isetp(self, 2, low, 0),
            5 => isetp(self, 5, low, 1),
            c @ (1 | 3 | 4 | 6) => {
                let strict = if c == 1 || c == 3 { 1 } else { 4 };
                isetp(self, 2, low, 0);
                isetp(self, strict, (d, false), 1);
            }
            0 => isetp(self, 0, low, 0),
            _ => isetp(self, 7, low, 1),
        }
        let setop = i.bits(74, 2);
        if acc != (PT, false) || setop != 0 {
            // d = d setop acc
            self.emit(m(0x5090).f(12, 3, d as u64).f(29, 3, acc.0 as u64).b(32, acc.1).f(39, 3, PT as u64).f(24, 2, setop).f(45, 2, 0).f(3, 3, d as u64).f(0, 3, PT as u64));
        }
    }

    fn iadd3(&mut self, i: &S, rd: u8, s0: Opd, s1: Opd, s2: Opd, uniform: bool) {
        // IADD3 has no |x| modifier: alu() reads bit 74 as the third operand's abs, but here it is .X
        // (and 73 / 62 are unused). Left in, every IADD3.X with a third register became a + b + |c|.
        let (s0, s1, s2) = (Opd { abs: false, ..s0 }, Opd { abs: false, ..s1 }, Opd { abs: false, ..s2 });
        let x = i.bit(74);
        let carry_out = self.pred(i.bits(81, 3) as u8, uniform);
        let carry_out2 = self.pred(i.bits(84, 3) as u8, uniform);
        if carry_out2 != PT || (x && (i.bits(77, 3) as u8 != PT || !i.bit(80))) {
            return self.iadd3_carries(i, rd, [s0, s1, s2], uniform, [carry_out, carry_out2]);
        }
        let (mut s1, mut s2) = (s1, s2);
        if !matches!(s2.src, Src::Reg(_)) && matches!(s1.src, Src::Reg(_)) {
            std::mem::swap(&mut s1, &mut s2);
        }
        let a = match s0.src {
            Src::Reg(r) => r,
            _ => self.reg_of(Opd { neg: false, ..s0 }, false),
        };
        // IADD32I for "a + imm32" (c = RZ), the common form
        if let (Src::Imm(v), Src::Reg(RZ)) = (s1.src, s2.src)
            && !fits_i20(v)
            && !s1.neg
            && !x
        {
            self.emit(m(0x1c00).rd(rd).ra(a).f(20, 32, v as u64).b(56, s0.neg).b(52, carry_out != PT));
            return;
        }
        let c = self.reg_of(Opd { neg: false, ..s2 }, false);
        let b = self.b_of(Opd { neg: false, ..s1 }, false, false);
        let w = self.with_b((0x5cc0, 0x4cc0, 0x38c0), b, false);
        let imm = is_imm(w, 0x38c0);
        let w = if imm && s1.neg {
            // no B negate bit for imm20: negate the immediate
            let v = (w.0 >> 20 & 0x7ffff) as u32 | ((w.0 >> 56 & 1) as u32) << 19;
            let v = ((v << 12) as i32 >> 12).wrapping_neg() as u32;
            if fits_i20(v) { w.i20(v) } else { w }
        } else {
            w.b(50, s1.neg)
        };
        self.emit(w.rd(rd).ra(a).rc(c).b(51, s0.neg).b(49, s2.neg).b(47, carry_out != PT).b(48, x));
    }

    /// IADD3 with a second carry out (`a + b + c` can carry twice) or IADD3.X with a second carry in,
    /// as compilers emit for 64-bit three-way adds (OoT: `IADD3 R2, P0, P1, R3, UR4, R0` then
    /// `IADD3.X R3, RZ, UR5, RZ, P0, P1`). Maxwell's carry flag holds one bit, so here the carries
    /// are real predicates (unsigned: a sum carried iff it is below an addend):
    ///   t = a + b; P0 = t < a; d = t + c; P1 = d < t
    ///   .X: d = a + b + c + (P0 ? 1 : 0) + (P1 ? 1 : 0)
    /// Negated operands (subtraction, where .X negation is a bitwise NOT) and .X with its own carry out
    /// stay unsupported.
    fn iadd3_carries(&mut self, i: &S, rd: u8, s: [Opd; 3], uniform: bool, carry_out: [u8; 2]) {
        let x = i.bit(74);
        if s.iter().any(|o| o.neg) {
            return self.unsupported("iadd3 (second carry, negated operand)");
        }
        if x && carry_out != [PT, PT] {
            return self.unsupported("iadd3.x (second carry in and carry out)");
        }
        // every word below gets the instruction's guard: a guard that is also a carry destination would
        // change between the words
        let (g, gn) = i.guard();
        let guard = self.pred(g, false);
        if (g != PT || gn) && carry_out.contains(&guard) {
            return self.unsupported("iadd3 (second carry into its own guard)");
        }
        let [a, b, c] = s.map(|o| self.reg_of(o, false));
        if x {
            let t = self.scratch(1);
            self.emit(m(0x5cc0).rd(t).ra(a).rb(b).rc(c));
            let mut ones = [RZ; 2];
            for (k, (p, n)) in [(i.bits(87, 3) as u8, i.bit(90)), (i.bits(77, 3) as u8, i.bit(80))].into_iter().enumerate() {
                let p = self.pred(p, uniform);
                if p == PT && n {
                    continue; // carry in is constant false
                }
                // SEL r, RZ, #1, !carry: r = carry ? 1 : 0
                let r = self.scratch(1);
                self.emit(m(0x38a0).rd(r).ra(RZ).i20(1).f(39, 3, p as u64).b(42, !n));
                ones[k] = r;
            }
            self.emit(m(0x5cc0).rd(rd).ra(t).rb(ones[0]).rc(ones[1]));
        } else {
            let (t, d) = (self.scratch(1), self.scratch(1));
            self.emit(m(0x5cc0).rd(t).ra(a).rb(b).rc(RZ));
            self.emit(m(0x5cc0).rd(d).ra(t).rb(c).rc(RZ));
            // ISETP.LT.U32.AND p, PT, lhs, rhs, PT
            let lt = |me: &mut Self, p: u8, lhs: u8, rhs: u8| {
                if p != PT {
                    me.emit(m(0x5b60).ra(lhs).rb(rhs).f(3, 3, p as u64).f(0, 3, PT as u64).f(39, 3, PT as u64).f(45, 2, 0).b(48, false).f(49, 3, 1));
                }
            };
            lt(self, carry_out[0], t, a);
            lt(self, carry_out[1], d, t);
            self.mov(rd, d);
        }
    }

    fn lea(&mut self, i: &S, rd: u8, s0: Opd, s1: Opd, s2: Opd) {
        let (hi, neg, sh) = (i.bit(80), i.bit(72), i.bits(75, 5));
        if i.bit(74) {
            return self.unsupported("lea.x");
        }
        let a = self.reg_of(s0, false);
        if hi {
            let c = self.reg_of(s2, false);
            match self.b_of(s1, false, false) {
                B::C(s, o) => self.emit(m(0x1800).rd(rd).ra(a).rc(c).cbuf(s, o).f(51, 5, sh).b(56, neg)),
                b => {
                    let r = match b {
                        B::R(r) => r,
                        B::I(v) => self.reg_of(Opd { src: Src::Imm(v), neg: false, abs: false }, false),
                        B::C(..) => unreachable!(),
                    };
                    self.emit(m(0x5bd8).rd(rd).ra(a).rb(r).rc(c).f(28, 5, sh).b(37, neg));
                }
            }
        } else {
            let b = self.b_of(s1, false, false);
            let w = self.with_b((0x5bd0, 0x4bd0, 0x36d0), b, false);
            self.emit(w.rd(rd).ra(a).f(39, 5, sh).b(45, neg));
        }
    }

    fn shf(&mut self, i: &S, rd: u8, low: Opd, shift: Opd, high: Opd) {
        let ty = i.bits(73, 2); // 0 I64, 1 U64, 2 I32, 3 U32
        let (wrap, right, hi) = (i.bit(75), i.bit(76), i.bit(80));
        let signed = ty == 0 || ty == 2;
        let mw_ty = match ty {
            0 => 3,
            1 => 2,
            _ => 0,
        };
        let shift = match shift.src {
            Src::Cbuf(..) => Opd::reg(self.reg_of(shift, false)),
            _ => shift,
        };
        let b = self.b_of(shift, false, false);
        match (right, hi) {
            (false, false) => {
                // low part of {high:low} << n
                let a = self.reg_of(low, false);
                let w = self.with_b((0x5c48, 0x4c48, 0x3848), b, false);
                self.emit(w.rd(rd).ra(a).b(39, wrap && ty >= 2));
            }
            (true, true) => {
                // high part of {high:low} >> n
                let a = self.reg_of(high, false);
                let w = self.with_b((0x5c28, 0x4c28, 0x3828), b, false);
                self.emit(w.rd(rd).ra(a).b(48, signed).b(39, wrap && ty >= 2));
            }
            (left_hi_or_right_lo, _) => {
                let _ = left_hi_or_right_lo;
                let a = self.reg_of(low, false);
                let c = self.reg_of(high, false);
                let ops = if right { (0x5cf8, 0x5cf8, 0x38f8) } else { (0x5bf8, 0x5bf8, 0x36f8) };
                let w = self.with_b(ops, b, false);
                self.emit(w.rd(rd).ra(a).rc(c).f(37, 2, mw_ty).b(50, wrap));
            }
        }
    }

    fn fmul(&mut self, i: &S, rd: u8, s0: Opd, s1: Opd) {
        let scale = match i.bits(84, 3) {
            3 => 1,
            2 => 2,
            1 => 3,
            5 => 6,
            6 => 5,
            7 => 4,
            _ => 0,
        };
        let a = self.reg_of(Opd { neg: false, ..s0 }, true);
        let a = if s0.abs { self.reg_of(Opd { src: Src::Reg(a), neg: false, abs: true }, true) } else { a };
        let b_opd = if s1.abs { Opd::reg(self.reg_of(Opd { neg: false, ..s1 }, true)) } else { Opd { neg: false, ..s1 } };
        let neg = s0.neg ^ s1.neg;
        let (sat, ftz) = (i.bit(77), i.bit(80));
        match b_opd.src {
            Src::Imm(v) if !fits_f20(v) && scale == 0 => {
                let v = if neg { v ^ 0x8000_0000 } else { v };
                self.emit(m(0x1e00).rd(rd).ra(a).f(20, 32, v as u64).b(55, sat).b(53, ftz));
            }
            _ => {
                let b = self.b_of(b_opd, true, true);
                let w = self.with_b((0x5c68, 0x4c68, 0x3868), b, true);
                let w = if is_imm(w, 0x3868) { self.fold_imm_mods(w, neg, false) } else { w.b(48, neg) };
                self.emit(w.rd(rd).ra(a).b(50, sat).b(44, ftz).f(39, 2, i.bits(78, 2)).f(41, 3, scale));
            }
        }
    }

    fn fadd(&mut self, i: &S, rd: u8, s0: Opd, b: Opd) {
        let (sat, ftz) = (i.bit(77), i.bit(80));
        match b.src {
            Src::Imm(v) if !fits_f20(v) && !sat => {
                let v = if b.abs { v & 0x7fff_ffff } else { v };
                let v = if b.neg { v ^ 0x8000_0000 } else { v };
                let (w, a) = self.float_a(m(0x0800), s0, (56, 54));
                self.emit(w.rd(rd).ra(a).f(20, 32, v as u64).b(55, ftz));
            }
            _ => {
                let bb = self.b_of(b, true, true);
                let w = self.with_b((0x5c58, 0x4c58, 0x3858), bb, true);
                let w = if is_imm(w, 0x3858) { self.fold_imm_mods(w, b.neg, b.abs) } else { w.b(45, b.neg).b(49, b.abs) };
                let (w, a) = self.float_a(w, s0, (48, 46));
                self.emit(w.rd(rd).ra(a).b(50, sat).b(44, ftz).f(39, 2, i.bits(78, 2)));
            }
        }
    }

    fn ffma(&mut self, i: &S, rd: u8, s0: Opd, s1: Opd, s2: Opd) {
        let fix = |me: &mut Self, o: Opd| if o.abs { Opd::reg(me.reg_of(Opd { neg: false, ..o }, true)) } else { o };
        let (s0, s1, s2) = (fix(self, s0), fix(self, s1), fix(self, s2));
        let neg_ab = s0.neg ^ s1.neg;
        let neg_c = s2.neg;
        let a = self.reg_of(Opd { neg: false, ..s0 }, true);
        let (sat, ftz) = (i.bit(77), i.bit(80));
        let tail = |w: M| w.b(48, neg_ab).b(49, neg_c).b(50, sat).b(53, ftz).f(51, 2, i.bits(78, 2));
        let b_src = Opd { neg: false, ..s1 };
        let c_src = Opd { neg: false, ..s2 };
        match (b_src.src, c_src.src) {
            (_, Src::Cbuf(sl, of)) if matches!(b_src.src, Src::Reg(_)) => {
                let Src::Reg(b) = b_src.src else { unreachable!() };
                self.emit(tail(m(0x5180).rd(rd).ra(a).rc(b).cbuf(sl, of)));
            }
            _ => {
                let c = self.reg_of(c_src, true);
                match b_src.src {
                    Src::Imm(v) if !fits_f20(v) && c == rd && !sat => {
                        let v = if neg_ab { v ^ 0x8000_0000 } else { v };
                        self.emit(m(0x0c00).rd(rd).ra(a).f(20, 32, v as u64).b(57, neg_c).b(55, false));
                    }
                    _ => {
                        let b = self.b_of(b_src, true, true);
                        let w = self.with_b((0x5980, 0x4980, 0x3280), b, true);
                        self.emit(tail(w.rd(rd).ra(a).rc(c)));
                    }
                }
            }
        }
    }

    fn imad(&mut self, i: &S, rd: u8, s0: Opd, s1: Opd, s2: Opd) {
        let signed = i.bit(73);
        let a = self.reg_of(Opd { neg: false, ..s0 }, false);
        let (neg_ab, neg_c) = (s0.neg ^ s1.neg, s2.neg);
        let s1 = Opd { neg: false, ..s1 };
        let s2 = Opd { neg: false, ..s2 };
        let tail = |w: M| w.b(48, signed).b(53, signed).b(51, neg_ab).b(52, neg_c);
        match (s1.src, s2.src) {
            (Src::Reg(b), Src::Cbuf(sl, of)) => self.emit(tail(m(0x5200).rd(rd).ra(a).rc(b).cbuf(sl, of))),
            _ => {
                let c = self.reg_of(s2, false);
                let b = self.b_of(s1, false, false);
                let w = self.with_b((0x5a00, 0x4a00, 0x3400), b, false);
                self.emit(tail(w.rd(rd).ra(a).rc(c)));
            }
        }
    }

    /// IMAD.HI: Rd = high 32 bits of a * b, plus c (the addend goes to the high word: (a*b + (c << 32)) >> 32).
    /// Emitted as IMUL.HI into a scratch register and IADD.
    fn imad_hi(&mut self, i: &S, rd: u8, s0: Opd, s1: Opd, s2: Opd) {
        let signed = i.bit(73);
        if !s0.plain() || !s1.plain() || s2.abs {
            return self.unsupported("imad.hi (negate)");
        }
        let a = self.reg_of(s0, false);
        let hi = self.scratch(1);
        match self.b_of(s1, false, false) {
            B::R(r) => self.emit(m(0x5c38).rb(r).rd(hi).ra(a).b(39, true).b(40, signed).b(41, signed)),
            B::C(sl, o) => self.emit(m(0x4c38).cbuf(sl, o).rd(hi).ra(a).b(39, true).b(40, signed).b(41, signed)),
            B::I(v) if fits_i20(v) => self.emit(m(0x3838).i20(v).rd(hi).ra(a).b(39, true).b(40, signed).b(41, signed)),
            B::I(v) => self.emit(m(0x1fc0).rd(hi).ra(a).f(20, 32, v as u64).b(53, true).b(54, signed).b(55, signed)),
        }
        if rd == RZ {
            return;
        }
        let c = self.reg_of(Opd { neg: false, ..s2 }, false);
        // IADD rd, hi, c (negated c: IADD's B negate, bit 48)
        self.emit(m(0x5c10).rd(rd).ra(hi).rb(c).b(48, s2.neg));
    }

    fn imad_wide(&mut self, i: &S, rd: u8, s0: Opd, s1: Opd, s2: Opd) {
        let signed = i.bit(73);
        if !s0.plain() || !s1.plain() || !s2.plain() {
            return self.unsupported("imad.wide (negate)");
        }
        let a = self.reg_of(s0, false);
        let (lo, hi) = (self.scratch(1), self.scratch(1));
        let b = self.b_of(s1, false, false);
        let mul = |me: &mut Self, dst: u8, high: bool, b: &B| {
            let w = match *b {
                B::R(r) => m(0x5c38).rb(r),
                B::C(s, o) => m(0x4c38).cbuf(s, o),
                B::I(v) if fits_i20(v) => m(0x3838).i20(v),
                B::I(v) => {
                    me.emit(m(0x1fc0).rd(dst).ra(a).f(20, 32, v as u64).b(53, high).b(54, signed).b(55, signed));
                    return;
                }
            };
            me.emit(w.rd(dst).ra(a).b(39, high).b(40, signed).b(41, signed));
        };
        mul(self, lo, false, &b);
        mul(self, hi, true, &b);
        let (c_lo, c_hi) = match s2.src {
            Src::Reg(RZ) => (RZ, RZ),
            Src::Reg(r) => (r, r + 1),
            _ => return self.unsupported("imad.wide (64-bit addend not in registers)"),
        };
        if rd == RZ {
            return;
        }
        self.emit(m(0x5c10).rd(rd).ra(lo).rb(c_lo).b(47, true));
        self.emit(m(0x5c10).rd(rd + 1).ra(hi).rb(c_hi).b(43, true));
    }

    fn memory(&mut self, i: &S, op12: u16) {
        let (load, top) = match op12 {
            0x381 | 0x981 => (true, 0xeed0),
            0x386 | 0x986 => (false, 0xeed8),
            0x384 | 0x984 => (true, 0xef48),
            0x388 | 0x988 => (false, 0xef58),
            0x383 | 0x983 => (true, 0xef40),
            _ => (false, 0xef50),
        };
        let off = i.bits(40, 24) as u32;
        let ugpr = (op12 & 0x800) != 0 && i.bit(91);
        let ur = if !ugpr {
            RZ
        } else if load {
            Self::ur(i.bits(32, 6) as u8)
        } else {
            Self::ur(i.bits(64, 6) as u8)
        };
        let mut addr = i.ra();
        let scaled = matches!(op12, 0x984 | 0x988 | 0x384 | 0x388) && i.bits(78, 2) != 0;
        if ur != RZ && !scaled {
            let s = self.scratch(1);
            self.emit(m(0x5cc0).rd(s).ra(addr).rb(ur).rc(RZ));
            addr = s;
        }
        if matches!(op12, 0x984 | 0x988 | 0x384 | 0x388) && i.bits(78, 2) != 0 {
            // LDS/STS [Ra.X4/.X8/.X16 + ...]: scale Ra (1: x4, 2: x8, 3: x16) with SHL into a scratch register.
            // The scale applies to Ra alone, so it is done before the uniform part is added.
            let s = self.scratch(1);
            let sh = 1 + i.bits(78, 2) as u32;
            self.emit(m(0x3848).rd(s).ra(i.ra()).i20(sh));
            if ur != RZ {
                self.emit(m(0x5cc0).rd(s).ra(s).rb(ur).rc(RZ));
            }
            addr = s;
        }
        let size = i.bits(73, 3);
        let data = if load { i.rd() } else { i.rb() };
        self.emit(m(top).rd(data).ra(addr).f(20, 24, off as u64).f(48, 3, size).b(45, i.bit(90) || (!ugpr && i.bit(72))));
    }

    /// ATOMG (0x9a8) and RED (0x98e) on global memory: Rd 16..24, address Ra 24..32, data Rb 32..40, offset 40..64,
    /// type 73..76 (0 u32, 1 s32, others 64-bit or float), operation 87..91 (add min max inc dec and or xor exch: the
    /// same numbering as Maxwell). Maxwell ATOM (0xed00) and RED (0xebf8) take a 20-bit offset.
    fn global_atomic(&mut self, i: &S, op12: u16) {
        let ty = i.bits(73, 3);
        let red = op12 == 0x98e;
        // RED: a 3-bit operation (bit 90 is set exactly when the uniform-address bit 91 is, as the 64-bit address
        // flag of the uniform memory forms in memory()); ATOMG: 4 bits, exchange is 8
        let op = if red { i.bits(87, 3) } else { i.bits(87, 4) };
        if ty > 1 {
            return self.unsupported("atomic (64-bit or float)");
        }
        if !red && op > 8 {
            return self.unsupported("atomic (operation)");
        }
        let off = ((i.bits(40, 24) as u32) << 8) as i32 >> 8;
        let mut addr = i.ra();
        if op12 & 0x800 != 0 && i.bit(91) {
            // uniform address part (like a global store: UR at 64..70)
            let s = self.scratch(1);
            self.emit(m(0x5cc0).rd(s).ra(addr).rb(Self::ur(i.bits(64, 6) as u8)).rc(RZ));
            addr = s;
        }
        let mut imm = off;
        if !(-(1 << 19)..(1 << 19)).contains(&off) {
            let s = self.scratch(1);
            self.mov32(s, off as u32);
            self.emit(m(0x5cc0).rd(s).ra(addr).rb(s).rc(RZ));
            addr = s;
            imm = 0;
        }
        let imm = (imm as u32 & 0xf_ffff) as u64;
        let e = i.bit(72) || (op12 & 0x800 != 0 && i.bit(91) && i.bit(90));
        if red {
            self.emit(m(0xebf8).rd(i.rb()).ra(addr).f(20, 3, ty).f(23, 3, op).f(28, 20, imm).b(48, e));
        } else {
            self.emit(m(0xed00).rd(i.rd()).ra(addr).rb(i.rb()).f(49, 3, ty).f(52, 4, op).f(28, 20, imm).b(48, e));
        }
    }

    /// SULD.P (0xb97) and SUST.P (0xb9b) with the image handle in a constant buffer (offset 40..54 in words, bank
    /// 54..59, as the textures): coordinates Ra 24..32, SULD destination Rd 16..24, SUST data Rb 32..40, dimension
    /// 61..64 (the Maxwell numbering: 1D, buffer, 1D array, 2D, 2D array, 3D), component mask 72..76, SULD fault
    /// predicate 81..84. Emitted as MOV handle, c[bank][offset] and the Maxwell SULD/SUST with a register handle.
    fn surface(&mut self, i: &S, load: bool) {
        if load && i.bits(81, 3) as u8 != PT {
            return self.unsupported("suld (fault predicate)");
        }
        let h = self.scratch(1);
        let off = (i.bits(40, 14) as u32) * 4;
        let slot = i.bits(54, 5) as u32;
        self.emit(m(0x4c98).rd(h).cbuf(slot, off).f(39, 4, 0xf));
        let data = if load { i.rd() } else { i.rb() };
        let top = if load { 0xeb00 } else { 0xeb20 };
        self.emit(m(top).rd(data).ra(i.ra()).f(20, 4, i.bits(72, 4)).f(33, 3, i.bits(61, 3)).f(39, 8, h as u64));
    }

    fn plop3(&mut self, i: &S, uniform: bool) {
        let s0 = (self.pred(i.bits(87, 3) as u8, uniform), i.bit(90));
        let s1 = (self.pred(i.bits(77, 3) as u8, uniform), i.bit(80));
        let s2 = (self.pred(i.bits(68, 3) as u8, uniform || i.bit(67)), i.bit(71));
        let lut0 = (i.bits(64, 3) | i.bits(72, 5) << 3) as u8;
        let lut1 = i.bits(16, 8) as u8;
        let d0 = self.pred(i.bits(81, 3) as u8, uniform);
        let d1 = self.pred(i.bits(84, 3) as u8, uniform);
        for (d, lut) in [(d0, lut0), (d1, lut1)] {
            if d == PT {
                continue;
            }
            match psetp_for(lut, [s0, s1, s2]) {
                Some(w) => self.emit(w.f(3, 3, d as u64).f(0, 3, PT as u64)),
                None => self.unsupported("plop3 (truth table)"),
            }
        }
    }

    fn texture(&mut self, i: &S, kind: Tex) {
        let op12 = i.opcode();
        let form = op12 >> 8; // 0xb: handle in a constant buffer, 0x3: bindless (handle in Rb), 0xf/0xd: uniform register
        let scalar = i.bit(60);
        let dim70 = i.bits(61, 3);
        let (base_dim, array) = (dim70 & 3, dim70 >> 2 == 1);
        let coords = match base_dim {
            0 => 1,
            1 => 2,
            _ => 3,
        } + array as u8;
        let mask = i.bits(72, 4) as u32;
        let lod = i.bits(87, 3);
        let aoffi = i.bit(76);
        let dc = i.bit(78);
        let mut extras: u8 = 0;
        match kind {
            Tex::Sample => {
                extras += matches!(lod, 2 | 3) as u8 + aoffi as u8 + dc as u8;
                if lod > 3 {
                    return self.unsupported("tex (lod clamp)");
                }
            }
            Tex::Fetch => {
                // multisample: the sample index is the last operand. The runtime renders every target with one
                // sample, so all samples are the same texel: the index is counted (operand layout) and ignored.
                extras += (lod == 3) as u8 + aoffi as u8 + i.bit(78) as u8;
            }
            Tex::Gather => {
                let om = i.bits(76, 2);
                extras += match om {
                    1 => 1,
                    2 => 2,
                    _ => 0,
                } + dc as u8;
            }
            Tex::Lod | Tex::Query => {}
        }
        // handle
        let bindless = form == 0x3;
        let handle = match form {
            0xb => {
                let h = self.scratch(1);
                let off = (i.bits(40, 14) as u32) * 4;
                let slot = i.bits(54, 5) as u32;
                self.emit(m(0x4c98).rd(h).cbuf(slot, off).f(39, 4, 0xf));
                Some(h)
            }
            0xf | 0xd => Some(Self::ur(i.bits(40, 6) as u8)),
            _ => None,
        };
        let (ra, rb) = (i.ra(), i.rb());
        let next = |r: u8, k: u8| if r == RZ { RZ } else { r + k };
        // the operand list: coordinates (A part) then extras (B part, after the handle)
        let (n_a, a_regs, mut b_regs): (u8, Vec<u8>, Vec<u8>) = match kind {
            Tex::Query => (1, vec![ra], vec![]),
            Tex::Lod => ((coords).min(4), (0..coords).map(|k| next(ra, k)).collect(), vec![]),
            _ => {
                let total = coords + extras;
                let mut list: Vec<u8> = Vec::new();
                if !scalar {
                    list.extend((0..coords).map(|k| next(ra, k)));
                    let first_b = if bindless { 1 } else { 0 };
                    list.extend((0..extras).map(|k| next(rb, first_b + k)));
                } else {
                    // scalar layout: the first two operands in Ra, the rest in Rb (two operands: one each)
                    let in_a = if bindless { total.min(2) } else if total >= 3 { 2 } else { total.min(1) };
                    list.extend((0..in_a).map(|k| next(ra, k)));
                    let first_b = if bindless { 1 } else { 0 };
                    list.extend((0..total - in_a).map(|k| next(rb, first_b + k)));
                }
                let a: Vec<u8> = list[..coords as usize].to_vec();
                let b: Vec<u8> = list[coords as usize..].to_vec();
                (coords, a, b)
            }
        };
        let _ = n_a;
        let hreg = match handle {
            Some(h) => h,
            None => rb,
        };
        if kind != Tex::Query {
            b_regs.insert(0, hreg);
        }
        // put the A part and the B part in consecutive registers when they are not already
        let contiguous = |v: &[u8]| v.windows(2).all(|w| w[0] != RZ && w[1] == w[0] + 1);
        let a0 = if a_regs.len() <= 1 || contiguous(&a_regs) {
            a_regs.first().copied().unwrap_or(RZ)
        } else {
            let s = self.scratch(a_regs.len() as u8);
            for (k, &r) in a_regs.iter().enumerate() {
                self.mov(s + k as u8, r);
            }
            s
        };
        let b0 = if b_regs.is_empty() {
            RZ
        } else if contiguous(&b_regs) || b_regs.len() == 1 {
            b_regs[0]
        } else {
            let s = self.scratch(b_regs.len() as u8);
            for (k, &r) in b_regs.iter().enumerate() {
                self.mov(s + k as u8, r);
            }
            s
        };
        // destination: scalar forms split the results over Rd (first two) and Rd2 (the rest)
        let n_out = mask.count_ones() as u8;
        let (rd, rd2) = (i.rd(), i.bits(64, 8) as u8);
        let direct = !scalar || (rd2 == RZ && n_out <= 2);
        let dst = if direct { rd } else { self.scratch(n_out.max(1)) };
        let dim_mw = (base_dim << 1 | array as u64) as u64;
        let w = match kind {
            Tex::Sample => {
                let lod_mw = match lod {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    _ => 3,
                };
                m(0xdeb8).f(28, 3, dim_mw).f(31, 4, mask as u64).b(35, i.bit(77)).b(36, aoffi).f(37, 2, lod_mw).b(50, dc)
            }
            Tex::Fetch => m(0xdd38).f(28, 3, dim_mw).f(31, 4, mask as u64).b(35, aoffi).b(55, lod == 3),
            Tex::Gather => m(0xdef8).f(28, 3, dim_mw).f(31, 4, mask as u64).f(36, 2, i.bits(76, 2) & 1 | (i.bits(76, 2) & 2)).f(38, 2, i.bits(87, 2)).b(50, dc),
            Tex::Lod => m(0xdf60).f(28, 3, dim_mw).f(31, 4, mask as u64).b(35, i.bit(77)),
            Tex::Query => {
                let q = match i.bits(62, 2) {
                    0 => 1,
                    1 => 2,
                    _ => 5,
                };
                // TXQ.B: handle in Ra, the level in Ra+1
                let s = self.scratch(2);
                self.mov(s, hreg);
                self.mov(s + 1, ra);
                m(0xdf50).f(22, 6, q).f(31, 4, mask as u64).ra(s).rd(dst)
            }
        };
        let w = if kind == Tex::Query { w } else { w.rd(dst).ra(a0).rb(b0) };
        self.emit(w);
        if !direct {
            let targets = [rd, next(rd, 1), rd2, next(rd2, 1)];
            for k in 0..n_out as usize {
                if targets[k] != RZ {
                    self.mov(targets[k], dst + k as u8);
                }
            }
        }
    }

    /// TXD (sample with explicit derivatives). The SM70 operands match Maxwell's TXD.B: Ra holds [the bindless
    /// handle], the coordinates and (for arrays or with offsets, bit 76) the packed layer/offset word; Rb holds
    /// the derivatives (Mesa NAK, sm70_encode.rs OpTxd and nak_nir_lower_tex.c). The handle of the constant
    /// buffer (0xb6c) and uniform register (0xd6d) forms is put in front of a copy of the Ra list. Results: the
    /// first two components go to Rd, the rest to Rd2 (bits 64..72).
    fn txd(&mut self, i: &S) {
        let form = i.opcode() >> 8;
        let dim70 = i.bits(61, 3);
        let (base_dim, array) = (dim70 & 3, dim70 >> 2 == 1);
        let n: u8 = match base_dim {
            0 => 1,
            1 => 2,
            _ => 3,
        };
        let aoffi = i.bit(76);
        let n_a = n + (array || aoffi) as u8;
        let mask = i.bits(72, 4);
        let ra = i.ra();
        let next = |r: u8, k: u8| if r == RZ { RZ } else { r + k };
        let a0 = if form == 0x3 {
            ra
        } else {
            let h = if form == 0xb {
                let h = self.scratch(1);
                let off = (i.bits(40, 14) as u32) * 4;
                let slot = i.bits(54, 5) as u32;
                self.emit(m(0x4c98).rd(h).cbuf(slot, off).f(39, 4, 0xf));
                h
            } else {
                Self::ur(i.bits(40, 6) as u8)
            };
            let s = self.scratch(1 + n_a);
            self.mov(s, h);
            for k in 0..n_a {
                self.mov(s + 1 + k, next(ra, k));
            }
            s
        };
        let n_out = mask.count_ones() as u8;
        let (rd, rd2) = (i.rd(), i.bits(64, 8) as u8);
        let direct = n_out <= 2;
        let dst = if direct { rd } else { self.scratch(n_out) };
        let dim_mw = base_dim << 1 | array as u64;
        self.emit(m(0xde78).f(28, 3, dim_mw).f(31, 4, mask).b(35, aoffi).rd(dst).ra(a0).rb(i.rb()));
        if !direct {
            let targets = [rd, next(rd, 1), rd2, next(rd2, 1)];
            for k in 0..n_out as usize {
                if targets[k] != RZ {
                    self.mov(targets[k], dst + k as u8);
                }
            }
        }
    }

    fn finish(mut self, header: Vec<u8>) -> Output {
        // Maxwell layout: every 32 bytes one scheduling word and three instructions
        let mw_pc = |idx: usize| -> u32 { (idx / 3 * 32 + 8 + idx % 3 * 8) as u32 };
        for (at, target) in std::mem::take(&mut self.fix) {
            let Some((_, &idx)) = self.first.range(target..).next() else {
                self.bad.push("branch out of the program");
                continue;
            };
            let from = mw_pc(at);
            let to = mw_pc(idx);
            let off = to as i64 - (from as i64 + 8);
            self.out[at] = self.out[at].f(20, 24, off as u64);
        }
        for (at, idx) in std::mem::take(&mut self.fix_local) {
            let off = mw_pc(idx) as i64 - (mw_pc(at) as i64 + 8);
            self.out[at] = self.out[at].f(20, 24, off as u64);
        }
        // a final EXIT so the translator never runs past the end
        self.out.push(m(0xe300).f(0, 5, 0xf));
        let mut code = header;
        for (k, w) in self.out.iter().enumerate() {
            if k % 3 == 0 {
                code.extend_from_slice(&SCHED.to_le_bytes());
            }
            code.extend_from_slice(&w.0.to_le_bytes());
        }
        let map = self.first.iter().map(|(&pc, &idx)| (pc, mw_pc(idx))).collect();
        self.bad.sort_unstable();
        self.bad.dedup();
        Output { code, unsupported: self.bad, map }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tex {
    Sample,
    Fetch,
    Gather,
    Lod,
    Query,
}

/// LUT of f(a, c, b) from the LUT of f(a, b, c) (0xF0 = a, 0xCC = b, 0xAA = c).
fn swap_lut_bc(lut: u32) -> u32 {
    let mut out = 0;
    for idx in 0..8 {
        let (a, b, c) = (idx >> 2 & 1, idx >> 1 & 1, idx & 1);
        let src = a << 2 | c << 1 | b;
        out |= (lut >> src & 1) << idx;
    }
    out
}

/// A Maxwell PSETP computing the 3-input truth table `lut` (bit index src0*4 + src1*2 + src2),
/// as (A op1 B) op2 C over a permutation of the sources with extra negations. None if no such form.
fn psetp_for(lut: u8, srcs: [(u8, bool); 3]) -> Option<M> {
    // An input the table does not depend on can be PT; PT / !PT inputs are constants, and rows
    // that would need the other value of a constant never happen ("don't care").
    let mut srcs = srcs;
    let mut konst: [Option<bool>; 3] = [None; 3];
    for k in 0..3 {
        let bit = 2 - k;
        let independent = (0..8u8).all(|idx| (lut >> idx & 1) == (lut >> (idx ^ (1 << bit)) & 1));
        if independent {
            srcs[k] = (PT, false);
        }
        if srcs[k].0 == PT {
            konst[k] = Some(!srcs[k].1);
        }
    }
    let possible = |idx: u8| (0..3).all(|k| konst[k].is_none_or(|c| (idx >> (2 - k) & 1 == 1) == c));
    let perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let op = |o: u8, x: bool, y: bool| match o {
        0 => x & y,
        1 => x | y,
        _ => x ^ y,
    };
    for p in perms {
        for op1 in 0..3u8 {
            for op2 in 0..3u8 {
                for negs in 0..8u8 {
                    let ok = (0..8u8).filter(|&idx| possible(idx)).all(|idx| {
                        let v = [idx >> 2 & 1 == 1, idx >> 1 & 1 == 1, idx & 1 == 1];
                        let x = v[p[0]] ^ (negs & 1 == 1);
                        let y = v[p[1]] ^ (negs & 2 == 2);
                        let z = v[p[2]] ^ (negs & 4 == 4);
                        op(op2, op(op1, x, y), z) == (lut >> idx & 1 == 1)
                    });
                    if ok {
                        let (a, b, c) = (srcs[p[0]], srcs[p[1]], srcs[p[2]]);
                        return Some(
                            m(0x5090)
                                .f(12, 3, a.0 as u64)
                                .b(15, a.1 ^ (negs & 1 == 1))
                                .f(29, 3, b.0 as u64)
                                .b(32, b.1 ^ (negs & 2 == 2))
                                .f(39, 3, c.0 as u64)
                                .b(42, c.1 ^ (negs & 4 == 4))
                                .f(24, 2, op1 as u64)
                                .f(45, 2, op2 as u64),
                        );
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::Insn;

    fn s70(lo: u64, hi: u64) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&lo.to_le_bytes());
        b[8..].copy_from_slice(&hi.to_le_bytes());
        b
    }

    fn run(words: &[(u64, u64)]) -> (Vec<Insn>, Vec<&'static str>) {
        let mut code = Vec::new();
        for &(lo, hi) in words {
            code.extend_from_slice(&s70(lo, hi));
        }
        let out = transcode(&code, 0, &|_, _| None);
        let insns = crate::decode::instructions(&out.code).map(|(_, w)| Insn::decode(w).expect("valid maxwell word")).collect();
        (insns, out.unsupported)
    }

    // Words below are real SM86 instructions from Ocarina of Time (NX2navi's shader-programs.bin)
    // and NVIDIA's own encodings quoted by CuAssembler (ULDC, CALL).

    #[test]
    fn alu_forms() {
        // IADD3 R53, R53, 0x1, RZ
        let (v, bad) = run(&[(0x0000000135357810, 0x000fe40007ffe0ff), (0x000000000000794d, 0x000fea0003800000)]);
        assert!(bad.is_empty(), "{bad:?}");
        assert_eq!(v[0].name(), "iadd3");
        assert_eq!((v[0].rd(), v[0].ra(), v[0].rc(), v[0].simm20()), (53, 53, 255, 1));
        // FFMA R81, R7, R84, 0.5 (form 2: the immediate is the addend, so it goes through a register)
        let (v, bad) = run(&[(0x3f00000007517423, 0x000fc80000000054)]);
        assert!(bad.is_empty(), "{bad:?}");
        assert_eq!((v[0].name(), v[0].imm32()), ("mov32i", 0x3f00_0000));
        assert_eq!((v[1].name(), v[1].rd(), v[1].ra(), v[1].rb(), v[1].rc()), ("ffma", 81, 7, 84, v[0].rd()));
        // MOV R6, R83
        let (v, _) = run(&[(0x0000005300067202, 0x000fe40000000f00)]);
        assert_eq!((v[0].name(), v[0].rd(), v[0].rb()), ("mov", 6, 83));
    }

    #[test]
    fn uniform_and_constants() {
        // ULDC.64 UR4, c[0x0][0x118]  ->  two MOVs from the constant buffer into R180/R181
        let (v, bad) = run(&[(0x0000460000047ab9, 0x0000000000000a00)]);
        assert!(bad.is_empty(), "{bad:?}");
        assert_eq!((v[0].name(), v[0].rd(), v[0].cbuf()), ("mov", UR_BASE + 4, (0, 0x118)));
        assert_eq!((v[1].name(), v[1].rd(), v[1].cbuf()), ("mov", UR_BASE + 5, (0, 0x11c)));
    }

    #[test]
    fn branches_are_relinked() {
        // 0x00: BRA 0x20 ; 0x10: NOP ; 0x20: EXIT
        // target = pc + 16 + 4 * offset: offset 4 -> 0x20; guard and condition PT
        let bra = 0x7947u64 | 4 << 34;
        let (v, bad) = run(&[(bra, 0x000fea0003800000), (0x7918, 0x000fc00000000000), (0x794d, 0x000fea0003800000)]);
        assert!(bad.is_empty(), "{bad:?}");
        assert_eq!(v[0].name(), "bra");
        // the NOP disappears; the branch lands on the EXIT
        assert_eq!(v[0].branch_target(8), 16);
        assert_eq!(v[1].name(), "exit");
    }

    #[test]
    fn plop3_tables() {
        // a & !b over P1, P2
        let lut = 0xf0 & !0xcc;
        let w = psetp_for(lut, [(1, false), (2, false), (7, false)]).unwrap();
        let i = Insn::decode(w.0).unwrap();
        assert_eq!(i.name(), "psetp");
        assert!(psetp_for(0x96, [(1, false), (2, false), (3, false)]).is_some()); // a ^ b ^ c
        assert_eq!(swap_lut_bc(0xcc), 0xaa);
    }
}
