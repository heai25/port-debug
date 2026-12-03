//! Macro processor of Turing and later 3D engines (Switch 2's Ampere GPU), the "MME64" ISA.
//!
//! Each instruction is three words (96 bits) holding two ALU operations, two 16-bit immediates and two
//! method outputs, all under one 4-way predicate. Encoding and behaviour follow Mesa's NVK
//! documentation of the ISA (src/nouveau/mme/mme_tu104.{h,c}, mme_tu104_sim.c, MIT, Copyright 2022
//! Collabora Ltd.); this is an independent implementation in Rust.

use super::mme::{Error, Host};

const STEP_LIMIT: usize = 1 << 20;
/// Set by the caller to print every executed instruction of the next run (debugging).
pub static TRACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Instructions the macro RAM holds (Mesa: the start-address and branch range is below 0x1000).
pub const INSTRUCTIONS: usize = 0x1000;
/// Words of the MME data RAM (DREAD / DWRITE).
pub const DRAM_WORDS: usize = 0xc00;

// register numbers (5 bits)
#[cfg_attr(not(test), allow(dead_code))] // register 24 reads as zero; only the tests name it
const ZERO: u32 = 24;
const IMM: u32 = 25;
const IMMPAIR: u32 = 26;
const IMM32: u32 = 27;
const LOAD0: u32 = 28;
const LOAD1: u32 = 29;

// ALU operations (5 bits)
mod op {
    pub const ADD: u32 = 0;
    pub const ADDC: u32 = 1;
    pub const SUB: u32 = 2;
    pub const SUBB: u32 = 3;
    pub const MUL: u32 = 4;
    pub const MULH: u32 = 5;
    pub const MULU: u32 = 6;
    pub const EXTENDED: u32 = 7;
    pub const CLZ: u32 = 8;
    pub const SLL: u32 = 9;
    pub const SRL: u32 = 10;
    pub const SRA: u32 = 11;
    pub const AND: u32 = 12;
    pub const NAND: u32 = 13;
    pub const OR: u32 = 14;
    pub const XOR: u32 = 15;
    pub const MERGE: u32 = 16;
    pub const SLT: u32 = 17;
    pub const SLTU: u32 = 18;
    pub const SLE: u32 = 19;
    pub const SLEU: u32 = 20;
    pub const SEQ: u32 = 21;
    pub const STATE: u32 = 22;
    pub const LOOP: u32 = 23;
    pub const JAL: u32 = 24;
    pub const BLT: u32 = 25;
    pub const BLTU: u32 = 26;
    pub const BLE: u32 = 27;
    pub const BLEU: u32 = 28;
    pub const BEQ: u32 = 29;
    pub const DREAD: u32 = 30;
    pub const DWRITE: u32 = 31;
}

// output sources (3 bits for the method, 4 for the data)
const OUT_NONE: u32 = 0;
const OUT_ALU0: u32 = 1;
const OUT_ALU1: u32 = 2;
const OUT_LOAD0: u32 = 3;
const OUT_LOAD1: u32 = 4;
const OUT_IMM0: u32 = 5;
const OUT_IMM1: u32 = 6;
const OUT_IMMHIGH0: u32 = 8;
const OUT_IMMHIGH1: u32 = 9;
const OUT_IMM32: u32 = 10;

/// Per-predicate-mode pattern for (alu0, alu1, out0, out1): U always runs; otherwise the slot runs
/// when the letter does not match the predicate register's truth (Mesa's sim, checked on hardware).
const PRED: [&[u8; 4]; 16] = [
    b"UUUU", b"TTTT", b"FFFF", b"TTUU", b"FFUU", b"TFUU", b"TUUU", b"FUUU", b"UUTT", b"UUTF", b"UUTU", b"UUFT", b"UUFF", b"UUFU",
    b"UUUT", b"UUUF",
];

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Alu {
    pub op: u32,
    pub dst: u32,
    pub src: [u32; 2],
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Inst {
    pub end_next: bool,
    pub pred_mode: u32,
    pub pred: u32,
    pub imm: [u16; 2],
    pub alu: [Alu; 2],
    /// (method source, data source) per output
    pub out: [(u32, u32); 2],
}

fn bits(b: &[u32; 3], lo: u32, hi: u32) -> u32 {
    let v = (b[0] as u128) | (b[1] as u128) << 32 | (b[2] as u128) << 64;
    ((v >> lo) & ((1u128 << (hi - lo + 1)) - 1)) as u32
}

/// Decodes one instruction from its three words as stored in macro RAM (the words are reversed).
pub fn decode(w: &[u32]) -> Inst {
    let b = [w[2], w[1], w[0]];
    Inst {
        end_next: bits(&b, 0, 0) != 0,
        pred_mode: bits(&b, 1, 4),
        pred: bits(&b, 5, 9),
        alu: [
            Alu { op: bits(&b, 10, 14), dst: bits(&b, 15, 19), src: [bits(&b, 20, 24), bits(&b, 25, 29)] },
            Alu { op: bits(&b, 46, 50), dst: bits(&b, 51, 55), src: [bits(&b, 56, 60), bits(&b, 61, 65)] },
        ],
        imm: [bits(&b, 30, 45) as u16, bits(&b, 66, 81) as u16],
        out: [(bits(&b, 82, 84), bits(&b, 85, 88)), (bits(&b, 89, 91), bits(&b, 92, 95))],
    }
}

/// Encodes an instruction (for tests and tools).
pub fn encode(i: &Inst) -> [u32; 3] {
    let mut v: u128 = 0;
    let mut put = |lo: u32, hi: u32, x: u32| v |= ((x as u128) & ((1u128 << (hi - lo + 1)) - 1)) << lo;
    put(0, 0, i.end_next as u32);
    put(1, 4, i.pred_mode);
    put(5, 9, i.pred);
    put(10, 14, i.alu[0].op);
    put(15, 19, i.alu[0].dst);
    put(20, 24, i.alu[0].src[0]);
    put(25, 29, i.alu[0].src[1]);
    put(30, 45, i.imm[0] as u32);
    put(46, 50, i.alu[1].op);
    put(51, 55, i.alu[1].dst);
    put(56, 60, i.alu[1].src[0]);
    put(61, 65, i.alu[1].src[1]);
    put(66, 81, i.imm[1] as u32);
    put(82, 84, i.out[0].0);
    put(85, 88, i.out[0].1);
    put(89, 91, i.out[1].0);
    put(92, 95, i.out[1].1);
    [(v >> 64) as u32, (v >> 32) as u32, v as u32]
}

struct Machine<'a, H: Host> {
    regs: [u32; 24],
    load: [u32; 2],
    method: u32,
    inc: u32,
    alu_res: [u32; 2],
    carry: u32,
    ip: usize,
    next_ip: usize,
    stop: bool,
    loop_count: u32,
    loop_start: usize,
    loop_end: usize,
    params: std::slice::Iter<'a, u32>,
    host: &'a mut H,
    dram: &'a mut [u32],
}

impl<H: Host> Machine<'_, H> {
    fn reg(&self, i: &Inst, slot: usize, r: u32) -> u32 {
        match r {
            0..=23 => self.regs[r as usize],
            IMM => i.imm[slot] as i16 as i32 as u32,
            IMMPAIR => i.imm[1 - slot] as i16 as i32 as u32,
            IMM32 => (i.imm[0] as u32) << 16 | i.imm[1] as u32,
            LOAD0 => self.load[0],
            LOAD1 => self.load[1],
            _ => 0,
        }
    }

    fn set(&mut self, r: u32, v: u32) {
        if r < 24 {
            self.regs[r as usize] = v;
        }
    }

    fn cond(op: u32, x: u32, y: u32) -> bool {
        match op {
            op::BLT | op::SLT => (x as i32) < (y as i32),
            op::BLTU | op::SLTU => x < y,
            op::BLE | op::SLE => (x as i32) <= (y as i32),
            op::BLEU | op::SLEU => x <= y,
            _ => x == y,
        }
    }

    fn alu(&mut self, i: &Inst, slot: usize) -> Result<(), Error> {
        let a = i.alu[slot];
        let x = self.reg(i, slot, a.src[0]);
        let y = self.reg(i, slot, a.src[1]);
        let imm = i.imm[slot];
        let res = match a.op {
            op::ADD => {
                let r = x.wrapping_add(y);
                self.carry = (r < x) as u32;
                r
            }
            op::ADDC => x.wrapping_add(y).wrapping_add(self.carry),
            op::SUB => {
                let r = x.wrapping_sub(y);
                self.carry = (r > x) as u32;
                r
            }
            op::SUBB => x.wrapping_sub(y).wrapping_sub(self.carry),
            op::MUL => {
                let p = (x as i32 as i64 as u64).wrapping_mul(y as i32 as i64 as u64);
                self.carry = (p >> 32) as u32;
                p as u32
            }
            op::MULH => self.carry,
            op::MULU => {
                let p = x as u64 * y as u64;
                self.carry = (p >> 32) as u32;
                p as u32
            }
            // The one known use is a barrier for READ_FIFOED (x = 0x1000, y = 1); nothing to wait for here.
            op::EXTENDED => 0,
            op::CLZ => x.leading_zeros(),
            op::SLL => x << (y & 31),
            op::SRL => x >> (y & 31),
            op::SRA => ((x as i32) >> (y & 31)) as u32,
            op::AND => x & y,
            op::NAND => !(x & y),
            op::OR => x | y,
            op::XOR => x ^ y,
            op::MERGE => {
                let (dst_pos, n, src_pos) = ((imm as u32 >> 10) & 0x3f, (imm as u32 >> 5) & 0x1f, imm as u32 & 0x1f);
                let mask = ((1u64 << n) - 1) as u32;
                let shifted = |v: u32, s: u32| if s >= 32 { 0 } else { v << s };
                (x & !shifted(mask, dst_pos)) | shifted((y >> src_pos) & mask, dst_pos)
            }
            op::SLT | op::SLTU | op::SLE | op::SLEU | op::SEQ => {
                if Self::cond(a.op, x, y) {
                    !0
                } else {
                    0
                }
            }
            // reads the engine's method state; the index is in words
            op::STATE => self.host.read(x.wrapping_add(y) & 0xffff),
            op::LOOP => {
                self.loop_count = x.max(1) - 1;
                self.loop_start = self.ip;
                self.loop_end = self.ip + (imm as usize).saturating_sub(1);
                0
            }
            op::JAL => {
                self.next_ip = self.ip + (imm & 0x7fff) as usize;
                0
            }
            op::BLT | op::BLTU | op::BLE | op::BLEU | op::BEQ => {
                let expect = imm & 0x8000 != 0;
                if Self::cond(a.op, x, y) == expect {
                    // 13-bit signed offset; 0xf000 (as 16 bits) ends the macro
                    let off = ((imm as i32) << 19) >> 19;
                    if off as u16 == 0xf000 {
                        self.stop = true;
                    } else {
                        let t = self.ip as i64 + off as i64;
                        if !(0..INSTRUCTIONS as i64).contains(&t) {
                            return Err(Error::OutOfBounds(t.max(0) as usize));
                        }
                        self.next_ip = t as usize;
                    }
                }
                0
            }
            op::DREAD => self.dram.get(x as usize).copied().unwrap_or(0),
            op::DWRITE => {
                if let Some(d) = self.dram.get_mut(x as usize) {
                    *d = y;
                }
                0
            }
            _ => unreachable!(),
        };
        self.alu_res[slot] = res;
        self.set(a.dst, res);
        Ok(())
    }

    fn source(&self, i: &Inst, s: u32) -> u32 {
        match s {
            OUT_ALU0 => self.alu_res[0],
            OUT_ALU1 => self.alu_res[1],
            OUT_LOAD0 => self.load[0],
            OUT_LOAD1 => self.load[1],
            OUT_IMM0 => i.imm[0] as u32,
            OUT_IMM1 => i.imm[1] as u32,
            OUT_IMMHIGH0 => i.imm[0] as u32 >> 12,
            OUT_IMMHIGH1 => i.imm[1] as u32 >> 12,
            OUT_IMM32 => (i.imm[0] as u32) << 16 | i.imm[1] as u32,
            _ => 0,
        }
    }

    fn out(&mut self, i: &Inst, slot: usize) {
        let (m, d) = i.out[slot];
        if m != OUT_NONE {
            let v = self.source(i, m);
            self.method = v & 0xfff;
            self.inc = (v >> 12) & 0xf;
        }
        if d != OUT_NONE {
            let v = self.source(i, d);
            if TRACE.load(std::sync::atomic::Ordering::Relaxed) {
                eprintln!("mme:     write {:#x} = {v:#x}", self.method);
            }
            self.host.write(self.method, v);
            self.method = (self.method + self.inc) & 0xffff;
        }
    }
}

fn uses_reg(i: &Inst, r: u32) -> bool {
    i.pred == r || i.alu.iter().any(|a| a.src[0] == r || a.src[1] == r)
}

fn uses_out(i: &Inst, s: u32) -> bool {
    i.out.iter().any(|o| o.0 == s || o.1 == s)
}

/// Runs the macro whose first instruction starts at word `start` of `code` (the start address
/// register counts words, three per instruction), with its parameters and the persistent data RAM.
pub fn run(code: &[u32], start: usize, params: &[u32], host: &mut impl Host, dram: &mut [u32]) -> Result<(), Error> {
    let base = start;
    let fetch = |ip: usize| -> Result<Inst, Error> {
        let at = base + ip * 3;
        code.get(at..at + 3).map(decode).ok_or(Error::OutOfBounds(at))
    };
    let mut m = Machine {
        regs: [0; 24],
        load: [0; 2],
        method: 0,
        inc: 0,
        alu_res: [0; 2],
        carry: 0,
        ip: 0,
        next_ip: 0,
        stop: false,
        loop_count: 0,
        loop_start: 0,
        loop_end: 0,
        params: params.iter(),
        host,
        dram,
    };
    let mut end_next = false;
    for _ in 0..STEP_LIMIT {
        let i = fetch(m.ip)?;
        m.next_ip = m.ip + 1;
        if uses_reg(&i, LOAD0) || uses_out(&i, OUT_LOAD0) {
            m.load[0] = m.params.next().copied().unwrap_or(0);
        }
        if uses_reg(&i, LOAD1) || uses_out(&i, OUT_LOAD1) {
            m.load[1] = m.params.next().copied().unwrap_or(0);
        }
        let run = if i.pred_mode == 0 {
            [true; 4]
        } else {
            let truth = if m.reg(&i, 0, i.pred) != 0 { b'T' } else { b'F' };
            let p = PRED[i.pred_mode as usize];
            [p[0] != truth, p[1] != truth, p[2] != truth, p[3] != truth]
        };
        if TRACE.load(std::sync::atomic::Ordering::Relaxed) {
            eprintln!("mme: {:3x} run {:?} load {:x?} r {:x?}", m.ip, run, m.load, &m.regs[..12]);
        }
        if run[0] {
            m.alu(&i, 0)?;
        }
        if run[1] {
            m.alu(&i, 1)?;
        }
        if run[2] {
            m.out(&i, 0);
        }
        if run[3] {
            m.out(&i, 1);
        }
        if end_next || m.stop {
            return Ok(());
        }
        end_next = i.end_next;
        if m.loop_count > 0 && m.ip == m.loop_end {
            m.loop_count -= 1;
            m.next_ip = m.loop_start + 1;
        }
        m.ip = m.next_ip;
    }
    Err(Error::TooLong)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Log {
        writes: Vec<(u32, u32)>,
        state: std::collections::HashMap<u32, u32>,
    }

    impl Host for Log {
        fn write(&mut self, method: u32, value: u32) {
            self.writes.push((method, value));
        }
        fn read(&mut self, method: u32) -> u32 {
            self.state.get(&method).copied().unwrap_or(0)
        }
    }

    fn alu(op: u32, dst: u32, a: u32, b: u32) -> Alu {
        Alu { op, dst, src: [a, b] }
    }

    fn nop() -> Alu {
        alu(op::ADD, ZERO, ZERO, ZERO)
    }

    fn program(insts: &[Inst]) -> Vec<u32> {
        insts.iter().flat_map(encode).collect()
    }

    fn exec(insts: &[Inst], params: &[u32], log: &mut Log) {
        let code = program(insts);
        let mut dram = vec![0; DRAM_WORDS];
        run(&code, 0, params, log, &mut dram).unwrap();
    }

    #[test]
    fn decode_inverts_encode() {
        let i = Inst {
            end_next: true,
            pred_mode: 5,
            pred: 3,
            imm: [0x1234, 0xfedc],
            alu: [alu(op::MERGE, 7, LOAD0, IMM), alu(op::BEQ, ZERO, 2, ZERO)],
            out: [(OUT_IMM0, OUT_ALU1), (OUT_IMM1, OUT_IMM32)],
        };
        assert_eq!(decode(&encode(&i)), i);
    }

    #[test]
    fn parameters_go_to_consecutive_methods() {
        // method = imm0 (0x100, increment 1); emit LOAD0, then LOAD0 again in the end slot
        let first = Inst { imm: [0x1100, 0], alu: [nop(), nop()], out: [(OUT_IMM0, OUT_LOAD0), (OUT_NONE, OUT_NONE)], ..Default::default() };
        let second = Inst { end_next: true, alu: [nop(), nop()], out: [(OUT_NONE, OUT_LOAD0), (OUT_NONE, OUT_NONE)], ..Default::default() };
        let last = Inst { alu: [nop(), nop()], ..Default::default() };
        let mut log = Log::default();
        exec(&[first, second, last], &[7, 9], &mut log);
        assert_eq!(log.writes, vec![(0x100, 7), (0x101, 9)]);
    }

    #[test]
    fn add_with_carry_and_state_read() {
        let mut log = Log::default();
        log.state.insert(0x45, 3);
        // r0 = 0xffffffff + 2 (carry), r1 = 1 + 0 + carry; r2 = state(0x40 + 5)
        let a = Inst {
            imm: [2, 1],
            alu: [alu(op::ADD, 0, LOAD0, IMM), alu(op::ADDC, 1, IMM, ZERO)],
            ..Default::default()
        };
        let b = Inst { imm: [0x40, 5], alu: [alu(op::STATE, 2, IMM, IMMPAIR), nop()], ..Default::default() };
        let c = Inst {
            end_next: true,
            imm: [0x200 | 0x1000, 0],
            alu: [alu(op::ADD, 3, 1, 2), nop()],
            out: [(OUT_IMM0, OUT_ALU0), (OUT_NONE, OUT_NONE)],
            ..Default::default()
        };
        let d = Inst { alu: [nop(), nop()], out: [(OUT_NONE, OUT_LOAD0), (OUT_NONE, OUT_NONE)], ..Default::default() };
        exec(&[a, b, c, d], &[0xffff_ffff, 0x55], &mut log);
        // r1 = 2, r2 = 3 -> 5 to 0x200; then the delay-slot instruction emits the next parameter to 0x201
        assert_eq!(log.writes, vec![(0x200, 5), (0x201, 0x55)]);
    }

    #[test]
    fn loop_runs_its_body_n_times() {
        // LOOP over 2 instructions, count from the first parameter; the body emits imm1 to 0x10.
        let l = Inst { imm: [2, 0], alu: [alu(op::LOOP, ZERO, LOAD0, ZERO), nop()], ..Default::default() };
        let body = Inst { imm: [0x10, 0x77], alu: [nop(), nop()], out: [(OUT_IMM0, OUT_IMM1), (OUT_NONE, OUT_NONE)], ..Default::default() };
        let end = Inst { end_next: true, alu: [nop(), nop()], ..Default::default() };
        let tail = Inst { alu: [nop(), nop()], ..Default::default() };
        let mut log = Log::default();
        exec(&[l, body, end, tail], &[3], &mut log);
        assert_eq!(log.writes, vec![(0x10, 0x77); 3]);
    }

    #[test]
    fn branch_and_predicates() {
        // r0 = param; BEQ r0, 0 (expect true) -> skip the next instruction
        let a = Inst { alu: [alu(op::ADD, 0, LOAD0, ZERO), nop()], ..Default::default() };
        let b = Inst { imm: [0x8000 | 2, 0], alu: [alu(op::BEQ, ZERO, 0, ZERO), nop()], ..Default::default() };
        let skipped = Inst { imm: [0x10, 1], alu: [nop(), nop()], out: [(OUT_IMM0, OUT_IMM1), (OUT_NONE, OUT_NONE)], ..Default::default() };
        // pred mode UUFF on r0 (= 0, so "F" matches and the outputs are skipped... per the sim's rule,
        // a slot runs when its letter differs from the truth): r0 == 0 -> truth F -> F slots skipped.
        let c = Inst {
            pred_mode: 12,
            pred: 0,
            imm: [0x20, 2],
            alu: [nop(), nop()],
            out: [(OUT_IMM0, OUT_IMM1), (OUT_NONE, OUT_NONE)],
            ..Default::default()
        };
        // UUTT: T differs from F -> runs
        let d = Inst {
            end_next: true,
            pred_mode: 8,
            pred: 0,
            imm: [0x30, 3],
            alu: [nop(), nop()],
            out: [(OUT_IMM0, OUT_IMM1), (OUT_NONE, OUT_NONE)],
            ..Default::default()
        };
        let e = Inst { alu: [nop(), nop()], ..Default::default() };
        let mut log = Log::default();
        exec(&[a, b, skipped, c, d, e], &[0], &mut log);
        assert_eq!(log.writes, vec![(0x30, 3)]);
    }
}
