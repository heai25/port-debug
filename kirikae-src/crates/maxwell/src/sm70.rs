//! SM70+ (Volta/Turing/Ampere — Switch 2 "GA10F") instruction decoder and
//! disassembler.
//!
//! Every instruction is 128 bits.  Field positions follow Mesa NAK's
//! `sm70_encode.rs` (MIT).  This module only decodes; translation to SPIR-V
//! is a later stage (see SWITCH2-PLAN.md).
//!
//! Common layout:
//!   0..12   opcode (ALU ops: 0..9 opcode, 9..12 operand form)
//!   12..15  guard predicate, 15 = negate (PT = 7)
//!   16..24  destination GPR (RZ = 255)
//!   24..32  src0 GPR            (abs 73, neg 72)
//!   32..64  src1: GPR 32..40 (abs 62, neg 63) | imm32 | cbuf | UR 32..38
//!   64..72  src2 GPR            (abs 74, neg 75)
//!   91      uniform/bindless flag
//!   105..126 scheduling (stall, barriers, yield, reuse)

pub const RZ: u8 = 255;
pub const URZ: u8 = 63;
pub const PT: u8 = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Insn {
    pub lo: u64,
    pub hi: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// dst, src0, src1, src2 using the ALU form field.
    Alu3,
    /// dst, src0, src1.
    Alu2,
    /// dst, src1 only (MOV, MUFU, conversions...).
    Alu1,
    /// predicate dst(s), src0, src1.
    SetP,
    Other,
}

/// 9-bit ALU opcodes (form in bits 9..12).  Bit 0x80 usually selects the
/// uniform-datapath variant (U-prefixed).
const ALU: &[(u16, &str, Kind)] = &[
    (0x002, "MOV", Kind::Alu1),
    (0x007, "SEL", Kind::Alu2),
    (0x008, "FSEL", Kind::Alu2),
    (0x009, "FMNMX", Kind::Alu2),
    (0x00a, "FSET", Kind::Alu2),
    (0x00b, "FSETP", Kind::SetP),
    (0x00c, "ISETP", Kind::SetP),
    (0x010, "IADD3", Kind::Alu3),
    (0x011, "LEA", Kind::Alu3),
    (0x012, "LOP3", Kind::Alu3),
    (0x013, "IABS", Kind::Alu1),
    (0x016, "PRMT", Kind::Alu3),
    (0x017, "IMNMX", Kind::Alu2),
    (0x019, "SHF", Kind::Alu3),
    (0x01a, "SGXT", Kind::Alu2),
    (0x01b, "BMSK", Kind::Alu2),
    (0x020, "FMUL", Kind::Alu2),
    (0x021, "FADD", Kind::Alu2),
    (0x023, "FFMA", Kind::Alu3),
    (0x024, "IMAD", Kind::Alu3),
    (0x025, "IMAD.WIDE", Kind::Alu3),
    (0x027, "IMAD.HI", Kind::Alu3),
    (0x026, "IDP4", Kind::Alu3),
    (0x028, "DMUL", Kind::Alu2),
    (0x029, "DADD", Kind::Alu2),
    (0x02a, "DSETP", Kind::SetP),
    (0x02b, "DFMA", Kind::Alu3),
    (0x030, "HADD2", Kind::Alu2),
    (0x031, "HFMA2", Kind::Alu3),
    (0x032, "HMUL2", Kind::Alu2),
    (0x033, "HSET2", Kind::Alu2),
    (0x034, "HSETP2", Kind::SetP),
    (0x03e, "F2FP", Kind::Alu2),
    (0x040, "HMNMX2", Kind::Alu2),
    (0x043, "F2IP", Kind::Alu2),
    (0x045, "I2FP", Kind::Alu2),
    (0x04d, "IABS", Kind::Alu1),
    (0x050, "FMNMX", Kind::Alu2),
    (0x052, "FSET", Kind::Alu2),
    (0x053, "FSETP", Kind::SetP),
    (0x054, "FADD", Kind::Alu2),
    (0x055, "FFMA", Kind::Alu3),
    (0x056, "FMUL", Kind::Alu2),
    (0x05a, "I2F", Kind::Alu1),
    (0x05b, "F2F", Kind::Alu1),
    (0x05d, "FRND", Kind::Alu1),
    (0x085, "UIMNMX", Kind::Alu2),
    (0x087, "USEL", Kind::Alu2),
    (0x08c, "UISETP", Kind::SetP),
    (0x090, "UIADD3", Kind::Alu3),
    (0x091, "ULEA", Kind::Alu3),
    (0x092, "ULOP3", Kind::Alu3),
    (0x096, "UPRMT", Kind::Alu3),
    (0x099, "USHF", Kind::Alu3),
    (0x09a, "USGXT", Kind::Alu2),
    (0x09b, "UBMSK", Kind::Alu2),
    (0x0a4, "UIMAD", Kind::Alu3),
    (0x0a5, "UIMAD.WIDE", Kind::Alu3),
    (0x0ba, "UF2FP", Kind::Alu2),
    (0x0bd, "UFLO", Kind::Alu1),
    (0x0be, "UBREV", Kind::Alu1),
    (0x0bf, "UPOPC", Kind::Alu1),
    (0x100, "FLO", Kind::Alu1),
    (0x101, "BREV", Kind::Alu1),
    (0x104, "F2F", Kind::Alu1),
    (0x105, "F2I", Kind::Alu1),
    (0x106, "I2F", Kind::Alu1),
    (0x107, "FRND", Kind::Alu1),
    (0x108, "MUFU", Kind::Alu1),
    (0x109, "POPC", Kind::Alu1),
    (0x110, "F2F.F64", Kind::Alu1),
    (0x111, "F2I.F64", Kind::Alu1),
    (0x112, "I2F.F64", Kind::Alu1),
    (0x113, "FRND.F64", Kind::Alu1),
    (0x124, "OUT", Kind::Alu2),
    (0x148, "WARPSYNC", Kind::Other),
    (0x15d, "NANOSLEEP", Kind::Other),
];

/// Full 12-bit opcodes (memory, texture, control flow, misc).
const FULL: &[(u16, &str)] = &[
    (0x237, "IMMA"),
    (0x23a, "MOVM"),
    (0x23c, "HMMA"),
    (0x2ca, "R2UR"),
    (0x31d, "BAR"),
    (0x321, "ALD"),
    (0x322, "AST"),
    (0x326, "IPA"),
    (0x355, "BCLEAR"),
    (0x356, "BMOV"),
    (0x361, "TEX.B"),
    (0x364, "TLD4.B"),
    (0x367, "TLD.B"),
    (0x36a, "TMML.B"),
    (0x36d, "TXD.B"),
    (0x370, "TXQ.B"),
    (0x381, "LDG"),
    (0x383, "LDL"),
    (0x384, "LDS.U"),
    (0x386, "STG"),
    (0x387, "STL"),
    (0x388, "STS.U"),
    (0x389, "SHFL"),
    (0x38c, "ATOMS"),
    (0x38d, "ATOMS.CAS"),
    (0x394, "SUATOM"),
    (0x396, "SUATOM.CAS"),
    (0x3a0, "SUATOM"),
    (0x3a1, "MATCH"),
    (0x3a8, "ATOMG"),
    (0x3a9, "ATOMG.CAS"),
    (0x3ad, "LDTRAM"),
    (0x3c2, "R2UR"),
    (0x3c4, "REDUX"),
    (0x526, "IPA.IDX"),
    (0x547, "BRA.U"),
    (0x593, "SUATOM.D"),
    (0x59f, "SURED.D"),
    (0x582, "LDC"),
    (0x589, "SHFL"),
    (0x7ac, "ULDC"),
    (0x803, "P2R"),
    (0x804, "R2P"),
    (0x805, "CS2R"),
    (0x806, "VOTE"),
    (0x81c, "PLOP3"),
    (0x822, "FSWZADD"),
    (0x83b, "LDSM"),
    (0x882, "UMOV"),
    (0x883, "UP2UR"),
    (0x886, "VOTEU"),
    (0x89c, "UPLOP3"),
    (0x8b8, "LDCG"),
    (0x918, "NOP"),
    (0x919, "S2R"),
    (0x91a, "DEPBAR"),
    (0x920, "AL2P"),
    (0x923, "ISBERD"),
    (0x925, "PIXLD"),
    (0x927, "ISBEWR"),
    (0x941, "BSYNC"),
    (0x942, "BREAK"),
    (0x944, "CALL"),
    (0x945, "BSSY"),
    (0x947, "BRA"),
    (0x949, "BRX"),
    (0x94d, "EXIT"),
    (0x950, "RET"),
    (0x958, "BRXU"),
    (0x95b, "KILL"),
    (0x981, "LDG"),
    (0x983, "LDL"),
    (0x984, "LDS"),
    (0x986, "STG"),
    (0x987, "STL"),
    (0x988, "STS"),
    (0x989, "SHFL"),
    (0x98c, "ATOMS"),
    (0x98e, "RED"),
    (0x98f, "CCTL"),
    (0x992, "MEMBAR"),
    (0x998, "SULD.P"),
    (0x99a, "SULD.D"),
    (0x99c, "SUST.P"),
    (0x99e, "SUST.D"),
    (0x9a3, "ATOMG"),
    (0x9a6, "ATOMG.CAS"),
    (0x9a8, "ATOMG"),
    (0x9ab, "ERRBAR"),
    (0x9ac, "LDCG"),
    (0x9c3, "S2UR"),
    (0xab9, "ULDC"),
    (0xabb, "ULDC.IDX"),
    (0xb1d, "BAR"),
    (0xb60, "TEX"),
    (0xb63, "TLD4"),
    (0xb66, "TLD"),
    (0xb69, "TMML"),
    (0xb6c, "TXD"),
    (0xb6f, "TXQ"),
    (0xb82, "LDC"),
    (0xb97, "SULD.P.BOUND"),
    (0xb9b, "SUST.P.BOUND"),
    (0xbac, "ULDC"),
    (0xc82, "UMOV"),
    (0xd61, "TEX.UB"),
    (0xd64, "TLD4.UB"),
    (0xd67, "TLD.UB"),
    (0xd6d, "TXD.UB"),
    (0xf60, "TEX.UB"),
    (0xf66, "TLD.UB"),
    (0xf69, "TMML.UB"),
    (0xf89, "SHFL"),
    (0xf8c, "ATOMS.POPC.INC"),
];

impl Insn {
    pub fn new(lo: u64, hi: u64) -> Insn {
        Insn { lo, hi }
    }

    pub fn from_bytes(b: &[u8]) -> Insn {
        let lo = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(b[8..16].try_into().unwrap());
        Insn { lo, hi }
    }

    /// Bits [lo, lo+n) of the 128-bit word (n <= 64).
    pub fn bits(&self, lo: u32, n: u32) -> u64 {
        let w = (self.hi as u128) << 64 | self.lo as u128;
        let m = if n == 64 { u64::MAX as u128 } else { (1u128 << n) - 1 };
        ((w >> lo) & m) as u64
    }

    pub fn bit(&self, b: u32) -> bool {
        self.bits(b, 1) == 1
    }

    pub fn opcode(&self) -> u16 {
        self.bits(0, 12) as u16
    }

    pub fn form(&self) -> u8 {
        self.bits(9, 3) as u8
    }

    pub fn guard(&self) -> (u8, bool) {
        (self.bits(12, 3) as u8, self.bit(15))
    }

    pub fn rd(&self) -> u8 {
        self.bits(16, 8) as u8
    }
    pub fn ra(&self) -> u8 {
        self.bits(24, 8) as u8
    }
    pub fn rb(&self) -> u8 {
        self.bits(32, 8) as u8
    }
    pub fn rc(&self) -> u8 {
        self.bits(64, 8) as u8
    }
    pub fn imm32(&self) -> u32 {
        self.bits(32, 32) as u32
    }
    /// Constant buffer operand in the src1 slot: (index, byte offset).
    pub fn cbuf(&self) -> (u8, u32) {
        (self.bits(54, 5) as u8, self.bits(38, 16) as u32)
    }
    pub fn uniform(&self) -> bool {
        self.bit(91)
    }

    /// Stall cycles, write barrier, read barrier, wait mask, yield, reuse.
    pub fn sched(&self) -> (u8, u8, u8, u8, bool, u8) {
        (
            self.bits(105, 4) as u8,
            self.bits(110, 3) as u8,
            self.bits(113, 3) as u8,
            self.bits(116, 6) as u8,
            self.bit(109),
            self.bits(122, 4) as u8,
        )
    }

    /// Relative branch target (byte address) for BRA/BSSY/BREAK-style
    /// instructions at `pc`.
    pub fn branch_target(&self, pc: u64) -> u64 {
        let raw = self.bits(34, 48);
        let off = ((raw << 16) as i64) >> 16;
        (pc as i64 + 16 + off * 4) as u64
    }

    fn alu(&self) -> Option<&'static (u16, &'static str, Kind)> {
        let f = self.form();
        if !matches!(f, 1..=7) {
            return None;
        }
        let op = self.bits(0, 9) as u16;
        ALU.iter().find(|e| e.0 == op)
    }

    fn full(&self) -> Option<&'static str> {
        let op = self.opcode();
        FULL.iter().find(|e| e.0 == op).map(|e| e.1)
    }

    pub fn name(&self) -> &'static str {
        // Exact 12-bit matches win (they include fixed form bits).
        if let Some(n) = self.full() {
            return n;
        }
        self.alu().map(|e| e.1).unwrap_or("???")
    }

    pub fn kind(&self) -> Kind {
        if self.full().is_some() {
            return Kind::Other;
        }
        self.alu().map(|e| e.2).unwrap_or(Kind::Other)
    }

    pub fn known(&self) -> bool {
        self.name() != "???"
    }
}

fn reg(r: u8) -> String {
    if r == RZ { "RZ".into() } else { format!("R{r}") }
}
fn ureg(r: u8) -> String {
    if r == URZ { "URZ".into() } else { format!("UR{r}") }
}
fn pred(p: u8, n: bool) -> String {
    let s = if p == PT { "PT".to_string() } else { format!("P{p}") };
    if n { format!("!{s}") } else { s }
}
fn modr(s: String, abs: bool, neg: bool) -> String {
    let s = if abs { format!("|{s}|") } else { s };
    if neg { format!("-{s}") } else { s }
}

impl Insn {
    fn src1_text(&self) -> (String, String) {
        // Returns (src1, src2) honouring the ALU form.
        let r2 = || modr(reg(self.rc()), self.bit(74), self.bit(75));
        let r64 = || modr(reg(self.rc()), self.bit(74), self.bit(75));
        let slot = || match self.form() {
            2 | 4 => format!("{:#x}", self.imm32()),
            3 | 5 => {
                let (i, o) = self.cbuf();
                if self.uniform() {
                    modr(format!("cx[{}][{o:#x}]", ureg(self.bits(32, 6) as u8)), self.bit(62), self.bit(63))
                } else {
                    modr(format!("c[{i:#x}][{o:#x}]"), self.bit(62), self.bit(63))
                }
            }
            6 | 7 => modr(ureg(self.bits(32, 6) as u8), self.bit(62), self.bit(63)),
            _ => modr(reg(self.rb()), self.bit(62), self.bit(63)),
        };
        match self.form() {
            2 | 3 | 7 => (r64(), slot()),
            _ => (slot(), r2()),
        }
    }

    /// One-line disassembly of the instruction at byte address `pc`.
    pub fn disasm(&self, pc: u64) -> String {
        let (g, gn) = self.guard();
        let mut s = String::new();
        if !(g == PT && !gn) {
            s.push_str(&format!("@{} ", pred(g, gn)));
        }
        let name = self.name();
        s.push_str(name);
        let src0 = || modr(reg(self.ra()), self.bit(73), self.bit(72));
        let ops: Vec<String> = match self.kind() {
            Kind::Alu3 => {
                let (a, b) = self.src1_text();
                let mut v = vec![reg(self.rd()), src0(), a, b];
                if name.ends_with("LOP3") {
                    v.push(format!("{:#04x}", self.bits(72, 8)));
                }
                v
            }
            Kind::Alu2 => {
                let (a, _) = self.src1_text();
                vec![reg(self.rd()), src0(), a]
            }
            Kind::Alu1 => {
                let (a, _) = self.src1_text();
                vec![reg(self.rd()), a]
            }
            Kind::SetP => {
                let (a, _) = self.src1_text();
                vec![
                    pred(self.bits(81, 3) as u8, false),
                    pred(self.bits(84, 3) as u8, false),
                    src0(),
                    a,
                    pred(self.bits(87, 3) as u8, self.bit(90)),
                ]
            }
            Kind::Other => self.other_ops(pc),
        };
        if !ops.is_empty() {
            s.push(' ');
            s.push_str(&ops.join(", "));
        }
        s
    }

    fn other_ops(&self, pc: u64) -> Vec<String> {
        let rd = reg(self.rd());
        let ra = reg(self.ra());
        match self.opcode() {
            0x947 | 0x547 | 0x945 | 0x942 => vec![format!("{:#x}", self.branch_target(pc))],
            0x941 | 0x94d | 0x918 | 0x95b | 0x992 => vec![],
            0x919 => vec![rd, format!("SR{:#x}", self.bits(72, 8))],
            0x9c3 => vec![ureg(self.bits(16, 6) as u8), format!("SR{:#x}", self.bits(72, 8))],
            0x805 => vec![rd, format!("SR{:#x}", self.bits(72, 8))],
            0xb82 => {
                let (i, o) = self.cbuf();
                vec![rd, format!("c[{i:#x}][{ra}+{o:#x}]")]
            }
            0xab9 | 0xbac => {
                let (i, o) = self.cbuf();
                vec![ureg(self.bits(16, 6) as u8), format!("c[{i:#x}][{o:#x}]")]
            }
            0x2ca | 0x3c2 => vec![ureg(self.bits(16, 6) as u8), ra],
            // UMOV: the destination is a uniform register
            0x882 => vec![ureg(self.bits(16, 6) as u8), format!("{:#x}", self.imm32())],
            0xc82 => vec![ureg(self.bits(16, 6) as u8), ureg(self.bits(32, 6) as u8)],
            0x944 | 0x949 | 0x958 | 0x950 | 0x91a | 0x9ab => if matches!(self.opcode(), 0x944) { vec![format!("{:#x}", self.branch_target(pc))] } else { vec![] },
            0x321 => vec![rd, format!("a[{}+{:#x}]", ra, self.bits(40, 10)), format!("x{}", self.bits(74, 2) + 1)],
            0x322 => vec![format!("a[{}+{:#x}]", ra, self.bits(40, 10)), reg(self.rb()), format!("x{}", self.bits(74, 2) + 1)],
            0x326 => vec![rd, format!("a[{:#x}]", self.bits(64, 8) << 2), reg(self.rb())],
            0x981 | 0x983 | 0x984 | 0x381 | 0x383 | 0x384 => {
                vec![rd, format!("[{}+{:#x}]", ra, self.bits(40, 24))]
            }
            0x986 | 0x987 | 0x988 | 0x386 | 0x387 | 0x388 => {
                vec![format!("[{}+{:#x}]", ra, self.bits(40, 24)), reg(self.rb())]
            }
            0xb60 | 0xb63 | 0xb66 | 0xb69 | 0xb6c | 0xb6f => vec![
                rd,
                reg(self.rc()),
                ra,
                reg(self.rb()),
                format!("c[{:#x}][{:#x}]", self.bits(54, 5), self.bits(40, 14) * 4),
                format!("dim{} mask{:#x}", self.bits(61, 3), self.bits(72, 4)),
            ],
            0x361 | 0x364 | 0x367 | 0x36a | 0x36d | 0x370 | 0xd61 | 0xd64 | 0xd67 | 0xd6d => vec![
                rd,
                reg(self.rc()),
                ra,
                reg(self.rb()),
                format!("dim{} mask{:#x}", self.bits(61, 3), self.bits(72, 4)),
            ],
            0x998 | 0x99a => vec![rd, format!("[{ra}]"), reg(self.rc())],
            0x99c | 0x99e => vec![format!("[{ra}]"), reg(self.rb()), reg(self.rc())],
            _ => vec![format!("<{:#018x}_{:016x}>", self.hi, self.lo)],
        }
    }
}

/// Disassemble a raw SM70+ code blob (without shader header).
pub fn disasm_all(code: &[u8], base: u64) -> String {
    let mut out = String::new();
    for (i, c) in code.chunks_exact(16).enumerate() {
        let pc = base + i as u64 * 16;
        let ins = Insn::from_bytes(c);
        out.push_str(&format!("{pc:#06x}: {}\n", ins.disasm(pc)));
        if ins.opcode() == 0x94d && !ins.guard().1 && ins.guard().0 == PT {
            // Unconditional EXIT followed by a self-branch marks the end.
            let next = code.get((i + 1) * 16..(i + 2) * 16);
            if let Some(n) = next {
                let n = Insn::from_bytes(n);
                if n.opcode() == 0x947 && n.branch_target(pc + 16) == pc + 16 {
                    out.push_str(&format!("{:#06x}: BRA self (end)\n", pc + 16));
                    break;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc(fields: &[(u32, u32, u64)]) -> Insn {
        let mut w: u128 = 0;
        for &(lo, n, v) in fields {
            w |= ((v as u128) & ((1u128 << n) - 1)) << lo;
        }
        Insn::new(w as u64, (w >> 64) as u64)
    }

    #[test]
    fn ffma_cbuf() {
        // FFMA R1, R2, c[0x3][0x10], R4  (form 5)
        let i = enc(&[(0, 9, 0x023), (9, 3, 5), (12, 3, 7), (16, 8, 1), (24, 8, 2), (38, 16, 0x10), (54, 5, 3), (64, 8, 4)]);
        assert_eq!(i.disasm(0), "FFMA R1, R2, c[0x3][0x10], R4");
    }

    #[test]
    fn iadd3_imm_guarded() {
        let i = enc(&[(0, 9, 0x010), (9, 3, 4), (12, 3, 0), (15, 1, 1), (16, 8, 5), (24, 8, 6), (32, 32, 0x40), (64, 8, 255)]);
        assert_eq!(i.disasm(0), "@!P0 IADD3 R5, R6, 0x40, RZ");
    }

    #[test]
    fn exit_and_bra() {
        let e = enc(&[(0, 12, 0x94d), (12, 3, 7)]);
        assert_eq!(e.disasm(0), "EXIT");
        // BRA to itself at pc 0x10: offset = -4 words
        let b = enc(&[(0, 12, 0x947), (12, 3, 7), (34, 48, (-4i64) as u64)]);
        assert_eq!(b.branch_target(0x10), 0x10);
    }

    #[test]
    fn names_checked_against_nx2navi() {
        let name = |op: u64| enc(&[(0, 12, op)]).name();
        assert_eq!(name(0x381), "LDG");
        assert_eq!(name(0x386), "STG");
        assert_eq!(name(0xc82), "UMOV");
        assert_eq!(name(0x882), "UMOV");
        assert_eq!(name(0x944), "CALL");
        assert_eq!(name(0x208), "FSEL");
        assert_eq!(enc(&[(0, 12, 0xc82), (12, 3, 7), (16, 6, 3), (32, 6, 5)]).disasm(0), "UMOV UR3, UR5");
    }

    #[test]
    fn isetp() {
        let i = enc(&[(0, 9, 0x00c), (9, 3, 1), (12, 3, 7), (24, 8, 1), (32, 8, 2), (81, 3, 0), (84, 3, 7), (87, 3, 7)]);
        assert_eq!(i.disasm(0), "ISETP P0, PT, R1, R2, PT");
    }
}
