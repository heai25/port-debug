/// A single 128-bit NVIDIA Ampere (SM86/SM87) SASS instruction word.
#[derive(Clone, Copy, Debug)]
pub struct AmpereWord {
    pub lo: u64, // Bits [63:0]: opcode, destination reg, src0, predicate
    pub hi: u64, // Bits [127:64]: src1, src2, modifiers, 23-bit stall/yield control
}

impl AmpereWord {
    pub fn from_bytes(chunk: &[u8; 16]) -> Self {
        let lo = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        Self { lo, hi }
    }

    /// Bits [11:0] hold the primary 12-bit Ampere opcode.
    #[inline]
    pub fn opcode(&self) -> u16 {
        (self.lo & 0x0FFF) as u16
    }

    /// Bits [15:12] hold the guard predicate (@P0..@P6, @PT = 7) and negation bit.
    #[inline]
    pub fn predicate(&self) -> (u8, bool) {
        let pred = ((self.lo >> 12) & 0x7) as u8;
        let negated = ((self.lo >> 15) & 0x1) != 0;
        (pred, negated)
    }

    /// Bits [23:16] hold the 8-bit destination register (R0..R254, RZ = 255).
    #[inline]
    pub fn dst_reg(&self) -> u8 {
        ((self.lo >> 16) & 0xFF) as u8
    }

    /// Bits [31:24] hold the 8-bit first source register (Ra).
    #[inline]
    pub fn src_a(&self) -> u8 {
        ((self.lo >> 24) & 0xFF) as u8
    }

    /// Bits [63:32] hold either Rb + modifiers or a 32-bit immediate / constant offset.
    #[inline]
    pub fn src_b_imm32(&self) -> u32 {
        (self.lo >> 32) as u32
    }

    /// Upper bits [127:105] hold the 23-bit hardware dependency & stall control code.
    #[inline]
    pub fn control_bits(&self) -> u32 {
        (self.hi >> 41) as u32
    }
}

/// High-level IR operations ready for SPIR-V emission or Maxwell re-encoding.
#[derive(Debug)]
pub enum ShaderIrOp {
    MovReg { pred: u8, dst: u8, src: u8 },
    LoadConst { pred: u8, dst: u8, bank: u8, offset: u32 },
    Fadd { pred: u8, dst: u8, a: u8, b: u8 },
    Ffma { pred: u8, dst: u8, a: u8, b: u8, c: u8 },
    Imad { pred: u8, dst: u8, a: u8, b: u8, c: u8 },
    Lop3 { pred: u8, dst: u8, a: u8, b: u8, c: u8, lut: u8 },
    /// Bindless texture sample: handle_reg holds packed (tic_index | tsc_index << 20).
    TexSampleBindless {
        pred: u8,
        dst_base: u8,
        coord_base: u8,
        handle_reg: u8,
        is_lod: bool,
    },
    /// Load attribute (interpolated varying in FS, vertex attribute in VS).
    Ald { pred: u8, dst: u8, attr_offset: u16 },
    /// Store output (render target color in FS, gl_Position/varying in VS).
    Ast { pred: u8, src: u8, attr_offset: u16 },
    Exit,
    Unknown { opcode: u16, word: AmpereWord },
}

/// Decodes a raw Ampere SASS bytecode slice into lowered ShaderIrOps.
pub fn decode_ampere_stream(sass_bytes: &[u8]) -> Vec<ShaderIrOp> {
    assert_eq!(sass_bytes.len() % 16, 0, "Ampere SASS must be 16-byte aligned");
    let mut ops = Vec::with_capacity(sass_bytes.len() / 16);

    for chunk in sass_bytes.chunks_exact(16) {
        let w = AmpereWord::from_bytes(chunk.try_into().unwrap());
        let (pred, _neg) = w.predicate();
        let dst = w.dst_reg();
        let ra = w.src_a();

        // Primary 12-bit opcode decode (SM86/SM87)
        let op = match w.opcode() {
            // NOP / S2R / EXIT
            0x918 => continue, // NOP
            0x94D => ShaderIrOp::Exit,

            // Floating-point ALU: FADD (0x221 reg, 0x821 const, 0x421 imm)
            0x221 => ShaderIrOp::Fadd {
                pred,
                dst,
                a: ra,
                b: (w.lo >> 32) as u8,
            },

            // FFMA (0x223 reg, 0x823 const)
            0x223 => ShaderIrOp::Ffma {
                pred,
                dst,
                a: ra,
                b: (w.lo >> 32) as u8,
                c: (w.hi & 0xFF) as u8,
            },

            // Integer / Bitwise ALU: IMAD (0x224), LOP3 (0x212)
            0x224 => ShaderIrOp::Imad {
                pred,
                dst,
                a: ra,
                b: (w.lo >> 32) as u8,
                c: (w.hi & 0xFF) as u8,
            },
            0x212 => ShaderIrOp::Lop3 {
                pred,
                dst,
                a: ra,
                b: (w.lo >> 32) as u8,
                c: (w.hi & 0xFF) as u8,
                lut: ((w.hi >> 8) & 0xFF) as u8,
            },

            // LDC (Load Constant c[bank][reg + offset], 0xB82)
            0xB82 => {
                let bank = ((w.hi >> 22) & 0x1F) as u8;
                let offset = (w.lo >> 32) as u32;
                ShaderIrOp::LoadConst {
                    pred,
                    dst,
                    bank,
                    offset,
                }
            }

            // Bindless Texture Sample: TEX.B (0xB61) / TXL.B (0xB66)
            0xB61 | 0xB66 => {
                let handle_reg = (w.lo >> 32) as u8;
                ShaderIrOp::TexSampleBindless {
                    pred,
                    dst_base: dst,
                    coord_base: ra,
                    handle_reg,
                    is_lod: w.opcode() == 0xB66,
                }
            }

            // Attribute Load (ALD, 0x321) & Attribute Store (AST, 0x322)
            0x321 => ShaderIrOp::Ald {
                pred,
                dst,
                attr_offset: ((w.lo >> 40) & 0xFFFF) as u16,
            },
            0x322 => ShaderIrOp::Ast {
                pred,
                src: ra,
                attr_offset: ((w.lo >> 40) & 0xFFFF) as u16,
            },

            other => ShaderIrOp::Unknown {
                opcode: other,
                word: w,
            },
        };

        ops.push(op);
    }

    ops
}