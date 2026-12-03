use std::collections::{BTreeMap, BTreeSet, HashMap};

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

    /// Extracts the 50-bit signed byte offset for Ampere BRA (0x947) instructions.
    #[inline]
    pub fn branch_byte_offset(&self) -> i64 {
        let raw_lo = (self.lo >> 32) & 0xFFFF_FFFF;
        let raw_hi = self.hi & 0x0003_FFFF;
        let raw_50 = raw_lo | (raw_hi << 32);
        ((raw_50 << 14) as i64) >> 14
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CompareOp {
    #[inline]
    pub fn from_sass_bits(bits: u8) -> Option<Self> {
        match bits & 0x7 {
            0x1 => Some(Self::Lt),
            0x2 => Some(Self::Eq),
            0x3 => Some(Self::Le),
            0x4 => Some(Self::Gt),
            0x5 => Some(Self::Ne),
            0x6 => Some(Self::Ge),
            _ => None,
        }
    }
}

/// Second source operand for Ampere ALU/comparison instructions (Reg, Imm32, or ConstBuffer).
#[derive(Clone, Copy, Debug)]
pub enum SrcB {
    Reg(u8),
    Imm32(u32),
    Const { bank: u8, offset: u32 },
}

/// High-level IR operations ready for SPIR-V emission or Maxwell re-encoding.
#[derive(Clone, Debug)]
pub enum ShaderIrOp {
    MovReg {
        guard_pred: u8,
        guard_neg: bool,
        dst: u8,
        src: u8,
    },
    LoadConst {
        guard_pred: u8,
        guard_neg: bool,
        dst: u8,
        bank: u8,
        offset: u32,
    },
    Fadd {
        guard_pred: u8,
        guard_neg: bool,
        dst: u8,
        a: u8,
        b: u8,
    },
    Ffma {
        guard_pred: u8,
        guard_neg: bool,
        dst: u8,
        a: u8,
        b: u8,
        c: u8,
    },
    Imad {
        guard_pred: u8,
        guard_neg: bool,
        dst: u8,
        a: u8,
        b: u8,
        c: u8,
    },
    Lop3 {
        guard_pred: u8,
        guard_neg: bool,
        dst: u8,
        a: u8,
        b: u8,
        c: u8,
        lut: u8,
    },
    /// Bindless texture sample: handle_reg holds packed (tic_index | tsc_index << 20).
    TexSampleBindless {
        guard_pred: u8,
        guard_neg: bool,
        dst_base: u8,
        coord_base: u8,
        handle_reg: u8,
        is_lod: bool,
    },
    /// Load attribute (interpolated varying in FS, vertex attribute in VS).
    Ald {
        guard_pred: u8,
        guard_neg: bool,
        dst: u8,
        attr_offset: u16,
    },
    /// Store output (render target color in FS, gl_Position/varying in VS).
    Ast {
        guard_pred: u8,
        guard_neg: bool,
        src: u8,
        attr_offset: u16,
    },
    /// Integer Set Predicate: `P[dst_pred] = (Ra <cmp> SrcB)` (0x20C reg, 0x40C imm, 0x80C const)
    Isetp {
        guard_pred: u8,
        guard_neg: bool,
        dst_pred: u8,
        cmp: CompareOp,
        signed: bool,
        a: u8,
        b: SrcB,
    },
    /// Float Set Predicate: `P[dst_pred] = (Ra <cmp> SrcB)` (0x20B reg, 0x40B imm, 0x80B const)
    Fsetp {
        guard_pred: u8,
        guard_neg: bool,
        dst_pred: u8,
        cmp: CompareOp,
        a: u8,
        b: SrcB,
    },
    /// Conditional Relative Branch: `if (guard_pred) pc += byte_offset` (Ampere BRA: 0x947)
    Bra {
        guard_pred: u8,
        guard_neg: bool,
        target_inst_index: usize,
    },
    Exit,
    Unknown {
        opcode: u16,
        word: AmpereWord,
    },
}

/// Decodes a raw Ampere SASS bytecode slice into lowered ShaderIrOps.
pub fn decode_ampere_stream(sass_bytes: &[u8]) -> Vec<ShaderIrOp> {
    assert_eq!(sass_bytes.len() % 16, 0, "Ampere SASS must be 16-byte aligned");
    let total_words = sass_bytes.len() / 16;
    let mut ops = Vec::with_capacity(total_words);

    let mut byte_offset_to_ir_idx = HashMap::with_capacity(total_words + 1);
    let mut pending_branches: Vec<(usize, usize)> = Vec::new();

    for (word_idx, chunk) in sass_bytes.chunks_exact(16).enumerate() {
        let byte_pc = word_idx * 16;
        byte_offset_to_ir_idx.insert(byte_pc, ops.len());

        let w = AmpereWord::from_bytes(chunk.try_into().unwrap());
        let (pred, neg) = w.predicate();
        let dst = w.dst_reg();
        let ra = w.src_a();

        let op = match w.opcode() {
            // NOP / EXIT
            0x918 => continue,
            0x94D => ShaderIrOp::Exit,

            // ISETP: Reg (0x20C), Imm32 (0x40C), Const (0x80C)
            code @ (0x20C | 0x40C | 0x80C) => {
                let cmp_bits = ((w.hi >> 12) & 0x7) as u8;
                if let Some(cmp) = CompareOp::from_sass_bits(cmp_bits) {
                    let b = match code {
                        0x20C => SrcB::Reg((w.lo >> 32) as u8),
                        0x40C => SrcB::Imm32(w.src_b_imm32()),
                        0x80C => SrcB::Const {
                            bank: ((w.hi >> 22) & 0x1F) as u8,
                            offset: w.src_b_imm32() & 0xFFFF,
                        },
                        _ => unreachable!(),
                    };
                    ShaderIrOp::Isetp {
                        guard_pred: pred,
                        guard_neg: neg,
                        dst_pred: ((w.hi >> 17) & 0x7) as u8,
                        cmp,
                        signed: ((w.hi >> 9) & 0x1) != 0,
                        a: ra,
                        b,
                    }
                } else {
                    ShaderIrOp::Unknown { opcode: code, word: w }
                }
            }

            // FSETP: Reg (0x20B), Imm32 (0x40B), Const (0x80B)
            code @ (0x20B | 0x40B | 0x80B) => {
                let cmp_bits = ((w.hi >> 12) & 0x7) as u8;
                if let Some(cmp) = CompareOp::from_sass_bits(cmp_bits) {
                    let b = match code {
                        0x20B => SrcB::Reg((w.lo >> 32) as u8),
                        0x40B => SrcB::Imm32(w.src_b_imm32()),
                        0x80B => SrcB::Const {
                            bank: ((w.hi >> 22) & 0x1F) as u8,
                            offset: w.src_b_imm32() & 0xFFFF,
                        },
                        _ => unreachable!(),
                    };
                    ShaderIrOp::Fsetp {
                        guard_pred: pred,
                        guard_neg: neg,
                        dst_pred: ((w.hi >> 17) & 0x7) as u8,
                        cmp,
                        a: ra,
                        b,
                    }
                } else {
                    ShaderIrOp::Unknown { opcode: code, word: w }
                }
            }

            // Conditional Relative Branch: BRA (0x947)
            0x947 => {
                let rel_bytes = w.branch_byte_offset();
                let target_byte_pc = (byte_pc as i64)
                    .wrapping_add(16)
                    .wrapping_add(rel_bytes)
                    .max(0) as usize;

                pending_branches.push((ops.len(), target_byte_pc));

                ShaderIrOp::Bra {
                    guard_pred: pred,
                    guard_neg: neg,
                    target_inst_index: 0,
                }
            }

            // Floating-point ALU: FADD (0x221), FFMA (0x223)
            0x221 => ShaderIrOp::Fadd {
                guard_pred: pred,
                guard_neg: neg,
                dst,
                a: ra,
                b: (w.lo >> 32) as u8,
            },
            0x223 => ShaderIrOp::Ffma {
                guard_pred: pred,
                guard_neg: neg,
                dst,
                a: ra,
                b: (w.lo >> 32) as u8,
                c: (w.hi & 0xFF) as u8,
            },

            // Integer / Bitwise ALU: IMAD (0x224), LOP3 (0x212)
            0x224 => ShaderIrOp::Imad {
                guard_pred: pred,
                guard_neg: neg,
                dst,
                a: ra,
                b: (w.lo >> 32) as u8,
                c: (w.hi & 0xFF) as u8,
            },
            0x212 => ShaderIrOp::Lop3 {
                guard_pred: pred,
                guard_neg: neg,
                dst,
                a: ra,
                b: (w.lo >> 32) as u8,
                c: (w.hi & 0xFF) as u8,
                lut: ((w.hi >> 8) & 0xFF) as u8,
            },

            // LDC (Load Constant c[bank][reg + offset], 0xB82)
Use code with caution.
0xB82 => ShaderIrOp::LoadConst {
guard_pred: pred,
guard_neg: neg,
dst,
bank: ((w.hi >> 22) & 0x1F) as u8,
offset: w.src_b_imm32(),
},
// Bindless Texture Sample: TEX.B (0xB61) / TXL.B (0xB66)
0xB61 | 0xB66 => ShaderIrOp::TexSampleBindless {
guard_pred: pred,
guard_neg: neg,
dst_base: dst,
coord_base: ra,
handle_reg: (w.lo >> 32) as u8,
is_lod: w.opcode() == 0xB66,
},
// Attribute Load (ALD, 0x321) & Attribute Store (AST, 0x322)
0x321 => ShaderIrOp::Ald {
guard_pred: pred,
guard_neg: neg,
dst,
attr_offset: ((w.lo >> 40) & 0xFFFF) as u16,
},
0x322 => ShaderIrOp::Ast {
guard_pred: pred,
guard_neg: neg,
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
byte_offset_to_ir_idx.insert(sass_bytes.len(), ops.len());
for (op_idx, target_byte_pc) in pending_branches {
let resolved_idx = byte_offset_to_ir_idx
.get(&target_byte_pc)
.copied()
.unwrap_or(ops.len());
if let ShaderIrOp::Bra {
target_inst_index, ..
} = &mut ops[op_idx]
{
*target_inst_index = resolved_idx;
}
}
ops
}
// ============================================================================
// Structured CFG Builder & SPIR-V Binary Emitter
// ============================================================================
/// Descriptor binding reserved for the bindless combined image sampler array (Set = 0).
pub const BINDLESS_SAMPLER_BINDING: u32 = 16;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderStage {
Vertex,
Fragment,
Compute,
}
#[derive(Debug)]
struct BasicBlock {
label_id: u32,
ops: Vec,
terminator: BlockTerminator,
}
#[derive(Debug)]
enum BlockTerminator {
Fallthrough(u32),
UncondBranch(u32),
CondBranch {
guard_pred: u8,
guard_neg: bool,
true_block: u32,
false_block: u32,
merge_block: u32,
is_loop_backedge: bool,
},
Return,
}
/// Emits a SPIR-V 1.5 binary word stream (Vec<u32>) from lowered ShaderIrOps.
pub fn emit_spirv(ops: &[ShaderIrOp], stage: ShaderStage) -> Vec {
let mut spv = SpirvBuilder::new(stage);
let blocks = spv.build_cfg(ops);
spv.emit_blocks(&blocks);
spv.finish()
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum IoSlot {
/// Vertex gl_Position (NVN attribute offset 0x70..0x7C)
BuiltinPosition,
/// Fragment gl_FragCoord (NVN attribute offset 0x70..0x7C)
BuiltinFragCoord,
/// Generic stage attribute (location, component 0..3)
Generic { location: u32, component: u32 },
}
impl IoSlot {
fn from_nvn_attr_offset(offset: u16, stage: ShaderStage, is_output: bool) -> Self {
if (0x70..=0x7C).contains(&offset) {
if stage == ShaderStage::Vertex && is_output {
return IoSlot::BuiltinPosition;
}
if stage == ShaderStage::Fragment && !is_output {
return IoSlot::BuiltinFragCoord;
}
}
// Fragment outputs start at offset 0x00 (RT0 = 0x00..0x0C, RT1 = 0x10..0x1C)
if stage == ShaderStage::Fragment && is_output {
let rel = offset as u32;
return IoSlot::Generic {
location: rel / 16,
component: (rel % 16) / 4,
};
}
// Generic VS inputs/outputs & FS inputs start at 0x80 (16 bytes per vec4 location)
let rel = offset.saturating_sub(0x80) as u32;
IoSlot::Generic {
location: rel / 16,
component: (rel % 16) / 4,
}
}
}
struct SpirvBuilder {
stage: ShaderStage,
next_id: u32,
annotations: Vec,
types_consts: Vec,
globals: Vec,
body: Vec,
// Core type IDs
ty_void: u32,
ty_bool: u32,
ty_u32: u32,
ty_f32: u32,
ty_vec2_f32: u32,
ty_vec4_f32: u32,
ty_fn_void: u32,
ty_ptr_fn_u32: u32,
ty_ptr_fn_bool: u32,
ty_ptr_in_f32: u32,
ty_ptr_out_f32: u32,
ty_ptr_in_vec4: u32,
ty_ptr_out_vec4: u32,
// UBO buffer types
ty_rt_arr_u32: u32,
ty_ubo_struct: u32,
ty_ptr_ubo_struct: u32,
ty_ptr_ubo_u32: u32,
// Bindless sampled image types
ty_image_2d: u32,
ty_sampled_image_2d: u32,
ty_rt_arr_sampled_img: u32,
ty_ptr_uniform_const_arr_img: u32,
ty_ptr_uniform_const_img: u32,
// Common constants
const_true: u32,
const_false: u32,
const_zero_u32: u32,
const_tic_mask_u32: u32,
// Function-local variables for R0..R254 and P0..P6
reg_vars: HashMap<u8, u32>,
pred_vars: HashMap<u8, u32>,
const_u32_cache: HashMap<u32, u32>,
// Global interface & descriptor tracking
ubo_vars: BTreeMap<u8, u32>,
bindless_samplers_var: Option,
uses_bindless_textures: bool,
input_vars: BTreeMap<IoSlot, u32>,
output_vars: BTreeMap<IoSlot, u32>,
interface_ids: BTreeSet,
fn_main_id: u32,
}
impl SpirvBuilder {
fn new(stage: ShaderStage) -> Self {
let mut b = Self {
stage,
next_id: 1,
annotations: Vec::new(),
types_consts: Vec::new(),
globals: Vec::new(),
body: Vec::new(),
ty_void: 0,
ty_bool: 0,
ty_u32: 0,
ty_f32: 0,
ty_vec2_f32: 0,
ty_vec4_f32: 0,
ty_fn_void: 0,
ty_ptr_fn_u32: 0,
ty_ptr_fn_bool: 0,
ty_ptr_in_f32: 0,
ty_ptr_out_f32: 0,
ty_ptr_in_vec4: 0,
ty_ptr_out_vec4: 0,
ty_rt_arr_u32: 0,
ty_ubo_struct: 0,
ty_ptr_ubo_struct: 0,
ty_ptr_ubo_u32: 0,
ty_image_2d: 0,
ty_sampled_image_2d: 0,
ty_rt_arr_sampled_img: 0,
ty_ptr_uniform_const_arr_img: 0,
ty_ptr_uniform_const_img: 0,
const_true: 0,
const_false: 0,
const_zero_u32: 0,
const_tic_mask_u32: 0,
reg_vars: HashMap::new(),
pred_vars: HashMap::new(),
const_u32_cache: HashMap::new(),
ubo_vars: BTreeMap::new(),
bindless_samplers_var: None,
uses_bindless_textures: false,
input_vars: BTreeMap::new(),
output_vars: BTreeMap::new(),
interface_ids: BTreeSet::new(),
fn_main_id: 0,
};
b.ty_void = b.alloc_id();
b.emit_type(&[Self::op(19, 2), b.ty_void]); // OpTypeVoid
b.ty_bool = b.alloc_id();
b.emit_type(&[Self::op(20, 2), b.ty_bool]); // OpTypeBool
b.ty_u32 = b.alloc_id();
b.emit_type(&[Self::op(21, 4), b.ty_u32, 32, 0]); // OpTypeInt 32 0
b.ty_f32 = b.alloc_id();
b.emit_type(&[Self::op(22, 3), b.ty_f32, 32]); // OpTypeFloat 32
b.ty_vec2_f32 = b.alloc_id();
b.emit_type(&[Self::op(23, 4), b.ty_vec2_f32, b.ty_f32, 2]); // OpTypeVector %f32 2
b.ty_vec4_f32 = b.alloc_id();
b.emit_type(&[Self::op(23, 4), b.ty_vec4_f32, b.ty_f32, 4]); // OpTypeVector %f32 4
b.ty_fn_void = b.alloc_id();
b.emit_type(&[Self::op(33, 3), b.ty_fn_void, b.ty_void]); // OpTypeFunction
// StorageClass: UniformConstant=0, Input=1, Uniform=2, Output=3, Function=7
b.ty_ptr_fn_u32 = b.alloc_id();
b.emit_type(&[Self::op(32, 4), b.ty_ptr_fn_u32, 7, b.ty_u32]);
b.ty_ptr_fn_bool = b.alloc_id();
b.emit_type(&[Self::op(32, 4), b.ty_ptr_fn_bool, 7, b.ty_bool]);
b.ty_ptr_in_f32 = b.alloc_id();
b.emit_type(&[Self::op(32, 4), b.ty_ptr_in_f32, 1, b.ty_f32]);
b.ty_ptr_out_f32 = b.alloc_id();
b.emit_type(&[Self::op(32, 4), b.ty_ptr_out_f32, 3, b.ty_f32]);
b.ty_ptr_in_vec4 = b.alloc_id();
b.emit_type(&[Self::op(32, 4), b.ty_ptr_in_vec4, 1, b.ty_vec4_f32]);
b.ty_ptr_out_vec4 = b.alloc_id();
b.emit_type(&[Self::op(32, 4), b.ty_ptr_out_vec4, 3, b.ty_vec4_f32]);
// UBO Block type: struct UboBank { uint data[]; };
b.ty_rt_arr_u32 = b.alloc_id();
b.emit_type(&[Self::op(29, 3), b.ty_rt_arr_u32, b.ty_u32]); // OpTypeRuntimeArray
b.emit_anno(&[Self::op(71, 4), b.ty_rt_arr_u32, 6, 4]); // OpDecorate ArrayStride 4
b.ty_ubo_struct = b.alloc_id();
b.emit_type(&[Self::op(30, 3), b.ty_ubo_struct, b.ty_rt_arr_u32]); // OpTypeStruct
b.emit_anno(&[Self::op(71, 3), b.ty_ubo_struct, 2]); // OpDecorate Block
b.emit_anno(&[Self::op(72, 5), b.ty_ubo_struct, 0, 35, 0]); // OpMemberDecorate 0 Offset 0
b.ty_ptr_ubo_struct = b.alloc_id();
b.emit_type(&[Self::op(32, 4), b.ty_ptr_ubo_struct, 2, b.ty_ubo_struct]);
b.ty_ptr_ubo_u32 = b.alloc_id();
b.emit_type(&[Self::op(32, 4), b.ty_ptr_ubo_u32, 2, b.ty_u32]);
// Bindless 2D SampledImage types
// OpTypeImage %f32 Dim2D(1) depth=0 arrayed=0 ms=0 sampled=1 FormatUnknown(0)
b.ty_image_2d = b.alloc_id();
b.emit_type(&[Self::op(25, 9), b.ty_image_2d, b.ty_f32, 1, 0, 0, 0, 1, 0]);
b.ty_sampled_image_2d = b.alloc_id();
b.emit_type(&[Self::op(27, 3), b.ty_sampled_image_2d, b.ty_image_2d]); // OpTypeSampledImage
b.ty_rt_arr_sampled_img = b.alloc_id();
b.emit_type(&[
Self::op(29, 3),
b.ty_rt_arr_sampled_img,
b.ty_sampled_image_2d,
]);
b.ty_ptr_uniform_const_arr_img = b.alloc_id();
b.emit_type(&[
Self::op(32, 4),
b.ty_ptr_uniform_const_arr_img,
0,
b.ty_rt_arr_sampled_img,
]);
b.ty_ptr_uniform_const_img = b.alloc_id();
b.emit_type(&[
Self::op(32, 4),
b.ty_ptr_uniform_const_img,
0,
b.ty_sampled_image_2d,
]);
b.const_true = b.alloc_id();
b.emit_type(&[Self::op(41, 3), b.ty_bool, b.const_true]);
b.const_false = b.alloc_id();
b.emit_type(&[Self::op(42, 3), b.ty_bool, b.const_false]);
b.const_zero_u32 = b.const_u32(0);
b.const_tic_mask_u32 = b.const_u32(0x000F_FFFF);
b.fn_main_id = b.alloc_id();
b
}
#[inline]
fn alloc_id(&mut self) -> u32 {
let id = self.next_id;
self.next_id += 1;
id
}
#[inline]
fn op(opcode: u16, word_count: u16) -> u32 {
((word_count as u32) << 16) | (opcode as u32)
}
fn emit_anno(&mut self, words: &[u32]) {
self.annotations.extend_from_slice(words);
}
fn emit_type(&mut self, words: &[u32]) {
self.types_consts.extend_from_slice(words);
}
fn emit_global(&mut self, words: &[u32]) {
self.globals.extend_from_slice(words);
}
fn emit_body(&mut self, words: &[u32]) {
self.body.extend_from_slice(words);
}
fn const_u32(&mut self, val: u32) -> u32 {
if let Some(&id) = self.const_u32_cache.get(&val) {
return id;
}
let id = self.alloc_id();
self.emit_type(&[Self::op(43, 4), self.ty_u32, id, val]);
self.const_u32_cache.insert(val, id);
id
}
/// Lazily creates a UBO descriptor variable at Set = 0, Binding = bank.
fn get_ubo_var(&mut self, bank: u8) -> u32 {
if let Some(&id) = self.ubo_vars.get(&bank) {
return id;
}
let var_id = self.alloc_id();
self.emit_global(&[Self::op(59, 4), self.ty_ptr_ubo_struct, var_id, 2]); // Uniform
self.emit_anno(&[Self::op(71, 4), var_id, 34, 0]); // DescriptorSet 0
self.emit_anno(&[Self::op(71, 4), var_id, 33, bank as u32]); // Binding 
self.ubo_vars.insert(bank, var_id);
var_id
}
/// Lazily declares the bindless combined image sampler array (Set = 0, Binding = 16).
fn get_bindless_samplers_var(&mut self) -> u32 {
self.uses_bindless_textures = true;
if let Some(id) = self.bindless_samplers_var {
return id;
}
let var_id = self.alloc_id();
self.emit_global(&[
Self::op(59, 4),
self.ty_ptr_uniform_const_arr_img,
var_id,
0, // UniformConstant
]);
self.emit_anno(&[Self::op(71, 4), var_id, 34, 0]); // DescriptorSet 0
self.emit_anno(&[Self::op(71, 4), var_id, 33, BINDLESS_SAMPLER_BINDING]);
self.bindless_samplers_var = Some(var_id);
var_id
}
/// Reads a 32-bit word from c[bank][byte_offset].
fn load_ubo_u32(&mut self, bank: u8, byte_offset: u32) -> u32 {
let ubo_var = self.get_ubo_var(bank);
let member_zero = self.const_zero_u32;
let word_idx = self.const_u32(byte_offset / 4);
let ptr_id = self.alloc_id();
self.emit_body(&[
Self::op(65, 6),
self.ty_ptr_ubo_u32,
ptr_id,
ubo_var,
member_zero,
word_idx,
]);
let val_id = self.alloc_id();
self.emit_body(&[Self::op(61, 4), self.ty_u32, val_id, ptr_id]); // OpLoad
val_id
}
/// Lazily declares a stage Input or Output variable and registers it for OpEntryPoint.
fn get_io_var(&mut self, slot: IoSlot, is_output: bool) -> u32 {
let map = if is_output {
&mut self.output_vars
} else {
&mut self.input_vars
};
if let Some(&id) = map.get(&slot) {
return id;
}
let var_id = self.alloc_id();
let storage_class = if is_output { 3 } else { 1 }; // Output = 3, Input = 1
let ptr_ty = match (slot, is_output) {
(IoSlot::BuiltinPosition | IoSlot::BuiltinFragCoord, true) => self.ty_ptr_out_vec4,
(IoSlot::BuiltinPosition | IoSlot::BuiltinFragCoord, false) => self.ty_ptr_in_vec4,
(IoSlot::Generic { .. }, true) => self.ty_ptr_out_f32,
(IoSlot::Generic { .. }, false) => self.ty_ptr_in_f32,
};
self.emit_global(&[Self::op(59, 4), ptr_ty, var_id, storage_class]);
match slot {
IoSlot::BuiltinPosition => {
// OpDecorate %var BuiltIn(11) Position(0)
self.emit_anno(&[Self::op(71, 4), var_id, 11, 0]);
}
IoSlot::BuiltinFragCoord => {
// OpDecorate %var BuiltIn(11) FragCoord(15)
self.emit_anno(&[Self::op(71, 4), var_id, 11, 15]);
}
IoSlot::Generic {
location,
component,
} => {
// OpDecorate %var Location(30) 
self.emit_anno(&[Self::op(71, 4), var_id, 30, location]);
if component > 0 {
// OpDecorate %var Component(31) 
self.emit_anno(&[Self::op(71, 4), var_id, 31, component]);
}
}
}
if is_output {
self.output_vars.insert(slot, var_id);
} else {
self.input_vars.insert(slot, var_id);
}
self.interface_ids.insert(var_id);
var_id
}
fn get_reg_var(&mut self, reg: u8) -> u32 {
*self.reg_vars.entry(reg).or_insert_with(|| {
let id = self.next_id;
self.next_id += 1;
id
})
}
fn get_pred_var(&mut self, pred: u8) -> u32 {
*self.pred_vars.entry(pred).or_insert_with(|| {
let id = self.next_id;
self.next_id += 1;
id
})
}
fn load_reg_u32(&mut self, reg: u8) -> u32 {
if reg == 255 {
return self.const_zero_u32;
}
let var_id = self.get_reg_var(reg);
let res_id = self.alloc_id();
self.emit_body(&[Self::op(61, 4), self.ty_u32, res_id, var_id]);
res_id
}
fn load_reg_f32(&mut self, reg: u8) -> u32 {
let u32_val = self.load_reg_u32(reg);
let f32_val = self.alloc_id();
self.emit_body(&[Self::op(124, 4), self.ty_f32, f32_val, u32_val]);
f32_val
}
fn store_reg_u32(&mut self, reg: u8, val_id: u32) {
if reg == 255 {
return;
}
let var_id = self.get_reg_var(reg);
self.emit_body(&[Self::op(62, 3), var_id, val_id]);
}
fn store_reg_f32(&mut self, reg: u8, f32_val: u32) {
if reg == 255 {
return;
}
let u32_val = self.alloc_id();
self.emit_body(&[Self::op(124, 4), self.ty_u32, u32_val, f32_val]);
self.store_reg_u32(reg, u32_val);
}
fn load_pred(&mut self, pred: u8, neg: bool) -> u32 {
let raw = if pred >= 7 {
self.const_true
} else {
let var_id = self.get_pred_var(pred);
let res_id = self.alloc_id();
self.emit_body(&[Self::op(61, 4), self.ty_bool, res_id, var_id]);
res_id
};
if neg {
let inv_id = self.alloc_id();
self.emit_body(&[Self::op(168, 4), self.ty_bool, inv_id, raw]);
inv_id
} else {
raw
}
}
fn store_pred(&mut self, pred: u8, bool_val: u32) {
if pred >= 7 {
return;
}
let var_id = self.get_pred_var(pred);
self.emit_body(&[Self::op(62, 3), var_id, bool_val]);
}
fn load_src_b_u32(&mut self, src: SrcB) -> u32 {
match src {
SrcB::Reg(r) => self.load_reg_u32(r),
SrcB::Imm32(imm) => self.const_u32(imm),
SrcB::Const { bank, offset } => self.load_ubo_u32(bank, offset),
}
}
fn load_src_b_f32(&mut self, src: SrcB) -> u32 {
let u32_val = self.load_src_b_u32(src);
let f32_val = self.alloc_id();
self.emit_body(&[Self::op(124, 4), self.ty_f32, f32_val, u32_val]);
f32_val
}
/// Wraps an instruction body in a structured SPIR-V conditional branch when @P0..@P6 guards it.
fn emit_guarded<F: FnOnce(&mut Self)>(&mut self, guard_pred: u8, guard_neg: bool, f: F) {
if guard_pred >= 7 && !guard_neg {
f(self);
return;
}
if guard_pred >= 7 && guard_neg {
// @!PT is statically false; instruction never executes
return;
}
let cond_id = self.load_pred(guard_pred, guard_neg);
let then_label = self.alloc_id();
let merge_label = self.alloc_id();
// OpSelectionMerge %merge_label None(0)
self.emit_body(&[Self::op(247, 3), merge_label, 0]);
// OpBranchConditional %cond_id %then_label %merge_label
self.emit_body(&[Self::op(250, 4), cond_id, then_label, merge_label]);
self.emit_body(&[Self::op(248, 2), then_label]); // OpLabel
f(self);
self.emit_body(&[Self::op(249, 2), merge_label]); // OpBranch -> merge
self.emit_body(&[Self::op(248, 2), merge_label]); // OpLabel
}
fn build_cfg(&mut self, ops: &[ShaderIrOp]) -> Vec {
let mut leaders = BTreeSet::new();
leaders.insert(0);
for (idx, op) in ops.iter().enumerate() {
match op {
ShaderIrOp::Bra {
target_inst_index, ..
} => {
if *target_inst_index < ops.len() {
leaders.insert(*target_inst_index);
}
if idx + 1 < ops.len() {
leaders.insert(idx + 1);
}
}
ShaderIrOp::Exit => {
if idx + 1 < ops.len() {
leaders.insert(idx + 1);
}
}
_ => {}
}
}
let leader_list: Vec = leaders.into_iter().collect();
let mut inst_to_label = BTreeMap::new();
for &start in &leader_list {
inst_to_label.insert(start, self.alloc_id());
}
let exit_label = self.alloc_id();
let mut blocks = Vec::with_capacity(leader_list.len() + 1);
for (b_idx, &start) in leader_list.iter().enumerate() {
let end = leader_list.get(b_idx + 1).copied().unwrap_or(ops.len());
let label_id = inst_to_label[&start];
let next_label = leader_list
.get(b_idx + 1)
.map(|s| inst_to_label[s])
.unwrap_or(exit_label);
let mut body_ops = Vec::new();
let mut terminator = BlockTerminator::Fallthrough(next_label);
for (offset, op) in ops[start..end].iter().enumerate() {
let abs_idx = start + offset;
match op {
ShaderIrOp::Bra {
guard_pred,
guard_neg,
target_inst_index,
} => {
let target_label = inst_to_label
.get(target_inst_index)
.copied()
.unwrap_or(exit_label);
if *guard_pred >= 7 && !*guard_neg {
terminator = BlockTerminator::UncondBranch(target_label);
} else {
let is_loop_backedge = *target_inst_index <= abs_idx;
let merge_block = if is_loop_backedge {
next_label
} else if *target_inst_index > abs_idx + 1 {
target_label
} else {
next_label
};
terminator = BlockTerminator::CondBranch {
guard_pred: *guard_pred,
guard_neg: *guard_neg,
true_block: target_label,
false_block: next_label,
merge_block,
is_loop_backedge,
};
}
}
ShaderIrOp::Exit => {
terminator = BlockTerminator::UncondBranch(exit_label);
}
other => body_ops.push(other.clone()),
}
}
blocks.push(BasicBlock {
label_id,
ops: body_ops,
terminator,
});
}
blocks.push(BasicBlock {
label_id: exit_label,
ops: Vec::new(),
terminator: BlockTerminator::Return,
});
blocks
}
fn emit_blocks(&mut self, blocks: &[BasicBlock]) {
let mut blocks_body = Vec::new();
std::mem::swap(&mut self.body, &mut blocks_body);
for block in blocks {
self.emit_body(&[Self::op(248, 2), block.label_id]); // OpLabel
for op in &block.ops {
self.emit_op(op);
}
match block.terminator {
BlockTerminator::Fallthrough(target) | BlockTerminator::UncondBranch(target) => {
self.emit_body(&[Self::op(249, 2), target]);
}
BlockTerminator::CondBranch {
guard_pred,
guard_neg,
true_block,
false_block,
merge_block,
is_loop_backedge,
} => {
let cond_id = self.load_pred(guard_pred, guard_neg);
if is_loop_backedge {
self.emit_body(&[Self::op(246, 4), merge_block, true_block, 0]);
} else {
self.emit_body(&[Self::op(247, 3), merge_block, 0]);
}
self.emit_body(&[Self::op(250, 4), cond_id, true_block, false_block]);
}
BlockTerminator::Return => {
self.emit_body(&[Self::op(253, 1)]);
}
}
}
std::mem::swap(&mut self.body, &mut blocks_body);
let entry_label = self.alloc_id();
self.emit_body(&[Self::op(248, 2), entry_label]);
let mut regs: Vec = self.reg_vars.keys().copied().collect();
regs.sort_unstable();
for r in regs {
let var_id = self.reg_vars[&r];
self.emit_body(&[
Self::op(59, 5),
self.ty_ptr_fn_u32,
var_id,
7,
self.const_zero_u32,
]);
}
let mut preds: Vec = self.pred_vars.keys().copied().collect();
preds.sort_unstable();
for p in preds {
let var_id = self.pred_vars[&p];
self.emit_body(&[
Self::op(59, 5),
self.ty_ptr_fn_bool,
var_id,
7,
self.const_false,
]);
}
self.emit_body(&[Self::op(249, 2), blocks.label_id]); // OpBranch -> blocks
self.body.extend_from_slice(&blocks_body);
}
fn emit_op(&mut self, op: &ShaderIrOp) {
match *op {
ShaderIrOp::MovReg {
guard_pred,
guard_neg,
dst,
src,
} => {
self.emit_guarded(guard_pred, guard_neg, |this| {
let v = this.load_reg_u32(src);
this.store_reg_u32(dst, v);
});
}
ShaderIrOp::LoadConst {
guard_pred,
guard_neg,
dst,
bank,
offset,
} => {
self.emit_guarded(guard_pred, guard_neg, |this| {
let val = this.load_ubo_u32(bank, offset);
this.store_reg_u32(dst, val);
});
}
ShaderIrOp::Ald {
guard_pred,
guard_neg,
dst,
attr_offset,
} => {
self.emit_guarded(guard_pred, guard_neg, |this| {
let slot = IoSlot::from_nvn_attr_offset(attr_offset, this.stage, false);
let var_id = this.get_io_var(slot, false);
let f32_val = match slot {
IoSlot::BuiltinPosition | IoSlot::BuiltinFragCoord => {
let comp = this.const_u32(((attr_offset - 0x70) / 4) as u32);
let ptr = this.alloc_id();
this.emit_body(&[
Self::op(65, 5),
this.ty_ptr_in_f32,
ptr,
var_id,
comp,
]);
let v = this.alloc_id();
this.emit_body(&[Self::op(61, 4), this.ty_f32, v, ptr]);
v
}
IoSlot::Generic { .. } => {
let v = this.alloc_id();
this.emit_body(&[Self::op(61, 4), this.ty_f32, v, var_id]);
v
}
};
this.store_reg_f32(dst, f32_val);
});
}
ShaderIrOp::Ast {
guard_pred,
guard_neg,
src,
attr_offset,
} => {
self.emit_guarded(guard_pred, guard_neg, |this| {
let slot = IoSlot::from_nvn_attr_offset(attr_offset, this.stage, true);
let var_id = this.get_io_var(slot, true);
let f32_val = this.load_reg_f32(src);
match slot {
IoSlot::BuiltinPosition | IoSlot::BuiltinFragCoord => {
let comp = this.const_u32(((attr_offset - 0x70) / 4) as u32);
let ptr = this.alloc_id();
this.emit_body(&[
Self::op(65, 5),
this.ty_ptr_out_f32,
ptr,
var_id,
comp,
]);
this.emit_body(&[Self::op(62, 3), ptr, f32_val]);
}
IoSlot::Generic { .. } => {
this.emit_body(&[Self::op(62, 3), var_id, f32_val]);
}
}
});
}
ShaderIrOp::Fadd {
guard_pred,
guard_neg,
dst,
a,
b,
} => {
self.emit_guarded(guard_pred, guard_neg, |this| {
let fa = this.load_reg_f32(a);
let fb = this.load_reg_f32(b);
let res = this.alloc_id();
this.emit_body(&[Self::op(129, 5), this.ty_f32, res, fa, fb]);
this.store_reg_f32(dst, res);
});
}
ShaderIrOp::Ffma {
guard_pred,
guard_neg,
dst,
a,
b,
c,
} => {
self.emit_guarded(guard_pred, guard_neg, |this| {
let fa = this.load_reg_f32(a);
let fb = this.load_reg_f32(b);
let fc = this.load_reg_f32(c);
let mul = this.alloc_id();
let res = this.alloc_id();
this.emit_body(&[Self::op(133, 5), this.ty_f32, mul, fa, fb]);
this.emit_body(&[Self::op(129, 5), this.ty_f32, res, mul, fc]);
this.store_reg_f32(dst, res);
});
}
ShaderIrOp::Imad {
guard_pred,
guard_neg,
dst,
a,
b,
c,
} => {
self.emit_guarded(guard_pred, guard_neg, |this| {
let ia = this.load_reg_u32(a);
let ib = this.load_reg_u32(b);
let ic = this.load_reg_u32(c);
let mul = this.alloc_id();
let res = this.alloc_id();
this.emit_body(&[Self::op(132, 5), this.ty_u32, mul, ia, ib]);
this.emit_body(&[Self::op(128, 5), this.ty_u32, res, mul, ic]);
this.store_reg_u32(dst, res);
});
}
ShaderIrOp::Lop3 {
guard_pred,
guard_neg,
dst,
a,
b,
c,
lut,
} => {
self.emit_guarded(guard_pred, guard_neg, |this| {
let va = this.load_reg_u32(a);
let vb = this.load_reg_u32(b);
let vc = this.load_reg_u32(c);
let not_a = this.alloc_id();
let not_b = this.alloc_id();
let not_c = this.alloc_id();
this.emit_body(&[Self::op(200, 4), this.ty_u32, not_a, va]); // OpNot
this.emit_body(&[Self::op(200, 4), this.ty_u32, not_b, vb]);
this.emit_body(&[Self::op(200, 4), this.ty_u32, not_c, vc]);
let mut acc = this.const_zero_u32;
for bit in 0..8u8 {
if (lut & (1 << bit)) != 0 {
let ta = if (bit & 4) != 0 { va } else { not_a };
let tb = if (bit & 2) != 0 { vb } else { not_b };
let tc = if (bit & 1) != 0 { vc } else { not_c };
let ab = this.alloc_id();
let abc = this.alloc_id();
let next_acc = this.alloc_id();
// OpBitwiseAnd (199) & OpBitwiseOr (197)
this.emit_body(&[Self::op(199, 5), this.ty_u32, ab, ta, tb]);
this.emit_body(&[Self::op(199, 5), this.ty_u32, abc, ab, tc]);
this.emit_body(&[Self::op(197, 5), this.ty_u32, next_acc, acc, abc]);
acc = next_acc;
}
}
this.store_reg_u32(dst, acc);
});
}
ShaderIrOp::TexSampleBindless {
guard_pred,
guard_neg,
dst_base,
coord_base,
handle_reg,
is_lod,
} => {
self.emit_guarded(guard_pred, guard_neg, |this| {
let arr_var = this.get_bindless_samplers_var();
// Extract TIC texture index from low 20 bits of handle_reg
let raw_handle = this.load_reg_u32(handle_reg);
let tic_idx = this.alloc_id();
this.emit_body(&[
Self::op(199, 5),
this.ty_u32,
tic_idx,
raw_handle,
this.const_tic_mask_u32,
]);
// Index bindless sampler array & load OpTypeSampledImage
let sampler_ptr = this.alloc_id();
this.emit_body(&[
Self::op(65, 5),
this.ty_ptr_uniform_const_img,
sampler_ptr,
arr_var,
tic_idx,
]);
let sampled_img = this.alloc_id();
this.emit_body(&[
Self::op(61, 4),
this.ty_sampled_image_2d,
sampled_img,
sampler_ptr,
]);
// Build vec2(u, v) from R[coord_base] and R[coord_base + 1]
let u_coord = this.load_reg_f32(coord_base);
let v_coord = this.load_reg_f32(coord_base.saturating_add(1));
let uv_vec2 = this.alloc_id();
this.emit_body(&[
Self::op(80, 5),
this.ty_vec2_f32,
uv_vec2,
u_coord,
v_coord,
]);
let rgba_vec4 = this.alloc_id();
if is_lod {
let lod_val = this.load_reg_f32(coord_base.saturating_add(2));
// OpImageSampleExplicitLod (88) with Lod(2) image operand
this.emit_body(&[
Self::op(88, 7),
this.ty_vec4_f32,
rgba_vec4,
sampled_img,
uv_vec2,
2,
lod_val,
]);
} else {
// OpImageSampleImplicitLod (87)
this.emit_body(&[
Self::op(87, 5),
this.ty_vec4_f32,
rgba_vec4,
sampled_img,
uv_vec2,
]);
}
// Unpack vec4 RGBA into R[dst_base .. dst_base + 3]
for comp in 0..4u8 {
let target_reg = dst_base.saturating_add(comp);
if target_reg < 255 {
let comp_val = this.alloc_id();
this.emit_body(&[
Self::op(81, 5),
this.ty_f32,
comp_val,
rgba_vec4,
comp as u32,
]);
this.store_reg_f32(target_reg, comp_val);
}
}
});
}
ShaderIrOp::Isetp {
guard_pred,
guard_neg,
dst_pred,
cmp,
signed,
a,
b,
} => {
let va = self.load_reg_u32(a);
let vb = self.load_src_b_u32(b);
let spv_cmp = match (cmp, signed) {
(CompareOp::Eq, _) => 170,
(CompareOp::Ne, _) => 171,
(CompareOp::Lt, false) => 176,
(CompareOp::Lt, true) => 177,
(CompareOp::Le, false) => 178,
(CompareOp::Le, true) => 179,
(CompareOp::Gt, false) => 172,
(CompareOp::Gt, true) => 173,
(CompareOp::Ge, false) => 174,
(CompareOp::Ge, true) => 175,
};
let cmp_res = self.alloc_id();
self.emit_body(&[Self::op(spv_cmp, 5), self.ty_bool, cmp_res, va, vb]);
let final_pred = if guard_pred < 7 || guard_neg {
let g = self.load_pred(guard_pred, guard_neg);
let and_id = self.alloc_id();
self.emit_body(&[Self::op(167, 5), self.ty_bool, and_id, g, cmp_res]);
and_id
} else {
cmp_res
};
self.store_pred(dst_pred, final_pred);
}
ShaderIrOp::Fsetp {
guard_pred,
guard_neg,
dst_pred,
cmp,
a,
b,
} => {
let va = self.load_reg_f32(a);
let vb = self.load_src_b_f32(b);
let spv_cmp = match cmp {
CompareOp::Eq => 180,
CompareOp::Ne => 183,
CompareOp::Lt => 184,
CompareOp::Le => 188,
CompareOp::Gt => 186,
CompareOp::Ge => 190,
};
let cmp_res = self.alloc_id();
self.emit_body(&[Self::op(spv_cmp, 5), self.ty_bool, cmp_res, va, vb]);
let final_pred = if guard_pred < 7 || guard_neg {
let g = self.load_pred(guard_pred, guard_neg);
let and_id = self.alloc_id();
self.emit_body(&[Self::op(167, 5), self.ty_bool, and_id, g, cmp_res]);
and_id
} else {
cmp_res
};
self.store_pred(dst_pred, final_pred);
}
_ => {}
}
}
fn finish(self) -> Vec {
let exec_model = match self.stage {
ShaderStage::Vertex => 0,
ShaderStage::Fragment => 4,
ShaderStage::Compute => 5,
};
let interface_list: Vec = self.interface_ids.into_iter().collect();
let entry_word_count = (5 + interface_list.len()) as u16;
let mut out = vec![
0x0723_0203, // SPIR-V Magic
0x0001_0500, // Version 1.5
0x0000_0000, // Generator
self.next_id,
0,           // Schema
Self::op(17, 2),
1,           // OpCapability Shader
];
if self.uses_bindless_textures {
// OpCapability SampledImageArrayDynamicIndexing(52), ShaderNonUniform(5301), RuntimeDescriptorArray(5302)
out.extend_from_slice(&[
Self::op(17, 2),
52,
Self::op(17, 2),
5301,
Self::op(17, 2),
5302,
]);
}
out.extend_from_slice(&[
Self::op(14, 3),
1, // AddressingModel Logical
1, // MemoryModel GLSL450
Self::op(15, entry_word_count),
exec_model,
self.fn_main_id,
u32::from_le_bytes(*b"main"),
0,
]);
out.extend_from_slice(&interface_list);
if self.stage == ShaderStage::Fragment {
out.extend_from_slice(&[Self::op(16, 3), self.fn_main_id, 7]);
}
out.extend_from_slice(&self.annotations);
out.extend_from_slice(&self.types_consts);
out.extend_from_slice(&self.globals);
out.extend_from_slice(&[Self::op(54, 5), self.ty_void, self.fn_main_id, 0, self.ty_fn_void]);
out.extend_from_slice(&self.body);
out.push(Self::op(56, 1));
out
}
}