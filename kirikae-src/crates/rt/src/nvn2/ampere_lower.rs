use std::collections::BTreeSet;

/// Descriptor Set 0 binding constants matching `crates\rt\src\nvn\pipeline.rs`.
pub const SET_INDEX: u32 = 0;
pub const UBO_BINDING_START: u32 = 0;
pub const UBO_BINDING_COUNT: u32 = 16; // Bindings 0..=15
pub const BINDLESS_SAMPLER_BINDING: u32 = 16;
pub const GLOBAL_SSBO_BINDING: u32 = 17;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum StageInput {
    Position,
    Location(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum StageOutput {
    Position,
    Location(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DescriptorBinding {
    Ubo(u32),             // Set 0, Binding 0..=15
    BindlessSamplerArray, // Set 0, Binding 16
    GlobalSsbo,           // Set 0, Binding 17
}

/// Decoded Ampere instruction operands produced by the decoder.
#[derive(Debug, Clone)]
pub enum AmpereInst {
    /// `ALD dst, [attr_addr + offset]` — Attribute Load
    Ald {
        dst: u8,
        attr_offset: u32,
        is_builtin_pos: bool,
    },
    /// `AST [attr_addr + offset], src` — Attribute Store
    Ast {
        attr_offset: u32,
        src: u8,
        is_builtin_pos: bool,
    },
    /// `LDC dst, c[bank][offset]` — Load Constant Buffer
    LoadConst {
        dst: u8,
        bank: u32,
        byte_offset: u32,
    },
    /// `FADD dst, src_a, src_b` where `src_b` may be a constant buffer `c[bank][offset]`
    FAddConst {
        dst: u8,
        src_a: u8,
        bank: u32,
        byte_offset: u32,
    },
    /// `FFMA dst, src_a, src_b, src_c` with constant buffer `SrcB`
    FFmaConst {
        dst: u8,
        src_a: u8,
        bank: u32,
        byte_offset: u32,
        src_c: u8,
    },
    /// `TEX dst, coord_reg, handle_const_offset` — Texture Sample
    TexSample {
        dst: u8,
        coord_reg: u8,
        handle_bank: u32,
        handle_offset: u32,
    },
    /// `LDG / STG` — Global Memory Access (routed to Global SSBO Binding 17)
    GlobalMem {
        dst_or_src: u8,
        addr_reg: u8,
        is_store: bool,
    },
    /// `EXIT`
    Exit,
}

/// Lowered IR operations ready for SPIR-V emission.
#[derive(Debug, Clone)]
pub enum LoweredOp {
    ReadInput {
        dst_reg: u8,
        input: StageInput,
        component: u32,
    },
    WriteOutput {
        output: StageOutput,
        component: u32,
        src_reg: u8,
    },
    ReadUboWord {
        dst_reg: u8,
        binding: u32,
        word_offset: u32,
    },
    ReadGlobalSsboWord {
        dst_reg: u8,
        byte_addr_reg: u8,
        byte_offset: u32,
    },
    WriteGlobalSsboWord {
        byte_addr_reg: u8,
        byte_offset: u32,
        src_reg: u8,
    },
    FAdd {
        dst_reg: u8,
        lhs_reg: u8,
        rhs_reg: u8,
    },
    FFma {
        dst_reg: u8,
        a_reg: u8,
        b_reg: u8,
        c_reg: u8,
    },
    SampleBindlessTexture {
        dst_reg: u8,
        coord_reg: u8,
        handle_reg: u8,
    },
    Return,
}

/// Complete lowered module metadata used to declare SPIR-V `OpVariable`s and `OpDecorate`s.
#[derive(Debug, Clone)]
pub struct LoweredShader {
    pub stage: ShaderStage,
    pub inputs: BTreeSet<StageInput>,
    pub outputs: BTreeSet<StageOutput>,
    pub descriptors: BTreeSet<DescriptorBinding>,
    pub ops: Vec<LoweredOp>,
}

pub struct AmpereLowerer {
    stage: ShaderStage,
    inputs: BTreeSet<StageInput>,
    outputs: BTreeSet<StageOutput>,
    descriptors: BTreeSet<DescriptorBinding>,
    ops: Vec<LoweredOp>,
    next_temp_reg: u8,
}

impl AmpereLowerer {
    pub fn new(stage: ShaderStage) -> Self {
        Self {
            stage,
            inputs: BTreeSet::new(),
            outputs: BTreeSet::new(),
            descriptors: BTreeSet::new(),
            ops: Vec::new(),
            next_temp_reg: 200, // Scratch virtual registers above architectural R0..R199
        }
    }

    fn alloc_temp(&mut self) -> u8 {
        let r = self.next_temp_reg;
        self.next_temp_reg = self.next_temp_reg.wrapping_add(1).max(200);
        r
    }

    /// Maps NVN attribute byte offset to Vulkan `Location(N)` or `BuiltIn Position`.
    /// Standard NVN generic attribute layout:
    /// - `0x70..=0x7F`: Position (`BuiltIn Position`)
    /// - `0x80+`: Generic attributes at `(offset - 0x80) / 16`
    fn resolve_attr(attr_offset: u32, is_builtin_pos: bool) -> (StageInput, StageOutput, u32) {
        let component = (attr_offset % 16) / 4;
        if is_builtin_pos || (0x70..0x80).contains(&attr_offset) {
            (StageInput::Position, StageOutput::Position, component)
        } else {
            let loc = attr_offset.saturating_sub(0x80) / 16;
            (StageInput::Location(loc), StageOutput::Location(loc), component)
        }
    }

    /// Emits a constant buffer read from `Set 0, Binding N` (or falls back to Global SSBO 17
    /// if the constant bank exceeds the 16 UBO slots).
    fn emit_const_load(&mut self, dst_reg: u8, bank: u32, byte_offset: u32) {
        if bank < UBO_BINDING_COUNT {
            let binding = UBO_BINDING_START + bank;
            self.descriptors.insert(DescriptorBinding::Ubo(binding));
            self.ops.push(LoweredOp::ReadUboWord {
                dst_reg,
                binding,
                word_offset: byte_offset / 4,
            });
        } else {
            // Banks >= 16 spill into Global SSBO (Binding 17)
            self.descriptors.insert(DescriptorBinding::GlobalSsbo);
            let addr_temp = self.alloc_temp();
            self.ops.push(LoweredOp::ReadGlobalSsboWord {
                dst_reg,
                byte_addr_reg: addr_temp,
                byte_offset,
            });
        }
    }

    pub fn lower_instruction(&mut self, inst: &AmpereInst) {
        match *inst {
            AmpereInst::Ald {
                dst,
                attr_offset,
                is_builtin_pos,
            } => {
                let (input, _, component) = Self::resolve_attr(attr_offset, is_builtin_pos);
                self.inputs.insert(input);
                self.ops.push(LoweredOp::ReadInput {
                    dst_reg: dst,
                    input,
                    component,
                });
            }

            AmpereInst::Ast {
                attr_offset,
                src,
                is_builtin_pos,
            } => {
                let (_, output, component) = Self::resolve_attr(attr_offset, is_builtin_pos);
                self.outputs.insert(output);
                self.ops.push(LoweredOp::WriteOutput {
                    output,
                    component,
                    src_reg: src,
                });
            }

            AmpereInst::LoadConst {
                dst,
                bank,
                byte_offset,
            } => {
                self.emit_const_load(dst, bank, byte_offset);
            }

            AmpereInst::FAddConst {
                dst,
                src_a,
                bank,
                byte_offset,
            } => {
                let const_tmp = self.alloc_temp();
                self.emit_const_load(const_tmp, bank, byte_offset);
                self.ops.push(LoweredOp::FAdd {
                    dst_reg: dst,
                    lhs_reg: src_a,
                    rhs_reg: const_tmp,
                });
            }

            AmpereInst::FFmaConst {
                dst,
                src_a,
                bank,
                byte_offset,
                src_c,
            } => {
                let const_tmp = self.alloc_temp();
                self.emit_const_load(const_tmp, bank, byte_offset);
                self.ops.push(LoweredOp::FFma {
                    dst_reg: dst,
                    a_reg: src_a,
                    b_reg: const_tmp,
                    c_reg: src_c,
                });
            }

            AmpereInst::TexSample {
                dst,
                coord_reg,
                handle_bank,
                handle_offset,
            } => {
                self.descriptors
                    .insert(DescriptorBinding::BindlessSamplerArray);
                let handle_reg = self.alloc_temp();
                self.emit_const_load(handle_reg, handle_bank, handle_offset);
                self.ops.push(LoweredOp::SampleBindlessTexture {
                    dst_reg: dst,
                    coord_reg,
                    handle_reg,
                });
            }

            AmpereInst::GlobalMem {
                dst_or_src,
                addr_reg,
                is_store,
            } => {
                self.descriptors.insert(DescriptorBinding::GlobalSsbo);
                if is_store {
                    self.ops.push(LoweredOp::WriteGlobalSsboWord {
                        byte_addr_reg: addr_reg,
                        byte_offset: 0,
                        src_reg: dst_or_src,
                    });
                } else {
                    self.ops.push(LoweredOp::ReadGlobalSsboWord {
                        dst_reg: dst_or_src,
                        byte_addr_reg: addr_reg,
                        byte_offset: 0,
                    });
                }
            }

            AmpereInst::Exit => {
                self.ops.push(LoweredOp::Return);
            }
        }
    }

    pub fn finish(self) -> LoweredShader {
        LoweredShader {
            stage: self.stage,
            inputs: self.inputs,
            outputs: self.outputs,
            descriptors: self.descriptors,
            ops: self.ops,
        }
    }
}

pub fn lower_ampere_program(stage: ShaderStage, instructions: &[AmpereInst]) -> LoweredShader {
    let mut lowerer = AmpereLowerer::new(stage);
    for inst in instructions {
        lowerer.lower_instruction(inst);
    }
    lowerer.finish()
}