use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{
    BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, MemorySemantics, Scope,
    StorageClass, Word,
};

/// NVIDIA Ampere Special Register (SR) IDs read via `S2R` (`0x919`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmpereSysReg {
    LaneId = 0x00,
    TidX = 0x21,
    TidY = 0x22,
    TidZ = 0x23,
    CtaIdX = 0x25,
    CtaIdY = 0x26,
    CtaIdZ = 0x27,
}

/// Compute-specific IR instructions decoded from Ampere SASS (`SM86`/`SM87`).
#[derive(Debug)]
pub enum ComputeIrOp {
    /// Read system register (`S2R dst, sr`)
    ReadSysReg { dst: u8, sr: AmpereSysReg },
    /// Load 32-bit word from workgroup shared memory (`LDS dst, [addr_reg + offset]`)
    LoadShared32 { dst: u8, addr_reg: u8, offset: u32 },
    /// Store 32-bit word to workgroup shared memory (`STS [addr_reg + offset], src`)
    StoreShared32 { addr_reg: u8, offset: u32, src: u8 },
    /// Workgroup execution & shared memory barrier (`BAR.SYNC 0`)
    WorkgroupBarrier,
    /// Load 32-bit word from 64-bit global GPUAddress `[addr_lo_reg, addr_lo_reg + 1] + offset` (`LDG.E`)
    LoadGlobal32 { dst: u8, addr_lo_reg: u8, offset: i32 },
    /// Store 32-bit word to 64-bit global GPUAddress `[addr_lo_reg, addr_lo_reg + 1] + offset` (`STG.E`)
    StoreGlobal32 { addr_lo_reg: u8, offset: i32, src: u8 },
}

/// Holds SPIR-V built-in variables, shared memory array, and PhysicalStorageBuffer64 pointer types
/// for lowering Ampere Compute shaders.
pub struct ComputeIoMap {
    ty_u32: Word,
    ty_u64: Word,
    ty_vec3u: Word,
    ty_ptr_shared_u32: Word,
    ty_ptr_phys_u32: Word,

    var_local_id: Word,
    var_workgroup_id: Word,
    var_subgroup_lane: Word,
    var_shared_mem: Option<Word>,
}

impl ComputeIoMap {
    /// Declares compute built-ins (`LocalInvocationId`, `WorkgroupId`, `SubgroupLocalInvocationId`),
    /// workgroup shared memory array (if `shared_mem_bytes > 0`), and `PhysicalStorageBuffer` pointer types.
    /// Note: Enable `AddressingModel::PhysicalStorageBuffer64` + `Capability::PhysicalStorageBufferAddresses`
    /// + `Capability::GroupNonUniform` on the module `Builder`.
    pub fn new(b: &mut Builder, ty_u32: Word, shared_mem_bytes: u32) -> Self {
        let ty_u64 = b.type_int(64, 0);
        let ty_vec3u = b.type_vector(ty_u32, 3);
        let ty_ptr_in_vec3u = b.type_pointer(None, StorageClass::Input, ty_vec3u);
        let ty_ptr_in_u32 = b.type_pointer(None, StorageClass::Input, ty_u32);
        let ty_ptr_shared_u32 = b.type_pointer(None, StorageClass::Workgroup, ty_u32);

        // PhysicalStorageBuffer pointer for 64-bit BDA global loads/stores (LDG/STG)
        let ty_ptr_phys_u32 = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, ty_u32);

        let var_local_id = b.variable(ty_ptr_in_vec3u, None, StorageClass::Input, None);
        b.decorate(
            var_local_id,
            Decoration::BuiltIn,
            [Operand::BuiltIn(BuiltIn::LocalInvocationId)],
        );

        let var_workgroup_id = b.variable(ty_ptr_in_vec3u, None, StorageClass::Input, None);
        b.decorate(
            var_workgroup_id,
            Decoration::BuiltIn,
            [Operand::BuiltIn(BuiltIn::WorkgroupId)],
        );

        let var_subgroup_lane = b.variable(ty_ptr_in_u32, None, StorageClass::Input, None);
        b.decorate(
            var_subgroup_lane,
            Decoration::BuiltIn,
            [Operand::BuiltIn(BuiltIn::SubgroupLocalInvocationId)],
        );

        let var_shared_mem = if shared_mem_bytes > 0 {
            let word_count = ((shared_mem_bytes + 3) / 4).max(1);
            let const_len = b.constant_bit32(ty_u32, word_count);
            let ty_arr = b.type_array(ty_u32, const_len);
            let ty_ptr_arr = b.type_pointer(None, StorageClass::Workgroup, ty_arr);
            Some(b.variable(ty_ptr_arr, None, StorageClass::Workgroup, None))
        } else {
            None
        };

        Self {
            ty_u32,
            ty_u64,
            ty_vec3u,
            ty_ptr_shared_u32,
            ty_ptr_phys_u32,
            var_local_id,
            var_workgroup_id,
            var_subgroup_lane,
            var_shared_mem,
        }
    }

    /// Emits `LocalSize` execution mode on the compute entry point using `qmd.cta_dimensions()`.
    pub fn apply_entry_point_modes(
        &self,
        b: &mut Builder,
        main_fn: Word,
        cta_dims: [u32; 3],
    ) {
        let mut interfaces = vec![
            self.var_local_id,
            self.var_workgroup_id,
            self.var_subgroup_lane,
        ];
        if let Some(smem) = self.var_shared_mem {
            interfaces.push(smem);
        }

        b.entry_point(ExecutionModel::GLCompute, main_fn, "main", interfaces);
        b.execution_mode(
            main_fn,
            ExecutionMode::LocalSize,
            [
                cta_dims[0].max(1),
                cta_dims[1].max(1),
                cta_dims[2].max(1),
            ],
        );
    }

    /// Lowers `S2R` into a `u32` SSA ID.
    pub fn emit_s2r(&self, b: &mut Builder, sr: AmpereSysReg) -> Result<Word, String> {
        let (vec_var, comp) = match sr {
            AmpereSysReg::LaneId => {
                return b
                    .load(self.ty_u32, None, self.var_subgroup_lane, None, [])
                    .map_err(|e| format!("{e:?}"));
            }
            AmpereSysReg::TidX => (self.var_local_id, 0),
            AmpereSysReg::TidY => (self.var_local_id, 1),
            AmpereSysReg::TidZ => (self.var_local_id, 2),
            AmpereSysReg::CtaIdX => (self.var_workgroup_id, 0),
            AmpereSysReg::CtaIdY => (self.var_workgroup_id, 1),
            AmpereSysReg::CtaIdZ => (self.var_workgroup_id, 2),
        };

        let vec_val = b
            .load(self.ty_vec3u, None, vec_var, None, [])
            .map_err(|e| format!("{e:?}"))?;
        b.composite_extract(self.ty_u32, None, vec_val, [comp])
            .map_err(|e| format!("{e:?}"))
    }

    /// Lowers `LDS` (shared memory load) at `(byte_addr_ssa + imm_offset) >> 2`.
    pub fn emit_lds32(
        &self,
        b: &mut Builder,
        addr_u32: Word,
        imm_offset: u32,
    ) -> Result<Word, String> {
        let Some(smem_var) = self.var_shared_mem else {
            return Ok(b.constant_bit32(self.ty_u32, 0));
        };
        let word_idx = self.shared_word_index(b, addr_u32, imm_offset)?;
        let ptr = b
            .access_chain(self.ty_ptr_shared_u32, None, smem_var, [word_idx])
            .map_err(|e| format!("{e:?}"))?;
        b.load(self.ty_u32, None, ptr, None, [])
            .map_err(|e| format!("{e:?}"))
    }

    /// Lowers `STS` (shared memory store) at `(byte_addr_ssa + imm_offset) >> 2`.
    pub fn emit_sts32(
        &self,
        b: &mut Builder,
        addr_u32: Word,
        imm_offset: u32,
        val_u32: Word,
    ) -> Result<(), String> {
        let Some(smem_var) = self.var_shared_mem else {
            return Ok(());
        };
        let word_idx = self.shared_word_index(b, addr_u32, imm_offset)?;
        let ptr = b
            .access_chain(self.ty_ptr_shared_u32, None, smem_var, [word_idx])
            .map_err(|e| format!("{e:?}"))?;
        b.store(ptr, val_u32, None, [])
            .map_err(|e| format!("{e:?}"))
    }

    /// Lowers `BAR.SYNC` to a SPIR-V Workgroup control & memory barrier.
    pub fn emit_workgroup_barrier(&self, b: &mut Builder) -> Result<(), String> {
        let scope_wg = b.constant_bit32(self.ty_u32, Scope::Workgroup as u32);
        let semantics = b.constant_bit32(
            self.ty_u32,
            (MemorySemantics::WORKGROUP_MEMORY | MemorySemantics::ACQUIRE_RELEASE).bits(),
        );
        b.control_barrier(scope_wg, scope_wg, semantics)
            .map_err(|e| format!("{e:?}"))
    }

    /// Lowers 64-bit global `LDG.E` via `PhysicalStorageBuffer` (`OpConvertUToPtr`).
    pub fn emit_ldg32(
        &self,
        b: &mut Builder,
        addr_lo_u32: Word,
        addr_hi_u32: Word,
        imm_offset: i32,
    ) -> Result<Word, String> {
        let ptr = self.make_global_ptr(b, addr_lo_u32, addr_hi_u32, imm_offset)?;
        // PhysicalStorageBuffer loads require `Aligned` memory operand (4 bytes)
        b.load(
            self.ty_u32,
            None,
            ptr,
            Some(rspirv::spirv::MemoryAccess::ALIGNED),
            [Operand::LiteralBit32(4)],
        )
        .map_err(|e| format!("{e:?}"))
    }

    /// Lowers 64-bit global `STG.E` via `PhysicalStorageBuffer` (`OpConvertUToPtr`).
    pub fn emit_stg32(
        &self,
        b: &mut Builder,
        addr_lo_u32: Word,
        addr_hi_u32: Word,
        imm_offset: i32,
        val_u32: Word,
    ) -> Result<(), String> {
        let ptr = self.make_global_ptr(b, addr_lo_u32, addr_hi_u32, imm_offset)?;
        b.store(
            ptr,
            val_u32,
            Some(rspirv::spirv::MemoryAccess::ALIGNED),
            [Operand::LiteralBit32(4)],
        )
        .map_err(|e| format!("{e:?}"))
    }

    fn shared_word_index(
        &self,
        b: &mut Builder,
        addr_u32: Word,
        imm_offset: u32,
    ) -> Result<Word, String> {
        let byte_addr = if imm_offset > 0 {
            let c_off = b.constant_bit32(self.ty_u32, imm_offset);
            b.i_add(self.ty_u32, None, addr_u32, c_off)
                .map_err(|e| format!("{e:?}"))?
        } else {
            addr_u32
        };
        let c_shift2 = b.constant_bit32(self.ty_u32, 2);
        b.shift_right_logical(self.ty_u32, None, byte_addr, c_shift2)
            .map_err(|e| format!("{e:?}"))
    }

    fn make_global_ptr(
        &self,
        b: &mut Builder,
        addr_lo_u32: Word,
        addr_hi_u32: Word,
        imm_offset: i32,
    ) -> Result<Word, String> {
        let lo64 = b

Use code with caution.
.u_convert(self.ty_u64, None, addr_lo_u32)
.map_err(|e| format!("{e:?}"))?;
let hi64 = b
.u_convert(self.ty_u64, None, addr_hi_u32)
.map_err(|e| format!("{e:?}"))?;
let c_32 = b.constant_bit64(self.ty_u64, 32);
let hi_shifted = b
.shift_left_logical(self.ty_u64, None, hi64, c_32)
.map_err(|e| format!("{e:?}"))?;
let mut addr64 = b
.bitwise_or(self.ty_u64, None, hi_shifted, lo64)
.map_err(|e| format!("{e:?}"))?;
if imm_offset != 0 {
let c_off = b.constant_bit64(self.ty_u64, imm_offset as i64 as u64);
addr64 = b
.i_add(self.ty_u64, None, addr64, c_off)
.map_err(|e| format!("{e:?}"))?;
}
b.convert_u_to_ptr(self.ty_ptr_phys_u32, None, addr64)
.map_err(|e| format!("{e:?}"))
}
}