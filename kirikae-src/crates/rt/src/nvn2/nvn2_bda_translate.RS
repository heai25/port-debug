use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{
    Decoration, LoopControl, MemoryAccess, SelectionControl, StorageClass, Word,
};

pub const MAX_TRANSLATED_POOLS: usize = 64;

/// Host-side GPU pool mapping entry uploaded to a dedicated UBO (e.g., Set 1, Binding 15)
/// before `vkCmdDispatch`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuPoolMapEntry {
    pub guest_base: u64,
    pub guest_end: u64,
    /// Precomputed `host_vram_bda.wrapping_sub(guest_base)` so the shader only needs a single `u64` add!
    pub host_delta: u64,
    pub _pad: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuPoolTranslationTable {
    pub active_count: u32,
    pub _pad: [u32; 3],
    pub entries: [GpuPoolMapEntry; MAX_TRANSLATED_POOLS],
}

impl Default for GpuPoolTranslationTable {
    fn default() -> Self {
        Self {
            active_count: 0,
            _pad: [0; 3],
            entries: [GpuPoolMapEntry::default(); MAX_TRANSLATED_POOLS],
        }
    }
}

/// Emits the SPIR-V UBO declaration (`Set 1, Binding 15`) and inline `guest_to_host_bda`
/// translation logic for `PhysicalStorageBuffer64` `LDG`/`STG` instructions.
pub struct BdaAddressTranslator {
    ty_u32: Word,
    ty_u64: Word,
    ty_bool: Word,
    ty_ptr_phys_u32: Word,
    ty_ptr_ubo_u32: Word,
    ty_ptr_ubo_u64: Word,
    var_pool_table_ubo: Word,
}

impl BdaAddressTranslator {
    /// Declares the pool translation UBO at `Set 1, Binding 15` inside the `rspirv` module.
    pub fn new(b: &mut Builder, ty_u32: Word, ty_u64: Word, ty_bool: Word) -> Self {
        let ty_ptr_phys_u32 = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, ty_u32);

        // struct PoolEntry { u64 guest_base; u64 guest_end; u64 host_delta; u64 pad; };
        let ty_entry = b.type_struct(vec![ty_u64, ty_u64, ty_u64, ty_u64]);
        b.member_decorate(ty_entry, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        b.member_decorate(ty_entry, 1, Decoration::Offset, [Operand::LiteralBit32(8)]);
        b.member_decorate(ty_entry, 2, Decoration::Offset, [Operand::LiteralBit32(16)]);
        b.member_decorate(ty_entry, 3, Decoration::Offset, [Operand::LiteralBit32(24)]);

        let const_max_pools = b.constant_bit32(ty_u32, MAX_TRANSLATED_POOLS as u32);
        let ty_entry_arr = b.type_array(ty_entry, const_max_pools);
        b.decorate(ty_entry_arr, Decoration::ArrayStride, [Operand::LiteralBit32(32)]);

        // struct PoolTableUbo { u32 active_count; u32 pad0; u32 pad1; u32 pad2; PoolEntry entries[64]; };
        let ty_table_struct = b.type_struct(vec![ty_u32, ty_u32, ty_u32, ty_u32, ty_entry_arr]);
        b.decorate(ty_table_struct, Decoration::Block, []);
        b.member_decorate(ty_table_struct, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        b.member_decorate(ty_table_struct, 1, Decoration::Offset, [Operand::LiteralBit32(4)]);
        b.member_decorate(ty_table_struct, 2, Decoration::Offset, [Operand::LiteralBit32(8)]);
        b.member_decorate(ty_table_struct, 3, Decoration::Offset, [Operand::LiteralBit32(12)]);
        b.member_decorate(ty_table_struct, 4, Decoration::Offset, [Operand::LiteralBit32(16)]);

        let ty_ptr_ubo = b.type_pointer(None, StorageClass::Uniform, ty_table_struct);
        let ty_ptr_ubo_u32 = b.type_pointer(None, StorageClass::Uniform, ty_u32);
        let ty_ptr_ubo_u64 = b.type_pointer(None, StorageClass::Uniform, ty_u64);

        let var_pool_table_ubo = b.variable(ty_ptr_ubo, None, StorageClass::Uniform, None);
        b.decorate(
            var_pool_table_ubo,
            Decoration::DescriptorSet,
            [Operand::LiteralBit32(1)],
        );
        b.decorate(
            var_pool_table_ubo,
            Decoration::Binding,
            [Operand::LiteralBit32(15)],
        );

        Self {
            ty_u32,
            ty_u64,
            ty_bool,
            ty_ptr_phys_u32,
            ty_ptr_ubo_u32,
            ty_ptr_ubo_u64,
            var_pool_table_ubo,
        }
    }

    /// Translates `[addr_lo_u32, addr_hi_u32] + imm_offset` from a Switch 2 guest `GPUAddress`
    /// into a host `PhysicalStorageBuffer` pointer (`OpConvertUToPtr`).
    /// Returns `None` (0x0) if the guest address falls outside all mapped pools.
    pub fn emit_translate_ptr(
        &self,
        b: &mut Builder,
        addr_lo_u32: Word,
        addr_hi_u32: Word,
        imm_offset: i32,
    ) -> Result<Word, String> {
        // 1. Assemble 64-bit guest address: ((u64(hi) << 32) | u64(lo)) + imm_offset
        let lo64 = b.u_convert(self.ty_u64, None, addr_lo_u32).map_err(|e| format!("{e:?}"))?;
        let hi64 = b.u_convert(self.ty_u64, None, addr_hi_u32).map_err(|e| format!("{e:?}"))?;
        let c_32 = b.constant_bit64(self.ty_u64, 32);
        let hi_shifted = b
            .shift_left_logical(self.ty_u64, None, hi64, c_32)
            .map_err(|e| format!("{e:?}"))?;
        let mut guest_addr = b
            .bitwise_or(self.ty_u64, None, hi_shifted, lo64)
            .map_err(|e| format!("{e:?}"))?;

        if imm_offset != 0 {
            let c_off = b.constant_bit64(self.ty_u64, imm_offset as i64 as u64);
            guest_addr = b
                .i_add(self.ty_u64, None, guest_addr, c_off)
                .map_err(|e| format!("{e:?}"))?;
        }

        // 2. Load `active_count` from UBO member 0
        let c_u32_0 = b.constant_bit32(self.ty_u32, 0);
        let c_u32_1 = b.constant_bit32(self.ty_u32, 1);
        let c_u32_2 = b.constant_bit32(self.ty_u32, 2);
        let c_u32_4 = b.constant_bit32(self.ty_u32, 4);
        let c_u64_0 = b.constant_bit64(self.ty_u64, 0);

        let count_ptr = b
            .access_chain(
                self.ty_ptr_ubo_u32,
                None,
                self.var_pool_table_ubo,
                [c_u32_0],
            )
            .map_err(|e| format!("{e:?}"))?;
        let active_count = b
            .load(self.ty_u32, None, count_ptr, None, [])
            .map_err(|e| format!("{e:?}"))?;

        // 3. Emit a structured loop searching `entries[0..active_count]` for `guest_base <= guest_addr < guest_end`
        let ty_ptr_func_u32 = b.type_pointer(None, StorageClass::Function, self.ty_u32);
        let ty_ptr_func_u64 = b.type_pointer(None, StorageClass::Function, self.ty_u64);
        let var_idx = b.variable(ty_ptr_func_u32, None, StorageClass::Function, Some(c_u32_0));
        let var_host_addr = b.variable(ty_ptr_func_u64, None, StorageClass::Function, Some(c_u64_0));

        let header_lbl = b.id();
        let body_lbl = b.id();
        let match_lbl = b.id();
        let next_lbl = b.id();
        let continue_lbl = b.id();
        let merge_lbl = b.id();

        b.branch(header_lbl).map_err(|e| format!("{e:?}"))?;

        b.begin_block(Some(header_lbl)).map_err(|e| format!("{e:?}"))?;
        let idx = b.load(self.ty_u32, None, var_idx, None, []).map_err(|e| format!("{e:?}"))?;
        let in_bounds = b
            .u_less_than(self.ty_bool, None, idx, active_count)
            .map_err(|e| format!("{e:?}"))?;
        b.loop_merge(merge_lbl, continue_lbl, LoopControl::NONE, [])
            .map_err(|e| format!("{e:?}"))?;
        b.branch_conditional(in_bounds, body_lbl, merge_lbl, [])
            .map_err(|e| format!("{e:?}"))?;

        // Loop body: load `entries[idx].guest_base` & `entries[idx].guest_end`
        b.begin_block(Some(body_lbl)).map_err(|e| format!("{e:?}"))?;
        let base_ptr = b
            .access_chain(
                self.ty_ptr_ubo_u64,
                None,
                self.var_pool_table_ubo,
                [c_u32_4, idx, c_u32_0],
            )
            .map_err(|e| format!("{e:?}"))?;
        let guest_base = b
            .load(self.ty_u64, None, base_ptr, None, [])
            .map_err(|e| format!("{e:?}"))?;

        let end_ptr = b
            .access_chain(
                self.ty_ptr_ubo_u64,
                None,
                self.var_pool_table_ubo,
                [c_u32_4, idx, c_u32_1],
            )
            .map_err(|e| format!("{e:?}"))?;
        let guest_end = b
            .load(self.ty_u64, None, end_ptr, None, [])
            .map_err(|e| format!("{e:?}"))?;

        let ge_base = b
            .u_greater_than_equal(self.ty_bool, None, guest_addr, guest_base)
            .map_err(|e| format!("{e:?}"))?;
        let lt_end = b
            .u_less_than(self.ty_bool, None, guest_addr, guest_end)
            .map_err(|e| format!("{e:?}"))?;
        let is_match = b
            .logical_and(self.ty_bool, None, ge_base, lt_end)
            .map_err(|e| format!("{e:?}"))?;

        b.selection_merge(next_lbl, SelectionControl::NONE)
            .map_err(|e| format!("{e:?}"))?;
        b.branch_conditional(is_match, match_lbl, next_lbl, [])
            .map_err(|e| format!("{e:?}"))?;

        // Match block: `host_addr = guest_addr + entries[idx].host_delta` and break
        b.begin_block(Some(match_lbl)).map_err(|e| format!("{e:?}"))?;
        let delta_ptr = b
            .access_chain(
                self.ty_ptr_ubo_u64,
                None,
                self.var_pool_table_ubo,
                [c_u32_4, idx, c_u32_2],
            )
            .map_err(|e| format!("{e:?}"))?;
        let host_delta = b
            .load(self.ty_u64, None, delta_ptr, None, [])
            .map_err(|e| format!("{e:?}"))?;
        let translated = b
            .i_add(self.ty_u64, None, guest_addr, host_delta)
            .map_err(|e| format!("{e:?}"))?;
        b.store(var_host_addr, translated, None, [])
            .map_err(|e| format!("{e:?}"))?;
        b.branch(merge_lbl).map_err(|e| format!("{e:?}"))?;

        // Next block -> Continue block (`idx += 1`)
        b.begin_block(Some(next_lbl)).map_err(|e| format!("{e:?}"))?;
        b.branch(continue_lbl).map_err(|e| format!("{e:?}"))?;


Use code with caution.
b.begin_block(Some(continue_lbl)).map_err(|e| format!("{e:?}"))?;
let idx_next = b
.i_add(self.ty_u32, None, idx, c_u32_1)
.map_err(|e| format!("{e:?}"))?;
b.store(var_idx, idx_next, None, []).map_err(|e| format!("{e:?}"))?;
b.branch(header_lbl).map_err(|e| format!("{e:?}"))?;
// Merge block: cast translated u64 into a PhysicalStorageBuffer pointer
b.begin_block(Some(merge_lbl)).map_err(|e| format!("{e:?}"))?;
let final_host_u64 = b
.load(self.ty_u64, None, var_host_addr, None, [])
.map_err(|e| format!("{e:?}"))?;
b.convert_u_to_ptr(self.ty_ptr_phys_u32, None, final_host_u64)
.map_err(|e| format!("{e:?}"))
}
}
