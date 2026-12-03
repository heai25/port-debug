/ Memory, Descriptors & Command Decoding
pub mod nvn2_mem;
pub mod pipeline;
pub mod shadow;

pub mod nvn2_bindless;
pub mod nvn2_pushbuf;
pub mod nvn2_dma_gob;
pub mod nvn2_usnap_wire;

// Ampere Shader Translation & rspirv Emission
pub mod ampere_lower;
pub mod nvn2_shader_header;
pub mod nvn2_compute_qmd;
pub mod nvn2_spirv_emit;
pub mod nvn2_spirv_pred;
pub mod nvn2_spirv_vertex_io;
pub mod nvn2_spirv_frag_io;
pub mod nvn2_spirv_compute;
pub mod nvn2_bda_translate;

// Vulkan Pipeline State, Sync & Replay Orchestration
pub mod nvn2_pipeline_layout;
pub mod nvn2_sync_present;
pub mod nvn2_dynamic_state;
pub mod nvn2_clear;
pub mod nvn2_replay_engine;

// Re-export core types so `use crate::nvn2::*;` brings the entire stack into scope
pub use ampere_lower::{decode_ampere_stream, AmpereWord, CompareOp, ShaderIrOp};
pub use nvn2_bda_translate::{
    BdaAddressTranslator, GpuPoolMapEntry, GpuPoolTranslationTable, MAX_TRANSLATED_POOLS,
};
pub use nvn2_bindless::{
    unpack_bindless_handle, BindlessDescriptorSync, RawTicHeader, RawTscHeader,
    DESCRIPTOR_STRIDE,
};
pub use nvn2_clear::{clear_method, ClearState};
pub use nvn2_compute_qmd::{AmpereComputeQmd, QmdConstBuffer};
pub use nvn2_dma_gob::{
    deswizzle_block_linear_2d, dma_method, gob_block_linear_offset, swizzle_to_block_linear_2d,
    DmaCopyState, DmaTransferKind, GOB_HEIGHT_ROWS, GOB_SIZE_BYTES, GOB_WIDTH_BYTES,
};
pub use nvn2_dynamic_state::{BoundRenderTarget, DynamicPipelineState};
pub use nvn2_mem::{GpuAddressSpace, Nvn2MemoryPool};
pub use nvn2_pipeline_layout::{
    Nvn2PipelineLayout, MAX_BINDLESS_SAMPLERS, MAX_BINDLESS_TEXTURES,
};
pub use nvn2_pushbuf::{hw_method, GpFifoEntry, MethodHeader, PushbufferState};
pub use nvn2_replay_engine::Nvn2ReplayEngine;
pub use nvn2_shader_header::{
    parse_gpu_shader_blob, NvidiaSph, Nvn2ShaderStage, ParsedNvn2Shader,
};
pub use nvn2_spirv_compute::{AmpereSysReg, ComputeIoMap, ComputeIrOp};
pub use nvn2_spirv_emit::emit_spirv_module;
pub use nvn2_spirv_frag_io::{FragmentIoMap, InterpMode};
pub use nvn2_spirv_pred::{emit_fsetp, emit_isetp, emit_pc_switch_loop, PredicateFile};
pub use nvn2_spirv_vertex_io::VertexIoMap;
pub use nvn2_sync_present::{nvn2_sync_wait, Nvn2Queue, Nvn2Sync, Nvn2WindowBridge};
pub use nvn2_usnap_wire::{ReplayContext, ResolvedGuestSlice};
