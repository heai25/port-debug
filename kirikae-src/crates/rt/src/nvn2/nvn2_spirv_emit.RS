use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{
    AddressingModel, BuiltIn, Capability, Decoration, Dim, ExecutionMode, ExecutionModel,
    FunctionControl, ImageFormat, MemoryModel, Op, StorageClass, Word,
};

use super::ampere_lower::ShaderIrOp;

/// Emits a valid SPIR-V 1.5 binary from decoded `ShaderIrOp` instructions,
/// wired to Set 0 (bindless textures/samplers) and Set 1 (push-descriptor UBO banks).
pub fn emit_spirv_module(
    ops: &[ShaderIrOp],
    exec_model: ExecutionModel,
) -> Result<Vec<u32>, String> {
    let mut b = Builder::new();
    b.set_version(1, 5);

    // 1. Capabilities & Extensions for bindless indexing
    b.capability(Capability::Shader);
    b.capability(Capability::RuntimeDescriptorArray);
    b.capability(Capability::SampledImageArrayDynamicIndexing);
    b.extension("SPV_EXT_descriptor_indexing");
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);

    // 2. Core Scalar & Vector Types
    let ty_void = b.type_void();
    let ty_fn = b.type_function(ty_void, vec![]);
    let ty_u32 = b.type_int(32, 0);
    let ty_f32 = b.type_float(32);
    let ty_vec2f = b.type_vector(ty_f32, 2);
    let ty_vec4f = b.type_vector(ty_f32, 4);

    let const_u32_0 = b.constant_bit32(ty_u32, 0);
    let const_u32_1 = b.constant_bit32(ty_u32, 1);
    let const_u32_2 = b.constant_bit32(ty_u32, 2);
    let const_u32_3 = b.constant_bit32(ty_u32, 3);
    let const_u32_20 = b.constant_bit32(ty_u32, 20);
    let const_mask_tic = b.constant_bit32(ty_u32, 0x000F_FFFF);
    let const_mask_tsc = b.constant_bit32(ty_u32, 0x0000_0FFF);

    // 3. Set 0: Global Bindless Texture2D[] (binding 0) & Sampler[] (binding 1)
    let ty_image2d = b.type_image(ty_f32, Dim::Dim2D, 0, 0, 0, 1, ImageFormat::Unknown, None);
    let ty_runtime_images = b.type_runtime_array(ty_image2d);
    let ty_ptr_runtime_images = b.type_pointer(None, StorageClass::UniformConstant, ty_runtime_images);
    let var_textures = b.variable(ty_ptr_runtime_images, None, StorageClass::UniformConstant, None);
    b.decorate(var_textures, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
    b.decorate(var_textures, Decoration::Binding, [Operand::LiteralBit32(0)]);

    let ty_sampler = b.type_sampler();
    let ty_runtime_samplers = b.type_runtime_array(ty_sampler);
    let ty_ptr_runtime_samplers =
        b.type_pointer(None, StorageClass::UniformConstant, ty_runtime_samplers);
    let var_samplers = b.variable(
        ty_ptr_runtime_samplers,
        None,
        StorageClass::UniformConstant,
        None,
    );
    b.decorate(var_samplers, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
    b.decorate(var_samplers, Decoration::Binding, [Operand::LiteralBit32(1)]);

    let ty_sampled_image = b.type_sampled_image(ty_image2d);
    let ty_ptr_image = b.type_pointer(None, StorageClass::UniformConstant, ty_image2d);
    let ty_ptr_sampler = b.type_pointer(None, StorageClass::UniformConstant, ty_sampler);

    // 4. Set 1: Push-Descriptor UBO Banks 0..15 (`uint data[4096]`)
    let const_ubo_len = b.constant_bit32(ty_u32, 4096);
    let ty_ubo_arr = b.type_array(ty_u32, const_ubo_len);
    b.decorate(ty_ubo_arr, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);

    let ty_ubo_struct = b.type_struct(vec![ty_ubo_arr]);
    b.decorate(ty_ubo_struct, Decoration::Block, []);
    b.member_decorate(ty_ubo_struct, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);

    let ty_ptr_ubo = b.type_pointer(None, StorageClass::Uniform, ty_ubo_struct);
    let ty_ptr_ubo_u32 = b.type_pointer(None, StorageClass::Uniform, ty_u32);

    let mut ubo_vars = Vec::with_capacity(16);
    for bank in 0..16u32 {
        let var = b.variable(ty_ptr_ubo, None, StorageClass::Uniform, None);
        b.decorate(var, Decoration::DescriptorSet, [Operand::LiteralBit32(1)]);
        b.decorate(var, Decoration::Binding, [Operand::LiteralBit32(bank)]);
        ubo_vars.push(var);
    }

    // 5. Stage Output (Fragment Color RT0 or Vertex gl_Position)
    let ty_ptr_out_vec4 = b.type_pointer(None, StorageClass::Output, ty_vec4f);
    let var_out0 = b.variable(ty_ptr_out_vec4, None, StorageClass::Output, None);
    if exec_model == ExecutionModel::Vertex {
        b.decorate(var_out0, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
    } else {
        b.decorate(var_out0, Decoration::Location, [Operand::LiteralBit32(0)]);
    }

    // 6. Begin `main()` and allocate NVIDIA GPR file (R0..R254)
    let main_fn = b
        .begin_function(ty_void, None, FunctionControl::NONE, ty_fn)
        .map_err(|e| format!("{e:?}"))?;
    b.begin_block(None).map_err(|e| format!("{e:?}"))?;

    let ty_ptr_func_u32 = b.type_pointer(None, StorageClass::Function, ty_u32);
    let mut gprs = vec![0 as Word; 255];
    for reg in &mut gprs {
        *reg = b.variable(ty_ptr_func_u32, None, StorageClass::Function, Some(const_u32_0));
    }

    // Helper closures for reading/writing GPRs as u32 or f32
    let load_u32 = |b: &mut Builder, r: u8| -> Result<Word, String> {
        if r >= 255 {
            Ok(const_u32_0) // RZ
        } else {
            b.load(ty_u32, None, gprs[r as usize], None, [])
                .map_err(|e| format!("{e:?}"))
        }
    };

    let load_f32 = |b: &mut Builder, r: u8| -> Result<Word, String> {
        let u = load_u32(b, r)?;
        b.bitcast(ty_f32, None, u).map_err(|e| format!("{e:?}"))
    };

    let store_u32 = |b: &mut Builder, r: u8, val: Word| -> Result<(), String> {
        if r < 255 {
            b.store(gprs[r as usize], val, None, [])
                .map_err(|e| format!("{e:?}"))?;
        }
        Ok(())
    };

    let store_f32 = |b: &mut Builder, r: u8, val_f32: Word| -> Result<(), String> {
        let as_u32 = b.bitcast(ty_u32, None, val_f32).map_err(|e| format!("{e:?}"))?;
        store_u32(b, r, as_u32)
    };

    // 7. Lower each decoded Ampere ShaderIrOp into SPIR-V instructions
    for op in ops {
        match *op {
            ShaderIrOp::MovReg { dst, src, .. } => {
                let v = load_u32(&mut b, src)?;
                store_u32(&mut b, dst, v)?;
            }

            ShaderIrOp::LoadConst {
                dst, bank, offset, ..
            } => {
                let ubo_var = ubo_vars[(bank as usize) & 0xF];
                let word_idx = b.constant_bit32(ty_u32, offset / 4);
                let ptr = b
                    .access_chain(ty_ptr_ubo_u32, None, ubo_var, [const_u32_0, word_idx])
                    .map_err(|e| format!("{e:?}"))?;
                let val = b.load(ty_u32, None, ptr, None, []).map_err(|e| format!("{e:?}"))?;
                store_u32(&mut b, dst, val)?;
            }

            ShaderIrOp::Fadd { dst, a, b: reg_b, .. } => {
                let fa = load_f32(&mut b, a)?;
                let fb = load_f32(&mut b, reg_b)?;
                let res = b.f_add(ty_f32, None, fa, fb).map_err(|e| format!("{e:?}"))?;
                store_f32(&mut b, dst, res)?;
            }

            ShaderIrOp::Ffma { dst, a, b: reg_b, c, .. } => {
                let fa = load_f32(&mut b, a)?;
                let fb = load_f32(&mut b, reg_b)?;
                let fc = load_f32(&mut b, c)?;
                let mul = b.f_mul(ty_f32, None, fa, fb).map_err(|e| format!("{e:?}"))?;
                let res = b.f_add(ty_f32, None, mul, fc).map_err(|e| format!("{e:?}"))?;
                store_f32(&mut b, dst, res)?;
            }

            ShaderIrOp::Imad { dst, a, b: reg_b, c, .. } => {
                let ua = load_u32(&mut b, a)?;
                let ub = load_u32(&mut b, reg_b)?;
                let uc = load_u32(&mut b, c)?;
                let mul = b.i_mul(ty_u32, None, ua, ub).map_err(|e| format!("{e:?}"))?;
                let res = b.i_add(ty_u32, None, mul, uc).map_err(|e| format!("{e:?}"))?;
                store_u32(&mut b, dst, res)?;
            }

            ShaderIrOp::TexSampleBindless {
                dst_base,
                coord_base,
                handle_reg,
                ..
            } => {
                // Unpack TIC index [19:0] and TSC index [31:20] from handle_reg
                let handle = load_u32(&mut b, handle_reg)?;
                let tic_idx = b
                    .bitwise_and(ty_u32, None, handle, const_mask_tic)
                    .map_err(|e| format!("{e:?}"))?;
                let shifted = b
                    .shift_right_logical(ty_u32, None, handle, const_u32_20)
                    .map_err(|e| format!("{e:?}"))?;
                let tsc_idx = b
                    .bitwise_and(ty_u32, None, shifted, const_mask_tsc)
                    .map_err(|e| format!("{e:?}"))?;

                // Index global bindless textures[tic_idx] and samplers[tsc_idx]
                let img_ptr = b
                    .access_chain(ty_ptr_image, None, var_textures, [tic_idx])
                    .map_err(|e| format!("{e:?}"))?;
                let img = b.load(ty_image2d, None, img_ptr, None, []).map_err(|e| format!("{e:?}"))?;

                let samp_ptr = b
                    .access_chain(ty_ptr_sampler, None, var_samplers, [tsc_idx])
                    .map_err(|e| format!("{e:?}"))?;
                let samp = b
                    .load(ty_sampler, None, samp_ptr, None, [])
                    .map_err(|e| format!("{e:?}"))?;

                let sampled_img = b
                    .sampled_image(ty_sampled_image, None, img, samp)
                    .map_err(|e| format!("{e:?}"))?;

                // Build vec2(u, v) from consecutive registers [coord_base, coord_base + 1]
                let u = load_f32(&mut b, coord_base)?;
                let v = load_f32(&mut b, coord_base + 1)?;
                let uv = b
                    .composite_construct(ty_vec2f, None, [u, v])
                    .map_err(|e| format!("{e:?}"))?;

                let rgba = b
Use code with caution.
.image_sample_implicit_lod(ty_vec4f, None, sampled_img, uv, None, [])
.map_err(|e| format!("{e:?}"))?;
// Unpack RGBA vec4 into dst_base..dst_base+3
for comp in 0..4u32 {
let c_val = b
.composite_extract(ty_f32, None, rgba, [comp])
.map_err(|e| format!("{e:?}"))?;
store_f32(&mut b, dst_base.saturating_add(comp as u8), c_val)?;
}
}
ShaderIrOp::Exit => {
// Flush R0..R3 as primary output (gl_Position in VS, RT0 color in FS)
let r0 = load_f32(&mut b, 0)?;
let r1 = load_f32(&mut b, 1)?;
let r2 = load_f32(&mut b, 2)?;
let r3 = load_f32(&mut b, 3)?;
let out_vec = b
.composite_construct(ty_vec4f, None, [r0, r1, r2, r3])
.map_err(|e| format!("{e:?}"))?;
b.store(var_out0, out_vec, None, []).map_err(|e| format!("{e:?}"))?;
b.ret().map_err(|e| format!("{e:?}"))?;
break;
}
_ => {}
}
}
b.end_function().map_err(|e| format!("{e:?}"))?;
// 8. Register Entry Point & Execution Mode
let mut interfaces = vec![var_out0, var_textures, var_samplers];
interfaces.extend_from_slice(&ubo_vars);
b.entry_point(exec_model, main_fn, "main", interfaces);
if exec_model == ExecutionModel::Fragment {
b.execution_mode(main_fn, ExecutionMode::OriginUpperLeft, []);
}
Ok(b.module().assemble())
}