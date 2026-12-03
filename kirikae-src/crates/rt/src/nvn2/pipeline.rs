use ash::vk;
use std::ffi::CStr;

pub const UBO_BINDING_START: u32 = 0;
pub const UBO_BINDING_COUNT: u32 = 16; // Bindings 0..=15
pub const BINDLESS_SAMPLER_BINDING: u32 = 16;
pub const GLOBAL_SSBO_BINDING: u32 = 17;
pub const MAX_BINDLESS_TEXTURES: u32 = 4096;

pub struct NvnPipelineResources {
    pub descriptor_set_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
}

impl NvnPipelineResources {
    /// Creates the Set 0 VkDescriptorSetLayout and VkPipelineLayout matching the SPIR-V emitter:
    /// - Bindings 0..=15: UNIFORM_BUFFER (Vertex + Fragment + Compute)
    /// - Binding 16: COMBINED_IMAGE_SAMPLER array (Bindless / Partially Bound / Update After Bind)
    /// - Binding 17: STORAGE_BUFFER (Global SSBO for raw memory / LoadConst fallback)
    pub unsafe fn new(device: &ash::Device) -> Result<Self, vk::Result> {
        let mut bindings = Vec::with_capacity(18);
        let mut binding_flags = Vec::with_capacity(18);

        let all_stages = vk::ShaderStageFlags::VERTEX
            | vk::ShaderStageFlags::FRAGMENT
            | vk::ShaderStageFlags::COMPUTE;

        // 1. Bindings 0..=15: Per-stage / NVN constant buffer UBO slots
        for binding in UBO_BINDING_START..(UBO_BINDING_START + UBO_BINDING_COUNT) {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(all_stages),
            );
            binding_flags.push(vk::DescriptorBindingFlags::empty());
        }

        // 2. Binding 16: Bindless combined image samplers
        bindings.push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_SAMPLER_BINDING)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(MAX_BINDLESS_TEXTURES)
                .stage_flags(all_stages),
        );
        binding_flags.push(
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
        );

        // 3. Binding 17: Global SSBO
        bindings.push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(GLOBAL_SSBO_BINDING)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(all_stages),
        );
        binding_flags.push(vk::DescriptorBindingFlags::empty());

        let mut flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);

        let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&bindings)
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .push_next(&mut flags_info);

        let descriptor_set_layout = device.create_descriptor_set_layout(&set_layout_info, None)?;

        let set_layouts = [descriptor_set_layout];
        let pipeline_layout_info =
            vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);

        let pipeline_layout = match device.create_pipeline_layout(&pipeline_layout_info, None) {
            Ok(layout) => layout,
            Err(err) => {
                device.destroy_descriptor_set_layout(descriptor_set_layout, None);
                return Err(err);
            }
        };

        Ok(Self {
            descriptor_set_layout,
            pipeline_layout,
        })
    }

    pub unsafe fn destroy(&self, device: &ash::Device) {
        device.destroy_pipeline_layout(self.pipeline_layout, None);
        device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
    }
}

/// Wraps `vkCreateShaderModule` directly from a SPIR-V word slice (`&[u32]`)
/// produced by your SPIR-V emitter.
pub unsafe fn create_shader_module(
    device: &ash::Device,
    spirv_words: &[u32],
) -> Result<vk::ShaderModule, vk::Result> {
    let create_info = vk::ShaderModuleCreateInfo::default().code(spirv_words);
    device.create_shader_module(&create_info, None)
}

/// Compiles vertex & fragment SPIR-V slices via `ash` and builds a `vk::Pipeline`
/// using the Set 0 `NvnPipelineResources` layout and dynamic NVN pipeline states.
pub unsafe fn create_nvn_graphics_pipeline(
    device: &ash::Device,
    resources: &NvnPipelineResources,
    render_pass: vk::RenderPass,
    vert_spirv: &[u32],
    frag_spirv: &[u32],
    vertex_input: &vk::PipelineVertexInputStateCreateInfo,
    topology: vk::PrimitiveTopology,
    rasterizer: &vk::PipelineRasterizationStateCreateInfo,
    depth_stencil: &vk::PipelineDepthStencilStateCreateInfo,
    color_blend: &vk::PipelineColorBlendStateCreateInfo,
    pipeline_cache: vk::PipelineCache,
) -> Result<vk::Pipeline, vk::Result> {
    let vert_module = create_shader_module(device, vert_spirv)?;
    let frag_module = match create_shader_module(device, frag_spirv) {
        Ok(m) => m,
        Err(e) => {
            device.destroy_shader_module(vert_module, None);
            return Err(e);
        }
    };

    let entry_name = CStr::from_bytes_with_nul_unchecked(b"main\0");

    let shader_stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_module)
            .name(entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_module)
            .name(entry_name),
    ];

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(topology)
        .primitive_restart_enable(false);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);

    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&shader_stages)
        .vertex_input_state(vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(rasterizer)
        .multisample_state(&multisample)
        .depth_stencil_state(depth_stencil)
        .color_blend_state(color_blend)
        .dynamic_state(&dynamic_state)
        .layout(resources.pipeline_layout)
        .render_pass(render_pass)
        .subpass(0);

    let result = device.create_graphics_pipelines(pipeline_cache, &[pipeline_info], None);

    device.destroy_shader_module(frag_module, None);
    device.destroy_shader_module(vert_module, None);

    match result {
        Ok(pipelines) => Ok(pipelines[0]),
        Err((_, err)) => Err(err),
    }
}