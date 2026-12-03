use ash::{vk, Device};

pub const MAX_BINDLESS_TEXTURES: u32 = 65_536;
pub const MAX_BINDLESS_SAMPLERS: u32 = 4_096;

/// Universal NVN2 Vulkan pipeline layout & global bindless descriptor set
/// shared across all translated Graphics and Compute pipelines.
pub struct Nvn2PipelineLayout {
    pub set0_bindless_layout: vk::DescriptorSetLayout,
    pub set1_vs_cs_ubo_layout: vk::DescriptorSetLayout,
    pub set2_fs_ubo_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,

    pub bindless_pool: vk::DescriptorPool,
    pub bindless_set0: vk::DescriptorSet,
}

impl Nvn2PipelineLayout {
    pub unsafe fn new(device: &Device) -> Result<Self, vk::Result> {
        // -----------------------------------------------------------------
        // 1. Set 0: Global Bindless Textures (binding 0) & Samplers (binding 1)
        // -----------------------------------------------------------------
        let set0_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(MAX_BINDLESS_TEXTURES)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(MAX_BINDLESS_SAMPLERS)
                .stage_flags(vk::ShaderStageFlags::ALL),
        ];

        let binding_flags = [
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
                | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
        ];

        let mut flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);

        let set0_info = vk::DescriptorSetLayoutCreateInfo::default()
            .push_next(&mut flags_info)
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&set0_bindings);

        let set0_bindless_layout = device.create_descriptor_set_layout(&set0_info, None)?;

        // -----------------------------------------------------------------
        // 2. Set 1 (VS + CS) & Set 2 (FS): Push-Descriptor UBO Banks 0..15
        // -----------------------------------------------------------------
        let mut vs_cs_bindings = Vec::with_capacity(16);
        let mut fs_bindings = Vec::with_capacity(16);

        for bank in 0..16u32 {
            vs_cs_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(bank)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::COMPUTE),
            );

            fs_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(bank)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            );
        }

        let set1_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&vs_cs_bindings);
        let set1_vs_cs_ubo_layout = device.create_descriptor_set_layout(&set1_info, None)?;

        let set2_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&fs_bindings);
        let set2_fs_ubo_layout = device.create_descriptor_set_layout(&set2_info, None)?;

        // -----------------------------------------------------------------
        // 3. Universal VkPipelineLayout ([Set 0, Set 1, Set 2])
        // -----------------------------------------------------------------
        let set_layouts = [
            set0_bindless_layout,
            set1_vs_cs_ubo_layout,
            set2_fs_ubo_layout,
        ];

        let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        let pipeline_layout = device.create_pipeline_layout(&layout_info, None)?;

        // -----------------------------------------------------------------
        // 4. Allocate the Single Global Bindless Descriptor Set (Set 0)
        // -----------------------------------------------------------------
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: MAX_BINDLESS_TEXTURES,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: MAX_BINDLESS_SAMPLERS,
            },
        ];

        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1)
            .pool_sizes(&pool_sizes);

        let bindless_pool = device.create_descriptor_pool(&pool_info, None)?;

        let alloc_layouts = [set0_bindless_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(bindless_pool)
            .set_layouts(&alloc_layouts);

        let bindless_set0 = device.allocate_descriptor_sets(&alloc_info)?[0];

        Ok(Self {
            set0_bindless_layout,
            set1_vs_cs_ubo_layout,
            set2_fs_ubo_layout,
            pipeline_layout,
            bindless_pool,
            bindless_set0,
        })
    }

    /// Binds the global bindless texture/sampler set onto Set 0 once at command buffer start.
    pub unsafe fn bind_global_set0(&self, device: &Device, cmd: vk::CommandBuffer) {
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            self.pipeline_layout,
            0,
            &[self.bindless_set0],
            &[],
        );

        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.pipeline_layout,
            0,
            &[self.bindless_set0],
            &[],
        );
    }

    pub unsafe fn destroy(&self, device: &Device) {
        device.destroy_descriptor_pool(self.bindless_pool, None);
        device.destroy_pipeline_layout(self.pipeline_layout, None);
        device.destroy_descriptor_set_layout(self.set2_fs_ubo_layout, None);
        device.destroy_descriptor_set_layout(self.set1_vs_cs_ubo_layout, None);
        device.destroy_descriptor_set_layout(self.set0_bindless_layout, None);
    }
}
