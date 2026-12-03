use ash::{ext::vertex_input_dynamic_state, vk, Device};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundRenderTarget {
    pub image: vk::Image,
    pub image_view: vk::ImageView,
    pub format: vk::Format,
    pub current_layout: vk::ImageLayout,
}

/// Tracks active color & depth-stencil render targets for Vulkan 1.3 Dynamic Rendering
/// (`vkCmdBeginRendering` / `vkCmdEndRendering`) plus dynamic vertex input & raster state.
pub struct DynamicPipelineState {
    // Render target state (`nvn2CommandBufferSetRenderTargets`)
    pub color_targets: [Option<BoundRenderTarget>; 8],
    pub depth_target: Option<BoundRenderTarget>,
    pub render_area: vk::Rect2D,
    pub rt_dirty: bool,
    pub is_rendering_active: bool,

    // Vertex input state (`nvn2VertexAttribState` + `nvn2VertexStreamState`)
    pub vertex_bindings: Vec<vk::VertexInputBindingDescription2EXT<'static>>,
    pub vertex_attribs: Vec<vk::VertexInputAttributeDescription2EXT<'static>>,
    pub vertex_input_dirty: bool,

    // Dynamic rasterizer / depth-stencil state (Vulkan 1.3 core)
    pub topology: vk::PrimitiveTopology,
    pub cull_mode: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: vk::CompareOp,
    pub raster_state_dirty: bool,
}

impl Default for DynamicPipelineState {
    fn default() -> Self {
        Self {
            color_targets: [None; 8],
            depth_target: None,
            render_area: vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: 1920,
                    height: 1080,
                },
            },
            rt_dirty: true,
            is_rendering_active: false,
            vertex_bindings: Vec::new(),
            vertex_attribs: Vec::new(),
            vertex_input_dirty: true,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull_mode: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: vk::CompareOp::LESS,
            raster_state_dirty: true,
        }
    }
}

impl DynamicPipelineState {
    /// Mirrors `nvn2CommandBufferSetRenderTargets`.
    pub fn set_render_targets(
        &mut self,
        colors: &[Option<BoundRenderTarget>],
        depth: Option<BoundRenderTarget>,
        width: u32,
        height: u32,
    ) {
        self.color_targets = [None; 8];
        for (i, &ct) in colors.iter().take(8).enumerate() {
            self.color_targets[i] = ct;
        }
        self.depth_target = depth;
        self.render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        };
        self.rt_dirty = true;
    }

    /// Mirrors `nvn2CommandBufferBindVertexStreamState` & `BindVertexAttribState`.
    pub fn set_vertex_layout(
        &mut self,
        bindings: Vec<vk::VertexInputBindingDescription2EXT<'static>>,
        attribs: Vec<vk::VertexInputAttributeDescription2EXT<'static>>,
    ) {
        self.vertex_bindings = bindings;
        self.vertex_attribs = attribs;
        self.vertex_input_dirty = true;
    }

    /// Ends any active `vkCmdBeginRendering` block (must be called before DMA copies,
    /// Compute QMD dispatches, or `vkEndCommandBuffer`).
    pub unsafe fn suspend_rendering(&mut self, device: &Device, cmd: vk::CommandBuffer) {
        if self.is_rendering_active {
            device.cmd_end_rendering(cmd);
            self.is_rendering_active = false;
        }
    }

    /// Flushes dirty render targets, layout transitions, dynamic vertex input,
    /// and Vulkan 1.3 dynamic raster/depth state right before `vkCmdDraw*`.
    pub unsafe fn flush_before_draw(
        &mut self,
        device: &Device,
        dyn_vertex: &vertex_input_dynamic_state::Device,
        cmd: vk::CommandBuffer,
    ) {
        // 1. Restart Dynamic Rendering if render targets changed
        if self.rt_dirty || !self.is_rendering_active {
            self.suspend_rendering(device, cmd);

            let mut barriers = Vec::with_capacity(9);
            let mut color_attachments = Vec::with_capacity(8);

            for slot in &mut self.color_targets {
                if let Some(ct) = slot {
                    if ct.current_layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
                        barriers.push(
                            vk::ImageMemoryBarrier::default()
                                .old_layout(ct.current_layout)
                                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                                .dst_access_mask(
                                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                                )
                                .image(ct.image)
                                .subresource_range(vk::ImageSubresourceRange {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    base_mip_level: 0,
                                    level_count: 1,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                }),
                        );
                        ct.current_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                    }

                    color_attachments.push(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(ct.image_view)
                            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::LOAD) // Preserve contents across sub-passes
                            .store_op(vk::AttachmentStoreOp::STORE),
                    );
                }
            }

            let mut depth_attachment_info = None;
            if let Some(dt) = &mut self.depth_target {
                if dt.current_layout != vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL {
                    barriers.push(
                        vk::ImageMemoryBarrier::default()
                            .old_layout(dt.current_layout)
                            .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                            .dst_access_mask(
                                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                            )
                            .image(dt.image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::DEPTH
                                    | vk::ImageAspectFlags::STENCIL,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            }),
                    );
                    dt.current_layout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                }

                depth_attachment_info = Some(
                    vk::RenderingAttachmentInfo::default()
                        .image_view(dt.image_view)
                        .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::LOAD)
                        .store_op(vk::AttachmentStoreOp::STORE),
                );
            }

            if !barriers.is_empty() {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barriers,
                );
            }

            let mut rendering_info = vk::RenderingInfo::default()
                .render_area(self.render_area)
                .layer_count(1)
                .color_attachments(&color_attachments);

            if let Some(ref d_info) = depth_attachment_info {
                rendering_info = rendering_info.depth_attachment(d_info);
            }

            device.cmd_begin_rendering(cmd, &rendering_info);
            self.is_rendering_active = true;
            self.rt_dirty = false;
        }

        // 2. Apply dynamic vertex attributes & stream strides (`VK_EXT_vertex_input_dynamic_state`)
        if self.vertex_input_dirty {
            dyn_vertex.cmd_set_vertex_input(cmd, &self.vertex_bindings, &self.vertex_attribs);
            self.vertex_input_dirty = false;
        }

        // 3. Apply Vulkan 1.3 core dynamic rasterizer & depth-stencil states
        if self.raster_state_dirty {
            device.cmd_set_primitive_topology(cmd, self.topology);
            device.cmd_set_cull_mode(cmd, self.cull_mode);
            device.cmd_set_front_face(cmd, self.front_face);
            device.cmd_set_depth_test_enable(cmd, self.depth_test_enable);
            device.cmd_set_depth_write_enable(cmd, self.depth_write_enable);
            device.cmd_set_depth_compare_op(cmd, self.depth_compare_op);
            self.raster_state_dirty = false;
        }
    }
}
