use ash::{ext::vertex_input_dynamic_state, vk, Device};

/// Hardware pushbuffer methods (Subchannel 0) for `nvn2CommandBufferClearColor`
/// and `nvn2CommandBufferClearDepthStencil`.
pub mod clear_method {
    pub const SET_COLOR_CLEAR_VALUE_0: u16 = 0x0360;
    pub const SET_COLOR_CLEAR_VALUE_1: u16 = 0x0361;
    pub const SET_COLOR_CLEAR_VALUE_2: u16 = 0x0362;
    pub const SET_COLOR_CLEAR_VALUE_3: u16 = 0x0363;
    pub const SET_DEPTH_CLEAR_VALUE: u16 = 0x0364;
    pub const SET_STENCIL_CLEAR_VALUE: u16 = 0x0365;
    pub const CLEAR_SURFACE: u16 = 0x0674;
}

/// Tracks pending clear values and active scissor rect to emit `vkCmdClearAttachments`
/// inside an active Vulkan 1.3 Dynamic Rendering pass.
#[derive(Clone, Copy, Debug)]
pub struct ClearState {
    pub color_raw: [u32; 4],
    pub depth_f32: f32,
    pub stencil_u32: u32,
    pub active_scissor: vk::Rect2D,
}

impl Default for ClearState {
    fn default() -> Self {
        Self {
            color_raw: [0; 4],
            depth_f32: 1.0,
            stencil_u32: 0,
            active_scissor: vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: 1920,
                    height: 1080,
                },
            },
        }
    }
}

impl ClearState {
    /// Handles pushbuffer methods `0x0360..0x0365` and triggers `vkCmdClearAttachments`
    /// when `CLEAR_SURFACE` (`0x0674`) is written.
    pub unsafe fn write_method(
        &mut self,
        method: u16,
        data: u32,
        device: &Device,
        dyn_vertex: &vertex_input_dynamic_state::Device,
        cmd: vk::CommandBuffer,
        dyn_state: &mut super::DynamicPipelineState,
    ) {
        match method {
            clear_method::SET_COLOR_CLEAR_VALUE_0 => self.color_raw[0] = data,
            clear_method::SET_COLOR_CLEAR_VALUE_1 => self.color_raw[1] = data,
            clear_method::SET_COLOR_CLEAR_VALUE_2 => self.color_raw[2] = data,
            clear_method::SET_COLOR_CLEAR_VALUE_3 => self.color_raw[3] = data,
            clear_method::SET_DEPTH_CLEAR_VALUE => self.depth_f32 = f32::from_bits(data),
            clear_method::SET_STENCIL_CLEAR_VALUE => self.stencil_u32 = data & 0xFF,

            clear_method::CLEAR_SURFACE => {
                self.execute_clear_surface(data, device, dyn_vertex, cmd, dyn_state);
            }
            _ => {}
        }
    }

    unsafe fn execute_clear_surface(
        &self,
        clear_flags: u32,
        device: &Device,
        dyn_vertex: &vertex_input_dynamic_state::Device,
        cmd: vk::CommandBuffer,
        dyn_state: &mut super::DynamicPipelineState,
    ) {
        let clear_depth = (clear_flags & 0x01) != 0;
        let clear_stencil = (clear_flags & 0x02) != 0;
        let rgba_mask = (clear_flags >> 2) & 0x0F;
        let rt_index = ((clear_flags >> 6) & 0x0F) as usize;

        let mut attachments: Vec<vk::ClearAttachment> = Vec::with_capacity(2);

        // 1. Color Attachment Clear (if any RGBA bit is set and RT slot is bound)
        if rgba_mask != 0 && rt_index < 8 {
            if let Some(rt) = dyn_state.color_targets[rt_index] {
                let clear_color = decode_clear_color_for_format(rt.format, self.color_raw);
                attachments.push(vk::ClearAttachment {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    color_attachment: rt_index as u32,
                    clear_value: vk::ClearValue { color: clear_color },
                });
            }
        }

        // 2. Depth / Stencil Attachment Clear
        let mut ds_aspect = vk::ImageAspectFlags::empty();
        if clear_depth {
            ds_aspect |= vk::ImageAspectFlags::DEPTH;
        }
        if clear_stencil {
            ds_aspect |= vk::ImageAspectFlags::STENCIL;
        }

        if !ds_aspect.is_empty() && dyn_state.depth_target.is_some() {
            attachments.push(vk::ClearAttachment {
                aspect_mask: ds_aspect,
                color_attachment: 0, // Ignored for depth/stencil clears
                clear_value: vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: self.depth_f32,
                        stencil: self.stencil_u32,
                    },
                },
            });
        }

        if attachments.is_empty() {
            return;
        }

        // Ensure `vkCmdBeginRendering` is active before calling `vkCmdClearAttachments`
        dyn_state.flush_before_draw(device, dyn_vertex, cmd);

        // Clamp clear rect to active render_area so Vulkan validation never fails
        let clear_rect = vk::ClearRect {
            rect: intersect_rects(self.active_scissor, dyn_state.render_area),
            base_array_layer: 0,
            layer_count: 1,
        };

        if clear_rect.rect.extent.width > 0 && clear_rect.rect.extent.height > 0 {
            device.cmd_clear_attachments(cmd, &attachments, &[clear_rect]);
        }
    }
}

/// Interprets the 4 raw 32-bit clear words as float32, int32, or uint32
/// matching the target `VkFormat`.
fn decode_clear_color_for_format(format: vk::Format, raw: [u32; 4]) -> vk::ClearColorValue {
    match format {
        vk::Format::R8G8B8A8_UINT
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R32_UINT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32B32A32_UINT => vk::ClearColorValue { uint32: raw },

        vk::Format::R8G8B8A8_SINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32_SINT
        | vk::Format::R32G32_SINT
        | vk::Format::R32G32B32A32_SINT => vk::ClearColorValue {
            int32: [
                raw[0] as i32,
                raw[1] as i32,
                raw[2] as i32,
                raw[3] as i32,
            ],
        },

        _ => vk::ClearColorValue {
            float32: [
                f32::from_bits(raw[0]),
                f32::from_bits(raw[1]),
                f32::from_bits(raw[2]),
                f32::from_bits(raw[3]),
            ],
        },
    }
}

fn intersect_rects(a: vk::Rect2D, b: vk::Rect2D) -> vk::Rect2D {
    let x0 = a.offset.x.max(b.offset.x);
    let y0 = a.offset.y.max(b.offset.y);
    let x1 = (a.offset.x + a.extent.width as i32).min(b.offset.x + b.extent.width as i32);
    let y1 = (a.offset.y + a.extent.height as i32).min(b.offset.y + b.extent.height as i32);

    vk::Rect2D {
        offset: vk::Offset2D { x: x0, y: y0 },
        extent: vk::Extent2D {
            width: (x1 - x0).max(0) as u32,
            height: (y1 - y0).max(0) as u32,
        },
    }
}