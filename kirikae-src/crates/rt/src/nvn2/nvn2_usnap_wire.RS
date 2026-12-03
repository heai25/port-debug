use ash::{khr::push_descriptor, vk, Device};
use std::collections::HashMap;

/// Tracks a resolved guest memory pool slice so the pushbuffer executor knows
/// whether a UBO lives in CPU-written memory (needs snapshotting) or GPU VRAM.
pub struct ResolvedGuestSlice<'a> {
    pub cpu_bytes: &'a [u8],
    pub vram_buffer: vk::Buffer,
    pub vram_offset: u64,
    pub is_cpu_written: bool,
}

/// Extends PushbufferState with SecOp 5 inline constant buffer tracking (`0x08E3` + `0x08E4`)
/// and per-draw snapshotting into `UboSnapshotRing`.
pub struct ReplayContext<'a> {
    pub device: &'a Device,
    pub push_desc: &'a push_descriptor::Device,
    pub pipeline_layout: vk::PipelineLayout,
    pub cmd: vk::CommandBuffer,
    pub usnap: &'a mut super::UboSnapshotRing,

    // Inline constant update state (methods 0x08E3 / 0x08E4)
    pub cb_selector_addr: u64,
    pub cb_selector_size: u32,
    pub inline_load_offset: usize,
    /// Copy-on-write overrides for UBOs modified mid-command-buffer via SecOp 5
    pub inline_overrides: HashMap<u64, Vec<u8>>,

    /// Active UBO bindings: [stage 0..5][bank 0..15] -> (gpu_addr, size_bytes)
    pub bound_ubos: [[(u64, u32); 16]; 6],
}

impl<'a> ReplayContext<'a> {
    /// Call this inside `PushbufferState::write_method` when handling methods
    /// `0x08E0..0x08E4` (Constant Buffer Selector & SecOp 5 inline loads).
    pub fn handle_cb_method<FResolve>(
        &mut self,
        method: u16,
        data: u32,
        resolve_guest: &FResolve,
    ) where
        FResolve: Fn(u64, usize) -> Option<ResolvedGuestSlice<'a>>,
    {
        match method {
            // SET_CONSTANT_BUFFER_SELECTOR_SIZE
            0x08E0 => self.cb_selector_size = data,
            // SET_CONSTANT_BUFFER_SELECTOR_ADDR_HI / LO
            0x08E1 => {
                self.cb_selector_addr =
                    (self.cb_selector_addr & 0x0000_0000_FFFF_FFFF) | ((data as u64) << 32);
            }
            0x08E2 => {
                self.cb_selector_addr =
                    (self.cb_selector_addr & 0xFFFF_FFFF_0000_0000) | (data as u64);
            }
            // LOAD_CONSTANT_BUFFER_OFFSET (byte offset within selected UBO)
            0x08E3 => {
                self.inline_load_offset = data as usize;
            }
            // LOAD_CONSTANT_BUFFER_DATA (fed by SecOp 5 Increment-Once packets)
            0x08E4 => {
                let target_addr = self.cb_selector_addr;
                let total_size = self.cb_selector_size as usize;

                // Seed our copy-on-write buffer from guest memory on first write
                let buf = self.inline_overrides.entry(target_addr).or_insert_with(|| {
                    resolve_guest(target_addr, total_size)
                        .map(|s| s.cpu_bytes.to_vec())
                        .unwrap_or_else(|| vec![0u8; total_size])
                });

                let end = self.inline_load_offset + 4;
                if end > buf.len() {
                    buf.resize(end, 0);
                }
                buf[self.inline_load_offset..end].copy_from_slice(&data.to_le_bytes());
                self.inline_load_offset += 4;
            }
            _ => {}
        }
    }

    /// Snapshots all active UBOs for `stage` into `UboSnapshotRing` and pushes
    /// descriptors onto Set 1 via `vkCmdPushDescriptorSetKHR` right before a draw.
    pub unsafe fn bind_stage_ubos_before_draw<FResolve>(
        &mut self,
        stage: usize,
        vk_stage_flag: vk::ShaderStageFlags,
        resolve_guest: &FResolve,
    ) where
        FResolve: Fn(u64, usize) -> Option<ResolvedGuestSlice<'a>>,
    {
        let mut buf_infos: [vk::DescriptorBufferInfo; 16] = [vk::DescriptorBufferInfo::default(); 16];
        let mut writes: Vec<vk::WriteDescriptorSet> = Vec::with_capacity(16);

        for bank in 0..16 {
            let (gpu_addr, size_bytes) = self.bound_ubos[stage][bank];
            if gpu_addr == 0 || size_bytes == 0 {
                continue;
            }

            let len = size_bytes as usize;

            // 1. Check if SecOp 5 modified this UBO inline during this command stream
            let resolved_desc = if let Some(patched_bytes) = self.inline_overrides.get(&gpu_addr) {
                let (ring_offset, _) = self
                    .usnap
                    .snapshot_bytes(patched_bytes)
                    .expect("UboSnapshotRing exhausted");
                vk::DescriptorBufferInfo::default()
                    .buffer(self.usnap.buffer)
                    .offset(ring_offset)
                    .range(patched_bytes.len() as u64)
            } else if let Some(slice) = resolve_guest(gpu_addr, len) {
                if slice.is_cpu_written {
                    // 2. CPU-written pool: snapshot now so later CPU writes don't clobber this draw
                    let (ring_offset, _) = self
                        .usnap
                        .snapshot_bytes(slice.cpu_bytes)
                        .expect("UboSnapshotRing exhausted");
                    vk::DescriptorBufferInfo::default()
                        .buffer(self.usnap.buffer)
                        .offset(ring_offset)
                        .range(len as u64)
                } else {
                    // 3. GPU-only VRAM pool (written by compute/render target): bind VRAM directly
                    vk::DescriptorBufferInfo::default()
                        .buffer(slice.vram_buffer)
                        .offset(slice.vram_offset)
                        .range(len as u64)
                }
            } else {
                continue;
            };

            buf_infos[bank] = resolved_desc;
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_binding(bank as u32) // Set 1, Binding = Constant Buffer Bank (0..15)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(std::slice::from_ref(&buf_infos[bank])),
            );
        }

        if !writes.is_empty() {
            // Set 0 = global bindless textures/samplers; Set 1 = per-stage push descriptors
            self.push_desc.cmd_push_descriptor_set(
                self.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                1,
                &writes,
            );
        }
    }
}
