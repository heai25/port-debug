use ash::{khr::swapchain, vk, Device};
use std::sync::atomic::{AtomicU64, Ordering};

/// Mirrors `NVN2Sync` (opaque guest object storing a monotonic timeline target).
#[repr(C)]
#[derive(Debug)]
pub struct Nvn2Sync {
    pub timeline_semaphore: vk::Semaphore,
    pub target_value: u64,
    pub is_signaled_immediately: bool,
}

impl Default for Nvn2Sync {
    fn default() -> Self {
        Self {
            timeline_semaphore: vk::Semaphore::null(),
            target_value: 0,
            is_signaled_immediately: true,
        }
    }
}

/// Mirrors `NVN2Queue` with a single monotonic `VkTimelineSemaphore` for all
/// `nvn2QueueFenceSync` operations.
pub struct Nvn2Queue {
    pub vk_queue: vk::Queue,
    pub timeline_sem: vk::Semaphore,
    pub next_signal_value: AtomicU64,
    pub pending_signal_value: u64,
}

impl Nvn2Queue {
    pub unsafe fn new(device: &Device, vk_queue: vk::Queue) -> Result<Self, vk::Result> {
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);

        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        let timeline_sem = device.create_semaphore(&sem_info, None)?;

        Ok(Self {
            vk_queue,
            timeline_sem,
            next_signal_value: AtomicU64::new(1),
            pending_signal_value: 0,
        })
    }

    /// Implements `nvn2QueueFenceSync(queue, sync, condition, flags)`.
    pub fn fence_sync(&mut self, sync: &mut Nvn2Sync) {
        let val = self.next_signal_value.fetch_add(1, Ordering::SeqCst);
        self.pending_signal_value = val;

        sync.timeline_semaphore = self.timeline_sem;
        sync.target_value = val;
        sync.is_signaled_immediately = false;
    }

    /// Submits a recorded command buffer along with any pending `NVN2Sync` timeline signal,
    /// plus optional binary acquire/render-finished semaphores for presentation.
    pub unsafe fn submit_commands(
        &mut self,
        device: &Device,
        cmd: vk::CommandBuffer,
        wait_binary_sem: Option<vk::Semaphore>,
        signal_binary_sem: Option<vk::Semaphore>,
    ) -> Result<u64, vk::Result> {
        let signal_val = if self.pending_signal_value > 0 {
            let v = self.pending_signal_value;
            self.pending_signal_value = 0;
            v
        } else {
            self.next_signal_value.fetch_add(1, Ordering::SeqCst)
        };

        let mut wait_sems = Vec::with_capacity(1);
        let mut wait_stages = Vec::with_capacity(1);
        let mut wait_vals = Vec::with_capacity(1);

        if let Some(w_sem) = wait_binary_sem {
            wait_sems.push(w_sem);
            wait_stages.push(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT);
            wait_vals.push(0); // Ignored for binary semaphores
        }

        // Always signal our monotonic timeline semaphore + optional binary present semaphore
        let mut signal_sems = vec![self.timeline_sem];
        let mut signal_vals = vec![signal_val];

        if let Some(s_sem) = signal_binary_sem {
            signal_sems.push(s_sem);
            signal_vals.push(0); // Ignored for binary semaphores
        }

        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_vals)
            .signal_semaphore_values(&signal_vals);

        let cmds = [cmd];
        let submit_info = vk::SubmitInfo::default()
            .push_next(&mut timeline_info)
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&cmds)
            .signal_semaphores(&signal_sems);

        device.queue_submit(self.vk_queue, &[submit_info], vk::Fence::null())?;
        Ok(signal_val)
    }

    /// Queries the latest timeline counter completed by the GPU (used to reclaim
    /// `UboSnapshotRing` and staging memory without blocking).
    pub unsafe fn completed_value(&self, device: &Device) -> Result<u64, vk::Result> {
        device.get_semaphore_counter_value(self.timeline_sem)
    }

    pub unsafe fn destroy(&self, device: &Device) {
        device.destroy_semaphore(self.timeline_sem, None);
    }
}

/// Implements `nvn2SyncWait(sync, timeout_ns)`.
/// Returns `true` if the sync condition was satisfied, `false` on timeout.
pub unsafe fn nvn2_sync_wait(
    device: &Device,
    sync: &Nvn2Sync,
    timeout_ns: u64,
) -> Result<bool, vk::Result> {
    if sync.is_signaled_immediately || sync.timeline_semaphore == vk::Semaphore::null() {
        return Ok(true);
    }

    let sems = [sync.timeline_semaphore];
    let vals = [sync.target_value];
    let wait_info = vk::SemaphoreWaitInfo::default()
        .semaphores(&sems)
        .values(&vals);

    match device.wait_semaphores(&wait_info, timeout_ns) {
        Ok(()) => Ok(true),
        Err(vk::Result::TIMEOUT) => Ok(false),
        Err(e) => Err(e),
    }
}

/// Bridges `NVN2Window` (which holds game-owned `NVN2Texture` render targets)
/// onto a host `VkSwapchainKHR` via `vkCmdBlitImage`.
pub struct Nvn2WindowBridge {
    pub swapchain_loader: swapchain::Device,
    pub swapchain: vk::SwapchainKHR,
    pub swapchain_images: Vec<vk::Image>,
    pub swapchain_extent: vk::Extent2D,

    /// Per-frame binary semaphores required by `vkAcquireNextImageKHR` & `vkQueuePresentKHR`
    pub image_acquired_sem: vk::Semaphore,
    pub render_finished_sem: vk::Semaphore,

    /// Current acquired host swapchain image index & guest ring index
    pub current_host_img_idx: u32,
    pub guest_texture_count: u32,
    pub next_guest_idx: u32,
}

impl Nvn2WindowBridge {
    /// Implements `nvn2WindowAcquireTexture(window, texture_available_sync, &texture_index)`.
    pub unsafe fn acquire_texture(
        &mut self,
        sync: &mut Nvn2Sync,
    ) -> Result<u32, vk::Result> {
        let (host_idx, _suboptimal) = self.swapchain_loader.acquire_next_image(
            self.swapchain,
            u64::MAX,
            self.image_acquired_sem,
            vk::Fence::null(),
        )?;
        self.current_host_img_idx = host_idx;

        // Return the next guest NVN2Texture slot index in the window's texture array
        let guest_idx = self.next_guest_idx;
        self.next_guest_idx = (self.next_guest_idx + 1) % self.guest_texture_count.max(1);

        // Binary `image_acquired_sem` will be waited on during `present_texture`
        sync.is_signaled_immediately = true;
        Ok(guest_idx)
    }

    /// Implements `nvn2QueuePresentTexture(queue, window, texture_index)`.
    /// Blits the game's `NVN2Texture` `VkImage` into the acquired `VkSwapchainKHR` image
    /// and presents it on screen.
    pub unsafe fn present_texture(
        &mut self,
        device: &Device,
        queue: &mut Nvn2Queue,
        present_cmd: vk::CommandBuffer,
        guest_src_image: vk::Image,
        guest_src_extent: vk::Extent2D,
    ) -> Result<(), vk::Result> {
        let dst_swapchain_image = self.swapchain_images[self.current_host_img_idx as usize];

        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        device.begin_command_buffer(present_cmd, &begin_info)?;

        // 1. Transition guest render target -> TRANSFER_SRC & swapchain image -> TRANSFER_DST
        let barriers_pre = [
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .image(guest_src_image)
                .subresource_range(color_subresource_range()),
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .image(dst_swapchain_image)
                .subresource_range(color_subresource_range()),
        ];

        device.cmd_pipeline_barrier(
            present_cmd,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barriers_pre,
        );

        // 2. Blit game render target onto swapchain image (handles resolution scaling)
        let blit_region = vk::ImageBlit::default()
            .src_subresource(color_subresource_layers())
            .src_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: guest_src_extent.width as i32,
                    y: guest_src_extent.height as i32,
                    z: 1,
                },
            ])
            .dst_subresource(color_subresource_layers())
            .dst_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: self.swapchain_extent.width as i32,
                    y: self.swapchain_extent.height as i32,
                    z: 1,
                },
            ]);

        device.cmd_blit_image(
            present_cmd,
            guest_src_image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst_swapchain_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[blit_region],
            vk::Filter::LINEAR,
        );

        // 3. Transition swapchain image -> PRESENT_SRC_KHR & restore guest image layout
        let barriers_post = [
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)

Use code with caution.
.src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
.dst_access_mask(vk::AccessFlags::empty())
.image(dst_swapchain_image)
.subresource_range(color_subresource_range()),
vk::ImageMemoryBarrier::default()
.old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
.new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
.src_access_mask(vk::AccessFlags::TRANSFER_READ)
.dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
.image(guest_src_image)
.subresource_range(color_subresource_range()),
];
device.cmd_pipeline_barrier(
present_cmd,
vk::PipelineStageFlags::TRANSFER,
vk::PipelineStageFlags::BOTTOM_OF_PIPE,
vk::DependencyFlags::empty(),
&[],
&[],
&barriers_post,
);
device.end_command_buffer(present_cmd)?;
// 4. Submit blit waiting on image_acquired_sem and signaling render_finished_sem
queue.submit_commands(
device,
present_cmd,
Some(self.image_acquired_sem),
Some(self.render_finished_sem),
)?;
// 5. Present to the host window
let swapchains = [self.swapchain];
let image_indices = [self.current_host_img_idx];
let wait_sems = [self.render_finished_sem];
let present_info = vk::PresentInfoKHR::default()
.wait_semaphores(&wait_sems)
.swapchains(&swapchains)
.image_indices(ℑ_indices);
self.swapchain_loader
.queue_present(queue.vk_queue, &present_info)?;
Ok(())
}
}
fn color_subresource_range() -> vk::ImageSubresourceRange {
vk::ImageSubresourceRange {
aspect_mask: vk::ImageAspectFlags::COLOR,
base_mip_level: 0,
level_count: 1,
base_array_layer: 0,
layer_count: 1,
}
}
fn color_subresource_layers() -> vk::ImageSubresourceLayers {
vk::ImageSubresourceLayers {
aspect_mask: vk::ImageAspectFlags::COLOR,
mip_level: 0,
base_array_layer: 0,
layer_count: 1,
}
}