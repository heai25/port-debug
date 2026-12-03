use ash::{vk, Device};
use std::collections::HashMap;
use std::ptr;

/// NVIDIA hardware TIC (Texture Image Control) and TSC (Texture Sampler Control)
/// descriptors are both 32 bytes (8 x u32 words) each.
pub const DESCRIPTOR_STRIDE: usize = 32;

/// Unpacks an NVN / NVN2 bindless texture handle into (tic_index, tsc_index).
#[inline]
pub fn unpack_bindless_handle(handle: u64) -> (u32, u32) {
    let tic_index = (handle & 0x000F_FFFF) as u32;        // Bits [19:0]
    let tsc_index = ((handle >> 20) & 0x0000_0FFF) as u32; // Bits [31:20]
    (tic_index, tsc_index)
}

/// Raw 32-byte NVIDIA TIC header (Maxwell / Ampere layout).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct RawTicHeader {
    pub words: [u32; 8],
}

impl RawTicHeader {
    /// Returns true if all 8 words are zero (uninitialized / null slot).
    pub fn is_zero(&self) -> bool {
        self.words == [0; 8]
    }

    /// Extracts the 48-bit base GPUAddress of the texture's pixel data.
    /// Word 1 holds bits [31:0], Word 2 bits [15:0] hold bits [47:32].
    pub fn texture_gpu_address(&self) -> u64 {
        let lo = self.words as u64;
        let hi = (self.words & 0xFFFF) as u64;
        (hi << 32) | lo
    }

    /// Extracts width - 1 (Word 4 bits [15:0]) and height - 1 (Word 5 bits [15:0]).
    pub fn dimensions(&self) -> (u32, u32) {
        let width = (self.words & 0xFFFF) + 1;
        let height = (self.words & 0xFFFF) + 1;
        (width, height)
    }

    /// Extracts the hardware pixel format code (Word 0 bits [6:0]).
    pub fn format_code(&self) -> u32 {
        self.words & 0x7F
    }
}

/// Raw 32-byte NVIDIA TSC (Sampler) header.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct RawTscHeader {
    pub words: [u32; 8],
}

impl RawTscHeader {
    pub fn is_zero(&self) -> bool {
        self.words == [0; 8]
    }
}

/// Tracks an NVN2TexturePool + NVN2SamplerPool pair and syncs dirty 32-byte
/// slots into a Vulkan UPDATE_AFTER_BIND bindless descriptor set.
pub struct BindlessDescriptorSync {
    // Backing guest memory pointers & slot counts
    tic_base_ptr: *const RawTicHeader,
    tic_count: usize,
    tsc_base_ptr: *const RawTscHeader,
    tsc_count: usize,

    // Shadow copies to detect raw memcpy writes into the pools
    shadow_tics: Vec<RawTicHeader>,
    shadow_tscs: Vec<RawTscHeader>,

    // Caches created VkImageViews and VkSamplers by raw 32-byte header
    view_cache: HashMap<RawTicHeader, vk::ImageView>,
    sampler_cache: HashMap<RawTscHeader, vk::Sampler>,

    // Fallback 1x1 black image view & default sampler so null slots never fault
    null_image_view: vk::ImageView,
    null_sampler: vk::Sampler,

    // Global bindless Vulkan descriptor set (binding 0 = textures, binding 1 = samplers)
    pub descriptor_set: vk::DescriptorSet,
}

impl BindlessDescriptorSync {
    pub unsafe fn new(
        tic_pool_guest_ptr: *const u8,
        tic_pool_offset: usize,
        tic_count: usize,
        tsc_pool_guest_ptr: *const u8,
        tsc_pool_offset: usize,
        tsc_count: usize,
        null_image_view: vk::ImageView,
        null_sampler: vk::Sampler,
        descriptor_set: vk::DescriptorSet,
    ) -> Self {
        let tic_base_ptr = tic_pool_guest_ptr.add(tic_pool_offset) as *const RawTicHeader;
        let tsc_base_ptr = tsc_pool_guest_ptr.add(tsc_pool_offset) as *const RawTscHeader;

        Self {
            tic_base_ptr,
            tic_count,
            tsc_base_ptr,
            tsc_count,
            shadow_tics: vec![RawTicHeader { words: [0; 8] }; tic_count],
            shadow_tscs: vec![RawTscHeader { words: [0; 8] }; tsc_count],
            view_cache: HashMap::new(),
            sampler_cache: HashMap::new(),
            null_image_view,
            null_sampler,
            descriptor_set,
        }
    }

    /// Scans the guest TIC and TSC memory slices for any modified 32-byte headers
    /// (whether written via nvn2TexturePoolRegisterTexture or raw memcpy) and
    /// batches vkUpdateDescriptorSets before command buffer submission.
    pub unsafe fn sync_before_submit<FView, FSampler>(
        &mut self,
        device: &Device,
        mut resolve_or_create_view: FView,
        mut create_sampler: FSampler,
    ) where
        FView: FnMut(&RawTicHeader) -> Option<vk::ImageView>,
        FSampler: FnMut(&RawTscHeader) -> Option<vk::Sampler>,
    {
        let mut image_infos: Vec<vk::DescriptorImageInfo> = Vec::new();
        let mut writes: Vec<vk::WriteDescriptorSet> = Vec::new();

        // Pre-reserve so image_infos pointers remain valid while building writes
        image_infos.reserve(self.tic_count + self.tsc_count);

        // 1. Scan TIC slots (skip slot 0 which is reserved null by hardware)
        for idx in 1..self.tic_count {
            let current = ptr::read_volatile(self.tic_base_ptr.add(idx));
            if current == self.shadow_tics[idx] {
                continue;
            }
            self.shadow_tics[idx] = current;

            let view = if current.is_zero() {
                self.null_image_view
            } else if let Some(&cached) = self.view_cache.get(&current) {
                cached
            } else if let Some(created) = resolve_or_create_view(&current) {
                self.view_cache.insert(current, created);
                created
            } else {
                // Address did not map to any known Nvn2MemoryPool yet
                self.null_image_view
            };

            let info_idx = image_infos.len();
            image_infos.push(
                vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            );

            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.descriptor_set)
                    .dst_binding(0) // Binding 0: sampled textures array
                    .dst_array_element(idx as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&image_infos[info_idx])),
            );
        }

        // 2. Scan TSC slots (skip slot 0)
        for idx in 1..self.tsc_count {
            let current = ptr::read_volatile(self.tsc_base_ptr.add(idx));
            if current == self.shadow_tscs[idx] {
                continue;
            }
            self.shadow_tscs[idx] = current;

            let sampler = if current.is_zero() {
                self.null_sampler
            } else if let Some(&cached) = self.sampler_cache.get(&current) {
                cached
            } else if let Some(created) = create_sampler(&current) {
                self.sampler_cache.insert(current, created);
                created
            } else {
                self.null_sampler
            };

            let info_idx = image_infos.len();
            image_infos.push(vk::DescriptorImageInfo::default().sampler(sampler));

            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.descriptor_set)
                    .dst_binding(1) // Binding 1: samplers array
                    .dst_array_element(idx as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(std::slice::from_ref(&image_infos[info_idx])),
            );
        }

        if !writes.is_empty() {
            device.update_descriptor_sets(&writes, &[]);
        }
    }
}
