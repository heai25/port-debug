//! Bindless texture pool. Shaders that compute a texture handle at run time (loaded from a storage buffer, or from
//! another texture) index arrays in descriptor set POOL_SET (kirikae_maxwell::translate): one sampled-image array
//! per view kind (2D, 2D array, cube, cube array, each also as a shadow kind; 1D, 1D array, 3D) of `pool_textures` entries, entry i
//! viewing texture header i of the texture header pool (TEX_HEADER_POOL), and two sampler arrays of `pool_samplers`
//! entries built from the sampler pool (TEX_SAMPLER_POOL), one without and one with depth compare.
//!
//! Each in-flight batch has its own set, so a set is only rewritten once the GPU is done with that batch's previous
//! work. A set is brought up to date before the first draw or dispatch of a batch that uses the pool (pool_sync, at
//! descriptor-gathering time, since resolving a texture may upload it and so cannot run inside a render pass): an
//! entry is resolved again when its header or sampler words changed since the set last saw them, once per frame
//! otherwise (so contents refresh like any bound texture), and when a pipeline asks for a kind the set did not fill
//! yet. Entries that are empty, past the pool's limit or of another view type hold a placeholder. Every entry of
//! a set is written when the set is made, so no descriptor is ever left undefined.

use ash::vk;
use kirikae_maxwell::TexDim;
use kirikae_maxwell::translate::{POOL_KINDS, POOL_SAMPLERS, POOL_SET};

use crate::gpu::threed::{address, reg};
use crate::gpu::{Gpu, tic};
use crate::mem::GuestMemory;
use super::Renderer;
use super::submit::IN_FLIGHT;

/// Array lengths for the device's limits: (textures per kind, samplers per array); (0, 0) when the pool cannot be
/// supported. KIRIKAE_POOL_TEXTURES overrides the texture length (rounded to a power of two).
pub(super) fn sizes(nonuniform: bool, images: u32, samplers: u32) -> (u32, u32) {
    if !nonuniform || crate::env_var!("KIRIKAE_POOL").is_some_and(|v| v == "0") {
        return (0, 0);
    }
    // leave room for the bound textures of set 0 (two stages)
    let fit = |want: u32, limit: u32, arrays: u32| -> u32 {
        let mut n = want;
        while n > 256 && n * arrays + 1024 > limit {
            n /= 2;
        }
        if n * arrays + 1024 > limit { 0 } else { n }
    };
    let want = crate::env_var!("KIRIKAE_POOL_TEXTURES").and_then(|v| v.to_str()?.parse::<u32>().ok()).map_or(16384, |n| n.clamp(256, 1 << 20).next_power_of_two());
    let t = fit(want, images, POOL_KINDS);
    let s = fit(4096, samplers, 2);
    if t == 0 || s == 0 { (0, 0) } else { (t, s) }
}

pub(super) struct Pool {
    pub(super) layout: vk::DescriptorSetLayout,
    pub(super) dpool: vk::DescriptorPool,
    sets: Vec<Option<Set>>,
    /// kinds any pipeline asked for (bit k: texture kind k)
    kinds: u32,
}

struct Set {
    set: vk::DescriptorSet,
    /// serial of the batch it was last brought up to date for
    synced: u64,
    kinds: u32,
    tic: Vec<[u32; 8]>,
    tic_frame: Vec<u64>,
    tsc: Vec<[u32; 8]>,
    tic_pool: u64,
    tsc_pool: u64,
}

fn kind_of(kind: u32) -> (TexDim, bool, bool, vk::ImageViewType) {
    match kind {
        8 => return (TexDim::D1, false, false, vk::ImageViewType::TYPE_1D),
        9 => return (TexDim::D1, true, false, vk::ImageViewType::TYPE_1D_ARRAY),
        10 => return (TexDim::D3, false, false, vk::ImageViewType::TYPE_3D),
        _ => {}
    }
    let shadow = kind & 4 != 0;
    let array = kind & 1 != 0;
    let cube = kind & 2 != 0;
    let view = match (cube, array) {
        (false, false) => vk::ImageViewType::TYPE_2D,
        (false, true) => vk::ImageViewType::TYPE_2D_ARRAY,
        (true, false) => vk::ImageViewType::CUBE,
        (true, true) => vk::ImageViewType::CUBE_ARRAY,
    };
    (if cube { TexDim::Cube } else { TexDim::D2 }, array, shadow, view)
}

/// Less-or-equal: the compare function given to a compare sampler made from a sampler entry that has none.
const DEFAULT_COMPARE: u32 = 3;

impl Renderer {
    pub(super) fn pool_supported(&self) -> bool {
        self.pool_textures != 0
    }

    /// The pool's set layout, made on first use.
    pub(super) fn pool_layout(&mut self) -> Option<vk::DescriptorSetLayout> {
        if !self.pool_supported() {
            return None;
        }
        if let Some(p) = &self.texture_pool {
            return Some(p.layout);
        }
        let (t, s) = (self.pool_textures, self.pool_samplers);
        let mut bindings = Vec::new();
        for k in 0..POOL_KINDS {
            bindings.push(vk::DescriptorSetLayoutBinding::default().binding(k).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(t).stage_flags(vk::ShaderStageFlags::ALL));
        }
        for k in 0..2 {
            bindings.push(vk::DescriptorSetLayoutBinding::default().binding(POOL_SAMPLERS + k).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(s).stage_flags(vk::ShaderStageFlags::ALL));
        }
        let uab = self.pool_uab;
        let flag = if uab { vk::DescriptorBindingFlags::UPDATE_AFTER_BIND | vk::DescriptorBindingFlags::PARTIALLY_BOUND } else { vk::DescriptorBindingFlags::empty() };
        let flags = vec![flag; bindings.len()];
        let mut binding_flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let mut info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        if uab {
            info = info.flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL).push_next(&mut binding_flags);
        }
        let layout = match unsafe { self.device.create_descriptor_set_layout(&info, None) } {
            Ok(l) => l,
            Err(e) => {
                eprintln!("kirikae: texture pool layout failed ({e:?}); bindless textures are off");
                self.pool_textures = 0;
                return None;
            }
        };
        let sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: t * POOL_KINDS * IN_FLIGHT as u32 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: s * 2 * IN_FLIGHT as u32 },
        ];
        let pool_flags = if uab { vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND } else { vk::DescriptorPoolCreateFlags::empty() };
        let dpool = match unsafe { self.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().flags(pool_flags).max_sets(IN_FLIGHT as u32).pool_sizes(&sizes), None) } {
            Ok(p) => p,
            Err(e) => {
                eprintln!("kirikae: texture pool descriptors failed ({e:?}); bindless textures are off");
                unsafe { self.device.destroy_descriptor_set_layout(layout, None) };
                self.pool_textures = 0;
                return None;
            }
        };
        eprintln!("kirikae: bindless texture pool: {t} textures x {POOL_KINDS} kinds, {s} samplers{}", if uab { ", update-after-bind" } else { "" });
        self.texture_pool = Some(Pool { layout, dpool, sets: (0..IN_FLIGHT).map(|_| None).collect(), kinds: 0 });
        Some(layout)
    }

    fn pool_placeholder(&mut self, kind: u32) -> Result<vk::ImageView, String> {
        match kind_of(kind).3 {
            vk::ImageViewType::TYPE_1D => self.line_placeholder(false),
            vk::ImageViewType::TYPE_1D_ARRAY => self.line_placeholder(true),
            vk::ImageViewType::TYPE_3D => self.volume_placeholder(),
            view_type => self.placeholder(view_type),
        }
    }

    /// Bring the current batch's set up to date for a shader that uses `pool` (Shader::pool bits). Call where
    /// textures are gathered (outside a render pass).
    pub(super) fn pool_sync(&mut self, gpu: &Gpu, mem: &GuestMemory, regs: &[u32], pool: u32) -> Result<(), String> {
        if pool == 0 {
            return Ok(());
        }
        self.pool_layout().ok_or("bindless texture pool not supported by this device")?;
        let (t, s) = (self.pool_textures as usize, self.pool_samplers as usize);
        let want = pool & ((1 << POOL_KINDS) - 1);
        let p = self.texture_pool.as_mut().unwrap();
        p.kinds |= want;
        let kinds = p.kinds;
        let cur = self.current;
        if p.sets[cur].is_none() {
            let layouts = [p.layout];
            let set = unsafe { self.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(p.dpool).set_layouts(&layouts)) }.map_err(|e| format!("texture pool set: {e:?}"))?[0];
            p.sets[cur] = Some(Set { set, synced: 0, kinds: 0, tic: vec![[u32::MAX; 8]; t], tic_frame: vec![u64::MAX; t], tsc: vec![[u32::MAX; 8]; s], tic_pool: u64::MAX, tsc_pool: u64::MAX });
            // every entry starts as a placeholder
            let mut writes = Vec::new();
            for k in 0..POOL_KINDS {
                let view = self.pool_placeholder(k)?;
                writes.extend((0..t as u32).map(|i| (k, i, view, vk::Sampler::null())));
            }
            let smp = self.sampler(&tic::Sampler::default());
            let cmp = self.sampler(&tic::Sampler { compare: Some(DEFAULT_COMPARE), ..Default::default() });
            writes.extend((0..s as u32).map(|i| (POOL_SAMPLERS, i, vk::ImageView::null(), smp)));
            writes.extend((0..s as u32).map(|i| (POOL_SAMPLERS + 1, i, vk::ImageView::null(), cmp)));
            self.pool_write(set, &writes);
        }
        let serial = self.serial;
        {
            let set = self.texture_pool.as_ref().unwrap().sets[cur].as_ref().unwrap();
            if set.synced == serial && set.kinds & kinds == kinds {
                return Ok(());
            }
        }
        let frame = crate::display::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        let mut set = self.texture_pool.as_mut().unwrap().sets[cur].take().unwrap();
        let new_kinds = kinds & !set.kinds;
        let mut writes = Vec::new();

        // texture headers
        let tic_pool = address(regs, reg::TEX_HEADER_POOL);
        let tic_n = ((regs[reg::TEX_HEADER_POOL + 2] as usize).saturating_add(1)).min(t);
        let table = if tic_pool != 0 { gpu.read(mem, tic_pool, tic_n as u64 * 32) } else { None };
        let pool_moved = tic_pool != set.tic_pool;
        set.tic_pool = tic_pool;
        for i in 0..t {
            let words = match &table {
                Some(b) if i < tic_n => tic::words(&b[i * 32..i * 32 + 32]).unwrap(),
                _ => [0; 8],
            };
            let changed = words != set.tic[i] || pool_moved;
            let empty = words == [0; 8] || tic::texture_header(&words).address == 0;
            let due = changed || (!empty && set.tic_frame[i] != frame);
            let kinds_here = if due { kinds } else { new_kinds };
            if kinds_here == 0 {
                continue;
            }
            for k in 0..POOL_KINDS {
                if kinds_here >> k & 1 == 0 {
                    continue;
                }
                let view = if empty {
                    // already a placeholder unless this entry held a texture
                    if !changed && new_kinds >> k & 1 == 0 {
                        continue;
                    }
                    self.pool_placeholder(k)?
                } else {
                    let (dim, array, shadow, _) = kind_of(k);
                    // shadow kinds: a compare sampler, so a depth texture gets the view compares need
                    let tsc = if shadow { [1 << 9 | DEFAULT_COMPARE << 10, 0, 0, 0, 0, 0, 0, 0] } else { [0; 8] };
                    match self.texture_at(gpu, mem, words, tsc, u32::MAX, i as u32, dim, array, shadow) {
                        Ok((view, _)) => view,
                        Err(e) => {
                            // diagnostics: each distinct reason a pool entry falls back to a (black) placeholder
                            static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
                            let h = tic::texture_header(&words);
                            let why = format!("{e} [kind {k}, header type {} {}x{} fmt {:#x}/{:#x}]", h.texture_type, h.width, h.height, h.components, h.data_type);
                            let mut seen = SEEN.lock().unwrap();
                            if seen.len() < 60 && !seen.contains(&why) {
                                eprintln!("kirikae: texdiag: pool entry {i:#x} -> placeholder: {why} at {:#x}", h.address);
                                seen.push(why);
                            }
                            self.pool_placeholder(k)?
                        }
                    }
                };
                writes.push((k, i as u32, view, vk::Sampler::null()));
            }
            set.tic[i] = words;
            set.tic_frame[i] = frame;
        }

        // samplers
        let tsc_pool = address(regs, reg::TEX_SAMPLER_POOL);
        let tsc_n = ((regs[reg::TEX_SAMPLER_POOL + 2] as usize).saturating_add(1)).min(s);
        let table = if tsc_pool != 0 { gpu.read(mem, tsc_pool, tsc_n as u64 * 32) } else { None };
        let pool_moved = tsc_pool != set.tsc_pool;
        set.tsc_pool = tsc_pool;
        for i in 0..s {
            let words = match &table {
                Some(b) if i < tsc_n => tic::words(&b[i * 32..i * 32 + 32]).unwrap(),
                _ => [0; 8],
            };
            if words == set.tsc[i] && !pool_moved {
                continue;
            }
            set.tsc[i] = words;
            let state = tic::sampler(&words);
            let plain = self.sampler(&tic::Sampler { compare: None, ..state });
            let compare = self.sampler(&tic::Sampler { compare: Some(state.compare.unwrap_or(DEFAULT_COMPARE)), ..state });
            writes.push((POOL_SAMPLERS, i as u32, vk::ImageView::null(), plain));
            writes.push((POOL_SAMPLERS + 1, i as u32, vk::ImageView::null(), compare));
        }
        set.synced = serial;
        set.kinds |= kinds;
        let handle = set.set;
        self.texture_pool.as_mut().unwrap().sets[cur] = Some(set);
        self.stats.pool_writes += writes.len() as u64;
        self.stats.pool_syncs += 1;
        self.pool_write(handle, &writes);
        Ok(())
    }

    fn pool_write(&mut self, set: vk::DescriptorSet, writes: &[(u32, u32, vk::ImageView, vk::Sampler)]) {
        if writes.is_empty() {
            return;
        }
        let infos: Vec<vk::DescriptorImageInfo> = writes
            .iter()
            .map(|&(_, _, view, sampler)| vk::DescriptorImageInfo { sampler, image_view: view, image_layout: if view == vk::ImageView::null() { vk::ImageLayout::UNDEFINED } else { vk::ImageLayout::GENERAL } })
            .collect();
        let vk_writes: Vec<vk::WriteDescriptorSet> = writes
            .iter()
            .zip(&infos)
            .map(|(&(binding, element, view, _), info)| vk::WriteDescriptorSet {
                dst_set: set,
                dst_binding: binding,
                dst_array_element: element,
                descriptor_count: 1,
                descriptor_type: if view == vk::ImageView::null() { vk::DescriptorType::SAMPLER } else { vk::DescriptorType::SAMPLED_IMAGE },
                p_image_info: info,
                ..Default::default()
            })
            .collect();
        for chunk in vk_writes.chunks(65536) {
            unsafe { self.device.update_descriptor_sets(chunk, &[]) };
        }
    }

    /// Bind the current batch's pool set for a pipeline whose layout includes it. False when the set was not
    /// brought up to date for this batch (the draw must be skipped: its entries could name freed views).
    pub(super) fn pool_bind(&mut self, point: vk::PipelineBindPoint, layout: vk::PipelineLayout) -> bool {
        let Some(set) = self.texture_pool.as_ref().and_then(|p| p.sets[self.current].as_ref()) else { return false };
        if set.synced != self.serial {
            return false;
        }
        unsafe { self.device.cmd_bind_descriptor_sets(self.cmd, point, layout, POOL_SET, &[set.set], &[]) };
        true
    }
}
