//! Switch 2 ("NX2") system sessions: the graphics supervisor (gsv) and the sessions it hands out
//! (syncpt, gpu, vi2, gpu time).
//!
//! These are TIPC sessions reached through `ISelfController` 2000 (GetGraphicsSupervisor) rather
//! than through sm. Command numbers and layouts were worked out from the Switch 2 SDK's client
//! code; the community notes of the Eden "nx2" experiments (Fritchii NX2_NOTES.md) were used as a
//! map of what each command does. This is an independent implementation.
//!
//! Every command that is not implemented is logged once with its first data words and answered
//! with zeroed data, so the next step of the boot shows up in the log.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use crate::cpu::Cpu;
use crate::kernel::KObject;
use crate::services::{Reply, Request, Service};

/// Process-wide NX2 state.
#[derive(Default)]
struct State {
    seen: Mutex<HashSet<(String, u32)>>,
    /// gsv 204 syncpoint pages: (rw address, ro address, count, request event, notify event).
    syncpt: Mutex<Option<SyncptPages>>,
    /// gpu session id events (12) and syncpt slot events (22).
    gpu_events: Mutex<HashMap<u32, u32>>,
    slot_events: Mutex<HashMap<u32, u32>>,
    /// syncpt 201 waits not reached yet: (slot event, slot, syncpoint, value, mode)
    waits: Mutex<Vec<(u32, u32, u32, u64, u8)>>,
    next_device: std::sync::atomic::AtomicU32,
    /// gpu 101 memory handles -> (address, size)
    memory: Mutex<HashMap<u32, (u64, u64)>>,
    next_memory: std::sync::atomic::AtomicU32,
    /// gsv native memory objects (111 create, 114/423 bind): id -> (size, bound process address).
    /// The game allocates its own memory and binds it; the service only records the address so a later
    /// QueryNativeImage (426) can hand the GPU the right address.
    native_memory: Mutex<HashMap<u32, (u64, u64)>>,
    next_native_memory: std::sync::atomic::AtomicU32,
    /// gsv native images (429): base handle -> image. Handle i of a pool is base + i.
    native_images: Mutex<HashMap<u32, NativeImage>>,
    next_native_image: std::sync::atomic::AtomicU32,
}

/// A GPU native image pool (gsv 429): the memory it is bound to, how many images share the pool, the
/// 16-word image preference, and one image's block-linear size.
#[derive(Clone)]
struct NativeImage {
    count: u32,
    memory: u32,
    preference: [u32; 16],
    size: u64,
}

/// Block-linear native-image layout from the 16-word preference, matching the Switch 2 SDK exactly
/// (nn::gsv::shim::CalculateNativeImageLayout). Word 2 holds the dimensions ((w-1) | (h-1) << 16); word 5
/// is the pitch in 64-byte GOBs and word 4 the block-height log2 (block rows = 1 << it). When word 4/5 are
/// a valid block-linear preference they are used as-is, otherwise the pitch is width*4 aligned to 64 and
/// the block height is 2^7 = 128 rows. 4 bytes per pixel. size = pitch * align_up(height, block_rows);
/// alignment = max(64 * block_rows, 4 KiB).
#[derive(Clone, Copy)]
struct ImageLayout {
    width: u64,
    height: u64,
    pitch: u64,
    block_height_log2: u32,
    size: u64,
    alignment: u64,
}

fn image_layout(pref: &[u32; 16]) -> ImageLayout {
    let width = (pref[2] & 0xffff) as u64 + 1;
    let height = (pref[2] >> 16) as u64 + 1;
    let pitch_gobs = pref[5] as u64;
    let (pitch, block_height_log2) =
        if pref[4] <= 8 && pitch_gobs >= (width * 4 + 63) / 64 && pitch_gobs <= 4096 {
            (pitch_gobs * 64, pref[4])
        } else {
            ((width * 4).div_ceil(64) * 64, 7)
        };
    let block_rows = 1u64 << block_height_log2;
    let size = pitch * height.div_ceil(block_rows) * block_rows;
    let alignment = (64 * block_rows).max(0x1000);
    ImageLayout { width, height, pitch, block_height_log2, size, alignment }
}

/// gsv 1510 CalculateRequirements: image_layout, but a plain single-image block-linear preference lowers
/// the alignment to 4 KiB (nn::gsv::shim::Nx2CalculateNativeImageRequirements).
fn image_requirements(pref: &[u32; 16], count: u32) -> ImageLayout {
    let mut layout = image_layout(pref);
    let plain = count == 1
        && pref[0] == 0
        && pref[1] == 2
        && pref[3] == 0
        && (3..=8).contains(&pref[4])
        && pref[6] == 1
        && pref[7] == 1
        && layout.pitch == pref[5] as u64 * 64
        && pref[8..16].iter().all(|&v| v == 0);
    if plain {
        layout.alignment = 0x1000;
    }
    layout
}

fn read_preference(req: &Request) -> [u32; 16] {
    std::array::from_fn(|i| req.u32(i * 4))
}

#[derive(Clone, Copy)]
struct SyncptPages {
    rw: u64,
    ro: u64,
    count: u32,
    notify: u32,
}

const SYNCPT_VALUES: u64 = 0x40; // ro: u64 per syncpoint
const SYNCPT_RO_SUMMARY: u64 = 0x1040;
const SYNCPT_RO_BITS: u64 = 0x1100;
const SYNCPT_RW_SUMMARY: u64 = 0x0;
const SYNCPT_RW_BITS: u64 = 0x100;

fn state(c: &Cpu) -> Arc<State> {
    c.process().service_state("nx2", State::default)
}

/// Whether syncpoint `id` has reached `value` (mode 1: unsigned >=; otherwise the signed 32-bit
/// difference, as the sdk's syncpt library compares).
fn syncpt_reached(p: &crate::process::Process, id: u32, value: u64, mode: u8) -> bool {
    if id as usize >= crate::gpu::SYNCPOINTS {
        return true;
    }
    let cur = p.gpu.syncpoint(id);
    if mode == 1 { cur as u64 >= value } else { (cur.wrapping_sub(value as u32) as i32) >= 0 }
}

/// Signals the syncpt 201 waits whose syncpoint has reached its value.
fn check_syncpt_waits(p: &'static crate::process::Process) {
    let st = p.service_state("nx2", State::default);
    let mut waits = st.waits.lock().unwrap();
    waits.retain(|&(event, _, id, value, mode)| {
        if syncpt_reached(p, id, value, mode) {
            p.set_event(event, true);
            false
        } else {
            true
        }
    });
}

fn log(c: &Cpu, name: &str, req: &Request, what: &str) {
    let st = state(c);
    if !st.seen.lock().unwrap().insert((name.to_string(), req.cmd)) {
        return;
    }
    let words: Vec<String> = req.data.chunks(4).take(8).map(|w| {
        let mut b = [0u8; 4];
        b[..w.len()].copy_from_slice(w);
        format!("{:#x}", u32::from_le_bytes(b))
    }).collect();
    eprintln!(
        "kirikae: nx2 {name} cmd {} {what} [{}] copy={} move={} x={} a={} b={}",
        req.cmd,
        words.join(" "),
        req.copy_handles.len(),
        req.move_handles.len(),
        req.x.len(),
        req.a.len(),
        req.b.len()
    );
}

/// gsv 911 image pools: (first handle, image count, width, height, bytes per image).
fn pools() -> &'static Mutex<Vec<(u32, u32, u64, u64, u64)>> {
    static POOLS: std::sync::OnceLock<Mutex<Vec<(u32, u32, u64, u64, u64)>>> = std::sync::OnceLock::new();
    POOLS.get_or_init(|| Mutex::new(Vec::new()))
}

fn zeroed(c: &Cpu, name: &str, req: &Request) -> Reply {
    log(c, name, req, "(stub, zeroed)");
    Reply::ok().bytes(&[0; 0x20])
}

fn session(c: &Cpu, s: Arc<dyn Service>) -> Reply {
    Reply::ok().copy_handle(crate::ipc::new_session(c, s))
}

fn echo_u64(req: &Request) -> Reply {
    Reply::ok().u64(req.u64(0))
}

fn event_for(map: &Mutex<HashMap<u32, u32>>, c: &Cpu, key: u32) -> u32 {
    *map.lock().unwrap().entry(key).or_insert_with(|| c.process().create_event(false))
}

fn transfer_memory(c: &Cpu, h: u32) -> Option<(u64, u64)> {
    match c.process().handles.lock().unwrap().get(h) {
        Some(KObject::TransferMemory { addr, size }) => Some((addr, size)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// gsv

pub struct Gsv;

impl Service for Gsv {
    fn name(&self) -> String {
        "nx2:gsv".into()
    }

    fn call(&self, c: &mut Cpu, req: &Request) -> Reply {
        let n = "gsv";
        match req.cmd {
            0 => echo_u64(req),
            // Boot / register client handle / permission checks.
            4 | 5 | 11 | 101 | 201 | 301 | 401..=403 | 494 | 801 | 1101 | 1102 | 1111 | 1501..=1503 | 1601 => {
                log(c, n, req, "(ok)");
                Reply::ok()
            }
            115 => echo_u64(req), // granted features: all requested
            126 => Reply::ok().u32(0),
            202 => {
                log(c, n, req, "-> syncpt session");
                session(c, Arc::new(Syncpt))
            }
            204 => attach_syncpt_memory(c, req),
            305 => {
                log(c, n, req, "-> vi2 session");
                // open the game window now, before the renderer is created (it only sets up a swapchain
                // when a window exists), as the Switch 1 vi service does when a layer opens
                let p = c.process();
                crate::display::start(p, format!("kirikae - {:016x}", p.title_id));
                session(c, Arc::new(Vi2))
            }
            434 => Reply::ok(),
            497 => {
                log(c, n, req, "-> gpu session");
                session(c, Arc::new(Gpu))
            }
            // nn::codec::video::detail::InitializeServerContext: after 901 (decoder library
            // version) / 1001 (encoder), 906 and 1002 hand out the sessions of the video decoder and
            // encoder servers. Zeroed, they gave the game handle 0 and CreateVideoDecoderService
            // aborted Ocarina of Time (SendSyncRequest on handle 0, terminate result 2162-0001).
            906 => {
                log(c, n, req, "-> video decoder server session");
                session(c, Arc::new(VideoServer("vdec")))
            }
            1002 => {
                log(c, n, req, "-> video encoder server session");
                session(c, Arc::new(VideoServer("venc")))
            }
            1121 => session(c, Arc::new(Simple("gpu_time"))),
            1402 => {
                log(c, n, req, "-> nvsrv session");
                session(c, Arc::new(crate::services::nvdrv::Nvdrv { name: "nx2:nvsrv" }))
            }
            1510 => calculate_requirements(c, req),
            // nn::codec video decoder image pool: required size (u64) and alignment (u64) for a
            // VideoDecoderImagePreference (same layout as 1510: dims at +8, image count at +0x40).
            // Zeroed, the movie player allocated 0 bytes and InitializeDecoderImagePool aborted
            // the game with 2001-0101 (InvalidSize).
            991 => calculate_requirements(c, req),
            // nn::codec::InitializeDecoderImagePool: register an image pool (preference, image count,
            // native memory) -> the pool's first native image handle; image i of the pool is base + i
            // (gs::sdk::CalculateNativeImageHandle). Zeroed, every pool started at 0, so the movie
            // player's two one-image pools had the same image handle and it could not tell its frames
            // apart (GetDecoderOutputBufferProperties looped forever).
            911 => {
                static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
                let count = req.u32(64).max(1);
                let base = NEXT.fetch_add(count.next_power_of_two().max(16), std::sync::atomic::Ordering::Relaxed) << 8;
                let dims = req.u32(8);
                let (mut w, mut h) = ((dims & 0xffff) as u64 + 1, (dims >> 16) as u64 + 1);
                if dims == 0 {
                    (w, h) = (1920, 1080);
                }
                let pitch = (w * 4).div_ceil(64) * 64;
                let slot = (pitch * h.div_ceil(128) * 128).div_ceil(0x10000) * 0x10000;
                pools().lock().unwrap().push((base, count, w, h, slot));
                log(c, n, req, &format!("image pool {w}x{h} x{count} -> base {base:#x}"));
                Reply::ok().u32(base)
            }
            // nn::codec::ReadDecoderOutputImageNv12/Rgba: native image handle -> the image's
            // CpuUserImageDescriptor (0x80 bytes), which gs::sdk::ReadUserImageNv12 copies the frame
            // out with. Zeroed, the descriptor kind was 0 and the movie player aborted the game with
            // 2243-0128 in VideoDecoderBuffer::ReadBuffer. Kind 0xa = pitch-linear NV12: Y plane
            // offset (u32 +8) and pitch (u64 +0x10), UV plane offset (u32 +0x18) and pitch (u64 +0x20),
            // offsets relative to the pool's memory. No decoder runs, so the frame is whatever the
            // pool memory holds (black).
            961 => {
                let img = req.u32(0);
                let found = pools().lock().unwrap().iter().rev()
                    .find(|&&(b, cnt, ..)| img >= b && img < b + cnt.max(1))
                    .copied();
                let (b, w, h, slot) = found.map(|(b, _, w, h, s)| (b, w, h, s)).unwrap_or((img, 1920, 1080, 0));
                let pitch = w.div_ceil(64) * 64;
                let y_off = (img - b) as u64 * slot;
                let uv_off = y_off + pitch * h.div_ceil(2) * 2;
                let mut d = [0u8; 0x80];
                d[0] = 0xa;
                d[8..12].copy_from_slice(&(y_off as u32).to_le_bytes());
                d[0x10..0x18].copy_from_slice(&pitch.to_le_bytes());
                d[0x18..0x1c].copy_from_slice(&(uv_off as u32).to_le_bytes());
                d[0x20..0x28].copy_from_slice(&pitch.to_le_bytes());
                if std::env::var_os("KIRIKAE_DEBUG_VDEC").is_some() {
                    eprintln!("vdec read image {img:#x} -> {w}x{h} pitch {pitch} y {y_off:#x} uv {uv_off:#x}");
                }
                Reply::ok().bytes(&d)
            }
            // --- Switch 2 native graphics memory/image objects (nn::gpu / nn::gs). The game allocates
            // its own memory and binds it here; these calls hand back object ids and, on map, the bound
            // address plus a descriptor NVN reads. The old zeroed stub collided every id at 0 and gave
            // images a null address, so a game memset a null framebuffer during start-up.
            // 111(u8 mode, u64 size) -> u32 native memory id.
            111 => {
                let size = req.u64(4);
                let st = state(c);
                let id = st.next_native_memory.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                st.native_memory.lock().unwrap().insert(id, (size, 0));
                log(c, n, req, &format!("create native memory size {size:#x} -> id {id}"));
                Reply::ok().u32(id)
            }
            112 => {
                state(c).native_memory.lock().unwrap().remove(&req.u32(0));
                Reply::ok()
            }
            // 114(u32 id, u64 address, u64 size, ...) / 423(..., u32 parent, u64 offset): bind the
            // memory the game allocated to a native memory object.
            114 | 423 => {
                let (id, address, size) = (req.u32(0), req.u64(4), req.u64(12));
                let st = state(c);
                let mut m = st.native_memory.lock().unwrap();
                let e = m.entry(id).or_insert((0, 0));
                e.1 = address;
                if e.0 == 0 {
                    e.0 = size;
                }
                log(c, n, req, &format!("bind native memory {id} at {address:#x}+{size:#x}"));
                Reply::ok()
            }
            // 429(preference[16], u32 count, u32 memory id) -> u32 native image id. Image i of the pool
            // is base + i (gs::sdk::CalculateNativeImageHandle), so the ids are spaced by count.
            429 => {
                let preference = read_preference(req);
                let (count, memory) = (req.u32(64).max(1), req.u32(68));
                let size = image_layout(&preference).size;
                let st = state(c);
                let base = st.next_native_image.fetch_add(count, std::sync::atomic::Ordering::Relaxed) + 1;
                st.native_images.lock().unwrap().insert(base, NativeImage { count, memory, preference, size });
                log(c, n, req, &format!("create native image memory {memory} count {count} size {size:#x} -> id {base}"));
                Reply::ok().u32(base)
            }
            430 => {
                state(c).native_images.lock().unwrap().remove(&req.u32(0));
                Reply::ok()
            }
            // 435(preference[16], u32 count) -> u64 size of the GPU native image(s).
            435 => {
                let count = req.u32(64).max(1) as u64;
                let size = image_layout(&read_preference(req)).size * count;
                log(c, n, req, &format!("calculate native image size -> {size:#x}"));
                Reply::ok().u64(size)
            }
            // 314/315(u32 image, ...): remove/add a window alias image pool. Nothing to track here.
            314 | 315 => {
                log(c, n, req, "window image pool");
                Reply::ok()
            }
            // 426 MapNativeImage / 428 QueryNativeImage(u32 handle).
            426 | 428 => query_native_image(c, req),
            _ => zeroed(c, n, req),
        }
    }
}

/// gsv 426 (map) / 428 (query) native image: find the pool whose handle range covers `handle`, and
/// reply with the bound memory address + the image's offset in it (426 only), then a descriptor NVN
/// reads. The GPU reads guest memory directly, so the GPU address is the bound CPU address.
fn query_native_image(c: &Cpu, req: &Request) -> Reply {
    let handle = req.u32(0);
    let map = req.cmd == 426;
    let st = state(c);
    let found = st
        .native_images
        .lock()
        .unwrap()
        .iter()
        .find(|&(&base, img)| handle >= base && handle - base < img.count)
        .map(|(&base, img)| (base, img.clone()));
    let mut words = [0u32; 37];
    if let Some((base, img)) = found {
        let l = image_layout(&img.preference);
        let image_offset = (handle - base) as u64 * img.size;
        let mem_addr = st.native_memory.lock().unwrap().get(&img.memory).map_or(0, |&(_, a)| a);
        let gpu_address = if map { mem_addr + image_offset } else { 0 };
        words[0] = gpu_address as u32;
        words[1] = (gpu_address >> 32) as u32;
        words[2] = image_offset as u32;
        words[3] = (image_offset >> 32) as u32;
        // descriptor the NVN/SDK requires: byte 0x00 == 1, dimensions at 0x08, block/pitch at 0x10/0x14,
        // byte 0x20 == 1, layout kind at 0x24, offset at 0x28 and a non-zero size at 0x2c.
        let d = &mut words[4..];
        d[0] = 1;
        d[1] = img.preference[1];
        d[2] = img.preference[2];
        d[4] = l.block_height_log2;
        d[5] = (l.pitch / 64) as u32;
        d[8] = 1;
        d[9] = 1;
        d[11] = l.size as u32;
        log(c, "gsv", req, &format!("map native image {handle:#x} -> gpu {gpu_address:#x} size {:#x}", l.size));
    } else {
        log(c, "gsv", req, &format!("query native image {handle:#x} (unknown)"));
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    Reply::ok().bytes(&bytes)
}

/// 204(u32 version, u32 max syncpoints; copy: rw tmem 0x1000, ro tmem 0x2000).
/// Writes the page header into the ro page and returns (request event, notify event).
fn attach_syncpt_memory(c: &Cpu, req: &Request) -> Reply {
    let p = c.process();
    let st = state(c);
    let count = req.u32(4).min(((0x1000 - 0x40) / 8) as u32);
    let rw = req.copy_handles.first().and_then(|&h| transfer_memory(c, h));
    let ro = req.copy_handles.get(1).and_then(|&h| transfer_memory(c, h));
    log(c, "gsv", req, &format!("attach syncpt memory rw={rw:x?} ro={ro:x?}"));
    let request = p.create_event(false);
    let notify = p.create_event(false);
    if let (Some((rw, _)), Some((ro, ro_size))) = (rw, ro) {
        if ro_size >= 0x2000 {
            let w32 = |a: u64, v: u32| p.memory.write(a, &v.to_le_bytes());
            w32(ro, 1); // version
            w32(ro + 4, 0); // base id
            w32(ro + 8, count);
            w32(ro + 0xc, SYNCPT_VALUES as u32);
            w32(ro + 0x10, SYNCPT_RW_SUMMARY as u32);
            w32(ro + 0x14, SYNCPT_RO_SUMMARY as u32);
            w32(ro + 0x18, SYNCPT_RW_BITS as u32);
            w32(ro + 0x1c, SYNCPT_RO_BITS as u32);
            let pages = SyncptPages { rw, ro, count, notify };
            let first = st.syncpt.lock().unwrap().replace(pages).is_none();
            poll_syncpts(p, pages);
            if first {
                std::thread::Builder::new()
                    .name("nx2-syncpt".into())
                    .spawn(move || loop {
                        std::thread::sleep(std::time::Duration::from_micros(500));
                        poll_syncpts(p, pages);
                        check_syncpt_waits(p);
                    })
                    .ok();
            }
        }
    }
    Reply::ok().copy_handle(request).copy_handle(notify)
}

/// Mirrors syncpoint values into the shared page and acknowledges every armed wait (the client
/// rechecks its threshold and re-arms if it still has to wait).
fn poll_syncpts(p: &'static crate::process::Process, s: SyncptPages) {
    let mem = &p.memory;
    let r64 = |a: u64| mem.read(a, 8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()));
    let w64 = |a: u64, v: u64| mem.write(a, &v.to_le_bytes());
    for id in 0..s.count.min(crate::gpu::SYNCPOINTS as u32) {
        let v = p.gpu.syncpoint(id) as u64;
        let a = s.ro + SYNCPT_VALUES + id as u64 * 8;
        if r64(a) != v {
            w64(a, v);
        }
    }
    let mut acked = false;
    for w in 0..(s.count as u64).div_ceil(64) {
        let armed = r64(s.rw + SYNCPT_RW_BITS + w * 8);
        let a = s.ro + SYNCPT_RO_BITS + w * 8;
        if r64(a) != armed {
            w64(a, armed);
            acked = true;
        }
    }
    w64(s.ro + SYNCPT_RO_SUMMARY, r64(s.rw + SYNCPT_RW_SUMMARY));
    if acked {
        p.set_event(s.notify, true);
    }
}

/// 1510(preference[16 words], u32 count): u64 size, u64 alignment of a native image pool, via the exact
/// SDK layout (nn::gsv::shim::Nx2CalculateNativeImageRequirements).
fn calculate_requirements(c: &Cpu, req: &Request) -> Reply {
    let pref = read_preference(req);
    let count = req.u32(64).max(1);
    let layout = image_requirements(&pref, count);
    let size = layout.size * count as u64;
    log(c, "gsv", req, &format!("calculate requirements {}x{} -> {size:#x} align {:#x}", layout.width, layout.height, layout.alignment));
    Reply::ok().u64(size).u64(layout.alignment)
}

// ---------------------------------------------------------------------------------------------
// syncpt (gsv 202)

struct Syncpt;

impl Service for Syncpt {
    fn name(&self) -> String {
        "nx2:syncpt".into()
    }

    fn call(&self, c: &mut Cpu, req: &Request) -> Reply {
        let p = c.process();
        let st = state(c);
        match req.cmd {
            0 => echo_u64(req),
            1 => Reply::ok().u32(32),
            21 => zeroed(c, "syncpt", req),
            22 => Reply::ok().copy_handle(event_for(&st.slot_events, c, req.u32(0))),
            103 => {
                let id = !req.u32(0);
                let v = if (id as usize) < crate::gpu::SYNCPOINTS { p.gpu.syncpoint(id) as u64 } else { 0 };
                Reply::ok().u64(v).u32(0)
            }
            // 201(slot, !syncpoint, u64 value, mode): signal the slot when the syncpoint reaches the
            // value (checked now and by the syncpoint poll thread). Answering every wait at once broke
            // users that do not recheck the counter: OoT's movie player (VideoDecoderEventManager)
            // took the wake-up as "frame decoded" and aborted when the frame was not ready.
            201 => {
                let (slot, id, value, mode) = (req.u32(0), !req.u32(4), req.u64(8), req.data.get(16).copied().unwrap_or(0));
                let e = event_for(&st.slot_events, c, slot);
                let mut waits = st.waits.lock().unwrap();
                waits.retain(|w| w.1 != slot);
                // a new request re-arms the slot: its event from the last wait must not wake this one
                if syncpt_reached(p, id, value, mode) {
                    p.set_event(e, true);
                } else {
                    p.set_event(e, false);
                    waits.push((e, slot, id, value, mode));
                }
                Reply::ok()
            }
            // 202(slot): cancel; the client waits for the slot to be signalled as the acknowledgement.
            202 => {
                let slot = req.u32(0);
                st.waits.lock().unwrap().retain(|w| w.1 != slot);
                let e = event_for(&st.slot_events, c, slot);
                p.set_event(e, true);
                Reply::ok()
            }
            _ => zeroed(c, "syncpt", req),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// gpu (gsv 497)

struct Gpu;

impl Service for Gpu {
    fn name(&self) -> String {
        "nx2:gpu".into()
    }

    fn call(&self, c: &mut Cpu, req: &Request) -> Reply {
        let p = c.process();
        let st = state(c);
        match req.cmd {
            0 => echo_u64(req),
            11 => Reply::ok().u32(0).u32(31),
            33 => Reply::ok().u32(1),
            // 41(name, flags, label): a graphics device id (non-zero)
            41 => {
                let id = st.next_device.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                log(c, "gpu", req, &format!("create graphics device -> {id}"));
                Reply::ok().u32(id)
            }
            42 => Reply::ok(),
            // 203: kind, start, size of the address space NVN reserves from
            203 => Reply::ok().u64(1).u64(0x800_0000).u64(0xc0_0000_0000 - 0x800_0000),
            12 => Reply::ok().copy_handle(event_for(&st.gpu_events, c, req.u32(0) % 32)),
            21 => {
                let e = event_for(&st.gpu_events, c, req.u32(0) % 32);
                p.set_event(e, true);
                log(c, "gpu", req, "(start)");
                Reply::ok()
            }
            22 => {
                log(c, "gpu", req, "-> sub-session");
                session(c, Arc::new(Gpu))
            }
            // --- sub-session (22) memory jobs; GPU VA == CPU VA for registered memory ---
            101 => {
                let (start, last) = (req.u64(0), req.u64(8));
                if std::env::var_os("KIRIKAE_TRACE_IOCTL").is_some() {
                    log(c, "gpu", req, &format!("register memory [{start:#x}, {last:#x}]"));
                }
                let size = last.wrapping_sub(start).wrapping_add(1);
                if last > start {
                    p.gpu.map(start, start, size);
                }
                let h = st.next_memory.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                st.memory.lock().unwrap().insert(h, (start, size));
                Reply::ok().u32(h)
            }
            102 => {
                if let Some((addr, _)) = st.memory.lock().unwrap().remove(&req.u32(0)) {
                    p.gpu.unmap(addr);
                }
                signal_slot(c, req.u32(4));
                Reply::ok()
            }
            // 211 map [first, last] -> memory handle + offset; slot at word 15
            211 => {
                let (first, last, h, off) = (req.u64(4), req.u64(12), req.u32(20), req.u64(24));
                if std::env::var_os("KIRIKAE_TRACE_IOCTL").is_some() {
                    log(c, "gpu", req, &format!("map gpu [{first:#x}, {last:#x}] -> handle {h} + {off:#x}"));
                }
                if let Some(&(addr, _)) = st.memory.lock().unwrap().get(&h) {
                    if last > first {
                        p.gpu.map(first, addr + off, last - first + 1);
                    }
                } else {
                    log(c, "gpu", req, &format!("map of unknown memory handle {h}"));
                }
                signal_slot(c, req.u32(60));
                Reply::ok()
            }
            // 212 modify kind: reply the wanted kind; slot at word 8
            212 => {
                signal_slot(c, req.u32(32));
                Reply::ok().u32(req.u32(20) & 0xff)
            }
            // 213 unmap [first, last]; slot at word 6
            213 => {
                p.gpu.unmap(req.u64(4));
                signal_slot(c, req.u32(24));
                Reply::ok()
            }
            // 214 GPU-only / sparse region [first, last]; slot at word 9
            // The region has no CPU mapping on the console (device memory: render targets, textures the GPU
            // writes). Here the GPU is emulated on guest memory, so it is backed by fresh guest pages at the
            // top of the address space, above anything the guest maps (back_gpu_only).
            214 => {
                let (first, last) = (req.u64(4), req.u64(12));
                let size = last.wrapping_sub(first).wrapping_add(1);
                match (last > first).then(|| back_gpu_only(&p.memory, size)).flatten() {
                    Some(at) => {
                        p.gpu.map(first, at, size);
                        log(c, "gpu", req, &format!("gpu-only region [{first:#x}, {last:#x}] backed at guest {at:#x}"));
                    }
                    None => log(c, "gpu", req, &format!("gpu-only region [{first:#x}, {last:#x}] (could not back it)")),
                }
                signal_slot(c, req.u32(36));
                Reply::ok()
            }
            215 => {
                signal_slot(c, req.u32(24));
                Reply::ok()
            }
            201 => Reply::ok().u64(0x800_0000).u64(0xc0_0000_0000 - 0x800_0000),
            202 => Reply::ok().u64(u64::MAX).u64(0), // empty gsv partition
            _ => zeroed(c, "gpu", req),
        }
    }
}

fn signal_slot(c: &Cpu, slot: u32) {
    let st = state(c);
    let e = event_for(&st.gpu_events, c, slot % 32);
    c.process().set_event(e, true);
}

// ---------------------------------------------------------------------------------------------
// vi2 (gsv 305)

struct Vi2;

/// Buffer slots of a layer the client may use (vi2 212 / 228 / 229).
const VI2_SLOTS: u64 = 0x7fff;
/// vi2 31 hands out up to this many "native events" per session.
const VI2_NATIVE_EVENTS: usize = 8;

/// vi2 native events: slot index -> (event handle, fires on vblank).
#[derive(Default)]
struct Vi2State {
    native: Mutex<[Option<(u32, bool)>; VI2_NATIVE_EVENTS]>,
    vsync_started: std::sync::atomic::AtomicBool,
    presents: std::sync::atomic::AtomicU64,
}

fn vi2_state(c: &Cpu) -> Arc<Vi2State> {
    c.process().service_state("nx2-vi2", Vi2State::default)
}

/// A 60 Hz thread that signals every native event bound to vblank (all of them until 263..271
/// rebind one to a change notification). Games wait on these before they submit GPU work.
fn vi2_start_vsync(c: &Cpu, st: &Arc<Vi2State>) {
    use std::sync::atomic::Ordering;
    if st.vsync_started.swap(true, Ordering::Relaxed) {
        return;
    }
    let p = c.process();
    let st = st.clone();
    let _ = std::thread::Builder::new().name("kirikae-nx2-vsync".into()).spawn(move || {
        let period = std::time::Duration::from_nanos(1_000_000_000 / 60);
        let mut next = std::time::Instant::now();
        loop {
            next += period;
            std::thread::sleep(next.saturating_duration_since(std::time::Instant::now()));
            if p.sched.exiting.load(Ordering::Relaxed) {
                return;
            }
            let handles: Vec<u32> = st.native.lock().unwrap().iter().flatten().filter(|e| e.1).map(|e| e.0).collect();
            for h in handles {
                p.set_event(h, true);
            }
        }
    });
}

fn vi2_native_event(c: &Cpu, index: u32) -> Reply {
    let st = vi2_state(c);
    let Some(slot) = st.native.lock().unwrap().get_mut(index as usize).map(|e| *e.get_or_insert_with(|| (c.process().create_event(false), true))) else {
        return Reply::err(0x1);
    };
    vi2_start_vsync(c, &st);
    Reply::ok().copy_handle(slot.0)
}

/// 261..272 (u64 display name, u32 index): bind a native event to vblank (261) or to a change
/// notification (odd 263..271: fire once so the game reads the current state; nothing changes
/// here), or unbind it (even).
fn vi2_bind(c: &Cpu, req: &Request) -> Reply {
    let index = req.u32(8) as usize;
    let st = vi2_state(c);
    let mut native = st.native.lock().unwrap();
    if let Some(Some(e)) = native.get_mut(index) {
        e.1 = req.cmd == 261;
        if req.cmd != 261 && req.cmd % 2 == 1 {
            c.process().set_event(e.0, true);
        }
    }
    Reply::ok()
}

impl Service for Vi2 {
    fn name(&self) -> String {
        "nx2:vi2".into()
    }

    fn call(&self, c: &mut Cpu, req: &Request) -> Reply {
        use std::sync::atomic::Ordering;
        let p = c.process();
        let docked = crate::services::apm::PERFORMANCE_MODE == 1;
        match req.cmd {
            0 => echo_u64(req),
            1 | 3 => Reply::ok().u32(1),
            // timestamp recorders per layer: nn::vi::detail::LayerHistory makes 7
            5 => Reply::ok().u32(7),
            11 => {
                log(c, "vi2", req, "-> event");
                Reply::ok().copy_handle(p.create_event(true))
            }
            // 31(u32 index) acquire / 32(handle, u32 index) duplicate a native event
            31 | 32 => vi2_native_event(c, req.u32(0)),
            // QueryDisplayRefreshRate: u32 Hz (sdk accepts -1, 60, 120), then a bool
            103 => Reply::ok().u32(60).u32(0),
            // QueryDisplayHdrStatus: u64 format (1 = SDR), u16 peak nits
            104 => Reply::ok().u64(1).u32(400),
            // QueryDisplayHdrPaperWhite: u16 nits (BT.2408 reference white)
            105 => Reply::ok().u32(203),
            // GetBufferMaxResolution("default"): 1 = 720p, 2 = 1080p, 4 = 1440p
            106 => Reply::ok().u64(if docked { 4 } else { 2 }),
            // GetLayerBufferBits(u64 layer): ready buffer slots; the client polls once a second
            // until some are set (Ocarina of Time waited here forever on a zero reply)
            212 => Reply::ok().u64(VI2_SLOTS),
            // CancelClientBuffer
            228 => Reply::ok().u64(VI2_SLOTS).bytes(&[0; 16]),
            // PresentClientBuffer: word 3 slot, 4 image id, ~21 fence syncpoint, 23 fence value
            229 => {
                let n = vi2_state(c).presents.fetch_add(1, Ordering::Relaxed);
                crate::gpu::frame_presented();
                let shown = if crate::display::headless() { None } else { Some(p.gpu.present_last_target()) };
                if n < 4 || n % 600 == 0 {
                    eprintln!("kirikae: nx2 vi2 present #{n}: {shown:?}, last target {:x?}", p.gpu.last_target());
                }
                if shown == Some(crate::gpu::vulkan::Presented::Shown) {
                    let frame = if crate::display::dump_due() {
                        p.gpu.last_target().and_then(|(cpu, width, height)| p.gpu.read_pixels(cpu, width, height).map(|pixels| crate::display::Frame { width, height, pixels }))
                    } else {
                        None
                    };
                    crate::display::presented(p, frame.as_ref());
                }
                if n < 4 || n % 600 == 0 {
                    eprintln!("kirikae: nx2 vi2 present #{n} slot={} image={}", req.u32(8), req.u32(12));
                }
                Reply::ok().u64(VI2_SLOTS).bytes(&[0; 16])
            }
            261..=272 => vi2_bind(c, req),
            _ => zeroed(c, "vi2", req),
        }
    }
}

// ---------------------------------------------------------------------------------------------

/// The video decoder / encoder server: command 1 (CreateVideoDecoderService /
/// CreateVideoEncoderService) opens a service session. The codecs themselves are not emulated yet:
/// that session logs and zeroes every request.
struct VideoServer(&'static str);

impl Service for VideoServer {
    fn name(&self) -> String {
        format!("nx2:{}", self.0)
    }

    fn call(&self, c: &mut Cpu, req: &Request) -> Reply {
        match req.cmd {
            0 => echo_u64(req),
            1 => {
                log(c, self.0, req, "-> service session (codec not emulated)");
                session(c, Arc::new(VideoService(if self.0 == "vdec" { "vdec-service" } else { "venc-service" }, Mutex::new(None), Mutex::new(VideoQueue::default()))))
            }
            _ => zeroed(c, self.0, req),
        }
    }
}

/// A video decoder / encoder service session (VideoDecService). The codec is not emulated: it behaves as a
/// decoder that consumes input at once and outputs blank frames, so a movie plays to its end (black).
/// Protocol (nn::codec Av1/Vp9/H264 decoders, from OoT's sdk): 3 = the "submission ready" event the
/// player waits on before submitting more input; 6 = Start; 109 = SubmitInputBuffer (-> 8-byte id);
/// 311 = RegisterBuffer (-> 16-byte sync handle; the buffer goes to the client's ready ring);
/// 314 = ReleaseOutputBuffer (-> 16-byte sync handle; back to the ready ring). Acquire is client-side.
/// 213 = next output's properties (GetAv1DecoderOutputBufferProperties loops on it until the image
/// handle names the buffer it acquired): image handle, width, height, width, height, pad, timestamp
/// (u64), flag. Buffers come back in the order they were registered / released, so a FIFO of image
/// handles answers it; frames are 1920x1080 (the size set with 101) at 60 fps timestamps.
/// Readiness: the sync handle 311/314 return is a syncpoint fence (nn::gs::NativeSyncHandle as the
/// sdk's syncpt library reads it, TryWaitSyncPoint at sdk+0x5d4290: u32 = !syncpoint id, u8 mode
/// (0 = signed 32-bit compare), u64 threshold; all zero = no fence, always signalled) on a syncpoint
/// of this decoder; each buffer gets the next threshold and each
/// submitted input (109) advances the syncpoint by one, so a buffer is ready once a frame was "decoded"
/// into it. After a flush (8) nothing is submitted, the released buffers stay unready, and the player's
/// flush loop (movie::VideoDecoder::Flush: take ready frames, release them) ends. With an all-zero
/// handle every buffer was always ready and that loop never ended.
/// The event is signalled after every submit / register / release, so the player never waits on it.
/// (Zeroed, 3 returned handle 0 and the game aborted with 2001-0114; never signalled, the movie and the
/// game's main loop waiting on it froze after ~700 frames.)
struct VideoService(&'static str, Mutex<Option<u32>>, Mutex<VideoQueue>);

#[derive(Default)]
struct VideoQueue {
    images: std::collections::VecDeque<u32>,
    frames: u64,
    width: u32,
    height: u32,
    syncpoint: Option<u32>,
    issued: u64,
    /// cmd 8 (end of stream) seen: no more frames will be decoded.
    eos: bool,
}

impl VideoQueue {
    fn fence(&mut self, c: &Cpu) -> Vec<u8> {
        let id = *self.syncpoint.get_or_insert_with(|| c.process().gpu.alloc_syncpoint());
        self.issued += 1;
        // After end of stream nothing more is decoded, so a buffer acquired then must never become
        // ready: a threshold far ahead of the syncpoint (signed 32-bit compare, mode 0). With an
        // already-reached fence the movie player's flush (take ready frame -> release -> acquire
        // the next) never ran dry, and Ocarina of Time froze at the end of its opening movie.
        let value = if self.eos { (c.process().gpu.syncpoint(id) as u64).wrapping_add(0x4000_0000) & 0xffff_ffff } else { self.issued };
        let mut b = Vec::with_capacity(0x20);
        b.extend_from_slice(&(!id).to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&value.to_le_bytes());
        b.resize(0x20, 0);
        b
    }
}

impl VideoService {
    fn ready(&self, c: &Cpu) -> u32 {
        let mut e = self.1.lock().unwrap();
        *e.get_or_insert_with(|| c.process().create_event(false))
    }

    fn signal(&self, c: &Cpu) {
        let e = self.ready(c);
        c.process().set_event(e, true);
    }
}

impl Service for VideoService {
    fn name(&self) -> String {
        format!("nx2:{}", self.0)
    }

    fn call(&self, c: &mut Cpu, req: &Request) -> Reply {
        match req.cmd {
            0 => echo_u64(req),
            3 => {
                log(c, self.0, req, "-> submission ready event");
                let e = self.ready(c);
                c.process().set_event(e, true);
                Reply::ok().copy_handle(e)
            }
            6 => {
                self.2.lock().unwrap().eos = false;
                log(c, self.0, req, "start (ok)");
                Reply::ok()
            }
            // end of stream (sent after the last input buffer): the decoder drains
            8 => {
                self.2.lock().unwrap().eos = true;
                if std::env::var_os("KIRIKAE_DEBUG_VDEC").is_some() {
                    eprintln!("kirikae: vdec end of stream");
                }
                log(c, self.0, req, "end of stream (ok)");
                self.signal(c);
                Reply::ok()
            }
            101 => {
                let mut q = self.2.lock().unwrap();
                (q.width, q.height) = (req.u32(0), req.u32(4));
                log(c, self.0, req, "configure (ok)");
                Reply::ok().bytes(&[0; 0x20])
            }
            311 | 314 => {
                let fence = {
                    let mut q = self.2.lock().unwrap();
                    if !q.eos {
                        q.images.push_back(req.u32(0));
                    }
                    let f = q.fence(c);
                    if std::env::var_os("KIRIKAE_DEBUG_VDEC").is_some() {
                        eprintln!("kirikae: vdec {} image {:#x} -> fence {} (queue {})", req.cmd, req.u32(0), u64::from_le_bytes(f[8..16].try_into().unwrap()), q.images.len());
                    }
                    f
                };
                self.signal(c);
                Reply::ok().bytes(&fence)
            }
            109 => {
                self.2.lock().unwrap().eos = false;
                if let Some(id) = self.2.lock().unwrap().syncpoint {
                    let v = c.process().gpu.increment(id, 1);
                    if std::env::var_os("KIRIKAE_DEBUG_VDEC").is_some() {
                        eprintln!("kirikae: vdec submit -> syncpoint {id} = {v}");
                    }
                }
                self.signal(c);
                Reply::ok().bytes(&[0; 0x20])
            }
            213 => {
                let mut q = self.2.lock().unwrap();
                let Some(image) = q.images.pop_front() else {
                    if std::env::var_os("KIRIKAE_DEBUG_VDEC").is_some() {
                        eprintln!("kirikae: vdec 213 with an empty queue");
                    }
                    return Reply::ok().bytes(&[0; 0x24]);
                };
                if std::env::var_os("KIRIKAE_DEBUG_VDEC").is_some() {
                    eprintln!("kirikae: vdec 213 -> image {image:#x} frame {}", q.frames);
                }
                let (w, h) = (if q.width == 0 { 1920 } else { q.width }, if q.height == 0 { 1080 } else { q.height });
                let ts = q.frames * 1_000_000_000 / 60;
                q.frames += 1;
                let mut b = Vec::with_capacity(0x24);
                for v in [image, w, h, w, h, 0] {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                b.extend_from_slice(&ts.to_le_bytes());
                b.extend_from_slice(&[0; 4]);
                Reply::ok().bytes(&b)
            }
            _ => zeroed(c, self.0, req),
        }
    }
}

/// A session that only handshakes and logs everything else.
struct Simple(&'static str);

impl Service for Simple {
    fn name(&self) -> String {
        format!("nx2:{}", self.0)
    }

    fn call(&self, c: &mut Cpu, req: &Request) -> Reply {
        match req.cmd {
            0 => echo_u64(req),
            _ => zeroed(c, self.0, req),
        }
    }
}

/// Guest pages for a GPU-only region, allocated downwards from the top of the 39-bit address space (the
/// guest's own regions - code, heap, stack, alias - are all far lower). None if the space is taken.
fn back_gpu_only(memory: &crate::mem::GuestMemory, size: u64) -> Option<u64> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(crate::mem::ADDR_MASK + 1 - 0x10_0000_0000);
    let size = size.div_ceil(0x20_0000) * 0x20_0000;
    let mut at = NEXT.load(Ordering::Relaxed).checked_sub(size)? & !0x1f_ffff;
    // skip anything already mapped there
    for _ in 0..64 {
        let r = memory.query(at);
        if r.state == crate::mem::state::FREE && r.range.end >= at + size {
            break;
        }
        at = r.range.start.checked_sub(size)? & !0x1f_ffff;
    }
    memory.map_as(at, size, crate::mem::state::NORMAL, crate::mem::perm::RW).ok()?;
    NEXT.store(at, Ordering::Relaxed);
    Some(at)
}
