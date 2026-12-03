use std::collections::HashMap;
use std::io::Write;
use std::sync::{Arc, Mutex};

use super::h264::{self, PictureInfo};
use super::vp9;
use super::{block_linear_size, to_block_linear, trace, Dma};

mod reg {
    pub const APPLICATION_ID: u32 = 0x200 / 4;
    pub const EXECUTE: u32 = 0x300 / 4;
    pub const DRV_PIC_SETUP: u32 = 0x404 / 4;
    pub const IN_BUF_BASE: u32 = 0x408 / 4;
    pub const PICTURE_LUMA: u32 = 0x430 / 4;
    pub const PICTURE_CHROMA: u32 = 0x474 / 4;
    pub const VP9_PROB_TAB: u32 = 0x5c0 / 4;
    pub const VP9_CTX_COUNTER: u32 = 0x5c4 / 4;
    pub const COUNT: usize = 0x800 / 4;
}

const CODEC_H264: u32 = 3;
const CODEC_VP8: u32 = 5;
const CODEC_VP9: u32 = 9;

const SURFACE_BLOCK_HEIGHT_LOG2: u32 = 1;

/// Split an Annex-B stream into (NAL type, payload length) pairs, in stream order.
/// Start codes (00 00 01 and 00 00 00 01) end the previous NAL; trailing zeros are dropped.
fn nals(stream: &[u8]) -> Vec<(u8, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 3 < stream.len() {
        if !(stream[i] == 0 && stream[i + 1] == 0 && stream[i + 2] == 1) {
            i += 1;
            continue;
        }
        let start = i + 3;
        let mut end = stream.len();
        let mut j = start;
        while j + 2 < stream.len() {
            if stream[j] == 0 && stream[j + 1] == 0 && (stream[j + 2] == 1 || stream[j + 2] == 0) {
                end = j;
                break;
            }
            j += 1;
        }
        // Padding zeros at the end of the buffer are not part of the NAL payload.
        while end > start && stream[end - 1] == 0 {
            end -= 1;
        }
        out.push((stream[start] & 0x1f, end - start));
        i = end;
    }
    out
}

pub struct Nvdec {
    regs: Vec<u32>,
    h264: HashMap<u32, h264::Decoder>,
    /// The frame the last picture on a channel produced, with the surfaces that picture named.
    /// OpenH264 reports the frame of the picture before the one just submitted, so the surface write
    /// is deferred by one picture, which keeps every frame in the surface of the picture that made it.
    h264_pending: HashMap<u32, (Option<h264::Frame>, u32, u32)>,
    vp9: Arc<Mutex<Vp9State>>,
    pictures: u64,
}

#[derive(Default)]
struct Vp9State {
    decoders: HashMap<u32, vp9::Decoder>,
    pictures: vp9::Pictures,
    decoded: u64,
}

impl Default for Nvdec {
    fn default() -> Self {
        Nvdec { regs: vec![0; reg::COUNT], h264: HashMap::new(), h264_pending: HashMap::new(), vp9: Arc::default(), pictures: 0 }
    }
}

impl Nvdec {
    pub fn write(&mut self, dma: &Dma, context: u32, method: u32, value: u32) -> Result<(), String> {
        if let Some(r) = self.regs.get_mut(method as usize) {
            *r = value;
        }
        if method == reg::EXECUTE {
            return match self.regs[reg::APPLICATION_ID as usize] {
                CODEC_H264 => self.decode_h264(dma, context),
                CODEC_VP8 => Err("NVDEC: VP8 is not supported".into()),
                CODEC_VP9 => self.decode_vp9(dma, context),
                id => Err(format!("NVDEC: codec {id} is not supported")),
            };
        }
        Ok(())
    }

    fn decode_h264(&mut self, dma: &Dma, context: u32) -> Result<(), String> {
        let setup = self.regs[reg::DRV_PIC_SETUP as usize];
        let raw = dma.read(setup, h264::PICTURE_INFO_SIZE).ok_or_else(|| format!("NVDEC: picture setup {setup:#x} is not mapped"))?;
        let info = PictureInfo::parse(&raw);
        let base = self.regs[reg::IN_BUF_BASE as usize];
        let slices = dma.read(base, info.bitstream_size as usize).ok_or_else(|| format!("NVDEC: bitstream {base:#x} is not mapped"))?;
        if info.field_pic || !info.frame_mbs_only {
            return Err("NVDEC: interlaced H.264 is not supported".into());
        }
        if let Some(dir) = std::env::var_os("KIRIKAE_VIDEO_DUMP") {
            let path = std::path::Path::new(&dir).join(format!("nvdec-{context}.h264"));
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let _ = f.write_all(&h264::parameter_sets(&info));
                let _ = f.write_all(&slices);
            }
        }
        if let Some(c) = crate::debug_tools::config().filter(|c| c.dump_h264) {
            let annexb = [h264::parameter_sets(&info), slices.clone()].concat();
            let _ = std::fs::create_dir_all(c.dir.join("video"));
            let stream = crate::debug_tools::path("video", &format!("nvdec-{context}.annexb.h264"));
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&stream) {
                let _ = f.write_all(&annexb);
            }
            let header = format!("picture {} ch{context}: {}x{} MBs, {} bytes at {base:#x} in {} slices, frame_num {}", self.pictures + 1, info.width_mbs, info.height_mbs, info.bitstream_size, info.num_slices, info.frame_num);
            crate::debug_tools::log("video", "nal_trace.log", &header);
            for (kind, len) in nals(&annexb) {
                crate::debug_tools::nal(kind as u64, len as u64);
                crate::debug_tools::log("video", "nal_trace.log", &format!("  nal {kind} len {len}"));
            }
        }
        let decoder = match self.h264.entry(context) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(h264::Decoder::new()?),
        };
        let result = decoder.decode(&info, &slices);
        if crate::debug_tools::config().is_some_and(|c| c.dump_h264) {
            let outcome = match &result {
                Ok(Some(f)) => format!("-> frame {}x{}", f.width, f.height),
                Ok(None) => "-> no output".to_string(),
                Err(e) => format!("-> decode error: {e}"),
            };
            crate::debug_tools::log("video", "nal_trace.log", &format!("picture {} {}", self.pictures + 1, outcome));
        }
        let frame = result?;
        self.pictures += 1;
        let surface = (info.output_surface as usize).min(16);
        let luma = self.regs[reg::PICTURE_LUMA as usize + surface].wrapping_add(info.luma_frame_offset);
        let chroma = self.regs[reg::PICTURE_CHROMA as usize + surface].wrapping_add(info.chroma_frame_offset);
        if trace() {
            eprintln!(
                "nvdec: H.264 picture {} on channel {context}: {}x{} MBs, {} bytes in {} slices, frame_num {}, surface {surface} (luma {:#x}, chroma {:#x}) -> {}",
                self.pictures,
                info.width_mbs,
                info.height_mbs,
                info.bitstream_size,
                info.num_slices,
                info.frame_num,
                (luma as u64) << 8,
                (chroma as u64) << 8,
                if frame.is_some() { "decoded" } else { "no output" }
            );
        }
        // Write the frame the previous picture produced into the surfaces that picture named, and
        // hold this picture's frame for the next call. The last frame of a stream stays held.
        let previous = self.h264_pending.insert(context, (frame, luma, chroma));
        let Some((Some(f), luma, chroma)) = previous else { return Ok(()) };
        let y = to_block_linear(&f.y, f.width, f.width, f.height, SURFACE_BLOCK_HEIGHT_LOG2);
        let uv_width = f.width.div_ceil(2) * 2;
        let uv = to_block_linear(&f.uv, uv_width, uv_width, f.height.div_ceil(2), SURFACE_BLOCK_HEIGHT_LOG2);
        if !dma.write(luma, &y) || !dma.write(chroma, &uv) {
            return Err(format!("NVDEC: output surface {surface} is not mapped"));
        }
        Ok(())
    }

    fn decode_vp9(&mut self, dma: &Dma, context: u32) -> Result<(), String> {
        let reg = |r: u32| self.regs[r as usize];
        let setup = reg(reg::DRV_PIC_SETUP);
        let raw = dma.read(setup, vp9::PICTURE_INFO_SIZE).ok_or_else(|| format!("NVDEC: picture setup {setup:#x} is not mapped"))?;
        let info = vp9::PictureInfo::parse(&raw);
        let probs = dma.read(reg(reg::VP9_PROB_TAB), vp9::PROBS_SIZE).ok_or("NVDEC: VP9 probability tables are not mapped")?;
        let tiles = dma.read(reg(reg::IN_BUF_BASE), info.bitstream_size as usize).ok_or("NVDEC: VP9 bitstream is not mapped")?;
        let luma: [u32; 4] = std::array::from_fn(|i| self.regs[reg::PICTURE_LUMA as usize + i]);
        let chroma: [u32; 4] = std::array::from_fn(|i| self.regs[reg::PICTURE_CHROMA as usize + i]);
        let counter = reg(reg::VP9_CTX_COUNTER);
        let state = self.vp9.clone();
        let queued = std::time::Instant::now();
        dma.defer(move |dma| state.lock().unwrap().decode(dma, context, &info, &probs, &tiles, luma, chroma, counter, queued))
    }
}

#[cfg(test)]
mod tests {
    use super::nals;

    #[test]
    fn nal_split_finds_start_codes_in_order() {
        // SPS (7), PPS (8), slice (5): 4-byte code, then 3-byte codes. Lengths count the NAL header byte.
        let stream = [0, 0, 0, 1, 0x67, 0xAA, 0xBB, 0, 0, 1, 0x68, 0xCC, 0, 0, 1, 0x65, 0x11, 0x22, 0x33];
        assert_eq!(nals(&stream), vec![(7, 3), (8, 2), (5, 4)]);
    }

    #[test]
    fn nal_split_drops_trailing_zeros() {
        let stream = [0, 0, 1, 0x67, 0xAA, 0, 0];
        assert_eq!(nals(&stream), vec![(7, 2)]);
    }
}

impl Vp9State {
    #[allow(clippy::too_many_arguments)]
    fn decode(&mut self, dma: &Dma, context: u32, info: &vp9::PictureInfo, probs: &[u8], tiles: &[u8], luma: [u32; 4], chroma: [u32; 4], counter: u32, queued: std::time::Instant) -> Result<(), String> {
        let refs: [Option<vp9::Picture>; 3] = std::array::from_fn(|i| {
            self.pictures.get(luma[i]).or_else(|| {
                let (w, h) = (info.sizes[i].0 as usize, info.sizes[i].1 as usize);
                if w == 0 || h == 0 {
                    return None;
                }
                let y = dma.read(luma[i], block_linear_size(w, h, SURFACE_BLOCK_HEIGHT_LOG2))?;
                let uv = dma.read(chroma[i], block_linear_size(w.div_ceil(2) * 2, h.div_ceil(2), SURFACE_BLOCK_HEIGHT_LOG2))?;
                Some(vp9::picture_from_nv12(&y, &uv, w, h))
            })
        });
        let start = std::time::Instant::now();
        let decoded = self.decoders.entry(context).or_default().decode(info, probs, refs, tiles)?;
        let took = start.elapsed();
        self.decoded += 1;
        dma.write(counter, &decoded.counts);
        let (w, h) = (info.width() as usize, info.height() as usize);
        let (y, uv) = vp9::nv12(&decoded.picture);
        if let Some(dir) = std::env::var_os("KIRIKAE_VIDEO_DUMP").filter(|_| self.decoded.is_multiple_of(100)) {
            let path = std::path::Path::new(&dir).join(format!("nvdec-{}-{w}x{h}.nv12", self.decoded));
            let _ = std::fs::write(path, [y.as_slice(), uv.as_slice()].concat());
        }
        let y = to_block_linear(&y, w, w, h, SURFACE_BLOCK_HEIGHT_LOG2);
        let uv = to_block_linear(&uv, w.div_ceil(2) * 2, w.div_ceil(2) * 2, h.div_ceil(2), SURFACE_BLOCK_HEIGHT_LOG2);
        if !dma.write(luma[3], &y) || !dma.write(chroma[3], &uv) {
            return Err("NVDEC: VP9 output surface is not mapped".into());
        }
        self.pictures.put(luma[3], decoded.picture);
        if trace() {
            eprintln!(
                "nvdec: {:.3} s: VP9 picture {} on channel {context}: {}x{}{}, flags {:#x}, {} bytes -> surface {:#x} in {took:.1?} (+{:.1?} output, {:.1?} after submission)",
                crate::gpu::gpu_ticks() as f64 / 1e9,
                self.decoded,
                info.width(),
                info.height(),
                if info.key_frame() { " key frame" } else { "" },
                info.flags,
                info.bitstream_size,
                (luma[3] as u64) << 8,
                start.elapsed() - took,
                queued.elapsed()
            );
        }
        Ok(())
    }
}
