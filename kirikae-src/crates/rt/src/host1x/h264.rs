#[cfg(feature = "h264")]
use openh264::decoder::{DecodeOptions, Decoder as OpenH264, DecoderConfig, Flush};
#[cfg(feature = "h264")]
use openh264::formats::YUVSource;
#[cfg(feature = "h264")]
use openh264::OpenH264API;

use super::u32_at;

#[derive(Clone, Debug, PartialEq)]
pub struct PictureInfo {
    pub bitstream_size: u32,
    pub num_slices: u32,
    pub log2_max_pic_order_cnt_lsb_minus4: u32,
    pub delta_pic_order_always_zero: bool,
    pub frame_mbs_only: bool,
    pub width_mbs: u32,
    pub height_mbs: u32,
    pub entropy_coding_mode: bool,
    pub pic_order_present: bool,
    pub num_ref_idx_l0_active_minus1: u32,
    pub num_ref_idx_l1_active_minus1: u32,
    pub deblocking_filter_control_present: bool,
    pub redundant_pic_cnt_present: bool,
    pub transform_8x8_mode: bool,
    pub luma_frame_offset: u32,
    pub chroma_frame_offset: u32,
    pub mb_adaptive_frame_field: bool,
    pub direct_8x8_inference: bool,
    pub weighted_pred: bool,
    pub constrained_intra_pred: bool,
    pub field_pic: bool,
    pub log2_max_frame_num_minus4: u32,
    pub chroma_format_idc: u32,
    pub pic_order_cnt_type: u32,
    pub pic_init_qp_minus26: i32,
    pub chroma_qp_index_offset: i32,
    pub second_chroma_qp_index_offset: i32,
    pub weighted_bipred_idc: u32,
    pub output_surface: u32,
    pub frame_num: u32,
    pub scaling_4x4: [[u8; 16]; 6],
    pub scaling_8x8: [[u8; 64]; 2],
    pub qpprime_y_zero_transform_bypass: bool,
}

pub const PICTURE_INFO_SIZE: usize = 0x2fc;

impl PictureInfo {
    pub fn parse(b: &[u8]) -> PictureInfo {
        let flag = |o: usize| u32_at(b, o) != 0;
        let flags = u32_at(b, 0xb0) as u64 | (u32_at(b, 0xb4) as u64) << 32;
        let field = |lsb: u32, len: u32| ((flags >> lsb) & ((1 << len) - 1)) as u32;
        let signed = |lsb: u32, len: u32| ((flags << (64 - lsb - len)) as i64 >> (64 - len)) as i32;
        let mut scaling_4x4 = [[0u8; 16]; 6];
        for (i, l) in scaling_4x4.iter_mut().enumerate() {
            l.copy_from_slice(&b[0x1c0 + 16 * i..0x1d0 + 16 * i]);
        }
        let mut scaling_8x8 = [[0u8; 64]; 2];
        for (i, l) in scaling_8x8.iter_mut().enumerate() {
            l.copy_from_slice(&b[0x220 + 64 * i..0x260 + 64 * i]);
        }
        PictureInfo {
            bitstream_size: u32_at(b, 0x48),
            num_slices: u32_at(b, 0x4c),
            log2_max_pic_order_cnt_lsb_minus4: u32_at(b, 0x58),
            delta_pic_order_always_zero: flag(0x5c),
            frame_mbs_only: flag(0x60),
            width_mbs: u32_at(b, 0x64),
            height_mbs: u32_at(b, 0x68),
            entropy_coding_mode: flag(0x70),
            pic_order_present: flag(0x74),
            num_ref_idx_l0_active_minus1: u32_at(b, 0x78),
            num_ref_idx_l1_active_minus1: u32_at(b, 0x7c),
            deblocking_filter_control_present: flag(0x80),
            redundant_pic_cnt_present: flag(0x84),
            transform_8x8_mode: flag(0x88),
            luma_frame_offset: u32_at(b, 0x9c),
            chroma_frame_offset: u32_at(b, 0xa8),
            mb_adaptive_frame_field: field(0, 1) != 0,
            direct_8x8_inference: field(1, 1) != 0,
            weighted_pred: field(2, 1) != 0,
            constrained_intra_pred: field(3, 1) != 0,
            field_pic: field(5, 1) != 0,
            log2_max_frame_num_minus4: field(8, 4),
            chroma_format_idc: field(12, 2),
            pic_order_cnt_type: field(14, 2),
            pic_init_qp_minus26: signed(16, 6),
            chroma_qp_index_offset: signed(22, 5),
            second_chroma_qp_index_offset: signed(27, 5),
            weighted_bipred_idc: field(32, 2),
            output_surface: field(34, 7),
            frame_num: field(46, 16),
            scaling_4x4,
            scaling_8x8,
            qpprime_y_zero_transform_bypass: u32_at(b, 0x2d0) & 2 != 0,
        }
    }
}

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    bits: u32,
    acc: u8,
}

impl BitWriter {
    fn u(&mut self, value: u32, len: u32) {
        for i in (0..len).rev() {
            self.acc = self.acc << 1 | ((value >> i) & 1) as u8;
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.acc);
                (self.acc, self.bits) = (0, 0);
            }
        }
    }

    fn flag(&mut self, b: bool) {
        self.u(b as u32, 1);
    }

    fn ue(&mut self, v: u32) {
        let len = 32 - (v + 1).leading_zeros();
        self.u(0, len - 1);
        self.u(v + 1, len);
    }

    fn se(&mut self, v: i32) {
        self.ue(if v > 0 { 2 * v as u32 - 1 } else { 2 * v.unsigned_abs() });
    }

    fn nal(mut self, header: u8, out: &mut Vec<u8>) {
        self.u(1, 1);
        if self.bits > 0 {
            self.u(0, 8 - self.bits);
        }
        out.extend_from_slice(&[0, 0, 0, 1, header]);
        let mut zeros = 0;
        for b in self.bytes {
            if zeros >= 2 && b <= 3 {
                out.push(3);
                zeros = 0;
            }
            out.push(b);
            zeros = if b == 0 { zeros + 1 } else { 0 };
        }
    }
}

const ZIGZAG_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const ZIGZAG_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22,
    15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

fn scaling_list(w: &mut BitWriter, list: &[u8], scan: &[usize]) {
    let mut last = 8i32;
    for &i in scan {
        let v = list[i] as i32;
        let delta = (v - last + 128).rem_euclid(256) - 128;
        w.se(delta);
        last = v;
    }
}

pub fn parameter_sets(p: &PictureInfo) -> Vec<u8> {
    let mut out = Vec::new();
    let mut w = BitWriter::default();
    w.u(100, 8);
    w.u(0, 8);
    w.u(51, 8);
    w.ue(0);
    w.ue(p.chroma_format_idc);
    if p.chroma_format_idc == 3 {
        w.flag(false);
    }
    w.ue(0);
    w.ue(0);
    w.flag(p.qpprime_y_zero_transform_bypass);
    w.flag(false);
    w.ue(p.log2_max_frame_num_minus4);
    w.ue(p.pic_order_cnt_type);
    match p.pic_order_cnt_type {
        0 => w.ue(p.log2_max_pic_order_cnt_lsb_minus4),
        1 => {
            w.flag(p.delta_pic_order_always_zero);
            w.se(0);
            w.se(0);
            w.ue(0);
        }
        _ => {}
    }
    w.ue(16);
    w.flag(false);
    w.ue(p.width_mbs.max(1) - 1);
    w.ue((p.height_mbs >> !p.frame_mbs_only as u32).max(1) - 1);
    w.flag(p.frame_mbs_only);
    if !p.frame_mbs_only {
        w.flag(p.mb_adaptive_frame_field);
    }
    w.flag(p.direct_8x8_inference);
    w.flag(false);
    w.flag(false);
    w.nal(0x67, &mut out);

    let mut w = BitWriter::default();
    w.ue(0);
    w.ue(0);
    w.flag(p.entropy_coding_mode);
    w.flag(p.pic_order_present);
    w.ue(0);
    w.ue(p.num_ref_idx_l0_active_minus1);
    w.ue(p.num_ref_idx_l1_active_minus1);
    w.flag(p.weighted_pred);
    w.u(p.weighted_bipred_idc, 2);
    w.se(p.pic_init_qp_minus26);
    w.se(0);
    w.se(p.chroma_qp_index_offset);
    w.flag(p.deblocking_filter_control_present);
    w.flag(p.constrained_intra_pred);
    w.flag(p.redundant_pic_cnt_present);
    w.flag(p.transform_8x8_mode);
    w.flag(true);
    for l in &p.scaling_4x4 {
        w.flag(true);
        scaling_list(&mut w, l, &ZIGZAG_4X4);
    }
    if p.transform_8x8_mode {
        for l in &p.scaling_8x8 {
            w.flag(true);
            scaling_list(&mut w, l, &ZIGZAG_8X8);
        }
    }
    w.se(p.second_chroma_qp_index_offset);
    w.nal(0x68, &mut out);
    out
}

pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub uv: Vec<u8>,
}

#[cfg(not(feature = "h264"))]
pub struct Decoder;

#[cfg(not(feature = "h264"))]
impl Decoder {
    pub fn new() -> Result<Decoder, String> {
        Err("H.264 support was not built in".into())
    }

    pub fn decode(&mut self, _info: &PictureInfo, _slices: &[u8]) -> Result<Option<Frame>, String> {
        Err("H.264 support was not built in".into())
    }
}

#[cfg(feature = "h264")]
/// OpenH264 stops on a NAL type it has no decoder for, while the NVDEC hardware ignores it and carries on
/// with the rest of the picture. The fade pictures of the game we validate against carry two one-byte NAL
/// units of type 11, which made the decoder return a base-level defect (Native:16384) and the game
/// re-submitted the same picture forever. Drop the units the decoder cannot use and keep the rest of the
/// bytes as they are, so the picture that is fed to OpenH264 is exactly what it was before for the units
/// that are kept.
fn supported_units(packet: &[u8]) -> Vec<u8> {
    let supported = |t: u8| (1..=10).contains(&t) || (14..=16).contains(&t);
    let start = |b: &[u8]| b.starts_with(&[0, 0, 1]) || b.starts_with(&[0, 0, 0, 1]);
    let mut out = Vec::new();
    let mut at = 0;
    while at < packet.len() {
        if !start(&packet[at..]) {
            at += 1;
            continue;
        }
        let len = if packet[at..].starts_with(&[0, 0, 0, 1]) { 4 } else { 3 };
        let mut next = packet.len();
        for j in at + len..packet.len() {
            if start(&packet[j..]) {
                next = j;
                break;
            }
        }
        let t = packet[at + len] & 0x1f;
        if supported(t) {
            out.extend_from_slice(&packet[at..next]);
        }
        at = next;
    }
    out
}

#[cfg(feature = "h264")]
pub struct Decoder {
    inner: OpenH264,
    headers: Vec<u8>,
}

#[cfg(feature = "h264")]
impl Decoder {
    pub fn new() -> Result<Decoder, String> {
        // OpenH264 keeps one decoded picture in its output buffer, so a decode returns the frame of
        // the picture before the one just submitted. Flushing after every decode gives back the
        // current picture, and that is what the game's boot movie needs, but flushing also drops the
        // reference pictures the decoder was holding. The next P slice then finds a null reference
        // list, OpenH264 reports a base-level defect (Native:16384), and every later picture on the
        // channel fails with Native:16, so the game re-submits the same picture forever. Drive the
        // decoder with no flush: the whole stream then decodes, and nvdec keeps each frame with the
        // surface of the picture that produced it.
        let config = DecoderConfig::new().flush_after_decode(Flush::NoFlush);
        let inner = OpenH264::with_api_config(OpenH264API::from_source(), config).map_err(|e| format!("OpenH264: {e}"))?;
        Ok(Decoder { inner, headers: Vec::new() })
    }

    pub fn decode(&mut self, info: &PictureInfo, slices: &[u8]) -> Result<Option<Frame>, String> {
        let headers = parameter_sets(info);
        let mut packet = Vec::with_capacity(headers.len() + slices.len());
        if headers != self.headers {
            packet.extend_from_slice(&headers);
            self.headers = headers;
        }
        packet.extend_from_slice(slices);
        let packet = supported_units(&packet);
        let options = DecodeOptions::new().flush_after_decode(Flush::NoFlush);
        let yuv = match self.inner.decode_with_options(&packet, options) {
            Ok(Some(yuv)) => yuv,
            Ok(None) => return Ok(None),
            Err(e) => return Err(format!("H.264 picture not decoded: {e}")),
        };
        Ok(Some(frame_of(&yuv)))
    }

    /// Frames the decoder is still holding, in the order the pictures were submitted.
    pub fn held_frames(&mut self) -> Result<Vec<Frame>, String> {
        Ok(self.inner.flush_remaining().map_err(|e| format!("OpenH264: {e}"))?.iter().map(frame_of).collect())
    }
}

#[cfg(feature = "h264")]
fn frame_of(yuv: &openh264::decoder::DecodedYUV<'_>) -> Frame {
    let (width, height) = yuv.dimensions();
    let (sy, su, sv) = yuv.strides();
    let mut y = Vec::with_capacity(width * height);
    for row in yuv.y().chunks(sy).take(height) {
        y.extend_from_slice(&row[..width]);
    }
    let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
    let mut uv = vec![0u8; width.div_ceil(2) * 2 * ch];
    for r in 0..ch {
        let (u, v) = (&yuv.u()[r * su..r * su + cw], &yuv.v()[r * sv..r * sv + cw]);
        for (i, d) in uv[r * cw * 2..(r + 1) * cw * 2].as_chunks_mut::<2>().0.iter_mut().enumerate() {
            d[0] = u[i];
            d[1] = v[i];
        }
    }
    Frame { width, height, y, uv }
}

#[cfg(all(test, feature = "h264"))]
mod tests {
    use super::*;

    #[test]
    fn exp_golomb() {
        let mut w = BitWriter::default();
        w.ue(0);
        w.ue(3);
        w.se(-2);
        w.se(1);
        let mut out = Vec::new();
        w.nal(0x67, &mut out);
        assert_eq!(out, [0, 0, 0, 1, 0x67, 0b1001_0000, 0b1010_1010]);
    }

    #[test]
    fn emulation_prevention() {
        let mut w = BitWriter::default();
        w.u(0, 24);
        w.u(1, 8);
        let mut out = Vec::new();
        w.nal(0x68, &mut out);
        assert_eq!(out, [0, 0, 0, 1, 0x68, 0, 0, 3, 0, 1, 0x80]);
    }

    #[test]
    fn flat_scaling_list() {
        let mut w = BitWriter::default();
        scaling_list(&mut w, &[16; 16], &ZIGZAG_4X4);
        let mut out = Vec::new();
        w.nal(0x68, &mut out);
        assert_eq!(&out[5..], [0b0000_1000, 0b0111_1111, 0xff, 0x80]);
    }

    #[cfg(feature = "h264")]
    #[test]
    fn unsupported_nal_units_are_dropped() {
        // SPS, PPS, a reserved unit of type 11, then a slice. The reserved unit is what the fade pictures
        // carry, and OpenH264 stops the whole picture on it.
        let packet = [0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 4, 0, 0, 1, 0x0b, 0, 0, 1, 0x01, 5, 6];
        assert_eq!(supported_units(&packet), [0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 4, 0, 0, 1, 0x01, 5, 6]);
    }

    struct Bits<'a>(&'a [u8], usize);

    impl Bits<'_> {
        fn u(&mut self, n: usize) -> u32 {
            (0..n).fold(0, |v, _| {
                let b = (self.0[self.1 / 8] >> (7 - self.1 % 8)) & 1;
                self.1 += 1;
                v << 1 | b as u32
            })
        }
        fn ue(&mut self) -> u32 {
            let mut zeros = 0;
            while self.u(1) == 0 {
                zeros += 1;
            }
            (1 << zeros) - 1 + self.u(zeros)
        }
        fn se(&mut self) -> i32 {
            let v = self.ue() as i32;
            if v & 1 == 1 { (v + 1) / 2 } else { -v / 2 }
        }
    }

    fn rbsp(nal: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for &b in nal {
            if b == 3 && out.ends_with(&[0, 0]) {
                continue;
            }
            out.push(b);
        }
        out
    }

    fn setup_from(sps: &[u8], pps: &[u8]) -> PictureInfo {
        let mut p = PictureInfo::parse(&[0; PICTURE_INFO_SIZE]);
        let sps = rbsp(sps);
        let mut r = Bits(&sps, 0);
        assert_eq!(r.u(8), 66, "Baseline profile expected");
        r.u(16);
        assert_eq!(r.ue(), 0);
        p.chroma_format_idc = 1;
        p.log2_max_frame_num_minus4 = r.ue();
        p.pic_order_cnt_type = r.ue();
        match p.pic_order_cnt_type {
            0 => p.log2_max_pic_order_cnt_lsb_minus4 = r.ue(),
            1 => panic!("POC type 1"),
            _ => {}
        }
        r.ue();
        r.u(1);
        p.width_mbs = r.ue() + 1;
        p.height_mbs = r.ue() + 1;
        p.frame_mbs_only = r.u(1) == 1;
        assert!(p.frame_mbs_only);
        p.direct_8x8_inference = r.u(1) == 1;
        let pps = rbsp(pps);
        let mut r = Bits(&pps, 0);
        assert_eq!((r.ue(), r.ue()), (0, 0));
        p.entropy_coding_mode = r.u(1) == 1;
        p.pic_order_present = r.u(1) == 1;
        assert_eq!(r.ue(), 0);
        p.num_ref_idx_l0_active_minus1 = r.ue();
        p.num_ref_idx_l1_active_minus1 = r.ue();
        p.weighted_pred = r.u(1) == 1;
        p.weighted_bipred_idc = r.u(2);
        p.pic_init_qp_minus26 = r.se();
        r.se();
        p.chroma_qp_index_offset = r.se();
        p.second_chroma_qp_index_offset = p.chroma_qp_index_offset;
        p.deblocking_filter_control_present = r.u(1) == 1;
        p.constrained_intra_pred = r.u(1) == 1;
        p.redundant_pic_cnt_present = r.u(1) == 1;
        p.scaling_4x4 = [[16; 16]; 6];
        p.scaling_8x8 = [[16; 64]; 2];
        p
    }

    #[test]
    fn rebuilt_parameter_sets_decode_like_the_originals() {
        use openh264::encoder::Encoder;
        use openh264::formats::{RgbSliceU8, YUVBuffer};
        let (w, h) = (96usize, 64usize);
        let mut encoder = Encoder::new().unwrap();
        let frames: Vec<Vec<u8>> = (0..4)
            .map(|t| {
                let rgb: Vec<u8> = (0..w * h).flat_map(|i| [(i % w * 2 + t * 9) as u8, (i / w * 3) as u8, (i * 7 % 251) as u8]).collect();
                encoder.encode(&YUVBuffer::from_rgb8_source(RgbSliceU8::new(&rgb, (w, h)))).unwrap().to_vec()
            })
            .collect();
        let nal_type = |n: &[u8]| n[n.iter().position(|&b| b == 1).unwrap() + 1] & 0x1f;
        let body = |n: &[u8]| n[n.iter().position(|&b| b == 1).unwrap() + 2..].to_vec();
        let first: Vec<&[u8]> = openh264::nal_units(&frames[0]).collect();
        let sps = body(first.iter().find(|n| nal_type(n) == 7).unwrap());
        let pps = body(first.iter().find(|n| nal_type(n) == 8).unwrap());
        let setup = setup_from(&sps, &pps);
        // The reference decoder is driven the same way: no flush, so it keeps its reference
        // pictures and reports one frame per submitted picture.
        let reference_config = DecoderConfig::new().flush_after_decode(Flush::NoFlush);
        let mut reference = OpenH264::with_api_config(OpenH264API::from_source(), reference_config).unwrap();
        let mut ours = Decoder::new().unwrap();
        let mut want: Vec<(Vec<u8>, usize)> = Vec::new();
        let mut got: Vec<Frame> = Vec::new();
        for frame in &frames {
            let slices: Vec<u8> = openh264::nal_units(frame).filter(|n| matches!(nal_type(n), 1 | 5)).flatten().copied().collect();
            let picture = reference.decode_with_options(frame, DecodeOptions::new().flush_after_decode(Flush::NoFlush)).unwrap().expect("reference picture");
            want.push((picture.y()[..picture.strides().0 * picture.dimensions().1].to_vec(), picture.strides().0));
            // The decoder holds one picture, so a submit can report no frame; the frame that
            // belongs to it comes out on the next submit, and the last one on the final flush.
            if let Some(g) = ours.decode(&setup, &slices).unwrap() {
                got.push(g);
            }
        }
        for picture in reference.flush_remaining().unwrap() {
            want.push((picture.y()[..picture.strides().0 * picture.dimensions().1].to_vec(), picture.strides().0));
        }
        got.extend(ours.held_frames().unwrap());
        assert_eq!(got.len(), frames.len(), "one frame per submitted picture");
        for (g, (y_want, stride)) in got.iter().zip(want) {
            assert_eq!((g.width, g.height), (w, h));
            for y in 0..h {
                assert_eq!(&g.y[y * w..(y + 1) * w], &y_want[y * stride..y * stride + w], "row {y}");
            }
        }
    }

    const ZIGZAG_8X8: [usize; 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22,
        15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];

    /// Recover the picture setup the NVDEC path drives the decoder from, for the High-profile
    /// parameter sets the boot movie carries. The baseline-only parser above cannot read them: it
    /// asserts profile 66 and skips the High-profile fields that decide the picture size.
    fn setup_for_high_profile(sps: &[u8], pps: &[u8]) -> PictureInfo {
        let mut p = PictureInfo::parse(&[0; PICTURE_INFO_SIZE]);
        let sps = rbsp(&sps[1..]);
        let mut r = Bits(&sps, 0);
        let profile = r.u(8);
        assert_eq!(profile, 100, "profile {profile}");
        r.u(8);
        r.u(8);
        assert_eq!(r.ue(), 0, "seq_parameter_set_id");
        assert_eq!(r.ue(), 1, "chroma_format_idc");
        p.chroma_format_idc = 1;
        assert_eq!(r.ue(), 0, "bit_depth_luma_minus8");
        assert_eq!(r.ue(), 0, "bit_depth_chroma_minus8");
        p.qpprime_y_zero_transform_bypass = r.u(1) == 1;
        assert_eq!(r.u(1), 0, "sps extension flag");
        p.log2_max_frame_num_minus4 = r.ue();
        p.pic_order_cnt_type = r.ue();
        match p.pic_order_cnt_type {
            0 => p.log2_max_pic_order_cnt_lsb_minus4 = r.ue(),
            1 => panic!("POC type 1"),
            _ => {}
        }
        r.ue();
        assert_eq!(r.u(1), 0, "flags_in_frame_0");
        p.width_mbs = r.ue() + 1;
        p.height_mbs = r.ue() + 1;
        p.frame_mbs_only = r.u(1) == 1;
        if !p.frame_mbs_only {
            p.mb_adaptive_frame_field = r.u(1) == 1;
        }
        p.direct_8x8_inference = r.u(1) == 1;
        assert_eq!(r.u(1), 0, "frame_cropping_flag");
        assert_eq!(r.u(1), 0, "vui_parameters_present_flag");

        let pps = rbsp(&pps[1..]);
        let mut r = Bits(&pps, 0);
        assert_eq!((r.ue(), r.ue()), (0, 0), "pps ids");
        p.entropy_coding_mode = r.u(1) == 1;
        p.pic_order_present = r.u(1) == 1;
        assert_eq!(r.ue(), 0, "slice groups");
        p.num_ref_idx_l0_active_minus1 = r.ue();
        p.num_ref_idx_l1_active_minus1 = r.ue();
        p.weighted_pred = r.u(1) == 1;
        p.weighted_bipred_idc = r.u(2);
        p.pic_init_qp_minus26 = r.se();
        r.se();
        p.chroma_qp_index_offset = r.se();
        p.deblocking_filter_control_present = r.u(1) == 1;
        p.constrained_intra_pred = r.u(1) == 1;
        p.redundant_pic_cnt_present = r.u(1) == 1;
        p.transform_8x8_mode = r.u(1) == 1;
        p.scaling_4x4 = [[8; 16]; 6];
        p.scaling_8x8 = [[8; 64]; 2];
        if r.u(1) == 1 {
            for l in 0..6 {
                if r.u(1) == 1 {
                    let mut last = 8i32;
                    for i in 0..16 {
                        last = (last + r.se()).rem_euclid(256);
                        p.scaling_4x4[l][ZIGZAG_4X4[i]] = last as u8;
                    }
                }
            }
            if p.transform_8x8_mode {
                for l in 0..2 {
                    if r.u(1) == 1 {
                        let mut last = 8i32;
                        for i in 0..64 {
                            last = (last + r.se()).rem_euclid(256);
                            p.scaling_8x8[l][ZIGZAG_8X8[i]] = last as u8;
                        }
                    }
                }
            }
        }
        p.second_chroma_qp_index_offset = r.se();
        p
    }

    /// Drive a decoder over the game's movie pictures exactly the way nvdec drives it: the
    /// parameter sets are sent once, the reserved NAL units are dropped, and every submit uses
    /// `flush`. Returns the frames reported, and the native code of the first failing submit.
    fn drive_movie(flush: Flush) -> (usize, Option<i64>) {
        let config = DecoderConfig::new().flush_after_decode(flush);
        let mut decoder = OpenH264::with_api_config(OpenH264API::from_source(), config).unwrap();
        let mut frames = 0;
        let mut sent_headers = false;
        for slices in GAME_SLICES {
            let mut packet = Vec::new();
            if !sent_headers {
                packet.extend_from_slice(&GAME_HEADERS);
                sent_headers = true;
            }
            packet.extend_from_slice(slices);
            match decoder.decode_with_options(&supported_units(&packet), DecodeOptions::new().flush_after_decode(flush)) {
                Ok(Some(_)) => frames += 1,
                Ok(None) => {}
                Err(e) => return (frames, Some(e.native_code())),
            }
        }
        (frames, None)
    }

    #[test]
    fn the_movie_picture_that_used_to_fail_now_decodes() {
        let setup = setup_for_high_profile(&GAME_HEADERS[4..16], &GAME_HEADERS[20..]);
        assert_eq!((setup.width_mbs, setup.height_mbs), (100, 57), "1600x912 picture");
        let mut decoder = Decoder::new().unwrap();
        let mut frames = 0;
        let mut last = None;
        for slices in GAME_SLICES {
            if let Some(f) = decoder.decode(&setup, slices).unwrap() {
                last = Some(f);
                frames += 1;
            }
        }
        frames += decoder.held_frames().unwrap().len();
        assert_eq!(frames, GAME_SLICES.len(), "one frame per submitted picture, no failures");
        let f = last.expect("the last picture produced a frame");
        assert_eq!((f.width, f.height), (1600, 912), "movie frame size");
    }

    #[test]
    fn flushing_after_every_decode_breaks_the_reference_list() {
        // The same bytes with the flush the decoder used to ask for. The first 62 pictures decode,
        // the 63rd finds no reference pictures, and OpenH264 reports the base-level defect the game
        // logged as Native:16384. Every later picture on the channel then fails.
        let (frames, native) = drive_movie(Flush::Flush);
        assert_eq!(frames, 62, "the stream stops at the picture after the flushed run");
        assert_eq!(native, Some(16384i64), "flushing drops the reference pictures");
    }

    #[test]
    fn parameter_sets_of_the_movie_round_trip() {
        let setup = setup_for_high_profile(&GAME_HEADERS[4..16], &GAME_HEADERS[20..]);
        assert_eq!(parameter_sets(&setup), GAME_HEADERS.to_vec(), "rebuilt parameter sets match the movie's");
    }
    const GAME_HEADERS: [u8; 44] = [0, 0, 0, 1, 103, 100, 0, 51, 172, 44, 161, 16, 25, 1, 206, 64, 0, 0, 0, 1, 104, 233, 9, 53, 24, 67, 255, 252, 33, 255, 254, 16, 255, 255, 8, 127, 255, 132, 63, 255, 194, 31, 255, 212];
    const GAME_SLICES: [&[u8]; 63] = [
        &[0, 0, 1, 101, 136, 128, 64, 0, 107, 111, 254, 247, 212, 183, 204, 178, 238, 7, 34, 182, 11, 168, 247, 162, 158, 38, 95, 67, 117, 37, 1, 155, 150, 196, 237, 58, 128, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 9, 154, 178, 82, 228, 100, 40, 0, 0, 3, 0, 11, 96, 0, 0, 51, 0, 0, 3, 2, 46, 0, 0, 33, 128, 0, 2, 194, 0, 0, 71, 192, 0, 8, 168, 0, 1, 58, 0, 0, 44, 128, 0, 8, 224, 0, 1, 124, 0, 0, 94, 0, 0, 17, 0, 0, 4, 64, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 91, 192, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 2, 17, 177, 6, 54, 255, 254, 214, 165, 80, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 4, 5, 209, 5, 182, 255, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 4, 204, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 4, 9, 209, 5, 182, 255, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 4, 204, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 4, 13, 209, 5, 182, 255, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 4, 204, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 4, 33, 76, 16, 107, 111, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 6, 21, 166, 65, 141, 191, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 6, 25, 166, 65, 141, 191, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 6, 29, 166, 65, 141, 191, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 6, 49, 108, 4, 26, 219, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 8, 37, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 8, 41, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 8, 45, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 8, 64, 96, 8, 53, 183, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 10, 53, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 10, 57, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 10, 61, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 10, 80, 96, 8, 53, 183, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 12, 69, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 12, 73, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 12, 77, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 12, 96, 96, 8, 53, 183, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 14, 85, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 14, 89, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 14, 93, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 14, 112, 96, 8, 53, 183, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 16, 101, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 16, 105, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 16, 109, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 16, 128, 96, 8, 53, 183, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 18, 117, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 18, 121, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 18, 125, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 18, 144, 96, 8, 53, 183, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 20, 133, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 20, 137, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 20, 141, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 20, 160, 96, 8, 53, 183, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 22, 149, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 22, 153, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 22, 157, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 22, 176, 96, 8, 53, 183, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 24, 165, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 24, 169, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 24, 173, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 24, 192, 96, 8, 53, 183, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 26, 181, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 26, 185, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 26, 189, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 26, 208, 96, 8, 53, 183, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 28, 197, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 28, 201, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 28, 205, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 28, 224, 96, 8, 53, 183, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 30, 213, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 30, 217, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 30, 221, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 30, 236, 96, 8, 53, 183, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 32, 229, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 32, 233, 178, 16, 99, 111, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 101, 136, 128, 32, 0, 26, 219, 254, 247, 212, 183, 204, 178, 238, 7, 34, 182, 11, 168, 247, 162, 158, 38, 95, 67, 117, 37, 1, 155, 150, 196, 237, 58, 128, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 9, 154, 178, 82, 228, 100, 40, 0, 0, 3, 0, 11, 96, 0, 0, 51, 0, 0, 3, 2, 46, 0, 0, 33, 128, 0, 2, 194, 0, 0, 71, 192, 0, 8, 168, 0, 1, 58, 0, 0, 44, 128, 0, 8, 224, 0, 1, 124, 0, 0, 94, 0, 0, 17, 0, 0, 4, 64, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 91, 192, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 65, 154, 2, 17, 177, 6, 182, 255, 254, 218, 166, 88, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 213, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
        &[0, 0, 1, 1, 158, 4, 5, 209, 6, 54, 255, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 1, 65, 0, 0, 1, 11, 0, 0, 0, 0, 0, 0, 1, 11, 0, 0, 0, 0],
    ];
}



