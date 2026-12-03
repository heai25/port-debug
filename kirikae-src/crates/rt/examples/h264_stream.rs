//! Feeds each dumped NVDEC picture to OpenH264 one at a time, in file order, once per
//! decoder-driving variant, and prints the picture index with the outcome.
//!
//! The dump at `R:\mpr-run\debug7\video\nvdec-7.annexb.h264` was written by the NVDEC path:
//! every picture is the synthesized SPS/PPS followed by the bitstream buffer the game
//! submitted, so a picture starts at each `00 00 00 01 67` start code.

use kirikae_rt::host1x::h264::{parameter_sets, PictureInfo, PICTURE_INFO_SIZE};
use openh264::decoder::{DecodeOptions, Decoder as OpenDecoder, DecoderConfig, Flush};
use openh264::formats::YUVSource;
use openh264::OpenH264API;

const STREAM: &str = r"R:\mpr-run\debug7\video\nvdec-7.annexb.h264";

#[derive(Clone)]
struct Picture {
    headers: Vec<u8>,
    slices: Vec<u8>,
    info: PictureInfo,
}

struct Variant {
    name: &'static str,
    config: DecoderConfig,
    options: DecodeOptions,
    headers_every_picture: bool,
    drop_reserved: bool,
    /// Use `Flush::Flush` for the first picture and `Flush::NoFlush` afterwards.
    flush_first: bool,
    /// When a decode yields no frame, ask the decoder to flush one.
    flush_when_empty: bool,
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
        if v & 1 == 1 {
            (v + 1) / 2
        } else {
            -v / 2
        }
    }
}

const Z4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const Z8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22,
    15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Recover the picture setup the NVDEC path drives the decoder from, from the SPS and PPS
/// payloads (each starting with its NAL header byte).
fn parse_setup(sps: &[u8], pps: &[u8]) -> PictureInfo {
    let mut p = PictureInfo::parse(&[0; PICTURE_INFO_SIZE]);
    let sps = rbsp(&sps[1..]);
    let mut r = Bits(&sps, 0);
    let profile = r.u(8);
    assert!(profile == 66 || profile == 100, "profile {profile}");
    r.u(8);
    r.u(8);
    assert_eq!(r.ue(), 0, "seq_parameter_set_id");
    p.chroma_format_idc = 1;
    if profile == 100 {
        assert_eq!(r.ue(), 1, "chroma_format_idc");
        assert_eq!(r.ue(), 0, "bit_depth_luma_minus8");
        assert_eq!(r.ue(), 0, "bit_depth_chroma_minus8");
    }
    p.qpprime_y_zero_transform_bypass = r.u(1) == 1;
    assert_eq!(r.u(1), 0, "sps extension flag");
    p.log2_max_frame_num_minus4 = r.ue();
    p.pic_order_cnt_type = r.ue();
    match p.pic_order_cnt_type {
        0 => p.log2_max_pic_order_cnt_lsb_minus4 = r.ue(),
        1 => {
            p.delta_pic_order_always_zero = r.u(1) == 1;
            assert_eq!(r.se(), 0);
            assert_eq!(r.se(), 0);
            assert_eq!(r.ue(), 0);
        }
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
                    p.scaling_4x4[l][Z4[i]] = last as u8;
                }
            }
        }
        if p.transform_8x8_mode {
            for l in 0..2 {
                if r.u(1) == 1 {
                    let mut last = 8i32;
                    for i in 0..64 {
                        last = (last + r.se()).rem_euclid(256);
                        p.scaling_8x8[l][Z8[i]] = last as u8;
                    }
                }
            }
        }
    }
    p.second_chroma_qp_index_offset = r.se();
    p
}

/// Index of the NAL header byte for every start code (`00 00 01` and `00 00 00 01`).
fn nal_headers(p: &[u8]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut j = 0;
    while j + 3 < p.len() {
        if p[j] == 0 && p[j + 1] == 0 && p[j + 2] == 1 {
            out.push(j + 3);
            j += 3;
        } else {
            j += 1;
        }
    }
    out
}

/// Start code position of the NAL whose header byte sits at `header`.
fn start_code(p: &[u8], header: usize) -> usize {
    if p[header - 3..header] == [0, 0, 1] {
        header - 3
    } else {
        header - 4
    }
}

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

fn split_pictures(stream: &[u8]) -> Vec<Picture> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 5 <= stream.len() {
        if stream[i] == 0 && stream[i + 1] == 0 && stream[i + 2] == 0 && stream[i + 3] == 1 && stream[i + 4] == 0x67 {
            starts.push(i);
        }
        i += 1;
    }
    let mut out = Vec::new();
    for (k, &s) in starts.iter().enumerate() {
        let end = starts.get(k + 1).copied().unwrap_or(stream.len());
        let picture = &stream[s..end];
        let heads = nal_headers(picture);
        if heads.len() < 2 {
            continue;
        }
        let sps = &picture[heads[0]..heads[1]];
        let pps = &picture[heads[1]..heads[2]];
        // The bitstream buffer the game submits starts at the slice start code, so the headers
        // end there, not at the slice NAL header byte.
        let end = start_code(picture, heads[2]);
        let headers = picture[..end].to_vec();
        let slices = picture[end..].to_vec();
        let info = parse_setup(sps, pps);
        out.push(Picture { headers, slices, info });
    }
    out
}

fn digest(yuv: &openh264::decoder::DecodedYUV<'_>) -> u64 {
    let mut h: u64 = 0x0100_0000_0000_01b3;
    for plane in [yuv.y(), yuv.u(), yuv.v()] {
        for &b in plane {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

fn frame_digest(f: &kirikae_rt::host1x::h264::Frame) -> u64 {
    let mut h: u64 = 0x0100_0000_0000_01b3;
    for plane in [&f.y, &f.uv] {
        for &b in plane {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0x0100_0000_0000_01b3;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn drive(variant: &Variant, pictures: &[Picture]) -> (Vec<String>, String, Vec<(usize, u64)>) {
    let mut decoder = OpenDecoder::with_api_config(OpenH264API::from_source(), variant.config).expect("decoder");
    let mut last_headers: Vec<u8> = Vec::new();
    let mut lines = Vec::new();
    let mut frames = 0;
    let mut none = 0;
    let mut errors = 0;
    let mut first_failure = String::new();
    let mut digests: Vec<(usize, u64)> = Vec::new();
    for (i, picture) in pictures.iter().enumerate() {
        let mut packet = Vec::new();
        if variant.headers_every_picture {
            packet.extend_from_slice(&picture.headers);
        } else if picture.headers != last_headers {
            packet.extend_from_slice(&picture.headers);
            last_headers.clone_from(&picture.headers);
        }
        packet.extend_from_slice(&picture.slices);
        if variant.drop_reserved {
            packet = supported_units(&packet);
        }
        let options = if variant.flush_first && i > 0 {
            DecodeOptions::new().flush_after_decode(Flush::NoFlush)
        } else {
            variant.options.clone()
        };
        let outcome = decoder.decode_with_options(&packet, options);
        let outcome = match outcome {
            Ok(None) if variant.flush_when_empty => match decoder.flush_remaining() {
                Ok(v) if !v.is_empty() => Ok(v.into_iter().next()),
                Ok(_) => Ok(None),
                Err(e) => Err(e),
            },
            other => other,
        };
        let line = match outcome {
            Ok(Some(yuv)) => {
                frames += 1;
                let (w, h) = yuv.dimensions();
                digests.push((i + 1, digest(&yuv)));
                format!("picture {} bytes {} -> frame {w}x{h}", i + 1, picture.slices.len())
            }
            Ok(None) => {
                none += 1;
                format!("picture {} bytes {} -> no output", i + 1, picture.slices.len())
            }
            Err(e) => {
                errors += 1;
                if first_failure.is_empty() {
                    first_failure = format!("picture {}", i + 1);
                }
                format!("picture {} bytes {} -> {} native {}", i + 1, picture.slices.len(), e, e.native_code())
            }
        };
        lines.push(line);
    }
    let flushed = decoder.flush_remaining().unwrap_or_default();
    for yuv in &flushed {
        digests.push((0, digest(yuv)));
    }
    let summary = format!(
        "summary {}: frames {frames}, no output {none}, errors {errors}, first failure {}, leftover flushed {}",
        variant.name,
        first_failure,
        flushed.len()
    );
    (lines, summary, digests)
}

fn main() {
    let stream = std::fs::read(STREAM).expect("read dump");
    let pictures = split_pictures(&stream);
    let mut report = Vec::new();
    report.push(format!("dump {} bytes, {} pictures", stream.len(), pictures.len()));
    for (i, picture) in pictures.iter().enumerate() {
        if parameter_sets(&picture.info) != picture.headers {
            report.push(format!("picture {} header round-trip MISMATCH", i + 1));
        }
    }
    let first = &pictures[0];
    report.push(format!(
        "picture 1 setup: {}x{} MBs, log2_max_frame_num_minus4 {}, pic_order_cnt_type {}, entropy {}, weighted_pred {}, qp {}",
        first.info.width_mbs,
        first.info.height_mbs,
        first.info.log2_max_frame_num_minus4,
        first.info.pic_order_cnt_type,
        first.info.entropy_coding_mode,
        first.info.weighted_pred,
        first.info.pic_init_qp_minus26
    ));

    let variants = [
        Variant {
            name: "a-current (config Flush + options Flush, headers on change, reserved dropped)",
            config: DecoderConfig::new().flush_after_decode(Flush::Flush),
            options: DecodeOptions::new().flush_after_decode(Flush::Flush),
            headers_every_picture: false,
            drop_reserved: true,
            flush_first: false,
            flush_when_empty: false,
        },
        Variant {
            name: "b-options default Auto, config Flush, headers on change, reserved dropped",
            config: DecoderConfig::new().flush_after_decode(Flush::Flush),
            options: DecodeOptions::new(),
            headers_every_picture: false,
            drop_reserved: true,
            flush_first: false,
            flush_when_empty: false,
        },
        Variant {
            name: "c-config default Auto, options Auto, headers on change, reserved dropped",
            config: DecoderConfig::default(),
            options: DecodeOptions::new(),
            headers_every_picture: false,
            drop_reserved: true,
            flush_first: false,
            flush_when_empty: false,
        },
        Variant {
            name: "d-config NoFlush + threads 0, options Auto, headers on change, reserved dropped",
            config: unsafe { DecoderConfig::new().num_threads(0) }.flush_after_decode(Flush::NoFlush),
            options: DecodeOptions::new(),
            headers_every_picture: false,
            drop_reserved: true,
            flush_first: false,
            flush_when_empty: false,
        },
        Variant {
            name: "e-config NoFlush, options Auto, headers with every picture, reserved dropped",
            config: unsafe { DecoderConfig::new().num_threads(0) }.flush_after_decode(Flush::NoFlush),
            options: DecodeOptions::new(),
            headers_every_picture: true,
            drop_reserved: true,
            flush_first: false,
            flush_when_empty: false,
        },
        Variant {
            name: "f-current flush, headers with every picture, reserved dropped",
            config: DecoderConfig::new().flush_after_decode(Flush::Flush),
            options: DecodeOptions::new().flush_after_decode(Flush::Flush),
            headers_every_picture: true,
            drop_reserved: true,
            flush_first: false,
            flush_when_empty: false,
        },
        Variant {
            name: "g-config NoFlush, options Auto, headers on change, reserved kept",
            config: unsafe { DecoderConfig::new().num_threads(0) }.flush_after_decode(Flush::NoFlush),
            options: DecodeOptions::new(),
            headers_every_picture: false,
            drop_reserved: false,
            flush_first: false,
            flush_when_empty: false,
        },
        Variant {
            name: "h-current flush, options Auto, headers on change, reserved kept",
            config: DecoderConfig::new().flush_after_decode(Flush::Flush),
            options: DecodeOptions::new(),
            headers_every_picture: false,
            drop_reserved: false,
            flush_first: false,
            flush_when_empty: false,
        },
        Variant {
            name: "i-options NoFlush, config default Auto, headers on change, reserved dropped",
            config: DecoderConfig::default(),
            options: DecodeOptions::new().flush_after_decode(Flush::NoFlush),
            headers_every_picture: false,
            drop_reserved: true,
            flush_first: false,
            flush_when_empty: false,
        },
        Variant {
            name: "j-config NoFlush, options Flush on first picture only, headers on change, reserved dropped",
            config: unsafe { DecoderConfig::new().num_threads(0) }.flush_after_decode(Flush::NoFlush),
            options: DecodeOptions::new().flush_after_decode(Flush::Flush),
            headers_every_picture: false,
            drop_reserved: true,
            flush_first: true,
            flush_when_empty: false,
        },
        Variant {
            name: "k-config NoFlush, options NoFlush, flush a frame when a decode is empty, headers on change, reserved dropped",
            config: unsafe { DecoderConfig::new().num_threads(0) }.flush_after_decode(Flush::NoFlush),
            options: DecodeOptions::new().flush_after_decode(Flush::NoFlush),
            headers_every_picture: false,
            drop_reserved: true,
            flush_first: false,
            flush_when_empty: true,
        },
        Variant {
            name: "l-config NoFlush, options NoFlush, headers on change, reserved dropped",
            config: unsafe { DecoderConfig::new().num_threads(0) }.flush_after_decode(Flush::NoFlush),
            options: DecodeOptions::new().flush_after_decode(Flush::NoFlush),
            headers_every_picture: false,
            drop_reserved: true,
            flush_first: false,
            flush_when_empty: false,
        },
    ];

    let mut runs = Vec::new();
    for variant in variants.iter() {
        let (lines, summary, digests) = drive(&variant, &pictures);
        report.extend(lines);
        report.push(summary.clone());
        println!("{summary}");
        runs.push((variant.name, summary, digests));
    }

    // The ground-truth picture order: no flush, headers with every picture, then drain the
    // decoder at the end. This is the sequence ffmpeg decodes to.
    let reference = runs
        .iter()
        .find(|(name, _, _)| name.starts_with("e-"))
        .expect("reference variant")
        .2
        .clone();
    // Drive the production decoder over the whole stream, the way nvdec drives it, and check its
    // frame order against the ground-truth sequence ffmpeg decodes to.
    {
        let mut decoder = kirikae_rt::host1x::h264::Decoder::new().expect("production decoder");
        let mut frames = 0;
        let mut empty = 0;
        let mut first_failure = String::new();
        let mut seq: Vec<(usize, u64)> = Vec::new();
        let mut seq_mean: Vec<u32> = Vec::new();
        let mut seq_y: Vec<(usize, u64)> = Vec::new();
        let mut pending_picture = 0usize;
        let mut black = 0;
        for (i, p) in pictures.iter().enumerate() {
            let info = parse_setup(&p.headers[4..16], &p.headers[20..]);
            // The frame OpenH264 reports at submit N is the frame of picture N-1.
            let submit = i + 1;
            match decoder.decode(&info, &p.slices) {
                Ok(Some(f)) => {
                    frames += 1;
                    seq_mean.push(f.y.iter().map(|&b| b as u32).sum::<u32>() / f.y.len() as u32);
                    seq_y.push((submit - 1, fnv(&f.y)));
                    seq.push((submit, frame_digest(&f)));
                    if f.y.iter().all(|&b| b == 0) { black += 1; }
                }
                Ok(None) => empty += 1,
                Err(e) => { if first_failure.is_empty() { first_failure = format!("picture {} -> {e}", submit); } }
            }
        }
        let held = decoder.held_frames().expect("held frames");
        for (k, f) in held.iter().enumerate() {
            frames += 1;
            seq_mean.push(f.y.iter().map(|&b| b as u32).sum::<u32>() / f.y.len() as u32);
            seq_y.push((pictures.len() - held.len() + 1 + k, fnv(&f.y)));
            seq.push((0, frame_digest(f)));
            if f.y.iter().all(|&b| b == 0) { black += 1; }
        }
        seq_y.sort_by_key(|(picture, _)| *picture);
        let line = format!(
            "production decoder: frames {frames}, no output {empty}, first failure {first_failure}, flushed leftover {}, all-black frames {black}, luma mean min {} max {} over {} frames",
            held.len(),
            seq_mean.iter().min().unwrap(),
            seq_mean.iter().max().unwrap(),
            seq_mean.len(),
        );
        if let Ok(path) = std::env::var("H264_FFMPEG_Y").map(std::path::PathBuf::from) {
            let mut file = std::fs::File::open(&path).expect("open ffmpeg dump");
            let size = 1600 * 912;
            let mut buf = vec![0u8; size];
            let mut ffmpeg: Vec<u64> = Vec::new();
            loop {
                match std::io::Read::read_exact(&mut file, &mut buf) {
                    Ok(()) => ffmpeg.push(fnv(&buf)),
                    Err(_) => break,
                }
            }
            let diffs: Vec<usize> = ffmpeg
                .iter()
                .enumerate()
                .filter(|(i, digest)| seq_y.get(*i).map_or(true, |(_, ours)| ours != *digest))
                .map(|(i, _)| i + 1)
                .collect();
            let ours_matched = ffmpeg.iter().enumerate().filter(|(i, digest)| seq_y.get(*i).map(|(_, ours)| ours == *digest).unwrap_or(false)).count();
            let line2 = format!(
                "ffmpeg pixel check: ffmpeg frames {}, our frames {}, frames matching ffmpeg byte for byte {}, first 5 differing ffmpeg frames {}",
                ffmpeg.len(),
                seq_y.len(),
                ours_matched,
                diffs.iter().take(5).map(|p| p.to_string()).collect::<Vec<_>>().join(" ")
            );
            for want in [1usize, 2, 3, 62, 63, 720, 721] {
                if let Some(d) = seq_y.iter().find(|(p, _)| *p == want).map(|(_, d)| *d) {
                    let at: Vec<usize> = ffmpeg.iter().enumerate().filter(|(_, f)| **f == d).map(|(i, _)| i + 1).collect();
                    report.push(format!("our picture {want} frame matches ffmpeg frame(s) [{}]", at.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ")));
                }
            }
            report.push(line2.clone());
            println!("{line2}");
        }
        report.push(line.clone());
        println!("{line}");
    }
    for (name, _, digests) in &runs {
        if digests.len() != reference.len() {
            report.push(format!("{}: {} frames vs reference {}, cannot compare", name, digests.len(), reference.len()));
            continue;
        }
        let mismatch = digests
            .iter()
            .zip(reference.iter())
            .position(|(a, b)| a.1 != b.1);
        report.push(format!(
            "{}: {} frames, order {} reference{}",
            name,
            digests.len(),
            match mismatch {
                None => "matches".to_string(),
                Some(k) => format!("first difference at emission {}", k + 1),
            },
            if mismatch.is_some() { "" } else { " exactly" }
        ));
        println!("{}: order {} reference", name, if mismatch.is_none() { "matches" } else { "differs from" });
    }
    // Feed the extracted fade picture (R:\mpr-run\pic14.bin) as the picture after the first
    // 62, which is where the stream used to start failing, once per variant.
    let extracted = std::fs::read(r"R:\mpr-run\pic14.bin").expect("read pic14.bin");
    let heads = nal_headers(&extracted);
    let end = start_code(&extracted, heads[2]);
    let sps = &extracted[heads[0]..heads[1]];
    let pps = &extracted[heads[1]..heads[2]];
    let info = parse_setup(sps, pps);
    let fade = Picture { headers: extracted[..end].to_vec(), slices: extracted[end..].to_vec(), info };
    for variant in variants.iter() {
        let mut prefix = pictures[..62].to_vec();
        prefix.push(fade.clone());
        let mut decoder = OpenDecoder::with_api_config(OpenH264API::from_source(), variant.config).expect("decoder");
        let mut last_headers: Vec<u8> = Vec::new();
        let mut outcome = String::new();
        for (i, picture) in prefix.iter().enumerate() {
            let mut packet = Vec::new();
            if variant.headers_every_picture {
                packet.extend_from_slice(&picture.headers);
            } else if picture.headers != last_headers {
                packet.extend_from_slice(&picture.headers);
                last_headers.clone_from(&picture.headers);
            }
            packet.extend_from_slice(&picture.slices);
            if variant.drop_reserved {
                packet = supported_units(&packet);
            }
            match decoder.decode_with_options(&packet, variant.options.clone()) {
                Ok(Some(yuv)) => outcome = format!("picture {} of the prefix -> frame {}x{}", i + 1, yuv.dimensions().0, yuv.dimensions().1),
                Ok(None) => outcome = format!("picture {} of the prefix -> no output", i + 1),
                Err(e) => outcome = format!("picture {} of the prefix -> {} native {}", i + 1, e, e.native_code()),
            }
        }
        report.push(format!("{}: {outcome}", variant.name));
        println!("{}: {outcome}", variant.name);

        // The same extracted picture as the only picture fed to a fresh decoder, which is what
        // the unit test does.
        let mut fresh = OpenDecoder::with_api_config(OpenH264API::from_source(), variant.config).expect("decoder");
        let mut packet = fade.headers.clone();
        packet.extend_from_slice(&fade.slices);
        if variant.drop_reserved {
            packet = supported_units(&packet);
        }
        let solo = match fresh.decode_with_options(&packet, variant.options.clone()) {
            Ok(Some(yuv)) => format!("standalone -> frame {}x{}", yuv.dimensions().0, yuv.dimensions().1),
            Ok(None) => "standalone -> no output".to_string(),
            Err(e) => format!("standalone -> {} native {}", e, e.native_code()),
        };
        report.push(format!("{}: {solo}", variant.name));
        println!("{}: {solo}", variant.name);
    }
    // Minimal prefix check: IDR, the picture just before the failing one, then the failing one.
    let minimal = [pictures[0].clone(), pictures[61].clone(), pictures[62].clone()];
    for variant in variants.iter() {
        let mut decoder = OpenDecoder::with_api_config(OpenH264API::from_source(), variant.config).expect("decoder");
        let mut last_headers: Vec<u8> = Vec::new();
        let mut outcome = String::new();
        for (i, picture) in minimal.iter().enumerate() {
            let mut packet = Vec::new();
            if variant.headers_every_picture {
                packet.extend_from_slice(&picture.headers);
            } else if picture.headers != last_headers {
                packet.extend_from_slice(&picture.headers);
                last_headers.clone_from(&picture.headers);
            }
            packet.extend_from_slice(&picture.slices);
            if variant.drop_reserved {
                packet = supported_units(&packet);
            }
            outcome = match decoder.decode_with_options(&packet, variant.options.clone()) {
                Ok(Some(yuv)) => format!("minimal prefix step {} -> frame {}x{}", i + 1, yuv.dimensions().0, yuv.dimensions().1),
                Ok(None) => format!("minimal prefix step {} -> no output", i + 1),
                Err(e) => format!("minimal prefix step {} -> {} native {}", i + 1, e, e.native_code()),
            };
        }
        report.push(format!("{}: {outcome}", variant.name));
        println!("{}: {outcome}", variant.name);
    }
    // Emit the exact bytes of the first 63 pictures (the 62 that decoded plus the picture that
    // used to fail) as a Rust literal, for the unit test.
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<Vec<_>>().join(", ");
    report.push(format!("const HEADERS: [{}]", hex(&pictures[0].headers)));
    for (i, p) in pictures.iter().take(63).enumerate() {
        report.push(format!("picture {} slices [{}]", i + 1, hex(&p.slices)));
    }
    if let Ok(path) = std::env::var("H264_REPORT").map(std::path::PathBuf::from) {
        let _ = std::fs::write(path, report.join("\n"));
    }
    if let Ok(path) = std::env::var("H264_TEST_LITERAL").map(std::path::PathBuf::from) {
        let dec = |b: &[u8]| b.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ");
        let mut text = format!("    const GAME_HEADERS: [u8; {}] = [{}];\n", pictures[0].headers.len(), dec(&pictures[0].headers));
        text.push_str("    const GAME_SLICES: [&[u8]; 63] = [\n");
        for p in pictures.iter().take(63) {
            text.push_str(&format!("        &[{}],\n", dec(&p.slices)));
        }
        text.push_str("    ];\n");
        std::fs::write(path, text).expect("write test literal");
    }
}







