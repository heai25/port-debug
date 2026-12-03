//! Minimal FFI to libopus's decoder (single and multistream).
#![allow(non_camel_case_types)]
use core::ffi::c_int;

#[repr(C)]
pub struct OpusDecoder {
    _p: [u8; 0],
}
#[repr(C)]
pub struct OpusMSDecoder {
    _p: [u8; 0],
}
#[repr(C)]
pub struct OpusEncoder {
    _p: [u8; 0],
}

#[repr(C)]
pub struct OpusMSEncoder {
    _p: [u8; 0],
}

unsafe extern "C" {
    pub fn opus_decoder_create(fs: i32, channels: c_int, error: *mut c_int) -> *mut OpusDecoder;
    pub fn opus_decode(st: *mut OpusDecoder, data: *const u8, len: i32, pcm: *mut i16, frame_size: c_int, decode_fec: c_int) -> c_int;
    pub fn opus_decoder_destroy(st: *mut OpusDecoder);
    pub fn opus_multistream_decoder_create(fs: i32, channels: c_int, streams: c_int, coupled_streams: c_int, mapping: *const u8, error: *mut c_int) -> *mut OpusMSDecoder;
    pub fn opus_multistream_decode(st: *mut OpusMSDecoder, data: *const u8, len: i32, pcm: *mut i16, frame_size: c_int, decode_fec: c_int) -> c_int;
    pub fn opus_multistream_decoder_destroy(st: *mut OpusMSDecoder);
    pub fn opus_encoder_create(fs: i32, channels: c_int, application: c_int, error: *mut c_int) -> *mut OpusEncoder;
    pub fn opus_encode(st: *mut OpusEncoder, pcm: *const i16, frame_size: c_int, data: *mut u8, max_data_bytes: c_int) -> c_int;
    pub fn opus_packet_get_nb_samples(data: *const u8, len: c_int, fs: c_int) -> c_int;
    pub fn opus_packet_get_nb_channels(data: *const u8) -> c_int;
    pub fn opus_multistream_encoder_create(fs: i32, channels: c_int, streams: c_int, coupled: c_int, mapping: *const u8, application: c_int, error: *mut c_int) -> *mut OpusMSEncoder;
    pub fn opus_multistream_encode(st: *mut OpusMSEncoder, pcm: *const i16, frame_size: c_int, data: *mut u8, max_data_bytes: c_int) -> c_int;
    pub fn opus_multistream_encoder_destroy(st: *mut OpusMSEncoder);
    pub fn opus_encoder_destroy(st: *mut OpusEncoder);
}

/// A libopus decoder (single stream when `mapping` is empty, else multistream).
pub struct Decoder {
    single: *mut OpusDecoder,
    multi: *mut OpusMSDecoder,
    channels: usize,
}

unsafe impl Send for Decoder {}

impl Decoder {
    pub fn new(rate: u32, channels: usize, streams: usize, coupled: usize, mapping: &[u8]) -> Option<Decoder> {
        let mut err = 0;
        unsafe {
            if mapping.is_empty() {
                let d = opus_decoder_create(rate as i32, channels as c_int, &mut err);
                (!d.is_null() && err == 0).then_some(Decoder { single: d, multi: core::ptr::null_mut(), channels })
            } else {
                let d = opus_multistream_decoder_create(rate as i32, channels as c_int, streams as c_int, coupled as c_int, mapping.as_ptr(), &mut err);
                (!d.is_null() && err == 0).then_some(Decoder { single: core::ptr::null_mut(), multi: d, channels })
            }
        }
    }

    /// Decodes into interleaved `pcm` (frame_size = pcm.len() / channels); returns samples per
    /// channel or a negative libopus error.
    pub fn decode(&mut self, packet: &[u8], pcm: &mut [i16]) -> i32 {
        let frame = (pcm.len() / self.channels.max(1)) as c_int;
        unsafe {
            if !self.single.is_null() {
                opus_decode(self.single, packet.as_ptr(), packet.len() as i32, pcm.as_mut_ptr(), frame, 0)
            } else {
                opus_multistream_decode(self.multi, packet.as_ptr(), packet.len() as i32, pcm.as_mut_ptr(), frame, 0)
            }
        }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        unsafe {
            if !self.single.is_null() {
                opus_decoder_destroy(self.single);
            }
            if !self.multi.is_null() {
                opus_multistream_decoder_destroy(self.multi);
            }
        }
    }
}

/// A libopus encoder, single stream, VOIP application.
pub struct Encoder {
    enc: *mut OpusEncoder,
    channels: usize,
}

unsafe impl Send for Encoder {}

impl Encoder {
    pub fn new(rate: u32, channels: usize) -> Option<Encoder> {
        let mut err = 0;
        unsafe {
            let e = opus_encoder_create(rate as i32, channels as c_int, 2048, &mut err);
            (!e.is_null() && err == 0).then_some(Encoder { enc: e, channels })
        }
    }

    /// Encodes `pcm` (interleaved) into `out`; returns the produced packet length.
    pub fn encode(&mut self, pcm: &[i16], out: &mut [u8]) -> Option<usize> {
        let frame = (pcm.len() / self.channels.max(1)) as c_int;
        let n = unsafe { opus_encode(self.enc, pcm.as_ptr(), frame, out.as_mut_ptr(), out.len() as c_int) };
        (n > 0).then_some(n as usize)
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        unsafe {
            opus_encoder_destroy(self.enc);
        }
    }
}

/// A libopus multistream encoder, for building packets in the exact shape the
/// reference decoder reads back.
pub struct MSEncoder {
    enc: *mut OpusMSEncoder,
    channels: usize,
}

unsafe impl Send for MSEncoder {}

impl MSEncoder {
    pub fn new(rate: u32, channels: usize, streams: usize, coupled: usize, mapping: &[u8]) -> Option<MSEncoder> {
        let mut err = 0;
        unsafe {
            let e = opus_multistream_encoder_create(rate as i32, channels as c_int, streams as c_int, coupled as c_int, mapping.as_ptr(), 2048, &mut err);
            (!e.is_null() && err == 0).then_some(MSEncoder { enc: e, channels })
        }
    }

    /// Encodes interleaved `pcm` into `out`; returns the produced packet length.
    pub fn encode(&mut self, pcm: &[i16], out: &mut [u8]) -> Option<usize> {
        let frame = (pcm.len() / self.channels.max(1)) as c_int;
        let n = unsafe { opus_multistream_encode(self.enc, pcm.as_ptr(), frame, out.as_mut_ptr(), out.len() as c_int) };
        (n > 0).then_some(n as usize)
    }
}

impl Drop for MSEncoder {
    fn drop(&mut self) {
        unsafe {
            opus_multistream_encoder_destroy(self.enc);
        }
    }
}

/// Samples one complete packet carries at `fs`, per channel, from libopus itself.
pub fn packet_nb_samples(packet: &[u8], fs: u32) -> i32 {
    unsafe { opus_packet_get_nb_samples(packet.as_ptr(), packet.len() as c_int, fs as c_int) }
}

/// Channels one packet carries, from its TOC byte, from libopus itself.
pub fn packet_nb_channels(packet: &[u8]) -> i32 {
    unsafe { opus_packet_get_nb_channels(packet.as_ptr()) }
}

#[cfg(test)]
mod tests {
    #[test]
    fn creates_decoders() {
        assert!(super::Decoder::new(48000, 2, 1, 1, &[]).is_some());
        assert!(super::Decoder::new(48000, 2, 2, 0, &[0, 1]).is_some());
    }

    #[test]
    fn encode_decode_round_trip_is_not_silent() {
        let mut encoder = super::Encoder::new(48000, 1).unwrap();
        // A 20 ms mono tone: non-zero samples.
        let pcm: Vec<i16> = (0..960).map(|i| ((i as i32) * 200).wrapping_mul(7) as i16).collect();
        let mut packet = vec![0u8; 4000];
        let len = encoder.encode(&pcm, &mut packet).expect("encode");
        assert!(len > 0);
        let mut decoder = super::Decoder::new(48000, 1, 1, 1, &[]).unwrap();
        let mut out = vec![0i16; 960];
        let decoded = decoder.decode(&packet[..len], &mut out);
        assert_eq!(decoded, 960, "decoded frame count");
        assert!(out.iter().any(|&s| s != 0), "round-trip output must not be all zeros");
    }

    #[test]
    fn multistream_probe() {
        // Mono sub-packets must each be 10 ms (480 samples) so libopus accepts the frame.
        let mut encoder = super::Encoder::new(48000, 1).unwrap();
        let mut sub = Vec::new();
        for k in 0..4 {
            let tone: Vec<i16> = (0..480).map(|i| ((i as i32 + k * 100) * 300).wrapping_mul(5) as i16).collect();
            let mut out = vec![0u8; 4000];
            let len = encoder.encode(&tone, &mut out).unwrap();
            sub.push(len as u8);
            sub.extend_from_slice(&out[..len]);
        }
        let mut decoder = super::Decoder::new(48000, 6, 4, 0, &[0, 1, 2, 3, 255, 255]).unwrap();
        let mut out = vec![0i16; 480 * 6];
        let n = decoder.decode(&sub, &mut out);
        eprintln!("probe decoded={n}");
        assert!(n == 480, "decoded frame count must be 480, got {n}");
        assert!(out.iter().any(|&s| s != 0), "multistream output must not be all zeros");
    }
}
