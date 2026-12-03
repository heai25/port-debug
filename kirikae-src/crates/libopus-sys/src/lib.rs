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

unsafe extern "C" {
    pub fn opus_decoder_create(fs: i32, channels: c_int, error: *mut c_int) -> *mut OpusDecoder;
    pub fn opus_decode(st: *mut OpusDecoder, data: *const u8, len: i32, pcm: *mut i16, frame_size: c_int, decode_fec: c_int) -> c_int;
    pub fn opus_decoder_destroy(st: *mut OpusDecoder);
    pub fn opus_multistream_decoder_create(fs: i32, channels: c_int, streams: c_int, coupled_streams: c_int, mapping: *const u8, error: *mut c_int) -> *mut OpusMSDecoder;
    pub fn opus_multistream_decode(st: *mut OpusMSDecoder, data: *const u8, len: i32, pcm: *mut i16, frame_size: c_int, decode_fec: c_int) -> c_int;
    pub fn opus_multistream_decoder_destroy(st: *mut OpusMSDecoder);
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

#[cfg(test)]
mod tests {
    #[test]
    fn creates_decoders() {
        assert!(super::Decoder::new(48000, 2, 1, 1, &[]).is_some());
        assert!(super::Decoder::new(48000, 2, 2, 0, &[0, 1]).is_some());
    }
}
