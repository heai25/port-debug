//! Opus multistream decoder — wraps multiple `OpusDecoder` instances
//! and demultiplexes channel mapping per RFC 7845 §5.1.
//!
//! Mirrors the wrapper logic from libopus `opus_multistream_decoder.c`.

use crate::packet;
use crate::{OpusDecoder, OpusError};

/// Opus multistream decoder.
///
/// Holds one `OpusDecoder` per stream. Coupled streams use stereo decoders and
/// remaining streams use mono decoders.
pub struct OpusMultistreamDecoder {
    /// One decoder per stream. Coupled streams are stereo (2ch), rest mono.
    decoders: Vec<OpusDecoder>,
    /// Total output channels (1–255).
    nb_channels: usize,
    /// Total streams in packet (coupled + mono).
    nb_streams: usize,
    /// Streams that are stereo-coupled (always the first `nb_coupled_streams`).
    nb_coupled_streams: usize,
    /// `mapping[output_channel] = index into interleaved decoder outputs`.
    /// `255` means "silence this output channel".
    mapping: Vec<u8>,
    /// Output sample rate (same for all streams).
    sample_rate: u32,
}

impl OpusMultistreamDecoder {
    /// Create a new multistream decoder.
    ///
    /// Parameters: `sample_rate`, total output `nb_channels`, `nb_streams`,
    /// `nb_coupled_streams`, and per-output-channel `mapping`.
    /// Returns: initialized multistream decoder on success.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use opus_decoder::OpusMultistreamDecoder;
    ///
    /// let decoder = OpusMultistreamDecoder::new(48_000, 2, 2, 0, &[0, 1])?;
    /// # let _ = decoder;
    /// # Ok::<(), opus_decoder::OpusError>(())
    /// ```
    pub fn new(
        sample_rate: u32,
        nb_channels: usize,
        nb_streams: usize,
        nb_coupled_streams: usize,
        mapping: &[u8],
    ) -> Result<Self, OpusError> {
        if nb_channels == 0 || nb_channels > 255 {
            return Err(OpusError::InvalidArgument("nb_channels"));
        }
        if nb_streams == 0 {
            return Err(OpusError::InvalidArgument("nb_streams"));
        }
        if nb_coupled_streams > nb_streams {
            return Err(OpusError::InvalidArgument("nb_coupled_streams"));
        }
        if nb_streams > 255usize.saturating_sub(nb_coupled_streams) {
            return Err(OpusError::InvalidArgument("nb_streams"));
        }
        if mapping.len() != nb_channels {
            return Err(OpusError::InvalidArgument("mapping"));
        }

        let total_decoded_channels = (2 * nb_coupled_streams) + (nb_streams - nb_coupled_streams);
        for &slot in mapping {
            if slot != 255 && usize::from(slot) >= total_decoded_channels {
                return Err(OpusError::InvalidArgument("mapping"));
            }
        }

        let mut decoders = Vec::with_capacity(nb_streams);
        for stream_idx in 0..nb_streams {
            let channels = if stream_idx < nb_coupled_streams {
                2
            } else {
                1
            };
            decoders.push(OpusDecoder::new(sample_rate, channels)?);
        }

        Ok(Self {
            decoders,
            nb_channels,
            nb_streams,
            nb_coupled_streams,
            mapping: mapping.to_vec(),
            sample_rate,
        })
    }

    /// Decode a multistream packet into interleaved i16 PCM.
    ///
    /// Parameters: multistream `packet`, writable interleaved `pcm`, and `fec`.
    /// - `fec`: reserved for future in-band FEC support. Currently treated as
    ///   packet loss concealment (PLC) when `true`. Pass `false` for normal decode.
    ///
    /// Returns: decoded samples per output channel.
    ///
    /// # Examples
    ///
    /// ```rust,no_run
    /// use opus_decoder::OpusMultistreamDecoder;
    ///
    /// let mut decoder = OpusMultistreamDecoder::new(48_000, 2, 2, 0, &[0, 1])?;
    /// let packet = std::fs::read("multistream-frame.opus")?;
    /// let mut pcm = vec![0i16; 960 * 2];
    /// let samples = decoder.decode(&packet, &mut pcm, false)?;
    /// # let _ = samples;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn decode(
        &mut self,
        packet: &[u8],
        pcm: &mut [i16],
        fec: bool,
    ) -> Result<usize, OpusError> {
        let sub_packets = if packet.is_empty() || fec {
            vec![&[][..]; self.nb_streams]
        } else {
            split_multistream_packet(packet, self.nb_streams)?
        };
        let frame_size = self.expected_frame_size(&sub_packets, fec)?;
        let needed = frame_size * self.nb_channels;
        if pcm.len() < needed {
            return Err(OpusError::BufferTooSmall);
        }
        if frame_size == 0 {
            return Ok(0);
        }

        let mut stream_pcm = Vec::with_capacity(self.nb_streams);
        for (stream_idx, sub_packet) in sub_packets.iter().enumerate() {
            let channels = self.stream_channels(stream_idx);
            let mut buf = vec![0i16; frame_size * channels];
            let written = self.decoders[stream_idx].decode(frame_bytes(sub_packet, stream_idx + 1 == self.nb_streams), &mut buf, fec)?;
            if written != frame_size {
                return Err(OpusError::InvalidPacket);
            }
            stream_pcm.push(buf);
        }

        for (channel_idx, &slot) in self.mapping.iter().enumerate() {
            if slot == 255 {
                zero_output_channel_i16(pcm, self.nb_channels, channel_idx, frame_size);
                continue;
            }

            let (stream_idx, source_channel) = self.slot_to_stream_channel(usize::from(slot));
            copy_output_channel_i16(
                pcm,
                self.nb_channels,
                channel_idx,
                &stream_pcm[stream_idx],
                self.stream_channels(stream_idx),
                source_channel,
                frame_size,
            );
        }

        Ok(frame_size)
    }

    /// Decode a multistream packet into interleaved f32 PCM.
    ///
    /// Parameters: multistream `packet`, writable interleaved `pcm`, and `fec`.
    /// - `fec`: reserved for future in-band FEC support. Currently treated as
    ///   packet loss concealment (PLC) when `true`. Pass `false` for normal decode.
    ///
    /// Returns: decoded samples per output channel.
    ///
    /// # Examples
    ///
    /// ```rust,no_run
    /// use opus_decoder::OpusMultistreamDecoder;
    ///
    /// let mut decoder = OpusMultistreamDecoder::new(48_000, 2, 2, 0, &[0, 1])?;
    /// let packet = std::fs::read("multistream-frame.opus")?;
    /// let mut pcm = vec![0.0f32; 960 * 2];
    /// let samples = decoder.decode_float(&packet, &mut pcm, false)?;
    /// # let _ = samples;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn decode_float(
        &mut self,
        packet: &[u8],
        pcm: &mut [f32],
        fec: bool,
    ) -> Result<usize, OpusError> {
        let sub_packets = if packet.is_empty() || fec {
            vec![&[][..]; self.nb_streams]
        } else {
            split_multistream_packet(packet, self.nb_streams)?
        };
        let frame_size = self.expected_frame_size(&sub_packets, fec)?;
        let needed = frame_size * self.nb_channels;
        if pcm.len() < needed {
            return Err(OpusError::BufferTooSmall);
        }
        if frame_size == 0 {
            return Ok(0);
        }

        let mut stream_pcm = Vec::with_capacity(self.nb_streams);
        for (stream_idx, sub_packet) in sub_packets.iter().enumerate() {
            let channels = self.stream_channels(stream_idx);
            let mut buf = vec![0.0f32; frame_size * channels];
            let written = self.decoders[stream_idx].decode_float(frame_bytes(sub_packet, stream_idx + 1 == self.nb_streams), &mut buf, fec)?;
            if written != frame_size {
                return Err(OpusError::InvalidPacket);
            }
            stream_pcm.push(buf);
        }

        for (channel_idx, &slot) in self.mapping.iter().enumerate() {
            if slot == 255 {
                zero_output_channel_f32(pcm, self.nb_channels, channel_idx, frame_size);
                continue;
            }

            let (stream_idx, source_channel) = self.slot_to_stream_channel(usize::from(slot));
            copy_output_channel_f32(
                pcm,
                self.nb_channels,
                channel_idx,
                &stream_pcm[stream_idx],
                self.stream_channels(stream_idx),
                source_channel,
                frame_size,
            );
        }

        Ok(frame_size)
    }

    /// Reset all internal decoders.
    ///
    /// Parameters: none.
    /// Returns: nothing.
    pub fn reset(&mut self) {
        for decoder in &mut self.decoders {
            decoder.reset();
        }
    }

    /// Compute the expected frame size for one multistream decode call.
    ///
    /// Parameters: per-stream `sub_packets` and FEC flag `fec`.
    /// Returns: decoded samples per output channel.
    fn expected_frame_size(&self, sub_packets: &[&[u8]], fec: bool) -> Result<usize, OpusError> {
        if fec || sub_packets.iter().all(|packet| packet.is_empty()) {
            return Ok(self
                .decoders
                .first()
                .map(|decoder| decoder.last_packet_duration)
                .unwrap_or(0));
        }

        let mut frame_size = None;
        for sub_packet in sub_packets.iter().filter(|packet| !packet.is_empty()) {
            let samples = packet::parse_packet(sub_packet)
                .map_err(OpusError::from)?
                .samples_per_channel(self.sample_rate);
            if let Some(expected) = frame_size {
                if expected != samples {
                    return Err(OpusError::InvalidPacket);
                }
            } else {
                frame_size = Some(samples);
            }
        }

        Ok(frame_size.unwrap_or(0))
    }

    /// Return the decoded channel count for one elementary stream.
    ///
    /// Parameters: `stream_idx` elementary stream index.
    /// Returns: `2` for coupled streams and `1` for mono streams.
    fn stream_channels(&self, stream_idx: usize) -> usize {
        if stream_idx < self.nb_coupled_streams {
            2
        } else {
            1
        }
    }

    /// Map one decoded channel slot to `(stream_idx, channel_idx)`.
    ///
    /// Parameters: flattened decoded `slot`.
    /// Returns: elementary stream index and channel index within that stream.
    fn slot_to_stream_channel(&self, slot: usize) -> (usize, usize) {
        let coupled_slots = 2 * self.nb_coupled_streams;
        if slot < coupled_slots {
            (slot / 2, slot % 2)
        } else {
            (self.nb_coupled_streams + (slot - coupled_slots), 0)
        }
    }
}

/// Split a multistream packet into per-stream sub-packets.
///
/// Parameters: full multistream `packet` and total `nb_streams`.
/// Returns: borrowed sub-packet slices in stream order.
///
/// RFC 7845 gives each sub-packet self-delimited framing: its extent comes from
/// parsing its own TOC, frame-count, per-frame sizes and padding, plus the extra
/// size byte for the last frame. There is no leading length byte. The last
/// sub-packet runs to the end of the packet.
fn split_multistream_packet(packet: &[u8], nb_streams: usize) -> Result<Vec<&[u8]>, OpusError> {
    if nb_streams == 0 {
        return Err(OpusError::InvalidArgument("nb_streams"));
    }
    if packet.is_empty() {
        return Ok(vec![packet; nb_streams]);
    }
    // Every sub-packet costs at least two bytes, and the last one needs only the
    // trailing size byte, matching libopus' length floor.
    if packet.len() < 2 * nb_streams - 1 {
        return Err(OpusError::InvalidPacket);
    }

    let mut out = Vec::with_capacity(nb_streams);
    let mut offset = 0usize;
    for _stream_idx in 0..nb_streams.saturating_sub(1) {
        let (_, len) = self_delimited_len(&packet[offset..]).ok_or(OpusError::InvalidPacket)?;
        if len == 0 || offset + len > packet.len() {
            return Err(OpusError::InvalidPacket);
        }
        out.push(&packet[offset..offset + len]);
        offset += len;
    }

    if offset > packet.len() {
        return Err(OpusError::InvalidPacket);
    }
    out.push(&packet[offset..]);
    Ok(out)
}

/// The bytes to hand to one stream's decoder. libopus passes each sub-packet to
/// `opus_decode_native` whole, TOC and framing included, and the stream decoder
/// parses the self-delimited framing itself: the TOC is part of the frame, so it
/// cannot be dropped. Only the last sub-packet has no extra size byte, and its
/// length is the remainder of the packet.
fn frame_bytes(sub_packet: &[u8], _last: bool) -> &[u8] {
    sub_packet
}

/// One RFC 7845 size: a byte below 252 is the size itself; otherwise the size is
/// the next two bytes as a big-endian value and three bytes are consumed.
fn parse_size(data: &[u8]) -> Option<(usize, usize)> {
    let first = usize::from(*data.first()?);
    if first < 252 {
        return Some((first, 1));
    }
    let second = *data.get(1)?;
    let third = *data.get(2)?;
    Some((usize::from(second) + (usize::from(third) << 8), 3))
}

/// Samples one Opus frame carries, from its TOC byte, reusing the packet parser's
/// 48 kHz table.
fn samples_per_frame(toc: u8) -> usize {
    packet::samples_per_frame_48k(toc)
}

/// Length of one self-delimited sub-packet, mirroring libopus' parse of the TOC,
/// frame count, VBR sizes, padding, and the extra last-frame size.
/// Parameters: the sub-packet bytes `data`. Returns: `(frame bytes start, total
/// length)`, or `None` when the framing is not self-delimited-valid. The frame
/// bytes start after the extra size byte, which is not part of any frame.
fn self_delimited_len(data: &[u8]) -> Option<(usize, usize)> {
    let toc = *data.first()?;
    let mut at = 1usize;
    let mut len = data.len() - 1;
    let framesize = samples_per_frame(toc);
    let (count, cbr) = match toc & 3 {
        0 => (1, false),
        1 => (2, true),
        2 => (2, false),
        _ => {
            if len < 1 {
                return None;
            }
            let ch = data[at];
            at += 1;
            len -= 1;
            let count = usize::from(ch & 0x3f);
            if count == 0 || count * framesize > 5760 {
                return None;
            }
            if ch & 0x40 != 0 {
                loop {
                    if len == 0 {
                        return None;
                    }
                    let p = data[at];
                    at += 1;
                    len -= 1;
                    let tmp = usize::from(if p == 255 { 254 } else { p });
                    if tmp > len {
                        return None;
                    }
                    // Padding is skipped: it is counted out of `len` and is not part
                    // of any frame, which is all libopus uses it for.
                    len -= tmp;
                    if p != 255 {
                        break;
                    }
                }
            }
            (count, ch & 0x80 != 0)
        }
    };
    // Sizes of the frames before the last one.
    let mut sized = 0usize;
    let leading = if toc & 3 == 2 { 1 } else if cbr { 0 } else { count - 1 };
    for _ in 0..leading {
        let (sz, used) = parse_size(&data[at..])?;
        at += used;
        len -= used;
        if sz > len {
            return None;
        }
        sized += sz;
    }
    // Self-delimited framing carries the last frame's size explicitly.
    let (last, used) = parse_size(&data[at..])?;
    at += used;
    len -= used;
    if last > len {
        return None;
    }
    let payload = if cbr { last * count } else { sized + last };
    if payload > len {
        return None;
    }
    Some((at, at + payload))
}

/// Copy one decoded i16 channel into the interleaved multistream output buffer.
///
/// Parameters: mutable destination `pcm`, destination `dst_stride`, output
/// channel index `dst_channel`, source `src`, source `src_stride`, source
/// channel index `src_channel`, and `frame_size`.
/// Returns: nothing; destination channel is overwritten.
fn copy_output_channel_i16(
    pcm: &mut [i16],
    dst_stride: usize,
    dst_channel: usize,
    src: &[i16],
    src_stride: usize,
    src_channel: usize,
    frame_size: usize,
) {
    for sample_idx in 0..frame_size {
        pcm[sample_idx * dst_stride + dst_channel] = src[sample_idx * src_stride + src_channel];
    }
}

/// Zero one interleaved i16 output channel.
///
/// Parameters: mutable destination `pcm`, destination `dst_stride`, output
/// channel index `dst_channel`, and `frame_size`.
/// Returns: nothing; destination channel is zero-filled.
fn zero_output_channel_i16(
    pcm: &mut [i16],
    dst_stride: usize,
    dst_channel: usize,
    frame_size: usize,
) {
    for sample_idx in 0..frame_size {
        pcm[sample_idx * dst_stride + dst_channel] = 0;
    }
}

/// Copy one decoded f32 channel into the interleaved multistream output buffer.
///
/// Parameters: mutable destination `pcm`, destination `dst_stride`, output
/// channel index `dst_channel`, source `src`, source `src_stride`, source
/// channel index `src_channel`, and `frame_size`.
/// Returns: nothing; destination channel is overwritten.
fn copy_output_channel_f32(
    pcm: &mut [f32],
    dst_stride: usize,
    dst_channel: usize,
    src: &[f32],
    src_stride: usize,
    src_channel: usize,
    frame_size: usize,
) {
    for sample_idx in 0..frame_size {
        pcm[sample_idx * dst_stride + dst_channel] = src[sample_idx * src_stride + src_channel];
    }
}

/// Zero one interleaved f32 output channel.
///
/// Parameters: mutable destination `pcm`, destination `dst_stride`, output
/// channel index `dst_channel`, and `frame_size`.
/// Returns: nothing; destination channel is zero-filled.
fn zero_output_channel_f32(
    pcm: &mut [f32],
    dst_stride: usize,
    dst_channel: usize,
    frame_size: usize,
) {
    for sample_idx in 0..frame_size {
        pcm[sample_idx * dst_stride + dst_channel] = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build one self-delimited single-frame sub-packet. A single-frame packet has
    /// no frame-count byte, so the framing is TOC, then the last-frame size, then
    /// the payload. TOC 0x40 is a CELT-only 10 ms frame.
    fn sub_packet(payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0x40, payload.len() as u8];
        out.extend_from_slice(payload);
        out
    }

    /// Split one two-stream packet of self-delimited sub-packets.
    ///
    /// Parameters: none.
    /// Returns: nothing; panics on mismatch.
    #[test]
    fn split_two_stream_packet_with_short_prefix() {
        let mut packet = sub_packet(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        packet.extend(sub_packet(&[20, 21, 22, 23]));
        let sub_packets = split_multistream_packet(&packet, 2).unwrap();
        assert_eq!(sub_packets[0].len(), 12, "TOC + size + 10 payload bytes");
        assert_eq!(sub_packets[1], &[0x40, 4, 20, 21, 22, 23][..]);
    }

    /// The sizes of both sub-packets must report the same frame length.
    ///
    /// Parameters: none.
    /// Returns: nothing; panics on mismatch.
    #[test]
    fn sub_packets_report_the_same_frame_size() {
        let mut packet = sub_packet(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        packet.extend(sub_packet(&[20, 21, 22, 23]));
        let sub_packets = split_multistream_packet(&packet, 2).unwrap();
        for sub in sub_packets {
            let samples = packet::parse_packet(sub).unwrap().samples_per_channel(48000);
            assert_eq!(samples, 480, "a 10 ms frame is 480 samples");
        }
    }

    /// A sub-packet whose declared payload runs past the packet is rejected.
    ///
    /// Parameters: none.
    /// Returns: nothing; panics on mismatch.
    #[test]
    fn split_rejects_a_sub_packet_that_overruns_the_packet() {
        // The first sub-packet claims a 20-byte frame inside a 5-byte packet.
        let packet = [0x30u8, 20, 10, 11, 12];
        assert!(matches!(split_multistream_packet(&packet, 2), Err(OpusError::InvalidPacket)));
    }

    /// Split one empty packet into PLC sub-packets for all streams.
    ///
    /// Parameters: none.
    /// Returns: nothing; panics on mismatch.
    #[test]
    fn split_empty_packet_for_plc() {
        let sub_packets = split_multistream_packet(&[], 3).unwrap();
        assert_eq!(sub_packets, vec![&[][..], &[][..], &[][..]]);
    }
}
