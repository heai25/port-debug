/// NVIDIA Block-Linear GOB (Group of Bytes) constants.
pub const GOB_WIDTH_BYTES: usize = 64;
pub const GOB_HEIGHT_ROWS: usize = 8;
pub const GOB_SIZE_BYTES: usize = GOB_WIDTH_BYTES * GOB_HEIGHT_ROWS; // 512 bytes

/// Subchannel 4 (Ampere DMA Copy Engine 0xC6B5) hardware methods.
pub mod dma_method {
    pub const LAUNCH_DMA: u16 = 0x00C0;
    pub const OFFSET_IN_UPPER: u16 = 0x0100;
    pub const OFFSET_IN_LOWER: u16 = 0x0101;
    pub const OFFSET_OUT_UPPER: u16 = 0x0102;
    pub const OFFSET_OUT_LOWER: u16 = 0x0103;
    pub const PITCH_IN: u16 = 0x0104;
    pub const PITCH_OUT: u16 = 0x0105;
    pub const LINE_LENGTH_IN: u16 = 0x0106;
    pub const LINE_COUNT: u16 = 0x0107;
    pub const SET_DST_BLOCK_SIZE: u16 = 0x01C2;
    pub const SET_DST_WIDTH: u16 = 0x01C3;
    pub const SET_DST_HEIGHT: u16 = 0x01C4;
    pub const SET_DST_DEPTH: u16 = 0x01C5;
    pub const SET_SRC_BLOCK_SIZE: u16 = 0x01C8;
    pub const SET_SRC_WIDTH: u16 = 0x01C9;
    pub const SET_SRC_HEIGHT: u16 = 0x01CA;
}

/// Computes the exact byte offset inside an NVIDIA Tegra/Ampere Block-Linear
/// surface for a texel at byte coordinate `(x_byte, y)` with `block_height` GOBs.
#[inline]
pub fn gob_block_linear_offset(
    x_byte: usize,
    y: usize,
    width_bytes: usize,
    block_height_gobs: usize,
) -> usize {
    let gobs_per_row = (width_bytes + GOB_WIDTH_BYTES - 1) / GOB_WIDTH_BYTES;
    let block_height_rows = GOB_HEIGHT_ROWS * block_height_gobs;
    let block_size_bytes = GOB_SIZE_BYTES * block_height_gobs;

    // 1. Macro-block coordinates
    let block_x = x_byte / GOB_WIDTH_BYTES;
    let block_y = y / block_height_rows;
    let block_offset = (block_y * gobs_per_row + block_x) * block_size_bytes;

    // 2. GOB index inside the vertical macro-block
    let gob_y_in_block = (y % block_height_rows) / GOB_HEIGHT_ROWS;
    let gob_offset = gob_y_in_block * GOB_SIZE_BYTES;

    // 3. Intra-GOB swizzle (64B x 8 rows = 512B)
    let x_in_gob = x_byte % GOB_WIDTH_BYTES;
    let y_in_gob = y % GOB_HEIGHT_ROWS;
    let intra_gob = ((x_in_gob & 0x30) << 3)
        | ((y_in_gob & 0x06) << 5)
        | ((x_in_gob & 0x0F) << 1)
        | ((y_in_gob & 0x01) << 4)
        | (x_in_gob & 0x01);

    block_offset + gob_offset + intra_gob
}

/// Converts a swizzled NVIDIA Block-Linear texture slice into a tightly-packed
/// linear buffer ready for `vkCmdCopyBufferToImage`.
pub fn deswizzle_block_linear_2d(
    swizzled_src: &[u8],
    linear_dst: &mut [u8],
    width_texels: usize,
    height_texels: usize,
    bytes_per_texel: usize,
    block_height_gobs: usize,
) {
    let width_bytes = width_texels * bytes_per_texel;
    for y in 0..height_texels {
        let dst_row_start = y * width_bytes;
        for x in 0..width_texels {
            let x_byte = x * bytes_per_texel;
            let src_off = gob_block_linear_offset(x_byte, y, width_bytes, block_height_gobs);
            let dst_off = dst_row_start + x_byte;
            if src_off + bytes_per_texel <= swizzled_src.len()
                && dst_off + bytes_per_texel <= linear_dst.len()
            {
                linear_dst[dst_off..dst_off + bytes_per_texel]
                    .copy_from_slice(&swizzled_src[src_off..src_off + bytes_per_texel]);
            }
        }
    }
}

/// Converts linear pitch image data into NVIDIA Block-Linear layout
/// (used when Subchannel 4 copies linear staging buffers into a texture pool).
pub fn swizzle_to_block_linear_2d(
    linear_src: &[u8],
    swizzled_dst: &mut [u8],
    src_pitch_bytes: usize,
    width_texels: usize,
    height_texels: usize,
    bytes_per_texel: usize,
    block_height_gobs: usize,
) {
    let width_bytes = width_texels * bytes_per_texel;
    for y in 0..height_texels {
        let src_row_start = y * src_pitch_bytes;
        for x in 0..width_texels {
            let x_byte = x * bytes_per_texel;
            let src_off = src_row_start + x_byte;
            let dst_off = gob_block_linear_offset(x_byte, y, width_bytes, block_height_gobs);
            if src_off + bytes_per_texel <= linear_src.len()
                && dst_off + bytes_per_texel <= swizzled_dst.len()
            {
                swizzled_dst[dst_off..dst_off + bytes_per_texel]
                    .copy_from_slice(&linear_src[src_off..src_off + bytes_per_texel]);
            }
        }
    }
}

/// Subchannel 4 DMA state tracker wired into PushbufferState::write_method.
#[derive(Default, Debug)]
pub struct DmaCopyState {
    pub offset_in: u64,
    pub offset_out: u64,
    pub pitch_in: u32,
    pub pitch_out: u32,
    pub line_length_in: u32,
    pub line_count: u32,
    pub dst_block_height_gobs: usize,
    pub dst_width: u32,
    pub dst_height: u32,
    pub src_block_height_gobs: usize,
    pub src_width: u32,
    pub src_height: u32,
}

#[derive(Debug)]
pub enum DmaTransferKind {
    BufferToBuffer {
        src_gpu_addr: u64,
        dst_gpu_addr: u64,
        byte_len: usize,
    },
    LinearToBlockLinear {
        src_gpu_addr: u64,
        dst_gpu_addr: u64,
        src_pitch: usize,
        width_bytes: usize,
        height_rows: usize,
        dst_block_height_gobs: usize,
    },
    BlockLinearToLinear {
        src_gpu_addr: u64,
        dst_gpu_addr: u64,
        dst_pitch: usize,
        width_bytes: usize,
        height_rows: usize,
        src_block_height_gobs: usize,
    },
}

impl DmaCopyState {
    pub fn write_method<F>(
        &mut self,
        method: u16,
        data: u32,
        mut on_dma_launch: F,
    ) where
        F: FnMut(DmaTransferKind),
    {
        match method {
            dma_method::OFFSET_IN_UPPER => {
                self.offset_in = (self.offset_in & 0x0000_0000_FFFF_FFFF) | ((data as u64) << 32);
            }
            dma_method::OFFSET_IN_LOWER => {
                self.offset_in = (self.offset_in & 0xFFFF_FFFF_0000_0000) | (data as u64);
            }
            dma_method::OFFSET_OUT_UPPER => {
                self.offset_out = (self.offset_out & 0x0000_0000_FFFF_FFFF) | ((data as u64) << 32);
            }
            dma_method::OFFSET_OUT_LOWER => {
                self.offset_out = (self.offset_out & 0xFFFF_FFFF_0000_0000) | (data as u64);
            }
            dma_method::PITCH_IN => self.pitch_in = data,
            dma_method::PITCH_OUT => self.pitch_out = data,
            dma_method::LINE_LENGTH_IN => self.line_length_in = data,
            dma_method::LINE_COUNT => self.line_count = data,

            dma_method::SET_DST_BLOCK_SIZE => {
                let gob_height_exp = (data >> 4) & 0x7;
                self.dst_block_height_gobs = 1usize << gob_height_exp;
            }
            dma_method::SET_DST_WIDTH => self.dst_width = data,
            dma_method::SET_DST_HEIGHT => self.dst_height = data,

            dma_method::SET_SRC_BLOCK_SIZE => {
                let gob_height_exp = (data >> 4) & 0x7;
                self.src_block_height_gobs = 1usize << gob_height_exp;
            }
            dma_method::SET_SRC_WIDTH => self.src_width = data,
            dma_method::SET_SRC_HEIGHT => self.src_height = data,

            dma_method::LAUNCH_DMA => {
                let src_is_linear = ((data >> 7) & 0x1) != 0;
                let dst_is_linear = ((data >> 8) & 0x1) != 0;

                let transfer = match (src_is_linear, dst_is_linear) {
                    (true, true) => DmaTransferKind::BufferToBuffer {
                        src_gpu_addr: self.offset_in,
                        dst_gpu_addr: self.offset_out,
                        byte_len: (self.line_length_in * self.line_count.max(1)) as usize,
                    },
                    (true, false) => DmaTransferKind::LinearToBlockLinear {
                        src_gpu_addr: self.offset_in,
                        dst_gpu_addr: self.offset_out,
                        src_pitch: self.pitch_in as usize,
                        width_bytes: self.line_length_in as usize,
                        height_rows: self.line_count as usize,
                        dst_block_height_gobs: self.dst_block_height_gobs.max(1),
                    },
                    (false, true) => DmaTransferKind::BlockLinearToLinear {
                        src_gpu_addr: self.offset_in,
                        dst_gpu_addr: self.offset_out,
                        dst_pitch: self.pitch_out as usize,
                        width_bytes: self.line_length_in as usize,
                        height_rows: self.line_count as usize,
                        src_block_height_gobs: self.src_block_height_gobs.max(1),
                    },
                    (false, false) => DmaTransferKind::BufferToBuffer {
                        src_gpu_addr: self.offset_in,
                        dst_gpu_addr: self.offset_out,
                        byte_len: (self.line_length_in * self.line_count.max(1)) as usize,
                    },
                };

                on_dma_launch(transfer);
            }
            _ => {}
        }
    }
}