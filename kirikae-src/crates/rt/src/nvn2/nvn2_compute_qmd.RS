use std::convert::TryInto;

/// Constant buffer binding descriptor extracted from a QMD slot (0..7).
#[derive(Clone, Copy, Debug)]
pub struct QmdConstBuffer {
    pub gpu_address: u64,
    pub size_bytes: u32,
    pub enabled: bool,
}

/// Decoded 256-byte (64 x u32) NVIDIA Ampere Compute Queue Meta Data (QMD v3.0).
#[derive(Clone, Copy, Debug)]
pub struct AmpereComputeQmd {
    pub words: [u32; 64],
}

impl AmpereComputeQmd {
    pub const SIZE: usize = 256;

    pub fn parse(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < Self::SIZE {
            return Err("Buffer too small for 256-byte Compute QMD");
        }
        let mut words = [0u32; 64];
        for (i, chunk) in bytes[..Self::SIZE].chunks_exact(4).enumerate() {
            words[i] = u32::from_le_bytes(chunk.try_into().unwrap());
        }
        Ok(Self { words })
    }

    /// Word 0x06 [31:0]: QMD Major/Minor Version (Ampere uses Major = 3).
    #[inline]
    pub fn qmd_version(&self) -> (u32, u32) {
        let minor = self.words[0x06] & 0xFFFF;
        let major = (self.words[0x06] >> 16) & 0xFFFF;
        (major, minor)
    }

    /// Words 0x08..0x09: Full 64-bit GPUAddress of the compute shader's Ampere SASS entry point.
    /// (Unlike graphics shaders, there is NO 80-byte SPH at this address.)
    #[inline]
    pub fn program_gpu_address(&self) -> u64 {
        let lo = self.words[0x08] as u64;
        let hi = self.words[0x09] as u64;
        (hi << 32) | lo
    }

    /// Words 0x0C..0x0E: Grid dispatch dimensions (number of workgroups in X, Y, Z).
    #[inline]
    pub fn grid_dimensions(&self) -> [u32; 3] {
        let x = self.words[0x0C];
        let y = self.words[0x0D] & 0xFFFF;
        let z = (self.words[0x0D] >> 16) & 0xFFFF;
        [x, y, z]
    }

    /// Words 0x10..0x11: CTA / Workgroup local size (threads per block in X, Y, Z).
    #[inline]
    pub fn cta_dimensions(&self) -> [u32; 3] {
        let x = self.words[0x10] & 0xFFFF;
        let y = (self.words[0x10] >> 16) & 0xFFFF;
        let z = self.words[0x11] & 0xFFFF;
        [x, y, z]
    }

    /// Word 0x12 [17:0]: Shared memory allocation size in bytes (workgroup shared memory).
    #[inline]
    pub fn shared_memory_size(&self) -> u32 {
        self.words[0x12] & 0x0003_FFFF
    }

    /// Word 0x13 [23:0]: Per-thread local scratch memory size in bytes.
    #[inline]
    pub fn shader_local_memory_size(&self) -> u32 {
        self.words[0x13] & 0x00FF_FFFF
    }

    /// Word 0x15 [15:0]: Number of 32-bit general-purpose registers (GPRs) per thread.
    #[inline]
    pub fn register_count(&self) -> u32 {
        self.words[0x15] & 0xFFFF
    }

    /// Word 0x1D [7:0]: Bitmask indicating which of the 8 constant buffer slots (0..7) are active.
    #[inline]
    pub fn constant_buffer_valid_mask(&self) -> u8 {
        (self.words[0x1D] & 0xFF) as u8
    }

    /// Words 0x20..0x2F (2 words per slot, 8 slots total):
    /// Extracts the 64-bit GPUAddress and byte size for constant buffer bank `slot` (0..8).
    /// Note: NVN2 passes compute dispatch parameters (grid/group sizes) in bank 0.
    pub fn constant_buffer(&self, slot: usize) -> QmdConstBuffer {
        assert!(slot < 8, "QMD only supports constant buffer slots 0..7");
        let w0 = self.words[0x20 + slot * 2] as u64;
        let w1 = self.words[0x20 + slot * 2 + 1] as u64;

        // Low 49 bits hold the GPUAddress; upper 15 bits hold size shifted by 4 bytes
        let gpu_address = w0 | ((w1 & 0x0001_FFFF) << 32);
        let size_bytes = ((w1 >> 17) as u32) << 4;
        let enabled = (self.constant_buffer_valid_mask() & (1 << slot)) != 0;

        QmdConstBuffer {
            gpu_address,
            size_bytes,
            enabled,
        }
    }
}