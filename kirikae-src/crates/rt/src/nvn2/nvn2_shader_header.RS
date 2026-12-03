use std::convert::TryInto;

/// NVN2 Shader Stage identifiers passed in the outer control header.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nvn2ShaderStage {
    Vertex = 0,
    Fragment = 1,
    Geometry = 2,
    TessControl = 3,
    TessEval = 4,
    Compute = 5,
}

/// Decoded 80-byte (20 x u32) NVIDIA Shader Program Header (SPH)
/// prepended to graphics shaders (VS/FS/GS/TCS/TES).
#[derive(Clone, Copy, Debug)]
pub struct NvidiaSph {
    pub raw_words: [u32; 20],
}

impl NvidiaSph {
    pub const SIZE: usize = 80;

    pub fn parse(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < Self::SIZE {
            return Err("Buffer too small for 80-byte NVIDIA SPH");
        }
        let mut raw_words = [0u32; 20];
        for (i, chunk) in bytes[..Self::SIZE].chunks_exact(4).enumerate() {
            raw_words[i] = u32::from_le_bytes(chunk.try_into().unwrap());
        }
        Ok(Self { raw_words })
    }

    /// Word 0 [4:0]: SPH Type (1 = Graphics, 2 = PS/Fragment).
    #[inline]
    pub fn sph_type(&self) -> u32 {
        self.raw_words & 0x1F
    }

    /// Word 0 [9:5]: Shader Type (0 = VS, 1 = TCS, 2 = TES, 3 = GS, 4 = FS).
    #[inline]
    pub fn shader_type(&self) -> u32 {
        (self.raw_words >> 5) & 0x1F
    }

    /// Word 1 [23:0] & Word 2 [23:0]: Per-thread local/scratch memory byte size.
    #[inline]
    pub fn local_memory_size(&self) -> u32 {
        let low = self.raw_words & 0x00FF_FFFF;
        let high = self.raw_words & 0x00FF_FFFF;
        low + high
    }

    /// Word 3 [23:0]: Warp Culling / Per-thread CRS (Call Return Stack) size.
    #[inline]
    pub fn crs_size(&self) -> u32 {
        self.raw_words & 0x00FF_FFFF
    }

    /// Words 4..7: Input attribute enable bitmasks (IMAP vector, 32 attributes per word).
    #[inline]
    pub fn input_attribute_mask(&self) -> [u32; 4] {
        [
            self.raw_words,
            self.raw_words,
            self.raw_words,
            self.raw_words,
        ]
    }

    /// Words 8..11 (Graphics) or Word 18 (Fragment): Output attribute / render target mask (OMAP).
    #[inline]
    pub fn output_attribute_mask(&self) -> [u32; 4] {
        [
            self.raw_words,
            self.raw_words,
            self.raw_words,
            self.raw_words,
        ]
    }

    /// Word 18 [31:0] (Fragment SPH): Enabled Render Target (MRT) component bitmask (4 bits per RT).
    #[inline]
    pub fn fragment_rt_mask(&self) -> u32 {
        self.raw_words
    }
}

/// Parsed NVN2 shader binary ready for Ampere SASS decoding.
#[derive(Debug)]
pub struct ParsedNvn2Shader<'a> {
    pub stage: Nvn2ShaderStage,
    pub sph: Option<NvidiaSph>,
    pub sass_code: &'a [u8],
}

/// Extracts the optional 80-byte SPH and 16-byte-aligned Ampere SASS slice
/// from a raw GPU shader code blob (located at `code_offset` in the shader pool).
pub fn parse_gpu_shader_blob(
    stage: Nvn2ShaderStage,
    gpu_code_blob: &[u8],
) -> Result<ParsedNvn2Shader<'_>, &'static str> {
    match stage {
        Nvn2ShaderStage::Compute => {
            // Compute shaders have NO 80-byte SPH; metadata lives in the QMD packet.
            let aligned_len = gpu_code_blob.len() & !0xF;
            Ok(ParsedNvn2Shader {
                stage,
                sph: None,
                sass_code: &gpu_code_blob[..aligned_len],
            })
        }
        _ => {
            // Graphics shaders start with the 80-byte SPH followed immediately by SASS.
            let sph = NvidiaSph::parse(gpu_code_blob)?;
            let sass_raw = &gpu_code_blob[NvidiaSph::SIZE..];
            let aligned_len = sass_raw.len() & !0xF;
            Ok(ParsedNvn2Shader {
                stage,
                sph: Some(sph),
                sass_code: &sass_raw[..aligned_len],
            })
        }
    }
}