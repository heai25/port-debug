/// NVIDIA GPFIFO command segment entry submitted to nvn2QueueSubmitCommands.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct GpFifoEntry(pub u64);

impl GpFifoEntry {
    /// 40-bit GPU virtual address of the pushbuffer command words.
    #[inline]
    pub fn gpu_address(self) -> u64 {
        self.0 & 0x0000_00FF_FFFF_FFFC
    }

    /// Number of 32-bit command words in this segment.
    #[inline]
    pub fn word_count(self) -> usize {
        ((self.0 >> 42) & 0x001F_FFFF) as usize
    }
}

/// Decoded 32-bit NVIDIA GPU pushbuffer method header.
#[derive(Clone, Copy, Debug)]
pub struct MethodHeader {
    pub sec_op: u8,
    pub subchannel: u8,
    pub method: u16,
    pub count_or_imm: u16,
}

impl MethodHeader {
    #[inline]
    pub fn decode(raw: u32) -> Self {
        Self {
            method: (raw & 0x1FFF) as u16,
            subchannel: ((raw >> 13) & 0x7) as u8,
            count_or_imm: ((raw >> 16) & 0x1FFF) as u16,
            sec_op: ((raw >> 29) & 0x7) as u8,
        }
    }
}

/// Core hardware methods across Ampere 3D (Subchannel 0) and Compute (Subchannel 1).
pub mod hw_method {
    // --- 3D Graphics Class (Subchannel 0) ---
    pub const SET_PIPELINE_SHADER_BASE: u16 = 0x0800; // + stage * 0x10 (ProgramOffset at +1)
    pub const DRAW_VERTEX_ARRAY_BEGIN_END: u16 = 0x0586; // Trigger non-indexed draw
    pub const DRAW_VERTEX_ARRAY_COUNT: u16 = 0x058E;
    pub const DRAW_INDEX_BUFFER_ADDR_HI: u16 = 0x05F2;
    pub const DRAW_INDEX_BUFFER_COUNT: u16 = 0x05F8; // Trigger indexed draw
    pub const SET_CONSTANT_BUFFER_SELECTOR_SIZE: u16 = 0x08E0;
    pub const SET_CONSTANT_BUFFER_SELECTOR_ADDR_HI: u16 = 0x08E1;
    pub const BIND_CONSTANT_BUFFER_STAGE_BASE: u16 = 0x0900; // + stage * 0x08

    // --- Compute Class (Subchannel 1) ---
    pub const COMPUTE_SEND_PCAS_A: u16 = 0x00AD; // QMD GPUAddress >> 8
    pub const COMPUTE_SEND_SIGNALING_PCAS2_B: u16 = 0x00AF; // Trigger Compute QMD dispatch
}

/// Minimal GPU state tracker updated while walking pushbuffer method packets.
#[derive(Default, Debug)]
pub struct PushbufferState {
    pub shader_program_offsets: [u32; 6],
    pub cb_selector_size: u32,
    pub cb_selector_addr: u64,
    /// Bound UBO GPUAddresses per [stage 0..5][bank 0..15]
    pub bound_ubos: [[(u64, u32); 16]; 6],
    pub index_buffer_addr: u64,
    pub pending_qmd_addr: u64,
}

impl PushbufferState {
    /// Parses a slice of 32-bit pushbuffer words and dispatches draw/compute events.
    pub fn execute_words<FDraw, FCompute>(
        &mut self,
        words: &[u32],
        mut on_draw: FDraw,
        mut on_compute_qmd: FCompute,
    ) where
        FDraw: FnMut(&PushbufferState, u32, bool),
        FCompute: FnMut(u64),
    {
        let mut ip = 0;
        while ip < words.len() {
            let raw_hdr = words[ip];
            ip += 1;

            if raw_hdr == 0 {
                continue; // NOP padding word
            }

            let hdr = MethodHeader::decode(raw_hdr);

            match hdr.sec_op {
                // SecOp 4: Immediate 13-bit payload encoded inside the header itself
                4 => {
                    self.write_method(
                        hdr.subchannel,
                        hdr.method,
                        hdr.count_or_imm as u32,
                        &mut on_draw,
                        &mut on_compute_qmd,
                    );
                }

                // SecOp 1: Incrementing method register per word
                1 => {
                    let count = hdr.count_or_imm as usize;
                    for i in 0..count {
                        if ip >= words.len() {
                            break;
                        }
                        self.write_method(
                            hdr.subchannel,
                            hdr.method + i as u16,
                            words[ip],
                            &mut on_draw,
                            &mut on_compute_qmd,
                        );
                        ip += 1;
                    }
                }

                // SecOp 3: Non-incrementing (all words write to the exact same method)
                3 => {
                    let count = hdr.count_or_imm as usize;
                    for _ in 0..count {
                        if ip >= words.len() {
                            break;
                        }
                        self.write_method(
                            hdr.subchannel,
                            hdr.method,
                            words[ip],
                            &mut on_draw,
                            &mut on_compute_qmd,
                        );
                        ip += 1;
                    }
                }

                // SecOp 5: Increment-once (word 0 -> method, words 1..N -> method + 1)
                5 => {
                    let count = hdr.count_or_imm as usize;
                    for i in 0..count {
                        if ip >= words.len() {
                            break;
                        }
                        let target_method = if i == 0 { hdr.method } else { hdr.method + 1 };
                        self.write_method(
                            hdr.subchannel,
                            target_method,
                            words[ip],
                            &mut on_draw,
                            &mut on_compute_qmd,
                        );
                        ip += 1;
                    }
                }

                _ => break,
            }
        }
    }

    fn write_method<FDraw, FCompute>(
        &mut self,
        subchannel: u8,
        method: u16,
        data: u32,
        on_draw: &mut FDraw,
        on_compute_qmd: &mut FCompute,
    ) where
        FDraw: FnMut(&PushbufferState, u32, bool),
        FCompute: FnMut(u64),
    {
        match (subchannel, method) {
            // --- Subchannel 0: 3D Graphics Engine ---
            (0, m) if (0x0800..0x0860).contains(&m) => {
                let stage = ((m - 0x0800) / 0x10) as usize;
                let field = (m - 0x0800) % 0x10;
                if field == 1 && stage < 6 {
                    // ProgramOffset inside the shader memory pool
                    self.shader_program_offsets[stage] = data;
                }
            }

            (0, hw_method::SET_CONSTANT_BUFFER_SELECTOR_SIZE) => {
                self.cb_selector_size = data;
            }
            (0, hw_method::SET_CONSTANT_BUFFER_SELECTOR_ADDR_HI) => {
                self.cb_selector_addr = (data as u64) << 32;
            }
            (0, m) if m == hw_method::SET_CONSTANT_BUFFER_SELECTOR_ADDR_HI + 1 => {
                self.cb_selector_addr = (self.cb_selector_addr & 0xFFFF_FFFF_0000_0000) | (data as u64);
            }

            // Bind active Constant Buffer Selector to Stage + Bank
            (0, m) if (0x0900..0x0930).contains(&m) => {
                let stage = ((m - 0x0900) / 0x08) as usize;
                let op = (m - 0x0900) % 0x08;
                if op == 4 && stage < 6 {
                    let bank = ((data >> 4) & 0xF) as usize;
                    let enable = (data & 0x1) != 0;
                    self.bound_ubos[stage][bank] = if enable {
                        (self.cb_selector_addr, self.cb_selector_size)
                    } else {
                        (0, 0)
                    };
                }
            }

            // Non-Indexed Draw Trigger
            (0, hw_method::DRAW_VERTEX_ARRAY_COUNT) => {
                on_draw(self, data, false);
            }

            // Index Buffer Address & Indexed Draw Trigger
            (0, hw_method::DRAW_INDEX_BUFFER_ADDR_HI) => {
                self.index_buffer_addr = (data as u64) << 32;
            }
            (0, m) if m == hw_method::DRAW_INDEX_BUFFER_ADDR_HI + 1 => {
                self.index_buffer_addr = (self.index_buffer_addr & 0xFFFF_FFFF_0000_0000) | (data as u64);
            }
            (0, hw_method::DRAW_INDEX_BUFFER_COUNT) => {
                on_draw(self, data, true);
            }

            // --- Subchannel 1: Compute Engine ---
            (1, hw_method::COMPUTE_SEND_PCAS_A) => {
                // QMD GPUAddress is stored shifted right by 8 bits (256-byte aligned)
                self.pending_qmd_addr = (data as u64) << 8;
            }
            (1, hw_method::COMPUTE_SEND_SIGNALING_PCAS2_B) => {
                on_compute_qmd(self.pending_qmd_addr);
            }

            _ => {}
        }
    }
}
