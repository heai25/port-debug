use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{BuiltIn, Decoration, StorageClass, Word};
use std::collections::HashMap;

/// Interpolation qualifier decoded from an Ampere `IPA` instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterpMode {
    Perspective,
    NoPerspective,
    Flat,
}

/// Manages Fragment Shader interpolated inputs (`IPA` -> `Location` / `FragCoord` / `FrontFacing`)
/// and Multi-Render-Target outputs (`RT0..RT7` -> `Location 0..7`) in `rspirv`.
pub struct FragmentIoMap {
    ty_u32: Word,
    ty_f32: Word,
    ty_bool: Word,
    ty_vec4f: Word,
    ty_ptr_in_vec4: Word,
    ty_ptr_out_vec4: Word,

    /// Built-in `gl_FragCoord` (`0x070..0x07C`) & `gl_FrontFacing` (`0x03C`)
    var_frag_coord: Word,
    var_front_facing: Word,

    /// Interpolated varying inputs keyed by `location = (offset - 0x080) / 16`
    pub in_locations: HashMap<u32, Word>,

    /// Fragment render target outputs `RT0..RT7` keyed by `rt_index = 0..7`
    pub rt_outputs: HashMap<u32, Word>,

    /// 32-bit MRT component enable mask from SPH Word 18 (4 bits per RT0..RT7)
    pub sph_rt_mask: u32,
}

impl FragmentIoMap {
    /// Declares `gl_FragCoord`, `gl_FrontFacing`, enabled `Location` inputs from SPH IMAP,
    /// and enabled `RT0..RT7` output `vec4`s from SPH Word 18.
    pub fn new(
        b: &mut Builder,
        ty_u32: Word,
        ty_f32: Word,
        ty_bool: Word,
        ty_vec4f: Word,
        sph_imap: [u32; 4],
        sph_rt_mask: u32,
    ) -> Self {
        let ty_ptr_in_vec4 = b.type_pointer(None, StorageClass::Input, ty_vec4f);
        let ty_ptr_in_bool = b.type_pointer(None, StorageClass::Input, ty_bool);
        let ty_ptr_out_vec4 = b.type_pointer(None, StorageClass::Output, ty_vec4f);

        // 1. Built-in FragCoord & FrontFacing
        let var_frag_coord = b.variable(ty_ptr_in_vec4, None, StorageClass::Input, None);
        b.decorate(
            var_frag_coord,
            Decoration::BuiltIn,
            [Operand::BuiltIn(BuiltIn::FragCoord)],
        );

        let var_front_facing = b.variable(ty_ptr_in_bool, None, StorageClass::Input, None);
        b.decorate(
            var_front_facing,
            Decoration::BuiltIn,
            [Operand::BuiltIn(BuiltIn::FrontFacing)],
        );

        let mut io = Self {
            ty_u32,
            ty_f32,
            ty_bool,
            ty_vec4f,
            ty_ptr_in_vec4,
            ty_ptr_out_vec4,
            var_frag_coord,
            var_front_facing,
            in_locations: HashMap::new(),
            rt_outputs: HashMap::new(),
            sph_rt_mask,
        };

        // 2. Pre-declare generic input locations enabled in SPH IMAP
        for loc in 0..32u32 {
            let attr_slot = 8 + loc; // Generic varyings start at byte offset 0x080
            let word_idx = (attr_slot / 32) as usize;
            let bit_mask = 1u32 << (attr_slot % 32);

            if word_idx < 4 && (sph_imap[word_idx] & bit_mask) != 0 {
                io.get_or_create_in_location(b, loc, InterpMode::Perspective);
            }
        }

        // 3. Pre-declare active MRT outputs RT0..RT7 from SPH Word 18 (4 bits per RT)
        // Fallback to RT0 = RGBA (0xF) if the mask is empty
        let effective_mask = if sph_rt_mask == 0 { 0xF } else { sph_rt_mask };
        io.sph_rt_mask = effective_mask;

        for rt in 0..8u32 {
            let nibble = (effective_mask >> (rt * 4)) & 0xF;
            if nibble != 0 {
                let var = b.variable(ty_ptr_out_vec4, None, StorageClass::Output, None);
                b.decorate(var, Decoration::Location, [Operand::LiteralBit32(rt)]);
                io.rt_outputs.insert(rt, var);
            }
        }

        io
    }

    fn get_or_create_in_location(
        &mut self,
        b: &mut Builder,
        loc: u32,
        interp: InterpMode,
    ) -> Word {
        let mut created = false;
        let var = *self.in_locations.entry(loc).or_insert_with(|| {
            created = true;
            let v = b.variable(self.ty_ptr_in_vec4, None, StorageClass::Input, None);
            b.decorate(v, Decoration::Location, [Operand::LiteralBit32(loc)]);
            v
        });

        // Apply Flat / NoPerspective interpolation decoration if requested by IPA
        if created {
            match interp {
                InterpMode::Flat => b.decorate(var, Decoration::Flat, []),
                InterpMode::NoPerspective => b.decorate(var, Decoration::NoPerspective, []),
                InterpMode::Perspective => {}
            }
        }

        var
    }

    /// Lowers a Fragment Shader Interpolate Attribute (`IPA dst, [attr_offset]`) into a `u32` SSA ID.
    pub fn emit_fragment_ipa(
        &mut self,
        b: &mut Builder,
        attr_offset: u16,
        interp: InterpMode,
    ) -> Result<Word, String> {
        match attr_offset {
            // System built-in: FrontFacing (0x03C -> 0xFFFF_FFFF if true, 0 if false)
            0x03C => {
                let is_front = b
                    .load(self.ty_bool, None, self.var_front_facing, None, [])
                    .map_err(|e| format!("{e:?}"))?;
                let c_true = b.constant_bit32(self.ty_u32, 0xFFFF_FFFF);
                let c_false = b.constant_bit32(self.ty_u32, 0);
                b.select(self.ty_u32, None, is_front, c_true, c_false)
                    .map_err(|e| format!("{e:?}"))
            }

            // System built-in: FragCoord (`0x070` = x, `0x074` = y, `0x078` = z, `0x07C` = 1/w)
            0x070..=0x07F => {
                let comp = ((attr_offset - 0x070) / 4) as u32;
                let coord_vec = b
                    .load(self.ty_vec4f, None, self.var_frag_coord, None, [])
                    .map_err(|e| format!("{e:?}"))?;
                let comp_f32 = b
                    .composite_extract(self.ty_f32, None, coord_vec, [comp])
                    .map_err(|e| format!("{e:?}"))?;
                b.bitcast(self.ty_u32, None, comp_f32)
                    .map_err(|e| format!("{e:?}"))
            }

            // Generic interpolated varying (`0x080..0x27F` -> Location 0..31, component 0..3)
            off if off >= 0x080 => {
                let rel = (off - 0x080) as u32;
                let loc = rel / 16;
                let comp = (rel % 16) / 4;
                let var = self.get_or_create_in_location(b, loc, interp);

                let vec_val = b
                    .load(self.ty_vec4f, None, var, None, [])
                    .map_err(|e| format!("{e:?}"))?;
                let comp_f32 = b
                    .composite_extract(self.ty_f32, None, vec_val, [comp])
                    .map_err(|e| format!("{e:?}"))?;
                b.bitcast(self.ty_u32, None, comp_f32)
                    .map_err(|e| format!("{e:?}"))
            }

            _ => Ok(b.constant_bit32(self.ty_u32, 0)),
        }
    }

    /// Packs consecutive GPRs (`R0, R1, ...`) into active `RT0..RT7` `vec4` outputs on `EXIT`
    /// according to the 4-bit component masks in SPH Word 18 (`sph_rt_mask`).
    pub fn emit_mrt_exit<FLoadF32>(
        &self,
        b: &mut Builder,
        mut load_gpr_f32: FLoadF32,
    ) -> Result<(), String>
    where
        FLoadF32: FnMut(&mut Builder, u8) -> Result<Word, String>,
    {
        let const_zero_f32 = b.constant_bit32(self.ty_f32, 0.0f32.to_bits());
        let mut next_gpr: u8 = 0;

        for rt in 0..8u32 {
            let nibble = (self.sph_rt_mask >> (rt * 4)) & 0xF;
            if nibble == 0 {
                continue;
            }

            let mut comps = [const_zero_f32; 4];
            for c in 0..4u32 {
                if (nibble & (1 << c)) != 0 {
                    comps[c as usize] = load_gpr_f32(b, next_gpr)?;
                    next_gpr = next_gpr.saturating_add(1);
                }
            }

            if let Some(&out_var) = self.rt_outputs.get(&rt) {
                let rt_vec = b
                    .composite_construct(self.ty_vec4f, None, comps)
                    .map_err(|e| format!("{e:?}"))?;
                b.store(out_var, rt_vec, None, [])
                    .map_err(|e| format!("{e:?}"))?;
            }
        }

        Ok(())
    }

    /// Returns all declared Fragment input/output variables for `b.entry_point(...)`.
    pub fn interface_variables(&self) -> Vec<Word> {
        let mut vars = vec![self.var_frag_coord, self.var_front_facing];
        vars.extend(self.in_locations.values().copied());
        vars.extend(self.rt_outputs.values().copied());
        vars
    }
}
