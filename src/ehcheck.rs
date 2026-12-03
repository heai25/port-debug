//! Ground truth for code detection: the functions a module's unwind tables (`.eh_frame`, found through the
//! MOD0 header's `.eh_frame_hdr` search table) describe. Every compiled C/C++ function has an entry with its
//! exact start and length; hand-written assembly may have none.
//!
//! `switchrecomp seedcheck <dump>` scores the extra function starts switchrecomp seeds against it:
//! exact (a real function start), inside (within a real function: a landing pad or a split-off block - still
//! valid code), outside (in no described function: a false detection, or assembly without unwind info), and
//! how many described functions are still not found as entries.

use kirikae_loader::Image;

fn u8_at(m: &Image, a: u64) -> Option<u8> {
    m.memory.get(a.checked_sub(m.base)? as usize).copied()
}

fn u32_at(m: &Image, a: u64) -> Option<u32> {
    let o = a.checked_sub(m.base)? as usize;
    Some(u32::from_le_bytes(m.memory.get(o..o + 4)?.try_into().ok()?))
}

fn u64_at(m: &Image, a: u64) -> Option<u64> {
    let o = a.checked_sub(m.base)? as usize;
    Some(u64::from_le_bytes(m.memory.get(o..o + 8)?.try_into().ok()?))
}

/// A DWARF pointer-encoded value at `at` (`hdr` for datarel): the value and its size.
fn encoded(m: &Image, enc: u8, at: u64, hdr: u64) -> Option<(u64, u64)> {
    let (raw, size) = match enc & 0x0f {
        0x00 => (u64_at(m, at)?, 8),
        0x03 => (u32_at(m, at)? as u64, 4),
        0x0b => (u32_at(m, at)? as i32 as i64 as u64, 4),
        0x04 | 0x0c => (u64_at(m, at)?, 8),
        _ => return None,
    };
    let v = match enc & 0x70 {
        0x00 => raw,
        0x10 => at.wrapping_add(raw),
        0x30 => hdr.wrapping_add(raw),
        _ => return None,
    };
    Some((v, size))
}

/// The functions (start, end) a module's unwind tables describe, sorted; empty when it has none.
pub fn functions(m: &Image) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let Some(mod0_off) = u32_at(m, m.base + 4) else { return out };
    let mod0 = m.base + mod0_off as u64;
    if u32_at(m, mod0) != Some(u32::from_le_bytes(*b"MOD0")) {
        return out;
    }
    let rel = |k: u64| u32_at(m, mod0 + k).map(|v| mod0.wrapping_add(v as i32 as i64 as u64));
    let (Some(hdr), Some(hdr_end)) = (rel(16), rel(20)) else { return out };
    if hdr_end <= hdr || u8_at(m, hdr) != Some(1) {
        return out;
    }
    let (Some(ptr_enc), Some(count_enc), Some(table_enc)) = (u8_at(m, hdr + 1), u8_at(m, hdr + 2), u8_at(m, hdr + 3)) else {
        return out;
    };
    let Some((_, s1)) = encoded(m, ptr_enc, hdr + 4, hdr) else { return out };
    let Some((count, s2)) = encoded(m, count_enc, hdr + 4 + s1, hdr) else { return out };
    let mut at = hdr + 4 + s1 + s2;
    for _ in 0..count.min(4_000_000) {
        let Some((start, a)) = encoded(m, table_enc, at, hdr) else { break };
        let Some((fde, b)) = encoded(m, table_enc, at + a, hdr) else { break };
        at += a + b;
        // FDE: length, CIE pointer, pc_begin, pc_range. clang emits pc_begin as pcrel sdata4 (range 4 bytes);
        // check that against the table's start, else try 8-byte absolute pointers.
        let pc4 = u32_at(m, fde + 8).map(|v| (fde + 8).wrapping_add(v as i32 as i64 as u64));
        let len = if pc4 == Some(start) {
            u32_at(m, fde + 12).map(u64::from)
        } else if u64_at(m, fde + 8) == Some(start) {
            u64_at(m, fde + 16)
        } else {
            None
        };
        if let Some(len) = len
            && len > 0
            && m.text.contains(&start)
        {
            out.push((start, start + len));
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

#[derive(Default)]
pub struct Score {
    pub described: usize,
    pub seeds: usize,
    pub exact: usize,
    pub inside: usize,
    pub outside: usize,
    pub missed: usize,
}

/// Scores `seeds` (extra function starts) and `entries` (all function starts after seeding) against the unwind
/// tables of every module. Seeds in modules without unwind tables are not scored.
pub fn score(images: &[&Image], seeds: &[u64], entries: &[u64]) -> Score {
    let mut s = Score::default();
    let mut all: Vec<(u64, u64)> = Vec::new();
    let mut described_text: Vec<std::ops::Range<u64>> = Vec::new();
    for m in images {
        let f = functions(m);
        if !f.is_empty() {
            described_text.push(m.text.clone());
        }
        all.extend(f);
    }
    all.sort_unstable();
    s.described = all.len();
    let in_described = |a: u64| described_text.iter().any(|r| r.contains(&a));
    let find = |a: u64| -> Option<(u64, u64)> {
        let i = all.partition_point(|f| f.0 <= a).checked_sub(1)?;
        (a < all[i].1).then_some(all[i])
    };
    for &a in seeds {
        if !in_described(a) {
            continue;
        }
        s.seeds += 1;
        match find(a) {
            Some((st, _)) if st == a => s.exact += 1,
            Some(_) => s.inside += 1,
            None => s.outside += 1,
        }
    }
    let set: std::collections::HashSet<u64> = entries.iter().copied().collect();
    s.missed = all.iter().filter(|f| !set.contains(&f.0)).count();
    s
}
