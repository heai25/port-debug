//! Extra function entry points for Kirikae, so more of a game runs as native code from the first build.
//!
//! Kirikae starts from each module's entry point and every code pointer in its relocations, follows calls, branches
//! and jump tables, and compiles what it reaches. What it cannot see (code reached only through pointers computed at
//! run time) runs in the interpreter until a play profile names it. This module adds two kinds of static seeds first:
//!
//! * exported function symbols (a module's dynamic symbol table names functions nothing else may point at);
//! * function prologues in the gaps Kirikae did not reach: `stp ..., [sp, #-n]!`, `sub sp, sp, #n`, `paciasp` or
//!   `bti c`, standing right after the end of other code (a return, an unconditional branch, or padding).
//!
//! Only unreached code is seeded, so the functions Kirikae already found are compiled exactly as before. A wrong
//! guess costs a little compile time for code that never runs; it cannot change what reached code does, because any
//! address may be an entry in Kirikae's design (the play profile adds entries the same way).

use std::path::Path;

use kirikae_a64::{lift, Control};
use kirikae_loader::{dynamic, Executable, Image};
use kirikae_recomp::discover::{build_function, find_entries, CodeSpace};
use kirikae_recomp::project;

const HEADER: &str = "# kirikae: switchrecomp seeds (play profile + exported symbols + prologues in unreached code)\n";

#[derive(Default, Debug, Clone)]
pub struct Analysis {
    /// instructions in all modules' .text
    pub total: u64,
    /// instructions reachable from Kirikae's own seeds (and the play profile)
    pub reachable_before: u64,
    /// instructions reachable once the extra seeds are added
    pub reachable_after: u64,
    pub functions_before: usize,
    pub functions_after: usize,
    /// exported function symbols that were not already entries
    pub from_symbols: usize,
    /// prologues found in unreached code
    pub from_prologues: usize,
    /// exact function starts from the modules' unwind tables (.eh_frame) that were not already entries
    pub from_unwind: usize,
    /// heuristic guesses dropped because they fall outside every function the unwind tables describe and do not
    /// open with a frame set-up (data, padding or the middle of nothing)
    pub rejected: usize,
    /// function addresses the reached code computes itself (ADRP+ADD / ADR: callbacks, thread entries, vtables
    /// built in code)
    pub from_pointers: usize,
    /// unreached alignment padding between functions (zero and nop words): not code, so left out of the
    /// "of code" percentage
    pub padding: u64,
    /// every function start after seeding (Kirikae's entries plus the extra seeds), sorted
    pub entries_after: Vec<u64>,
    /// every extra address, sorted (play profile addresses not included)
    pub extra: Vec<u64>,
}

impl Analysis {
    pub fn pct(n: u64, total: u64) -> f64 {
        100.0 * n as f64 / total.max(1) as f64
    }

    /// Instructions of real code: .text without the unreached padding between functions.
    pub fn code_total(&self) -> u64 {
        self.total.saturating_sub(self.padding).max(self.reachable_after)
    }
}

/// `SWITCHRECOMP_SEEDS_LEGACY=1`: the detection as it was before landing pads, padding starts, computed
/// addresses and the extra prologue forms (to measure the difference with `switchrecomp seedcheck`).
fn legacy() -> bool {
    static L: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *L.get_or_init(|| std::env::var_os("SWITCHRECOMP_SEEDS_LEGACY").is_some())
}

/// Does this word open a function? Stack frame set-ups compilers emit first.
pub fn is_prologue(w: u32) -> bool {
    if legacy() {
        return w & 0xFFC0_03E0 == 0xA980_03E0
            || w & 0xFFC0_03E0 == 0x6D80_03E0
            || w & 0xFF80_03FF == 0xD100_03FF
            || w == 0xD503_233F
            || w == 0xD503_237F
            || w & 0xFFE0_0FFF == 0xF800_0FFE
            || w == 0xD503_245F
            || w == 0xD503_24DF;
    }
    w & 0xFFC0_03E0 == 0xA980_03E0 // stp xA, xB, [sp, #-n]!
        || w & 0xFFC0_03E0 == 0x6D80_03E0 // stp dA, dB, [sp, #-n]!
        || w & 0xFF80_03FF == 0xD100_03FF // sub sp, sp, #n
        || w == 0xD503_233F // paciasp
        || w == 0xD503_237F // pacibsp (Switch 2 toolchains sign return addresses with the B key)
        // str xN, [sp, #-n]! of x30 or a callee-saved register (x19..x29); argument registers are spilled
        // mid-function too
        || (w & 0xFFE0_0FE0 == 0xF800_0FE0 && (19..=30).contains(&(w & 31)))
        // str dN, [sp, #-n]! of a callee-saved FP register (d8..d15)
        || (w & 0xFFE0_0FE0 == 0xFC00_0FE0 && (8..=15).contains(&(w & 31)))
        || w & 0xFFC0_03E0 == 0xAD80_03E0 // stp qA, qB, [sp, #-n]!
        || w == 0xD503_245F // bti c
        || w == 0xD503_24DF // bti jc
}

/// Does this word end the code before it, so the next word may start a function?
fn ends_code(w: u32, addr: u64) -> bool {
    if w == 0 || w == 0xD503_201F {
        return true; // zero padding or nop padding
    }
    matches!(lift(addr, w).control(), Control::Return | Control::Jump(_) | Control::JumpIndirect | Control::Undefined)
}

/// Straight-line scan from `addr`: valid instructions until a return, branch or indirect jump within 256 words,
/// with no undefined words and no zero words on the way (data islands and literal pools fail this).
fn reads_as_function(m: &Image, addr: u64) -> bool {
    for j in 0..1024u64 {
        let at = addr + 4 * j;
        let Some(w) = m.word(at) else { return false };
        if !is_allocated_encoding(w) {
            return false;
        }
        match lift(at, w).control() {
            Control::Return | Control::Jump(_) | Control::JumpIndirect => return true,
            // instructions the static lifter leaves to the runtime still read as code
            _ => {}
        }
    }
    false
}

/// The unreached run starting at word `k` of image `i` is code: every word is a valid, defined instruction until
/// the run reaches covered code or a terminator (within 4096 words), with at least two words in it.
fn run_into_reached(cov: &Covered, i: usize, k: usize) -> bool {
    let m = cov.images[i];
    let words = ((m.text.end - m.text.start) / 4) as usize;
    let mut n = 0;
    for j in k..words.min(k + 4096) {
        if cov.get(i, j) {
            return n >= 2;
        }
        let at = m.text.start + 4 * j as u64;
        let Some(w) = m.word(at) else { return false };
        if !is_allocated_encoding(w) {
            return false;
        }
        let c = lift(at, w).control();
        if c == Control::Undefined {
            return false;
        }
        n += 1;
        if matches!(c, Control::Return | Control::Jump(_) | Control::JumpIndirect) {
            return n >= 2;
        }
    }
    false
}

/// `at` is padding (zero or nop); walking back over at most 3 more padding words (16-byte alignment) reaches a
/// word that ends code: a return or unconditional branch, so the padding sits between two functions.
fn padding_follows_code(m: &Image, at: u64) -> bool {
    let mut a = at;
    for _ in 0..4 {
        if a < m.text.start + 4 {
            return a == m.text.start;
        }
        a -= 4;
        let Some(w) = m.word(a) else { return false };
        if w == 0 || w == 0xD503_201F {
            continue;
        }
        return matches!(lift(a, w).control(), Control::Return | Control::Jump(_) | Control::JumpIndirect);
    }
    false
}

/// The code address an `ADRP xd, page` at `addr` builds with the `ADD xd, xd, #off` within the next 4 words, or
/// an `ADR xd, label`; None for anything else.
fn computed_address(m: &Image, addr: u64, w: u32) -> Option<u64> {
    let imm21 = |w: u32| -> i64 {
        let v = ((((w >> 5) & 0x7_FFFF) << 2) | ((w >> 29) & 3)) as i64;
        (v << 43) >> 43
    };
    if w & 0x9F00_0000 == 0x1000_0000 {
        // ADR
        return Some(addr.wrapping_add(imm21(w) as u64));
    }
    if w & 0x9F00_0000 != 0x9000_0000 {
        return None;
    }
    let rd = w & 31;
    let page = (addr & !0xFFF).wrapping_add((imm21(w) << 12) as u64);
    for j in 1..=4u64 {
        let w2 = m.word(addr + 4 * j)?;
        // ADD (immediate), 64-bit: sf=1 op=0 S=0 100010 sh imm12 Rn Rd
        if w2 & 0xFF80_0000 == 0x9100_0000 && (w2 >> 5) & 31 == rd {
            let imm = ((w2 >> 10) & 0xFFF) as u64;
            let imm = if w2 & (1 << 22) != 0 { imm << 12 } else { imm };
            return Some(page.wrapping_add(imm));
        }
        // the register is overwritten or used as a base for a load first: a data address
        if w2 & 31 == rd || lift(addr + 4 * j, w2).control() != Control::Fallthrough {
            return None;
        }
    }
    None
}

/// Function starts whose address reached code computes (ADRP+ADD or ADR) and nothing calls directly: callbacks,
/// thread entry points, `std::function` targets, vtables filled in by code. A target counts only where a function
/// can start: a frame set-up, or code right after the end of other code or padding, that reads as a function.
fn pointer_seeds(cov: &mut Covered, space: &CodeSpace, entries: &std::collections::BTreeSet<u64>) -> Vec<u64> {
    let mut targets = Vec::new();
    for i in 0..cov.images.len() {
        let m = cov.images[i];
        let words = ((m.text.end - m.text.start) / 4) as usize;
        for k in 0..words {
            // only reached code: its address computations are real, unlike bytes in a data island
            if !cov.get(i, k) {
                continue;
            }
            let addr = m.text.start + 4 * k as u64;
            let Some(w) = m.word(addr) else { continue };
            if let Some(t) = computed_address(m, addr, w) {
                targets.push(t);
            }
        }
    }
    targets.sort_unstable();
    targets.dedup();
    let mut found = Vec::new();
    for t in targets {
        if t % 4 != 0 || entries.contains(&t) || !space.is_code(t) {
            continue;
        }
        let Some((i, k)) = cov.slot(t) else { continue };
        if cov.get(i, k) {
            continue;
        }
        let m = cov.images[i];
        let Some(w) = m.word(t) else { continue };
        let starts = is_prologue(w) || t == m.text.start || m.word(t - 4).is_some_and(|p| ends_code(p, t - 4));
        if !starts || !reads_as_function(m, t) {
            continue;
        }
        found.push(t);
        let f = build_function(space, t, entries);
        for b in &f.blocks {
            for j in 0..b.insns.len() as u64 {
                cov.set(b.start + 4 * j);
            }
        }
    }
    found
}

/// A64 top-level encoding groups (bits 28:25): 0000 is reserved (UDF and data), 0001 and 0011 are unallocated.
fn is_allocated_encoding(w: u32) -> bool {
    w != 0 && !matches!((w >> 25) & 0xf, 0b0000 | 0b0001 | 0b0011)
}

/// Covered-instruction bitmaps, one per module, in CodeSpace order (sorted by base)
struct Covered<'a> {
    images: Vec<&'a Image>,
    bits: Vec<Vec<u64>>,
}

impl<'a> Covered<'a> {
    fn new(exe: &'a Executable) -> Covered<'a> {
        let mut images: Vec<&Image> = exe.modules.iter().map(|m| &m.image).collect();
        images.sort_by_key(|i| i.base);
        let bits = images.iter().map(|m| vec![0u64; ((m.text.end - m.text.start) / 4).div_ceil(64) as usize]).collect();
        Covered { images, bits }
    }

    fn slot(&self, addr: u64) -> Option<(usize, usize)> {
        let i = self.images.partition_point(|m| m.base <= addr).checked_sub(1)?;
        let m = self.images[i];
        m.text.contains(&addr).then(|| (i, ((addr - m.text.start) / 4) as usize))
    }

    fn set(&mut self, addr: u64) {
        if let Some((i, k)) = self.slot(addr) {
            self.bits[i][k / 64] |= 1 << (k % 64);
        }
    }

    fn get(&self, i: usize, k: usize) -> bool {
        self.bits[i][k / 64] & (1 << (k % 64)) != 0
    }
}

/// Marks every instruction of every function Kirikae would compile, lifting the functions on all cores
fn cover<'a>(exe: &'a Executable, space: &CodeSpace, entries: &std::collections::BTreeSet<u64>) -> Covered<'a> {
    let mut cov = Covered::new(exe);
    let list: Vec<u64> = entries.iter().copied().collect();
    cover_more(&mut cov, space, &list, entries);
    cov
}

/// Adds the instructions of the functions starting at `list` (more entries only ever add coverage: code a new
/// entry splits off is covered by that entry's own function).
fn cover_more(cov: &mut Covered, space: &CodeSpace, list: &[u64], entries: &std::collections::BTreeSet<u64>) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).max(1);
    let chunk = list.len().div_ceil(threads).max(1);
    let spans: Vec<Vec<(u64, usize)>> = std::thread::scope(|s| {
        let handles: Vec<_> = list
            .chunks(chunk)
            .map(|part| {
                s.spawn(move || {
                    let mut out = Vec::new();
                    for &e in part {
                        let f = build_function(space, e, entries);
                        for b in &f.blocks {
                            out.push((b.start, b.insns.len()));
                        }
                    }
                    out
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
    });
    for (start, n) in spans.into_iter().flatten() {
        for j in 0..n as u64 {
            cov.set(start + 4 * j);
        }
    }
}

/// Works out the extra seeds for a game. `profile` holds the play-profile addresses already chosen as roots.
pub fn analyse(exe: &Executable, profile: &[u64], heuristics: bool) -> Analysis {
    let space = CodeSpace::new(exe.modules.iter().map(|m| &m.image).collect());
    let mut roots = project::seeds(exe);
    roots.extend_from_slice(profile);
    let total = space.words();
    let (entries, reachable_before) = find_entries(&space, &roots);
    let mut a = Analysis { total, reachable_before, reachable_after: reachable_before, functions_before: entries.len(), functions_after: entries.len(), ..Default::default() };
    if !heuristics {
        return a;
    }

    let mut extra: Vec<u64> = Vec::new();
    for m in &exe.modules {
        for (addr, _) in dynamic::function_symbols(&m.image) {
            if space.is_code(addr) && !entries.contains(&addr) {
                extra.push(addr);
            }
        }
    }
    extra.sort_unstable();
    extra.dedup();
    a.from_symbols = extra.len();
    let symbols: std::collections::HashSet<u64> = extra.iter().copied().collect();

    // Exact function starts from the unwind tables: every compiled C/C++ function has an .eh_frame entry, so
    // these need no guessing (and the guesses below only have the gaps left to cover).
    let mut described: Vec<(u64, u64)> = Vec::new();
    let mut described_text: Vec<std::ops::Range<u64>> = Vec::new();
    if !legacy() {
        for m in &exe.modules {
            let f = crate::ehcheck::functions(&m.image);
            if !f.is_empty() {
                described_text.push(m.image.text.clone());
            }
            described.extend(f);
        }
        described.sort_unstable();
        for &(start, _) in &described {
            if space.is_code(start) && !entries.contains(&start) && !symbols.contains(&start) {
                extra.push(start);
                a.from_unwind += 1;
            }
        }
        extra.sort_unstable();
        extra.dedup();
    }
    let trusted: std::collections::HashSet<u64> = extra.iter().copied().collect();

    // Seeds reveal more code, whose ends reveal more function starts: repeat until nothing new turns up.
    let mut current = entries.clone();
    if !extra.is_empty() {
        let mut r = roots.clone();
        r.extend_from_slice(&extra);
        current = find_entries(&space, &r).0;
    }
    let mut found_total = 0usize;
    let mut cov = cover(exe, &space, &current);
    for round in 0..32 {
        let mut found = boundary_seeds(&mut cov, &space, &current);
        let pointers: Vec<u64> = if legacy() {
            Vec::new()
        } else {
            pointer_seeds(&mut cov, &space, &current).into_iter().filter(|e| !current.contains(e)).collect()
        };
        a.from_pointers += pointers.len();
        found.extend(pointers);
        found.sort_unstable();
        found.dedup();
        let fresh: Vec<u64> = found.into_iter().filter(|e| !current.contains(e)).collect();
        if std::env::var_os("SWITCHRECOMP_SEED_TRACE").is_some() {
            eprintln!("switchrecomp: seed round {round}: {} new function starts", fresh.len());
        }
        if fresh.is_empty() {
            break;
        }
        found_total += fresh.len();
        let last = fresh.len() < 64; // the tail of the fixpoint: take these and stop
        extra.extend(fresh);
        if last {
            break;
        }
        let mut r = roots.clone();
        r.extend_from_slice(&extra);
        let next = find_entries(&space, &r).0;
        let added: Vec<u64> = next.difference(&current).copied().collect();
        cover_more(&mut cov, &space, &added, &next);
        current = next;
    }
    a.from_prologues = found_total.saturating_sub(a.from_pointers);
    // unreached zero / nop words: padding between functions, not code
    for i in 0..cov.images.len() {
        let m = cov.images[i];
        let words = ((m.text.end - m.text.start) / 4) as usize;
        for k in 0..words {
            if !cov.get(i, k) && m.word(m.text.start + 4 * k as u64).is_some_and(|w| w == 0 || w == 0xD503_201F) {
                a.padding += 1;
            }
        }
    }
    extra.sort_unstable();
    extra.dedup();
    extra.retain(|e| !entries.contains(e));
    // In a module whose unwind tables describe its functions, a guess outside all of them is only kept when it
    // opens with a frame set-up (assembly without unwind info); anything else there is data or padding.
    if !described.is_empty() {
        let inside = |a: u64| {
            let i = described.partition_point(|f| f.0 <= a);
            i > 0 && a < described[i - 1].1
        };
        let before = extra.len();
        extra.retain(|&e| {
            trusted.contains(&e)
                || !described_text.iter().any(|r| r.contains(&e))
                || inside(e)
                || space.word(e).is_some_and(is_prologue)
        });
        a.rejected = before - extra.len();
    }

    if !extra.is_empty() {
        roots.extend_from_slice(&extra);
        let (after, reach) = find_entries(&space, &roots);
        a.functions_after = after.len();
        a.reachable_after = reach;
        a.entries_after = after.into_iter().collect();
    } else {
        a.entries_after = entries.iter().copied().collect();
    }
    a.extra = extra;
    a
}

/// Adds outside seeds (functions Ghidra or arm_find.py found) to an analysis, keeping the rule above: only starts
/// in code that nothing reaches yet, so functions already found compile exactly as before. Returns how many.
pub fn add_outside(exe: &Executable, profile: &[u64], a: &mut Analysis, candidates: &[u64]) -> usize {
    let space = CodeSpace::new(exe.modules.iter().map(|m| &m.image).collect());
    let mut roots = project::seeds(exe);
    roots.extend_from_slice(profile);
    roots.extend_from_slice(&a.extra);
    let (entries, _) = find_entries(&space, &roots);
    let mut cov = cover(exe, &space, &entries);
    let mut added = Vec::new();
    for &t in candidates {
        if t % 4 != 0 || entries.contains(&t) || !space.is_code(t) {
            continue;
        }
        let Some((i, k)) = cov.slot(t) else { continue };
        if cov.get(i, k) {
            continue; // inside code Kirikae already compiles
        }
        added.push(t);
        let f = build_function(&space, t, &entries);
        for b in &f.blocks {
            for j in 0..b.insns.len() as u64 {
                cov.set(b.start + 4 * j);
            }
        }
    }
    if added.is_empty() {
        return 0;
    }
    a.extra.extend_from_slice(&added);
    a.extra.sort_unstable();
    a.extra.dedup();
    roots.extend_from_slice(&added);
    let (after, reach) = find_entries(&space, &roots);
    a.functions_after = after.len();
    a.reachable_after = reach;
    a.entries_after = after.into_iter().collect();
    added.len()
}

/// Function starts at the edges of the code `entries` reach: frame set-ups after a terminator or padding, and
/// leaf functions right after the end of reached code.
///
/// Scans each module front to back and marks each new function's own instructions as it goes, so a run of
/// back-to-back unreached functions is picked up in one pass instead of one function per round.
fn boundary_seeds(cov: &mut Covered, space: &CodeSpace, entries: &std::collections::BTreeSet<u64>) -> Vec<u64> {
    let mut found = Vec::new();
    for i in 0..cov.images.len() {
        let m = cov.images[i];
        let words = ((m.text.end - m.text.start) / 4) as usize;
        for k in 0..words {
            if cov.get(i, k) {
                continue;
            }
            let addr = m.text.start + 4 * k as u64;
            let Some(w) = m.word(addr) else { continue };
            if w == 0 || w == 0xD503_201F {
                continue;
            }
            let prev = if k == 0 { None } else { m.word(addr - 4) };
            let seed = if is_prologue(w) {
                // a frame set-up at the start of .text, or after padding / a terminator
                (k == 0 || prev.is_some_and(|p| ends_code(p, addr - 4))) && lift(addr, w).control() != Control::Undefined
            } else {
                // a leaf function (no frame set-up) right after the end of reached code
                let after_reached = k > 0
                    && cov.get(i, k - 1)
                    && prev.is_some_and(|p| matches!(lift(addr - 4, p).control(), Control::Return | Control::Jump(_) | Control::JumpIndirect));
                // or right after alignment padding: compilers pad function starts to 16 bytes with nops or zeros,
                // so code starting on a 16-byte boundary just past padding that itself follows the end of code
                let after_padding = addr % 16 == 0 && prev.is_some_and(|p| p == 0 || p == 0xD503_201F) && padding_follows_code(m, addr - 4);
                // C++ exception landing pads and cleanup blocks sit right after reached code, are entered only by
                // the unwinder, and end in a call to the unwinder rather than a return: accept a run after reached
                // code whose every word decodes until it runs back into reached code
                if legacy() {
                    after_reached && reads_as_function(m, addr)
                } else {
                    (after_reached || after_padding) && (reads_as_function(m, addr) || (after_reached && run_into_reached(cov, i, k)))
                }
            };
            if !seed {
                continue;
            }
            found.push(addr);
            let f = build_function(space, addr, entries);
            for b in &f.blocks {
                for j in 0..b.insns.len() as u64 {
                    cov.set(b.start + 4 * j);
                }
            }
        }
    }
    found
}

/// What happens to each instruction of the code Kirikae compiles: native, through a runtime helper (SIMD or LSE
/// atomics), or missing (no backend implements it). Counted per distinct instruction word and module.
#[derive(Default)]
pub struct Census {
    pub native: u64,
    pub helper: u64,
    pub missing: u64,
    /// (kind "helper" | "missing", word) -> (count, module name, first address)
    pub words: std::collections::HashMap<(&'static str, u32), (u64, String, u64)>,
    /// (module name, native, helper, missing)
    pub modules: Vec<(String, u64, u64, u64)>,
}

pub fn census(exe: &Executable, entries: &[u64]) -> Census {
    let space = CodeSpace::new(exe.modules.iter().map(|m| &m.image).collect());
    let set: std::collections::BTreeSet<u64> = entries.iter().copied().collect();
    let cov = cover(exe, &space, &set);
    let mut c = Census::default();
    for i in 0..cov.images.len() {
        let m = cov.images[i];
        let name = exe.modules.iter().find(|x| x.image.base == m.base).map_or_else(|| format!("{:#x}", m.base), |x| x.name.clone());
        let (mut n, mut h, mut x) = (0u64, 0u64, 0u64);
        let words = ((m.text.end - m.text.start) / 4) as usize;
        for k in 0..words {
            if !cov.get(i, k) {
                continue;
            }
            let addr = m.text.start + 4 * k as u64;
            let Some(w) = m.word(addr) else { continue };
            let insn = lift(addr, w);
            let kind = if insn.stmts.iter().any(|s| matches!(s, kirikae_a64::Stmt::Undefined(_))) {
                x += 1;
                "missing"
            } else if insn.stmts.iter().any(|s| match s {
                kirikae_a64::Stmt::Simd(_) => true,
                // LSE atomics the Cranelift backend lowers to host atomics are native code
                kirikae_a64::Stmt::Atomic(w) => !kirikae_a64::lift::is_lse_native(*w),
                _ => false,
            }) {
                h += 1;
                "helper"
            } else {
                n += 1;
                continue;
            };
            let e = c.words.entry((kind, w)).or_insert_with(|| (0, name.clone(), addr));
            e.0 += 1;
        }
        c.native += n;
        c.helper += h;
        c.missing += x;
        c.modules.push((name, n, h, x));
    }
    c
}

/// Writes a Kirikae profile holding the play-profile addresses and the extra seeds
pub fn write_profile(path: &Path, profile: &[u64], extra: &[u64]) -> Result<(), String> {
    let mut all: Vec<u64> = profile.iter().chain(extra).copied().collect();
    all.sort_unstable();
    all.dedup();
    let mut text = String::with_capacity(HEADER.len() + all.len() * 10);
    text.push_str(HEADER);
    for a in all {
        text.push_str(&format!("{a:x}\n"));
    }
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    // the guest tag is rewritten by Kirikae for this dump; a stale one from another dump would refuse the build
    let _ = std::fs::remove_file(project::guest_tag_path(path));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kirikae_loader::package::{from_source, Source};

    #[test]
    fn prologues() {
        assert!(is_prologue(0xA9BF_7BFD)); // stp x29, x30, [sp, #-16]!
        assert!(is_prologue(0xA9BA_7BFD)); // stp x29, x30, [sp, #-96]!
        assert!(is_prologue(0xD101_03FF)); // sub sp, sp, #0x40
        assert!(is_prologue(0xD503_233F)); // paciasp
        assert!(is_prologue(0xD503_237F)); // pacibsp
        assert!(is_prologue(0xF81F_0FFE)); // str x30, [sp, #-16]!
        assert!(!is_prologue(0xF81F_0FE0)); // str x0, [sp, #-16]! (not the link register)
        assert!(is_prologue(0xF81F_0FF3)); // str x19, [sp, #-16]!
        assert!(is_prologue(0xADBF_07E0)); // stp q0, q1, [sp, #-32]!
        assert!(!is_prologue(0xFC1F_0FE0)); // str d0, [sp, #-16]! (argument register)
        assert!(!is_prologue(0xD65F_03C0)); // ret
        assert!(!is_prologue(0xA9017BFD)); // stp x29, x30, [sp, #16] (no writeback: mid-function)
        assert!(!is_prologue(0xD100_0400)); // sub x0, x0, #1
    }

    #[test]
    fn terminators() {
        assert!(ends_code(0xD65F_03C0, 0x1000)); // ret
        assert!(ends_code(0x1400_0004, 0x1000)); // b
        assert!(ends_code(0, 0x1000));
        assert!(!ends_code(0x9400_0004, 0x1000)); // bl returns here
        assert!(!ends_code(0x8B01_0000, 0x1000)); // add
    }

    fn exe_of(image: Image) -> Executable {
        Executable {
            entry: image.entry,
            modules: vec![kirikae_loader::Module { name: "main".into(), image }],
            title_id: None,
            main_stack_size: None,
            system_resource_size: 0,
            romfs: None,
            nacp: None,
            title_version: 0,
        }
    }

    fn hello() -> Executable {
        let path = std::env::temp_dir().join(format!("srseeds-hello-{}.nro", std::process::id()));
        std::fs::write(&path, kirikae_testkit::hello_nro()).unwrap();
        let src: Source = kirikae_loader::package::read_source(&path).unwrap();
        let exe = from_source(&src).unwrap();
        let _ = std::fs::remove_file(&path);
        exe
    }

    #[test]
    fn analysis_keeps_what_kirikae_found() {
        let exe = hello();
        let plain = analyse(&exe, &[], false);
        let seeded = analyse(&exe, &[], true);
        assert!(plain.reachable_before > 0);
        assert_eq!(plain.reachable_before, seeded.reachable_before);
        assert!(seeded.reachable_after >= seeded.reachable_before);
        assert!(seeded.functions_after >= seeded.functions_before);
        assert!(seeded.reachable_after <= seeded.total);
    }

    #[test]
    fn unreached_function_is_found() {
        // entry: stp; ldp; ret.  then a function nothing calls: stp; ldp; ret
        let words: [u32; 6] = [0xA9BF_7BFD, 0xA8C1_7BFD, 0xD65F_03C0, 0xA9BF_7BFD, 0xA8C1_7BFD, 0xD65F_03C0];
        let base = 0x0800_0000u64;
        let memory: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let end = base + memory.len() as u64;
        let image = Image { base, memory, text: base..end, ro: end..end, data: end..end, bss: end..end, entry: base };
        let a = analyse(&exe_of(image), &[], true);
        assert_eq!(a.reachable_before, 3);
        assert_eq!(a.extra, vec![base + 12]);
        assert_eq!(a.reachable_after, 6);
        assert_eq!(a.functions_after, 2);
    }

    /// `cargo test write_test_nros -- --ignored` with SR_TESTKIT_OUT set: writes Kirikae's synthetic homebrew programs
    /// as .nro files, to try a whole build without any game files
    #[test]
    #[ignore]
    fn write_test_nros() {
        let out = std::path::PathBuf::from(std::env::var_os("SR_TESTKIT_OUT").expect("set SR_TESTKIT_OUT"));
        std::fs::create_dir_all(&out).unwrap();
        for (name, bytes) in [("hello", kirikae_testkit::hello_nro()), ("threads", kirikae_testkit::threads_nro()), ("parallel-threads", kirikae_testkit::parallel_threads_nro())] {
            std::fs::write(out.join(format!("{name}.nro")), bytes).unwrap();
        }
    }

    #[test]
    fn mid_function_frames_are_not_seeded() {
        // entry: b +8 over an unreached `stp ... !` that follows a non-terminator, then ret
        let words: [u32; 4] = [0x8B01_0000, 0x1400_0002, 0x9100_0400, 0xD65F_03C0];
        let base = 0x0800_0000u64;
        let mut memory: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        // word 2 (unreached, after a `b`) becomes a frame set-up: seeded. Put one after an `add` instead: not seeded
        memory[8..12].copy_from_slice(&0xA9BF_7BFDu32.to_le_bytes());
        let end = base + memory.len() as u64;
        let image = Image { base, memory: memory.clone(), text: base..end, ro: end..end, data: end..end, bss: end..end, entry: base };
        assert_eq!(analyse(&exe_of(image), &[], true).extra, vec![base + 8]);
        // now the unreached frame set-up follows reached straight-line code that is not a terminator
        let words: [u32; 4] = [0x1400_0003, 0x8B01_0000, 0xA9BF_7BFD, 0xD65F_03C0];
        let memory: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let image = Image { base, memory, text: base..end, ro: end..end, data: end..end, bss: end..end, entry: base };
        // the frame set-up itself is not a start; the code after the reached `b` is (a leaf-function start),
        // and it covers the frame set-up
        assert_eq!(analyse(&exe_of(image), &[], true).extra, vec![base + 4]);
    }
}

/// Diagnostic: what the unreached code looks like (`switchrecomp gaps <dump>`).
pub fn gap_report(exe: &Executable, profile: &[u64]) -> String {
    use std::collections::{BTreeMap, HashSet};
    use std::fmt::Write as _;
    let space = CodeSpace::new(exe.modules.iter().map(|m| &m.image).collect());
    let a = analyse(exe, profile, true);
    let mut roots = project::seeds(exe);
    roots.extend_from_slice(profile);
    roots.extend_from_slice(&a.extra);
    let (entries, _) = find_entries(&space, &roots);
    let cov = cover(exe, &space, &entries);

    // raw pointer-looking values anywhere in each module's data (absolute or base-relative)
    let mut data_values: HashSet<u64> = HashSet::new();
    for m in &exe.modules {
        let img = &m.image;
        for at in (0..img.memory.len().saturating_sub(7)).step_by(8) {
            let addr = img.base + at as u64;
            if img.text.contains(&addr) {
                continue;
            }
            let v = u64::from_le_bytes(img.memory[at..at + 8].try_into().unwrap());
            data_values.insert(v);
            data_values.insert(img.base.wrapping_add(v));
        }
    }

    let mut out = String::new();
    let mut total_unreached = 0u64;
    let mut padding = 0u64;
    let mut runs: Vec<(u64, u64, String)> = Vec::new(); // (start, words, module)
    let mut first_class: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut prev_class: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut in_data = 0u64;
    let mut in_data_words = 0u64;
    for (i, img) in cov.images.iter().enumerate() {
        let name = exe.modules.iter().find(|m| m.image.base == img.base).map_or("?", |m| m.name.as_str()).to_string();
        let words = ((img.text.end - img.text.start) / 4) as usize;
        let mut k = 0;
        while k < words {
            if cov.get(i, k) {
                k += 1;
                continue;
            }
            let start = k;
            while k < words && !cov.get(i, k) {
                k += 1;
            }
            // trim padding words from both ends
            let addr_of = |j: usize| img.text.start + 4 * j as u64;
            let mut s = start;
            while s < k && matches!(img.word(addr_of(s)), Some(0) | Some(0xD503_201F)) {
                s += 1;
            }
            let mut e = k;
            while e > s && matches!(img.word(addr_of(e - 1)), Some(0) | Some(0xD503_201F)) {
                e -= 1;
            }
            padding += ((s - start) + (k - e)) as u64;
            if s == e {
                continue;
            }
            let n = (e - s) as u64;
            total_unreached += n;
            let at = addr_of(s);
            let w = img.word(at).unwrap_or(0);
            let class = if is_prologue(w) {
                "prologue".to_string()
            } else {
                match lift(at, w).control() {
                    Control::Undefined => format!("undefined/data ({:02x}xxxxxx)", w >> 24),
                    Control::Return => "ret".into(),
                    Control::Jump(_) => "b".into(),
                    Control::JumpIndirect => "br".into(),
                    _ => format!("other ({:02x}xxxxxx)", w >> 24),
                }
            };
            let ent = first_class.entry(class).or_default();
            ent.0 += 1;
            ent.1 += n;
            let pc = if s == 0 {
                "start of .text".to_string()
            } else {
                let pw = img.word(addr_of(s - 1)).unwrap_or(0);
                let covered = cov.get(i, s - 1);
                let kind = match lift(addr_of(s - 1), pw).control() {
                    Control::Return => "ret",
                    Control::Jump(_) => "b",
                    Control::JumpIndirect => "br",
                    Control::Call(_) => "bl",
                    Control::CallIndirect => "blr",
                    Control::JumpIf(_) => "b.cond/cbz/tbz",
                    Control::Undefined => "undefined/data",
                    Control::Fallthrough => if pw == 0 || pw == 0xD503_201F { "padding" } else { "straight-line" },
                };
                format!("{} {}", if covered { "reached" } else { "unreached" }, kind)
            };
            let ent = prev_class.entry(pc).or_default();
            ent.0 += 1;
            ent.1 += n;
            if data_values.contains(&at) {
                in_data += 1;
                in_data_words += n;
            }
            runs.push((at, n, name.clone()));
        }
    }
    let total = space.words();
    let _ = writeln!(out, "unreached: {} of {} instructions ({:.2}%), {} runs; padding skipped: {}", total_unreached, total, Analysis::pct(total_unreached, total), runs.len(), padding);
    let _ = writeln!(out, "runs whose start address appears as a raw value in data: {in_data} ({in_data_words} insns)");
    let _ = writeln!(out, "\nfirst instruction of each run (runs, insns):");
    let mut v: Vec<_> = first_class.into_iter().collect();
    v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
    for (c, (r, n)) in v.iter().take(20) {
        let _ = writeln!(out, "  {r:>7} {n:>9}  {c}");
    }
    let _ = writeln!(out, "\nwhat precedes each run (runs, insns):");
    let mut v: Vec<_> = prev_class.into_iter().collect();
    v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
    for (c, (r, n)) in v.iter() {
        let _ = writeln!(out, "  {r:>7} {n:>9}  {c}");
    }
    let mut buckets = [0u64; 6];
    let mut bucket_words = [0u64; 6];
    for (_, n, _) in &runs {
        let b = match n { 0..=3 => 0, 4..=15 => 1, 16..=63 => 2, 64..=255 => 3, 256..=4095 => 4, _ => 5 };
        buckets[b] += 1;
        bucket_words[b] += n;
    }
    let _ = writeln!(out, "\nrun sizes:");
    for (label, (r, n)) in ["1-3", "4-15", "16-63", "64-255", "256-4095", "4096+"].iter().zip(buckets.iter().zip(bucket_words)) {
        let _ = writeln!(out, "  {label:>9}: {r:>7} runs {n:>9} insns");
    }
    runs.sort_by(|a, b| b.1.cmp(&a.1));
    let _ = writeln!(out, "\nlargest runs:");
    for (at, n, name) in runs.iter().take(25) {
        let base = exe.modules.iter().find(|m| &m.name == name).map_or(0, |m| m.image.base);
        let words: Vec<String> = (0..6).filter_map(|j| space.word(at + 4 * j)).map(|w| format!("{w:08x}")).collect();
        let _ = writeln!(out, "  {name}+{:#x}  {n} insns  {}", at - base, words.join(" "));
    }
    out
}
