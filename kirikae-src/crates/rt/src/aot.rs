//! Modules loaded at run time (NROs through ldr:ro) whose code was compiled ahead of time.
//!
//! A session keeps each NRO it loads in `<exe>-coverage/nro/` (services::ro), with the address it was
//! mapped at; the next build compiles the code that ran from them for that address. The program registers
//! those modules here at start. Their compiled functions sit in the same table as the rest of the program,
//! but they only stand for guest code while the very same module (by build id) is mapped at that address:
//! until it is loaded, after it is unloaded, or when something else took its place, `active` says no and
//! the code runs through the run-time compiler instead.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

struct Module {
    range: std::ops::Range<u64>,
    build_id: String,
    mapped: AtomicBool,
}

static MODULES: OnceLock<Vec<Module>> = OnceLock::new();
/// The lowest address of any registered module: everything below runs without a check.
static LOWEST: AtomicU64 = AtomicU64::new(u64::MAX);

/// Called by the generated `main` before the program starts: (base, size, build id) per module.
pub fn register(list: &[(u64, u64, &str)]) {
    let modules: Vec<Module> = list.iter().map(|&(base, size, id)| Module { range: base..base + size, build_id: id.to_string(), mapped: AtomicBool::new(false) }).collect();
    if let Some(low) = modules.iter().map(|m| m.range.start).min() {
        LOWEST.store(low, Ordering::Relaxed);
    }
    let _ = MODULES.set(modules);
}

/// Whether the compiled function at `pc` may run: always for the program's own modules; for a module
/// compiled ahead of time, only while that module is mapped where it was compiled for.
#[inline]
pub fn usable(pc: u64) -> bool {
    if pc < LOWEST.load(Ordering::Relaxed) {
        return true;
    }
    match MODULES.get().and_then(|m| m.iter().find(|m| m.range.contains(&pc))) {
        Some(m) => m.mapped.load(Ordering::Acquire),
        None => true,
    }
}

/// ldr:ro mapped a module at `base`: its ahead-of-time code is used when it is the one compiled for there.
/// Returns whether it was.
pub fn mapped(base: u64, build_id: &str) -> bool {
    let Some(modules) = MODULES.get() else { return false };
    let mut hit = false;
    for m in modules.iter().filter(|m| m.range.start == base) {
        let ok = m.build_id == build_id;
        m.mapped.store(ok, Ordering::Release);
        hit |= ok;
    }
    hit
}

/// ldr:ro unmapped the module at `base`.
pub fn unmapped(base: u64) {
    if let Some(modules) = MODULES.get() {
        for m in modules.iter().filter(|m| m.range.start == base) {
            m.mapped.store(false, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_runs_only_while_its_module_is_mapped() {
        register(&[(0x6_0000_0000, 0x10_0000, "aa")]);
        assert!(usable(0x800_0000));
        assert!(!usable(0x6_0000_1000));
        assert!(!mapped(0x6_0000_0000, "bb"));
        assert!(!usable(0x6_0000_1000));
        assert!(mapped(0x6_0000_0000, "aa"));
        assert!(usable(0x6_0000_1000));
        assert!(usable(0x6_0010_0000));
        unmapped(0x6_0000_0000);
        assert!(!usable(0x6_0000_1000));
    }
}
