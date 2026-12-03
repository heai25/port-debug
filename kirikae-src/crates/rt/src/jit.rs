//! Compiling code the build did not see: modules a game loads while it runs (NROs mapped by ldr:ro).
//!
//! The runtime cannot depend on the recompiler (the recompiler depends on the runtime), so a compiler
//! is plugged in at start-up through [`install`]; recompiled games install the Cranelift one from
//! kirikae-recomp. Without one, or with KIRIKAE_NO_JIT set, that code keeps running on the interpreter.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::abi::GuestFn;

/// A module's code as it was mapped: `bytes` starts at `base` and covers its text and read-only data.
pub struct CodeRegion {
    pub base: u64,
    pub text: Range<u64>,
    pub ro: Range<u64>,
    pub bytes: Vec<u8>,
    /// Distinguishes a module from a later one mapped at the same address.
    pub generation: u64,
}

/// Something that turns guest code into a host function.
pub trait Backend: Send + Sync {
    fn compile(&self, region: &CodeRegion, entry: u64) -> Option<GuestFn>;
    /// The module was unloaded: its code is no longer run, so the backend can drop what it kept for it.
    fn forget(&self, _region: &CodeRegion) {}
}

static BACKEND: OnceLock<Box<dyn Backend>> = OnceLock::new();

/// Plug in a compiler for run-time code. Called once, before the program starts.
pub fn install(backend: Box<dyn Backend>) {
    let _ = BACKEND.set(backend);
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| BACKEND.get().is_some() && std::env::var_os("KIRIKAE_NO_JIT").is_none())
}

/// What the compile threads share with the lookups.
#[derive(Default)]
struct Shared {
    regions: RwLock<Vec<Arc<CodeRegion>>>,
    /// Compiled functions by guest address; `None` marks code the compiler declined (it stays interpreted).
    compiled: RwLock<HashMap<u64, Option<GuestFn>>>,
    /// Addresses waiting for (or being compiled by) a compile thread.
    pending: Mutex<std::collections::HashSet<u64>>,
    functions: std::sync::atomic::AtomicU64,
}

impl Shared {
    fn region(&self, pc: u64) -> Option<Arc<CodeRegion>> {
        self.regions.read().unwrap().iter().find(|r| r.text.contains(&pc)).cloned()
    }

    fn compile(&self, region: &CodeRegion, pc: u64) -> Option<GuestFn> {
        let f = BACKEND.get().and_then(|b| b.compile(region, pc));
        // Publish only if the module is still mapped: an unload (and a new module at the same address)
        // while this was compiling must not get this code.
        let regions = self.regions.read().unwrap();
        if regions.iter().any(|r| r.base == region.base && r.generation == region.generation) {
            if f.is_some() {
                self.functions.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.compiled.write().unwrap().insert(pc, f);
        }
        f
    }
}

const COMPILE_THREADS: usize = 2;

#[derive(Default)]
pub struct State {
    shared: Arc<Shared>,
    queue: OnceLock<Mutex<std::sync::mpsc::Sender<(Arc<CodeRegion>, u64)>>>,
    generation: std::sync::atomic::AtomicU64,
}

fn synchronous() -> bool {
    static SYNC: OnceLock<bool> = OnceLock::new();
    *SYNC.get_or_init(|| std::env::var_os("KIRIKAE_JIT_SYNC").is_some())
}

impl State {
    /// Whether code loaded at run time will be compiled.
    pub fn active(&self) -> bool {
        enabled()
    }

    /// Functions compiled so far.
    pub fn functions(&self) -> u64 {
        self.shared.functions.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// A module was mapped at `base`: `image` holds its bytes from `base`, text ends at `text_end`
    /// and read-only data at `ro_end` (offsets from `base`).
    pub fn add_module(&self, base: u64, image: &[u8], text_end: u64, ro_end: u64) {
        if !enabled() {
            return;
        }
        let generation = self.generation.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let keep = (ro_end as usize).min(image.len());
        let region = CodeRegion { base, text: base..base + text_end, ro: base + text_end..base + ro_end, bytes: image[..keep].to_vec(), generation };
        self.shared.regions.write().unwrap().push(Arc::new(region));
    }

    /// The module at `base` (spanning `size` bytes) was unmapped: forget it and its compiled code.
    pub fn remove_module(&self, base: u64, size: u64) {
        if !enabled() {
            return;
        }
        let gone: Vec<Arc<CodeRegion>> = {
            let mut regions = self.shared.regions.write().unwrap();
            let (gone, keep) = regions.drain(..).partition(|r| r.base == base);
            *regions = keep;
            gone
        };
        self.shared.compiled.write().unwrap().retain(|&pc, _| !(base..base + size).contains(&pc));
        self.shared.pending.lock().unwrap().retain(|&pc| !(base..base + size).contains(&pc));
        if let Some(b) = BACKEND.get() {
            gone.iter().for_each(|r| b.forget(r));
        }
    }

    /// The compiled function at `pc`, if there is one. Never compiles: see [`State::request`].
    pub fn lookup(&self, pc: u64) -> Option<GuestFn> {
        if !enabled() {
            return None;
        }
        self.shared.compiled.read().unwrap().get(&pc).copied().flatten()
    }

    /// `pc` starts code worth compiling (a function the program entered or called, or the head of a
    /// loop the interpreter is running). If it lies in a run-time module and is not compiled yet, it is
    /// handed to a compile thread; the interpreter keeps running it until the compiled code is ready,
    /// so the game never waits for the compiler. With KIRIKAE_JIT_SYNC it is compiled on the spot and
    /// returned.
    pub fn request(&self, pc: u64) -> Option<GuestFn> {
        if !enabled() {
            return None;
        }
        if let Some(&f) = self.shared.compiled.read().unwrap().get(&pc) {
            return f;
        }
        let region = self.shared.region(pc)?;
        if synchronous() {
            let _one = self.shared.pending.lock().unwrap();
            if let Some(&f) = self.shared.compiled.read().unwrap().get(&pc) {
                return f;
            }
            return self.shared.compile(&region, pc);
        }
        if self.shared.pending.lock().unwrap().insert(pc) {
            let _ = self.queue().lock().unwrap().send((region, pc));
        }
        None
    }

    /// Whether `pc` lies in a module loaded at run time.
    pub fn owns(&self, pc: u64) -> bool {
        enabled() && self.shared.regions.read().unwrap().iter().any(|r| r.text.contains(&pc))
    }

    fn queue(&self) -> &Mutex<std::sync::mpsc::Sender<(Arc<CodeRegion>, u64)>> {
        self.queue.get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::channel::<(Arc<CodeRegion>, u64)>();
            let rx = Arc::new(Mutex::new(rx));
            for i in 0..COMPILE_THREADS {
                let (rx, shared) = (rx.clone(), self.shared.clone());
                let _ = std::thread::Builder::new().name(format!("kirikae-jit-{i}")).spawn(move || {
                    loop {
                        let next = rx.lock().unwrap().recv();
                        let Ok((region, pc)) = next else { return };
                        shared.compile(&region, pc);
                        shared.pending.lock().unwrap().remove(&pc);
                    }
                });
            }
            Mutex::new(tx)
        })
    }
}
