use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Cat {
    Native,
    Interp,
    Svc,
    Ipc,
    Gpu,
    Present,
    Video,
    Unlocked,
    LockWait,
    KernelWait,
    Blocked,
    Sleep,
}

pub const CATS: usize = 12;
pub const NAMES: [&str; CATS] = ["native", "interp", "svc", "ipc", "gpu", "present", "video", "unlocked", "lock wait", "kernel wait", "blocked", "sleep"];
pub const HELD: [Cat; 4] = [Cat::Native, Cat::Interp, Cat::Svc, Cat::Ipc];

pub struct Slots {
    pub name: String,
    pub ns: [AtomicU64; CATS],
    pub simd: AtomicU64,
    pub ops: AtomicU64,
}

static ON: AtomicBool = AtomicBool::new(false);
pub static SVC_NS: [AtomicU64; 0x80] = [const { AtomicU64::new(0) }; 0x80];
pub static SVC_CALLS: [AtomicU64; 0x80] = [const { AtomicU64::new(0) }; 0x80];
pub static LOCK_HANDOFF_NS: AtomicU64 = AtomicU64::new(0);
pub static LOCK_HANDOFFS: AtomicU64 = AtomicU64::new(0);
pub static LOCK_IDLE_NS: AtomicU64 = AtomicU64::new(0);

pub fn lock_free(d: std::time::Duration, waiting: bool) {
    let ns = d.as_nanos() as u64;
    if waiting {
        LOCK_HANDOFF_NS.fetch_add(ns, Ordering::Relaxed);
        LOCK_HANDOFFS.fetch_add(1, Ordering::Relaxed);
    } else {
        LOCK_IDLE_NS.fetch_add(ns, Ordering::Relaxed);
    }
}

static THREADS: Mutex<Vec<Arc<Slots>>> = Mutex::new(Vec::new());

struct Local {
    cat: Cell<Cat>,
    svc: Cell<u8>,
    since: Cell<Instant>,
    simd: Cell<u64>,
    ops: Cell<u64>,
    slots: Arc<Slots>,
}

thread_local! {
    static LOCAL: Local = {
        let slots = Arc::new(Slots {
            name: std::thread::current().name().unwrap_or("?").to_string(),
            ns: Default::default(),
            simd: AtomicU64::new(0),
            ops: AtomicU64::new(0),
        });
        THREADS.lock().unwrap().push(slots.clone());
        Local { cat: Cell::new(Cat::Native), svc: Cell::new(0), since: Cell::new(Instant::now()), simd: Cell::new(0), ops: Cell::new(0), slots }
    };
}

pub fn enable() {
    ON.store(true, Ordering::Relaxed);
    if std::env::var_os("KIRIKAE_SIMD_HIST").is_some() {
        SIMD_HIST_ON.store(true, Ordering::Relaxed);
        *SIMD_HIST.lock().unwrap() = Some(Default::default());
    }
}

#[inline(always)]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

fn switch(l: &Local, to: Cat) -> Cat {
    let from = l.cat.get();
    if from != to {
        let now = Instant::now();
        let ns = now.duration_since(l.since.get()).as_nanos() as u64;
        l.slots.ns[from as usize].fetch_add(ns, Ordering::Relaxed);
        if from == Cat::Svc {
            SVC_NS[l.svc.get() as usize & 0x7f].fetch_add(ns, Ordering::Relaxed);
        }
        l.slots.simd.fetch_add(l.simd.replace(0), Ordering::Relaxed);
        l.slots.ops.fetch_add(l.ops.replace(0), Ordering::Relaxed);
        l.since.set(now);
        l.cat.set(to);
    }
    from
}

#[inline]
pub fn set(to: Cat) -> Cat {
    if !on() {
        return to;
    }
    LOCAL.with(|l| switch(l, to))
}

#[inline]
pub fn enter(to: Cat) -> Guard {
    Guard(on().then(|| set(to)))
}

pub struct Guard(Option<Cat>);

impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(prev) = self.0 {
            set(prev);
        }
    }
}

pub fn enter_svc(imm: u16) -> Guard {
    if !on() {
        return Guard(None);
    }
    SVC_CALLS[imm as usize & 0x7f].fetch_add(1, Ordering::Relaxed);
    LOCAL.with(|l| {
        let prev = switch(l, Cat::Svc);
        l.svc.set(imm as u8);
        Guard(Some(prev))
    })
}

static SIMD_HIST: Mutex<Option<std::collections::HashMap<u32, u64>>> = Mutex::new(None);

#[inline]
pub fn count_simd(word: u32) {
    if on() {
        LOCAL.with(|l| l.simd.set(l.simd.get() + 1));
        if let Some(h) = &mut *SIMD_HIST.lock().unwrap() {
            *h.entry(word).or_default() += 1;
        }
    }
}

pub fn write_simd_hist() {
    let Some(path) = std::env::var_os("KIRIKAE_SIMD_HIST") else { return };
    let mut rows: Vec<(u32, u64)> = match &*SIMD_HIST.lock().unwrap() {
        Some(h) => h.iter().map(|(w, n)| (*w, *n)).collect(),
        None => return,
    };
    rows.sort_by_key(|r| std::cmp::Reverse(r.1));
    let text: String = rows.iter().map(|(w, n)| format!("{w:08x} {n}
")).collect();
    let _ = std::fs::write(path, text);
}

static OP_HIST: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];

#[inline]
pub fn count_op(op: u32) {
    if on() {
        LOCAL.with(|l| l.ops.set(l.ops.get() + 1));
        if SIMD_HIST_ON.load(Ordering::Relaxed) {
            OP_HIST[op as usize & 0xff].fetch_add(1, Ordering::Relaxed);
        }
    }
}

static SIMD_HIST_ON: AtomicBool = AtomicBool::new(false);

pub fn op_hist() -> Vec<(usize, u64)> {
    let mut rows: Vec<(usize, u64)> = OP_HIST.iter().enumerate().map(|(i, n)| (i, n.load(Ordering::Relaxed))).filter(|r| r.1 > 0).collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1));
    rows
}

pub fn snapshot() -> Vec<(String, [u64; CATS], u64, u64)> {
    THREADS
        .lock()
        .unwrap()
        .iter()
        .map(|s| (s.name.clone(), std::array::from_fn(|i| s.ns[i].load(Ordering::Relaxed)), s.simd.load(Ordering::Relaxed), s.ops.load(Ordering::Relaxed)))
        .collect()
}

/// Which recompiled guest functions burn the time. The scheduler poll point is a natural
/// sampling tick (every POLL_INTERVAL guest instructions), so a sample is one PC per ~2048
/// instructions. Category totals say native work dominates; this histogram names it.
static PC_ON: AtomicBool = AtomicBool::new(false);
static PC_PATH: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
static PC_HIST: Mutex<Option<std::collections::BTreeMap<u64, u64>>> = Mutex::new(None);
static PC_TOTAL: AtomicU64 = AtomicU64::new(0);
static PC_PROC: std::sync::OnceLock<&'static crate::process::Process> = std::sync::OnceLock::new();

pub fn enable_hotspots() {
    let Some(v) = std::env::var_os("KIRIKAE_HOTSPOTS") else { return };
    PC_ON.store(true, Ordering::Relaxed);
    *PC_HIST.lock().unwrap() = Some(Default::default());
    let _ = PC_PATH.set(if v == "1" { None } else { Some(std::path::PathBuf::from(v)) });
}

#[inline(always)]
pub fn hotspots_on() -> bool {
    PC_ON.load(Ordering::Relaxed)
}

pub fn sample_pc(pc: u64, p: &'static crate::process::Process) {
    let _ = PC_PROC.set(p);
    let total = PC_TOTAL.fetch_add(1, Ordering::Relaxed) + 1;
    if let Some(h) = &mut *PC_HIST.lock().unwrap() {
        *h.entry(pc).or_insert(0) += 1;
    }
    // Print every 6000 samples: a menu frame costs ~20 ms, so this lands roughly every
    // 400 frames and a 45 s run gets several snapshots at different scenes.
    if total % 6000 == 0 {
        print_hotspots(10);
    }
}

pub fn hotspots(n: usize) -> Vec<(u64, u64)> {
    let mut rows: Vec<(u64, u64)> = match &*PC_HIST.lock().unwrap() {
        Some(h) => h.iter().map(|(a, c)| (*a, *c)).collect(),
        None => return Vec::new(),
    };
    rows.sort_by_key(|r| std::cmp::Reverse(r.1));
    rows.truncate(n);
    rows
}

pub fn print_hotspots(n: usize) {
    let Some(p) = PC_PROC.get() else { return };
    let total = PC_TOTAL.load(Ordering::Relaxed);
    eprintln!("kirikae: hotspots, {total} samples of every {} guest instructions:", crate::sched::POLL_INTERVAL);
    for (addr, c) in hotspots(n) {
        eprintln!("kirikae:           {c:>6} {:>5.1}%  {}", 100.0 * c as f64 / total.max(1) as f64, p.describe(addr));
    }
}

pub fn write_hotspots() {
    let path = match PC_PATH.get() {
        Some(Some(p)) => p.clone(),
        _ => return,
    };
    let total = PC_TOTAL.load(Ordering::Relaxed);
    let Some(p) = PC_PROC.get() else { return };
    let text: String = hotspots(400)
        .into_iter()
        .map(|(addr, c)| format!("{c} {:>5.3}  {}\n", 100.0 * c as f64 / total.max(1) as f64, p.describe(addr)))
        .collect();
    let _ = std::fs::write(path, text);
}
