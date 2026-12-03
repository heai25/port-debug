//! KIRIKAE_SAMPLE=<seconds>: every that many seconds, print where each guest thread is (lr and the
//! frame-pointer chain, read from its register file without stopping it). For finding what a
//! thread busy in native code is spinning on; the reads race with the thread, so a line can be stale.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::cpu::Cpu;

struct Ptr(*const Cpu);
unsafe impl Send for Ptr {}

static CPUS: Mutex<BTreeMap<u64, Ptr>> = Mutex::new(BTreeMap::new());
static ON: AtomicBool = AtomicBool::new(false);

fn every() -> Option<u64> {
    std::env::var("KIRIKAE_SAMPLE").ok()?.parse().ok()
}

/// Called by each guest thread once its Cpu is in place (it lives until the thread ends).
pub fn register(id: u64, c: &Cpu) {
    let Some(secs) = every() else { return };
    CPUS.lock().unwrap().insert(id, Ptr(c));
    if !ON.swap(true, Ordering::Relaxed) {
        let p = c.process();
        std::thread::Builder::new()
            .name("kirikae-sample".into())
            .spawn(move || loop {
                std::thread::sleep(std::time::Duration::from_secs(secs.max(1)));
                let cpus = CPUS.lock().unwrap();
                for (id, c) in cpus.iter() {
                    // SAFETY: the Cpu outlives its registration (removed before the thread ends);
                    // the values read may be torn, which only makes a sample wrong.
                    let c = unsafe { &*c.0 };
                    let (lr, mut fp) = (c.x[30], c.x[29]);
                    let mut line = format!("kirikae: sample guest-{id}: pc {} lr {}", p.describe(c.pc), p.describe(lr));
                    for _ in 0..10 {
                        let Some(rec) = p.memory.read(fp, 16) else { break };
                        let next = u64::from_le_bytes(rec[..8].try_into().unwrap());
                        let ret = u64::from_le_bytes(rec[8..].try_into().unwrap());
                        if ret == 0 {
                            break;
                        }
                        line.push_str(&format!(" <- {}", p.describe(ret)));
                        if next <= fp {
                            break;
                        }
                        fp = next;
                    }
                    eprintln!("{line}");
                    if std::env::var_os("KIRIKAE_SAMPLE_REGS").is_some() {
                        let r: Vec<String> = (19..29).map(|k| format!("x{k}={:x}", c.x[k])).collect();
                        let peek = |a: u64| p.memory.read(a, 4).map(|b| format!("{:x}", u32::from_le_bytes(b.try_into().unwrap()))).unwrap_or("-".into());
                        eprintln!("kirikae: sample guest-{id} regs {} [x23]={}", r.join(" "), peek(c.x[23]));
                    }
                }
            })
            .ok();
    }
}

pub fn unregister(id: u64) {
    if ON.load(Ordering::Relaxed) {
        CPUS.lock().unwrap().remove(&id);
    }
}
