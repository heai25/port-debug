pub mod report;
pub mod jit;
pub mod aot;
#[macro_export]
macro_rules! env_var {
    ($name:literal) => {{
        static VALUE: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
        VALUE.get_or_init(|| std::env::var_os($name)).as_deref()
    }};
}

pub mod abi;
pub mod arbiter;
pub mod debug_tools;
pub mod coverage;
pub mod cpu;
pub mod display;
pub mod fault;
pub mod games;
pub mod gpu;
pub mod hle;
pub mod horizon;
pub mod host1x;
pub mod input;
pub mod interp;
pub mod ipc;
pub mod kernel;
pub mod mem;
pub mod nvn;
pub mod process;
pub mod prof;
pub mod sched;
pub mod services;
pub mod simd;
pub mod threads;
pub mod usage;

pub use cpu::{Cpu, HALT_PC};
pub use kirikae_a64::{ops, SysReg};
pub use horizon::{svc, undefined};
pub use process::{call_indirect, program_main, run, run_executable, run_until, Entry, GuestFn, RunOptions, RunResult};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kirikae_atomic(op: u32, size: u32, ptr: *mut u8, val1: u64, val2: u64) -> u64 {
    use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};
    if ptr.is_null() { return 0; }
    match size {
        1 => {
            let a = unsafe { &*(ptr as *const AtomicU8) };
            let (v1, v2) = (val1 as u8, val2 as u8);
            match op {
                0 => match a.compare_exchange(v1, v2, Ordering::SeqCst, Ordering::SeqCst) { Ok(o) | Err(o) => o as u64 },
                1 => a.fetch_add(v1, Ordering::SeqCst) as u64,
                2 => a.fetch_and(!v1, Ordering::SeqCst) as u64,
                3 => a.fetch_xor(v1, Ordering::SeqCst) as u64,
                4 => a.fetch_or(v1, Ordering::SeqCst) as u64,
                5 => a.swap(v1, Ordering::SeqCst) as u64,
                _ => a.load(Ordering::SeqCst) as u64,
            }
        }
        2 => {
            let a = unsafe { &*(ptr as *const AtomicU16) };
            let (v1, v2) = (val1 as u16, val2 as u16);
            match op {
                0 => match a.compare_exchange(v1, v2, Ordering::SeqCst, Ordering::SeqCst) { Ok(o) | Err(o) => o as u64 },
                1 => a.fetch_add(v1, Ordering::SeqCst) as u64,
                2 => a.fetch_and(!v1, Ordering::SeqCst) as u64,
                3 => a.fetch_xor(v1, Ordering::SeqCst) as u64,
                4 => a.fetch_or(v1, Ordering::SeqCst) as u64,
                5 => a.swap(v1, Ordering::SeqCst) as u64,
                _ => a.load(Ordering::SeqCst) as u64,
            }
        }
        4 => {
            let a = unsafe { &*(ptr as *const AtomicU32) };
            let (v1, v2) = (val1 as u32, val2 as u32);
            match op {
                0 => match a.compare_exchange(v1, v2, Ordering::SeqCst, Ordering::SeqCst) { Ok(o) | Err(o) => o as u64 },
                1 => a.fetch_add(v1, Ordering::SeqCst) as u64,
                2 => a.fetch_and(!v1, Ordering::SeqCst) as u64,
                3 => a.fetch_xor(v1, Ordering::SeqCst) as u64,
                4 => a.fetch_or(v1, Ordering::SeqCst) as u64,
                5 => a.swap(v1, Ordering::SeqCst) as u64,
                _ => a.load(Ordering::SeqCst) as u64,
            }
        }
        _ => {
            let a = unsafe { &*(ptr as *const AtomicU64) };
            match op {
                0 => match a.compare_exchange(val1, val2, Ordering::SeqCst, Ordering::SeqCst) { Ok(o) | Err(o) => o },
                1 => a.fetch_add(val1, Ordering::SeqCst),
                2 => a.fetch_and(!val1, Ordering::SeqCst),
                3 => a.fetch_xor(val1, Ordering::SeqCst),
                4 => a.fetch_or(val1, Ordering::SeqCst),
                5 => a.swap(val1, Ordering::SeqCst),
                _ => a.load(Ordering::SeqCst),
            }
        }
    }
}