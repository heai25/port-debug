//! ARMv8.1 LSE atomics (CAS, CASP, SWP, LDADD/LDCLR/LDEOR/LDSET/LD{S,U}{MAX,MIN})
//! and LDAPR. Switch 2 programs use them; the Switch 1 CPU does not have them.
//! Each one runs here as a host atomic so other guest threads see it whole.

use std::sync::atomic::Ordering::SeqCst;
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8};

use crate::cpu::Cpu;

fn field(w: u32, lo: u32, bits: u32) -> u32 {
    (w >> lo) & ((1 << bits) - 1)
}

pub fn is_lse(w: u32) -> bool {
    w & 0x3F20_0C00 == 0x3820_0000 && valid_rmw(w) || w & 0x3FA0_7C00 == 0x08A0_7C00 || w & 0xBFA0_7C00 == 0x0820_7C00
}

fn valid_rmw(w: u32) -> bool {
    let (o3, opc) = (field(w, 15, 1), field(w, 12, 3));
    o3 == 0 || opc == 0 || (opc == 4 && field(w, 16, 5) == 31 && field(w, 22, 2) == 2)
}

fn reg(c: &Cpu, n: u32) -> u64 {
    if n == 31 { 0 } else { c.x[n as usize] }
}

fn base(c: &Cpu, n: u32) -> u64 {
    if n == 31 { c.sp } else { c.x[n as usize] }
}

fn set(c: &mut Cpu, n: u32, v: u64) {
    if n != 31 {
        c.x[n as usize] = v;
    }
}

fn mask(size: u8) -> u64 {
    if size >= 8 { u64::MAX } else { (1u64 << (size * 8)) - 1 }
}

fn sext(v: u64, size: u8) -> i64 {
    let s = 64 - size as u32 * 8;
    ((v << s) as i64) >> s
}

/// Compare-and-swap `old` -> `new` at `addr`; returns the value that was there.
fn cas(c: &Cpu, size: u8, addr: u64, old: u64, new: u64) -> u64 {
    let m = mask(size);
    let (old, new) = (old & m, new & m);
    if !addr.is_multiple_of(size as u64) {
        let cur = c.load(size, addr);
        if cur == old {
            c.store(size, addr, new);
        }
        return cur;
    }
    let p = c.host_ptr(addr);
    // SAFETY: `p` is inside the guest reservation and aligned for the size.
    unsafe {
        let r = match size {
            1 => AtomicU8::from_ptr(p).compare_exchange(old as u8, new as u8, SeqCst, SeqCst).map(u64::from).map_err(u64::from),
            2 => AtomicU16::from_ptr(p.cast()).compare_exchange(old as u16, new as u16, SeqCst, SeqCst).map(u64::from).map_err(u64::from),
            4 => AtomicU32::from_ptr(p.cast()).compare_exchange(old as u32, new as u32, SeqCst, SeqCst).map(u64::from).map_err(u64::from),
            _ => AtomicU64::from_ptr(p.cast()).compare_exchange(old, new, SeqCst, SeqCst),
        };
        match r {
            Ok(v) | Err(v) => v,
        }
    }
}

fn rmw(c: &Cpu, size: u8, addr: u64, f: impl Fn(u64) -> u64) -> u64 {
    let m = mask(size);
    let mut cur = c.load(size, addr);
    loop {
        let seen = cas(c, size, addr, cur, f(cur) & m);
        if seen == cur {
            return cur;
        }
        cur = seen;
    }
}

pub fn exec(c: &mut Cpu, w: u32) {
    let (rs, rn, rt) = (field(w, 16, 5), field(w, 5, 5), field(w, 0, 5));
    let addr = base(c, rn);
    // CASP / CASPA / CASPL / CASPAL
    if w & 0xBFA0_7C00 == 0x0820_7C00 {
        let wide = field(w, 30, 1) == 1;
        let (e0, e1, n0, n1) = (reg(c, rs), reg(c, rs + 1), reg(c, rt), reg(c, rt + 1));
        let (o0, o1) = if wide {
            let p = c.host_ptr(addr);
            loop {
                let cur = [c.load(8, addr), c.load(8, addr + 8)];
                let want = if cur == [e0, e1] { [n0, n1] } else { cur };
                // SAFETY: CASP faults on a misaligned address on hardware; the pair is 16-byte aligned.
                if unsafe { crate::cpu::cas128_ptr(p, cur, want) } {
                    break (cur[0], cur[1]);
                }
            }
        } else {
            let e = (e0 & 0xffff_ffff) | e1 << 32;
            let n = (n0 & 0xffff_ffff) | n1 << 32;
            let old = cas(c, 8, addr, e, n);
            (old & 0xffff_ffff, old >> 32)
        };
        set(c, rs, o0);
        set(c, rs + 1, o1);
        return;
    }
    let size = 1u8 << field(w, 30, 2);
    // CAS / CASA / CASL / CASAL (and B/H forms)
    if w & 0x3FA0_7C00 == 0x08A0_7C00 {
        let old = cas(c, size, addr, reg(c, rs), reg(c, rt));
        set(c, rs, old);
        return;
    }
    // LDAPR: a plain acquire load
    if field(w, 15, 1) == 1 && field(w, 12, 3) == 4 {
        let v = c.load(size, addr);
        set(c, rt, v);
        return;
    }
    let s = reg(c, rs) & mask(size);
    let old = if field(w, 15, 1) == 1 {
        rmw(c, size, addr, |_| s)
    } else {
        match field(w, 12, 3) {
            0 => rmw(c, size, addr, |v| v.wrapping_add(s)),
            1 => rmw(c, size, addr, |v| v & !s),
            2 => rmw(c, size, addr, |v| v ^ s),
            3 => rmw(c, size, addr, |v| v | s),
            4 => rmw(c, size, addr, |v| if sext(v, size) >= sext(s, size) { v } else { s }),
            5 => rmw(c, size, addr, |v| if sext(v, size) <= sext(s, size) { v } else { s }),
            6 => rmw(c, size, addr, |v| v.max(s)),
            _ => rmw(c, size, addr, |v| v.min(s)),
        }
    };
    set(c, rt, old);
}
