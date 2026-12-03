//! Switch 2 workaround: complete NVN fence waits that nothing will ever signal.
//!
//! The Switch 2 graphics driver (sdk) submits GPU work through memory, without a system call, and
//! the runtime does not execute that work yet. So a semaphore the GPU would release never changes,
//! and the driver's fence wait (sdk+0x669be0 in Ocarina of Time) polls it forever: the main thread
//! spins at 100% and the game never reaches its first frame.
//!
//! The wait's polling loop reads the clock through a function pointer (`NvOsGetTimeUS`), and that
//! indirect call reaches the host. When it comes from inside the wait function, the semaphore
//! address and target value are still in x23 / w24 (the loop compares `[x23]` with `w24`). We
//! then write the target into the semaphore, as the GPU would have, and the wait returns "reached".
//!
//! On for Switch 2 titles (title id 04...); `KIRIKAE_NX2_FENCES=0` turns it off. Finding the wait
//! function is done by its code (the type dispatch at its start), not by a fixed address.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::hle::call_guest;
use crate::process::Process;

/// Words at offset 0x20 of the wait function: load device and fence type, then dispatch on the type
/// (0 error, 1 done, 2-4 memory semaphore, 5 syncpoint), ending with `ldr x8, [x19, #0x1c40]`.
const SIGNATURE: [u32; 12] = [
    0xf9400013, 0xb9400808, 0xaa0103f4, 0xaa0003f5, 0x7100091f, 0x540001ec, 0x340011c8, 0x7100051f, 0x54000700, 0x7100091f, 0x54000661,
    0xf94e2268,
];
const SIGNATURE_AT: u64 = 0x20;
const PROLOGUE: u32 = 0xd503237f; // pacibsp
/// The wait function ends before this many bytes (0x669be0..0x669e70 in OoT's sdk).
const WAIT_SIZE: u64 = 0x2a0;

static SIGNALLED: AtomicU64 = AtomicU64::new(0);

pub fn install(p: &'static Process) {
    if p.title_id >> 56 != 0x04 {
        return;
    }
    if crate::env_var!("KIRIKAE_NX2_FENCES").and_then(|v| v.to_str()) == Some("0") {
        return;
    }
    let Some(clock) = p.symbol("NvOsGetTimeUS") else {
        p.warn_once("nx2 fences: no NvOsGetTimeUS in this game, workaround not installed".into());
        return;
    };
    let sdk = p.module_range("sdk");
    let Some(sdk) = sdk else {
        p.warn_once("nx2 fences: no sdk module, workaround not installed".into());
        return;
    };
    // The wait function in OoT's sdk is found by its exact code; other sdk versions are recognised at the call:
    // a clock read from inside a loop that polls `ldr wA, [xS]; cmp wA, wT; b.mi/b.pl` (see poll_loop).
    let known = find_wait(p);
    let _ = std::io::Write::write_all(
        &mut std::io::stderr(),
        match known {
            Some(w) => format!("kirikae: nx2 fences: completing GPU fence waits (wait function {}, KIRIKAE_NX2_FENCES=0 to turn off)\n", p.describe(w)),
            None => "kirikae: nx2 fences: completing GPU fence waits (polling loops found as they run, KIRIKAE_NX2_FENCES=0 to turn off)\n".to_string(),
        }
        .as_bytes(),
    );
    let loops: Arc<Mutex<HashMap<u64, Option<(usize, usize)>>>> = Arc::default();
    p.hle.replace(
        clock,
        Arc::new(move |c| {
            let lr = c.x[30];
            if let Some(w) = known
                && (w..w + WAIT_SIZE).contains(&lr)
            {
                signal(c.process(), c.x[23], c.x[24] as u32);
            } else if sdk.contains(&lr) {
                let found = *loops.lock().unwrap().entry(lr).or_insert_with(|| poll_loop(c.process(), lr));
                if let Some((s, t)) = found {
                    signal(c.process(), c.x[s], c.x[t] as u32);
                }
            }
            call_guest(c, clock, true);
            c.pc = c.x[30];
        }),
    );
}

/// The polling loop around a clock call at `lr`: the nearest `ldr wA, [xS]` / `cmp wA, wT` / `b.mi` or `b.pl`
/// within 0x100 bytes before or 0x40 after it, with xS and wT in callee-saved registers (x19..x28, so they still
/// hold the semaphore address and target during the clock call). Returns (S, T).
fn poll_loop(p: &Process, lr: u64) -> Option<(usize, usize)> {
    let start = lr.checked_sub(0x100)?;
    let bytes = p.memory.read(start, 0x140 + 8)?;
    let word = |i: usize| u32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]]);
    let saved = |r: u32| (19..=28).contains(&r);
    let mut best: Option<(u64, (usize, usize))> = None;
    for i in 0..(0x140 / 4) {
        let (ldr, cmp, br) = (word(i), word(i + 1), word(i + 2));
        // LDR (immediate, unsigned offset 0), 32-bit: 1011 1001 01 imm12=0 Rn Rt
        if ldr & 0xffff_fc00 != 0xb940_0000 {
            continue;
        }
        let (a, s) = (ldr & 0x1f, ldr >> 5 & 0x1f);
        // CMP wA, wT = SUBS wzr, wA, wT (shifted register, no shift)
        if cmp & 0xffe0_fc1f != 0x6b00_001f || cmp >> 5 & 0x1f != a {
            continue;
        }
        let t = cmp >> 16 & 0x1f;
        // B.cond with cond MI (4) or PL (5)
        if br & 0xff00_001f != 0x5400_0004 && br & 0xff00_001f != 0x5400_0005 {
            continue;
        }
        if !saved(s) || !saved(t) {
            continue;
        }
        let at = start + i as u64 * 4;
        let distance = at.abs_diff(lr);
        if best.is_none_or(|(d, _)| distance < d) {
            best = Some((distance, (s as usize, t as usize)));
        }
    }
    let found = best.map(|(_, r)| r);
    if let Some((s, t)) = found {
        let _ = std::io::Write::write_all(&mut std::io::stderr(), format!("kirikae: nx2 fences: fence wait loop at {} (semaphore x{s}, target w{t})\n", p.describe(lr)).as_bytes());
    }
    found
}

fn signal(p: &Process, addr: u64, target: u32) {
    let Some(b) = p.memory.read(addr, 4) else { return };
    let now = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    // The driver compares with a signed difference (b.mi): only move forward.
    if (now.wrapping_sub(target) as i32) >= 0 {
        return;
    }
    if !p.memory.write(addr, &target.to_le_bytes()) {
        return;
    }
    let n = SIGNALLED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 5 || n.is_power_of_two() {
        let _ = std::io::Write::write_all(
            &mut std::io::stderr(),
            format!("kirikae: nx2 fences: semaphore {addr:#x} {now:#x} -> {target:#x} (completed {n} waits)\n").as_bytes(),
        );
    }
}

fn find_wait(p: &Process) -> Option<u64> {
    let base = p.module_base("sdk")?;
    const CHUNK: u64 = 1 << 20;
    let sig: Vec<u8> = SIGNATURE.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut at = base;
    let mut carry: Vec<u8> = Vec::new();
    let mut carry_at = base;
    while let Some(chunk) = p.memory.read(at, CHUNK) {
        let mut buf = std::mem::take(&mut carry);
        buf.extend_from_slice(&chunk);
        let mut i = 0;
        while i + sig.len() <= buf.len() {
            if buf[i..i + sig.len()] == sig[..] {
                let start = carry_at + i as u64 - SIGNATURE_AT;
                let ok = p.memory.read(start, 4).is_some_and(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]) == PROLOGUE);
                if ok {
                    return Some(start);
                }
            }
            i += 4;
        }
        let keep = sig.len() - 4;
        carry = buf[buf.len() - keep..].to_vec();
        at += CHUNK;
        carry_at = at - keep as u64;
        if at - base >= 64 << 20 {
            break;
        }
    }
    None
}
