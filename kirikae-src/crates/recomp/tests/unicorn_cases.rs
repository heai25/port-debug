//! Runs single lifted instructions through the Cranelift code generator (the code path games
//! run) on the cases `work/a64diff/a64diff.py` generated with Unicorn, and writes the resulting
//! CPU states for that script to compare. Does nothing unless A64DIFF_DIR is set.
//!
//!   set A64DIFF_DIR=...\work\a64diff\work
//!   cargo test --release -p kirikae-recomp --test unicorn_cases -- --nocapture

use std::collections::BTreeSet;
use std::io::Write;

use cranelift_jit::{JITBuilder, JITModule};
use kirikae_a64::{lift, Control, Expr, Insn, Stmt, SysReg};
use kirikae_recomp::clif::{host_isa, Compiler};
use kirikae_recomp::{Block, Function};
use kirikae_rt::abi;
use kirikae_rt::mem::GuestMemory;

const BUF: u64 = 0x72_0000_0000;
const BUF_SIZE: usize = 0x40000;

fn crc32(tab: &[u32; 256], p: &[u8]) -> u32 {
    let mut c = 0xffff_ffffu32;
    for &b in p {
        c = tab[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    c ^ 0xffff_ffff
}

fn expr_ok(e: &Expr) -> bool {
    match e {
        Expr::SysReg(r) => !matches!(r, SysReg::CntvctEl0 | SysReg::CntpctEl0 | SysReg::CntfrqEl0),
        Expr::Op(_, args) => args.iter().all(expr_ok),
        Expr::Load { addr, .. } => expr_ok(addr),
        _ => true,
    }
}

/// Instructions this harness can run: straight-line, no kernel, no process-backed helper.
fn runnable(insn: &Insn) -> bool {
    insn.control() == Control::Fallthrough
        && insn.stmts.iter().all(|s| match s {
            Stmt::Svc(_) | Stmt::Undefined(_) | Stmt::Monitor { .. } | Stmt::StoreExclusive { .. } => false,
            Stmt::Let(_, e) | Stmt::SetReg(_, e) | Stmt::SetSp(e) | Stmt::SetNzcv(e) | Stmt::SetSysReg(_, e) => expr_ok(e),
            Stmt::SetV { value, .. } => expr_ok(value),
            Stmt::Store { addr, value, .. } => expr_ok(addr) && expr_ok(value),
            _ => true,
        })
}

fn run(dir: &std::path::Path, fast_regs: bool, out_name: &str) {
    let buf0 = std::fs::read(dir.join("buf.bin")).unwrap();
    let cases = std::fs::read(dir.join("cases.bin")).unwrap();
    let words = std::fs::read(dir.join("words.bin")).unwrap();
    let u = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());

    let mem = GuestMemory::new().unwrap();
    mem.map(BUF, BUF_SIZE as u64).unwrap();
    assert!(mem.write(BUF, &buf0));
    for line in std::fs::read_to_string(dir.join("images.txt")).unwrap().lines() {
        let (base, path) = line.split_once(' ').unwrap();
        let base = u64::from_str_radix(base, 16).unwrap();
        let img = std::fs::read(path).unwrap();
        mem.map(base, (img.len() as u64 + 0xffff) & !0xffff).unwrap();
        assert!(mem.write(base, &img));
    }

    let mut b = JITBuilder::with_isa(host_isa().unwrap(), cranelift_module::default_libcall_names());
    for (name, ptr) in abi::helpers() {
        b.symbol(name, ptr);
    }
    let mut c = Compiler::new(JITModule::new(b)).unwrap();
    c.set_fast_regs(fast_regs);
    let n = words.len() / 16;
    let mut ids = Vec::with_capacity(n);
    for k in 0..n {
        let word = u32::from_le_bytes(words[k * 16..k * 16 + 4].try_into().unwrap());
        let pc = u(&words, k * 16 + 8);
        let insn = lift(pc, word);
        if !runnable(&insn) {
            ids.push(None);
            continue;
        }
        // each test gets its own address so the compiler sees distinct functions
        let entry = 0x1000 + 16 * k as u64;
        let body = Insn { addr: entry, word, stmts: insn.stmts.clone() };
        let ret = Insn { addr: entry + 4, word: 0, stmts: vec![Stmt::Return(Expr::Const(0))] };
        let f = Function { entry, blocks: vec![Block { start: entry, insns: vec![body, ret], next: entry + 8 }] };
        let entries: BTreeSet<u64> = [entry].into();
        ids.push(c.compile(&f, &entries).ok());
    }
    c.module.finalize_definitions().unwrap();

    let mut tab = [0u32; 256];
    for i in 0..256u32 {
        let mut v = i;
        for _ in 0..8 {
            v = if v & 1 != 0 { (v >> 1) ^ 0xEDB8_8320 } else { v >> 1 };
        }
        tab[i as usize] = v;
    }
    let rec = 8 * 2 + 32 * 8 + 16 + 32 * 16 + 16;
    let mut out = std::io::BufWriter::new(std::fs::File::create(dir.join(out_name)).unwrap());
    let mut cpu = vec![0u64; 512];
    let (mut ran, mut skipped) = (0u64, 0u64);
    for r in cases.chunks_exact(rec) {
        let k = u(r, 0) as usize;
        cpu.fill(0);
        let base = cpu.as_mut_ptr() as *mut u8;
        for j in 0..31 {
            cpu[abi::OFF_X / 8 + j] = u(r, 16 + 8 * j);
        }
        cpu[abi::OFF_SP / 8] = u(r, 16 + 256);
        cpu[abi::OFF_NZCV / 8] = u(r, 16 + 264);
        for j in 0..64 {
            cpu[abi::OFF_V / 8 + j] = u(r, 16 + 272 + 8 * j);
        }
        let memchk = u(r, 16 + 272 + 512) != 0;
        // SAFETY: the offsets are inside the 4 KiB buffer.
        unsafe {
            (base.add(abi::OFF_FPCR) as *mut u64).write_unaligned(u(r, 8));
            (base.add(abi::OFF_MEM) as *mut *mut u8).write_unaligned(mem.base());
            (base.add(abi::OFF_BUDGET) as *mut u32).write_unaligned(1 << 30);
            (base.add(abi::OFF_EXCL_ADDR) as *mut u64).write_unaligned(u64::MAX);
        }
        let status = match ids[k] {
            Some(id) => {
                let f: extern "C" fn(*mut u64) = unsafe { std::mem::transmute(c.module.get_finalized_function(id)) };
                f(cpu.as_mut_ptr());
                ran += 1;
                0u64
            }
            None => {
                skipped += 1;
                2
            }
        };
        for j in 0..31 {
            out.write_all(&cpu[abi::OFF_X / 8 + j].to_le_bytes()).unwrap();
        }
        out.write_all(&status.to_le_bytes()).unwrap();
        out.write_all(&cpu[abi::OFF_SP / 8].to_le_bytes()).unwrap();
        out.write_all(&(cpu[abi::OFF_NZCV / 8] & 0xf000_0000).to_le_bytes()).unwrap();
        out.write_all(&0u64.to_le_bytes()).unwrap();
        let crc = if memchk && status == 0 {
            let v = crc32(&tab, mem.bytes(BUF, BUF_SIZE as u64).unwrap()) as u64;
            mem.write(BUF, &buf0);
            v
        } else {
            0
        };
        out.write_all(&crc.to_le_bytes()).unwrap();
        for j in 0..64 {
            out.write_all(&cpu[abi::OFF_V / 8 + j].to_le_bytes()).unwrap();
        }
    }
    println!("{out_name}: ran {ran} cases, skipped {skipped}");
}

#[test]
fn compiled_instructions_for_unicorn_cases() {
    let Some(dir) = std::env::var_os("A64DIFF_DIR") else { return };
    let dir = std::path::PathBuf::from(dir);
    run(&dir, false, "jit.bin");
    run(&dir, true, "jit_fast.bin");
}
