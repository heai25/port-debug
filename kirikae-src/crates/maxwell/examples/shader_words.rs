//! Print the instruction words of a dumped shader program: the header, the mnemonic counts,
//! and the full hex of any instruction the translator does not implement.
//!
//! usage: cargo run -p kirikae-maxwell --example shader_words -- <code.bin> [name filter]

use std::path::Path;

use kirikae_maxwell::decode::Insn;
use kirikae_maxwell::sph;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = Path::new(&args[1]);
    let filter = args.get(2).map(|s| s.clone());
    let bytes = std::fs::read(path).expect("read code.bin");
    let head = sph::Header::parse(&bytes).expect("not a shader program header");
    println!("header word0 = {:#x}  sph_type {}  shader_type {}  kills_pixels {}",
        u32::from_le_bytes(bytes[..4].try_into().unwrap()),
        head.sph_type(),
        head.shader_type(),
        head.kills_pixels());
    let mut counts: std::collections::BTreeMap<&str, u32> = std::collections::BTreeMap::new();
    let mut rows: Vec<(usize, u64, &str)> = Vec::new();
    for k in sph::SIZE / 8..bytes.len() / 8 {
        let w = u64::from_le_bytes(bytes[k * 8..k * 8 + 8].try_into().unwrap());
        match Insn::decode(w) {
            Some(i) => {
                *counts.entry(i.name()).or_default() += 1;
                rows.push((k, w, i.name()));
            }
            None => rows.push((k, w, "(unknown)")),
        }
    }
    let mut c: Vec<_> = counts.into_iter().collect();
    c.sort_by(|a, b| b.1.cmp(&a.1));
    println!("instruction counts: {}", c.iter().map(|(n, k)| format!("{n} x {k}")).collect::<Vec<_>>().join(", "));
    let want = filter.unwrap_or_else(|| "pixld".into());
    for (k, w, name) in rows.iter().filter(|(_, _, n)| *n == want) {
        let i = Insn::decode(*w).unwrap();
        println!("word {k:#x} {name} = {w:016x}  rd {} ra {} rb {} rc {} rd2 {} guard {:?} bits(32,8) {} bits(40,8) {} bits(48,8) {} bits(52,12) {}",
            i.rd(), i.ra(), i.rb(), i.rc(), i.rd2(), i.guard(),
            i.bits(32, 8), i.bits(40, 8), i.bits(48, 8), i.bits(52, 12));
    }
}
