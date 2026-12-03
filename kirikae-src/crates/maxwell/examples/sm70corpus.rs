//! Transcode and translate a folder of SM70+ (Switch 2) shader programs and report what is missing.
//!
//! cargo run --release -p kirikae-maxwell --example sm70corpus -- <folder> [spirv-out-folder]
//!
//! File names start with the stage: 0_ vertex, 4_ pixel, 5_ compute (no header), as written by
//! switchrecomp\test\oot-sm86-shaders\extract.py from NX2navi's shader-programs.bin.
use std::collections::BTreeMap;

use kirikae_maxwell::{Env, Options, Stage, translate};

/// Constant bank 1 = the program's own constants (the .c1 file next to it); BRX tables live there.
struct C1(Vec<u8>);
impl Env for C1 {
    fn cbuf(&self, slot: u32, offset: u32) -> Option<u32> {
        if std::env::var("SM70_DEBUG_CBUF").is_ok() {
            eprintln!("cbuf read c[{slot}][{offset:#x}] (bank 1 has {} bytes)", self.0.len());
        }
        if slot != 1 {
            return None;
        }
        self.0.get(offset as usize..offset as usize + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::Path::new(&args[1]);
    let out = args.get(2).map(std::path::PathBuf::from);
    let mut gaps: BTreeMap<&'static str, u32> = BTreeMap::new();
    let (mut total, mut clean, mut failed, mut skipped) = (0, 0, 0, 0);
    let mut per_stage: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "bin")).collect();
    entries.sort();
    for path in entries {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let stage = match name.split('_').next() {
            Some("0") => Stage::Vertex,
            Some("4") => Stage::Fragment,
            Some("5") => Stage::Compute,
            _ => {
                skipped += 1;
                continue;
            }
        };
        let mut code = std::fs::read(&path).unwrap();
        if stage == Stage::Compute {
            let mut c = vec![0u8; kirikae_maxwell::sph::SIZE];
            c.extend_from_slice(&code);
            code = c;
        }
        total += 1;
        let opts = Options { sm70: true, local_size: [8, 8, 1], ..Options::new(stage, 0) };
        let env = C1(std::fs::read(path.with_extension("c1")).unwrap_or_default());
        let key = format!("{stage:?}");
        let e = per_stage.entry(key).or_default();
        e.0 += 1;
        match std::panic::catch_unwind(|| translate(&code, &opts, &env)) {
            Ok(Ok(shader)) => {
                if shader.unsupported.is_empty() {
                    clean += 1;
                    e.1 += 1;
                    if let Some(o) = &out {
                        let words: Vec<u8> = shader.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                        let _ = std::fs::write(o.join(name.replace(".bin", ".spv")), words);
                    }
                }
                let mut seen = shader.unsupported.clone();
                seen.sort_unstable();
                seen.dedup();
                for u in seen {
                    *gaps.entry(u).or_default() += 1;
                }
            }
            Ok(Err(err)) => {
                failed += 1;
                eprintln!("{name}: error {err:?}");
            }
            Err(_) => {
                failed += 1;
                eprintln!("{name}: panic");
            }
        }
    }
    println!("{total} programs ({skipped} geometry/mesh skipped): {clean} translate with nothing missing, {failed} failed");
    for (s, (n, c)) in &per_stage {
        println!("  {s}: {c} / {n}");
    }
    println!("missing pieces (programs affected):");
    let mut g: Vec<_> = gaps.into_iter().collect();
    g.sort_by(|a, b| b.1.cmp(&a.1));
    for (u, n) in g {
        println!("  {n:5}  {u}");
    }
}
