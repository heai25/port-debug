//! Translates every dumped shader (`KIRIKAE_SHADER_DUMP` files) in the given folders and prints one
//! line per shader: result, a hash of the SPIR-V and any unsupported instructions. Run it before and
//! after a translator change and diff the two outputs to see exactly which shaders changed.
//!
//!     cargo run --release -p kirikae-maxwell --example corpus -- <folder>... > out.txt
use kirikae_maxwell::{NoEnv, Options, Stage, translate};

fn main() {
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    for dir in std::env::args().skip(1) {
        for e in std::fs::read_dir(&dir).expect("folder").flatten() {
            if e.path().extension().is_some_and(|x| x == "bin") {
                files.push(e.path());
            }
        }
    }
    files.sort();
    let (mut ok, mut failed, mut partial) = (0, 0, 0);
    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let stage = if name.contains("fragment") {
            Stage::Fragment
        } else if name.contains("compute") {
            Stage::Compute
        } else {
            Stage::Vertex
        };
        let code = std::fs::read(path).unwrap();
        let opts = Options { local_size: [8, 8, 1], ..Options::new(stage, 0) };
        match translate(&code, &opts, &NoEnv) {
            Ok(s) => {
                let mut h = 0xcbf29ce484222325u64;
                for w in &s.spirv {
                    h = (h ^ *w as u64).wrapping_mul(0x100000001b3);
                }
                let mut u: Vec<&str> = s.unsupported.iter().copied().collect();
                u.sort();
                u.dedup();
                if u.is_empty() { ok += 1 } else { partial += 1 }
                println!("{name} ok words={} hash={h:016x} unsupported={u:?}", s.spirv.len());
            }
            Err(e) => {
                failed += 1;
                println!("{name} ERROR {e:?}");
            }
        }
    }
    eprintln!("{} shaders: {ok} clean, {partial} with unsupported instructions, {failed} failed", files.len());
}
