//! Extra function entry points from outside tools: Ghidra (ghidra_scripts/ExportKirikaeSeeds.java in the Switch
//! loader) and arm_find.py (`--seed <game>`), both as `*.ghidra-seeds.txt` in the game's folder or next to the dump.
//!
//! They name functions Kirikae cannot reach from entries, relocations and symbols (code only called through
//! pointers built at run time). Entries are listed per executable block with byte anchors taken from that block,
//! so they are found in this dump's memory no matter where the other tool placed the modules. Nothing is trusted
//! blindly: a block is used only when its anchors match exactly once and agree with each other, and every address
//! must be code in this dump. `build` and `refine` both read them.
//!
//! Format (one item per line, `#` starts a comment):
//!   block <id> <name> <size hex>
//!   anchor <id> <offset hex> <bytes hex>
//!   <id> <offset hex> [name]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use kirikae_loader::Executable;

#[derive(Default, Debug)]
pub struct Seeds {
    /// guest addresses of the listed functions that are code in this dump
    pub addresses: Vec<u64>,
    /// (block id in its file, file:block label, guest base, size), for the map Ghidra's import script reads
    pub blocks: Vec<(u32, String, u64, u64)>,
    /// blocks whose anchors were not found (another dump, version or module)
    pub unmatched: Vec<String>,
    pub names: usize,
}

struct Block {
    name: String,
    size: u64,
    anchors: Vec<(u64, Vec<u8>)>,
    funcs: Vec<u64>,
}

fn hex(s: &str) -> Option<u64> {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).ok()
}

fn bytes(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok()).collect()
}

fn parse(text: &str) -> Result<(BTreeMap<u32, Block>, usize), String> {
    let mut blocks: BTreeMap<u32, Block> = BTreeMap::new();
    let mut names = 0;
    for (n, line) in text.lines().enumerate() {
        let data = line.split('#').next().unwrap_or_default().trim();
        if data.is_empty() {
            continue;
        }
        let f: Vec<&str> = data.split_whitespace().collect();
        let bad = || format!("line {}: cannot read `{data}`", n + 1);
        match f[0] {
            "block" if f.len() >= 4 => {
                let id: u32 = f[1].parse().map_err(|_| bad())?;
                let size = hex(f[3]).ok_or_else(bad)?;
                blocks.insert(id, Block { name: f[2].to_string(), size, anchors: Vec::new(), funcs: Vec::new() });
            }
            "anchor" if f.len() >= 4 => {
                let id: u32 = f[1].parse().map_err(|_| bad())?;
                let off = hex(f[2]).ok_or_else(bad)?;
                let b = bytes(f[3]).ok_or_else(bad)?;
                blocks.get_mut(&id).ok_or_else(bad)?.anchors.push((off, b));
            }
            _ if f.len() >= 2 => {
                let id: u32 = f[0].parse().map_err(|_| bad())?;
                let off = hex(f[1]).ok_or_else(bad)?;
                if f.len() > 2 {
                    names += 1;
                }
                blocks.get_mut(&id).ok_or_else(bad)?.funcs.push(off);
            }
            _ => return Err(bad()),
        }
    }
    Ok((blocks, names))
}

/// Every 4-aligned place in the dump's code where `pat` occurs (up to 2: one is all we want).
fn find(exe: &Executable, pat: &[u8]) -> Vec<u64> {
    let mut hits = Vec::new();
    if pat.len() < 16 {
        return hits;
    }
    let head = u32::from_le_bytes([pat[0], pat[1], pat[2], pat[3]]);
    for m in &exe.modules {
        let img = &m.image;
        let start = (img.text.start - img.base) as usize;
        let end = ((img.text.end - img.base) as usize).min(img.memory.len());
        let mem = &img.memory;
        let mut i = start;
        while i + pat.len() <= end {
            if u32::from_le_bytes([mem[i], mem[i + 1], mem[i + 2], mem[i + 3]]) == head && &mem[i..i + pat.len()] == pat {
                hits.push(img.base + i as u64);
                if hits.len() > 1 {
                    return hits;
                }
            }
            i += 4;
        }
    }
    hits
}

/// Seeds files for a build: `explicit` (a file or a folder), else every `*.ghidra-seeds.txt` in the output folder
/// and next to the input.
pub fn discover(explicit: Option<&Path>, input: &Path, out_dir: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    match explicit {
        Some(p) if p.is_file() => return vec![p.to_path_buf()],
        Some(p) => dirs.push(p.to_path_buf()),
        None => {
            dirs.push(out_dir.to_path_buf());
            if input.is_dir() {
                dirs.push(input.to_path_buf());
            } else if let Some(parent) = input.parent() {
                dirs.push(parent.to_path_buf());
            }
        }
    }
    let mut files = Vec::new();
    for d in dirs {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_file() && p.file_name().is_some_and(|n| n.to_string_lossy().to_ascii_lowercase().ends_with(".ghidra-seeds.txt")) {
                files.push(p);
            }
        }
    }
    files.sort();
    files.dedup();
    files
}

/// Reads the seeds files and turns them into guest addresses of this dump.
pub fn load(exe: &Executable, files: &[PathBuf]) -> Result<Seeds, String> {
    let space = kirikae_recomp::discover::CodeSpace::new(exe.modules.iter().map(|m| &m.image).collect());
    let mut out = Seeds::default();
    for file in files {
        let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
        let (blocks, names) = parse(&text).map_err(|e| format!("{}: {e}", file.display()))?;
        out.names += names;
        for (gid, b) in blocks {
            // every anchor that occurs exactly once must give the same block base
            let mut base: Option<u64> = None;
            let mut conflict = false;
            for (off, pat) in &b.anchors {
                let hits = find(exe, pat);
                if hits.len() == 1 {
                    let candidate = hits[0].wrapping_sub(*off);
                    match base {
                        None => base = Some(candidate),
                        Some(x) if x != candidate => conflict = true,
                        _ => {}
                    }
                }
            }
            let label = format!("{}:{}", file.file_name().unwrap_or_default().to_string_lossy(), b.name);
            let Some(base) = base.filter(|_| !conflict) else {
                out.unmatched.push(label);
                continue;
            };
            out.blocks.push((gid, label, base, b.size));
            for off in b.funcs {
                let a = base.wrapping_add(off);
                if off < b.size && a % 4 == 0 && space.is_code(a) {
                    out.addresses.push(a);
                }
            }
        }
    }
    out.addresses.sort_unstable();
    out.addresses.dedup();
    Ok(out)
}

/// The map Ghidra's ImportKirikaeMissing.java reads to turn guest addresses back into Ghidra addresses.
pub fn write_map(path: &Path, seeds: &Seeds) -> Result<(), String> {
    let mut text = String::from("# switchrecomp: guest address of each seeds block (block <id> <guest base> <size> <file:block>)\n");
    for (gid, label, base, size) in &seeds.blocks {
        text.push_str(&format!("block {gid} {base:x} {size:x} {label}\n"));
    }
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_blocks_anchors_and_functions() {
        let t = "# ghidra-seeds v1\nblock 0 .text 1000\nanchor 0 10 fd7bbfa9fd030091\n0 10 nn::os::Foo\n0 20\n";
        let (b, names) = parse(t).unwrap();
        assert_eq!(names, 1);
        let blk = &b[&0];
        assert_eq!(blk.size, 0x1000);
        assert_eq!(blk.anchors[0].0, 0x10);
        assert_eq!(blk.anchors[0].1, vec![0xfd, 0x7b, 0xbf, 0xa9, 0xfd, 0x03, 0x00, 0x91]);
        assert_eq!(blk.funcs, vec![0x10, 0x20]);
    }

    #[test]
    fn rejects_unknown_block() {
        assert!(parse("3 10\n").is_err());
    }

    fn hello() -> Executable {
        let image = kirikae_loader::load(&kirikae_testkit::hello_nro(), kirikae_loader::LOAD_BASE).unwrap();
        Executable { modules: vec![kirikae_loader::Module { name: "main".into(), image }], ..Default::default() }
    }

    /// An export of the same code, placed at another tool's base, lands on Kirikae's addresses.
    #[test]
    fn maps_blocks_by_anchor() {
        let exe = hello();
        let img = &exe.modules[0].image;
        let text = (img.text.start - img.base) as usize;
        let size = img.text.end - img.text.start;
        let n = 64.min(size as usize);
        let anchor: String = img.memory[text..text + n].iter().map(|b| format!("{b:02x}")).collect();
        let file = std::env::temp_dir().join(format!("srt-test-{}.ghidra-seeds.txt", std::process::id()));
        std::fs::write(&file, format!("# test\nblock 0 .text {size:x}\nanchor 0 0 {anchor}\n0 0 entry\n0 {:x}\n", size + 0x100)).unwrap();
        let s = load(&exe, &[file.clone()]).unwrap();
        std::fs::remove_file(&file).ok();
        assert!(s.unmatched.is_empty(), "{:?}", s.unmatched);
        assert_eq!(s.blocks.len(), 1);
        assert_eq!(s.blocks[0].2, img.text.start, "block base is .text in Kirikae's layout");
        assert_eq!(s.addresses, vec![img.text.start], "the out-of-block offset is dropped");
        assert_eq!(s.names, 1);
    }

    /// Functions Kirikae already reaches (entries, or code inside a reached function) add nothing, so
    /// already-found functions compile exactly as before.
    #[test]
    fn reached_code_is_left_alone() {
        use kirikae_recomp::discover::{build_function, find_entries, CodeSpace};
        let exe = hello();
        let space = CodeSpace::new(exe.modules.iter().map(|m| &m.image).collect());
        let (entries, _) = find_entries(&space, &kirikae_recomp::project::seeds(&exe));
        let mut candidates: Vec<u64> = entries.iter().copied().collect();
        for &e in &entries {
            for b in &build_function(&space, e, &entries).blocks {
                if b.insns.len() >= 2 {
                    candidates.push(b.start + 4);
                }
            }
        }
        assert!(candidates.len() > entries.len(), "the test binary has multi-instruction blocks");
        let mut a = crate::seeds::analyse(&exe, &[], false);
        assert_eq!(crate::seeds::add_outside(&exe, &[], &mut a, &candidates), 0);
        assert!(a.extra.is_empty());
    }

    /// Anchors from another binary never match: the block is reported, nothing is seeded.
    #[test]
    fn foreign_blocks_are_skipped() {
        let exe = hello();
        let file = std::env::temp_dir().join(format!("srt-test-foreign-{}.ghidra-seeds.txt", std::process::id()));
        let junk = "a1b2c3d4".repeat(8);
        std::fs::write(&file, format!("block 0 .text 1000\nanchor 0 0 {junk}\n0 0\n")).unwrap();
        let s = load(&exe, &[file.clone()]).unwrap();
        std::fs::remove_file(&file).ok();
        assert_eq!(s.unmatched.len(), 1);
        assert!(s.addresses.is_empty());
    }
}
