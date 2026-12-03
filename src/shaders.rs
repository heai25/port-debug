//! `switchrecomp shaders <dump> <out dir> [--all-files]`: every compiled GPU shader program in a game's RomFS,
//! run through Kirikae's shader translator the way the game's draws would be, and the SPIR-V checked with
//! `spirv-val` (Vulkan SDK) when it is installed.
//!
//! Programs are found by their shader program header (SPH): v3 (0x50 bytes) on Switch games, which the GPU runs
//! as Maxwell SM5x code, and v4 (0x80 bytes) on Switch 2 games (SM86, transcoded to Maxwell first). A candidate
//! counts as a program only when it translates and its code reaches an EXIT. Shader archives are read raw and
//! inside zstd (.zs) and Yaz0 (.szs) compression. Compute programs carry no SPH, so they are not found here (the
//! runtime still reports their gaps in missing-code.txt).
//!
//! Writes <out>/shaders.tsv (one row per distinct program: stage, result, unsupported instructions, spirv-val
//! verdict, where it was found) and, for every program with a problem, its code as <out>/<hash>_<stage>.bin
//! (the corpus example's format: re-run them after a translator fix).

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};

use kirikae_loader::romfs;
use kirikae_maxwell::{translate, NoEnv, Options, Stage};

/// Names of the files worth opening: shader archives, and anything named after shaders.
fn is_shader_file(path: &str) -> bool {
    let p = path.to_ascii_lowercase();
    let exts = [".bnsh", ".bfsha", ".nushdb", ".sharcb", ".shb", ".bfshd", ".nvn", ".bnsh.zs", ".bfsha.zs", ".nushdb.zs", ".sharcb.zs", ".zs.nvn"];
    exts.iter().any(|e| p.ends_with(e)) || p.contains("shader") || p.contains("shdr") || p.contains("_nvn") || p.contains(".nin_nx_nvn")
}

/// zstd dictionaries a game ships (Tears of the Kingdom: Pack/ZsDic.pack.zs, a SARC of .zsdic files); its
/// compressed files name the dictionary they need.
static DICTS: std::sync::OnceLock<Vec<Vec<u8>>> = std::sync::OnceLock::new();

fn load_dicts(files: &[romfs::FileEntry], reader: &mut romfs::Reader) -> Vec<Vec<u8>> {
    let mut dicts = Vec::new();
    for f in files.iter().filter(|f| f.path.to_ascii_lowercase().ends_with("zsdic.pack.zs") || f.path.to_ascii_lowercase().ends_with(".zsdic")) {
        let mut raw = vec![0u8; f.size as usize];
        if reader.read_at(f.offset, &mut raw).is_err() {
            continue;
        }
        let data = unzstd(&raw, &[]).unwrap_or(raw);
        if data.starts_with(&[0x37, 0xA4, 0x30, 0xEC]) {
            dicts.push(data);
        } else if data.starts_with(b"SARC") {
            // SARC: data offset at 0x0C; SFAT at 0x14 with node count at +6, nodes of 0x10 (data start/end at +8/+12)
            let u32le = |o: usize| data.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
            let u16le = |o: usize| data.get(o..o + 2).map(|b| u16::from_le_bytes(b.try_into().unwrap()) as usize);
            let (Some(base), Some(count)) = (u32le(0x0C), u16le(0x14 + 6)) else { continue };
            for k in 0..count {
                let node = 0x14 + 0x0C + k * 0x10;
                if let (Some(s), Some(e)) = (u32le(node + 8), u32le(node + 12))
                    && let Some(blob) = data.get(base + s..base + e)
                    && blob.starts_with(&[0x37, 0xA4, 0x30, 0xEC])
                {
                    dicts.push(blob.to_vec());
                }
            }
        }
    }
    dicts
}

fn unzstd(data: &[u8], dicts: &[Vec<u8>]) -> Option<Vec<u8>> {
    let mut fd = ruzstd::decoding::FrameDecoder::new();
    for d in dicts {
        if let Ok(dict) = ruzstd::decoding::Dictionary::decode_dict(d) {
            let _ = fd.add_dict(dict);
        }
    }
    let mut out = Vec::new();
    let d = ruzstd::decoding::StreamingDecoder::new_with_decoder(data, fd).ok()?;
    d.take(256 << 20).read_to_end(&mut out).ok()?;
    (!out.is_empty()).then_some(out)
}

fn decompress(name: &str, data: Vec<u8>) -> Vec<u8> {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".zs") || data.starts_with(&[0x28, 0xB5, 0x2F, 0xFD]) {
        if let Some(out) = unzstd(&data, DICTS.get().map_or(&[][..], |d| &d[..])) {
            return out;
        }
    }
    if data.starts_with(b"Yaz0") {
        if let Some(out) = yaz0(&data) {
            return out;
        }
    }
    data
}

fn yaz0(src: &[u8]) -> Option<Vec<u8>> {
    let size = u32::from_be_bytes(src.get(4..8)?.try_into().ok()?) as usize;
    let mut out = Vec::with_capacity(size);
    let mut i = 16;
    while out.len() < size {
        let code = *src.get(i)?;
        i += 1;
        for bit in (0..8).rev() {
            if out.len() >= size {
                break;
            }
            if code >> bit & 1 == 1 {
                out.push(*src.get(i)?);
                i += 1;
            } else {
                let (b1, b2) = (*src.get(i)? as usize, *src.get(i + 1)? as usize);
                i += 2;
                let dist = ((b1 & 0xf) << 8 | b2) + 1;
                let len = if b1 >> 4 == 0 {
                    let n = *src.get(i)? as usize + 0x12;
                    i += 1;
                    n
                } else {
                    (b1 >> 4) + 2
                };
                let start = out.len().checked_sub(dist)?;
                for k in 0..len {
                    let b = out[start + k];
                    out.push(b);
                }
            }
        }
    }
    Some(out)
}

/// The stage, header size and SM70 flag a shader program header at the start of `b` describes, if it is one.
fn sph(b: &[u8]) -> Option<(Stage, usize, bool)> {
    let w0 = u32::from_le_bytes(b.get(..4)?.try_into().ok()?);
    let (sph_type, version, shader_type) = (w0 & 0x1f, (w0 >> 5) & 0x1f, (w0 >> 10) & 0xf);
    let stage = match (sph_type, shader_type) {
        (1, 1) => Stage::Vertex,
        (2, 5) => Stage::Fragment,
        _ => return None,
    };
    // stream-out mask (28..31) and the bits above the kill/store flags are 0 in every program we know of
    if w0 >> 28 != 0 {
        return None;
    }
    match version {
        3 => Some((stage, 0x50, false)),
        4 => Some((stage, 0x80, true)),
        _ => None,
    }
}

#[derive(Default)]
struct Program {
    stage: String,
    sm70: bool,
    result: String,
    unsupported: Vec<&'static str>,
    spirv_val: String,
    instructions: u32,
    found_in: String,
    count: u32,
}

/// Gaps that come from the static scan having no run-time state (jump tables and buffer addresses live in
/// constant buffers the game fills while it runs; the runtime resolves them), not from the translator.
fn needs_runtime(gap: &str) -> bool {
    gap.starts_with("brx") || gap.contains("unknown buffer") || gap.starts_with("bindless constant buffer")
}

struct Scan<'a> {
    out: &'a Path,
    spirv_val: Option<std::path::PathBuf>,
    programs: HashMap<u64, Program>,
    opened: usize,
    bytes: u64,
}

impl Scan<'_> {
    /// Every program in one file's bytes.
    fn buffer(&mut self, data: &[u8], label: &str) {
        self.opened += 1;
        self.bytes += data.len() as u64;
        let mut off = 0usize;
        while off + 0x90 <= data.len() {
            let Some((stage, hsize, sm70)) = sph(&data[off..]) else {
                off += 16;
                continue;
            };
            // the program: from its header to at most 256 KiB on (control flow ends it)
            let end = (off + hsize + (256 << 10)).min(data.len());
            let code = &data[off..end];
            let opts = Options { sm70, local_size: [8, 8, 1], ..Options::new(stage, 0) };
            let res = std::panic::catch_unwind(|| translate(code, &opts, &NoEnv));
            let Ok(Ok(shader)) = res else {
                off += 16;
                continue;
            };
            let insns: u32 = shader.mnemonics.iter().map(|m| m.1).sum();
            // random bytes that happen to look like a header decode to unknown opcodes or never reach EXIT
            if !shader.mnemonics.iter().any(|m| m.0 == "exit") || insns < 4 || shader.unsupported.iter().any(|u| u.starts_with("(unknown")) {
                off += 16;
                continue;
            }
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for w in &shader.spirv {
                h = (h ^ *w as u64).wrapping_mul(0x100_0000_01b3);
            }
            let mut gaps = shader.unsupported.clone();
            gaps.sort_unstable();
            gaps.dedup();
            for g in &gaps {
                for b in g.bytes() {
                    h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
                }
            }
            let (out, spirv_val) = (self.out, self.spirv_val.clone());
            let p = self.programs.entry(h).or_insert_with(|| {
                let stage_name = format!("{stage:?}").to_lowercase();
                let verdict = spirv_val.as_ref().map_or_else(|| "not run".to_string(), |v| validate(v, out, h, &shader.spirv));
                let translator_gaps: Vec<&'static str> = gaps.iter().copied().filter(|g| !needs_runtime(g)).collect();
                let result = if !translator_gaps.is_empty() {
                    "unsupported"
                } else if !gaps.is_empty() {
                    "needs run-time constants"
                } else {
                    "ok"
                };
                if result == "unsupported" || verdict.starts_with("invalid") {
                    let keep = (hsize + insns as usize * 8 * 4 / 3 + 0x100).min(code.len());
                    let _ = std::fs::write(out.join(format!("{h:016x}_{stage_name}{}.bin", if sm70 { "_sm70" } else { "" })), &code[..keep]);
                }
                Program {
                    stage: stage_name,
                    sm70,
                    result: result.into(),
                    unsupported: gaps.clone(),
                    spirv_val: verdict,
                    instructions: insns,
                    found_in: format!("{label}+{off:#x}"),
                    count: 0,
                }
            });
            p.count += 1;
            off += hsize + 64;
            off = off.next_multiple_of(16);
        }
    }
}

/// A big packed archive (Smash Ultimate's data.arc): its files are zstd frames, so find each frame's magic and
/// scan what it decompresses to.
fn scan_packed(scan: &mut Scan, reader: &mut romfs::Reader, f: &romfs::FileEntry) {
    const CHUNK: usize = 64 << 20;
    const OVERLAP: usize = 32 << 20;
    let mut pos = 0u64;
    let mut buf = vec![0u8; CHUNK + OVERLAP];
    while pos < f.size {
        let n = ((f.size - pos) as usize).min(buf.len());
        if reader.read_at(f.offset + pos, &mut buf[..n]).is_err() {
            break;
        }
        let data = &buf[..n];
        let mut i = 0usize;
        let limit = if pos + n as u64 >= f.size { n } else { CHUNK.min(n) };
        // programs stored uncompressed in the archive
        scan.buffer(&data[..n.min(limit + 0x40000)], &format!("{}@{pos:#x}", f.path));
        scan.opened -= 1;
        while i + 4 <= limit {
            if data[i..i + 4] == [0x28, 0xB5, 0x2F, 0xFD] {
                let mut out = Vec::new();
                if let Ok(d) = ruzstd::decoding::StreamingDecoder::new(&data[i..]) {
                    let _ = d.take(48 << 20).read_to_end(&mut out);
                }
                if out.len() >= 0x100 {
                    scan.buffer(&out, &format!("{}@{:#x}", f.path, pos + i as u64));
                }
            }
            i += 1;
        }
        pos += limit as u64;
    }
}

pub fn run(dump: &Path, out: &Path, all_files: bool) -> Result<(), String> {
    let loaded = crate::input::load(dump)?;
    let title = crate::input::title_name(&loaded.exe).unwrap_or_else(|| dump.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
    let rf = loaded.exe.romfs.as_ref().ok_or("this dump has no RomFS (dump the game's RomFS too)")?;
    let mut reader = romfs::Reader::open(rf).map_err(|e| format!("RomFS: {e:?}"))?;
    let files = romfs::list(&mut reader, usize::MAX).map_err(|e| format!("RomFS: {e:?}"))?;
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let dicts = load_dicts(&files, &mut reader);
    if !dicts.is_empty() {
        println!("  {} zstd dictionaries loaded from the RomFS", dicts.len());
    }
    let _ = DICTS.set(dicts);
    let mut scan = Scan { out, spirv_val: which_spirv_val(), programs: HashMap::new(), opened: 0, bytes: 0 };
    let started = std::time::Instant::now();
    for f in &files {
        let packed = f.size > 1 << 30 && f.path.to_ascii_lowercase().ends_with(".arc");
        if packed {
            scan_packed(&mut scan, &mut reader, f);
            continue;
        }
        if !(all_files || is_shader_file(&f.path)) || f.size == 0 || f.size > 1 << 30 {
            continue;
        }
        let mut data = vec![0u8; f.size as usize];
        if reader.read_at(f.offset, &mut data).is_err() {
            continue;
        }
        let data = decompress(&f.path, data);
        scan.buffer(&data, &f.path);
    }
    // engines that pack everything into big archives (Unreal .pak, Game Freak .trpfs, ...): stream through every
    // large file for programs stored raw or in zstd frames
    if scan.programs.is_empty() {
        for f in files.iter().filter(|f| f.size > 1 << 20) {
            let lower = f.path.to_ascii_lowercase();
            if [".mp4", ".bnk", ".wem", ".webm", ".bk2", ".usm", ".opus", ".bfstm", ".bwav"].iter().any(|e| lower.ends_with(e)) {
                continue;
            }
            scan_packed(&mut scan, &mut reader, f);
            scan.opened += 1;
        }
    }
    let (keep_sm70, dropped) = keep_one_kind(&mut scan, out);
    let (opened, bytes_scanned) = (scan.opened, scan.bytes);
    if scan.programs.is_empty() {
        // what the RomFS holds instead: the most common file types
        let mut kinds: BTreeMap<String, (u32, u64)> = BTreeMap::new();
        for f in &files {
            let name = f.path.rsplit('/').next().unwrap_or("");
            let ext = name.find('.').map_or("(none)".to_string(), |i| name[i..].to_ascii_lowercase());
            let e = kinds.entry(ext).or_default();
            e.0 += 1;
            e.1 += f.size;
        }
        let mut k: Vec<_> = kinds.into_iter().collect();
        k.sort_by(|a, b| b.1.1.cmp(&a.1.1));
        println!("  no shader programs found in {} RomFS files; largest file types:", files.len());
        for (ext, (n, size)) in k.iter().take(12) {
            println!("    {ext:<28} {n:>7} files {:>9.1} MB", *size as f64 / 1e6);
        }
    }
    write_report(scan, &title, opened, bytes_scanned, started, keep_sm70, dropped)
}

/// Every program in a folder of shader dumps: the `<addr>_<stage>.code.bin` files the runtime writes
/// with `KIRIKAE_DUMP_SHADERS=1`. Games that build their shader programs at run time (Metroid Prime
/// Remastered keeps them in code, not in RomFS files) are only visible this way.
pub fn run_dir(dir: &Path, out: &Path) -> Result<(), String> {
    let started = std::time::Instant::now();
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let title = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| dir.display().to_string());
    let mut scan = Scan { out, spirv_val: which_spirv_val(), programs: HashMap::new(), opened: 0, bytes: 0 };
    let mut files: Vec<_> = walk(dir)
        .filter(|p| p.extension().is_some_and(|e| e == "bin") && p.file_name().is_some_and(|n| n.to_string_lossy().ends_with(".code.bin")))
        .collect();
    files.sort();
    for f in files {
        let Ok(data) = std::fs::read(&f) else { continue };
        scan.buffer(&data, &f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
    }
    let (keep_sm70, dropped) = keep_one_kind(&mut scan, out);
    let (opened, bytes_scanned) = (scan.opened, scan.bytes);
    if scan.programs.is_empty() {
        println!("  no shader programs in the {} dump files under {}", scan.opened, dir.display());
    }
    write_report(scan, &title, opened, bytes_scanned, started, keep_sm70, dropped)
}

fn walk(dir: &Path) -> impl Iterator<Item = PathBuf> {
    fn go(dir: &Path, out: &mut Vec<PathBuf>) {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.filter_map(|e| e.ok()) {
                let p = e.path();
                if p.is_dir() {
                    go(&p, out);
                } else {
                    out.push(p);
                }
            }
        }
    }
    let mut v = Vec::new();
    go(dir, &mut v);
    v.into_iter()
}

/// A game's GPU runs one kind of code: keep the kind most of its programs are, drop the stray other kind.
fn keep_one_kind(scan: &mut Scan, out: &Path) -> (bool, usize) {
    let v4 = scan.programs.values().filter(|p| p.sm70).count();
    let v3 = scan.programs.len() - v4;
    let keep_sm70 = v4 > v3;
    let dropped = if keep_sm70 { v3 } else { v4 };
    scan.programs.retain(|h, p| {
        let keep = p.sm70 == keep_sm70;
        if !keep {
            let _ = std::fs::remove_file(out.join(format!("{h:016x}.spv")));
            let _ = std::fs::remove_file(out.join(format!("{h:016x}_{}{}.bin", p.stage, if p.sm70 { "_sm70" } else { "" })));
        }
        keep
    });
    (keep_sm70, dropped)
}

/// The table, worst first, plus the summary of gaps shared by every program.
fn write_report(scan: Scan, title: &str, opened: usize, bytes_scanned: u64, started: std::time::Instant, keep_sm70: bool, dropped: usize) -> Result<(), String> {
    let programs = scan.programs;
    let mut rows: Vec<(&u64, &Program)> = programs.iter().collect();
    rows.sort_by_key(|(_, p)| (p.result == "ok" && !p.spirv_val.starts_with("invalid"), p.result != "unsupported", p.stage.clone()));
    let mut tsv = String::from("game\thash\tstage\tgpu\tresult\tunsupported\tspirv_val\tinstructions\tcopies\tfound_in\n");
    let mut gaps: BTreeMap<&str, u32> = BTreeMap::new();
    let (mut ok, mut partial, mut runtime, mut invalid) = (0, 0, 0, 0);
    for (h, p) in &rows {
        for g in &p.unsupported {
            if !needs_runtime(g) {
                *gaps.entry(g).or_default() += 1;
            }
        }
        if p.spirv_val.starts_with("invalid") {
            invalid += 1;
        }
        match p.result.as_str() {
            "unsupported" => partial += 1,
            "ok" => ok += 1,
            _ => runtime += 1,
        }
        tsv.push_str(&format!(
            "{title}\t{h:016x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            p.stage,
            if p.sm70 { "Switch 2 (SM86)" } else { "Switch (Maxwell)" },
            p.result,
            p.unsupported.join(" "),
            p.spirv_val.replace(['\t', '\n'], " "),
            p.instructions,
            p.count,
            p.found_in
        ));
    }
    std::fs::write(scan.out.join("shaders.tsv"), tsv).map_err(|e| e.to_string())?;
    println!(
        "shaders: {title}: {} distinct {} programs in {opened} files ({:.0} MB scanned, {:.0}s): {ok} clean, {runtime} need run-time constants only, {partial} with unsupported instructions, {invalid} with invalid SPIR-V ({dropped} stray matches of the other GPU kind dropped)",
        programs.len(),
        if keep_sm70 { "Switch 2 (SM86)" } else { "Maxwell" },
        bytes_scanned as f64 / 1e6,
        started.elapsed().as_secs_f64()
    );
    let mut g: Vec<_> = gaps.into_iter().collect();
    g.sort_by(|a, b| b.1.cmp(&a.1));
    for (name, n) in g {
        println!("  unsupported {name}: {n} programs");
    }
    println!("  -> {}", scan.out.join("shaders.tsv").display());
    Ok(())
}

fn which_spirv_val() -> Option<std::path::PathBuf> {
    let sdk = std::env::var_os("VULKAN_SDK").map(|s| Path::new(&s).join("Bin").join("spirv-val.exe"));
    if let Some(p) = sdk.filter(|p| p.exists()) {
        return Some(p);
    }
    std::process::Command::new("spirv-val").arg("--version").output().ok().filter(|o| o.status.success()).map(|_| "spirv-val".into())
}

fn validate(tool: &Path, out: &Path, h: u64, spirv: &[u32]) -> String {
    let tmp = out.join(format!("{h:016x}.spv"));
    let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    if std::fs::write(&tmp, bytes).is_err() {
        return "not run".into();
    }
    let r = std::process::Command::new(tool).args(["--target-env", "vulkan1.2"]).arg(&tmp).output();
    let verdict = match r {
        Ok(o) if o.status.success() => {
            let _ = std::fs::remove_file(&tmp);
            "valid".to_string()
        }
        Ok(o) => {
            let msg = String::from_utf8_lossy(&o.stderr).lines().chain(String::from_utf8_lossy(&o.stdout).lines()).find(|l| l.contains("error")).unwrap_or("").chars().take(200).collect::<String>();
            format!("invalid: {msg}")
        }
        Err(_) => "not run".into(),
    };
    verdict
}
