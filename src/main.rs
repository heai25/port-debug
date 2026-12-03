//! switchrecomp: decomp/recomp front end for Nintendo Switch dumps, built on Kirikae.
//!
//! inspect -> extract -> build (AArch64 -> Cranelift -> native .exe) -> play -> refine (profile-guided rebuild)

mod crypto;
mod doctor;
mod ghidra;
mod ehcheck;
mod input;
mod library;
mod linker;
mod seeds;
mod shaders;
mod sudachi;
mod toolchain;

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use kirikae_a64::{lift, Control};
use kirikae_recomp::discover::CodeSpace;
use kirikae_recomp::project::{self, build as kirikae_build, default_profile, Backend, BuildOptions};

use library::{Game, Library};

const USAGE: &str = "\
switchrecomp: turn your own Switch game dumps into native PC executables (powered by Kirikae)

usage:
  switchrecomp                               interactive menu
  switchrecomp <dump>                        same as `build <dump>` (drag a dump onto the exe)
  switchrecomp doctor                        check Rust, MSVC, Vulkan and build paths
  switchrecomp inspect <dump>                what the dump is, its title, modules and code coverage
  switchrecomp extract <dump> <dir>          write <dir>/exefs and <dir>/romfs
  switchrecomp build <dump> [--name <n>] [-o <dir>] [-j <jobs>] [--fresh] [--fast-regs]
                     [--no-seed] [--ghidra-seeds <file|dir>] [--no-ghidra] [--linker auto|lld|msvc]
                                             recompile into games/<name>/<name>.exe
                                             --fresh      ignore the saved play profile
                                             --fast-regs  keep guest registers in host registers
                                                          (faster game code; experimental in Kirikae)
                                             --no-seed    only Kirikae's own entry points (no extra
                                                          seeds from symbols and prologues)
                                             --ghidra-seeds  functions found by Ghidra (ExportKirikaeSeeds.java)
                                                          or arm_find.py --seed; default: any
                                                          *.ghidra-seeds.txt in the game's folder or next
                                                          to the dump, also on refine (--no-ghidra skips)
                                             --linker     LLD links several times faster (default:
                                                          auto = LLD when it works, else link.exe)
  switchrecomp refine <game> [--linker ...]  rebuild using what the last play session had to
                                             interpret, so more code runs natively. Skips the
                                             rebuild when nothing new was played (--force builds
                                             anyway), then starts the new exe for 20 s and puts
                                             the old one back if it crashes (--no-check skips that)
  switchrecomp remove <game>                 take a game off the list (its files stay)
  switchrecomp play <game> [--stats] [--vsync] [--handheld]
  switchrecomp coverage <game>               summary of the services/SVCs/shaders the game used
  switchrecomp list                          games you have built
  switchrecomp syms <dump> [pattern]         exported function symbols
  switchrecomp scan <folder>... [--json]     list the dumps in folders: what each is and whether it can be built
  switchrecomp sudachi                       where Sudachi puts its ExeFS / RomFS dumps (they can be built from there)
  switchrecomp decrypt <nsp|nsz|xci|xcz|nca> [-o <dir>] [--keys <dir|prod.keys>] [--update <update.nsp|nsz>] [--no-romfs] [--force]
                                             --update: apply an update (code from the update, RomFS patched)
                                             decrypt your own dump with your prod.keys/title.keys into
                                             <dump>.decrypted (exefs, romfs.bin, control.nacp); every
                                             ExeFS block is checked against its SHA-256 hash
  switchrecomp keys [--keys <dir|prod.keys>]  which key files are used and what they cover (no key values)

<dump> is an NSP, NSZ, XCI or XCZ (encrypted ones are decrypted with your keys first), a folder with
exefs/ (+ romfs/), an NSO or an NRO. Only use games and keys dumped from your own console,
and the executables it produces must not be shared.";

fn main() -> ExitCode {
    toolchain::prepare();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        None => menu(),
        Some("doctor") => cmd_doctor(),
        Some("inspect" | "info") => cmd_inspect(&args[1..]),
        Some("extract") => cmd_extract(&args[1..]),
        Some("build") => cmd_build(&args[1..]),
        Some("refine") => cmd_refine(&args[1..]),
        Some("play" | "run") => cmd_play(&args[1..]),
        Some("coverage") => cmd_coverage(&args[1..]),
        Some("list" | "ls") => cmd_list(),
        Some("remove" | "rm") => cmd_remove(&args[1..]),
        Some("syms") => cmd_syms(&args[1..]),
        Some("scan") => cmd_scan(&args[1..]),
        Some("sudachi") => cmd_sudachi(),
        Some("decrypt") => cmd_decrypt(&args[1..]),
        Some("keys") => cmd_keys(&args[1..]),
        Some("dumpmods") => {
            // research aid: each module's loaded image (NSOs decompressed) as <dir>/<name>.bin, plus their bases
            parse(&args[1..]).and_then(|a| {
                let loaded = input::load(Path::new(a.arg(0, "dump")?))?;
                let dir = PathBuf::from(a.arg(1, "dir")?);
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                let mut index = String::new();
                for m in &loaded.exe.modules {
                    std::fs::write(dir.join(format!("{}.bin", m.name)), &m.image.memory).map_err(|e| e.to_string())?;
                    index.push_str(&format!("{} {:#x} text {:#x}-{:#x}\n", m.name, m.image.base, m.image.text.start, m.image.text.end));
                }
                std::fs::write(dir.join("modules.txt"), &index).map_err(|e| e.to_string())?;
                print!("{index}");
                Ok(())
            })
        }
        Some("missing") => cmd_missing(&args[1..]),
        Some("shaders") => parse(&args[1..]).and_then(|a| shaders::run(Path::new(a.arg(0, "dump")?), Path::new(a.arg(1, "out dir")?), a.flag("--all-files"))),
        Some("seedcheck") => {
            // accuracy of code detection against the unwind tables (SWITCHRECOMP_SEEDS_LEGACY=1: the old rules)
            parse(&args[1..]).and_then(|a| {
                let loaded = input::load(Path::new(a.arg(0, "dump")?))?;
                let t = Instant::now();
                let an = seeds::analyse(&loaded.exe, &[], true);
                let images: Vec<&kirikae_loader::Image> = loaded.exe.modules.iter().map(|m| &m.image).collect();
                let s = ehcheck::score(&images, &an.extra, &an.entries_after);
                let pct = |n: usize, d: usize| 100.0 * n as f64 / d.max(1) as f64;
                println!(
                    "seedcheck{}: {} from unwind tables, {} guesses rejected | {} unwind-described functions | seeds scored {}: exact {} ({:.1}%), inside a function {} ({:.1}%), outside {} ({:.2}%) | described functions not found {} ({:.2}%) | code {:.2}% | {:.0}s",
                    if std::env::var_os("SWITCHRECOMP_SEEDS_LEGACY").is_some() { " (old rules)" } else { "" },
                    an.from_unwind,
                    an.rejected,
                    s.described,
                    s.seeds,
                    s.exact,
                    pct(s.exact, s.seeds),
                    s.inside,
                    pct(s.inside, s.seeds),
                    s.outside,
                    pct(s.outside, s.seeds),
                    s.missed,
                    pct(s.missed, s.described),
                    seeds::Analysis::pct(an.reachable_after, an.code_total()),
                    t.elapsed().as_secs_f64()
                );
                Ok(())
            })
        }
        Some("gaps") => {
            let r = parse(&args[1..]).and_then(|a| {
                let loaded = input::load(Path::new(a.arg(0, "dump")?))?;
                println!("{}", seeds::gap_report(&loaded.exe, &[]));
                Ok(())
            });
            r
        }
        Some("-h" | "--help" | "help") => {
            println!("{USAGE}");
            Ok(())
        }
        Some(path) if Path::new(path).exists() => {
            let r = cmd_build(&args);
            pause_if_double_clicked();
            r
        }
        Some(other) => Err(format!("unknown command `{other}`\n\n{USAGE}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("\nswitchrecomp: {e}");
            if args.len() == 1 && Path::new(&args[0]).exists() {
                pause_if_double_clicked();
            }
            ExitCode::FAILURE
        }
    }
}

// ---------------------------------------------------------------- argument parsing

const SWITCHES: &[&str] = &["--fresh", "--stats", "--vsync", "--handheld", "--headless", "--json", "--fast-regs", "--no-seed", "--no-ghidra", "--no-romfs", "--no-check", "--force"];

struct Args {
    positional: Vec<String>,
    options: Vec<(String, String)>,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut out = Args { positional: Vec::new(), options: Vec::new() };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if SWITCHES.contains(&a.as_str()) {
            out.options.push((a.clone(), String::new()));
        } else if a.starts_with('-') && a.len() > 1 {
            let v = it.next().ok_or_else(|| format!("{a} needs a value"))?;
            out.options.push((a.clone(), v.clone()));
        } else {
            out.positional.push(a.clone());
        }
    }
    Ok(out)
}

impl Args {
    fn arg(&self, i: usize, what: &str) -> Result<&str, String> {
        self.positional.get(i).map(String::as_str).ok_or_else(|| format!("missing {what}\n\n{USAGE}"))
    }
    fn opt(&self, names: &[&str]) -> Option<&str> {
        self.options.iter().find(|(k, _)| names.contains(&k.as_str())).map(|(_, v)| v.as_str())
    }
    fn flag(&self, name: &str) -> bool {
        self.options.iter().any(|(k, _)| k == name)
    }
}

// ---------------------------------------------------------------- shared helpers

/// Short Cargo target folder so the MSVC linker stays under 260 characters.
pub fn build_target_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("CARGO_TARGET_DIR") {
        return PathBuf::from(dir).join("kirikae-games");
    }
    if cfg!(windows)
        && let Some(local) = std::env::var_os("LOCALAPPDATA")
    {
        return PathBuf::from(local).join("srt");
    }
    library::home().join("target-games")
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn pause_if_double_clicked() {
    if cfg!(windows) && std::env::var_os("PROMPT").is_none() {
        print!("\nPress Enter to close...");
        let _ = std::io::stdout().flush();
        let _ = std::io::stdin().lock().read_line(&mut String::new());
    }
}

fn game<'a>(lib: &'a Library, name: &str) -> Result<&'a Game, String> {
    lib.find(name).ok_or_else(|| {
        let names: Vec<&str> = lib.games.iter().map(|g| g.name.as_str()).collect();
        if names.is_empty() {
            format!("no game `{name}` (nothing built yet; run `switchrecomp build <dump>`)")
        } else {
            format!("no game `{name}` (built: {})", names.join(", "))
        }
    })
}

// ---------------------------------------------------------------- commands

fn cmd_doctor() -> Result<(), String> {
    println!("switchrecomp doctor\n");
    if doctor::report() {
        println!("\nEverything needed to recompile and play is in place.");
        Ok(())
    } else {
        Err("fix the items marked FAIL, then run `switchrecomp doctor` again".into())
    }
}

#[derive(Default)]
struct Coverage {
    words: u64,
    lifted: u64,
}

fn decoder_coverage(image: &kirikae_loader::Image) -> Coverage {
    let mut c = Coverage::default();
    let mut addr = image.text.start;
    while addr < image.text.end {
        let w = image.word(addr).unwrap_or(0);
        c.words += 1;
        if lift(addr, w).control() != Control::Undefined {
            c.lifted += 1;
        }
        addr += 4;
    }
    c
}

/// Whether the dump's program is 64-bit ARM, and how that was decided. main.npdm's META flags (byte 0xC) say it
/// when the ExeFS has one: bit 0 = 64-bit instructions, bits 1-3 = address space (0: 32-bit, 1: 36-bit,
/// 2: 32-bit without the reserved region, 3: 39-bit). Without an NPDM (a lone NSO/NRO), whichever decoder, A64 or
/// A32, makes sense of more of main's code. Kirikae's recompiler is 64-bit only: a 32-bit program (Mario Kart 8
/// Deluxe v1.0) builds into an exe with no reachable code, so builds refuse it.
pub(crate) fn program_arch(loaded: &input::Loaded) -> (bool, String) {
    if let kirikae_loader::package::Source::ExeFs(files, _, _) = &loaded.source {
        if let Some((_, b)) = files.iter().find(|(n, _)| n == "main.npdm") {
            if b.len() > 0xc && &b[..4] == b"META" {
                let f = b[0xc];
                let space = match (f >> 1) & 7 {
                    0 => "32-bit address space",
                    1 => "36-bit address space",
                    2 => "32-bit address space, no reserved region",
                    3 => "39-bit address space",
                    _ => "unknown address space",
                };
                return (f & 1 != 0, format!("{}-bit ({space}; main.npdm flags {f:#04x})", if f & 1 != 0 { 64 } else { 32 }));
            }
        }
    }
    let Some(m) = loaded.exe.modules.iter().find(|m| m.name == "main").or(loaded.exe.modules.first()) else {
        return (true, "64-bit (no code to check)".into());
    };
    let (is32, a64, a32, n) = module_votes(&m.image);
    (!is32, format!("{}-bit (no main.npdm; {a64} of {n} words decode as A64, {a32} as A32)", if is32 { 32 } else { 64 }))
}

/// One module's own architecture from its code: whichever decoder, A64 or A32, makes sense of more of the first
/// 200k words of .text (A32 must win clearly: A64 data words often decode as A32 too). Returns (is 32-bit, A64
/// words, A32 words, words read). The one test every command uses (program_arch, arch_conflicts, `missing`), so
/// they cannot disagree.
pub(crate) fn module_votes(m: &kirikae_loader::Image) -> (bool, u64, u64, u64) {
    let (mut a64, mut a32, mut n) = (0u64, 0u64, 0u64);
    let mut addr = m.text.start;
    while addr < m.text.end && n < 200_000 {
        if let Some(w) = m.word(addr) {
            n += 1;
            if lift(addr, w).control() != Control::Undefined {
                a64 += 1;
            }
            if kirikae_a64::a32::decode(addr as u32, w).is_ok() {
                a32 += 1;
            }
        }
        addr += 4;
    }
    (a32 > a64 + n / 10, a64, a32, n)
}

/// Modules whose code is not the program's architecture: an ExeFS put together from two versions (a 32-bit
/// v1.0 module next to a 64-bit update's main.npdm, as MK8's v4 folder once was). Empty when they all agree.
pub(crate) fn arch_conflicts(loaded: &input::Loaded, program_is64: bool) -> Vec<String> {
    loaded
        .exe
        .modules
        .iter()
        .filter(|m| m.image.text.end - m.image.text.start >= 0x1000) // too little code to judge
        .filter_map(|m| {
            let (is32, a64, a32, n) = module_votes(&m.image);
            (is32 == program_is64).then(|| format!("{} looks {}-bit ({a64} of {n} words decode as A64, {a32} as A32)", m.name, if is32 { 32 } else { 64 }))
        })
        .collect()
}

/// The error a build gives for a 32-bit program
fn refuse_32bit(path: &Path, how: &str) -> String {
    format!(
        "{}: the program is {how}. Kirikae recompiles 64-bit (AArch64) code only; a 32-bit program would build into an exe with no reachable code.\n\nIf this is a base game whose update is 64-bit (Mario Kart 8 Deluxe v1.0 is 32-bit, its v4.0.1+ updates are 64-bit), decrypt it with the update: `switchrecomp decrypt <base.nsp> --update <update.nsp>`, then build that folder.",
        path.display()
    )
}

/// `switchrecomp missing <dump> <out.tsv>`: every instruction the game's code uses that no backend implements
/// ("missing") or that runs through a runtime helper instead of native code ("helper"), per distinct
/// instruction word, with counts and the module (main, sdk, subsdkN). 64-bit modules: the code Kirikae compiles
/// (entry points, unwind tables, seeds). 32-bit modules: every word of .text through the A32 decoder, counting
/// only encodings it does not model (unallocated words there are mostly literal pools, not code).
fn cmd_missing(args: &[String]) -> Result<(), String> {
    let a = parse(args)?;
    let path = Path::new(a.arg(0, "dump")?);
    let out = PathBuf::from(a.arg(1, "out.tsv")?);
    let loaded = input::load(path)?;
    let exe = &loaded.exe;
    let title = input::title_name(exe).unwrap_or_else(|| path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
    let mut tsv = String::from("game\tarch\tkind\tword\tcount\tmodule\tfirst_addr\tnote\n");
    // 32-bit or 64-bit: the same per-module test builds use (module_votes)
    let is_a32 = |m: &kirikae_loader::Image| module_votes(m).0;
    let a32_mods: Vec<&kirikae_loader::package::Module> = exe.modules.iter().filter(|m| is_a32(&m.image)).collect();
    let mut summary = Vec::new();
    if a32_mods.len() < exe.modules.len() {
        let an = seeds::analyse(exe, &[], true);
        let c = seeds::census(exe, &an.entries_after);
        let mut rows: Vec<_> = c.words.iter().collect();
        rows.sort_by(|x, y| y.1.0.cmp(&x.1.0));
        for ((kind, w), (count, module, first)) in rows {
            tsv.push_str(&format!("{title}\tA64\t{kind}\t{w:08x}\t{count}\t{module}\t{first:#x}\t\n"));
        }
        for (name, n, h, x) in &c.modules {
            summary.push(format!("A64 {name:<10} native {n:>10}  helper {h:>9}  missing {x:>6}"));
        }
        summary.push(format!(
            "A64 total      native {:>10}  helper {:>9}  missing {:>6}  ({:.3}% native, {} distinct missing words, {} distinct helper words)",
            c.native,
            c.helper,
            c.missing,
            100.0 * c.native as f64 / (c.native + c.helper + c.missing).max(1) as f64,
            c.words.keys().filter(|k| k.0 == "missing").count(),
            c.words.keys().filter(|k| k.0 == "helper").count()
        ));
    }
    for m in a32_mods {
        let img = &m.image;
        let mut words: std::collections::HashMap<u32, (u64, u64)> = std::collections::HashMap::new();
        let (mut ok, mut unmodeled, mut other) = (0u64, 0u64, 0u64);
        let mut addr = img.text.start;
        while addr < img.text.end {
            if let Some(w) = img.word(addr) {
                match kirikae_a64::a32::decode(addr as u32, w) {
                    Ok(_) => ok += 1,
                    Err(kirikae_a64::a32::DecodeError::Unsupported) => {
                        unmodeled += 1;
                        let e = words.entry(w).or_insert((0, addr));
                        e.0 += 1;
                    }
                    Err(_) => other += 1,
                }
            }
            addr += 4;
        }
        let mut rows: Vec<_> = words.into_iter().collect();
        rows.sort_by(|x, y| y.1.0.cmp(&x.1.0));
        for (w, (count, first)) in rows {
            let note = kirikae_a64::a32::describe_unsupported(w).replace(['\t', '\n'], " ");
            tsv.push_str(&format!("{title}\tA32\tmissing\t{w:08x}\t{count}\t{}\t{first:#x}\t{note}\n", m.name));
        }
        summary.push(format!("A32 {:<10} decoded {ok:>10}  not modelled {unmodeled:>9}  unallocated/data {other:>8}", m.name));
    }
    std::fs::write(&out, tsv).map_err(|e| format!("{}: {e}", out.display()))?;
    println!("missing: {title}");
    for s in summary {
        println!("  {s}");
    }
    println!("  -> {}", out.display());
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let a = parse(args)?;
    let path = Path::new(a.arg(0, "dump")?);
    let kind = input::classify(path);
    println!("input    {}", path.display());
    println!("kind     {}", kind.label());
    if !kind.recompilable() {
        if let Some(fix) = kind.fix() {
            println!("\n{fix}");
        }
        return Ok(());
    }
    let loaded = input::load(path)?;
    let exe = &loaded.exe;
    if let Some(t) = input::title_name(exe) {
        println!("title    {t}");
    }
    if let Some(id) = exe.title_id {
        println!("title id {id:016X}");
    }
    let (is64, how) = program_arch(&loaded);
    println!("arch     {how}{}", if is64 { "" } else { "  <- not buildable: Kirikae recompiles 64-bit code only" });
    for c in arch_conflicts(&loaded, is64) {
        println!("arch     CONFLICT: {c}  <- modules from two versions; not buildable");
    }
    if let Some(n) = &exe.nacp {
        if !n.display_version.is_empty() {
            println!("version  {}", n.display_version);
        }
    }
    if let Some(r) = &exe.romfs {
        match kirikae_loader::romfs::Reader::open(r) {
            Ok(rd) => println!("romfs    {:.1} MiB", rd.size() as f64 / (1u64 << 20) as f64),
            Err(e) => println!("romfs    unreadable: {e}"),
        }
    } else {
        println!("romfs    none (the game may need it: dump it alongside exefs/)");
    }
    println!("entry    {:#x}\n", exe.entry);
    println!("{:<10} {:>18} {:>12} {:>10}", "module", "base", "code", "lifted");
    let mut total = Coverage::default();
    for m in &exe.modules {
        let c = decoder_coverage(&m.image);
        println!(
            "{:<10} {:>#18x} {:>9} KiB {:>9.2}%",
            m.name,
            m.image.base,
            (m.image.text.end - m.image.text.start) / 1024,
            100.0 * c.lifted as f64 / c.words.max(1) as f64
        );
        total.words += c.words;
        total.lifted += c.lifted;
    }
    println!(
        "\n{} instructions, {:.2}% handled by the static lifter (the rest runs through the runtime's SIMD helpers/interpreter)",
        total.words,
        100.0 * total.lifted as f64 / total.words.max(1) as f64
    );
    let t = Instant::now();
    let a = seeds::analyse(exe, &[], true);
    println!(
        "\nreachable from entry points    {:>6.2}% of instructions  ({} functions)",
        seeds::Analysis::pct(a.reachable_before, a.total),
        a.functions_before
    );
    println!(
        "with switchrecomp's seeds      {:>6.2}% of instructions  ({} functions: +{} from unwind tables, +{} exported symbols, +{} prologues in unreached code, +{} computed code addresses)  [{:.1}s]",
        seeds::Analysis::pct(a.reachable_after, a.total),
        a.functions_after,
        a.from_unwind,
        a.from_symbols,
        a.from_prologues,
        a.from_pointers,
        t.elapsed().as_secs_f64()
    );
    println!(
        "of real code                   {:>6.2}% of {} instructions  ({} unreached, plus {} words of padding between functions left out)",
        seeds::Analysis::pct(a.reachable_after, a.code_total()),
        a.code_total(),
        a.code_total() - a.reachable_after,
        a.padding
    );
    println!("what is left runs in the interpreter until a play session finds it (`refine`).");
    println!("\nready: `switchrecomp build \"{}\"`", path.display());
    Ok(())
}

fn cmd_extract(args: &[String]) -> Result<(), String> {
    let a = parse(args)?;
    let path = Path::new(a.arg(0, "dump")?);
    let out = PathBuf::from(a.arg(1, "output folder")?);
    let loaded = input::load(path)?;
    let kirikae_loader::Source::ExeFs(files, _, romfs) = &loaded.source else {
        return Err("this is a single executable, not a game dump with an ExeFS".into());
    };
    let exefs = out.join("exefs");
    std::fs::create_dir_all(&exefs).map_err(|e| format!("{}: {e}", exefs.display()))?;
    for (name, bytes) in files {
        std::fs::write(exefs.join(name), bytes).map_err(|e| format!("{name}: {e}"))?;
    }
    let mut count = 0usize;
    if let Some(romfs) = romfs {
        let mut r = kirikae_loader::romfs::Reader::open(romfs).map_err(|e| e.to_string())?;
        let all = kirikae_loader::romfs::list(&mut r, usize::MAX).map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; 1 << 20];
        for (i, f) in all.iter().enumerate() {
            let dest = out.join("romfs").join(f.path.trim_start_matches('/'));
            std::fs::create_dir_all(dest.parent().unwrap()).map_err(|e| e.to_string())?;
            let mut w = std::io::BufWriter::new(std::fs::File::create(&dest).map_err(|e| format!("{}: {e}", dest.display()))?);
            let mut done = 0u64;
            while done < f.size {
                let n = (f.size - done).min(buf.len() as u64) as usize;
                r.read_at(f.offset + done, &mut buf[..n]).map_err(|e| e.to_string())?;
                w.write_all(&buf[..n]).map_err(|e| e.to_string())?;
                done += n as u64;
            }
            count += 1;
            if i % 500 == 0 {
                eprint!("\rswitchrecomp: romfs {}/{}", i + 1, all.len());
            }
        }
        eprintln!();
    }
    println!("switchrecomp: wrote {} ExeFS files and {count} RomFS files to {}", files.len(), out.display());
    Ok(())
}

/// How to build a game
#[derive(Clone)]
struct BuildCfg {
    name: Option<String>,
    out: Option<PathBuf>,
    jobs: Option<usize>,
    /// ignore the play profile
    fresh: bool,
    /// add switchrecomp's extra seeds (exported symbols, prologues in unreached code)
    seed: bool,
    /// Kirikae's register cache in generated code
    fast_regs: bool,
    linker: linker::Choice,
    /// a seeds file or folder from Ghidra / arm_find.py (None: look in the output folder and next to the dump)
    ghidra_seeds: Option<PathBuf>,
    no_ghidra: bool,
}

impl Default for BuildCfg {
    fn default() -> BuildCfg {
        BuildCfg { name: None, out: None, jobs: None, fresh: false, seed: true, fast_regs: false, linker: linker::Choice::Auto, ghidra_seeds: None, no_ghidra: false }
    }
}

impl BuildCfg {
    fn from_args(a: &Args) -> Result<BuildCfg, String> {
        Ok(BuildCfg {
            name: a.opt(&["--name"]).map(String::from),
            out: a.opt(&["-o", "--out"]).map(PathBuf::from),
            jobs: a.opt(&["-j", "--jobs"]).map(|j| j.parse().map_err(|_| format!("bad job count `{j}`"))).transpose()?,
            fresh: a.flag("--fresh"),
            seed: !a.flag("--no-seed"),
            fast_regs: a.flag("--fast-regs"),
            linker: a.opt(&["--linker"]).map(linker::Choice::parse).transpose()?.unwrap_or(linker::Choice::Auto),
            ghidra_seeds: a.opt(&["--ghidra-seeds"]).map(PathBuf::from),
            no_ghidra: a.flag("--no-ghidra"),
        })
    }
}

/// A play profile tagged for another dump (left over from a build of a different dump or game
/// version) can never be compiled into this one, and `refine` would refuse it forever. Move it and
/// its tag aside (kept as `*.stale-<guest>`), so the next play session starts a profile for this dump.
fn retire_stale_profile(profile: &Path, identity: &str) {
    let tag = project::guest_tag_path(profile);
    let Ok(text) = std::fs::read_to_string(&tag) else { return };
    let found = text.trim().to_string();
    if found.is_empty() || found == identity {
        return;
    }
    let aside = |p: &Path| {
        let mut s = p.as_os_str().to_os_string();
        s.push(format!(".stale-{found}"));
        std::path::PathBuf::from(s)
    };
    if profile.is_file() {
        let _ = std::fs::rename(profile, aside(profile));
    }
    let _ = std::fs::rename(&tag, aside(&tag));
    eprintln!(
        "switchrecomp: the play profile {} was made by another dump ({found}; this one is {identity}). Moved it aside; the next play session starts a new one",
        profile.display()
    );
}

/// Play-profile addresses that no module covers (neither the dump's own nor a run-time module kept in the
/// coverage folder) name no code this build can compile. Smash's fighter NROs shared one load range before the
/// runtime pinned each NRO to a range of its own, so such an address may belong to any of several modules. They
/// move to `<profile>.unmapped` (kept, in case a module is found for them later) so seeding and refine only see
/// addresses of real code. Returns how many moved.
fn prune_unmapped_profile(profile: &Path, out_dir: &Path, package: &str, own: &[&kirikae_loader::Image]) -> usize {
    let Ok(text) = std::fs::read_to_string(profile) else { return 0 };
    let aot = project::aot_modules(out_dir, package, own);
    let covered = |a: u64| own.iter().any(|i| i.base <= a && a < i.end()) || aot.iter().any(|(i, _)| i.base <= a && a < i.end());
    let (mut keep, mut gone) = (String::new(), String::new());
    for line in text.lines() {
        let addr = (!line.trim_start().starts_with('#')).then(|| line.split_whitespace().next().and_then(|w| u64::from_str_radix(w, 16).ok())).flatten();
        let out = if addr.is_some_and(|a| !covered(a)) { &mut gone } else { &mut keep };
        out.push_str(line);
        out.push('\n');
    }
    let n = gone.lines().count();
    if n == 0 {
        return 0;
    }
    let mut side = profile.as_os_str().to_os_string();
    side.push(".unmapped");
    let side = std::path::PathBuf::from(side);
    let mut all = std::fs::read_to_string(&side).unwrap_or_default();
    all.push_str(&gone);
    if std::fs::write(&side, all).is_ok() && std::fs::write(profile, keep).is_ok() {
        eprintln!(
            "switchrecomp: play profile {}: {n} addresses outside every module (the dump's and the {} run-time modules kept) moved to {}",
            profile.display(),
            aot.len(),
            side.display()
        );
    }
    n
}

fn build_game(path: &Path, cfg: &BuildCfg) -> Result<Game, String> {
    let started = Instant::now();
    eprintln!("switchrecomp: reading {}", path.display());
    let loaded = input::load(path)?;
    let (is64, how) = program_arch(&loaded);
    if !is64 {
        return Err(refuse_32bit(path, &how));
    }
    let conflicts = arch_conflicts(&loaded, is64);
    if !conflicts.is_empty() {
        return Err(format!(
            "{}: the program is {how}, but {}. The ExeFS mixes modules from two versions of the game (for example a 32-bit v1.0 module with a 64-bit update's main.npdm); decrypt it again in one go (`switchrecomp decrypt <base> --update <update>`).",
            path.display(),
            conflicts.join("; ")
        ));
    }
    eprintln!("switchrecomp: program is {how}");
    let title = input::title_name(&loaded.exe);
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "game".into());
    let name = input::slug(cfg.name.clone().or_else(|| title.clone()).as_deref().unwrap_or(&stem));
    // a game already in the library keeps its folder; new ones go in the library's games_dir
    let out_dir = cfg.out.clone().unwrap_or_else(|| library::Library::load().games.iter().find(|g| g.name == name).map(|g| g.out_dir.clone()).unwrap_or_else(|| library::games_dir().join(&name)));
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let out_dir = std::path::absolute(&out_dir).unwrap_or(out_dir);
    let package = project::package_name(&name);

    // the play profile, with Kirikae's own checks (well formed, made by this dump)
    let play_path = default_profile(&out_dir, &package);
    retire_stale_profile(&play_path, &project::guest_identity(&loaded.exe.modules));
    if !cfg.fresh {
        let own: Vec<&kirikae_loader::Image> = loaded.exe.modules.iter().map(|m| &m.image).collect();
        prune_unmapped_profile(&play_path, &out_dir, &package, &own);
    }
    let play: Vec<u64> = if !cfg.fresh && play_path.is_file() {
        let space = CodeSpace::new(loaded.exe.modules.iter().map(|m| &m.image).collect());
        let p = project::load_profile(&play_path, &space, &project::guest_identity(&loaded.exe.modules))?;
        eprintln!("switchrecomp: play profile {}: {} interpreted addresses become functions", play_path.display(), p.len());
        p
    } else {
        if cfg.fresh && play_path.is_file() {
            eprintln!("switchrecomp: --fresh: ignoring the play profile {}", play_path.display());
        }
        Vec::new()
    };

    // The run-time modules (NROs) earlier sessions kept in the coverage folder are compiled ahead of time with the
    // program (Kirikae's aot_modules). Kirikae itself only enters them at their exported symbols and at addresses a
    // session interpreted, so seed them like the program's own modules: unwind tables, prologues, computed addresses.
    // Super Smash Bros. Ultimate keeps 77 of them (fighters, UI): 6 million of their instructions were never compiled.
    // Automatic when the NROs' code is small enough for one exe (Mario Party's 5); seeding Smash's 77 NROs took it to
    // 99.54% but made a 2.78 GB exe, past the 2 GB Windows loads ("not a valid Win32 application"), so games over
    // NRO_SEED_LIMIT are left to the run-time compiler until the NRO code goes in its own DLL.
    // SWITCHRECOMP_SEED_NROS=1 forces seeding, =0 turns it off.
    const NRO_SEED_LIMIT: u64 = 48 << 20;
    let force = std::env::var("SWITCHRECOMP_SEED_NROS").ok();
    let mut seed_exe = loaded.exe.clone();
    if !cfg.fresh && force.as_deref() != Some("0") {
        let own: Vec<&kirikae_loader::Image> = loaded.exe.modules.iter().map(|m| &m.image).collect();
        let mut aot = project::aot_modules(&out_dir, &package, &own);
        // a run-time module must be the program's architecture: a 32-bit NRO is never mixed into a 64-bit build
        aot.retain(|(image, id)| {
            let is32 = module_votes(image).0;
            if is32 {
                eprintln!("switchrecomp: run-time module {id} looks 32-bit; left out of seeding (the program is 64-bit)");
            }
            !is32
        });
        let code: u64 = aot.iter().map(|(i, _)| i.text.end - i.text.start).sum();
        if force.as_deref() == Some("1") || code <= NRO_SEED_LIMIT {
            if !aot.is_empty() {
                eprintln!("switchrecomp: seeding {} run-time modules (NROs, {} MiB of code) from the coverage folder too", aot.len(), code >> 20);
            }
            for (image, id) in aot {
                seed_exe.modules.push(kirikae_loader::package::Module { name: format!("nro:{}", &id[..id.len().min(16)]), image });
            }
        } else {
            eprintln!(
                "switchrecomp: {} run-time modules (NROs) hold {} MiB of code, too much to seed into one exe under Windows' 2 GB limit; their entry points and played addresses are still compiled ahead of time (SWITCHRECOMP_SEED_NROS=1 forces full seeding)",
                aot.len(),
                code >> 20
            );
        }
    }
    eprintln!("switchrecomp: analysing {} ({} modules)", title.as_deref().unwrap_or(&name), seed_exe.modules.len());
    let t = Instant::now();
    let mut analysis = seeds::analyse(&seed_exe, &play, cfg.seed);
    eprintln!(
        "switchrecomp: {} functions, {:.2}% of {} instructions reachable from entry points",
        analysis.functions_before,
        seeds::Analysis::pct(analysis.reachable_before, analysis.total),
        analysis.total
    );
    if cfg.seed {
        eprintln!(
            "switchrecomp: seeded unreached code with {} unwind-table functions, {} exported symbols, {} prologues and {} computed code addresses ({} guesses rejected): {} functions, {:.2}% reachable ({:.1}s)",
            analysis.from_unwind,
            analysis.from_symbols,
            analysis.from_prologues,
            analysis.from_pointers,
            analysis.rejected,
            analysis.functions_after,
            seeds::Analysis::pct(analysis.reachable_after, analysis.total),
            t.elapsed().as_secs_f64()
        );
        eprintln!(
            "switchrecomp: {:.2}% of the real code ({} instructions, {} words of padding between functions left out)",
            seeds::Analysis::pct(analysis.reachable_after, analysis.code_total()),
            analysis.code_total(),
            analysis.padding
        );
    }

    // functions found by Ghidra (ExportKirikaeSeeds.java) or arm_find.py --seed, kept as *.ghidra-seeds.txt in the
    // game's folder: build and refine both add them, only in code nothing reached yet
    if !cfg.no_ghidra {
        let files = ghidra::discover(cfg.ghidra_seeds.as_deref(), path, &out_dir);
        if !files.is_empty() {
            // the run-time modules too, so Ghidra seeds exported from an NRO match it
            let g = ghidra::load(&seed_exe, &files)?;
            for u in &g.unmatched {
                eprintln!("switchrecomp: seeds block {u} does not match this dump (another game, version or module): skipped");
            }
            let added = seeds::add_outside(&seed_exe, &play, &mut analysis, &g.addresses);
            eprintln!(
                "switchrecomp: outside seeds (Ghidra / arm_find): {} functions from {} file(s) ({} named), {} in code nothing reached yet: {} functions, {:.2}% reachable",
                g.addresses.len(),
                files.len(),
                g.names,
                added,
                analysis.functions_after,
                seeds::Analysis::pct(analysis.reachable_after, analysis.total)
            );
            if !g.blocks.is_empty() {
                let map = out_dir.join(format!("{package}.ghidra-map.txt"));
                ghidra::write_map(&map, &g)?;
            }
        }
    }

    let mut opts = BuildOptions::new(&out_dir, &name);
    opts.backend = Backend::Cranelift;
    opts.target_dir = Some(build_target_dir());
    if let Some(j) = cfg.jobs {
        opts.jobs = j;
    }
    opts.fast_regs = cfg.fast_regs;
    if analysis.extra.is_empty() {
        opts.no_profile = cfg.fresh;
    } else {
        let seeds_path = out_dir.join(format!("{package}.seeds.profile"));
        seeds::write_profile(&seeds_path, &play, &analysis.extra)?;
        opts.profile = Some(seeds_path);
    }
    if cfg.fast_regs {
        eprintln!("switchrecomp: --fast-regs: guest registers are cached in host registers (experimental in Kirikae)");
    }
    let (picked, desc) = linker::select(cfg.linker);
    eprintln!("switchrecomp: linking with {desc}");

    eprintln!("switchrecomp: recompiling into {}", out_dir.display());
    let (executable, functions, reachable, total, linker_used) = match kirikae_build(&loaded.source, &opts) {
        Ok(r) => (r.executable, r.functions, r.reachable, r.total, if picked == linker::Choice::Lld { "lld" } else { "link.exe" }),
        Err(e) if picked == linker::Choice::Lld && e.starts_with("cargo build failed") => {
            let project_dir = out_dir.join(format!("{package}-build"));
            let exe = linker::relink_msvc(&project_dir, &build_target_dir(), &package, &out_dir)?;
            (exe, analysis.functions_after, analysis.reachable_after, analysis.total, "link.exe")
        }
        Err(e) => return Err(e),
    };
    let secs = started.elapsed().as_secs_f64();
    // percentages are of real code: the padding between functions is not code
    let total = total.saturating_sub(analysis.padding).max(reachable);
    println!(
        "\nswitchrecomp: {} functions ({} of {} code instructions reachable, {:.2}%) -> {} in {:.0}s ({})",
        functions,
        reachable,
        total,
        seeds::Analysis::pct(reachable, total),
        executable.display(),
        secs,
        linker_used
    );

    let mut lib = Library::load();
    let builds = lib.games.iter().find(|g| g.name == name).map_or(0, |g| g.builds) + 1;
    let game = Game {
        name: name.clone(),
        title,
        title_id: loaded.exe.title_id.map(|t| format!("{t:016X}")),
        version: loaded.exe.nacp.as_ref().map(|n| n.display_version.clone()).filter(|v| !v.is_empty()),
        source: std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()),
        out_dir,
        executable,
        functions,
        reachable,
        total,
        builds,
        last_built_unix: now(),
        fast_regs: cfg.fast_regs,
        seeded: cfg.seed,
        build_secs: secs,
        linker: linker_used.to_string(),
        seeded_functions: analysis.functions_after.saturating_sub(analysis.functions_before),
    };
    lib.upsert(game.clone());
    lib.save()?;
    println!("switchrecomp: play it with `switchrecomp play {name}`; after a session, `switchrecomp refine {name}`");
    Ok(game)
}

fn cmd_build(args: &[String]) -> Result<(), String> {
    let a = parse(args)?;
    let path = PathBuf::from(a.arg(0, "dump")?);
    build_game(&path, &BuildCfg::from_args(&a)?).map(|_| ())
}

fn cmd_remove(args: &[String]) -> Result<(), String> {
    let a = parse(args)?;
    let mut lib = Library::load();
    let g = game(&lib, a.arg(0, "game name")?)?.clone();
    lib.remove(&g.name);
    lib.save()?;
    println!("switchrecomp: removed {} from the library; its files are still in {}", g.name, g.out_dir.display());
    Ok(())
}

fn cmd_refine(args: &[String]) -> Result<(), String> {
    let a = parse(args)?;
    let lib = Library::load();
    let g = game(&lib, a.arg(0, "game name")?)?.clone();
    let profile = default_profile(&g.out_dir, &kirikae_recomp::project::package_name(&g.name));
    if !profile.is_file() {
        return Err(format!(
            "no play profile yet at {}: play the game first (`switchrecomp play {}`), the exe writes it every 10 s",
            profile.display(),
            g.name
        ));
    }
    if !g.source.exists() {
        return Err(format!("the original dump is gone: {}", g.source.display()));
    }
    let modified = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    // new input = a newer play profile, or newer seeds from Ghidra / arm_find.py in the game's folder
    let seed_files = if a.flag("--no-ghidra") { Vec::new() } else { ghidra::discover(None, &g.source, &g.out_dir) };
    let newest_input = std::iter::once(&profile).chain(seed_files.iter()).filter_map(|p| modified(p)).max();
    if !a.flag("--force")
        && let (Some(input), Some(built)) = (newest_input, modified(&g.executable))
        && input <= built
    {
        println!("switchrecomp: nothing new to compile: the play profile and seeds are older than {} (play some more first, or `--force`)", g.executable.display());
        return Ok(());
    }
    let newer_seeds = seed_files.iter().filter(|p| modified(p) > modified(&g.executable)).count();
    if newer_seeds > 0 {
        println!("switchrecomp: {newer_seeds} new seeds file(s) from Ghidra / arm_find.py in {}", g.out_dir.display());
    }
    let interpreted = std::fs::read_to_string(&profile).map(|t| t.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).count()).unwrap_or(0);
    println!("switchrecomp: refining {}: {interpreted} code addresses ran in the interpreter last session", g.name);
    let backup = g.executable.with_extension("exe.before-refine");
    let had_exe = g.executable.is_file() && std::fs::copy(&g.executable, &backup).is_ok();
    let before = g.functions;
    let cfg = BuildCfg {
        name: Some(g.name.clone()),
        out: Some(g.out_dir.clone()),
        seed: g.seeded,
        fast_regs: g.fast_regs,
        linker: a.opt(&["--linker"]).map(linker::Choice::parse).transpose()?.unwrap_or(linker::Choice::Auto),
        no_ghidra: a.flag("--no-ghidra"),
        ..BuildCfg::default()
    };
    let started = Instant::now();
    let after = build_game(&g.source, &cfg)?;
    println!("switchrecomp: {} -> {} natively compiled functions ({:.0} s)", before, after.functions, started.elapsed().as_secs_f64());
    if had_exe && !a.flag("--no-check") {
        println!("switchrecomp: checking the refined exe (20 s, no window)...");
        if let Err(why) = smoke_test(&g, &profile) {
            let kept = g.executable.with_extension("exe.refined-crashes");
            let _ = std::fs::copy(&g.executable, &kept);
            std::fs::copy(&backup, &g.executable).map_err(|e| format!("{why}; restoring {} failed: {e}", backup.display()))?;
            return Err(format!(
                "the refined exe {why}. The previous exe is back in place; the crashing one is kept as {} (`--no-check` skips this check)",
                kept.display()
            ));
        }
        println!("switchrecomp: the refined exe started and ran 20 s without crashing");
    }
    Ok(())
}

/// Start the freshly built exe without a window for 20 s. Err if it exits early with a failure (a crash at
/// start, like a miscompiled function). The play profile is put back afterwards, so this run does not count.
fn smoke_test(g: &Game, profile: &Path) -> Result<(), String> {
    let saved = std::fs::read(profile).ok();
    let saved_time = std::fs::metadata(profile).and_then(|m| m.modified()).ok();
    let log = g.out_dir.join("refine-check.log");
    let file = std::fs::File::create(&log).map_err(|e| format!("{}: {e}", log.display()))?;
    let mut child = Command::new(&g.executable)
        .current_dir(&g.out_dir)
        .env("KIRIKAE_HEADLESS", "1")
        .stdout(std::process::Stdio::null())
        .stderr(file)
        .spawn()
        .map_err(|e| format!("could not start: {e}"))?;
    let started = Instant::now();
    let result = loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break Ok(()),
            Ok(Some(status)) => {
                let text = std::fs::read_to_string(&log).unwrap_or_default();
                let why = text.lines().rev().find(|l| ["unmapped", "panic", "fault", "abort", "svcBreak", "error"].iter().any(|w| l.contains(w))).unwrap_or("").trim().to_string();
                break Err(format!("exited after {:.0} s ({status}){}", started.elapsed().as_secs_f64(), if why.is_empty() { String::new() } else { format!(": {why}") }));
            }
            Ok(None) if started.elapsed().as_secs() >= 20 => {
                let _ = child.kill();
                let _ = child.wait();
                break Ok(());
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(250)),
            Err(e) => break Err(format!("could not be watched: {e}")),
        }
    };
    if let Some(bytes) = saved {
        let _ = std::fs::write(profile, bytes);
        // keep its old time too, so the next refine still sees it as already built
        if let (Some(t), Ok(f)) = (saved_time, std::fs::File::options().write(true).open(profile)) {
            let _ = f.set_modified(t);
        }
    }
    result
}

fn cmd_play(args: &[String]) -> Result<(), String> {
    let a = parse(args)?;
    let lib = Library::load();
    let g = game(&lib, a.arg(0, "game name")?)?;
    if !g.executable.is_file() {
        return Err(format!("{} is missing; rebuild with `switchrecomp build \"{}\"`", g.executable.display(), g.source.display()));
    }
    let mut cmd = Command::new(&g.executable);
    cmd.current_dir(&g.out_dir);
    if a.flag("--stats") {
        cmd.env("KIRIKAE_STATS", "1");
    }
    if a.flag("--vsync") {
        cmd.env("KIRIKAE_VSYNC", "1");
    }
    if a.flag("--handheld") {
        cmd.env("KIRIKAE_NPAD", "handheld");
    }
    if a.flag("--headless") {
        cmd.env("KIRIKAE_HEADLESS", "1");
    }
    println!("switchrecomp: starting {}", g.title.as_deref().unwrap_or(&g.name));
    let status = cmd.status().map_err(|e| format!("{}: {e}", g.executable.display()))?;
    let profile = default_profile(&g.out_dir, &kirikae_recomp::project::package_name(&g.name));
    if profile.is_file() {
        println!("switchrecomp: play profile saved; `switchrecomp refine {}` compiles what was interpreted", g.name);
    }
    if status.success() { Ok(()) } else { Err(format!("the game exited with {status}; see the log above, and `switchrecomp coverage {}`", g.name)) }
}

fn cmd_coverage(args: &[String]) -> Result<(), String> {
    let a = parse(args)?;
    let lib = Library::load();
    let g = game(&lib, a.arg(0, "game name")?)?;
    let file = g.out_dir.join(format!("{}.coverage.json", kirikae_recomp::project::package_name(&g.name)));
    let text = std::fs::read_to_string(&file).map_err(|_| format!("no coverage report yet at {} (play the game first)", file.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))?;

    // Count statuses per top-level section without depending on the exact schema.
    fn walk(v: &serde_json::Value, counts: &mut [usize; 3], missing: &mut Vec<String>, path: &str) {
        match v {
            serde_json::Value::Object(m) => {
                if let Some(serde_json::Value::String(s)) = m.get("status") {
                    match s.as_str() {
                        "implemented" => counts[0] += 1,
                        "stub" => counts[1] += 1,
                        "missing" => {
                            counts[2] += 1;
                            let label = m.get("name").and_then(|n| n.as_str()).map_or(path.to_string(), |n| format!("{path} {n}"));
                            missing.push(label);
                        }
                        _ => {}
                    }
                }
                for (k, child) in m {
                    walk(child, counts, missing, if path.is_empty() { k.as_str() } else { path });
                }
            }
            serde_json::Value::Array(a) => a.iter().for_each(|c| walk(c, counts, missing, path)),
            serde_json::Value::String(s) if matches!(s.as_str(), "implemented" | "stub" | "missing") => match s.as_str() {
                "implemented" => counts[0] += 1,
                "stub" => counts[1] += 1,
                _ => {
                    counts[2] += 1;
                    missing.push(path.to_string());
                }
            },
            _ => {}
        }
    }

    println!("{}  ({})\n", g.title.as_deref().unwrap_or(&g.name), file.display());
    let sections: Vec<(String, &serde_json::Value)> = match &v {
        serde_json::Value::Object(m) => m.iter().map(|(k, v)| (k.clone(), v)).collect(),
        other => vec![("all".into(), other)],
    };
    let mut any_missing = Vec::new();
    for (name, section) in sections {
        let mut c = [0usize; 3];
        let mut missing = Vec::new();
        walk(section, &mut c, &mut missing, &name);
        if c.iter().sum::<usize>() == 0 {
            continue;
        }
        println!("  {name:<14} {:>5} implemented  {:>5} stubbed  {:>5} missing", c[0], c[1], c[2]);
        any_missing.extend(missing);
    }
    if !any_missing.is_empty() {
        any_missing.sort();
        any_missing.dedup();
        println!("\nmissing (first {}):", any_missing.len().min(25));
        for m in any_missing.iter().take(25) {
            println!("  {m}");
        }
        println!("\nThese are what Kirikae's runtime still lacks for this game; report them upstream with the coverage file.");
    }
    Ok(())
}

fn cmd_list() -> Result<(), String> {
    let lib = Library::load();
    if lib.games.is_empty() {
        println!("no games built yet: `switchrecomp build <dump>`");
        return Ok(());
    }
    println!("{:<28} {:<18} {:>8} {:>7}  {}", "name", "title id", "funcs", "builds", "executable");
    for g in &lib.games {
        let present = if g.executable.is_file() { "" } else { "  (missing)" };
        println!(
            "{:<28} {:<18} {:>8} {:>7}  {}{present}",
            g.name,
            g.title_id.as_deref().unwrap_or("-"),
            g.functions,
            g.builds,
            g.executable.display()
        );
    }
    Ok(())
}

fn cmd_syms(args: &[String]) -> Result<(), String> {
    let a = parse(args)?;
    let loaded = input::load(Path::new(a.arg(0, "dump")?))?;
    let pattern = a.positional.get(1).map_or("", String::as_str);
    for m in &loaded.exe.modules {
        for (addr, name) in kirikae_loader::dynamic::function_symbols(&m.image) {
            if name.contains(pattern) {
                println!("{}+{:#x}  {name}", m.name, addr - m.image.base);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- scan

const DUMP_EXTS: &[&str] = &["nsp", "nsz", "xci", "xcz", "nso", "nro"];

/// The title ID and version in the usual dump names: "Game [0100...000][v131072].nsp", "Game.0100...800.v131072.nsp"
fn name_tags(name: &str) -> (Option<String>, Option<u64>) {
    let up = name.to_ascii_uppercase();
    let b = up.as_bytes();
    let mut tid = None;
    for i in 0..b.len().saturating_sub(15) {
        // Switch title IDs start 01 (Switch 2: 04) and are 16 hex digits standing on their own
        if b[i] == b'0' && (b[i + 1] == b'1' || b[i + 1] == b'4') && b[i..i + 16].iter().all(u8::is_ascii_hexdigit) {
            let before = i == 0 || !b[i - 1].is_ascii_alphanumeric();
            let after = i + 16 == b.len() || !b[i + 16].is_ascii_alphanumeric();
            if before && after {
                tid = Some(up[i..i + 16].to_string());
                break;
            }
        }
    }
    let lower = name.to_ascii_lowercase();
    let mut ver = None;
    for (i, _) in lower.match_indices('v') {
        let prev_ok = i == 0 || !lower.as_bytes()[i - 1].is_ascii_alphanumeric();
        let digits: String = lower[i + 1..].chars().take_while(char::is_ascii_digit).collect();
        if prev_ok && !digits.is_empty() && lower[i + 1 + digits.len()..].chars().next().is_none_or(|c| !c.is_ascii_alphanumeric()) {
            ver = digits.parse().ok();
            break;
        }
    }
    (tid, ver)
}

/// Base game, update or DLC from a title ID: base ...000, update ...800, add-on content otherwise
fn role(tid: Option<&str>) -> &'static str {
    match tid {
        Some(t) if t.ends_with("800") => "update",
        Some(t) if t.ends_with("000") => "base",
        Some(_) => "dlc",
        None => "unknown",
    }
}

fn scan_candidates(dir: &Path, depth: u32, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            if p.join("main").is_file() || p.join("exefs").join("main").is_file() {
                out.push(p);
            } else if depth > 0 && !p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("exefs") || n.eq_ignore_ascii_case("romfs")) {
                scan_candidates(&p, depth - 1, out);
            }
        } else if p.extension().is_some_and(|e| DUMP_EXTS.iter().any(|x| e.eq_ignore_ascii_case(x))) {
            out.push(p);
        }
    }
}

/// "Super Mario Odyssey [0100000000010000][v0].nsp" -> "Super Mario Odyssey"
fn pretty_name(file: &str) -> String {
    let stem = file.rsplit_once('.').filter(|(_, e)| DUMP_EXTS.iter().any(|x| e.eq_ignore_ascii_case(x))).map_or(file, |(s, _)| s);
    let cut = stem.find(['[', '(']).unwrap_or(stem.len());
    let mut n = stem[..cut].trim().to_string();
    // "Mario.Party.Superstars.01006FE013472800.v131072" style
    if let Some(i) = n.find(".01").or_else(|| n.find(".04")) {
        n.truncate(i);
    }
    let n = n.replace('.', " ").trim().to_string();
    if n.is_empty() { stem.to_string() } else { n }
}

fn cmd_scan(args: &[String]) -> Result<(), String> {
    let a = parse(args)?;
    if a.positional.is_empty() {
        return Err(format!("missing folder\n\n{USAGE}"));
    }
    let sudachi = sudachi::dump_dir(None).map(|d| std::path::absolute(&d).unwrap_or(d));
    let lib = Library::load();
    let mut rows = Vec::new();
    let mut count = 0usize;
    for (fi, folder) in a.positional.iter().enumerate() {
        let dir = PathBuf::from(folder);
        if !dir.is_dir() {
            eprintln!("switchrecomp: {} is not a folder (skipped)", dir.display());
            continue;
        }
        let from_sudachi = sudachi.as_ref().is_some_and(|s| std::path::absolute(&dir).is_ok_and(|d| &d == s));
        let mut found = Vec::new();
        scan_candidates(&dir, 2, &mut found);
        count += found.len();
        for p in &found {
            let kind = input::classify(p);
            let file = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let (tid, ver) = name_tags(&file);
            let size = if p.is_dir() { 0 } else { std::fs::metadata(p).map_or(0, |m| m.len()) };
            let abs = std::path::absolute(p).unwrap_or_else(|_| p.clone());
            let built = lib.games.iter().find(|g| g.source == abs).map(|g| g.name.clone());
            let role = role(tid.as_deref());
            // a folder dump: does it carry the RomFS (most games need their data)
            let romfs = !p.is_dir() || p.join("romfs").is_dir() || p.parent().is_some_and(|q| q.join("romfs").is_dir() && p.ends_with("exefs"));
            let mut note = if role == "update" || role == "dlc" {
                Some("Kirikae builds base games only: updates and DLC are not supported yet.".to_string())
            } else {
                None
            };
            if p.is_dir() && !romfs {
                note = Some(if from_sudachi {
                    "ExeFS only: also right-click the game in Sudachi -> Dump RomFS, most games need their data.".into()
                } else {
                    "No romfs\\ folder beside exefs\\: most games need their data.".into()
                });
            }
            let name = if p.is_dir() && tid.as_deref() == Some(file.to_ascii_uppercase().as_str()) { file.to_ascii_uppercase() } else { pretty_name(&file) };
            if !a.flag("--json") {
                println!(
                    "{:<9} {:<30} {:>9.2} GB  {}{}{}",
                    if kind.recompilable() && role != "update" && role != "dlc" { "ready" } else { "not ready" },
                    kind.label(),
                    size as f64 / 1e9,
                    file,
                    if from_sudachi { "  (Sudachi dump)" } else { "" },
                    built.as_deref().map(|b| format!("  (built: {b})")).unwrap_or_default()
                );
            }
            rows.push(serde_json::json!({
                "path": abs, "file": file, "name": name, "kind": kind.label(), "recompilable": kind.recompilable(),
                "fix": kind.fix(), "size": size, "title_id": tid, "version": ver, "role": role, "note": note, "built": built,
                "folder": fi, "sudachi": from_sudachi, "romfs": romfs,
            }));
        }
    }
    if a.flag("--json") {
        // one line, so the app can tell it from the log
        println!("SCAN_JSON {}", serde_json::Value::Array(rows));
    } else {
        println!("\n{count} dump(s) in {} folder(s)", a.positional.len());
    }
    Ok(())
}

fn cmd_sudachi() -> Result<(), String> {
    match sudachi::dump_dir(None) {
        Some(d) => {
            println!("{}", d.display());
            Ok(())
        }
        None => Err("no Sudachi dump folder found (%APPDATA%\\sudachi\\dump): turn on Dump ExeFS in Sudachi's settings and start a game once".into()),
    }
}

// ---------------------------------------------------------------- interactive menu

fn prompt(q: &str) -> String {
    print!("{q}");
    let _ = std::io::stdout().flush();
    let mut s = String::new();
    let _ = std::io::stdin().lock().read_line(&mut s);
    s.trim().trim_matches('"').to_string()
}

fn menu() -> Result<(), String> {
    loop {
        let lib = Library::load();
        println!("\n=== switchrecomp (Kirikae) ===");
        if lib.games.is_empty() {
            println!("  no games built yet");
        }
        for (i, g) in lib.games.iter().enumerate() {
            println!("  {}. {}  [{} functions, build {}]", i + 1, g.title.as_deref().unwrap_or(&g.name), g.functions, g.builds);
        }
        println!("\n  b) build a dump     p) play     r) refine     c) coverage");
        println!("  i) inspect a dump   x) extract   d) doctor     q) quit");
        let choice = prompt("> ");
        let pick_game = |lib: &Library| -> Option<String> {
            if lib.games.len() == 1 {
                return Some(lib.games[0].name.clone());
            }
            let s = prompt("game number or name: ");
            match s.parse::<usize>() {
                Ok(n) if n >= 1 && n <= lib.games.len() => Some(lib.games[n - 1].name.clone()),
                _ if !s.is_empty() => Some(s),
                _ => None,
            }
        };
        let r = match choice.as_str() {
            "b" => {
                let p = prompt("path to NSP / exefs folder / NSO (drag it here): ");
                if p.is_empty() { Ok(()) } else { build_game(Path::new(&p), &BuildCfg::default()).map(|_| ()) }
            }
            "i" => {
                let p = prompt("path: ");
                cmd_inspect(&[p])
            }
            "x" => {
                let p = prompt("dump path: ");
                let o = prompt("output folder: ");
                cmd_extract(&[p, o])
            }
            "p" | "r" | "c" => match pick_game(&lib) {
                Some(n) => match choice.as_str() {
                    "p" => cmd_play(&[n]),
                    "r" => cmd_refine(&[n]),
                    _ => cmd_coverage(&[n]),
                },
                None => Ok(()),
            },
            "d" => cmd_doctor(),
            "q" | "" => return Ok(()),
            other => Err(format!("unknown choice `{other}`")),
        };
        if let Err(e) = r {
            eprintln!("\nswitchrecomp: {e}");
        }
    }
}

// ---------------------------------------------------------------- decryption (switchrecomp-studio)

fn cmd_decrypt(args: &[String]) -> Result<(), String> {
    let a = parse(args)?;
    let input = Path::new(a.arg(0, "dump")?);
    let keys = crypto::keys::Keys::load(a.opt(&["--keys"]).map(Path::new))?;
    let out = a.opt(&["-o", "--out"]).map(PathBuf::from).unwrap_or_else(|| crypto::decrypted_dir_for(input));
    if out.join("exefs").join("main").is_file() && !a.flag("--force") {
        println!("already decrypted: {} (pass --force to decrypt again)", out.display());
        return Ok(());
    }
    let started = Instant::now();
    eprintln!("switchrecomp: decrypting {} with {}", input.display(), keys.prod_path.as_deref().map_or("?".into(), |p| p.display().to_string()));
    if let Some(update) = a.opt(&["--update"]) {
        // code, control data and metadata from the update; RomFS = base game RomFS with the update's patch applied
        let update = Path::new(update);
        let r = crypto::decrypt_package(update, &out, &keys, &crypto::Options { romfs: false })?;
        // the patch reader needs plain NSPs: uncompress NSZ/XCZ inputs to temporary copies first
        let base_tmp = crypto::ncz::uncompressed_copy(input, &out, &keys)?;
        let update_tmp = crypto::ncz::uncompressed_copy(update, &out, &keys)?;
        let (input, update) = (base_tmp.as_deref().unwrap_or(input), update_tmp.as_deref().unwrap_or(update));
        let cleanup = || {
            for t in [&base_tmp, &update_tmp].into_iter().flatten() {
                let _ = std::fs::remove_file(t);
            }
        };
        println!("update     {:016X} v{} ({}), exefs {} files, {} blocks verified", r.title_id, r.version, r.key_source, r.exefs_files, r.verified_blocks);
        if !a.flag("--no-romfs") {
            let p = crypto::patch::write_patched_romfs(input, update, &keys, &out.join("romfs.bin"));
            cleanup();
            let p = p?;
            println!(
                "romfs      {:.1} MiB patched ({} ranges, {:.1} MiB from the update)",
                p.bytes as f64 / (1u64 << 20) as f64,
                p.ranges,
                p.from_patch as f64 / (1u64 << 20) as f64
            );
        }
        cleanup();
        println!("took       {:.1}s; build it with `switchrecomp build \"{}\"`", started.elapsed().as_secs_f64(), out.display());
        return Ok(());
    }
    let r = crypto::decrypt_package(input, &out, &keys, &crypto::Options { romfs: !a.flag("--no-romfs") })?;
    println!("decrypted  {} -> {}", input.display(), out.display());
    println!("title      {:016X} v{}", r.title_id, r.version);
    println!("container  {:?}, master key {:02x}, {}", r.container, r.master_key, r.key_source);
    println!("exefs      {} files, {} blocks verified against SHA-256", r.exefs_files, r.verified_blocks);
    if r.romfs_lz4_blocks > 0 {
        println!("romfs      {:.1} MiB (decompressed from {} LZ4 blocks)", r.romfs_bytes as f64 / (1u64 << 20) as f64, r.romfs_lz4_blocks);
    } else {
        println!("romfs      {:.1} MiB", r.romfs_bytes as f64 / (1u64 << 20) as f64);
    }
    for w in &r.warnings {
        println!("warning    {w}");
    }
    println!("took       {:.1}s; build it with `switchrecomp build \"{}\"`", started.elapsed().as_secs_f64(), out.display());
    Ok(())
}

fn cmd_keys(args: &[String]) -> Result<(), String> {
    let a = parse(args)?;
    let keys = crypto::keys::Keys::load(a.opt(&["--keys"]).map(Path::new))?;
    println!("prod.keys   {}", keys.prod_path.as_deref().map_or("-".into(), |p| p.display().to_string()));
    println!("title.keys  {} ({} title keys)", keys.title_path.as_deref().map_or("-".into(), |p| p.display().to_string()), keys.title_key_count());
    println!("eTicket     {}", keys.eticket_status);
    let Some(newest) = keys.newest_generation() else {
        return Err("prod.keys has no key_area_key_application_XX keys".into());
    };
    println!("master keys 00..{newest:02x} (content needing a newer master key will not decrypt)");
    let mut missing = Vec::new();
    for g in 0..=newest {
        for kind in ["key_area_key_application", "titlekek"] {
            let name = format!("{kind}_{g:02x}");
            if keys.key16(&name).is_none() {
                missing.push(name);
            }
        }
    }
    if missing.is_empty() {
        println!("complete    every generation has its key area and title key keys");
    } else {
        println!("missing     {}", missing.join(", "));
    }
    Ok(())
}
