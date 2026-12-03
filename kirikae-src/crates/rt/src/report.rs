//! Automatic missing-code report.
//!
//! Everything the runtime meets that it cannot run natively or translate is noted here once, logged, and kept
//! in `<exe>-coverage/missing-code.txt` (the coverage folder is shared between refines):
//!
//! - `cpu-instruction`    an ARM64 instruction word no backend implements (the game faults on it)
//! - `interpreted`        a function entered on the interpreter because no native code exists for it
//!                        (refine compiles these from the profile)
//! - `jit-declined`       code loaded at run time that the run-time compiler refused, with the reason
//! - `shader-instruction` a Maxwell shader instruction or variant the translator leaves out (draws using it
//!                        are skipped)
//!
//! Each line: kind, key, hits this run, detail. A rebuilt exe starts a fresh file (its backends may handle
//! more); runs of the same exe add to it.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

struct Entry {
    detail: String,
    hits: u64,
}

struct State {
    entries: BTreeMap<(String, String), Entry>,
    path: Option<std::path::PathBuf>,
    header: String,
    dirty: bool,
    written: Instant,
    printed: BTreeMap<String, u32>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// How often hit counts of known entries are written back (a new entry is written at once).
const FLUSH: Duration = Duration::from_secs(10);

fn exe_stamp() -> u64 {
    std::env::current_exe()
        .and_then(|e| std::fs::metadata(e)?.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs())
}

fn load() -> State {
    let path = crate::services::ro::coverage_dir().map(|d| d.join("missing-code.txt"));
    let stamp = exe_stamp();
    let header = format!("# exe {stamp}: code the runtime could not run natively or translate (kind, key, hits this run, detail)\n");
    let mut entries = BTreeMap::new();
    let text = path.as_ref().and_then(|p| std::fs::read_to_string(p).ok()).filter(|t| t.starts_with(&format!("# exe {stamp}:")));
    if let Some(text) = text {
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let f: Vec<&str> = line.splitn(4, '\t').collect();
            if f.len() == 4 {
                entries.insert((f[0].to_string(), f[1].to_string()), Entry { detail: f[3].to_string(), hits: 0 });
            }
        }
    }
    State { entries, path, header, dirty: false, written: Instant::now(), printed: BTreeMap::new() }
}

fn write(s: &mut State) {
    let Some(p) = &s.path else { return };
    let mut out = s.header.clone();
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    for (k, _) in s.entries.keys() {
        *kinds.entry(k).or_default() += 1;
    }
    let summary: Vec<String> = kinds.iter().map(|(k, n)| format!("{n} {k}")).collect();
    out.push_str(&format!("# {}\n", summary.join(", ")));
    for ((kind, key), e) in &s.entries {
        out.push_str(&format!("{kind}\t{key}\t{}\t{}\n", e.hits, e.detail));
    }
    if let Some(dir) = p.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::write(p, out);
    s.dirty = false;
    s.written = Instant::now();
}

/// Log lines per kind per run; the rest only go to the file.
const PRINT: u32 = 25;

fn say(s: &mut State, kind: &str, line: String) {
    let n = s.printed.entry(kind.to_string()).or_default();
    *n += 1;
    if *n <= PRINT {
        eprintln!("kirikae: missing code: {line}");
    } else if *n == PRINT + 1 {
        let at = s.path.as_ref().map_or_else(String::new, |p| p.display().to_string());
        eprintln!("kirikae: missing code: more {kind} entries are listed in {at}");
    }
}

/// Note one piece of missing code. `detail` is only built the first time `(kind, key)` is seen.
pub fn note(kind: &str, key: &str, detail: impl FnOnce() -> String) {
    let Ok(mut g) = STATE.lock() else { return };
    let s = g.get_or_insert_with(load);
    let id = (kind.to_string(), key.to_string());
    match s.entries.get_mut(&id) {
        Some(e) => {
            if e.hits == 0 {
                let line = format!("{kind} {key}: {} (seen in an earlier run too)", e.detail);
                e.hits = 1;
                say(s, kind, line);
                s.dirty = true;
                return;
            }
            e.hits += 1;
            s.dirty = true;
            if s.written.elapsed() >= FLUSH {
                write(s);
            }
        }
        None => {
            let detail = detail().replace(['\t', '\n'], " ");
            say(s, kind, format!("{kind} {key}: {detail}"));
            s.entries.insert(id, Entry { detail, hits: 1 });
            write(s);
        }
    }
}

/// Write pending hit counts (at exit).
pub fn flush() {
    if let Ok(mut g) = STATE.lock()
        && let Some(s) = g.as_mut()
        && s.dirty
    {
        write(s);
    }
}
