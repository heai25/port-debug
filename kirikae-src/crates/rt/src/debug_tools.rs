//! Debug instrumentation, gated behind KIRIKAE_DEBUG_* environment variables.
//!
//! Everything here is off by default: a switch must be set in the environment before anything is read,
//! logged or dumped. One directory (KIRIKAE_DEBUG_DIR, default ./debug_dumps) holds the subfolders
//! shaders/, textures/ and video/. The breadcrumb ring buffer records what each guest thread was doing
//! so the crash handler can write a report; the other hooks (shader dump, texture trace, H.264 NAL
//! trace) call into this module for their paths.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

pub struct DebugConfig {
    pub dir: PathBuf,
    pub dump_shaders: bool,
    pub shader_sanitize: bool,
    pub dump_textures: bool,
    pub dump_h264: bool,
    pub trace_nvn: bool,
    pub crash_report: bool,
}

impl DebugConfig {
    fn enabled(&self) -> bool {
        self.dump_shaders || self.shader_sanitize || self.dump_textures || self.dump_h264 || self.trace_nvn || self.crash_report
    }
}

static CONFIG: std::sync::OnceLock<Option<DebugConfig>> = std::sync::OnceLock::new();

pub fn config() -> Option<&'static DebugConfig> {
    CONFIG.get_or_init(|| {
        let dir = std::env::var_os("KIRIKAE_DEBUG_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("debug_dumps"));
        let on = |name: &str| std::env::var(name).is_ok_and(|v| v == "1");
        let c = DebugConfig {
            dir,
            dump_shaders: on("KIRIKAE_DUMP_SHADERS"),
            shader_sanitize: on("KIRIKAE_SHADER_SANITIZE"),
            dump_textures: on("KIRIKAE_DUMP_TEXTURES"),
            dump_h264: on("KIRIKAE_DUMP_H264"),
            trace_nvn: on("KIRIKAE_TRACE_NVN"),
            crash_report: on("KIRIKAE_CRASH_REPORT"),
        };
        if !c.enabled() {
            return None;
        }
        for sub in ["shaders", "textures", "video"] {
            let _ = std::fs::create_dir_all(c.dir.join(sub));
        }
        Some(c)
    }).as_ref()
}

pub fn on() -> bool {
    config().is_some()
}

/// The subfolder under KIRIKAE_DEBUG_DIR, created by `config`; returns the file to write.
pub fn path(sub: &str, name: &str) -> PathBuf {
    let c = config().unwrap();
    c.dir.join(sub).join(name)
}

/// Append one line to a trace log inside a subfolder; creates the file on first use.
pub fn log(sub: &str, file: &str, line: &str) {
    use std::io::Write;
    let p = path(sub, file);
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
        let _ = writeln!(f, "{line}");
    }
}

#[derive(Clone, Copy)]
enum EventKind {
    GuestCall,
    NvnCmd,
    HleService,
    Frame,
    Shader,
    Texture,
    Nal,
    Marker,
}

struct Event {
    kind: EventKind,
    a: u64,
    b: u64,
    name: Option<&'static str>,
}

const RING_COUNT: usize = 64;
type Ring = std::collections::VecDeque<Event>;

thread_local! {
    static RING: std::cell::RefCell<Ring> = const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
}

fn label(e: EventKind) -> &'static str {
    match e {
        EventKind::GuestCall => "guest call",
        EventKind::NvnCmd => "nvn cmd",
        EventKind::HleService => "hle service",
        EventKind::Frame => "frame",
        EventKind::Shader => "shader",
        EventKind::Texture => "texture",
        EventKind::Nal => "h264 nal",
        EventKind::Marker => "marker",
    }
}

fn push(e: Event) {
    RING.with(|r| {
        let r = &mut *r.borrow_mut();
        if r.len() == RING_COUNT {
            r.pop_front();
        }
        r.push_back(e);
    });
}

pub fn guest_call(pc: u64) {
    push(Event { kind: EventKind::GuestCall, a: pc, b: 0, name: None });
}

pub fn nvn_cmd(name: &'static str, arg0: u64) {
    push(Event { kind: EventKind::NvnCmd, a: arg0, b: 0, name: Some(name) });
}

pub fn hle_service(name: &str) {
    // The name lives in the HLE table; keep the latest one we have seen for the report.
    let leaked: &'static str = Box::leak(name.to_string().into_boxed_str());
    push(Event { kind: EventKind::HleService, a: 0, b: 0, name: Some(leaked) });
}

pub fn frame(n: u64) {
    push(Event { kind: EventKind::Frame, a: n, b: 0, name: None });
}

pub fn shader(va: u64, stage: &str) {
    let leaked: &'static str = Box::leak(stage.to_string().into_boxed_str());
    push(Event { kind: EventKind::Shader, a: va, b: 0, name: Some(leaked) });
}

pub fn texture(cpu: u64) {
    push(Event { kind: EventKind::Texture, a: cpu, b: 0, name: None });
}

pub fn nal(kind: u64, len: u64) {
    push(Event { kind: EventKind::Nal, a: kind, b: len, name: None });
}

pub fn marker(text: &'static str) {
    push(Event { kind: EventKind::Marker, a: 0, b: 0, name: Some(text) });
}

/// The last RING events on this thread, newest last. `describe` renders an address as the
/// process sees it (module + symbol), for guest calls and NVN buffer addresses.
pub fn dump(describe: &dyn Fn(u64) -> String) -> String {
    let mut out = String::new();
    RING.with(|r| {
        for e in r.borrow().iter() {
            match e.kind {
                EventKind::GuestCall => out += &format!("  {} {}\n", label(e.kind), describe(e.a)),
                EventKind::NvnCmd => out += &format!("  {} {} arg {:#x}\n", label(e.kind), e.name.unwrap_or("?"), e.a),
                EventKind::HleService => out += &format!("  {} {}\n", label(e.kind), e.name.unwrap_or("?")),
                EventKind::Shader => out += &format!("  {} {:#x} ({})\n", label(e.kind), e.a, e.name.unwrap_or("?")),
                EventKind::Texture => out += &format!("  {} {:#x}\n", label(e.kind), e.a),
                EventKind::Nal => out += &format!("  {} type {} len {}\n", label(e.kind), e.a, e.b),
                EventKind::Frame => out += &format!("  frame {}\n", e.a),
                EventKind::Marker => out += &format!("  {}\n", e.name.unwrap_or("?")),
            }
        }
    });
    out
}

static CRASH_WRITTEN: AtomicBool = AtomicBool::new(false);

/// Write the crash report: fault address, guest registers, and the breadcrumb trail. Called from
/// the vectored exception handler on a host access violation; `guest` is the address translated
/// back to guest space (None when it falls outside the guest mapping), `describe` as in `dump`.
pub fn crash_report(fault_host: usize, guest: Option<u64>, cpu: &crate::cpu::Cpu, describe: &dyn Fn(u64) -> String) {
    if CRASH_WRITTEN.swap(true, Ordering::Relaxed) {
        return;
    }
    let mut msg = format!("kirikae crash report\nfault host address {:#x}\n", fault_host);
    match guest {
        Some(g) => msg += &format!("guest address {g:#x} ({})\n", describe(g)),
        None => msg += "guest address: outside the guest mapping\n",
    }
    msg += &format!("pc {} (lr {})\n", describe(cpu.pc), describe(cpu.x[30]));
    for row in 0..8 {
        let regs: Vec<String> = (row * 4..row * 4 + 4).filter(|&i| i < 31).map(|i| format!("x{i:<2}={:#x}", cpu.x[i])).collect();
        msg += &format!("    {}\n", regs.join(" "));
    }
    msg += &format!("    sp={:#x}\n", cpu.sp);
    msg += "\nlast events on this thread:\n";
    msg += &dump(describe);
    let dir = config().map(|c| c.dir.clone()).unwrap_or_else(|| PathBuf::from("debug_dumps"));
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join("crash_report.txt"), msg.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn breadcrumbs_keep_the_last_64_in_order() {
        let describe = |a: u64| format!("{a:#x}");
        for i in 0..70u64 {
            guest_call(0x1000 + i);
        }
        let text = dump(&describe);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 64);
        assert_eq!(lines[63], "  guest call 0x1045");
        assert_eq!(lines[0], "  guest call 0x1006");
    }

    #[test]
    fn nvn_and_service_events_render() {
        let describe = |a: u64| format!("{a:#x}");
        nvn_cmd("Draw", 0x20);
        hle_service("nn::am::service::IApplication");
        let text = dump(&describe);
        assert!(text.contains("nvn cmd Draw arg 0x20"));
        assert!(text.contains("hle service nn::am::service::IApplication"));
    }
}
