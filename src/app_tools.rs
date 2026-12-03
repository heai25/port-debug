//! The Tools tab of Singularity Tool: everything switchrecomp.exe, the Kirikae runtime and the companion apps can do
//! beyond build / play / refine. Decrypt and keys, the code-analysis commands (missing, shaders, syms, seedcheck,
//! gaps, dumpmods, scan), the runtime's debug switches, relinking a game against the current runtime, rebuilding
//! the tool itself, the Singularity Decompiler, and a reader for FIXES.md / HANDOFF-TODO.md / the plans.
//!
//! Every action is a child process streamed into the log (same as the rest of the app), so nothing here can freeze
//! or crash the window. Compile jobs are capped by the Jobs setting (default 4) so builds never fill the RAM.

use super::*;

/// The runtime switches shown as checkboxes: (variable, value, what it does). Names come from kirikae-src\crates\rt.
pub const DEBUG_VARS: &[(&str, &str, &str)] = &[
    ("KIRIKAE_HEADLESS", "1", "No window (runs the game logic only; good for boot tests)"),
    ("KIRIKAE_PARALLEL", "0", "Run guest threads one at a time (tells a race from a real bug)"),
    ("KIRIKAE_TRACE_SVC", "1", "Log every kernel call (svc)"),
    ("KIRIKAE_TRACE_IPC", "1", "Log service (IPC) requests"),
    ("KIRIKAE_TRACE_IOCTL", "1", "Log nvdrv ioctls"),
    ("KIRIKAE_TRACE_AS", "1", "Log GPU address-space maps and unmaps (nvhost-as-gpu)"),
    ("KIRIKAE_TRACE_METHODS", "1", "Log GPU methods"),
    ("KIRIKAE_TRACE_GPU", "1", "Log GPU command processing"),
    ("KIRIKAE_DEBUG_QMD", "1", "Log compute dispatch descriptors (QMD)"),
    ("KIRIKAE_FAULT_REGS", "1", "Print registers when the game faults"),
    ("KIRIKAE_HANG_DUMP", "1", "Dump thread state when the game hangs"),
    ("KIRIKAE_STRICT_IPC", "1", "Stop on unknown service commands instead of answering them"),
    ("KIRIKAE_NO_JIT", "1", "Interpreter only for code the build missed (no run-time compiling)"),
    ("KIRIKAE_NO_FRAME_LIMIT", "1", "Don't limit the frame rate"),
    ("KIRIKAE_SYNC_PIPELINES", "1", "Compile shaders/pipelines synchronously"),
    ("KIRIKAE_VK_VALIDATION", "1", "Vulkan validation layers (needs the Vulkan SDK)"),
    ("KIRIKAE_MUTE", "1", "No sound"),
    ("SWITCHRECOMP_SEED_NROS", "1", "Builds: seed NRO code even when it is large (Smash-style games)"),
];

/// Every KIRIKAE_ variable the runtime reads (kirikae-src, 2026-11-17), for the "add variable" picker
pub const ALL_VARS: &[&str] = &[
    "KIRIKAE_ALL_PADS", "KIRIKAE_AUDIO_DUMP", "KIRIKAE_CBUF_DUMP", "KIRIKAE_CBUF_DUMP_FRAME", "KIRIKAE_COVERAGE",
    "KIRIKAE_COVERAGE_EVENTS", "KIRIKAE_CPU_CLEARS", "KIRIKAE_DEBUG_QMD", "KIRIKAE_DEBUG_SOLID", "KIRIKAE_DEBUG_TARGETS",
    "KIRIKAE_DEBUG_VDEC", "KIRIKAE_DRAW_PARTIAL", "KIRIKAE_DUMP_MACROS", "KIRIKAE_FAST_REGS", "KIRIKAE_FAULT_CHILD",
    "KIRIKAE_FAULT_REGS", "KIRIKAE_FRAME_DUMP", "KIRIKAE_FRAME_DUMP_COUNT", "KIRIKAE_FRAME_DUMP_EVERY",
    "KIRIKAE_FRAME_DUMP_FROM", "KIRIKAE_GPU_TIME", "KIRIKAE_HANG_DUMP", "KIRIKAE_HEADLESS", "KIRIKAE_INPUT",
    "KIRIKAE_INPUT_LIVE", "KIRIKAE_IPC_TIME", "KIRIKAE_JIT_SYNC", "KIRIKAE_KEEP_NOOP_DRAWS", "KIRIKAE_MME_TRACE",
    "KIRIKAE_MUTE", "KIRIKAE_NO_BAR", "KIRIKAE_NO_BUFFER_CACHE", "KIRIKAE_NO_CHECKED", "KIRIKAE_NO_CULL",
    "KIRIKAE_NO_DEMAND_PAGING", "KIRIKAE_NO_DEPTH_TEST", "KIRIKAE_NO_FRAME_LIMIT", "KIRIKAE_NO_JIT",
    "KIRIKAE_NO_SHARED_SPLIT", "KIRIKAE_NO_TEXEL_ROUNDING", "KIRIKAE_NO_VULKAN", "KIRIKAE_NPAD", "KIRIKAE_NVDEC_SYNC",
    "KIRIKAE_NVN", "KIRIKAE_NX2_FENCES", "KIRIKAE_PACE_LOG", "KIRIKAE_PARALLEL", "KIRIKAE_PIPELINE_CACHE",
    "KIRIKAE_POOL", "KIRIKAE_POOL_TEXTURES", "KIRIKAE_PRESENT_DUMP", "KIRIKAE_PROBE", "KIRIKAE_PROBE_DUMP",
    "KIRIKAE_PROBE_SIGNED", "KIRIKAE_PROFILE", "KIRIKAE_ROMFS", "KIRIKAE_RUNTIME", "KIRIKAE_SAMPLE",
    "KIRIKAE_SAMPLE_REGS", "KIRIKAE_SAVES", "KIRIKAE_SHADER_DIR", "KIRIKAE_SHADER_DUMP", "KIRIKAE_SHARED_FONT",
    "KIRIKAE_SIMD_HIST", "KIRIKAE_SKIP_SHADER", "KIRIKAE_SPIRV_DUMP", "KIRIKAE_SSBO_DUMP", "KIRIKAE_STATS",
    "KIRIKAE_STRICT_IPC", "KIRIKAE_SYNC_PIPELINES", "KIRIKAE_TARGET_DUMP", "KIRIKAE_TARGET_DUMP_DERIVED",
    "KIRIKAE_TARGET_DUMP_EVERY", "KIRIKAE_TARGET_DUMP_ONLY", "KIRIKAE_TARGET_DUMP_RAW", "KIRIKAE_TARGET_WRITERS",
    "KIRIKAE_TARGET_WRITERS_FROM", "KIRIKAE_TEX_DUMP", "KIRIKAE_TEX_SOLID", "KIRIKAE_TRACE_AS", "KIRIKAE_TRACE_AUDIO",
    "KIRIKAE_TRACE_GPU", "KIRIKAE_TRACE_GPU_COUNT", "KIRIKAE_TRACE_GPU_FROM", "KIRIKAE_TRACE_IOCTL",
    "KIRIKAE_TRACE_IPC", "KIRIKAE_TRACE_METHODS", "KIRIKAE_TRACE_REGS", "KIRIKAE_TRACE_SVC", "KIRIKAE_TRACE_VIDEO",
    "KIRIKAE_VIDEO_DUMP", "KIRIKAE_VK_VALIDATION", "KIRIKAE_VSYNC", "KIRIKAE_WATCH_COUNT", "KIRIKAE_WATCH_FROM",
    "KIRIKAE_WATCH_SHADER", "KIRIKAE_WHITE_TEXTURES", "SWITCHRECOMP_SEED_NROS", "SWITCHRECOMP_SEEDS_LEGACY",
];

/// Reference files the Docs page opens (relative to the SwitchRecomp folder)
const DOCS: &[(&str, &str)] = &[
    ("Fix log", "FIXES.md"),
    ("Handoff / open bugs", "HANDOFF-TODO.md"),
    ("Decompiler plan", "decompiler\\PLAN.md"),
    ("Switch 2 plan", "SWITCH2-PLAN.md"),
    ("GPU reference map", "gpu-reference\\GPU-REFERENCE-MAP.md"),
    ("Patch format (mkw/totk)", "decompiler\\reference\\patch-format.md"),
    ("Switch 2 runtime notes", "decompiler\\reference\\switch2-runtime-notes.txt"),
    ("README", "README.txt"),
];

#[derive(PartialEq, Clone, Copy, Default)]
pub enum ToolPage {
    #[default]
    Decrypt,
    Analyse,
    Runtime,
    Decompiler,
    Engine,
    Docs,
}

impl ToolPage {
    pub const ALL: [ToolPage; 6] = [ToolPage::Decrypt, ToolPage::Analyse, ToolPage::Runtime, ToolPage::Decompiler, ToolPage::Engine, ToolPage::Docs];
    pub fn label(self) -> &'static str {
        match self {
            ToolPage::Decrypt => "Decrypt & keys",
            ToolPage::Analyse => "Code analysis",
            ToolPage::Runtime => "Runtime debug",
            ToolPage::Decompiler => "Decompiler",
            ToolPage::Engine => "Engine & rebuild",
            ToolPage::Docs => "Docs & fix log",
        }
    }
    pub fn blurb(self) -> &'static str {
        match self {
            ToolPage::Decrypt => "NSP / NSZ / XCI / XCZ / NCA + updates, with your keys",
            ToolPage::Analyse => "missing, shaders, symbols, seed check, gaps, modules",
            ToolPage::Runtime => "Kirikae trace and dump switches for Play",
            ToolPage::Decompiler => "Singularity Decompiler (code browser, issue check)",
            ToolPage::Engine => "relink, rebuild the tool, jobs limit, doctor",
            ToolPage::Docs => "FIXES.md, open bugs, plans, missing-code reports",
        }
    }
}

#[derive(Default)]
pub struct ToolsState {
    pub page: ToolPage,
    pub decrypt_in: String,
    pub decrypt_update: String,
    pub decrypt_out: String,
    pub no_romfs: bool,
    pub force: bool,
    /// the dump the analysis commands run on
    pub dump: String,
    pub syms_pattern: String,
    pub all_files: bool,
    pub add_var: String,
    /// open document: title, path, lines
    pub doc: Option<(String, PathBuf, Vec<String>)>,
    pub doc_find: String,
    /// the Singularity Tool exe was moved aside for a rebuild (put back if the build fails)
    pub moved_self: Option<PathBuf>,
    pub rebuilt: bool,
}

/// PowerShell single-quoted string
fn psq(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

/// Pins Microsoft's link.exe like build-everything.ps1 does (a Unix link.exe on PATH would be picked otherwise)
const PS_PIN_LINKER: &str = r#"
if (-not (Get-Command cargo -ErrorAction SilentlyContinue) -and (Test-Path "$env:USERPROFILE\.cargo\bin\cargo.exe")) { $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH" }
if (-not $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER) {
  $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
  if (Test-Path $vswhere) {
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($vs) { $ver = (Get-Content "$vs\VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt" -ErrorAction SilentlyContinue | Select-Object -First 1)
      if ($ver) { $link = "$vs\VC\Tools\MSVC\$($ver.Trim())\bin\Hostx64\x64\link.exe"; if (Test-Path $link) { $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = $link } } }
  }
}
"#;

fn path_field(ui: &mut egui::Ui, value: &mut String, hint: &str, pick: impl FnOnce() -> Option<PathBuf>) {
    ui.horizontal(|ui| {
        ui.add(egui::TextEdit::singleline(value).hint_text(hint).desired_width(ui.available_width() - 90.0));
        if ui.button("Browse...").clicked()
            && let Some(p) = pick()
        {
            *value = p.display().to_string();
        }
    });
}

pub fn decompiler_exe() -> PathBuf {
    library::home().join("Singularity Decompiler.exe")
}

impl App {
    /// KIRIKAE_* / SWITCHRECOMP_* variables from the Runtime debug page, for every process the app starts
    pub fn debug_env(&self) -> Vec<(String, String)> {
        let mut v: Vec<(String, String)> = Vec::new();
        for on in &self.settings.env_on {
            if let Some((k, val)) = on.split_once('=') {
                v.push((k.to_string(), val.to_string()));
            }
        }
        for line in self.settings.env_extra.lines() {
            let l = line.trim();
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            match l.split_once('=') {
                Some((k, val)) => v.push((k.trim().to_string(), val.trim().to_string())),
                None => v.push((l.to_string(), "1".to_string())),
            }
        }
        v
    }

    pub fn tools_side(&mut self, ui: &mut egui::Ui) {
        for p in ToolPage::ALL {
            let sel = self.tools.page == p;
            if ui.selectable_label(sel, RichText::new(p.label()).strong()).clicked() {
                self.tools.page = p;
            }
            ui.label(RichText::new(p.blurb()).small().weak());
            ui.add_space(6.0);
        }
        let n = self.debug_env().len();
        if n > 0 {
            ui.separator();
            ui.colored_label(Color32::from_rgb(220, 180, 80), format!("{n} runtime debug variable(s) active"));
        }
    }

    pub fn tools_view(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading(self.tools.page.label());
        ui.label(RichText::new(self.tools.page.blurb()).weak());
        ui.add_space(8.0);
        match self.tools.page {
            ToolPage::Docs => self.page_docs(ui),
            p => {
                egui::ScrollArea::vertical().id_salt("toolpage").auto_shrink([false, false]).show(ui, |ui| match p {
                    ToolPage::Decrypt => self.page_decrypt(ui, ctx),
                    ToolPage::Analyse => self.page_analyse(ui, ctx),
                    ToolPage::Runtime => self.page_runtime(ui),
                    ToolPage::Decompiler => self.page_decompiler(ui, ctx),
                    ToolPage::Engine => self.page_engine(ui, ctx),
                    ToolPage::Docs => {}
                });
            }
        }
    }

    fn keys_args(&self) -> Vec<String> {
        match &self.settings.keys_dir {
            Some(k) => vec!["--keys".into(), k.display().to_string()],
            None => Vec::new(),
        }
    }

    fn page_decrypt(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let idle = self.job.is_none();
        ui.label("Decrypts your own dump with your own console's prod.keys / title.keys into <dump>.decrypted (exefs, romfs.bin, control.nacp). Every ExeFS block is checked against its SHA-256. With an update, the code comes from the update and the RomFS is patched.");
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.label(RichText::new("Keys").strong());
            let mut k = self.settings.keys_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
            let before = k.clone();
            path_field(ui, &mut k, "default: the keys folder here, then Eden / Sudachi / yuzu / Ryujinx", || rfd::FileDialog::new().set_title("Folder with prod.keys").pick_folder());
            if k != before {
                self.settings.keys_dir = if k.trim().is_empty() { None } else { Some(PathBuf::from(k.trim())) };
                self.settings.save();
            }
            if ui.add_enabled(idle, egui::Button::new("Check keys")).on_hover_text("Which key files are used and what they cover (never prints key values)").clicked() {
                let mut a = vec!["keys".to_string()];
                a.extend(self.keys_args());
                self.run(ctx, "keys", a);
            }
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.label(RichText::new("Decrypt a dump").strong());
            ui.label(RichText::new("Base game").weak());
            path_field(ui, &mut self.tools.decrypt_in, "NSP, NSZ, XCI, XCZ or NCA", || {
                rfd::FileDialog::new().set_title("Dump to decrypt").add_filter("Switch dumps", &["nsp", "nsz", "xci", "xcz", "nca"]).add_filter("All files", &["*"]).pick_file()
            });
            ui.label(RichText::new("Update (optional)").weak());
            path_field(ui, &mut self.tools.decrypt_update, "update NSP / NSZ", || rfd::FileDialog::new().set_title("Update").add_filter("Updates", &["nsp", "nsz"]).pick_file());
            ui.label(RichText::new("Output folder (optional)").weak());
            path_field(ui, &mut self.tools.decrypt_out, "default: <dump>.decrypted", || rfd::FileDialog::new().set_title("Output folder").pick_folder());
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.tools.no_romfs, "Skip RomFS").on_hover_text("Code only: much faster, but the game needs its RomFS to run");
                ui.checkbox(&mut self.tools.force, "Overwrite").on_hover_text("Decrypt again even when the output exists");
            });
            let ready = !self.tools.decrypt_in.trim().is_empty();
            ui.horizontal(|ui| {
                if ui.add_enabled(idle && ready, egui::Button::new(RichText::new("Decrypt").strong())).clicked() {
                    let mut a = vec!["decrypt".to_string(), self.tools.decrypt_in.trim().to_string()];
                    if !self.tools.decrypt_out.trim().is_empty() {
                        a.extend(["-o".to_string(), self.tools.decrypt_out.trim().to_string()]);
                    }
                    if !self.tools.decrypt_update.trim().is_empty() {
                        a.extend(["--update".to_string(), self.tools.decrypt_update.trim().to_string()]);
                    }
                    if self.tools.no_romfs {
                        a.push("--no-romfs".into());
                    }
                    if self.tools.force {
                        a.push("--force".into());
                    }
                    a.extend(self.keys_args());
                    self.run(ctx, "decrypt", a);
                }
                if ui.add_enabled(idle && ready, egui::Button::new("Inspect")).clicked() {
                    self.run(ctx, "inspect", vec!["inspect".into(), self.tools.decrypt_in.trim().to_string()]);
                }
                if ui.add_enabled(ready, egui::Button::new("Open in Build view")).clicked() {
                    let p = PathBuf::from(self.tools.decrypt_in.trim());
                    self.set_dump(p);
                    self.tab = Tab::Dumps;
                }
            });
        });
    }

    fn page_analyse(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let idle = self.job.is_none();
        if self.tools.dump.is_empty() {
            if let Some(d) = &self.dump {
                self.tools.dump = d.display().to_string();
            } else if let Some(g) = self.game() {
                self.tools.dump = g.source.display().to_string();
            }
        }
        ui.label("The engine's research commands, on any dump (NSP/NSZ/XCI, exefs folder, NSO, NRO). Results go to the log; reports are written where you choose.");
        ui.add_space(6.0);
        ui.label(RichText::new("Dump").strong());
        path_field(ui, &mut self.tools.dump, "dump file (or type / paste a folder path)", || {
            rfd::FileDialog::new().set_title("Dump").add_filter("Switch dumps", DUMP_EXTS).add_filter("All files", &["*"]).pick_file()
        });
        ui.horizontal(|ui| {
            if let Some(g) = self.game().cloned()
                && ui.small_button(format!("use {}", g.name)).clicked()
            {
                self.tools.dump = g.source.display().to_string();
            }
            if ui.small_button("folder...").clicked()
                && let Some(p) = rfd::FileDialog::new().set_title("Dump folder (exefs + romfs)").pick_folder()
            {
                self.tools.dump = p.display().to_string();
            }
        });
        let d = self.tools.dump.trim().to_string();
        let ok = idle && !d.is_empty();
        ui.add_space(8.0);
        let mut run: Option<(&str, Vec<String>)> = None;
        egui::Grid::new("analyse").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            if ui.add_enabled(ok, egui::Button::new("Inspect")).clicked() {
                run = Some(("inspect", vec!["inspect".into(), d.clone()]));
            }
            ui.label("What it is, title, modules, 32/64-bit, how much code the lifter handles");
            ui.end_row();
            if ui.add_enabled(ok, egui::Button::new("Missing code...")).clicked()
                && let Some(out) = rfd::FileDialog::new().set_title("Save the missing-code report").set_file_name("missing.tsv").save_file()
            {
                run = Some(("missing", vec!["missing".into(), d.clone(), out.display().to_string()]));
            }
            ui.label("Census of native / helper / missing instructions per module (TSV report)");
            ui.end_row();
            if ui.add_enabled(ok, egui::Button::new("Shaders...")).clicked()
                && let Some(out) = rfd::FileDialog::new().set_title("Folder for the shader report").pick_folder()
            {
                let mut a = vec!["shaders".to_string(), d.clone(), out.display().to_string()];
                if self.tools.all_files {
                    a.push("--all-files".into());
                }
                run = Some(("shaders", a));
            }
            ui.horizontal(|ui| {
                ui.label("Translate the game's GPU shaders and report what fails");
                ui.checkbox(&mut self.tools.all_files, "all RomFS files");
            });
            ui.end_row();
            if ui.add_enabled(ok, egui::Button::new("Symbols")).clicked() {
                let mut a = vec!["syms".to_string(), d.clone()];
                if !self.tools.syms_pattern.trim().is_empty() {
                    a.push(self.tools.syms_pattern.trim().to_string());
                }
                run = Some(("syms", a));
            }
            ui.horizontal(|ui| {
                ui.label("Exported function symbols, matching");
                ui.add(egui::TextEdit::singleline(&mut self.tools.syms_pattern).hint_text("pattern (optional)").desired_width(160.0));
            });
            ui.end_row();
            if ui.add_enabled(ok, egui::Button::new("Seed check")).clicked() {
                run = Some(("seedcheck", vec!["seedcheck".into(), d.clone()]));
            }
            ui.label("Code-detection accuracy against the C++ unwind tables");
            ui.end_row();
            if ui.add_enabled(ok, egui::Button::new("Code gaps")).clicked() {
                run = Some(("gaps", vec!["gaps".into(), d.clone()]));
            }
            ui.label("Stretches of .text no function covers");
            ui.end_row();
            if ui.add_enabled(ok, egui::Button::new("Dump modules...")).clicked()
                && let Some(out) = rfd::FileDialog::new().set_title("Folder for the module images").pick_folder()
            {
                run = Some(("dumpmods", vec!["dumpmods".into(), d.clone(), out.display().to_string()]));
            }
            ui.label("Each module's loaded image (NSOs decompressed) + bases, for Ghidra / disassemblers");
            ui.end_row();
            if ui.add_enabled(ok, egui::Button::new("Extract...")).clicked()
                && let Some(out) = rfd::FileDialog::new().set_title("Extract to").pick_folder()
            {
                run = Some(("extract", vec!["extract".into(), d.clone(), out.display().to_string()]));
            }
            ui.label("Write exefs\\ and romfs\\ to a folder");
            ui.end_row();
            if ui.add_enabled(idle, egui::Button::new("Scan folder...")).clicked()
                && let Some(dir) = rfd::FileDialog::new().set_title("Folder of dumps").pick_folder()
            {
                run = Some(("scan folder", vec!["scan".into(), dir.display().to_string()]));
            }
            ui.label("List every dump in a folder: what it is and whether it can be built");
            ui.end_row();
        });
        if let Some((label, args)) = run {
            self.run(ctx, label, args);
        }
    }

    fn page_runtime(&mut self, ui: &mut egui::Ui) {
        ui.label("These are set for everything this window starts: Play, Refine's 20-second check, and builds. They stay on until you untick them (saved with the app's settings).");
        ui.add_space(8.0);
        let mut changed = false;
        ui.group(|ui| {
            ui.label(RichText::new("Switches").strong());
            for (k, v, what) in DEBUG_VARS {
                let key = format!("{k}={v}");
                let mut on = self.settings.env_on.contains(&key);
                if ui.checkbox(&mut on, RichText::new(format!("{k}={v}")).monospace()).on_hover_text(*what).changed() {
                    self.settings.env_on.retain(|e| e != &key);
                    if on {
                        self.settings.env_on.push(key);
                    }
                    changed = true;
                }
                ui.label(RichText::new(*what).small().weak());
            }
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.label(RichText::new("Frame and render-target dumps").strong());
            ui.horizontal(|ui| {
                if ui.button("Dump frames to...").on_hover_text("KIRIKAE_FRAME_DUMP=<folder>, every 600th frame").clicked()
                    && let Some(p) = rfd::FileDialog::new().set_title("Folder for frame dumps").pick_folder()
                {
                    self.set_extra("KIRIKAE_FRAME_DUMP", &p.display().to_string());
                    self.set_extra("KIRIKAE_FRAME_DUMP_EVERY", "600");
                    changed = true;
                }
                if ui.button("Dump render targets to...").on_hover_text("KIRIKAE_TARGET_DUMP=<folder>").clicked()
                    && let Some(p) = rfd::FileDialog::new().set_title("Folder for render-target dumps").pick_folder()
                {
                    self.set_extra("KIRIKAE_TARGET_DUMP", &p.display().to_string());
                    changed = true;
                }
                if ui.button("Dump shaders to...").on_hover_text("KIRIKAE_SHADER_DUMP=<folder>").clicked()
                    && let Some(p) = rfd::FileDialog::new().set_title("Folder for shader dumps").pick_folder()
                {
                    self.set_extra("KIRIKAE_SHADER_DUMP", &p.display().to_string());
                    changed = true;
                }
            });
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.label(RichText::new("Other variables (one KEY=VALUE per line, # for comments)").strong());
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("addvar")
                    .selected_text(if self.tools.add_var.is_empty() { "add a variable..." } else { self.tools.add_var.as_str() })
                    .height(400.0)
                    .show_ui(ui, |ui| {
                        for v in ALL_VARS {
                            ui.selectable_value(&mut self.tools.add_var, v.to_string(), *v);
                        }
                    });
                if ui.add_enabled(!self.tools.add_var.is_empty(), egui::Button::new("Add")).clicked() {
                    let v = std::mem::take(&mut self.tools.add_var);
                    self.set_extra(&v, "1");
                    changed = true;
                }
                if ui.button("Clear all").clicked() {
                    self.settings.env_on.clear();
                    self.settings.env_extra.clear();
                    changed = true;
                }
            });
            changed |= ui.add(egui::TextEdit::multiline(&mut self.settings.env_extra).code_editor().desired_rows(6).desired_width(f32::INFINITY)).changed();
        });
        if changed {
            self.settings.save();
        }
        let env = self.debug_env();
        if !env.is_empty() {
            ui.add_space(6.0);
            ui.label(RichText::new("Active:").strong());
            ui.label(RichText::new(env.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join("  ")).monospace().small());
        }
    }

    /// Sets KEY=VALUE in the free-form variables (replacing an earlier value)
    fn set_extra(&mut self, key: &str, value: &str) {
        let mut lines: Vec<String> = self.settings.env_extra.lines().filter(|l| l.split('=').next().map(str::trim) != Some(key)).map(String::from).collect();
        lines.push(format!("{key}={value}"));
        self.settings.env_extra = lines.join("\n");
    }

    fn page_decompiler(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let idle = self.job.is_none();
        let exe = decompiler_exe();
        let home = library::home();
        ui.label("Singularity Decompiler is the companion app being written in decompiler\\ (see Docs > Decompiler plan): a code browser over the same Kirikae translation Singularity compiles, with pseudo-C, xrefs, strings, an issue checker (missing instructions, bad branch targets, mislabeled symbols, NSO hash errors, stale builds, unknown SVCs, Switch 2 calls), patch / Ghidra / IPS exports and a lichii-style dumper.");
        ui.add_space(8.0);
        if exe.is_file() {
            ui.colored_label(Color32::from_rgb(110, 200, 120), format!("Installed: {}", exe.display()));
            ui.horizontal(|ui| {
                if ui.button(RichText::new("Open Singularity Decompiler").strong()).clicked() {
                    let _ = Command::new(&exe).current_dir(&home).spawn();
                }
                if ui.add_enabled(idle, egui::Button::new("Check a game folder...")).on_hover_text("Runs --check: the issues report, into the log").clicked()
                    && let Some(dir) = rfd::FileDialog::new().set_title("Game folder or build folder").pick_folder()
                {
                    self.run_program(ctx, "decompiler check", &exe, vec!["--check".into(), dir.display().to_string()], &home);
                }
            });
        } else {
            ui.colored_label(Color32::from_rgb(215, 130, 50), "Not built yet: Singularity Decompiler.exe is not in the SwitchRecomp folder.");
            ui.label(RichText::new("The other session is still writing it. Build it whenever its source is ready (same jobs limit as everything else).").weak());
        }
        ui.add_space(6.0);
        if let Ok(plan) = std::fs::read_to_string(home.join("decompiler\\PLAN.md")) {
            if let Some(i) = plan.find("## 9. Status") {
                ui.group(|ui| {
                    ui.label(RichText::new("Status from PLAN.md").strong());
                    for l in plan[i..].lines().skip(1).take(12) {
                        if l.starts_with("## ") {
                            break;
                        }
                        if !l.trim().is_empty() {
                            ui.label(RichText::new(l.trim()).small());
                        }
                    }
                });
            }
        }
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.add_enabled(idle && home.join("decompiler\\Cargo.toml").is_file(), egui::Button::new("Build decompiler")).clicked() {
                self.build_decompiler(ctx);
            }
            if ui.button("Open its folder").clicked() {
                let _ = Command::new("explorer").arg(home.join("decompiler")).spawn();
            }
            if ui.button("Read the plan").clicked() {
                self.open_doc("Decompiler plan", &home.join("decompiler\\PLAN.md"));
            }
        });
    }

    pub fn build_decompiler(&mut self, ctx: &egui::Context) {
        let home = library::home();
        let jobs = self.settings.jobs.max(1);
        let script = format!(
            "{PS_PIN_LINKER}\n$env:CARGO_TARGET_DIR = \"$env:LOCALAPPDATA\\srt-tool\"\nSet-Location {dir}\ncargo build -j {jobs} --release --offline\nif ($LASTEXITCODE -ne 0) {{ \"offline build failed; retrying online\"; cargo build -j {jobs} --release }}\nif ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}\nCopy-Item \"$env:CARGO_TARGET_DIR\\release\\singularity-decompiler.exe\" {dest} -Force\n\"installed {dest_plain}\"",
            dir = psq(&home.join("decompiler").display().to_string()),
            dest = psq(&decompiler_exe().display().to_string()),
            dest_plain = decompiler_exe().display(),
        );
        self.run_ps(ctx, "build decompiler", &script);
    }

    pub fn run_ps(&mut self, ctx: &egui::Context, label: &str, script: &str) {
        let home = library::home();
        self.run_program(ctx, label, Path::new("powershell"), vec!["-NoProfile".into(), "-ExecutionPolicy".into(), "Bypass".into(), "-Command".into(), script.to_string()], &home);
    }

    /// Recompiles only the game's runtime side (kirikae-rt) and links it again: picks up runtime fixes in seconds-to-minutes
    /// instead of a full re-lift. Keeps the previous exe as <exe>.before-relink.
    pub fn relink(&mut self, ctx: &egui::Context, g: &Game) {
        let jobs = self.settings.jobs.max(1);
        let exe = g.executable.display().to_string();
        let script = format!(
            r#"{PS_PIN_LINKER}
$out = {out}
$m = Get-ChildItem $out -Directory -Filter '*-build' -ErrorAction SilentlyContinue | ForEach-Object {{ Join-Path $_.FullName 'Cargo.toml' }} | Where-Object {{ Test-Path $_ }} | Select-Object -First 1
if (-not $m) {{ "no <name>-build project in $out: use Rebuild fresh instead"; exit 1 }}
$pkg = (Select-String -Path $m -Pattern '^name\s*=\s*"(.+)"' | Select-Object -First 1).Matches.Groups[1].Value
$target = "$env:LOCALAPPDATA\srt"
"relinking $pkg with the current runtime ($m), {jobs} jobs"
cargo build -j {jobs} --release --manifest-path $m --target-dir $target
if ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}
$built = Join-Path "$target\release" "$pkg.exe"
if (-not (Test-Path $built)) {{ "built exe not found: $built"; exit 1 }}
if (Test-Path {exe}) {{ Copy-Item {exe} ({exe} + '.before-relink') -Force }}
Copy-Item $built {exe} -Force
"relinked {exe_plain} (previous one kept as .before-relink)""#,
            out = psq(&g.out_dir.display().to_string()),
            exe = psq(&exe),
            exe_plain = exe,
        );
        self.run_ps(ctx, "relink", &script);
    }

    /// Rebuilds switchrecomp.exe and Singularity Tool.exe from the source (build-everything.ps1). This window's own exe
    /// is renamed out of the way first (Windows allows renaming a running exe), and put back if the build fails.
    fn rebuild_tool(&mut self, ctx: &egui::Context) {
        let home = library::home();
        let script = home.join("build-everything.ps1");
        if !script.is_file() {
            self.line(&format!("build-everything.ps1 is missing: {}", script.display()));
            return;
        }
        let me = home.join("Singularity Tool.exe");
        let aside = home.join("Singularity Tool.exe.running-old");
        if me.is_file() {
            let _ = std::fs::remove_file(&aside);
            match std::fs::rename(&me, &aside) {
                Ok(()) => self.tools.moved_self = Some(aside),
                Err(e) => self.line(&format!("could not move Singularity Tool.exe aside ({e}); the new app may not be copied in")),
            }
        }
        self.run_program(
            ctx,
            "rebuild tool",
            Path::new("powershell"),
            vec!["-NoProfile".into(), "-ExecutionPolicy".into(), "Bypass".into(), "-File".into(), script.display().to_string()],
            &home,
        );
    }

    /// Called when a job ends (from poll)
    pub fn tools_job_done(&mut self, label: &str, ok: bool) {
        if label == "rebuild tool" {
            let me = library::home().join("Singularity Tool.exe");
            if let Some(aside) = self.tools.moved_self.take() {
                if !me.is_file() {
                    let _ = std::fs::rename(&aside, &me);
                    self.line("Singularity Tool.exe put back (the rebuild did not produce a new one)");
                }
            }
            self.tools.rebuilt = ok && me.is_file();
            if self.tools.rebuilt {
                self.line("New Singularity Tool built: use Restart on the Engine page to switch to it.");
            }
        }
    }

    fn page_engine(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let idle = self.job.is_none();
        let home = library::home();
        ui.group(|ui| {
            ui.label(RichText::new("Compile jobs").strong());
            ui.horizontal(|ui| {
                if ui.add(egui::Slider::new(&mut self.settings.jobs, 1..=16).text("jobs")).changed() {
                    self.settings.save();
                }
            });
            ui.label(RichText::new("Used for builds (-j), relinks and the decompiler, and passed to cargo as CARGO_BUILD_JOBS for refine. 4 keeps RAM free; raise it only with RAM to spare.").small().weak());
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.label(RichText::new("Relink a game with the current runtime").strong());
            ui.label(RichText::new("After Kirikae runtime fixes (kirikae-src\\crates\\rt): recompiles the runtime and links the game again, without re-lifting the code. Also on each game's page.").small().weak());
            ui.horizontal_wrapped(|ui| {
                let games: Vec<Game> = self.lib.games.clone();
                for g in games {
                    if ui.add_enabled(idle, egui::Button::new(&g.name).small()).on_hover_text(g.out_dir.display().to_string()).clicked() {
                        self.relink(ctx, &g);
                    }
                }
            });
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.label(RichText::new("Rebuild switchrecomp.exe + Singularity Tool.exe").strong());
            ui.label(RichText::new("From src\\ and kirikae-src\\ (build-everything.ps1: 2 jobs, waits for free RAM). Games are not rebuilt.").small().weak());
            ui.horizontal(|ui| {
                if ui.add_enabled(idle, egui::Button::new("Rebuild the tool")).clicked() {
                    self.rebuild_tool(ctx);
                }
                if self.tools.rebuilt && ui.button(RichText::new("Restart into the new version").strong()).clicked() {
                    let _ = Command::new(home.join("Singularity Tool.exe")).current_dir(&home).spawn();
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });
        });
        ui.add_space(8.0);
        ui.group(|ui| {
            ui.label(RichText::new("Checks and folders").strong());
            ui.horizontal_wrapped(|ui| {
                if ui.add_enabled(idle, egui::Button::new("Doctor")).clicked() {
                    self.run(ctx, "doctor", vec!["doctor".into()]);
                }
                if ui.add_enabled(idle, egui::Button::new("List games")).clicked() {
                    self.run(ctx, "list", vec!["list".into()]);
                }
                if ui.add_enabled(idle, egui::Button::new("Sudachi dumps")).clicked() {
                    self.run(ctx, "sudachi", vec!["sudachi".into()]);
                }
                if ui.add_enabled(idle, egui::Button::new("Engine help")).clicked() {
                    self.run(ctx, "help", vec!["help".into()]);
                }
            });
            ui.horizontal_wrapped(|ui| {
                for (label, p) in [
                    ("SwitchRecomp folder", home.clone()),
                    ("Built games", library::games_dir()),
                    ("Kirikae source", home.join("kirikae-src")),
                    ("Tool source", home.join("src")),
                    ("Dumps", home.join("dumps")),
                ] {
                    if ui.small_button(label).on_hover_text(p.display().to_string()).clicked() {
                        let _ = Command::new("explorer").arg(p).spawn();
                    }
                }
            });
            let stamp = |p: PathBuf| {
                std::fs::metadata(&p).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| ago(d.as_secs())).unwrap_or_else(|| "missing".into())
            };
            ui.label(RichText::new(format!("switchrecomp.exe built {}  ·  Singularity Tool.exe built {}", stamp(home.join("switchrecomp.exe")), stamp(home.join("Singularity Tool.exe")))).small().weak());
        });
    }

    pub fn open_doc(&mut self, title: &str, path: &Path) {
        match std::fs::read(path) {
            Ok(b) => {
                let text = String::from_utf8_lossy(&b).replace('\r', "");
                self.tools.doc = Some((title.to_string(), path.to_path_buf(), text.lines().map(String::from).collect()));
            }
            Err(e) => {
                self.line(&format!("could not open {}: {e}", path.display()));
                return;
            }
        }
        self.tab = Tab::Tools;
        self.tools.page = ToolPage::Docs;
    }

    /// <game>-coverage\missing-code.txt: what the runtime still lacks for this game (written while it runs)
    pub fn missing_code_file(g: &Game) -> Option<PathBuf> {
        let direct = g.out_dir.join(format!("{}-coverage", g.name)).join("missing-code.txt");
        if direct.is_file() {
            return Some(direct);
        }
        std::fs::read_dir(&g.out_dir).ok()?.flatten().map(|e| e.path()).filter(|p| p.is_dir() && p.to_string_lossy().ends_with("-coverage")).map(|p| p.join("missing-code.txt")).find(|p| p.is_file())
    }

    fn page_docs(&mut self, ui: &mut egui::Ui) {
        let home = library::home();
        ui.horizontal_wrapped(|ui| {
            for (title, rel) in DOCS {
                let p = home.join(rel);
                if ui.add_enabled(p.is_file(), egui::Button::new(*title).small()).on_hover_text(p.display().to_string()).clicked() {
                    self.open_doc(title, &p);
                }
            }
            if let Some(g) = self.game().cloned()
                && let Some(p) = App::missing_code_file(&g)
                && ui.small_button(format!("Missing code: {}", g.name)).clicked()
            {
                self.open_doc(&format!("Missing code: {}", g.name), &p);
            }
        });
        ui.separator();
        let Some((title, path, lines)) = &self.tools.doc else {
            ui.label(RichText::new("Pick a document above.").weak());
            return;
        };
        let (title, path, n) = (title.clone(), path.clone(), lines.len());
        let mut reload = false;
        ui.horizontal(|ui| {
            ui.label(RichText::new(&title).strong());
            ui.label(RichText::new(format!("{n} lines")).small().weak());
            ui.add(egui::TextEdit::singleline(&mut self.tools.doc_find).hint_text("find").desired_width(180.0));
            if ui.small_button("Reload").clicked() {
                reload = true;
            }
            if ui.small_button("Open in Notepad").clicked() {
                let _ = Command::new("notepad").arg(&path).spawn();
            }
        });
        if reload {
            self.open_doc(&title, &path);
        }
        let Some((_, _, lines)) = &self.tools.doc else { return };
        let find = self.tools.doc_find.trim().to_ascii_lowercase();
        let shown: Vec<&String> = if find.is_empty() { lines.iter().collect() } else { lines.iter().filter(|l| l.to_ascii_lowercase().contains(&find)).collect() };
        let row_h = ui.text_style_height(&egui::TextStyle::Monospace);
        egui::ScrollArea::both().id_salt("doc").auto_shrink([false, false]).show_rows(ui, row_h, shown.len(), |ui, rows| {
            for l in &shown[rows] {
                let t = l.as_str();
                let mut rt = RichText::new(if t.is_empty() { " " } else { t }).monospace();
                if t.starts_with('#') {
                    rt = rt.strong().color(Color32::from_rgb(196, 170, 240));
                }
                ui.add(egui::Label::new(rt).extend());
            }
        });
    }
}
