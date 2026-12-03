# Port-Debug — SwitchRecomp + Kirikae debug suite

Everything here is for debugging a recompiled native Switch build — the executable your
Kirikae checkout produces, at `<your-game-library>\games\<game>\<game>.exe`.
All instrumentation is gated behind `KIRIKAE_*` environment variables: with none set,
the game runs with zero debug overhead.

> **You need to bring your own game.** This repository contains no Switch game
> content: no ROMFS or ExeFS images, no NSP/XCI/NCA/NSO dumps, no `prod.keys`, and
> nothing derived from a dump (dumped video streams, textures, shader blobs). Those
> paths are all in `.gitignore`. Point the tool at a build you made from your own copy.

## What is in this folder

One clone, one cargo package: the tool, the app, and the recompiler all live in this repo.

- `Cargo.toml` — the two binaries and every dependency, wired by path into `kirikae-src/crates/*`.
- `src/main.rs` → **switchrecomp.exe**: the command line (inspect, extract, build, play, refine, coverage, shaders, doctor) and the engine the app runs.
- `src/app.rs` → **switchrecomp-app.exe**, installed as `Singularity Tool.exe`: the desktop app. Its **Debug** tab has a toggle for every switch; check the boxes, press **Play**, and the tool sets the matching `KIRIKAE_*` variables on the game process. Settings persist in `switchrecomp-app.json`. Start it from this folder with `singularity-tool.cmd` (uses your existing game library).
- `src/` the rest of the modules: `crypto/` (NCA/NCZ key handling), `seeds.rs`, `shaders.rs`, `input.rs`, `library.rs`, `linker.rs`, `doctor.rs`, `ghidra.rs`, `sudachi.rs`, `toolchain.rs`.
- `kirikae-src/` — the Kirikae recompiler, vendored here at the commit this project builds on (upstream Cor3Duo/kirikae `726c4a1` plus this project's work).
- `assets/background.png` — the app's window background, embedded in the app binary.
- `wip/` — drafts ahead of what builds here (`app_tools.rs`, a newer `seeds.rs`). They are not in the module tree, so they are not compiled: they call Kirikae APIs this snapshot does not have yet. (`shaders.rs` used to be here; it now compiles as `src/shaders.rs`.)

The checked-in `Singularity Tool.exe` and `switchrecomp.exe` come from a slightly newer
revision than `src/`, so building from source gives you working binaries that are close
to, but not byte-identical with, the ones in the folder.

## Building

```
git clone https://github.com/heai25/port-debug.git
cd port-debug
powershell -File setup.ps1      # downloads everything, then builds
```

`setup.ps1` installs Rust (rustup) and the Visual Studio C++ build tools if they are
missing, downloads every crate from crates.io (eframe, egui, serde, image, ruzstd,
cranelift, vulkano, opus), builds both binaries into the folder, and finishes with
`switchrecomp doctor` to check the machine. Logs go to `setup.log`. Nothing is fetched
from a submodule: the recompiler is vendored in this repo.

To rebuild after changing source: `powershell -File build.ps1`. Builds go to
`%LOCALAPPDATA%\srt-tool` on a short path, because the MSVC linker fails over 260
characters, and the script pins Microsoft's `link.exe` so a Unix `link.exe` from
MSYS2, Git, Cygwin or devkitPro is never picked up by mistake.

```
cargo build --release      # switchrecomp.exe + switchrecomp-app.exe
cargo test  --workspace    # the kirikae crate tests, using synthetic homebrew images
```

## What each toggle produces

| Toggle (GUI) | Variable | Output |
| --- | --- | --- |
| Crash breadcrumbs + crash_report.txt | `KIRIKAE_CRASH_REPORT=1` | `crash_report.txt`: faulting host/guest address, PC/LR, x0–x30, sp, and the last 64 events on the faulting thread (guest calls, NVN commands, HLE services, frames, shaders, textures, NALs). A Windows Vectored Exception Handler catches the 0xC0000005 before the process dies. |
| Peek guest memory at the fault | `KIRIKAE_FAULT_PEEK=1` | bytes around the faulting address in the report |
| NVN command breadcrumbs | `KIRIKAE_TRACE_NVN=1` | every NVN command call in the trail |
| Dump every shader | `KIRIKAE_DUMP_SHADERS=1` | `shaders/<addr>_<stage>.spv` + `spirv-dis` disassembly as `.txt` (uses `spirv-dis.exe` from `$VULKAN_SDK\Bin` when present) |
| SPIR-V disasm at compile | `KIRIKAE_SPIRV_DUMP=1` | existing Kirikae switch, in the log |
| Sanitize MUFU (NaN / denormal → 0) | `KIRIKAE_SHADER_SANITIZE=1` | translated MUFU instructions clamp denormal/NaN inputs to zero — toggling this answers "is the black 3D world shader math?" |
| Texture trace log | `KIRIKAE_DUMP_TEXTURES=1` | `textures/texture_trace.log`: every image created (guest VA, format, size, mip and layer counts) |
| RenderDoc object names | `KIRIKAE_VK_NAMES=1` | `VK_EXT_debug_utils` `VK_DEBUG_UTILS_OBJECT_NAME` on every image and image view, so RenderDoc's texture list shows `texture 0x140042000 ASTC8x8 512x512` instead of handles |
| H.264 NAL trace + stream dump | `KIRIKAE_DUMP_H264=1` | `video/nal_trace.log`: NAL type (7=SPS, 8=PPS, 5=IDR), length, order, and the decode result per picture; `video/nvdec-<ch>.annexb.h264` is playable in VLC. If the first lines are not `7, 8, 5`, OpenH264 will answer `dsNoParamSets` (16384); a bitstream full of 4-byte length prefixes (`00 00 01 4A…`) answers `dsBitstreamError` (16). |
| Append video bitstreams | `KIRIKAE_VIDEO_DUMP=<dir>` | existing Kirikae switch, `nvdec-<ch>.h264` appended |
| Vulkan validation layers | `KIRIKAE_VK_VALIDATION=1` | validation messages in the log |
| GPU command / service / register traces, strict IPC, white textures, no cull, draw partial, starvation trace | `KIRIKAE_TRACE_GPU`, `KIRIKAE_TRACE_SVC`, `KIRIKAE_TRACE_RO`, `KIRIKAE_TRACE_STARVE`, `KIRIKAE_STRICT_IPC`, `KIRIKAE_WHITE_TEXTURES`, `KIRIKAE_NO_CULL`, `KIRIKAE_DRAW_PARTIAL` | existing Kirikae switches, log output |

`KIRIKAE_DEBUG_DIR` is the folder for all of the above; the GUI text box sets it
(default `debug_dumps`, relative to the game folder, or use a full path).

## Shader corpus

`switchrecomp shaders <dump|folder> <dir>` runs the shader translator over every
shader program a game has, and writes `shaders.tsv`: one row per program with its
stage, its verdict (clean, needs run-time constants, unsupported instructions,
invalid SPIR-V), the opcodes it needs, instruction count and where it was found.
It answers "what does the translator still not know for this game" in one pass.

Two sources, because games keep programs in two places:

- `shaders <dump> <dir>` — programs stored as files in the RomFS, including ones
  inside zstd frames of packed archives.
- `shaders <folder> <dir>` — the `<addr>_<stage>.code.bin` files the runtime writes
  with `KIRIKAE_DUMP_SHADERS=1`. A game that builds its programs at run time has no
  program files to scan, so this is the only way to see them: the programs come out
  of memory, and scanning the RomFS finds nothing.

## PowerShell runs

```
.\run-diagnostics.ps1 -Exe <game exe>   # full diagnostics: breadcrumbs, validation, shader/texture/NAL dumps
.\run-diagnostics.ps1 -Exe <game exe> -Sanitize # NaN / FMZ sanitizer test (black 3D check)
.\run-diagnostics.ps1 -Exe <game exe> -Dump     # dump shaders, textures, H.264 packets for offline inspection
.\run-diagnostics.ps1 -Exe <game exe> -Plain    # no instrumentation
```

Without `-Exe` it runs the newest exe under `$env:SWITCHRECOMP_HOME\games`. No game
content ships with this repo, so you point the script at your own build.

## VS Code (F5, CodeLLDB)

Your own `.vscode/launch.json` (not tracked in this repo) launches `<game>.exe` with the four
configurations above. For a freeze on `nvnSyncWait`/Horizon events, use the "plain run"
configuration, let it hang, press Pause, and read the blocked thread's call stack; the attach
configuration joins a game already running.

## Crash report reading order

1. Faulting address near 0 → null dereference: check the last `hle service` line in the
   trail; a stubbed `nn::*` service likely returned 0 instead of a handle.
2. Fault inside guest space (`0x1000000000+`) → unmapped NVN pool/heap region.
3. Trail order is newest-last, so read the last lines first for what happened just before.

## Code locations

In this repo:

- `src/main.rs` — the command line, the build/refine engine, and `switchrecomp doctor`
- `src/app.rs` — the Debug tab: GUI toggles, env passing to Play
- `wip/app_tools.rs`, `wip/shaders.rs` — drafts of a Tools tab and a shader scanner, ahead of the vendored Kirikae API
- `src/crypto/` — NCA/NCZ/eticket key handling, with public test vectors
- `run-diagnostics.ps1` — the diagnostics run lines above
- `setup.ps1`, `build.ps1` — install dependencies and build; rebuild after edits

In `kirikae-src` (vendored in this repo):

- `crates/rt/src/debug_tools.rs` — config, dump folder, breadcrumb ring buffer, crash report
- `crates/rt/src/fault.rs` — VEH handler + crash report writer
- `crates/rt/src/hle.rs`, `crates/rt/src/nvn/mod.rs`, `crates/rt/src/display.rs` — breadcrumb hooks
- `crates/maxwell/src/translate.rs` — `sanitize_mufu` (`Options::sanitize_mufu` field)
- `crates/maxwell/src/sm70.rs` + `sm70x.rs` — SM70 (Volta/Turing/Ampere) decode and transcode
- `crates/rt/src/gpu/vulkan/pipeline.rs` — shader dumps + SPIR-V disassembly, sanitize gate
- `crates/rt/src/gpu/vulkan/mod.rs` + `images.rs` — VK_EXT_debug_utils object naming, texture trace
- `crates/rt/src/host1x/nvdec.rs` — NAL splitter, `nal_trace.log`, Annex-B dump
- `crates/rt/src/aot.rs`, `jit.rs`, `debug_tools.rs`, `report.rs` — ahead-of-time module tables, JIT, crash reports

## Getting a working copy

```
git clone https://github.com/heai25/port-debug.git
cd port-debug
powershell -File setup.ps1
```

`setup.ps1` installs what is missing, downloads every crate and builds the tool; the
recompiler is already in the folder. Then set your game library path in
`singularity-tool.cmd` (`SWITCHRECOMP_HOME`) and put your own paths in `library.json`,
which ships as a placeholder template: it names no game, no dump folder and no machine.
Add your game entry from there.
