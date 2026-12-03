# Port-Debug — Kirikae debug suite for Metroid Prime Remastered

Everything here is for debugging an MPR native build — the recompiled executable
your Kirikae checkout produces, at `<your-game-library>\games\metroid-prime-remastered\metroid-prime-remastered.exe`.
All instrumentation is gated behind `KIRIKAE_*` environment variables: with none set,
the game runs with zero debug overhead.

> **You need to bring your own game.** This repository contains no Switch game
> content: no ROMFS or ExeFS images, no NSP/XCI/NCA/NSO dumps, no `prod.keys`, and
> nothing derived from a dump (dumped video streams, textures, shader blobs). Those
> paths are all in `.gitignore`. Point the tool at a build you made from your own copy.

## GUI

The `src/` folder is the GUI's source (`main.rs` + `app.rs`, with `crypto/`, `seeds.rs`,
`shaders.rs` and friends), and `src/Cargo.toml` builds it as the `switchrecomp` binary.
It has a **Debug** tab with a toggle for every switch. Check the boxes, press **Play**,
and the tool sets the matching `KIRIKAE_*` variables on the game process. Settings persist
in `switchrecomp-app.json`. Start it from this folder with `singularity-tool.cmd` (uses
your existing game library).

The checked-in `Singularity Tool.exe` and `switchrecomp.exe` were built from a slightly
newer revision than the source here, so treat `src/` as reference — expect to reconcile a
few things before it compiles clean. It depends on the crates in the `kirikae-src`
submodule, so clone with `--recurse-submodules` first.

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

## PowerShell runs (adapted from part3)

```
.\run-mpr.ps1          # full diagnostics: breadcrumbs, validation, shader/texture/NAL dumps
.\run-mpr.ps1 -Sanitize # NaN / FMZ sanitizer test (black 3D check)
.\run-mpr.ps1 -Dump     # dump shaders, textures, H.264 packets for offline inspection
.\run-mpr.ps1 -Plain    # no instrumentation
```

## VS Code (F5, CodeLLDB)

`.vscode/launch.json` launches `metroid-prime-remastered.exe` with the four configurations
above. For a freeze on `nvnSyncWait`/Horizon events, use the "plain run" configuration,
let it hang, press Pause, and read the blocked thread's call stack; the attach
configuration joins a game already running.

## Crash report reading order

1. Faulting address near 0 → null dereference: check the last `hle service` line in the
   trail; a stubbed `nn::*` service likely returned 0 instead of a handle.
2. Fault inside guest space (`0x1000000000+`) → unmapped NVN pool/heap region.
3. Trail order is newest-last, so read the last lines first for what happened just before.

## Code locations (in the `kirikae-src` submodule)

- `crates/rt/src/debug_tools.rs` — config, dump folder, breadcrumb ring buffer, crash report
- `crates/rt/src/fault.rs` — VEH handler + crash report writer
- `crates/rt/src/hle.rs`, `crates/rt/src/nvn/mod.rs`, `crates/rt/src/display.rs` — breadcrumb hooks
- `crates/maxwell/src/translate.rs` — `sanitize_mufu` (`Options::sanitize_mufu` field)
- `crates/rt/src/gpu/vulkan/pipeline.rs` — shader dumps + SPIR-V disassembly, sanitize gate
- `crates/rt/src/gpu/vulkan/mod.rs` + `images.rs` — VK_EXT_debug_utils object naming, texture trace
- `crates/rt/src/host1x/nvdec.rs` — NAL splitter, `nal_trace.log`, Annex-B dump
- `src/app.rs` (the debug tool's own GUI source, in this repo) — Debug tab (GUI toggles, env passing to Play)

## Getting a working copy

```
git clone --recurse-submodules https://github.com/heai25/port-debug.git
```

Then set your game library path in `singularity-tool.cmd` (`SWITCHRECOMP_HOME`) and
build the debug tool. Your local game-library state lives in `library.json`, which is
not tracked — it names your own dump paths.
