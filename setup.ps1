# SwitchRecomp setup: downloads everything this folder needs, then builds the tool and the app.
# Run it once after cloning. Everything is logged to setup.log.
$ErrorActionPreference = 'Continue'
$root = $PSScriptRoot
$log = Join-Path $root 'setup.log'
"SwitchRecomp setup started $(Get-Date)" | Set-Content $log
function Say($m) { Write-Host $m; Add-Content $log $m }
function Step($m) { Say ''; Say "== $m" }
$tmp = Join-Path $env:TEMP 'switchrecomp-setup'
New-Item -ItemType Directory -Force $tmp | Out-Null
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

# Files from a zip, a browser download or another PC can be marked "from the internet";
# Windows then blocks them.
Get-ChildItem $root -Recurse -File -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue

# --- 1. Git and the Kirikae submodule --------------------------------------------------------------------
Step 'Kirikae submodule (the recompiler this project builds on)'
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Say '  git is not installed. Install Git for Windows from https://git-scm.com/downloads and run this again.'
    exit 1
}
if (-not (Test-Path (Join-Path $root 'kirikae-src\crates\rt\Cargo.toml'))) {
    Say '  not fetched yet: downloading the submodule (git submodule update)'
    Push-Location $root
    & git submodule update --init --recursive 2>&1 | ForEach-Object { Add-Content $log $_ }
    Pop-Location
    if (-not (Test-Path (Join-Path $root 'kirikae-src\crates\rt\Cargo.toml'))) {
        Say '  the submodule is still missing. Run: git submodule update --init --recursive'
        exit 1
    }
}
Say "  present: $root\kirikae-src"

# --- 2. Rust --------------------------------------------------------------------------------------------
Step 'Rust (compiles the tool, the app and the games)'
$cargoBin = Join-Path $env:USERPROFILE '.cargo\bin'
if (-not (Get-Command cargo -ErrorAction SilentlyContinue) -and (Test-Path (Join-Path $cargoBin 'cargo.exe'))) { $env:PATH = "$cargoBin;$env:PATH" }
if (Get-Command cargo -ErrorAction SilentlyContinue) {
    Say "  found: $((cargo --version) 2>$null)"
} else {
    Say '  not installed: downloading the official installer (rustup) ...'
    $ri = Join-Path $tmp 'rustup-init.exe'
    try { Invoke-WebRequest 'https://win.rustup.rs/x86_64' -OutFile $ri -UseBasicParsing } catch { Say "  download failed: $_"; Say '  Install Rust yourself from https://rustup.rs and run setup.ps1 again.'; exit 1 }
    & $ri -y --default-toolchain stable --profile minimal 2>&1 | ForEach-Object { Add-Content $log $_ }
    $env:PATH = "$cargoBin;$env:PATH"
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { Say '  Rust did not install. See setup.log, or install it from https://rustup.rs.'; exit 1 }
    Say "  installed: $((cargo --version) 2>$null)"
}
& rustup default stable-x86_64-pc-windows-msvc 2>&1 | ForEach-Object { Add-Content $log $_ }

# --- 3. Visual C++ build tools ---------------------------------------------------------------------------
Step 'Visual C++ build tools (the linker and Windows libraries)'
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
function FindVC { if (Test-Path $vswhere) { & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath } }
$vs = FindVC
if ($vs) {
    Say "  found: $vs"
} else {
    Say '  not installed: downloading Microsoft''s Build Tools installer ...'
    Say '  (about 2-4 GB; Windows asks for permission. Leave the window open until it finishes.)'
    $bt = Join-Path $tmp 'vs_BuildTools.exe'
    try { Invoke-WebRequest 'https://aka.ms/vs/17/release/vs_BuildTools.exe' -OutFile $bt -UseBasicParsing } catch { Say "  download failed: $_"; Say '  Install "Build Tools for Visual Studio" with "Desktop development with C++" and run setup.ps1 again.'; exit 1 }
    $p = Start-Process $bt -ArgumentList '--passive','--wait','--norestart','--add','Microsoft.VisualStudio.Workload.VCTools','--includeRecommended' -Wait -PassThru
    Say "  installer finished (exit code $($p.ExitCode))"
    $vs = FindVC
    if (-not $vs) { Say '  The C++ build tools are still missing. Install "Desktop development with C++" from the Visual Studio Installer and run setup.ps1 again.'; exit 1 }
    Say "  installed: $vs"
}

# --- 4. Every library the crates need --------------------------------------------------------------------
Step 'Crates from crates.io (eframe, egui, serde, image, ruzstd, cranelift, vulkano, opus build)'
$env:CARGO_TARGET_DIR = Join-Path $env:LOCALAPPDATA 'srt-tool'   # short path: the MSVC linker fails over 260 characters
Say '  downloading once; later builds work offline'
Push-Location $root
& cargo fetch 2>&1 | ForEach-Object { Add-Content $log $_ }
$fetchTool = $LASTEXITCODE
& cargo fetch --manifest-path (Join-Path $root 'kirikae-src\Cargo.toml') 2>&1 | ForEach-Object { Add-Content $log $_ }
$fetchKirikae = $LASTEXITCODE
Pop-Location
if ($fetchTool -eq 0 -and $fetchKirikae -eq 0) { Say '  ready' } else { Say '  some crates could not be downloaded now (no internet?); the build below will try again' }

# --- 5. Build the tool and the app -----------------------------------------------------------------------
Step 'Building switchrecomp.exe and Singularity Tool.exe'
if (-not $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER) {
    if (Test-Path $vswhere) {
        $ver = (Get-Content "$vs\VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt" -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($ver) {
            $link = "$vs\VC\Tools\MSVC\$($ver.Trim())\bin\Hostx64\x64\link.exe"
            if (Test-Path $link) { $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = $link }
        }
    }
}
if ($env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER) { Say "  linker: $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER" }
$env:CARGO_BUILD_JOBS = '2'   # two jobs at a time keeps a big build from filling the RAM
Push-Location $root
$out = cargo build --release --message-format short 2>&1 | Out-String
$ok = $LASTEXITCODE -eq 0
Pop-Location
Add-Content $log $out
if ($ok) {
    Copy-Item "$env:CARGO_TARGET_DIR\release\switchrecomp.exe" (Join-Path $root 'switchrecomp.exe') -Force
    Copy-Item "$env:CARGO_TARGET_DIR\release\switchrecomp-app.exe" (Join-Path $root 'Singularity Tool.exe') -Force
    Say "  built: switchrecomp.exe and Singularity Tool.exe in $root"
} else {
    $first = ($out -split "`n" | Select-String '^error' | Select-Object -First 1).Line
    Say "  build failed: $first"
    Say '  Fix that and run setup.ps1 again, or run build.ps1 after.'
    exit 1
}

# --- 6. Folders, keys and shortcut -----------------------------------------------------------------------
Step 'Folders, keys and shortcut'
New-Item -ItemType Directory -Force (Join-Path $root 'games') | Out-Null
New-Item -ItemType Directory -Force (Join-Path $root 'keys') | Out-Null
$keyDirs = @((Join-Path $root 'keys'), $root) + (@('sudachi','eden','yuzu','suyu','citron','Ryujinx') | ForEach-Object { Join-Path $env:APPDATA "$_\keys"; Join-Path $env:APPDATA "$_\system" })
$prod = $keyDirs | ForEach-Object { Join-Path $_ 'prod.keys' } | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($prod) { Say "  console keys: $prod" } else { Say '  console keys: not found. Put prod.keys and title.keys (dumped from your own Switch) in the "keys" folder to open encrypted dumps. They are git-ignored and never uploaded.' }
$app = Join-Path $root 'Singularity Tool.exe'
$lnk = Join-Path ([Environment]::GetFolderPath('Desktop')) 'Singularity Tool.lnk'
$sh = New-Object -ComObject WScript.Shell
$s = $sh.CreateShortcut($lnk); $s.TargetPath = $app; $s.WorkingDirectory = $root; $s.IconLocation = "$app,0"; $s.Save()
Say "  desktop shortcut: $lnk"

# --- 7. Check --------------------------------------------------------------------------------------------
Step 'Checking this PC (switchrecomp doctor)'
& (Join-Path $root 'switchrecomp.exe') doctor 2>&1 | ForEach-Object { Say "  $_" }

Say ''
Say 'Setup finished. Open Singularity Tool from the desktop shortcut, add a game to library.json, and build it from your own dump.'
Say 'To rebuild after changing source: powershell -File build.ps1'
