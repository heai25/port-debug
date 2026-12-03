# Rebuilds switchrecomp.exe and "Singularity Tool.exe" from this folder's source.
# Games are not built here: build or rebuild them from the app, or with switchrecomp.exe.
# Option: -MinFreeGB <n> (free RAM to wait for, default 10).
param([double]$MinFreeGB = 10)

$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
$log = Join-Path $root "setup-build.log"
"build started $(Get-Date)" | Set-Content $log
function Say($msg) { Write-Host $msg; Add-Content $log $msg }

# --- toolchain -------------------------------------------------------------------------------------------
if (-not (Get-Command cargo -ErrorAction SilentlyContinue) -and (Test-Path "$env:USERPROFILE\.cargo\bin\cargo.exe")) {
    $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
}
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { Say "Rust is not installed. Run setup.ps1, or get Rust from https://rustup.rs."; exit 1 }
if (-not (Test-Path "$root\kirikae-src\crates\rt\Cargo.toml")) { Say "kirikae-src is missing. Re-clone https://github.com/heai25/port-debug.git"; exit 1 }

# Pin Microsoft's linker: devkitPro, MSYS2, Git and Cygwin put a Unix link.exe on PATH that rustc would call instead.
if (-not $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vs) {
            $ver = (Get-Content "$vs\VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt" -ErrorAction SilentlyContinue | Select-Object -First 1)
            if ($ver) {
                $link = "$vs\VC\Tools\MSVC\$($ver.Trim())\bin\Hostx64\x64\link.exe"
                if (Test-Path $link) { $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = $link }
            }
        }
    }
}
if (-not $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER) { Say "Visual Studio C++ build tools not found (run setup.ps1, or install 'Desktop development with C++')."; exit 1 }
Say "Linker: $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER"

# --- RAM guard -------------------------------------------------------------------------------------------
Add-Type -AssemblyName Microsoft.VisualBasic
$ci = New-Object Microsoft.VisualBasic.Devices.ComputerInfo
function FreeGB { [math]::Round($ci.AvailablePhysicalMemory / 1GB, 1) }
function WaitRam {
    $said = $false
    while ((FreeGB) -lt $MinFreeGB) {
        if (-not $said) { Say "  waiting for $MinFreeGB GB of free RAM (now $(FreeGB) GB)..."; $said = $true }
        Start-Sleep 5
    }
}
# Two compile jobs at a time keeps the big crates from filling RAM.
$env:CARGO_BUILD_JOBS = "2"
$env:CARGO_TARGET_DIR = Join-Path $env:LOCALAPPDATA "srt-tool"   # short path: the MSVC linker fails over 260 characters

$results = @()
Say ""; Say "== switchrecomp.exe + Singularity Tool.exe"
WaitRam
Push-Location $root
$t = Get-Date
$out = cargo build --release --offline --message-format short 2>&1 | Out-String
if ($LASTEXITCODE -ne 0 -and $out -match 'offline|no matching package|failed to get|download') {
    Say "  offline build needs crates that are not cached yet; retrying online"
    $out = cargo build --release --message-format short 2>&1 | Out-String
}
$ok = $LASTEXITCODE -eq 0
Pop-Location
Add-Content $log $out
if ($ok) {
    Copy-Item "$env:CARGO_TARGET_DIR\release\switchrecomp.exe" "$root\switchrecomp.exe" -Force
    Copy-Item "$env:CARGO_TARGET_DIR\release\switchrecomp-app.exe" "$root\Singularity Tool.exe" -Force
    $results += "OK      tool + app ({0:N0} s)" -f ((Get-Date) - $t).TotalSeconds
} else {
    $first = ($out -split "`n" | Select-String '^error' | Select-Object -First 1).Line
    $results += "FAILED  tool + app: $first"
}

Say ""; Say "== summary ($(Get-Date))"
$results | ForEach-Object { Say "  $_" }
Say "Full log: $log"
if ($results -match '^FAILED') { exit 1 }
