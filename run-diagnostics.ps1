# Diagnostic runs for a recompiled Switch game.
# Usage: .\run-diagnostics.ps1 -Exe <path to the game's exe>   -> full diagnostic run
#        .\run-diagnostics.ps1 -Exe <path> -Sanitize           -> NaN / FMZ sanitizer test (black 3D check)
#        .\run-diagnostics.ps1 -Exe <path> -Dump              -> dump shaders, textures, H.264 packets
#        .\run-diagnostics.ps1 -Exe <path> -Plain            -> no instrumentation
# Without -Exe it runs the newest exe under $env:SWITCHRECOMP_HOME\games.
param(
    [string]$Exe,
    [switch]$Sanitize,
    [switch]$Dump,
    [switch]$Plain
)

if (-not $Exe) {
    $root = Join-Path $env:SWITCHRECOMP_HOME 'games'
    $found = Get-ChildItem -Path $root -Recurse -Filter '*.exe' -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $found) {
        Write-Host "no game exe under $root; pass -Exe <path>"
        exit 1
    }
    $Exe = $found.FullName
}
$dir = Join-Path $PSScriptRoot "debug_dumps"

$env:RUST_BACKTRACE = "1"

if (-not $Plain) {
    $env:KIRIKAE_DEBUG_DIR = $dir
    $env:KIRIKAE_CRASH_REPORT = "1"
}

if ($Sanitize) {
    $env:KIRIKAE_SHADER_SANITIZE = "1"
}

if ($Dump -or -not $Sanitize -and -not $Plain) {
    $env:KIRIKAE_DUMP_SHADERS = "1"
    $env:KIRIKAE_DUMP_TEXTURES = "1"
    $env:KIRIKAE_DUMP_H264 = "1"
    $env:KIRIKAE_VK_NAMES = "1"
    $env:VK_INSTANCE_LAYERS = "VK_LAYER_KHRONOS_validation"
    $env:RUST_LOG = "info,kirikae_rt=debug"
}

Push-Location (Split-Path $Exe)
try {
    if (-not $Plain) {
        Write-Host "dumps and crash_report.txt go to: $dir"
    }
    & $Exe
    Write-Host "exit code $LASTEXITCODE"
    if ($Plain) {
        exit
    }
    # Point out what the run produced.
    foreach ($f in @("crash_report.txt", "textures\texture_trace.log", "video\nal_trace.log")) {
        $p = Join-Path $dir $f
        if (Test-Path $p) {
            Write-Host "wrote $p"
        }
    }
}
finally {
    Pop-Location
}
