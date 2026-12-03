# Metroid Prime Remastered diagnostic runs (Part 3 commands, adapted to this machine).
# Usage: .\run-mpr.ps1            -> full diagnostic run
#        .\run-mpr.ps1 -Sanitize   -> NaN / FMZ sanitizer test (black 3D check)
#        .\run-mpr.ps1 -Dump       -> dump shaders, textures, H.264 packets
#        .\run-mpr.ps1 -Plain      -> no instrumentation
param(
    [switch]$Sanitize,
    [switch]$Dump,
    [switch]$Plain
)

# Point these at your own library — nothing game-related ships with this repo.
$exe = "$env:SWITCHRECOMP_HOME\games\metroid-prime-remastered\metroid-prime-remastered.exe"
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

Push-Location (Split-Path $exe)
try {
    if (-not $Plain) {
        Write-Host "dumps and crash_report.txt go to: $dir"
    }
    & $exe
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
