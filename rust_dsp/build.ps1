# Build the GermSDR native Rust DSP core and copy it next to the backend.
# Usage (from anywhere):  powershell -ExecutionPolicy Bypass -File rust_dsp\build.ps1
$ErrorActionPreference = "Stop"

$cargo = Join-Path $env:USERPROFILE ".cargo\bin\cargo.exe"
if (-not (Test-Path $cargo)) { $cargo = "cargo" }

Push-Location $PSScriptRoot
try {
    & $cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
} finally {
    Pop-Location
}

$root = Split-Path $PSScriptRoot -Parent
$release = Join-Path $PSScriptRoot "target\release"
$names = @("germsdr_dsp.dll", "libgermsdr_dsp.so", "libgermsdr_dsp.dylib")
foreach ($name in $names) {
    $src = Join-Path $release $name
    if (Test-Path $src) {
        Copy-Item $src (Join-Path $root "backend\$name") -Force
        Write-Host "Installed backend\$name"
    }
}
