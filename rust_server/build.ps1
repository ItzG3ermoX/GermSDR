# Build the pure-Rust GermSDR server (rust_dsp + rust_server).
# Usage: powershell -ExecutionPolicy Bypass -File rust_server\build.ps1
$ErrorActionPreference = "Stop"

$cargo = Join-Path $env:USERPROFILE ".cargo\bin\cargo.exe"
if (-not (Test-Path $cargo)) { $cargo = "cargo" }

# On Windows GNU toolchains, rustc may need rust-mingw's self-contained linker
# tools (ld/dlltool/as) on PATH.
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
$sc = Join-Path $env:USERPROFILE ".rustup\toolchains\stable-x86_64-pc-windows-gnu\lib\rustlib\x86_64-pc-windows-gnu\bin\self-contained"
if (Test-Path $sc) { $env:PATH = "$sc;$env:PATH" }

Push-Location $PSScriptRoot
try {
    & $cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
} finally {
    Pop-Location
}
Write-Host "Built rust_server\target\release\germsdr-server.exe"
