$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$env:PATH = "C:\Users\a\.cargo\bin;C:\Program Files\LLVM\bin;C:\Program Files\CMake\bin;C:\Program Files\Git\usr\bin;" + $env:PATH
$env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"

# Refresh rustup default toolchain if needed
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "cargo not found on PATH"
}

$vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"

# Only prepare Windows deps (libvpl etc.) if not already built
$vplLib = Join-Path $RepoRoot "deps\windows\libvpl\alvr_build\lib\vpl.lib"
$needDeps = -not (Test-Path $vplLib)

$steps = @("call `"$vcvars`" >nul")
if ($needDeps) {
    $steps += "cargo xtask prepare-deps --platform windows --ci"
}
$steps += "cargo test -p alvr_session"
$steps += "cargo xtask build-streamer --platform windows --release"

$fullCmd = $steps -join " && "
Write-Host "Running: $fullCmd"
cmd /c $fullCmd
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
