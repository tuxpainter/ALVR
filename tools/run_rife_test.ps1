$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) {
    throw "Visual Studio C++ Build Tools not found"
}
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"

$cmdLine = "call `"$vcvars`" >nul && cl /nologo /EHsc /std:c++17 /O2 /W3 /Iopenvr\headers /Ialvr\server_openvr\cpp tools\test_rife_dml.cpp alvr\server_openvr\cpp\platform\win32\RifeDirectML.cpp alvr\server_openvr\cpp\platform\win32\RifeHipRdna4.cpp alvr\server_openvr\cpp\platform\win32\RifeFrameGen.cpp /Fe:test_rife_dml.exe && test_rife_dml.exe alvr\server_openvr\rife\rife426.afxw 3840 1920 0.5 && test_rife_dml.exe alvr\server_openvr\rife\rife426.afxw 3840 1920 0.4"
cmd /c $cmdLine
exit $LASTEXITCODE
