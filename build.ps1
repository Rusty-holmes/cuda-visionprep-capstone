$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$cudaRoot = $env:CUDA_PATH
if (-not $cudaRoot) {
    $cudaRoot = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5'
}
$nvcc = Join-Path $cudaRoot 'bin\nvcc.exe'
$vswhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path -LiteralPath $nvcc)) {
    throw "nvcc not found at $nvcc. Install CUDA Toolkit or set CUDA_PATH."
}
$vsPath = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) {
    throw 'Microsoft Visual C++ x64 build tools are required.'
}

$buildDir = Join-Path $projectRoot 'build'
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null
$source = Join-Path $projectRoot 'src\visionprep.cu'
$exe = Join-Path $buildDir 'visionprep.exe'
$devCmd = Join-Path $vsPath 'Common7\Tools\VsDevCmd.bat'
$command = 'call "' + $devCmd + '" -arch=x64 -no_logo && "' + $nvcc + '" -std=c++17 -O2 -arch=sm_75 "' + $source + '" -o "' + $exe + '"'
& $env:ComSpec /d /s /c $command
if ($LASTEXITCODE -ne 0) {
    throw "CUDA build failed with exit code $LASTEXITCODE"
}
Write-Output "Built $exe"
