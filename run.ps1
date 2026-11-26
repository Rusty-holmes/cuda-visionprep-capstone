param(
    [int]$Count = 256,
    [int]$Width = 128,
    [int]$Height = 128,
    [int]$Device = 0
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
Push-Location $projectRoot
try {
    $inputDir = 'data\input'
    $outputDir = 'data\output'
    $proofDir = 'proof'
    New-Item -ItemType Directory -Force -Path $proofDir | Out-Null
    & (Join-Path $projectRoot 'build.ps1')
    if ($LASTEXITCODE -ne 0) { throw 'CUDA build failed.' }

    python scripts\generate_dataset.py --output $inputDir --count $Count --width $Width --height $Height 2>&1 |
        Tee-Object -FilePath (Join-Path $proofDir 'run.log')
    if ($LASTEXITCODE -ne 0) { throw 'Dataset generation failed.' }

    nvidia-smi 2>&1 | Out-File -FilePath (Join-Path $proofDir 'gpu_info.txt') -Encoding utf8
    & build\visionprep.exe --input $inputDir --output $outputDir --operation all --device $Device 2>&1 |
        Tee-Object -FilePath (Join-Path $proofDir 'run.log') -Append
    if ($LASTEXITCODE -ne 0) { throw 'CUDA image processing failed.' }

    python scripts\verify_results.py --input $inputDir --output $outputDir --proof $proofDir 2>&1 |
        Tee-Object -FilePath (Join-Path $proofDir 'run.log') -Append
    if ($LASTEXITCODE -ne 0) { throw 'Pixel verification failed.' }
} finally {
    Pop-Location
}
