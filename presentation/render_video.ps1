$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$presentation = $PSScriptRoot
$audioDir = Join-Path $presentation 'audio'
$renderDir = Join-Path $presentation 'rendered_slides'
New-Item -ItemType Directory -Force -Path $audioDir, $renderDir | Out-Null

python (Join-Path $presentation 'make_slides.py')
if ($LASTEXITCODE -ne 0) { throw 'Slide rendering failed.' }

$ffmpeg = py -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $ffmpeg)) { throw 'Install imageio-ffmpeg with: python -m pip install imageio-ffmpeg' }
$narration = Get-Content (Join-Path $presentation 'narration.json') -Raw | ConvertFrom-Json
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.SelectVoice('Microsoft Zira Desktop')
$synth.Rate = 0
try {
    $concat = Join-Path $renderDir 'segments.txt'
    Remove-Item $concat -ErrorAction SilentlyContinue
    for ($index = 0; $index -lt $narration.Count; $index++) {
        $number = '{0:D2}' -f ($index + 1)
        $audioPath = Join-Path $audioDir "narration_$number.wav"
        $slidePath = Join-Path $presentation "slide_$number.png"
        $segmentPath = Join-Path $renderDir "segment_$number.mp4"
        $synth.SetOutputToWaveFile($audioPath)
        $synth.Speak($narration[$index].body)
        $synth.SetOutputToNull()
        & $ffmpeg -y -loop 1 -framerate 24 -i $slidePath -i $audioPath -c:v libx264 -preset medium -tune stillimage -pix_fmt yuv420p -c:a aac -b:a 128k -shortest -vf 'scale=1600:900,format=yuv420p' $segmentPath 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Video segment $number failed." }
        Add-Content -Path $concat -Value "file '$($segmentPath.Replace('\','/'))'" -Encoding utf8
        Write-Host "Rendered narrated slide $number of $($narration.Count)."
    }
    $videoPath = Join-Path $presentation 'visionprep-capstone.mp4'
    & $ffmpeg -y -f concat -safe 0 -i $concat -c copy -movflags +faststart $videoPath 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Final video assembly failed.' }
} finally {
    $synth.Dispose()
}

Write-Host "Presentation video: $(Join-Path $presentation 'visionprep-capstone.mp4')"
