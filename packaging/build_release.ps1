<#
.SYNOPSIS
    Build, verify, and archive VisionForge Windows desktop packages (CPU / CUDA 12.1) and model weights.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File packaging\build_release.ps1 -Variant cpu -PythonExe D:\VisionForge\build\env-cpu\python.exe -SevenZipExe D:\VisionForge\build\env-cpu\Library\bin\7z.exe
    powershell -ExecutionPolicy Bypass -File packaging\build_release.ps1 -Variant cuda121 -PythonExe C:\Users\12496\anaconda3\envs\visionforge\python.exe -SevenZipExe D:\VisionForge\build\env-cpu\Library\bin\7z.exe -PackageModels
#>
[CmdletBinding()]
param(
    [ValidateSet("cpu", "cuda121")]
    [string]$Variant = "cpu",
    [Parameter(Mandatory = $true)]
    [string]$PythonExe,
    [string]$SevenZipExe = "",
    [string]$Version = "1.0.0",
    [switch]$SkipSelfTest,
    [switch]$SkipArchive,
    [switch]$PackageModels,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DistBase = Join-Path $RepoRoot "dist\$Variant"
$WorkBase = Join-Path $RepoRoot "build\pyi-$Variant"
$AppDir = Join-Path $DistBase "VisionForge"
$ReleaseDir = Join-Path $RepoRoot "release_artifacts\v$Version"

if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}

if (-not $SevenZipExe) {
    $candidates = @(
        (Join-Path $RepoRoot "build\env-cpu\bin\7z.exe"),
        (Join-Path $RepoRoot "build\env-cpu\Library\bin\7z.exe"),
        "C:\Program Files\7-Zip\7z.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { $SevenZipExe = $c; break }
    }
    if (-not $SevenZipExe) {
        $cmd = Get-Command 7z.exe -ErrorAction SilentlyContinue
        if ($cmd) { $SevenZipExe = $cmd.Source }
    }
}

Write-Host "=== Building VisionForge v$Version ($Variant) ===" -ForegroundColor Cyan
Write-Host "RepoRoot  : $RepoRoot"
Write-Host "PythonExe : $PythonExe"
Write-Host "DistDir   : $AppDir"

$env:VISIONFORGE_VARIANT = $Variant
$env:VISIONFORGE_DIST_NAME = "VisionForge"

if (Test-Path $DistBase) { Remove-Item $DistBase -Recurse -Force }
if (Test-Path $WorkBase) { Remove-Item $WorkBase -Recurse -Force }

Push-Location $RepoRoot
try {
    $pyiArgs = @(
        "-m", "PyInstaller",
        (Join-Path $RepoRoot "VisionForge.spec"),
        "--noconfirm",
        "--distpath", $DistBase,
        "--workpath", $WorkBase
    )
    if ($Clean) { $pyiArgs += "--clean" }
    & $PythonExe @pyiArgs
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed for $Variant (exit code $LASTEXITCODE)"
    }
} finally {
    Pop-Location
}

if (-not (Test-Path (Join-Path $AppDir "VisionForge.exe"))) {
    throw "VisionForge.exe not found at $AppDir"
}

# Populate root-level user-facing docs, licenses, and empty models skeleton
Copy-Item (Join-Path $RepoRoot "LICENSE") (Join-Path $AppDir "LICENSE") -Force
Copy-Item (Join-Path $RepoRoot "NOTICE") (Join-Path $AppDir "NOTICE") -Force
Copy-Item (Join-Path $RepoRoot "sam3_src\LICENSE") (Join-Path $AppDir "SAM3_LICENSE.txt") -Force
Copy-Item (Join-Path $RepoRoot "packaging\PORTABLE_README.txt") (Join-Path $AppDir "使用说明-README.txt") -Force

$ModelsSkeleton = Join-Path $AppDir "models"
New-Item -ItemType Directory -Path (Join-Path $ModelsSkeleton "grounding_dino") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $ModelsSkeleton "sam3\sam3") -Force | Out-Null
@"
Place offline model weights in this folder:

1. GroundingDINO (~890 MB):
   Extract VisionForge-models-grounding-dino-base.zip directly into the VisionForge root folder,
   so the weights sit at:
   models\grounding_dino\models--IDEA-Research--grounding-dino-base\snapshots\12bdfa3120f3e7ec7b434d90674b3396eccf88eb\model.safetensors

2. SAM3 (~3.3 GB, optional):
   Place sam3.pt at:
   models\sam3\sam3\sam3.pt
"@ | Set-Content -Path (Join-Path $ModelsSkeleton "README.txt") -Encoding UTF8

# Run headless self-test from external working directory (simulates fresh user machine)
if (-not $SkipSelfTest) {
    $SelfTestJson = Join-Path $RepoRoot "build\selftest_${Variant}_clean.json"
    if (Test-Path $SelfTestJson) { Remove-Item $SelfTestJson -Force }
    Write-Host "Running clean self-test on $($AppDir)\VisionForge.exe ..." -ForegroundColor Cyan
    Push-Location $env:TEMP
    try {
        $proc = Start-Process -FilePath (Join-Path $AppDir "VisionForge.exe") `
            -ArgumentList @("--self-test-out", $SelfTestJson) `
            -WorkingDirectory $env:TEMP `
            -Wait -PassThru
        $rc = $proc.ExitCode
    } finally {
        Pop-Location
    }
    if (-not (Test-Path $SelfTestJson)) {
        throw "Self-test did not produce report at $SelfTestJson (exit code $rc)"
    }
    $reportText = Get-Content $SelfTestJson -Raw
    Write-Host $reportText
    $report = $reportText | ConvertFrom-Json
    if ($rc -ne 0 -or -not $report.ok) {
        throw "Self-test failed for $Variant!"
    }
}

if (-not $SkipArchive) {
    if (-not $SevenZipExe -or -not (Test-Path $SevenZipExe)) {
        throw "7z.exe is required for archiving. Pass -SevenZipExe or install 7zip."
    }
    New-Item -ItemType Directory -Path $ReleaseDir -Force | Out-Null

    if ($Variant -eq "cpu") {
        $OutZip = Join-Path $ReleaseDir "VisionForge-v$Version-win64-cpu.zip"
        if (Test-Path $OutZip) { Remove-Item $OutZip -Force }
        Write-Host "Archiving CPU portable zip -> $OutZip" -ForegroundColor Cyan
        Push-Location $DistBase
        try {
            & $SevenZipExe a -tzip -mx=7 -mmt=on $OutZip "VisionForge"
            if ($LASTEXITCODE -ne 0) { throw "7z failed creating $OutZip" }
        } finally {
            Pop-Location
        }
    } else {
        $Out7z = Join-Path $ReleaseDir "VisionForge-v$Version-win64-cuda121.7z"
        Get-ChildItem -Path $ReleaseDir -Filter "VisionForge-v$Version-win64-cuda121.7z*" -ErrorAction SilentlyContinue | Remove-Item -Force
        Write-Host "Archiving CUDA 12.1 portable 7z -> $Out7z" -ForegroundColor Cyan
        Push-Location $DistBase
        try {
            & $SevenZipExe a -t7z -m0=lzma2 -mx=7 -mmt=on $Out7z "VisionForge"
            if ($LASTEXITCODE -ne 0) { throw "7z failed creating $Out7z" }
            $sizeBytes = (Get-Item $Out7z).Length
            $limitBytes = 1950MB
            if ($sizeBytes -gt $limitBytes) {
                Write-Warning ("Single .7z is {0:N1} MB (> 1950 MB GitHub safety margin); re-packing as 1900 MB split volumes..." -f ($sizeBytes / 1MB))
                Remove-Item $Out7z -Force
                & $SevenZipExe a -t7z -m0=lzma2 -mx=7 -mmt=on -v1900m $Out7z "VisionForge"
                if ($LASTEXITCODE -ne 0) { throw "7z split volume creation failed" }
            }
        } finally {
            Pop-Location
        }
    }

    if ($PackageModels) {
        $GdinoSrc = Join-Path $RepoRoot "models\grounding_dino\models--IDEA-Research--grounding-dino-base"
        if (-not (Test-Path $GdinoSrc)) {
            throw "GroundingDINO weights not found at $GdinoSrc"
        }
        $OutModelsZip = Join-Path $ReleaseDir "VisionForge-models-grounding-dino-base.zip"
        if (Test-Path $OutModelsZip) { Remove-Item $OutModelsZip -Force }
        Write-Host "Archiving GroundingDINO offline weights -> $OutModelsZip" -ForegroundColor Cyan
        Push-Location $RepoRoot
        try {
            & $SevenZipExe a -tzip -mx=1 -mmt=on $OutModelsZip "models\grounding_dino\models--IDEA-Research--grounding-dino-base"
            if ($LASTEXITCODE -ne 0) { throw "7z failed creating $OutModelsZip" }
        } finally {
            Pop-Location
        }
    }

    # Generate SHA256SUMS.txt
    $SumFile = Join-Path $ReleaseDir "SHA256SUMS.txt"
    $lines = @()
    foreach ($f in (Get-ChildItem -File $ReleaseDir | Where-Object { $_.Name -ne "SHA256SUMS.txt" } | Sort-Object Name)) {
        $hash = (Get-FileHash -Path $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        $lines += "$hash  $($f.Name)"
    }
    $lines | Set-Content -Path $SumFile -Encoding ASCII
    Write-Host "Generated $SumFile" -ForegroundColor Green
}

Write-Host "=== Done ($Variant) ===" -ForegroundColor Green
