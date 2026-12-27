# fetch_deps.ps1 - ensure _deps/ contains ONNX Runtime and DirectML runtimes.
# Source priority: 1) legacy build cache  2) NuGet download.
# Usage: powershell -ExecutionPolicy Bypass -File scripts/fetch_deps.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$deps = Join-Path $root "_deps"
$legacyDeps = Join-Path $root "legacy\build\cpp-x64\_deps"
$ortVersion = "1.24.4"
$dmlVersion = "1.15.4"

function Ensure-Ort {
    $dest = Join-Path $deps "ort"
    if (Test-Path (Join-Path $dest "win-x64\onnxruntime.lib")) {
        Write-Host "[ort] already present, skip"
        return
    }
    New-Item -ItemType Directory -Force -Path $dest | Out-Null

    $legacyInc = Join-Path $legacyDeps "onnxruntime-directml-$ortVersion\build\native\include"
    $legacyNat = Join-Path $legacyDeps "onnxruntime-directml-$ortVersion\runtimes\win-x64\native"
    if ((Test-Path (Join-Path $legacyInc "onnxruntime_cxx_api.h")) -and
        (Test-Path (Join-Path $legacyNat "onnxruntime.lib"))) {
        Write-Host "[ort] copying $ortVersion from legacy cache"
        Copy-Item $legacyInc (Join-Path $dest "include") -Recurse -Force
        Copy-Item $legacyNat (Join-Path $dest "win-x64") -Recurse -Force
        return
    }

    Write-Host "[ort] downloading microsoft.ml.onnxruntime.directml $ortVersion from NuGet"
    $nupkg = Join-Path $deps "ort.nupkg"
    Invoke-WebRequest -UseBasicParsing `
        "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/$ortVersion/microsoft.ml.onnxruntime.directml.$ortVersion.nupkg" `
        -OutFile $nupkg
    $zip = Join-Path $deps "ort.zip"
    Copy-Item $nupkg $zip -Force
    $ex = Join-Path $deps "ort_extract"
    if (Test-Path $ex) { Remove-Item $ex -Recurse -Force }
    Expand-Archive $zip $ex
    Copy-Item (Join-Path $ex "build\native\include") (Join-Path $dest "include") -Recurse -Force
    Copy-Item (Join-Path $ex "runtimes\win-x64\native") (Join-Path $dest "win-x64") -Recurse -Force
    Remove-Item $zip, $nupkg -Force -ErrorAction SilentlyContinue
    Remove-Item $ex -Recurse -Force -ErrorAction SilentlyContinue
}

function Ensure-Dml {
    $dest = Join-Path $deps "dml\x64-win"
    if (Test-Path (Join-Path $dest "DirectML.dll")) {
        Write-Host "[dml] already present, skip"
        return
    }
    New-Item -ItemType Directory -Force -Path $dest | Out-Null

    $legacyBin = Join-Path $legacyDeps "directml-$dmlVersion\bin\x64-win"
    if (Test-Path (Join-Path $legacyBin "DirectML.dll")) {
        Write-Host "[dml] copying $dmlVersion from legacy cache"
        Copy-Item (Join-Path $legacyBin "DirectML.dll") $dest -Force
        Copy-Item (Join-Path $legacyBin "DirectML.lib") $dest -Force -ErrorAction SilentlyContinue
        return
    }

    Write-Host "[dml] downloading Microsoft.AI.DirectML $dmlVersion from NuGet"
    $nupkg = Join-Path $deps "dml.nupkg"
    Invoke-WebRequest -UseBasicParsing `
        "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/$dmlVersion/microsoft.ai.directml.$dmlVersion.nupkg" `
        -OutFile $nupkg
    $zip = Join-Path $deps "dml.zip"
    Copy-Item $nupkg $zip -Force
    $ex = Join-Path $deps "dml_extract"
    if (Test-Path $ex) { Remove-Item $ex -Recurse -Force }
    Expand-Archive $zip $ex
    Copy-Item (Join-Path $ex "bin\x64-win\DirectML.dll") $dest -Force
    Copy-Item (Join-Path $ex "bin\x64-win\DirectML.lib") $dest -Force -ErrorAction SilentlyContinue
    Remove-Item $zip, $nupkg -Force -ErrorAction SilentlyContinue
    Remove-Item $ex -Recurse -Force -ErrorAction SilentlyContinue
}

New-Item -ItemType Directory -Force -Path $deps | Out-Null
Ensure-Ort
Ensure-Dml
Write-Host "done. _deps layout:"
Get-ChildItem $deps -Recurse -File | Where-Object { $_.Name -match 'onnxruntime|DirectML' } | Select-Object FullName, Length
