# make_dist.ps1 - 生成可分发的自包含 Release 运行包（dist/）
#
# 用法（仓库根目录，任选其一）：
#   powershell -ExecutionPolicy Bypass -File scripts/make_dist.ps1
#   pwsh -File scripts/make_dist.ps1
# 可重复执行：每次先清空输出目录再重建。
#
# 分发包内容：
#   apex_helper.exe（Release 构建，内嵌 requireAdministrator 清单）
#   onnxruntime.dll / onnxruntime_providers_shared.dll / DirectML.dll / dxcompiler.dll / dxil.dll
#   vcruntime140.dll / vcruntime140_1.dll / msvcp140.dll / msvcp140_1.dll（app-local VC++ 运行库）
#   apex_v26m_416_fp16.onnx（默认 FP16 模型，约 39.0 MiB）、apex_v26m_416.onnx（FP32 回退模型，约 77.8 MiB）、
#   autoexec.cfg、config.json（默认配置模板）、安装教学.md
#
# 参数：
#   -BuildDir  Release 输出目录，默认 build-release\bin
#   -OutDir    输出目录，默认 dist（会被清空重建）
#   -Model         随包默认模型文件名（必须位于 BuildDir 中且为单文件名），默认 apex_v26m_416_fp16.onnx；
#                  若与模板 config.json 的 model_path 不同，脚本会自动改写包内 model_path。
#   -FallbackModel FP32 回退模型文件名（随包附带，默认 FP16 模型的回退）；未指定时，若 -Model 以
#                  _fp16.onnx 结尾则自动取同名的 .onnx（apex_v26m_416.onnx）；其他模型默认不附带。
#
# 前置：先构建 Release，例如：
#   cmake --preset x64-release
#   cmake --build --preset x64-release
# 或：
#   cmake -S . -B build-release -G "Visual Studio 17 2022" -A x64 -DCMAKE_CONFIGURATION_TYPES=Release
#   cmake --build build-release --config Release
#
# 最后会用 dumpbin 校验：exe 不得依赖调试版 CRT（vcruntime140d/msvcp140d/ucrtbased 等）；
# exe 与全部随包 DLL 的非系统依赖必须都在 dist/ 内（系统组件除外），防止漏打 DLL。

[CmdletBinding()]
param(
    [string]$BuildDir = "",
    [string]$OutDir = "",
    [string]$Model = "apex_v26m_416_fp16.onnx",
    [string]$FallbackModel = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

if (-not $BuildDir) {
    $BuildDir = Join-Path $root "build-release\bin"
} elseif (-not [IO.Path]::IsPathRooted($BuildDir)) {
    $BuildDir = Join-Path $root $BuildDir
}
if (-not $OutDir) {
    $OutDir = Join-Path $root "dist"
} elseif (-not [IO.Path]::IsPathRooted($OutDir)) {
    $OutDir = Join-Path $root $OutDir
}

if (-not (Test-Path -LiteralPath $BuildDir -PathType Container)) {
    throw "Release 输出目录不存在: $BuildDir。请先构建 Release（见脚本头部注释）。"
}
$BuildDir = (Resolve-Path -LiteralPath $BuildDir).Path
$OutFull = [IO.Path]::GetFullPath($OutDir).TrimEnd('\')
$rootFull = [IO.Path]::GetFullPath($root).TrimEnd('\')
$buildFull = $BuildDir.TrimEnd('\')

# 清空输出目录前的安全护栏：绝不清空仓库根、构建目录、盘符根目录或其祖先目录。
if ($OutFull -eq $rootFull -or $OutFull -eq $buildFull -or
    $OutFull -eq [IO.Path]::GetPathRoot($OutFull).TrimEnd('\') -or
    $rootFull.StartsWith($OutFull + '\')) {
    throw "拒绝清空不安全的输出目录: $OutFull（不能是仓库根/构建目录/盘符根/仓库祖先）。"
}
if (Test-Path -LiteralPath (Join-Path $OutFull ".git")) {
    throw "拒绝清空 Git 仓库目录: $OutFull"
}

$runtimeDlls = @(
    "onnxruntime.dll",
    "onnxruntime_providers_shared.dll",
    "DirectML.dll",
    "dxcompiler.dll",
    "dxil.dll"
)
$modelLeaf = Split-Path -Leaf $Model
if (-not $modelLeaf -or $modelLeaf -ne $Model) {
    throw "-Model 只接受 BuildDir 内的单文件名（例如 Apex.onnx 或 apex_v26s_320.onnx），当前: $Model"
}
# FP32 回退模型：默认跟随 _fp16.onnx 默认模型（apex_v26m_416_fp16.onnx -> apex_v26m_416.onnx）。
if (-not $FallbackModel -and ($Model -match "_fp16\.onnx$")) {
    $FallbackModel = $Model -replace "_fp16\.onnx$", ".onnx"
}
$extraModels = @()
if ($FallbackModel -and ($FallbackModel -ne $Model)) {
    $fallbackLeaf = Split-Path -Leaf $FallbackModel
    if (-not $fallbackLeaf -or $fallbackLeaf -ne $FallbackModel) {
        throw "-FallbackModel 只接受 BuildDir 内的单文件名，当前: $FallbackModel"
    }
    if (Test-Path -LiteralPath (Join-Path $BuildDir $FallbackModel) -PathType Leaf) {
        $extraModels += $FallbackModel
    } else {
        Write-Warning "回退模型 $FallbackModel 不在 BuildDir 中，分发包将不带 FP32 回退模型。"
    }
}
$requiredInBuild = @("apex_helper.exe", "autoexec.cfg") + $runtimeDlls + @($Model) + $extraModels
foreach ($name in $requiredInBuild) {
    if (-not (Test-Path -LiteralPath (Join-Path $BuildDir $name) -PathType Leaf)) {
        throw "缺少文件: $(Join-Path $BuildDir $name)。请先构建 Release（见脚本头部注释）。"
    }
}

$configTemplate = Join-Path $root "scripts\config.dist.json"
$docSource = Join-Path $root "docs\安装教学.md"
if (-not (Test-Path -LiteralPath $configTemplate -PathType Leaf)) { throw "缺少配置模板: $configTemplate" }
if (-not (Test-Path -LiteralPath $docSource -PathType Leaf)) { throw "缺少安装教学: $docSource" }

# ---- 1) 重建输出目录 ----
if (Test-Path -LiteralPath $OutFull) {
    Write-Host "[dist] 清空旧输出: $OutFull"
    Remove-Item -LiteralPath $OutFull -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $OutFull | Out-Null
Write-Host "[dist] 输出目录: $OutFull"

# ---- 2) 拷贝 Release exe、第三方 DLL、模型、autoexec ----
$copied = New-Object System.Collections.Generic.List[string]
foreach ($name in @("apex_helper.exe") + $runtimeDlls + @($Model) + $extraModels + @("autoexec.cfg")) {
    Copy-Item -LiteralPath (Join-Path $BuildDir $name) -Destination (Join-Path $OutFull $name) -Force
    $copied.Add($name)
}

# ---- 3) app-local VC++ 运行库：PEX 构建动态链接 Release CRT，目标机没有 VC++ Redist 也能直接运行 ----
function Find-VcRuntimeDir {
    $candidates = New-Object System.Collections.Generic.List[string]
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    $installs = @()
    if (Test-Path -LiteralPath $vswhere) {
        try {
            # 优先取安装了 C++ 可再发行组件的实例；再兜底取任意实例。
            foreach ($req in @("Microsoft.VisualStudio.Component.VC.Redist.14.Latest", "")) {
                $vswhereArgs = @("-latest", "-products", "*", "-property", "installationPath")
                if ($req) { $vswhereArgs += @("-requires", $req) }
                $found = @(& $vswhere @vswhereArgs 2>$null)
                foreach ($p in $found) {
                    if ($p -and ($installs -notcontains $p)) { $installs += $p }
                }
            }
        } catch {
            # vswhere 失败时继续走常见安装路径兜底。
        }
    }
    # 常见 VS 2022 安装位置兜底（BuildTools / Community / Professional / Enterprise）。
    foreach ($edition in @("BuildTools", "Community", "Professional", "Enterprise")) {
        foreach ($pf in @(${env:ProgramFiles(x86)}, $env:ProgramFiles)) {
            if (-not $pf) { continue }
            $p = Join-Path $pf "Microsoft Visual Studio\2022\$edition"
            if ((Test-Path -LiteralPath $p) -and ($installs -notcontains $p)) { $installs += $p }
        }
    }
    foreach ($inst in $installs) {
        $redistRoot = Join-Path $inst "VC\Redist\MSVC"
        if (-not (Test-Path -LiteralPath $redistRoot -PathType Container)) { continue }
        $dirs = Get-ChildItem -LiteralPath $redistRoot -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending
        foreach ($d in $dirs) {
            # VS2022 (v143) 的 CRT 目录；如未来工具集改名，这里按通配兜底。
            foreach ($pattern in @("x64\Microsoft.VC143.CRT", "x64\Microsoft.VC*.CRT")) {
                $hits = Get-ChildItem -Path (Join-Path $d.FullName $pattern) -Directory -ErrorAction SilentlyContinue
                foreach ($h in $hits) { $candidates.Add($h.FullName) }
            }
        }
    }
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath (Join-Path $c "vcruntime140.dll") -PathType Leaf) { return $c }
    }
    return $null
}

$vcrtDir = Find-VcRuntimeDir
if (-not $vcrtDir) {
    throw @"
未找到 VC++ 运行库可再分发目录（VC\Redist\MSVC\*\x64\Microsoft.VC143.CRT）。
本脚本默认把 Release CRT 以 app-local 方式打进 dist，使目标机无需安装 VC++ Redist。
请安装 VS 2022 的“MSVC v143 - VS 2022 C++ x64/x86 可再发行组件”后重试；
或手工打包并让目标机安装 Microsoft Visual C++ 2015-2022 Redistributable (x64)。
"@
}
# exe 依赖 VCRUNTIME140/VCRUNTIME140_1/MSVCP140；onnxruntime.dll 还依赖 MSVCP140_1。
$crtDlls = @("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll")
foreach ($dll in $crtDlls) {
    $src = Join-Path $vcrtDir $dll
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { throw "VC++ 运行库目录缺少 ${dll}: $vcrtDir" }
    Copy-Item -LiteralPath $src -Destination (Join-Path $OutFull $dll) -Force
    $copied.Add($dll)
}
Write-Host "[dist] app-local VC++ 运行库来自: $vcrtDir"

# ---- 4) config.json 模板（默认值来自 src/config.hpp；若随包模型不是 Apex.onnx 则改写 model_path） ----
$configText = Get-Content -LiteralPath $configTemplate -Raw -Encoding UTF8
try {
    $configObj = $configText | ConvertFrom-Json
} catch {
    throw "配置模板不是合法 JSON: $configTemplate ($($_.Exception.Message))"
}
if ($null -eq $configObj.model_path) { throw "配置模板缺少 model_path: $configTemplate" }
if ($configObj.model_path -ne $modelLeaf) {
    $configObj.model_path = $modelLeaf
    $configText = ($configObj | ConvertTo-Json -Depth 6)
    $configText = ($configText -replace "`r`n", "`n").TrimEnd("`n") + "`n"
}
# 与程序 save_config 一致：UTF-8 无 BOM、末尾换行。
[IO.File]::WriteAllText((Join-Path $OutFull "config.json"), $configText, (New-Object System.Text.UTF8Encoding($false)))
$copied.Add("config.json")

# ---- 5) 安装教学 ----
Copy-Item -LiteralPath $docSource -Destination (Join-Path $OutFull "安装教学.md") -Force
$copied.Add("安装教学.md")

# ---- 6) 依赖校验：拒绝 Debug CRT；所有非系统依赖必须在 dist 内 ----
function Find-Dumpbin {
    $cache = Join-Path (Split-Path -Parent $BuildDir) "CMakeCache.txt"
    if (Test-Path -LiteralPath $cache -PathType Leaf) {
        foreach ($key in @("CMAKE_LINKER", "CMAKE_CXX_COMPILER", "CMAKE_MT")) {
            $m = Select-String -LiteralPath $cache -Pattern ("^" + $key + ":(?:FILEPATH|STRING|INTERNAL)=(.+)$") |
                Select-Object -First 1
            if ($m) {
                $tool = $m.Matches[0].Groups[1].Value.Trim()
                if ($tool -and ($tool -notmatch "NOTFOUND") -and (Test-Path -LiteralPath $tool -PathType Leaf)) {
                    $db = Join-Path (Split-Path -Parent $tool) "dumpbin.exe"
                    if (Test-Path -LiteralPath $db -PathType Leaf) { return $db }
                }
            }
        }
    }
    # vswhere 兜底：找最新的 MSVC 工具集 dumpbin。
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path -LiteralPath $vswhere) {
        try {
            $installs = @(& $vswhere -latest -products * -property installationPath 2>$null)
            foreach ($inst in $installs) {
                $tools = Join-Path $inst "VC\Tools\MSVC"
                if (-not (Test-Path -LiteralPath $tools -PathType Container)) { continue }
                $vers = Get-ChildItem -LiteralPath $tools -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending
                foreach ($v in $vers) {
                    $db = Join-Path $v.FullName "bin\Hostx64\x64\dumpbin.exe"
                    if (Test-Path -LiteralPath $db -PathType Leaf) { return $db }
                }
            }
        } catch {
        }
    }
    return $null
}

# Windows 自带/系统组件的导入白名单（小写比较）。API Set（api-ms-win-* / ext-ms-*）一律视为系统组件。
$systemDlls = @(
    "kernel32.dll", "kernelbase.dll", "ntdll.dll", "user32.dll", "gdi32.dll", "shell32.dll",
    "advapi32.dll", "ole32.dll", "oleaut32.dll", "ws2_32.dll", "winmm.dll", "imm32.dll",
    "dwmapi.dll", "uxtheme.dll", "shcore.dll", "comdlg32.dll", "comctl32.dll", "d3d11.dll",
    "dxgi.dll", "d3d12.dll", "d3dcompiler_47.dll", "setupapi.dll", "dbghelp.dll", "rpcrt4.dll",
    "sechost.dll", "bcrypt.dll", "crypt32.dll", "userenv.dll", "version.dll", "winhttp.dll",
    "iphlpapi.dll", "mswsock.dll", "psapi.dll", "powrprof.dll", "cfgmgr32.dll", "wintrust.dll",
    "ucrtbase.dll", "msvcrt.dll", "oleacc.dll", "gdiplus.dll", "msimg32.dll", "wininet.dll",
    "rpcss.dll", "dnsapi.dll", "nsi.dll", "propsys.dll", "wtsapi32.dll", "wldap32.dll",
    "normaliz.dll", "urlmon.dll", "shlwapi.dll", "mpr.dll", "netapi32.dll", "userenv.dll"
)

$dumpbin = Find-Dumpbin
$verifyMode = "skipped"
if ($dumpbin) {
    $verifyMode = "dumpbin"
    $debugCrtPattern = '^(vcruntime140d|vcruntime140_1d|msvcp140d|msvcp140_1d|msvcp140_2d|ucrtbased)\.dll$'
    $missing = New-Object System.Collections.Generic.List[string]
    $exeImports = @()
    foreach ($target in @("apex_helper.exe") + $runtimeDlls) {
        $dbOut = & $dumpbin /nologo /dependents (Join-Path $OutFull $target) 2>&1
        $imports = @()
        foreach ($line in $dbOut) {
            if ("$line" -match '^\s+([A-Za-z0-9_.\-]+\.dll)\s*$') { $imports += $Matches[1] }
        }
        if ($target -eq "apex_helper.exe") { $exeImports = $imports }
        if ($imports.Count -eq 0) {
            throw "dumpbin 未能解析 $target 的依赖列表，无法完成分发自检。"
        }
        $bad = @($imports | Where-Object { $_ -imatch $debugCrtPattern })
        if ($bad.Count -gt 0) {
            throw "$target 依赖调试版 CRT（$($bad -join ', ')）——这是 Debug 构建，不能分发！请用 Release 配置重新构建。"
        }
        foreach ($imp in $imports) {
            $low = $imp.ToLowerInvariant()
            if ($low -match '^(api-ms-win-|ext-ms-)') { continue }
            if ($systemDlls -contains $low) { continue }
            if (Test-Path -LiteralPath (Join-Path $OutFull $imp) -PathType Leaf) { continue }
            $missing.Add("$target -> $imp")
        }
    }
    if ($missing.Count -gt 0) {
        throw "以下依赖既不在 dist/ 内，也不在系统 DLL 白名单中（请补入打包清单）:`n  " + ($missing -join "`n  ")
    }
    $crtImports = @($exeImports | Where-Object { $_ -imatch '^(vcruntime|msvcp|ucrtbase)' })
    Write-Host "[verify] dumpbin: $dumpbin"
    Write-Host "[verify] apex_helper.exe CRT 导入: $($crtImports -join ', ')"
    if (@($exeImports | Where-Object { $_ -ieq "VCRUNTIME140.dll" }).Count -eq 0) {
        Write-Warning "apex_helper.exe 未导入 VCRUNTIME140.dll（可能改成了静态 CRT）；本脚本仍按动态 CRT 附带运行库。"
    }
    Write-Host "[verify] 通过：无调试 CRT 依赖；exe 与随包 DLL 的非系统依赖均已包含在 dist/ 内。"
} else {
    Write-Warning "未找到 dumpbin.exe，跳过依赖自检（仍已拷贝运行库）。建议在装有 VS 2022 C++ 工具的机器上重新运行本脚本。"
}

# ---- 7) 清单与体积 ----
$files = Get-ChildItem -LiteralPath $OutFull -File | Sort-Object Name
$total = ($files | Measure-Object -Property Length -Sum).Sum
Write-Host ""
Write-Host "dist 内容清单（$OutFull）:"
foreach ($f in $files) {
    Write-Host ("  {0,12:N0}  {1}" -f $f.Length, $f.Name)
}
Write-Host ("  共 {0} 个文件，合计 {1:N0} 字节（{2:N2} MB）" -f $files.Count, $total, ($total / 1MB))
if ($verifyMode -eq "skipped") { Write-Host "  注意：依赖自检被跳过（无 dumpbin）。" }
Write-Host ""
Write-Host "完成。分发方式：把整个 dist 文件夹拷给用户，运行 apex_helper.exe 并在 UAC 选“是”。"
