$ErrorActionPreference = "Stop"

# ===================== 路径定义 =====================
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$EnvDir = Join-Path $ProjectRoot ".envs\missing-modality-uv"
$PythonExe = Join-Path $EnvDir "Scripts\python.exe"
$PipExe = Join-Path $EnvDir "Scripts\pip.exe"
Set-Location $ProjectRoot

# ===================== uv基础封装 =====================
function Get-UvCommand {
    return @("py", "-3.10", "-m", "uv")
}
$UvCommand = Get-UvCommand

function Invoke-Uv {
    param(
        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]] $Arguments
    )
    $fullArgs = $UvCommand[1..($UvCommand.Count - 1)] + $Arguments
    & $UvCommand[0] @fullArgs
    if ($LASTEXITCODE -ne 0) {
        $cmdStr = $UvCommand[0] + " " + ($fullArgs -join " ")
        throw "uv命令失败，退出码$LASTEXITCODE：`n$cmdStr"
    }
}

# 前置校验uv可用
try {
    Invoke-Uv --version | Out-Null
}
catch {
    throw "未找到3.10下uv，请执行：py -3.10 -m pip install uv"
}

# ===================== 自动识别GPU并选择Torch CUDA版本 =====================
$torchIndexUrl = ""
$gpuModel = $null
$hasNvidiaGpu = $true

try {
    # 读取nvidia-smi显卡信息
    $nvidiaOutput = nvidia-smi --query-gpu=name --format=csv,noheader
    $gpuModel = $nvidiaOutput.Trim()
    Write-Host "检测到NVIDIA显卡：$gpuModel"

    # 匹配显卡系列分配torch源
    if ($gpuModel -match "RTX 50") {
        Write-Host "匹配50系显卡（含笔记本RTX5070），使用CUDA12.8 Torch"
        $torchIndexUrl = "https://download.pytorch.org/whl/cu128"
    }
    elseif ($gpuModel -match "RTX 40") {
        Write-Host "匹配40系显卡，使用CUDA12.8 Torch"
        $torchIndexUrl = "https://download.pytorch.org/whl/cu128"
    }
    elseif ($gpuModel -match "RTX 30") {
        Write-Host "匹配30系显卡，使用CUDA11.8 Torch"
        $torchIndexUrl = "https://download.pytorch.org/whl/cu118"
    }
    elseif ($gpuModel -match "RTX 20") {
        Write-Host "匹配20系显卡，使用CUDA11.8 Torch"
        $torchIndexUrl = "https://download.pytorch.org/whl/cu118"
    }
    else {
        Write-Host "老旧显卡，降级CUDA11.8"
        $torchIndexUrl = "https://download.pytorch.org/whl/cu118"
    }
}
catch {
    Write-Warning "未检测到NVIDIA显卡，安装CPU版Torch"
    $hasNvidiaGpu = $false
    $torchIndexUrl = "https://download.pytorch.org/whl/cpu"
}

# ===================== 创建虚拟环境（带--seed修复pip缺失） =====================
if (-not (Test-Path $EnvDir)) {
    Write-Host "正在创建3.10虚拟环境，预装pip/setuptools/wheel"
    Invoke-Uv venv --seed $EnvDir
}

# 校验环境完整性
if (-not (Test-Path $PythonExe)) {
    throw "虚拟环境损坏，删除 $EnvDir 后重新运行脚本"
}
if (-not (Test-Path $PipExe)) {
    Write-Warning "环境缺少pip，自动修复"
    & $PythonExe -m ensurepip --upgrade
}

# 设置 UV_PYTHON 指向 venv，后续 uv pip install 会自动安装到该环境
$env:UV_PYTHON = $PythonExe

# ===================== 安装项目依赖 + 匹配GPU的Torch =====================
Write-Host "安装项目开发依赖 .[dev]"
Invoke-Uv pip install --editable '.[dev]'

Write-Host "根据显卡自动安装对应CUDA Torch"
Invoke-Uv pip install torch torchvision torchaudio --index-url $torchIndexUrl

# ===================== 验证环节 =====================
Write-Host "`n=== 验证包导入 ==="
& $PythonExe -c "import missing_modality; print('模块版本：', missing_modality.__version__)"
if ($LASTEXITCODE -ne 0) { throw "项目模块导入失败" }

Write-Host "`n=== 验证Pip可用 ==="
& $PipExe --version
if ($LASTEXITCODE -ne 0) { throw "环境pip不可用" }

if ($hasNvidiaGpu) {
    Write-Host "`n=== 验证CUDA是否可用 ==="
    & $PythonExe -c "import torch; print('Torch CUDA可用：', torch.cuda.is_available()); print('GPU型号：', torch.cuda.get_device_name(0))"
    if ($LASTEXITCODE -ne 0) { Write-Warning "Torch CUDA未识别，建议更新NVIDIA驱动" }
}
else {
    Write-Host "当前为CPU版Torch，无GPU加速"
}

# ===================== 完成输出 =====================
Write-Host "`n========================================"
Write-Host "虚拟环境构建完成"
Write-Host "环境目录：$EnvDir"
Write-Host "Python路径：$PythonExe"
Write-Host "激活命令：& '$EnvDir\Scripts\Activate.ps1'"
Write-Host "========================================`n"
