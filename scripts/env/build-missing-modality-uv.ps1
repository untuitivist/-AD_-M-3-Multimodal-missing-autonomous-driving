$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$EnvDir = Join-Path $ProjectRoot ".envs\missing-modality-uv"

Set-Location $ProjectRoot

function Get-UvCommand {
    # 强制使用本机Python3.10执行uv，规避系统默认3.11干扰
    return @("py", "-3.10", "-m", "uv")
}

$UvCommand = Get-UvCommand

function Invoke-Uv {
    param(
        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]] $Arguments
    )

    if ($UvCommand.Count -gt 1) {
        & $UvCommand[0] @($UvCommand[1..($UvCommand.Count - 1)]) @Arguments
    }
    else {
        & $UvCommand[0] @Arguments
    }
}

# 第一步：先创建虚拟环境目录
if (-not (Test-Path $EnvDir)) {
    Invoke-Uv venv $EnvDir --python 3.10
}
# 第二步：环境创建完成后，再赋值Python路径（修复时序BUG）
$PythonExe = Join-Path $EnvDir "Scripts\python.exe"

# 使用 --editable 长参数替代 -e，消除PowerShell参数歧义
Invoke-Uv pip install --python $PythonExe --editable ".[dev]"

& $PythonExe -c "import missing_modality; print('missing_modality', missing_modality.__version__)"

Write-Host "环境创建完成，路径：$EnvDir"