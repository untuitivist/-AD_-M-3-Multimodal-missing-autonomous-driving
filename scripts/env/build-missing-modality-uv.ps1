$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$EnvDir = Join-Path $ProjectRoot ".envs\missing-modality-uv"
$PythonExe = Join-Path $EnvDir "Scripts\python.exe"

Set-Location $ProjectRoot

function Get-UvCommand {
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($uv) {
        return @($uv.Source)
    }

    $python = Get-Command python -ErrorAction SilentlyContinue
    if (-not $python) {
        throw "未找到 python，也未找到 uv。请先安装 Python 3.10+。"
    }

    try {
        & $python.Source -m uv --version | Out-Null
        return @($python.Source, "-m", "uv")
    }
    catch {
        throw "未找到 uv。请先安装 uv，例如：python -m pip install uv"
    }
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

if (-not (Test-Path $EnvDir)) {
    Invoke-Uv venv $EnvDir --python 3.10
}

Invoke-Uv pip install --python $PythonExe -e ".[dev]"

& $PythonExe -c "import missing_modality; print('missing_modality', missing_modality.__version__)"

Write-Host "环境已就绪: $EnvDir"
