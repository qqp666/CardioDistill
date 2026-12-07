param(
    [switch]$NoBrowser,
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$PythonExe = $null
if (Test-Path $VenvPython) {
    $PythonExe = $VenvPython
} else {
    $SysPython = Get-Command python -ErrorAction SilentlyContinue
    if ($SysPython) {
        & $SysPython.Source -c "import torch, fastapi, uvicorn" 2>$null
        if ($LASTEXITCODE -eq 0) {
            $PythonExe = $SysPython.Source
        }
    }
}

if (-not $PythonExe) {
    Write-Host "[错误] 未找到可用的 Python 运行环境（需包含 torch, fastapi, uvicorn）。" -ForegroundColor Red
    Write-Host "首次克隆请先在项目根目录执行：" -ForegroundColor Yellow
    Write-Host "  python -m venv .venv" -ForegroundColor Cyan
    Write-Host "  .venv\Scripts\pip.exe install -e ." -ForegroundColor Cyan
    exit 1
}

$CasesFile = Join-Path $RepoRoot "demo_assets\cases.json"
$RequiredAssets = @(
    $CasesFile,
    (Join-Path $RepoRoot "checkpoints\teacher_12l.pt"),
    (Join-Path $RepoRoot "checkpoints\student_1l_baseline.pt"),
    (Join-Path $RepoRoot "checkpoints\student_1l_cardiodistill.pt")
)
foreach ($Asset in $RequiredAssets) {
    if (-not (Test-Path $Asset)) {
        Write-Host "[错误] 缺少启动必需资产: $Asset" -ForegroundColor Red
        exit 1
    }
}

$FrontendIndex = Join-Path $RepoRoot "frontend\dist\index.html"
if (-not (Test-Path $FrontendIndex)) {
    Write-Host "[提示] 未检测到前端构建产物，正在构建前端生产资源..." -ForegroundColor Yellow
    $NodeModules = Join-Path $RepoRoot "frontend\node_modules"
    if (-not (Test-Path $NodeModules)) {
        npm --prefix frontend ci
    }
    npm --prefix frontend run build
}

$env:PYTHONPATH = "$RepoRoot\src;$RepoRoot"
$env:CARDIODISTILL_DEVICE = "cpu"
$TargetUrl = "http://127.0.0.1:$Port"
Write-Host "正在启动 CardioDistill 心电辅助筛查工作台: $TargetUrl" -ForegroundColor Cyan

if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($Url)
        Start-Sleep -Seconds 2
        Start-Process $Url
    } -ArgumentList $TargetUrl | Out-Null
}

& $PythonExe -m uvicorn backend.app:app --host 127.0.0.1 --port $Port
