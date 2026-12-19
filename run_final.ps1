<#
.SYNOPSIS
  PaperSentry FINAL_JRV single operator entry point (offline; everything stays inside the project).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage validate
  powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage all
  powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stop
  powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Status
  powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage all -Resume
#>
param(
    [ValidateSet('validate', 'prepare', 'screen', 'cv', 'freeze', 'evaluate', 'collect', 'notebook', 'report',
                 'verify', 'train', 'all')]
    [string]$Stage = 'validate',
    [int]$BudgetMinutes = 300,
    [switch]$Resume,
    [switch]$Stop,
    [switch]$Status
)
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
Set-Location -LiteralPath $Root
$Runs = Join-Path $Root 'v3\runs\FINAL_JRV'
New-Item -ItemType Directory -Force -Path $Runs | Out-Null

if ($Stop) {
    New-Item -ItemType File -Force -Path (Join-Path $Runs 'STOP') | Out-Null
    Write-Host 'STOP requested: the running job saves last.pt at its next check (<= 50 steps) and exits cleanly.'
    exit 0
}
if ($Status) {
    $file = Join-Path $Runs 'status.txt'
    if (Test-Path -LiteralPath $file) { Get-Content -LiteralPath $file } else { Write-Host 'No status yet.' }
    $log = Join-Path $Root 'v3\results\FINAL_JRV\RUN_LOG.md'
    if (Test-Path -LiteralPath $log) { Get-Content -LiteralPath $log -Tail 8 }
    exit 0
}
if ($Resume) {
    Remove-Item -LiteralPath (Join-Path $Runs 'STOP') -ErrorAction SilentlyContinue
}
if (Test-Path -LiteralPath (Join-Path $Runs 'STOP')) {
    throw 'A STOP file exists. Use -Resume to clear it and continue from last.pt.'
}

# Environment: every cache, temporary file and runtime directory inside the project; offline.
$py = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) { throw "Project virtual environment not found: $py" }
$envDirs = @{
    HF_HOME = '.cache\hf'; TRANSFORMERS_CACHE = '.cache\hf'; TORCH_HOME = '.cache\torch'; PIP_CACHE_DIR = '.cache\pip'
    TMP = '.tmp'; TEMP = '.tmp'; TMPDIR = '.tmp'; MPLCONFIGDIR = '.cache\mpl'; JUPYTER_RUNTIME_DIR = '.jupyter\runtime'
    JUPYTER_CONFIG_DIR = '.jupyter\config'; JUPYTER_DATA_DIR = '.jupyter\data'; JUPYTER_PATH = '.jupyter\data'
    IPYTHONDIR = '.ipython'
    CUDA_CACHE_PATH = '.cache\cuda'
}
foreach ($entry in $envDirs.GetEnumerator()) {
    $path = Join-Path $Root $entry.Value
    New-Item -ItemType Directory -Force -Path $path | Out-Null
    [Environment]::SetEnvironmentVariable($entry.Key, $path, 'Process')
}
$env:PATH = (Join-Path $Root '.venv\Scripts') + ';' + $env:PATH   # venv tools first; nothing global
$env:HF_HUB_OFFLINE = '1'; $env:TRANSFORMERS_OFFLINE = '1'; $env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:PYTHONHASHSEED = '231000814'; $env:TOKENIZERS_PARALLELISM = 'false'
$env:FINAL_JRV_BUDGET_MINUTES = [string]$BudgetMinutes   # can only lower the configured 300; the clock never resets

$logDir = Join-Path $Root 'v3\results\FINAL_JRV\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
Start-Transcript -LiteralPath (Join-Path $logDir "run_final_$stamp.log") | Out-Null

$stages = switch ($Stage) {
    'train' { @('validate', 'prepare', 'screen', 'cv', 'freeze', 'evaluate', 'collect') }
    'all' { @('validate', 'prepare', 'screen', 'cv', 'freeze', 'evaluate', 'collect', 'notebook', 'report', 'verify') }
    default { @($Stage) }
}
# D-047: once the run is complete (freeze manifest + reserve scoring record), training, freeze and reserve-predict
# stages are refused by the orchestrator; 'all' then runs only collect, notebook, report and verify.
$locked = @('validate', 'prepare', 'smoke', 'screen', 'cv', 'freeze', 'evaluate')
$complete = (Test-Path -LiteralPath (Join-Path $Root 'v3\results\FINAL_JRV\FREEZE_MANIFEST.json')) -and `
    (Test-Path -LiteralPath (Join-Path $Root 'v3\results\FINAL_JRV\reserve\scoring_record.json'))
if ($complete -and ($Stage -eq 'all' -or $Stage -eq 'train')) {
    Write-Host 'FINAL_JRV run is complete: training, freeze and reserve stages are locked; running the rest.' -ForegroundColor Yellow
    $stages = @($stages | Where-Object { $locked -notcontains $_ })
}
$failed = $false
try {
    foreach ($s in $stages) {
        Write-Host "=== FINAL_JRV stage: $s ===" -ForegroundColor Cyan
        & $py -B (Join-Path $Root 'v3\final_jrv_run.py') $s
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Stage $s failed (exit $LASTEXITCODE). See v3\results\FINAL_JRV\RUN_LOG.md" -ForegroundColor Red
            $failed = $true
            break
        }
    }
}
finally {
    Stop-Transcript | Out-Null
}
if ($failed) { exit 1 }
Write-Host "FINAL_JRV: stages complete: $($stages -join ', ')" -ForegroundColor Green
