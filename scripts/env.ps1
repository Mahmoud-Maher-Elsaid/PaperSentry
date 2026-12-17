$PaperSentryRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$PaperSentryPython = Join-Path $PaperSentryRoot '.venv\Scripts\python.exe'
$PaperSentryVenv = Get-Item -LiteralPath (Join-Path $PaperSentryRoot '.venv') -Force -ErrorAction SilentlyContinue
if ($PaperSentryVenv -and ($PaperSentryVenv.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw 'Refusing to use a redirected virtual environment'
}
$PaperSentryPaths = @{
    HF_HOME='.cache/hf'; HF_HUB_CACHE='.cache/hf/hub'; HF_XET_CACHE='.cache/hf/xet'
    TORCH_HOME='.cache/torch'; CUDA_CACHE_PATH='.cache/cuda'; PIP_CACHE_DIR='.cache/pip'
    XDG_CACHE_HOME='.cache'; XDG_CONFIG_HOME='.cache/config'; XDG_DATA_HOME='.cache/share'
    TMP='.cache/tmp'; TEMP='.cache/tmp'; TMPDIR='.cache/tmp'; MPLCONFIGDIR='.cache/matplotlib'
    JUPYTER_CONFIG_DIR='.cache/jupyter/config'; JUPYTER_DATA_DIR='.cache/jupyter/data'
    JUPYTER_RUNTIME_DIR='.cache/jupyter/runtime'; IPYTHONDIR='.cache/ipython'
    RUFF_CACHE_DIR='.cache/ruff'; JOBLIB_TEMP_FOLDER='.cache/joblib'; PYTHONPYCACHEPREFIX='.cache/pyc'
    PAPERSENTRY_PYTEST_DIR='.cache/pytest'
}
foreach ($entry in $PaperSentryPaths.GetEnumerator()) {
    $local = Join-Path $PaperSentryRoot $entry.Value
    $candidate = $local
    while ($candidate -and $candidate -ne $PaperSentryRoot) {
        $item = Get-Item -LiteralPath $candidate -Force -ErrorAction SilentlyContinue
        if ($item -and ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Refusing to use a redirected project path: $candidate"
        }
        $candidate = Split-Path -Parent $candidate
    }
    New-Item -ItemType Directory -Path $local -Force | Out-Null
    [Environment]::SetEnvironmentVariable($entry.Key, $local, 'Process')
}
$env:PAPERSENTRY_ROOT = $PaperSentryRoot
$env:PYTHONPATH = Join-Path $PaperSentryRoot 'src'
$env:PYTHONNOUSERSITE = '1'
$env:JUPYTER_PATH = Join-Path $PaperSentryRoot '.venv/share/jupyter'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
$env:PIP_CONFIG_FILE = 'NUL'
$env:PIP_REQUIRE_VIRTUALENV = '1'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = 'false'
$env:STREAMLIT_SERVER_HEADLESS = 'true'
$env:STREAMLIT_SERVER_ADDRESS = '127.0.0.1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:PAPERSENTRY_PYTHON = $PaperSentryPython
