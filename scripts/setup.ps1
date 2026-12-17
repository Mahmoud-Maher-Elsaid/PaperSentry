$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\env.ps1"
Set-Location -LiteralPath $PaperSentryRoot
function Assert-LastExit { if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code $LASTEXITCODE" } }
if (-not (Test-Path -LiteralPath $PaperSentryPython)) {
    py -3.11 -m venv (Join-Path $PaperSentryRoot '.venv')
    Assert-LastExit
}
& $PaperSentryPython -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
Assert-LastExit
& $PaperSentryPython -m pip install -r requirements.txt
Assert-LastExit
& $PaperSentryPython -m ipykernel install --prefix (Join-Path $PaperSentryRoot '.venv') --name papersentry-local --display-name 'PaperSentry (project-local)'
Assert-LastExit
& $PaperSentryPython -m pip freeze | Set-Content -LiteralPath '.cache/installed-requirements.txt' -Encoding UTF8
Assert-LastExit
$env:HF_HUB_OFFLINE = '0'
$env:TRANSFORMERS_OFFLINE = '0'
& $PaperSentryPython -m papersentry assets
Assert-LastExit
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $PaperSentryPython -m papersentry doctor
Assert-LastExit
