param([switch]$InstallQwenTts)

$ErrorActionPreference = 'Stop'

if ($InstallQwenTts) {
    $uv = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue
    if (-not $uv) {
        [Console]::Error.WriteLine('Instale o uv e confira o PATH.')
        exit 1
    }

    $environment = Join-Path $PSScriptRoot '.venv-qwen-tts'
    $python = Join-Path $environment 'Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        & $uv.Source venv --python 3.12 $environment
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    & $uv.Source pip install --python $python --index 'https://download.pytorch.org/whl/cpu' 'torch==2.8.0+cpu' 'torchaudio==2.8.0+cpu'
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $uv.Source pip install --python $python 'qwen-tts==0.1.1' soundfile numpy 'faster-whisper==1.2.1'
    exit $LASTEXITCODE
}

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    [Console]::Error.WriteLine('Ambiente virtual ausente. Execute uv sync --locked na pasta do projeto.')
    exit 1
}

Push-Location -LiteralPath $PSScriptRoot
try {
    & $python -m uvicorn api:app --host 127.0.0.1 --port 8000 @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
