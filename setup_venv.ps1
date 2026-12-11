# Create or update the project venv (.venv next to this script).
#
#   powershell -ExecutionPolicy Bypass -File setup_venv.ps1 [-Python python] [-Cuda cu128]
#
# Packages, pip's download cache and its temp files all stay inside .venv, so a
# full install never touches the system drive. Re-running is safe (pip skips what
# is already installed). start.py switches to .venv automatically once it exists.
param(
    [string]$Python = "python",   # a Python 3.11 used only to create the venv
    [string]$Cuda   = "cu128"     # PyTorch CUDA wheel tag (RTX 40xx + driver >= 570: cu128)
)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$venv = Join-Path $root ".venv"
$py   = Join-Path $venv "Scripts\python.exe"

function Run([string]$what, [scriptblock]$cmd) {
    Write-Host "`n=== $what" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" }
}

if (-not (Test-Path $py)) { Run "create .venv" { & $Python -m venv $venv } }

New-Item -ItemType Directory -Force (Join-Path $venv "pip-cache"), (Join-Path $venv "tmp") | Out-Null
Set-Content (Join-Path $venv "pip.ini") "[global]`r`ncache-dir = $(Join-Path $venv 'pip-cache')`r`n" -Encoding ascii
$env:TMP  = Join-Path $venv "tmp"     # wheel downloads/unpacks (torch is ~3 GB)
$env:TEMP = $env:TMP

Run "upgrade pip" { & $py -m pip install --upgrade pip }

# torch first, CUDA build. 2.10 is the newest version both unsloth (<2.11) and
# torchaudio (last release: 2.11) allow; chatterbox imports torchaudio.
Run "torch ($Cuda)" { & $py -m pip install torch==2.10.0 torchaudio==2.10.0 torchvision==0.25.0 --index-url "https://download.pytorch.org/whl/$Cuda" }

# Everything else, with torch pinned by constraints so pip can never replace it
# with the CPU-only build from PyPI.
Run "requirements" { & $py -m pip install -r (Join-Path $root "requirements.txt") -c (Join-Path $root "constraints.txt") }

# chatterbox-tts pins torch==2.6 / torchaudio==2.6 / numpy<2 / transformers==5.2;
# it runs fine on the versions above. Its real runtime deps are in requirements.txt.
Run "chatterbox-tts (no deps)" { & $py -m pip install --no-deps chatterbox-tts==0.1.7 }

Run "check" { & $py -c "import torch, torchaudio, chatterbox.tts_turbo; assert torch.cuda.is_available(), 'torch has no CUDA'; print('OK torch', torch.__version__, '|', torch.cuda.get_device_name(0))" }
Write-Host "`nDone. Start with:  python start.py   (it switches to .venv by itself)" -ForegroundColor Green
