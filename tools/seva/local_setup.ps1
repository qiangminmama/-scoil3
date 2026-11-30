# Local SEVA environment on Windows (RTX 4060 Laptop). Everything lives under
# .runtime/seva (git-ignored). Re-runnable: finished steps are skipped.
# Log: .runtime/seva/local_setup.log ; last line LOCAL_SETUP_DONE or LOCAL_SETUP_FAILED
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$base = Join-Path $root '.runtime\seva'
$log = Join-Path $base 'local_setup.log'
function Log($m) { "$(Get-Date -Format HH:mm:ss) $m" | Out-File -FilePath $log -Append -Encoding utf8 }
function Fail($m) { Log "LOCAL_SETUP_FAILED: $m"; exit 1 }

$venv = Join-Path $base 'venv'
$py = Join-Path $venv 'Scripts\python.exe'
$wheels = Join-Path $base 'wheels'
New-Item -ItemType Directory -Force $wheels | Out-Null

if (-not (Test-Path $py)) {
  python -m venv $venv
  if (-not (Test-Path $py)) { Fail 'venv creation' }
  Log 'venv created'
}

$mirror = 'https://mirrors.nju.edu.cn/pytorch/whl/cu128'
$files = @(
  @{ name = 'torch-2.7.1+cu128-cp311-cp311-win_amd64.whl'; url = "$mirror/torch-2.7.1%2Bcu128-cp311-cp311-win_amd64.whl" },
  @{ name = 'torchvision-0.22.1+cu128-cp311-cp311-win_amd64.whl'; url = "$mirror/torchvision-0.22.1%2Bcu128-cp311-cp311-win_amd64.whl" }
)
& $py -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>$null
if ($LASTEXITCODE -ne 0) {
  foreach ($f in $files) {
    $out = Join-Path $wheels $f.name
    for ($i = 1; $i -le 6; $i++) {
      curl.exe -sSL -C - --retry 3 --speed-limit 100000 --speed-time 60 -o $out $f.url
      if ($LASTEXITCODE -eq 0) { break }
      Log "retry $i for $($f.name) (curl exit $LASTEXITCODE)"
    }
    Log "$($f.name): $([math]::Round((Get-Item $out).Length/1MB)) MB"
  }
  & $py -m pip install --no-deps (Join-Path $wheels $files[0].name) (Join-Path $wheels $files[1].name) *>> $log
  if ($LASTEXITCODE -ne 0) { Fail 'torch wheel install' }
}

$deps = @('numpy<2.3', 'pillow', 'typing-extensions', 'sympy', 'networkx', 'jinja2', 'fsspec', 'filelock',
          'roma', 'einops', 'open-clip-torch', 'diffusers', 'kornia', 'imageio[ffmpeg]', 'huggingface-hub',
          'opencv-python', 'fire', 'tqdm', 'colorama', 'splines', 'tyro', 'safetensors', 'scipy', 'matplotlib')
& $py -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple @deps *>> $log
if ($LASTEXITCODE -ne 0) { Fail 'dependency install' }
& $py -c "import torch;print('torch', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))" *>> $log

# Auxiliary weights. stabilityai removed stable-diffusion-2-1-base from the Hub,
# so the VAE comes from a community re-upload (safetensors only: no code runs).
$env:HF_ENDPOINT = 'https://hf-mirror.com'
$env:HF_HOME = Join-Path $base 'hf'
$env:HF_HUB_DOWNLOAD_TIMEOUT = '60'
$dl = @'
from huggingface_hub import hf_hub_download
for repo, name in [
    ("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "open_clip_model.safetensors"),
    ("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "open_clip_config.json"),
    ("Manojb/stable-diffusion-2-1-base", "vae/config.json"),
    ("Manojb/stable-diffusion-2-1-base", "vae/diffusion_pytorch_model.safetensors"),
]:
    for attempt in range(8):
        try:
            print(hf_hub_download(repo, name), flush=True)
            break
        except Exception as exc:
            print("retry", attempt, name, type(exc).__name__, exc, flush=True)
    else:
        raise SystemExit("download failed: " + name)
'@
$dl | & $py - *>> $log
if ($LASTEXITCODE -ne 0) { Fail 'aux weights' }
Log 'LOCAL_SETUP_DONE'
