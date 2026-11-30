# Local SEVA prep: fetch source via the ghfast.top proxy and probe wheel mirrors.
# Output goes to .runtime/seva/local_prep.log
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$log = ".runtime\seva\local_prep.log"
function Log($m) { "$(Get-Date -Format HH:mm:ss) $m" | Tee-Object -FilePath $log -Append }

New-Item -ItemType Directory -Force .runtime\seva\src | Out-Null
$tar = ".runtime\seva\seva-src.tar.gz"
if (-not (Test-Path .runtime\seva\src\stable-virtual-camera\pyproject.toml)) {
  curl.exe -sSL --retry 3 --max-time 300 -o $tar "https://ghfast.top/https://github.com/Stability-AI/stable-virtual-camera/archive/refs/heads/main.tar.gz"
  Log "source curl exit=$LASTEXITCODE size=$((Get-Item $tar).Length)"
  New-Item -ItemType Directory -Force .runtime\seva\src\stable-virtual-camera | Out-Null
  tar -xzf $tar -C .runtime\seva\src\stable-virtual-camera --strip-components=1
  Log "extract exit=$LASTEXITCODE"
}

foreach ($u in @(
  'https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.1+cu128-cp311-cp311-win_amd64.whl',
  'https://download.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp311-cp311-win_amd64.whl',
  'https://mirrors.nju.edu.cn/pytorch/whl/cu128/torch-2.7.1%2Bcu128-cp311-cp311-win_amd64.whl'
)) {
  $r = curl.exe -s -o NUL -r 0-20000000 --max-time 20 -w '%{http_code} %{speed_download}' $u
  Log "mirror $r B/s  $u"
}
Log "LOCAL_PREP_DONE"
