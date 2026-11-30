#!/usr/bin/env bash
# One-shot OpenMVS install for the A server (RTX 3080, Ubuntu 22.04).
# Run ON A as root. Idempotent — finished steps are skipped.
#
# Layout matches what mvs_pipeline.sh already probes:
#   /root/openMVS-2/build-linux/bin  (the MVS toolchain dir)
#   /root/miniforge3/envs/sf          (symlink to /opt/wm/venv, its python)
#   /usr/local/bin/colmap-cuda        (symlink to the apt colmap 3.7)
# The apt COLMAP has no CUDA — run jobs with SF_COLMAP_GPU=0 (runner env).

set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run as root"; exit 1; }

BIN=/root/openMVS-2/build-linux/bin
echo "== disk =="
free_mb=$(df -BM --output=avail / | tail -1 | tr -dc '0-9')
echo "free: ${free_mb}M"
[ "$free_mb" -ge 2200 ] || { echo "FATAL: need >=2.2G free for build; clear /opt/wm/out or SVD weights first"; exit 1; }

echo "== build deps =="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq build-essential cmake git libeigen3-dev libopencv-dev \
  libboost-iostreams-dev libboost-program-options-dev libboost-system-dev \
  libboost-filesystem-dev libcgal-dev libglew-dev zlib1g-dev

echo "== OpenMVS =="
if [ -x "$BIN/DensifyPointCloud" ] && [ -x "$BIN/TextureMesh" ]; then
  echo "already installed:"
  ls "$BIN" | head -6
else
  if [ ! -d /root/openMVS-2/.git ]; then
    rm -rf /root/openMVS-2
    git clone --depth 1 --branch v2.1.0 \
      https://github.com/cdcseacave/openMVS.git /root/openMVS-2 \
      || git clone --depth 1 https://github.com/cdcseacave/openMVS.git /root/openMVS-2
  fi
  # VCG is NOT a submodule in the v2.1.0 tag — it must be cloned next to
  # openMVS (FindVCG also honours VCG_ROOT) or cmake dies with
  # "VCG required, but not found".
  if [ ! -d /root/VCG/.git ]; then
    rm -rf /root/VCG
    git clone --depth 1 https://github.com/cdcseacave/VCG.git /root/VCG
  fi
  export VCG_ROOT=/root/VCG
  # CPU build: CUDA 12.8 toolchain exists but a CUDA MVS build adds risk for
  # little gain here (jobs are small); flip to ON later if densify is a bottleneck.
  VCG_ROOT=/root/VCG cmake -S /root/openMVS-2 -B /root/openMVS-2/build-linux \
    -DCMAKE_BUILD_TYPE=Release -DOpenMVS_USE_CUDA=OFF -DOpenMVS_USE_OPENMP=ON
  cmake --build /root/openMVS-2/build-linux --parallel "$(nproc)"
  ls "$BIN" | head -6
  [ -x "$BIN/DensifyPointCloud" ] || { echo "FATAL: build produced no tools"; exit 1; }
fi

echo "== compatibility symlinks =="
mkdir -p /root/miniforge3/envs
[ -e /root/miniforge3/envs/sf ] || ln -s /opt/wm/venv /root/miniforge3/envs/sf
[ -x /root/miniforge3/envs/sf/bin/python ] || { echo "FATAL: /opt/wm/venv python missing"; exit 1; }
ln -sf "$(command -v colmap)" /usr/local/bin/colmap-cuda
colmap --help >/dev/null 2>&1 || { echo "FATAL: colmap unusable"; exit 1; }

echo "== smoke: MVS tools answer --help =="
"$BIN/InterfaceCOLMAP" --help 2>&1 | head -1 || true
"$BIN/TextureMesh" --help 2>&1 | head -1 || true

echo "== sshd: tolerate the runner's polling connection rate =="
# The runner polls progress with one fresh plink connection every ~10s; the
# stock MaxStartups (10:30:100) drops those and manifests as the intermittent
# "Error reading SSH protocol banner" this host is known for.
if ! grep -q "^MaxStartups" /etc/ssh/sshd_config; then
  printf '\nMaxStartups 100:30:256\n' >> /etc/ssh/sshd_config
  sshd -t && systemctl reload sshd
  echo "sshd MaxStartups raised"
else
  echo "MaxStartups already set, leaving as-is"
fi

echo "OK — A server ready. Start the runner with SF_COLMAP_GPU=0."
