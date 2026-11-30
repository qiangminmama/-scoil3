mkdir -p /opt/wm/src
cd /opt/wm/src
rm -rf stable-virtual-camera.partial
if [ ! -f stable-virtual-camera/pyproject.toml ]; then
  rm -rf stable-virtual-camera
  # Tarball over HTTPS is more reliable than git on this link.
  timeout 300 curl -sSL -o /tmp/seva.tar.gz https://codeload.github.com/Stability-AI/stable-virtual-camera/tar.gz/refs/heads/main
  echo "tarball: $(stat -c %s /tmp/seva.tar.gz 2>/dev/null) bytes"
  mkdir stable-virtual-camera.partial
  tar -xzf /tmp/seva.tar.gz -C stable-virtual-camera.partial --strip-components=1 && mv stable-virtual-camera.partial stable-virtual-camera
fi
cd stable-virtual-camera || exit 1
echo '== pyproject'; cat pyproject.toml
echo '== submodules'; cat .gitmodules 2>/dev/null; ls third_party 2>/dev/null
echo '== weight refs'
grep -rnE 'from_pretrained|hf_hub_download|open_clip|create_model_and|stabilityai/|laion' seva --include=*.py | head -30
echo '== attention'
grep -rnE 'flash_attn|scaled_dot_product|xformers|SDPBackend' seva --include=*.py | head -15
du -sh /opt/wm/src/stable-virtual-camera
