tail -6 /opt/wm/seva-setup.log 2>/dev/null
ls -la /opt/wm/weights/seva 2>/dev/null | tail -2
df -h / | tail -1
S=/opt/wm/src/stable-virtual-camera
if [ -f $S/pyproject.toml ]; then
  echo '== pyproject deps'; sed -n '/dependencies/,/]/p' $S/pyproject.toml
  echo '== weight loading'; grep -rnE 'hf_hub_download|from_pretrained|open_clip\.|create_model|laion|stabilityai/' $S/seva --include=*.py | head -20
  echo '== attention'; grep -rnE 'flash_attn|scaled_dot_product|xformers|sdpa_kernel|SDPBackend' $S/seva --include=*.py | head -12
  echo '== load_model'; grep -nE 'def load_model|def |model_version|weight_name|pretrained_model' $S/seva/utils.py 2>/dev/null | head -30
fi
