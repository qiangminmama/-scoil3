S=/opt/wm/src/stable-virtual-camera
cd $S || exit 1
echo '== pyproject'; cat pyproject.toml
echo '== third_party'; ls third_party; ls third_party/* | head
echo '== weight loading'
grep -rnE 'hf_hub_download|from_pretrained|open_clip|create_model|laion|stabilityai/|\.safetensors|load_file' seva --include=*.py | cut -c1-220 | head -30
echo '== attention'
grep -rnE 'flash_attn|scaled_dot_product|xformers|sdpa_kernel|SDPBackend' seva --include=*.py | cut -c1-200 | head -12
echo '== installed in venv'
/opt/wm/venv/bin/pip list 2>/dev/null | grep -iE '^(torch|torchvision|open.clip|einops|kornia|imageio|roma|viser|splines|tyro|gradio|safetensors|huggingface|numpy|opencv|scipy|transformers|diffusers|timm|lpips|tqdm|fire|ftfy|regex|colorama|matplotlib|scikit-video|trimesh) ' 
