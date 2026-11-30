#!/usr/bin/env bash
# Bootstrap on the 4090 server: weight downloads from public mirrors.
set -u
mkdir -p /opt/wm/weights /opt/wm/src /opt/wm/out

cat > /root/dl_weights.py <<'EOF'
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from huggingface_hub import snapshot_download
snapshot_download('stabilityai/stable-video-diffusion-img2vid',
    local_dir='/opt/wm/weights/svd', allow_patterns=['*.fp16.safetensors', '*.json', '*.txt'])
print('SVD_OK')
snapshot_download('Qwen/Qwen2.5-1.5B-Instruct',
    local_dir='/opt/wm/weights/qwen2.5-1.5b-instruct', ignore_patterns=['*.pth', '*.gguf'])
print('QWEN_OK')
snapshot_download('naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt',
    local_dir='/opt/wm/weights/dust3r_model', allow_patterns=['model.safetensors', '*.json'])
print('DUST3R_OK')
EOF

cat > /root/sdxl_dl.sh <<'EOF'
#!/usr/bin/env bash
set -x
BASE="https://modelscope.cn/api/v1/models/AI-ModelScope/sdxl-turbo/repo?Revision=master&FilePath="
DEST=/opt/wm/weights/sdxl-turbo
mkdir -p "$DEST"/{vae,unet,text_encoder,text_encoder_2,tokenizer,tokenizer_2,scheduler}
cd "$DEST"
fetch() {
  if [ -s "$2" ]; then echo "skip $2"; return 0; fi
  curl -s -L -m 1800 -o "$2" "$BASE$1" && echo "ok $2 $(stat -c %s "$2")" || echo "FAIL $1"
}
fetch "vae/diffusion_pytorch_model.fp16.safetensors" vae/diffusion_pytorch_model.fp16.safetensors
fetch "vae/config.json" vae/config.json
fetch "unet/diffusion_pytorch_model.fp16.safetensors" unet/diffusion_pytorch_model.fp16.safetensors
fetch "unet/config.json" unet/config.json
fetch "text_encoder/model.fp16.safetensors" text_encoder/model.fp16.safetensors
fetch "text_encoder/config.json" text_encoder/config.json
fetch "text_encoder_2/model.fp16.safetensors" text_encoder_2/model.fp16.safetensors
fetch "text_encoder_2/config.json" text_encoder_2/config.json
fetch "tokenizer/vocab.json" tokenizer/vocab.json
fetch "tokenizer/merges.txt" tokenizer/merges.txt
fetch "tokenizer/tokenizer_config.json" tokenizer/tokenizer_config.json
fetch "tokenizer/special_tokens_map.json" tokenizer/special_tokens_map.json
fetch "tokenizer_2/vocab.json" tokenizer_2/vocab.json
fetch "tokenizer_2/merges.txt" tokenizer_2/merges.txt
fetch "tokenizer_2/tokenizer_config.json" tokenizer_2/tokenizer_config.json
fetch "tokenizer_2/special_tokens_map.json" tokenizer_2/special_tokens_map.json
fetch "scheduler/scheduler_config.json" scheduler/scheduler_config.json
cat > model_index.json <<'EOS'
{
  "_class_name": "StableDiffusionXLPipeline",
  "_diffusers_version": "0.27.2",
  "scheduler": ["diffusers", "EulerAncestralDiscreteScheduler"],
  "text_encoder": ["transformers", "CLIPTextModel"],
  "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"],
  "tokenizer": ["transformers", "CLIPTokenizer"],
  "tokenizer_2": ["transformers", "CLIPTokenizer"],
  "unet": ["diffusers", "UNet2DConditionModel"],
  "vae": ["diffusers", "AutoencoderKL"]
}
EOS
du -sh "$DEST"
echo "=== SDXL DOWNLOAD DONE ==="
EOF

# dust3r source from github mirror (gitee may not have it; try github direct, small repo)
if [ ! -d /opt/wm/src/dust3r ]; then
  git clone --depth 1 https://github.com/naver/dust3r /opt/wm/src/dust3r 2>/root/git_dust3r.log || echo GIT-CLONE-FAILED
fi

nohup /opt/wm/venv/bin/python /root/dl_weights.py > /root/dl_weights.log 2>&1 &
nohup bash /root/sdxl_dl.sh > /root/sdxl_dl.log 2>&1 &
echo BOOTSTRAP-OK
