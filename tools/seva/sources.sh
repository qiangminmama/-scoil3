echo "== modelscope search"
timeout 20 curl -sS 'https://www.modelscope.cn/api/v1/dolphin/models?PageSize=10&PageNumber=1&Name=stable-virtual-camera' 2>&1 | python3 -c '
import json,sys
try:
    d=json.load(sys.stdin)
    items=(d.get("Data") or {}).get("Models") or []
    for m in items: print(m.get("Path"), m.get("Name"), m.get("Downloads"))
    if not items: print("no results", str(d)[:300])
except Exception as e: print("parse fail", e)'
for repo in stabilityai/stable-virtual-camera AI-ModelScope/stable-virtual-camera Stability-AI/stable-virtual-camera; do
  printf "%s files: " "$repo"
  timeout 20 curl -sS "https://www.modelscope.cn/api/v1/models/$repo/repo/files?Revision=master&Recursive=true" | python3 -c '
import json,sys
try:
    d=json.load(sys.stdin); fs=(d.get("Data") or {}).get("Files") or []
    print([(f["Path"], round(f.get("Size",0)/1e9,2)) for f in fs if f.get("Size",0)>1e8] or d.get("Message"))
except Exception as e: print("parse fail", e)'
done
echo "== modelscope cdn speed"
timeout 25 curl -sSL -o /dev/null --max-time 20 -w 'modelscope sample: %{speed_download} B/s\n' 'https://www.modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/resolve/master/sd_xl_base_1.0.safetensors' 2>&1 | tail -1
