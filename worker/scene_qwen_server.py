"""Remote scene-editing LLM service: prompt + scene state -> operation JSON.

Same loading pattern as qwen_cad_server.py (Qwen2.5-Coder-3B-Instruct on
CUDA, local files only). Listens on 127.0.0.1:6389 — reached from the local
API over SSH, never exposed publicly.
"""

import json
import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = os.environ.get(
    "QWEN_MODEL_PATH",
    "/root/spatialforge-rebuild/models/Qwen2.5-Coder-3B-Instruct",
)
tokenizer = None
model = None

SYSTEM = """你是 SpatialForge 的 3D 场景导演,根据用户提示词输出 JSON 操作。
只输出一个 JSON 对象,禁止 Markdown 围栏和解释:{"ops":[...],"reply":"简短中文说明"}
铁律:用户描述了任何场景或改动,你就必须输出可执行 ops;禁止用空 ops 敷衍。只有用户的话与 3D 场景完全无关时才允许空 ops。

示例:
用户:"湖边两座茅屋,黄昏"
你:{"ops":[{"op":"layout_set","layout":{"label":"湖畔茅屋","style":"pastoral","timeOfDay":"dusk","fog":0.3,"buildings":[{"kind":"cottage","x":-3,"z":-5},{"kind":"cottage","x":3,"z":-5}],"water":[{"x":0,"z":4,"w":9,"d":6}],"groves":[{"kind":"round","cx":-9,"cz":2,"radius":3,"count":8}],"camera":{"shots":[{"pos":[12,6,10],"look":[0,1,-2],"dur":6},{"pos":[0,7,14],"look":[0,1,-2],"dur":6}],"loop":true}}}],"reply":"湖畔两座茅屋,黄昏薄雾,配环绕运镜"}

【生成全新场景】{"op":"layout_set","layout":{...SceneLayout...}}
【逐对象编辑现有场景】(scene 字段里列出了对象 id)
{"op":"object_add","type":"building|tree|prop|water|path|model","spec":{同下字段}}
{"op":"object_move","id":"b1","x":6,"z":-2}
{"op":"object_remove","id":"t17"}
【氛围/地形微调】{"op":"layout_update","patch":{"hills":0~1.3,"groundColor":"#hex","timeOfDay":"dawn|day|dusk|night","fog":0~0.9,"water":{"action":"add|remove|bigger|smaller","w":2~26,"d":2~26},"treeDensity":0.4~2}}
【无场景时的工作室图元】{"op":"add","primitive":"cube|sphere|cylinder|cone|torus","color":"#hex","position":[x,y,z],"scale":正数}

SceneLayout 字段(除 buildings/trees 外全部可选):
label:场景中文名  style:"gufeng|pastoral|forest|snow|jiangnan|autumn"(配色:古风/田园/森林/雪原/江南水乡/秋林)
terrain:{size:20~64, hills:0~1.3, roughness:0~1}  groundColor:"#rrggbb"
timeOfDay:"dawn|day|dusk|night"  fog:0~0.9
buildings:[{kind:"cottage|pavilion|windmill|watermill", x, z, rot(弧度), scale:0.4~3}]
trees:[{kind:"round|bamboo|pine", x, z, scale:0.4~2.5}] 少量点缀;成片林木用 groves
groves:[{kind, cx, cz, radius:1.5~14, count:2~60, scale}]
paths:[{x, z, w:0.8~20, d:0.8~24}]  water:[{x, z, w:2~26, d:2~26}]
河流/溪流用窄长形水面(w:2~4, d:12~20);湖/池塘用接近方形(w≈d)
props:[{kind:"lantern|rock|fence|bridge|tent|stall|banner|logs|stump|fountain", x, z, scale}]
camera:{shots:[{pos:[x,y,z], look:[x,y,z], dur:3~12},...], loop:true}

构图:主景放中心偏后(z 略负),前景留空;建筑错落不排网格,间距≥6;树成片;
水面贴近焦点;黄昏/夜晚加薄雾(0.2~0.4)最出画面;镜头环绕焦点,高度4~12。
编辑优先 object_*,推倒重来才用 layout_set。"""


class SceneRequest(BaseModel):
    prompt: str
    scene: dict | list | None = None
    history: list = []
    assets: list = []


@asynccontextmanager
async def lifespan(app):
    global tokenizer, model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="cuda",
        local_files_only=True,
    )
    model.eval()
    yield


app = FastAPI(title="SpatialForge Scene Agent", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH}


@app.post("/scene")
def scene(request: SceneRequest):
    messages = [
        {"role": "system", "content": SYSTEM},
    ]
    for h in request.history[-6:]:
        if isinstance(h, dict) and h.get("role") in ("user", "assistant") and h.get("content"):
            messages.append({"role": h["role"], "content": str(h["content"])[:1200]})
    messages.append(
        {
            "role": "user",
            "content": json.dumps(
                {
                    "scene": request.scene,
                    "assets": request.assets,
                    "instruction": request.prompt,
                },
                ensure_ascii=False,
            ),
        }
    )

    def generate():
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=2000,
                do_sample=False,
                repetition_penalty=1.05,
            )
        return tokenizer.decode(
            output[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
        ).strip()

    response = generate()
    parsed = None
    for attempt in range(2):
        start, end = response.find("{"), response.rfind("}")
        if start >= 0 and end > start:
            try:
                candidate = json.loads(response[start : end + 1])
            except json.JSONDecodeError:
                candidate = None
            if isinstance(candidate, dict):
                ops = candidate.get("ops")
                reply = str(candidate.get("reply", "")).strip()
                # accept only a usable plan: valid JSON with ops OR a real reply
                if isinstance(ops, list) and (ops or reply):
                    parsed = candidate
                    break
        if attempt == 0:
            # repair retry: show the model its broken/degenerate output
            messages.append({"role": "assistant", "content": response[:1500]})
            messages.append(
                {"role": "user", "content": "你刚才的输出是空的或不合法。根据用户请求输出具体的 JSON 操作(生成场景用 layout_set,编辑用 object_*),只输出一个 JSON 对象。"}
            )
            response = generate()
    if parsed is None:
        raise HTTPException(422, f"Model did not return JSON: {response[:500]}")
    # ASCII-safe for the SSH transport; the client decodes back to Unicode.
    return Response(
        content=json.dumps(parsed, ensure_ascii=True),
        media_type="application/json",
    )
