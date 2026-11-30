"""Local-only Qwen service that translates design instructions into CAD state."""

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


class EditRequest(BaseModel):
    current: dict
    instruction: str


SYSTEM = """你是工业CAD参数编辑器。根据用户指令修改当前L形支架参数。
只能输出一个JSON对象，禁止Markdown和解释文字。结构必须是：
{"parameters":{完整参数对象},"operations":[修改操作],"summary":"中文修改摘要","assumptions":["必要假设"]}
必须保留未要求修改的参数。所有长度单位均为mm。
允许字段只有：template, units, part_number, material, base_length, base_width,
base_thickness, vertical_height, vertical_thickness, hole_diameter, hole_count,
hole_edge_distance, inside_radius。template必须为angle_bracket，units必须为mm，
hole_count只能为2或4。不要自行修改用户未提及的尺寸。
operations必须逐项准确记录发生变化的字段，格式为：
{"feature_id":"特征ID","parameter":"参数名","previous":修改前值,"value":修改后值}
feature_id只能从以下7个字符串中选择：
part_properties, base_sketch, base_extrude, vertical_sketch,
vertical_extrude, hole_pattern, inside_fillet。
字段映射：
part_number=part_properties; material=part_properties;
base_length=base_sketch; base_width=base_sketch;
base_thickness=base_extrude; vertical_height=vertical_sketch;
vertical_thickness=vertical_extrude; hole_diameter=hole_pattern;
hole_count=hole_pattern; hole_edge_distance=hole_pattern;
inside_radius=inside_fillet。
示例：若vertical_height从90改成110，唯一操作是
{"feature_id":"vertical_sketch","parameter":"vertical_height","previous":90,"value":110}
若hole_diameter从10改成12，操作是
{"feature_id":"hole_pattern","parameter":"hole_diameter","previous":10,"value":12}
未变化字段禁止出现在operations中，不要输出映射表达式。
"""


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


app = FastAPI(title="SpatialForge Qwen CAD", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH}


@app.post("/edit")
def edit(request: EditRequest):
    messages = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "current": request.current,
                    "instruction": request.instruction,
                },
                ensure_ascii=False,
            ),
        },
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=700,
            do_sample=False,
            repetition_penalty=1.05,
        )
    response = tokenizer.decode(
        output[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
    ).strip()
    start, end = response.find("{"), response.rfind("}")
    if start < 0 or end <= start:
        raise HTTPException(422, f"Model did not return JSON: {response[:500]}")
    try:
        parsed = json.loads(response[start : end + 1])
    except json.JSONDecodeError as exc:
        raise HTTPException(422, f"Invalid model JSON: {exc}") from None
    # Keep the SSH transport ASCII-safe; the client decodes the JSON string back to Unicode.
    return Response(
        content=json.dumps(parsed, ensure_ascii=True),
        media_type="application/json",
    )
