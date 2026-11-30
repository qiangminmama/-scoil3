import base64
import json
import os
import shlex

from app.remote import Remote
from industrial_cad.models import BracketParameters, ModelEdit


REMOTE_MODEL_URL = os.environ.get(
    "SF_REMOTE_MODEL_URL", "http://127.0.0.1:6388/api/chat"
)
MODEL_NAME = os.environ.get("SF_MODEL_NAME", "deepseek-r1:7b")

SYSTEM_PROMPT = """你是工业CAD参数编辑规划器。你只编辑给定的L形安装支架参数，不生成几何。
必须返回单个JSON对象，不要Markdown，不要解释，不要输出思考过程。
保留用户没有要求修改的所有参数。所有尺寸单位为毫米。
返回结构：
{"parameters":{完整参数},"operations":[{"feature_id":"特征ID","parameter":"参数名","previous":旧值,"value":新值}],"summary":"中文摘要","assumptions":[]}
参数到特征的映射：
part_number/material -> part_properties
base_length/base_width -> base_sketch
base_thickness -> base_extrude
vertical_height -> vertical_sketch
vertical_thickness -> vertical_extrude
hole_diameter/hole_count/hole_edge_distance -> hole_pattern
inside_radius -> inside_fillet
operations必须且只能包含实际发生变化的参数，previous必须来自current，value必须等于parameters中的新值。
不能确定时保持参数不变；若没有可执行的参数修改，仍按结构返回，operations为空。"""

MODEL_EDIT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["parameters", "operations", "summary", "assumptions"],
    "properties": {
        "parameters": {"type": "object"},
        "operations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["feature_id", "parameter", "previous", "value"],
                "properties": {
                    "feature_id": {
                        "type": "string",
                        "enum": [
                            "part_properties", "base_sketch", "base_extrude",
                            "vertical_sketch", "vertical_extrude",
                            "hole_pattern", "inside_fillet",
                        ],
                    },
                    "parameter": {"type": "string"},
                    "previous": {},
                    "value": {},
                },
            },
        },
        "summary": {"type": "string"},
        "assumptions": {"type": "array", "items": {"type": "string"}},
    },
}


def _extract_json(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Model response does not contain a JSON object")
    return text[start : end + 1]


def _parse_ollama_response(raw: str) -> ModelEdit:
    response = json.loads(raw)
    content = response.get("message", {}).get("content")
    if not isinstance(content, str):
        raise ValueError("Ollama response is missing message.content")
    data = json.loads(_extract_json(content))
    # Some local reasoning models wrap scalar operation values as {"value": x}.
    for operation in data.get("operations", []):
        for key in ("previous", "value"):
            value = operation.get(key)
            if isinstance(value, dict) and set(value) == {"value"}:
                operation[key] = value["value"]
            elif isinstance(value, dict) and operation.get("parameter") in value:
                operation[key] = value[operation["parameter"]]
    # Do not let malformed optional reasoning residue enter the design history.
    data["assumptions"] = [
        item for item in data.get("assumptions", []) if isinstance(item, str) and item.strip()
    ]
    return ModelEdit.model_validate(data)


def edit_with_model(
    current: BracketParameters, instruction: str
) -> ModelEdit:
    payload = {
        "model": MODEL_NAME,
        "stream": False,
        "format": MODEL_EDIT_SCHEMA,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "current": current.model_dump(),
                        "instruction": instruction,
                    },
                    ensure_ascii=False,
                ),
            },
        ],
        "options": {"temperature": 0},
    }
    request = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    encoded_request = base64.b64encode(request).decode("ascii")
    command = (
        f"printf %s {shlex.quote(encoded_request)} | base64 --decode | "
        "curl --fail --silent --show-error --max-time 300 "
        "-H 'Content-Type: application/json' "
        f"--data-binary @- {shlex.quote(REMOTE_MODEL_URL)}"
    )
    raw = Remote().command(command, timeout=330)
    edit = _parse_ollama_response(raw)
    edit.validate_against(current)
    return edit
