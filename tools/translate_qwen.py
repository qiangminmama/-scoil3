"""Translate a Chinese prompt to English with Qwen2.5-1.5B-Instruct.

Replaces the MarianMT (opus-mt-zh-en) translator: Marian rendered 江南 as
"Gangnam" and 非常牛逼写实 as "well-written", which poisoned every downstream
image. Qwen keeps Chinese place names and style vocabulary intact.

Same output contract as the old script so the pipeline needs no other change:
    PROMPT_EN=<one line>
    TRANSLATE_DONE
"""
import argparse
import os
import re
import sys

MODEL = os.environ.get(
    "QWEN_TRANSLATE_MODEL", "/opt/wm/weights/qwen2.5-1.5b-instruct"
)

SYSTEM = (
    "你把中文的场景/物体描述翻译成英文文生图提示词。规则："
    "1) 只输出英文提示词本身，不要解释、引号或标点列表；"
    "2) 中国文化专有名词保留拼音加注，如 江南水乡 -> a Jiangnan water town, "
    "白墙黛瓦 -> white walls and dark tile roofs；"
    "3) 丢掉'帮我生成/画一个'这类指令词，只描述画面本身；"
    "4) 补充有助于画面质量的英文描述词（lighting, detail），但不要添加场景里不存在的事物。"
)


def translate(text: str) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, local_files_only=True
    ).to("cuda" if torch.cuda.is_available() else "cpu").eval()

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": text},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([prompt], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=120, do_sample=False,
                             repetition_penalty=1.05)
    result = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    result = result.strip()
    # one line, no quotes, no leftover prefixes like "英文提示词："
    result = result.splitlines()[0] if result else ""
    result = re.sub(r"^(?:英文提示词|提示词|translation|prompt)\s*[:：]\s*", "", result, flags=re.I)
    return result.strip().strip('"').strip("'").strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    args = ap.parse_args()
    if not re.search(r"[\u4e00-\u9fff]", args.text):
        print(f"PROMPT_EN={args.text}")
        print("TRANSLATE_DONE")
        return
    en = translate(args.text) or args.text
    print(f"PROMPT_EN={en}")
    print("TRANSLATE_DONE")


if __name__ == "__main__":
    sys.exit(main())
