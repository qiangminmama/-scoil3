"""Runtime-editable site configuration (plans, quality tiers, site flags).

Stored as JSON in the ``settings`` table; defaults live here so a fresh
database behaves exactly like before the admin panel existed.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

DEFAULT_PLANS: list[dict[str, Any]] = [
    {"id": "starter", "name": "体验包", "credits": 3, "amount_cents": 290,
     "note": "先做 3 个场景，验证效果", "highlight": False},
    {"id": "standard", "name": "标准包", "credits": 12, "amount_cents": 990,
     "note": "最常买的一档，约 ¥0.82 / 次", "highlight": True},
    {"id": "studio", "name": "工作室包", "credits": 40, "amount_cents": 2990,
     "note": "批量交付，单价最低", "highlight": False},
]

DEFAULT_QUALITY: dict[str, dict[str, Any]] = {
    "fast": {
        "label": "快速",
        "hint": "约 1–2 分钟 · 25 万面 · 2048 贴图",
        "note": "适合先看形态",
        "steps": {"3": 8, "18": 12, "23": 8, "12": 8},
        "decimate": 250_000,
        "texture": 2048,
        "normal": 2048,
        "remesh": 640,
        "ao": 1024,
        "upsample": 1024,
    },
    "standard": {
        "label": "标准",
        "hint": "约 7–9 分钟 · 150 万面 · 8192 贴图 · 4096 法线",
        "note": "推荐",
        "steps": {"3": 16, "18": 28, "23": 16, "12": 20},
        "decimate": 1_500_000,
        "texture": 8192,
        "normal": 4096,
        "remesh": 1024,
        "ao": 4096,
        "upsample": 1536,
    },
    "high": {
        "label": "高清",
        "hint": "约 18–22 分钟 · 200 万面 · 8192 贴图 · 4096 法线 · 2048 体素",
        "note": "细节最多",
        "steps": {"3": 16, "18": 28, "23": 16, "12": 24},
        "decimate": 2_000_000,
        "texture": 8192,
        "normal": 4096,
        "remesh": 1024,
        "ao": 4096,
        "upsample": 2048,
    },
}

DEFAULT_SITE: dict[str, Any] = {
    "trial_credits": 1,
}

_PLAN_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{1,24}$")


def _load(store, key: str) -> Any | None:
    raw = store.get_setting(key)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return None


def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def get_plans(store) -> list[dict[str, Any]]:
    stored = _load(store, "plans")
    if isinstance(stored, list) and stored:
        clean: list[dict[str, Any]] = []
        for item in stored:
            if not isinstance(item, dict):
                continue
            pid = str(item.get("id") or "").strip().lower()
            if not _PLAN_ID.fullmatch(pid):
                continue
            clean.append({
                "id": pid,
                "name": str(item.get("name") or pid)[:40],
                "credits": _clamp_int(item.get("credits"), 1, 10_000, 1),
                "amount_cents": _clamp_int(item.get("amount_cents"), 0, 10_000_000, 100),
                "note": str(item.get("note") or "")[:80],
                "highlight": bool(item.get("highlight")),
            })
        if clean:
            ids = {c["id"] for c in clean}
            if len(ids) == len(clean):
                return clean
    return copy.deepcopy(DEFAULT_PLANS)


def save_plans(store, plans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(plans, list) or not plans or len(plans) > 12:
        raise ValueError("套餐数量需要为 1–12 个。")
    clean: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in plans:
        if not isinstance(item, dict):
            raise ValueError("套餐格式不正确。")
        pid = str(item.get("id") or "").strip().lower()
        if not _PLAN_ID.fullmatch(pid):
            raise ValueError(f"套餐 ID 不合法：{pid!r}（小写字母/数字/-/_，2–25 位）")
        if pid in seen:
            raise ValueError(f"套餐 ID 重复：{pid}")
        seen.add(pid)
        name = str(item.get("name") or "").strip()
        if not name:
            raise ValueError(f"套餐 {pid} 缺少名称。")
        credits = int(item.get("credits") or 0)
        amount = int(item.get("amount_cents") or 0)
        if not 1 <= credits <= 10_000:
            raise ValueError(f"套餐 {pid} 的额度需在 1–10000 之间。")
        if not 0 <= amount <= 10_000_000:
            raise ValueError(f"套餐 {pid} 的价格不合法。")
        clean.append({
            "id": pid,
            "name": name[:40],
            "credits": credits,
            "amount_cents": amount,
            "note": str(item.get("note") or "")[:80],
            "highlight": bool(item.get("highlight")),
        })
    store.set_setting("plans", json.dumps(clean, ensure_ascii=False))
    return clean


def get_quality(store) -> dict[str, dict[str, Any]]:
    result = copy.deepcopy(DEFAULT_QUALITY)
    stored = _load(store, "quality")
    if isinstance(stored, dict):
        for tier, defaults in result.items():
            override = stored.get(tier)
            if not isinstance(override, dict):
                continue
            for text_key in ("label", "hint", "note"):
                if isinstance(override.get(text_key), str) and override[text_key].strip():
                    defaults[text_key] = override[text_key][:80]
            defaults["decimate"] = _clamp_int(override.get("decimate"), 20_000, 2_000_000, defaults["decimate"])
            defaults["texture"] = _clamp_int(override.get("texture"), 256, 16384, defaults["texture"])
            defaults["normal"] = _clamp_int(override.get("normal"), 256, 16384, defaults["normal"])
            defaults["remesh"] = _clamp_int(override.get("remesh"), 256, 2048, defaults["remesh"])
            defaults["ao"] = _clamp_int(override.get("ao"), 256, 16384, defaults["ao"])
            # Trellis2UpsampleStage accepts 1024..2048 in steps of 128
            upsample = _clamp_int(override.get("upsample"), 1024, 2048, defaults["upsample"])
            defaults["upsample"] = 1024 + round((upsample - 1024) / 128) * 128
            steps = override.get("steps")
            if isinstance(steps, dict):
                for node in ("3", "18", "23", "12"):
                    defaults["steps"][node] = _clamp_int(steps.get(node), 1, 64, defaults["steps"][node])
    return result


def save_quality(store, quality: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(quality, dict):
        raise ValueError("质量配置格式不正确。")
    current = get_quality(store)
    merged: dict[str, dict[str, Any]] = {}
    for tier, defaults in current.items():
        item = quality.get(tier)
        if not isinstance(item, dict):
            merged[tier] = defaults
            continue
        entry = copy.deepcopy(defaults)
        for text_key in ("label", "hint", "note"):
            if isinstance(item.get(text_key), str):
                entry[text_key] = item[text_key].strip()[:80] or defaults[text_key]
        for key, low, high in (
            ("decimate", 20_000, 2_000_000),
            ("texture", 256, 16384),
            ("normal", 256, 16384),
            ("remesh", 256, 2048),
            ("ao", 256, 16384),
        ):
            if key in item:
                value = int(item[key])
                if not low <= value <= high:
                    raise ValueError(f"{tier}.{key} 需在 {low}–{high} 之间")
                entry[key] = value
        if "upsample" in item:
            value = int(item["upsample"])
            if not 1024 <= value <= 2048:
                raise ValueError(f"{tier}.upsample 需在 1024–2048 之间")
            entry["upsample"] = 1024 + round((value - 1024) / 128) * 128
        steps = item.get("steps")
        if isinstance(steps, dict):
            for node in ("3", "18", "23", "12"):
                if node in steps:
                    value = int(steps[node])
                    if not 1 <= value <= 64:
                        raise ValueError(f"{tier}.steps.{node} 需在 1–64 之间")
                    entry["steps"][node] = value
        merged[tier] = entry
    store.set_setting("quality", json.dumps(merged, ensure_ascii=False))
    return merged


def quality_params(store, tier: str) -> dict[str, Any] | None:
    """Only the worker execution parameters for one tier."""
    data = get_quality(store).get(tier)
    if not data:
        return None
    return {k: data[k] for k in ("steps", "decimate", "texture", "normal", "remesh", "ao", "upsample")}


def get_site(store) -> dict[str, Any]:
    result = copy.deepcopy(DEFAULT_SITE)
    stored = _load(store, "site")
    if isinstance(stored, dict):
        result["trial_credits"] = _clamp_int(stored.get("trial_credits"), 0, 50, result["trial_credits"])
    return result


def save_site(store, site: Any) -> dict[str, Any]:
    if not isinstance(site, dict):
        raise ValueError("站点配置格式不正确。")
    current = get_site(store)
    if "trial_credits" in site:
        value = int(site["trial_credits"])
        if not 0 <= value <= 50:
            raise ValueError("试用额度需在 0–50 之间。")
        current["trial_credits"] = value
    store.set_setting("site", json.dumps(current, ensure_ascii=False))
    return current


def trial_credits_override(store) -> int | None:
    stored = _load(store, "site")
    if isinstance(stored, dict) and "trial_credits" in stored:
        return _clamp_int(stored.get("trial_credits"), 0, 50, DEFAULT_SITE["trial_credits"])
    return None
