"""CineMind - Agent 视觉场景协议（Agent Vision Protocol, AVP）。

设计目标
--------
让「调用本 skill 的 Agent 当前正在使用的大模型」直接承担 M2 的语义理解：
Agent 观察图片后，按本协议输出结构化场景 JSON，通过 --scene-json 传入工具链。
不引入任何外部视觉模型 API，也不需要额外的 key 或依赖。

职责边界（安全护栏）
--------------------
- 语义字段（场景类别、主体、光照语义、构图、色彩氛围）由 Agent 视觉结论提供；
- 数值/技术字段（亮度、偏色、肤色比例、噪声等）永远由 OpenCV 计算，Agent 不得覆盖；
- 受控枚举字段（category / environment / lighting.type / exposure）只接受白名单值，
  非法值被拒绝并回退到启发式结果，防止大模型幻觉导致决策层 load_style 失败。

字段来源分三类：
    controlled  受控枚举，校验白名单
    free        自由文本/结构，直接采纳
    protected   技术字段，Agent 提供的值一律丢弃
"""
from __future__ import annotations

import json
import os
from typing import Any

# ---------- 受控枚举白名单（与 grading_planner.SCENE_STYLE_PRIOR 对齐）----------
VALID_CATEGORIES = frozenset({
    "portrait", "night", "landscape", "seascape_or_sky", "general",
})
VALID_ENVIRONMENTS = frozenset({"indoor", "outdoor", "unknown"})
VALID_LIGHTING_TYPES = frozenset({
    "normal", "low_light", "backlight", "frontlight", "sidelight",
    "studio", "sunset", "overcast", "night_artificial", "mixed",
})
VALID_EXPOSURE = frozenset({
    "normal", "overexposed", "underexposed", "low_light", "high_key",
    "severely_overexposed", "severely_underexposed",
})
VALID_PRIORITIES = frozenset({"high", "medium", "low"})
VALID_SUBJECT_TYPES = frozenset({
    "person", "face", "animal", "vehicle", "building", "plant",
    "nature", "food", "product", "sky", "water", "text", "other",
})

# 技术字段：Agent 不得覆盖（数值由 M1/M2 的 OpenCV 分析产生）
_PROTECTED_COLOR_KEYS = frozenset({
    "saturation", "color_cast_rb", "green_ratio", "skin_ratio", "blue_ratio",
})
_PROTECTED_LIGHTING_KEYS = frozenset({"exposure_numeric", "mean_luminance"})

# 可直接提供给 Agent 填写的 JSON 输出模板（SKILL.md 中也有一份）
VISION_OUTPUT_TEMPLATE: dict[str, Any] = {
    "scene": {
        "category": "portrait | night | landscape | seascape_or_sky | general",
        "environment": "indoor | outdoor | unknown",
        "description": "一句话描述你看到的场景",
        "time_of_day": "dawn | day | sunset | night | unknown",
    },
    "subjects": [
        {
            "type": "person | face | animal | vehicle | building | nature | product | other",
            "description": "主体描述",
            "priority": "high | medium | low",
            "preserve_skin_tone": True,
        }
    ],
    "lighting": {
        "type": "normal | low_light | backlight | frontlight | sidelight | sunset | overcast | night_artificial | mixed",
        "exposure": "normal | overexposed | underexposed | low_light | high_key",
        "description": "光线方向与质感的描述",
    },
    "composition": {
        "depth": "shallow | medium | deep",
        "description": "构图与景别描述",
    },
    "color_analysis": {
        "dominant_colors": ["主色1", "主色2"],
        "mood": "warm | cool | neutral | moody",
        "description": "画面色彩氛围描述",
    },
    "semantic_notes": "其他对调色有帮助的观察（可选）",
}


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _coerce_section(src: dict, name: str,
                    candidates: list[tuple[str, set]]) -> tuple[dict, str | None]:
    """把 section 规范化为 dict，并兼容"简写字符串"写法。

    例：`{"lighting": "backlight"}` 等价于 `{"lighting": {"type": "backlight"}}`。
    以前用 _as_dict 会把字符串静默变成空 dict（0 告警），导致 Agent 的语义被无声丢弃。

    Returns: (section_dict, warning 或 None)
    """
    value = src.get(name)
    if value is None:
        return {}, None
    if isinstance(value, dict):
        return value, None
    if isinstance(value, str):
        s = value.strip()
        for key, allowed in candidates:
            if s in allowed:
                return {key: s}, (
                    f'{name} 收到字符串 {s!r}，已按简写解析为 {{"{key}": {s!r}}}')
        allowed_all = sorted({a for _, al in candidates for a in al})
        return {}, f"{name} 收到字符串 {s!r}，不在白名单 {allowed_all}，已忽略"
    return {}, f"{name} 应为对象或字符串，收到 {type(value).__name__}，已忽略"


def normalize_vision_scene(raw: Any) -> tuple[dict, list[str]]:
    """校验并清洗 Agent 输出的场景 JSON。

    Args:
        raw: Agent 提供的场景语义 dict（仅 dict，不在此处解析文件/字符串）。

    Returns:
        (cleaned, warnings)
        cleaned   : 只含合法语义字段的字典，可直接传给 analyze_scene(vision_scene=...)
        warnings  : 被丢弃/回退的字段说明，写入处理报告保证可追溯
    """
    src = _as_dict(raw)
    cleaned: dict[str, Any] = {}
    warnings: list[str] = []

    if not src:
        return cleaned, ["agent 视觉场景为空，已回退到启发式分析"]

    # ---- scene ----
    scene_in, scene_warn = _coerce_section(
        src, "scene",
        [("category", VALID_CATEGORIES), ("environment", VALID_ENVIRONMENTS)])
    if scene_warn:
        warnings.append(scene_warn)
    scene_out: dict[str, Any] = {}
    for key, allowed in (("category", VALID_CATEGORIES),
                         ("environment", VALID_ENVIRONMENTS)):
        val = scene_in.get(key)
        if isinstance(val, str) and val in allowed:
            scene_out[key] = val
        elif val is not None:
            warnings.append(f"scene.{key}={val!r} 类型非字符串或不在白名单，已忽略")
    for key in ("description", "time_of_day"):
        val = scene_in.get(key)
        if isinstance(val, str) and val.strip():
            scene_out[key] = val.strip()[:200]
    if scene_out:
        cleaned["scene"] = scene_out

    # ---- subjects（整段采纳，逐项规范化）----
    subjects_in = src.get("subjects")
    if not isinstance(subjects_in, list):
        if subjects_in is not None:
            warnings.append(f"subjects 应为数组，收到 {type(subjects_in).__name__}，已忽略")
    elif not subjects_in:
        pass  # 空数组：无主体，合法
    else:
        if len(subjects_in) > 12:
            warnings.append(f"subjects 共 {len(subjects_in)} 项，超过上限 12，已截断")
        subjects_out: list[dict] = []
        for i, item in enumerate(subjects_in[:12]):  # 上限防御
            if not isinstance(item, dict):
                warnings.append(
                    f"subjects[{i}] 应为对象，收到 {type(item).__name__}，已忽略")
                continue
            sub: dict[str, Any] = {}
            stype = item.get("type")
            if isinstance(stype, str) and stype in VALID_SUBJECT_TYPES:
                sub["type"] = stype
            elif stype is not None:
                warnings.append(f"subjects[{i}].type={stype!r} 类型非字符串或不在白名单，已忽略")
            desc = item.get("description")
            if isinstance(desc, str) and desc.strip():
                sub["description"] = desc.strip()[:200]
            prio = item.get("priority")
            if isinstance(prio, str) and prio in VALID_PRIORITIES:
                sub["priority"] = prio
            elif prio is not None:
                warnings.append(f"subjects[{i}].priority={prio!r} 非法，已忽略")
            if "preserve_skin_tone" in item:
                raw = item["preserve_skin_tone"]
                if raw is True or raw is False:
                    sub["preserve_skin_tone"] = raw
                elif isinstance(raw, str) and raw.strip().lower() in ("true", "false"):
                    sub["preserve_skin_tone"] = raw.strip().lower() == "true"
                else:
                    warnings.append(
                        f"subjects[{i}].preserve_skin_tone={raw!r} 非布尔，已忽略")
            if sub:
                subjects_out.append(sub)
        if subjects_out:
            cleaned["subjects"] = subjects_out

    # ---- lighting ----
    lighting_in, lighting_warn = _coerce_section(
        src, "lighting",
        [("type", VALID_LIGHTING_TYPES), ("exposure", VALID_EXPOSURE)])
    if lighting_warn:
        warnings.append(lighting_warn)
    lighting_out: dict[str, Any] = {}
    for key, allowed in (("type", VALID_LIGHTING_TYPES),
                         ("exposure", VALID_EXPOSURE)):
        val = lighting_in.get(key)
        if isinstance(val, str) and val in allowed:
            lighting_out[key] = val
        elif val is not None:
            warnings.append(f"lighting.{key}={val!r} 类型非字符串或不在白名单，已忽略")
    for key in ("description", "direction", "color_temperature"):
        val = lighting_in.get(key)
        if isinstance(val, str) and val.strip():
            lighting_out[key] = val.strip()[:200]
    for key in _PROTECTED_LIGHTING_KEYS:
        if key in lighting_in:
            warnings.append(f"lighting.{key} 为技术字段，已被 OpenCV 结果保护")
    if lighting_out:
        cleaned["lighting"] = lighting_out

    # ---- composition（自由结构，整段采纳但限制体积）----
    comp = src.get("composition")
    if comp is not None and not isinstance(comp, dict):
        warnings.append(f"composition 应为对象，收到 {type(comp).__name__}，已忽略")
    elif isinstance(comp, dict) and comp:
        cleaned["composition"] = {
            k: str(v)[:200] for k, v in list(comp.items())[:8]
        }

    # ---- color_analysis：只保留语义字段，数值字段一律丢弃 ----
    ca = src.get("color_analysis")
    if ca is None:
        color_in: dict[str, Any] = {}
    elif isinstance(ca, dict):
        color_in = ca
    elif isinstance(ca, str) and ca.strip():
        # 简写：{"color_analysis": "warm"} -> {"mood": "warm"}
        color_in = {"mood": ca.strip()}
        warnings.append(
            f'color_analysis 收到字符串 {ca.strip()!r}，已按简写解析为 {{"mood": ...}}')
    else:
        color_in = {}
        warnings.append(
            f"color_analysis 应为对象或字符串，收到 {type(ca).__name__}，已忽略")
    color_out: dict[str, Any] = {}
    colors = color_in.get("dominant_colors")
    if isinstance(colors, list):
        color_out["dominant_colors"] = [str(c)[:40] for c in colors[:8]]
    mood = color_in.get("mood")
    if isinstance(mood, str) and mood.strip():
        color_out["mood"] = mood.strip()[:40]
    desc = color_in.get("description")
    if isinstance(desc, str) and desc.strip():
        color_out["description"] = desc.strip()[:200]
    for key in _PROTECTED_COLOR_KEYS:
        if key in color_in:
            warnings.append(f"color_analysis.{key} 为技术字段，已被 OpenCV 结果保护")
    if color_out:
        cleaned["color_analysis"] = color_out

    # ---- 自由备注 ----
    notes = src.get("semantic_notes")
    if isinstance(notes, str) and notes.strip():
        cleaned["semantic_notes"] = notes.strip()[:500]

    # user_intent 由 parse_intent 从用户语言解析，不接受视觉 JSON 覆盖
    if "user_intent" in src:
        warnings.append("user_intent 由用户指令解析产生，视觉 JSON 中的该字段已忽略")

    cleaned["_meta"] = {
        "source": "agent_vision",
        "accepted_fields": sorted(cleaned.keys()),
        "warnings": warnings,
    }
    return cleaned, warnings


def load_vision_scene(spec: str | None) -> dict | None:
    """解析 --scene-json：接受 JSON 字符串或 JSON 文件路径。

    Raises:
        FileNotFoundError: 指定文件不存在
        ValueError: 内容不是合法 JSON 或不是对象
    """
    if not spec or not str(spec).strip():
        return None
    text = str(spec).strip()
    if os.path.isfile(text):
        with open(text, "r", encoding="utf-8") as f:
            text = f.read()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--scene-json 不是合法 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("--scene-json 必须是 JSON 对象")
    return data


def vision_template_json() -> str:
    """返回给 Agent 参考的输出模板（JSON 文本）。"""
    return json.dumps(VISION_OUTPUT_TEMPLATE, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    # python -m agent.vision_protocol  -> 打印可复制的模板
    print(vision_template_json())
