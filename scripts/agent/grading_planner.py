"""CineMind M4 - 调色策略决策。

融合：风格预设（styles/*.json）+ 场景 JSON + 用户意图 -> 最终参数。
所有参数经 PARAM_LIMITS 限幅（JSON Schema 思想的轻量实现）。
"""
from __future__ import annotations

import copy
import json
import os

DEFAULT_LIMITS = {
    "exposure": (-2.0, 2.0),
    "contrast": (0.5, 2.0),
    "saturation": (0.0, 2.0),
    "temperature": (-20.0, 20.0),
    "vignette": (0.0, 1.0),
    "grain": (0.0, 0.3),
    "fade": (0.0, 0.5),
    "intensity": (0.0, 1.0),
    "split_tone_strength": (0.0, 2.0),
    "highlight_rolloff": (0.0, 1.0),
    "skin_keep": (0.0, 1.0),
}

# 场景自适应先验：不同场景的默认风格倾向
SCENE_STYLE_PRIOR = {
    "portrait": "teal_orange",
    "night": "cool_blue",
    "landscape": "teal_orange",
    "seascape_or_sky": "cool_blue",
    "general": "teal_orange",
}


def load_style(styles_dir: str, style_id: str) -> dict:
    """读取风格 JSON，并校验其 id 字段与文件名一致。

    风格文件里的 `id` 是权威标识（用于报告与输出命名）；若与文件名不符，
    记录 `_id_mismatch` 提示（常见于复制风格文件后忘改 id）。
    """
    path = os.path.join(styles_dir, f"{style_id}.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"风格文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    declared = data.get("id")
    if declared and declared != style_id:
        data["_id_mismatch"] = f"文件 {style_id}.json 声明 id={declared}"
    elif not declared:
        data["id"] = style_id  # 缺 id 时补全，保证下游可读
    return data


def list_styles(styles_dir: str) -> list[str]:
    return sorted(os.path.splitext(f)[0]
                  for f in os.listdir(styles_dir) if f.endswith(".json"))


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def clamp_params(params: dict, limits: dict | None = None) -> dict:
    """参数限幅，防止大模型/规则输出越界。"""
    limits = limits or DEFAULT_LIMITS
    out = dict(params)
    for key, (lo, hi) in limits.items():
        if key in out and isinstance(out[key], (int, float)):
            out[key] = clamp(out[key], lo, hi)
    for key in ("shadow_tint", "highlight_tint"):
        if key in out:
            out[key] = [clamp(float(v), -0.2, 0.2) for v in out[key]]
    # 核心参数主体须为数值；非法类型剔除，防止下游运算报错
    for key in ("split_tone_strength", "highlight_rolloff", "skin_keep"):
        if key in out and not isinstance(out[key], (int, float)):
            out.pop(key)
    return out


def plan_grading(scene: dict, user_intent: dict, styles_dir: str,
                 quality_report: dict | None = None,
                 limits: dict | None = None,
                 default_style: str = "teal_orange") -> dict:
    """生成受限的结构化调色参数（M4 输出）。

    default_style: 场景先验未覆盖时的兜底风格（来自 config.default_style）。
    """
    category = scene.get("scene", {}).get("category", "general")
    lighting = scene.get("lighting", {})

    # 1. 风格选择：用户指定 > 场景先验 > config 默认
    #    若用户明确"不要电影感/只调曝光"（apply_style=False），不套风格，
    #    改用中性参数，只保留曝光/影调类基础修正。
    apply_style = user_intent.get("apply_style", True)
    if apply_style:
        style_id = (user_intent.get("style")
                    or SCENE_STYLE_PRIOR.get(category, default_style))
        style = load_style(styles_dir, style_id)
        style_id = style.get("id") or style_id  # 以文件内声明 id 为权威标识
        params = copy.deepcopy(style["params"])
    else:
        # 输出命名用 "basic"（基础影调），而非 "none"，语义更准确
        style_id = "basic"
        style = {"id": "basic", "name": "基础影调（无风格）", "params": {}}
        params = {"exposure": 0.0, "contrast": 1.0, "saturation": 1.0,
                  "temperature": 0.0, "vignette": 0.0, "grain": 0.0,
                  "fade": 0.0, "split_tone_strength": 0.0,
                  "shadow_tint": [0.0, 0.0, 0.0], "highlight_tint": [0.0, 0.0, 0.0]}

    # 2. 场景规则覆盖（styles.json 中的 scene_rules）
    rules = style.get("scene_rules", {}).get(category, {})
    params.update({k: v for k, v in rules.items() if k != "preserve_skin_tone"})

    # 3. 光照自适应
    exposure_status = lighting.get("exposure", "normal")
    if exposure_status == "overexposed" or exposure_status == "severely_overexposed":
        params["exposure"] = params.get("exposure", 0.0) - 0.2
        params["highlight_rolloff"] = min(1.0, params.get("highlight_rolloff", 0.0) + 0.3)
        params["grain"] = params.get("grain", 0.0) * 0.5  # 过曝图弱化颗粒
    elif exposure_status == "severely_underexposed":
        params["exposure"] = params.get("exposure", 0.0) + 0.2

    # 3.5 AVP 视觉语义微调（Agent 看图的结论真正参与 M4 决策）
    # 光照类型：逆光需控高光，夜景人工光保留冷调
    lighting_type = lighting.get("type", "")
    semantic_applied: list[str] = []
    if lighting_type in ("backlight", "sunset"):
        params["highlight_rolloff"] = min(1.0, params.get("highlight_rolloff", 0.0) + 0.25)
        semantic_applied.append(f"lighting.type={lighting_type}->highlight_rolloff+0.25")
    elif lighting_type == "low_light":
        params["shadow_tint"] = [max(-0.2, c * 1.1) for c in params.get("shadow_tint", [0, 0, 0])]
        semantic_applied.append("lighting.type=low_light->shadow_tint+10%")

    # 色彩氛围 mood（视觉语义优先，其次用户指令里的泛化氛围提示）
    # 无风格模式（apply_style=False）下跳过氛围/时间/构图微调，保持中性
    mood = scene.get("color_analysis", {}).get("mood", "") \
        or user_intent.get("mood_hint") or ""
    if apply_style:
        if mood in ("moody", "moody cool"):
            params["saturation"] = params.get("saturation", 1.0) * 0.92
            params["vignette"] = min(1.0, params.get("vignette", 0.0) + 0.06)
            semantic_applied.append("mood=moody->saturation-8%,vignette+0.06")
        elif mood == "warm":
            params["temperature"] = params.get("temperature", 0.0) + 2.0
            semantic_applied.append("mood=warm->temperature+2")
        elif mood == "cool":
            params["temperature"] = params.get("temperature", 0.0) - 2.0
            semantic_applied.append("mood=cool->temperature-2")

        # 时间：日出/日落偏暖，正午/阴天偏冷
        time_of_day = scene.get("scene", {}).get("time_of_day", "")
        if time_of_day in ("sunset", "dawn"):
            params["temperature"] = params.get("temperature", 0.0) + 2.0
            semantic_applied.append(f"time_of_day={time_of_day}->temperature+2")
        elif time_of_day == "night":
            params["temperature"] = params.get("temperature", 0.0) - 1.5
            semantic_applied.append("time_of_day=night->temperature-1.5")

        # 构图：浅景深主体突出，略降暗角
        depth = scene.get("composition", {}).get("depth", "")
        if depth == "shallow":
            params["vignette"] = max(0.0, params.get("vignette", 0.0) - 0.04)
            semantic_applied.append("composition.depth=shallow->vignette-0.04")

    # 4. 噪声/模糊保护
    quality_report = quality_report or {}
    metrics = quality_report.get("metrics", {})
    if metrics.get("noise_estimate", 0) > 0.02:
        params["grain"] = 0.0  # 明显噪声时不叠加颗粒
    if metrics.get("laplacian_variance", 100) < 20:
        params["grain"] = 0.0

    # 5. 用户强度缩放（核心调色类参数按强度向中性回拉）
    intensity = user_intent.get("intensity", 0.85)  # 与 intent_parser 默认值一致
    params["intensity"] = intensity
    neutral = {"exposure": 0.0, "contrast": 1.0, "saturation": 1.0,
               "temperature": 0.0, "vignette": 0.0, "grain": 0.0, "fade": 0.0}
    for key, base in neutral.items():
        if key in params:
            params[key] = base + (params[key] - base) * intensity
    for key in ("shadow_tint", "highlight_tint"):
        if key in params:
            params[key] = [round(v * intensity, 4) for v in params[key]]

    # 6. 肤色保护
    preserve_skin = (user_intent.get("preserve_skin_tone")
                     or rules.get("preserve_skin_tone")
                     or any(s.get("preserve_skin_tone")
                            for s in scene.get("subjects", [])))

    # 7. 限幅
    params = clamp_params(params, limits)

    # AI 增强开关：始终基于 M1 的客观技术判定（quality_report），
    # 不受 Agent 视觉语义 exposure 影响，避免 Agent 填 normal 让夜景增强静默失效。
    # 无法获取 M1 判定时才回退到 scene 的 exposure_status。
    technical_exposure = (quality_report or {}).get("exposure_status") or exposure_status
    ai_enabled = (technical_exposure == "low_light"
                  or metrics.get("noise_estimate", 0) > 0.02)

    # 若 Agent 语义曝光与 M1 技术判定冲突，记录告警
    semantic_exposure_conflict = None
    if lighting.get("exposure") and lighting["exposure"] != technical_exposure \
            and technical_exposure in ("low_light", "severely_underexposed"):
        semantic_exposure_conflict = (
            f"Agent 填 exposure={lighting['exposure']}，但 M1 判定为 {technical_exposure}；"
            "AI 增强以 M1 为准，已保留夜景增强")

    return {
        "style": style_id,
        "style_name": style.get("name", style_id),
        "apply_style": apply_style,
        "style_config": {k: style.get(k) for k in ("id", "name", "_id_mismatch")
                         if style.get(k) is not None},
        "traditional_pipeline": params,
        "ai_pipeline": {
            "enabled": ai_enabled,
            "mode": "auto",
            "exposure_basis": technical_exposure,  # 以 M1 为准，可追溯
        },
        "constraints": {
            "preserve_skin_tone": bool(preserve_skin),
            "preserve_structure": True,
            "max_iterations": 2,
        },
        "decision_trace": {
            "category": category,
            "style_source": "user" if user_intent.get("style") else "scene_prior",
            "intensity": intensity,
            "avp_semantic_applied": semantic_applied,
            "exposure_basis": technical_exposure,
            "semantic_exposure_conflict": semantic_exposure_conflict,
        },
    }
