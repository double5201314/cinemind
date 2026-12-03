"""CineMind M2 - 场景理解（Agent 视觉语义 + OpenCV 技术指标的受控融合）。

语义来源优先级：
    1. Agent 当前大模型观察图片后输出的 vision_scene（经 vision_protocol 校验）
    2. 无 Agent 视觉输入时，回退到本模块内置的启发式规则（离线可用）

技术数值（亮度、偏色、肤色比例、噪声等）永远由 OpenCV 计算，
Agent 视觉结论只能提供语义字段，避免幻觉数值污染下游质量评估。
"""
from __future__ import annotations

import cv2
import numpy as np

from agent.vision_protocol import _PROTECTED_COLOR_KEYS, normalize_vision_scene
from core.image_validator import luminance
from core.local_adjustment import detect_faces, skin_mask


def analyze_scene(image: np.ndarray, quality_report: dict,
                  user_intent: dict | None = None,
                  scene_override: dict | None = None,
                  vision_scene: dict | None = None) -> dict:
    """输出统一场景 JSON（供 M4 决策消费）。

    Args:
        image:           float32 RGB [0,1] 图像
        quality_report:  M1 质量检测报告
        user_intent:     parse_intent 的解析结果
        scene_override:  兼容旧接口的语义覆盖（同样走安全融合）
        vision_scene:    Agent 视觉结论（已 normalize 或原始均可）
    """
    metrics = quality_report.get("metrics", {})
    mean_lum = metrics.get("mean_luminance", float(luminance(image).mean()))

    faces = detect_faces(image)
    smask = skin_mask(image)
    skin_ratio = float(smask.mean())

    hsv = cv2.cvtColor(np.clip(image, 0, 1), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green_ratio = float((((h > 60) & (h < 170)) & (s > 0.2) & (v > 0.15)).mean())
    blue_ratio = float((((h > 170) & (h < 260)) & (s > 0.2) & (v > 0.15)).mean())

    # ---- 启发式场景分类（无 Agent 视觉输入时的降级路径）----
    if faces or skin_ratio > 0.12:
        category = "portrait"
    elif mean_lum < 0.22:
        category = "night"
    elif green_ratio > 0.25:
        category = "landscape"
    elif blue_ratio > 0.30:
        category = "seascape_or_sky"
    else:
        category = "general"

    is_low_light = mean_lum < 0.22
    backlit = (metrics.get("clip_highlight_ratio", 0) > 0.08
               and mean_lum < 0.45)

    subjects: list[dict] = []
    if faces or skin_ratio > 0.12:
        subjects.append({"type": "person", "priority": "high",
                         "preserve_skin_tone": True,
                         "faces": len(faces)})

    scene: dict = {
        "scene": {
            "category": category,
            "environment": "outdoor" if category in
                           ("landscape", "seascape_or_sky", "night") else "unknown",
            "description": "",
        },
        "subjects": subjects,
        "lighting": {
            "type": "backlight" if backlit else
                    ("low_light" if is_low_light else "normal"),
            "exposure": quality_report.get("exposure_status", "normal"),
        },
        "color_analysis": {
            "saturation": "high" if metrics.get("saturation_mean", 0) > 0.45
                          else ("low" if metrics.get("saturation_mean", 0) < 0.18
                                else "medium"),
            "color_cast_rb": metrics.get("color_cast_rb", 0.0),
            "green_ratio": round(green_ratio, 3),
            "blue_ratio": round(blue_ratio, 3),
            "skin_ratio": round(skin_ratio, 3),
        },
        "user_intent": user_intent or {},
    }

    # ---- 融合 Agent 视觉语义（scene_override 为旧参数别名）----
    vision_raw = vision_scene if vision_scene is not None else scene_override
    if vision_raw:
        vision, vwarn = normalize_vision_scene(vision_raw)
        scene = _merge_vision(scene, vision, vwarn,
                              faces_detected=len(faces),
                              skin_ratio=skin_ratio)
    else:
        scene["_source"] = {
            "semantic": "heuristic",
            "technical": "opencv",
            "vision_applied_fields": [],
            "vision_warnings": ["未提供 Agent 视觉语义，使用内置启发式规则"],
        }
    return scene


def _merge_vision(scene: dict, vision: dict, warnings: list[str],
                  faces_detected: int, skin_ratio: float) -> dict:
    """把校验后的 Agent 语义字段合并进启发式场景，技术字段保持不动。"""
    applied: list[str] = []

    # scene：受控枚举 + 自由描述
    for key, val in _as_items(vision.get("scene")):
        scene["scene"][key] = val
        applied.append(f"scene.{key}")

    # subjects：Agent 语义优先；OpenCV 检测到人脸时做肤色保护兜底
    if "subjects" in vision:
        scene["subjects"] = vision["subjects"]
        applied.append("subjects")
    if (faces_detected > 0 or skin_ratio > 0.12) and not any(
            s.get("preserve_skin_tone") for s in scene["subjects"]):
        guard = {"type": "person", "priority": "high",
                 "preserve_skin_tone": True, "faces": faces_detected,
                 "source": "opencv_guard"}
        scene["subjects"].append(guard)
        warnings.append("OpenCV 检测到人脸/肤色，已自动补加肤色保护主体（安全兜底）")

    # lighting：type/exposure 为受控枚举，其余为自由描述；数值字段不动
    for key, val in _as_items(vision.get("lighting")):
        scene["lighting"][key] = val
        applied.append(f"lighting.{key}")

    # color_analysis：只合并语义字段，数值字段被保护
    for key, val in _as_items(vision.get("color_analysis")):
        if key not in _PROTECTED_COLOR_KEYS:
            scene["color_analysis"][key] = val
            applied.append(f"color_analysis.{key}")

    for section in ("composition", "semantic_notes"):
        if section in vision:
            scene[section] = vision[section]
            applied.append(section)

    if not applied:
        warnings.append("Agent 视觉字段全部非法，场景语义已回退到启发式结果")
    scene["_source"] = {
        "semantic": "agent_vision" if applied else "heuristic_fallback",
        "technical": "opencv",
        "vision_applied_fields": applied,
        "vision_warnings": warnings,
    }
    return scene


def _as_items(value) -> list[tuple[str, object]]:
    return list(value.items()) if isinstance(value, dict) else []
