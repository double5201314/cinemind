"""工具 5 - refine_grading：依据自然语言反馈二次调色。

将用户反馈映射为参数增量，在上一轮调色结果基础上再处理。
用法：python -m tools.refine_grading <原图> --feedback "更暖一点，肤色别太黄"
      [--base-params params.json] [--out-dir DIR]
输出：JSON（新结果图 + 应用的参数增量）
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.vision_protocol import load_vision_scene
from agent.workflow import run_pipeline
from core.console import emit_json

# 反馈 -> 参数操作映射
#   delta: 相对增量（在原值上相加）
#   set:   绝对赋值（直接覆盖，用于"归零"类需求，如 grain=0）
#   intensity: 强度重设（需配合 base 的原始 intensity 重新缩放）
FEEDBACK_MAP = [
    (["太蓝", "偏蓝"], {"hint": "减少蓝色", "delta": {"temperature": 5.0}}),
    (["太黄", "偏黄", "脸色黄"], {"hint": "减少暖色", "delta": {"temperature": -5.0}}),
    (["太暗", "再亮一点", "提亮"], {"hint": "提亮", "delta": {"exposure": 0.2}}),
    (["太亮", "压暗", "再暗一点"], {"hint": "压暗", "delta": {"exposure": -0.2}}),
    (["电影感不够", "不够强", "再强一点"], {"hint": "强一点", "intensity": 0.9}),
    (["太浓", "太重", "自然一点", "淡一点"], {"hint": "自然一点", "intensity": 0.45}),
    (["不要颗粒", "去掉颗粒"], {"hint": "无颗粒", "set": {"grain": 0.0}}),
    (["更暖"], {"hint": "暖一点", "delta": {"temperature": 6.0}}),
    (["更冷", "冷一点"], {"hint": "冷一点", "delta": {"temperature": -6.0}}),
]


def collect_delta(feedback: str) -> tuple[dict, dict, float | None, list[str]]:
    """把自然语言反馈解析为参数操作。

    Returns:
        (delta, absolute, intensity, applied)
        delta:    相对增量，多反馈累加
        absolute: 绝对赋值（如 grain=0），最后命中优先
        intensity: 强度重设，最后命中优先
        applied:  命中提示
    """
    fb = (feedback or "").lower()
    delta: dict = {}
    absolute: dict = {}
    intensity: float | None = None
    applied: list[str] = []
    for keywords, action in FEEDBACK_MAP:
        if any(k in fb for k in keywords):
            applied.append(action["hint"])
            for key, value in action.get("delta", {}).items():
                delta[key] = round(delta.get(key, 0.0) + value, 4)
            absolute.update(action.get("set", {}))
            if "intensity" in action:
                intensity = action["intensity"]
    return delta, absolute, intensity, applied


def _load_base_params(spec: str | None) -> tuple[dict | None, float | None]:
    """从上轮产物读取实际执行参数与强度。

    支持：
    1. 上轮完整报告 JSON（优先读 applied_params，它是实际执行参数；
       其次 plan.traditional_pipeline；强度取 applied_intensity）
    2. 直接的参数 dict
    """
    if not spec:
        return None, None
    with open(spec, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return None, None
    # 报告格式：优先实际执行参数（P4：避免读回旧 plan 丢增量）
    if "applied_params" in data or "plan" in data:
        params = data.get("applied_params") or data.get("plan", {}).get("traditional_pipeline")
        intensity = data.get("applied_intensity") or data.get("plan", {}).get(
            "decision_trace", {}).get("intensity")
        return params, intensity
    return data, data.get("intensity")


def refine(image_path: str, feedback: str, style: str | None = None,
           out_dir: str | None = None,
           vision_scene: dict | None = None,
           base_params: dict | None = None,
           base_intensity: float | None = None) -> dict:
    """把反馈转成参数操作并重跑流水线（保持原图不变）。

    - delta 相对增量、set 绝对赋值、intensity 强度重设分别处理
    - 提供 base_params 时在上轮实际参数基础上叠加，保证可复现
    """
    delta, absolute, intensity, applied = collect_delta(feedback)
    report = run_pipeline(image_path, style=style, intensity=intensity,
                          out_dir=out_dir, vision_scene=vision_scene,
                          param_delta=delta if delta else None,
                          param_set=absolute if absolute else None,
                          base_params=base_params,
                          base_intensity=base_intensity)
    report["refine"] = {
        "feedback": feedback,
        "applied_hints": applied,
        "delta": delta,
        "set": absolute,
        "intensity_target": intensity,
        "ops_effective": bool(report.get("param_delta_applied") or intensity is not None),
        "base_params_used": bool(base_params),
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="CineMind 反馈式二次调色")
    ap.add_argument("image", help="原始图片（建议使用原图而非上轮结果）")
    ap.add_argument("--feedback", "-f", required=True)
    ap.add_argument("--style", "-s", default=None)
    ap.add_argument("--out-dir", "-o", default=None)
    ap.add_argument("--scene-json", default=None,
                    help="Agent 视觉语义 JSON（字符串或文件路径）")
    ap.add_argument("--base-params", default=None,
                    help="上轮报告 JSON 或参数 dict 文件路径，用于在上轮参数基础上微调")
    args = ap.parse_args()
    try:
        vision = load_vision_scene(args.scene_json)
    except (ValueError, FileNotFoundError) as exc:
        emit_json({"status": "failed", "error": str(exc)}, indent=None)
        sys.exit(1)
    try:
        base, base_int = _load_base_params(args.base_params)
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        emit_json({"status": "failed", "error": f"base-params 读取失败: {exc}"},
                  indent=None)
        sys.exit(1)
    result = refine(args.image, args.feedback, args.style, args.out_dir,
                    vision, base, base_int)
    emit_json(result)
    if result["status"] != "success":
        sys.exit(1)


if __name__ == "__main__":
    main()
