"""工具 2 - match_style：风格检索与参数匹配。

用法：python -m tools.match_style <图片路径> [--style teal_orange] [--instruction "..."]
输出：JSON（M4 决策结果：风格 + 限幅后的调色参数）
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.grading_planner import list_styles, plan_grading
from agent.intent_parser import parse_intent
from agent.scene_analyzer import analyze_scene
from agent.vision_protocol import load_vision_scene
from core.console import emit_json
from core.image_loader import ImageLoadError, load_image
from core.image_validator import validate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def match(image_path: str, style: str | None = None,
          instruction: str | None = None,
          vision_scene: dict | None = None) -> dict:
    try:
        data = load_image(image_path)
    except ImageLoadError as exc:
        return {"status": "failed", "error": str(exc)}
    quality = validate(data)
    if not quality["valid"]:
        return {"status": "failed", "error": quality.get("reason")}

    intent = parse_intent(instruction)
    if style:
        intent["style"] = style
    scene = analyze_scene(data["image"], quality, intent,
                          vision_scene=vision_scene)
    plan = plan_grading(scene, intent, os.path.join(ROOT, "styles"), quality)
    plan["available_styles"] = list_styles(os.path.join(ROOT, "styles"))
    return {"status": "success", "scene_category": scene["scene"]["category"],
            "scene_source": scene.get("_source", {}).get("semantic", "heuristic"),
            "plan": plan}


def main() -> None:
    ap = argparse.ArgumentParser(description="CineMind 风格匹配与参数决策")
    ap.add_argument("image")
    ap.add_argument("--style", "-s", default=None)
    ap.add_argument("--instruction", "-i", default=None)
    ap.add_argument("--scene-json", default=None,
                    help="Agent 视觉语义 JSON（字符串或文件路径）")
    args = ap.parse_args()
    try:
        vision = load_vision_scene(args.scene_json)
    except (ValueError, FileNotFoundError) as exc:
        emit_json({"status": "failed", "error": str(exc)}, indent=None)
        sys.exit(1)
    result = match(args.image, args.style, args.instruction, vision)
    emit_json(result)
    if result["status"] != "success":
        sys.exit(1)


if __name__ == "__main__":
    main()
