"""工具 1 - analyze_image：图片质量与场景分析。

用法：python -m tools.analyze_image <图片路径>
输出：JSON（M1 质量报告 + M2 场景 JSON）
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.scene_analyzer import analyze_scene
from agent.vision_protocol import load_vision_scene
from core.console import emit_json
from core.image_loader import ImageLoadError, load_image
from core.image_validator import validate


def analyze(image_path: str, vision_scene: dict | None = None) -> dict:
    try:
        data = load_image(image_path)
    except ImageLoadError as exc:
        return {"status": "failed", "error": str(exc)}
    quality = validate(data)
    if not quality["valid"]:
        return {"status": "failed", "error": quality.get("reason")}
    scene = analyze_scene(data["image"], quality, vision_scene=vision_scene)
    return {
        "status": "success", "quality": quality, "scene": scene,
        "scene_source": scene.get("_source", {}).get("semantic", "heuristic"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="CineMind 图片分析")
    ap.add_argument("image")
    ap.add_argument("--scene-json", default=None,
                    help="Agent 视觉语义 JSON（字符串或文件路径），不传则用启发式")
    args = ap.parse_args()
    try:
        vision = load_vision_scene(args.scene_json)
    except (ValueError, FileNotFoundError) as exc:
        emit_json({"status": "failed", "error": str(exc)}, indent=None)
        sys.exit(1)
    result = analyze(args.image, vision)
    emit_json(result)
    if result["status"] != "success":
        sys.exit(1)


if __name__ == "__main__":
    main()
