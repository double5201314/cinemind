"""工具 3 - apply_grading：执行像素级调色（完整流水线）。

用法：python -m tools.apply_grading <图片路径> [--style ...] [--instruction "..."]
      [--params params.json] [--out-dir DIR]
输出：JSON（结果图、对比图、处理步骤、评估报告）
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


def grade(image_path: str, style: str | None = None,
          instruction: str | None = None, intensity: float | None = None,
          out_dir: str | None = None, ai_mode: str = "auto",
          vision_scene: dict | None = None) -> dict:
    return run_pipeline(image_path, instruction=instruction, style=style,
                        intensity=intensity, out_dir=out_dir, ai_mode=ai_mode,
                        vision_scene=vision_scene)


def main() -> None:
    ap = argparse.ArgumentParser(description="CineMind 执行电影感调色")
    ap.add_argument("image")
    ap.add_argument("--style", "-s", default=None)
    ap.add_argument("--instruction", "-i", default=None)
    ap.add_argument("--intensity", "-t", type=float, default=None)
    ap.add_argument("--out-dir", "-o", default=None)
    ap.add_argument("--ai", dest="ai_mode", default="auto",
                    choices=["auto", "off", "force"])
    ap.add_argument("--scene-json", default=None,
                    help="Agent 视觉语义 JSON（字符串或文件路径）")
    args = ap.parse_args()
    try:
        vision = load_vision_scene(args.scene_json)
    except (ValueError, FileNotFoundError) as exc:
        emit_json({"status": "failed", "error": str(exc)}, indent=None)
        sys.exit(1)
    result = grade(args.image, args.style, args.instruction,
                   args.intensity, args.out_dir, args.ai_mode, vision)
    emit_json(result)
    if result["status"] != "success":
        sys.exit(1)


if __name__ == "__main__":
    main()
