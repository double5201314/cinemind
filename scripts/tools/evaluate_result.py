"""工具 4 - evaluate_result：对原图与结果图做双层质量检测。

用法：python -m tools.evaluate_result <原图> <结果图> [--protect-skin|--no-protect-skin]
输出：JSON 评估报告（issues + 修正建议）
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.console import emit_json
from core.image_loader import ImageLoadError, load_image
from core.quality_evaluator import evaluate


def evaluate_pair(original_path: str, graded_path: str,
                  protect_skin: bool = True) -> dict:
    try:
        orig = load_image(original_path)["image"]
        graded = load_image(graded_path)["image"]
    except ImageLoadError as exc:
        return {"status": "failed", "error": str(exc)}
    report = evaluate(orig, graded, protect_skin, params={})
    report["status"] = "success"
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="CineMind 调色结果评估")
    ap.add_argument("original")
    ap.add_argument("graded")
    # BooleanOptionalAction: 同时提供 --protect-skin / --no-protect-skin，默认真
    ap.add_argument("--protect-skin", action=argparse.BooleanOptionalAction,
                    default=True, help="是否启用肤色漂移检测（--no-protect-skin 关闭）")
    args = ap.parse_args()
    result = evaluate_pair(args.original, args.graded, args.protect_skin)
    emit_json(result)
    if result["status"] != "success":
        sys.exit(1)


if __name__ == "__main__":
    main()
