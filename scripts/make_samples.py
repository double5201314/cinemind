"""用 assets/testdata/ 的实拍照片生成六组演示对比图，产出 assets/samples/output。

运行（提交包根目录）：
    python scripts/make_samples.py
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))          # <skill_root>/scripts
PKG_ROOT = os.path.dirname(HERE)                            # <skill_root>
sys.path.insert(0, HERE)                                    # agent, core

from agent.workflow import run_pipeline

ASSETS = os.path.join(PKG_ROOT, "assets")
IN_DIR = os.path.join(ASSETS, "testdata")      # 实拍照片（出处见 testdata/SOURCE.md）
OUT_DIR = os.path.join(ASSETS, "samples", "output")


def _rel(path: str | None) -> str | None:
    """转成相对 assets/ 的路径，保证 demo_report 可移植（不含本机绝对路径）。"""
    if not path:
        return None
    try:
        return os.path.relpath(path, ASSETS).replace("\\", "/")
    except ValueError:
        return os.path.basename(path)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    demo_cases = [
        ("plaza_blue_sky.jpg", "teal_orange", "白天广场，调成青橙电影感"),
        ("plaza_blue_sky.jpg", "cool_blue", "白天广场，冷峻蓝调"),
        ("cafe_drink.jpg", "vintage", "室内饮品，复古胶片感"),
        ("rooftop_sky.jpg", "moody", "多云屋顶，暗调电影感"),
        ("highway_haze.jpg", "teal_orange", "雾霾公路，青橙对比"),
        ("lakeside_sculpture.jpg", "cool_blue", "湖畔雕塑，冷峻蓝调"),
    ]

    summary = []
    for filename, style, instruction in demo_cases:
        src = os.path.join(IN_DIR, filename)
        rep = run_pipeline(src, instruction=instruction, style=style, out_dir=OUT_DIR)
        item = {
            "input": _rel(src),
            "style": style,
            "instruction": instruction,
            "status": rep["status"],
            "result": _rel(rep.get("result_image")),
            "comparison": _rel(rep.get("comparison_image")),
            "iterations": rep.get("iterations"),
            "issues": rep.get("evaluation", {}).get("issues", []),
        }
        summary.append(item)
        print(f"[{item['status']}] {filename}/{style} -> {item['result']}")

    report_path = os.path.join(OUT_DIR, "demo_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n演示报告: {report_path}")


if __name__ == "__main__":
    main()
