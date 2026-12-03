"""CineMind - 端到端工作流（M1~M6 + 闭环迭代）。

用法（项目根目录下）：
    python -m agent.workflow <图片路径> [--instruction "调成青橙电影感"]
                             [--style teal_orange] [--intensity 0.7]
                             [--out-dir examples/output] [--report report.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 允许直接以脚本方式运行
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.grading_planner import clamp_params, plan_grading
from agent.intent_parser import parse_intent
from agent.scene_analyzer import analyze_scene
from agent.vision_protocol import load_vision_scene
from core import ai_enhancement, quality_evaluator
from core.console import emit_json
from core.image_loader import ImageLoadError, load_image, make_output_path, save_image
from core.image_validator import validate
from core.local_adjustment import protect_skin_tone
from core.traditional_grading import apply_traditional_grading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT, "config.json")


def load_config() -> dict:
    if os.path.isfile(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _default_out_dir() -> str:
    """默认输出目录：只写用户可写位置，绝不写进只读的 skill/安装目录。"""
    candidates = []
    env = os.environ.get("CINEMIND_OUT_DIR")
    if env:
        candidates.append(env)
    candidates.append(os.path.join(os.path.expanduser("~"), "Pictures", "CineMind"))
    candidates.append(os.path.join(os.path.expanduser("~"), "CineMind"))
    for cand in candidates:
        try:
            os.makedirs(cand, exist_ok=True)
        except OSError:
            continue
        if os.access(cand, os.W_OK):
            return cand
    import tempfile
    fallback = os.path.join(tempfile.gettempdir(), "cinemind_output")
    os.makedirs(fallback, exist_ok=True)
    return fallback


_CJK_FONT = None
_CJK_FONT_TRIED = False


def _cjk_font():
    """加载中文字体用于对比图标签；无可用字体时返回 None（回退英文）。"""
    global _CJK_FONT, _CJK_FONT_TRIED
    if _CJK_FONT_TRIED:
        return _CJK_FONT
    _CJK_FONT_TRIED = True
    for path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ):
        if os.path.isfile(path):
            try:
                _CJK_FONT = ImageFont.truetype(path, 22)
                break
            except OSError:
                continue
    return _CJK_FONT


def make_comparison(original: np.ndarray, graded: np.ndarray,
                    labels: tuple[str, str] = ("原图", "电影感调色")) -> np.ndarray:
    """生成左右对比图（带标题栏）。优先中文标签，无中文字体时回退英文。"""
    h, w = original.shape[:2]
    gap = np.full((h + 48, 8, 3), 0.12, np.float32)
    font = _cjk_font()
    if font is None:
        labels = ("Original", "Cinematic")

    def labeled(img, text):
        if font is not None:
            bar = Image.new("RGB", (w, 48), (30, 30, 30))
            ImageDraw.Draw(bar).text((16, 12), text, font=font, fill=(242, 242, 242))
            top = np.asarray(bar, np.float32) / 255.0
        else:
            bar8 = np.full((48, w, 3), 30, np.uint8)
            cv2.putText(bar8, text, (16, 33), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (242, 242, 242), 2, cv2.LINE_AA)
            top = bar8.astype(np.float32) / 255.0
        return np.vstack([top, img.astype(np.float32)])

    return np.hstack([labeled(original, labels[0]), gap,
                      labeled(graded, labels[1])]).astype(np.float32)


def run_pipeline(image_path: str, instruction: str | None = None,
                 style: str | None = None, intensity: float | None = None,
                 out_dir: str | None = None,
                 ai_mode: str = "auto",
                 scene_override: dict | None = None,
                 vision_scene: dict | str | None = None,
                 param_delta: dict | None = None,
                 param_set: dict | None = None,
                 base_params: dict | None = None,
                 base_intensity: float | None = None) -> dict:
    """执行完整 CineMind 流水线，返回处理报告。

    任何失败都不会覆盖原图；输出一律另存新文件。

    vision_scene: Agent 当前大模型观察图片后输出的场景语义 JSON。
                  可传 dict，或 JSON 字符串 / JSON 文件路径。
                  未提供时自动降级为内置启发式场景分析。
    param_delta:  相对增量（如 {"exposure": -0.2}），叠加到决策参数上。
    param_set:    绝对赋值（如 {"grain": 0.0}），直接覆盖，用于"归零"类反馈。
    base_params:  上轮实际执行参数，提供时跳过 M4 重新决策。
    base_intensity: 上轮参数的原始强度，用于 intensity 改变时正确重新缩放。
    """
    cfg = load_config()
    styles_dir = os.path.join(ROOT, cfg.get("styles_dir", "styles"))
    out_dir = out_dir or _default_out_dir()
    max_dim = cfg.get("pipeline", {}).get("max_dimension", 4096)
    max_iter = cfg.get("pipeline", {}).get("max_auto_iterations", 2)

    report: dict = {"input": os.path.abspath(image_path), "status": "failed",
                    "steps": []}

    # ---------- M1 输入与质量检测 ----------
    try:
        data = load_image(image_path, max_dimension=max_dim)
    except ImageLoadError as exc:
        report["error"] = str(exc)
        return report
    quality = validate(data)
    if not quality["valid"]:
        report["error"] = quality.get("reason", "输入校验未通过")
        return report
    report["steps"].append("M1_validate")
    report["quality_input"] = quality

    original = data["image"]
    alpha = data.get("alpha")

    # 已具电影感检测：仅提示，不阻断（兑现"不重复强度处理"的承诺）
    cinematic_check = quality_evaluator.detect_existing_cinematic(original)
    report["cinematic_check"] = cinematic_check
    if cinematic_check["already_cinematic"]:
        report["warning"] = (
            "输入已具明显电影感（" + "；".join(cinematic_check["reasons"])
            + "），再次强处理可能过重；如需减弱请用 --intensity 0.45")

    # ---------- M2 意图解析 + 场景理解 ----------
    intent = parse_intent(instruction)
    if style:
        intent["style"] = style
    if intensity is not None:
        intent["intensity"] = max(0.0, min(1.0, intensity))
    if intent["out_of_scope"]:
        report["error"] = intent["out_of_scope_reason"]
        report["hint"] = "CineMind 仅做像素级色彩/影调调整，不生成新内容。"
        return report
    report["intent"] = intent

    # 解析 Agent 视觉语义（显式传入但格式错误 -> 明确失败，不静默降级）
    if vision_scene is not None and isinstance(vision_scene, str):
        try:
            vision_scene = load_vision_scene(vision_scene)
        except (ValueError, FileNotFoundError) as exc:
            report["error"] = f"Agent 场景 JSON 解析失败: {exc}"
            return report
    effective_vision = vision_scene if vision_scene is not None else scene_override

    scene = analyze_scene(original, quality, intent,
                          vision_scene=effective_vision)
    report["steps"].append("M2_scene_understanding")
    report["scene"] = scene
    report["scene_source"] = scene.get("_source", {}).get("semantic", "heuristic")

    # ---------- M4 调色策略决策 ----------
    plan = plan_grading(scene, intent, styles_dir, quality,
                        limits=cfg.get("param_limits"),
                        default_style=cfg.get("default_style", "teal_orange"))
    report["steps"].append("M4_plan")
    report["plan"] = plan
    id_mismatch = (plan.get("style_config") or {}).get("_id_mismatch")
    if id_mismatch:
        report["warnings"] = report.get("warnings", []) + [id_mismatch]

    params = dict(base_params) if base_params else dict(plan["traditional_pipeline"])
    if base_params:
        params = clamp_params(params, limits=cfg.get("param_limits"))
        report["steps"].append("M4_base_params_restored")

        # base 参数已按上轮 intensity 缩放过。只有当本轮【显式】给出新强度时才重缩放；
        # 若 intensity is None（如链式 refine 只给 delta/没提强度），沿用 base_intensity，
        # 否则 parse_intent(None) 的默认 0.85 会把上一轮的 0.45 重置掉（链式 refine P0）。
        if intensity is not None:
            new_intensity = max(0.0, min(1.0, intensity))
            i0 = base_intensity if base_intensity is not None \
                 else plan["decision_trace"].get("intensity", 0.85)
            if i0 and abs(new_intensity - i0) > 1e-6 and i0 > 1e-6:
                ratio = new_intensity / i0
                neutral = {"exposure": 0.0, "contrast": 1.0, "saturation": 1.0,
                           "temperature": 0.0, "vignette": 0.0, "grain": 0.0, "fade": 0.0}
                for key, base_val in neutral.items():
                    if key in params and isinstance(params[key], (int, float)):
                        params[key] = base_val + (params[key] - base_val) * ratio
                for key in ("shadow_tint", "highlight_tint"):
                    if key in params:
                        params[key] = [round(v * ratio, 4) for v in params[key]]
                params["intensity"] = new_intensity
                report["steps"].append(f"M4_intensity_rescaled_{i0:.2f}to{new_intensity:.2f}")
        elif base_intensity is not None:
            # 没提强度：显式沿用上轮强度，避免被 parse_intent 默认值重置
            params["intensity"] = base_intensity
            report["steps"].append(f"M4_intensity_inherited_{base_intensity:.2f}")
        params = clamp_params(params, limits=cfg.get("param_limits"))
    protect_skin = plan["constraints"]["preserve_skin_tone"]

    # 反馈微调：先绝对赋值（set），再相对增量（delta），最后统一限幅
    applied_ops: dict = {}
    if param_set:
        for key, value in param_set.items():
            if key in params:
                params[key] = value
                applied_ops[key] = value
    if param_delta:
        for key, value in param_delta.items():
            if key in params and isinstance(params[key], (int, float)) \
                    and isinstance(value, (int, float)):
                params[key] = params[key] + value
                applied_ops[key] = round(float(params[key]), 4)
    if applied_ops:
        params = clamp_params(params, limits=cfg.get("param_limits"))
        report["param_delta_applied"] = applied_ops
        report["steps"].append("M4_refine_ops")

    # 报告参数 = 实际执行参数（保证报告与执行一致，且可作为下一轮 base 回读）
    params = clamp_params(params, limits=cfg.get("param_limits"))
    report["plan"]["traditional_pipeline"] = dict(params)
    report["applied_params"] = dict(params)       # 显式记录实际执行参数
    report["applied_intensity"] = params.get("intensity", intent.get("intensity", 0.7))

    # ---------- M5 混合图像处理 ----------
    ai_cfg = cfg.get("ai_enhancement", {})
    enhanced, ai_steps = ai_enhancement.route_enhancements(
        original, quality, mode=ai_mode if ai_mode != "auto" else
        ("auto" if plan["ai_pipeline"]["enabled"] else "off"),
        low_light_threshold=ai_cfg.get("low_light_luminance_threshold", 0.22),
        noise_threshold=ai_cfg.get("noise_threshold", 0.02))
    report["ai_enhancements"] = ai_steps

    graded = enhanced
    iterations = 0
    evaluation: dict = {}
    evaluation_history: list[dict] = []
    while True:
        iterations += 1
        graded, steps = apply_traditional_grading(enhanced, params)
        if protect_skin:
            graded, skin_info = protect_skin_tone(
                original, graded, keep=params.get("skin_keep", 0.4))
            report["skin_protection"] = skin_info
        report["grading_steps"] = steps

        # ---------- M6 质量评估（闭环） ----------
        evaluation = quality_evaluator.evaluate(original, graded,
                                                protect_skin, params)
        report["evaluation"] = evaluation
        # 保留每一轮评估，闭环过程可追溯（首轮 issues 不再被覆盖）
        evaluation_history.append({
            "iteration": iterations,
            "issues": list(evaluation.get("issues", [])),
            "need_retry": evaluation.get("need_retry"),
            "metrics": evaluation.get("detail", {}),
            "params_used": {k: v for k, v in params.items()
                            if isinstance(v, (int, float, list))},
        })
        if not evaluation["need_retry"] or iterations >= max_iter:
            break
        # 修正建议同样要经过限幅，防止越界参数进入下一轮
        params = clamp_params(evaluation["suggested_params"],
                              limits=cfg.get("param_limits"))
        report["steps"].append(f"M6_retry_{iterations}")

    report["iterations"] = iterations
    report["evaluation_history"] = evaluation_history
    # M6 闭环可能改过 params，循环结束后再次同步，确保报告=最后一次实际执行
    if params != report["plan"]["traditional_pipeline"]:
        report["plan"]["traditional_pipeline"] = dict(params)
        report["applied_params"] = dict(params)
        report["applied_intensity"] = params.get("intensity", intent.get("intensity", 0.7))

    # ---------- 输出（原图永不覆盖） ----------
    out_fmt = cfg.get("pipeline", {}).get("output_format", "jpg")
    if alpha is not None:
        out_fmt = "png"  # 含透明通道时必须用 png，保留 alpha
    out_path = make_output_path(image_path, out_dir, plan["style"], out_fmt)
    out_path = save_image(graded, out_path, alpha=alpha,
                          quality=cfg.get("pipeline", {}).get("output_quality", 95))

    cmp_path = os.path.splitext(out_path)[0] + "_compare.png"
    save_image(make_comparison(original, graded), cmp_path)

    report["status"] = "success"
    report["result_image"] = out_path
    report["comparison_image"] = cmp_path
    if alpha is not None:
        report["alpha_preserved"] = True
        report["note"] = "原图含透明通道，已输出 PNG 以保留 alpha"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="cinemind",
        description="CineMind - AI 电影感智能调色（保留原图内容，像素级调色）")
    parser.add_argument("image", help="输入图片路径")
    parser.add_argument("--instruction", "-i", default=None,
                        help="自然语言需求，如：调成青橙电影感，肤色不要变")
    parser.add_argument("--style", "-s", default=None,
                        choices=["teal_orange", "moody", "vintage", "cool_blue"],
                        help="直接指定电影风格")
    parser.add_argument("--intensity", "-t", type=float, default=None,
                        help="调色强度 0~1（如 0.7）")
    parser.add_argument("--out-dir", "-o", default=None, help="输出目录")
    parser.add_argument("--ai", dest="ai_mode", default="auto",
                        choices=["auto", "off", "force"], help="AI 增强模式")
    parser.add_argument("--report", "-r", default=None, help="报告 JSON 输出路径")
    parser.add_argument("--scene-json", default=None,
                        help=("Agent 视觉场景语义 JSON：可传 JSON 字符串或 .json 文件路径。"
                              "由当前 Agent 大模型观察图片后按 references/vision_protocol.md 输出。"
                              "不传则使用内置启发式分析。"))
    args = parser.parse_args()

    report = run_pipeline(args.image, instruction=args.instruction,
                          style=args.style, intensity=args.intensity,
                          out_dir=args.out_dir, ai_mode=args.ai_mode,
                          vision_scene=args.scene_json)

    text = emit_json(report)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            f.write(text)

    if report["status"] != "success":
        sys.exit(1)


if __name__ == "__main__":
    main()
