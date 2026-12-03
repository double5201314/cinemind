"""CineMind M6 - 质量评估与闭环优化建议。

三层检测：技术质量 / 视觉质量 / 用户偏好（用户偏好在 refine 阶段处理）。
评估结果包含 issues 与参数修正建议，供闭环迭代使用。
"""
from __future__ import annotations

import numpy as np

from .image_validator import compute_metrics, luminance
from .local_adjustment import skin_mask


def detect_existing_cinematic(image: np.ndarray) -> dict:
    """检测输入是否"已具明显电影感"（重暗角 / 强分离色调 / 高对比低饱和）。

    兑现 safety.md 的承诺：已具电影感的图不重复强度处理。本函数只做提示，
    不阻断流程——调用方可根据结果降低强度或提示用户。
    """
    import cv2

    img = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    h, w = img.shape[:2]
    lum = luminance(img)
    reasons: list[str] = []

    # 1) 暗角强度：四角均值 / 中心均值
    ch, cw = max(1, h // 6), max(1, w // 6)
    cy, cx = h // 2, w // 2
    center = float(lum[cy - ch:cy + ch, cx - cw:cx + cw].mean())
    corners = float(np.mean([
        lum[:ch, :cw].mean(), lum[:ch, -cw:].mean(),
        lum[-ch:, :cw].mean(), lum[-ch:, -cw:].mean()]))
    vignette_ratio = corners / max(1e-6, center)

    # 2) 分离色调：暗部与亮部的冷暖差（R-B）
    rb = img[..., 0] - img[..., 2]
    p20, p80 = np.percentile(lum, 20), np.percentile(lum, 80)
    dark, bright = lum <= p20, lum >= p80
    split = float(abs(rb[dark].mean() - rb[bright].mean())) \
        if dark.any() and bright.any() else 0.0

    # 3) 对比度与饱和度
    contrast = float(np.percentile(lum, 95) - np.percentile(lum, 5))
    sat = float(cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 1].mean())

    score = 0
    # 判据基于实测：人工调色成片普遍"加暗角 + 降饱和"，而自然原图最多命中单项。
    # 实测样本（原图/成片）：
    #   原图 lakeside(暗角1.02,S.34) landscape(1.01,.55) night(.50,.54) portrait(1.25,.24)
    #   成片 moody1.0(.85,S.21) teal0.6(.90,.29) cool_blue(.91,.32)
    if vignette_ratio < 0.92:
        score += 1
        reasons.append(f"存在暗角(角/中={vignette_ratio:.2f})")
    if sat < 0.30:
        score += 1
        reasons.append(f"低饱和(S={sat:.2f})")
    if split > 0.10:
        score += 1
        reasons.append(f"强分离色调(ΔR-B={split:.3f})")

    # 必须存在暗角（人工调色的可靠标志），否则自然低饱和图（如夜景）会误判
    already = score >= 2 and vignette_ratio < 0.92

    return {
        "already_cinematic": already,
        "score": score,
        "reasons": reasons,
        "metrics": {
            "vignette_ratio": round(vignette_ratio, 3),
            "split_tone": round(split, 4),
            "contrast": round(contrast, 3),
            "saturation": round(sat, 3),
        },
    }


def technical_check(image: np.ndarray) -> list[str]:
    """第一层：技术质量检测。"""
    issues = []
    if np.isnan(image).any() or np.isinf(image).any():
        issues.append("critical:nan_or_inf")
    if image.min() < -1e-3 or image.max() > 1.0 + 1e-3:
        issues.append("warning:pixel_out_of_range")
    lum = luminance(np.clip(image, 0, 1))
    if float((lum < 0.005).mean()) > 0.85:
        issues.append("critical:nearly_all_black")
    if float((lum > 0.995).mean()) > 0.85:
        issues.append("critical:nearly_all_white")
    return issues


def visual_check(original: np.ndarray, graded: np.ndarray,
                 protect_skin: bool) -> tuple[list[str], dict]:
    """第二层：视觉质量检测（过曝、偏色、肤色漂移、细节丢失）。"""
    issues: list[str] = []
    detail: dict = {}

    m0 = compute_metrics(np.clip(original, 0, 1))
    m1 = compute_metrics(np.clip(graded, 0, 1))

    if m1["clip_highlight_ratio"] > m0["clip_highlight_ratio"] + 0.05:
        issues.append("highlight_clipping_increased")
    if m1["clip_shadow_ratio"] > m0["clip_shadow_ratio"] + 0.10:
        issues.append("shadow_detail_lost")
    # 过饱和判定：
    # 1) 低饱和原图（灰片/雾天，m0.sat<0.28）被大胆提饱和属于风格意图，不做自我修正；
    # 2) 绝对饱和需超过地板 0.45，避免 m0≈0 时"任何上色"都触发（旧 bug）。
    if (m0["saturation_mean"] > 0.28
            and m1["saturation_mean"] > max(0.45, m0["saturation_mean"] * 1.5 + 0.05)):
        issues.append("over_saturated")

    if protect_skin:
        smask = skin_mask(original)
        if smask.mean() > 0.01:
            m3 = smask > 0.5
            if m3.any():
                lab0 = _mean_lab(original, m3)
                lab1 = _mean_lab(graded, m3)
                drift = float(np.linalg.norm(lab1[1:] - lab0[1:]))  # a/b 通道色差
                detail["skin_drift_ab"] = round(drift, 2)
                if drift > 18.0:
                    issues.append("skin_tone_drift")

    detail["metrics_before"] = m0
    detail["metrics_after"] = m1
    return issues, detail


def _mean_lab(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    import cv2
    lab = cv2.cvtColor(np.clip(image, 0, 1), cv2.COLOR_RGB2LAB)
    return lab[mask].mean(axis=0)


def suggest_fixes(issues: list[str], params: dict) -> dict:
    """根据问题生成参数修正建议（闭环：M6 -> M4）。"""
    fix = dict(params)
    for issue in issues:
        if issue == "highlight_clipping_increased":
            fix["exposure"] = round(fix.get("exposure", 0.0) - 0.15, 3)
            fix["highlight_rolloff"] = min(1.0, fix.get("highlight_rolloff", 0.0) + 0.15)
        elif issue == "shadow_detail_lost":
            fix["exposure"] = round(fix.get("exposure", 0.0) + 0.10, 3)
            st = list(fix.get("shadow_tint", [0, 0, 0]))
            fix["shadow_tint"] = [round(s * 0.8, 4) for s in st]
        elif issue == "over_saturated":
            fix["saturation"] = round(max(0.5, fix.get("saturation", 1.0) - 0.12), 3)
        elif issue == "skin_tone_drift":
            fix["preserve_skin_tone"] = True
            fix["skin_keep"] = min(0.85, fix.get("skin_keep", 0.6) + 0.15)
    return fix


def evaluate(original: np.ndarray, graded: np.ndarray,
             protect_skin: bool, params: dict) -> dict:
    """完整评估：返回报告 + 是否需要重处理 + 修正参数。"""
    original = np.asarray(original, dtype=np.float32)
    graded = np.asarray(graded, dtype=np.float32)
    tech = technical_check(graded)
    visual, detail = visual_check(original, graded, protect_skin)
    all_issues = tech + visual

    critical = [i for i in all_issues if i.startswith("critical:")]
    need_retry = bool(critical) or any(
        i in ("highlight_clipping_increased", "over_saturated", "skin_tone_drift")
        for i in all_issues)

    return {
        "passed": not critical,
        "issues": all_issues,
        "detail": detail,
        "need_retry": need_retry,
        "suggested_params": suggest_fixes(all_issues, params) if need_retry else None,
    }
