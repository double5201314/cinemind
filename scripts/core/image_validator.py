"""CineMind M1 - 图像质量检测。

提取基础图像指标：亮度、直方图裁剪、饱和度、偏色、清晰度、噪声。
注意：平均亮度不能单独判定异常（夜景平均亮度低是合理的）。
"""
from __future__ import annotations

import cv2
import numpy as np


def luminance(image: np.ndarray) -> np.ndarray:
    """float32 RGB [0,1] -> 感知亮度 (H,W)。"""
    image = np.asarray(image, dtype=np.float32)
    return (0.2126 * image[..., 0] + 0.7152 * image[..., 1]
            + 0.0722 * image[..., 2]).astype(np.float32)


def compute_metrics(image: np.ndarray) -> dict:
    """计算图像质量指标。"""
    image = np.ascontiguousarray(image, dtype=np.float32)
    lum = luminance(image)
    mean_lum = float(lum.mean())

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)  # float: H 0-360, S/V 0-1
    sat_mean = float(hsv[..., 1].mean())

    # 高光/阴影裁剪比例
    clip_high = float((lum > 0.98).mean())
    clip_low = float((lum < 0.02).mean())

    # 整体偏色（R-B 均值差）
    color_cast_rb = float(image[..., 0].mean() - image[..., 2].mean())

    # 清晰度（Laplacian 方差）
    lap_var = float(cv2.Laplacian(lum, cv2.CV_32F).var())

    # 噪声估计（中值滤波残差）
    med = cv2.medianBlur(lum, 3)
    noise = float(np.abs(lum - med).mean())

    return {
        "mean_luminance": round(mean_lum, 4),
        "saturation_mean": round(sat_mean, 4),
        "clip_highlight_ratio": round(clip_high, 4),
        "clip_shadow_ratio": round(clip_low, 4),
        "color_cast_rb": round(color_cast_rb, 4),
        "laplacian_variance": round(lap_var, 2),
        "noise_estimate": round(noise, 4),
    }


def assess_exposure(metrics: dict, scene_hint: str | None = None) -> str:
    """综合亮度与裁剪判断曝光状态。夜景低亮度属正常，不判欠曝。"""
    lum = metrics["mean_luminance"]
    if metrics["clip_highlight_ratio"] > 0.20:
        return "severely_overexposed"
    if metrics["clip_shadow_ratio"] > 0.60 and scene_hint not in ("night",):
        return "severely_underexposed"
    if lum > 0.75:
        return "overexposed" if metrics["clip_highlight_ratio"] > 0.05 else "high_key"
    if lum < 0.22:
        return "low_light"  # 可能是夜景，交由场景理解判定
    return "normal"


def validate(image_data: dict) -> dict:
    """完整输入校验，返回质量检测报告。"""
    image = image_data["image"]
    warnings: list[str] = []

    if image.size == 0:
        return {"valid": False, "reason": "图片内容为空", "warnings": warnings}

    metrics = compute_metrics(image)

    # 全黑 / 全白
    if metrics["mean_luminance"] < 0.01 and metrics["clip_shadow_ratio"] > 0.99:
        return {"valid": False, "reason": "图片几乎全黑，无法调色", "warnings": warnings}
    if metrics["mean_luminance"] > 0.99 and metrics["clip_highlight_ratio"] > 0.99:
        return {"valid": False, "reason": "图片几乎全白，无法调色", "warnings": warnings}

    exposure = assess_exposure(metrics)
    if exposure.startswith("severely"):
        warnings.append(f"检测到{('严重过曝' if 'over' in exposure else '严重欠曝')}，"
                        "将降低处理强度")
    if metrics["laplacian_variance"] < 20:
        warnings.append("图片可能模糊，建议降低胶片颗粒等强度")
    if metrics["noise_estimate"] > 0.02:
        warnings.append("检测到明显噪声，建议先降噪再调色")
    if image_data.get("resized"):
        warnings.append(f"图片超过尺寸上限，已缩放至 "
                        f"{image_data['width']}x{image_data['height']}")

    return {
        "valid": True,
        "format": image_data["format"],
        "width": image_data["width"],
        "height": image_data["height"],
        "has_alpha": image_data.get("alpha") is not None,
        "icc_applied": bool(image_data.get("icc_applied", False)),
        "exposure_status": exposure,
        "metrics": metrics,
        "warnings": warnings,
    }
