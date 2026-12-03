"""CineMind M5 Step2 - AI 条件增强引擎（按需触发，可插拔）。

设计原则：
- AI 模型不是全量流水线，只在检测结果满足条件时调用。
- torch 或模型权重不可用时，自动降级为传统算法兜底（CLAHE / NlMeans），
  保证 Skill 在任何环境可运行；降级会在报告中明确标注。
- 已正常曝光的照片禁止再做低照度增强（防过曝、防色彩失真）。
"""
from __future__ import annotations

import cv2
import numpy as np

from .image_validator import luminance

try:  # 可选依赖
    import torch  # noqa: F401
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


def enhance_low_light(image: np.ndarray, strength: float = 1.0) -> tuple[np.ndarray, str]:
    """低照度增强。

    优先：Zero-DCE++（需 models/zero_dce 权重 + torch）。
    兜底：LAB 空间 CLAHE + 伽马提升（确定性的传统增强）。
    """
    if TORCH_AVAILABLE:
        # TODO: 接入 Zero-DCE++ 权重后替换此分支，接口保持不变
        pass

    lab = cv2.cvtColor(np.clip(image, 0, 1), cv2.COLOR_RGB2LAB)
    l_chan = lab[..., 0]
    clahe = cv2.createCLAHE(clipLimit=2.0 * strength, tileGridSize=(8, 8))
    l8 = clahe.apply((l_chan * 255).astype(np.uint8)).astype(np.float32) / 255.0
    # 伽马轻提升暗部
    gamma = max(0.6, 1.0 - 0.25 * strength)
    lab[..., 0] = np.clip((l8 ** gamma), 0.0, 1.0)
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.clip(out, 0, 1), "low_light_enhance(fallback:CLAHE+gamma)"


def denoise(image: np.ndarray, strength: float = 7.0) -> tuple[np.ndarray, str]:
    """图像去噪。

    优先：Restormer（需 torch）。兜底：OpenCV 快速非局部均值去噪。
    """
    if TORCH_AVAILABLE:
        # TODO: 接入 Restormer 权重后替换此分支
        pass
    img8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    out8 = cv2.fastNlMeansDenoisingColored(img8, None, h=strength,
                                           hColor=strength,
                                           templateWindowSize=7,
                                           searchWindowSize=21)
    return out8.astype(np.float32) / 255.0, "denoise(fallback:NLMeans)"


def route_enhancements(image: np.ndarray, quality_report: dict,
                       mode: str = "auto",
                       low_light_threshold: float = 0.22,
                       noise_threshold: float = 0.02) -> tuple[np.ndarray, list[str]]:
    """条件路由：根据 M1 检测报告决定调用哪些增强。

    mode: "auto" | "off" | "force"
    """
    applied: list[str] = []
    if mode == "off":
        return image, applied

    img = image
    metrics = quality_report.get("metrics", {})
    exposure = quality_report.get("exposure_status", "normal")

    # 规则 1：已正常曝光禁止低照度增强（防过曝）
    need_low_light = (
        exposure == "low_light"
        and metrics.get("mean_luminance", 1.0) < low_light_threshold
    )
    # 规则 2：噪声明显先降噪
    need_denoise = metrics.get("noise_estimate", 0.0) > noise_threshold

    if mode == "force":
        need_low_light = True

    if need_denoise:
        img, tag = denoise(img)
        applied.append(tag)
    if need_low_light:
        img, tag = enhance_low_light(img)
        applied.append(tag)

    return img, applied
