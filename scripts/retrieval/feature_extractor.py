"""CineMind M3 - 参考图色彩特征提取。

从风格参考图中提取可计算的色彩特征（不依赖网络检索，本地参考库优先）。
"""
from __future__ import annotations

import cv2
import numpy as np

from core.image_validator import luminance


def extract_features(image: np.ndarray) -> dict:
    """提取风格特征（float32 RGB [0,1]）。"""
    img = np.clip(image, 0, 1)
    lum = luminance(img)

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    mean_lab = lab.reshape(-1, 3).mean(axis=0).round(2).tolist()

    shadow_region = img[lum < 0.25]
    highlight_region = img[lum > 0.75]
    shadow_color = (shadow_region.mean(axis=0).round(4).tolist()
                    if len(shadow_region) else [0, 0, 0])
    highlight_color = (highlight_region.mean(axis=0).round(4).tolist()
                       if len(highlight_region) else [0, 0, 0])

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    sat_hist = np.histogram(hsv[..., 1], bins=8, range=(0, 1),
                            density=True)[0].round(4).tolist()
    lum_hist = np.histogram(lum, bins=8, range=(0, 1),
                            density=True)[0].round(4).tolist()

    contrast = round(float(lum.std()), 4)

    return {
        "mean_lab": mean_lab,
        "shadow_color": shadow_color,
        "highlight_color": highlight_color,
        "saturation_histogram": sat_hist,
        "luminance_histogram": lum_hist,
        "contrast": contrast,
    }


def feature_vector(features: dict) -> np.ndarray:
    """将特征字典展平为向量，供相似度计算。"""
    return np.array(
        features["mean_lab"]
        + features["shadow_color"]
        + features["highlight_color"]
        + features["saturation_histogram"]
        + features["luminance_histogram"]
        + [features["contrast"]],
        dtype=np.float32,
    )
