"""CineMind M5 Step4 - 局部区域调整与主体保护。

第一版使用 HSV 肤色检测 + Haar 人脸检测生成 Mask；
后续可替换为 SAM 2 / BiRefNet 语义分割（接口不变）。
"""
from __future__ import annotations

import cv2
import numpy as np


def skin_mask(image: np.ndarray) -> np.ndarray:
    """基于 HSV 的肤色区域 Mask，返回 float32 [0,1] (H,W)。

    注意：单纯 RGB/HSV 阈值可能把木头、墙壁等暖色误判为肤色，
    因此结合人脸检测提升置信度；无人脸时降低 Mask 权重。
    """
    hsv = cv2.cvtColor(np.clip(image, 0, 1), cv2.COLOR_RGB2HSV)  # H 0-360
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (((h <= 50.0) | (h >= 330.0))
            & (s >= 0.15) & (s <= 0.90)
            & (v >= 0.20)).astype(np.float32)

    # 形态学清理 + 高斯柔化边缘
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.GaussianBlur(mask, (15, 15), 0)
    return np.clip(mask, 0.0, 1.0)


def detect_faces(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Haar 人脸检测，返回 [(x, y, w, h), ...]。检测失败返回空列表。"""
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        gray = (np.clip(image, 0, 1)[..., :3].mean(axis=2) * 255).astype(np.uint8)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                         minSize=(48, 48))
        return [tuple(map(int, f)) for f in faces]
    except Exception:
        return []


def face_mask(image: np.ndarray, faces: list) -> np.ndarray:
    """由人脸框生成柔化 Mask（含轻微外扩，覆盖面部与颈部肤色区）。"""
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.float32)
    for (x, y, fw, fh) in faces:
        pad_x, pad_y = int(fw * 0.25), int(fh * 0.45)
        x0, y0 = max(0, x - pad_x), max(0, y - int(fh * 0.15))
        x1, y1 = min(w, x + fw + pad_x), min(h, y + fh + pad_y)
        mask[y0:y1, x0:x1] = 1.0
    if mask.any():
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(h, w) / 60.0)
    return np.clip(mask, 0.0, 1.0)


def protect_skin_tone(original: np.ndarray, graded: np.ndarray,
                      keep: float = 0.4) -> tuple[np.ndarray, dict]:
    """肤色保护：在肤色/人脸区域将调色结果向原图回拉。

    keep: 原图肤色保留比例 [0,1]。0.4 兼顾风格可见与肤色自然。
    返回 (结果图, 保护信息)。
    """
    smask = skin_mask(original)
    faces = detect_faces(original)
    info = {"faces_detected": len(faces),
            "skin_ratio": round(float(smask.mean()), 4)}
    if faces:
        fmask = face_mask(original, faces)
        mask = np.maximum(smask * 0.6, fmask)  # 人脸区域权重更高
        info["mode"] = "face+skin"
    else:
        mask = smask * 0.7  # 无人脸时保守处理，避免误伤暖色物体
        info["mode"] = "skin_only"

    if mask.max() <= 0:
        info["mode"] = "none"
        return graded, info

    m = mask[..., None] * keep
    out = graded * (1.0 - m) + original * m
    info["keep"] = keep
    return np.clip(out, 0.0, 1.0), info
