"""CineMind M5 - 传统图像处理引擎（默认执行，确定性、可复现）。

全程 float32 RGB [0,1] 计算，避免多次 uint8 量化损失色彩精度。
所有操作都是纯函数：输入图像 + 参数，返回新图像。
"""
from __future__ import annotations

import cv2
import numpy as np

from .image_validator import luminance


def adjust_exposure(image: np.ndarray, ev: float) -> np.ndarray:
    """曝光调整（EV 档）。"""
    if abs(ev) < 1e-6:
        return image
    return image * float(2.0 ** ev)


def adjust_contrast(image: np.ndarray, contrast: float) -> np.ndarray:
    """围绕中灰的对比度调整。"""
    if abs(contrast - 1.0) < 1e-6:
        return image
    return (image - 0.5) * contrast + 0.5


def adjust_saturation(image: np.ndarray, saturation: float) -> np.ndarray:
    """HSV 空间饱和度缩放。"""
    if abs(saturation - 1.0) < 1e-6:
        return image
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0.0, 1.0)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def _cool_hue_guard(image: np.ndarray, strength: float = 0.97) -> np.ndarray:
    """计算每个像素的"冷色/中性保护权重"（0~1，2D）。

    用于暖色处理（色温 +R-B、暖高光 tint）时保护天空/白云/浅灰的色相，
    避免被染成薄荷绿/黄绿。判据在 RGB 层做，不依赖 HSV 饱和度阈值，
    因此覆盖"亮而低饱和"的天空（S 仅 0.1~0.3，雾霾天最常见）：

    - cold:    蓝优势 B-R，冷色像素_protect
    - light:   高亮度（天空/浅灰）
    - neutral: 中性度（白云/灰阶）
    冷色，或高亮且（中性/偏冷）→ 高保护权重。
    """
    clipped = np.clip(image, 0, 1)
    R, G, B = clipped[..., 0], clipped[..., 1], clipped[..., 2]
    cl = lambda x: np.clip(x, 0.0, 1.0)
    cold = cl((B - R) / 0.18)
    vmax = np.maximum(np.maximum(R, G), B)
    light = cl((vmax - 0.50) / 0.25)
    neutral = cl(1.0 - np.abs(B - R) / 0.12)
    guard = cl(np.maximum(cold, light * np.maximum(neutral, cold)) * strength)
    return guard  # (H,W)，与 image[...,0] 同维


def adjust_temperature(image: np.ndarray, temperature: float,
                       preserve_hue: bool = True) -> np.ndarray:
    """色温调整：正值偏暖（+R -B），负值偏冷（-R +B）。范围约 [-20, 20]。

    preserve_hue: 色相保护。暖色温会削减 B 通道，把蓝天/浅灰天空拉向青绿/黄绿
        （如色相 188°→81°）。开启后，基于"蓝优势 + 亮度 + 中性度"连续判定保护权重，
        覆盖低饱和天空（S 仅 0.1~0.3，正是雾霾天最常见区间）与浅灰白云；
        暖色主体（肤色、暖墙）不受影响。
    """
    if abs(temperature) < 1e-6:
        return image
    t = np.clip(temperature / 60.0, -0.35, 0.35)
    out = image.copy()
    if preserve_hue and t > 0:  # 暖色温才需要保护蓝色
        effective_t = t * (1.0 - _cool_hue_guard(image))
        out[..., 0] = image[..., 0] * (1.0 + effective_t)
        out[..., 2] = image[..., 2] * (1.0 - effective_t)
    else:
        out[..., 0] = image[..., 0] * (1.0 + t)
        out[..., 2] = image[..., 2] * (1.0 - t)
    return out


def split_tone(image: np.ndarray, shadow_tint, highlight_tint,
               strength: float = 1.0, preserve_hue: bool = True) -> np.ndarray:
    """分离色调：阴影区与高光区独立色彩分级（电影感核心）。

    shadow_tint / highlight_tint: [R, G, B] 偏移量，建议每项 |v| <= 0.2。
    权重带覆盖中间调（大多数真实像素落在中间调），保证效果可见。

    preserve_hue: 色相保护。青橙风格的高光 tint 是暖橙色（R>B），
        若直接加到高亮的蓝天上会把蓝色染成薄荷绿/黄绿。开启后，
        复用与色温一致的"蓝优势+亮度+中性度"判据（_cool_hue_guard），
        对冷色或亮而低饱和的天空、浅灰白云减弱暖 tint 注入；
        中性/暖色高光照常染色，电影感不受影响。
    """
    if strength <= 0:
        return image
    lum = luminance(np.clip(image, 0.0, 1.0))[..., None]
    # 加宽线性权重带：阴影覆盖 0~0.72，高光覆盖 0.28~1，
    # 中间调获得 20%~50% 的部分权重，保证真实照片中间调也有明显分级
    shadow_w = np.clip(1.0 - lum / 0.72, 0.0, 1.0)
    high_w = np.clip((lum - 0.28) / 0.72, 0.0, 1.0)
    st = np.asarray(shadow_tint, dtype=np.float32).reshape(1, 1, 3)
    ht = np.asarray(highlight_tint, dtype=np.float32).reshape(1, 1, 3)

    # 权重统一用 2D (H,W) 计算，最后升维与 3 通道 tint 相乘
    shadow_w = shadow_w[..., 0]
    high_w = high_w[..., 0]

    if preserve_hue:
        cool_guard = _cool_hue_guard(image)  # (H,W)：冷色/中性保护权重
        # 暖色高光 tint：对冷色/亮低饱和天空减弱注入（覆盖 S=0.1~0.3）
        warm_high = float(ht[0, 0, 0] - ht[0, 0, 2])
        if warm_high > 0:
            high_w = high_w * (1.0 - 0.99 * cool_guard)  # 2D (H,W)
        # 冷色阴影 tint：对偏暖且高饱和的像素减弱注入（对称保护）
        cool_shadow = float(st[0, 0, 2] - st[0, 0, 0])
        if cool_shadow > 0:
            clipped = np.clip(image, 0.0, 1.0)
            warm = np.clip((clipped[..., 0] - clipped[..., 2]) / 0.15, 0.0, 1.0)
            saturated = np.clip((cv2.cvtColor(clipped, cv2.COLOR_RGB2HSV)[..., 1] - 0.20) / 0.35, 0.0, 1.0)
            guard = np.clip(1.0 - 0.92 * warm * saturated, 0.08, 1.0)
            shadow_w = shadow_w * guard  # 2D (H,W)

    return image + strength * (shadow_w[..., None] * st + high_w[..., None] * ht)


def highlight_rolloff(image: np.ndarray, amount: float) -> np.ndarray:
    """高光柔化：压缩接近纯白的高光，保留细节。amount in [0,1]。"""
    if amount <= 0:
        return image
    out = image.copy()
    over = np.clip(image - 0.85, 0.0, None)
    out = image - over * amount * 0.6
    return out


def adjust_fade(image: np.ndarray, fade: float) -> np.ndarray:
    """胶片褪色：抬升黑点、柔化白点。fade in [0, 0.5]。"""
    if fade <= 0:
        return image
    return image * (1.0 - fade * 0.6) + fade * 0.10


def apply_vignette(image: np.ndarray, vignette: float) -> np.ndarray:
    """暗角。vignette in [0, 1]。"""
    if vignette <= 0:
        return image
    h, w = image.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2.0, h / 2.0
    d = np.sqrt(((x - cx) / cx) ** 2 + ((y - cy) / cy) ** 2) / np.sqrt(2.0)
    mask = 1.0 - vignette * np.clip(d - 0.28, 0.0, 1.0) ** 1.4
    return image * mask[..., None]


def apply_grain(image: np.ndarray, grain: float,
                seed: int | None = 42) -> np.ndarray:
    """胶片颗粒：暗部颗粒更明显（接近真实胶片）。grain in [0, 0.3]。"""
    if grain <= 0:
        return image
    rng = np.random.default_rng(seed)
    lum = luminance(np.clip(image, 0.0, 1.0))[..., None]
    noise2d = rng.normal(0.0, 1.0, image.shape[:2]).astype(np.float32)
    # 轻微模糊让颗粒更自然（在 2D 上 blur，避免 cv2 对 (H,W,1) 产生广播异常）
    noise2d = cv2.GaussianBlur(noise2d, (3, 3), 0)
    noise = noise2d[..., None]
    return image + noise * grain * 0.35 * (1.0 - lum * 0.7)


def apply_traditional_grading(image: np.ndarray, params: dict,
                              preserve_hue: bool = True) -> tuple[np.ndarray, list[str]]:
    """按固定顺序执行传统调色流水线。返回 (结果图, 执行步骤列表)。

    preserve_hue: 分离色调时保护高饱和冷色像素（如蓝天）的色相，默认开启。
    """
    steps: list[str] = []
    img = image.astype(np.float32)

    img = adjust_exposure(img, params.get("exposure", 0.0));           steps.append("exposure")
    img = adjust_temperature(img, params.get("temperature", 0.0),
                             preserve_hue=params.get("preserve_hue", preserve_hue)); steps.append("white_balance")
    img = np.clip(img, 0.0, 1.0)
    img = adjust_contrast(img, params.get("contrast", 1.0));           steps.append("contrast")
    img = np.clip(img, 0.0, 1.0)
    img = split_tone(img, params.get("shadow_tint", [0, 0, 0]),
                     params.get("highlight_tint", [0, 0, 0]),
                     params.get("split_tone_strength", 1.0),
                     preserve_hue=params.get("preserve_hue", preserve_hue)); steps.append("split_tone")
    img = np.clip(img, 0.0, 1.0)
    img = adjust_saturation(img, params.get("saturation", 1.0));       steps.append("saturation")
    img = highlight_rolloff(img, params.get("highlight_rolloff", 0.0)); steps.append("highlight_rolloff")
    img = adjust_fade(img, params.get("fade", 0.0));                   steps.append("fade")
    img = apply_vignette(img, params.get("vignette", 0.0));            steps.append("vignette")
    img = apply_grain(img, params.get("grain", 0.0));                  steps.append("grain")

    return np.clip(img, 0.0, 1.0).astype(np.float32), steps
