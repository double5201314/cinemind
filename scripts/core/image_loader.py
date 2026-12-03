"""CineMind M1 - 图像加载与保存。

职责：安全读取图片（EXIF 方向、ICC、Alpha 通道），统一为 float32 RGB [0,1]。
原图永不覆盖，保存一律另存新文件。
"""
from __future__ import annotations

import io
import os
import cv2
import numpy as np
from PIL import Image, ImageOps

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


class ImageLoadError(Exception):
    """输入图片无法处理时抛出。"""


def _to_srgb(pil: Image.Image) -> tuple[Image.Image, bool]:
    """把嵌入的 ICC Profile 转换到 sRGB，避免色彩偏移。

    无 ICC（多数截图/网图）、缺 ImageCms、或转换失败时原样返回，不报错。
    Returns: (转换后的图像, 是否应用了 ICC 转换)
    """
    icc = pil.info.get("icc_profile")
    if not icc:
        return pil, False
    try:
        from PIL import ImageCms
    except ImportError:
        return pil, False
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        dst = ImageCms.createProfile("sRGB")
        mode = "RGBA" if pil.mode in ("RGBA", "LA", "PA") else "RGB"
        converted = ImageCms.profileToProfile(pil, src, dst, outputMode=mode)
        return converted, True
    except Exception:
        # ICC 损坏或不支持的色彩空间：退回原图，不中断处理
        return pil, False


def load_image(path: str, max_dimension: int = 4096) -> dict:
    """读取图片并返回统一结构。

    Returns:
        {
          "image": float32 RGB [0,1] (H,W,3),
          "alpha": float32 [0,1] (H,W) 或 None,
          "width": int, "height": int,
          "format": str, "resized": bool,
          "icc_applied": bool   # 是否做过 ICC->sRGB 转换
        }
    """
    if not os.path.isfile(path):
        raise ImageLoadError(f"文件不存在: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_EXTS:
        raise ImageLoadError(f"不支持的图片格式: {ext or '(无扩展名)'}")

    try:
        pil = Image.open(path)
        pil = ImageOps.exif_transpose(pil)  # 正确处理 EXIF 方向
        pil.load()
    except Exception as exc:  # 文件损坏等
        raise ImageLoadError(f"图片解码失败（文件可能损坏）: {exc}") from exc

    fmt = pil.format or ext.lstrip(".").upper()

    # 先分离 alpha（ICC 转换只处理颜色通道）
    alpha = None
    if pil.mode in ("RGBA", "LA", "PA"):
        rgba = np.asarray(pil.convert("RGBA"), dtype=np.float32) / 255.0
        alpha = rgba[..., 3]

    # ICC -> sRGB，保证不同色彩配置的图片色彩一致
    pil, icc_applied = _to_srgb(pil)
    rgb = np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0

    h, w = rgb.shape[:2]
    resized = False
    if max(h, w) > max_dimension:
        scale = max_dimension / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        if alpha is not None:
            alpha = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_AREA)
        resized = True
        h, w = new_h, new_w

    return {
        "image": np.ascontiguousarray(rgb, dtype=np.float32),
        "alpha": alpha,
        "width": w,
        "height": h,
        "format": fmt,
        "resized": resized,
        "icc_applied": icc_applied,
    }


def save_image(image: np.ndarray, out_path: str, alpha: np.ndarray | None = None,
               quality: int = 95) -> str:
    """将 float32 RGB [0,1] 另存为新文件（绝不覆盖输入）。"""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    ext = os.path.splitext(out_path)[1].lower()
    if alpha is not None and ext != ".png":
        # 有透明通道却要存成 jpg 等不支持 alpha 的格式：自动改存 png，避免透明区域丢失
        out_path = os.path.splitext(out_path)[0] + ".png"
        ext = ".png"
    if alpha is not None and ext == ".png":
        rgba = np.dstack([img8, np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
        Image.fromarray(rgba, "RGBA").save(out_path)
    elif ext in (".jpg", ".jpeg"):
        Image.fromarray(img8, "RGB").save(out_path, quality=quality)
    else:
        Image.fromarray(img8, "RGB").save(out_path)
    return out_path


def make_output_path(input_path: str, out_dir: str, style_id: str,
                     fmt: str = "jpg") -> str:
    """生成不覆盖原图的输出路径。"""
    base = os.path.splitext(os.path.basename(input_path))[0]
    return os.path.join(out_dir, f"{base}_cinemind_{style_id}.{fmt}")
