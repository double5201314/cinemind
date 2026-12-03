"""CineMind M3 - 风格匹配（本地参考库 Top-K）。

第一版：色彩特征 + 光照特征相似度（CLIP 语义相似度为可选增强）。
综合得分 S = 0.4*S_semantic + 0.35*S_color + 0.25*S_lighting
无语义模型时 S_semantic 用场景类别先验代替。
"""
from __future__ import annotations

import os

import numpy as np

from core.image_loader import load_image
from retrieval.feature_extractor import extract_features, feature_vector


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def match_styles(image, library_dir: str, top_k: int = 3,
                 scene_category: str | None = None) -> list[dict]:
    """在本地参考库中检索最相近的 Top-K 风格参考。

    library_dir 下每张图片即一条参考（文件名即标签）。
    返回 [{"reference": 路径, "score": 0~1, "features": {...}}, ...]
    """
    query_feat = extract_features(image)
    query_vec = feature_vector(query_feat)

    results = []
    if not os.path.isdir(library_dir):
        return results

    for fname in sorted(os.listdir(library_dir)):
        path = os.path.join(library_dir, fname)
        if not os.path.isfile(path):
            continue
        try:
            ref_img = load_image(path, max_dimension=1024)["image"]
        except Exception:
            continue
        ref_feat = extract_features(ref_img)
        ref_vec = feature_vector(ref_feat)

        s_color = _cosine(query_vec[3:19], ref_vec[3:19])       # 色彩分布
        s_light = _cosine(query_vec[11:19], ref_vec[11:19])     # 亮度分布
        s_semantic = 0.5  # 无语义模型时用中性值；接入 CLIP 后替换
        if scene_category and scene_category in fname.lower():
            s_semantic = 0.9

        score = 0.4 * s_semantic + 0.35 * s_color + 0.25 * s_light
        results.append({
            "reference": path,
            "label": os.path.splitext(fname)[0],
            "score": round(score, 4),
            "features": ref_feat,
        })

    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:top_k]
