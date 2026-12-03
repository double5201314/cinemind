# models/ — 可选 AI 增强模型权重

本目录存放可选的 AI 增强模型权重。**没有这些权重时，CineMind 自动降级为传统算法兜底，全流程仍可运行**（见 `core/ai_enhancement.py`）。

| 子目录 | 模型 | 用途 | 来源 |
|---|---|---|---|
| `zero_dce/` | Zero-DCE++ | 低照度增强 | https://li-chongyi.github.io/Proj_Zero-DCE++.html |
| `segmentation/` | SAM 2 / BiRefNet | 主体与区域分割 | https://github.com/facebookresearch/sam2 · https://github.com/ZhengPeng7/BiRefNet |
| `denoising/` | Restormer | 图像去噪 | https://github.com/swz30/Restormer |

## 接入约定

1. 权重放入对应子目录。
2. 在 `core/ai_enhancement.py` 的 `TORCH_AVAILABLE` 分支中加载模型。
3. 保持函数签名不变（`image, strength -> (image, tag)`），上层无需改动。

## 注意

- 这些模型会改变像素值，不是「像素保持」；CineMind 承诺的是「内容保持 + 结果可追溯」。
- 不要把所有模型串进同一条流水线——由条件路由按需调用。
