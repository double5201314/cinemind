# CineMind 风格库与匹配（references/styles.md）

> 加载时机：需要增删风格、调整风格参数或实现参考图检索时阅读。

## 一、风格库设计原则

- **本地参考库优先**：不做在线图片搜索（网络依赖、版权风险、结果不稳定、质量不可控）。
- 参考图必须使用明确授权或开放数据，保留来源记录；**不得**把搜索到的电影剧照当可自由使用素材。
- 不让模型模仿单张参考图，而是**总结多张参考图的共同色彩特征**，减少风格偏移。

## 二、内置风格参数（styles/*.json）

每个风格文件定义一组基准参数，M4 在其基础上按场景自适应调整（非固定滤镜）。

> **风格调性：鲜明、大胆。** 默认强度 `intensity = 0.85`，调色效果肉眼明确可见，
> 不做「自然克制」式的微弱修饰。用户如需更弱效果，用 `-t 0.45` 或自然语言
> 「淡一点 / 自然一点」降低强度；如需更强，用 `-t 1.0` 或「强一点」。
> 强度由 `agent/grading_planner.py` 统一向中性值回拉实现，风格参数本身保持大胆。

以下为当前实际生效值（与 `styles/*.json` 一致）：

### teal_orange.json —— 青橙电影风
阴影偏青蓝、高光偏橙黄，强冷暖对比。适用：人像、城市、夜景。

```json
{
  "id": "teal_orange",
  "exposure": 0.10,
  "contrast": 1.18,
  "saturation": 0.85,
  "temperature": 6.0,
  "shadow_tint": [0.01, 0.10, 0.17],
  "highlight_tint": [0.16, 0.08, 0.01],
  "split_tone_strength": 1.0,
  "vignette": 0.28,
  "grain": 0.06
}
```

### moody.json —— 暗调电影风
明显压低亮度、控制高光、大幅降饱和，强调阴影氛围。适用：街拍、阴天、情绪片。

```json
{
  "id": "moody",
  "exposure": -0.28,
  "contrast": 1.16,
  "saturation": 0.66,
  "highlight_rolloff": 0.80,
  "vignette": 0.38,
  "grain": 0.10,
  "fade": 0.08
}
```

### vintage.json —— 复古胶片风
强暖色倾向、柔和对比、明显褪色与颗粒。适用：日常、纪实、室内。

```json
{
  "id": "vintage",
  "temperature": 13.0,
  "contrast": 0.88,
  "saturation": 0.76,
  "fade": 0.18,
  "grain": 0.14,
  "vignette": 0.20,
  "shadow_tint": [0.08, 0.04, 0.00],
  "highlight_tint": [0.11, 0.06, 0.00]
}
```

### cool_blue.json —— 冷峻蓝调风
蓝青阴影、明显低饱和、冷峻氛围。适用：夜景、科技、都市。

```json
{
  "id": "cool_blue",
  "temperature": -14.0,
  "contrast": 1.14,
  "saturation": 0.62,
  "shadow_tint": [0.00, 0.08, 0.19],
  "highlight_tint": [0.02, 0.06, 0.11],
  "vignette": 0.22
}
```

> 以上数值为实验值，须经测试集校准；不作为「最优值」承诺。
> 分离色调权重带已加宽（阴影覆盖 0~0.72、高光覆盖 0.28~1），
> 保证真实照片占多数的中间调也能获得明确的色彩分级，效果不再微弱。

### 色相保护（preserve_hue）

青橙风格的 `temperature`（+R−B）与暖色 `highlight_tint` 会把高亮的蓝天
染成薄荷绿/黄绿（实测色相 188°→81°）。为此 `core/traditional_grading.py`
内置**色相保护**，默认开启（`apply_traditional_grading(..., preserve_hue=True)`）：

- 判据 `_cool_hue_guard`：在 RGB 层按「蓝优势 B−R + 亮度 + 中性度」连续计算保护权重，
  **不依赖 HSV 饱和度阈值**，因此覆盖低饱和雾霾天空（S 仅 0.1~0.3）与浅灰白云；
- 生效位置：`adjust_temperature` 减弱冷色像素的 B 削减；`split_tone` 减弱暖高光 tint 注入；
- 不影响暖色主体（肤色、暖墙）的染色效果。

可在参数里用 `"preserve_hue": false` 关闭（对比调试用）。

## 三、参考图特征提取（实验性，未接入）

> ⚠️ **当前状态**：以下参考图检索能力（`retrieval/`）为实验性实现，
> **未接入** `agent/workflow.py` 主流程；主流程实际用 `SCENE_STYLE_PRIOR`
> 场景先验从 4 个内置风格中选一个。`assets/style_reference/` 参考库为空，
> 即使调用也无匹配来源。启用步骤见 `retrieval/__init__.py`。

参考库每张图预先提取：

```python
style_features = {
    "mean_lab": [0, 0, 0],              # Lab 均值
    "shadow_color": [0, 0, 0],          # 阴影区颜色倾向
    "highlight_color": [0, 0, 0],       # 高光区颜色倾向
    "saturation_histogram": [],         # 饱和度分布
    "luminance_histogram": [],          # 亮度分布
    "contrast": 0.0                     # 对比度
}
```

## 四、匹配算法（设计稿，未启用）

三维加权相似度：

```
S = 0.4 · S_semantic + 0.35 · S_color + 0.25 · S_lighting
```

- **S_semantic**：CLIP 语义相似度（场景类别、主体、氛围）
- **S_color**：色彩直方图 / Lab 分布距离
- **S_lighting**：光照条件与曝光特征相似度

权重为初始实验值，需测试调整。取 **Top-K**（MVP 阶段 Top-3 即可，不固定 10 张）。

### 场景调色先验（自适应依据）

| 场景 | 调色优先级 |
|---|---|
| 人像 | 肤色保护优先 |
| 夜景 | 暗部细节保护优先 |
| 风景 | 天空与植被色彩协调优先 |
| 逆光 | 高光控制优先 |
| 日落 | 避免暖色过饱和 |
| 雪景 | 避免白色区域偏色 |
| 森林 | 避免绿色荧光化 |

## 五、参考图驱动模式（设计稿，未启用）

用户上传一张参考电影画面或从库中选取：

1. 提取参考图色彩特征（上方结构）。
2. 提取原图特征，计算差异。
3. 生成将原图「拉近」参考风格的参数增量。
4. 经 Schema 限幅后执行，仍受安全边界约束。

优先级：场景自适应（必做）> 闭环反馈（建议）> 参考图驱动（增强）。
