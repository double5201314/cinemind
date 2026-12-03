# CineMind 工具接口契约（references/tools.md）

> 加载时机：需要实现、调用或修改工具接口时阅读。
> 原则：对 Agent 只暴露少量语义明确的高级工具，不暴露 OpenCV 底层函数。

## 一、五个核心工具

| 工具 | 功能 | 输入 | 输出 |
|---|---|---|---|
| `analyze_image` | 图片质量与场景分析 | 图片路径、`--scene-json`（可选） | 场景与质量报告 JSON |
| `match_style` | 风格检索与特征提取 | 场景分析、目标风格（可选）、`--scene-json` | 风格参数 JSON |
| `apply_grading` | 执行像素级调色 | 图片、参数、增强选项、`--scene-json` | 结果图文件引用 |
| `evaluate_result` | 双层质量检测 | 原图、结果图 | 评估报告 JSON |
| `refine_grading` | 依据反馈二次调色 | 图片、用户反馈、当前参数、`--scene-json` | 新结果图文件引用 |

`apply_grading` 在内部统一调度传统算法与 AI 增强模型（条件路由见 architecture.md）。

### `--scene-json`：Agent 视觉语义输入（M2）

四个涉及场景理解的工具均支持 `--scene-json`，接受 **JSON 字符串**或 **.json 文件路径**。
它由调用本 skill 的 Agent 当前大模型观察图片后产出（协议详见 `vision_protocol.md`），
不传则自动降级为内置启发式规则。

```bash
python -m tools.apply_grading photo.jpg --scene-json scene.json
```

返回报告中：`scene_source` 为 `agent_vision` 表示语义已生效；
`scene._source.vision_applied_fields` / `vision_warnings` 记录字段采纳与拒绝情况。
显式传入非法 JSON 会返回 `status=failed`（不静默降级）。

### `--base-params`：链式二次微调的参数继承（refine_grading）

`refine_grading` 支持基于**上一轮实际参数**继续微调，而不是每次从默认参数重跑：

```bash
# 1) 首轮调色，报告保存为 report1.json
python -m tools.apply_grading photo.jpg -s teal_orange -t 0.45 --report report1.json
# 2) 在首轮结果上继续微调（沿用上轮强度与参数）
python -m tools.refine_grading photo.jpg -f "再暗一点" --base-params report1.json
```

- `--base-params` 接受**上轮完整报告 JSON**（自动读取 `applied_params` 与 `applied_intensity`）
  或直接参数 dict 文件；
- 只给增量、不提强度时（如「再暗一点」），**沿用上轮强度**，不会被重置为默认 0.85；
- 明确要改强度时（如「淡一点」「电影感不够」），按新旧强度比重新缩放参数。

### `applied_params` / `applied_intensity`：报告中的实际执行参数

每份处理报告都包含：

| 字段 | 含义 |
|---|---|
| `plan.traditional_pipeline` | 与 `applied_params` **保持一致**的实际执行参数 |
| `applied_params` | 最终真正送给像素引擎的参数（含 M6 闭环修正与反馈增量） |
| `applied_intensity` | 实际生效的强度，供下一轮 `--base-params` 回读 |
| `param_delta_applied` | 本轮叠加的反馈操作（set 绝对赋值 / delta 相对增量） |

> 说明：此前报告只记录 M4 决策值，与 M6 闭环/反馈增量后的实际值不一致，
> 导致「报告当下一轮 base」会丢增量。现已统一为记录实际执行值。

### `preserve_hue`：分离色调与色温的色相保护

`core/traditional_grading.py` 的 `apply_traditional_grading(..., preserve_hue=True)`
默认开启色相保护，避免暖色温/暖高光 tint 把蓝天染成黄绿（详见 `styles.md` 同名小节）。
需要对比关闭效果时，可在参数中传 `"preserve_hue": false`。

### `apply_style=False`：基础影调模式（"只调曝光 / 不要电影感"）

用户说"只调曝光，不要电影感""自然风格"时，M2 解析出 `apply_style=False`，
M4 **不套任何风格**：

- 参数全中性：`contrast=1, saturation=1, temperature=0, vignette=0, grain=0,
  分离色调强度=0`
- **仅保留光照自适应**：过曝 −0.2 EV；严重欠曝 +0.2 EV
- 输出文件名后缀为 `_cinemind_basic.jpg`（不是 `_none`）

> ⚠️ 该模式**不会主动调整正常曝光图片的亮度**（等价 no-op）。
> 需要具体曝光调整时，请用 `-t/--intensity`、`-i "亮一点/暗一点"`，
> 或 `refine_grading -f "再亮一点"`。

## 二、参数 Schema 与限幅

大模型输出必须经 JSON Schema 验证，参数限幅：

```python
PARAM_LIMITS = {
    "exposure":   (-2.0, 2.0),
    "contrast":   (0.5, 2.0),
    "saturation": (0.0, 2.0),
    "vignette":   (0.0, 1.0),
    "grain":      (0.0, 0.3),
    "temperature": (-20, 20),
}
```

### 调色决策输出示例（M4 → M5）

```json
{
  "style": "teal_orange",
  "traditional_pipeline": {
    "enabled": true,
    "exposure": 0.15,
    "contrast": 1.12,
    "saturation": 0.9,
    "shadow_tint": [0.02, 0.08, 0.12],
    "highlight_tint": [0.12, 0.06, 0.01],
    "vignette": 0.15
  },
  "ai_pipeline": {
    "enabled": true,
    "tasks": ["semantic_segmentation", "skin_protection"]
  },
  "constraints": {
    "preserve_skin_tone": true,
    "preserve_structure": true,
    "max_iterations": 2
  }
}
```

## 三、场景理解输出示例（M2）

场景的**语义部分由 Agent 当前大模型看图后通过 `--scene-json` 提供**，
**数值部分由 OpenCV 计算**，两者受控融合（协议见 `vision_protocol.md`）。

Agent 视觉输入示例（`--scene-json` 的内容）：

```json
{
  "scene": { "category": "portrait", "environment": "outdoor", "time_of_day": "sunset" },
  "subjects": [{ "type": "person", "priority": "high", "preserve_skin_tone": true }],
  "lighting": { "type": "backlight", "exposure": "normal", "description": "左后方暖色逆光" },
  "color_analysis": { "dominant_colors": ["orange", "green", "brown"], "mood": "warm" }
}
```

融合后的完整场景 JSON（后续模块只读此结构化结果，不重复理解整张图）：

```json
{
  "scene": {"category": "portrait", "environment": "outdoor", "time_of_day": "sunset", "description": "黄昏海边逆光人像"},
  "subjects": [{"type": "person", "priority": "high", "preserve_skin_tone": true}],
  "lighting": {"type": "backlight", "exposure": "normal", "description": "左后方暖色逆光"},
  "color_analysis": {"saturation": "medium", "color_cast_rb": 0.02, "green_ratio": 0.18,
                     "skin_ratio": 0.21, "mood": "warm", "dominant_colors": ["orange", "brown"]},
  "user_intent": {"style": "teal_orange", "intensity": 0.85},
  "_source": {"semantic": "agent_vision", "technical": "opencv",
              "vision_applied_fields": ["scene.category", "subjects", "lighting.type"],
              "vision_warnings": []}
}
```

> 说明：`color_analysis` 中 `saturation/color_cast_rb/green_ratio/skin_ratio` 为 OpenCV 计算的技术字段，
> Agent 视觉 JSON 中即使提供也会被忽略；`mood/dominant_colors` 才是语义字段。
> `_source.semantic` 为 `agent_vision` 表示视觉语义生效；若视觉字段全部非法则为 `heuristic_fallback`。

## 四、图像质量检测指标（M1 / M6）

| 指标 | 用途 |
|---|---|
| Mean Luminance | 平均亮度 |
| Brightness Histogram | 亮度直方图 |
| Clipping Ratio | 高光/阴影裁剪比例 |
| Saturation Mean | 平均饱和度 |
| Color Cast | 整体偏色 |
| Laplacian Variance | 初步清晰度 |
| Noise Estimate | 噪声程度估计 |

注意：平均亮度不能单独判断图片是否正常（夜景平均亮度低是合理的），须结合直方图、局部分布与场景理解。

## 五、FastAPI 服务设计（可选）

若运行环境支持 HTTP API / 外部服务插件：

```
POST /api/v1/analyze
POST /api/v1/style/match
POST /api/v1/grade
POST /api/v1/evaluate
POST /api/v1/refine
GET  /api/v1/tasks/{task_id}
```

请求示例：

```json
{
  "image_id": "img_001",
  "style": "teal_orange",
  "intensity": 0.7,
  "preserve_skin_tone": true,
  "enable_ai_enhancement": "auto"
}
```

响应示例：

```json
{
  "status": "success",
  "result_image": "result_001.jpg",
  "style": "teal_orange",
  "processing": ["exposure_correction", "ai_semantic_analysis", "color_grading", "skin_protection"],
  "quality": { "exposure": "good", "color_balance": "good", "skin_protection": "passed" }
}
```

- `result_image` 返回受控文件引用或短时下载链接，**不暴露服务器绝对路径**。
- 若平台只能调用本地工具，将同样函数封装为本地命令/脚本，核心架构不变。

## 六、反馈 → 参数映射（refine_grading）

| 用户反馈 | 参数动作 |
|---|---|
| 颜色太蓝了 | 降低 shadow_tint 蓝色分量 |
| 人物脸色太黄 | 调整肤色 Mask 内 HSL 色相/饱和度 |
| 画面太暗 | 提升中间调与阴影亮度 |
| 电影感不够强 | 加强色彩分级与对比度 |
| 不要颗粒感 | grain = 0 |
| 保持原图自然一点 | 整体强度 × 0.5~0.7 |
