# Agent 视觉场景协议（references/vision_protocol.md）

> 加载时机：**每次使用本 skill 处理图片时必读**。这是 M2 场景理解的新协议，
> 用调用本 skill 的 Agent 当前正在使用的大模型直接看图，取代旧的纯启发式猜测。

## 一、为什么需要这个协议

旧版 `scene_analyzer.py` 靠人脸检测 + 颜色直方图猜场景：它能发现「有肤色/有绿色」，
但看不懂「这是一张逆光的日落人像，主体是穿红裙的女孩，背景应当压暗」这类语义。

现在改为：

```
用户给图 + 调色要求
      │
      ▼
【Agent 自己看图】（就是当前平台的大模型，不调用任何外部视觉 API）
      │  输出结构化场景 JSON（本协议）
      ▼
python -m tools.apply_grading <图> --scene-json '<JSON 或 .json 路径>'
      │
      ├─ vision_protocol 校验：受控枚举 + 技术字段保护
      ├─ scene_analyzer：Agent 语义 ⊕ OpenCV 数值 受控融合
      └─ M4/M5/M6 正常调色流水线
```

**关键原则**：Agent 只提供「看到什么」（语义），数值指标（亮度/偏色/肤色比例/噪声）
仍由 OpenCV 计算，防止大模型幻觉数值污染质量评估。

## 二、Agent 应该输出的 JSON

### 完整模板（可直接复制填写，字段均可省略，省略项回退启发式）

```json
{
  "scene": {
    "category": "portrait | night | landscape | seascape_or_sky | general",
    "environment": "indoor | outdoor | unknown",
    "description": "一句话描述场景，如：黄昏海边逆光人像",
    "time_of_day": "dawn | day | sunset | night | unknown"
  },
  "subjects": [
    {
      "type": "person | face | animal | vehicle | building | plant | nature | food | product | sky | water | text | other",
      "description": "主体描述",
      "priority": "high | medium | low",
      "preserve_skin_tone": true
    }
  ],
  "lighting": {
    "type": "normal | low_light | backlight | frontlight | sidelight | studio | sunset | overcast | night_artificial | mixed",
    "exposure": "normal | overexposed | underexposed | low_light | high_key",
    "description": "光线方向/质感，如：来自左后方的暖色逆光"
  },
  "composition": {
    "depth": "shallow | medium | deep",
    "description": "景别与构图描述"
  },
  "color_analysis": {
    "dominant_colors": ["暖橙", "青蓝"],
    "mood": "warm | cool | neutral | moody",
    "description": "色彩氛围描述"
  },
  "semantic_notes": "其他对调色有帮助的观察，可选"
}
```

> 命令行下运行 `python -m agent.vision_protocol` 可打印可复制的模板；也可直接参考本节 JSON。

### 字段来源规则（重要）

| 类别 | 字段 | 规则 |
|---|---|---|
| 受控枚举 | `scene.category`、`scene.environment`、`lighting.type`、`lighting.exposure`、`subjects[].type`、`subjects[].priority` | 只能填白名单值；非法值被忽略并告警 |
| 自由语义 | `*.description`、`scene.time_of_day`、`color_analysis.mood/dominant_colors`、`composition.*`、`semantic_notes` | 直接采纳，建议简短 |
| 强制保护 | `color_analysis.saturation/color_cast_rb/green_ratio/skin_ratio/blue_ratio`、`lighting.exposure_numeric/mean_luminance`、`user_intent` | **不要填**；即使填了也会被 OpenCV 结果覆盖并告警 |

`category` 只有 5 个合法值，因为风格先验表 `SCENE_STYLE_PRIOR` 只认识这些：
- `portrait` → teal_orange（人像）
- `night` → cool_blue（夜景）
- `landscape` → teal_orange（风景）
- `seascape_or_sky` → cool_blue（海景/天空）
- `general` → teal_orange（其他）

## 三、Agent 的完整操作顺序

1. **看图**：读取用户提供的图片，观察主体、场景、光线、色彩。
2. **写 JSON**：按上面模板产出场景语义 JSON。拿不准的字段直接省略，不要编造。
3. **调用工具**（把 JSON 存成文件或直接内联）：

```bash
# 方式 A：内联 JSON（适合短 JSON）
python -m tools.apply_grading photo.jpg \
  -i "调成青橙电影感，肤色不要变" \
  --scene-json '{"scene":{"category":"portrait","environment":"outdoor"},"subjects":[{"type":"person","priority":"high","preserve_skin_tone":true}],"lighting":{"type":"backlight"}}'

# 方式 B：JSON 文件（适合长 JSON，推荐）
python -m tools.apply_grading photo.jpg --scene-json scene.json

# 只想看分析结果、不调色
python -m tools.analyze_image photo.jpg --scene-json scene.json

# 只想看决策参数
python -m tools.match_style photo.jpg -i "青橙风" --scene-json scene.json

# 反馈二次调色也支持
python -m tools.refine_grading photo.jpg -f "背景再暗一点" --scene-json scene.json
```

4. **核对报告**：返回的 JSON 报告中
   - `scene_source` 有三种取值：
     - `agent_vision` —— 视觉语义生效（正常）
     - `heuristic` —— **未传** `--scene-json`，走内置启发式
     - `heuristic_fallback` —— **传了但字段全部非法**，已回退启发式（请检查 JSON 字段）
   - `scene._source.vision_applied_fields` 列出被采纳的语义字段
   - `scene._source.vision_warnings` 列出被拒绝的字段及原因

## 四、常见情况怎么填

| 图片情况 | 推荐填写 |
|---|---|
| 人像、脸部清晰 | `category=portrait`，`subjects=[{type:person,priority:high,preserve_skin_tone:true}]`，`lighting.type` 按光位选 |
| 夜景、霓虹、暗光 | `category=night`，`lighting.type=night_artificial`；**`lighting.exposure` 建议省略**，让 M1 客观判定低光。若确实要填，请填 `low_light`。**不要填 `normal`**——那与 M1 的夜景判定冲突（冲突会记录告警，且 AI 增强以 M1 为准） |
| 风景、山野、城市天际线 | `category=landscape` 或 `seascape_or_sky`，`environment=outdoor` |
| 逆光、夕阳、剪影 | `lighting.type=backlight` 或 `sunset`，`scene.time_of_day=sunset`，帮助 M4 控制高光 |
| 室内棚拍、证件照 | `environment=indoor`，`lighting.type=studio` |
| 拿不准类别 | **省略 category**，让内置启发式接手；不要乱填 |

## 五、故障与安全

- **显式传入但 JSON 非法**：工具返回 `status=failed` 并给出解析错误，不会静默降级——
  这样 Agent 能立刻发现自己的输出格式有问题。
- **完全不传 `--scene-json`**：自动降级到旧版启发式分析，向后兼容。
- **幻觉数值**：如 `skin_ratio: 0.99` 会被丢弃并在报告告警，不影响肤色保护逻辑。
- **幻觉 category**：如 `martian_colony` 被丢弃并回退启发式，不会导致风格文件加载失败。
- **人脸兜底**：即使 Agent 漏标人物，只要 OpenCV 检测到人脸/肤色区域，仍会自动加肤色保护。
