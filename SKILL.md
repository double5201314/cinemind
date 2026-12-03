---
name: cinemind
description: 把用户照片调成电影感：输入图片和自然语言需求（如「调成青橙电影感，肤色不要变」），经场景理解后执行像素级调色，输出结果图与原图对比图。用户要求电影感、胶片感、青橙/暗调/复古/冷蓝风格或对上一轮结果二次微调时调用。仅调整色彩与影调，不生成新场景、不改变主体与构图。
---

# CineMind · AI 电影感智能调色

对用户上传的照片执行**像素级**电影感调色：保留原图主体、构图与场景，
只改变色彩、曝光与影调。不是滤镜参数堆砌，而是「看懂场景 → 制定策略 →
执行调色 → 评估效果 → 按反馈优化」的完整工作流。

## 一、边界

**何时调用**（满足其一）：

| 用户意图 | 示例指令 |
|---|---|
| 电影感调色 | 「把这张照片调成电影感」「来点胶片味」 |
| 指定风格 | 「调成青橙色调」「银翼杀手那种冷峻感」 |
| 二次微调 | 「肤色太黄了」「背景再暗一点」「不要颗粒感」 |

**何时拒绝**（明确说明能力边界，不虚假承诺）：

- 要求生成新场景、换背景、凭空补全内容（如「把白天变成真正的夜晚」）
- 要求物体级删除（如「把背景人物彻底删除」）
- CineMind 仅做像素级色彩/影调调整，不具备图像生成能力。

**安全边界**：原图永不覆盖（结果一律另存）；不执行大模型生成的任意代码
（仅白名单函数 + 限幅参数）；不擅自保存、上传用户照片。

## 二、执行步骤

按实际执行顺序操作，每步的输入与产出如下。

### 第 0 步（推荐）：看图输出视觉场景 JSON

**不要用启发式规则猜场景。** 作为 Agent，先亲自观察图片，按
`{{skill_root}}/references/vision_protocol.md`（处理图片前必读）输出结构化语义：

```json
{
  "scene": {"category": "portrait", "environment": "outdoor",
            "description": "黄昏海边逆光人像"},
  "subjects": [{"type": "person", "priority": "high",
                "preserve_skin_tone": true}],
  "lighting": {"type": "backlight", "exposure": "normal",
               "description": "来自左后方的暖色逆光"}
}
```

拿不准的字段直接省略，不要编造。护栏（协议自动执行）：
`category` 白名单校验非法回退；亮度/偏色/肤色比例等**数值字段由 OpenCV 计算**，
Agent 提供的数值一律丢弃并告警；报告 `scene_source == "agent_vision"` 才说明视觉结论生效。

### 第 1 步：分析图片

```bash
python {{skill_root}}/scripts/tools/analyze_image.py <图片> --scene-json <JSON字符串或文件>
```

输入：图片路径（+ 视觉 JSON）。产出：stdout 回执（JSON）——质量指标（亮度直方图、裁剪比、
噪声、清晰度）、曝光状态、场景类别、主体与光照。

### 第 2 步：决策调色参数

```bash
python {{skill_root}}/scripts/tools/match_style.py <图片> -i "青橙电影感" --scene-json <...>
```

输入：图片与用户需求。产出：命中的电影风格（用户指定 > 场景先验）与
**限幅后的结构化调色参数**（曝光/对比/饱和度/分离色调/暗角/颗粒）。

### 第 3 步：执行调色（或直接用统一入口）

```bash
python {{skill_root}}/scripts/run.py <图片> -i "调成青橙电影感，肤色不要变" --scene-json <...>
```

产出：结果图 `*_cinemind_<风格>.jpg`、左右对比图 `*_compare.png`
（stdout 同时返回 JSON 回执供 Agent 读取，不生成报告文件）。
内部流程：M1 输入校验 → M2 场景理解（视觉语义 + OpenCV 数值受控融合）→
M4 参数决策与限幅 → M5 像素级调色（传统引擎为主，夜景欠曝/高噪声自动路由
增强并降级为 CLAHE/NLMeans）→ M6 质量评估，问题自动修正参数重处理（≤2 次）。

### 第 4 步：评估结果（可选，客观核对）

```bash
python {{skill_root}}/scripts/tools/evaluate_result.py <原图> <结果图>
```

产出：技术检测（过曝/裁剪/全黑全白）+ 视觉检测（肤色漂移 Lab 色差、过饱和、阴影细节）。

### 第 5 步：按用户反馈二次微调

```bash
python {{skill_root}}/scripts/tools/refine_grading.py <原图> -f "再暗一点，电影感强一些" --scene-json <...>
```

输入：自然语言反馈。产出：参数增量映射后的新结果（支持链式微调，正确继承上一轮强度）。

## 三、成功证据

一次成功的调色满足以下全部条件，可直接向用户展示：

1. 命令输出 JSON 回执 `"status": "success"`；
2. 生成两个文件：结果图、左右对比图（标题「原图 / 电影感调色」）；
3. 回执关键字段（供 Agent 读取，不落盘）：`plan.style`（命中风格）、`applied_params`（实际执行参数）、
   `evaluation.passed == true`（技术检测通过）、`iterations ≤ 2`、
   `scene_source`（`agent_vision` 或 `heuristic`）、人像场景 `skin_protection.skin_ratio > 0`；
4. 回执中不含本机绝对路径以外的敏感信息，可直接给用户查看。

**回归验证**（组委会复跑口径）：

```bash
python {{skill_root}}/tests/test_real_images.py   # 全套：10 条评测用例 + 内部回归（114 项判据）
```

## 四、失败处理

| 情况 | 行为 | 用户可见输出 |
|---|---|---|
| 越界需求（生成/删除/换背景） | 拒绝执行 | `status: failed` + 能力边界说明 |
| 非图片 / 文件损坏 / 不支持的格式 | 拒绝处理 | `status: failed` + 具体原因 |
| 全黑、全白图片 | 拒绝调色 | `status: failed` + 原因 |
| `--scene-json` 传了但格式错误 | **明确失败**，不静默降级 | `status: failed` + 解析错误 |
| `category` 等枚举非法 | 回退启发式分析 | 正常执行 + `vision_warnings` 告警 |
| 已具明显电影感的图 | 不阻断 | 正常执行 + `warning` 提示降低强度 |
| 引擎内部错误 | 捕获异常 | `status: failed` + 原图保持不动 |

任何失败都不修改原图；输出文件一律另存到用户目录（`~/Pictures/CineMind`，
可用 `--out-dir` 或环境变量 `CINEMIND_OUT_DIR` 指定）。

## 五、内置电影风格

| 风格 id | 特征 | 适用场景 |
|---|---|---|
| `teal_orange` | 强青蓝阴影 · 暖橙高光 · 鲜明冷暖对比 | 人像、城市、夜景 |
| `moody` | 明显压暗 · 大幅降饱和 · 重暗角氛围 | 街拍、阴天、情绪片 |
| `vintage` | 强暖调 · 明显褪色 · 胶片颗粒 | 日常、纪实、室内 |
| `cool_blue` | 蓝青阴影 · 显著低饱和 · 冷峻蓝调 | 夜景、都市、科技感 |

默认强度 `0.85`（效果鲜明可见）；用户说「淡一点/自然一点」降到 `0.45`，
「强一点」升到 `0.9`；人像自动启用肤色保护（保留 40% 原色）。
风格参数与强度如何缩放见 `{{skill_root}}/references/styles.md`。

## 六、资源引用

| 路径 | 何时读取 |
|---|---|
| `{{skill_root}}/references/vision_protocol.md` | **处理任何图片之前必读**：视觉 JSON 模板、白名单、字段来源规则、操作顺序 |
| `{{skill_root}}/references/tools.md` | 调用工具前查参数契约、JSON Schema 与调用示例 |
| `{{skill_root}}/references/architecture.md` | 需要理解六模块流水线、条件路由或扩展模块时 |
| `{{skill_root}}/references/styles.md` | 调整/新增风格参数、理解色相保护与强度缩放时 |
| `{{skill_root}}/references/safety.md` | 处理异常输入、回答能力边界问题时 |
| `{{skill_root}}/scripts/` | 全部可执行代码与运行时资源（风格 JSON、config.json） |
| `{{skill_root}}/assets/samples/` | 演示样例图与真实输出（`demo_report.json` 记录六组真实效果） |
| `{{skill_root}}/tests/` | 单文件测试套件：10 条真实照片评测用例 + 内部回归，共 114 项判据（照片出处见 `assets/testdata/SOURCE.md`） |

安装与环境见 `{{skill_root}}/SETUP.md`；作品说明见 `{{skill_root}}/README.md`。
