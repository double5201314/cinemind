# 设计说明（design-note）

> 按评审要求逐条列出：本 Skill 的每一段关键设计，**写的是大模型裸能力本来不会 / 做不到的什么**。
> 位置均指本包内真实文件。

| # | 位置 | 模型本来不会的什么 | 实现方式 |
|---|---|---|---|
| 1 | `scripts/agent/vision_protocol.py` | 裸模型看图会输出**不可靠的数值与幻觉枚举**，且无法自证 | 语义字段（类别/主体/光线）白名单校验，非法值回退并告警；亮度/偏色/肤色比例等技术字段一律由 OpenCV 产生、模型给出即丢弃并留痕（`vision_warnings`），报告用 `scene_source` 标记结论来源 |
| 2 | `scripts/core/traditional_grading.py` | 裸模型只能「描述」色调，**不能可复现地修改像素** | 确定性调色引擎：曝光/对比/HSL/分离色调/暗角/颗粒全部为纯函数，float32 全程计算；含色相保护（暖色温不抽走蓝天蓝色、灰阶不染色） |
| 3 | `scripts/core/local_adjustment.py` | 裸模型无法做**像素级局部保护** | Haar 人脸检测 + HSV 肤色 Mask 生成权重，把调色结果在肤色区向原图回拉 40%，其余区域照常分级 |
| 4 | `scripts/agent/grading_planner.py` | 裸模型给出的调色数值**不可信、会越界** | 全参数强制限幅（`clamp_params`，上限见 `scripts/config.json`），重试建议同样过限幅；场景先验表决定「人像→teal_orange、夜景→cool_blue」等风格路由 |
| 5 | `scripts/core/quality_evaluator.py` | 裸模型没有**客观质量度量**，只会主观形容 | 闭环评估：高光裁剪比、阴影细节、Lab 肤色色差、过饱和判定、已具电影感检测；问题→参数修正→重处理（≤2 次），每轮评估入 `evaluation_history` 可追溯 |
| 6 | `scripts/agent/intent_parser.py` | 裸模型对越界请求倾向**勉强答应** | 边界拦截：「删除人物」「变成夜晚」等判为 `out_of_scope` 直接拒绝并说明能力边界；「只调曝光」识别为 basic 模式不套风格 |
| 7 | `scripts/core/image_loader.py`、`image_validator.py` | 裸模型不会处理**文件层面的脏输入** | 格式校验、EXIF 方向、ICC Profile 转换、Alpha 保留（含透明图自动输出 PNG）、全黑/全白/损坏文件拒绝、超大图限幅缩放；**任何失败都不覆盖原图** |
| 8 | `scripts/core/console.py`、`scripts/run.py` | 裸模型脚本在中文 Windows(cp936)/英文(cp1252) 下**输出乱码甚至崩溃** | 所有 CLI 入口统一 `emit_json()` 强制 UTF-8；统一入口把相对路径按调用时工作目录解析，`-i` 等带值选项可前置可后置 |

一句话总结：**模型负责「看懂与决策」，本 Skill 用确定性代码负责「算得准、改得对、失败不伤原图」**——
这八条全部对应 `tests/test_real_images.py` 中的可复跑客观判据（含视觉协议幻觉拦截、限幅、
肤色保护、闭环重试、越界拒绝、UTF-8 输出等专项用例）。
