# CineMind — AI 电影感智能调色 Skill

> 让每一张照片，都拥有自己的电影语言。

**作品名**：cinemind（与 SKILL.md `name` 一致）　**版本**：0.1.0　**许可证**：MIT

## 用途

对用户照片执行**像素级**电影感调色：保留原图主体、构图与场景，只改变色彩、曝光与影调。
由调用方  YOYO Claw观察图片输出场景语义（`--scene-json`），Python 侧负责校验、
融合与确定性执行——语义归大模型、数值归 OpenCV，不引入任何外部视觉 API。

核心特性：

- 👁️ **Agent 视觉理解**：白名单校验 + 技术字段保护 + 幻觉数值拦截，不传则自动降级启发式
- 🧠 **场景感知自适应**：人像护肤色、夜景护暗部、逆光控高光、蓝天护色相
- 🎨 **4 种电影风格**：青橙 / 暗调 / 复古胶片 / 冷峻蓝调（默认强度 0.85，效果鲜明）
- 🔁 **闭环优化**：调色后客观质量检测，问题自动修正参数重处理（≤2 次）
- 💬 **自然语言微调**：「肤色太黄」「再暗一点」「不要颗粒感」，支持链式多轮
- 🔐 **安全红线**：原图永不覆盖、不执行生成代码、参数强制限幅、明确能力边界

## 触发条件

| 类型 | 示例指令 |
|---|---|
| 应触发 | 「把这张照片调成电影感」 |
| 应触发 | 「调成青橙色调，肤色不要变」 |
| 应触发 | 「夜景来点银翼杀手的冷峻蓝调」 |
| 应触发 | 「整体不错，但背景再暗一点」（对上一轮结果二次微调） |
| 不应触发 | 「帮我写一段摄影文案」（与图片调色无关） |
| 不应触发 | 「把这张图变成插画风格」（属图像生成，非调色） |

## 适用场景 / 不适用场景

**适用**：

- 手机摄影、单张照片的日常调色与人像美化（色彩/影调层面）
- 城市夜景、室内弱光、逆光等光照复杂场景的自适应处理
- 对已有调色结果的逐轮自然语言微调

**不适用**（超出能力边界，明确拒绝而非虚假承诺）：

- 生成新场景、新物体、新人物；把白天改成夜晚等场景级改写
- 物体级删除（如去掉路人）、背景替换、图像修复/补全
- 插画/绘画风格迁移（本 Skill 只做照片色彩调整）

## 已知限制

- 需要调用方 Agent 具备看图能力才能发挥全部效果；无 `--scene-json` 时降级为内置启发式场景规则，效果可用但语义精度降低。
- AI 增强（低照度/去噪）当前走内置传统算法降级路径（CLAHE / NLMeans），未捆绑深度模型权重；接入 Zero-DCE++/Restormer 的位置已预留（`scripts/models/`）。
- 参考图驱动的风格检索模块（`scripts/retrieval/`）为实验性实现，尚未接入主流水线。
- 处理超大图片时按 `max_dimension=4096` 自动缩放（config.json 可调）。
- Windows 早期版本/精简系统可能缺少中文字体，对比图标题回退英文，不影响调色本身。
- basic 模式（`只调曝光，不要电影感`）仅做 ±0.2EV 曝光修正，不套用风格。

## 运行环境与依赖

- Python 3.10+（Windows / macOS / Linux 均可）
- `numpy >= 1.26`、`opencv-python-headless >= 4.8`、`Pillow >= 10.0`

安装与实装步骤见 `SETUP.md`（组委会实装的唯一依据；运行期不执行任何 pip / 网络操作）。

## 在 YOYO Claw 中导入与启用

1. 打开赛事专用 YOYO Claw，进入 Bot 设置 → 我的技能 → 导入，选择 `cinemind.zip`。
2. 确认导入后 Skill 名称显示 `cinemind`、说明与解析结果无错误。
3. 在我的技能列表中启用 CineMind，新建对话。
4. 依次输入三条「应触发」指令与两条「不应触发」指令（见上方触发条件表），确认调用正确。

## 示例指令与调用方式

统一入口（推荐，自动处理依赖检查与路径）：

```bash
python {{skill_root}}/scripts/run.py photo.jpg -i "调成青橙电影感，肤色不要变"
python {{skill_root}}/scripts/run.py photo.jpg -i "夜景冷峻蓝调" --scene-json scene.json
python {{skill_root}}/scripts/run.py --check     # 环境自检
```

五个工具（均为 JSON 输出，可单独调用；均支持 `--scene-json` 除 evaluate_result 外）：

| 工具 | 命令 |
|---|---|
| analyze_image | `python {{skill_root}}/scripts/tools/analyze_image.py photo.jpg` |
| match_style | `python {{skill_root}}/scripts/tools/match_style.py photo.jpg -i "青橙风"` |
| apply_grading | `python {{skill_root}}/scripts/tools/apply_grading.py photo.jpg -s moody` |
| evaluate_result | `python {{skill_root}}/scripts/tools/evaluate_result.py orig.jpg result.jpg` |
| refine_grading | `python {{skill_root}}/scripts/tools/refine_grading.py orig.jpg -f "再暗一点"` |

视觉场景 JSON 的输出模板与协议：`{{skill_root}}/references/vision_protocol.md`。

输出（默认写入用户目录，不进 Skill 包）：结果图 `*_cinemind_<风格>.jpg`、
左右对比图 `*_compare.png`。**原图不会被修改。**

## 目录结构

```
cinemind/                     ← 目录名 = SKILL.md 的 name
├── SKILL.md                 边界 / 执行步骤 / 成功证据 / 失败处理
├── README.md                本文件
├── SETUP.md                 实装唯一依据（依赖 / 环境 / 安装步骤）
├── LICENSE                  MIT
├── docs/
│   └── design-note.md       设计说明（逐条列出模型本来不会的什么）
├── references/              vision_protocol / architecture / styles / tools / safety
├── scripts/                 全部可执行代码
│   ├── run.py               统一入口（--check 自检）
│   ├── make_samples.py      演示样例生成（真实效果见 assets/samples/output）
│   ├── agent/               意图解析、视觉协议、场景融合、参数决策、工作流
│   ├── core/                加载校验、传统调色引擎、肤色保护、增强路由、质量评估
│   ├── tools/               5 个 Agent 可调用的工具
│   ├── retrieval/           参考图检索（实验性，未接入主流程）
│   ├── app/                 FastAPI 服务模式（可选依赖）
│   ├── styles/              4 个风格参数 JSON
│   ├── models/              AI 权重预留说明（当前空置，自动降级）
│   ├── config.json          限幅表 / 迭代上限 / 增强阈值
│   └── requirements.txt     依赖清单
├── assets/
│   ├── samples/             演示样例（output 六组真实照片调色效果 + demo_report.json）
│   └── testdata/            评测用实拍照片 7 张（参赛者本人拍摄，出处与授权见 testdata/SOURCE.md）
├── tests/
│   └── test_real_images.py  单文件测试套件：10 条真实照片评测用例（36 项判据）
│                             + 内部回归（共 114 项判据，覆盖协议/限幅/异常/UTF-8/包结构）
```

## 验证与复现

```bash
python {{skill_root}}/tests/test_real_images.py   # 全套：10 条评测用例 + 内部回归（114 项判据，退出码 0 即通过）
python {{skill_root}}/scripts/make_samples.py     # 用实拍照片重新生成六组演示对比图
```

## 第三方清单

| 组件 | 用途 | 许可 |
|---|---|---|
| numpy | 像素矩阵运算 | BSD-3-Clause |
| opencv-python-headless | 图像处理与色彩变换；Haar 人脸检测数据（`cv2.data.haarcascades`，仅检测用） | Apache-2.0 |
| Pillow | 图片读写、EXIF 方向、ICC Profile | MIT-CMU（Pillow license） |
| FastAPI / uvicorn（可选） | `scripts/app/` 服务模式，默认不安装 | BSD-3-Clause |
| 测试照片（`assets/testdata/`，7 张） | 测评使用（人像外的白天/阴天/室内/高光/雾霾/强色主体场景） | **参赛者本人拍摄**，授权本作品提交、评审与复现；出处清单见 `assets/testdata/SOURCE.md` |
| 演示样例图（`assets/samples/output/`） | 由 `assets/testdata/` 实拍照片经本 Skill 真实调色生成，无合成图、无第三方素材 | 随本包 MIT |

本包不含任何第三方图片、模型权重或数据集；不调用外部网络服务。
