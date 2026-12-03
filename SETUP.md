# SETUP — CineMind 实装指南

> 本文件是组委会照此实装的**唯一依据**。按步骤完成后即可运行全部功能。

## 1. 运行环境

| 项 | 要求 |
|---|---|
| 操作系统 | Windows 10/11、macOS 12+、主流 Linux 发行版 |
| Python | **3.10 及以上**（`python --version` 自查；虚拟环境 / conda 均可） |
| 磁盘 | 解压后约 6 MB；建议预留 100 MB（输出图片与测试临时文件） |
| 网络 | **安装阶段需要**（仅 pip 拉取下方三个依赖）；运行阶段不需要 |

## 2. 依赖（全部在 `scripts/requirements.txt`）

| 依赖 | 最低版本 | 用途 |
|---|---|---|
| numpy | 1.26 | 像素矩阵运算 |
| opencv-python-headless | 4.8 | 图像处理、色彩空间变换、人脸检测 |
| Pillow | 10.0 | 图片读写、EXIF/ICC 处理 |

可选（默认**不需要**，仅启用 `scripts/app/` FastAPI 服务模式时安装）：
`fastapi >= 0.110`、`uvicorn >= 0.29`、`python-multipart >= 0.0.9`。

## 3. 安装步骤

```bash
# ① 解压 cinemind.zip，得到 cinemind/ 目录（设为 <skill_root>）

# ② （建议）创建并激活虚拟环境
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# ③ 一次性安装依赖（这是唯一的安装动作）
python -m pip install -r <skill_root>/scripts/requirements.txt

# ④ 环境自检（应输出 "[CineMind] 环境 OK"）
python <skill_root>/scripts/run.py --check
```

## 4. 运行期声明

- **运行期不执行任何 pip 安装、不访问网络、不下载模型权重**。缺依赖时
  `run.py --check` 会打印明确的安装指引并退出，不会静默失败。
- AI 增强（低照度 / 去噪）走内置传统算法路径（CLAHE / NLMeans），无需 GPU、
  无需下载深度模型；深度权重接入位预留于 `scripts/models/`（当前为空）。
- 输出文件写入用户目录（`~/Pictures/CineMind`），不写回 Skill 目录；
  可用 `--out-dir` 或环境变量 `CINEMIND_OUT_DIR` 指定。

## 5. 实装验证（两步，均为客观判据）

```bash
# ① 测试套件（单文件）：10 条真实照片评测用例 + 内部回归，共 114 项客观判据
#    素材为 assets/testdata/ 下 7 张实拍照片（出处声明见 assets/testdata/SOURCE.md）
#    期望全部 [PASS]、退出码 0
python <skill_root>/tests/test_real_images.py

# ② 一次真实调色：期望 JSON 输出 "status": "success"，并在输出目录生成
#    结果图、左右对比图（标题「原图 / 电影感调色」）
python <skill_root>/scripts/run.py <skill_root>/assets/testdata/plaza_blue_sky.jpg \
    -i "调成青橙电影感"
```

任一步失败：先确认 `run.py --check` 通过；再确认所用 `python` 与安装依赖的
解释器一致（不是所有 `python` 都装了 cv2）。

## 6. 在 YOYO Claw 中启用

完整 ZIP 从 **Bot 设置 → 我的技能** 导入；确认名称 `cinemind` 与解析结果无错误后，
在技能列表启用并新建对话测试（三条应触发 + 两条不应触发指令见 `README.md`）。
