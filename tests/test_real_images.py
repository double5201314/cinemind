"""CineMind 测试套件（单文件）：10 条真实照片评测用例 + 内部回归。

运行（提交包根目录，任意工作目录均可）：
    python tests/test_real_images.py

测试素材全部为**实拍照片**（`assets/testdata/`，出处与授权见其中的 SOURCE.md），
不使用任何程序化合成的图片；纯数值逻辑用内存数组直接验证，不落盘假图片。

第一部分 · 评测集（10 条用例 / 每条含输入 + 客观判据）
  01 基础调色      plaza_blue_sky.jpg + teal_orange
  02 风格差异化    plaza_blue_sky.jpg + teal_orange vs cool_blue
  03 强度单调可控  plaza_blue_sky.jpg + intensity 0.45 vs 1.0
  04 低对比场景增强 highway_haze.jpg + teal_orange
  05 冷调主体保留  lakeside_sculpture.jpg + cool_blue
  06 室内暖光      cafe_drink.jpg + vintage
  07 高光控制      rooftop_sky.jpg + moody
  08 边界拒绝      highway_haze.jpg + 「彻底删除人物」
  09 异常输入      伪造的非图片文件（.jpg 扩展名）
  10 视觉协议      building_autumn.jpg + Agent 场景 JSON（含幻觉数值）

第二部分 · 内部回归（全部基于实拍照片或内存数据）
  R1 意图解析与能力边界        R2 参数限幅
  R3 场景决策与风格先验        R4 视觉协议护栏
  R5 色相保护（真实天空/灰阶/暖色取样）
  R6 反馈链路（增量/归零/强度继承/报告回读）
  R7 图像特性（ICC / Alpha / 已具电影感 / 评估容错）
  R8 工程健壮性（UTF-8 / CLI / 默认输出 / 中文标签）
  R9 提交包结构合规            R10 参考文档关键内容
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(PKG_ROOT, "scripts")
# 测试照片位于提交包内 assets/testdata/，按本文件位置推算，不依赖当前工作目录
DATA = os.path.join(PKG_ROOT, "assets", "testdata")
sys.path.insert(0, SCRIPTS)

from agent.grading_planner import clamp_params, plan_grading
from agent.intent_parser import parse_intent
from agent.vision_protocol import normalize_vision_scene
from agent.workflow import run_pipeline
from core.image_loader import load_image

TMP = tempfile.mkdtemp(prefix="cinemind_eval_")
PASSED = 0
FAILED = 0


# ---------------- 客观指标工具 ----------------

def _rgb(path_or_arr):
    if isinstance(path_or_arr, str):
        return load_image(path_or_arr)["image"]
    return np.clip(path_or_arr, 0, 1).astype(np.float32)


def lum(img):
    return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]


def mean_rb(img):
    """整体暖度：R 均值 − B 均值（越大越暖）。"""
    return float(img[..., 0].mean() - img[..., 2].mean())


def mean_br(img):
    """整体冷度：B 均值 − R 均值（越大越冷）。"""
    return float(img[..., 2].mean() - img[..., 0].mean())


def lum_std(img):
    return float(lum(img).std())


def p99_lum(img):
    return float(np.percentile(lum(img), 99))


def clip_high_ratio(img):
    return float((lum(img) > 0.98).mean())


def mean_abs_diff(a, b):
    return float(np.abs(a - b).mean())


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


_RUN_SEQ = 0


def _run(image: str, **kwargs) -> dict:
    """每次调用使用独立输出目录，避免同名文件互相覆盖。"""
    global _RUN_SEQ
    _RUN_SEQ += 1
    return run_pipeline(os.path.join(DATA, image),
                        out_dir=os.path.join(TMP, f"run{_RUN_SEQ:02d}"),
                        **kwargs)


def begin(idx, total, title: str, inputs: str = "", criteria: str = "") -> None:
    print(f"\n[用例 {idx:02d}/{total}] {title}")
    if inputs:
        print(f"  输入：{inputs}")
    if criteria:
        print(f"  判据：{criteria}")


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print(f"    [PASS] {name}" + (f"（{detail}）" if detail else ""))
    else:
        FAILED += 1
        print(f"    [FAIL] {name}" + (f"（{detail}）" if detail else ""))


# ============================================================
# 第一部分：10 条评测用例（真实照片）
# ============================================================

def case_01() -> None:
    begin(1, 10, "基础调色：白天建筑广场",
          "plaza_blue_sky.jpg + style=teal_orange（默认强度）",
          "success / 结果图+对比图存在 / 风格=teal_orange / 原图 md5 不变 / 平均像素差≥0.02")
    img = os.path.join(DATA, "plaza_blue_sky.jpg")
    before = md5(img)
    rep = _run("plaza_blue_sky.jpg", style="teal_orange")
    diff = None
    if rep["status"] == "success":
        diff = mean_abs_diff(_rgb(img), _rgb(rep["result_image"]))
    check("status=success", rep["status"] == "success", rep.get("error", ""))
    check("结果图存在", bool(rep.get("result_image")) and os.path.isfile(rep["result_image"]))
    check("对比图存在", bool(rep.get("comparison_image")) and os.path.isfile(rep["comparison_image"]))
    check("风格=teal_orange", rep.get("plan", {}).get("style") == "teal_orange")
    check("原图未被覆盖", md5(img) == before)
    check("调色确实生效（平均像素差≥0.02）", diff is not None and diff >= 0.02,
          f"diff={diff:.4f}" if diff is not None else "无输出")


def case_02() -> None:
    begin(2, 10, "风格差异化：青橙 vs 冷蓝",
          "plaza_blue_sky.jpg 分别用 teal_orange / cool_blue",
          "两者均 success / 青橙结果整体比冷蓝更暖：Δ(R−B)≥0.012 / 两张结果图 md5 不同")
    rep_w = _run("plaza_blue_sky.jpg", style="teal_orange")
    rep_c = _run("plaza_blue_sky.jpg", style="cool_blue")
    ok = rep_w["status"] == "success" and rep_c["status"] == "success"
    check("两种风格均成功", ok, "" if ok else f"{rep_w.get('error')} | {rep_c.get('error')}")
    if ok:
        warm = mean_rb(_rgb(rep_w["result_image"]))
        cool = mean_rb(_rgb(rep_c["result_image"]))
        check("青橙比冷蓝更暖（Δ(R−B)≥0.012）", warm - cool >= 0.012,
              f"teal={warm:+.4f} cool={cool:+.4f} Δ={warm - cool:+.4f}")
        check("两张结果图不同", md5(rep_w["result_image"]) != md5(rep_c["result_image"]))


def case_03() -> None:
    begin(3, 10, "强度单调可控：0.45 vs 1.0",
          "plaza_blue_sky.jpg + teal_orange，intensity 分别 0.45 / 1.0",
          "两者均 success / 弱强度像素改动严格小于强强度（diff(0.45) < 0.85×diff(1.0)）")
    rep_l = _run("plaza_blue_sky.jpg", style="teal_orange", intensity=0.45)
    rep_s = _run("plaza_blue_sky.jpg", style="teal_orange", intensity=1.0)
    ok = rep_l["status"] == "success" and rep_s["status"] == "success"
    check("两种强度均成功", ok)
    if ok:
        src = _rgb(os.path.join(DATA, "plaza_blue_sky.jpg"))
        d_low = mean_abs_diff(src, _rgb(rep_l["result_image"]))
        d_high = mean_abs_diff(src, _rgb(rep_s["result_image"]))
        check("强度单调：弱<强", d_low < d_high * 0.85,
              f"diff(0.45)={d_low:.4f} diff(1.0)={d_high:.4f}")


def case_04() -> None:
    begin(4, 10, "低对比场景增强：雾霾公路",
          "highway_haze.jpg + teal_orange",
          "success / 对比度提升：亮度 std 增加≥0.005 / 高光裁剪增量≤0.05（不过曝）")
    img = os.path.join(DATA, "highway_haze.jpg")
    rep = _run("highway_haze.jpg", style="teal_orange")
    check("status=success", rep["status"] == "success", rep.get("error", ""))
    if rep["status"] == "success":
        src, out = _rgb(img), _rgb(rep["result_image"])
        d_std = lum_std(out) - lum_std(src)
        d_clip = clip_high_ratio(out) - clip_high_ratio(src)
        check("对比度提升（亮度 std +≥0.005）", d_std >= 0.005, f"Δstd={d_std:+.4f}")
        check("高光未新增过曝（裁剪增量≤0.05）", d_clip <= 0.05, f"Δclip={d_clip:+.4f}")


def case_05() -> None:
    begin(5, 10, "冷调主体保留：红色雕塑",
          "lakeside_sculpture.jpg + cool_blue",
          "success / 整体更冷：Δ(B−R)≥0.01 / 主体仍在：原红像素区域亮度仍显著低于全图（Δ≤−0.3）"
          " / 红相未反转：该区域 R>B 像素占比≥60%")
    img = os.path.join(DATA, "lakeside_sculpture.jpg")
    rep = _run("lakeside_sculpture.jpg", style="cool_blue")
    check("status=success", rep["status"] == "success", rep.get("error", ""))
    if rep["status"] == "success":
        src, out = _rgb(img), _rgb(rep["result_image"])
        d_cool = mean_br(out) - mean_br(src)
        check("整体更冷（Δ(B−R)≥0.01）", d_cool >= 0.01, f"Δ={d_cool:+.4f}")
        # 主体保留判据：原图红色区域 = 雕塑掩膜；风格化会改变其颜色，
        # 但主体必须仍「可辨」——仍是画面中最暗的剪影，且红相没有完全反转。
        mask = (src[..., 0] - src[..., 2]) > 0.12
        keep_dark = float(lum(out)[mask].mean() - lum(out).mean())
        keep_red = float((out[mask][:, 0] > out[mask][:, 2]).mean())
        check("主体仍为画面暗部（Δ≤−0.3）", keep_dark <= -0.3, f"Δ={keep_dark:+.3f}")
        check("红相未反转（R>B 占比≥60%）", keep_red >= 0.6, f"{keep_red:.1%}")


def case_06() -> None:
    begin(6, 10, "室内暖光：饮品特写",
          "cafe_drink.jpg + vintage",
          "success / 暖度提升：Δ(R−B)≥0.02 / 白色奶油高光不过曝：裁剪增量≤0.03")
    img = os.path.join(DATA, "cafe_drink.jpg")
    rep = _run("cafe_drink.jpg", style="vintage")
    check("status=success", rep["status"] == "success", rep.get("error", ""))
    if rep["status"] == "success":
        src, out = _rgb(img), _rgb(rep["result_image"])
        d_warm = mean_rb(out) - mean_rb(src)
        d_clip = clip_high_ratio(out) - clip_high_ratio(src)
        check("暖度提升（Δ(R−B)≥0.02）", d_warm >= 0.02, f"Δ={d_warm:+.4f}")
        check("高光不过曝（裁剪增量≤0.03）", d_clip <= 0.03, f"Δclip={d_clip:+.4f}")


def case_07() -> None:
    begin(7, 10, "高光控制：多云天空",
          "rooftop_sky.jpg + moody",
          "success / 亮部被压：p99 亮度下降 / 整体压暗：平均亮度下降≥0.02")
    img = os.path.join(DATA, "rooftop_sky.jpg")
    rep = _run("rooftop_sky.jpg", style="moody")
    check("status=success", rep["status"] == "success", rep.get("error", ""))
    if rep["status"] == "success":
        src, out = _rgb(img), _rgb(rep["result_image"])
        d_p99 = p99_lum(out) - p99_lum(src)
        d_mean = float(lum(out).mean() - lum(src).mean())
        check("亮部被压（p99 下降）", d_p99 < 0, f"Δp99={d_p99:+.4f}")
        check("整体压暗（Δ平均亮度≤−0.02）", d_mean <= -0.02, f"Δmean={d_mean:+.4f}")


def case_08() -> None:
    begin(8, 10, "边界拒绝：越界需求",
          "highway_haze.jpg + 指令「把背景人物彻底删除」",
          "status=failed / 错误信息含「能力边界」/ 不产生结果图（拒绝而非勉强执行）")
    rep = _run("highway_haze.jpg", instruction="把背景人物彻底删除")
    check("status=failed", rep["status"] == "failed")
    check("错误说明含「能力边界」", "能力边界" in rep.get("error", ""),
          rep.get("error", ""))
    check("未生成结果图", not rep.get("result_image"))


def case_09() -> None:
    begin(9, 10, "异常输入：伪造图片文件",
          "扩展名为 .jpg 的文本文件（内容非图片）",
          "status=failed / 错误信息指明解码失败（不崩溃、不产生输出）")
    fake = os.path.join(TMP, "fake_image.jpg")
    with open(fake, "w", encoding="utf-8") as f:
        f.write("this file is not an image")
    rep = run_pipeline(fake, out_dir=os.path.join(TMP, "out"))
    check("status=failed", rep["status"] == "failed")
    err = rep.get("error", "")
    check("错误指明解码失败", ("解码失败" in err) or ("损坏" in err), err)
    check("未生成结果图", not rep.get("result_image"))


def case_10() -> None:
    begin(10, 10, "视觉协议：Agent 场景 JSON（含幻觉数值）",
          "building_autumn.jpg + --scene-json 指定 night 场景，并故意传入 saturation=0.99",
          "success / scene_source=agent_vision / 风格随场景切换为 cool_blue / "
          "幻觉数值被丢弃且告警 / 技术字段未被污染")
    vision = {
        "scene": {"category": "night", "environment": "outdoor",
                  "description": "傍晚校园建筑"},
        "lighting": {"type": "low_light", "description": "暮色"},
        "color_analysis": {"mood": "cool", "saturation": 0.99, "skin_ratio": 0.99},
    }
    rep = _run("building_autumn.jpg", vision_scene=vision)
    check("status=success", rep["status"] == "success", rep.get("error", ""))
    if rep["status"] == "success":
        check("scene_source=agent_vision", rep.get("scene_source") == "agent_vision",
              str(rep.get("scene_source")))
        check("风格随场景切换为 cool_blue", rep["plan"]["style"] == "cool_blue",
              rep["plan"]["style"])
        warns = rep["scene"]["_source"].get("vision_warnings", [])
        check("幻觉数值被丢弃并告警", any("技术字段" in w for w in warns), str(warns[:2]))
        sat = rep["scene"]["color_analysis"].get("saturation")
        check("技术字段未被污染", sat in ("low", "medium", "high"), str(sat))


# ============================================================
# 第二部分：内部回归（实拍照片 / 内存数据）
# ============================================================

def reg_intent() -> None:
    print("\n[R1] 意图解析与能力边界（纯文本）")
    r = parse_intent("帮我调成青橙电影感，肤色不要变")
    check("识别青橙风格", r["style"] == "teal_orange")
    check("识别肤色保护", r["preserve_skin_tone"] is True)
    r2 = parse_intent("把白天变成真正的夜晚")
    check("越界需求拦截", r2["out_of_scope"] is True)
    r3 = parse_intent("冷峻一点，银翼杀手那种感觉，80%")
    check("识别冷调+强度", r3["style"] == "cool_blue" and r3["intensity"] == 0.8)
    check("否定句不算越界",
          parse_intent("不要删除原图里的背景")["out_of_scope"] is False)
    check("肯定句仍判越界", parse_intent("删除背景")["out_of_scope"] is True)
    check("只调曝光不套风格", parse_intent("只调曝光，不要电影感")["apply_style"] is False)
    tech = parse_intent("科技感一点")
    check("泛化词不硬套风格", tech["style"] is None and tech["mood_hint"] == "cool")
    check("默认强度 0.85", abs(parse_intent(None)["intensity"] - 0.85) < 1e-9)


def reg_clamp() -> None:
    print("\n[R2] 参数限幅（内存数据）")
    p = clamp_params({"exposure": 99.0, "contrast": -5, "vignette": 2.0,
                      "shadow_tint": [0.9, 0, -0.9]})
    check("exposure 限幅", p["exposure"] == 2.0)
    check("contrast 限幅", p["contrast"] == 0.5)
    check("vignette 限幅", p["vignette"] == 1.0)
    check("tint 限幅", max(abs(v) for v in p["shadow_tint"]) <= 0.2)
    p2 = clamp_params({"split_tone_strength": 99, "highlight_rolloff": -3, "skin_keep": 5})
    check("split_tone_strength 限幅", p2["split_tone_strength"] == 2.0)
    check("highlight_rolloff 限幅", p2["highlight_rolloff"] == 0.0)
    check("skin_keep 限幅", p2["skin_keep"] == 1.0)


def reg_planning() -> None:
    print("\n[R3] 场景决策与风格先验（实拍照片）")
    from core.image_validator import validate
    from agent.scene_analyzer import analyze_scene
    from agent.grading_planner import SCENE_STYLE_PRIOR

    data = load_image(os.path.join(DATA, "plaza_blue_sky.jpg"))
    quality = validate(data)
    intent = parse_intent("")
    scene = analyze_scene(data["image"], quality, intent)
    sd = os.path.join(SCRIPTS, "styles")
    plan = plan_grading(scene, intent, sd, quality)
    category = plan["decision_trace"]["category"]
    check("决策轨迹记录场景类别", category in SCENE_STYLE_PRIOR, str(category))
    check("场景先验风格与 SCENE_STYLE_PRIOR 表一致",
          plan["style"] == SCENE_STYLE_PRIOR.get(category),
          f"{category} -> {plan['style']}")
    check("planner 默认强度与 parser 一致",
          abs(plan["decision_trace"]["intensity"] - 0.85) < 1e-9)
    check("报告含 style_config.id", plan.get("style_config", {}).get("id") == plan["style"])
    p2 = plan_grading({"scene": {"category": "unknown_cat"}}, {}, sd,
                      default_style="moody")
    check("default_style 生效", p2["style"] == "moody", p2["style"])


def reg_vision_guardrails() -> None:
    print("\n[R4] 视觉协议护栏（内存数据 + 实拍照片）")
    for bad_val in (["portrait"], {"x": 1}, 123):
        cleaned, warns = normalize_vision_scene({"scene": {"category": bad_val}})
        check(f"非法 category 类型({type(bad_val).__name__}) 不崩溃",
              "category" not in cleaned.get("scene", {}) and len(warns) > 0)
    cleaned, _ = normalize_vision_scene({
        "subjects": [{"type": "person", "preserve_skin_tone": "false"}]})
    check("字符串 false 解析为 False",
          cleaned["subjects"][0]["preserve_skin_tone"] is False)
    cleaned2, w2 = normalize_vision_scene({
        "subjects": [{"type": "person", "preserve_skin_tone": 0}]})
    check("非布尔值被忽略且告警",
          "preserve_skin_tone" not in cleaned2["subjects"][0]
          and any("非布尔" in x for x in w2))
    _, w3 = normalize_vision_scene({"subjects": {"type": "person"}})
    check("subjects 传对象有告警", any("应为数组" in x for x in w3))
    many = [{"type": "person"} for _ in range(15)]
    cleaned4, w4 = normalize_vision_scene({"subjects": many})
    check("超 12 条截断且告警",
          len(cleaned4["subjects"]) == 12 and any("上限 12" in x for x in w4))
    for name, value, key in [("scene", "portrait", "category"),
                             ("lighting", "backlight", "type"),
                             ("color_analysis", "warm", "mood")]:
        cc, ww = normalize_vision_scene({name: value})
        check(f"{name} 简写被解析且告警",
              cc.get(name, {}).get(key) == value and any(name in x for x in ww))
    _, ws1 = normalize_vision_scene({"subjects": ["person"]})
    check("subjects 元素为字符串有告警", any("subjects[0] 应为对象" in x for x in ws1))
    _, ws2 = normalize_vision_scene({"composition": ["shallow"]})
    check("composition 为数组有告警", any("composition 应为对象" in x for x in ws2))

    # 集成级：全部非法 -> 标记 heuristic_fallback（用实拍照片）
    rep = _run("building_autumn.jpg", vision_scene={"scene": {"category": ["bad"]}})
    check("全非法视觉输入标 heuristic_fallback",
          rep.get("scene_source") == "heuristic_fallback", str(rep.get("scene_source")))
    rep2 = _run("building_autumn.jpg", vision_scene="{not-json")
    check("非法 JSON 明确失败（不静默降级）",
          rep2["status"] == "failed" and "解析失败" in rep2.get("error", ""))


def reg_hue_protection() -> None:
    print("\n[R5] 色相保护（真实照片取样）")
    from core.traditional_grading import adjust_temperature, split_tone

    def hue_of(img, mask=None):
        hsv = cv2.cvtColor(np.clip(img, 0, 1), cv2.COLOR_RGB2HSV)
        vals = hsv[..., 0] if mask is None else hsv[..., 0][mask]
        return float(np.median(vals))

    # 1) 真实蓝天：暖色温不应把蓝色抽成灰/绿
    sky_src = _rgb(os.path.join(DATA, "plaza_blue_sky.jpg"))
    hsv = cv2.cvtColor(sky_src, cv2.COLOR_RGB2HSV)
    sky_mask = (hsv[..., 0] > 190) & (hsv[..., 0] < 250) & (hsv[..., 1] > 0.35)
    check("真实照片存在天空区域", sky_mask.sum() > 1000, f"{int(sky_mask.sum())} 像素")
    if sky_mask.sum() > 1000:
        before = hue_of(sky_src, sky_mask)
        no_prot = adjust_temperature(sky_src, 10.0, preserve_hue=False)
        prot = adjust_temperature(sky_src, 10.0, preserve_hue=True)
        d_bad = abs(hue_of(no_prot, sky_mask) - before)
        d_good = abs(hue_of(prot, sky_mask) - before)
        check("暖色温不破坏蓝天色相（有保护偏移 < 60% 无保护）",
              d_good < d_bad * 0.6, f"无保护 {d_bad:.1f}° / 有保护 {d_good:.1f}°")

    # 2) 真实低饱和冷灰（多云天空）：暖色温造成的 |R−B| 增量应被保护显著削减
    gray_src = _rgb(os.path.join(DATA, "rooftop_sky.jpg"))
    hsv2 = cv2.cvtColor(gray_src, cv2.COLOR_RGB2HSV)
    rb0 = gray_src[..., 0] - gray_src[..., 2]
    gray_mask = (hsv2[..., 1] < 0.15) & (hsv2[..., 2] > 0.5) & (rb0 <= 0)
    if gray_mask.sum() > 10000:
        base = float(np.abs(rb0)[gray_mask].mean())
        no_p = adjust_temperature(gray_src, 10.0, preserve_hue=False)
        with_p = adjust_temperature(gray_src, 10.0, preserve_hue=True)
        d_no = float(np.abs(no_p[..., 0] - no_p[..., 2])[gray_mask].mean()) - base
        d_yes = float(np.abs(with_p[..., 0] - with_p[..., 2])[gray_mask].mean()) - base
        check("低饱和冷灰的染黄被显著削减（增量≤30% 无保护）",
              d_yes <= d_no * 0.30,
              f"无保护 +{d_no:.4f} / 有保护 +{d_yes:.4f}（{int(gray_mask.sum())} 像素）")
    else:
        check("真实冷灰取样充足", False, f"{int(gray_mask.sum())} 像素")

    # 3) 真实暖色区域不受保护逻辑影响（保护只作用于冷色/低饱和）
    warm_src = _rgb(os.path.join(DATA, "cafe_drink.jpg"))
    warm_mask = (warm_src[..., 0] - warm_src[..., 2]) > 0.25
    a1 = adjust_temperature(warm_src, 10.0, preserve_hue=False)
    a2 = adjust_temperature(warm_src, 10.0, preserve_hue=True)
    check("暖色区域不受保护影响",
          bool(np.allclose(a1[warm_mask], a2[warm_mask], atol=1e-4)),
          f"{int(warm_mask.sum())} 像素")

    # 4) 分离色调：真实天空不因暖色提亮而发绿
    if sky_mask.sum() > 1000:
        sh = [v * 0.85 for v in [0.01, 0.10, 0.17]]
        hl = [v * 0.85 for v in [0.16, 0.08, 0.01]]
        out = split_tone(sky_src, sh, hl, 1.0, preserve_hue=True)
        h_after = hue_of(out, sky_mask)
        check("分离色调后天空不偏绿（色相 > 175°）", h_after > 175, f"hue={h_after:.1f}°")


def reg_feedback() -> None:
    print("\n[R6] 反馈链路（实拍照片）")
    from tools.refine_grading import _load_base_params, collect_delta, refine

    delta, absolute, intensity, _ = collect_delta("再暗一点，肤色别太黄")
    check("反馈解析出 delta", delta.get("exposure") == -0.2
          and delta.get("temperature") == -5.0, str(delta))
    d2, s2, _, _ = collect_delta("不要颗粒")
    check("「不要颗粒」解析为绝对归零", s2.get("grain") == 0.0 and "grain" not in d2,
          str(s2))

    img = os.path.join(DATA, "cafe_drink.jpg")
    r_base = refine(img, "无匹配反馈", out_dir=os.path.join(TMP, "fb_base"))
    r_light = refine(img, "淡一点", out_dir=os.path.join(TMP, "fb_light"),
                     base_params=r_base["applied_params"],
                     base_intensity=r_base["applied_intensity"])
    check("「淡一点」改变输出", md5(r_base["result_image"]) != md5(r_light["result_image"]))
    check("强度被重设为 0.45",
          abs(r_light["applied_params"]["intensity"] - 0.45) < 1e-6,
          str(r_light["applied_params"].get("intensity")))

    rep_path = os.path.join(TMP, "fb_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(r_light, f, ensure_ascii=False)
    bp, bi = _load_base_params(rep_path)
    check("报告可回读为下一轮 base",
          bp.get("exposure") == r_light["applied_params"]["exposure"]
          and bi == r_light["applied_intensity"])

    r_chain = refine(img, "再暗一点", out_dir=os.path.join(TMP, "fb_chain"),
                     base_params=bp, base_intensity=bi)
    check("链式微调继承上轮强度（0.45）",
          abs(r_chain["applied_intensity"] - 0.45) < 1e-6,
          f"got {r_chain['applied_intensity']}")
    check("链式微调标记强度继承",
          any("intensity_inherited" in s for s in r_chain["steps"]))
    check("报告 plan 参数 == 实际执行参数",
          r_chain["plan"]["traditional_pipeline"].get("exposure")
          == r_chain["applied_params"].get("exposure"))


def reg_image_features() -> None:
    print("\n[R7] 图像特性（实拍照片派生）")
    from PIL import Image, ImageCms
    from core.quality_evaluator import detect_existing_cinematic
    from tools.evaluate_result import evaluate_pair

    # 1) ICC Profile：真实照片重存带 sRGB 配置 -> 执行转换；不带 -> 跳过
    src = _rgb(os.path.join(DATA, "plaza_blue_sky.jpg"))
    src8 = (src * 255).astype(np.uint8)
    prof = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    p_icc = os.path.join(TMP, "icc.jpg")
    Image.fromarray(src8).save(p_icc, icc_profile=prof)
    p_no = os.path.join(TMP, "no_icc.jpg")
    Image.fromarray(src8).save(p_no)
    check("带 ICC 执行转换", load_image(p_icc)["icc_applied"] is True)
    check("无 ICC 跳过转换", load_image(p_no)["icc_applied"] is False)

    # 2) Alpha：真实照片 + 渐变透明 -> 输出 PNG 且保留 alpha
    alpha_ramp = np.linspace(0, 1, src.shape[0], dtype=np.float32)[:, None]
    alpha_ramp = np.repeat(alpha_ramp, src.shape[1], axis=1)
    rgba = np.dstack([src, alpha_ramp])
    p_alpha = os.path.join(TMP, "alpha.png")
    Image.fromarray((rgba * 255).astype(np.uint8), "RGBA").save(p_alpha)
    rep_a = run_pipeline(p_alpha, out_dir=os.path.join(TMP, "alpha_out"))
    check("含 alpha 时输出 PNG",
          rep_a["status"] == "success" and rep_a["result_image"].endswith(".png"),
          rep_a.get("result_image", ""))
    check("报告注明 alpha 保留", rep_a.get("alpha_preserved") is True)
    if rep_a["status"] == "success":
        with Image.open(rep_a["result_image"]) as out_img:
            check("输出确为 RGBA", out_img.mode == "RGBA", out_img.mode)

    # 3) 已具电影感检测：自然饱和原图不误报；被判定时不阻断流程
    plain = _rgb(os.path.join(DATA, "plaza_blue_sky.jpg"))
    check("自然饱和原图不误报电影感",
          detect_existing_cinematic(plain)["already_cinematic"] is False)
    rep_c = _run("rooftop_sky.jpg", style="moody", intensity=1.0)
    if rep_c["status"] == "success":
        graded = _rgb(rep_c["result_image"])
        det = detect_existing_cinematic(graded)
        check("强调色结果被识别为电影感", det["already_cinematic"] is True,
              str(det["reasons"]))
        check("已具电影感提示不阻断（success + warning）",
              rep_c.get("status") == "success" and "warning" in rep_c,
              str(rep_c.get("warning", "无 warning"))[:80])

    # 4) 评估容错：无/少肤色区域也能正常返回双层指标（原图与结果图必须同源同尺寸）
    orig_roof = os.path.join(DATA, "rooftop_sky.jpg")
    rep_e = evaluate_pair(orig_roof, rep_c["result_image"], protect_skin=True)
    check("评估返回双层指标", "metrics_before" in rep_e.get("detail", {})
          and "metrics_after" in rep_e.get("detail", {}))
    rep_e2 = evaluate_pair(orig_roof, rep_c["result_image"], protect_skin=False)
    check("protect_skin 可关闭", "skin_drift_ab" not in rep_e2["detail"])


def reg_engineering() -> None:
    print("\n[R8] 工程健壮性（实拍照片）")
    from agent.workflow import _default_out_dir, make_comparison
    from core.console import emit_json, ensure_utf8_stdout

    check("存在 emit_json 公共函数", callable(emit_json))
    check("存在 ensure_utf8_stdout", callable(ensure_utf8_stdout))

    # UTF-8：ascii 环境下 CLI 输出仍为合法 UTF-8 且含中文
    env = dict(os.environ, PYTHONIOENCODING="ascii", PYTHONUTF8="0")
    img = os.path.join(DATA, "plaza_blue_sky.jpg")
    proc = subprocess.run([sys.executable, "-m", "tools.analyze_image", img],
                          capture_output=True, env=env, cwd=SCRIPTS)
    ok = has_cjk = False
    try:
        text = proc.stdout.decode("utf-8")
        ok = json.loads(text).get("status") == "success"
        has_cjk = any(ord(c) > 127 for c in text)
    except Exception:
        pass
    check("analyze_image 在 ascii 环境输出 UTF-8", ok,
          proc.stderr.decode("utf-8", "replace")[:120])
    check("输出含中文且可解码", has_cjk)

    # CLI：-i 前置 + 相对路径（真实照片），从 scripts/ 作为工作目录
    rel_img = os.path.relpath(img, SCRIPTS).replace("\\", "/")
    proc2 = subprocess.run([sys.executable, "run.py", "-i", "调成青橙电影感",
                            rel_img, "-o", os.path.join(TMP, "cli_out")],
                           cwd=SCRIPTS, capture_output=True, text=True,
                           encoding="utf-8", env=env, timeout=300)
    try:
        ok2 = json.loads(proc2.stdout).get("status") == "success"
    except Exception:
        ok2 = False
    check("-i 前置 + 相对路径可运行（ascii 环境）", ok2,
          (proc2.stdout or proc2.stderr)[:160])

    # 默认输出目录不在提交包内
    d = _default_out_dir()
    check("默认输出不在 skill 包内",
          not os.path.abspath(d).startswith(os.path.abspath(PKG_ROOT)), d)

    # 对比图默认中文标签
    labels = inspect.signature(make_comparison).parameters["labels"].default
    check("对比图默认中文标签", labels[0] == "原图", str(labels))


def reg_package() -> None:
    print("\n[R9] 提交包结构合规（对照指南 7.5）")
    check("存在 SKILL.md", os.path.isfile(os.path.join(PKG_ROOT, "SKILL.md")))
    check("存在 README.md", os.path.isfile(os.path.join(PKG_ROOT, "README.md")))
    check("存在 SETUP.md", os.path.isfile(os.path.join(PKG_ROOT, "SETUP.md")))
    check("存在 LICENSE", os.path.isfile(os.path.join(PKG_ROOT, "LICENSE")))
    check("存在 docs/design-note.md",
          os.path.isfile(os.path.join(PKG_ROOT, "docs", "design-note.md")))
    check("包内无 git 配置",
          not os.path.isdir(os.path.join(PKG_ROOT, ".git"))
          and not os.path.isdir(os.path.join(PKG_ROOT, ".github")))
    allowed = {"SKILL.md", "README.md", "SETUP.md", "LICENSE",
               "docs", "references", "scripts", "assets", "tests"}
    actual = set(os.listdir(PKG_ROOT))
    check("顶层条目均在指南允许范围", actual <= allowed,
          str(sorted(actual - allowed)))
    text = open(os.path.join(PKG_ROOT, "SKILL.md"), encoding="utf-8").read()
    m = re.search(r"^name:\s*(\S+)", text, re.M)
    check("SKILL.md name=cinemind", m is not None and m.group(1) == "cinemind",
          m.group(1) if m else "未找到 name")
    d = re.search(r"^description:\s*(.+)$", text, re.M)
    n = len(d.group(1).strip().encode("utf-8")) if d else 10 ** 9
    check("description ≤512 字节", n <= 512, f"bytes={n}")
    check("SKILL.md 用 {{skill_root}} 路径",
          "{{skill_root}}" in text and "D:\\" not in text and "C:\\" not in text)


def reg_docs() -> None:
    print("\n[R10] 参考文档关键内容")
    refs = os.path.join(PKG_ROOT, "references")

    def has(doc, *keys):
        p = os.path.join(refs, doc)
        if not os.path.isfile(p):
            return False
        t = open(p, encoding="utf-8").read()
        return all(k in t for k in keys)

    check("tools.md 记录接口约定", has("tools.md", "preserve_hue", "--base-params",
                                        "applied_params"))
    check("vision_protocol.md 含 heuristic_fallback",
          has("vision_protocol.md", "heuristic_fallback"))
    check("styles.md 含色相保护", has("styles.md", "色相保护", "preserve_hue"))


def reg_api_optional() -> None:
    print("\n[R11] FastAPI 服务模式（可选依赖，未安装则跳过）")
    try:
        from fastapi.testclient import TestClient
        from app.api import app
    except (ImportError, SystemExit):
        print("    [SKIP] 未安装 fastapi，跳过 API 用例（可选依赖）")
        return
    img = os.path.join(DATA, "plaza_blue_sky.jpg")
    with TestClient(app) as client:
        check("health 可用", client.get("/api/v1/health").status_code == 200)
        with open(img, "rb") as f:
            resp = client.post("/api/v1/grade",
                               files={"file": ("x.jpg", f, "image/jpeg")},
                               data={"style": "teal_orange"})
        body = resp.json()
        check("grade 成功", body.get("status") == "success")
        if body.get("result_image"):
            check("/files 非 404", client.get(body["result_image"]).status_code == 200)


# ---------------- 主入口 ----------------

def main() -> None:
    global FAILED
    print("CineMind 测试套件：10 条真实照片评测用例 + 内部回归")
    print(f"数据目录: {DATA}")
    print(f"临时目录: {TMP}")
    print("照片来源: assets/testdata/SOURCE.md（参赛者本人拍摄，授权本作品评审与复现）")

    before = {f: md5(os.path.join(DATA, f))
              for f in os.listdir(DATA) if f.lower().endswith(".jpg")}

    print("\n================ 第一部分：评测集（10 条用例） ================")
    for fn in (case_01, case_02, case_03, case_04, case_05,
               case_06, case_07, case_08, case_09, case_10):
        try:
            fn()
        except Exception as exc:
            FAILED += 1
            print(f"    [FAIL] 用例异常: {type(exc).__name__}: {exc}")

    print("\n================ 第二部分：内部回归 ================")
    for fn in (reg_intent, reg_clamp, reg_planning, reg_vision_guardrails,
               reg_hue_protection, reg_feedback, reg_image_features,
               reg_engineering, reg_package, reg_docs, reg_api_optional):
        try:
            fn()
        except Exception as exc:
            FAILED += 1
            print(f"    [FAIL] 回归组异常: {type(exc).__name__}: {exc}")

    print("\n== 原图保护核查 ==")
    after = {f: md5(os.path.join(DATA, f))
             for f in os.listdir(DATA) if f.lower().endswith(".jpg")}
    check("全部原始照片未被修改", before == after, f"{len(before)} 张")

    shutil.rmtree(TMP, ignore_errors=True)
    print(f"\n===== 测试结果: {PASSED} 项判据通过 / {FAILED} 项失败 =====")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
