"""CineMind M2 - 用户意图解析（自然语言 -> 结构化意图）。

规则解析器，离线可运行。当 Skill 运行在 Agent 平台（如 YOYO Claw / WorkBuddy）
内时，上层大模型可直接输出同结构 JSON，本解析器作为兜底与本地测试用。
"""
from __future__ import annotations

import re

STYLE_KEYWORDS = {
    "teal_orange": ["青橙", "teal", "orange", "橙青", "好莱坞"],
    "moody": ["暗调", "moody", "情绪", "阴郁", "低沉", "暗黑"],
    "vintage": ["复古", "胶片", "vintage", "film", "怀旧", "老照片", "褪色"],
    "cool_blue": ["冷调", "冷峻", "蓝调", "cool", "blue", "银翼杀手",
                  "blade runner", "赛博"],
}

# 泛化氛围词：只作轻微色调提示（temperature 微调），不硬套整套风格。
# 例："科技感一点"不应直接套 cool_blue 全套风格。
MOOD_KEYWORDS = {
    "cool": ["科技感", "科技", "未来感", "futuristic"],
    "warm": ["温暖", "暖洋洋"],
}

CAPABILITY_REFUSAL = [
    "变成夜晚", "换成夜晚", "真正的夜晚", "变为夜", "变成夜景",
    "删除人物", "去掉路人", "删除", "移除", "消除路人", "抠掉", "换背景",
    "生成新场景", "重画", "重新生成", "换个场景",
]

# 否定前缀：命中能力边界词但前面有否定，说明用户在"明确不要"，不算越界请求
_NEGATIONS = ("不", "别", "无需", "勿", "没", "非")

# 明确"不要风格化"的指令：只做基础影调，不套风格
NO_STYLE_PATTERNS = ["不要电影感", "不要调色", "自然风格", "只调曝光", "只要曝光",
                     "仅调曝光", "只调亮度", "只要亮度", "只提亮", "只压暗"]


def _has_affirmative(text: str, kws: list[str]) -> bool:
    """关键词出现且**未被否定**才算命中。

    例："不要删除背景" 中 "删除" 前有 "不要" -> 不算越界请求。
    """
    for kw in kws:
        start = 0
        while True:
            i = text.find(kw, start)
            if i == -1:
                break
            prefix = text[max(0, i - 4):i]
            if not any(n in prefix for n in _NEGATIONS):
                return True
            start = i + len(kw)
    return False


def parse_intent(instruction: str | None) -> dict:
    """解析用户自然语言指令。

    Returns:
        {
          "style": str | None,        # None 表示自动选择
          "intensity": float,         # 0~1
          "preserve_skin_tone": bool,
          "wants_cinematic": bool,
          "out_of_scope": bool,       # 超出像素级调色能力边界
          "out_of_scope_reason": str | None,
          "raw": str
        }
    """
    text = (instruction or "").strip()
    lower = text.lower()

    style = None
    for sid, kws in STYLE_KEYWORDS.items():
        if any(k in lower for k in kws):
            style = sid
            break

    intensity = 0.85  # 默认强度：保证电影感明确可见
    no_style = any(w in lower for w in NO_STYLE_PATTERNS)
    if any(w in lower for w in ["强一点", "浓一点", "更强烈", "strong"]):
        intensity = 0.9
    elif any(w in lower for w in ["淡一点", "轻一点", "自然一点", "轻微", "subtle"]):
        intensity = 0.45
    elif no_style:
        intensity = 0.2

    m = re.search(r"(\d{1,3})\s*%", lower)
    if m:
        intensity = max(0.0, min(1.0, int(m.group(1)) / 100.0))

    preserve_skin = any(w in lower for w in
                        ["肤色", "人脸", "皮肤", "skin", "人物不要变", "脸"])

    # 越界判定：能力边界词必须"未被否定"（"不要删除背景"不算越界）
    out_of_scope = _has_affirmative(lower, CAPABILITY_REFUSAL)

    # 泛化氛围词 -> 轻微色调提示（不硬套风格）
    mood_hint = None
    for mood, kws in MOOD_KEYWORDS.items():
        if _has_affirmative(lower, kws):
            mood_hint = mood
            break

    return {
        "style": style,
        "intensity": intensity,
        "preserve_skin_tone": preserve_skin,
        "wants_cinematic": not no_style,
        "apply_style": not no_style,
        "mood_hint": mood_hint,
        "out_of_scope": out_of_scope,
        "out_of_scope_reason": (
            "该需求涉及生成新内容或物体级删除，超出像素级调色能力边界"
            if out_of_scope else None),
        "raw": text,
    }
