"""统一的控制台输出：强制 UTF-8，保证 JSON 在各平台都能被正确解码。

背景：Windows 中文版默认 stdout 编码是 cp936(GBK)，英文版是 cp1252。
直接用 `print(json.dumps(..., ensure_ascii=False))` 输出中文时：
- cp936：写出 GBK 字节，按 UTF-8 解码的消费方报 UnicodeDecodeError；
- cp1252/C locale：中文字符无法编码，直接 UnicodeEncodeError 崩溃。

所有 CLI 入口统一调用 emit_json()，先 reconfigure 到 UTF-8 再输出。
"""
from __future__ import annotations

import json
import sys


def ensure_utf8_stdout() -> None:
    """把 stdout/stderr 切换到 UTF-8（无法切换时安全跳过）。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            # 非 TextIOWrapper、已被冻结的流，或某些 IDE 的伪流：忽略
            pass


def emit_json(payload, *, indent: int = 2) -> str:
    """以 UTF-8 输出 JSON，返回实际写出的文本（便于同时落盘）。"""
    ensure_utf8_stdout()
    text = json.dumps(payload, ensure_ascii=False, indent=indent)
    print(text)
    return text


def emit_error(message: str) -> None:
    """以 UTF-8 输出错误信息到 stderr。"""
    ensure_utf8_stdout()
    print(message, file=sys.stderr)
