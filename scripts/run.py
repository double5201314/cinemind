#!/usr/bin/env python3
"""CineMind 自包含入口（提交包根目录的 scripts/ 内运行）。

用法:
    python {{skill_root}}/scripts/run.py <图片> [--scene-json scene.json] [--style teal_orange] ...
    python {{skill_root}}/scripts/run.py --check          # 检查环境与依赖

本脚本以自身所在目录为代码根（agent/ core/ tools/ styles/ 与本文件同级），
验证 numpy/cv2/Pillow 依赖后调用真实流水线。
图片路径按调用时的当前工作目录解析，可相对可绝对。
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = HERE  # 代码就在本目录（提交包结构：scripts/ 即代码根）
REQUIREMENTS = os.path.join(RUNTIME, "requirements.txt")


def _ensure_utf8() -> None:
    """切到 UTF-8，避免中文 Windows(cp936)/英文(cp1252) 下乱码或崩溃。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def check_env() -> bool:
    """检查依赖，缺失时给出明确安装指引。"""
    _ensure_utf8()
    missing = []
    for mod in ("numpy", "cv2", "PIL"):
        try:
            __import__(mod)
        except ImportError:
            missing.append("opencv-python-headless" if mod == "cv2"
                           else "Pillow" if mod == "PIL" else "numpy")
    if missing:
        print("[CineMind] 缺少依赖: " + ", ".join(missing), file=sys.stderr)
        print(f"[CineMind] 请运行: python -m pip install -r \"{REQUIREMENTS}\"",
              file=sys.stderr)
        return False
    print(f"[CineMind] 环境 OK | python={sys.executable}")
    print(f"[CineMind] code_root={RUNTIME}")
    return True


def main() -> int:
    _ensure_utf8()
    args = sys.argv[1:]
    if "--check" in args:
        return 0 if check_env() else 1

    if not os.path.isdir(os.path.join(RUNTIME, "agent")):
        print(f"[CineMind] 找不到代码目录: {RUNTIME}", file=sys.stderr)
        return 1

    # 检查依赖（缺失则明确报错退出，不静默失败）
    missing = []
    for mod in ("numpy", "cv2", "PIL"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        print(f"[CineMind] 缺少依赖 {missing}；请先运行: python -m pip install -r \"{REQUIREMENTS}\"",
              file=sys.stderr)
        return 2

    # 让 runtime 作为模块根；chdir 前把所有路径参数按"原始 cwd"转成绝对路径，
    # 否则切换工作目录后相对路径全部失效。
    # 关键：必须正确识别所有"带值选项"，否则其值（如 -i 的中文指令）会被误当图片路径。
    orig_cwd = os.getcwd()
    # 带值选项：值为路径 vs 值为普通字符串（指令/枚举/数字）
    PATH_FLAGS = {"-o", "--out-dir", "-r", "--report"}
    VALUE_FLAGS = PATH_FLAGS | {
        "-i", "--instruction", "-s", "--style", "-t", "--intensity",
        "--ai", "--scene-json",
    }
    out_args: list[str] = []
    positional_done = False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in VALUE_FLAGS and i + 1 < len(args):
            out_args.append(arg)
            val = args[i + 1]
            if arg == "--scene-json":
                # 可以是内联 JSON（不转换）或文件路径（转换）
                if not val.lstrip().startswith(("{", "[")) and not os.path.isabs(val):
                    val = os.path.abspath(os.path.join(orig_cwd, val))
            elif arg in PATH_FLAGS and not os.path.isabs(val):
                val = os.path.abspath(os.path.join(orig_cwd, val))
            out_args.append(val)
            i += 2
            continue
        # 位置参数（输入图片）：只转换第一个，按原始 cwd 解析
        if not arg.startswith("-") and not positional_done:
            positional_done = True
            if not os.path.isabs(arg):
                arg = os.path.abspath(os.path.join(orig_cwd, arg))
        out_args.append(arg)
        i += 1

    sys.path.insert(0, RUNTIME)
    os.chdir(RUNTIME)
    from agent.workflow import main as workflow_main
    sys.argv = [sys.argv[0]] + out_args
    try:
        workflow_main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
