#!/usr/bin/env python3
"""Run directly from this checkout without requiring an editable installation.

直接执行本文件时，把 ``src`` 放到模块搜索路径最前面，避免误导入旧安装版本。
"""
from pathlib import Path
import sys

# 使用脚本自身目录定位源码，因此从任意工作目录启动都能找到项目包。
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from panda_pick_place.cli import main

if __name__ == "__main__":
    # 将 CLI 的 0/1/2 返回码原样作为进程退出码。
    raise SystemExit(main())
