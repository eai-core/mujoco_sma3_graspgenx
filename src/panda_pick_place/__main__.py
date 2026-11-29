"""允许通过 ``python -m panda_pick_place`` 启动命令行主程序。"""
from .cli import main

# SystemExit 会把命令行返回值原样传给 shell。
raise SystemExit(main())
