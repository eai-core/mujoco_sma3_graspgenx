"""GUI launcher argument forwarding without opening a window."""

import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def test_gui_launcher_uses_cli_defaults_and_forwards_prompt(tmp_path):
    # 用伪 Python 截获参数，避免测试真正打开 GUI。
    captured = tmp_path / "args.txt"
    fake_python = tmp_path / "fake-python"
    fake_python.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$CAPTURE_FILE"\n',
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    env = os.environ.copy()
    env.update(PANDA_PYTHON=str(fake_python), CAPTURE_FILE=str(captured))
    subprocess.run(
        [
            "bash", str(ROOT / "run_gui.sh"),
            "--prompt", "red toy",
            "--basket-prompt", "orange basket",
            "--grasp-backend", "graspgenx",
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    args = captured.read_text(encoding="utf-8").splitlines()
    # 启动器必须固定添加 viewer/realtime/keep-open。
    assert args[:3] == ["run.py", "--viewer", "--realtime"]
    assert args[3] == "--keep-open"
    # 不允许启动器自行注入旧门限 0.2。
    assert "--sam-threshold" not in args
    # 用户 prompt 必须原样转发。
    assert args[args.index("--prompt") + 1] == "red toy"


def test_gui_launcher_selects_project_conda_environment(tmp_path):
    # 即使 shell 当前在 base 环境，也必须解析到统一 conda 环境。
    captured = tmp_path / "args.txt"
    fake_python = tmp_path / "fake-python"
    fake_python.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$CAPTURE_FILE"\n',
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_conda = fake_bin / "conda"
    fake_conda.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$FAKE_ENV_PYTHON"\n',
        encoding="utf-8",
    )
    fake_conda.chmod(0o755)
    env = os.environ.copy()
    env.update(
        PATH=f"{fake_bin}:{env['PATH']}",
        FAKE_ENV_PYTHON=str(fake_python),
        CAPTURE_FILE=str(captured),
        CONDA_DEFAULT_ENV="base",
        CONDA_PREFIX="/tmp/base-conda",
    )
    env.pop("PANDA_PYTHON", None)
    subprocess.run(
        ["bash", str(ROOT / "run_gui.sh"), "--prompt", "red toy"],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    args = captured.read_text(encoding="utf-8").splitlines()
    # 自动解析环境后仍应保持相同运行参数。
    assert args[:4] == ["run.py", "--viewer", "--realtime", "--keep-open"]
    assert "--sam-threshold" not in args
