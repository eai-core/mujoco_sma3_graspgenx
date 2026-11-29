"""Deployment validation must detect incomplete weights without loading SAM 3."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_sam3.py"


@pytest.mark.parametrize("failure", [None, "truncated", "checksum"])
def test_weights_only_preflight_accepts_native_file_and_rejects_corruption(tmp_path, failure):
    # 构造最小 safetensors 头，分别覆盖正常、截断和摘要错误。
    header = json.dumps({"detector.weight": {"dtype": "F32", "shape": [1],
                                            "data_offsets": [0, 4]}}).encode()
    content = len(header).to_bytes(8, "little") + header + b"\0" * (2 if failure == "truncated" else 4)
    path = tmp_path / "sam3.safetensors"
    path.write_bytes(content)
    expected = "0" * 64 if failure == "checksum" else hashlib.sha256(content).hexdigest()
    completed = subprocess.run([sys.executable, "-I", str(SCRIPT), "--weights-only",
                                "--checkpoint", str(tmp_path), "--sha256", expected],
                               text=True, capture_output=True, timeout=20)
    # 损坏文件必须返回非零，并指出 payload 截断或摘要不匹配。
    if failure:
        assert completed.returncode != 0
        assert ("payload" if failure == "truncated" else "SHA-256 mismatch") in completed.stderr
    else:
        # 预检成功仍必须明确报告“未加载模型、未执行推理”。
        assert completed.returncode == 0, completed.stderr
        report = json.loads(completed.stdout)
        # 头部只有一个原生 detector.weight 张量。
        assert report["native_detector_tensors"] == 1
        # 摘要应与测试计算值完全一致。
        assert report["sha256"] == expected
        # 轻量预检不能加载模型。
        assert report["model_loaded"] is False
        # 也不能执行推理。
        assert report["inference_run"] is False
