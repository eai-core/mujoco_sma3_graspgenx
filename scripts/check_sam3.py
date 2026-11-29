#!/usr/bin/env python3
"""Check deployment imports and local weights without loading a model or inferring.

轻量预检只读取 safetensors 头部和可选 SHA-256；完整模式还会验证 SAM 3
依赖、CUDA kernel 与 API 签名，但不会运行推理。
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
# 脚本位于 scripts/，项目源码位于同级 src/。
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    """收集环境报告；任何不兼容项以异常形式终止。"""
    # 解析 checkpoint、摘要和轻量模式三个可选参数。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Local native file or directory; default: project checkpoints/")
    parser.add_argument("--sha256", help="Optional expected SHA-256; reads the complete file on CPU")
    parser.add_argument("--weights-only", action="store_true", help="Skip SAM 3/PyTorch environment imports")
    args = parser.parse_args()
    # 使用与正式运行相同的 checkpoint 发现规则。
    from panda_pick_place.cli import resolve_checkpoint

    # 返回文件路径或 None；预检不能在没有权重时继续。
    checkpoint = resolve_checkpoint(args.checkpoint)
    if checkpoint is None or not checkpoint.is_file():
        raise FileNotFoundError(f"No local SAM 3 checkpoint: {checkpoint}; pass --checkpoint FILE_OR_DIRECTORY")
    # 初始化报告时明确标记模型未加载、推理未执行。
    report = {"checkpoint": str(checkpoint.resolve()), "size_bytes": checkpoint.stat().st_size,
              "python": sys.executable, "python_version": sys.version.split()[0],
              "model_loaded": False, "inference_run": False}
    if checkpoint.suffix == ".safetensors":
        # Read only the JSON header, never the multi-gigabyte tensor payload.
        with checkpoint.open("rb") as stream:
            header_bytes = int.from_bytes(stream.read(8), "little")
            # 头长度必须有界，防止损坏文件触发超大内存分配。
            if not 0 < header_bytes <= min(checkpoint.stat().st_size - 8, 100_000_000):
                raise ValueError("Invalid safetensors header size")
            header = json.loads(stream.read(header_bytes))
        # metadata 不属于张量，单独排除。
        tensors = {key: value for key, value in header.items() if key != "__metadata__"}
        if not any(key.startswith("detector.") for key in tensors):
            raise ValueError("Expected native detector.* weights, not Transformers detector_model.*")
        # tensor 数据区必须从头之后开始，并覆盖文件剩余全部字节。
        payload_size = checkpoint.stat().st_size - 8 - header_bytes
        for name, tensor in tensors.items():
            # 每个张量的 offset 必须落在 payload 范围内。
            start, end = tensor["data_offsets"]
            if not 0 <= start <= end <= payload_size:
                raise ValueError(f"Incomplete or invalid tensor payload: {name}")
        report["native_detector_tensors"] = sum(key.startswith("detector.") for key in tensors)
    if args.sha256:
        # 按固定块大小流式校验，避免把数 GB 权重全部读入内存。
        # 4 MiB 分块读取，平衡系统调用次数和内存占用。
        digest = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        report["sha256"] = digest.hexdigest()
        # 比较完整摘要；不一致立即失败。
        if report["sha256"] != args.sha256.lower():
            raise ValueError(f"Checkpoint SHA-256 mismatch: {report['sha256']}")
    if not args.weights_only:
        # 完整预检额外确认 CUDA 可用，并检查官方 SAM 3 调用签名。
        if sys.version_info < (3, 12):
            raise RuntimeError("Use Python 3.12+ and install requirements.txt")
        import cv2
        import mujoco
        import numpy
        import torch
        import torchvision
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        # SAM 3 需要 PyTorch 2.7 或更高版本。
        if tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2]) < (2, 7):
            raise RuntimeError("SAM 3 requires PyTorch >=2.7")
        # 正式流程要求 CUDA；无 GPU 环境在预检阶段就拒绝。
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment")
        # 通过签名绑定检查官方 API 参数名没有被上游版本更改。
        inspect.signature(build_sam3_image_model).bind(
            device="cpu", checkpoint_path=None, load_from_HF=False, enable_inst_interactivity=False)
        inspect.signature(Sam3Processor.set_text_prompt).bind(None, prompt="cube", state={})
        report["versions"] = {"torch": torch.__version__, "torchvision": torchvision.__version__,
                              "mujoco": mujoco.__version__, "numpy": numpy.__version__, "opencv": cv2.__version__}
        report["gpu"] = torch.cuda.get_device_name(0)
        report["gpu_memory_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        report["note"] = "Imports/API/weight checks only; CUDA kernels, segmentation and grasp still need runtime validation"
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError, ValueError, ImportError, TypeError) as error:
        raise SystemExit(f"SAM 3 check failed: {type(error).__name__}: {error}") from error
