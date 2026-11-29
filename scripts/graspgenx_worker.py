#!/usr/bin/env python3
"""GraspGenX inference worker for the ``graspgenx`` conda environment.

Protocol: 8-byte big-endian JSON length followed by UTF-8 JSON. NumPy arrays
are encoded as base64 ``.npy`` payloads. The inherited stdout is reserved for
the protocol; model logging is redirected to stderr.

本 worker 与主进程解耦，使 GraspGenX 的依赖和 CUDA 生命周期可以独立管理。
"""

from __future__ import annotations

import argparse
from base64 import b64decode, b64encode
import io
import json
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np


def pack_array(array: np.ndarray) -> dict[str, Any]:
    """把连续 NumPy 数组编码为可放进 JSON 的 npy/base64 字段。"""
    # BytesIO 作为内存文件承载 np.save 输出。
    buffer = io.BytesIO()
    # ascontiguousarray 确保跨进程恢复为 C 连续布局。
    np.save(buffer, np.ascontiguousarray(array), allow_pickle=False)
    # base64 的 ASCII 文本可以直接嵌入 JSON。
    return {"dtype": "npy", "data": b64encode(buffer.getvalue()).decode("ascii")}


def unpack_array(value: dict[str, Any]) -> np.ndarray:
    """从 base64 npy 字段恢复数组，并拒绝 pickle payload。"""
    # 先解码 base64，再由 np.load 解析 npy 二进制。
    return np.load(io.BytesIO(b64decode(value["data"])), allow_pickle=False)


def send(payload: dict[str, Any]) -> None:
    """调试用途的标准协议发送；模型启动后会被重定向到专用管道。"""
    # JSON 使用紧凑分隔符，再用 UTF-8 编码。
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    # 8 字节大端无符号整数表示后续 body 长度。
    sys.__stdout__.buffer.write(struct.pack("!Q", len(body)) + body)
    # 立即刷新，主进程才能及时读到整帧。
    sys.__stdout__.buffer.flush()


def receive() -> dict[str, Any] | None:
    """阻塞读取一条完整请求；EOF 返回 None，半包则报错。"""
    # 读取 8 字节长度头；空表示父进程关闭 stdin。
    header = sys.__stdin__.buffer.read(8)
    if not header:
        return None
    if len(header) != 8:
        raise RuntimeError("Truncated request header")
    # 大端协议与发送端 struct.pack("!Q") 对应。
    length = struct.unpack("!Q", header)[0]
    # 按声明长度读取完整 JSON body。
    body = sys.__stdin__.buffer.read(length)
    if len(body) != length:
        raise RuntimeError("Truncated request body")
    # UTF-8 解码后转回 Python dict。
    return json.loads(body.decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--planner", choices=["graspmoe", "diffusion"], default="graspmoe")
    parser.add_argument("--num-grasps", type=int, default=100)
    # config/repo/planner/num-grasps 决定 worker 的模型和输出规模。
    args = parser.parse_args()

    # GraspGenX 加载时会向 stdout 打印配置，必须复制原始协议 fd 后
    # 把所有普通打印重定向到 stderr，防止污染二进制 JSON 帧。
    # 复制原始 stdout fd，后续普通 print 重定向不会污染协议通道。
    protocol_stdout = os.fdopen(os.dup(sys.__stdout__.fileno()), "wb", buffering=0)
    # dup2 stderr 到 stdout，再替换 Python stdout，模型日志全部走 stderr。
    os.dup2(sys.__stderr__.fileno(), sys.__stdout__.fileno())
    sys.stdout = sys.stderr
    globals()["send"] = lambda payload: _send_protocol(protocol_stdout, payload)

    # 把 GraspGenX 源码根目录加入 import 路径。
    repo = Path(args.repo).expanduser().resolve()
    sys.path.insert(0, str(repo))
    from graspgenx.grasp_server import GraspGenXSampler, load_grasp_gen_model
    from graspgenx.samplers import run_planner_on_object
    from graspgenx.serving.types import SweepVolumeParams
    from graspgenx.utils.checkpoint_io import load_model_cfg

    # checkpoint 既可传 release 根目录，也可传 gen/config.yaml。
    root = Path(args.config).expanduser().resolve()
    # 如果用户直接传 gen/config.yaml，向上两级恢复 release 根目录。
    if root.is_file() and root.name == "config.yaml" and root.parent.name == "gen":
        root = root.parent.parent
    if not (root / "gen" / "config.yaml").is_file():
        raise FileNotFoundError(f"Missing {root / 'gen/config.yaml'}")
    if not (root / "dis" / "config.yaml").is_file():
        raise FileNotFoundError(f"Missing {root / 'dis/config.yaml'}")
    # 同时加载 generator 和 discriminator 配置。
    cfg = load_model_cfg(str(root / "gen"), str(root / "dis"))
    # 模型只加载一次，后续请求复用同一 sampler 所需权重。
    shared_model = load_grasp_gen_model(cfg)
    print(f"GraspGenX worker ready with {args.planner}, {args.num_grasps} diffusion candidates",
          file=sys.stderr, flush=True)
    # 模型加载完成后发送 ready，客户端才开始提交点云。
    _send_protocol(protocol_stdout, {"status": "ready", "planner": args.planner,
                                     "num_grasps": args.num_grasps})

    # 持久服务循环：每个请求独立捕获异常，错误不会杀死整个 worker。
    while True:
        # 阻塞等待下一请求；shutdown 或 EOF 正常退出。
        request = receive()
        if request is None or request.get("action") == "shutdown":
            return 0
        try:
            action = request.get("action")
            if action != "infer_object":
                raise ValueError(f"Unsupported action: {action!r}")
            # 解码点云并强制 float32/C 连续，符合 GraspGenX 输入要求。
            points = np.array(unpack_array(request["point_cloud"]),
                              dtype=np.float32, order="C", copy=True)
            if points.ndim != 2 or points.shape[1] != 3 or len(points) < 100:
                raise ValueError(f"point_cloud must be (N,3), N>=100; got {points.shape}")
            # 把 Panda 夹爪扫掠体参数转换成 GraspGenX 内部类型。
            params = SweepVolumeParams.coerce(request["sweep_volume_params"])
            # sampler 复用共享模型权重，只新建本次采样状态。
            sampler = GraspGenXSampler.from_sweep_volume(
                cfg, params, model=shared_model,
                diffusion_grasps=args.num_grasps,
                obb_grasps=max(32, args.num_grasps // 2),
            )
            # 记录不含模型加载的纯推理耗时。
            started = time.monotonic()
            # 执行选定 planner，并把阈值设为 -1 保留全部候选供上层重排。
            grasps, confidence, tags, _ = run_planner_on_object(
                points, sampler, planner=args.planner, grasp_threshold=-1.0,
                num_grasps=args.num_grasps,
                topk_num_grasps=-1 if args.planner == "graspmoe" else args.num_grasps,
                moe_obb_density="sparse",
            )
            # pose/分数编码为数组，分支标签和耗时作为 JSON 元数据。
            _send_protocol(protocol_stdout, {
                "grasps": pack_array(np.asarray(grasps, dtype=np.float32)),
                "confidences": pack_array(np.asarray(confidence, dtype=np.float32)),
                "branch_tags": list(tags),
                "infer_s": float(time.monotonic() - started),
            })
        except Exception as error:
            # 单次推理错误回传客户端，但服务循环继续接收下一条请求。
            import traceback
            traceback.print_exc(file=sys.stderr)
            _send_protocol(protocol_stdout, {
                "error": f"{type(error).__name__}: {error}",
            })


def _send_protocol(stream, payload: dict[str, Any]) -> None:
    """向原始 stdout/专用 fd 写入 8 字节长度头和 UTF-8 JSON。"""
    # 协议帧结构与 receive() 完全对称。
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    stream.write(struct.pack("!Q", len(body)) + body)
    stream.flush()


if __name__ == "__main__":
    raise SystemExit(main())
