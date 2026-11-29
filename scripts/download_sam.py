#!/usr/bin/env python3
"""Download authorized SAM 3 weights; never substitute SAM 1 weights.

下载成功后生成接收文件记录大小和 SHA-256；--verify-only 可在无网络环境中
重新确认权重没有损坏。
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    """流式计算大文件摘要，限制峰值内存。"""
    # 大权重按 4 MiB 块流式计算。
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None) -> int:
    """执行下载或仅校验已有权重。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'checkpoints/sam3.pt')
    parser.add_argument('--verify-only', action='store_true', help='Compare an existing file against its saved download receipt')
    args = parser.parse_args(argv)
    # 规范化权重路径，并在同一目录生成接收单。
    output = args.output.expanduser().resolve()
    receipt = output.with_suffix(output.suffix + '.json')
    # 校验模式不连接网络，只比较现有文件和接收单。
    if args.verify_only:
        if not output.is_file() or not receipt.is_file():
            parser.error(f'Checkpoint and receipt are required: {output}, {receipt}')
        # 接收单中的摘要来自上次完整下载。
        expected = json.loads(receipt.read_text())['sha256']
        if sha256(output) != expected:
            raise RuntimeError(f'SAM 3 checkpoint checksum mismatch: {output}')
        print(f'SAM 3 checksum verified: {output}')
        return 0
    # Hugging Face Hub 负责认证和缓存；项目只接受官方 facebook/sam3 仓库。
    try:
        from huggingface_hub import hf_hub_download
        output.parent.mkdir(parents=True, exist_ok=True)
        # 本地缓存可避免重复下载数 GB 权重。
        cached = Path(hf_hub_download(repo_id='facebook/sam3', filename='sam3.pt',
                                      local_dir=str(output.parent)))
    except Exception as error:
        raise RuntimeError(
            f'Cannot download SAM 3: {error}. Request access at '
            'https://huggingface.co/facebook/sam3 and authenticate using HF_TOKEN or '
            'hf auth login. If you already have sam3.pt, use run.py --checkpoint /path/to/sam3.pt.'
        ) from error
    # 将缓存文件复制到用户指定位置，并在旁边保存校验接收单。
    # 用户指定输出路径与缓存路径不同时复制一份。
    if cached != output:
        shutil.copy2(cached, output)
    # 写入模型、仓库、文件名、大小和最终摘要，供离线复核。
    receipt.write_text(json.dumps({'model': 'sam3', 'repository': 'facebook/sam3',
                                   'filename': 'sam3.pt', 'size_bytes': output.stat().st_size,
                                   'sha256': sha256(output)}, indent=2) + '\n')
    print(f'Downloaded SAM 3: {output}')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
