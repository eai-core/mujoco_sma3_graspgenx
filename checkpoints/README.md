# 模型权重说明

课程提交包已包含运行所需的 SAM 3 与 GraspGenX 权重。

## SAM 3

本包中的 SAM 3 权重位置：

```text
checkpoints/sam3-mirror/sam3.safetensors
```

本课程验证使用的镜像权重：

```text
文件大小：3,449,860,632 bytes
SHA-256：127037a7a11169c63a210b8e3e9caad24a66abdd65d3a78bbc3a7d8577d57026
```

下载方法见项目根目录 `README.md` 和 `docs/deploy_sam3.md`。

## GraspGenX

本包中的 GraspGenX 权重位置：

```text
checkpoints/graspgenx/release
```

checkpoint 根目录必须包含：

```text
release/gen/config.yaml
release/gen/epoch_*.pth
release/dis/config.yaml
release/dis/epoch_*.pth
```

已包含的 GraspGenX 权重：

```text
gen/epoch_736.pth
size:   1210918342 bytes
sha256: 8b55f31cdb8340a573b4df27b027c15cff326bd6debcb389bf631d2aaab7ac44

dis/epoch_1056.pth
size:   483889478 bytes
sha256: cbf3f3bdb2e4c03fca8486ed24de0e6a8a859e6bd22bce2f1434a610335abd3e
```

也可以通过环境变量指定：

```bash
export GRASPGENX_CHECKPOINT_DIR=/home/hzh/zts_mujoco_sam3/checkpoints/graspgenx/release
export GRASPGENX_REPO=/path/to/GraspGenX
```
