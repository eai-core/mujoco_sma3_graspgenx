# 单方块项目 GPU 切换（2026-10-17）

`zts_mujoco` 和 `zts_mujoco_sort` 共用 `/home/robot/miniconda3/envs/mujoco`，已安装 PyTorch 2.6.0+cu118、torchvision 0.21.0+cu118；实测 CUDA 可用，显卡为 GTX 1650 Ti。

本项目 CLI、SAM 构建接口和坐标验收脚本默认设备均改为 CUDA。启动打印实际显卡与模型设备，结果 JSON 和验收元数据记录 `cuda:0`。安装脚本、SAM 依赖和 `dependence/requirements.txt` 已同步，默认安装 CUDA 构建。新增一键 GUI 脚本直接使用共享环境解释器。

验证结果：

- 默认 SAM + EGL 完整抓放成功。
- 默认 SAM + GUI 的跟踪复验及未经插桩的原命令复验均成功。
- 固定 10 个位置的 GPU 验收为 **10/10 成功**，全部使用 `cuda:0`。
- 原有项目测试 **17 passed**，共享环境 pip check 通过。

首次 GUI 运行出现一次 IK 失败，保留在 `outputs/gpu_migration/default_gui.log`；随后两次 GUI 复验未复现。该异常原因尚未确定；本次未修改控制算法或放宽成功判据。

```bash
cd /home/robot/zts_files/zts_mujoco
bash run_gui.sh
```

手动使用共享 conda 环境：

```bash
source /home/robot/miniconda3/etc/profile.d/conda.sh
conda activate mujoco
cd /home/robot/zts_files/zts_mujoco
python run.py --viewer --realtime --keep-open
python scripts/validate_positions.py --positions-file configs/validation_10.json \
  --output outputs/gpu_validation_10
```

SAM 推理使用 GPU；RGB-D 坐标换算及 MuJoCo 动力学使用 CPU。

[环境与源文件记录](../outputs/gpu_migration/verification.json)、[GUI 结果](../outputs/gpu_migration/gui_final/result.json)、[GUI 日志](../outputs/gpu_migration/gui_final.log)、[离屏结果](../outputs/gpu_migration/default_egl/result.json)、[10 次 GPU 验收](../outputs/gpu_migration/positions_10/summary.json)、[测试日志](../outputs/gpu_migration/pytest.log)。
