# 组合场景实机验证记录（2026-11-22）

> 本文保留 2026-11-22 的历史调优状态。五种物体的最新最终验收见
> [五物体最终验收（2026-11-28）](five_object_validation_20261128.md)。

## 环境

- GPU：NVIDIA GeForce RTX 4060 Laptop GPU，8 GB
- NVIDIA driver：595.99.02
- 主环境：conda `mujoco_sam3`，Python 3.12，PyTorch 2.10.0+cu128
- GraspGenX worker：conda `graspgenx`，Python 3.10，PyTorch 2.4.1+cu121
- SAM 3：`checkpoints/sam3-mirror/sam3.safetensors`
- GraspGenX：`/home/hzh/GraspGenX/ext/graspgenx_checkpoints/release`

SAM 3 推理后主动释放模型和 CUDA cache，再由独立 worker 加载 GraspGenX，适配 8 GB 显存。

后续已创建并验证单环境 `mujoco_sam3_graspgenx`：同一 Python 3.12 解释器可导入
SAM 3 和 GraspGenX，并在该环境中完成一次真实齿轮抓取。为兼容
`diffusers==0.11.1`，统一环境使用 `huggingface-hub==0.25.2`。

统一环境完整抓取结果：`media/unified_env_gear/result.json`，`success=true`，GraspGenX
抓取分数约 `0.739`。`pip check` 报告无损坏依赖，全部 57 个测试通过。

## 已验证流程

组合场景同时保留岩石、齿轮、梨形物、L 形手柄和窄颈瓶。运行：

```bash
conda run --no-capture-output -n mujoco_sam3 env MUJOCO_GL=egl \
  python run.py --object gear --backend sam \
  --basket-prompt "orange basket" --grasp-backend graspgenx \
  --graspgen-config /home/hzh/GraspGenX/ext/graspgenx_checkpoints/release \
  --graspgen-python /home/hzh/miniconda3/envs/graspgenx/bin/python \
  --sam-threshold 0.2 --grasp-candidates 100 --grasp-attempts 12 \
  --output outputs/gpu_combined_gear
```

结果：SAM 3 正确选出紫色齿轮；GraspGenX 对 533 个滤波后点生成 150 个候选；
执行最高可达候选后，齿轮完整落在筐内。

- `success`: `true`
- 最终中心：`(0.6756, 0.3139, 0.0150) m`
- 筐底高度：`0.015 m`
- 最终速度：约 `1.1e-5 m/s`
- 结果文件：`outputs/gpu_combined_gear/result.json`

MuJoCo GUI 亦以同一流程打开并运行完成，最终显示 `Success: True`。

## 当前限制

同一组合场景中的 L 形手柄和窄颈瓶已完成真实 SAM 3 分割与 GraspGenX 推理，但当前
Panda 平行夹爪在这些物体上的候选接触仍不稳定：

- L 形手柄：部分高分手抓取抬升后失去双指接触。
- 窄颈瓶：高分候选集中在瓶颈顶部，部分候选无法稳定夹持或转往筐上方时 IK 失败。
- 岩石与梨形物仍需继续调优接触几何、抓取深度和候选重排。

因此当前不能把结果宣称为五种物体 5/5 物理抓取成功。项目已经具备组合场景的真实
SAM 3 + GraspGenX + MuJoCo 闭环；通过 `grasps.json`、阶段截图和 `result.json` 可逐项
定位感知、可达性、夹持和最终放置问题。
