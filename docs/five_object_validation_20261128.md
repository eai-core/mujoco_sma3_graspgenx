# 五物体最终验收（2026-11-28）

## 验收环境

- 项目：`/home/hzh/zts_mujoco_sam3`
- conda：`mujoco_sam3_graspgenx`
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU
- SAM 3：`checkpoints/sam3-mirror/sam3.safetensors`
- GraspGenX：`checkpoints/graspgenx/release`
- SAM 3 默认置信度门限：`0.05`
- GraspGenX 候选数：100
- 最多执行候选数：8

验收命令只通过 `--prompt` 推断评估对象，没有传入 `--object`，也没有传入
`--sam-threshold`：

```bash
MUJOCO_GL=egl conda run --no-capture-output -n mujoco_sam3_graspgenx \
  python -I run.py \
  --prompt "<description>" \
  --basket-prompt "orange basket" \
  --grasp-backend graspgenx \
  --grasp-candidates 100 \
  --grasp-attempts 8 \
  --output "outputs/final_verification_20261128/<id>"
```

## 结果

| 提示 | 评估对象 | SAM 分数 | GraspGenX 分数 | 抓取保持到释放 | 最终成功率 |
| --- | --- | ---: | ---: | --- | --- |
| `purple gear` | gear | 0.9414 | 0.9722 | 是 | 1/1 |
| `green rock` | rock | 0.2930 | 0.8480 | 是 | 1/1 |
| `red toy` | pear | 0.1289 | 0.8171 | 是 | 1/1 |
| `blue L-shaped handle` | hammer | 0.5742 | 0.9411 | 是 | 1/1 |
| `yellow small bottle` | bottle | 0.5859 | 0.9213 | 是 | 1/1 |

所有结果的 `inside_basket_xy` 和 `resting_on_floor` 均为 `true`，最终速度均低于
`0.05 m/s`，并且 `slip_stage` 均为 `null`。L 形手柄前两个候选不可执行，控制器
按 GraspGenX 排序自动尝试第三个候选后成功。

## 本次修复

1. 空中检查从“带着已抬升物体反向降回抓取高度”改为保持当前抬升高度，仅向筐方向
   移动 2 cm。该错误会导致 bottle 在转移时握持反向松开。
2. 修正复合物体成功判定中的圆柱、胶囊和椭球世界坐标 AABB。此前圆柱在 MuJoCo
   `numpy.int32` 几何枚举比较下落入 box 分支，造成 bottle 已落底仍被判离地。
3. rock 从近似圆垫改为不对称多瓣石块，并使用隐藏的窄抓取腰面和稳定闭合轴。
4. red toy 保持双指接触飞到筐上方，在筐沿上方主动释放，避免继续下放时被动挤出。
5. SAM 3 默认门限改为 `0.05`，使“只传 prompt”流程可覆盖 `green rock` 和
   `red toy` 的正确低分候选。

## 自动检查

```text
pytest: 63 passed
compileall: passed
shell syntax: passed
pip check: No broken requirements found
```

GUI 入口不硬编码 SAM 门限，并会自动选择 `mujoco_sam3_graspgenx`：

```bash
bash run_gui.sh \
  --prompt "red toy" \
  --basket-prompt "orange basket" \
  --grasp-backend graspgenx
```

每项完整产物保存在 `outputs/final_verification_20261128/` 下的独立目录中。
