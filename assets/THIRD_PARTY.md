# 第三方模型与场景来源

`robots/franka_emika_panda/` 来自 Google DeepMind 的
[MuJoCo Menagerie / Franka Emika Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/8161bba264d7fa7c99ca301e91e7fb44737676ad/franka_emika_panda)，
固定提交为 `8161bba264d7fa7c99ca301e91e7fb44737676ad`。
模型采用 Apache-2.0 许可证，完整许可证与上游说明分别保留在
`robots/franka_emika_panda/LICENSE` 和 `robots/franka_emika_panda/README.md`。
`manifest.json` 记录原始文件的 SHA256，下载器每次运行会验证已有文件。

`robots/franka_emika_panda/panda.xml` 是未修改的官方原件。
`panda_scene.xml` 由 `../scripts/download_assets.py` 从原件生成，仅做以下改动：

- 调整网格相对路径，让顶层 `scene.xml` 能加载。
- 删除原机器人独立场景的关键帧，在 `scene.xml` 中为新增方块自由关节定义完整关键帧。
- 在 `hand` 上增加 `tcp` site，局部位置 `(0, 0, 0.1034)` 米；这是指腹附近的夹持中心。
- 给两侧指腹碰撞体命名并设置摩擦参数，以支持接触抓取。

关节、惯性、视觉/碰撞网格、夹爪联动约束及原厂模型的位置控制执行器保持上游定义。
`scene.xml` 中的桌子、蓝方块、五面橙色容器和相机由本项目创建，没有复制教程的场景资产。
用户提供的 [lerobot-mujoco-tutorial](https://github.com/jeongeun980906/lerobot-mujoco-tutorial)
作为任务背景参考；本场景直接使用官方 Panda 模型，不依赖教程仓库。

恢复缺失资产：`python scripts/download_assets.py`。
只校验原始资产且不访问网络：`python scripts/download_assets.py --verify`。
