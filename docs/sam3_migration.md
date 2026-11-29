# SAM 3 文本提示代码验收（2026-10-18）

单方块项目的 SAM 后端已切换到 SAM 3。六方块分拣项目保留原有实现。用户要求本机只完成代码、编译和检查，将完整模型推理与抓放留到另一台显存充足的电脑。

## 最终输入流程

```text
当前 RGB + --prompt / --basket-prompt
    → SAM 3 输出物体掩码
    → 掩码 + 深度 + 相机标定计算三维目标
    → 原 Panda 接触抓放控制器
```

SAM 路径只调用官方 set_image()、reset_all_prompts()、set_text_prompt()。没有坐标提示、前景点、候选点、输入框、颜色提示或 Grounding DINO。图像特征每帧只编码一次，两个角色分别查询文本。只从输出实例中选择有效高分掩码；没有目标则明确失败，不回退到颜色分割。

输出包围框来自预测掩码，用于日志和筐底面采样，不送回模型。机械臂三维运动目标由掩码与 RGB-D 计算；仿真物体真值仅在感知完成后用于误差评估和最终放置评估。

## 权重与加载改进

- 自动识别项目 checkpoints/ 和 checkpoints/sam3-mirror/ 下的原生权重，--checkpoint 接受文件或目录，显式路径优先。
- safetensors 直接读取 detector.*，不生成额外 .pt；缺少必需参数会报错，Transformers detector_model.* 格式明确拒绝。
- 权重先在主机加载，再以 BF16/FP16 移到选定 GPU；保留复数旋转位置编码和 FP32 归一化参数，推理使用 autocast。该优化不保证 4GB 显存可运行。
- 初始化检查实际 CUDA kernel；错误包含实际 Python 路径和原始异常。
- result.json、targets.json 记录文本、模型、权重、设备和模型输入类型。
- scripts/check_sam3.py 检查权重、SHA-256、依赖导入、API 与设备信息，不加载大模型、不执行图像推理。
- 安装脚本发现本地权重时复用，不再重复触发官方授权下载。

## 已完成检查

- Python 3.12 下代码编译、CLI 参数检查、shell 语法检查通过。
- Python 3.12 下完整测试 **43 passed**：覆盖相机与 RGB-D 几何、真实接触控制、文本接口隔离、灰度图不触发颜色提示、无目标/低分处理、提示清理、模型输出选择、BF16 转 NumPy、本地权重及目录解析、必需键校验、半精度保留复数位置编码与 FP32 归一化、部署检查发现截断文件及错误哈希。
- 固定版本 SAM 3 的真实 builder、processor 导入及文本方法签名检查通过；这一步没有运行模型推理。
- 已下载 sam3.safetensors 大小 **3,449,860,632 字节**，SHA-256 校验通过：127037a7a11169c63a210b8e3e9caad24a66abdd65d3a78bbc3a7d8577d57026。
- 原生参数结构检查：1156 个 detector 张量，1134 个模型必需键全部存在且形状匹配；另外 22 个 detector 键为 image model 不使用的参数，按官方宽松加载策略忽略。

检查报告：[verification.json](../outputs/sam3_migration/verification.json)；测试报告：[pytest.xml](../outputs/sam3_verified/checks/pytest.xml)。

测试使用 /var/tmp/robot-sam3/verify-env（Python 3.12.13、MuJoCo 3.12.0、NumPy 1.26.4、OpenCV 4.11.0、PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128）。临时环境复用既有 Python 3.12 的 Torch，未修改原 mujoco、lerobot 环境；requirements.txt 现已按该 Python 3.12 验证环境实际使用的项目依赖导出，固定 PyTorch 2.10.0+cu128 / torchvision 0.25.0+cu128；未导出基础 lerobot 环境中与本项目无关的包。该清单尚未在另一台电脑的全新环境中重装验收。

## 验收范围

本机 GTX 1650 Ti 只有 4GB 显存，先前真实模型试运行在图像分割阶段显存不足。按用户最新要求，已停止继续推理试验。最终版本的真实文本分割质量和 SAM 3 驱动完整抓放 **尚未验收**，需在目标机器执行 [部署说明](deploy_sam3.md) 中的感知与 GUI 命令。

接口替身测试、原控制器接触回归以及历史 SAM 1 的 10/10 结果，均不作为 SAM 3 抓放成功率证明。

当前 checkpoints/sam3-mirror 链接到 /var/tmp/robot-sam3/sam3-mirror。迁移项目必须跟随软链接复制实际文件，避免另一台电脑找不到权重。

## 固定来源

- [官方 SAM 3 源码](https://github.com/facebookresearch/sam3/tree/7f473cfd983d5eb43040ff608f66bff0d7bdcb53)
- [固定版本文本 processor](https://github.com/facebookresearch/sam3/blob/7f473cfd983d5eb43040ff608f66bff0d7bdcb53/sam3/model/sam3_image_processor.py)
- 用户已下载的 [AEmotionStudio/sam3 镜像](https://huggingface.co/AEmotionStudio/sam3)
