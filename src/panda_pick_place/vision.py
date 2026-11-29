"""SAM 3 text-only segmentation and RGB-D localization in the Panda base frame.

The SAM backend sends user-provided text directly to SAM 3. It never calls the
color baseline, generates point/box prompts, or reads simulator object poses.

数据流：RGB 图像 + 文本 -> SAM 3 mask -> 深度反投影 -> link0 点云。
所有目标坐标都由图像几何恢复；仿真真值只在任务结束后用于误差评估。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
from pathlib import Path
import sys
from typing import Any, Protocol

import numpy as np

from .camera import CameraCalibration, RGBDFrame


class PerceptionError(RuntimeError):
    """No sufficiently supported target geometry was found in the image."""


@dataclass(frozen=True)
class Segmentation:
    """一张图像中的一个分割实例。"""

    # 与原图同尺寸的布尔前景 mask。
    mask: np.ndarray
    # 闭区间 bbox=(x_min,y_min,x_max,y_max)。
    bbox: tuple[int, int, int, int]  # inclusive xyxy bounds
    # SAM 后端保存文本 prompt；颜色诊断后端保存选中的像素点。
    prompt: str | tuple[float, float]
    backend: str
    score: float = 1.0


@dataclass(frozen=True)
class TargetCoordinates:
    """控制所需的物体中心、筐底中心及可选物体表面点云。"""

    coor1: np.ndarray  # cube upper face center, in robot base coordinates
    coor2: np.ndarray  # basket inner floor center, in robot base coordinates
    # 目标与筐两个分割实例，键名固定为 cube/basket。
    segments: dict[str, Segmentation]
    # 可选的坐标/点云诊断指标。
    diagnostics: dict[str, Any] = field(default_factory=dict)
    # 通用抓取所需的可见表面点云；方块经典模式可为 None。
    target_points: np.ndarray | None = None

    def as_dict(self) -> dict[str, Any]:
        # 构造所有目标坐标和分割元数据，供 targets.json 使用。
        report = {"Coor1": self.coor1.tolist(), "Coor2": self.coor2.tolist(),
                  "frame": "robot_base", "units": "meters",
                  "Coor1_definition": "cube upper-face center",
                  "Coor2_definition": "basket inner-floor center",
                  "diagnostics": self.diagnostics,
                  "segmentation": {name: {"backend": segment.backend, "score": segment.score,
                                          "bbox_xyxy": list(segment.bbox),
                                          **({"prompt_text": segment.prompt} if isinstance(segment.prompt, str)
                                             else {"prompt_uv": list(segment.prompt)}),
                                          "mask_pixels": int(segment.mask.sum())}
                                   for name, segment in self.segments.items()}}
        # 有表面点云时追加点数定义。
        if self.target_points is not None:
            report["target_point_count"] = int(len(self.target_points))
            report["target_points_definition"] = "visible target surface in robot base frame"
        return report


class Segmenter(Protocol):
    """感知后端的统一接口。"""

    def segment(self, rgb: np.ndarray) -> dict[str, Segmentation]: ...


def _largest_component(binary: np.ndarray, min_pixels: int = 24) -> np.ndarray:
    """Keep the largest 4-connected region without an OpenCV dependency."""
    # 复制前景 mask；遍历过程中会把已访问像素清零。
    remaining = np.asarray(binary, dtype=bool).copy()
    height, width = remaining.shape
    best: list[tuple[int, int]] = []
    # 从每个尚未访问的前景像素启动一次四邻域广度搜索。
    for v, u in zip(*np.nonzero(remaining)):
        if not remaining[v, u]:
            continue
        remaining[v, u] = False
        # (row, column) 存的是像素坐标，不是 x/y 世界坐标。
        component = [(int(v), int(u))]
        cursor = 0
        while cursor < len(component):
            row, column = component[cursor]
            cursor += 1
            for nv, nu in ((row - 1, column), (row + 1, column), (row, column - 1), (row, column + 1)):
                # 只接受图像范围内且尚未访问的相邻前景像素。
                if 0 <= nv < height and 0 <= nu < width and remaining[nv, nu]:
                    remaining[nv, nu] = False
                    component.append((nv, nu))
        # 记录目前最大的连通域。
        if len(component) > len(best):
            best = component
    # 太小的颜色连通域通常只是反光或边缘噪声。
    if len(best) < min_pixels:
        raise PerceptionError(f"Color prompt has only {len(best)} connected pixels; expected >= {min_pixels}")
    # 重新构造只含最大连通域的布尔 mask。
    result = np.zeros_like(remaining)
    rows, columns = np.asarray(best).T
    result[rows, columns] = True
    return result


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """计算包含所有前景像素的闭区间 xyxy 包围盒。"""
    # 取得所有前景像素行列索引。
    rows, columns = np.nonzero(mask)
    if len(rows) == 0:
        raise PerceptionError("Empty segmentation mask")
    # 返回闭区间 xyxy；注意 column 对应 x，row 对应 y。
    return int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())


def _point_on_mask(mask: np.ndarray) -> tuple[float, float]:
    # 取 mask 前景像素并寻找最接近其中位中心的点。
    rows, columns = np.nonzero(mask)
    # The nearest foreground pixel remains a valid positive point even for a ring.
    distances = (rows - np.median(rows)) ** 2 + (columns - np.median(columns)) ** 2
    chosen = int(np.argmin(distances))
    # 颜色后端按 (x, y) 返回，与图像反投影接口一致。
    return float(columns[chosen]), float(rows[chosen])


def color_prompts(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Find the configured blue cube and orange basket's color prompt regions."""
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an H x W x 3 uint8 RGB image")
    # 颜色基线只用于诊断，SAM 路径禁止调用本函数。
    red, green, blue = np.moveaxis(image.astype(np.float32), -1, 0)
    cube = (blue > 60) & (blue > 1.30 * red) & (blue > 1.12 * green)
    basket = (red > 70) & (red > 1.25 * green) & (green > 1.20 * blue)
    prompts = {}
    for name, mask in (("cube", cube), ("basket", basket)):
        try:
            prompts[name] = _largest_component(mask)
        except PerceptionError as error:
            raise PerceptionError(f"Cannot find {name} color prompt: {error}") from error
    return prompts


class ColorSegmenter:
    """Explicit color-only smoke-test backend; never represented as SAM."""

    def segment(self, rgb: np.ndarray) -> dict[str, Segmentation]:
        return {name: Segmentation(mask, _bbox(mask), _point_on_mask(mask), "color")
                for name, mask in color_prompts(rgb).items()}


class SAMSegmenter:
    """SAM 3 adapter: image + two text queries -> cube and basket masks.

    ``bbox`` in Segmentation is an output derived from a predicted mask. No
    geometric prompt is passed to SAM 3, and RGB color thresholds are never used.
    """

    def __init__(self, checkpoint: str | Path | None = None, *, prompt: str,
                 basket_prompt: str = "basket", device: str = "cuda",
                 confidence_threshold: float = 0.5) -> None:
        # 两个文本 prompt 都必须非空，否则无法执行纯文本感知。
        if not prompt.strip() or not basket_prompt.strip():
            raise ValueError("SAM 3 requires nonempty --prompt and --basket-prompt text")
        # 置信度门限必须严格位于 0 和 1 之间。
        if not 0 < confidence_threshold < 1:
            raise ValueError("SAM 3 confidence threshold must be between 0 and 1")
        # 在加载大模型前完成参数、权重格式和 Python 版本检查。
        checkpoint_path = Path(checkpoint).expanduser() if checkpoint is not None else None
        # 显式 checkpoint 必须存在。
        if checkpoint_path is not None and not checkpoint_path.is_file():
            raise FileNotFoundError(f"SAM 3 checkpoint not found: {checkpoint_path}")
        # SAM 1 权重文件名以 sam_vit_ 开头，架构和 SAM 3 不兼容。
        if checkpoint_path is not None and checkpoint_path.name.startswith("sam_vit_"):
            raise ValueError("SAM 1 sam_vit_* weights cannot be used by SAM 3; use sam3.pt")
        # 官方 SAM 3 运行环境要求 Python 3.12+。
        if sys.version_info < (3, 12):
            raise RuntimeError(
                f"SAM 3 requires Python 3.12+ (official supported environment); current Python: "
                f"{sys.executable}. Use a Python 3.12 conda environment and requirements.txt.")
        try:
            # 只在通过版本检查后导入 torch 和 SAM 3，避免无关环境加载 CUDA。
            import torch
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as error:
            # 将导入失败和当前解释器路径写进错误，便于排查环境错配。
            raise ImportError(
                f"SAM 3 import failed in {sys.executable}: {type(error).__name__}: {error}. "
                "Install requirements.txt in this Python 3.12+ environment."
            ) from error
        # 提取主次版本号，检查最小 PyTorch 版本。
        torch_version = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])
        if torch_version < (2, 7):
            raise RuntimeError("SAM 3 requires PyTorch >=2.7; install requirements.txt")
        # 解析用户传入的 cuda/cuda:N 设备字符串。
        try:
            torch_device = torch.device(device)
        except RuntimeError as error:
            raise ValueError(f"Invalid torch device: {device}") from error
        # 本项目明确要求 GPU 推理，不提供静默 CPU 回退。
        if torch_device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("SAM 3 text inference requires an available CUDA GPU in this project")
        # 未写 cuda:N 时使用当前默认 GPU index。
        self.device = torch.device("cuda", torch_device.index if torch_device.index is not None
                                   else torch.cuda.current_device())
        # Test a real kernel before allocating the model; CUDA availability alone
        # does not mean the installed wheel supports a new GPU architecture.
        try:
            torch.zeros(1, device=self.device).add_(1)
            torch.cuda.synchronize(self.device)
        except RuntimeError as error:
            raise RuntimeError(
                f"CUDA kernel check failed on {torch.cuda.get_device_name(self.device)}: {error}. "
                "RTX 50/sm_120 needs a CUDA 12.8 PyTorch build such as requirements.txt."
            ) from error
        self.text_prompts = {"cube": prompt.strip(), "basket": basket_prompt.strip()}
        self.confidence_threshold = confidence_threshold
        # safetensors 需要项目自带的原生加载路径，不能直接交给官方 builder。
        native_safetensors = checkpoint_path is not None and checkpoint_path.suffix == ".safetensors"
        try:
            with torch.cuda.device(self.device):
                # 优先 BF16；老显卡不支持时退回 FP16。
                self._dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                # 先在 CPU 构造官方 image model，减少 GPU 峰值占用。
                self.model = build_sam3_image_model(
                    device="cpu", checkpoint_path=str(checkpoint_path)
                    if checkpoint_path is not None and not native_safetensors else None,
                    load_from_HF=checkpoint_path is None, enable_inst_interactivity=False,
                )
                # .safetensors 文件通过严格键名加载，而不是 torch.load。
                if native_safetensors:
                    self._load_safetensors(self.model, checkpoint_path)
            # 先在主机端转换精度，再搬到 GPU，避免显存中出现完整的 FP32 副本。
            self.model = self._prepare_model(self.model, self.device, self._dtype)
            # processor 保存 device 和默认推理门限，负责文本 prompt 查询。
            self.processor = Sam3Processor(self.model, device=str(self.device),
                                           confidence_threshold=confidence_threshold)
        except Exception as error:
            # 初始化的原始错误作为 cause 保留，外层补充权重与认证建议。
            raise RuntimeError(
                f"SAM 3 initialization failed ({type(error).__name__}): {error}. "
                "For automatic weight download, obtain access to "
                "facebook/sam3 and authenticate with HF_TOKEN or hf auth login; alternatively "
                "pass --checkpoint /path/to/sam3.pt or a native SAM 3 .safetensors checkpoint."
            ) from error
        print(f"SAM 3 device: {self.device}; {torch.cuda.get_device_name(self.device)}; "
              f"torch {torch.__version__}", flush=True)
        print(f"SAM 3 text prompts: {self.text_prompts}", flush=True)

    @staticmethod
    def _prepare_model(model, device, dtype):
        import torch

        # Module.to(dtype=...) 会把复数 RoPE buffer 转成实数并丢失虚部；
        # 因此只对浮点张量调用 half()/bfloat16()。
        if dtype == torch.bfloat16:
            model.bfloat16()
        else:
            model.half()
        # SAM 3 的位置特征以 FP32 进入残差路径，归一化层必须保留 FP32。
        for module in model.modules():
            if isinstance(module, torch.nn.LayerNorm) or type(module).__name__ == "LayerNorm2d":
                module.float()
            # 上游 decoder.forward_ffn 会关闭 autocast 并接收 FP32 残差，
            # 因此两层投影也保留 FP32。
            if type(module).__name__ == "TransformerDecoderLayer":
                module.linear1.float()
                module.linear2.float()
        return model.to(device).eval()

    @staticmethod
    def _load_safetensors(model, checkpoint: Path) -> None:
        """Load native detector.* weights directly, without a second .pt copy.

        The official builder currently torch.loads checkpoint_path, so it cannot
        directly read safetensors despite some mirror model cards suggesting it.
        Transformers-format detector_model.* files use a different architecture.
        """
        from safetensors.torch import load_file

        tensors = load_file(str(checkpoint), device="cpu")
        detector = {key.removeprefix("detector."): value for key, value in tensors.items()
                    if key.startswith("detector.")}
        if not detector:
            raise ValueError(
                "Expected native SAM 3 safetensors keys starting with 'detector.'. "
                "Transformers-format 'detector_model.*' weights are not compatible with this builder."
            )
        incompatible = model.load_state_dict(detector, strict=False)
        if incompatible.missing_keys:
            raise ValueError(
                f"SAM 3 safetensors is missing {len(incompatible.missing_keys)} required model keys: "
                f"{incompatible.missing_keys[:5]}"
            )

    @staticmethod
    def _numpy(value) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu()
            # CUDA autocast can produce bfloat16 scores, which NumPy cannot
            # represent directly. Preserve boolean masks and normalize floats.
            if value.is_floating_point():
                value = value.float()
            value = value.numpy()
        return np.asarray(value)

    def _select_mask(self, output: dict, shape: tuple[int, int], name: str) -> Segmentation:
        """验证 SAM 输出形状，并选择分数最高且足够大的实例。"""
        # SAM 输出可能在 NumPy/torch/半精度上变化，统一转 NumPy。
        masks = self._numpy(output["masks"])
        scores = self._numpy(output["scores"]).reshape(-1)
        # 官方输出常见形状为 (N,1,H,W)，去掉多余单通道维度。
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        # mask 数量、尺寸和 score 数量必须与当前图像严格匹配。
        if masks.ndim != 3 or masks.shape[1:] != shape or len(masks) != len(scores):
            raise PerceptionError(f"Unexpected SAM 3 output shapes: masks={masks.shape}, scores={scores.shape}")
        valid_instances = []
        for mask, score in zip(masks, scores):
            # 掩码阈值固定为 0.5；像素下限用于过滤纹理噪声和极小实例。
            mask = mask > 0.5
            if np.isfinite(score) and score >= self.confidence_threshold and mask.sum() >= 24:
                valid_instances.append((float(score), mask))
        if not valid_instances:
            raise PerceptionError(
                f"SAM 3 found no valid {name} for text {self.text_prompts[name]!r}; "
                "use a more specific object description or adjust --sam-threshold."
            )
        # 多个实例都过门限时选择 SAM 分数最高者。
        score, mask = max(valid_instances, key=lambda item: item[0])
        return Segmentation(mask.copy(), _bbox(mask), self.text_prompts[name], "sam3", score)

    def segment(self, rgb: np.ndarray) -> dict[str, Segmentation]:
        from PIL import Image
        import torch

        # processor 只接受标准 uint8 RGB 图像。
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected an H x W x 3 uint8 RGB image")
        # 同一图像编码一次，依次重置 prompt 后查询目标和筐，避免重复编码图像。
        segments = {}
        with torch.inference_mode(), torch.autocast(
                device_type="cuda", dtype=self._dtype, enabled=self.device.type == "cuda"):
            # PIL preserves H/W correctly in the upstream SAM 3 processor.
            # set_image 生成一次共享 backbone 特征和 prompt state。
            state = self.processor.set_image(Image.fromarray(rgb))
            for name, text in self.text_prompts.items():
                # 每次文本查询前清除上一 prompt 的几何/文本状态。
                self.processor.reset_all_prompts(state)
                # 只传文本 prompt，不传 bbox、点或 mask 几何提示。
                output = self.processor.set_text_prompt(state=state, prompt=text)
                segments[name] = self._select_mask(output, rgb.shape[:2], name)
        return segments

    def close(self) -> None:
        """Release SAM 3 GPU memory before starting GraspGenX.

        The default RTX 4060 Laptop has 8 GB VRAM. GraspGenX runs in a second
        worker, so retaining the 3.4 GB SAM checkpoint plus inference caches
        would leave too little memory for its encoders and diffusion model.
        """
        # 显式断开模型引用并清空 CUDA cache，为 GraspGenX 让出显存。
        self.processor = None
        self.model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def build_segmenter(backend: str = "sam", checkpoint: str | Path | None = None,
                    device: str = "cuda", *, prompt: str | None = None,
                    basket_prompt: str = "basket", confidence_threshold: float = 0.5) -> Segmenter:
    """按后端名称构造感知器；SAM 必须提供非空文本提示。"""
    if backend == "color":
        return ColorSegmenter()
    if backend != "sam":
        raise ValueError("backend must be 'sam' or 'color'")
    if prompt is None or not prompt.strip():
        raise ValueError("--backend sam uses SAM 3 and requires --prompt, e.g. --prompt 'blue cube'")
    return SAMSegmenter(checkpoint, prompt=prompt, basket_prompt=basket_prompt, device=device,
                        confidence_threshold=confidence_threshold)


def locate_targets(frame: RGBDFrame, calibration: CameraCalibration,
                   segmenter: Segmenter, plane_tolerance: float = 0.003) -> TargetCoordinates:
    """Estimate cube top and basket floor from RGB, metric depth and SAM masks.

    Basket height means its *inside bottom*, so the controller can explicitly
    add cube half-height and release clearance. Wall pixels do not set Coor2.z.
    The fixed overhead scene has horizontal cube and basket floor surfaces.
    """
    # RGB、深度与校准分辨率必须完全一致。
    if frame.depth.shape != frame.rgb.shape[:2] or frame.depth.shape != (calibration.height, calibration.width):
        raise ValueError("RGB, depth and calibration image dimensions must match")
    # 一次推理同时得到目标与筐 mask。
    segments = segmenter.segment(frame.rgb)
    mask = segments["cube"].mask
    # 只有 mask 内且深度有效的像素参与反投影。
    valid = mask & np.isfinite(frame.depth) & (frame.depth > 0)
    rows, columns = np.nonzero(valid)
    # 样本太少无法拟合顶面。
    if len(rows) < 24:
        raise PerceptionError("Cube mask has too few valid depth samples")
    points = calibration.backproject(np.column_stack((columns, rows)), frame.depth[rows, columns])
    # 方块模式假设顶面水平，用上分位附近点的中位数估计 Coor1。
    upper_height = float(np.quantile(points[:, 2], 0.90))
    # 仅保留顶层附近点，以排除方块侧面。
    upper_points = points[np.abs(points[:, 2] - upper_height) <= plane_tolerance]
    if len(upper_points) < max(16, 0.10 * len(points)):
        raise PerceptionError("Cube upper face is not a stable horizontal plane")
    # 顶层点云中位数作为 Coor1，减少单个深度噪声影响。
    coor1 = np.median(upper_points, axis=0)
    coor2, basket_diagnostics = _locate_basket(frame, calibration, segments["basket"],
                                               plane_tolerance=plane_tolerance)
    # 记录顶面点数和 z 标准差，便于判断平面质量。
    diagnostics = {"cube_top_plane_pixels": len(upper_points),
                   "cube_top_plane_z_std_m": float(upper_points[:, 2].std()),
                   **basket_diagnostics}
    return TargetCoordinates(coor1, coor2, segments, diagnostics)


def _mask_points(frame: RGBDFrame, calibration: CameraCalibration,
                 mask: np.ndarray, label: str) -> np.ndarray:
    """把 mask 内有效深度像素反投影为 link0 坐标系点云。"""
    # 同时筛选 mask、有限深度和正深度。
    valid = mask & np.isfinite(frame.depth) & (frame.depth > 0)
    # nonzero 返回 row/column，顺序必须与 backproject 的 (u,v) 对应。
    rows, columns = np.nonzero(valid)
    if len(rows) < 24:
        raise PerceptionError(f"{label} mask has too few valid depth samples")
    # column 是 u，row 是 v；逐像素深度传入反投影。
    return calibration.backproject(np.column_stack((columns, rows)),
                                   frame.depth[rows, columns])


def _locate_basket(frame: RGBDFrame, calibration: CameraCalibration,
                   segment: Segmentation,
                   plane_tolerance: float = 0.003) -> tuple[np.ndarray, dict[str, Any]]:
    # 筐的 Coor2 是内底中心，不是包围盒二维中心；先找 3D 筐沿，再采样内部深度。
    # 筐 mask 被反投影到 link0 后，最高一层点近似筐沿。
    basket_points = _mask_points(frame, calibration, segment.mask, "Basket")
    # 95% 高度分位避免少量噪声把筐沿抬得过高。
    rim_height = float(np.quantile(basket_points[:, 2], .95))
    rim_points = basket_points[np.abs(basket_points[:, 2] - rim_height) <= plane_tolerance]
    if len(rim_points) < 16:
        raise PerceptionError("Cannot resolve the basket's horizontal rim")
    # Perspective makes the rim and floor image centres different. Estimate
    # the horizontal centre from the 3-D rim, then sample its interior floor.
    # 用筐沿三维点在 XY 的稳健包围范围估计水平中心。
    rim_bounds = np.quantile(rim_points[:, :2], [.005, .995], axis=0)
    basket_xy = rim_bounds.mean(axis=0)
    x0, y0, x1, y1 = segment.bbox
    # bbox 中心仅用于选择筐内部深度 patch，不直接当作 3D 筐心。
    center_uv = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    # patch 半径取 bbox 短边的 10%，至少 2 像素。
    radius = max(2, int(min(x1 - x0 + 1, y1 - y0 + 1) * 0.10))
    u, v = np.rint(center_uv).astype(int)
    patch = frame.depth[max(0, v - radius):min(calibration.height, v + radius + 1),
                        max(0, u - radius):min(calibration.width, u + radius + 1)]
    # 中心 patch 必须落在同一平面，否则视为被物体或机械臂遮挡。
    floor_depths = patch[np.isfinite(patch) & (patch > 0)]
    if floor_depths.size < 9:
        raise PerceptionError("Basket center patch has too few valid depth samples")
    # 中位深度抑制中心 patch 内少量边缘像素。
    floor_depth = float(np.median(floor_depths))
    # 90/10 分位差衡量中心区域是否处于同一平面。
    depth_spread = float(np.quantile(floor_depths, .9) - np.quantile(floor_depths, .1))
    if depth_spread > 2 * plane_tolerance:
        raise PerceptionError("Basket center is occluded or its floor is not a stable plane")
    # 将中心像素和 floor depth 转回 link0，提取筐底 z。
    floor_height = float(calibration.backproject(center_uv, floor_depth)[2])
    # 筐底必须显著低于筐沿，否则中心被遮挡。
    if rim_height - floor_height <= 2 * plane_tolerance:
        raise PerceptionError("Basket center patch does not resolve an inside floor below its rim")
    # Coor2 的 XY 来自 3D 筐沿中心，z 来自内部底板深度。
    coor2 = np.array([basket_xy[0], basket_xy[1], floor_height])
    floor_center_uv, _ = calibration.project(coor2)
    diagnostics = {"basket_center_uv": floor_center_uv.tolist(),
                   "basket_floor_depth_m": floor_depth,
                   "basket_rim_height_m": rim_height,
                   "basket_rim_plane_pixels": len(rim_points),
                   "basket_floor_depth_spread_m": depth_spread,
                   "basket_floor_patch_radius_pixels": radius}
    return coor2, diagnostics


def locate_grasp_targets(frame: RGBDFrame, calibration: CameraCalibration,
                         segmenter: Segmenter, *, table_clearance: float = 0.004,
                         max_points: int = 8000) -> TargetCoordinates:
    """Segment a generic object and return its visible point cloud.

    No upper-face assumption is made: rocks, gears, bottles and L-shaped
    objects are all represented by their segmented visible surface. Points
    below ``table_clearance`` are discarded as likely support-surface
    contamination.
    """
    # 三路图像尺寸必须一致。
    if frame.depth.shape != frame.rgb.shape[:2] or frame.depth.shape != (
            calibration.height, calibration.width):
        raise ValueError("RGB, depth and calibration image dimensions must match")
    # GraspGenX worker 的最低点云要求是 100。
    if max_points < 100:
        raise ValueError("max_points must be at least 100")
    # 通用抓取直接使用可见表面点云，不对物体形状或顶面做几何假设。
    segments = segmenter.segment(frame.rgb)
    # 目标 mask 转成可见表面点云。
    points = _mask_points(frame, calibration, segments["cube"].mask, "Target")
    # 去掉无效深度以及可能混入 mask 的桌面支撑面点。
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > table_clearance)]
    # 80 点是最低几何估计门槛，低于此值无法形成稳定点云。
    if len(points) < 80:
        raise PerceptionError(
            f"Target has only {len(points)} object-surface points after table filtering; "
            "expected at least 80")
    # Reject rare depth-edge spikes without constraining the object to an
    # assumed shape. The robust centre is a geometric median approximation.
    centre = np.median(points, axis=0)
    radii = np.linalg.norm(points - centre, axis=1)
    radius_limit = float(np.quantile(radii, .995))
    if radius_limit > 0:
        points = points[radii <= radius_limit]
    # 固定点数上限并按原顺序等间隔采样，保证推理时间和结果可复现。
    if len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
        points = points[indices]
    points = np.ascontiguousarray(points, dtype=np.float64)
    lower, upper = np.quantile(points, [.005, .995], axis=0)
    coor2, basket_diagnostics = _locate_basket(
        frame, calibration, segments["basket"])
    diagnostics = {
        "target_point_count": int(len(points)),
        "target_cloud_center_m": np.median(points, axis=0).tolist(),
        "target_cloud_lower_m": lower.tolist(),
        "target_cloud_upper_m": upper.tolist(),
        "target_cloud_extent_m": (upper - lower).tolist(),
        "uses_object_top_plane_assumption": False,
        **basket_diagnostics,
    }
    return TargetCoordinates(np.median(points, axis=0), coor2, segments,
                             diagnostics, target_points=points)


def segmentation_overlay(rgb: np.ndarray, segments: dict[str, Segmentation]) -> np.ndarray:
    """Create a labeled-in-color RGB mask overlay without modifying the input."""
    # 输出叠加图只服务可视化；原 RGB 数组保持不变。
    output = rgb.copy()
    for name, color in (("cube", np.array([0, 255, 255])), ("basket", np.array([255, 0, 255]))):
        segment = segments[name]
        output[segment.mask] = (0.55 * output[segment.mask] + 0.45 * color).astype(np.uint8)
        x0, y0, x1, y1 = segment.bbox
        output[y0:y1 + 1, [x0, x1]] = color
        output[[y0, y1], x0:x1 + 1] = color
        if not isinstance(segment.prompt, str):
            u, v = np.rint(segment.prompt).astype(int)
            output[max(0, v - 3):v + 4, u] = [255, 255, 255]
            output[v, max(0, u - 3):u + 4] = [255, 255, 255]
    return output
