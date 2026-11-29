"""RGB-D geometry and the SAM 3 text-only contract, without model downloads."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from panda_pick_place.camera import CameraCalibration, RGBDFrame
from panda_pick_place.cli import main, parser, resolve_checkpoint
from panda_pick_place.vision import (
    ColorSegmenter, PerceptionError, SAMSegmenter, build_segmenter,
    locate_targets, segmentation_overlay,
)


def synthetic_scene():
    """构造蓝色目标、橙色筐及不同深度的确定性 RGB-D 场景。"""
    rgb = np.full((120, 160, 3), 100, dtype=np.uint8)
    depth = np.full((120, 160), 1.35)
    rgb[80:92, 65:77] = [20, 40, 200]
    depth[80:92, 65:77] = 1.31
    rgb[25:56, 95:131] = [230, 110, 20]
    depth[25:56, 95:131] = 1.25
    depth[30:51, 100:126] = 1.335
    T = np.diag([1., -1., -1., 1.])
    T[:3, 3] = [.4, 0, 1.35]
    K = np.array([[100., 0, 79.5], [0, 100., 59.5], [0, 0, 1.]])
    return RGBDFrame(rgb, depth), CameraCalibration(160, 120, K, T)


def test_cube_top_and_basket_floor_correct_perspective_center():
    # 透视相机下图像中心与三维筐心不同，必须从深度反投影得到 Coor2。
    frame, calibration = synthetic_scene()
    result = locate_targets(frame, calibration, ColorSegmenter())
    expected_cube = calibration.backproject([70.5, 85.5], 1.31)
    expected_rim = calibration.backproject([112.5, 40.], 1.25)
    # Coor1 必须是蓝块顶面的三维反投影中心。
    np.testing.assert_allclose(result.coor1, expected_cube, atol=1e-12)
    # Coor2 使用筐沿 XY 与内部底板 z。
    np.testing.assert_allclose(result.coor2, [*expected_rim[:2], .015], atol=1e-12)
    wrong_center = calibration.backproject([112.5, 40.], 1.335)
    # 若误用筐沿深度代替底板深度，XY 会产生明显偏差。
    assert np.linalg.norm(wrong_center[:2] - result.coor2[:2]) > .02


def test_occluded_basket_floor_is_rejected():
    # 筐底中心出现明显前景遮挡时，应拒绝不可靠释放目标。
    frame, calibration = synthetic_scene()
    frame.depth[38:40, 109:116] = .6
    # 深度突变超过平面阈值，应拒绝该筐底。
    with pytest.raises(PerceptionError, match="occluded"):
        locate_targets(frame, calibration, ColorSegmenter())


def test_sam_requires_text_and_never_falls_back_to_color(tmp_path):
    # SAM 后端没有文本输入时必须报错，禁止静默退回颜色阈值。
    # SAM 后端缺少文本时必须报参数错误。
    with pytest.raises(ValueError, match="--prompt"):
        build_segmenter("sam")
    # 缺失 checkpoint 必须报文件错误。
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        build_segmenter("sam", tmp_path / "missing.pt", prompt="cube")
    # 只有显式选择 color 才返回颜色诊断后端。
    assert isinstance(build_segmenter("color"), ColorSegmenter)


def test_sam1_checkpoint_is_rejected(tmp_path):
    checkpoint = tmp_path / "sam_vit_b_01ec64.pth"
    checkpoint.touch()
    # SAM 1 文件名应在模型加载前被识别并拒绝。
    with pytest.raises(ValueError, match="SAM 1"):
        SAMSegmenter(checkpoint, prompt="cube")


def test_sam3_reports_unsupported_python_before_model_import(monkeypatch):
    monkeypatch.setattr(sys, "version_info", (3, 10))
    # 错误 Python 版本必须在导入模型前失败。
    with pytest.raises(RuntimeError, match="Python 3.12"):
        SAMSegmenter(prompt="cube")


class FakeProcessor:
    """Implements only the upstream text API; geometric prompting is unavailable."""
    def __init__(self, scores=(.9,), empty_for=None):
        self.scores = scores
        self.empty_for = empty_for
        # 记录调用顺序和次数，用于验证每张图只编码一次、每个 prompt 都重置。
        self.queries = []
        self.images = 0
        self.resets = 0

    def set_image(self, image):
        assert isinstance(image, Image.Image)
        assert image.mode == "RGB"
        self.shape = (image.height, image.width)
        self.images += 1
        return {"backbone_out": {}}

    def reset_all_prompts(self, state):
        assert "backbone_out" in state
        state.pop("geometric_prompt", None)
        state.pop("masks", None)
        self.resets += 1

    def set_text_prompt(self, *, state, prompt):
        assert "geometric_prompt" not in state
        self.queries.append(prompt)
        count = 0 if prompt == self.empty_for else len(self.scores)
        masks = np.zeros((count, 1, *self.shape), dtype=bool)
        if count:
            if prompt == "small blue cube":
                masks[:, 0, 80:92, 65:77] = True
            else:
                masks[:, 0, 25:56, 95:131] = True
        state["geometric_prompt"] = "upstream empty placeholder"
        state["masks"] = masks
        state["scores"] = np.array(self.scores[:count])
        return state


def fake_segmenter(monkeypatch, **kwargs):
    # 用轻量假 torch/processor 实例绕过 CUDA 和 SAM 权重。
    fake_torch = SimpleNamespace(inference_mode=nullcontext, autocast=lambda **kw: nullcontext())
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    segmenter = object.__new__(SAMSegmenter)
    segmenter.processor = FakeProcessor(**kwargs)
    segmenter.device = SimpleNamespace(type="cuda")
    segmenter._dtype = object()
    segmenter.text_prompts = {"cube": "small blue cube", "basket": "orange basket"}
    segmenter.confidence_threshold = .5
    return segmenter


def test_text_queries_only_and_rgbd_geometry(monkeypatch):
    import panda_pick_place.vision as vision
    frame, calibration = synthetic_scene()
    reference = locate_targets(frame, calibration, ColorSegmenter())
    # Even on a grayscale image, no color prompt or point computation may run.
    frame.rgb[:] = 100
    # 任何颜色/点提示路径被调用都立即失败，证明 SAM 契约是纯文本。
    def forbidden(*args, **kwargs):
        raise AssertionError("SAM 3 called a color/point helper")
    monkeypatch.setattr(vision, "color_prompts", forbidden)
    monkeypatch.setattr(vision, "_point_on_mask", forbidden)
    segmenter = fake_segmenter(monkeypatch)
    result = locate_targets(frame, calibration, segmenter)
    # 灰度化 RGB 后坐标仍由深度与 mask 决定，应与颜色基线一致。
    np.testing.assert_allclose(result.coor1, reference.coor1)
    np.testing.assert_allclose(result.coor2, reference.coor2)
    # 同一图像只编码一次。
    assert segmenter.processor.images == 1
    # 两个 prompt 各重置一次状态。
    assert segmenter.processor.resets == 2
    # 查询顺序必须是目标文本、筐文本。
    assert segmenter.processor.queries == ["small blue cube", "orange basket"]
    report = result.as_dict()["segmentation"]
    # 结果必须明确标记为 sam3，而非颜色后端。
    assert report["cube"]["backend"] == "sam3"
    # 报告保留原始文本 prompt。
    assert report["cube"]["prompt_text"] == "small blue cube"
    # 纯文本路径不能生成 prompt 像素点。
    assert "prompt_uv" not in report["cube"]
    # 叠加图尺寸与原 RGB 一致。
    assert segmentation_overlay(frame.rgb, result.segments).shape == frame.rgb.shape


def test_no_text_match_is_reported_without_color_fallback(monkeypatch):
    # 文本无匹配时只报告感知错误，不读取 RGB 颜色作为兜底。
    frame, _ = synthetic_scene()
    segmenter = fake_segmenter(monkeypatch, empty_for="small blue cube")
    # 无匹配时必须错误信息中带原 prompt。
    with pytest.raises(PerceptionError, match="small blue cube"):
        segmenter.segment(frame.rgb)


def test_highest_confidence_instance_is_selected(monkeypatch):
    # 同 prompt 多实例时选择最高 SAM 分数。
    frame, _ = synthetic_scene()
    segmenter = fake_segmenter(monkeypatch, scores=(.55, .95, .8))
    # 三个实例中最高分 0.95 被选中。
    assert segmenter.segment(frame.rgb)["cube"].score == .95


def test_low_confidence_or_tiny_masks_are_rejected(monkeypatch):
    # 低于门限或少于 24 像素的 mask 不构成有效目标。
    frame, _ = synthetic_scene()
    segmenter = fake_segmenter(monkeypatch, scores=(.2,))
    # 0.2 分低于 0.5 门限。
    with pytest.raises(PerceptionError, match="no valid cube"):
        segmenter.segment(frame.rgb)
    output = {"masks": np.ones((1, 1, 2, 2)), "scores": np.array([.95])}
    # 2x2 mask 少于 24 像素。
    with pytest.raises(PerceptionError, match="no valid cube"):
        segmenter._select_mask(output, (2, 2), "cube")


def test_cli_accepts_manual_text_and_rejects_missing_prompt(tmp_path, capsys):
    # CLI 允许显式文本；SAM 模式缺少 prompt 时在写 result 前退出。
    args = parser().parse_args(["--backend", "sam", "--prompt", "blue cube",
                               "--basket-prompt", "orange basket", "--viewer",
                               "--realtime", "--keep-open", "--output", str(tmp_path)])
    # CLI 必须保留用户文本和筐提示。
    assert args.prompt == "blue cube"
    assert args.basket_prompt == "orange basket"
    assert args.checkpoint is None
    with pytest.raises(SystemExit) as error:
        main(["--backend", "sam", "--output", str(tmp_path)])
    # 缺少 prompt 属于参数错误。
    assert error.value.code == 2
    assert "requires --prompt" in capsys.readouterr().err
    # 参数错误不能创建结果文件。
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("threshold", ["0", "1", "nan"])
def test_cli_rejects_invalid_threshold(threshold, capsys):
    # 门限必须严格位于 (0, 1)，nan 也不允许。
    with pytest.raises(SystemExit) as error:
        main(["--prompt", "cube", "--sam-threshold", threshold])
    # 非法门限必须以 argparse 错误退出。
    assert error.value.code == 2
    assert "--sam-threshold" in capsys.readouterr().err


@pytest.mark.parametrize('local_checkpoint', [None, 'sam3.pt', 'sam3.safetensors'])
def test_constructor_uses_official_text_model_api(monkeypatch, tmp_path, local_checkpoint):
    from unittest.mock import Mock
    import types
    monkeypatch.setattr(sys, 'version_info', (3, 12, 0))
    device = SimpleNamespace(type='cuda', index=0)
    fake_cuda = SimpleNamespace(is_available=lambda: True, current_device=lambda: 0,
                                synchronize=Mock(), get_device_name=lambda d: 'test GPU',
                                is_bf16_supported=lambda: True, device=lambda d: nullcontext())
    fake_torch = SimpleNamespace(__version__='2.7.1+cu128', cuda=fake_cuda,
                                 device=lambda *args: device, zeros=Mock(),
                                 bfloat16='bf16', float16='fp16')
    # 断言只调用官方 image builder 和文本 processor 接口。
    model = Mock()
    model.to.return_value = model
    model.eval.return_value = model
    model.modules.return_value = []
    builder = Mock(return_value=model)
    processor_factory = Mock()
    modules = {
        'torch': fake_torch,
        'sam3': types.ModuleType('sam3'),
        'sam3.model': types.ModuleType('sam3.model'),
        'sam3.model_builder': types.ModuleType('sam3.model_builder'),
        'sam3.model.sam3_image_processor': types.ModuleType('sam3.model.sam3_image_processor'),
    }
    modules['sam3.model_builder'].build_sam3_image_model = builder
    modules['sam3.model.sam3_image_processor'].Sam3Processor = processor_factory
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    checkpoint = tmp_path / local_checkpoint if local_checkpoint else None
    if checkpoint: checkpoint.touch()
    safe_loader = Mock()
    monkeypatch.setattr(SAMSegmenter, '_load_safetensors', safe_loader)
    segmenter = SAMSegmenter(checkpoint, prompt='  blue cube  ', basket_prompt='orange basket')
    # prompt 首尾空白被去除，并映射到固定两个查询键。
    assert segmenter.text_prompts == {'cube': 'blue cube', 'basket': 'orange basket'}
    builder.assert_called_once_with(device='cpu', checkpoint_path=str(checkpoint)
                                    if checkpoint and checkpoint.suffix != '.safetensors' else None,
                                    load_from_HF=checkpoint is None, enable_inst_interactivity=False)
    fake_torch.zeros.assert_called_once_with(1, device=device)
    processor_factory.assert_called_once_with(model, device=str(device), confidence_threshold=.5)
    model.eval.assert_called_once()
    model.to.assert_called_once_with(device)
    model.bfloat16.assert_called_once_with()
    if checkpoint and checkpoint.suffix == '.safetensors':
        safe_loader.assert_called_once_with(model, checkpoint)
    else:
        safe_loader.assert_not_called()


def test_bfloat16_scores_are_converted_before_numpy():
    # BF16 tensor 先转 FP32，避免 NumPy 不支持的 dtype。
    torch = pytest.importorskip('torch')
    scores = SAMSegmenter._numpy(torch.tensor([.75], dtype=torch.bfloat16))
    # BF16 分数先升到 FP32。
    assert scores.dtype == np.float32
    # 数值保持不变。
    np.testing.assert_array_equal(scores, [.75])
    masks = SAMSegmenter._numpy(torch.tensor([True, False]))
    # 布尔 mask 保持布尔 dtype。
    assert masks.dtype == np.bool_


@pytest.mark.parametrize('dtype_name', ['float16', 'bfloat16'])
def test_precision_conversion_preserves_complex_rotary_frequencies(dtype_name):
    # 精度转换必须保留复数 RoPE 和 FP32 LayerNorm。
    torch = pytest.importorskip('torch')
    model = torch.nn.Linear(2, 2)
    frequencies = torch.tensor([1 + 2j, 3 - 4j], dtype=torch.complex64)
    model.register_buffer('freqs_cis', frequencies.clone())
    model.add_module('norm', torch.nn.LayerNorm(2))
    dtype = getattr(torch, dtype_name)
    result = SAMSegmenter._prepare_model(model, torch.device('cpu'), dtype)
    # 普通权重跟随目标低精度，LayerNorm 保持 FP32。
    assert result.weight.dtype == dtype
    assert result.norm.weight.dtype == torch.float32
    # 复数 RoPE 保持 complex64 且数值不丢失。
    assert result.freqs_cis.dtype == torch.complex64
    torch.testing.assert_close(result.freqs_cis, frequencies)
    assert not result.training


@pytest.mark.parametrize('relative', ['sam3.pt', 'sam3.safetensors', 'sam3-mirror/sam3.safetensors'])
def test_checkpoint_auto_discovery_including_native_mirror(monkeypatch, tmp_path, relative):
    # 自动发现应同时支持项目根目录和 sam3-mirror 子目录。
    import panda_pick_place.cli as cli
    monkeypatch.setattr(cli, 'ROOT', tmp_path)
    checkpoint = tmp_path / 'checkpoints' / relative
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    # 默认搜索和显式父目录都应返回该权重。
    assert resolve_checkpoint(None) == checkpoint
    assert resolve_checkpoint(checkpoint.parent) == checkpoint


def test_checkpoint_resolution_prioritizes_explicit_path_and_never_downloads_for_bad_directory(monkeypatch, tmp_path):
    # 显式权重路径优先；显式坏目录应立即报错而不是联网下载。
    import panda_pick_place.cli as cli
    monkeypatch.setattr(cli, 'ROOT', tmp_path)
    # 空目录返回 None，由下载流程决定后续行为。
    assert resolve_checkpoint(None) is None
    missing_file = tmp_path / 'missing.pt'
    # 显式文件路径原样返回，不在本地四处搜索。
    assert resolve_checkpoint(missing_file) == missing_file
    # 显式目录存在但没有权重时必须报错。
    with pytest.raises(FileNotFoundError, match='No sam3.pt'):
        resolve_checkpoint(tmp_path)
    local = tmp_path / 'checkpoints/sam3.pt'
    local.parent.mkdir()
    local.touch()
    mirror = tmp_path / 'checkpoints/sam3-mirror/sam3.safetensors'
    mirror.parent.mkdir()
    mirror.touch()
    # 根目录权重优先于 mirror。
    assert resolve_checkpoint(None) == local
    # 显式 mirror 父目录仍能解析到 safetensors。
    assert resolve_checkpoint(mirror.parent) == mirror


@pytest.mark.parametrize('explicit', [False, True])
def test_cli_reuses_local_checkpoint_and_honors_override(monkeypatch, tmp_path, explicit):
    # 默认复用随项目分发的本地权重，--checkpoint 覆盖时使用指定文件。
    import panda_pick_place.cli as cli
    import panda_pick_place.vision as vision
    monkeypatch.setattr(cli, 'ROOT', tmp_path)
    local = tmp_path / 'checkpoints/sam3.pt'
    local.parent.mkdir()
    local.touch()
    scene = tmp_path / 'assets/scene.xml'
    scene.parent.mkdir()
    scene.touch()
    captured = {}
    def intercept(**kwargs):
        captured.update(kwargs)
        raise RuntimeError('stop before model loading')
    monkeypatch.setattr(vision, 'build_segmenter', intercept)
    argv = ['--prompt', 'blue cube']
    custom = tmp_path / 'another/sam3.pt'
    if explicit: argv += ['--checkpoint', str(custom)]
    with pytest.raises(RuntimeError, match='stop before model loading'):
        cli.run(cli.parser().parse_args(argv))
    # 无覆盖时复用本地权重，有覆盖时优先 custom。
    assert captured['checkpoint'] == (custom if explicit else local)


def fake_safetensors_loader(monkeypatch, tensors):
    # 替换真实 safetensors 读取，仅测试键过滤和严格加载逻辑。
    from unittest.mock import Mock
    import types
    package = types.ModuleType('safetensors')
    module = types.ModuleType('safetensors.torch')
    module.load_file = Mock(return_value=tensors)
    monkeypatch.setitem(sys.modules, 'safetensors', package)
    monkeypatch.setitem(sys.modules, 'safetensors.torch', module)
    return module.load_file


def test_native_safetensors_loads_detector_without_tracker_or_conversion(monkeypatch, tmp_path):
    # 原生 detector.* 权重应去掉前缀后加载，不需要生成中间 .pt。
    from unittest.mock import Mock
    tensor = object()
    loader = fake_safetensors_loader(monkeypatch, {'detector.backbone.weight': tensor,
                                                  'tracker.backbone.weight': object()})
    model = Mock()
    model.load_state_dict.return_value = SimpleNamespace(missing_keys=[], unexpected_keys=[])
    path = tmp_path / 'sam3.safetensors'
    SAMSegmenter._load_safetensors(model, path)
    # 原生 loader 从 CPU 读取完整文件。
    loader.assert_called_once_with(str(path), device='cpu')
    # 只保留 detector.* 并去掉前缀，tracker.* 不进入模型。
    model.load_state_dict.assert_called_once_with({'backbone.weight': tensor}, strict=False)
    # 不应生成临时 .pt 副本。
    assert not list(tmp_path.iterdir())


def test_transformers_safetensors_is_rejected(monkeypatch, tmp_path):
    # Transformers 格式键名与本地 SAM 3 builder 不兼容，必须明确拒绝。
    from unittest.mock import Mock
    fake_safetensors_loader(monkeypatch, {'detector_model.backbone.weight': object()})
    model = Mock()
    with pytest.raises(ValueError, match='detector_model'):
        SAMSegmenter._load_safetensors(model, tmp_path / 'model.safetensors')
    model.load_state_dict.assert_not_called()


def test_incomplete_safetensors_cannot_leave_random_model_parameters(monkeypatch, tmp_path):
    # 缺失权重时不能吞掉 missing_keys，否则模型会带着随机参数继续运行。
    from unittest.mock import Mock
    fake_safetensors_loader(monkeypatch, {'detector.backbone.weight': object()})
    model = Mock()
    model.load_state_dict.return_value = SimpleNamespace(missing_keys=['decoder.weight'], unexpected_keys=[])
    with pytest.raises(ValueError, match='decoder.weight'):
        SAMSegmenter._load_safetensors(model, tmp_path / 'sam3.safetensors')
