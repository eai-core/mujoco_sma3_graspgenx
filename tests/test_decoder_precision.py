"""Exercise SAM 3's real autocast-disabled decoder FFN after conversion."""
import pytest
import torch
from sam3.model.decoder import TransformerDecoderLayer
from panda_pick_place.vision import SAMSegmenter


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_decoder_ffn_accepts_fp32_residuals_after_model_conversion(dtype):
    # SAM 3 混合精度转换后，FFN 仍可能收到 FP32 残差；不能因 dtype 失配崩溃。
    layer = TransformerDecoderLayer(
        activation="relu", d_model=4, dim_feedforward=8, dropout=0,
        cross_attention=torch.nn.MultiheadAttention(4, 2), n_heads=2)
    model = torch.nn.Module()
    model.add_module("decoder_layer", layer)
    model.add_module("backbone_projection", torch.nn.Linear(4, 4))
    SAMSegmenter._prepare_model(model, torch.device("cpu"), dtype)
    output = layer.forward_ffn(torch.randn(3, 1, 4, dtype=torch.float32))
    # FFN 输出保持 FP32，才能接回未经 autocast 的残差路径。
    assert output.dtype == torch.float32
    # 混合 dtype 运算不能产生 NaN/Inf。
    assert torch.isfinite(output).all()
    # 普通线性层仍应转换到目标低精度。
    assert model.backbone_projection.weight.dtype == dtype
