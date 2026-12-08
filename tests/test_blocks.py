"""Tests for the blocks module. No weight files: random weights check shapes, key names and fuse equivalence."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from yoloe.models import blocks
from yoloe.models.blocks import (
    C2PSA, DFL, SPPF, Attention, BNContrastiveHead, Bottleneck, C2f, C3k, C3k2, Concat, Conv, DWConv, PSABlock,
    Residual, SwiGLUFFN,
)


def randomize_batchnorm(model):
    """Fill BN statistics with random values; at their defaults (mean 0, var 1) a fuse bug would not show."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            nn.init.uniform_(m.weight, 0.5, 1.5)
            nn.init.uniform_(m.bias, -0.5, 0.5)
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 1.5)


def test_module_stands_alone():
    """blocks imports without any other module of the package."""
    src = Path(blocks.__file__).resolve().parents[2]
    code = ("import sys; import yoloe.models.blocks; "
            "extra = [m for m in sys.modules if m.startswith('yoloe.') and m not in ('yoloe.models', 'yoloe.models.blocks')]; "
            "assert not extra, extra")
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(src)})


@pytest.mark.parametrize("block, in_shape, out_shape", [
    (Conv(8, 16, 3, 2), (1, 8, 32, 32), (1, 16, 16, 16)),       # stride 2 halves the resolution
    (Conv(8, 16, 1), (1, 8, 32, 32), (1, 16, 32, 32)),
    (DWConv(8, 8, 3), (1, 8, 16, 16), (1, 8, 16, 16)),
    (Bottleneck(8, 8), (1, 8, 16, 16), (1, 8, 16, 16)),
    (C3k(8, 8), (1, 8, 16, 16), (1, 8, 16, 16)),
    (C3k2(8, 16, n=2), (1, 8, 16, 16), (1, 16, 16, 16)),
    (C3k2(8, 16, n=1, c3k=True), (1, 8, 16, 16), (1, 16, 16, 16)),
    (C3k2(64, 128, n=1, attn=True), (1, 64, 8, 8), (1, 128, 8, 8)),
    (Attention(64, num_heads=2), (1, 64, 8, 8), (1, 64, 8, 8)),
    (PSABlock(64, num_heads=1), (1, 64, 8, 8), (1, 64, 8, 8)),
    (C2PSA(128, n=2), (1, 128, 8, 8), (1, 128, 8, 8)),
    (SPPF(16, 16, act=False, shortcut=True), (1, 16, 8, 8), (1, 16, 8, 8)),
    (C2f(8, 16, n=2, shortcut=True), (1, 8, 16, 16), (1, 16, 16, 16)),
    (SPPF(16, 16), (1, 16, 8, 8), (1, 16, 8, 8)),
    (SwiGLUFFN(32, 32), (1, 5, 32), (1, 5, 32)),
    (Residual(SwiGLUFFN(32, 32)), (1, 5, 32), (1, 5, 32)),
    (DFL(16, 50), (1, 64, 50), (1, 4, 50)),
])
def test_output_shapes(block, in_shape, out_shape):
    with torch.no_grad():
        assert block.eval()(torch.randn(*in_shape)).shape == out_shape


def test_concat_joins_channels():
    assert Concat()([torch.zeros(1, 3, 4, 4), torch.zeros(1, 5, 4, 4)]).shape == (1, 8, 4, 4)


def test_contrastive_head_gives_one_map_per_class():
    head = BNContrastiveHead(32).eval()
    with torch.no_grad():
        assert head(torch.randn(1, 32, 4, 4), torch.randn(1, 5, 32)).shape == (1, 5, 4, 4)


def test_dfl_returns_expected_bin():
    """A large logit on a single bin returns the index of that bin."""
    dfl = DFL(16, 1)
    dfl.conv.weight.copy_(torch.arange(16.0).view(1, 16, 1, 1))  # the same form as the values stored in a checkpoint
    x = torch.full((1, 64, 1), -100.0)
    for side, bin_index in enumerate((0, 3, 7, 15)):
        x[0, side * 16 + bin_index, 0] = 100.0
    assert torch.allclose(dfl(x).flatten(), torch.tensor([0.0, 3.0, 7.0, 15.0]), atol=1e-4)


def test_key_names_match_checkpoint_layout():
    """Submodule names must match the state_dict keys of the original checkpoint so tensors load as they are."""
    assert list(Conv(3, 8, 3).state_dict()) == [
        "conv.weight", "bn.weight", "bn.bias", "bn.running_mean", "bn.running_var", "bn.num_batches_tracked",
    ]
    assert {k.rsplit(".", 2)[0] for k in C2f(8, 8, n=2).state_dict()} == {
        "cv1", "cv2", "m.0.cv1", "m.0.cv2", "m.1.cv1", "m.1.cv2",
    }
    assert {k.split(".")[0] for k in SPPF(8, 8).state_dict()} == {"cv1", "cv2"}
    assert set(BNContrastiveHead(8).state_dict()) >= {"bias", "logit_scale", "norm.weight", "norm.running_mean"}
    assert list(Residual(SwiGLUFFN(8, 8)).state_dict()) == ["m.w12.weight", "m.w12.bias", "m.w3.weight", "m.w3.bias"]


def test_fuse_keeps_output_and_removes_batchnorm():
    torch.manual_seed(0)
    block = C2f(8, 16, n=2, shortcut=True).eval()
    randomize_batchnorm(block)
    x = torch.randn(1, 8, 16, 16)
    with torch.no_grad():
        before = block(x)
        for m in block.modules():
            if isinstance(m, Conv):
                m.fuse()
        after = block(x)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in block.modules())
    assert torch.allclose(before, after, atol=1e-5)


def test_conv_options():
    assert isinstance(Conv(8, 8, act=False).act, nn.Identity)
    assert DWConv(8, 8, 3).conv.groups == 8  # each channel computed separately
    assert Conv(8, 16, 3, g=4).conv.weight.shape == (16, 2, 3, 3)


def test_c3k2_picks_inner_block():
    assert isinstance(C3k2(8, 16).m[0], Bottleneck)
    assert isinstance(C3k2(8, 16, c3k=True).m[0], C3k)
    inner = C3k2(64, 128, attn=True).m[0]
    assert isinstance(inner[0], Bottleneck) and isinstance(inner[1], PSABlock)


def test_fuse_keeps_output_for_grouped_and_unactivated_conv():
    """Convs with groups or without an activation (inside attention blocks) also give the same output after fuse."""
    torch.manual_seed(0)
    block = C2PSA(128, n=1).eval()
    randomize_batchnorm(block)
    x = torch.randn(1, 128, 8, 8)
    with torch.no_grad():
        before = block(x)
        for m in block.modules():
            if isinstance(m, Conv):
                m.fuse()
        after = block(x)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in block.modules())
    assert torch.allclose(before, after, atol=1e-4)
