"""
Integration test that runs download -> state_dict -> models in order on real files.

Uses the network and real checkpoints, so it is excluded from the default run (`pytest`). Run it separately.

  pytest -m integration

Files go to weights/ in the repository. Existing files are not downloaded again; only their sha256 is checked.
"""

from pathlib import Path

import pytest
import torch

from yoloe.download import WEIGHTS, fetch_weights, sha256_of
from yoloe.state_dict import read_state_dict

WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights"

# model name -> number of tensors in its state_dict. The smallest model of each family.
EXPECTED_TENSORS = {
    "yoloe-v8s-seg": 510,
    "yoloe-11s-seg": 654,
    "yoloe-26n-seg": 958,
}


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(EXPECTED_TENSORS))
def test_download_then_read_state_dict(name):
    # 1) download: name -> file
    path = fetch_weights(name, WEIGHTS_DIR)
    assert path == WEIGHTS_DIR / f"{name}.pt" and path.is_file()
    assert sha256_of(path) == WEIGHTS[name][1]

    # 2) state_dict: file -> {name: float32 tensor}
    state = read_state_dict(path)
    assert len(state) == EXPECTED_TENSORS[name]
    assert all(isinstance(k, str) and k.startswith("model.") for k in state)
    assert all(isinstance(v, torch.Tensor) and v.dtype == torch.float32 for v in state.values())
    assert state["model.0.conv.weight"].shape[1:] == (3, 3, 3)  # the first layer is a 3x3 Conv on RGB input
    assert any(".reprta." in k for k in state)  # the text adapter is present


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(EXPECTED_TENSORS))
def test_real_tensors_fit_shared_blocks(name):
    """In all three families layers 0 and 1 are Conv and layer 9 is SPPF, and they load by name into the same blocks."""
    from yoloe.models.blocks import SPPF, Conv

    state = read_state_dict(fetch_weights(name, WEIGHTS_DIR))

    def layer(index):
        prefix = f"model.{index}."
        return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}

    for index in (0, 1):
        out_ch, in_ch, k, _ = layer(index)["conv.weight"].shape
        Conv(in_ch, out_ch, k, 2).load_state_dict(layer(index), strict=True)
    sppf = layer(9)
    SPPF(sppf["cv1.conv.weight"].shape[1], sppf["cv2.conv.weight"].shape[0]).load_state_dict(sppf, strict=True)


@pytest.mark.integration
@pytest.mark.parametrize("name, family_name, scale", [
    ("yoloe-v8s-seg", "v8", "s"),
    ("yoloe-11s-seg", "v11", "s"),
    ("yoloe-26n-seg", "v26", "n"),
])
def test_download_then_state_dict_then_model(name, family_name, scale):
    """name -> file -> state_dict -> model. Every real weight loads and the output shape is right."""
    import importlib

    family = importlib.import_module(f"yoloe.models.{family_name}")
    num_classes, imgsz = 10, 640
    state = read_state_dict(fetch_weights(name, WEIGHTS_DIR))
    models = family.build(scale, num_classes, imgsz, state, task="detect")  # loading is strict, so any key mismatch fails here

    torch.manual_seed(0)
    with torch.no_grad():
        cls_pe = models.text_adapter(torch.randn(1, num_classes, models.embed_dim))
        output = models.detector(torch.rand(1, 3, imgsz, imgsz), cls_pe)
    assert cls_pe.shape == (1, num_classes, 512)
    assert output.shape == (1, 4 + num_classes, 8400)  # 80*80 + 40*40 + 20*20 anchors
    assert output[:, 4:].min() >= 0 and output[:, 4:].max() <= 1  # class probabilities
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in models.detector.modules())
