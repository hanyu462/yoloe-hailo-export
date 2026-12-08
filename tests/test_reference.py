"""
Compare the output of models built from real weights with that of the original implementations (tests/reference/outputs.npz).

Uses the network and real checkpoints, so it is excluded from the default run: pytest -m integration
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from yoloe.download import fetch_weights
from yoloe.models import v8, v11, v26
from yoloe.state_dict import read_state_dict

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = np.load(ROOT / "tests" / "reference" / "outputs.npz")
FAMILIES = {"v8": v8, "11": v11, "26": v26}
MASKS = np.load(ROOT / "tests" / "reference" / "masks.npz")
NC, IMGSZ, STEP = 10, 640, 97

# Only float32 rounding-level differences are allowed. Boxes are in pixels (0 ~ 640), classes are probabilities (0 ~ 1).
BOX_TOLERANCE = 0.1
CLS_TOLERANCE = 1e-3
# Mask coefficients and prototypes are raw values of a few units.
MASK_TOLERANCE = 2e-3


def family_and_scale(name):
    """'yoloe-v8s-seg' -> (v8 module, 's')"""
    core = name[len("yoloe-"):-len("-seg")]
    return FAMILIES[core[:-1]], core[-1]


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(REFERENCE.files))
def test_output_matches_original_implementation(name):
    family, scale = family_and_scale(name)
    state = read_state_dict(fetch_weights(name, ROOT / "weights"))
    models = family.build(scale, NC, IMGSZ, state, task="detect")

    torch.manual_seed(0)
    images, raw_tpe = torch.rand(1, 3, IMGSZ, IMGSZ), torch.randn(1, NC, 512)
    with torch.no_grad():
        output = models.detector(images, models.text_adapter(raw_tpe))[0, :, ::STEP].numpy()

    expected = REFERENCE[name]
    assert output.shape == expected.shape == (4 + NC, 87)
    assert np.abs(output[:4] - expected[:4]).max() < BOX_TOLERANCE
    assert np.abs(output[4:] - expected[4:]).max() < CLS_TOLERANCE


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(REFERENCE.files))
def test_segment_outputs_match_original_implementation(name):
    family, scale = family_and_scale(name)
    state = read_state_dict(fetch_weights(name, ROOT / "weights"))
    models = family.build(scale, NC, IMGSZ, state)

    torch.manual_seed(0)
    images, raw_tpe = torch.rand(1, 3, IMGSZ, IMGSZ), torch.randn(1, NC, 512)
    with torch.no_grad():
        output, mask_coeff, proto = models.detector(images, models.text_adapter(raw_tpe))

    expected = REFERENCE[name]
    output = output[0, :, ::STEP].numpy()
    assert np.abs(output[:4] - expected[:4]).max() < BOX_TOLERANCE
    assert np.abs(output[4:] - expected[4:]).max() < CLS_TOLERANCE

    mask_coeff, expected_coeff = mask_coeff[0, :, ::STEP].numpy(), MASKS[name + "/mask_coeff"]
    proto, expected_proto = proto[0, :, 8::32, 8::32].numpy(), MASKS[name + "/proto"]
    assert mask_coeff.shape == expected_coeff.shape == (32, 87)
    assert proto.shape == expected_proto.shape == (32, 5, 5)
    assert np.abs(mask_coeff - expected_coeff).max() < MASK_TOLERANCE
    assert np.abs(proto - expected_proto).max() < MASK_TOLERANCE
