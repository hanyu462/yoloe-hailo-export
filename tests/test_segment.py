"""Tests for the segmentation classes. No weight files: random weights check shapes, fuse equivalence and loading."""

import pytest
import torch

from yoloe.models import v8, v11, v26
from yoloe.models.blocks import Proto, Proto26
from yoloe.models.head import EMBED, NUM_MASKS, TextAdapter

IMGSZ = 320
NC = 7
ANCHORS = sum((IMGSZ // s) ** 2 for s in (8, 16, 32))

FAMILIES = [v8, v11, v26]
ALL_SIZES = [(family, scale) for family in FAMILIES for scale in family.SCALES]


def randomize_batchnorm(model):
    """Fill BN statistics with random values; at their defaults (mean 0, var 1) a fuse bug would not show."""
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            torch.nn.init.uniform_(m.weight, 0.5, 1.5)
            torch.nn.init.uniform_(m.bias, -0.5, 0.5)
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 1.5)


def make_segmenter(family, scale="s"):
    torch.manual_seed(0)
    model = family.YOLOEStaticSegment(scale, NC, IMGSZ)
    randomize_batchnorm(model)
    return model.eval()


def fake_checkpoint_state(family, segmenter):
    """Make a state_dict laid out like a real checkpoint: every branch present, v26 with both sets of branches."""
    head = f"model.{family.HEAD_INDEX}."
    state = dict(segmenter.state_dict())
    if family is v26:
        state = {k.replace(head + "cv", head + "one2one_cv"): v for k, v in state.items()}
        for part in ("cv2", "cv3", "cv4", "cv5", "proto.semseg"):  # one-to-many and training-only branches
            state[head + part + ".unused"] = torch.zeros(1)
    state.update({head + k: v for k, v in TextAdapter().state_dict().items()})
    state[head + "savpe.unused"] = torch.zeros(1)
    return state


@pytest.fixture
def inputs():
    torch.manual_seed(0)
    return torch.rand(1, 3, IMGSZ, IMGSZ), torch.nn.functional.normalize(torch.randn(1, NC, EMBED), dim=-1)


@pytest.mark.parametrize("family, scale", ALL_SIZES)
def test_output_shapes_for_every_size(family, scale, inputs):
    with torch.no_grad():
        output, mask_coeff, proto = make_segmenter(family, scale)(*inputs)
    assert output.shape == (1, 4 + NC, ANCHORS)
    assert mask_coeff.shape == (1, NUM_MASKS, ANCHORS)
    assert proto.shape == (1, NUM_MASKS, IMGSZ // 4, IMGSZ // 4)


@pytest.mark.parametrize("family", FAMILIES)
def test_fuse_keeps_outputs(family, inputs):
    segmenter = make_segmenter(family)
    with torch.no_grad():
        before = segmenter(*inputs)
        after = segmenter.fuse()(*inputs)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in segmenter.modules())
    for b, a in zip(before, after):
        assert torch.allclose(b, a, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("family", FAMILIES)
def test_build_segment_loads_checkpoint_state(family, inputs):
    segmenter = make_segmenter(family)
    with torch.no_grad():
        expected = segmenter(*inputs)
        models = family.build("s", NC, IMGSZ, fake_checkpoint_state(family, segmenter))  # segment is the default
        got = models.detector(*inputs)
    assert isinstance(models.detector, family.YOLOEStaticSegment)
    assert models.output_names == ("output", "mask_coeff", "proto")
    for g, e in zip(got, expected):
        assert torch.allclose(g, e, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("family", FAMILIES)
def test_detect_and_segment_agree_on_the_detection_output(family, inputs):
    """Both tasks built from one checkpoint: the first output of segment is exactly the output of detect."""
    state = fake_checkpoint_state(family, make_segmenter(family))
    with torch.no_grad():
        detect = family.build("s", NC, IMGSZ, state, task="detect").detector(*inputs)
        segment = family.build("s", NC, IMGSZ, state, task="segment").detector(*inputs)
    assert isinstance(detect, torch.Tensor)
    assert torch.equal(detect, segment[0])


@pytest.mark.parametrize("family", FAMILIES)
def test_detect_and_segment_share_the_layer_list(family):
    detect, segment = family.YOLOEStaticDetect("s", NC, IMGSZ), family.YOLOEStaticSegment("s", NC, IMGSZ)
    assert detect.routes == segment.routes and detect.head_from == segment.head_from
    body = lambda model: [(k, tuple(v.shape)) for k, v in model.model[:-1].state_dict().items()]  # noqa: E731
    assert body(detect) == body(segment)
    extra = set(segment.state_dict()) - set(detect.state_dict())
    head = f"model.{family.HEAD_INDEX}."
    assert extra and all(k.startswith((head + "cv5.", head + "proto.")) for k in extra)


@pytest.mark.parametrize("family", FAMILIES)
def test_build_rejects_unknown_task(family):
    with pytest.raises(ValueError, match="task must be one of"):
        family.build("s", NC, IMGSZ, {}, task="pose")


def test_v26_segment_reads_the_one2one_mask_branch():
    """v26 loads one2one_cv5 into cv5 and drops the checkpoint's own cv5 and the training-only proto.semseg."""
    segmenter = make_segmenter(v26)
    head = f"model.{v26.HEAD_INDEX}."
    state = fake_checkpoint_state(v26, segmenter)
    state[head + "cv5.0.0.conv.weight"] = torch.full((1,), 123.0)  # a branch that must not be loaded
    selected = segmenter.select_state(state)
    assert set(selected) == set(segmenter.state_dict())
    assert selected[head + "cv5.0.0.conv.weight"].shape != (1,)
    assert not any("semseg" in k or "one2one" in k for k in selected)


def test_proto_doubles_the_resolution():
    with torch.no_grad():
        assert Proto(16, 24, 32).eval()(torch.rand(1, 16, 20, 20)).shape == (1, 32, 40, 40)
        feats = [torch.rand(1, 16, 20, 20), torch.rand(1, 32, 10, 10), torch.rand(1, 64, 5, 5)]
        assert Proto26((16, 32, 64), 24, 32).eval()(feats).shape == (1, 32, 40, 40)


def test_proto_state_dict_keys_match_checkpoint_names():
    keys = lambda m: {k.rsplit(".", 1)[0] for k in m.state_dict() if "bn." not in k}  # noqa: E731
    assert keys(Proto(16, 24, 32)) == {"cv1.conv", "upsample", "cv2.conv", "cv3.conv"}
    assert keys(Proto26((16, 32, 64), 24, 32)) == {
        "cv1.conv", "upsample", "cv2.conv", "cv3.conv", "feat_refine.0.conv", "feat_refine.1.conv", "feat_fuse.conv",
    }
