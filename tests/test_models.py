"""models.v8 / v11 / v26 테스트. 가중치 파일 없이 난수 가중치로 shape, fuse 동치성, 가중치 넣기를 확인한다."""

import pytest
import torch

from yoloe.models import v8, v11, v26
from yoloe.models.head import EMBED, TextAdapter

IMGSZ = 320
NC = 7
ANCHORS = sum((IMGSZ // s) ** 2 for s in (8, 16, 32))

FAMILIES = [v8, v11, v26]
ALL_SIZES = [(family, scale) for family in FAMILIES for scale in family.SCALES]


def randomize_batchnorm(model):
    """BN 통계가 초기값(mean 0, var 1)이면 fuse 오류가 드러나지 않으므로 난수로 채운다."""
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            torch.nn.init.uniform_(m.weight, 0.5, 1.5)
            torch.nn.init.uniform_(m.bias, -0.5, 0.5)
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 1.5)


def make_detector(family, scale="s"):
    torch.manual_seed(0)
    model = family.YOLOEStaticDetect(scale, NC, IMGSZ)
    randomize_batchnorm(model)
    return model.eval()


@pytest.fixture
def inputs():
    torch.manual_seed(0)
    return torch.rand(1, 3, IMGSZ, IMGSZ), torch.nn.functional.normalize(torch.randn(1, NC, EMBED), dim=-1)


def fake_checkpoint_state(family, detector):
    """원본 체크포인트처럼 reprta 와 안 쓰는 가지의 키가 섞인 state_dict 를 만든다."""
    head = f"model.{family.HEAD_INDEX}."
    state = dict(detector.state_dict())
    if family is v26:  # 체크포인트에서는 추론용 가지가 one2one_ 이름으로 들어 있고, cv2/cv3/cv4 는 다른 가지다
        state = {k.replace(head + "cv", head + "one2one_cv"): v for k, v in state.items()}
        state[head + "cv2.unused"] = torch.zeros(1)
        state[head + "one2one_cv5.unused"] = torch.zeros(1)
    state.update({head + k: v for k, v in TextAdapter().state_dict().items()})
    state[head + "savpe.unused"] = torch.zeros(1)
    state[head + "proto.unused"] = torch.zeros(1)
    return state


@pytest.mark.parametrize("family, scale", ALL_SIZES)
def test_output_shape_for_every_size(family, scale, inputs):
    with torch.no_grad():
        out = make_detector(family, scale)(*inputs)
    assert out.shape == (1, 4 + NC, ANCHORS)
    assert out[:, 4:].min() >= 0 and out[:, 4:].max() <= 1


@pytest.mark.parametrize("family", FAMILIES)
def test_fuse_keeps_output(family, inputs):
    detector = make_detector(family)
    with torch.no_grad():
        before = detector(*inputs)
        after = detector.fuse()(*inputs)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in detector.modules())
    assert torch.allclose(before, after, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("family", FAMILIES)
def test_head_index_follows_layer_count(family):
    assert make_detector(family).head_index == family.HEAD_INDEX


def test_text_adapter_normalizes():
    out = TextAdapter().eval()(torch.randn(1, NC, EMBED))
    assert out.shape == (1, NC, EMBED)
    assert torch.allclose(out.norm(dim=-1), torch.ones(1, NC), atol=1e-5)


@pytest.mark.parametrize("family", FAMILIES)
def test_build_loads_checkpoint_state(family, inputs):
    detector = make_detector(family)
    with torch.no_grad():
        expected = detector(*inputs)
        models = family.build("s", NC, IMGSZ, fake_checkpoint_state(family, detector))
        got = models.detector(*inputs)
    assert models.embed_dim == EMBED and models.output_names == ("output",)
    assert not models.detector.training and not models.text_adapter.training
    assert torch.allclose(got, expected, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("family", FAMILIES)
def test_build_rejects_mismatched_state(family):
    state = fake_checkpoint_state(family, make_detector(family))
    del state["model.0.conv.weight"]
    with pytest.raises(RuntimeError, match="model.0.conv.weight"):
        family.build("s", NC, IMGSZ, state)


def test_v26_reads_only_the_one2one_branch():
    """v26 은 one2one_cv2/3/4 를 cv2/3/4 자리에 넣고, 체크포인트의 cv2/3/4 는 버린다."""
    detector = make_detector(v26)
    head = f"model.{v26.HEAD_INDEX}."
    state = fake_checkpoint_state(v26, detector)
    state[head + "cv2.0.0.conv.weight"] = torch.full((1,), 123.0)  # 읽으면 안 되는 가지
    selected = detector.select_state(state)
    assert set(selected) == set(detector.state_dict())
    assert not any("one2one" in k for k in selected)
    assert selected[head + "cv2.0.0.conv.weight"].shape != (1,)
