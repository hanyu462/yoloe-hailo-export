"""
download -> state_dict -> models 를 실제 파일로 차례로 수행하는 통합 테스트.

네트워크와 실제 체크포인트를 쓰므로 기본 실행(`pytest`)에서는 빠진다. 따로 실행한다.

  pytest -m integration

파일은 저장소의 weights/ 에 받는다. 이미 있으면 다시 받지 않고 sha256 만 확인한다.
"""

from pathlib import Path

import pytest
import torch

from yoloe.download import WEIGHTS, fetch_weights, sha256_of
from yoloe.state_dict import read_state_dict

WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights"

# 모델 이름 -> state_dict 의 텐서 개수. 계열마다 가장 작은 것 하나씩.
EXPECTED_TENSORS = {
    "yoloe-v8s-seg": 510,
    "yoloe-11s-seg": 654,
    "yoloe-26n-seg": 958,
}


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(EXPECTED_TENSORS))
def test_download_then_read_state_dict(name):
    # 1) download: 이름 -> 파일
    path = fetch_weights(name, WEIGHTS_DIR)
    assert path == WEIGHTS_DIR / f"{name}.pt" and path.is_file()
    assert sha256_of(path) == WEIGHTS[name][1]

    # 2) state_dict: 파일 -> {이름: float32 텐서}
    state = read_state_dict(path)
    assert len(state) == EXPECTED_TENSORS[name]
    assert all(isinstance(k, str) and k.startswith("model.") for k in state)
    assert all(isinstance(v, torch.Tensor) and v.dtype == torch.float32 for v in state.values())
    assert state["model.0.conv.weight"].shape[1:] == (3, 3, 3)  # 첫 층은 RGB 입력의 3x3 Conv
    assert any(".reprta." in k for k in state)  # 텍스트 어댑터가 들어 있다


@pytest.mark.integration
@pytest.mark.parametrize("name", sorted(EXPECTED_TENSORS))
def test_real_tensors_fit_shared_blocks(name):
    """세 계열 모두 0, 1 번 층은 Conv, 9 번 층은 SPPF 이고, blocks 의 같은 블록에 이름 그대로 들어간다."""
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
    """이름 -> 파일 -> state_dict -> 모델. 실제 가중치가 빠짐없이 들어가고 출력 shape 이 맞는다."""
    import importlib

    family = importlib.import_module(f"yoloe.models.{family_name}")
    num_classes, imgsz = 10, 640
    state = read_state_dict(fetch_weights(name, WEIGHTS_DIR))
    models = family.build(scale, num_classes, imgsz, state)  # strict 로 넣으므로 키가 하나라도 어긋나면 여기서 실패한다

    torch.manual_seed(0)
    with torch.no_grad():
        cls_pe = models.text_adapter(torch.randn(1, num_classes, models.embed_dim))
        output = models.detector(torch.rand(1, 3, imgsz, imgsz), cls_pe)
    assert cls_pe.shape == (1, num_classes, 512)
    assert output.shape == (1, 4 + num_classes, 8400)  # 80*80 + 40*40 + 20*20 anchors
    assert output[:, 4:].min() >= 0 and output[:, 4:].max() <= 1  # 클래스 확률
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in models.detector.modules())
