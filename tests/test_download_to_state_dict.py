"""
download -> state_dict 를 실제 파일로 차례로 수행하는 통합 테스트.

네트워크와 실제 체크포인트를 쓰므로 기본 실행(`pytest`)에서는 빠진다. 따로 실행한다.

  pytest -m integration

파일은 저장소의 weights/ 에 받는다. 이미 있으면 다시 받지 않고 sha256 만 확인한다.
"""

from pathlib import Path

import pytest
import torch

from yoloe_static.download import WEIGHTS, fetch_weights, sha256_of
from yoloe_static.state_dict import read_state_dict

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
