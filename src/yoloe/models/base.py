"""
모델 계열(v8, v11, v26)이 공통으로 쓰는 뼈대.

  YoloeModels      계열별 build() 가 돌려주는 형식 (텍스트 어댑터 + 검출기)
  StaticDetector   "층 목록을 순서대로 실행하고 마지막에 head 를 부른다" 는 공통 동작

계열별 파일은 StaticDetector 를 상속해 층 목록만 정의하고, 아래 형태의 함수를 둔다:

    def build(scale, num_classes, imgsz, state) -> YoloeModels

`state` 는 state_dict.read_state_dict() 가 반환하는 {이름: 텐서} 이다. 반환하는 두 모듈은
가중치가 들어 있고 eval 모드이며 BatchNorm 이 Conv 에 합쳐진 상태여야 한다.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from yoloe.models.blocks import Conv
from yoloe.models.head import DetectHead


@dataclass(frozen=True)
class YoloeModels:
    # raw_tpe [1, num_classes, embed_dim] -> cls_pe [1, num_classes, embed_dim]
    text_adapter: nn.Module
    # (images [1, 3, imgsz, imgsz], cls_pe) -> 텐서 하나 또는 텐서 튜플
    detector: nn.Module
    embed_dim: int
    # detector 출력의 이름. 출력 개수와 같아야 한다.
    output_names: tuple = ("output",)


def scaled(scale_row):
    """
    크기 설정 (depth, width, max_channels) 로부터 채널 수와 반복 횟수를 계산하는 함수 둘을 만든다.

      c(256)  기준 채널 256 에 폭 배수를 곱하고 8 의 배수로 올린 값
      n(2)    기준 반복 2 회에 깊이 배수를 곱한 값 (최소 1)
    """
    depth, width, max_channels = scale_row

    def c(x):
        return math.ceil(min(x, max_channels) * width / 8) * 8

    def n(x):
        return max(round(x * depth), 1) if x > 1 else x

    return c, n


class StaticDetector(nn.Module):
    """
    Inputs:
        images: [1, 3, imgsz, imgsz]
        cls_pe: [1, num_classes, 512] — L2-normalized 텍스트 임베딩 (TextAdapter 출력)
    Output:
        [1, 4 + num_classes, anchors] — (cx, cy, w, h) 픽셀 단위 + 클래스별 확률. NMS 는 포함하지 않는다.

    layers 는 (모듈, 입력 인덱스) 의 목록이다. 입력 인덱스가 -1 이면 바로 앞 층의 출력을,
    정수면 그 번호 층의 출력을, 튜플이면 여러 층의 출력을 리스트로 받는다.
    목록의 순서가 곧 체크포인트의 층 번호(`model.<번호>.`)이고, head 는 그 다음 번호가 된다.
    """

    # 체크포인트에는 있지만 쓰지 않는 head 의 가지. 계열별로 정한다.
    unused_head_parts = ()

    def __init__(self, layers, head_from, head):
        super().__init__()
        self.routes = [f for _, f in layers]
        self.head_from = tuple(head_from)
        self.model = nn.ModuleList([m for m, _ in layers])
        self.model.append(head)

    @property
    def head_index(self):
        return len(self.model) - 1

    def forward(self, images, cls_pe):
        ys, x = [], images
        for m, f in zip(self.model[:-1], self.routes):
            if f != -1:
                x = ys[f] if isinstance(f, int) else [x if j == -1 else ys[j] for j in f]
            x = m(x)
            ys.append(x)
        return self.model[-1]([ys[j] for j in self.head_from], cls_pe)

    def select_state(self, state):
        """체크포인트 state_dict 에서 이 모델이 쓰는 텐서만 고른다."""
        unused = tuple(f"model.{self.head_index}.{part}." for part in self.unused_head_parts)
        return {k: v for k, v in state.items() if not k.startswith(unused)}

    def load_checkpoint_state(self, state):
        """state_dict.read_state_dict() 가 반환한 state_dict 를 읽는다. 쓰지 않는 가지 외에는 정확히 일치해야 한다."""
        self.load_state_dict(self.select_state(state), strict=True)
        return self

    @torch.no_grad()
    def fuse(self):
        """모든 BatchNorm 을 앞의 Conv 에 흡수시킨다. eval 모드에서만 호출한다."""
        assert not self.training
        for m in self.modules():
            if isinstance(m, (Conv, DetectHead)):
                m.fuse()
        return self


def upsample():
    return nn.Upsample(scale_factor=2, mode="nearest")
