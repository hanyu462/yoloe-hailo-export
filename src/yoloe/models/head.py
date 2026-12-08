"""
세 계열이 함께 쓰는 head 와 텍스트 어댑터.

원본 head (YOLOESegment / YOLOESegment26) 에서 text prompt detection 에 필요한 부분만 남겼다.
만들지 않는 것:
  - savpe       visual prompt 인코더
  - proto, cv5  segmentation mask 가지
  - reprta      텍스트 임베딩 변환기 -> TextAdapter 로 분리

정적화를 위해 고정하는 것:
  - 입력 크기 (imgsz) 와 그에 따른 anchor / stride 텐서 (buffer 로 미리 계산)
  - 클래스 수 (num_classes) — cls_pe 의 두 번째 차원
  - 배치 크기 1 (reshape 인자를 모두 파이썬 정수로 넣어 Shape 연산이 생기지 않게 함)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from yoloe.models.blocks import DFL, BNContrastiveHead, Conv, DWConv, Residual, SwiGLUFFN, fuse_conv_bn

STRIDES = (8, 16, 32)
EMBED = 512
TRAIN_NC = 80  # 체크포인트 학습 시 nc. head 의 분류 가지 폭을 결정한다.


class TextAdapter(nn.Module):
    """
    원본 head 의 reprta + L2 normalize. 클래스를 정할 때 한 번만 실행하면 된다.

    Input:  raw_tpe [1, num_classes, 512] — 텍스트 인코더(MobileCLIP) 출력
    Output: cls_pe  [1, num_classes, 512] — 검출기의 두 번째 입력
    """

    def __init__(self, embed=EMBED):
        super().__init__()
        self.reprta = Residual(SwiGLUFFN(embed, embed))

    def forward(self, raw_tpe):
        return F.normalize(self.reprta(raw_tpe), dim=-1, p=2)

    def load_checkpoint_state(self, state, head_index):
        """체크포인트의 `model.<head_index>.reprta.*` 를 읽는다."""
        prefix = f"model.{head_index}."
        own = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix + "reprta.")}
        self.load_state_dict(own, strict=True)
        return self


def make_anchors(imgsz, offset=0.5):
    """격자 칸의 중심 좌표 [2, A] 와 각 칸의 stride [1, A] 를 만든다. A 는 세 해상도의 칸 수 합."""
    points, strides = [], []
    for s in STRIDES:
        h = w = imgsz // s
        sy, sx = torch.meshgrid(torch.arange(h) + offset, torch.arange(w) + offset, indexing="ij")
        points.append(torch.stack((sx, sy), -1).view(-1, 2))
        strides.append(torch.full((h * w, 1), float(s)))
    return torch.cat(points).transpose(0, 1).contiguous(), torch.cat(strides).transpose(0, 1).contiguous()


class DetectHead(nn.Module):
    """
    세 해상도의 feature map 과 텍스트 임베딩으로부터 디코드된 box 와 클래스 확률을 만든다.

      cv2  box 가지. anchor 마다 4 * reg_max 개의 값
      cv3  분류 가지. anchor 마다 512 차원 임베딩
      cv4  임베딩과 텍스트 임베딩의 내적 -> 클래스 logit

    계열별 차이는 인자 둘로 표현한다.

      reg_max     16 (v8, v11): box 한 변을 16 개 bin 의 분포로 예측하고 DFL 로 기댓값을 구한다
                  1  (v26):     거리를 직접 예측한다. DFL 이 없다
      light_cls   False (v8):   분류 가지가 3x3 Conv 두 개
                  True (v11, v26): 3x3 depth-wise Conv + 1x1 Conv 쌍 두 개 (계산량이 적다)
    """

    def __init__(self, ch, num_classes, imgsz, reg_max=16, light_cls=False, embed=EMBED):
        super().__init__()
        if imgsz % max(STRIDES):
            raise ValueError(f"imgsz 는 {max(STRIDES)} 의 배수여야 합니다: {imgsz}")
        self.nc = num_classes
        self.reg_max = reg_max
        self.no = num_classes + reg_max * 4
        c2 = max(16, ch[0] // 4, reg_max * 4)
        c3 = max(ch[0], min(TRAIN_NC, 100))

        def cls_branch(x):
            if light_cls:
                return nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, embed, 1),
                )
            return nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, embed, 1))

        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * reg_max, 1)) for x in ch
        )
        self.cv3 = nn.ModuleList(cls_branch(x) for x in ch)
        self.cv4 = nn.ModuleList(BNContrastiveHead(embed) for _ in ch)

        anchors, strides = make_anchors(imgsz)
        if reg_max > 1:
            self.dfl = DFL(reg_max, anchors.shape[1])
        self.register_buffer("anchors", anchors, persistent=False)  # [2, A]
        self.register_buffer("strides", strides, persistent=False)  # [1, A]

    @torch.no_grad()
    def fuse(self):
        """cv4 의 BatchNorm 을 바로 앞의 cv3 마지막 Conv2d 에 흡수시킨다."""
        for cls_branch, contrastive in zip(self.cv3, self.cv4):
            if isinstance(contrastive.norm, nn.BatchNorm2d):
                cls_branch[-1] = fuse_conv_bn(cls_branch[-1], contrastive.norm)
                contrastive.norm = nn.Identity()

    def forward(self, feats, cls_pe):
        outs = []
        for i, x in enumerate(feats):
            y = torch.cat((self.cv2[i](x), self.cv4[i](self.cv3[i](x), cls_pe)), 1)
            outs.append(y.view(1, self.no, -1))
        box, cls = torch.cat(outs, 2).split((self.reg_max * 4, self.nc), 1)

        if self.reg_max > 1:
            box = self.dfl(box)
        lt, rb = box.chunk(2, 1)  # anchor 중심에서 왼쪽 위 / 오른쪽 아래 모서리까지의 거리
        anchors = self.anchors.unsqueeze(0)
        x1y1, x2y2 = anchors - lt, anchors + rb
        dbox = torch.cat(((x1y1 + x2y2) / 2, x2y2 - x1y1), 1) * self.strides  # xywh, 픽셀 단위
        return torch.cat((dbox, cls.sigmoid()), 1)
