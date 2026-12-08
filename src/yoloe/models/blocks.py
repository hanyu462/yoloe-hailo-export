"""
YOLOE 모델을 조립하는 데 쓰는 공용 블록. torch 만 사용하며 패키지의 다른 모듈을 import 하지 않는다.

여기에는 "부품" 만 둔다. 부품을 어떤 순서와 크기로 쌓는지는 모델 계열별 파일이 정한다.
각 블록의 하위 모듈 이름(conv, bn, cv1, cv2, m, ...)은 원본 체크포인트의 state_dict 키와
같게 맞췄으므로, 체크포인트의 텐서를 이름 그대로 넣을 수 있다.

  기본        Conv, DWConv, Concat
  backbone    Bottleneck, C2f, C3k, C3k2, SPPF
  attention   Attention, PSABlock, C2PSA
  head        DFL, BNContrastiveHead
  텍스트      SwiGLUFFN, Residual

어느 계열이 무엇을 쓰는지:
  v8    Conv, C2f(Bottleneck), SPPF
  v11   Conv, C3k2(Bottleneck 또는 C3k), SPPF, C2PSA, head 에 DWConv
  v26   v11 과 같고, SPPF 와 C3k2 에 옵션이 붙는다 (act=False + shortcut, attn=True)

BatchNorm 은 ultralytics 설정(eps=1e-3, momentum=0.03)을 따른다.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

BN_EPS = 1e-3
BN_MOMENTUM = 0.03


def fuse_conv_bn(conv, bn):
    """Conv2d 뒤의 BatchNorm2d 를 Conv2d 가중치에 흡수시킨 새 Conv2d 를 반환한다."""
    fused = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
        dilation=conv.dilation, groups=conv.groups, bias=True,
    ).requires_grad_(False)
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    fused.weight.copy_(conv.weight * scale.view(-1, 1, 1, 1))
    bias = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels)
    fused.bias.copy_((bias - bn.running_mean) * scale + bn.bias)
    return fused


class Conv(nn.Module):
    """Conv2d + BatchNorm2d + SiLU. 거의 모든 블록의 기본 단위. act=False 면 활성화 함수 없이 쓴다."""

    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    @torch.no_grad()
    def fuse(self):
        """BatchNorm 을 conv 에 흡수시킨다. 출력은 같고 연산이 하나 줄어든다."""
        if isinstance(self.bn, nn.BatchNorm2d):
            self.conv = fuse_conv_bn(self.conv, self.bn)
            self.bn = nn.Identity()


class DWConv(Conv):
    """Depth-wise Conv: 채널을 섞지 않고 채널마다 따로 계산한다 (groups = 채널 수)."""

    def __init__(self, c1, c2, k=1, s=1, act=True):
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), act=act)


class Concat(nn.Module):
    """여러 feature map 을 채널 방향으로 이어 붙인다."""

    def forward(self, xs):
        return torch.cat(xs, 1)


class Bottleneck(nn.Module):
    """3x3 Conv 두 개. 가운데 채널 수는 c2 * e 이고, shortcut 이면 입력을 더한다."""

    def __init__(self, c1, c2, shortcut=True, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 3)
        self.cv2 = Conv(c_, c2, 3)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C2f(nn.Module):
    """입력을 반으로 나눠 내부 블록 n 개를 차례로 통과시키고, 중간 결과를 모두 이어 붙인다."""

    def __init__(self, c1, c2, n=1, shortcut=False, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3k(nn.Module):
    """두 갈래로 나눠 한쪽만 Bottleneck n 개를 통과시킨 뒤 합친다. C3k2 의 내부 블록."""

    def __init__(self, c1, c2, n=2, shortcut=True):
        super().__init__()
        c_ = int(c2 * 0.5)
        self.cv1 = Conv(c1, c_, 1)
        self.cv2 = Conv(c1, c_, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, e=1.0) for _ in range(n)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3k2(C2f):
    """
    C2f 와 흐름이 같고 내부 블록만 다르다. v11 과 v26 의 backbone 블록.

      c3k=False            Bottleneck
      c3k=True             C3k
      attn=True (v26)      Bottleneck 뒤에 PSABlock (attention)
    """

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, attn=False, shortcut=True):
        super().__init__(c1, c2, n, shortcut, e)
        c = self.c

        def inner():
            if attn:
                return nn.Sequential(Bottleneck(c, c, shortcut), PSABlock(c, num_heads=max(c // 64, 1)))
            return C3k(c, c, 2, shortcut) if c3k else Bottleneck(c, c, shortcut)

        self.m = nn.ModuleList(inner() for _ in range(n))


class SPPF(nn.Module):
    """
    같은 MaxPool 을 세 번 겹쳐 서로 다른 크기의 수용 영역을 한 번에 본다.

    v26 은 첫 Conv 에 활성화 함수가 없고(act=False) 입력을 출력에 더한다(shortcut=True).
    """

    def __init__(self, c1, c2, k=5, act=True, shortcut=False):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, act=act)
        self.cv2 = Conv(c_ * 4, c2, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(3))
        y = self.cv2(torch.cat(y, 1))
        return y + x if self.add else y


class Attention(nn.Module):
    """
    Multi-head self-attention. feature map 의 모든 위치가 서로를 참조한다.

    입력 크기를 파이썬 정수로 읽어 reshape 하므로, export 하면 그 크기로 고정된다.
    """

    def __init__(self, dim, num_heads=8, attn_ratio=0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim ** -0.5
        self.qkv = Conv(dim, dim + self.key_dim * num_heads * 2, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, g=dim, act=False)

    def forward(self, x):
        c, h, w = int(x.shape[1]), int(x.shape[2]), int(x.shape[3])
        q, k, v = self.qkv(x).view(1, self.num_heads, self.key_dim * 2 + self.head_dim, h * w).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )
        attn = ((q * self.scale).transpose(-2, -1) @ k).softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(1, c, h, w) + self.pe(v.reshape(1, c, h, w))
        return self.proj(x)


class PSABlock(nn.Module):
    """Attention 과 작은 feed-forward 를 차례로 적용하고, 각각 입력을 더한다."""

    def __init__(self, c, num_heads=4):
        super().__init__()
        self.attn = Attention(c, num_heads=num_heads, attn_ratio=0.5)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))

    def forward(self, x):
        x = x + self.attn(x)
        return x + self.ffn(x)


class C2PSA(nn.Module):
    """입력을 반으로 나눠 한쪽만 PSABlock n 개를 통과시킨 뒤 합친다. backbone 의 마지막에 온다."""

    def __init__(self, c, n=1):
        super().__init__()
        self.c = c // 2
        self.cv1 = Conv(c, 2 * self.c, 1)
        self.cv2 = Conv(2 * self.c, c, 1)
        self.m = nn.Sequential(*(PSABlock(self.c, num_heads=max(self.c // 64, 1)) for _ in range(n)))

    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        return self.cv2(torch.cat((a, self.m(b)), 1))


class DFL(nn.Module):
    """
    Distribution Focal Loss 디코더: box 한 변마다 c1 개 bin 의 기댓값을 구한다.

    배치 1 과 anchor 수를 고정한 정적 버전이다. 입력 [1, 4 * c1, anchors] -> 출력 [1, 4, anchors].
    """

    def __init__(self, c1, num_anchors):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        self.c1 = c1
        self.a = num_anchors

    def forward(self, x):
        return self.conv(x.view(1, 4, self.c1, self.a).transpose(2, 1).softmax(1)).view(1, 4, self.a)


class BNContrastiveHead(nn.Module):
    """영역 임베딩 x [1, C, H, W] 와 텍스트 임베딩 w [1, K, C] 의 내적으로 클래스 logit [1, K, H, W] 을 만든다."""

    def __init__(self, embed):
        super().__init__()
        self.norm = nn.BatchNorm2d(embed, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        self.logit_scale = nn.Parameter(-1.0 * torch.ones([]))

    def forward(self, x, w):
        x = self.norm(x)
        x = torch.einsum("bchw,bkc->bkhw", x, w)
        return x * self.logit_scale.exp() + self.bias


class SwiGLUFFN(nn.Module):
    """Linear -> 반으로 나눠 SiLU(x1) * x2 -> Linear. 텍스트 임베딩 변환에 쓴다."""

    def __init__(self, gc, ec, e=4):
        super().__init__()
        self.w12 = nn.Linear(gc, e * ec)
        self.w3 = nn.Linear(e * ec // 2, ec)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class Residual(nn.Module):
    """감싼 모듈의 출력에 입력을 더한다."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return x + self.m(x)
