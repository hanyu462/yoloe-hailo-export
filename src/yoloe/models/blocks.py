"""
Shared building blocks for YOLOE models. Uses torch only and imports no other module of this package.

Only the parts live here. The order and sizes they are stacked in are decided by the per-family files.
Submodule names (conv, bn, cv1, cv2, m, ...) match the state_dict keys of the original checkpoints,
so checkpoint tensors can be loaded by name without renaming.

  basic       Conv, DWConv, Concat
  backbone    Bottleneck, C2f, C3k, C3k2, SPPF
  attention   Attention, PSABlock, C2PSA
  head        DFL, BNContrastiveHead, Proto, Proto26
  text        SwiGLUFFN, Residual

Which family uses what:
  v8    Conv, C2f(Bottleneck), SPPF
  v11   Conv, C3k2(Bottleneck or C3k), SPPF, C2PSA, DWConv in the head
  v26   same as v11, with options on SPPF and C3k2 (act=False + shortcut, attn=True)

BatchNorm follows the ultralytics settings (eps=1e-3, momentum=0.03).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

BN_EPS = 1e-3
BN_MOMENTUM = 0.03


def fuse_conv_bn(conv, bn):
    """Return a new Conv2d with the following BatchNorm2d folded into its weights."""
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
    """Conv2d + BatchNorm2d + SiLU. The basic unit of almost every block. act=False drops the activation."""

    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    @torch.no_grad()
    def fuse(self):
        """Fold the BatchNorm into the conv. Same output, one operation fewer."""
        if isinstance(self.bn, nn.BatchNorm2d):
            self.conv = fuse_conv_bn(self.conv, self.bn)
            self.bn = nn.Identity()


class DWConv(Conv):
    """Depth-wise Conv: each channel is computed separately, without mixing (groups = number of channels)."""

    def __init__(self, c1, c2, k=1, s=1, act=True):
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), act=act)


class Concat(nn.Module):
    """Concatenate feature maps along the channel axis."""

    def forward(self, xs):
        return torch.cat(xs, 1)


class Bottleneck(nn.Module):
    """Two 3x3 Convs. The middle width is c2 * e; with shortcut the input is added to the output."""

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
    """Split the input in two, run n inner blocks in sequence, and concatenate every intermediate result."""

    def __init__(self, c1, c2, n=1, shortcut=False, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))  # chunk() would add Shape nodes in ONNX
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3k(nn.Module):
    """Two branches, only one of which goes through n Bottlenecks, then merged. The inner block of C3k2."""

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
    Same flow as C2f with a different inner block. The backbone block of v11 and v26.

      c3k=False            Bottleneck
      c3k=True             C3k
      attn=True (v26)      Bottleneck followed by PSABlock (attention)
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
    Apply the same MaxPool three times in a row to see several receptive field sizes at once.

    In v26 the first Conv has no activation (act=False) and the input is added to the output (shortcut=True).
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
    Multi-head self-attention. Every position of the feature map attends to every other.

    The input size is read as Python ints for the reshapes, so an exported graph is fixed to that size.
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
    """Attention followed by a small feed-forward, each with a residual connection."""

    def __init__(self, c, num_heads=4):
        super().__init__()
        self.attn = Attention(c, num_heads=num_heads, attn_ratio=0.5)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))

    def forward(self, x):
        x = x + self.attn(x)
        return x + self.ffn(x)


class C2PSA(nn.Module):
    """Split the input in two, run one half through n PSABlocks, then merge. Sits at the end of the backbone."""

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
    Distribution Focal Loss decoder: the expected value over c1 bins for each box side.

    Static version with batch 1 and a fixed anchor count. Input [1, 4 * c1, anchors] -> output [1, 4, anchors].
    """

    def __init__(self, c1, num_anchors):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        self.c1 = c1
        self.a = num_anchors

    def forward(self, x):
        return self.conv(x.view(1, 4, self.c1, self.a).transpose(2, 1).softmax(1)).view(1, 4, self.a)


class BNContrastiveHead(nn.Module):
    """Class logits [1, K, H, W] as the dot product of region embeddings x [1, C, H, W] and text embeddings w [1, K, C]."""

    def __init__(self, embed):
        super().__init__()
        self.norm = nn.BatchNorm2d(embed, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        self.logit_scale = nn.Parameter(-1.0 * torch.ones([]))
        self.scale = None  # after fuse: exp(logit_scale) precomputed as a Python number

    def fuse_scale(self):
        """Turn exp(logit_scale) into a constant, so no Exp node is left in the ONNX graph."""
        self.scale = self.logit_scale.exp().item()

    def forward(self, x, w):
        x = self.norm(x)
        x = torch.einsum("bchw,bkc->bkhw", x, w)
        scale = self.logit_scale.exp() if self.scale is None else self.scale
        return x * scale + self.bias


class Proto(nn.Module):
    """
    Mask prototypes: c2 masks covering the whole image, at twice the resolution of the input feature map.

    A mask of one object is a weighted sum of these, with the weights (mask coefficients) coming from the head.
    """

    def __init__(self, c1, c_=256, c2=32):
        super().__init__()
        self.cv1 = Conv(c1, c_, 3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)
        self.cv2 = Conv(c_, c_, 3)
        self.cv3 = Conv(c_, c2, 1)

    def forward(self, x):
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class Proto26(Proto):
    """
    Proto of v26: the lower resolution feature maps are brought to the size of the first one and added to it
    before the prototypes are computed.

    The original also has a `semseg` branch. It is used only in training and is not built here.
    """

    def __init__(self, ch, c_=256, c2=32):
        super().__init__(c_, c_, c2)
        self.feat_refine = nn.ModuleList(Conv(x, ch[0], 1) for x in ch[1:])
        self.feat_fuse = Conv(ch[0], c_, 3)

    def forward(self, xs):
        feat = xs[0]
        for i, refine in enumerate(self.feat_refine):
            feat = feat + F.interpolate(refine(xs[i + 1]), scale_factor=2 ** (i + 1), mode="nearest")
        return super().forward(self.feat_fuse(feat))


class SwiGLUFFN(nn.Module):
    """Linear -> split in two, SiLU(x1) * x2 -> Linear. Used to transform text embeddings."""

    def __init__(self, gc, ec, e=4):
        super().__init__()
        self.half = e * ec // 2
        self.w12 = nn.Linear(gc, 2 * self.half)
        self.w3 = nn.Linear(self.half, ec)

    def forward(self, x):
        x1, x2 = self.w12(x).split((self.half, self.half), -1)
        return self.w3(F.silu(x1) * x2)


class Residual(nn.Module):
    """Add the input to the output of the wrapped module."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return x + self.m(x)
