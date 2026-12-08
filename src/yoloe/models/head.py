"""
The head and text adapter shared by the three families.

Only the parts of the original head (YOLOESegment / YOLOESegment26) needed for text prompt detection are kept.
Not built:
  - savpe       visual prompt encoder
  - proto, cv5  segmentation mask branch
  - reprta      text embedding transform -> split out as TextAdapter

Fixed to make the graph static:
  - input size (imgsz) and the resulting anchor / stride tensors (precomputed as buffers)
  - number of classes (num_classes) — the second dimension of cls_pe
  - batch size 1 (all reshape arguments are Python ints, so no Shape operation appears)
"""

import torch
import torch.nn as nn

from yoloe.models.blocks import DFL, BNContrastiveHead, Conv, DWConv, Residual, SwiGLUFFN, fuse_conv_bn

STRIDES = (8, 16, 32)
EMBED = 512
TRAIN_NC = 80  # nc the checkpoints were trained with. Sets the width of the class branch.


class TextAdapter(nn.Module):
    """
    reprta of the original head + L2 normalize. Needs to run only once, when the classes are chosen.

    Input:  raw_tpe [1, num_classes, 512] — text encoder (MobileCLIP) output
    Output: cls_pe  [1, num_classes, 512] — second input of the detector
    """

    def __init__(self, embed=EMBED):
        super().__init__()
        self.reprta = Residual(SwiGLUFFN(embed, embed))

    def forward(self, raw_tpe):
        x = self.reprta(raw_tpe)
        # Same computation as F.normalize. Written out, it adds no Shape / Expand nodes in ONNX.
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def load_checkpoint_state(self, state, head_index):
        """Load `model.<head_index>.reprta.*` from a checkpoint state_dict."""
        prefix = f"model.{head_index}."
        own = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix + "reprta.")}
        self.load_state_dict(own, strict=True)
        return self


def make_anchors(imgsz, offset=0.5):
    """Return grid cell centers [2, A] and the stride of each cell [1, A]. A is the cell count over the three resolutions."""
    points, strides = [], []
    for s in STRIDES:
        h = w = imgsz // s
        sy, sx = torch.meshgrid(torch.arange(h) + offset, torch.arange(w) + offset, indexing="ij")
        points.append(torch.stack((sx, sy), -1).view(-1, 2))
        strides.append(torch.full((h * w, 1), float(s)))
    return torch.cat(points).transpose(0, 1).contiguous(), torch.cat(strides).transpose(0, 1).contiguous()


class DetectHead(nn.Module):
    """
    Decoded boxes and class probabilities from feature maps at three resolutions and the text embeddings.

      cv2  box branch. 4 * reg_max values per anchor
      cv3  class branch. A 512-dimensional embedding per anchor
      cv4  dot product of that embedding and the text embeddings -> class logits

    Two arguments cover the differences between families.

      reg_max     16 (v8, v11): each box side is a distribution over 16 bins; DFL takes the expected value
                  1  (v26):     the distance is predicted directly. No DFL
      light_cls   False (v8):   the class branch is two 3x3 Convs
                  True (v11, v26): two pairs of 3x3 depth-wise Conv + 1x1 Conv (cheaper)
    """

    def __init__(self, ch, num_classes, imgsz, reg_max=16, light_cls=False, embed=EMBED):
        super().__init__()
        if imgsz % max(STRIDES):
            raise ValueError(f"imgsz must be a multiple of {max(STRIDES)}: {imgsz}")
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
        """Fold the BatchNorm of cv4 into the last Conv2d of cv3, and turn exp(logit_scale) into a constant."""
        for cls_branch, contrastive in zip(self.cv3, self.cv4):
            if isinstance(contrastive.norm, nn.BatchNorm2d):
                cls_branch[-1] = fuse_conv_bn(cls_branch[-1], contrastive.norm)
                contrastive.norm = nn.Identity()
            contrastive.fuse_scale()

    def forward(self, feats, cls_pe):
        outs = []
        for i, x in enumerate(feats):
            y = torch.cat((self.cv2[i](x), self.cv4[i](self.cv3[i](x), cls_pe)), 1)
            outs.append(y.view(1, self.no, -1))
        box, cls = torch.cat(outs, 2).split((self.reg_max * 4, self.nc), 1)

        if self.reg_max > 1:
            box = self.dfl(box)
        lt, rb = box.split((2, 2), 1)  # distances from the anchor center to the top-left / bottom-right corners
        anchors = self.anchors.unsqueeze(0)
        x1y1, x2y2 = anchors - lt, anchors + rb
        dbox = torch.cat(((x1y1 + x2y2) / 2, x2y2 - x1y1), 1) * self.strides  # xywh, in pixels
        return torch.cat((dbox, cls.sigmoid()), 1)
