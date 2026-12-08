"""
The skeleton shared by the model families (v8, v11, v26).

  YoloeModels      what each family's build() returns (text adapter + detector)
  StaticDetector   the common behavior: run a list of layers in order, then call the head

A family file defines its layer list once, a detection and a segmentation class on top of it
(they differ only in the head), and this function:

    def build(scale, num_classes, imgsz, state, task="segment") -> YoloeModels

`state` is the {name: tensor} dict returned by state_dict.read_state_dict(). The two returned modules
must have their weights loaded, be in eval mode, and have BatchNorm folded into Conv.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from yoloe.models.blocks import Conv
from yoloe.models.head import EMBED, DetectHead, TextAdapter


@dataclass(frozen=True)
class YoloeModels:
    # raw_tpe [1, num_classes, embed_dim] -> cls_pe [1, num_classes, embed_dim]
    text_adapter: nn.Module
    # (images [1, 3, imgsz, imgsz], cls_pe) -> one tensor or a tuple of tensors
    detector: nn.Module
    embed_dim: int
    # Names of the detector outputs. One per output.
    output_names: tuple = ("output",)


def scaled(scale_row):
    """
    From a scale row (depth, width, max_channels), make two functions that compute channel and repeat counts.

      c(256)  base width 256 times the width multiple, rounded up to a multiple of 8
      n(2)    base repeat count 2 times the depth multiple (at least 1)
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
        cls_pe: [1, num_classes, 512] — L2-normalized text embeddings (TextAdapter output)
    Output:
        [1, 4 + num_classes, anchors] — (cx, cy, w, h) in pixels + per-class probabilities. No NMS.
        With a SegmentHead: that tensor, mask coefficients [1, 32, anchors] and prototypes [1, 32, imgsz/4, imgsz/4].

    layers is a list of (module, input index). An index of -1 takes the output of the previous layer,
    an int takes the output of that layer, and a tuple takes the outputs of several layers as a list.
    The position in the list is the layer number in the checkpoint (`model.<number>.`); the head gets the next number.
    """

    # Head branches that exist in the checkpoint but are not used. Set per family.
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
        """Pick the tensors this model uses from a checkpoint state_dict."""
        unused = tuple(f"model.{self.head_index}.{part}." for part in self.unused_head_parts)
        return {k: v for k, v in state.items() if not k.startswith(unused)}

    def load_checkpoint_state(self, state):
        """Load a state_dict from state_dict.read_state_dict(). Apart from the unused branches, keys must match exactly."""
        self.load_state_dict(self.select_state(state), strict=True)
        return self

    @torch.no_grad()
    def fuse(self):
        """Fold every BatchNorm into the Conv before it. Call in eval mode only."""
        assert not self.training
        for m in self.modules():
            if isinstance(m, (Conv, DetectHead)):
                m.fuse()
        return self


def upsample():
    return nn.Upsample(scale_factor=2, mode="nearest")


TASKS = ("detect", "segment")
OUTPUT_NAMES = {"detect": ("output",), "segment": ("output", "mask_coeff", "proto")}


def build_models(detector_classes, head_index, scale, num_classes, imgsz, state, task):
    """Shared body of the per-family build(): pick the class for `task`, load weights, eval, fuse."""
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}: {task!r}")
    detector = detector_classes[task](scale, num_classes, imgsz)
    return YoloeModels(
        text_adapter=TextAdapter().load_checkpoint_state(state, head_index).eval(),
        detector=detector.load_checkpoint_state(state).eval().fuse(),
        embed_dim=EMBED,
        output_names=OUTPUT_NAMES[task],
    )
