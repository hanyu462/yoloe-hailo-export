"""
YOLOE-v8 (text prompt). Segmentation (YOLOEStaticSegment, the default) and detection only (YOLOEStaticDetect).

Blocks come from blocks.py, the head from head.py, the skeleton from base.py.
This file holds only what is specific to v8: the scale table (SCALES) and the layer list.
The two task classes share the layer list and differ only in the head.
s / m / l share one structure and differ only in the SCALES numbers, so they are one class.

Layer numbers match the state_dict keys of the original checkpoint (`model.<number>.`). The head is number 22.
"""

from yoloe.models.base import StaticDetector, build_models, scaled, upsample
from yoloe.models.blocks import SPPF, C2f, Concat, Conv
from yoloe.models.head import DetectHead, SegmentHead

# (depth, width, max_channels) — scales in yoloe-v8-seg.yaml
SCALES = {
    "s": (0.33, 0.50, 1024),
    "m": (0.67, 0.75, 768),
    "l": (1.00, 1.00, 512),
}

HEAD_INDEX = 22


HEAD_FROM = (15, 18, 21)
HEAD = dict(reg_max=16, light_cls=False)


def make_layers(scale):
    """Backbone and neck, shared by both tasks. Returns (layers, head input channels, mask prototype width)."""
    c, n = scaled(SCALES[scale])
    c1, c2, c3, c4, c5 = c(64), c(128), c(256), c(512), c(1024)
    up = upsample

    layers = [
        (Conv(3, c1, 3, 2), -1),             # 0  P1/2
        (Conv(c1, c2, 3, 2), -1),            # 1  P2/4
        (C2f(c2, c2, n(3), True), -1),       # 2
        (Conv(c2, c3, 3, 2), -1),            # 3  P3/8
        (C2f(c3, c3, n(6), True), -1),       # 4
        (Conv(c3, c4, 3, 2), -1),            # 5  P4/16
        (C2f(c4, c4, n(6), True), -1),       # 6
        (Conv(c4, c5, 3, 2), -1),            # 7  P5/32
        (C2f(c5, c5, n(3), True), -1),       # 8
        (SPPF(c5, c5, 5), -1),               # 9
        (up(), -1),                          # 10
        (Concat(), (-1, 6)),                 # 11
        (C2f(c5 + c4, c4, n(3)), -1),        # 12
        (up(), -1),                          # 13
        (Concat(), (-1, 4)),                 # 14
        (C2f(c4 + c3, c3, n(3)), -1),        # 15 P3 out
        (Conv(c3, c3, 3, 2), 15),            # 16
        (Concat(), (-1, 12)),                # 17
        (C2f(c3 + c4, c4, n(3)), -1),        # 18 P4 out
        (Conv(c4, c4, 3, 2), -1),            # 19
        (Concat(), (-1, 9)),                 # 20
        (C2f(c4 + c5, c5, n(3)), -1),        # 21 P5 out
    ]
    return layers, (c3, c4, c5), c(256)


class YOLOEStaticDetect(StaticDetector):
    """Detection: one output [1, 4 + num_classes, anchors]."""

    unused_head_parts = ("savpe", "proto", "cv5", "reprta")

    def __init__(self, scale="s", num_classes=10, imgsz=640):
        layers, ch, _ = make_layers(scale)
        super().__init__(layers, HEAD_FROM, DetectHead(ch, num_classes, imgsz, **HEAD))


class YOLOEStaticSegment(StaticDetector):
    """Segmentation: the detection output, mask coefficients [1, 32, anchors] and mask prototypes."""

    unused_head_parts = ("savpe", "reprta")

    def __init__(self, scale="s", num_classes=10, imgsz=640):
        layers, ch, proto_width = make_layers(scale)
        head = SegmentHead(ch, num_classes, imgsz, **HEAD, proto_width=proto_width)
        super().__init__(layers, HEAD_FROM, head)


def build(scale, num_classes, imgsz, state, task="segment"):
    """
    Build the model pair with weights loaded from a checkpoint state_dict (see base.py for the format).

    task="segment" (default, what the checkpoints are) returns the detection output, mask coefficients and
    mask prototypes. task="detect" leaves the mask branch out and returns the detection output only.
    """
    classes = {"detect": YOLOEStaticDetect, "segment": YOLOEStaticSegment}
    return build_models(classes, HEAD_INDEX, scale, num_classes, imgsz, state, task)
