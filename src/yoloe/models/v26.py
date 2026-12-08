"""
YOLOE-26 (text prompt). Segmentation (YOLOEStaticSegment, the default) and detection only (YOLOEStaticDetect).

Differences from v11:
  - the first Conv of SPPF has no activation, and the input is added to the output
  - every C3k2 in the neck uses C3k, and the last C3k2 (number 22) contains attention
  - the head predicts box distances directly (reg_max=1, no DFL)
  - the head has two sets of branches

The two sets of head branches:
  The checkpoint holds both `cv2/cv3/cv4` (one-to-many, a training aid) and `one2one_cv2/cv3/cv4`
  (one-to-one, for inference). YOLO26 is trained so that the one-to-one branch needs no NMS
  to pick results, so only the one-to-one branch is loaded here.
  On loading, `one2one_cv2` is renamed to `cv2` to fit the shared heads. The mask coefficient
  branch works the same way (`one2one_cv5` -> `cv5`).

The detection output is the same as the other families: [1, 4 + num_classes, anchors],
(cx, cy, w, h) + per-class probabilities.
The top-300-by-score selection the original does afterwards is not included.
"""

from yoloe.models.base import StaticDetector, build_models, scaled, upsample
from yoloe.models.blocks import C2PSA, SPPF, C3k2, Concat, Conv
from yoloe.models.head import DetectHead, SegmentHead

# (depth, width, max_channels) — scales in yoloe-26-seg.yaml
SCALES = {
    "n": (0.50, 0.25, 1024),
    "s": (0.50, 0.50, 1024),
    "m": (0.50, 1.00, 512),
    "l": (1.00, 1.00, 512),
    "x": (1.00, 1.50, 512),
}

HEAD_INDEX = 23
ONE2ONE = "one2one_"


HEAD_FROM = (16, 19, 22)
HEAD = dict(reg_max=1, light_cls=True)


def make_layers(scale):
    """Backbone and neck, shared by both tasks. Returns (layers, head input channels, mask prototype width)."""
    c, n = scaled(SCALES[scale])
    c1, c2, c3, c4, c5 = c(64), c(128), c(256), c(512), c(1024)
    big = scale in ("m", "l", "x")  # in the larger models every C3k2 uses C3k
    up = upsample

    layers = [
        (Conv(3, c1, 3, 2), -1),                                 # 0  P1/2
        (Conv(c1, c2, 3, 2), -1),                                # 1  P2/4
        (C3k2(c2, c3, n(2), big, e=0.25), -1),                   # 2
        (Conv(c3, c3, 3, 2), -1),                                # 3  P3/8
        (C3k2(c3, c4, n(2), big, e=0.25), -1),                   # 4
        (Conv(c4, c4, 3, 2), -1),                                # 5  P4/16
        (C3k2(c4, c4, n(2), True), -1),                          # 6
        (Conv(c4, c5, 3, 2), -1),                                # 7  P5/32
        (C3k2(c5, c5, n(2), True), -1),                          # 8
        (SPPF(c5, c5, 5, act=False, shortcut=True), -1),         # 9
        (C2PSA(c5, n(2)), -1),                                   # 10
        (up(), -1),                                              # 11
        (Concat(), (-1, 6)),                                     # 12
        (C3k2(c5 + c4, c4, n(2), True), -1),                     # 13
        (up(), -1),                                              # 14
        (Concat(), (-1, 4)),                                     # 15
        (C3k2(c4 + c4, c3, n(2), True), -1),                     # 16 P3 out
        (Conv(c3, c3, 3, 2), -1),                                # 17
        (Concat(), (-1, 13)),                                    # 18
        (C3k2(c3 + c4, c4, n(2), True), -1),                     # 19 P4 out
        (Conv(c4, c4, 3, 2), -1),                                # 20
        (Concat(), (-1, 10)),                                    # 21
        (C3k2(c4 + c5, c5, 1, True, attn=True), -1),             # 22 P5 out
    ]
    return layers, (c3, c4, c5), c(256)


class One2OneDetector(StaticDetector):
    """Loads the one-to-one branches of the checkpoint in place of the one-to-many ones."""

    def select_state(self, state):
        """Drop the unused branches and strip `one2one_` from the names of the one-to-one branches."""
        prefix = f"model.{self.head_index}."
        return {
            k.replace(prefix + ONE2ONE, prefix, 1): v for k, v in super().select_state(state).items()
        }


class YOLOEStaticDetect(One2OneDetector):
    """Detection: one output [1, 4 + num_classes, anchors]."""

    unused_head_parts = ("savpe", "reprta", "cv2", "cv3", "cv4", "proto", "cv5", "one2one_cv5")

    def __init__(self, scale="s", num_classes=10, imgsz=640):
        layers, ch, _ = make_layers(scale)
        super().__init__(layers, HEAD_FROM, DetectHead(ch, num_classes, imgsz, **HEAD))


class YOLOEStaticSegment(One2OneDetector):
    """Segmentation: the detection output, mask coefficients [1, 32, anchors] and mask prototypes."""

    unused_head_parts = ("savpe", "reprta", "cv2", "cv3", "cv4", "cv5", "proto.semseg")

    def __init__(self, scale="s", num_classes=10, imgsz=640):
        layers, ch, proto_width = make_layers(scale)
        head = SegmentHead(ch, num_classes, imgsz, **HEAD, proto_width=proto_width, multiscale_proto=True)
        super().__init__(layers, HEAD_FROM, head)


def build(scale, num_classes, imgsz, state, task="segment"):
    """
    Build the model pair with weights loaded from a checkpoint state_dict (see base.py for the format).

    task="segment" (default, what the checkpoints are) returns the detection output, mask coefficients and
    mask prototypes. task="detect" leaves the mask branch out and returns the detection output only.
    """
    classes = {"detect": YOLOEStaticDetect, "segment": YOLOEStaticSegment}
    return build_models(classes, HEAD_INDEX, scale, num_classes, imgsz, state, task)
