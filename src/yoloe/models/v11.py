"""
YOLOE-11 (text prompt, detection only).

Differences from v8:
  - the backbone block is C3k2 instead of C2f, and the backbone ends with an attention block (C2PSA)
  - the class branch of the head is the light form (depth-wise Conv)
  - one more layer, so the head is number 23

s / m / l share one structure and differ only in the SCALES numbers, except that in m and l every C3k2 uses C3k.
"""

from yoloe.models.base import StaticDetector, YoloeModels, scaled, upsample
from yoloe.models.blocks import C2PSA, SPPF, C3k2, Concat, Conv
from yoloe.models.head import EMBED, DetectHead, TextAdapter

# (depth, width, max_channels) — scales in yoloe-11-seg.yaml
SCALES = {
    "s": (0.50, 0.50, 1024),
    "m": (0.50, 1.00, 512),
    "l": (1.00, 1.00, 512),
}

HEAD_INDEX = 23


class YOLOEStaticDetect(StaticDetector):
    unused_head_parts = ("savpe", "proto", "cv5", "reprta")

    def __init__(self, scale="s", num_classes=10, imgsz=640):
        c, n = scaled(SCALES[scale])
        c1, c2, c3, c4, c5 = c(64), c(128), c(256), c(512), c(1024)
        big = scale in ("m", "l")  # in the larger models every C3k2 uses C3k
        up = upsample

        layers = [
            (Conv(3, c1, 3, 2), -1),                         # 0  P1/2
            (Conv(c1, c2, 3, 2), -1),                        # 1  P2/4
            (C3k2(c2, c3, n(2), big, e=0.25), -1),           # 2
            (Conv(c3, c3, 3, 2), -1),                        # 3  P3/8
            (C3k2(c3, c4, n(2), big, e=0.25), -1),           # 4
            (Conv(c4, c4, 3, 2), -1),                        # 5  P4/16
            (C3k2(c4, c4, n(2), True), -1),                  # 6
            (Conv(c4, c5, 3, 2), -1),                        # 7  P5/32
            (C3k2(c5, c5, n(2), True), -1),                  # 8
            (SPPF(c5, c5, 5), -1),                           # 9
            (C2PSA(c5, n(2)), -1),                           # 10
            (up(), -1),                                      # 11
            (Concat(), (-1, 6)),                             # 12
            (C3k2(c5 + c4, c4, n(2), big), -1),              # 13
            (up(), -1),                                      # 14
            (Concat(), (-1, 4)),                             # 15
            (C3k2(c4 + c4, c3, n(2), big), -1),              # 16 P3 out
            (Conv(c3, c3, 3, 2), -1),                        # 17
            (Concat(), (-1, 13)),                            # 18
            (C3k2(c3 + c4, c4, n(2), big), -1),              # 19 P4 out
            (Conv(c4, c4, 3, 2), -1),                        # 20
            (Concat(), (-1, 10)),                            # 21
            (C3k2(c4 + c5, c5, n(2), True), -1),             # 22 P5 out
        ]
        head = DetectHead((c3, c4, c5), num_classes, imgsz, reg_max=16, light_cls=True)  # 23
        super().__init__(layers, head_from=(16, 19, 22), head=head)


def build(scale, num_classes, imgsz, state):
    """Build the model pair with weights loaded from a checkpoint state_dict (see base.py for the format)."""
    return YoloeModels(
        text_adapter=TextAdapter().load_checkpoint_state(state, HEAD_INDEX).eval(),
        detector=YOLOEStaticDetect(scale, num_classes, imgsz).load_checkpoint_state(state).eval().fuse(),
        embed_dim=EMBED,
    )
