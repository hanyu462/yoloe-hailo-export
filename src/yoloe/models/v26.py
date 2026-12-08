"""
YOLOE-26 (text prompt, detection only).

Differences from v11:
  - the first Conv of SPPF has no activation, and the input is added to the output
  - every C3k2 in the neck uses C3k, and the last C3k2 (number 22) contains attention
  - the head predicts box distances directly (reg_max=1, no DFL)
  - the head has two sets of branches

The two sets of head branches:
  The checkpoint holds both `cv2/cv3/cv4` (one-to-many, a training aid) and `one2one_cv2/cv3/cv4`
  (one-to-one, for inference). YOLO26 is trained so that the one-to-one branch needs no NMS
  to pick results, so only the one-to-one branch is loaded here.
  On loading, `one2one_cv2` is renamed to `cv2` to fit the shared DetectHead.

The output is the same as the other families: [1, 4 + num_classes, anchors], (cx, cy, w, h) + per-class probabilities.
The top-300-by-score selection the original does afterwards is not included.
"""

from yoloe.models.base import StaticDetector, YoloeModels, scaled, upsample
from yoloe.models.blocks import C2PSA, SPPF, C3k2, Concat, Conv
from yoloe.models.head import EMBED, DetectHead, TextAdapter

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


class YOLOEStaticDetect(StaticDetector):
    # cv2 / cv3 / cv4 are the one-to-many branches and are not used (select_state puts one-to-one in their place)
    unused_head_parts = ("savpe", "proto", "cv5", "one2one_cv5", "reprta", "cv2", "cv3", "cv4")

    def __init__(self, scale="s", num_classes=10, imgsz=640):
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
        head = DetectHead((c3, c4, c5), num_classes, imgsz, reg_max=1, light_cls=True)  # 23
        super().__init__(layers, head_from=(16, 19, 22), head=head)

    def select_state(self, state):
        """Drop the unused branches and strip `one2one_` from the one-to-one branch names so they land on cv2 / cv3 / cv4."""
        prefix = f"model.{self.head_index}."
        return {
            k.replace(prefix + ONE2ONE, prefix, 1): v for k, v in super().select_state(state).items()
        }


def build(scale, num_classes, imgsz, state):
    """Build the model pair with weights loaded from a checkpoint state_dict (see base.py for the format)."""
    return YoloeModels(
        text_adapter=TextAdapter().load_checkpoint_state(state, HEAD_INDEX).eval(),
        detector=YOLOEStaticDetect(scale, num_classes, imgsz).load_checkpoint_state(state).eval().fuse(),
        embed_dim=EMBED,
    )
