"""
YOLOE-v8 (text prompt, detection only).

블록은 blocks.py, head 는 head.py, 실행 뼈대는 base.py 의 것을 쓴다.
이 파일에는 v8 에만 해당하는 것을 둔다: 크기 설정(SCALES) 과 층 목록.
s / m / l 은 구조가 같고 SCALES 의 숫자만 다르므로 한 클래스로 만든다.

층 번호는 원본 체크포인트의 state_dict 키(`model.<번호>.`)와 같다. head 는 22 번이다.
"""

from yoloe.models.base import StaticDetector, YoloeModels, scaled, upsample
from yoloe.models.blocks import SPPF, C2f, Concat, Conv
from yoloe.models.head import EMBED, DetectHead, TextAdapter

# (depth, width, max_channels) — yoloe-v8-seg.yaml 의 scales
SCALES = {
    "s": (0.33, 0.50, 1024),
    "m": (0.67, 0.75, 768),
    "l": (1.00, 1.00, 512),
}

HEAD_INDEX = 22


class YOLOEStaticDetect(StaticDetector):
    unused_head_parts = ("savpe", "proto", "cv5", "reprta")

    def __init__(self, scale="s", num_classes=10, imgsz=640):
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
        head = DetectHead((c3, c4, c5), num_classes, imgsz, reg_max=16, light_cls=False)  # 22
        super().__init__(layers, head_from=(15, 18, 21), head=head)


def build(scale, num_classes, imgsz, state):
    """체크포인트 state_dict 로부터 가중치가 들어간 모델 쌍을 만든다 (base.py 의 형식)."""
    return YoloeModels(
        text_adapter=TextAdapter().load_checkpoint_state(state, HEAD_INDEX).eval(),
        detector=YOLOEStaticDetect(scale, num_classes, imgsz).load_checkpoint_state(state).eval().fuse(),
        embed_dim=EMBED,
    )
