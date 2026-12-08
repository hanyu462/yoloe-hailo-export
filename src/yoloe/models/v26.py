"""
YOLOE-26 (text prompt, detection only).

v11 과 다른 점:
  - SPPF 의 첫 Conv 에 활성화 함수가 없고 입력을 출력에 더한다
  - neck 의 C3k2 가 모두 C3k 를 쓰고, 마지막 C3k2(22 번)에는 attention 이 들어간다
  - head 가 box 거리를 직접 예측한다 (reg_max=1, DFL 없음)
  - head 의 가지가 두 벌이다

head 의 두 벌:
  체크포인트에는 `cv2/cv3/cv4` (one-to-many, 학습 보조용) 와 `one2one_cv2/cv3/cv4`
  (one-to-one, 추론용) 가 함께 들어 있다. YOLO26 은 one-to-one 가지를 쓰면 NMS 없이
  결과를 고를 수 있게 학습되어 있으므로, 여기서는 one-to-one 가지만 읽는다.
  읽을 때 `one2one_cv2` -> `cv2` 로 이름을 바꿔 공용 DetectHead 에 넣는다.

출력은 다른 계열과 같은 [1, 4 + num_classes, anchors], (cx, cy, w, h) + 클래스별 확률이다.
원본이 그 뒤에 하는 "점수 상위 300 개 고르기" 는 포함하지 않는다.
"""

from yoloe.models.base import StaticDetector, YoloeModels, scaled, upsample
from yoloe.models.blocks import C2PSA, SPPF, C3k2, Concat, Conv
from yoloe.models.head import EMBED, DetectHead, TextAdapter

# (depth, width, max_channels) — yoloe-26-seg.yaml 의 scales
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
    # cv2 / cv3 / cv4 는 one-to-many 가지라 쓰지 않는다 (select_state 에서 one-to-one 으로 대체)
    unused_head_parts = ("savpe", "proto", "cv5", "one2one_cv5", "reprta", "cv2", "cv3", "cv4")

    def __init__(self, scale="s", num_classes=10, imgsz=640):
        c, n = scaled(SCALES[scale])
        c1, c2, c3, c4, c5 = c(64), c(128), c(256), c(512), c(1024)
        big = scale in ("m", "l", "x")  # 큰 모델은 모든 C3k2 가 C3k 를 쓴다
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
        """쓰지 않는 가지를 빼고, one-to-one 가지의 이름에서 `one2one_` 을 떼어 cv2 / cv3 / cv4 자리에 넣는다."""
        prefix = f"model.{self.head_index}."
        return {
            k.replace(prefix + ONE2ONE, prefix, 1): v for k, v in super().select_state(state).items()
        }


def build(scale, num_classes, imgsz, state):
    """체크포인트 state_dict 로부터 가중치가 들어간 모델 쌍을 만든다 (base.py 의 형식)."""
    return YoloeModels(
        text_adapter=TextAdapter().load_checkpoint_state(state, HEAD_INDEX).eval(),
        detector=YOLOEStaticDetect(scale, num_classes, imgsz).load_checkpoint_state(state).eval().fuse(),
        embed_dim=EMBED,
    )
