# 기준 출력

`outputs.npz` 는 원본 구현으로 계산한 검출기 출력의 일부다. `tests/test_reference.py` 가 이 값과 비교한다.

- 키: 모델 이름 (`yoloe-v8s-seg` 등 11 개)
- 값: `[14, 87]` — 출력 `[1, 4 + 10, 8400]` 에서 anchor 를 97 개마다 하나씩 뽑은 것
- 입력: `torch.manual_seed(0)` 뒤 `torch.rand(1, 3, 640, 640)`, `torch.randn(1, 10, 512)` (클래스 10 개, 640x640)

| 계열 | 원본 구현 |
|---|---|
| v8, 11 | YOLOE 포크 (`hanyu462/yoloe` 커밋 `194ecec`) |
| 26 | 공식 `ultralytics` 8.4.230, head 의 one-to-one 가지 |

원본에서는 head 의 `reprta` 로 텍스트 임베딩을 변환하고, box 를 (cx, cy, w, h) 픽셀 단위로 디코드한 뒤
클래스 logit 에 sigmoid 를 적용한 값을 썼다. 26 의 상위 k 개 선택은 포함하지 않는다.

## mask

`masks.npz` 는 같은 입력에 대한 mask 가지의 출력 일부다. 원본 모델을 실행해 head 의 입력을 얻은 뒤,
원본 head 의 `cv5` (26 은 `one2one_cv5`) 와 `proto` 모듈로 계산했다.

- `<모델 이름>/mask_coeff`: `[32, 87]` — `[1, 32, 8400]` 에서 anchor 를 97 개마다 하나씩
- `<모델 이름>/proto`: `[32, 5, 5]` — `[1, 32, 160, 160]` 에서 `[8::32, 8::32]`
