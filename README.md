# yoloe-on-hailo

YOLOE 체크포인트를 내려받고, `ultralytics` 패키지 없이 state_dict 로 읽어 PyTorch 모델로 만든다.

```
이름 --download--> 파일(.pt) --state_dict--> {이름: float32 텐서} --models--> 모델
```

`download`, `state_dict`, `models` 는 서로를 import 하지 않는다. 필요한 함수 하나만 가져다 쓸 수 있다.

## 구조

```
src/yoloe/
  download.py      이름 -> 로컬 파일. 받을 수 있는 파일 목록 포함 (표준 라이브러리만 사용)
  state_dict.py    로컬 파일 -> state_dict (torch 만 사용)
  models/
    blocks.py      모델을 조립하는 공용 블록: Conv, C2f, C3k2, SPPF, C2PSA 등 (torch 만 사용)
    head.py        공용 head (DetectHead) 와 텍스트 어댑터 (TextAdapter)
    base.py        층 목록을 실행하는 뼈대 (StaticDetector), build() 가 돌려주는 형식 (YoloeModels)
    v8.py          YOLOE-v8  크기 설정과 층 목록 (s, m, l)
    v11.py         YOLOE-11  크기 설정과 층 목록 (s, m, l)
    v26.py         YOLOE-26  크기 설정과 층 목록 (n, s, m, l, x)
scripts/
  download.py      체크포인트 받기
  state_dict.py    체크포인트 내용 확인, state_dict 로 저장
tests/
weights/           내려받은 체크포인트 (git 제외)
```

## 설치

```bash
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate
```

## 사용

### 1. download

```bash
python scripts/download.py --list                    # 받을 수 있는 이름
python scripts/download.py --model yoloe-26s-seg     # 하나 받기
python scripts/download.py --all                     # 전부 받기 (약 700MB)
```

```python
from yoloe.download import fetch_weights
path = fetch_weights("yoloe-26s-seg")   # weights/yoloe-26s-seg.pt
```

파일이 이미 있으면 다시 받지 않고 sha256 만 확인한다. 해시가 다르면 덮어쓰지 않고 중단한다.

| 계열 | 크기 | 출처 |
|---|---|---|
| `yoloe-v8{s,m,l}-seg` | s, m, l | [jameslahm/yoloe](https://huggingface.co/jameslahm/yoloe) |
| `yoloe-11{s,m,l}-seg` | s, m, l | [jameslahm/yoloe](https://huggingface.co/jameslahm/yoloe) |
| `yoloe-26{n,s,m,l,x}-seg` | n, s, m, l, x | [ultralytics/assets](https://github.com/ultralytics/assets/releases/tag/v8.4.0) |

받을 파일을 추가하려면 `download.py`의 `WEIGHTS`에 이름, URL, sha256 을 넣는다.

### 2. state_dict

```bash
python scripts/state_dict.py weights/yoloe-v8s-seg.pt             # 요약
python scripts/state_dict.py weights/yoloe-v8s-seg.pt --list      # 모든 텐서의 이름과 크기
python scripts/state_dict.py weights/yoloe-v8s-seg.pt --classes   # 파일이 참조하는 클래스 이름
python scripts/state_dict.py weights/yoloe-v8s-seg.pt --save v8s.state.pt
```

```python
from yoloe.state_dict import read_state_dict
state = read_state_dict("weights/yoloe-v8s-seg.pt")   # {"model.0.conv.weight": tensor, ...}
```

원본 체크포인트는 모델 객체를 pickle 한 것이라 본래 `ultralytics` 패키지가 있어야 열린다.
여기서는 같은 이름의 빈 클래스를 대신 넣어 텐서만 꺼낸다.
파일은 안전 모드(`weights_only=True`)로 열며, `torch.nn` / `ultralytics.nn` 밖의 클래스를 참조하면 중단한다.

단계별 결과가 필요하면 `referenced_classes`, `read_checkpoint`, `extract_state_dict` 를 따로 쓴다.

### 3. models

```python
from yoloe.models import v8, v11, v26

models = v8.build("s", num_classes=10, imgsz=640, state=state)     # yoloe-v8s-seg
models = v11.build("s", num_classes=10, imgsz=640, state=state)    # yoloe-11s-seg
models = v26.build("n", num_classes=10, imgsz=640, state=state)    # yoloe-26n-seg

cls_pe = models.text_adapter(raw_tpe)        # [1, 10, 512] -> [1, 10, 512]
output = models.detector(images, cls_pe)     # [1, 3, 640, 640] -> [1, 14, 8400]
```

세 계열 모두 출력 형식이 같다: `(cx, cy, w, h)` 픽셀 단위 + 클래스별 확률. 클래스 수와 입력 크기는 만들 때 고정된다.
NMS 나 상위 k 개 선택은 포함하지 않는다. YOLOE-26 은 head 의 one-to-one 가지를 쓰므로 NMS 없이 점수 상위만 고르면 된다.

| 계열 | 파일 | 크기 | 원본 구현과 출력 비교 |
|---|---|---|---|
| YOLOE-v8 | `models/v8.py` | s, m, l | 일치 (YOLOE 포크 기준) |
| YOLOE-11 | `models/v11.py` | s, m, l | 일치 (YOLOE 포크 기준) |
| YOLOE-26 | `models/v26.py` | n, s, m, l, x | 일치 (공식 ultralytics 8.4.230 기준) |

차이는 box 0.05 픽셀 이내, 클래스 확률 2e-4 이내로 float32 반올림 수준이다. 기준값은 `tests/reference/` 에 있다.
크기(s/m/l)는 구조가 같고 숫자만 달라서 파일을 나누지 않는다.

정적 ONNX export 와 Hailo 컴파일은 아직 여기에 없다. YOLOE-11 과 26 에는 attention 블록(행렬 곱 + softmax)이 있어
Hailo 컴파일러가 받아주는지 따로 확인해야 한다.

### 4. 테스트

```bash
pytest                   # 네트워크 없이 도는 테스트
pytest -m integration    # 실제 파일로 download -> state_dict -> models, 원본 출력과 비교
```

## 라이선스

`src/yoloe/models/`는 [YOLOE](https://github.com/THU-MIG/yoloe)(AGPL-3.0)의 모델 코드를 바탕으로 다시 작성한 것이다.
체크포인트는 각 출처의 라이선스(AGPL-3.0)를 따른다.
