# yoloe-on-hailo

YOLOE 체크포인트를 내려받고, `ultralytics` 패키지 없이 state_dict 로 읽는다.

```
이름 --download--> 파일(.pt) --state_dict--> {이름: float32 텐서}
```

두 모듈은 서로를 import 하지 않는다. 필요한 함수 하나만 가져다 쓸 수 있다.

## 구조

```
src/yoloe_static/
  download.py      이름 -> 로컬 파일. 받을 수 있는 파일 목록 포함 (표준 라이브러리만 사용)
  state_dict.py    로컬 파일 -> state_dict (torch 만 사용)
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
from yoloe_static.download import fetch_weights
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
from yoloe_static.state_dict import read_state_dict
state = read_state_dict("weights/yoloe-v8s-seg.pt")   # {"model.0.conv.weight": tensor, ...}
```

원본 체크포인트는 모델 객체를 pickle 한 것이라 본래 `ultralytics` 패키지가 있어야 열린다.
여기서는 같은 이름의 빈 클래스를 대신 넣어 텐서만 꺼낸다.
파일은 안전 모드(`weights_only=True`)로 열며, `torch.nn` / `ultralytics.nn` 밖의 클래스를 참조하면 중단한다.

단계별 결과가 필요하면 `referenced_classes`, `read_checkpoint`, `extract_state_dict` 를 따로 쓴다.

### 3. 테스트

```bash
pytest                   # 네트워크 없이 도는 테스트
pytest -m integration    # 실제 파일로 download -> state_dict
```

## 라이선스

체크포인트는 각 출처의 라이선스(AGPL-3.0)를 따른다.
