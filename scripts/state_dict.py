"""
체크포인트 파일에서 state_dict 를 읽는다. 단독으로 쓸 수 있다.

  python scripts/state_dict.py weights/yoloe-v8s-seg.pt
  python scripts/state_dict.py weights/yoloe-v8s-seg.pt --list
  python scripts/state_dict.py weights/yoloe-v8s-seg.pt --classes
  python scripts/state_dict.py weights/yoloe-v8s-seg.pt --save v8s.state.pt
"""

import sys
from pathlib import Path

# 패키지를 설치하지 않아도 실행되도록 src/ 를 import 경로에 넣는다.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from yoloe_static.state_dict import main  # noqa: E402

if __name__ == "__main__":
    main()
