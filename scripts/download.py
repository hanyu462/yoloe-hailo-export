"""
체크포인트를 내려받는다. 단독으로 쓸 수 있고 torch 가 필요 없다.

  python scripts/download.py --list
  python scripts/download.py --model yoloe-26s-seg
  python scripts/download.py --all
"""

import sys
from pathlib import Path

# 패키지를 설치하지 않아도 실행되도록 src/ 를 import 경로에 넣는다.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from yoloe_static.download import main  # noqa: E402

if __name__ == "__main__":
    main()
