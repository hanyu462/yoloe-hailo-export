"""
Read a state_dict from a checkpoint file. Works on its own.

  python scripts/state_dict.py weights/yoloe-v8s-seg.pt
  python scripts/state_dict.py weights/yoloe-v8s-seg.pt --list
  python scripts/state_dict.py weights/yoloe-v8s-seg.pt --classes
  python scripts/state_dict.py weights/yoloe-v8s-seg.pt --save v8s.state.pt
"""

import sys
from pathlib import Path

# Put src/ on the import path so this runs without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from yoloe.state_dict import main  # noqa: E402

if __name__ == "__main__":
    main()
