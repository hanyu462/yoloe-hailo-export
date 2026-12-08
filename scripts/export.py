"""
Download a checkpoint and export it to static ONNX: download -> state_dict -> models -> export.

  python scripts/export.py --model yoloe-v8s-seg
  python scripts/export.py --model yoloe-26n-seg --num-classes 80 --imgsz 640 --onnx-dir onnx
  python scripts/export.py --all
"""

import sys
from pathlib import Path

# Put src/ on the import path so this runs without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from yoloe.export import main  # noqa: E402

if __name__ == "__main__":
    main()
