"""
Parse a static YOLOE ONNX file into a Hailo archive (.har). Run in the Hailo environment (docs/HAILO.md).

  python scripts/parse.py --onnx onnx/yoloe-v8s.onnx
  python scripts/parse.py --onnx onnx/yoloe-26n.onnx --har-dir har --hw-arch hailo8l
"""

import sys
from pathlib import Path

# Put src/ on the import path so this runs without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hailo.parse import main  # noqa: E402

if __name__ == "__main__":
    main()
