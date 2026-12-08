"""
Quantize a parsed Hailo archive (.har). Run in the Hailo environment (docs/HAILO.md).

  python scripts/optimize.py --har har/yoloe-v8s.har
  python scripts/optimize.py --har har/yoloe-v8s.har --image-dir coco/val2017 --count 1024 --har-dir har
"""

import sys
from pathlib import Path

# Put src/ on the import path so this runs without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hailo.optimize import main  # noqa: E402

if __name__ == "__main__":
    main()
