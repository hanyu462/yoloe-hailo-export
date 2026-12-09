"""
Compile a quantized Hailo archive (.har) to a .hef. Run in the Hailo environment (docs/HAILO.md).

  python scripts/compile.py --har har/yoloe-v8s-quantized.har
  python scripts/compile.py --har har/yoloe-v8s-quantized.har --hef-dir hef
"""

import sys
from pathlib import Path

# Put src/ on the import path so this runs without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hailo.compile import main  # noqa: E402

if __name__ == "__main__":
    main()
