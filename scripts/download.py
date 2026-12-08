"""
Download checkpoints. Works on its own and does not need torch.

  python scripts/download.py --list
  python scripts/download.py --model yoloe-26s-seg
  python scripts/download.py --all
"""

import sys
from pathlib import Path

# Put src/ on the import path so this runs without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from yoloe.download import main  # noqa: E402

if __name__ == "__main__":
    main()
