"""
Download COCO 2017 images (calibration images for the Hailo optimizer).

  python scripts/coco.py                  # coco/val2017/ (5000 images, 0.8 GB)
  python scripts/coco.py --split train    # coco/train2017/ (118287 images, 19 GB)
"""

import sys
from pathlib import Path

# Put src/ on the import path so this runs without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hailo.coco import main  # noqa: E402

if __name__ == "__main__":
    main()
