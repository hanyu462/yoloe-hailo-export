"""
Download COCO 2017 images (used as calibration images for the Hailo optimizer).

The archive is downloaded, its sha256 is verified when one is registered, the images are extracted
to <coco_dir>/<split>2017/ and the archive is deleted.
"""

import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

_URL = "https://s3.amazonaws.com/images.cocodataset.org/zips/{split}2017.zip"

# split -> (number of images, sha256 of the archive or None).
# The val hash was checked against a download; the train hash is the one a same-size mirror lists.
SPLITS = {
    "val": (5000, "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"),  # 0.8 GB
    "train": (118287, "69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929"),  # 19 GB
}

DEFAULT_DIR = "coco"


def sha256_of(path):
    """Return the sha256 hex digest of a file, reading it in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_images(folder):
    """Return the .jpg files of a folder, sorted by name."""
    return sorted(Path(folder).glob("*.jpg"))


def extract_images(archive, folder):
    """
    Extract the .jpg files of a COCO archive into `folder`, flat. Returns the number of images.

    Only the file name of each entry is used, so an entry cannot be written outside `folder`.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            name = Path(info.filename).name
            if info.is_dir() or not name.endswith(".jpg"):
                continue
            (folder / name).write_bytes(zf.read(info))
            count += 1
    return count


def fetch_coco(split="val", coco_dir=DEFAULT_DIR):
    """
    Make sure the images of a split exist at `<coco_dir>/<split>2017/` and return that folder.

    Nothing is downloaded when the folder already holds every image.
    """
    if split not in SPLITS:
        raise KeyError(f"unknown split: {split} (available: {', '.join(SPLITS)})")
    count, sha256 = SPLITS[split]
    folder = Path(coco_dir) / f"{split}2017"
    if len(list_images(folder)) == count:
        return folder

    url = _URL.format(split=split)
    archive = Path(coco_dir) / f"{split}2017.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {folder}")
    urllib.request.urlretrieve(url, archive)
    try:
        if sha256 and sha256_of(archive) != sha256:
            raise RuntimeError(f"sha256 mismatch for downloaded file: {url}")
        extracted = extract_images(archive, folder)
    finally:
        archive.unlink()
    if extracted != count:
        raise RuntimeError(f"{folder}: expected {count} images, found {extracted}")
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download COCO 2017 images. An existing complete folder is kept.")
    parser.add_argument("--split", choices=tuple(SPLITS), default="val", help="image set (default: val)")
    parser.add_argument("--coco-dir", default=DEFAULT_DIR, help="where images are stored (default: coco)")
    args = parser.parse_args(argv)

    print(f"[ready] {fetch_coco(args.split, args.coco_dir)}")


if __name__ == "__main__":
    main()
