"""
Download checkpoint files and verify their sha256.
"""

import argparse
import hashlib
import urllib.request
from pathlib import Path

_HF_URL = "https://huggingface.co/jameslahm/yoloe/resolve/main/{name}.pt"  # v8 and 11: s/m/l only
_GH_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/{name}.pt"

# name -> (URL, sha256). Add an entry here to make a new file downloadable.
WEIGHTS = {
    name: (url.format(name=name), sha256)
    for name, url, sha256 in [
        ("yoloe-v8s-seg", _HF_URL, "ac2b90ed23011495a3e86d89caeb3432a15129cac8d849ba121293c8fc1e0536"),
        ("yoloe-v8m-seg", _HF_URL, "35845d446ac851c7498bade9ba7067fcff5afd22a1e064e1f424657432621a0d"),
        ("yoloe-v8l-seg", _HF_URL, "14e9c146f7f7efa0bfea8c5f82952c9f95fb1f9c3bf0f18b3727b76624f9d746"),
        ("yoloe-11s-seg", _HF_URL, "8e439445c87338b79d9ce21dec109f4621e26df67e94d26ea1a98c1e64dce3e3"),
        ("yoloe-11m-seg", _HF_URL, "785199b7cc75a5f4041dec15782a4b8a4105e5a34d7ffb287a0a10781724c5bd"),
        ("yoloe-11l-seg", _HF_URL, "a993fb0fc7c8830939ae14e6434a925dd1179428158c2761482eb8a8d8a3699f"),
        ("yoloe-26n-seg", _GH_URL, "1741c1f8da3cea47e2c01829c334a50dc0b9bbd05e685b90a3ce84fae32c8c1b"),
        ("yoloe-26s-seg", _GH_URL, "48f24206bc8680d60cbbfa296b0140da849669b9515058b72f5a945142df0654"),
        ("yoloe-26m-seg", _GH_URL, "585f5ec9028fd358035da8d860c27c56be285a795cba2076fba536a4391c2c83"),
        ("yoloe-26l-seg", _GH_URL, "a612d2d505f24e14d87ec82d688b823b6cb600646664f16125ce6c84ce360da9"),
        ("yoloe-26x-seg", _GH_URL, "d08d390a08f98195f7c87807839fe4ff93a5491645fef1bc3bf0700efafdd639"),
    ]
}

DEFAULT_DIR = "weights"


def sha256_of(path):
    """Return the sha256 hex digest of a file, reading it in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url, sha256, path):
    """
    Download `url` to `path` unless the file already exists. Either way, return the path only if its sha256 matches.

    The download goes to a `.part` name and is renamed only after the hash matches,
    so an interrupted download never leaves a file under the final name.
    """
    path = Path(path)
    if path.is_file():
        if sha256_of(path) != sha256:
            raise RuntimeError(f"sha256 mismatch. Delete the file and run again: {path}")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    print(f"[download] {url} -> {path}")
    urllib.request.urlretrieve(url, partial)
    if sha256_of(partial) != sha256:
        partial.unlink()
        raise RuntimeError(f"sha256 mismatch for downloaded file: {url}")
    partial.rename(path)
    return path


def fetch_weights(name, weights_dir=DEFAULT_DIR):
    """Make sure the file registered in WEIGHTS exists at `<weights_dir>/<name>.pt` and return that path."""
    if name not in WEIGHTS:
        raise KeyError(f"unknown name: {name} (available: {', '.join(sorted(WEIGHTS))})")
    url, sha256 = WEIGHTS[name]
    return fetch(url, sha256, Path(weights_dir) / f"{name}.pt")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download YOLOE checkpoints and verify their sha256. Existing files are only verified.")
    ap.add_argument("--model", action="append", metavar="NAME", help="name to download; may be given more than once")
    ap.add_argument("--all", action="store_true", help="download every registered file")
    ap.add_argument("--list", action="store_true", help="print the registered names and exit")
    ap.add_argument("--weights-dir", default=DEFAULT_DIR, help="directory to save into")
    args = ap.parse_args(argv)

    if args.list:
        print("\n".join(sorted(WEIGHTS)))
        return
    if not args.all and not args.model:
        ap.error("give --model <name> or --all (see --list for names)")
    unknown = [name for name in args.model or [] if name not in WEIGHTS]
    if unknown:
        ap.error(f"unknown model: {', '.join(unknown)} (see --list for names)")
    for name in sorted(WEIGHTS) if args.all else args.model:
        print(f"[ready] {fetch_weights(name, args.weights_dir)}")


if __name__ == "__main__":
    main()
