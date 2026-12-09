"""
Compile a quantized Hailo archive (.har) to a .hef with the Hailo Dataflow Compiler.

The target chip was chosen when the ONNX file was parsed and is stored in the .har file.
"""

import argparse
from pathlib import Path

QUANTIZED_SUFFIX = "-quantized"


def hef_name(har_path):
    """'har/yoloe-v8s-quantized.har' -> 'yoloe-v8s.hef'."""
    return Path(har_path).stem.removesuffix(QUANTIZED_SUFFIX) + ".hef"


def compile_har(har_path, hef_dir="hef"):
    """
    Quantized .har -> <hef_dir>/<stem>.hef. Returns the path of the .hef file.

    Needs the Hailo Dataflow Compiler (hailo_sdk_client), see docs/HAILO.md.
    """
    # Only the Hailo environment has this package; the rest of the module works without it.
    from hailo_sdk_client import ClientRunner

    runner = ClientRunner(har=str(har_path))
    hef = runner.compile()

    hef_path = Path(hef_dir) / hef_name(har_path)
    hef_path.parent.mkdir(parents=True, exist_ok=True)
    hef_path.write_bytes(hef)
    return hef_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compile a quantized Hailo archive (.har) to a .hef.")
    parser.add_argument("--har", required=True, help="quantized .har file written by scripts/optimize.py")
    parser.add_argument("--hef-dir", default="hef", help="where .hef files are written (default: hef)")
    args = parser.parse_args(argv)

    print(compile_har(args.har, args.hef_dir))


if __name__ == "__main__":
    main()
