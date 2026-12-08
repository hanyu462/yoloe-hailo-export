"""
Parse a static YOLOE ONNX file into a Hailo archive (.har) with the Hailo Dataflow Compiler.

The graph is cut before the text embedding is used, so the Hailo part takes the image only:
  box        /model.N/cv2.i/cv2.i.2/Conv    box distribution per level
  embedding  /model.N/cv3.i/cv3.i.2/Conv    512-channel embedding per level
  mask coeff /model.N/cv5.i/cv5.i.2/Conv    32 mask coefficients per level (segmentation only)
  proto      /model.N/proto/cv3/act/Mul     mask prototypes (segmentation only)
Everything after these nodes (Einsum with the text embedding, DFL, box decoding) runs on the CPU.
"""

import argparse
import re
from pathlib import Path

import onnx

HW_ARCHS = ("hailo8", "hailo8l")
INPUT_NAME = "images"

_BRANCH = re.compile(r"/model\.\d+/cv([235])\.(\d+)/cv\1\.\2\.2/Conv")
_PROTO = re.compile(r"/model\.\d+/proto/cv3/act/Mul")


def find_end_nodes(onnx_path):
    """
    Return the names of the nodes where the graph is cut, read from the ONNX file.

    Ordered by level (stride 8, 16, 32), each level as box, embedding, mask coefficients;
    the proto node is last. A detection file has no mask coefficient and no proto node.
    """
    names = [node.name for node in onnx.load(str(onnx_path), load_external_data=False).graph.node]
    branches = sorted((int(m[2]), int(m[1]), name) for name in names if (m := _BRANCH.fullmatch(name)))
    ends = [name for _, _, name in branches] + [name for name in names if _PROTO.fullmatch(name)]
    if not {2, 3} <= {branch for _, branch, _ in branches}:
        raise ValueError(f"{onnx_path}: no YOLOE head found (expected /model.N/cv2.* and /model.N/cv3.* nodes)")
    return ends


def input_shape(onnx_path):
    """Return the shape of the image input, e.g. [1, 3, 640, 640]."""
    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    images = next(i for i in graph.input if i.name == INPUT_NAME)
    return [d.dim_value for d in images.type.tensor_type.shape.dim]


def parse_onnx(onnx_path, har_dir="har", hw_arch="hailo8"):
    """
    ONNX file -> <har_dir>/<stem>.har. Returns the path of the .har file.

    Needs the Hailo Dataflow Compiler (hailo_sdk_client), see docs/HAILO.md.
    """
    from hailo_sdk_client import ClientRunner

    onnx_path = Path(onnx_path)
    runner = ClientRunner(hw_arch=hw_arch)
    runner.translate_onnx_model(
        str(onnx_path),
        re.sub(r"\W", "_", onnx_path.stem),
        start_node_names=[INPUT_NAME],
        end_node_names=find_end_nodes(onnx_path),
        net_input_shapes={INPUT_NAME: input_shape(onnx_path)},
    )
    har_path = Path(har_dir) / f"{onnx_path.stem}.har"
    har_path.parent.mkdir(parents=True, exist_ok=True)
    runner.save_har(str(har_path))
    return har_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Parse a static YOLOE ONNX file into a Hailo archive (.har).")
    parser.add_argument("--onnx", required=True, help="ONNX file written by scripts/export.py")
    parser.add_argument("--har-dir", default="har", help="where .har files are written (default: har)")
    parser.add_argument("--hw-arch", choices=HW_ARCHS, default="hailo8", help="target chip (default: hailo8)")
    args = parser.parse_args(argv)

    print(parse_onnx(args.onnx, args.har_dir, args.hw_arch))


if __name__ == "__main__":
    main()
