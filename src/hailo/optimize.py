"""
Quantize a parsed Hailo archive (.har) with calibration images, using the Hailo Dataflow Compiler.

Calibration images are prepared the way the model sees images at inference: letterboxed to the
input size, RGB, uint8. Division by 255 is added to the model itself (see MODEL_SCRIPT), so the
compiled model takes uint8 images directly.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

# Runs inside the Hailo part: images arrive as 0..255 and the network expects 0..1.
MODEL_SCRIPT = "normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])\n"

PAD_VALUE = 114  # gray used by YOLO letterboxing
DEFAULT_COUNT = 1024


def letterbox(image, imgsz):
    """PIL image -> uint8 array [imgsz, imgsz, 3]: resized keeping the aspect ratio, centered on gray."""
    image = image.convert("RGB")
    scale = imgsz / max(image.size)
    width, height = (max(1, round(side * scale)) for side in image.size)
    canvas = Image.new("RGB", (imgsz, imgsz), (PAD_VALUE,) * 3)
    canvas.paste(image.resize((width, height), Image.BILINEAR), ((imgsz - width) // 2, (imgsz - height) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def load_calibration(image_dir, imgsz=640, count=DEFAULT_COUNT):
    """Return the first `count` .jpg files of a folder (sorted by name) as uint8 [count, imgsz, imgsz, 3]."""
    paths = sorted(Path(image_dir).glob("*.jpg"))[:count]
    if len(paths) < count:
        raise ValueError(f"{image_dir}: {count} images needed, {len(paths)} found")
    images = np.empty((count, imgsz, imgsz, 3), dtype=np.uint8)
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            images[i] = letterbox(image, imgsz)
    return images


def model_script(level=None):
    """Return the model script: input normalization, plus the optimization level (0..4) when one is given."""
    if level is None:
        return MODEL_SCRIPT
    return MODEL_SCRIPT + f"model_optimization_flavor(optimization_level={level})\n"


def optimize_har(har_path, image_dir="coco/val2017", har_dir="har", count=DEFAULT_COUNT, level=None, gpu=None):
    """
    Parsed .har -> <har_dir>/<stem>-quantized.har. Returns the path of the quantized file.

    `level` is the DFC optimization level, 0 (no accuracy recovery) to 4 (slowest). With None the DFC
    picks one from the number of images and whether a GPU is available.
    `gpu` is the index of the GPU to use (as in nvidia-smi). With None the DFC picks one.

    Needs the Hailo Dataflow Compiler (hailo_sdk_client), see docs/HAILO.md.
    """
    if gpu is not None:  # must be set before TensorFlow is imported
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from hailo_sdk_client import ClientRunner

    har_path = Path(har_path)
    runner = ClientRunner(har=str(har_path))
    layers = runner.get_hn_dict()["layers"].values()
    imgsz = next(layer["input_shapes"][0][1] for layer in layers if layer["type"] == "input_layer")

    runner.load_model_script(model_script(level))
    runner.optimize(load_calibration(image_dir, imgsz, count))

    quantized_path = Path(har_dir) / f"{har_path.stem}-quantized.har"
    quantized_path.parent.mkdir(parents=True, exist_ok=True)
    runner.save_har(str(quantized_path))
    return quantized_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Quantize a parsed Hailo archive (.har) with calibration images.")
    parser.add_argument("--har", required=True, help=".har file written by scripts/parse.py")
    parser.add_argument("--image-dir", default="coco/val2017",
                        help="folder of .jpg calibration images (default: coco/val2017)")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT,
                        help=f"number of calibration images (default: {DEFAULT_COUNT})")
    parser.add_argument("--level", type=int, choices=range(5), default=None,
                        help="optimization level, higher is slower and more accurate (default: chosen by the DFC)")
    parser.add_argument("--gpu", type=int, default=None, help="GPU index, as in nvidia-smi (default: chosen by the DFC)")
    parser.add_argument("--har-dir", default="har", help="where .har files are written (default: har)")
    args = parser.parse_args(argv)

    print(optimize_har(args.har, args.image_dir, args.har_dir, args.count, args.level, args.gpu))


if __name__ == "__main__":
    main()
