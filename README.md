# yoloe-hailo-export

Static ONNX export of YOLOE (text prompt; segmentation, or detection only) for the Hailo compiler, without the `ultralytics` package.

## Dependencies

| Component | Version | Role |
|---|---|---|
| Python | 3.10 | runtime |
| `torch` | 2.14.1 (CPU) | checkpoint reading, model definition, ONNX export |
| `onnx` | 1.23.2 | checking the exported graph |
| `onnxruntime` | 1.23.2 | comparing the exported ONNX against PyTorch |
| `numpy` | 2.2.6 | output comparison |

## Installation

#### 1. Clone Repository

```bash
git clone https://github.com/hanyu462/yoloe-hailo-export.git
cd yoloe-hailo-export
```

All following steps run from the repository root.

#### 2. Create the virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

#### Download

```bash
python scripts/download.py --list                    # available model names
python scripts/download.py --model yoloe-v8s-seg     # weights/yoloe-v8s-seg.pt
python scripts/download.py --all                     # every model
```

#### Export

```bash
python scripts/export.py --model yoloe-v8s-seg                    # onnx/yoloe-v8s.onnx, onnx/yoloe-v8s-text.onnx (+ -text.ts, -head.txt)
python scripts/export.py --model yoloe-v8s-seg --task detect      # onnx/yoloe-v8s-det.onnx (no mask outputs)
python scripts/export.py --model yoloe-v8s-seg --num-classes 80   # number of text prompts (default: 10)
python scripts/export.py --model yoloe-v8s-seg --imgsz 320        # input size (default: 640)
python scripts/export.py --all                                    # every model
```

#### HEF

See [docs/HAILO.md](docs/HAILO.md) to compile the exported ONNX to a `.hef`.

## License

[AGPL-3.0](LICENSE). The model definitions follow [Ultralytics](https://github.com/ultralytics/ultralytics) and [YOLOE](https://github.com/THU-MIG/yoloe), both AGPL-3.0.

| Component | License | Note |
|---|---|---|
| YOLOE checkpoints (Ultralytics, THU-MIG) | AGPL-3.0 | the exported ONNX / TorchScript / HEF files are derived from them and stay AGPL-3.0 |
| Hailo Dataflow Compiler | Hailo EULA (proprietary) | not distributed here; install it from the Hailo Developer Zone |
| COCO images (calibration) | Flickr terms of the individual images | downloaded by the user, not distributed here |
