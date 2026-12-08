# yoloe-hailo-export

Static ONNX export of YOLOE (text prompt; segmentation, or detection only) for the Hailo compiler, without the `ultralytics` package.

## Architecture

```
name --download--> checkpoint (.pt) --state_dict--> {name: float32 tensor} --models--> PyTorch model --export--> static .onnx
```

Each stage is a module under `src/yoloe/` and can be used on its own.

## Dependencies

| Component | Version | Role |
|---|---|---|
| Python | 3.10 | runtime |
| `torch` | 2.14.1 (CPU) | checkpoint reading, model definition, ONNX export |
| `onnx` | 1.23.2 | checking the exported graph |
| `onnxruntime` | 1.23.2 | comparing the exported ONNX against PyTorch |
| `numpy` | 2.2.6 | output comparison |

Python package versions are pinned in `requirements.txt`. `ultralytics` is not required.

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
python scripts/export.py --model yoloe-v8s-seg                    # onnx/yoloe-v8s.onnx, onnx/yoloe-v8s-text.onnx
python scripts/export.py --model yoloe-v8s-seg --task detect      # onnx/yoloe-v8s-det.onnx (no mask outputs)
python scripts/export.py --model yoloe-v8s-seg --num-classes 80   # number of text prompts (default: 10)
python scripts/export.py --model yoloe-v8s-seg --imgsz 320        # input size (default: 640)
python scripts/export.py --all                                    # every model
```
