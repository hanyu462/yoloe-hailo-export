# ONNX to HEF

Compiling the exported ONNX to a `.hef` for Hailo-8 / Hailo-8L with the Hailo Dataflow Compiler (DFC).

## Dependencies

| Component | Version | Role |
|---|---|---|
| x86_64 Linux | Ubuntu 20.04 / 22.04 | host for the DFC (it does not run on the Raspberry Pi) |
| Python | 3.10 | DFC runtime |
| Hailo Dataflow Compiler | 3.34.0 | ONNX → HEF |

## Installation

#### 1. Download the DFC

Download `hailo_dataflow_compiler-3.34.0-py3-none-linux_x86_64.whl` from the
[Hailo Developer Zone](https://hailo.ai/developer-zone/) (account required).

#### 2. Create the virtual environment

The DFC pins its own versions of `numpy`, `onnx` and `onnxruntime`, so it gets a virtual environment
separate from `.venv`.

```bash
python3 -m venv .venv-hailo
source .venv-hailo/bin/activate
pip install --upgrade pip
pip install ~/Downloads/hailo_dataflow_compiler-3.34.0-py3-none-linux_x86_64.whl
```

## Usage

#### Parse

```bash
source .venv-hailo/bin/activate
python scripts/parse.py --onnx onnx/yoloe-v8s.onnx                      # har/yoloe-v8s.har
python scripts/parse.py --onnx onnx/yoloe-v8s-det.onnx                  # har/yoloe-v8s-det.har (no mask outputs)
python scripts/parse.py --onnx onnx/yoloe-v8s.onnx --hw-arch hailo8l    # target chip (default: hailo8)
python scripts/parse.py --onnx onnx/yoloe-v8s.onnx --har-dir har        # output folder (default: har)
```
