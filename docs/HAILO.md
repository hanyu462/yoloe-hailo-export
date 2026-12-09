# ONNX to HEF

Compiling the exported ONNX to a `.hef` for Hailo-8 / Hailo-8L with the Hailo Dataflow Compiler (DFC).

## Dependencies

| Component | Version | Role |
|---|---|---|
| x86_64 Linux | Ubuntu 20.04 / 22.04 | host for the DFC (it does not run on the Raspberry Pi) |
| Python | 3.10 | DFC runtime |
| Hailo Dataflow Compiler | 3.34.0 | ONNX → HEF |
| NVIDIA GPU | driver for CUDA 12.5 | optimizer fine-tuning |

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

#### 3. Install the GPU libraries

The optimizer skips its fine-tuning steps without a GPU. The DFC's TensorFlow needs CUDA 12.5 and cuDNN 9;
this installs them inside `.venv-hailo` only, next to whatever CUDA version the system has.

```bash
pip install "tensorflow[and-cuda]==2.18.0"
```

## Usage

#### Parse

```bash
python scripts/parse.py --onnx onnx/yoloe-v8s.onnx                      # har/yoloe-v8s.har
python scripts/parse.py --onnx onnx/yoloe-v8s-det.onnx                  # har/yoloe-v8s-det.har (no mask outputs)
python scripts/parse.py --onnx onnx/yoloe-v8s.onnx --hw-arch hailo8l    # target chip (default: hailo8)
python scripts/parse.py --onnx onnx/yoloe-v8s.onnx --har-dir har        # output folder (default: har)
```

#### Calibration images

```bash
python scripts/coco.py                  # coco/val2017/ (5000 images, 0.8 GB)
python scripts/coco.py --split train    # coco/train2017/ (118287 images, 19 GB)
```

#### Optimize

```bash
python scripts/optimize.py --har har/yoloe-v8s.har                      # har/yoloe-v8s-quantized.har
python scripts/optimize.py --har har/yoloe-v8s.har --image-dir images   # folder of .jpg images (default: coco/val2017)
python scripts/optimize.py --har har/yoloe-v8s.har --count 2048         # number of images (default: 1024)
python scripts/optimize.py --har har/yoloe-v8s.har --level 4            # optimization level 0-4 (default: chosen by the DFC)
python scripts/optimize.py --har har/yoloe-v8s.har --gpu 1              # GPU index (default: chosen by the DFC)
```

#### Compile

```bash
python scripts/compile.py --har har/yoloe-v8s-quantized.har                 # hef/yoloe-v8s.hef
python scripts/compile.py --har har/yoloe-v8s-quantized.har --hef-dir hef   # output folder (default: hef)
```
