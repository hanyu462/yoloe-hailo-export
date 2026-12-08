# ONNX to HEF

Compiling the exported ONNX to a Hailo `.hef` with the Hailo Dataflow Compiler (DFC).

## Dependencies

| Component | Version | Role |
|---|---|---|
| x86_64 Linux | Ubuntu 20.04 / 22.04 | host for the DFC (it does not run on the Raspberry Pi) |
| Python | 3.8 – 3.10 | DFC runtime, in a virtual environment separate from this repository's `.venv` |
| Hailo Dataflow Compiler | 3.x (Hailo-8 / 8L), 5.x (Hailo-10H) | ONNX → HEF |
| `graphviz`, `graphviz-dev`, `build-essential` | distro | system packages the DFC needs |
| HailoRT (optional) | compatible with the DFC version | inspecting the built `.hef` (`hailortcli parse-hef`) |

The DFC is not on PyPI. Download the wheel from the [Hailo Developer Zone](https://hailo.ai/developer-zone/) (account required).
Pick a DFC version whose output the HailoRT on the target device can load.
