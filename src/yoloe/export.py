"""
Export a torch module to a static ONNX file and check the result.

The functions take modules that are already built (weights loaded, eval mode) and write files.
They know nothing about YOLOE, and importing this module does not import download, state_dict or models.

  export_onnx(module, inputs, path, input_names, output_names)   write one ONNX file
  check_static(path)                                             fail if anything dynamic is left
  compare_with_torch(path, module, inputs)                       max |onnxruntime - torch|
  head_constants(detector)                                       per level (stride, scale, bias) of the class head
  export_torchscript(module, inputs, path)                       write one TorchScript file (for libtorch)
  export_models(models, num_classes, imgsz, onnx_dir, name)       text adapter + detector pair + head constants

Only the command line entry point (export_checkpoint, main) chains the other stages
(download -> state_dict -> models -> export). It imports them when it is called.

"Static" means: every input / output dimension is a fixed number, and the graph has no node
that computes a shape at run time. The Hailo compiler needs both.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

OPSET = 13

# Nodes that read or build shapes at run time, or have data-dependent output sizes.
DYNAMIC_OPS = frozenset({
    "Shape", "Size", "NonZero", "Range", "ConstantOfShape", "Expand", "Tile",
    "Loop", "If", "Scan", "TopK", "NonMaxSuppression",
})


def _as_tuple(x):
    return tuple(x) if isinstance(x, (tuple, list)) else (x,)


def export_onnx(module, inputs, path, input_names, output_names, opset=OPSET):
    """
    Write `module` to `path` as ONNX with fixed shapes taken from `inputs`.

    Returns the path. Raises RuntimeError if the written graph is not static.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    was_training = module.training
    module.eval()
    try:
        with torch.no_grad():
            torch.onnx.export(
                module, _as_tuple(inputs), str(path), opset_version=opset, dynamo=False,
                input_names=list(input_names), output_names=list(output_names),
            )
    finally:
        module.train(was_training)
    # torch writes shapes for inputs and outputs only. Store the shape of every tensor in between as well,
    # so viewers such as Netron show them and check_static can look at the whole graph.
    onnx.save(onnx.shape_inference.infer_shapes(onnx.load(str(path)), strict_mode=True), str(path))
    check_static(path)
    return path


def op_counts(path):
    """Return {op type: number of nodes} of an ONNX file."""
    counts = {}
    for node in onnx.load(str(path)).graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return dict(sorted(counts.items()))


def io_shapes(path):
    """Return ({input name: shape}, {output name: shape}). A dynamic dimension appears as a str or 0."""
    graph = onnx.load(str(path)).graph
    initializers = {i.name for i in graph.initializer}

    def shapes(values):
        return {v.name: [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]
                for v in values if v.name not in initializers}

    return shapes(graph.input), shapes(graph.output)


def check_static(path):
    """
    Raise RuntimeError if the ONNX file has a dynamic dimension or a shape-computing node.

    Inputs, outputs and every intermediate tensor whose shape is stored in the file are checked.
    """
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    inputs, outputs = io_shapes(path)
    dynamic_dims = {name: shape for name, shape in {**inputs, **outputs}.items()
                    if any(not isinstance(d, int) or d <= 0 for d in shape)}
    if dynamic_dims:
        raise RuntimeError(f"{path}: dynamic dimensions: {dynamic_dims}")
    dynamic_inner = [v.name for v in model.graph.value_info
                     if any(not d.dim_value for d in v.type.tensor_type.shape.dim)]
    if dynamic_inner:
        raise RuntimeError(f"{path}: dynamic dimensions inside the graph: {dynamic_inner[:5]}")
    dynamic_ops = sorted({n.op_type for n in model.graph.node} & DYNAMIC_OPS)
    if dynamic_ops:
        raise RuntimeError(f"{path}: graph is not static, found nodes: {', '.join(dynamic_ops)}")


def compare_with_torch(path, module, inputs):
    """Run the ONNX file with onnxruntime and return the max absolute difference from the torch output."""
    inputs = _as_tuple(inputs)
    with torch.no_grad():
        expected = _as_tuple(module(*inputs))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feeds = {i.name: x.detach().numpy() for i, x in zip(session.get_inputs(), inputs)}
    got = session.run(None, feeds)
    if len(got) != len(expected):
        raise RuntimeError(f"{path}: {len(got)} outputs, torch has {len(expected)}")
    return max(float(np.abs(g - e.numpy()).max()) for g, e in zip(got, expected))


def head_constants(detector):
    """
    Return [(stride, scale, bias)], one entry per level, read from the class head of a detector.

    These are the numbers the part after the Hailo cut needs: with E the 512-channel embedding
    output of a level and cls_pe the text adapter output,
        class probabilities = sigmoid(E . cls_pe * scale + bias)
    """
    head = next(m for m in detector.modules() if hasattr(m, "cv4") and hasattr(m, "strides"))
    strides = sorted({int(s) for s in head.strides.flatten().tolist()})
    return [(stride, c.logit_scale.detach().exp().item(), c.bias.detach().item()) for stride, c in zip(strides, head.cv4)]


def write_head_constants(detector, path):
    """Write head_constants() as text, one line per level: `stride scale bias`."""
    lines = [f"{stride} {scale:.9g} {bias:.9g}" for stride, scale, bias in head_constants(detector)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)


def export_torchscript(module, inputs, path):
    """
    Trace `module` and write it as TorchScript, which libtorch loads from C++ without Python.
    Returns the max |loaded file - module| on `inputs`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.jit.trace(module, inputs).save(str(path))
        loaded, expected = torch.jit.load(str(path))(*inputs), module(*inputs)
    return (loaded - expected).abs().max().item()


def export_models(models, num_classes, imgsz, onnx_dir, name, opset=OPSET):
    """
    Export a (text adapter, detector) pair. `models` is what models.<family>.build() returns;
    only its attributes text_adapter, detector, embed_dim and output_names are used.

    Writes:
      <onnx_dir>/<name>-text.onnx   raw_tpe [1, num_classes, embed] -> cls_pe [1, num_classes, embed]
      <onnx_dir>/<name>-text.ts     the same text adapter as TorchScript, for any number of classes
      <onnx_dir>/<name>.onnx        images [1, 3, imgsz, imgsz], cls_pe -> output
      <onnx_dir>/<name>-head.txt    one line per level: stride scale bias (see head_constants)

    `num_classes` and `imgsz` must be the values the detector was built with.
    Returns {"text_adapter": path, "text_adapter_ts": path, "detector": path, "head": path}.
    """
    onnx_dir = Path(onnx_dir)
    generator = torch.Generator().manual_seed(0)
    raw_tpe = torch.randn(1, num_classes, models.embed_dim, generator=generator)
    images = torch.rand(1, 3, imgsz, imgsz, generator=generator)
    with torch.no_grad():
        cls_pe = models.text_adapter(raw_tpe)

    jobs = {
        "text_adapter": (models.text_adapter, (raw_tpe,), onnx_dir / f"{name}-text.onnx", ["raw_tpe"], ["cls_pe"]),
        "detector": (models.detector, (images, cls_pe), onnx_dir / f"{name}.onnx",
                     ["images", "cls_pe"], models.output_names),
    }
    paths = {}
    for key, (module, inputs, path, input_names, output_names) in jobs.items():
        export_onnx(module, inputs, path, input_names, output_names, opset)
        diff = compare_with_torch(path, module, inputs)
        ins, outs = io_shapes(path)
        print(f"[export] {path}: {ins} -> {outs}, max diff vs torch {diff:.1e}")
        paths[key] = path
    paths["text_adapter_ts"] = onnx_dir / f"{name}-text.ts"
    diff = export_torchscript(models.text_adapter, (raw_tpe,), paths["text_adapter_ts"])
    print(f"[export] {paths['text_adapter_ts']}: max diff vs torch {diff:.1e}")
    paths["head"] = write_head_constants(models.detector, onnx_dir / f"{name}-head.txt")
    print(f"[export] {paths['head']}: {paths['head'].read_text().split()}")
    return paths


_NAME = re.compile(r"yoloe-(v8|11|26)([a-z])-seg")


def export_checkpoint(name, num_classes=10, imgsz=640, weights_dir="weights", onnx_dir="onnx", opset=OPSET,
                      task="segment"):
    """
    Checkpoint name -> two ONNX files. Runs download -> state_dict -> models -> export.

    'yoloe-11s-seg' is written as <onnx_dir>/yoloe-11s.onnx and <onnx_dir>/yoloe-11s-text.onnx
    (and the text adapter also as <onnx_dir>/yoloe-11s-text.ts).
    The default task="segment" gives three outputs: output, mask_coeff [1, 32, anchors] and
    proto [1, 32, imgsz / 4, imgsz / 4]. With task="detect" the file is <onnx_dir>/yoloe-11s-det.onnx
    and has the first output only. The text adapter file is the same for both.
    The head constants are written to <onnx_dir>/yoloe-11s-head.txt.
    Returns {"text_adapter": path, "text_adapter_ts": path, "detector": path, "head": path}.
    """
    # The other stages are imported here, not at the top, so the functions above stay usable on their own.
    from yoloe.download import fetch_weights
    from yoloe.models import v8, v11, v26
    from yoloe.state_dict import read_state_dict

    match = _NAME.fullmatch(name)
    if not match:
        raise ValueError(f"unknown model name: {name}")
    family, scale = {"v8": v8, "11": v11, "26": v26}[match[1]], match[2]
    state = read_state_dict(fetch_weights(name, weights_dir))
    models = family.build(scale, num_classes, imgsz, state, task=task)
    stem = f"yoloe-{match[1]}{scale}"
    paths = export_models(models, num_classes, imgsz, onnx_dir, stem + ("-det" if task == "detect" else ""), opset)
    if task == "detect":  # these do not depend on the task: keep one file name for each
        paths["text_adapter"] = paths["text_adapter"].replace(Path(onnx_dir) / f"{stem}-text.onnx")
        paths["text_adapter_ts"] = paths["text_adapter_ts"].replace(Path(onnx_dir) / f"{stem}-text.ts")
        paths["head"] = paths["head"].replace(Path(onnx_dir) / f"{stem}-head.txt")
    return paths


def main(argv=None):
    from yoloe.download import WEIGHTS

    parser = argparse.ArgumentParser(description="Export YOLOE (text prompt, detection) to static ONNX.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", choices=sorted(WEIGHTS), help="checkpoint name")
    group.add_argument("--all", action="store_true", help="export every known checkpoint")
    parser.add_argument("--task", choices=("segment", "detect"), default="segment",
                        help="segment: boxes, class probabilities and mask outputs; detect: no mask outputs "
                             "(default: segment)")
    parser.add_argument("--num-classes", type=int, default=10, help="number of text prompts (default: 10)")
    parser.add_argument("--imgsz", type=int, default=640, help="input size, a multiple of 32 (default: 640)")
    parser.add_argument("--weights-dir", default="weights", help="where checkpoints are stored (default: weights)")
    parser.add_argument("--onnx-dir", default="onnx", help="where ONNX files are written (default: onnx)")
    parser.add_argument("--opset", type=int, default=OPSET, help=f"ONNX opset (default: {OPSET})")
    args = parser.parse_args(argv)

    for name in sorted(WEIGHTS) if args.all else [args.model]:
        export_checkpoint(name, args.num_classes, args.imgsz, args.weights_dir, args.onnx_dir, args.opset, args.task)


if __name__ == "__main__":
    main()
