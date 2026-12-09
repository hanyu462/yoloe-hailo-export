"""Tests for export. No weight files: random-weight models are exported and checked to be static and to match PyTorch."""

import subprocess
import sys

import pytest
import torch

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from yoloe.export import head_constants  # noqa: E402
from yoloe.export import (  # noqa: E402
    DYNAMIC_OPS, check_static, compare_with_torch, export_models, export_onnx, io_shapes, op_counts,
)
from yoloe.models import v8, v11, v26  # noqa: E402
from yoloe.models.base import YoloeModels  # noqa: E402
from yoloe.models.head import EMBED, TextAdapter  # noqa: E402

IMGSZ = 160
NC = 5
ANCHORS = sum((IMGSZ // s) ** 2 for s in (8, 16, 32))


def make_models(family, scale):
    torch.manual_seed(0)
    return YoloeModels(
        text_adapter=TextAdapter().eval(),
        detector=family.YOLOEStaticDetect(scale, NC, IMGSZ).eval().fuse(),
        embed_dim=EMBED,
    )


@pytest.mark.parametrize("family, scale", [(v8, "s"), (v11, "s"), (v11, "l"), (v26, "n"), (v26, "l")])
def test_export_models_is_static_and_matches_torch(family, scale, tmp_path):
    models = make_models(family, scale)
    paths = export_models(models, NC, IMGSZ, tmp_path, "m")

    assert paths["text_adapter"] == tmp_path / "m-text.onnx"
    assert paths["detector"] == tmp_path / "m.onnx"
    assert io_shapes(paths["text_adapter"]) == ({"raw_tpe": [1, NC, EMBED]}, {"cls_pe": [1, NC, EMBED]})
    assert io_shapes(paths["detector"]) == (
        {"images": [1, 3, IMGSZ, IMGSZ], "cls_pe": [1, NC, EMBED]}, {"output": [1, 4 + NC, ANCHORS]},
    )
    for path in (paths["text_adapter"], paths["detector"]):
        check_static(path)
        assert not set(op_counts(path)) & DYNAMIC_OPS
    # must already be folded into a constant, without onnxsim
    assert "Exp" not in op_counts(paths["detector"])

    images = torch.rand(1, 3, IMGSZ, IMGSZ)
    cls_pe = models.text_adapter(torch.randn(1, NC, EMBED))
    assert compare_with_torch(paths["detector"], models.detector, (images, cls_pe)) < 1e-3


@pytest.mark.parametrize("family, scale", [(v8, "s"), (v11, "s"), (v26, "n")])
def test_export_segment_is_static_and_matches_torch(family, scale, tmp_path):
    torch.manual_seed(0)
    models = YoloeModels(
        text_adapter=TextAdapter().eval(),
        detector=family.YOLOEStaticSegment(scale, NC, IMGSZ).eval().fuse(),
        embed_dim=EMBED,
        output_names=("output", "mask_coeff", "proto"),
    )
    path = export_models(models, NC, IMGSZ, tmp_path, "m-seg")["detector"]

    assert io_shapes(path)[1] == {
        "output": [1, 4 + NC, ANCHORS], "mask_coeff": [1, 32, ANCHORS], "proto": [1, 32, IMGSZ // 4, IMGSZ // 4],
    }
    check_static(path)
    assert op_counts(path)["ConvTranspose"] == 1
    images = torch.rand(1, 3, IMGSZ, IMGSZ)
    cls_pe = models.text_adapter(torch.randn(1, NC, EMBED))
    assert compare_with_torch(path, models.detector, (images, cls_pe)) < 1e-3


def test_attention_families_have_matmul(tmp_path):
    """v8 has no attention; v11 / v26 do. Kept visible because this is what needs checking on Hailo."""
    counts = {f.__name__: op_counts(export_models(make_models(f, s), NC, IMGSZ, tmp_path, f.__name__)["detector"])
              for f, s in ((v8, "s"), (v11, "s"), (v26, "n"))}
    assert "MatMul" not in counts["yoloe.models.v8"]
    assert counts["yoloe.models.v11"]["MatMul"] == 2
    assert counts["yoloe.models.v26"]["MatMul"] == 4


def test_export_onnx_rejects_dynamic_graph(tmp_path):
    class DataDependent(torch.nn.Module):
        def forward(self, x):
            return torch.nonzero(x)  # the output size depends on the input values

    with pytest.raises(RuntimeError, match="dynamic"):
        export_onnx(DataDependent(), torch.rand(2, 3, 4), tmp_path / "d.onnx", ["x"], ["y"])


def test_export_onnx_stores_the_shape_of_every_tensor(tmp_path):
    import onnx

    models = make_models(v8, "s")
    path = export_models(models, NC, IMGSZ, tmp_path, "m")["detector"]
    graph = onnx.load(str(path)).graph
    known = {v.name for v in list(graph.value_info) + list(graph.output)}
    produced = {name for node in graph.node for name in node.output}
    assert produced <= known
    assert all(d.dim_value > 0 for v in graph.value_info for d in v.type.tensor_type.shape.dim)


def test_export_onnx_restores_training_mode(tmp_path):
    module = torch.nn.Linear(4, 2).train()
    export_onnx(module, torch.rand(1, 4), tmp_path / "sub" / "l.onnx", ["x"], ["y"])
    assert module.training
    assert (tmp_path / "sub" / "l.onnx").exists()


def test_export_is_standalone():
    """The export module imports none of the other stage modules (download, state_dict, models)."""
    code = ("import sys; import yoloe.export; "
            "extra = [m for m in sys.modules if m.startswith('yoloe.') and m != 'yoloe.export']; "
            "assert not extra, extra")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_export_checkpoint_rejects_unknown_name(tmp_path):
    from yoloe.export import export_checkpoint

    with pytest.raises(ValueError, match="unknown model name"):
        export_checkpoint("yoloe-v9s-seg", weights_dir=tmp_path, onnx_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_main_requires_model_or_all():
    from yoloe.export import main

    with pytest.raises(SystemExit):
        main([])


@pytest.mark.parametrize("family, scale", [(v8, "s"), (v11, "s"), (v26, "n")])
def test_head_constants_reproduce_the_class_probabilities(family, scale, tmp_path):
    """Embedding before the Hailo cut + text embedding + head constants == class part of the output."""
    models = make_models(family, scale)
    for contrastive in models.detector.model[-1].cv4:  # not the values of a fresh module
        torch.nn.init.normal_(contrastive.bias, -5.0, 1.0)
        contrastive.fuse_scale()
    embeddings = []
    hooks = [c.register_forward_pre_hook(lambda module, args: embeddings.append(args[0]))
             for c in models.detector.model[-1].cv4]
    images = torch.rand(1, 3, IMGSZ, IMGSZ)
    cls_pe = models.text_adapter(torch.randn(1, NC, EMBED))
    with torch.no_grad():
        output = models.detector(images, cls_pe)
    for hook in hooks:
        hook.remove()

    constants = head_constants(models.detector)
    assert [stride for stride, _, _ in constants] == [8, 16, 32]
    probs = [torch.sigmoid(e.flatten(2).transpose(1, 2) @ cls_pe.transpose(1, 2) * s + b)  # [1, cells, NC]
             for e, (_, s, b) in zip(embeddings, constants)]
    expected = output[:, 4:, :].transpose(1, 2)
    assert torch.allclose(torch.cat(probs, 1), expected, atol=1e-5)

    paths = export_models(models, NC, IMGSZ, tmp_path, "m")
    lines = [line.split() for line in paths["head"].read_text().splitlines()]
    assert paths["head"] == tmp_path / "m-head.txt"
    assert [float(x) for line in lines for x in line] == pytest.approx([x for level in constants for x in level])


def test_text_adapter_torchscript_works_for_any_number_of_classes(tmp_path):
    """The TorchScript text adapter is what the device runs: the class count is chosen there."""
    models = make_models(v26, "n")
    paths = export_models(models, NC, IMGSZ, tmp_path, "m")

    assert paths["text_adapter_ts"] == tmp_path / "m-text.ts"
    loaded = torch.jit.load(str(paths["text_adapter_ts"]))
    for count in (1, 3, NC, NC + 5):
        raw_tpe = torch.randn(1, count, EMBED)
        with torch.no_grad():
            assert torch.allclose(loaded(raw_tpe), models.text_adapter(raw_tpe), atol=1e-6)
