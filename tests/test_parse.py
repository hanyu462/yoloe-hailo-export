"""End nodes of the Hailo part are found from the ONNX file (the parser itself needs the Hailo DFC)."""

import pytest
import torch

from hailo.parse import find_end_nodes, input_shape
from yoloe.export import export_models
from yoloe.models import v8, v26
from yoloe.models.base import YoloeModels
from yoloe.models.head import EMBED, TextAdapter

IMGSZ = 160
NC = 3


def _export(tmp_path, family, scale, task):
    detector = getattr(family, "YOLOEStaticSegment" if task == "segment" else "YOLOEStaticDetect")
    names = ("output", "mask_coeff", "proto") if task == "segment" else ("output",)
    models = YoloeModels(text_adapter=TextAdapter().eval(), detector=detector(scale, NC, IMGSZ).eval().fuse(),
                         embed_dim=EMBED, output_names=names)
    return export_models(models, NC, IMGSZ, tmp_path, "m")["detector"]


@pytest.mark.parametrize("family, scale, n", [(v8, "s", 22), (v26, "n", 23)])
def test_segment_end_nodes(tmp_path, family, scale, n):
    path = _export(tmp_path, family, scale, "segment")
    expected = [f"/model.{n}/cv{b}.{i}/cv{b}.{i}.2/Conv" for i in range(3) for b in (2, 3, 5)]
    assert find_end_nodes(path) == expected + [f"/model.{n}/proto/cv3/act/Mul"]
    assert input_shape(path) == [1, 3, IMGSZ, IMGSZ]


def test_detect_end_nodes(tmp_path):
    path = _export(tmp_path, v8, "s", "detect")
    assert find_end_nodes(path) == [f"/model.22/cv{b}.{i}/cv{b}.{i}.2/Conv" for i in range(3) for b in (2, 3)]


def test_file_without_a_head_is_rejected(tmp_path):
    path = tmp_path / "x.onnx"
    torch.onnx.export(torch.nn.Conv2d(3, 3, 1), torch.zeros(1, 3, 8, 8), str(path), dynamo=False)
    with pytest.raises(ValueError, match="no YOLOE head"):
        find_end_nodes(path)
