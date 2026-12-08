"""Tests for the state_dict module. Small checkpoints in the same format stand in for real weights."""

import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from yoloe import state_dict
from yoloe.state_dict import extract_state_dict, read_checkpoint, read_state_dict, referenced_classes


def make_class(monkeypatch, module_name):
    """Register the class in a fake module so pickle records it as `module_name.Tiny`."""

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 1)
            self.bn = nn.BatchNorm2d(4)

    parts = module_name.split(".")
    for i in range(1, len(parts) + 1):
        monkeypatch.setitem(sys.modules, ".".join(parts[:i]), types.ModuleType(".".join(parts[:i])))
    Tiny.__module__, Tiny.__qualname__ = module_name, "Tiny"
    setattr(sys.modules[module_name], "Tiny", Tiny)
    return Tiny


def test_reads_pickled_model_without_its_class(monkeypatch, tmp_path):
    model = make_class(monkeypatch, "ultralytics.nn.fake")().half()
    path = tmp_path / "ckpt.pt"
    torch.save({"model": None, "ema": model, "epoch": 3}, path)
    for name in ("ultralytics.nn.fake", "ultralytics.nn", "ultralytics"):
        monkeypatch.delitem(sys.modules, name)  # reproduce an environment without the class definitions

    state = read_state_dict(path)
    assert list(state) == list(model.state_dict())
    assert all(v.dtype == torch.float32 for v in state.values())
    assert torch.equal(state["conv.weight"], model.conv.weight.detach().float())
    assert "ultralytics" not in sys.modules


def test_reads_plain_state_dict(tmp_path):
    expected = nn.Conv2d(3, 4, 1).state_dict()
    path = tmp_path / "state.pt"
    torch.save(expected, path)
    state = read_state_dict(path)
    assert all(torch.equal(state[k], v) for k, v in expected.items())


def test_rejects_classes_outside_allowed_packages(monkeypatch, tmp_path):
    model = make_class(monkeypatch, "somewhere.else")()
    path = tmp_path / "ckpt.pt"
    torch.save({"model": model}, path)
    with pytest.raises(RuntimeError, match="outside the allowed packages"):
        read_state_dict(path)


def test_each_step_can_be_used_on_its_own(monkeypatch, tmp_path):
    model = make_class(monkeypatch, "ultralytics.nn.fake")()
    path = tmp_path / "ckpt.pt"
    torch.save({"model": model, "ema": None, "epoch": 3}, path)

    names = referenced_classes(path)
    assert "ultralytics.nn.fake.Tiny" in names and "torch.nn.modules.conv.Conv2d" in names

    ckpt = read_checkpoint(path)
    assert ckpt["epoch"] == 3 and ckpt["ema"] is None and isinstance(ckpt["model"], nn.Module)
    assert list(extract_state_dict(ckpt)) == list(read_state_dict(path)) == list(model.state_dict())


def test_fails_when_checkpoint_has_no_model(tmp_path):
    path = tmp_path / "ckpt.pt"
    torch.save({"model": None, "epoch": 3}, path)
    with pytest.raises(RuntimeError, match="no model found"):
        read_state_dict(path)


def test_module_stands_alone():
    """state_dict imports without any other module of the package."""
    src = Path(state_dict.__file__).resolve().parents[1]
    code = ("import sys; import yoloe.state_dict; "
            "extra = [m for m in sys.modules if m.startswith('yoloe.') and m != 'yoloe.state_dict']; "
            "assert not extra, extra")
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(src)})


def test_main_prints_summary_and_saves(tmp_path, capsys):
    expected = nn.Conv2d(3, 4, 1).state_dict()
    path, saved = tmp_path / "state.pt", tmp_path / "out.pt"
    torch.save(expected, path)

    state_dict.main([str(path), "--list", "--save", str(saved)])
    out = capsys.readouterr().out
    assert "weight [4, 3, 1, 1]" in out and "2 tensors" in out
    assert all(torch.equal(read_state_dict(saved)[k], v) for k, v in expected.items())

    state_dict.main([str(path), "--classes"])
    assert capsys.readouterr().out.strip() == ""  # a plain state_dict refers to no classes
