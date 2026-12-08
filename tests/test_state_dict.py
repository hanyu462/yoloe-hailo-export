"""state_dict 모듈 테스트. 실제 가중치 대신 같은 형식의 작은 체크포인트를 만들어 쓴다."""

import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from yoloe_static import state_dict
from yoloe_static.state_dict import extract_state_dict, read_checkpoint, read_state_dict, referenced_classes


def make_class(monkeypatch, module_name):
    """pickle 이 `module_name.Tiny` 로 기록하도록 가짜 모듈에 클래스를 등록한다."""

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
        monkeypatch.delitem(sys.modules, name)  # 클래스 정의가 없는 환경을 재현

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
    with pytest.raises(RuntimeError, match="허용 범위 밖"):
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
    with pytest.raises(RuntimeError, match="모델을 찾지 못했습니다"):
        read_state_dict(path)


def test_module_stands_alone():
    """state_dict 는 패키지의 다른 모듈 없이 import 된다."""
    src = Path(state_dict.__file__).resolve().parents[1]
    code = ("import sys; import yoloe_static.state_dict; "
            "extra = [m for m in sys.modules if m.startswith('yoloe_static.') and m != 'yoloe_static.state_dict']; "
            "assert not extra, extra")
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(src)})


def test_main_prints_summary_and_saves(tmp_path, capsys):
    expected = nn.Conv2d(3, 4, 1).state_dict()
    path, saved = tmp_path / "state.pt", tmp_path / "out.pt"
    torch.save(expected, path)

    state_dict.main([str(path), "--list", "--save", str(saved)])
    out = capsys.readouterr().out
    assert "weight [4, 3, 1, 1]" in out and "텐서 2개" in out
    assert all(torch.equal(read_state_dict(saved)[k], v) for k, v in expected.items())

    state_dict.main([str(path), "--classes"])
    assert capsys.readouterr().out.strip() == ""  # 순수 state_dict 는 참조하는 클래스가 없다
