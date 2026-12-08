"""download 모듈 테스트. 네트워크를 쓰지 않고 가짜 다운로더로 확인한다."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from yoloe_static import download
from yoloe_static.download import WEIGHTS, fetch, fetch_weights, sha256_of

URL = "https://example.invalid/tiny.pt"


@pytest.fixture
def remote(monkeypatch, tmp_path):
    """urlretrieve 를 로컬 파일 복사로 바꾸고, 호출된 URL 목록을 돌려준다."""
    source = tmp_path / "remote.bin"
    source.write_bytes(b"weights")
    calls = []

    def fake_urlretrieve(url, dst):
        calls.append(url)
        dst.write_bytes(source.read_bytes())

    monkeypatch.setattr(download.urllib.request, "urlretrieve", fake_urlretrieve)
    return source, calls


def test_downloads_only_when_missing(remote, tmp_path):
    source, calls = remote
    dst = tmp_path / "w" / "tiny.pt"
    assert fetch(URL, sha256_of(source), dst) == dst
    assert dst.read_bytes() == b"weights"
    assert fetch(URL, sha256_of(source), dst) == dst
    assert calls == [URL]


def test_rejects_download_with_wrong_hash(remote, tmp_path):
    dst = tmp_path / "w" / "tiny.pt"
    with pytest.raises(RuntimeError, match="sha256"):
        fetch(URL, "0" * 64, dst)
    assert not list(dst.parent.iterdir())  # 받다 만 파일을 남기지 않는다


def test_rejects_existing_file_with_wrong_hash(remote, tmp_path):
    _, calls = remote
    dst = tmp_path / "tiny.pt"
    dst.write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="sha256"):
        fetch(URL, "0" * 64, dst)
    assert dst.read_bytes() == b"corrupted" and not calls  # 덮어쓰지 않는다


def test_module_stands_alone():
    """download 는 torch 나 패키지의 다른 모듈 없이 import 된다."""
    src = Path(download.__file__).resolve().parents[1]
    code = ("import sys; import yoloe_static.download; "
            "extra = [m for m in sys.modules if m == 'torch' or (m.startswith('yoloe_static.') and m != 'yoloe_static.download')]; "
            "assert not extra, extra")
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(src)})


def test_weights_table_is_well_formed():
    for name, (url, sha256) in WEIGHTS.items():
        assert url.startswith("https://") and url.endswith(".pt"), name
        assert re.fullmatch(r"[0-9a-f]{64}", sha256), name


@pytest.fixture
def fake_fetch(monkeypatch):
    """fetch 를 빈 파일 생성으로 바꾸고, 요청된 (url, 경로) 를 기록한다."""
    calls = []

    def fake(url, sha256, path):
        calls.append((url, path))
        return path

    monkeypatch.setattr(download, "fetch", fake)
    return calls


def test_fetch_weights_maps_name_to_url_and_path(fake_fetch, tmp_path):
    assert fetch_weights("yoloe-26s-seg", tmp_path) == tmp_path / "yoloe-26s-seg.pt"
    assert fake_fetch == [(WEIGHTS["yoloe-26s-seg"][0], tmp_path / "yoloe-26s-seg.pt")]
    with pytest.raises(KeyError, match="unknown name"):
        fetch_weights("no-such-model", tmp_path)


def test_main_selects_models(fake_fetch, tmp_path, capsys):
    download.main(["--model", "yoloe-26s-seg", "--weights-dir", str(tmp_path)])
    assert [p.stem for _, p in fake_fetch] == ["yoloe-26s-seg"]

    fake_fetch.clear()
    download.main(["--all", "--weights-dir", str(tmp_path)])
    assert [p.stem for _, p in fake_fetch] == sorted(WEIGHTS)

    fake_fetch.clear()
    capsys.readouterr()
    download.main(["--list"])
    assert capsys.readouterr().out.split() == sorted(WEIGHTS) and not fake_fetch


def test_main_requires_a_selection(fake_fetch):
    with pytest.raises(SystemExit):
        download.main([])
    assert not fake_fetch


def test_main_rejects_unknown_model_without_listing_names(fake_fetch, capsys):
    with pytest.raises(SystemExit):
        download.main(["--model", "yoloe-v8s-seg", "--model", "yolo"])
    err = capsys.readouterr().err
    assert "unknown model: yolo (see --list for names)" in err
    assert "yoloe-26s-seg" not in err
    assert not fake_fetch  # 하나라도 틀리면 아무것도 받지 않는다
