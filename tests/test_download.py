"""Tests for the download module. No network: a fake downloader is used."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from yoloe import download
from yoloe.download import WEIGHTS, fetch, fetch_weights, sha256_of

URL = "https://example.invalid/tiny.pt"


@pytest.fixture
def remote(monkeypatch, tmp_path):
    """Replace urlretrieve with a local file copy and return the list of requested URLs."""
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
    assert not list(dst.parent.iterdir())  # no partial file is left behind


def test_rejects_existing_file_with_wrong_hash(remote, tmp_path):
    _, calls = remote
    dst = tmp_path / "tiny.pt"
    dst.write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="sha256"):
        fetch(URL, "0" * 64, dst)
    assert dst.read_bytes() == b"corrupted" and not calls  # not overwritten


def test_module_stands_alone():
    """download imports without torch or any other module of the package."""
    src = Path(download.__file__).resolve().parents[1]
    code = ("import sys; import yoloe.download; "
            "extra = [m for m in sys.modules if m == 'torch' or (m.startswith('yoloe.') and m != 'yoloe.download')]; "
            "assert not extra, extra")
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(src)})


def test_weights_table_is_well_formed():
    for name, (url, sha256) in WEIGHTS.items():
        assert url.startswith("https://") and url.endswith(".pt"), name
        assert re.fullmatch(r"[0-9a-f]{64}", sha256), name


@pytest.fixture
def fake_fetch(monkeypatch):
    """Replace fetch with creating an empty file and record the requested (url, path)."""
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
    assert not fake_fetch  # one bad name means nothing is downloaded
