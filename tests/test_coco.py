"""COCO download: extraction, the 'already there' shortcut and failure handling, without the network."""

import hashlib
import zipfile

import pytest

from hailo import coco


def make_archive(path, names):
    with zipfile.ZipFile(path, "w") as zf:
        for name in names:
            zf.writestr(name, b"jpg")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def served(tmp_path, monkeypatch):
    """Serve a three-image archive instead of the real one. Returns the list of requested URLs."""
    source = tmp_path / "source.zip"
    sha256 = make_archive(source, ["val2017/", "val2017/a.jpg", "val2017/b.jpg", "val2017/c.jpg", "val2017/x.txt"])
    requested = []

    def urlretrieve(url, target):
        requested.append(url)
        target.write_bytes(source.read_bytes())

    monkeypatch.setattr(coco, "SPLITS", {"val": (3, sha256)})
    monkeypatch.setattr(coco.urllib.request, "urlretrieve", urlretrieve)
    return requested


def test_fetch_extracts_images_and_removes_the_archive(tmp_path, served):
    folder = coco.fetch_coco("val", tmp_path / "coco")
    assert folder == tmp_path / "coco" / "val2017"
    assert [p.name for p in coco.list_images(folder)] == ["a.jpg", "b.jpg", "c.jpg"]
    assert not (tmp_path / "coco" / "val2017.zip").exists()
    assert served == ["https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip"]


def test_complete_folder_is_not_downloaded_again(tmp_path, served):
    coco.fetch_coco("val", tmp_path / "coco")
    coco.fetch_coco("val", tmp_path / "coco")
    assert len(served) == 1


def test_sha256_mismatch_is_rejected(tmp_path, served, monkeypatch):
    monkeypatch.setattr(coco, "SPLITS", {"val": (3, "0" * 64)})
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        coco.fetch_coco("val", tmp_path / "coco")
    assert not (tmp_path / "coco" / "val2017").exists()
    assert not (tmp_path / "coco" / "val2017.zip").exists()


def test_wrong_image_count_is_rejected(tmp_path, served, monkeypatch):
    monkeypatch.setattr(coco, "SPLITS", {"val": (4, None)})
    with pytest.raises(RuntimeError, match="expected 4 images, found 3"):
        coco.fetch_coco("val", tmp_path / "coco")


def test_entries_cannot_leave_the_folder(tmp_path):
    archive = tmp_path / "evil.zip"
    make_archive(archive, ["../../escaped.jpg"])
    assert coco.extract_images(archive, tmp_path / "out" / "images") == 1
    assert (tmp_path / "out" / "images" / "escaped.jpg").is_file()
    assert not (tmp_path / "escaped.jpg").exists()


def test_unknown_split_is_rejected(tmp_path):
    with pytest.raises(KeyError, match="unknown split"):
        coco.fetch_coco("test", tmp_path)
