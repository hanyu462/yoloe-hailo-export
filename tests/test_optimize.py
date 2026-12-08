"""Calibration images for the Hailo optimizer (the optimizer itself needs the Hailo DFC)."""

import numpy as np
import pytest

Image = pytest.importorskip("PIL.Image")  # Pillow comes with the Hailo environment

from hailo.optimize import MODEL_SCRIPT, PAD_VALUE, letterbox, load_calibration, model_script  # noqa: E402


def test_letterbox_keeps_the_aspect_ratio_and_pads_with_gray():
    out = letterbox(Image.new("RGB", (200, 100), (255, 0, 0)), 64)
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
    assert (out[:16] == PAD_VALUE).all() and (out[48:] == PAD_VALUE).all()  # 64x32 image, centered
    assert (out[16:48] == (255, 0, 0)).all()


def test_letterbox_converts_grayscale_to_rgb():
    assert letterbox(Image.new("L", (10, 10), 7), 32).shape == (32, 32, 3)


def test_load_calibration_takes_the_first_images_by_name(tmp_path):
    for i, name in enumerate(["c.jpg", "a.jpg", "b.jpg"]):
        Image.new("RGB", (32, 32), (i * 100,) * 3).save(tmp_path / name)
    images = load_calibration(tmp_path, imgsz=32, count=2)
    assert images.shape == (2, 32, 32, 3) and images.dtype == np.uint8
    assert abs(int(images[0].mean()) - 100) <= 2 and abs(int(images[1].mean()) - 200) <= 2  # a.jpg, b.jpg


def test_load_calibration_needs_enough_images(tmp_path):
    with pytest.raises(ValueError, match="2 images needed, 0 found"):
        load_calibration(tmp_path, imgsz=32, count=2)


def test_model_script_sets_the_level_only_when_given():
    assert model_script() == MODEL_SCRIPT
    assert model_script(3) == MODEL_SCRIPT + "model_optimization_flavor(optimization_level=3)\n"
