import numpy as np
from eyeguard.preprocessing import preprocess, apply_clahe, to_gray


def test_preprocess_shape_dtype():
    img = (np.random.RandomState(1).rand(50, 90, 3) * 255).astype(np.uint8)
    out = preprocess(img)
    assert out.shape == (64, 64) and out.dtype == np.uint8


def test_clahe_raises_local_contrast_on_dark_roi():
    rng = np.random.RandomState(2)
    dark = (rng.rand(64, 64) * 40 + 10).astype(np.uint8)   # ROI gelap, kontras rendah
    assert apply_clahe(dark).std() > dark.std()


def test_gray_passthrough():
    g = np.zeros((10, 10), np.uint8)
    assert to_gray(g) is g
