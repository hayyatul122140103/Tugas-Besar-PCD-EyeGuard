import numpy as np
from eyeguard.features import ear_from_landmarks, hog_features, extract, ear_proxy


def test_ear_open_greater_than_closed():
    opened = [(0, 0), (1, 1), (2, 1), (3, 0), (2, -1), (1, -1)]
    closed = [(0, 0), (1, .1), (2, .1), (3, 0), (2, -.1), (1, -.1)]
    assert ear_from_landmarks(opened) > 0.2 > ear_from_landmarks(closed)


def test_ear_formula_exact():
    p = [(0, 0), (1, 2), (2, 2), (4, 0), (2, -2), (1, -2)]
    # (|p2-p6| + |p3-p5|) / (2|p1-p4|) = (4+4)/(8) = 1
    assert abs(ear_from_landmarks(p) - 1.0) < 1e-9


def test_feature_lengths():
    g = np.random.RandomState(0).randint(0, 255, (64, 64)).astype(np.uint8)
    assert hog_features(g).shape[0] == 1764          # 7x7 blok x (2x2x9)
    assert extract(g, True).shape[0] == 1 + 1764
    assert extract(g, False).shape[0] == 1 + 256
    assert ear_proxy(g) >= 0
