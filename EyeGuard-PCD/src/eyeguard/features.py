"""Tahap 4: ekstraksi fitur EAR (proxy/landmark) + HOG."""
import cv2
import numpy as np
from skimage.feature import hog
from .config import HOG_ORIENT, HOG_CELL, HOG_BLOCK


def hog_features(gray64):
    return hog(gray64, orientations=HOG_ORIENT, pixels_per_cell=HOG_CELL,
               cells_per_block=HOG_BLOCK, block_norm="L2-Hys", feature_vector=True)


def ear_from_landmarks(p):
    """EAR (Persamaan 1). p = array (6,2): p1..p6 dengan p1,p4 = sudut mata."""
    p = np.asarray(p, dtype=float)
    v = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    h = 2.0 * np.linalg.norm(p[0] - p[3])
    return float(v / h) if h > 0 else 0.0


def ear_proxy(gray):
    """Proxy EAR untuk citra potongan mata (tanpa landmark): rasio tinggi/lebar
    komponen gelap terbesar (alis/kelopak/pupil) setelah ambang Otsu.
    Digunakan karena dataset berisi potongan mata sehingga landmark wajah tidak tersedia.
    """
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return 0.0
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    w, h = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
    return float(h / w) if w > 0 else 0.0


def extract(gray64, use_hog=True):
    """Vektor fitur: [EAR-proxy] + HOG (atau intensitas piksel 16x16 jika use_hog=False)."""
    ear = ear_proxy(gray64)
    if use_hog:
        return np.concatenate([[ear], hog_features(gray64)])
    small = cv2.resize(gray64, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0
    return np.concatenate([[ear], small])
