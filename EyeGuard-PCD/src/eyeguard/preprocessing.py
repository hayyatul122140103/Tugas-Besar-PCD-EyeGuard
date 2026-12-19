"""Tahap 1 & 3: normalisasi dan pra-pemrosesan ROI mata (CLAHE + Gaussian)."""
import cv2
import numpy as np
from .config import EYE_SIZE, CLAHE_CLIP, CLAHE_TILE, GAUSS_K


def to_gray(img):
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def resize_roi(gray, size=EYE_SIZE):
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def apply_clahe(gray, clip=CLAHE_CLIP, tile=CLAHE_TILE):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=tile).apply(gray)


def gaussian(gray, k=GAUSS_K):
    return cv2.GaussianBlur(gray, (k, k), 0)


def preprocess(img, use_clahe=True, size=EYE_SIZE):
    """grayscale -> resize 64x64 -> (CLAHE) -> Gaussian 3x3. Keluaran uint8 size x size."""
    g = resize_roi(to_gray(img), size)
    if use_clahe:
        g = apply_clahe(g)
    return gaussian(g)
