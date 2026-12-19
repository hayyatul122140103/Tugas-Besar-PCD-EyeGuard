"""Pemuat dataset gambar bergaya folder-per-kelas (mis. Kaggle Drowsiness_dataset).

Struktur yang didukung (nama folder tidak peka huruf besar/kecil), dengan atau tanpa
lapisan train/test:
    Dataset/<...>/Closed/*.jpg    -> mata tertutup (0)
    Dataset/<...>/Open/*.jpg      -> mata terbuka  (1)
    Dataset/<...>/yawn, no_yawn   -> diabaikan untuk klasifikasi status mata
"""
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

from .config import IMG_EXT, CLOSED, OPEN, SEED

_CLASS_MAP = {"closed": CLOSED, "close": CLOSED, "closed_eye": CLOSED, "closed_eyes": CLOSED,
              "open": OPEN, "opened": OPEN, "open_eye": OPEN, "open_eyes": OPEN}


def discover_eye_images(root):
    """Kembalikan (paths, labels, summary) untuk semua gambar kelas Closed/Open di bawah root."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {root}")
    paths, labels = [], []
    seen_dirs = {}
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        cls = _CLASS_MAP.get(p.parent.name.lower())
        if cls is None:
            continue
        paths.append(str(p))
        labels.append(cls)
        seen_dirs[p.parent.name] = seen_dirs.get(p.parent.name, 0) + 1
    if not paths:
        raise RuntimeError(
            f"Tidak ada gambar kelas Closed/Open di {root}. Periksa nama folder kelas "
            f"atau ubah _CLASS_MAP di src/eyeguard/data.py.")
    return paths, np.array(labels), seen_dirs


def load_gray(path, size=None):
    """Baca gambar sebagai grayscale uint8 (opsional resize)."""
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Gagal membaca gambar: {path}")
    if size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def split_70_15_15(paths, labels, seed=SEED):
    """Pembagian stratified 70/15/15.

    CATATAN: dataset tanpa ID subjek tidak dapat dibagi secara subject-independent;
    ini harus dicatat sebagai keterbatasan/perbedaan dari proposal.
    """
    paths = np.asarray(paths)
    idx = np.arange(len(paths))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=labels, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=labels[rest], random_state=seed)
    return tr, va, te
