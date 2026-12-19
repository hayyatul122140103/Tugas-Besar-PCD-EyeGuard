"""Perakitan alur lengkap untuk citra potongan mata (Tahap 1, 3, 4, 5)."""
import time
import numpy as np
from .data import load_gray
from .preprocessing import preprocess
from .features import extract


def build_feature_matrix(paths, use_clahe=True, use_hog=True):
    X = [extract(preprocess(load_gray(p), use_clahe=use_clahe), use_hog=use_hog) for p in paths]
    return np.asarray(X, dtype=np.float32)


def baseline_ears(paths):
    """Baseline: tanpa CLAHE dan tanpa HOG -> hanya EAR-proxy dari citra 64x64 mentah."""
    from .preprocessing import resize_roi
    from .features import ear_proxy
    return np.array([ear_proxy(resize_roi(load_gray(p))) for p in paths])


def predict_gray(model, gray, use_clahe=True, use_hog=True):
    """Prediksi satu citra potongan mata (array grayscale/BGR). Mengembalikan (label, skor_tertutup)."""
    f = extract(preprocess(gray, use_clahe=use_clahe), use_hog=use_hog)[None, :]
    d = float(model.decision_function(f)[0])   # >0 -> Terbuka
    return (1 if d > 0 else 0), -d


def time_stages(model, paths, n=200):
    """Waktu rerata per tahap (ms/frame) untuk potongan mata, tanpa deteksi wajah."""
    rows = {"Pra-pemrosesan (grayscale, resize, CLAHE, Gaussian)": 0.0,
            "Ekstraksi fitur (EAR-proxy + HOG)": 0.0, "Klasifikasi SVM": 0.0}
    paths = list(paths)[:n]
    for p in paths:
        g = load_gray(p)
        t0 = time.perf_counter(); pre = preprocess(g); t1 = time.perf_counter()
        f = extract(pre)[None, :]; t2 = time.perf_counter()
        model.predict(f); t3 = time.perf_counter()
        keys = list(rows)
        rows[keys[0]] += (t1 - t0); rows[keys[1]] += (t2 - t1); rows[keys[2]] += (t3 - t2)
    return {k: 1000 * v / max(len(paths), 1) for k, v in rows.items()}
