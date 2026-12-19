"""Baseline: ambang EAR tanpa CLAHE, tanpa HOG, tanpa temporal (Proposal 5.4)."""
import numpy as np
from .config import CLOSED, OPEN, EAR_BASELINE_THRESHOLD
from .features import ear_proxy


class EarThreshold:
    """Mata = tertutup bila EAR < threshold.

    threshold=None -> dicari dari data latih (akurasi terbaik) karena skala EAR-proxy pada
    potongan mata berbeda dengan EAR landmark. Gunakan threshold=0.20 bila EAR berasal
    dari landmark MediaPipe (citra wajah penuh).
    """
    def __init__(self, threshold=EAR_BASELINE_THRESHOLD):
        self.threshold = threshold

    def fit(self, ears, y):
        if self.threshold is None:
            cand = np.unique(np.quantile(ears, np.linspace(0.02, 0.98, 97)))
            accs = [np.mean(np.where(ears < t, CLOSED, OPEN) == y) for t in cand]
            self.threshold = float(cand[int(np.argmax(accs))])
        return self

    def decision(self, ears):
        return np.asarray(ears, dtype=float)

    def predict(self, ears):
        return np.where(np.asarray(ears) < self.threshold, CLOSED, OPEN)

    @staticmethod
    def ears_from_images(grays):
        return np.array([ear_proxy(g) for g in grays])
