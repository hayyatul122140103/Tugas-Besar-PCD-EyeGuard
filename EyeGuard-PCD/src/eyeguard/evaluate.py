"""Metrik evaluasi, uji signifikansi, dan gambar untuk Bab IV."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)
from .config import CLOSED, OPEN


def metrics(y_true, y_pred, y_score=None):
    """Kelas positif = Tertutup (kelas yang ingin dideteksi untuk kantuk)."""
    out = dict(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, pos_label=CLOSED, zero_division=0),
        recall=recall_score(y_true, y_pred, pos_label=CLOSED, zero_division=0),
        f1=f1_score(y_true, y_pred, pos_label=CLOSED, zero_division=0),
    )
    if y_score is not None and len(np.unique(y_true)) == 2:
        # skor lebih tinggi = lebih mungkin Tertutup
        out["roc_auc"] = roc_auc_score((np.asarray(y_true) == CLOSED).astype(int), y_score)
    return out


def mcnemar_exact(y_true, pred_a, pred_b):
    """Uji McNemar eksak (berpasangan) pada data uji: apakah A dan B berbeda signifikan."""
    a_ok = np.asarray(pred_a) == np.asarray(y_true)
    b_ok = np.asarray(pred_b) == np.asarray(y_true)
    b01 = int(np.sum(~a_ok & b_ok)); b10 = int(np.sum(a_ok & ~b_ok))
    n = b01 + b10
    p = 1.0 if n == 0 else stats.binomtest(min(b01, b10), n, 0.5).pvalue
    return dict(a_wrong_b_right=b01, a_right_b_wrong=b10, p_value=float(p))


def wilcoxon_folds(scores_a, scores_b):
    """Wilcoxon signed-rank pada skor per-fold. Catatan: dengan 5 fold, p minimum (dua sisi)
    = 0,0625 sehingga tidak mungkin < 0,05; gunakan >= 6 fold (mis. 10) atau McNemar."""
    a, b = np.asarray(scores_a), np.asarray(scores_b)
    if np.allclose(a, b):
        return dict(p_value=1.0, n=len(a), note="selisih nol")
    r = stats.wilcoxon(a, b)
    return dict(p_value=float(r.pvalue), n=len(a),
                note="n<6: p<0,05 mustahil" if len(a) < 6 else "")


def plot_confusion(y_true, y_pred, path, title="Matriks konfusi"):
    cm = confusion_matrix(y_true, y_pred, labels=[CLOSED, OPEN])
    fig, ax = plt.subplots(figsize=(4, 3.6), dpi=200)
    ax.imshow(cm, cmap="Greys")
    names = ["Tertutup", "Terbuka"]
    ax.set_xticks([0, 1], names); ax.set_yticks([0, 1], names)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return cm


def plot_roc(y_true, y_score, path, label="Metode usulan"):
    fpr, tpr, _ = roc_curve((np.asarray(y_true) == CLOSED).astype(int), y_score)
    fig, ax = plt.subplots(figsize=(4, 3.6), dpi=200)
    ax.plot(fpr, tpr, color="black", label=label); ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Kurva ROC"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_ablation(names, accs, f1s, path):
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=200)
    ax.bar(x - w / 2, accs, w, label="Akurasi", color="#333333")
    ax.bar(x + w / 2, f1s, w, label="F1-score", color="#aaaaaa")
    ax.set_xticks(x, names, rotation=15, ha="right"); ax.set_ylim(0, 1.05)
    ax.set_ylabel("Skor"); ax.legend(); ax.set_title("Studi ablasi")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
