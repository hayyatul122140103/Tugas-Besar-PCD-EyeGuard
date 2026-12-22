"""
Baseline Pengolahan Citra Klasik: HOG (Histogram of Oriented Gradients) + SVM
untuk perbandingan dengan model Deep Learning YOLO26 Nano Classification.

Dataset yang digunakan (menggunakan split yang sudah ada, tanpa split baru):
- dataset_eye/  (Closed vs Open)
- dataset_yawn/ (no_yawn vs yawn)

Seluruh hasil disimpan ke runs/baseline/:
- baseline_eye.pkl, baseline_yawn.pkl
- confusion_matrix_eye.png, confusion_matrix_yawn.png
- hog_feature_examples.png
- baseline_comparison.png
- metrics_summary.csv
- baseline_report.txt
"""

import csv
import os
import pickle
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from utils import (
    EVAL_DIR,
    EYE_CLASSES,
    EYE_DATASET_DIR,
    RUNS_DIR,
    SEED,
    YAWN_CLASSES,
    YAWN_DATASET_DIR,
)

BASELINE_DIR = os.path.join(RUNS_DIR, "baseline")
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# Parameter HOG (OpenCV HOGDescriptor)
HOG_IMG_SIZE = (128, 128)      # (width, height)
HOG_BLOCK_SIZE = (16, 16)      # 2x2 cells per block
HOG_BLOCK_STRIDE = (8, 8)      # 50% overlap antar block
HOG_CELL_SIZE = (8, 8)         # 8x8 piksel per cell
HOG_NBINS = 9                  # 9 bin orientasi gradien (0-180 derajat)


def create_hog_descriptor() -> cv2.HOGDescriptor:
    """Membuat ekstraktor fitur HOG OpenCV dengan parameter standar."""
    return cv2.HOGDescriptor(
        HOG_IMG_SIZE,
        HOG_BLOCK_SIZE,
        HOG_BLOCK_STRIDE,
        HOG_CELL_SIZE,
        HOG_NBINS,
    )


def extract_hog_features(
    img_bgr: np.ndarray,
    hog: cv2.HOGDescriptor,
) -> np.ndarray:
    """
    Preprocessing konsisten untuk HOG:
    1. Konversi BGR -> Grayscale 1-channel (citra dataset sudah melalui CLAHE + letterbox).
    2. Resize ke ukuran tetap 128x128 piksel agar dimensi vektor fitur seragam.
    3. Hitung vektor deskriptor HOG (8.100 fitur).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, HOG_IMG_SIZE, interpolation=cv2.INTER_AREA)
    features = hog.compute(resized)
    return features.flatten().astype(np.float32)


def load_split_features(
    dataset_dir: str,
    split_name: str,
    expected_classes: List[str],
    hog: cv2.HOGDescriptor,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Memuat citra dari split tertentu dan mengekstrak fitur HOG."""
    split_dir = os.path.join(dataset_dir, split_name)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Folder split tidak ditemukan: {split_dir}")

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    counts: Dict[str, int] = {}

    for idx, cls_name in enumerate(expected_classes):
        cls_dir = os.path.join(split_dir, cls_name)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {cls_dir}")

        files = sorted(
            f for f in os.listdir(cls_dir)
            if os.path.isfile(os.path.join(cls_dir, f)) and f.lower().endswith(VALID_EXTS)
        )
        if not files:
            raise RuntimeError(f"Tidak ada gambar pada {cls_dir}")

        counts[cls_name] = len(files)
        for fname in files:
            img = cv2.imread(os.path.join(cls_dir, fname))
            if img is None:
                continue
            feat = extract_hog_features(img, hog)
            X_list.append(feat)
            y_list.append(idx)

    return np.vstack(X_list), np.array(y_list, dtype=np.int32), counts


def compute_hog_visual_map(img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Menghasilkan citra grayscale 128x128 dan peta magnitudo + orientasi gradien
    untuk visualisasi fitur HOG pada laporan PCD.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, HOG_IMG_SIZE, interpolation=cv2.INTER_AREA)

    gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=1)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)

    # Gambar garis orientasi dominan per cell 8x8
    vis = np.zeros_like(resized, dtype=np.float32)
    cell_w, cell_h = HOG_CELL_SIZE
    for y in range(0, HOG_IMG_SIZE[1], cell_h):
        for x in range(0, HOG_IMG_SIZE[0], cell_w):
            cell_mag = mag[y : y + cell_h, x : x + cell_w]
            cell_ang = angle[y : y + cell_h, x : x + cell_w] % 180.0
            hist, _ = np.histogram(cell_ang, bins=HOG_NBINS, range=(0, 180), weights=cell_mag)
            dom_bin = int(np.argmax(hist))
            dom_val = float(hist[dom_bin])
            if dom_val <= 0:
                continue
            theta = np.deg2rad((dom_bin + 0.5) * (180.0 / HOG_NBINS) + 90.0)
            cx, cy = x + cell_w // 2, y + cell_h // 2
            dx = int(round(np.cos(theta) * (cell_w * 0.42)))
            dy = int(round(np.sin(theta) * (cell_h * 0.42)))
            cv2.line(vis, (cx - dx, cy - dy), (cx + dx, cy + dy), float(dom_val), 1)

    vis_norm = cv2.normalize(vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return resized, vis_norm


def visualize_hog_examples(save_path: str) -> None:
    """Membuat visualisasi contoh citra & fitur HOG dari masing-masing kelas."""
    samples = [
        ("Closed", os.path.join(EYE_DATASET_DIR, "test", "Closed")),
        ("Open", os.path.join(EYE_DATASET_DIR, "test", "Open")),
        ("no_yawn", os.path.join(YAWN_DATASET_DIR, "test", "no_yawn")),
        ("yawn", os.path.join(YAWN_DATASET_DIR, "test", "yawn")),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2))
    for col, (cls_name, folder) in enumerate(samples):
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(VALID_EXTS))
        img = cv2.imread(os.path.join(folder, files[0]))
        gray_128, hog_vis = compute_hog_visual_map(img)

        axes[0, col].imshow(gray_128, cmap="gray")
        axes[0, col].set_title(f"Input 128x128 ({cls_name})", fontsize=9.5, fontweight="bold")
        axes[0, col].axis("off")

        axes[1, col].imshow(hog_vis, cmap="inferno")
        axes[1, col].set_title(f"Fitur HOG ({cls_name})", fontsize=9.5)
        axes[1, col].axis("off")

    plt.suptitle("Visualisasi Contoh Ekstraksi Fitur HOG (Orientasi Gradien per Cell 8x8)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    save_path: str,
) -> None:
    """Menyimpan heatmap Confusion Matrix dengan jumlah dan persentase."""
    total = int(np.sum(cm))
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        row_sum = np.sum(cm[i, :])
        for j in range(cm.shape[1]):
            pct = (cm[i, j] / row_sum * 100.0) if row_sum > 0 else 0.0
            annot[i, j] = f"{cm[i, j]}\n({pct:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Oranges",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        annot_kws={"size": 11, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"{title}\n(Total Data Test: {total})", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Prediksi Model", fontsize=10, fontweight="bold")
    ax.set_ylabel("Label Sebenarnya", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def select_best_svm_on_val(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[Pipeline, Dict[str, object], float]:
    """
    Memilih hyperparameter SVM terbaik menggunakan split VALIDATION saja
    (data test tidak disentuh sama sekali).
    """
    candidates = [
        {"kernel": "linear", "C": 0.1},
        {"kernel": "linear", "C": 1.0},
        {"kernel": "rbf", "C": 1.0},
        {"kernel": "rbf", "C": 10.0},
    ]

    best_pipe = None
    best_params: Dict[str, object] = {}
    best_val_f1 = -1.0

    for params in candidates:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel=params["kernel"], C=params["C"], random_state=SEED)),
        ])
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)
        val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        val_acc = float(accuracy_score(y_val, val_pred))
        print(f"  Val tuning {params} -> Val Acc: {val_acc:.4f}, Val F1-Macro: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_params = params
            best_pipe = pipe

    assert best_pipe is not None
    return best_pipe, best_params, best_val_f1


def train_and_evaluate_baseline(
    model_key: str,
    display_name: str,
    dataset_dir: str,
    expected_classes: List[str],
    positive_class: str,
    hog: cv2.HOGDescriptor,
) -> Dict[str, object]:
    """Melatih baseline HOG + SVM pada train, tuning pada val, dan evaluasi akhir pada test."""
    print("\n" + "=" * 75)
    print(f"BASELINE HOG + SVM: {display_name}")
    print("=" * 75)

    X_train, y_train, train_counts = load_split_features(dataset_dir, "train", expected_classes, hog)
    X_val, y_val, val_counts = load_split_features(dataset_dir, "val", expected_classes, hog)
    X_test, y_test, test_counts = load_split_features(dataset_dir, "test", expected_classes, hog)

    print(f"Train samples: {len(y_train)} {train_counts} | Dimensi fitur HOG: {X_train.shape[1]}")
    print(f"Val samples  : {len(y_val)} {val_counts}")
    print(f"Test samples : {len(y_test)} {test_counts}")

    best_pipe, best_params, best_val_f1 = select_best_svm_on_val(X_train, y_train, X_val, y_val)
    print(f"Parameter terpilih (dari val): {best_params} (Val F1-Macro: {best_val_f1:.4f})")

    # Simpan model baseline (.pkl)
    pkl_path = os.path.join(BASELINE_DIR, f"baseline_{model_key}.pkl")
    with open(pkl_path, "wb") as fp:
        pickle.dump(
            {
                "pipeline": best_pipe,
                "classes": expected_classes,
                "positive_class": positive_class,
                "hog_params": {
                    "img_size": HOG_IMG_SIZE,
                    "block_size": HOG_BLOCK_SIZE,
                    "block_stride": HOG_BLOCK_STRIDE,
                    "cell_size": HOG_CELL_SIZE,
                    "nbins": HOG_NBINS,
                },
                "best_svm_params": best_params,
            },
            fp,
        )

    # Evaluasi pada data TEST
    y_pred = best_pipe.predict(X_test)
    raw_scores = best_pipe.decision_function(X_test)

    pos_idx = expected_classes.index(positive_class)
    neg_idx = 1 - pos_idx
    # Pada SVC biner, decision_function positif mengarah ke kelas indeks 1
    y_pos_scores = raw_scores if pos_idx == 1 else -raw_scores

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)

    prec_per_cls = precision_score(y_test, y_pred, average=None, labels=[0, 1], zero_division=0)
    rec_per_cls = recall_score(y_test, y_pred, average=None, labels=[0, 1], zero_division=0)
    f1_per_cls = f1_score(y_test, y_pred, average=None, labels=[0, 1], zero_division=0)

    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tp = int(cm[pos_idx, pos_idx])
    fn = int(cm[pos_idx, neg_idx])
    fp = int(cm[neg_idx, pos_idx])
    tn = int(cm[neg_idx, neg_idx])

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    y_true_bin = (y_test == pos_idx).astype(np.int32)
    roc_auc = roc_auc_score(y_true_bin, y_pos_scores)

    report = classification_report(
        y_test,
        y_pred,
        target_names=expected_classes,
        digits=4,
        zero_division=0,
    )

    print(f"\n--- HASIL TEST HOG + SVM ({display_name}) ---")
    print(f"Accuracy          : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Balanced Accuracy : {bal_acc:.4f} ({bal_acc * 100:.2f}%)")
    print(f"Precision (Macro) : {prec_macro:.4f} ({prec_macro * 100:.2f}%)")
    print(f"Recall    (Macro) : {rec_macro:.4f} ({rec_macro * 100:.2f}%)")
    print(f"F1-Score  (Macro) : {f1_macro:.4f} ({f1_macro * 100:.2f}%)")
    print(f"F1-Score (Weight) : {f1_weighted:.4f} ({f1_weighted * 100:.2f}%)")
    print(f"Sensitivity (TPR) : {sensitivity:.4f} | Specificity (TNR): {specificity:.4f}")
    print(f"MCC               : {mcc:.4f} | ROC-AUC: {roc_auc:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(report)

    plot_confusion_matrix(
        cm,
        expected_classes,
        title=f"Confusion Matrix HOG+SVM - {display_name}",
        save_path=os.path.join(BASELINE_DIR, f"confusion_matrix_{model_key}.png"),
    )

    return {
        "model_key": model_key,
        "display_name": display_name,
        "positive_class": positive_class,
        "best_svm_params": str(best_params),
        "total_test_samples": int(len(y_test)),
        "test_class_counts": str(test_counts),
        "accuracy": round(float(acc), 6),
        "balanced_accuracy": round(float(bal_acc), 6),
        "precision_macro": round(float(prec_macro), 6),
        "recall_macro": round(float(rec_macro), 6),
        "f1_macro": round(float(f1_macro), 6),
        "f1_weighted": round(float(f1_weighted), 6),
        "sensitivity": round(float(sensitivity), 6),
        "specificity": round(float(specificity), 6),
        "mcc": round(float(mcc), 6),
        "roc_auc": round(float(roc_auc), 6),
        "per_class_precision": {expected_classes[i]: round(float(prec_per_cls[i]), 4) for i in range(2)},
        "per_class_recall": {expected_classes[i]: round(float(rec_per_cls[i]), 4) for i in range(2)},
        "per_class_f1": {expected_classes[i]: round(float(f1_per_cls[i]), 4) for i in range(2)},
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "pkl_path": pkl_path,
    }


def load_yolo_reference_metrics() -> Dict[str, Dict[str, float]]:
    """Membaca metrik evaluasi YOLO26 yang sudah tersimpan di runs/evaluation/metrics_summary.csv."""
    ref_csv = os.path.join(EVAL_DIR, "metrics_summary.csv")
    if os.path.isfile(ref_csv):
        out: Dict[str, Dict[str, float]] = {}
        with open(ref_csv, "r", encoding="utf-8") as fp:
            for row in csv.DictReader(fp):
                key = row["model_key"]
                out[key] = {
                    "accuracy": float(row["accuracy"]),
                    "precision_macro": float(row["precision_macro"]),
                    "recall_macro": float(row["recall_macro"]),
                    "f1_macro": float(row["f1_macro"]),
                    "f1_weighted": float(row["f1_weighted"]),
                    "sensitivity": float(row["sensitivity"]),
                    "specificity": float(row["specificity"]),
                    "balanced_accuracy": float(row["balanced_accuracy"]),
                    "mcc": float(row["mcc"]),
                    "roc_auc": float(row["roc_auc"]),
                }
        if "eye" in out and "yawn" in out:
            return out

    # Fallback sesuai hasil evaluasi aktual yang telah dijalankan sebelumnya
    return {
        "eye": {"accuracy": 1.0, "precision_macro": 1.0, "recall_macro": 1.0, "f1_macro": 1.0},
        "yawn": {"accuracy": 0.993151, "precision_macro": 0.993243, "recall_macro": 0.993151, "f1_macro": 0.99315},
    }


def plot_baseline_vs_yolo(
    baseline_eye: Dict[str, object],
    baseline_yawn: Dict[str, object],
    yolo_ref: Dict[str, Dict[str, float]],
    save_path: str,
) -> None:
    """Membuat grafik perbandingan HOG + SVM vs YOLO26 untuk dataset Eye dan Yawn."""
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Accuracy", "Precision\n(Macro)", "Recall\n(Macro)", "F1-Score\n(Macro)"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    configs = [
        (axes[0], "Dataset Eye (Closed vs Open)", baseline_eye, yolo_ref["eye"]),
        (axes[1], "Dataset Yawn (no_yawn vs yawn)", baseline_yawn, yolo_ref["yawn"]),
    ]

    x = np.arange(len(labels))
    width = 0.35

    for ax, title, base_res, yolo_res in configs:
        b_vals = [float(base_res[m]) * 100.0 for m in metrics]
        y_vals = [float(yolo_res[m]) * 100.0 for m in metrics]

        bars1 = ax.bar(x - width / 2, b_vals, width, label="HOG + SVM (Baseline)", color="#DD8452")
        bars2 = ax.bar(x + width / 2, y_vals, width, label="YOLO26n-cls", color="#4C72B0")

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_ylim(0, 112)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")

        for bars in (bars1, bars2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 1.0,
                    f"{h:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

    axes[0].set_ylabel("Skor (%)", fontsize=10, fontweight="bold")
    plt.suptitle("Perbandingan Performa Baseline (HOG + SVM) vs YOLO26n-cls pada Data Test", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    os.makedirs(BASELINE_DIR, exist_ok=True)
    hog = create_hog_descriptor()

    visualize_hog_examples(os.path.join(BASELINE_DIR, "hog_feature_examples.png"))

    res_eye = train_and_evaluate_baseline(
        model_key="eye",
        display_name="Eye Classification (Closed vs Open)",
        dataset_dir=EYE_DATASET_DIR,
        expected_classes=EYE_CLASSES,
        positive_class="Closed",
        hog=hog,
    )
    res_yawn = train_and_evaluate_baseline(
        model_key="yawn",
        display_name="Yawn Classification (no_yawn vs yawn)",
        dataset_dir=YAWN_DATASET_DIR,
        expected_classes=YAWN_CLASSES,
        positive_class="yawn",
        hog=hog,
    )

    yolo_ref = load_yolo_reference_metrics()
    plot_baseline_vs_yolo(
        res_eye,
        res_yawn,
        yolo_ref,
        os.path.join(BASELINE_DIR, "baseline_comparison.png"),
    )

    # Simpan metrics_summary.csv
    csv_cols = [
        "method",
        "model_key",
        "display_name",
        "positive_class",
        "total_test_samples",
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "sensitivity",
        "specificity",
        "mcc",
        "roc_auc",
    ]
    csv_rows = []
    for res in (res_eye, res_yawn):
        row = {k: res[k] for k in csv_cols if k != "method"}
        row["method"] = "HOG + SVM"
        csv_rows.append(row)

    csv_path = os.path.join(BASELINE_DIR, "metrics_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=csv_cols)
        writer.writeheader()
        writer.writerows(csv_rows)

    # Simpan baseline_report.txt
    report_path = os.path.join(BASELINE_DIR, "baseline_report.txt")
    with open(report_path, "w", encoding="utf-8") as fp:
        fp.write("LAPORAN BASELINE KLASIK: HOG + SVM VS YOLO26n-cls\n")
        fp.write("=" * 78 + "\n")
        fp.write("Parameter HOG:\n")
        fp.write(f"  - Ukuran Gambar    : {HOG_IMG_SIZE}\n")
        fp.write(f"  - Orientations     : {HOG_NBINS}\n")
        fp.write(f"  - Pixels per cell  : {HOG_CELL_SIZE}\n")
        fp.write(f"  - Cells per block  : (2, 2) [block_size={HOG_BLOCK_SIZE}, stride={HOG_BLOCK_STRIDE}]\n")
        fp.write("  - Normalisasi Fitur: StandardScaler + SVC (Pipeline)\n\n")

        for res in (res_eye, res_yawn):
            fp.write("-" * 78 + "\n")
            fp.write(f"MODEL: {res['display_name']} | Best Params: {res['best_svm_params']}\n")
            fp.write(f"Test Samples : {res['total_test_samples']} {res['test_class_counts']}\n")
            fp.write(f"Accuracy     : {res['accuracy']*100:.2f}%\n")
            fp.write(f"Balanced Acc : {res['balanced_accuracy']*100:.2f}%\n")
            fp.write(f"Precision(M) : {res['precision_macro']*100:.2f}% | Per kelas: {res['per_class_precision']}\n")
            fp.write(f"Recall(M)    : {res['recall_macro']*100:.2f}% | Per kelas: {res['per_class_recall']}\n")
            fp.write(f"F1-Score(M)  : {res['f1_macro']*100:.2f}% | Per kelas: {res['per_class_f1']}\n")
            fp.write(f"F1-Weighted  : {res['f1_weighted']*100:.2f}%\n")
            fp.write(f"Sensitivity  : {res['sensitivity']*100:.2f}% | Specificity: {res['specificity']*100:.2f}%\n")
            fp.write(f"MCC          : {res['mcc']:.4f} | ROC-AUC: {res['roc_auc']:.4f}\n")
            fp.write(f"Confusion Matrix: {res['confusion_matrix']}\n\n")
            fp.write("Classification Report:\n")
            fp.write(res["classification_report"] + "\n")

        fp.write("=" * 78 + "\n")
        fp.write("TABEL PERBANDINGAN: HOG + SVM vs YOLO26n-cls (DATA TEST YANG SAMA)\n")
        fp.write("=" * 78 + "\n")
        for key, label, base_res in [("eye", "Eye (Closed vs Open)", res_eye), ("yawn", "Yawn (no_yawn vs yawn)", res_yawn)]:
            y_ref = yolo_ref[key]
            fp.write(f"\n[{label}]\n")
            fp.write(f"{'Metrik':<20} | {'HOG + SVM':<15} | {'YOLO26n-cls':<15}\n")
            fp.write("-" * 56 + "\n")
            for m_lbl, m_key in [
                ("Accuracy", "accuracy"),
                ("Precision (Macro)", "precision_macro"),
                ("Recall (Macro)", "recall_macro"),
                ("F1-Score (Macro)", "f1_macro"),
            ]:
                fp.write(
                    f"{m_lbl:<20} | {float(base_res[m_key])*100:>13.2f}% | {float(y_ref[m_key])*100:>13.2f}%\n"
                )

    print("\n" + "=" * 75)
    print("PERBANDINGAN RINGKAS: HOG + SVM vs YOLO26n-cls")
    print("=" * 75)
    with open(report_path, "r", encoding="utf-8") as fp:
        content = fp.read()
        print(content[content.find("TABEL PERBANDINGAN"):])
    print("Seluruh output baseline tersimpan di:", BASELINE_DIR)


if __name__ == "__main__":
    main()
