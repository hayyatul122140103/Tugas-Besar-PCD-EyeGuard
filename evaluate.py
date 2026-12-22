"""
Tahap 3 (Penyempurnaan Akademik): Evaluasi Lengkap Kedua Model YOLO26n-cls pada Data Testing
- Model 1 (eye_best.pt):  dataset_eye/test  (Closed vs Open)
- Model 2 (yawn_best.pt): dataset_yawn/test (no_yawn vs yawn)

Seluruh hasil disimpan ke runs/evaluation/:
- confusion_matrix_eye.png
- confusion_matrix_yawn.png
- metrics_comparison.png
- classification_report_eye.txt
- classification_report_yawn.txt
- metrics_summary.csv
- evaluation_summary.txt
- training_curves_eye.png & training_curves_yawn.png (jika results.csv tersedia)
"""

import csv
import os
from typing import Dict, List, Tuple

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

from utils import (
    DEVICE,
    EVAL_DIR,
    EYE_CLASSES,
    EYE_DATASET_DIR,
    EYE_MODEL_PATH,
    IMG_SIZE,
    RUNS_DIR,
    YAWN_CLASSES,
    YAWN_DATASET_DIR,
    YAWN_MODEL_PATH,
    ensure_yolo_config_dir,
)

ensure_yolo_config_dir()
from ultralytics import YOLO  # noqa: E402

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def collect_test_samples(
    test_dir: str,
    expected_classes: List[str],
) -> Tuple[List[str], List[int], Dict[str, int]]:
    """Memvalidasi struktur folder test dan mengumpulkan daftar file + label asli."""
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"Folder data testing tidak ditemukan: {test_dir}")

    file_paths: List[str] = []
    y_true: List[int] = []
    class_counts: Dict[str, int] = {}

    for idx, cls_name in enumerate(expected_classes):
        cls_dir = os.path.join(test_dir, cls_name)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"Folder kelas test tidak ditemukan: {cls_dir}")

        files = sorted(
            f for f in os.listdir(cls_dir)
            if os.path.isfile(os.path.join(cls_dir, f)) and f.lower().endswith(VALID_EXTS)
        )
        if len(files) == 0:
            raise RuntimeError(f"Tidak ada gambar valid pada folder test: {cls_dir}")

        class_counts[cls_name] = len(files)
        for fname in files:
            file_paths.append(os.path.join(cls_dir, fname))
            y_true.append(idx)

    return file_paths, y_true, class_counts


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    save_path: str,
) -> None:
    """Menyimpan visualisasi heatmap Confusion Matrix dengan jumlah dan persentase."""
    total = np.sum(cm)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        row_sum = np.sum(cm[i, :])
        for j in range(cm.shape[1]):
            pct = (cm[i, j] / row_sum * 100.0) if row_sum > 0 else 0.0
            annot[i, j] = f"{cm[i, j]}\n({pct:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        annot_kws={"size": 11, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"{title}\n(Total Data Test: {total})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Prediksi Model", fontsize=10, fontweight="bold")
    ax.set_ylabel("Label Sebenarnya", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_metrics_comparison(summaries: List[Dict[str, object]], save_path: str) -> None:
    """Membuat grafik batang perbandingan Accuracy, Precision, Recall, dan F1-Score."""
    metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    metric_labels = ["Accuracy", "Precision\n(Macro)", "Recall\n(Macro)", "F1-Score\n(Macro)"]

    eye_vals = [float(summaries[0][k]) * 100.0 for k in metric_keys]
    yawn_vals = [float(summaries[1][k]) * 100.0 for k in metric_keys]

    x = np.arange(len(metric_labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    bars1 = ax.bar(x - width / 2, eye_vals, width, label="Model Mata (eye_best.pt)", color="#4C72B0")
    bars2 = ax.bar(x + width / 2, yawn_vals, width, label="Model Menguap (yawn_best.pt)", color="#55A868")

    ax.set_ylabel("Skor (%)", fontsize=10, fontweight="bold")
    ax.set_title("Perbandingan Performa Kedua Model pada Data Test", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(90, 102)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.25,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_curves(results_csv: str, title_prefix: str, save_path: str) -> bool:
    """Membuat grafik training/validation loss & accuracy dari results.csv jika tersedia."""
    if not os.path.isfile(results_csv):
        return False

    epochs, train_loss, val_loss, top1_acc = [], [], [], []
    with open(results_csv, "r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            cleaned = {k.strip(): v.strip() for k, v in row.items() if k is not None}
            if "epoch" not in cleaned:
                continue
            epochs.append(int(float(cleaned["epoch"])))
            train_loss.append(float(cleaned.get("train/loss", 0.0)))
            val_loss.append(float(cleaned.get("val/loss", 0.0)))
            top1_acc.append(float(cleaned.get("metrics/accuracy_top1", 0.0)))

    if not epochs:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Val Loss")
    axes[0].set_title(f"{title_prefix} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, [a * 100.0 for a in top1_acc], marker="o", color="#2ca02c", label="Val Top-1 Acc (%)")
    axes[1].set_title(f"{title_prefix} - Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 105)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    return True


def evaluate_single_model(
    model_key: str,
    display_name: str,
    model_path: str,
    dataset_dir: str,
    expected_classes: List[str],
    positive_class: str,
) -> Dict[str, object]:
    """Mengevaluasi satu model YOLO Classification hanya pada split test."""
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")

    test_dir = os.path.join(dataset_dir, "test")
    file_paths, y_true, class_counts = collect_test_samples(test_dir, expected_classes)

    model = YOLO(model_path)
    model_names = {int(k): str(v) for k, v in model.names.items()}
    name_to_expected_idx = {name: i for i, name in enumerate(expected_classes)}
    name_to_model_idx = {name: idx for idx, name in model_names.items()}

    for cls_name in expected_classes:
        if cls_name not in name_to_model_idx:
            raise ValueError(
                f"Kelas '{cls_name}' tidak ditemukan pada model {model_path} (names={model_names})."
            )

    pos_expected_idx = name_to_expected_idx[positive_class]
    pos_model_idx = name_to_model_idx[positive_class]

    y_pred: List[int] = []
    y_pos_prob: List[float] = []

    for fpath in file_paths:
        res = model.predict(fpath, imgsz=IMG_SIZE, device=DEVICE, verbose=False)[0]
        pred_raw_idx = int(res.probs.top1)
        pred_cls_name = model_names[pred_raw_idx]
        y_pred.append(name_to_expected_idx[pred_cls_name])

        probs_vec = res.probs.data.detach().cpu().numpy()
        y_pos_prob.append(float(probs_vec[pos_model_idx]))

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)

    prec_per_class = precision_score(y_true, y_pred, average=None, labels=[0, 1], zero_division=0)
    rec_per_class = recall_score(y_true, y_pred, average=None, labels=[0, 1], zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, labels=[0, 1], zero_division=0)

    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    # Hitung Sensitivity & Specificity dengan positive_class sebagai kelas positif
    neg_expected_idx = 1 - pos_expected_idx
    tp = int(cm[pos_expected_idx, pos_expected_idx])
    fn = int(cm[pos_expected_idx, neg_expected_idx])
    fp = int(cm[neg_expected_idx, pos_expected_idx])
    tn = int(cm[neg_expected_idx, neg_expected_idx])

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    y_true_bin = [1 if y == pos_expected_idx else 0 for y in y_true]
    roc_auc = roc_auc_score(y_true_bin, y_pos_prob)

    report = classification_report(
        y_true,
        y_pred,
        target_names=expected_classes,
        digits=4,
        zero_division=0,
    )

    print("\n" + "=" * 75)
    print(f"HASIL EVALUASI DATA TEST: {display_name}")
    print(f"Model        : {model_path}")
    print(f"Folder Test  : {test_dir}")
    print(f"Jumlah Sampel: {len(y_true)} -> {class_counts}")
    print(f"Kelas Positif: '{positive_class}' (untuk Sensitivity, Specificity, ROC-AUC)")
    print("-" * 75)
    print(f"Accuracy          : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Balanced Accuracy : {bal_acc:.4f} ({bal_acc * 100:.2f}%)")
    print(f"Precision (Macro) : {prec_macro:.4f} ({prec_macro * 100:.2f}%)")
    print(f"Recall    (Macro) : {rec_macro:.4f} ({rec_macro * 100:.2f}%)")
    print(f"F1-Score  (Macro) : {f1_macro:.4f} ({f1_macro * 100:.2f}%)")
    print(f"F1-Score (Weight) : {f1_weighted:.4f} ({f1_weighted * 100:.2f}%)")
    print(f"Sensitivity (TPR) : {sensitivity:.4f} ({sensitivity * 100:.2f}%)")
    print(f"Specificity (TNR) : {specificity:.4f} ({specificity * 100:.2f}%)")
    print(f"MCC               : {mcc:.4f}")
    print(f"ROC-AUC           : {roc_auc:.4f}")
    print("\nMetrik per Kelas:")
    for i, cls_name in enumerate(expected_classes):
        print(
            f"  - {cls_name:8s}: Precision={prec_per_class[i]:.4f}, "
            f"Recall={rec_per_class[i]:.4f}, F1={f1_per_class[i]:.4f}"
        )
    print("\nConfusion Matrix (baris=label asli, kolom=prediksi):")
    print(f"Urutan Kelas: {expected_classes}")
    print(cm)
    print("\nClassification Report:")
    print(report)

    cm_path = os.path.join(EVAL_DIR, f"confusion_matrix_{model_key}.png")
    plot_confusion_matrix(
        cm,
        expected_classes,
        title=f"Confusion Matrix - {display_name}",
        save_path=cm_path,
    )

    report_path = os.path.join(EVAL_DIR, f"classification_report_{model_key}.txt")
    with open(report_path, "w", encoding="utf-8") as fp:
        fp.write(f"Model        : {model_path}\n")
        fp.write(f"Folder Test  : {test_dir}\n")
        fp.write(f"Jumlah Sampel: {len(y_true)} -> {class_counts}\n")
        fp.write(f"Kelas Positif: {positive_class}\n\n")
        fp.write(f"Accuracy          : {acc:.4f} ({acc * 100:.2f}%)\n")
        fp.write(f"Balanced Accuracy : {bal_acc:.4f} ({bal_acc * 100:.2f}%)\n")
        fp.write(f"Precision (Macro) : {prec_macro:.4f}\n")
        fp.write(f"Recall    (Macro) : {rec_macro:.4f}\n")
        fp.write(f"F1-Score  (Macro) : {f1_macro:.4f}\n")
        fp.write(f"F1-Score (Weight) : {f1_weighted:.4f}\n")
        fp.write(f"Sensitivity (TPR) : {sensitivity:.4f}\n")
        fp.write(f"Specificity (TNR) : {specificity:.4f}\n")
        fp.write(f"MCC               : {mcc:.4f}\n")
        fp.write(f"ROC-AUC           : {roc_auc:.4f}\n\n")
        fp.write(f"Confusion Matrix (Urutan: {expected_classes}):\n{cm}\n\n")
        fp.write("Classification Report:\n")
        fp.write(report)

    return {
        "model_key": model_key,
        "display_name": display_name,
        "positive_class": positive_class,
        "total_samples": len(y_true),
        "class_counts": str(class_counts),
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
    }


def main() -> None:
    os.makedirs(EVAL_DIR, exist_ok=True)

    eye_summary = evaluate_single_model(
        model_key="eye",
        display_name="Model Kondisi Mata (Closed vs Open)",
        model_path=EYE_MODEL_PATH,
        dataset_dir=EYE_DATASET_DIR,
        expected_classes=EYE_CLASSES,
        positive_class="Closed",
    )
    yawn_summary = evaluate_single_model(
        model_key="yawn",
        display_name="Model Kondisi Menguap (no_yawn vs yawn)",
        model_path=YAWN_MODEL_PATH,
        dataset_dir=YAWN_DATASET_DIR,
        expected_classes=YAWN_CLASSES,
        positive_class="yawn",
    )

    summaries = [eye_summary, yawn_summary]

    # Simpan CSV ringkasan metrik
    csv_path = os.path.join(EVAL_DIR, "metrics_summary.csv")
    fieldnames = list(summaries[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)

    # Simpan grafik perbandingan metrik
    comp_path = os.path.join(EVAL_DIR, "metrics_comparison.png")
    plot_metrics_comparison(summaries, comp_path)

    # Simpan tabel perbandingan performa dan ringkasan TXT
    txt_path = os.path.join(EVAL_DIR, "evaluation_summary.txt")
    with open(txt_path, "w", encoding="utf-8") as fp:
        fp.write("RINGKASAN EVALUASI DATA TEST KEDUA MODEL YOLO26n-cls\n")
        fp.write("=" * 75 + "\n\n")
        fp.write(
            f"{'Metrik':<22} | {'Model Mata (eye_best.pt)':<24} | {'Model Menguap (yawn_best.pt)':<26}\n"
        )
        fp.write("-" * 75 + "\n")
        rows = [
            ("Jumlah Data Test", "total_samples", False),
            ("Accuracy", "accuracy", True),
            ("Balanced Accuracy", "balanced_accuracy", True),
            ("Precision (Macro)", "precision_macro", True),
            ("Recall (Macro)", "recall_macro", True),
            ("F1-Score (Macro)", "f1_macro", True),
            ("F1-Score (Weighted)", "f1_weighted", True),
            ("Sensitivity (TPR)", "sensitivity", True),
            ("Specificity (TNR)", "specificity", True),
            ("MCC", "mcc", False),
            ("ROC-AUC", "roc_auc", False),
        ]
        for label, key, as_pct in rows:
            v1 = eye_summary[key]
            v2 = yawn_summary[key]
            s1 = f"{float(v1) * 100:.2f}%" if as_pct else f"{v1}"
            s2 = f"{float(v2) * 100:.2f}%" if as_pct else f"{v2}"
            fp.write(f"{label:<22} | {s1:<24} | {s2:<26}\n")
        fp.write("\n")

    # Plot kurva training jika results.csv tersedia
    eye_csv = os.path.join(RUNS_DIR, "eye_cls", "results.csv")
    yawn_csv = os.path.join(RUNS_DIR, "yawn_cls", "results.csv")
    plot_training_curves(eye_csv, "Model Mata (eye_cls)", os.path.join(EVAL_DIR, "training_curves_eye.png"))
    plot_training_curves(yawn_csv, "Model Menguap (yawn_cls)", os.path.join(EVAL_DIR, "training_curves_yawn.png"))

    print("\n" + "=" * 75)
    print("TABEL PERBANDINGAN PERFORMA (DATA TEST)")
    print("=" * 75)
    with open(txt_path, "r", encoding="utf-8") as fp:
        print(fp.read())
    print("Seluruh file evaluasi tersimpan di:", EVAL_DIR)


if __name__ == "__main__":
    main()
