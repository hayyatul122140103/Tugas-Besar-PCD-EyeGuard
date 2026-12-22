"""
Evaluasi Perbandingan Model Mata Lama (models/eye_best.pt) vs
Model Mata Baru dengan Random Brightness Augmentation (models/eye_brightness_best.pt)
pada:
1. Test set asli (dataset_eye/test/)
2. Salinan uji dengan 3 tingkat pencahayaan: Gelap (0.50), Normal (1.00), Terang (1.35)

Seluruh hasil disimpan di runs/brightness_evaluation/ termasuk brightness_report.txt.
"""

import csv
import os
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from utils import (
    BRIGHTNESS_EVAL_DIR,
    DEVICE,
    EYE_BRIGHTNESS_MODEL_PATH,
    EYE_CLASSES,
    EYE_DATASET_DIR,
    EYE_MODEL_PATH,
    IMG_SIZE,
    RAW_DATASET_DIR,
    adjust_brightness_hsv,
    ensure_yolo_config_dir,
    preprocess_eye_image,
)

ensure_yolo_config_dir()
from ultralytics import YOLO  # noqa: E402

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

LIGHTING_CONDITIONS = [
    ("gelap", "Gelap (0.50x)", 0.50),
    ("normal", "Normal (1.00x)", 1.00),
    ("terang", "Terang (1.35x)", 1.35),
]


def load_test_file_list() -> Tuple[List[str], List[int]]:
    """Membaca daftar file uji identik dari dataset_eye/test/."""
    test_dir = os.path.join(EYE_DATASET_DIR, "test")
    fnames: List[str] = []
    y_true: List[int] = []
    for idx, cls in enumerate(EYE_CLASSES):
        cls_dir = os.path.join(test_dir, cls)
        for f in sorted(os.listdir(cls_dir)):
            if f.lower().endswith(VALID_EXTS) and not f.startswith("aug_"):
                fnames.append(os.path.join(cls, f))
                y_true.append(idx)
    return fnames, y_true


def evaluate_on_images(
    model: YOLO,
    images_bgr: List[np.ndarray],
    y_true: List[int],
) -> Dict[str, object]:
    """Menjalankan prediksi pada daftar citra dan menghitung metrik lengkap."""
    model_names = {int(k): str(v) for k, v in model.names.items()}
    name_to_idx = {name: i for i, name in enumerate(EYE_CLASSES)}

    y_pred: List[int] = []
    for img in images_bgr:
        res = model.predict(img, imgsz=IMG_SIZE, device=DEVICE, verbose=False)[0]
        pred_cls = model_names[int(res.probs.top1)]
        y_pred.append(name_to_idx[pred_cls])

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(y_true, y_pred, target_names=EYE_CLASSES, digits=4, zero_division=0)

    # Hitung kesalahan Open diprediksi Closed (cm[1, 0])
    open_as_closed = int(cm[1, 0])

    return {
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1_score": round(f1, 6),
        "cm": cm,
        "open_as_closed": open_as_closed,
        "report": report,
    }


def save_cm_heatmap(cm: np.ndarray, title: str, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=EYE_CLASSES,
        yticklabels=EYE_CLASSES,
        ax=ax,
    )
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label Sebenarnya")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_lighting_comparison(rows: List[Dict[str, object]], save_path: str) -> None:
    """Membuat grafik perbandingan akurasi model lama vs baru pada tiap tingkat pencahayaan."""
    cond_keys = ["test_asli", "gelap", "normal", "terang"]
    cond_labels = ["Test Asli", "Gelap (0.50x)", "Normal (1.00x)", "Terang (1.35x)"]

    old_accs = [float(next(r for r in rows if r["model"] == "eye_best (Lama)" and r["condition"] == c)["accuracy"]) * 100.0 for c in cond_keys]
    new_accs = [float(next(r for r in rows if r["model"] == "eye_brightness_best (Baru)" and r["condition"] == c)["accuracy"]) * 100.0 for c in cond_keys]

    x = np.arange(len(cond_labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    b1 = ax.bar(x - w / 2, old_accs, w, label="Model Lama (eye_best.pt)", color="#DD8452")
    b2 = ax.bar(x + w / 2, new_accs, w, label="Model Baru (eye_brightness_best.pt)", color="#4C72B0")

    ax.set_title("Perbandingan Akurasi Model Mata pada Berbagai Tingkat Pencahayaan", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.2f}%", ha="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    if not os.path.isfile(EYE_MODEL_PATH):
        raise FileNotFoundError(f"Model lama tidak ditemukan: {EYE_MODEL_PATH}")
    if not os.path.isfile(EYE_BRIGHTNESS_MODEL_PATH):
        raise FileNotFoundError(
            f"Model baru tidak ditemukan: {EYE_BRIGHTNESS_MODEL_PATH}. "
            "Jalankan 'python train_eye_brightness.py' terlebih dahulu."
        )

    os.makedirs(BRIGHTNESS_EVAL_DIR, exist_ok=True)
    rel_paths, y_true = load_test_file_list()

    old_model = YOLO(EYE_MODEL_PATH)
    new_model = YOLO(EYE_BRIGHTNESS_MODEL_PATH)

    # Siapkan 4 set citra uji (Test Asli dari dataset_eye/test, + 3 kondisi brightness dari DATA_SET/)
    test_sets: List[Tuple[str, str, List[np.ndarray]]] = []

    orig_imgs = [cv2.imread(os.path.join(EYE_DATASET_DIR, "test", rp)) for rp in rel_paths]
    test_sets.append(("test_asli", "Test Set Asli (dataset_eye/test)", orig_imgs))

    raw_imgs = [cv2.imread(os.path.join(RAW_DATASET_DIR, rp)) for rp in rel_paths]
    for key, label, factor in LIGHTING_CONDITIONS:
        proc_imgs = [
            preprocess_eye_image(adjust_brightness_hsv(im, factor), target_size=IMG_SIZE)
            for im in raw_imgs
        ]
        test_sets.append((key, label, proc_imgs))

    summary_rows: List[Dict[str, object]] = []
    report_blocks: List[str] = []

    for cond_key, cond_label, imgs in test_sets:
        for m_label, m_obj, m_tag in [
            ("eye_best (Lama)", old_model, "old"),
            ("eye_brightness_best (Baru)", new_model, "new"),
        ]:
            res = evaluate_on_images(m_obj, imgs, y_true)
            summary_rows.append(
                {
                    "condition": cond_key,
                    "condition_label": cond_label,
                    "model": m_label,
                    "samples": len(y_true),
                    "accuracy": res["accuracy"],
                    "precision": res["precision"],
                    "recall": res["recall"],
                    "f1_score": res["f1_score"],
                    "open_predicted_as_closed": res["open_as_closed"],
                    "confusion_matrix": str(res["cm"].tolist()),
                }
            )
            save_cm_heatmap(
                res["cm"],
                f"CM {m_label} - {cond_label}",
                os.path.join(BRIGHTNESS_EVAL_DIR, f"cm_{m_tag}_{cond_key}.png"),
            )
            block = (
                f"[{cond_label}] {m_label}\n"
                f"  Accuracy={res['accuracy']*100:.2f}%, Precision={res['precision']*100:.2f}%, "
                f"Recall={res['recall']*100:.2f}%, F1={res['f1_score']*100:.2f}%\n"
                f"  Open salah diprediksi Closed: {res['open_as_closed']} / 73\n"
                f"  Confusion Matrix: {res['cm'].tolist()}\n"
                f"{res['report']}\n"
            )
            report_blocks.append(block)
            print(block)

    # Simpan CSV
    csv_path = os.path.join(BRIGHTNESS_EVAL_DIR, "brightness_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Simpan grafik perbandingan
    plot_lighting_comparison(summary_rows, os.path.join(BRIGHTNESS_EVAL_DIR, "brightness_comparison.png"))

    # Hitung kesimpulan objektif berdasarkan hasil aktual pada kondisi Gelap
    old_dark = next(r for r in summary_rows if r["model"] == "eye_best (Lama)" and r["condition"] == "gelap")
    new_dark = next(r for r in summary_rows if r["model"] == "eye_brightness_best (Baru)" and r["condition"] == "gelap")

    if int(new_dark["open_predicted_as_closed"]) < int(old_dark["open_predicted_as_closed"]):
        conclusion = (
            f"Random brightness augmentation berhasil menurunkan kesalahan mata Open diprediksi Closed "
            f"pada kondisi gelap dari {old_dark['open_predicted_as_closed']} menjadi {new_dark['open_predicted_as_closed']} sampel "
            f"(akurasi gelap: {float(old_dark['accuracy'])*100:.2f}% -> {float(new_dark['accuracy'])*100:.2f}%)."
        )
    elif float(new_dark["accuracy"]) > float(old_dark["accuracy"]):
        conclusion = (
            f"Model baru meningkatkan akurasi kondisi gelap dari {float(old_dark['accuracy'])*100:.2f}% "
            f"menjadi {float(new_dark['accuracy'])*100:.2f}%."
        )
    else:
        conclusion = (
            f"Pada simulasi gelap 0.50x, model lama ({float(old_dark['accuracy'])*100:.2f}%, "
            f"Open->Closed: {old_dark['open_predicted_as_closed']}) dan model baru ({float(new_dark['accuracy'])*100:.2f}%, "
            f"Open->Closed: {new_dark['open_predicted_as_closed']}) menunjukkan performa setara; "
            "perlu pengujian langsung di webcam pada kondisi kamar redup."
        )

    report_path = os.path.join(BRIGHTNESS_EVAL_DIR, "brightness_report.txt")
    with open(report_path, "w", encoding="utf-8") as fp:
        fp.write("LAPORAN EVALUASI RANDOM BRIGHTNESS AUGMENTATION (MODEL MATA)\n")
        fp.write("=" * 78 + "\n\n")
        fp.write("1. Perubahan Augmentasi:\n")
        fp.write("   - Menambahkan Random Brightness Augmentation pada kanal V (HSV) sebelum CLAHE\n")
        fp.write("     khusus pada split train (val & test tidak diberi augmentasi acak).\n")
        fp.write("   - Rentang brightness: Sangat gelap (0.40-0.60), Gelap (0.60-0.80),\n")
        fp.write("     Normal (0.80-1.20), Terang (1.20-1.50), seimbang pada Closed & Open.\n\n")
        fp.write("2. Konfigurasi Training:\n")
        fp.write("   - Model: yolo26n-cls.pt | imgsz=224 | epochs=20 | patience=5 | batch=4 | cpu | seed=42\n")
        fp.write(f"   - Bobot baru: {EYE_BRIGHTNESS_MODEL_PATH}\n\n")
        fp.write("3. Hasil Pengujian Per Kondisi Pencahayaan:\n")
        fp.write("-" * 78 + "\n")
        for blk in report_blocks:
            fp.write(blk + "\n")
        fp.write("=" * 78 + "\n")
        fp.write("4. Kesimpulan:\n")
        fp.write(f"   {conclusion}\n")

    print("Laporan lengkap tersimpan di:", report_path)


if __name__ == "__main__":
    main()
