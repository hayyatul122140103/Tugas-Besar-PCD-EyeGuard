"""
Tahap 1: Audit Dataset, Stratified Split (70:20:10), Preprocessing PCD,
dan Visualisasi Hasil (sebelum vs sesudah CLAHE + letterbox padding).

Dataset asli di DATA_SET/ tidak diubah atau dihapus.
Hasil preprocessing disimpan terpisah ke:
- dataset_eye/  (Closed, Open)
- dataset_yawn/ (no_yawn, yawn)
"""

import hashlib
import os
import shutil
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

from utils import (
    AUDIT_DIR,
    EYE_CLASSES,
    EYE_DATASET_DIR,
    IMG_SIZE,
    RAW_DATASET_DIR,
    SEED,
    YAWN_CLASSES,
    YAWN_DATASET_DIR,
    apply_clahe,
    augment_image,
    load_yunet_detector,
    preprocess_eye_image,
    preprocess_yawn_image,
)

ALL_CLASSES = EYE_CLASSES + YAWN_CLASSES


def audit_raw_dataset() -> Dict[str, List[str]]:
    """Memeriksa struktur, jumlah, integritas, resolusi, dan duplikat dataset asli."""
    if not os.path.isdir(RAW_DATASET_DIR):
        raise FileNotFoundError(f"Folder dataset asli tidak ditemukan: {RAW_DATASET_DIR}")

    print("=" * 65)
    print("1. AUDIT DATASET ASLI (DATA_SET)")
    print("=" * 65)

    valid_files: Dict[str, List[str]] = {}
    hashes = defaultdict(list)
    bad_files: List[Tuple[str, str]] = []

    for cls in ALL_CLASSES:
        cls_dir = os.path.join(RAW_DATASET_DIR, cls)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {cls_dir}")

        files = sorted(
            f for f in os.listdir(cls_dir)
            if os.path.isfile(os.path.join(cls_dir, f))
        )
        valid_cls = []
        sizes = Counter()

        for fname in files:
            fpath = os.path.join(cls_dir, fname)
            with open(fpath, "rb") as fp:
                md5 = hashlib.md5(fp.read()).hexdigest()
            hashes[md5].append((cls, fname))

            img = cv2.imread(fpath)
            if img is None:
                bad_files.append((cls, fname))
                continue

            h, w = img.shape[:2]
            sizes[(w, h)] += 1
            valid_cls.append(fname)

        valid_files[cls] = valid_cls
        ws = [s[0] for s in sizes]
        hs = [s[1] for s in sizes]
        print(
            f"Kelas {cls:8s} | Valid: {len(valid_cls):4d} | Rusak: {len(files) - len(valid_cls)} "
            f"| W: {min(ws)}..{max(ws)} | H: {min(hs)}..{max(hs)}"
        )

    dups = {k: v for k, v in hashes.items() if len(v) > 1}
    print(f"Total gambar valid   : {sum(len(v) for v in valid_files.values())}")
    print(f"Total gambar rusak   : {len(bad_files)}")
    print(f"Duplikat hash exact  : {len(dups)}")
    print(
        "Catatan metadata     : Nama file tidak memuat ID subjek/sesi, "
        "sehingga pembagian menggunakan Stratified Random Split 70:20:10 (seed=42)."
    )
    return valid_files


def plot_distribution_and_samples(valid_files: Dict[str, List[str]]) -> None:
    """Menyimpan grafik distribusi kelas dan contoh gambar mentah tiap kelas."""
    os.makedirs(AUDIT_DIR, exist_ok=True)

    # Distribusi kelas
    counts = [len(valid_files[c]) for c in ALL_CLASSES]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(ALL_CLASSES, counts, color=["#4C72B0", "#55A868", "#C44E52", "#8172B3"])
    ax.set_title("Distribusi Jumlah Gambar per Kelas (DATA_SET Asli)")
    ax.set_ylabel("Jumlah Gambar")
    ax.set_ylim(0, max(counts) * 1.15)
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, cnt + 12, str(cnt), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(AUDIT_DIR, "class_distribution.png"), dpi=150)
    plt.close(fig)

    # Contoh gambar mentah (3 per kelas)
    fig, axes = plt.subplots(len(ALL_CLASSES), 3, figsize=(9, 10))
    for row, cls in enumerate(ALL_CLASSES):
        for col in range(3):
            fpath = os.path.join(RAW_DATASET_DIR, cls, valid_files[cls][col])
            img = cv2.imread(fpath)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[row, col].imshow(img_rgb)
            axes[row, col].set_title(f"{cls} ({img.shape[1]}x{img.shape[0]})", fontsize=9)
            axes[row, col].axis("off")
    plt.suptitle("Contoh Gambar Asli per Kelas", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(AUDIT_DIR, "raw_samples.png"), dpi=150)
    plt.close(fig)


def stratified_split_70_20_10(
    files: List[str],
    seed: int = SEED,
) -> Tuple[List[str], List[str], List[str]]:
    """Membagi daftar file menjadi 70% train, 20% val, 10% test."""
    train_files, temp_files = train_test_split(files, test_size=0.30, random_state=seed)
    val_files, test_files = train_test_split(temp_files, test_size=1.0 / 3.0, random_state=seed)
    return train_files, val_files, test_files


def prepare_eye_dataset(valid_files: Dict[str, List[str]]) -> None:
    """Menyiapkan dataset_eye/ (Closed, Open) tanpa crop wajah + augmentasi train."""
    if os.path.exists(EYE_DATASET_DIR):
        shutil.rmtree(EYE_DATASET_DIR)

    rng = np.random.default_rng(SEED)
    print("\n" + "=" * 65)
    print("2. MEMBANGUN DATASET MATA (dataset_eye)")
    print("=" * 65)

    for cls in EYE_CLASSES:
        train_f, val_f, test_f = stratified_split_70_20_10(valid_files[cls])
        splits = {"train": train_f, "val": val_f, "test": test_f}

        for split_name, file_list in splits.items():
            out_dir = os.path.join(EYE_DATASET_DIR, split_name, cls)
            os.makedirs(out_dir, exist_ok=True)
            saved = 0

            for fname in file_list:
                src = os.path.join(RAW_DATASET_DIR, cls, fname)
                img = cv2.imread(src)
                if img is None:
                    continue

                proc = preprocess_eye_image(img, target_size=IMG_SIZE)
                cv2.imwrite(os.path.join(out_dir, fname), proc)
                saved += 1

                if split_name == "train":
                    aug = augment_image(proc, rng)
                    cv2.imwrite(os.path.join(out_dir, f"aug_{fname}"), aug)
                    saved += 1

            print(f"[Eye] {cls:8s} | {split_name:5s}: {len(file_list):3d} asli -> {saved:4d} tersimpan")


def prepare_yawn_dataset(valid_files: Dict[str, List[str]]) -> List[str]:
    """Menyiapkan dataset_yawn/ (no_yawn, yawn) dengan crop wajah YuNet + catat kegagalan."""
    if os.path.exists(YAWN_DATASET_DIR):
        shutil.rmtree(YAWN_DATASET_DIR)

    face_detector = load_yunet_detector()
    rng = np.random.default_rng(SEED)
    yunet_failures: List[str] = []

    print("\n" + "=" * 65)
    print("3. MEMBANGUN DATASET MENGUAP (dataset_yawn - YuNet Face Crop)")
    print("=" * 65)

    for cls in YAWN_CLASSES:
        train_f, val_f, test_f = stratified_split_70_20_10(valid_files[cls])
        splits = {"train": train_f, "val": val_f, "test": test_f}

        for split_name, file_list in splits.items():
            out_dir = os.path.join(YAWN_DATASET_DIR, split_name, cls)
            os.makedirs(out_dir, exist_ok=True)
            saved = 0
            failed_in_split = 0

            for fname in file_list:
                src = os.path.join(RAW_DATASET_DIR, cls, fname)
                img = cv2.imread(src)
                if img is None:
                    continue

                proc, detected, _ = preprocess_yawn_image(
                    img, face_detector, target_size=IMG_SIZE, crop_face=True
                )
                if not detected:
                    failed_in_split += 1
                    yunet_failures.append(f"{split_name}/{cls}/{fname}")

                cv2.imwrite(os.path.join(out_dir, fname), proc)
                saved += 1

                if split_name == "train":
                    aug = augment_image(proc, rng)
                    cv2.imwrite(os.path.join(out_dir, f"aug_{fname}"), aug)
                    saved += 1

            print(
                f"[Yawn] {cls:8s} | {split_name:5s}: {len(file_list):3d} asli -> {saved:4d} tersimpan "
                f"| YuNet gagal: {failed_in_split}"
            )

    log_path = os.path.join(AUDIT_DIR, "face_detection_failed_log.txt")
    with open(log_path, "w", encoding="utf-8") as fp:
        fp.write(f"Total gambar gagal deteksi wajah YuNet: {len(yunet_failures)}\n")
        for item in yunet_failures:
            fp.write(f"{item}\n")

    print(f"Total YuNet gagal deteksi wajah: {len(yunet_failures)} (log: {log_path})")
    return yunet_failures


def visualize_clahe_comparison(valid_files: Dict[str, List[str]]) -> None:
    """Memvisualisasikan perbandingan gambar asli vs hasil CLAHE + letterbox padding."""
    face_detector = load_yunet_detector()

    # 1. Perbandingan Dataset Mata
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
    for row, cls in enumerate(EYE_CLASSES):
        fname = valid_files[cls][0]
        raw = cv2.imread(os.path.join(RAW_DATASET_DIR, cls, fname))
        clahe_only = apply_clahe(raw)
        final_proc = preprocess_eye_image(raw, target_size=IMG_SIZE)

        imgs = [raw, clahe_only, final_proc]
        titles = [f"Asli ({cls})", "Setelah CLAHE", f"CLAHE + Pad {IMG_SIZE}x{IMG_SIZE}"]
        for col, (im, title) in enumerate(zip(imgs, titles)):
            axes[row, col].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            axes[row, col].set_title(title, fontsize=9)
            axes[row, col].axis("off")

    plt.suptitle("Perbandingan Preprocessing Dataset Mata (Tanpa Crop Wajah)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(AUDIT_DIR, "clahe_comparison_eye.png"), dpi=150)
    plt.close(fig)

    # 2. Perbandingan Dataset Menguap
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
    for row, cls in enumerate(YAWN_CLASSES):
        fname = valid_files[cls][0]
        raw = cv2.imread(os.path.join(RAW_DATASET_DIR, cls, fname))
        clahe_full = apply_clahe(raw)
        final_proc, detected, _ = preprocess_yawn_image(raw, face_detector, target_size=IMG_SIZE, crop_face=True)

        imgs = [raw, clahe_full, final_proc]
        titles = [
            f"Asli ({cls})",
            "CLAHE (Full Frame)",
            f"Crop Wajah ({'OK' if detected else 'Fallback'}) + CLAHE + Pad",
        ]
        for col, (im, title) in enumerate(zip(imgs, titles)):
            axes[row, col].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            axes[row, col].set_title(title, fontsize=9)
            axes[row, col].axis("off")

    plt.suptitle("Perbandingan Preprocessing Dataset Menguap (Dengan Crop Wajah)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(AUDIT_DIR, "clahe_comparison_yawn.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    os.makedirs(AUDIT_DIR, exist_ok=True)
    valid_files = audit_raw_dataset()
    plot_distribution_and_samples(valid_files)
    prepare_eye_dataset(valid_files)
    prepare_yawn_dataset(valid_files)
    visualize_clahe_comparison(valid_files)
    print("\nTahap 1 selesai! Hasil visualisasi dan log audit tersimpan di:", AUDIT_DIR)


if __name__ == "__main__":
    main()
