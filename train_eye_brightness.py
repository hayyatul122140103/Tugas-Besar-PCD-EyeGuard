"""
Training Ulang Khusus Model Eye Classification dengan Random Brightness Augmentation
- Menggunakan split train/val/test yang identik dengan dataset_eye/ (tanpa data leakage).
- Augmentasi brightness acak (0.40-0.60, 0.60-0.80, 0.80-1.20, 1.20-1.50)
  diterapkan HANYA pada split train sebelum CLAHE + letterbox 224x224.
- Menyimpan model baru ke models/eye_brightness_best.pt (models/eye_best.pt tetap aman).
"""

import gc
import os
import shutil
import time
from typing import Dict, List

import cv2
import numpy as np

from utils import (
    BATCH_SIZE,
    BRIGHTNESS_BANDS,
    DEVICE,
    EPOCHS,
    EYE_BRIGHTNESS_DATASET_DIR,
    EYE_BRIGHTNESS_MODEL_PATH,
    EYE_CLASSES,
    EYE_DATASET_DIR,
    IMG_SIZE,
    MODEL_NAME,
    MODELS_DIR,
    PATIENCE,
    RAW_DATASET_DIR,
    RUNS_DIR,
    SEED,
    WORKERS,
    adjust_brightness_hsv,
    ensure_yolo_config_dir,
    preprocess_eye_image,
)

ensure_yolo_config_dir()
from ultralytics import YOLO  # noqa: E402

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def get_existing_eye_splits() -> Dict[str, Dict[str, List[str]]]:
    """Mengambil daftar file asli dari dataset_eye/ agar split 100% konsisten."""
    splits: Dict[str, Dict[str, List[str]]] = {}
    for split in ("train", "val", "test"):
        splits[split] = {}
        for cls in EYE_CLASSES:
            cls_dir = os.path.join(EYE_DATASET_DIR, split, cls)
            if not os.path.isdir(cls_dir):
                raise FileNotFoundError(f"Folder split tidak ditemukan: {cls_dir}")
            splits[split][cls] = sorted(
                f for f in os.listdir(cls_dir)
                if os.path.isfile(os.path.join(cls_dir, f))
                and f.lower().endswith(VALID_EXTS)
                and not f.startswith("aug_")
            )
    return splits


def apply_geom_augment(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rotasi ringan, kontras ringan, dan horizontal flip tanpa merusak detail mata."""
    out = img_bgr.copy()
    h, w = out.shape[:2]

    angle = float(rng.uniform(-10.0, 10.0))
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    out = cv2.warpAffine(
        out,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )

    alpha = float(rng.uniform(0.90, 1.10))
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=0)

    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    return out


def build_brightness_eye_dataset() -> None:
    """Membangun dataset_eye_brightness/ tanpa mengubah DATA_SET/ maupun dataset_eye/."""
    if os.path.exists(EYE_BRIGHTNESS_DATASET_DIR):
        shutil.rmtree(EYE_BRIGHTNESS_DATASET_DIR)

    splits = get_existing_eye_splits()
    rng = np.random.default_rng(SEED)

    print("=" * 70)
    print("MEMBANGUN DATASET MATA DENGAN RANDOM BRIGHTNESS AUGMENTATION")
    print("=" * 70)

    for cls in EYE_CLASSES:
        band_idx = 0
        for split_name in ("train", "val", "test"):
            out_dir = os.path.join(EYE_BRIGHTNESS_DATASET_DIR, split_name, cls)
            os.makedirs(out_dir, exist_ok=True)
            saved = 0

            for fname in splits[split_name][cls]:
                src = os.path.join(RAW_DATASET_DIR, cls, fname)
                raw = cv2.imread(src)
                if raw is None:
                    raise RuntimeError(f"Gagal membaca gambar asli: {src}")

                # Gambar standar (CLAHE + letterbox 224x224)
                proc = preprocess_eye_image(raw, target_size=IMG_SIZE)
                cv2.imwrite(os.path.join(out_dir, fname), proc)
                saved += 1

                # Random brightness augmentation HANYA pada split train
                if split_name == "train":
                    for rep in range(2):
                        band_name, low, high = BRIGHTNESS_BANDS[band_idx % len(BRIGHTNESS_BANDS)]
                        band_idx += 1
                        factor = float(rng.uniform(low, high))

                        bright_raw = adjust_brightness_hsv(raw, factor)
                        bright_proc = preprocess_eye_image(bright_raw, target_size=IMG_SIZE)
                        aug_img = apply_geom_augment(bright_proc, rng)
                        cv2.imwrite(os.path.join(out_dir, f"aug_{rep}_{band_name}_{fname}"), aug_img)
                        saved += 1

            print(f"[{cls:6s}] {split_name:5s}: {len(splits[split_name][cls]):3d} asli -> {saved:4d} tersimpan")


def train_eye_brightness_model() -> None:
    """Melatih ulang yolo26n-cls.pt pada dataset_eye_brightness/."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)

    batch_candidates = [BATCH_SIZE, 2] if BATCH_SIZE > 2 else [BATCH_SIZE]
    used_batch = batch_candidates[0]
    best_src = None
    start_time = time.time()

    print("\n" + "=" * 70)
    print("MEMULAI TRAINING MODEL EYE BRIGHTNESS (yolo26n-cls)")
    print("=" * 70)

    for idx, batch in enumerate(batch_candidates):
        used_batch = batch
        model = None
        try:
            model = YOLO(MODEL_NAME)
            model.train(
                data=EYE_BRIGHTNESS_DATASET_DIR,
                epochs=EPOCHS,
                imgsz=IMG_SIZE,
                batch=batch,
                workers=WORKERS,
                patience=PATIENCE,
                device=DEVICE,
                seed=SEED,
                project=RUNS_DIR,
                name="eye_brightness_cls",
                exist_ok=True,
                cache=False,
                erasing=0.0,
                verbose=True,
            )
            best_src = str(model.trainer.best)
            break
        except (MemoryError, RuntimeError) as exc:
            err_msg = str(exc).lower()
            is_oom = isinstance(exc, MemoryError) or "out of memory" in err_msg or "alloc" in err_msg
            if is_oom and idx + 1 < len(batch_candidates):
                print(f"[PERINGATAN] Memori tidak cukup pada batch={batch}, fallback ke batch={batch_candidates[idx + 1]}...")
                continue
            raise
        finally:
            if model is not None:
                del model
                model = None
            gc.collect()

    elapsed = time.time() - start_time
    if not best_src or not os.path.isfile(best_src):
        raise FileNotFoundError(f"Bobot terbaik tidak ditemukan: {best_src}")

    shutil.copy2(best_src, EYE_BRIGHTNESS_MODEL_PATH)
    print(f"\n[SELESAI] Training Eye Brightness ({elapsed:.1f}s, batch={used_batch})")
    print(f"Model baru tersimpan di: {EYE_BRIGHTNESS_MODEL_PATH}")
    print("Model lama tetap aman di: models/eye_best.pt")


if __name__ == "__main__":
    build_brightness_eye_dataset()
    train_eye_brightness_model()
