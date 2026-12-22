"""
Tahap 2: Training Kedua Model YOLO26 Nano Classification Secara Berurutan
- Model 1 (eye_cls):  dataset_eye  (Closed vs Open)  -> models/eye_best.pt
- Model 2 (yawn_cls): dataset_yawn (no_yawn vs yawn) -> models/yawn_best.pt

Kedua model dilatih berurutan (tidak bersamaan) untuk menjaga penggunaan RAM.
Jika batch=8 mengalami kekurangan memori, otomatis fallback ke batch=4.
"""

import ctypes
import gc
import os
import shutil
import time
from typing import Dict, Tuple

from utils import (
    BATCH_SIZE,
    DEVICE,
    EPOCHS,
    EYE_DATASET_DIR,
    EYE_MODEL_PATH,
    IMG_SIZE,
    MODEL_NAME,
    MODELS_DIR,
    PATIENCE,
    RUNS_DIR,
    SEED,
    WORKERS,
    YAWN_DATASET_DIR,
    YAWN_MODEL_PATH,
    ensure_yolo_config_dir,
)

ensure_yolo_config_dir()
from ultralytics import YOLO  # noqa: E402


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_ram_info_gb() -> Tuple[float, float, int]:
    """Mengembalikan (used_gb, total_gb, percent_used) RAM sistem saat ini."""
    stat = _MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(stat)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    total_gb = stat.ullTotalPhys / (1024 ** 3)
    avail_gb = stat.ullAvailPhys / (1024 ** 3)
    used_gb = total_gb - avail_gb
    return round(used_gb, 2), round(total_gb, 2), int(stat.dwMemoryLoad)


def train_single_model(
    task_name: str,
    data_dir: str,
    output_model_path: str,
) -> Dict[str, object]:
    """Melatih satu model YOLO26n-cls dengan fallback batch size 8 -> 4."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset tidak ditemukan: {data_dir}. Jalankan Awal.py terlebih dahulu.")

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)

    used_before, total_ram, pct_before = get_ram_info_gb()
    print("\n" + "=" * 70)
    print(f"MEMULAI TRAINING: {task_name}")
    print(f"Dataset : {data_dir}")
    print(f"Output  : {os.path.join(RUNS_DIR, task_name)}")
    print(f"RAM Awal: {used_before:.2f} / {total_ram:.2f} GB ({pct_before}%)")
    print("=" * 70)

    batch_candidates = [BATCH_SIZE, 2] if BATCH_SIZE > 2 else [BATCH_SIZE]
    used_batch = batch_candidates[0]
    start_time = time.time()
    best_src = None
    save_dir = os.path.join(RUNS_DIR, task_name)

    for idx, batch in enumerate(batch_candidates):
        used_batch = batch
        model = None
        try:
            model = YOLO(MODEL_NAME)
            model.train(
                data=data_dir,
                epochs=EPOCHS,
                imgsz=IMG_SIZE,
                batch=batch,
                workers=WORKERS,
                patience=PATIENCE,
                device=DEVICE,
                seed=SEED,
                project=RUNS_DIR,
                name=task_name,
                exist_ok=True,
                cache=False,
                erasing=0.0,
                verbose=True,
            )
            save_dir = str(model.trainer.save_dir)
            best_src = str(model.trainer.best)
            break
        except (MemoryError, RuntimeError) as exc:
            err_msg = str(exc).lower()
            is_oom = isinstance(exc, MemoryError) or "out of memory" in err_msg or "alloc" in err_msg
            if is_oom and idx + 1 < len(batch_candidates):
                print(f"[PERINGATAN] Memori tidak cukup pada batch={batch}. Fallback ke batch={batch_candidates[idx + 1]}...")
                continue
            raise
        finally:
            if model is not None:
                del model
                model = None
            gc.collect()

    elapsed = time.time() - start_time
    used_after, _, pct_after = get_ram_info_gb()

    if not best_src or not os.path.isfile(best_src):
        raise FileNotFoundError(f"Bobot terbaik tidak ditemukan setelah training: {best_src}")

    shutil.copy2(best_src, output_model_path)
    print(f"\n[SELESAI] {task_name}")
    print(f"Waktu Training : {elapsed:.1f} detik ({elapsed / 60:.2f} menit)")
    print(f"Batch Terpakai : {used_batch}")
    print(f"RAM Akhir      : {used_after:.2f} / {total_ram:.2f} GB ({pct_after}%)")
    print(f"Best Model     : {output_model_path}")

    return {
        "task_name": task_name,
        "elapsed_sec": round(elapsed, 2),
        "batch_used": used_batch,
        "ram_before_gb": used_before,
        "ram_after_gb": used_after,
        "total_ram_gb": total_ram,
        "save_dir": save_dir,
        "best_model": output_model_path,
    }


def main() -> None:
    summary_eye = train_single_model(
        task_name="eye_cls",
        data_dir=EYE_DATASET_DIR,
        output_model_path=EYE_MODEL_PATH,
    )
    gc.collect()

    summary_yawn = train_single_model(
        task_name="yawn_cls",
        data_dir=YAWN_DATASET_DIR,
        output_model_path=YAWN_MODEL_PATH,
    )
    gc.collect()

    summary_path = os.path.join(RUNS_DIR, "training_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as fp:
        for s in (summary_eye, summary_yawn):
            fp.write(f"=== {s['task_name']} ===\n")
            for k, v in s.items():
                fp.write(f"{k}: {v}\n")
            fp.write("\n")

    print("\n" + "=" * 70)
    print("RINGKASAN TRAINING KEDUA MODEL SELESAI")
    print(f"Model Mata   : {EYE_MODEL_PATH} ({summary_eye['elapsed_sec']}s)")
    print(f"Model Menguap: {YAWN_MODEL_PATH} ({summary_yawn['elapsed_sec']}s)")
    print(f"Log ringkasan: {summary_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
