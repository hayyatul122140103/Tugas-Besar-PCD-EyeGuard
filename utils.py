"""
Utilitas bersama untuk project Deteksi Kantuk (Pengolahan Citra Digital).
Menjamin konsistensi preprocessing antara tahap persiapan dataset, evaluasi, dan inferensi real-time.
"""

import os
from typing import Optional, Tuple

import cv2
import numpy as np

# =============================================================================
# Konfigurasi Path & Parameter Project
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATASET_DIR = os.path.join(BASE_DIR, "DATA_SET")
EYE_DATASET_DIR = os.path.join(BASE_DIR, "dataset_eye")
EYE_BRIGHTNESS_DATASET_DIR = os.path.join(BASE_DIR, "dataset_eye_brightness")
YAWN_DATASET_DIR = os.path.join(BASE_DIR, "dataset_yawn")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RUNS_DIR = os.path.join(BASE_DIR, "runs")
AUDIT_DIR = os.path.join(RUNS_DIR, "audit")
EVAL_DIR = os.path.join(RUNS_DIR, "evaluation")
BRIGHTNESS_EVAL_DIR = os.path.join(RUNS_DIR, "brightness_evaluation")

EYE_MODEL_PATH = os.path.join(MODELS_DIR, "eye_best.pt")
EYE_BRIGHTNESS_MODEL_PATH = os.path.join(MODELS_DIR, "eye_brightness_best.pt")
YAWN_MODEL_PATH = os.path.join(MODELS_DIR, "yawn_best.pt")
YUNET_MODEL_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")

EYE_CLASSES = ["Closed", "Open"]
YAWN_CLASSES = ["no_yawn", "yawn"]

# Konfigurasi Training (disesuaikan untuk CPU-only & RAM ~5.85 GB)
MODEL_NAME = "yolo26n-cls.pt"
IMG_SIZE = 224
BATCH_SIZE = 4
WORKERS = 0
EPOCHS = 20
PATIENCE = 5
DEVICE = "cpu"
SEED = 42


def ensure_yolo_config_dir() -> str:
    """Pastikan direktori konfigurasi Ultralytics berada di lokasi yang dapat ditulis."""
    yolo_cfg = os.path.join(BASE_DIR, ".yolo_config")
    os.makedirs(yolo_cfg, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", yolo_cfg)
    return yolo_cfg


# =============================================================================
# Loader Haar Cascade
# =============================================================================
def load_yunet_detector(
    score_threshold: float = 0.6,
    nms_threshold: float = 0.3,
) -> cv2.FaceDetectorYN:
    """Memuat model OpenCV YuNet DNN untuk deteksi wajah yang stabil pada CPU."""
    if not os.path.isfile(YUNET_MODEL_PATH):
        raise FileNotFoundError(
            f"Model YuNet tidak ditemukan: {YUNET_MODEL_PATH}. "
            "Pastikan face_detection_yunet_2023mar.onnx tersedia di folder models/."
        )
    return cv2.FaceDetectorYN.create(
        YUNET_MODEL_PATH,
        "",
        (640, 480),
        score_threshold=score_threshold,
        nms_threshold=nms_threshold,
        top_k=5000,
    )


def load_eye_cascade() -> cv2.CascadeClassifier:
    """Memuat Haar Cascade untuk deteksi mata."""
    path = cv2.data.haarcascades + "haarcascade_eye.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise RuntimeError(f"Gagal memuat Haar Cascade mata: {path}")
    return cascade


def load_eye_glasses_cascade() -> cv2.CascadeClassifier:
    """Memuat Haar Cascade alternatif untuk deteksi mata (termasuk berkacamata)."""
    path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise RuntimeError(f"Gagal memuat Haar Cascade mata alternatif: {path}")
    return cascade


# =============================================================================
# Fungsi Pengolahan Citra Digital (Konsisten Training & Inference)
# =============================================================================
def resize_with_padding(
    img: np.ndarray,
    target_size: int = IMG_SIZE,
    pad_color: Tuple[int, int, int] = (114, 114, 114),
) -> np.ndarray:
    """
    Mengubah ukuran citra ke (target_size x target_size) dengan mempertahankan
    rasio aspek menggunakan letterbox padding agar bentuk mata/wajah tidak terdistorsi.
    """
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Citra memiliki dimensi nol.")

    scale = min(target_size / w, target_size / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    pad_w = target_size - new_w
    pad_h = target_size - new_h
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=pad_color,
    )
    return padded


def apply_clahe(
    img_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Meningkatkan kontras lokal dan menstabilkan pencahayaan menggunakan CLAHE
    pada citra grayscale, lalu mengonversinya kembali ke 3-channel BGR agar
    kompatibel dengan input model pretrained YOLO Classification.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def detect_largest_face_yunet(
    img_bgr: np.ndarray,
    detector: cv2.FaceDetectorYN,
    margin_ratio: float = 0.12,
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]], bool, Optional[np.ndarray]]:
    """
    Mendeteksi wajah dengan skor tertinggi/terbesar menggunakan OpenCV YuNet.
    Menambahkan margin proporsional agar dagu saat menguap tidak terpotong.
    Mengembalikan (roi_bgr, bbox, detected, raw_face_row).
    """
    h_img, w_img = img_bgr.shape[:2]
    detector.setInputSize((w_img, h_img))
    _, faces = detector.detect(img_bgr)
    if faces is None or len(faces) == 0:
        return img_bgr, None, False, None

    best_face = max(faces, key=lambda f: float(f[2]) * float(f[3]))
    x, y, w, h = [float(v) for v in best_face[:4]]

    pad_x = w * margin_ratio
    pad_y = h * margin_ratio
    x1 = max(0, int(round(x - pad_x)))
    y1 = max(0, int(round(y - pad_y)))
    x2 = min(w_img, int(round(x + w + pad_x)))
    y2 = min(h_img, int(round(y + h + pad_y)))

    if x2 <= x1 or y2 <= y1:
        return img_bgr, None, False, None

    roi = img_bgr[y1:y2, x1:x2]
    return roi, (x1, y1, x2 - x1, y2 - y1), True, best_face


def preprocess_eye_image(
    img_bgr: np.ndarray,
    target_size: int = IMG_SIZE,
) -> np.ndarray:
    """
    Pipeline preprocessing untuk model mata (Closed vs Open).
    Tidak melakukan crop wajah karena input sudah berupa ROI mata.
    Normalisasi piksel [0, 255] -> [0.0, 1.0] dilakukan internal oleh Ultralytics YOLO.
    """
    enhanced = apply_clahe(img_bgr)
    return resize_with_padding(enhanced, target_size=target_size)


def preprocess_yawn_image(
    img_bgr: np.ndarray,
    face_detector: cv2.FaceDetectorYN,
    target_size: int = IMG_SIZE,
    crop_face: bool = True,
) -> Tuple[np.ndarray, bool, Optional[Tuple[int, int, int, int]]]:
    """
    Pipeline preprocessing untuk model menguap (no_yawn vs yawn).
    Jika crop_face=True, mendeteksi & memotong ROI wajah dengan YuNet terlebih dahulu.
    Normalisasi piksel [0, 255] -> [0.0, 1.0] dilakukan internal oleh Ultralytics YOLO.
    """
    if crop_face:
        roi, bbox, detected, _ = detect_largest_face_yunet(img_bgr, face_detector)
    else:
        roi, bbox, detected = img_bgr, None, True

    enhanced = apply_clahe(roi)
    processed = resize_with_padding(enhanced, target_size=target_size)
    return processed, detected, bbox


def augment_image(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Augmentasi ringan khusus split training:
    - Rotasi ringan (-10 s.d. +10 derajat)
    - Perubahan brightness & contrast ringan
    - Horizontal flip (p=0.5)
    """
    out = img_bgr.copy()
    h, w = out.shape[:2]

    # 1. Rotasi ringan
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

    # 2. Perubahan contrast (alpha) & brightness (beta) ringan
    alpha = float(rng.uniform(0.85, 1.15))
    beta = float(rng.uniform(-15.0, 15.0))
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    # 3. Horizontal flip
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)

    return out


BRIGHTNESS_BANDS = [
    ("sangat_gelap", 0.40, 0.60),
    ("gelap", 0.60, 0.80),
    ("normal", 0.80, 1.20),
    ("terang", 1.20, 1.50),
]


def adjust_brightness_hsv(img_bgr: np.ndarray, factor: float) -> np.ndarray:
    """
    Mengubah kecerahan citra pada kanal Value (V) ruang warna HSV
    sebelum CLAHE agar simulasi pencahayaan redup/terang tetap menjaga
    detail pupil, iris, dan kelopak mata tanpa distorsi warna.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * float(factor), 0.0, 255.0)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
