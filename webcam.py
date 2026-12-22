"""
Tahap 4 (Pengembangan): Deteksi Kantuk Real-Time dengan Multi-Level Warning System
Arsitektur:
1. Capture frame real-time dari webcam (OpenCV).
2. Deteksi wajah & landmark mata menggunakan OpenCV YuNet.
3. ROI wajah -> preprocessing (CLAHE + letterbox 224x224) -> yawn_best.pt.
4. ROI mata kiri & kanan (dari landmark YuNet) -> preprocessing -> eye_best.pt.
5. Multi-Level Warning System (NORMAL, WARNING_1, WARNING_2, WARNING_3)
   berbasis time.monotonic(), rolling window 60 detik, TTS offline async,
   serta simulasi kontak darurat dengan konfirmasi pengguna.

Tekan tombol 'Q' untuk keluar dari program.
"""

import argparse
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils import (
    DEVICE,
    EYE_BRIGHTNESS_MODEL_PATH,
    EYE_MODEL_PATH,
    IMG_SIZE,
    YAWN_MODEL_PATH,
    YUNET_MODEL_PATH,
    apply_clahe,
    detect_largest_face_yunet,
    ensure_yolo_config_dir,
    load_yunet_detector,
    preprocess_eye_image,
    resize_with_padding,
)
from warning_system import (
    DrowsinessWarningManager,
    WarningConfig,
    WarningLevel,
)

ensure_yolo_config_dir()
from ultralytics import YOLO  # noqa: E402

# =============================================================================
# Konfigurasi Deteksi & Tampilan Webcam
# =============================================================================
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
SIDEBAR_WIDTH = 360
FOOTER_HEIGHT = 40
WINDOW_NAME = "Deteksi Kantuk - YOLO26 Multi-Level Warning"

EYE_CONF_THRESHOLD = 0.55
YAWN_CONF_THRESHOLD = 0.60
MIN_EYE_ROI_SIZE = 16


def extract_eye_roi_from_landmark(
    frame_bgr: np.ndarray,
    eye_xy: Tuple[float, float],
    half_size: int,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """Mengekstrak ROI persegi di sekitar koordinat landmark mata YuNet."""
    h_img, w_img = frame_bgr.shape[:2]
    cx, cy = int(round(eye_xy[0])), int(round(eye_xy[1]))

    x1 = max(0, cx - half_size)
    y1 = max(0, cy - half_size)
    x2 = min(w_img, cx + half_size)
    y2 = min(h_img, cy + half_size)

    if (x2 - x1) < MIN_EYE_ROI_SIZE or (y2 - y1) < MIN_EYE_ROI_SIZE:
        return None, None

    return frame_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)


def classify_single_image(
    model: YOLO,
    model_names: Dict[int, str],
    img_bgr: np.ndarray,
) -> Tuple[str, float]:
    """Menjalankan inferensi klasifikasi 1 citra dan membaca label dari model.names."""
    res = model.predict(img_bgr, imgsz=IMG_SIZE, device=DEVICE, verbose=False)[0]
    top_idx = int(res.probs.top1)
    conf = float(res.probs.top1conf)
    return model_names[top_idx], conf


def validate_required_files(eye_model_path: str) -> None:
    """Memastikan seluruh model yang dibutuhkan tersedia sebelum membuka webcam."""
    for desc, path in [
        ("Model Mata", eye_model_path),
        ("Model Menguap", YAWN_MODEL_PATH),
        ("Model YuNet", YUNET_MODEL_PATH),
    ]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{desc} tidak ditemukan: {path}")


class ButtonArea:
    """Representasi area tombol interaktif pada OpenCV canvas."""

    def __init__(self, action_id: str, label: str, rect: Tuple[int, int, int, int], color: Tuple[int, int, int]) -> None:
        self.action_id = action_id
        self.label = label
        self.rect = rect  # (x1, y1, x2, y2)
        self.color = color

    def contains(self, x: int, y: int) -> bool:
        x1, y1, x2, y2 = self.rect
        return x1 <= x <= x2 and y1 <= y <= y2


def draw_button(canvas: np.ndarray, btn: ButtonArea) -> None:
    x1, y1, x2, y2 = btn.rect
    cv2.rectangle(canvas, (x1, y1), (x2, y2), btn.color, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (240, 240, 240), 1)
    cv2.putText(
        canvas,
        btn.label,
        (x1 + 10, y1 + int((y2 - y1) * 0.65)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
    )


def draw_wrapped_text(
    canvas: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    max_chars: int,
    font_scale: float,
    color: Tuple[int, int, int],
    thickness: int = 1,
    line_gap: int = 18,
) -> int:
    """Menulis teks terbungkus agar tetap rapi di dalam panel samping."""
    words = text.split()
    lines: List[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + 1 <= max_chars:
            cur = f"{cur} {w}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)

    x, y = pos
    for line in lines:
        cv2.putText(canvas, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
        y += line_gap
    return y


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deteksi Kantuk Real-Time YOLO26")
    parser.add_argument(
        "--eye-model",
        choices=["new", "old", "auto"],
        default="auto",
        help="Pilih model mata: 'new' (eye_brightness_best.pt), 'old' (eye_best.pt), atau 'auto'",
    )
    return parser.parse_args()


def resolve_eye_model_path(choice: str) -> str:
    if choice == "old":
        return EYE_MODEL_PATH
    if choice == "new":
        return EYE_BRIGHTNESS_MODEL_PATH
    if os.path.isfile(EYE_BRIGHTNESS_MODEL_PATH):
        return EYE_BRIGHTNESS_MODEL_PATH
    return EYE_MODEL_PATH


def main() -> None:
    args = parse_args()
    selected_eye_path = resolve_eye_model_path(args.eye_model)
    validate_required_files(selected_eye_path)
    active_eye_name = os.path.basename(selected_eye_path)

    print("Memuat model YuNet, Eye Classifier, dan Yawn Classifier...")
    print(f"Model Mata aktif: {selected_eye_path}")
    face_detector = load_yunet_detector(score_threshold=0.6, nms_threshold=0.3)
    eye_model = YOLO(selected_eye_path)
    yawn_model = YOLO(YAWN_MODEL_PATH)

    eye_names = {int(k): str(v) for k, v in eye_model.names.items()}
    yawn_names = {int(k): str(v) for k, v in yawn_model.names.items()}
    print(f"Kelas Eye Model : {eye_names}")
    print(f"Kelas Yawn Model: {yawn_names}")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka webcam pada indeks {CAMERA_INDEX}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    manager = DrowsinessWarningManager(WarningConfig())
    active_buttons: List[ButtonArea] = []

    def handle_action(action_id: str) -> None:
        if action_id == "CALL":
            manager.contact.request_call_confirmation()
        elif action_id == "CANCEL":
            manager.contact.cancel_action()
        elif action_id == "SAFE_STOP":
            manager.contact.request_reset_confirmation()
        elif action_id == "CONFIRM_YES":
            if manager.contact.pending_action == "CALL":
                manager.contact.confirm_call_simulation()
            elif manager.contact.pending_action == "RESET":
                manager.confirm_safe_stop_reset()

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            for btn in active_buttons:
                if btn.contains(x, y):
                    handle_action(btn.action_id)
                    break

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    prev_fps_time = time.monotonic()
    fps = 0.0
    print("Webcam aktif. Tekan tombol 'Q' untuk keluar.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[PERINGATAN] Gagal membaca frame dari webcam.")
                break

            if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

            now = time.monotonic()
            dt = now - prev_fps_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            prev_fps_time = now

            cam_view = frame.copy()
            face_roi, face_bbox, face_detected, face_row = detect_largest_face_yunet(
                frame, face_detector, margin_ratio=0.12
            )

            yawn_label = "Tidak terdeteksi"
            yawn_conf = 0.0
            left_eye_label = "Tidak terdeteksi"
            left_eye_conf = 0.0
            right_eye_label = "Tidak terdeteksi"
            right_eye_conf = 0.0

            both_eyes_closed = False
            any_eye_detected = False

            if face_detected and face_bbox is not None and face_row is not None:
                fx, fy, fw, fh = face_bbox
                cv2.rectangle(cam_view, (fx, fy), (fx + fw, fy + fh), (255, 200, 0), 2)

                yawn_proc = resize_with_padding(apply_clahe(face_roi), target_size=IMG_SIZE)
                yawn_label, yawn_conf = classify_single_image(yawn_model, yawn_names, yawn_proc)

                raw_face_w = float(face_row[2])
                eye_half = max(MIN_EYE_ROI_SIZE, int(round(0.17 * raw_face_w)))

                r_eye_roi, r_eye_box = extract_eye_roi_from_landmark(
                    frame, (float(face_row[4]), float(face_row[5])), eye_half
                )
                l_eye_roi, l_eye_box = extract_eye_roi_from_landmark(
                    frame, (float(face_row[6]), float(face_row[7])), eye_half
                )

                eye_inputs, eye_keys = [], []
                if r_eye_roi is not None:
                    eye_inputs.append(preprocess_eye_image(r_eye_roi, target_size=IMG_SIZE))
                    eye_keys.append("right")
                if l_eye_roi is not None:
                    eye_inputs.append(preprocess_eye_image(l_eye_roi, target_size=IMG_SIZE))
                    eye_keys.append("left")

                if eye_inputs:
                    any_eye_detected = True
                    eye_results = eye_model.predict(
                        eye_inputs, imgsz=IMG_SIZE, device=DEVICE, verbose=False
                    )
                    for key, res in zip(eye_keys, eye_results):
                        lbl = eye_names[int(res.probs.top1)]
                        cnf = float(res.probs.top1conf)
                        if key == "right":
                            right_eye_label, right_eye_conf = lbl, cnf
                        else:
                            left_eye_label, left_eye_conf = lbl, cnf

                for box, lbl in [(r_eye_box, right_eye_label), (l_eye_box, left_eye_label)]:
                    if box is not None:
                        color = (0, 0, 255) if lbl == "Closed" else (0, 255, 0)
                        cv2.rectangle(cam_view, (box[0], box[1]), (box[2], box[3]), color, 2)

                detected_states = []
                if right_eye_label != "Tidak terdeteksi" and right_eye_conf >= EYE_CONF_THRESHOLD:
                    detected_states.append(right_eye_label == "Closed")
                if left_eye_label != "Tidak terdeteksi" and left_eye_conf >= EYE_CONF_THRESHOLD:
                    detected_states.append(left_eye_label == "Closed")
                if detected_states:
                    both_eyes_closed = all(detected_states)

            is_yawning = (
                face_detected
                and yawn_label == "yawn"
                and yawn_conf >= YAWN_CONF_THRESHOLD
            )

            level = manager.update(
                now=now,
                face_detected=face_detected,
                any_eye_detected=any_eye_detected,
                both_eyes_closed=both_eyes_closed,
                is_yawning=is_yawning,
            )
            level_color = manager.get_level_color_bgr()

            # Bangun canvas gabungan (Kamera di kiri, Panel Status & Warning di kanan)
            canvas_h = FRAME_HEIGHT + FOOTER_HEIGHT
            canvas_w = FRAME_WIDTH + SIDEBAR_WIDTH
            canvas = np.full((canvas_h, canvas_w, 3), (24, 24, 24), dtype=np.uint8)
            canvas[0:FRAME_HEIGHT, 0:FRAME_WIDTH] = cam_view

            # Panel kanan (tidak menutupi wajah/mata)
            sx = FRAME_WIDTH + 14
            cv2.rectangle(canvas, (FRAME_WIDTH, 0), (canvas_w - 1, FRAME_HEIGHT), level_color, 2)

            cv2.putText(canvas, f"LEVEL: {level.value}", (sx, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.78, level_color, 2)
            cv2.line(canvas, (sx, 46), (canvas_w - 14, 46), (70, 70, 70), 1)

            r_txt = f"{right_eye_label} ({right_eye_conf:.0%})" if right_eye_label != "Tidak terdeteksi" else "Tidak terdeteksi"
            l_txt = f"{left_eye_label} ({left_eye_conf:.0%})" if left_eye_label != "Tidak terdeteksi" else "Tidak terdeteksi"
            y_txt = f"{yawn_label} ({yawn_conf:.0%})" if face_detected else "Wajah tdk terdeteksi"

            cv2.putText(canvas, f"Mata Kanan : {r_txt}", (sx, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1)
            cv2.putText(canvas, f"Mata Kiri  : {l_txt}", (sx, 93), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1)
            cv2.putText(canvas, f"Menguap    : {y_txt}", (sx, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1)
            cv2.putText(
                canvas,
                f"Durasi Tutup: {manager.closed_duration:.1f}s | Menguap(60s): {manager.yawn_count_60s}x",
                (sx, 142),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (210, 210, 210),
                1,
            )
            cv2.putText(
                canvas,
                f"Model Mata: {active_eye_name}",
                (sx, 165),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (190, 220, 255),
                1,
            )
            cv2.putText(
                canvas,
                f"Kontak Darurat: {manager.cfg.contact_number}",
                (sx, 184),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (190, 220, 255),
                1,
            )
            cv2.line(canvas, (sx, 194), (canvas_w - 14, 194), (70, 70, 70), 1)

            # Area Peringatan Bertingkat pada Panel Kanan
            active_buttons = []
            cur_y = 216
            if level == WarningLevel.NORMAL:
                cv2.putText(canvas, "STATUS: NORMAL", (sx, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.68, level_color, 2)
                draw_wrapped_text(
                    canvas,
                    "Pengemudi dalam kondisi terjaga. Tetap fokus berkendara.",
                    (sx, cur_y + 26),
                    36,
                    0.46,
                    (200, 200, 200),
                )
            elif level == WarningLevel.WARNING_1:
                cv2.putText(canvas, "PERINGATAN 1", (sx, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, level_color, 2)
                cv2.putText(canvas, "KAMU MENGANTUK!", (sx, cur_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.66, level_color, 2)
                cur_y = draw_wrapped_text(
                    canvas,
                    "Harap tetap waspada dan perhatikan kondisi berkendara.",
                    (sx, cur_y + 54),
                    36,
                    0.48,
                    (255, 255, 255),
                )
                if manager.reason:
                    draw_wrapped_text(canvas, f"Alasan: {manager.reason}", (sx, cur_y + 6), 36, 0.43, (210, 210, 210))

            elif level == WarningLevel.WARNING_2:
                cv2.putText(canvas, "PERINGATAN 2", (sx, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, level_color, 2)
                cv2.putText(canvas, "KAMU LELAH!", (sx, cur_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.66, level_color, 2)
                cur_y = draw_wrapped_text(
                    canvas,
                    "Harap tepikan mobil di tempat yang aman.",
                    (sx, cur_y + 54),
                    36,
                    0.48,
                    (255, 255, 255),
                )
                cur_y = draw_wrapped_text(
                    canvas,
                    f"Alasan: {manager.reason}",
                    (sx, cur_y + 6),
                    36,
                    0.44,
                    (0, 200, 255),
                )
                if manager.tts.is_speaking:
                    cv2.putText(canvas, "[TTS] Memutar peringatan suara...", (sx, cur_y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 255, 180), 1)
                elif manager.tts.last_error:
                    draw_wrapped_text(canvas, manager.tts.last_error, (sx, cur_y + 10), 36, 0.42, (120, 120, 255))

            elif level == WarningLevel.WARNING_3:
                cv2.putText(canvas, "PERINGATAN 3", (sx, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, level_color, 2)
                cv2.putText(canvas, "KONDISI BERBAHAYA!", (sx, cur_y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, level_color, 2)
                cur_y = draw_wrapped_text(
                    canvas,
                    "Pengemudi terdeteksi mengalami kantuk berulang kali. Segera hentikan kendaraan di tempat yang aman.",
                    (sx, cur_y + 48),
                    38,
                    0.44,
                    (255, 255, 255),
                    line_gap=16,
                )
                cv2.putText(
                    canvas,
                    f"Kontak: {manager.cfg.contact_number}",
                    (sx, cur_y + 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (120, 220, 255),
                    1,
                )

                btn_y = cur_y + 20
                if manager.contact.pending_action is None:
                    b1 = ButtonArea("CALL", "[1] HUBUNGI KONTAK", (sx, btn_y, canvas_w - 16, btn_y + 28), (0, 110, 200))
                    b2 = ButtonArea("CANCEL", "[2] BATALKAN", (sx, btn_y + 34, canvas_w - 16, btn_y + 62), (90, 90, 90))
                    b3 = ButtonArea("SAFE_STOP", "[3] SAYA SUDAH BERHENTI DENGAN AMAN", (sx, btn_y + 68, canvas_w - 16, btn_y + 96), (0, 140, 60))
                    active_buttons = [b1, b2, b3]
                else:
                    draw_wrapped_text(canvas, manager.contact.status_message, (sx, btn_y + 12), 38, 0.45, (0, 230, 255))
                    b_yes = ButtonArea("CONFIRM_YES", "[Y] YA, KONFIRMASI", (sx, btn_y + 38, sx + 160, btn_y + 66), (0, 150, 60))
                    b_no = ButtonArea("CANCEL", "[N] BATALKAN", (sx + 170, btn_y + 38, canvas_w - 16, btn_y + 66), (80, 80, 180))
                    active_buttons = [b_yes, b_no]

                for btn in active_buttons:
                    draw_button(canvas, btn)

                if manager.contact.pending_action is None and manager.contact.status_message:
                    draw_wrapped_text(
                        canvas,
                        manager.contact.status_message,
                        (sx, btn_y + 112),
                        38,
                        0.43,
                        (140, 255, 140),
                    )

            # Footer bar di bawah kamera (FPS & tombol keluar)
            cv2.rectangle(canvas, (0, FRAME_HEIGHT), (canvas_w, canvas_h), (18, 18, 18), -1)
            cv2.putText(
                canvas,
                f"FPS: {fps:.1f} | Tekan 'Q' untuk keluar | Klik tombol pada panel kanan saat Warning 3",
                (14, FRAME_HEIGHT + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (190, 190, 190),
                1,
            )

            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if level == WarningLevel.WARNING_3:
                if manager.contact.pending_action is None:
                    if key == ord("1"):
                        handle_action("CALL")
                    elif key == ord("2"):
                        handle_action("CANCEL")
                    elif key == ord("3"):
                        handle_action("SAFE_STOP")
                else:
                    if key in (ord("y"), ord("Y")):
                        handle_action("CONFIRM_YES")
                    elif key in (ord("n"), ord("N")):
                        handle_action("CANCEL")
    finally:
        manager.tts.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
