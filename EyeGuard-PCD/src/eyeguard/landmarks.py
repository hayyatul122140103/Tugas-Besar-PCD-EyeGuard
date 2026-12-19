"""Tahap 2: deteksi wajah (Haar Cascade) + landmark mata (MediaPipe Face Mesh).

Catatan: modul ini membutuhkan `opencv-python` dan `mediapipe`. Mendukung API lama
(`mp.solutions.face_mesh`) dan API Tasks (`FaceLandmarker`, perlu berkas model .task).
"""
import os
import cv2
import numpy as np
from .features import ear_from_landmarks

# indeks Face Mesh: urutan p1 (sudut), p2, p3 (kelopak atas), p4 (sudut), p5, p6 (kelopak bawah)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]


def detect_face_haar(bgr, cascade=None):
    """Kembalikan bounding box wajah terbesar (x, y, w, h) atau None."""
    cascade = cascade or cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))


class FaceMeshBackend:
    def __init__(self, task_model_path=None):
        import mediapipe as mp
        self._mp = mp
        self.legacy = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
        if self.legacy:
            self.mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=1, refine_landmarks=False,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
        else:
            path = task_model_path or os.environ.get("FACE_LANDMARKER_MODEL")
            if not path or not os.path.exists(path):
                raise RuntimeError("MediaPipe versi ini memakai Tasks API: unduh face_landmarker.task "
                                   "dan beri path via --landmarker-model atau env FACE_LANDMARKER_MODEL.")
            vis = mp.tasks.vision
            opts = vis.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=path),
                running_mode=vis.RunningMode.IMAGE, num_faces=1)
            self.mesh = vis.FaceLandmarker.create_from_options(opts)

    def landmarks(self, bgr):
        """Kembalikan array (468, 2) koordinat piksel, atau None bila wajah tak terdeteksi."""
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.legacy:
            r = self.mesh.process(rgb)
            if not r.multi_face_landmarks:
                return None
            lm = r.multi_face_landmarks[0].landmark
        else:
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            r = self.mesh.detect(img)
            if not r.face_landmarks:
                return None
            lm = r.face_landmarks[0]
        return np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)


def eye_rois(bgr, pts, margin=0.35):
    """Potong ROI kedua mata dari landmark + hitung EAR kiri/kanan. -> list[(roi_bgr, ear, bbox)]"""
    out = []
    for idx in (RIGHT_EYE, LEFT_EYE):
        e = pts[idx]
        x0, y0 = e.min(0); x1, y1 = e.max(0)
        w, h = x1 - x0, y1 - y0
        pad_x, pad_y = margin * w, max(margin * w, 0.9 * h)
        x0, x1 = int(max(x0 - pad_x, 0)), int(min(x1 + pad_x, bgr.shape[1]))
        y0, y1 = int(max(y0 - pad_y, 0)), int(min(y1 + pad_y, bgr.shape[0]))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        out.append((bgr[y0:y1, x0:x1], ear_from_landmarks(e), (x0, y0, x1, y1)))
    return out
