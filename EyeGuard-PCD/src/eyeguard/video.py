"""Pemrosesan frame -> status mata -> status kantuk (dipakai evaluate_video dan demo webcam)."""
import time
import numpy as np
from .landmarks import detect_face_haar, FaceMeshBackend, eye_rois
from .pipeline import predict_gray
from .temporal import DrowsinessMonitor


class FrameProcessor:
    def __init__(self, model, monitor=None, task_model_path=None, use_haar=True):
        import cv2
        self.model = model
        self.mesh = FaceMeshBackend(task_model_path)
        self.monitor = monitor or DrowsinessMonitor()
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.use_haar = use_haar

    def process(self, bgr):
        t = {}
        t0 = time.perf_counter()
        crop, ox, oy = bgr, 0, 0
        if self.use_haar:
            box = detect_face_haar(bgr, self.cascade)
            if box is not None:
                x, y, w, h = box
                m = int(0.15 * max(w, h))
                ox, oy = max(x - m, 0), max(y - m, 0)
                crop = bgr[oy:y + h + m, ox:x + w + m]
        t["deteksi_wajah_ms"] = 1000 * (time.perf_counter() - t0)
        t1 = time.perf_counter()
        pts = self.mesh.landmarks(crop)
        t["landmark_ms"] = 1000 * (time.perf_counter() - t1)
        if pts is None:
            return dict(valid=False, timing=t)
        rois = eye_rois(crop, pts)
        if not rois:
            return dict(valid=False, timing=t)
        t2 = time.perf_counter()
        closed_scores = [predict_gray(self.model, r)[1] for r, _, _ in rois]   # skor "tertutup"
        closed = float(np.mean(closed_scores)) > 0.0                             # rata-rata dua mata
        t["klasifikasi_ms"] = 1000 * (time.perf_counter() - t2)
        ear = float(np.mean([e for _, e, _ in rois]))
        status, perclos, dur = self.monitor.update(closed)
        boxes = [(b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy) for _, _, b in rois]
        return dict(valid=True, closed=closed, ear=ear, status=status, perclos=perclos,
                    closed_s=dur, boxes=boxes, timing=t)
