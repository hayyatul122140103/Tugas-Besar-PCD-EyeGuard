"""Tahap 6: analisis temporal PERCLOS + durasi penutupan + state machine 3 status."""
from collections import deque
from .config import TemporalConfig

NORMAL, DROWSY, CRITICAL = "Normal", "Mengantuk", "Kritis"


def perclos(closed_flags):
    """Persamaan (2): jumlah frame mata tertutup / total frame (nilai 0..1)."""
    closed_flags = list(closed_flags)
    return sum(closed_flags) / len(closed_flags) if closed_flags else 0.0


class DrowsinessMonitor:
    """Memproses status mata per frame (True = tertutup) dan menghasilkan status kantuk."""
    def __init__(self, cfg: TemporalConfig = TemporalConfig()):
        self.cfg = cfg
        self.buf = deque(maxlen=cfg.window)
        self.closed_run = 0  # jumlah frame tertutup berturut-turut

    def update(self, is_closed: bool):
        self.buf.append(bool(is_closed))
        self.closed_run = self.closed_run + 1 if is_closed else 0
        p = perclos(self.buf)
        dur = self.closed_run / self.cfg.fps
        c = self.cfg
        if p >= c.perclos_critical or dur > c.closed_critical_s:
            status = CRITICAL
        elif p >= c.perclos_drowsy or dur > c.closed_drowsy_s:
            status = DROWSY
        else:
            status = NORMAL
        return status, p, dur


def classify_sequence(closed_flags, cfg: TemporalConfig = TemporalConfig()):
    """Jalankan monitor pada urutan frame; kembalikan daftar (status, perclos, durasi)."""
    m = DrowsinessMonitor(cfg)
    return [m.update(f) for f in closed_flags]


def video_label(statuses):
    """Status tertinggi yang muncul pada klip (untuk akurasi tingkat video)."""
    order = {NORMAL: 0, DROWSY: 1, CRITICAL: 2}
    return max((s for s, _, _ in statuses), key=lambda s: order[s]) if statuses else NORMAL
