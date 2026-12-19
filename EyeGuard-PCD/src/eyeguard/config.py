"""Konfigurasi terpusat. Nilai mengikuti Proposal Tugas Besar (Subbab 5.3-5.4)."""
from dataclasses import dataclass

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
EYE_SIZE = 64                 # resize ROI mata 64x64
CLAHE_CLIP = 2.0              # clipLimit CLAHE
CLAHE_TILE = (8, 8)           # tile CLAHE
GAUSS_K = 3                   # Gaussian blur 3x3
HOG_ORIENT = 9                # 9 orientasi
HOG_CELL = (8, 8)             # sel 8x8
HOG_BLOCK = (2, 2)            # blok 2x2 sel
EAR_BASELINE_THRESHOLD = 0.20 # ambang EAR baseline (proposal)
SEED = 42

# label status mata
CLOSED, OPEN = 0, 1
LABEL_NAMES = {CLOSED: "Tertutup", OPEN: "Terbuka"}


@dataclass(frozen=True)
class TemporalConfig:
    window: int = 30                 # jendela PERCLOS (frame)
    fps: float = 30.0
    perclos_drowsy: float = 0.25     # Mengantuk jika PERCLOS >= 0,25
    perclos_critical: float = 0.40   # Kritis jika PERCLOS >= 0,40
    closed_drowsy_s: float = 0.5     # Mengantuk jika mata tertutup > 0,5 dtk
    closed_critical_s: float = 1.5   # Kritis jika mata tertutup > 1,5 dtk
