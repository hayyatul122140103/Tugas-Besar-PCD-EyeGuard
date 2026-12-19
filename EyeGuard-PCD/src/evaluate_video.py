"""Evaluasi tingkat video: deteksi wajah -> ROI mata -> SVM -> PERCLOS -> status kantuk.

    python -m src.evaluate_video --video klip.mp4 --model outputs/model_eyeguard.joblib --out outputs/video
Hasil: CSV per frame, ringkasan JSON (frame valid, status video, latensi), dan grafik EAR/PERCLOS/status.
(Perlu opencv + mediapipe; tidak dijalankan pada tes otomatis.)
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2, joblib, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eyeguard.video import FrameProcessor
from eyeguard.temporal import DrowsinessMonitor, video_label, NORMAL, DROWSY, CRITICAL
from eyeguard.config import TemporalConfig


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True); ap.add_argument("--model", default="outputs/model_eyeguard.joblib")
    ap.add_argument("--out", default="outputs/video"); ap.add_argument("--landmarker-model", default=None)
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    proc = FrameProcessor(joblib.load(a.model), DrowsinessMonitor(TemporalConfig(fps=fps)), a.landmarker_model)
    rows, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok or (a.max_frames and i >= a.max_frames):
            break
        t0 = time.perf_counter(); r = proc.process(frame); tot = 1000 * (time.perf_counter() - t0)
        rows.append(dict(frame=i, t=i / fps, valid=r["valid"], ear=r.get("ear"), closed=r.get("closed"),
                         perclos=r.get("perclos"), status=r.get("status"), total_ms=tot))
        i += 1
    cap.release()
    df = pd.DataFrame(rows); df.to_csv(out / "frames.csv", index=False)
    v = df[df.valid == True]
    statuses = [(s, 0, 0) for s in v.status]
    summ = dict(video=a.video, fps=fps, frames=len(df), frame_valid=len(v),
                persen_frame_valid=round(100 * len(v) / max(len(df), 1), 2),
                status_video=video_label(statuses),
                persen_frame_tertutup_tanpa_temporal=round(100 * float(v.closed.mean()), 2) if len(v) else None,
                latensi_rata_ms=round(float(df.total_ms.mean()), 2))
    (out / "video_summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False))
    fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.2), dpi=200, sharex=True)
    ax[0].plot(v.t, v.ear, color="black", lw=.8); ax[0].set_ylabel("EAR")
    ax[1].plot(v.t, v.perclos, color="black", lw=.8); ax[1].set_ylabel("PERCLOS")
    ax[1].axhline(.25, ls="--", color="gray"); ax[1].axhline(.40, ls="--", color="red")
    col = {NORMAL: None, DROWSY: "#f5c542", CRITICAL: "#e55"}
    for s, g in v.groupby((v.status != v.status.shift()).cumsum()):
        c = col[g.status.iloc[0]]
        if c:
            for x in ax: x.axvspan(g.t.iloc[0], g.t.iloc[-1], color=c, alpha=.25)
    ax[1].set_xlabel("Waktu (detik)"); fig.tight_layout(); fig.savefig(out / "fig_ear_perclos_status.png"); plt.close(fig)
    print(json.dumps(summ, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
