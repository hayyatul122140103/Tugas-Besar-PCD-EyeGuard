"""Demo real-time webcam. Tekan 'q' untuk keluar.

    python -m src.demo_webcam --model outputs/model_eyeguard.joblib [--camera 0]
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2, joblib
from eyeguard.video import FrameProcessor
from eyeguard.temporal import NORMAL, DROWSY

COL = {"Normal": (0, 160, 0), "Mengantuk": (0, 200, 255), "Kritis": (0, 0, 230)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/model_eyeguard.joblib"); ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--landmarker-model", default=None)
    a = ap.parse_args(argv)
    proc = FrameProcessor(joblib.load(a.model), task_model_path=a.landmarker_model)
    cap = cv2.VideoCapture(a.camera)
    while cap.isOpened():
        ok, f = cap.read()
        if not ok: break
        r = proc.process(f)
        if r["valid"]:
            for x0, y0, x1, y1 in r["boxes"]:
                cv2.rectangle(f, (x0, y0), (x1, y1), COL[r["status"]], 2)
            txt = f'{r["status"]}  PERCLOS={r["perclos"]:.2f}  EAR={r["ear"]:.2f}  mata={"tutup" if r["closed"] else "buka"}'
            cv2.putText(f, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COL[r["status"]], 2)
        else:
            cv2.putText(f, "Wajah tidak terdeteksi", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 230), 2)
        cv2.imshow("EyeGuard", f)
        if cv2.waitKey(1) & 0xFF == ord("q"): break
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
