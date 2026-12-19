# EyeGuard: Deteksi Kantuk dari Citra Wajah melalui Kondisi Mata

Tugas Besar Pengolahan Citra Digital (IF25-40410), Teknik Informatika, Institut Teknologi Sumatera, 2026.
Kelompok 6 (EyeGuard), kelas RB. Dosen: Mohamad Idris, S.Si., M.Sc.

Alur: grayscale/resize 64x64 -> deteksi wajah (Haar Cascade) + landmark mata (MediaPipe Face Mesh)
-> CLAHE + Gaussian -> fitur EAR + HOG -> SVM RBF -> PERCLOS (jendela 30 frame) -> status Normal / Mengantuk / Kritis.

## Struktur repositori

```
.
├── Dataset/                      # gambar mentah (tidak di-commit); lihat Dataset/README.md
├── outputs/                      # hasil eksperimen (CSV, gambar, model) dihasilkan oleh run_experiments
├── notebooks/
│   └── Notebook_Tubes_PCD_EyeGuard.ipynb   # menjalankan eksperimen dan menampilkan hasil
├── src/
│   ├── eyeguard/                 # pustaka inti
│   │   ├── config.py             # parameter sesuai proposal
│   │   ├── data.py               # pemuat dataset + split 70/15/15
│   │   ├── preprocessing.py      # grayscale, resize, CLAHE, Gaussian
│   │   ├── features.py           # EAR (landmark/proxy) + HOG
│   │   ├── baseline.py           # baseline ambang EAR
│   │   ├── model.py              # SVM RBF + grid search
│   │   ├── temporal.py           # PERCLOS + state machine 3 status
│   │   ├── landmarks.py          # Haar Cascade + MediaPipe Face Mesh
│   │   ├── video.py              # pemrosesan frame -> status kantuk
│   │   ├── pipeline.py           # perakitan fitur & pengukuran waktu
│   │   └── evaluate.py           # metrik, uji signifikansi, gambar
│   ├── run_experiments.py        # eksperimen Bab IV (klasifikasi, ablasi, latensi)
│   ├── evaluate_video.py         # evaluasi tingkat video (PERCLOS) pada klip
│   └── demo_webcam.py            # demo real-time
├── tests/                        # pytest (data sintetis, tanpa dataset asli)
├── EVALUATION_QA.md              # daftar periksa evaluasi dan pemetaan hasil -> laporan
├── Laporan_Akhir_Tubes_PCD_EyeGuard.docx
├── requirements.txt
├── .gitignore
└── .gitattributes
```

## Menjalankan

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# 1) unduh dataset ke Dataset/  (lihat Dataset/README.md)
# 2) eksperimen klasifikasi + ablasi + latensi
python -m src.run_experiments --data Dataset --out outputs --folds 5
# 3) uji otomatis (memakai data sintetis)
pytest -q
# 4) evaluasi video / demo (butuh mediapipe dan webcam/klip)
python -m src.evaluate_video --video klip.mp4 --model outputs/model_eyeguard.joblib --out outputs/video
python -m src.demo_webcam --model outputs/model_eyeguard.joblib
```

Uji cepat: tambahkan `--max-per-class 200`.

## Pemetaan hasil ke laporan

| Berkas `outputs/` | Dipakai di laporan |
|---|---|
| `run_summary.json` | Tabel 3 (jumlah data aktual), parameter terbaik SVM, lingkungan |
| `results_ablation.csv`, `results_main.csv` | Tabel 7 (klasifikasi), Tabel 9 (ablasi) |
| `significance.csv`, `cv_folds.csv` | p-value (McNemar, Wilcoxon) pada Tabel 7 dan 9 |
| `latency.csv` | Tabel 12 (waktu komputasi) |
| `rekap_target_proposal.csv` | Tabel 13 (rekap target) |
| `fig_confusion_matrix.png`, `fig_roc.png` | Gambar 4 |
| `fig_clahe_examples.png` | Gambar 3 |
| `fig_ablation.png` | Gambar 5 |
| `video/frames.csv`, `video/video_summary.json`, `video/fig_ear_perclos_status.png` | Tabel 6, Tabel 10, Gambar 6 |

## Catatan penting

- Dataset yang dipakai berisi gambar per kelas tanpa ID subjek dan tanpa video. Karena itu pembagian
  data adalah *stratified* 70/15/15 (bukan *subject-independent*), dan baseline memakai **EAR-proxy**
  dari potongan mata (bukan EAR landmark). Tulis ini sebagai perbedaan dari proposal di laporan (Subbab 4.9).
- Dengan 5 fold, uji Wilcoxon tidak mungkin menghasilkan p < 0,05 (p minimum dua sisi = 0,0625).
  Gunakan `--folds 10` atau rujuk hasil McNemar pada `significance.csv`.
- Dengan jendela PERCLOS 30 frame @30 fps, penutupan mata > 0,5 dtk sudah membuat PERCLOS >= 0,40 (Kritis);
  aturan durasi 0,5 dtk hanya berperan pada jendela yang lebih panjang (lihat `tests/test_temporal.py`).
- `evaluate_video.py` dan `demo_webcam.py` bergantung pada MediaPipe dan belum diuji pada lingkungan pengembangan
  (tidak ada kamera/video); uji dulu pada satu klip pendek.
