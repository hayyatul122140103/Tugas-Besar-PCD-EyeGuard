# EVALUATION_QA: daftar periksa evaluasi EyeGuard

Gunakan sebelum mengumpulkan. Centang setelah dicek.

## A. Reproduksi
- [ ] `pip install -r requirements.txt` berhasil pada lingkungan bersih.
- [ ] `pytest -q` lulus semua.
- [ ] `python -m src.run_experiments --data Dataset --out outputs` selesai tanpa galat dan semua berkas di `outputs/` terbentuk.
- [ ] Seed tetap (`SEED = 42` di `config.py`); dua kali jalan menghasilkan angka yang sama.

## B. Data
- [ ] `outputs/run_summary.json` mencatat jumlah Tertutup/Terbuka; angka disalin ke Tabel 3 laporan.
- [ ] Tidak ada gambar yang sama di data latih dan uji (split berbasis indeks; cek duplikat berkas jika dataset berisi augmentasi/duplikat).
- [ ] Keterbatasan dicatat: tanpa ID subjek -> tidak *subject-independent*; kemungkinan kebocoran antar-gambar mirip dari subjek yang sama.

## C. Target proposal -> bukti
| Target | Berkas bukti | Status |
|---|---|---|
| Akurasi >= 90%, F1 >= 0,90 | `results_ablation.csv` (baris Metode usulan, split test) | |
| Usulan mengungguli baseline | `results_ablation.csv`, `significance.csv` | |
| Kontribusi CLAHE dan HOG (ablasi) | `results_ablation.csv`, `fig_ablation.png` | |
| Latensi <= 100 ms/frame | `latency.csv` (+ `video/video_summary.json` untuk total dengan deteksi wajah) | |
| >= 95% frame valid | `video/video_summary.json` (`persen_frame_valid`) | |
| Akurasi video >= 85% | `video/video_summary.json` pada klip berlabel | |

## D. Tanya-jawab yang mungkin ditanyakan penguji
1. **Mengapa F1 dihitung dengan kelas Tertutup sebagai positif?** Karena kelas yang harus dideteksi untuk kantuk adalah mata tertutup.
2. **Mengapa baseline memakai EAR-proxy?** Dataset berisi potongan mata sehingga landmark tidak tersedia; EAR landmark dipakai pada pipeline video (`landmarks.py`).
3. **Mengapa p-value berasal dari McNemar?** Pembandingan berpasangan pada data uji yang sama; Wilcoxon 5-fold tidak dapat mencapai p < 0,05.
4. **Mengapa ambang PERCLOS 0,25 dan 0,40?** Nilai awal proposal; dapat dikalibrasi pada data validasi video (`TemporalConfig`).
5. **Apa batas generalisasi?** Data dari luar Indonesia, tanpa subjek terpisah, tanpa uji lintas dataset; perlu validasi pada klip sendiri.

## E. Sebelum mengumpulkan
- [ ] Semua teks kuning `[ISI]` pada laporan sudah diganti; catatan penyusun Bab IV dihapus.
- [ ] URL repositori terisi di Lampiran 2 dan kolom Kode Sumber spreadsheet.
- [ ] `Dataset/` tidak ikut ter-commit (`git status` bersih dari berkas gambar).
