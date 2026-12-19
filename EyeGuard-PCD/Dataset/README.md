# Dataset

Berkas gambar **tidak** di-commit (lihat `.gitignore`). Unduh sendiri:

```bash
pip install kaggle          # butuh ~/.kaggle/kaggle.json
kaggle datasets download -d dheerajperumandla/drowsiness-dataset -p Dataset --unzip
```

Atau unduh manual dari https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset lalu ekstrak ke folder ini.

Pemuat data (`src/eyeguard/data.py`) mencari folder bernama `Closed` / `Open` secara rekursif
(dengan atau tanpa lapisan `train/` dan `test/`) dan mengabaikan folder lain (mis. `yawn`, `no_yawn`).
Jika nama folder di dataset berbeda, ubah `_CLASS_MAP` di berkas tersebut.

Setelah mengunduh, isi bagian "Data" laporan (Tabel 3) dengan jumlah gambar pada `outputs/run_summary.json`.
