"""Menjalankan seluruh eksperimen Bab IV dan menulis hasilnya ke outputs/.

    python -m src.run_experiments --data Dataset --out outputs --folds 5
Opsi --max-per-class N membatasi jumlah gambar (uji cepat).
"""
import argparse, json, time, platform, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone

from eyeguard import __version__
from eyeguard.config import SEED, CLOSED, OPEN
from eyeguard.data import discover_eye_images, split_70_15_15, load_gray
from eyeguard.pipeline import build_feature_matrix, baseline_ears, time_stages
from eyeguard.preprocessing import preprocess, resize_roi
from eyeguard.baseline import EarThreshold
from eyeguard.model import fit_svm
from eyeguard.evaluate import (metrics, mcnemar_exact, wilcoxon_folds, plot_confusion,
                               plot_roc, plot_ablation)


def subsample(paths, labels, n):
    if not n:
        return paths, labels
    rng = np.random.RandomState(SEED); keep = []
    for c in (CLOSED, OPEN):
        idx = np.where(labels == c)[0]; rng.shuffle(idx); keep += list(idx[:n])
    keep = sorted(keep)
    return [paths[i] for i in keep], labels[keep]


def clahe_figure(paths, out, k=4):
    fig, ax = plt.subplots(2, k, figsize=(1.6 * k, 3.4), dpi=200)
    for j, p in enumerate(paths[:k]):
        g = resize_roi(load_gray(p))
        ax[0, j].imshow(g, cmap="gray", vmin=0, vmax=255); ax[0, j].axis("off")
        ax[1, j].imshow(preprocess(g), cmap="gray", vmin=0, vmax=255); ax[1, j].axis("off")
    ax[0, 0].set_title("Sebelum", fontsize=8, loc="left"); ax[1, 0].set_title("Sesudah CLAHE", fontsize=8, loc="left")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Dataset"); ap.add_argument("--out", default="outputs")
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--max-per-class", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    paths, y, folders = discover_eye_images(a.data)
    paths, y = subsample(paths, y, a.max_per_class)
    print(f"Gambar: {len(paths)} (Tertutup={int((y==CLOSED).sum())}, Terbuka={int((y==OPEN).sum())}) folder={folders}")
    tr, va, te = split_70_15_15(paths, y)
    P = np.asarray(paths)

    # ---- fitur per skenario ----
    print("Ekstraksi fitur ...")
    feats = {
        "Metode usulan": build_feature_matrix(paths, True, True),
        "Ablasi 1: tanpa CLAHE": build_feature_matrix(paths, False, True),
        "Ablasi 2: tanpa HOG": build_feature_matrix(paths, True, False),
    }
    ears = baseline_ears(paths)

    rows, preds, scores, models, best = [], {}, {}, {}, {}
    for name, X in feats.items():
        print("Melatih:", name)
        m, bp = fit_svm(X[tr], y[tr], n_jobs=a.n_jobs)
        d = m.decision_function(X[te]); pr = (d > 0).astype(int)
        preds[name], scores[name], models[name], best[name] = pr, -d, m, {k: str(v) for k, v in bp.items()}
        for split, idx in (("val", va), ("test", te)):
            dd = m.decision_function(X[idx])
            rows.append(dict(skenario=name, split=split, **metrics(y[idx], (dd > 0).astype(int), -dd)))
    bl = EarThreshold(threshold=None).fit(ears[tr], y[tr])
    best["Baseline"] = {"ear_threshold": f"{bl.threshold:.4f}"}
    preds["Baseline"] = bl.predict(ears[te]); scores["Baseline"] = -ears[te]
    for split, idx in (("val", va), ("test", te)):
        rows.append(dict(skenario="Baseline (ambang EAR)", split=split,
                         **metrics(y[idx], bl.predict(ears[idx]), -ears[idx])))
    res = pd.DataFrame(rows); res.to_csv(out / "results_main.csv", index=False)
    test = res[res.split == "test"].set_index("skenario")
    test.loc[["Baseline (ambang EAR)", "Metode usulan", "Ablasi 1: tanpa CLAHE", "Ablasi 2: tanpa HOG"]].to_csv(out / "results_ablation.csv")

    # ---- signifikansi: McNemar pada data uji + Wilcoxon antar-fold ----
    sig = []
    for name in ("Ablasi 1: tanpa CLAHE", "Ablasi 2: tanpa HOG", "Baseline"):
        mc = mcnemar_exact(y[te], preds["Metode usulan"], preds[name])
        sig.append(dict(pembanding=name, uji="McNemar eksak (data uji)", p_value=mc["p_value"],
                        usulan_salah_lain_benar=mc["a_wrong_b_right"], usulan_benar_lain_salah=mc["a_right_b_wrong"]))
    trva = np.concatenate([tr, va]); skf = StratifiedKFold(a.folds, shuffle=True, random_state=SEED)
    fold_f1 = {k: [] for k in ("Metode usulan", "Ablasi 1: tanpa CLAHE", "Ablasi 2: tanpa HOG", "Baseline")}
    from sklearn.metrics import f1_score
    for f, (i, j) in enumerate(skf.split(trva, y[trva])):
        i, j = trva[i], trva[j]
        for name, X in feats.items():
            mdl = clone(models[name]).fit(X[i], y[i])
            fold_f1[name].append(f1_score(y[j], mdl.predict(X[j]), pos_label=CLOSED))
        b = EarThreshold(threshold=None).fit(ears[i], y[i])
        fold_f1["Baseline"].append(f1_score(y[j], b.predict(ears[j]), pos_label=CLOSED))
    pd.DataFrame(fold_f1).assign(fold=range(1, a.folds + 1)).to_csv(out / "cv_folds.csv", index=False)
    for name in ("Ablasi 1: tanpa CLAHE", "Ablasi 2: tanpa HOG", "Baseline"):
        w = wilcoxon_folds(fold_f1["Metode usulan"], fold_f1[name])
        sig.append(dict(pembanding=name, uji=f"Wilcoxon signed-rank ({a.folds}-fold, F1)", p_value=w["p_value"], catatan=w["note"]))
    pd.DataFrame(sig).to_csv(out / "significance.csv", index=False)
    cvs = {k: (float(np.mean(v)), float(np.std(v))) for k, v in fold_f1.items()}

    # ---- gambar ----
    cm = plot_confusion(y[te], preds["Metode usulan"], out / "fig_confusion_matrix.png", "Metode usulan (uji)")
    plot_roc(y[te], scores["Metode usulan"], out / "fig_roc.png")
    ab = ["Baseline (ambang EAR)", "Metode usulan", "Ablasi 1: tanpa CLAHE", "Ablasi 2: tanpa HOG"]
    plot_ablation(["Baseline", "Usulan", "Tanpa CLAHE", "Tanpa HOG"], test.loc[ab, "accuracy"].values, test.loc[ab, "f1"].values, out / "fig_ablation.png")
    clahe_figure(list(P[te][:4]), out / "fig_clahe_examples.png")

    # ---- latensi ----
    lat = time_stages(models["Metode usulan"], P[te])
    lat_df = pd.DataFrame({"tahap": list(lat), "ms_per_frame": list(lat.values())})
    lat_df.loc[len(lat_df)] = ["Total (tanpa deteksi wajah)", sum(lat.values())]
    lat_df["proporsi_persen"] = 100 * lat_df.ms_per_frame / lat_df.ms_per_frame.iloc[-1]
    lat_df.to_csv(out / "latency.csv", index=False)

    # ---- rekap target proposal ----
    u = test.loc["Metode usulan"]; b = test.loc["Baseline (ambang EAR)"]
    ok = lambda c: "Tercapai" if c else "Belum tercapai"
    rekap = pd.DataFrame([
        dict(aspek="Akurasi klasifikasi status mata", target=">= 90%", hasil=f"{100*u.accuracy:.2f}%", status=ok(u.accuracy >= .90)),
        dict(aspek="F1-score status mata", target=">= 0,90", hasil=f"{u.f1:.4f}", status=ok(u.f1 >= .90)),
        dict(aspek="Unggul atas baseline (F1)", target="usulan > baseline", hasil=f"{u.f1:.4f} vs {b.f1:.4f}", status=ok(u.f1 > b.f1)),
        dict(aspek="Latensi (tanpa deteksi wajah)", target="<= 100 ms/frame", hasil=f"{lat_df.ms_per_frame.iloc[-1]:.2f} ms", status=ok(lat_df.ms_per_frame.iloc[-1] <= 100)),
        dict(aspek="Deteksi wajah >= 95% frame valid", target=">= 95% (klip video uji)", hasil="belum diukur: jalankan src/evaluate_video.py pada video", status="Belum diuji"),
        dict(aspek="Akurasi tingkat video", target=">= 85%", hasil="belum diukur: jalankan src/evaluate_video.py", status="Belum diuji"),
    ])
    rekap.to_csv(out / "rekap_target_proposal.csv", index=False)

    joblib.dump(models["Metode usulan"], out / "model_eyeguard.joblib")
    summary = dict(versi=__version__, python=sys.version.split()[0], platform=platform.platform(),
                   n_total=len(paths), n_train=len(tr), n_val=len(va), n_test=len(te),
                   n_closed=int((y == CLOSED).sum()), n_open=int((y == OPEN).sum()), folder_kelas=folders,
                   best_params=best, cv_f1_mean_std=cvs, confusion_matrix_usulan=cm.tolist(),
                   durasi_detik=round(time.time() - t_start, 1))
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(test.round(4).to_string()); print(rekap.to_string(index=False))
    print("Selesai. Hasil ada di", out)


if __name__ == "__main__":
    main()
