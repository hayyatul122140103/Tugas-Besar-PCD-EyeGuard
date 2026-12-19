import json
import numpy as np, pandas as pd
from eyeguard.data import discover_eye_images, split_70_15_15
from eyeguard.config import CLOSED, OPEN
import run_experiments


def test_discover_ignores_yawn_folders(synthetic_dataset):
    paths, y, folders = discover_eye_images(synthetic_dataset)
    assert len(paths) == 120 and set(folders) == {"Closed", "Open"}
    assert (y == CLOSED).sum() == 60 and (y == OPEN).sum() == 60


def test_split_is_stratified_and_disjoint(synthetic_dataset):
    paths, y, _ = discover_eye_images(synthetic_dataset)
    tr, va, te = split_70_15_15(paths, y)
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    assert len(tr) + len(va) + len(te) == 120
    for idx in (tr, va, te):
        assert abs(y[idx].mean() - 0.5) < 0.1


def test_run_experiments_end_to_end(synthetic_dataset, tmp_path):
    out = tmp_path / "out"
    run_experiments.main(["--data", str(synthetic_dataset), "--out", str(out), "--folds", "5", "--n-jobs", "1"])
    for f in ["results_main.csv", "results_ablation.csv", "significance.csv", "cv_folds.csv", "latency.csv",
              "rekap_target_proposal.csv", "run_summary.json", "model_eyeguard.joblib",
              "fig_confusion_matrix.png", "fig_roc.png", "fig_ablation.png", "fig_clahe_examples.png"]:
        assert (out / f).exists(), f
    res = pd.read_csv(out / "results_main.csv")
    assert {"Metode usulan", "Baseline (ambang EAR)"} <= set(res.skenario)
    assert res[res.split == "test"].accuracy.between(0, 1).all()
    s = json.loads((out / "run_summary.json").read_text())
    assert s["n_total"] == 120
