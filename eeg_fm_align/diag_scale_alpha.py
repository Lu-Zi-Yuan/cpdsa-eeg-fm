"""Fast 2D diagnostic: disentangling Amplitude Scale (sigma) vs. Spatial Whitening (alpha)
and Frequency Band (mi 8-30 Hz vs. bb 0.5-45 Hz) across all 4 EEG Foundation Models.

Uses CUDA L-BFGS fast_probe so the entire sweep runs in ~60-90 seconds on RTX 4060.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from eeg_fm_align.alignment import apply_input_alignment, apply_latent_alignment
from eeg_fm_align.datasets import get_subject_pool_test_split, load_dataset
from eeg_fm_align.fast_probe import fit_predict_logreg_gpu
from eeg_fm_align.fm_wrappers import EEGFoundationExtractor


def run_diag(dataset_name: str, band: str, models: list[str], out_csv: Path) -> None:
    print(f"\n=== DIAGNOSTIC: {dataset_name} ({band}) ===", flush=True)
    data200 = load_dataset(dataset_name, band=band, target_fs=200)
    subjects = sorted(np.unique(data200["subject"]).tolist())
    y_by = {}
    pool_by = {}
    test_by = {}
    X200_by = {}
    for s in subjects:
        m = data200["subject"] == s
        X200_by[s] = data200["X"][m]
        y_by[s] = data200["y"][m]
        pool_by[s], test_by[s] = get_subject_pool_test_split(dataset_name, data200["session"][m], data200["y"][m], seed=42)

    rows = []
    # Test scales sigma in {0.05, 0.2, 1.0} x alpha in {0.0, 0.3, 0.5, 0.7, 0.9, 1.0}
    # Plus native raw_uv (X / 100.0)
    sigmas = [0.05, 0.2, 1.0]
    alphas = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]

    for model_name in models:
        t0 = time.time()
        ext = EEGFoundationExtractor(model_name, data200["ch_names"], device="cuda")
        if ext.target_fs == 200:
            X_by = X200_by
        else:
            dfs = load_dataset(dataset_name, band=band, target_fs=ext.target_fs)
            X_by = {s: dfs["X"][dfs["subject"] == s] for s in subjects}

        # 0) Native raw_uv baseline
        for lat in ["none", "zscore"]:
            Z_src = {s: ext.extract(apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "raw_uv")) for s in subjects}
            Z_src_l = {s: apply_latent_alignment(Z_src[s], np.ones(len(y_by[s]), dtype=bool), lat) for s in subjects}
            accs = []
            for tgt in subjects:
                X_tr = np.concatenate([Z_src_l[s] for s in subjects if s != tgt], axis=0)
                y_tr = np.concatenate([y_by[s] for s in subjects if s != tgt], axis=0)
                Z_tl = apply_latent_alignment(Z_src[tgt], pool_by[tgt], lat)
                p = fit_predict_logreg_gpu(X_tr, y_tr, Z_tl[test_by[tgt]], C=0.05)
                a = float((p.argmax(axis=1) == y_by[tgt][test_by[tgt]]).mean())
                accs.append(a)
                rows.append(dict(dataset=dataset_name, band=band, model=model_name, sigma=-1.0, alpha=-1.0, latent=lat, subject=tgt, acc=a))
            print(f"[{model_name:7s}] raw_uv               lat={lat:6s} -> {np.mean(accs)*100:5.2f}%", flush=True)

        # 1) 2D grid: sigma x alpha
        for sigma in sigmas:
            for alpha in alphas:
                Z_src, Z_tgt = {}, {}
                for s in subjects:
                    Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "shrunk_ea", alpha=alpha) * sigma
                    Xt = apply_input_alignment(X_by[s], pool_by[s], "shrunk_ea", alpha=alpha) * sigma
                    Z_src[s] = ext.extract(Xs)
                    Z_tgt[s] = ext.extract(Xt)

                for lat in ["none", "zscore"]:
                    Z_src_l = {s: apply_latent_alignment(Z_src[s], np.ones(len(y_by[s]), dtype=bool), lat) for s in subjects}
                    accs = []
                    for tgt in subjects:
                        X_tr = np.concatenate([Z_src_l[s] for s in subjects if s != tgt], axis=0)
                        y_tr = np.concatenate([y_by[s] for s in subjects if s != tgt], axis=0)
                        Z_tl = apply_latent_alignment(Z_tgt[tgt], pool_by[tgt], lat)
                        p = fit_predict_logreg_gpu(X_tr, y_tr, Z_tl[test_by[tgt]], C=0.05)
                        a = float((p.argmax(axis=1) == y_by[tgt][test_by[tgt]]).mean())
                        accs.append(a)
                        rows.append(dict(dataset=dataset_name, band=band, model=model_name, sigma=sigma, alpha=alpha, latent=lat, subject=tgt, acc=a))
                    if lat == "zscore":
                        print(f"[{model_name:7s}] sigma={sigma:4.2f} alpha={alpha:3.1f} lat={lat:6s} -> {np.mean(accs)*100:5.2f}%", flush=True)

        print(f"Finished {model_name} in {time.time()-t0:.1f}s", flush=True)
        ext.release()

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="2a")
    ap.add_argument("--band", default="bb", choices=["mi", "bb"])
    ap.add_argument("--models", nargs="+", default=["cbramod", "labram", "eegpt", "reve"])
    ap.add_argument("--out", default="eeg_fm_align/results/diag_2a_bb.csv")
    args = ap.parse_args()
    run_diag(args.dataset, args.band, args.models, Path(args.out))
