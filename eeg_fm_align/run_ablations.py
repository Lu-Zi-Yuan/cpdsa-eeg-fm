"""Mechanistic ablations:
  1. Strong MI-band (8-30 Hz) classical TS-EA baseline across ALL 5 binary datasets + 2a_4class
     plus broadband (0.5-45 Hz) vs MI-band (8-30 Hz) spectral contract comparison for FMs.
  2. Fine-grained alpha sweep (0.0 .. 1.0) on 2a, weibo (60ch), and stroke (50 patients)
     paired with exact geometric diagnostics: condition number kappa(R_alpha), off-diagonal
     mixing ratio rho_mix(alpha), and FM latent-space subject separability / centroid shift.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from eeg_fm_align.alignment import apply_input_alignment, apply_latent_alignment, compute_mean_cov
from eeg_fm_align.datasets import get_subject_pool_test_split, load_dataset
from eeg_fm_align.fast_probe import fit_predict_ridge_gpu
from eeg_fm_align.fm_wrappers import EEGFoundationExtractor
from eeg_fm_align.pilot_alignment import compute_ts_features_subject
from eeg_fm_align.run_benchmark import MODEL_SIGMA, eval_loso_from_embeddings


def latent_domain_metrics(Z_by: dict[int, np.ndarray], y_by: dict[int, np.ndarray]) -> dict[str, float]:
    """Quantify inter-subject domain shift vs class separability in FM latent space.

    Computes:
      - subj_var_frac: fraction of total trace variance explained by subject centroids
                       (between-subject variance / total variance; lower = better aligned!)
      - class_snr    : ratio of pooled within-subject between-class centroid distance^2
                       to pooled within-subject within-class variance (higher = more separable!)
    """
    all_Z = np.concatenate(list(Z_by.values()), axis=0).astype(np.float64)
    g_mean = all_Z.mean(axis=0, keepdims=True)
    tot_var = float(((all_Z - g_mean) ** 2).sum() / len(all_Z))

    btw_subj = 0.0
    n_tot = len(all_Z)
    class_d2s, within_vars = [], []
    for s, Zs in Z_by.items():
        Zs64 = Zs.astype(np.float64)
        mu_s = Zs64.mean(axis=0, keepdims=True)
        btw_subj += len(Zs64) * float(((mu_s - g_mean) ** 2).sum())
        ys = y_by[s]
        c0 = Zs64[ys == 0]
        c1 = Zs64[ys == 1]
        if len(c0) > 1 and len(c1) > 1:
            m0, m1 = c0.mean(axis=0), c1.mean(axis=0)
            class_d2s.append(float(((m1 - m0) ** 2).sum()))
            w0 = float(((c0 - m0) ** 2).sum())
            w1 = float(((c1 - m1) ** 2).sum())
            within_vars.append((w0 + w1) / (len(c0) + len(c1)))

    subj_var_frac = (btw_subj / n_tot) / max(tot_var, 1e-12)
    class_snr = float(np.mean(class_d2s)) / max(float(np.mean(within_vars)), 1e-12)
    return {"subj_var_frac": subj_var_frac, "class_snr": class_snr}


def run_mi_band_comparison(out_csv: Path) -> None:
    """Compare 8-30 Hz MI-band vs 0.5-45 Hz broadband for TS-EA and REVE/LaBraM on all 5 cohorts."""
    print("\n=== SPECTRAL CONTRACT ABLATION (8-30 Hz MI-band across 5 datasets) ===", flush=True)
    datasets = ["2a", "2b", "weibo", "cho", "stroke"]
    rows = []

    for ds in datasets:
        data = load_dataset(ds, band="mi", target_fs=200)
        subjects = sorted(np.unique(data["subject"]).tolist())
        X_by, y_by, pool_by, test_by = {}, {}, {}, {}
        for s in subjects:
            m = data["subject"] == s
            X_by[s] = data["X"][m]
            y_by[s] = data["y"][m]
            pool_by[s], test_by[s] = get_subject_pool_test_split(ds, data["session"][m], data["y"][m], seed=42)

        # 1. Strong Classical TS-EA baseline on 8-30 Hz
        ts_src = {s: compute_ts_features_subject(X_by[s], np.ones(len(y_by[s]), dtype=bool), True) for s in subjects}
        ts_tgt = {s: compute_ts_features_subject(X_by[s], pool_by[s], True) for s in subjects}
        ts_accs, _ = eval_loso_from_embeddings(ts_src, ts_tgt, y_by, pool_by, test_by, subjects, latent_mode="none", reg_scale=0.5)
        print(f"[{ds:6s}|mi] TS-EA (8-30 Hz) -> {np.mean(list(ts_accs.values()))*100:5.2f}%", flush=True)
        for s, a in ts_accs.items():
            rows.append(dict(dataset=ds, band="mi", model="TS-EA", condition="ea", subject=s, acc=a))

        # 2. REVE-base & LaBraM on 8-30 Hz (native, std_ea, scale_zscore, cpdsa)
        for model_name in ["labram", "reve"]:
            ext = EEGFoundationExtractor(model_name, data["ch_names"], device="cuda")
            sig = MODEL_SIGMA[model_name]
            for cname, imode, alpha, lmode in [
                ("native",       "raw_uv",    0.0, "none"),
                ("std_ea",       "shrunk_ea", 1.0, "none"),
                ("scale_zscore", "shrunk_ea", 0.0, "zscore"),
                ("cpdsa",        "shrunk_ea", 0.8, "zscore"),
            ]:
                Z_src, Z_tgt = {}, {}
                for s in subjects:
                    if imode == "raw_uv":
                        Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "raw_uv")
                        Z_src[s] = ext.extract(Xs)
                        Z_tgt[s] = Z_src[s]
                    else:
                        Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), imode, alpha=alpha) * sig
                        Xt = apply_input_alignment(X_by[s], pool_by[s], imode, alpha=alpha) * sig
                        Z_src[s] = ext.extract(Xs)
                        Z_tgt[s] = ext.extract(Xt)
                accs, _ = eval_loso_from_embeddings(Z_src, Z_tgt, y_by, pool_by, test_by, subjects, latent_mode=lmode)
                print(f"[{ds:6s}|mi] {model_name:6s} {cname:12s} -> {np.mean(list(accs.values()))*100:5.2f}%", flush=True)
                for s, a in accs.items():
                    rows.append(dict(dataset=ds, band="mi", model=model_name, condition=cname, subject=s, acc=a))
            ext.release()

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}", flush=True)


def run_alpha_mechanism(out_csv: Path) -> None:
    """Fine-grained alpha sweep + geometric diagnostics on 2a, weibo (60ch), and stroke (50 patients)."""
    print("\n=== MECHANISTIC ALPHA SWEEP (2a, weibo, stroke; bb) ===", flush=True)
    alphas = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
    rows = []

    for ds in ["2a", "weibo", "stroke"]:
        data = load_dataset(ds, band="bb", target_fs=200)
        subjects = sorted(np.unique(data["subject"]).tolist())
        X_by, y_by, pool_by, test_by = {}, {}, {}, {}
        for s in subjects:
            m = data["subject"] == s
            X_by[s] = data["X"][m]
            y_by[s] = data["y"][m]
            pool_by[s], test_by[s] = get_subject_pool_test_split(ds, data["session"][m], data["y"][m], seed=42)

        # Precompute exact covariance diagnostics for each alpha
        geom = {}
        for a in alphas:
            kappas, mixes = [], []
            for s in subjects:
                cov = compute_mean_cov(X_by[s][pool_by[s]])
                cov_a = (1.0 - a) * np.diag(np.diag(cov)) + a * cov
                w, v = np.linalg.eigh(0.5 * (cov_a + cov_a.T))
                w = np.maximum(w, 1e-10)
                kappas.append(float(w.max() / w.min()))
                W = (v * (1.0 / np.sqrt(w))) @ v.T
                W_off = W - np.diag(np.diag(W))
                mixes.append(float(np.linalg.norm(W_off, "fro") / (np.linalg.norm(W, "fro") + 1e-12)))
            geom[a] = (float(np.median(kappas)), float(np.mean(mixes)))

        for model_name in ["cbramod", "labram", "eegpt", "reve"]:
            ext = EEGFoundationExtractor(model_name, data["ch_names"], device="cuda")
            if ext.target_fs == 200:
                Xm_by = X_by
            else:
                dfs = load_dataset(ds, band="bb", target_fs=ext.target_fs)
                Xm_by = {s: dfs["X"][dfs["subject"] == s] for s in subjects}
            sig = MODEL_SIGMA[model_name]

            for a in alphas:
                Z_src, Z_tgt = {}, {}
                for s in subjects:
                    Xs = apply_input_alignment(Xm_by[s], np.ones(len(y_by[s]), dtype=bool), "shrunk_ea", alpha=a) * sig
                    Xt = apply_input_alignment(Xm_by[s], pool_by[s], "shrunk_ea", alpha=a) * sig
                    Z_src[s] = ext.extract(Xs)
                    Z_tgt[s] = ext.extract(Xt)

                m_raw = latent_domain_metrics(Z_src, y_by)
                Z_src_z = {s: apply_latent_alignment(Z_src[s], np.ones(len(y_by[s]), dtype=bool), "zscore") for s in subjects}
                m_z = latent_domain_metrics(Z_src_z, y_by)

                accs_none, _ = eval_loso_from_embeddings(Z_src, Z_tgt, y_by, pool_by, test_by, subjects, latent_mode="none")
                accs_z, _ = eval_loso_from_embeddings(Z_src, Z_tgt, y_by, pool_by, test_by, subjects, latent_mode="zscore")
                med_k, mix_r = geom[a]
                print(
                    f"[{ds:6s}|{model_name:7s}] a={a:4.2f} kappa={med_k:8.1f} mix={mix_r:.3f} "
                    f"svf={m_raw['subj_var_frac']:.3f}->{m_z['subj_var_frac']:.3f} "
                    f"acc_none={np.mean(list(accs_none.values()))*100:5.2f}% acc_z={np.mean(list(accs_z.values()))*100:5.2f}%",
                    flush=True,
                )
                for s in subjects:
                    rows.append(dict(
                        dataset=ds, model=model_name, alpha=a, subject=s,
                        acc_none=accs_none[s], acc_z=accs_z[s],
                        median_kappa=med_k, off_diag_mix=mix_r,
                        subj_var_frac_raw=m_raw["subj_var_frac"],
                        subj_var_frac_z=m_z["subj_var_frac"],
                        class_snr_raw=m_raw["class_snr"],
                        class_snr_z=m_z["class_snr"],
                    ))
            ext.release()

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mi_band", "alpha_mech", "all"], default="all")
    args = ap.parse_args()
    if args.mode in ("mi_band", "all"):
        run_mi_band_comparison(Path("eeg_fm_align/results/ablation_mi_band.csv"))
    if args.mode in ("alpha_mech", "all"):
        run_alpha_mechanism(Path("eeg_fm_align/results/ablation_alpha_mech.csv"))
