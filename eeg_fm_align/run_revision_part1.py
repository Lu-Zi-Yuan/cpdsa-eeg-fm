"""Revision Part 1: Re-run ALL experiments affected by:
  (1) Liu2024 acute-stroke deduplication (excluding duplicate IDs 5, 15, 49 -> 47 unique patients),
  (2) Weibo2014 8-30 Hz narrowband 60-channel label repair (matching broadband 60 channels exactly).

Updates all CSVs in-place (preserving clean unaffected cohorts 2a, 2a_4class, 2b, cho) across
BOTH Paper #1 (eeg_fm_align/results/) and Paper #2 (eeg_fm_online/results/).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from eeg_fm_align.alignment import apply_input_alignment, apply_latent_alignment, compute_mean_cov
from eeg_fm_align.datasets import get_subject_pool_test_split, load_dataset
from eeg_fm_align.fast_probe import fit_predict_ridge_gpu
from eeg_fm_align.fm_wrappers import EEGFoundationExtractor
from eeg_fm_align.pilot_alignment import compute_ts_features_subject
from eeg_fm_align.run_ablations import latent_domain_metrics
from eeg_fm_align.run_benchmark import MODEL_SIGMA, eval_loso_from_embeddings, run_benchmark
from eeg_fm_align.run_deep_baselines import run_deep_suite
from eeg_fm_align.run_fewshot_and_lora import run_fewshot
from eeg_fm_align.run_reve_lora import run_reve_lora_benchmark
from eeg_fm_online.run_online_bench import (
    causal_ts_stream_features,
    prepare_chronological_stream,
    run_online_benchmark,
)
from eeg_fm_online.run_scpdsa_and_cho import append_scpdsa
from eeg_fm_online.streaming_align import source_prior_cov

RES1 = Path("eeg_fm_align/results")
RES2 = Path("eeg_fm_online/results")


def patch_mi_band_ablation() -> None:
    """Re-run 8-30 Hz MI-band comparison for deduplicated stroke (n=47) and repaired 60-ch weibo."""
    csv_path = RES1 / "ablation_mi_band.csv"
    df_old = pd.read_csv(csv_path)
    df_keep = df_old[~df_old["dataset"].isin(["weibo", "stroke"])].copy()
    rows = []

    print("\n=== [Part 1.2] Patching ablation_mi_band.csv (weibo 60ch + stroke n=47) ===", flush=True)
    for ds in ["weibo", "stroke"]:
        data = load_dataset(ds, band="mi", target_fs=200)
        subjects = sorted(np.unique(data["subject"]).tolist())
        print(f"  {ds}: n_subs={len(subjects)}, n_ch={len(data['ch_names'])}", flush=True)
        X_by, y_by, pool_by, test_by = {}, {}, {}, {}
        for s in subjects:
            m = data["subject"] == s
            X_by[s] = data["X"][m]
            y_by[s] = data["y"][m]
            pool_by[s], test_by[s] = get_subject_pool_test_split(ds, data["session"][m], data["y"][m], seed=42)

        # Classical TS-EA (8-30 Hz)
        ts_src = {s: compute_ts_features_subject(X_by[s], np.ones(len(y_by[s]), dtype=bool), True) for s in subjects}
        ts_tgt = {s: compute_ts_features_subject(X_by[s], pool_by[s], True) for s in subjects}
        ts_accs, _ = eval_loso_from_embeddings(ts_src, ts_tgt, y_by, pool_by, test_by, subjects, latent_mode="none", reg_scale=0.5)
        print(f"  [{ds:6s}|mi] TS-EA -> {np.mean(list(ts_accs.values()))*100:5.2f} +/- {np.std(list(ts_accs.values()), ddof=1)*100:4.2f}%", flush=True)
        for s, a in ts_accs.items():
            rows.append(dict(dataset=ds, band="mi", model="TS-EA", condition="ea", subject=s, acc=a))

        # LaBraM & REVE-base on 8-30 Hz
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
                print(f"  [{ds:6s}|mi] {model_name:6s} {cname:12s} -> {np.mean(list(accs.values()))*100:5.2f}%", flush=True)
                for s, a in accs.items():
                    rows.append(dict(dataset=ds, band="mi", model=model_name, condition=cname, subject=s, acc=a))
            ext.release()

    df_new = pd.concat([df_keep, pd.DataFrame(rows)], ignore_index=True)
    df_new.to_csv(csv_path, index=False)
    print(f"Updated {csv_path}", flush=True)


def patch_alpha_mech() -> None:
    """Re-run alpha sweep on deduplicated stroke (47 subj, all 4 FMs) + pre-proj CBraMod on 2a & weibo."""
    csv_path = RES1 / "ablation_alpha_mech.csv"
    df_old = pd.read_csv(csv_path)
    # Keep 2a & weibo for labram/eegpt/reve; replace ALL of stroke AND cbramod on 2a/weibo
    mask_drop = (df_old["dataset"] == "stroke") | (df_old["model"] == "cbramod")
    df_keep = df_old[~mask_drop].copy()

    alphas = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
    rows = []

    print("\n=== [Part 1.3] Patching ablation_alpha_mech.csv (stroke n=47 + pre-proj CBraMod) ===", flush=True)
    plan = [
        ("2a",     ["cbramod"]),
        ("weibo",  ["cbramod"]),
        ("stroke", ["cbramod", "labram", "eegpt", "reve"]),
    ]
    for ds, models in plan:
        data = load_dataset(ds, band="bb", target_fs=200)
        subjects = sorted(np.unique(data["subject"]).tolist())
        X_by, y_by, pool_by, test_by = {}, {}, {}, {}
        for s in subjects:
            m = data["subject"] == s
            X_by[s] = data["X"][m]
            y_by[s] = data["y"][m]
            pool_by[s], test_by[s] = get_subject_pool_test_split(ds, data["session"][m], data["y"][m], seed=42)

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

        for model_name in models:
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
                print(f"  [{ds:6s}|{model_name:7s}] a={a:4.2f} acc_none={np.mean(list(accs_none.values()))*100:5.2f}% acc_z={np.mean(list(accs_z.values()))*100:5.2f}%", flush=True)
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

    df_new = pd.concat([df_keep, pd.DataFrame(rows)], ignore_index=True)
    df_new.to_csv(csv_path, index=False)
    print(f"Updated {csv_path}", flush=True)


def patch_deep_baselines() -> None:
    """Re-run deep CNN baselines (EEGNet, ShallowConvNet, EA-CNN) on weibo (60ch) & stroke (n=47)."""
    print("\n=== [Part 1.4] Patching deep_baselines_mi.csv (weibo 60ch + stroke n=47) ===", flush=True)
    out_csv = RES1 / "deep_baselines_mi.csv"
    df_old = pd.read_csv(out_csv)
    df_keep = df_old[~df_old["dataset"].isin(["weibo", "stroke"])].copy()
    df_keep.to_csv(out_csv, index=False)
    run_deep_suite(["weibo", "stroke"], ["eegnet", "shallow", "eacnn"], out_csv, epochs=30)


def patch_weibo_online_ts() -> None:
    """Patch Online-TS-EA & Online-TS-Bayes on repaired 60-ch weibo in Paper #2 CSVs."""
    print("\n=== [Part 1.7b] Patching Online-TS-EA/Bayes on repaired 60-ch weibo ===", flush=True)
    sum_path = RES2 / "online_summary_weibo.csv"
    tri_path = RES2 / "online_trials_weibo.csv.gz"
    df_sum = pd.read_csv(sum_path)
    df_tri = pd.read_csv(tri_path)
    df_sum = df_sum[~df_sum["model"].isin(["Online-TS-EA", "Online-TS-Bayes"])].copy()
    df_tri = df_tri[~df_tri["model"].isin(["Online-TS-EA", "Online-TS-Bayes"])].copy()

    data_mi = load_dataset("weibo", band="mi", target_fs=200)
    subjects = sorted(np.unique(data_mi["subject"]).tolist())
    Xmi_by, y_by, sess_by = {}, {}, {}
    for s in subjects:
        m = data_mi["subject"] == s
        xs, ys, ss = prepare_chronological_stream("weibo", data_mi["X"][m], data_mi["y"][m], data_mi["session"][m], s)
        Xmi_by[s], y_by[s], sess_by[s] = xs, ys, ss

    ts_src_feats = {}
    for s in subjects:
        Xs_ea = apply_input_alignment(Xmi_by[s], np.ones(len(y_by[s]), dtype=bool), "ea")
        X64 = Xs_ea.astype(np.float64)
        N_s, C_s, T_s = X64.shape
        covs = np.einsum("nct,ndt->ncd", X64, X64) / T_s
        iu = np.triu_indices(C_s)
        scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
        f = np.empty((N_s, len(iu[0])), dtype=np.float32)
        for i in range(N_s):
            tr = max(np.trace(covs[i]) / C_s, 1e-10)
            ci = 0.95 * covs[i] + 0.05 * tr * np.eye(C_s)
            w, v = np.linalg.eigh(0.5 * (ci + ci.T))
            logc = (v * np.log(np.maximum(w, 1e-10))) @ v.T
            f[i] = (logc[iu] * scale).astype(np.float32)
        ts_src_feats[s] = f

    sum_rows, tri_rows = [], []
    for ts_mode, ts_lbl, ts_eta in [("online_ea", "Online-TS-EA", 0.0), ("bsdsa", "Online-TS-Bayes", 0.02)]:
        call = []
        for tgt in subjects:
            src_list = [s for s in subjects if s != tgt]
            R_src = source_prior_cov([Xmi_by[s] for s in src_list])
            X_tr = np.concatenate([ts_src_feats[s] for s in src_list], axis=0)
            y_tr = np.concatenate([y_by[s] for s in src_list], axis=0)
            X_te = causal_ts_stream_features(Xmi_by[tgt], R_src, mode=ts_mode, n0=5.0, alpha_max=0.8, eta_min=ts_eta)
            preds, _ = fit_predict_ridge_gpu(X_tr, y_tr, X_te, reg_scale=0.5)
            corr = (preds == y_by[tgt]).astype(np.float32)
            call.append(corr.mean())
            sum_rows.append(dict(
                dataset="weibo", model=ts_lbl, method=ts_mode, subject=tgt,
                acc_1_10=float(corr[:10].mean()), acc_1_20=float(corr[:20].mean()),
                acc_1_40=float(corr[:40].mean()), acc_all=float(corr.mean()),
                acc_sess2=np.nan, kappa_1_10=np.nan, kappa_all=np.nan,
            ))
            for ti, cv in enumerate(corr):
                tri_rows.append(dict(dataset="weibo", model=ts_lbl, method=ts_mode, subject=tgt, trial=ti + 1, sess=int(sess_by[tgt][ti]), correct=int(cv)))
        print(f"  [{ts_lbl:15s} weibo 60ch] All={np.mean(call)*100:5.2f}%", flush=True)

    pd.concat([df_sum, pd.DataFrame(sum_rows)], ignore_index=True).to_csv(sum_path, index=False)
    pd.concat([df_tri, pd.DataFrame(tri_rows)], ignore_index=True).to_csv(tri_path, index=False, compression="gzip")
    print(f"Updated {sum_path}", flush=True)


def main() -> None:
    t0 = time.time()
    # 1. Paper #1 main benchmark on deduplicated stroke (47 subj, all 4 FMs incl. pre-proj CBraMod)
    print("\n=== [Part 1.1] Re-running bench_stroke_bb.csv (n=47 unique patients) ===", flush=True)
    run_benchmark("stroke", "bb", ["cbramod", "labram", "eegpt", "reve"], RES1)

    # 2. Patch MI-band comparison for weibo (60ch) and stroke (n=47)
    patch_mi_band_ablation()

    # 3. Patch alpha mechanism sweep for stroke (n=47) + pre-proj CBraMod on 2a & weibo
    patch_alpha_mech()

    # 4. Patch deep CNN baselines on weibo (60ch) and stroke (n=47)
    patch_deep_baselines()

    # 5. Re-run REVE Top-6 LoRA on deduplicated stroke (n=47)
    print("\n=== [Part 1.5] Re-running REVE Top-6 LoRA on stroke (n=47) ===", flush=True)
    run_reve_lora_benchmark("stroke", ["cpdsa_auto"], split_layer=16, r=8, epochs=12, out_csv=RES1 / "reve_lora_stroke.csv")

    # 6. Re-run few-shot calibration curves on deduplicated stroke (n=47)
    print("\n=== [Part 1.6] Re-running fewshot_stroke_bb.csv (n=47) ===", flush=True)
    run_fewshot("stroke", "bb", ks=[0, 2, 4, 8], n_repeats=10, models=["labram", "eegpt", "reve"], out_csv=RES1 / "fewshot_stroke_bb.csv")

    # 7. Re-run Paper #2 online streaming on deduplicated stroke (n=47) + patch weibo Online-TS-EA
    print("\n=== [Part 1.7a] Re-running Paper #2 online streaming on stroke (n=47) ===", flush=True)
    run_online_benchmark("stroke", ["labram", "eegpt", "reve"], RES2)
    append_scpdsa("stroke", ["labram", "eegpt", "reve"], RES2)
    patch_weibo_online_ts()

    print(f"\n=== REVISION PART 1 COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
