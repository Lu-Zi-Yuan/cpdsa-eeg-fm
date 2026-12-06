"""Revision Part 2: New mechanistic & baseline experiments addressing every peer-review point:
  2.1 Pre-proj_out CBraMod across all remaining 5 cohorts (2a, 2a_4class, 2b, weibo, cho)
      + diag_2a_bb.csv + explicit pre- vs post-proj_out audit CSV (cbramod_proj_audit.csv).
  2.2 True official published preprocessing baselines across all 6 benchmarks:
      - EEGPT official: Common Average Reference (CAR) + millivolt scaling (uV/1000) [+/- LSS]
      - REVE official : per-channel & global recording z-score + [-15, 15] clipping [+/- LSS]
  2.3 Clean within-cohort target-pool-size sweep holding subjects & held-out test sets fixed
      while varying ONLY unlabeled target pool size N_pool across the N_pool = C boundary:
      - Weibo2014 (C=60, n=10): N_pool in {10, 20, 40, 60, 79}
      - BCI IV 2a (C=22, n=9) : N_pool in {6, 12, 22, 44, 88, 144}
      evaluating alpha in {0.0, 0.5, 0.8, 1.0} with 5 stratified repeats per sub-sampled size.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from eeg_fm_align.alignment import apply_input_alignment, apply_latent_alignment, compute_mean_cov
from eeg_fm_align.datasets import get_subject_pool_test_split, load_dataset
from eeg_fm_align.fast_probe import fit_predict_logreg_gpu, fit_predict_ridge_gpu
from eeg_fm_align.fm_wrappers import EEGFoundationExtractor
from eeg_fm_align.pilot_alignment import compute_ts_features_subject
from eeg_fm_align.run_benchmark import CONDITIONS, MODEL_SIGMA, eval_loso_from_embeddings

RES1 = Path("eeg_fm_align/results")


def run_cbramod_preproj_updates() -> None:
    """2.1 Update CBraMod to true pre-proj_out encoder features across 2a/2a_4class/2b/weibo/cho + diag_2a_bb."""
    print("\n=== [Part 2.1] Updating CBraMod to pre-proj_out across 5 cohorts + diag_2a_bb ===", flush=True)

    # A. Patch diag_2a_bb.csv for CBraMod (Figure 1)
    diag_path = RES1 / "diag_2a_bb.csv"
    df_diag = pd.read_csv(diag_path)
    df_diag_keep = df_diag[df_diag["model"] != "cbramod"].copy()
    data2a = load_dataset("2a", band="bb", target_fs=200)
    subjects2a = sorted(np.unique(data2a["subject"]).tolist())
    X2a, y2a, p2a, t2a = {}, {}, {}, {}
    for s in subjects2a:
        m = data2a["subject"] == s
        X2a[s], y2a[s] = data2a["X"][m], data2a["y"][m]
        p2a[s], t2a[s] = get_subject_pool_test_split("2a", data2a["session"][m], y2a[s], seed=42)

    ext = EEGFoundationExtractor("cbramod", data2a["ch_names"], device="cuda")
    diag_rows = []
    for lat in ["none", "zscore"]:
        Z_src = {s: ext.extract(apply_input_alignment(X2a[s], np.ones(len(y2a[s]), dtype=bool), "raw_uv")) for s in subjects2a}
        Z_src_l = {s: apply_latent_alignment(Z_src[s], np.ones(len(y2a[s]), dtype=bool), lat) for s in subjects2a}
        for tgt in subjects2a:
            X_tr = np.concatenate([Z_src_l[s] for s in subjects2a if s != tgt], axis=0)
            y_tr = np.concatenate([y2a[s] for s in subjects2a if s != tgt], axis=0)
            Z_tl = apply_latent_alignment(Z_src[tgt], p2a[tgt], lat)
            p = fit_predict_logreg_gpu(X_tr, y_tr, Z_tl[t2a[tgt]], C=0.05)
            diag_rows.append(dict(dataset="2a", band="bb", model="cbramod", sigma=-1.0, alpha=-1.0, latent=lat, subject=tgt, acc=float((p.argmax(axis=1) == y2a[tgt][t2a[tgt]]).mean())))
    for sigma in [0.05, 0.2, 1.0]:
        for alpha in [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]:
            Z_src = {s: ext.extract(apply_input_alignment(X2a[s], np.ones(len(y2a[s]), dtype=bool), "shrunk_ea", alpha=alpha) * sigma) for s in subjects2a}
            Z_tgt = {s: ext.extract(apply_input_alignment(X2a[s], p2a[s], "shrunk_ea", alpha=alpha) * sigma) for s in subjects2a}
            for lat in ["none", "zscore"]:
                Z_src_l = {s: apply_latent_alignment(Z_src[s], np.ones(len(y2a[s]), dtype=bool), lat) for s in subjects2a}
                for tgt in subjects2a:
                    X_tr = np.concatenate([Z_src_l[s] for s in subjects2a if s != tgt], axis=0)
                    y_tr = np.concatenate([y2a[s] for s in subjects2a if s != tgt], axis=0)
                    Z_tl = apply_latent_alignment(Z_tgt[tgt], p2a[tgt], lat)
                    p = fit_predict_logreg_gpu(X_tr, y_tr, Z_tl[t2a[tgt]], C=0.05)
                    diag_rows.append(dict(dataset="2a", band="bb", model="cbramod", sigma=sigma, alpha=alpha, latent=lat, subject=tgt, acc=float((p.argmax(axis=1) == y2a[tgt][t2a[tgt]]).mean())))
    ext.release()
    pd.concat([df_diag_keep, pd.DataFrame(diag_rows)], ignore_index=True).to_csv(diag_path, index=False)
    print(f"  Updated {diag_path} with pre-proj_out CBraMod", flush=True)

    # B. Patch bench_{ds}_bb.csv for 2a, 2a_4class, 2b, weibo, cho (stroke already ran in Part 1!)
    # AND collect pre- vs post-proj_out audit across all 6 benchmarks
    audit_rows = []
    for ds in ["2a", "2a_4class", "2b", "weibo", "cho", "stroke"]:
        data = load_dataset(ds, band="bb", target_fs=200)
        subjects = sorted(np.unique(data["subject"]).tolist())
        X_by, y_by, pool_by, test_by = {}, {}, {}, {}
        for s in subjects:
            m = data["subject"] == s
            X_by[s], y_by[s] = data["X"][m], data["y"][m]
            pool_by[s], test_by[s] = get_subject_pool_test_split(ds, data["session"][m], y_by[s], seed=42)

        # TS-EA probs for fusion if patching bench CSV
        ts_src = {s: compute_ts_features_subject(X_by[s], np.ones(len(y_by[s]), dtype=bool), True) for s in subjects}
        ts_tgt = {s: compute_ts_features_subject(X_by[s], pool_by[s], True) for s in subjects}
        _, ts_probs = eval_loso_from_embeddings(ts_src, ts_tgt, y_by, pool_by, test_by, subjects, latent_mode="none", reg_scale=0.5)

        for variant in ["cbramod", "cbramod_postproj"]:
            if variant == "cbramod" and ds == "stroke":
                # Already freshly computed in Part 1, just read into audit_rows!
                df_st = pd.read_csv(RES1 / "bench_stroke_bb.csv")
                sub = df_st[df_st["model"] == "cbramod"]
                for _, r in sub.iterrows():
                    audit_rows.append(dict(dataset=ds, variant="pre_proj", condition=r["condition"], subject=int(r["subject"]), acc=float(r["acc"])))
                continue

            ext = EEGFoundationExtractor(variant, data["ch_names"], device="cuda")
            emb_cache = {}
            new_rows = []
            for cond_name, in_mode, alpha, use_sig, lat_mode in CONDITIONS:
                sig = 1.0
                key = (in_mode, alpha, sig)
                if key not in emb_cache:
                    Z_src, Z_tgt = {}, {}
                    for s in subjects:
                        if in_mode == "raw_uv":
                            Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "raw_uv")
                            Z_src[s] = ext.extract(Xs)
                            Z_tgt[s] = Z_src[s]
                        else:
                            Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), in_mode, alpha=alpha) * sig
                            Xt = apply_input_alignment(X_by[s], pool_by[s], in_mode, alpha=alpha) * sig
                            Z_src[s] = ext.extract(Xs)
                            Z_tgt[s] = ext.extract(Xt)
                    emb_cache[key] = (Z_src, Z_tgt)
                else:
                    Z_src, Z_tgt = emb_cache[key]

                accs, probs = eval_loso_from_embeddings(Z_src, Z_tgt, y_by, pool_by, test_by, subjects, latent_mode=lat_mode, reg_scale=1.0)
                fus_accs = {
                    s: float((((probs[s] + ts_probs[s]) * 0.5).argmax(axis=1) == y_by[s][test_by[s]]).mean())
                    for s in subjects
                }
                vtag = "pre_proj" if variant == "cbramod" else "post_proj"
                if cond_name in ("native", "std_ea", "scale_zscore", "scale_full_ea", "cpdsa"):
                    print(f"  [{ds:9s}|{vtag:9s}] {cond_name:13s} -> {np.mean(list(accs.values()))*100:5.2f}%", flush=True)
                for s in subjects:
                    audit_rows.append(dict(dataset=ds, variant=vtag, condition=cond_name, subject=s, acc=accs[s]))
                    if variant == "cbramod":
                        new_rows.append(dict(dataset=ds, band="bb", model="cbramod", condition=cond_name, subject=s, acc=accs[s]))
                        new_rows.append(dict(dataset=ds, band="bb", model="cbramod+TS", condition=cond_name, subject=s, acc=fus_accs[s]))

            ext.release()
            if variant == "cbramod":
                bpath = RES1 / f"bench_{ds}_bb.csv"
                df_b = pd.read_csv(bpath)
                df_b = df_b[~df_b["model"].isin(["cbramod", "cbramod+TS"])].copy()
                pd.concat([df_b, pd.DataFrame(new_rows)], ignore_index=True).to_csv(bpath, index=False)
                print(f"  Patched {bpath} with pre-proj_out CBraMod", flush=True)

    pd.DataFrame(audit_rows).to_csv(RES1 / "cbramod_proj_audit.csv", index=False)
    print(f"  Saved {RES1 / 'cbramod_proj_audit.csv'}", flush=True)


def run_official_preprocessing_baselines() -> None:
    """2.2 Evaluate published official preprocessing for EEGPT (CAR + mV) and REVE (z-score + clip [-15,15])."""
    print("\n=== [Part 2.2] Official Model Preprocessing Baselines across all 6 benchmarks ===", flush=True)
    rows = []
    specs = [
        ("eegpt", [
            ("eegpt_official",      "eegpt_official",       "none"),
            ("eegpt_official_latz", "eegpt_official",       "zscore"),
        ]),
        ("reve", [
            ("reve_official",            "reve_official",        "none"),
            ("reve_official_latz",       "reve_official",        "zscore"),
            ("reve_official_global",     "reve_official_global", "none"),
            ("reve_official_global_latz","reve_official_global", "zscore"),
        ]),
    ]

    for ds in ["2a", "2a_4class", "2b", "weibo", "cho", "stroke"]:
        data200 = load_dataset(ds, band="bb", target_fs=200)
        subjects = sorted(np.unique(data200["subject"]).tolist())
        y_by, pool_by, test_by = {}, {}, {}
        for s in subjects:
            m = data200["subject"] == s
            y_by[s] = data200["y"][m]
            pool_by[s], test_by[s] = get_subject_pool_test_split(ds, data200["session"][m], y_by[s], seed=42)

        for model_name, cond_list in specs:
            ext = EEGFoundationExtractor(model_name, data200["ch_names"], device="cuda")
            if ext.target_fs == 200:
                X_by = {s: data200["X"][data200["subject"] == s] for s in subjects}
            else:
                dfs = load_dataset(ds, band="bb", target_fs=ext.target_fs)
                X_by = {s: dfs["X"][dfs["subject"] == s] for s in subjects}

            emb_cache = {}
            for cname, imode, lmode in cond_list:
                if imode not in emb_cache:
                    Z_src, Z_tgt = {}, {}
                    for s in subjects:
                        Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), imode)
                        Xt = apply_input_alignment(X_by[s], pool_by[s], imode)
                        Z_src[s] = ext.extract(Xs)
                        Z_tgt[s] = ext.extract(Xt)
                    emb_cache[imode] = (Z_src, Z_tgt)
                else:
                    Z_src, Z_tgt = emb_cache[imode]

                accs, _ = eval_loso_from_embeddings(Z_src, Z_tgt, y_by, pool_by, test_by, subjects, latent_mode=lmode, reg_scale=1.0)
                print(f"  [{ds:9s}|{model_name:5s}] {cname:26s} -> {np.mean(list(accs.values()))*100:5.2f} +/- {np.std(list(accs.values()), ddof=1)*100:4.2f}%", flush=True)
                for s in subjects:
                    rows.append(dict(dataset=ds, band="bb", model=model_name, condition=cname, subject=s, acc=accs[s]))
            ext.release()

    out_csv = RES1 / "official_preprocessing_bench.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}", flush=True)


def stratified_subsample_mask(pool_mask: np.ndarray, y_s: np.ndarray, n_target: int, rng: np.random.Generator) -> np.ndarray:
    """Return a boolean mask selecting n_target trials from pool_mask (class-balanced when possible)."""
    pool_idx = np.where(pool_mask)[0]
    if n_target >= len(pool_idx):
        return pool_mask.copy()
    classes = np.unique(y_s[pool_idx])
    per_c = n_target // len(classes)
    rem = n_target - per_c * len(classes)
    chosen = []
    for ci, c in enumerate(classes):
        c_idx = pool_idx[y_s[pool_idx] == c]
        k = min(len(c_idx), per_c + (1 if ci < rem else 0))
        chosen.append(rng.choice(c_idx, size=k, replace=False))
    sub_mask = np.zeros_like(pool_mask, dtype=bool)
    sub_mask[np.concatenate(chosen)] = True
    return sub_mask


def run_within_cohort_pool_size_sweep() -> None:
    """2.3 Clean within-cohort target-pool-size sweep crossing N_pool = C on Weibo (C=60) & 2a (C=22)."""
    print("\n=== [Part 2.3] Within-Cohort Target-Pool-Size Sweep (Weibo C=60 & BCI IV 2a C=22) ===", flush=True)
    sweep_plan = [
        ("2a",    [6, 12, 22, 44, 88, 144]),
        ("weibo", [10, 20, 40, 60, 79]),
    ]
    alphas = [0.0, 0.5, 0.8, 1.0]
    n_repeats = 5
    rows = []

    for ds, pool_sizes in sweep_plan:
        data200 = load_dataset(ds, band="bb", target_fs=200)
        subjects = sorted(np.unique(data200["subject"]).tolist())
        C = len(data200["ch_names"])
        y_by, pool_by, test_by = {}, {}, {}
        for s in subjects:
            m = data200["subject"] == s
            y_by[s] = data200["y"][m]
            pool_by[s], test_by[s] = get_subject_pool_test_split(ds, data200["session"][m], y_by[s], seed=42)

        # Precompute exact covariance diagnostics kappa(R_alpha) for each (N_pool, alpha)
        X200_by = {s: data200["X"][data200["subject"] == s] for s in subjects}

        for model_name in ["labram", "eegpt", "reve"]:
            t0 = time.time()
            ext = EEGFoundationExtractor(model_name, data200["ch_names"], device="cuda")
            sig = MODEL_SIGMA[model_name]
            if ext.target_fs == 200:
                X_by = X200_by
            else:
                dfs = load_dataset(ds, band="bb", target_fs=ext.target_fs)
                X_by = {s: dfs["X"][dfs["subject"] == s] for s in subjects}

            for alpha in alphas:
                # 1. Source embeddings at this alpha (computed ONCE, reused for all N_pool & repeats!)
                Z_src_al = {}
                for s in subjects:
                    Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "shrunk_ea", alpha=alpha) * sig
                    Zs = ext.extract(Xs)
                    Z_src_al[s] = apply_latent_alignment(Zs, np.ones(len(y_by[s]), dtype=bool), mode="zscore")

                # 2. Sweep unlabeled target pool sizes N_pool holding subjects & test_by[tgt] FIXED
                for npool in pool_sizes:
                    max_pool = min(int(pool_by[s].sum()) for s in subjects)
                    reps = 1 if npool >= max_pool else n_repeats
                    subj_accs = []
                    kappas = []
                    for tgt in subjects:
                        X_tr = np.concatenate([Z_src_al[s] for s in subjects if s != tgt], axis=0)
                        y_tr = np.concatenate([y_by[s] for s in subjects if s != tgt], axis=0)
                        y_te = y_by[tgt][test_by[tgt]]

                        rep_accs = []
                        rep_kappas = []
                        for rep in range(reps):
                            rng = np.random.default_rng(2026 + tgt * 97 + npool * 13 + rep)
                            sub_pool = stratified_subsample_mask(pool_by[tgt], y_by[tgt], npool, rng)

                            # Compute condition number on this exact sub-sampled pool
                            cov = compute_mean_cov(X200_by[tgt][sub_pool])
                            cov_a = (1.0 - alpha) * np.diag(np.diag(cov)) + alpha * cov
                            w = np.linalg.eigvalsh(0.5 * (cov_a + cov_a.T))
                            w = np.maximum(w, 1e-10)
                            rep_kappas.append(float(w.max() / w.min()))

                            # Align ONLY sub_pool + test_by[tgt] trials to avoid wasted FM passes
                            active_mask = sub_pool | test_by[tgt]
                            active_idx = np.where(active_mask)[0]
                            sub_pool_local = sub_pool[active_idx]
                            test_local = test_by[tgt][active_idx]

                            Xt_active = apply_input_alignment(X_by[tgt][active_idx], sub_pool_local, "shrunk_ea", alpha=alpha) * sig
                            Zt_active = ext.extract(Xt_active)
                            Zt_al = apply_latent_alignment(Zt_active, sub_pool_local, mode="zscore")

                            preds, _ = fit_predict_ridge_gpu(X_tr, y_tr, Zt_al[test_local], reg_scale=1.0)
                            rep_accs.append(float((preds == y_te).mean()))

                        acc_mean = float(np.mean(rep_accs))
                        kap_med = float(np.median(rep_kappas))
                        subj_accs.append(acc_mean)
                        kappas.append(kap_med)
                        rows.append(dict(
                            dataset=ds, n_chans=C, model=model_name, alpha=alpha,
                            n_pool=npool, pool_ch_ratio=npool / C, subject=tgt,
                            acc=acc_mean, median_kappa=kap_med, n_repeats=reps,
                        ))

                    print(
                        f"  [{ds:5s}(C={C:2d})|{model_name:6s}] alpha={alpha:.1f} N_pool={npool:3d} (N/C={npool/C:4.2f}) "
                        f"-> acc={np.mean(subj_accs)*100:5.2f}% | med_kappa={np.median(kappas):7.1f}",
                        flush=True,
                    )

            print(f"  Finished {ds}/{model_name} in {time.time()-t0:.1f}s", flush=True)
            ext.release()

    out_csv = RES1 / "ablation_pool_size.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}", flush=True)


def main() -> None:
    t0 = time.time()
    run_cbramod_preproj_updates()
    run_official_preprocessing_baselines()
    run_within_cohort_pool_size_sweep()
    print(f"\n=== REVISION PART 2 COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
