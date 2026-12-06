"""Complete 52/52 Cho2017 Update Across BOTH Paper #1 (Offline) and Paper #2 (Online).

Run AFTER complete_cho52.py has updated data/cache/cho.npz & eeg_fm_align/cache_bb/cho_bb.npz
to all 52 subjects (1..52). Updates EVERY Cho2017 CSV in-place across both papers:
  Paper #1:
    1. bench_cho_bb.csv
    2. official_preprocessing_bench.csv (patch cho)
    3. cbramod_proj_audit.csv (patch cho)
    4. ablation_mi_band.csv (patch cho)
    5. deep_baselines_mi.csv (patch cho)
    6. deep_baselines_bb.csv (patch/append cho)
    7. reve_lora_cho.csv (epochs=8, alpha=0.8)
  Paper #2:
    8. online_summary_cho.csv & online_trials_cho.csv.gz (+ append_scpdsa)
    9. online_eegpt_matched_controls.csv (patch cho)
   10. online_multiseed_cho.csv (5 random arrival permutations)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eeg_fm_align.alignment import apply_input_alignment, apply_latent_alignment
from eeg_fm_align.datasets import get_subject_pool_test_split, load_dataset
from eeg_fm_align.fast_probe import fit_predict_ridge_gpu
from eeg_fm_align.fm_wrappers import EEGFoundationExtractor
from eeg_fm_align.pilot_alignment import compute_ts_features_subject
from eeg_fm_align.run_benchmark import CONDITIONS, MODEL_SIGMA, eval_loso_from_embeddings, run_benchmark
from eeg_fm_align.run_deep_baselines import run_deep_suite
from eeg_fm_align.run_reve_lora import run_reve_lora_benchmark
from eeg_fm_align.run_revision3_noncho import run_broadband_cnns, run_multiseed_online
from eeg_fm_online.run_online_bench import prepare_chronological_stream, run_online_benchmark
from eeg_fm_online.run_scpdsa_and_cho import append_scpdsa
from eeg_fm_online.streaming_align import causal_input_stream

RES1 = REPO_ROOT / "eeg_fm_align" / "results"
RES2 = REPO_ROOT / "eeg_fm_online" / "results"


def patch_cho_official() -> None:
    print("\n=== [Cho-52 | 2/10] Patching official_preprocessing_bench.csv ===", flush=True)
    csv_p = RES1 / "official_preprocessing_bench.csv"
    df_keep = pd.read_csv(csv_p)
    df_keep = df_keep[df_keep["dataset"] != "cho"].copy()

    data200 = load_dataset("cho", band="bb", target_fs=200)
    subjects = sorted(np.unique(data200["subject"]).tolist())
    assert len(subjects) == 52, f"Expected 52 Cho subjects, got {len(subjects)}"
    y_by, pool_by, test_by = {}, {}, {}
    for s in subjects:
        m = data200["subject"] == s
        y_by[s] = data200["y"][m]
        pool_by[s], test_by[s] = get_subject_pool_test_split("cho", data200["session"][m], y_by[s], seed=42)

    specs = [
        ("eegpt", [("eegpt_official", "eegpt_official", "none"), ("eegpt_official_latz", "eegpt_official", "zscore")]),
        ("reve", [
            ("reve_official", "reve_official", "none"),
            ("reve_official_latz", "reve_official", "zscore"),
            ("reve_official_global", "reve_official_global", "none"),
            ("reve_official_global_latz", "reve_official_global", "zscore"),
        ]),
    ]
    rows = []
    for model_name, cond_list in specs:
        ext = EEGFoundationExtractor(model_name, data200["ch_names"], device="cuda")
        if ext.target_fs == 200:
            X_by = {s: data200["X"][data200["subject"] == s] for s in subjects}
        else:
            dfs = load_dataset("cho", band="bb", target_fs=ext.target_fs)
            X_by = {s: dfs["X"][dfs["subject"] == s] for s in subjects}
        cache = {}
        for cname, imode, lmode in cond_list:
            if imode not in cache:
                Z_src = {s: ext.extract(apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), imode)) for s in subjects}
                Z_tgt = {s: ext.extract(apply_input_alignment(X_by[s], pool_by[s], imode)) for s in subjects}
                cache[imode] = (Z_src, Z_tgt)
            Z_src, Z_tgt = cache[imode]
            accs, _ = eval_loso_from_embeddings(Z_src, Z_tgt, y_by, pool_by, test_by, subjects, latent_mode=lmode, reg_scale=1.0)
            print(f"  [cho52|{model_name:5s}] {cname:26s} -> {np.mean(list(accs.values()))*100:5.2f}%", flush=True)
            for s in subjects:
                rows.append(dict(dataset="cho", band="bb", model=model_name, condition=cname, subject=s, acc=accs[s]))
        ext.release()
    pd.concat([df_keep, pd.DataFrame(rows)], ignore_index=True).to_csv(csv_p, index=False)


def patch_cho_cbramod_audit() -> None:
    print("\n=== [Cho-52 | 3/10] Patching cbramod_proj_audit.csv ===", flush=True)
    csv_p = RES1 / "cbramod_proj_audit.csv"
    df_keep = pd.read_csv(csv_p)
    df_keep = df_keep[df_keep["dataset"] != "cho"].copy()

    rows = []
    # pre_proj already computed in bench_cho_bb.csv
    df_b = pd.read_csv(RES1 / "bench_cho_bb.csv")
    for _, r in df_b[df_b["model"] == "cbramod"].iterrows():
        rows.append(dict(dataset="cho", variant="pre_proj", condition=r["condition"], subject=int(r["subject"]), acc=float(r["acc"])))

    # post_proj
    data = load_dataset("cho", band="bb", target_fs=200)
    subjects = sorted(np.unique(data["subject"]).tolist())
    X_by, y_by, pool_by, test_by = {}, {}, {}, {}
    for s in subjects:
        m = data["subject"] == s
        X_by[s], y_by[s] = data["X"][m], data["y"][m]
        pool_by[s], test_by[s] = get_subject_pool_test_split("cho", data["session"][m], y_by[s], seed=42)

    ext = EEGFoundationExtractor("cbramod_postproj", data["ch_names"], device="cuda")
    cache = {}
    for cond_name, in_mode, alpha, _, lat_mode in CONDITIONS:
        key = (in_mode, alpha)
        if key not in cache:
            Z_src, Z_tgt = {}, {}
            for s in subjects:
                if in_mode == "raw_uv":
                    Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "raw_uv")
                    Z_src[s] = ext.extract(Xs)
                    Z_tgt[s] = Z_src[s]
                else:
                    Z_src[s] = ext.extract(apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), in_mode, alpha=alpha))
                    Z_tgt[s] = ext.extract(apply_input_alignment(X_by[s], pool_by[s], in_mode, alpha=alpha))
            cache[key] = (Z_src, Z_tgt)
        Z_src, Z_tgt = cache[key]
        accs, _ = eval_loso_from_embeddings(Z_src, Z_tgt, y_by, pool_by, test_by, subjects, latent_mode=lat_mode)
        for s in subjects:
            rows.append(dict(dataset="cho", variant="post_proj", condition=cond_name, subject=s, acc=accs[s]))
    ext.release()
    pd.concat([df_keep, pd.DataFrame(rows)], ignore_index=True).to_csv(csv_p, index=False)


def patch_cho_mi_band() -> None:
    print("\n=== [Cho-52 | 4/10] Patching ablation_mi_band.csv ===", flush=True)
    csv_p = RES1 / "ablation_mi_band.csv"
    df_keep = pd.read_csv(csv_p)
    df_keep = df_keep[df_keep["dataset"] != "cho"].copy()

    data = load_dataset("cho", band="mi", target_fs=200)
    subjects = sorted(np.unique(data["subject"]).tolist())
    X_by, y_by, pool_by, test_by = {}, {}, {}, {}
    for s in subjects:
        m = data["subject"] == s
        X_by[s], y_by[s] = data["X"][m], data["y"][m]
        pool_by[s], test_by[s] = get_subject_pool_test_split("cho", data["session"][m], y_by[s], seed=42)

    rows = []
    ts_src = {s: compute_ts_features_subject(X_by[s], np.ones(len(y_by[s]), dtype=bool), True) for s in subjects}
    ts_tgt = {s: compute_ts_features_subject(X_by[s], pool_by[s], True) for s in subjects}
    ts_accs, _ = eval_loso_from_embeddings(ts_src, ts_tgt, y_by, pool_by, test_by, subjects, latent_mode="none", reg_scale=0.5)
    print(f"  [cho52|mi] TS-EA -> {np.mean(list(ts_accs.values()))*100:5.2f}%", flush=True)
    for s, a in ts_accs.items():
        rows.append(dict(dataset="cho", band="mi", model="TS-EA", condition="ea", subject=s, acc=a))

    for model_name in ["labram", "reve"]:
        ext = EEGFoundationExtractor(model_name, data["ch_names"], device="cuda")
        sig = MODEL_SIGMA[model_name]
        for cname, imode, alpha, lmode in [
            ("native", "raw_uv", 0.0, "none"),
            ("std_ea", "shrunk_ea", 1.0, "none"),
            ("scale_zscore", "shrunk_ea", 0.0, "zscore"),
            ("cpdsa", "shrunk_ea", 0.8, "zscore"),
        ]:
            Z_src, Z_tgt = {}, {}
            for s in subjects:
                if imode == "raw_uv":
                    Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "raw_uv")
                    Z_src[s] = ext.extract(Xs)
                    Z_tgt[s] = Z_src[s]
                else:
                    Z_src[s] = ext.extract(apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), imode, alpha=alpha) * sig)
                    Z_tgt[s] = ext.extract(apply_input_alignment(X_by[s], pool_by[s], imode, alpha=alpha) * sig)
            accs, _ = eval_loso_from_embeddings(Z_src, Z_tgt, y_by, pool_by, test_by, subjects, latent_mode=lmode)
            print(f"  [cho52|mi] {model_name:6s} {cname:12s} -> {np.mean(list(accs.values()))*100:5.2f}%", flush=True)
            for s, a in accs.items():
                rows.append(dict(dataset="cho", band="mi", model=model_name, condition=cname, subject=s, acc=a))
        ext.release()
    pd.concat([df_keep, pd.DataFrame(rows)], ignore_index=True).to_csv(csv_p, index=False)


def patch_cho_online_eegpt_matched() -> None:
    print("\n=== [Cho-52 | 9/10] Patching online_eegpt_matched_controls.csv ===", flush=True)
    csv_p = RES2 / "online_eegpt_matched_controls.csv"
    df_keep = pd.read_csv(csv_p)
    df_keep = df_keep[df_keep["dataset"] != "cho"].copy()

    data = load_dataset("cho", band="bb", target_fs=256)
    subjects = sorted(np.unique(data["subject"]).tolist())
    X_by, y_by, sess_by = {}, {}, {}
    for s in subjects:
        m = data["subject"] == s
        xs, ys, ss = prepare_chronological_stream("cho", data["X"][m], data["y"][m], data["session"][m], s)
        X_by[s], y_by[s], sess_by[s] = xs, ys, ss

    ext = EEGFoundationExtractor("eegpt", data["ch_names"], device="cuda")
    rows = []
    for mname, src_sig, tgt_mode, tgt_sig in [
        ("online_ea_unit", 1.0, "online_ea", 1.0),
        ("online_ea_scaled", 0.05, "online_ea_scaled", 0.05),
    ]:
        Z_src = {s: ext.extract(apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "shrunk_ea", alpha=1.0) * src_sig) for s in subjects}
        c_all = []
        for tgt in subjects:
            src_list = [s for s in subjects if s != tgt]
            R_dummy = np.eye(X_by[tgt].shape[1], dtype=np.float64)
            Xt_al, kappas = causal_input_stream(X_by[tgt], R_dummy, mode=tgt_mode, sigma_m=tgt_sig, eta_min=0.0)
            Zt = ext.extract(Xt_al)
            X_tr = np.concatenate([Z_src[s] for s in src_list], axis=0)
            y_tr = np.concatenate([y_by[s] for s in src_list], axis=0)
            preds, _ = fit_predict_ridge_gpu(X_tr, y_tr, Zt, reg_scale=1.0)
            corr = (preds == y_by[tgt]).astype(np.float32)
            c_all.append(corr.mean())
            rows.append(dict(
                dataset="cho", model="eegpt", method=mname, subject=tgt,
                acc_1_10=float(corr[:10].mean()), acc_1_20=float(corr[:20].mean()),
                acc_1_40=float(corr[:40].mean()), acc_all=float(corr.mean()),
                acc_sess2=np.nan, kappa_1_10=float(np.nanmedian(kappas[:10])), kappa_all=float(np.nanmedian(kappas)),
            ))
        print(f"  [cho52|eegpt|{mname:16s}] All={np.mean(c_all)*100:5.2f}%", flush=True)
    ext.release()
    pd.concat([df_keep, pd.DataFrame(rows)], ignore_index=True).to_csv(csv_p, index=False)


if __name__ == "__main__":
    t_start = time.time()
    # 1. Paper 1 main benchmark on 52/52 Cho
    print("\n=== [Cho-52 | 1/10] Running bench_cho_bb.csv ===", flush=True)
    run_benchmark("cho", band="bb", models=["cbramod", "labram", "eegpt", "reve"], out_dir=RES1)
    # 2-4. Official preproc, CBraMod audit, MI-band ablation
    patch_cho_official()
    patch_cho_cbramod_audit()
    patch_cho_mi_band()
    # 5-6. Deep CNNs (MI-band + Broadband) on 52/52 Cho
    print("\n=== [Cho-52 | 5/10] Patching deep_baselines_mi.csv ===", flush=True)
    df_dmi = pd.read_csv(RES1 / "deep_baselines_mi.csv")
    df_dmi[df_dmi["dataset"] != "cho"].to_csv(RES1 / "deep_baselines_mi.csv", index=False)
    run_deep_suite(["cho"], ["eegnet", "shallow", "eacnn"], RES1 / "deep_baselines_mi.csv", epochs=30)

    print("\n=== [Cho-52 | 6/10] Appending Cho to deep_baselines_bb.csv ===", flush=True)
    if (RES1 / "deep_baselines_bb.csv").exists():
        df_dbb = pd.read_csv(RES1 / "deep_baselines_bb.csv")
        df_dbb[df_dbb["dataset"] != "cho"].to_csv(RES1 / "deep_baselines_bb.csv", index=False)
    run_broadband_cnns(["cho"], RES1 / "deep_baselines_bb.csv", epochs=30)

    # 8-10. Paper 2 online benchmark + S-CPDSA + matched EEGPT + 5-seed Cho (fast! run before heavy LoRA)
    print("\n=== [Cho-52 | 8/10] Running Paper 2 online benchmark on 52/52 Cho ===", flush=True)
    run_online_benchmark("cho", ["labram", "eegpt", "reve"], RES2)
    append_scpdsa("cho", ["labram", "eegpt", "reve"], RES2)
    patch_cho_online_eegpt_matched()
    print("\n=== [Cho-52 | 10/10] Running 5-seed online streaming on 52/52 Cho ===", flush=True)
    run_multiseed_online(["cho"], RES2 / "online_multiseed_cho.csv")

    # 7. Paper 1 REVE Top-6 LoRA on 52/52 Cho (epochs=8 matching exact paper protocol)
    print("\n=== [Cho-52 | 7/10] Running REVE Top-6 LoRA on 52/52 Cho (epochs=8) ===", flush=True)
    run_reve_lora_benchmark("cho", ["cpdsa_auto"], split_layer=16, r=8, epochs=8, out_csv=RES1 / "reve_lora_cho.csv")

    print(f"\nALL CHO-52 UPDATES COMPLETE in {(time.time()-t_start)/60:.1f} min!", flush=True)
