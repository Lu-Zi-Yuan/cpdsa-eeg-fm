"""Round-2 Revision Experiments for Paper #1 (Offline CP-DSA).

Runs all four missing controls/measurements cleanly and reproducibly:
  1. Build 8-30 Hz MI-band cache for BCI IV 2a 4-class (data/cache/2a_4class.npz)
     and evaluate offline 8-30 Hz TS-EA on 2a_4class -> results/tsea_2a_4class_mi.csv.
  2. Decoupled REVE-LoRA readout ablation across ALL 6 benchmarks (unified fixed
     alpha=0.8 everywhere, plus stroke alpha=0.0 for transparent comparison),
     saving THREE readouts from the exact same LoRA model per fold:
       - lora_head        : AdamW neural linear head
       - lora_ridge_nolss : closed-form Ridge on raw LoRA embeddings (no LSS)
       - lora_ridge_lss   : closed-form Ridge on LSS-normalized LoRA embeddings
     -> results/reve_lora_decoupled.csv.
  3. Held-out test-set latent centroid drift decomposition (fitting LSS strictly
     on calibration pool_by[s] and measuring residual subj_var_frac on held-out
     test_by[s]) across all 4 frozen FMs on 2a, Weibo, and deduplicated Stroke,
     plus exact empirical rank & condition numbers of unregularized pool covariances
     -> results/latent_drift_heldout.csv, results/empirical_rank_cond.csv.
  4. Offline CP-DSA CPU wall-clock timing benchmark (median & p95 ms/subject)
     for Stage 1 + Stage 2 across all montages and embedding dimensions
     -> results/offline_timing.csv.
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eeg_fm_align.alignment import (
    apply_input_alignment,
    apply_latent_alignment,
)
from eeg_fm_align.datasets import (
    CACHE_MI_DIR,
    CH_NAMES,
    get_subject_pool_test_split,
    load_dataset,
)
from eeg_fm_align.fast_probe import fit_predict_ridge_gpu
from eeg_fm_align.fm_wrappers import EEGFoundationExtractor
from eeg_fm_align.run_benchmark import MODEL_SIGMA
from eeg_fm_align.run_reve_lora import (
    REVETopLoRA,
    encode_top_embeddings,
    extract_reve_stem,
)

OUT_DIR = REPO_ROOT / "eeg_fm_align" / "results"


def step1_build_2a_4class_mi_and_tsea() -> None:
    print("\n=== [1/4] Building 2a_4class 8-30 Hz MI cache & running TS-EA ===", flush=True)
    mi_path = CACHE_MI_DIR / "2a_4class.npz"
    if not mi_path.exists():
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        from common import get_dataset, setup_paths
        from moabb.paradigms import MotorImagery

        setup_paths()
        ds, *_ = get_dataset("2a")
        par = MotorImagery(n_classes=4, fmin=8.0, fmax=30.0, tmin=0.0, tmax=4.0, resample=250.0)
        X, labels, meta = par.get_data(ds)
        _, y = np.unique(np.asarray(labels), return_inverse=True)
        X = X[:, :, :1000].astype(np.float32)
        np.savez_compressed(
            mi_path,
            X=X,
            y=y.astype(np.int64),
            subject=meta["subject"].to_numpy().astype(np.int64),
            session=meta["session"].astype(str).to_numpy(),
            ch=np.array(CH_NAMES["2a_4class"]),
        )
        print(f"Saved {mi_path}: X={X.shape}, classes={np.bincount(y)}", flush=True)
    else:
        print(f"[exists] {mi_path}", flush=True)

    # Evaluate offline leak-free TS-EA (8-30 Hz) on 2a_4class
    data = load_dataset("2a_4class", band="mi", target_fs=200)
    subjects = sorted(np.unique(data["subject"]).tolist())
    X_by, y_by, pool_by, test_by = {}, {}, {}, {}
    for s in subjects:
        m = data["subject"] == s
        X_by[s] = data["X"][m]
        y_by[s] = data["y"][m]
        pool_by[s], test_by[s] = get_subject_pool_test_split("2a_4class", data["session"][m], data["y"][m], seed=42)

    def ts_feats(X_in: np.ndarray, ref_mask: np.ndarray) -> np.ndarray:
        X_ea = apply_input_alignment(X_in, ref_mask, "ea")
        X64 = X_ea.astype(np.float64)
        N, C, T = X64.shape
        covs = np.einsum("nct,ndt->ncd", X64, X64) / T
        iu = np.triu_indices(C)
        scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
        feats = np.empty((N, len(iu[0])), dtype=np.float32)
        for i in range(N):
            tr = max(np.trace(covs[i]) / C, 1e-10)
            ci = 0.95 * covs[i] + 0.05 * tr * np.eye(C)
            w, v = np.linalg.eigh(0.5 * (ci + ci.T))
            logc = (v * np.log(np.maximum(w, 1e-10))) @ v.T
            feats[i] = (logc[iu] * scale).astype(np.float32)
        return feats

    F_src = {s: ts_feats(X_by[s], np.ones(len(y_by[s]), dtype=bool)) for s in subjects}
    F_tgt = {s: ts_feats(X_by[s], pool_by[s]) for s in subjects}
    rows = []
    for tgt in subjects:
        src_list = [s for s in subjects if s != tgt]
        X_tr = np.concatenate([F_src[s] for s in src_list], axis=0)
        y_tr = np.concatenate([y_by[s] for s in src_list], axis=0)
        preds, _ = fit_predict_ridge_gpu(X_tr, y_tr, F_tgt[tgt][test_by[tgt]], reg_scale=0.5)
        acc = float((preds == y_by[tgt][test_by[tgt]]).mean())
        rows.append(dict(dataset="2a_4class", model="TS-EA", band="mi", subject=tgt, acc=acc))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "tsea_2a_4class_mi.csv", index=False)
    print(f"2a_4class TS-EA (8-30 Hz): {df['acc'].mean()*100:.2f} +/- {df['acc'].std(ddof=1)*100:.2f}%", flush=True)


def step2_reve_lora_decoupled() -> None:
    print("\n=== [2/4] Running Decoupled REVE-LoRA Readout + Unified Fixed alpha=0.8 ===", flush=True)
    from braindecode.models import REVE

    device = "cuda"
    split_layer = 16
    r = 8
    epochs = 12
    lr = 3e-4

    # All 6 benchmarks at fixed alpha=0.8, plus stroke at alpha=0.0 for exact comparison
    jobs = [
        ("2a", [("cpdsa_a0.8", 0.8)]),
        ("2a_4class", [("cpdsa_a0.8", 0.8)]),
        ("2b", [("cpdsa_a0.8", 0.8)]),
        ("weibo", [("cpdsa_a0.8", 0.8)]),
        ("cho", [("cpdsa_a0.8", 0.8)]),
        ("stroke", [("cpdsa_a0.8", 0.8), ("cpdsa_a0.0", 0.0)]),
    ]

    all_rows = []
    out_csv = OUT_DIR / "reve_lora_decoupled.csv"

    for dataset_name, cond_list in jobs:
        t_ds = time.time()
        data = load_dataset(dataset_name, band="bb", target_fs=200)
        subjects = sorted(np.unique(data["subject"]).tolist())
        n_chans = len(data["ch_names"])
        n_classes = data["n_classes"]
        chs_info = [{"ch_name": c} for c in data["ch_names"]]

        X_by, y_by, pool_by, test_by = {}, {}, {}, {}
        for s in subjects:
            m = data["subject"] == s
            X_by[s] = data["X"][m]
            y_by[s] = data["y"][m]
            pool_by[s], test_by[s] = get_subject_pool_test_split(dataset_name, data["session"][m], data["y"][m], seed=42)

        reve = REVE.from_pretrained(
            "brain-bzh/reve-base",
            n_chans=n_chans,
            n_times=800,
            sfreq=200,
            n_outputs=n_classes,
            chs_info=chs_info,
        ).to(device).eval()
        top_template = nn.ModuleList([copy.deepcopy(reve.transformer.layers[i]).cpu() for i in range(split_layer, 22)])
        bs_stem = 8 if n_chans > 30 else 32
        bs_tr = 32 if n_chans > 30 else (128 if len(data["y"]) > 6000 else 64)

        for cname, alpha in cond_list:
            t0 = time.time()
            H_src, H_tgt = {}, {}
            for s in subjects:
                Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "shrunk_ea", alpha=alpha)
                Xt = apply_input_alignment(X_by[s], pool_by[s], "shrunk_ea", alpha=alpha)
                H_src[s] = extract_reve_stem(reve, Xs, split_layer, batch_size=bs_stem, device=device)
                H_tgt[s] = extract_reve_stem(reve, Xt, split_layer, batch_size=bs_stem, device=device)
            n_patches = H_src[subjects[0]].shape[1] // n_chans
            reve.cpu()
            torch.cuda.empty_cache()

            ah, ar0, ar1 = [], [], []
            n_trainable = 0
            for tgt in subjects:
                torch.manual_seed(42 + tgt)
                np.random.seed(42 + tgt)
                top = REVETopLoRA(top_template, n_chans=n_chans, n_patches=n_patches, n_classes=n_classes, r=r, drop=0.35).to(device)
                trainable = [p for p in top.parameters() if p.requires_grad]
                n_trainable = sum(p.numel() for p in trainable)
                opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=2e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

                src_list = [s for s in subjects if s != tgt]
                H_tr = np.concatenate([H_src[s] for s in src_list], axis=0)
                y_tr = np.concatenate([y_by[s] for s in src_list], axis=0)
                H_te = H_tgt[tgt][test_by[tgt]]
                y_te = y_by[tgt][test_by[tgt]]

                N_tr = len(y_tr)
                top.train()
                for _ in range(epochs):
                    perm = np.random.permutation(N_tr)
                    for i in range(0, N_tr, bs_tr):
                        idx = perm[i : i + bs_tr]
                        hb = torch.from_numpy(H_tr[idx]).to(device, dtype=torch.float32)
                        yb = torch.from_numpy(y_tr[idx]).to(device, dtype=torch.long)
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            logits = top(hb)
                            loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        opt.step()
                    sched.step()

                top.eval()
                # A. Direct neural head
                preds_h = []
                with torch.no_grad():
                    for i in range(0, len(H_te), bs_tr):
                        hb = torch.from_numpy(H_te[i : i + bs_tr]).to(device, dtype=torch.float32)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            lg = top(hb)
                        preds_h.append(lg.argmax(dim=-1).cpu().numpy())
                acc_h = float((np.concatenate(preds_h) == y_te).mean())

                # Encode LoRA embeddings ONCE for both Ridge readouts
                Z_src_raw_list = [encode_top_embeddings(top, H_src[s], batch_size=bs_tr * 2, device=device) for s in src_list]
                Z_tgt_raw = encode_top_embeddings(top, H_tgt[tgt], batch_size=bs_tr * 2, device=device)

                # B. Ridge WITHOUT LSS (isolates classifier replacement alone!)
                Z_tr_raw = np.concatenate(Z_src_raw_list, axis=0)
                pred_r0, _ = fit_predict_ridge_gpu(Z_tr_raw, y_tr, Z_tgt_raw[test_by[tgt]], reg_scale=1.0)
                acc_r0 = float((pred_r0 == y_te).mean())

                # C. Ridge WITH LSS (isolates LSS on fixed Ridge readout!)
                Z_tr_lss = np.concatenate(
                    [apply_latent_alignment(Zs, np.ones(len(Zs), dtype=bool), "zscore") for Zs in Z_src_raw_list],
                    axis=0,
                )
                Z_tgt_lss = apply_latent_alignment(Z_tgt_raw, pool_by[tgt], "zscore")
                pred_r1, _ = fit_predict_ridge_gpu(Z_tr_lss, y_tr, Z_tgt_lss[test_by[tgt]], reg_scale=1.0)
                acc_r1 = float((pred_r1 == y_te).mean())

                ah.append(acc_h)
                ar0.append(acc_r0)
                ar1.append(acc_r1)
                for rname, aval in [("lora_head", acc_h), ("lora_ridge_nolss", acc_r0), ("lora_ridge_lss", acc_r1)]:
                    all_rows.append(
                        dict(
                            dataset=dataset_name,
                            model="reve_lora",
                            condition=cname,
                            alpha=alpha,
                            readout=rname,
                            subject=tgt,
                            acc=aval,
                            trainable_params=n_trainable,
                        )
                    )
                del top, opt
                torch.cuda.empty_cache()

            print(
                f"  [{dataset_name:9s}|{cname:10s}] head={np.mean(ah)*100:5.2f}% | "
                f"ridge_noLSS={np.mean(ar0)*100:5.2f}% | ridge+LSS={np.mean(ar1)*100:5.2f}% "
                f"({time.time()-t0:.1f}s)",
                flush=True,
            )
            reve.to(device)

        del reve
        torch.cuda.empty_cache()
        # Checkpoint after each dataset
        pd.DataFrame(all_rows).to_csv(out_csv, index=False)
        print(f"  checkpoint saved ({dataset_name} done in {time.time()-t_ds:.1f}s)", flush=True)

    print(f"Saved {out_csv}", flush=True)


def _between_subj_var_frac(Z_by_subj: dict[int, np.ndarray]) -> float:
    Z_all = np.concatenate(list(Z_by_subj.values()), axis=0).astype(np.float64)
    g_mean = Z_all.mean(axis=0, keepdims=True)
    tot_var = float(np.mean(np.sum((Z_all - g_mean) ** 2, axis=1)))
    if tot_var <= 1e-12:
        return 0.0
    n_tot = len(Z_all)
    btw = 0.0
    for Zs in Z_by_subj.values():
        mu_s = Zs.astype(np.float64).mean(axis=0, keepdims=True)
        btw += (len(Zs) / n_tot) * float(np.sum((mu_s - g_mean) ** 2))
    return btw / tot_var


def step3_heldout_latent_drift_and_rank() -> None:
    print("\n=== [3/4] Held-out Test-Set Latent Centroid Drift & Empirical Covariance Rank ===", flush=True)
    rank_rows = []
    drift_rows = []

    for ds in ["2a", "weibo", "stroke"]:
        data200 = load_dataset(ds, band="bb", target_fs=200)
        subjects = sorted(np.unique(data200["subject"]).tolist())
        C = len(data200["ch_names"])

        # Empirical rank & condition number of unregularized pool covariance
        ranks, k_raw, k_a08 = [], [], []
        for s in subjects:
            m = data200["subject"] == s
            Xs = data200["X"][m]
            pm, _ = get_subject_pool_test_split(ds, data200["session"][m], data200["y"][m], seed=42)
            Xp = Xs[pm].astype(np.float64)
            Xp = Xp - Xp.mean(axis=-1, keepdims=True)
            R = np.einsum("nct,ndt->cd", Xp, Xp) / (Xp.shape[0] * Xp.shape[2])
            R = 0.5 * (R + R.T)
            ranks.append(int(np.linalg.matrix_rank(R)))
            w = np.linalg.eigvalsh(R)
            k_raw.append(float(w.max() / max(w.min(), 1e-12)))
            R08 = 0.2 * np.diag(np.diag(R)) + 0.8 * R
            w08 = np.linalg.eigvalsh(0.5 * (R08 + R08.T))
            k_a08.append(float(w08.max() / max(w08.min(), 1e-12)))
            rank_rows.append(
                dict(
                    dataset=ds,
                    subject=s,
                    n_chans=C,
                    n_pool=int(pm.sum()),
                    rank_raw=ranks[-1],
                    kappa_raw=k_raw[-1],
                    kappa_a08=k_a08[-1],
                )
            )
        print(
            f"  [Rank|{ds:6s}] C={C:2d} | full-rank={sum(r == C for r in ranks)}/{len(ranks)} | "
            f"median kappa_raw={np.median(k_raw):.1f} | median kappa_a0.8={np.median(k_a08):.1f}",
            flush=True,
        )

        # Held-out test-set latent centroid drift across all 4 frozen FMs at alpha=0.8
        for model_name in ["cbramod", "labram", "eegpt", "reve"]:
            ext = EEGFoundationExtractor(model_name, data200["ch_names"], device="cuda")
            d_use = data200 if ext.target_fs == 200 else load_dataset(ds, band="bb", target_fs=ext.target_fs)
            sig = MODEL_SIGMA[model_name]

            Z_te_raw, Z_te_lss, Z_pool_raw, Z_pool_lss = {}, {}, {}, {}
            for s in subjects:
                m = d_use["subject"] == s
                Xs = d_use["X"][m]
                pm, tm = get_subject_pool_test_split(ds, d_use["session"][m], d_use["y"][m], seed=42)
                Xal = apply_input_alignment(Xs, pm, "shrunk_ea", alpha=0.8) * sig
                Z = ext.extract(Xal, pool="chan_mean")
                Zl = apply_latent_alignment(Z, pm, mode="zscore")
                Z_pool_raw[s] = Z[pm]
                Z_pool_lss[s] = Zl[pm]
                Z_te_raw[s] = Z[tm]
                Z_te_lss[s] = Zl[tm]
            ext.release()

            vf_pool_raw = _between_subj_var_frac(Z_pool_raw)
            vf_pool_lss = _between_subj_var_frac(Z_pool_lss)
            vf_te_raw = _between_subj_var_frac(Z_te_raw)
            vf_te_lss = _between_subj_var_frac(Z_te_lss)
            drift_rows.append(
                dict(
                    dataset=ds,
                    model=model_name,
                    alpha=0.8,
                    pool_var_frac_raw=vf_pool_raw,
                    pool_var_frac_lss=vf_pool_lss,
                    test_var_frac_raw=vf_te_raw,
                    test_var_frac_lss=vf_te_lss,
                )
            )
            print(
                f"  [Drift|{ds:6s}|{model_name:7s}] pool: {vf_pool_raw*100:5.1f}% -> {vf_pool_lss*100:4.2f}% | "
                f"held-out test: {vf_te_raw*100:5.1f}% -> {vf_te_lss*100:5.2f}%",
                flush=True,
            )

    pd.DataFrame(rank_rows).to_csv(OUT_DIR / "empirical_rank_cond.csv", index=False)
    pd.DataFrame(drift_rows).to_csv(OUT_DIR / "latent_drift_heldout.csv", index=False)
    print("Saved empirical_rank_cond.csv & latent_drift_heldout.csv", flush=True)


def step4_offline_timing_benchmark() -> None:
    print("\n=== [4/4] Offline CP-DSA CPU Wall-Clock Timing Benchmark ===", flush=True)
    # Embedding dims D = C*200 (CBraMod/LaBraM), 2048 (EEGPT), C*512 (REVE)
    rng = np.random.default_rng(42)
    rows = []
    for ds in ["2b", "cho", "2a", "stroke", "weibo"]:
        data = load_dataset(ds, band="bb", target_fs=200)
        subjects = sorted(np.unique(data["subject"]).tolist())
        C = len(data["ch_names"])
        s0 = subjects[0]
        m0 = data["subject"] == s0
        Xs0 = data["X"][m0]
        pm0, _ = get_subject_pool_test_split(ds, data["session"][m0], data["y"][m0], seed=42)

        # Warmup
        for _ in range(10):
            _ = apply_input_alignment(Xs0, pm0, "shrunk_ea", alpha=0.8)

        # Measure Stage 1 across real subjects (5 repeats each)
        t_s1 = []
        for s in subjects[: min(len(subjects), 15)]:
            m = data["subject"] == s
            Xs = data["X"][m]
            pm, _ = get_subject_pool_test_split(ds, data["session"][m], data["y"][m], seed=42)
            for _ in range(5):
                t0 = time.perf_counter()
                _ = apply_input_alignment(Xs, pm, "shrunk_ea", alpha=0.8)
                t_s1.append((time.perf_counter() - t0) * 1000.0)

        # Measure Stage 2 LSS for REVE (largest D = 512*C) and EEGPT (D = 2048)
        for mname, D in [("eegpt", 2048), ("labram", 200 * C), ("reve", 512 * C)]:
            Z_sim = rng.standard_normal((len(Xs0), D)).astype(np.float32)
            for _ in range(5):
                _ = apply_latent_alignment(Z_sim, pm0, "zscore")
            t_s2 = []
            for _ in range(40):
                t0 = time.perf_counter()
                _ = apply_latent_alignment(Z_sim, pm0, "zscore")
                t_s2.append((time.perf_counter() - t0) * 1000.0)
            s1_med, s1_p95 = float(np.median(t_s1)), float(np.percentile(t_s1, 95))
            s2_med, s2_p95 = float(np.median(t_s2)), float(np.percentile(t_s2, 95))
            rows.append(
                dict(
                    dataset=ds,
                    n_chans=C,
                    n_trials_subj=int(len(Xs0)),
                    n_pool=int(pm0.sum()),
                    model=mname,
                    embed_dim=D,
                    stage1_med_ms=s1_med,
                    stage1_p95_ms=s1_p95,
                    stage2_med_ms=s2_med,
                    stage2_p95_ms=s2_p95,
                    total_med_ms=s1_med + s2_med,
                    total_p95_ms=s1_p95 + s2_p95,
                )
            )
            print(
                f"  [Timing|{ds:6s}|{mname:6s}] C={C:2d} D={D:5d} N={len(Xs0):3d} | "
                f"S1={s1_med:5.2f}ms (p95 {s1_p95:5.2f}) | S2={s2_med:5.2f}ms | Tot={s1_med+s2_med:5.2f}ms/subj",
                flush=True,
            )

    pd.DataFrame(rows).to_csv(OUT_DIR / "offline_timing.csv", index=False)
    print("Saved offline_timing.csv", flush=True)


if __name__ == "__main__":
    step1_build_2a_4class_mi_and_tsea()
    step4_offline_timing_benchmark()
    step3_heldout_latent_drift_and_rank()
    step2_reve_lora_decoupled()
    print("\nALL PAPER 1 REVISION-2 EXPERIMENTS COMPLETE!", flush=True)
