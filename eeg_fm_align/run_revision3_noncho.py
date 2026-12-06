"""Round-3 Non-Cho GPU Experiments (runs in parallel with Cho2017 5-subject download):
  1. Broadband (0.5-45 Hz) end-to-end CNN baselines (EEGNet, ShallowConvNet, EA-CNN, EA+AdaBN)
     on 2a, 2a_4class, 2b, weibo, stroke -> eeg_fm_align/results/deep_baselines_bb.csv
  2. Unified fixed alpha=0.8 REVE Top-6 LoRA on deduplicated Acute Stroke (n=47)
     with 3-way readout (lora_head, lora_ridge_nolss, lora_ridge_lss)
     -> eeg_fm_align/results/reve_lora_stroke_a08.csv
  3. Multi-seed (5 random arrival permutations) online streaming on Weibo & Stroke
     across all 3 FMs (labram, eegpt, reve) -> eeg_fm_online/results/online_multiseed_noncho.csv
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

from eeg_fm_align.alignment import apply_input_alignment, apply_latent_alignment
from eeg_fm_align.datasets import get_subject_pool_test_split, load_dataset
from eeg_fm_align.fast_probe import fit_predict_ridge_gpu
from eeg_fm_align.fm_wrappers import EEGFoundationExtractor
from eeg_fm_align.run_benchmark import MODEL_SIGMA
from eeg_fm_align.run_deep_baselines import build_model, predict_crops, reestimate_bn
from eeg_fm_align.run_reve_lora import REVETopLoRA, encode_top_embeddings, extract_reve_stem
from eeg_fm_online.streaming_align import causal_input_stream, causal_latent_stream

RES1 = REPO_ROOT / "eeg_fm_align" / "results"
RES2 = REPO_ROOT / "eeg_fm_online" / "results"


def run_broadband_cnns(datasets: list[str], out_csv: Path, epochs: int = 30) -> None:
    print("\n=== [1/3] Broadband (0.5-45 Hz) End-to-End CNN Baselines (EA + AdaBN) ===", flush=True)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    rows = []
    if out_csv.exists():
        ex = pd.read_csv(out_csv)
        rows = ex.to_dict("records")
        done = set(zip(ex["dataset"].astype(str), ex["model"].astype(str)))
    else:
        done = set()

    for ds in datasets:
        data = load_dataset(ds, band="bb", target_fs=200)
        subjects = sorted(np.unique(data["subject"]).tolist())
        n_chans, n_times = data["X"].shape[1], data["X"].shape[2]
        n_classes = data["n_classes"]

        X_src_ea, X_tgt_ea, y_by, pool_by, test_by = {}, {}, {}, {}, {}
        for s in subjects:
            m = data["subject"] == s
            Xs, ys = data["X"][m], data["y"][m]
            pm, tm = get_subject_pool_test_split(ds, data["session"][m], ys, seed=42)
            X_src_ea[s] = apply_input_alignment(Xs, np.ones(len(ys), dtype=bool), "ea")
            X_tgt_ea[s] = apply_input_alignment(Xs, pm, "ea")
            y_by[s], pool_by[s], test_by[s] = ys, pm, tm

        for arch in ["eegnet", "shallow", "eacnn"]:
            if (ds, arch) in done:
                print(f"  [skip] {ds}/{arch}", flush=True)
                continue
            t0 = time.time()
            crop_len = 400 if arch == "eacnn" else None
            in_T = crop_len if crop_len is not None else n_times
            accs = []
            for tgt in subjects:
                torch.manual_seed(42 + tgt)
                np.random.seed(42 + tgt)
                model = build_model(arch, n_chans, in_T, n_classes).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

                X_tr = np.concatenate([X_src_ea[s] for s in subjects if s != tgt], axis=0)
                y_tr = np.concatenate([y_by[s] for s in subjects if s != tgt], axis=0)
                X_pool = X_tgt_ea[tgt][pool_by[tgt]]
                X_te = X_tgt_ea[tgt][test_by[tgt]]
                y_te = y_by[tgt][test_by[tgt]]

                xtr_t = torch.from_numpy(X_tr).to(device)
                ytr_t = torch.from_numpy(y_tr).to(device)
                N_tr = len(y_tr)
                bs = 128 if N_tr < 4000 else 256

                model.train()
                for _ in range(epochs):
                    perm = torch.randperm(N_tr, device=device)
                    for i in range(0, N_tr, bs):
                        idx = perm[i : i + bs]
                        xb = xtr_t[idx]
                        if crop_len is not None:
                            st = int(torch.randint(0, n_times - crop_len + 1, (1,)).item())
                            xb = xb[:, :, st : st + crop_len]
                        opt.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(model(xb), ytr_t[idx])
                        loss.backward()
                        opt.step()
                    sched.step()
                del xtr_t, ytr_t

                reestimate_bn(model, X_pool, crop_len, device)
                pred = predict_crops(model, X_te, crop_len, device)
                a = float((pred == y_te).mean())
                accs.append(a)
                rows.append(dict(dataset=ds, band="bb", model=arch, condition="ea_adabn", subject=tgt, acc=a))

            print(f"  [BB-CNN|{ds:9s}|{arch:8s}] {np.mean(accs)*100:5.2f} +/- {np.std(accs, ddof=1)*100:4.1f}% ({time.time()-t0:.1f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out_csv, index=False)


def run_stroke_lora_a08(out_csv: Path) -> None:
    print("\n=== [2/3] Unified Fixed alpha=0.8 REVE Top-6 LoRA on Deduplicated Acute Stroke (n=47) ===", flush=True)
    if out_csv.exists():
        print(f"  [exists] {out_csv}", flush=True)
        return
    from braindecode.models import REVE

    t0 = time.time()
    device = "cuda"
    data = load_dataset("stroke", band="bb", target_fs=200)
    subjects = sorted(np.unique(data["subject"]).tolist())
    n_chans, n_classes = len(data["ch_names"]), data["n_classes"]
    chs_info = [{"ch_name": c} for c in data["ch_names"]]

    X_by, y_by, pool_by, test_by = {}, {}, {}, {}
    for s in subjects:
        m = data["subject"] == s
        X_by[s], y_by[s] = data["X"][m], data["y"][m]
        pool_by[s], test_by[s] = get_subject_pool_test_split("stroke", data["session"][m], data["y"][m], seed=42)

    reve = REVE.from_pretrained(
        "brain-bzh/reve-base", n_chans=n_chans, n_times=800, sfreq=200, n_outputs=n_classes, chs_info=chs_info
    ).to(device).eval()
    split_layer = 16
    top_template = nn.ModuleList([copy.deepcopy(reve.transformer.layers[i]).cpu() for i in range(split_layer, 22)])

    H_src, H_tgt = {}, {}
    for s in subjects:
        Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "shrunk_ea", alpha=0.8)
        Xt = apply_input_alignment(X_by[s], pool_by[s], "shrunk_ea", alpha=0.8)
        H_src[s] = extract_reve_stem(reve, Xs, split_layer, batch_size=32, device=device)
        H_tgt[s] = extract_reve_stem(reve, Xt, split_layer, batch_size=32, device=device)
    n_patches = H_src[subjects[0]].shape[1] // n_chans
    del reve
    torch.cuda.empty_cache()

    rows, ah, ar0, ar1 = [], [], [], []
    bs_tr, epochs = 64, 12
    for tgt in subjects:
        torch.manual_seed(42 + tgt)
        np.random.seed(42 + tgt)
        top = REVETopLoRA(top_template, n_chans=n_chans, n_patches=n_patches, n_classes=n_classes, r=8, drop=0.35).to(device)
        trainable = [p for p in top.parameters() if p.requires_grad]
        n_tr_p = sum(p.numel() for p in trainable)
        opt = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        src_list = [s for s in subjects if s != tgt]
        H_tr = np.concatenate([H_src[s] for s in src_list], axis=0)
        y_tr = np.concatenate([y_by[s] for s in src_list], axis=0)
        H_te = H_tgt[tgt][test_by[tgt]]
        y_te = y_by[tgt][test_by[tgt]]

        top.train()
        for _ in range(epochs):
            perm = np.random.permutation(len(y_tr))
            for i in range(0, len(y_tr), bs_tr):
                idx = perm[i : i + bs_tr]
                hb = torch.from_numpy(H_tr[idx]).to(device, dtype=torch.float32)
                yb = torch.from_numpy(y_tr[idx]).to(device, dtype=torch.long)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(top(hb), yb, label_smoothing=0.05)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
            sched.step()

        top.eval()
        with torch.no_grad():
            hb = torch.from_numpy(H_te).to(device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_h = top(hb).argmax(dim=-1).cpu().numpy()
        acc_h = float((pred_h == y_te).mean())

        Z_src_raw = [encode_top_embeddings(top, H_src[s], batch_size=128, device=device) for s in src_list]
        Z_tgt_raw = encode_top_embeddings(top, H_tgt[tgt], batch_size=128, device=device)

        pred_r0, _ = fit_predict_ridge_gpu(np.concatenate(Z_src_raw, axis=0), y_tr, Z_tgt_raw[test_by[tgt]], reg_scale=1.0)
        acc_r0 = float((pred_r0 == y_te).mean())

        Z_tr_lss = np.concatenate([apply_latent_alignment(Zs, np.ones(len(Zs), dtype=bool), "zscore") for Zs in Z_src_raw], axis=0)
        Z_tgt_lss = apply_latent_alignment(Z_tgt_raw, pool_by[tgt], "zscore")
        pred_r1, _ = fit_predict_ridge_gpu(Z_tr_lss, y_tr, Z_tgt_lss[test_by[tgt]], reg_scale=1.0)
        acc_r1 = float((pred_r1 == y_te).mean())

        ah.append(acc_h); ar0.append(acc_r0); ar1.append(acc_r1)
        for rname, aval in [("lora_head", acc_h), ("lora_ridge_nolss", acc_r0), ("lora_lss", acc_r1)]:
            rows.append(dict(dataset="stroke", model="reve_lora", condition="cpdsa_a0.8", readout=rname, subject=tgt, acc=aval, trainable_params=n_tr_p))
        del top, opt
        torch.cuda.empty_cache()

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(
        f"  [Stroke LoRA a=0.8] head={np.mean(ah)*100:5.2f}% | ridge_noLSS={np.mean(ar0)*100:5.2f}% | "
        f"ridge+LSS={np.mean(ar1)*100:5.2f}% ({time.time()-t0:.1f}s)",
        flush=True,
    )


def run_multiseed_online(datasets: list[str], out_csv: Path, seed_bases: list[int] = [1000, 2000, 3000, 4000, 5000]) -> None:
    print(f"\n=== [3/3] Multi-Seed (5 Permutations) Online Streaming on {datasets} ===", flush=True)
    rows = []
    for ds in datasets:
        data200 = load_dataset(ds, band="bb", target_fs=200)
        subjects = sorted(np.unique(data200["subject"]).tolist())
        C = len(data200["ch_names"])
        R_dummy = np.eye(C, dtype=np.float64)

        for mname in ["labram", "eegpt", "reve"]:
            t0 = time.time()
            ext = EEGFoundationExtractor(mname, data200["ch_names"], device="cuda")
            sig = MODEL_SIGMA[mname]
            d_use = data200 if ext.target_fs == 200 else load_dataset(ds, band="bb", target_fs=ext.target_fs)

            # Precompute source embeddings ONCE (source is order-invariant!)
            X_orig, y_orig = {}, {}
            Z_src_a08_raw, Z_src_a08_lss, Z_src_ea_scaled = {}, {}, {}
            for s in subjects:
                m = d_use["subject"] == s
                X_orig[s], y_orig[s] = d_use["X"][m], d_use["y"][m]
                Xs08 = apply_input_alignment(X_orig[s], np.ones(len(y_orig[s]), dtype=bool), "shrunk_ea", alpha=0.8) * sig
                Z08 = ext.extract(Xs08, pool="chan_mean")
                Z_src_a08_raw[s] = Z08
                Z_src_a08_lss[s] = apply_latent_alignment(Z08, np.ones(len(Z08), dtype=bool), "zscore")

                Xs10 = apply_input_alignment(X_orig[s], np.ones(len(y_orig[s]), dtype=bool), "shrunk_ea", alpha=1.0) * sig
                Z_src_ea_scaled[s] = ext.extract(Xs10, pool="chan_mean")

            # Evaluate 5 arrival permutations for scpdsa_ema vs online_ea_scaled (matched sigma_m)
            for sb in seed_bases:
                acc_our, acc_ea = [], []
                for tgt in subjects:
                    src_list = [s for s in subjects if s != tgt]
                    rng = np.random.default_rng(sb + int(tgt))
                    perm = rng.permutation(len(y_orig[tgt]))
                    Xt_p = X_orig[tgt][perm]
                    yt_p = y_orig[tgt][perm]

                    # S-CPDSA-EMA
                    mu_src = np.mean([Z_src_a08_raw[s].mean(axis=0) for s in src_list], axis=0)
                    var_src = np.mean([Z_src_a08_raw[s].var(axis=0) for s in src_list], axis=0)
                    Xt_al, _ = causal_input_stream(Xt_p, R_dummy, mode="online_shrunk_fixed", sigma_m=sig, alpha_max=0.8, eta_min=0.02)
                    Zt_raw = ext.extract(Xt_al, pool="chan_mean")
                    Zt_al = causal_latent_stream(Zt_raw, mu_src, var_src, mode="bsdsa", m0=10.0, eta_min=0.02)
                    X_tr = np.concatenate([Z_src_a08_lss[s] for s in src_list], axis=0)
                    y_tr = np.concatenate([y_orig[s] for s in src_list], axis=0)
                    p_our, _ = fit_predict_ridge_gpu(X_tr, y_tr, Zt_al, reg_scale=1.0)
                    a_our = float((p_our == yt_p).mean())

                    # Matched Online-EA (sigma_m / sigma_m)
                    Xt_ea, _ = causal_input_stream(Xt_p, R_dummy, mode="online_ea_scaled", sigma_m=sig, eta_min=0.0)
                    Zt_ea = ext.extract(Xt_ea, pool="chan_mean")
                    X_tr_ea = np.concatenate([Z_src_ea_scaled[s] for s in src_list], axis=0)
                    p_ea, _ = fit_predict_ridge_gpu(X_tr_ea, y_tr, Zt_ea, reg_scale=1.0)
                    a_ea = float((p_ea == yt_p).mean())

                    acc_our.append(a_our); acc_ea.append(a_ea)
                    rows.append(dict(dataset=ds, model=mname, seed_base=sb, method="scpdsa_ema", subject=tgt, acc_all=a_our))
                    rows.append(dict(dataset=ds, model=mname, seed_base=sb, method="online_ea_scaled", subject=tgt, acc_all=a_ea))

            ext.release()
            df_cur = pd.DataFrame(rows)
            g_our = df_cur[(df_cur.dataset == ds) & (df_cur.model == mname) & (df_cur.method == "scpdsa_ema")].groupby("seed_base")["acc_all"].mean() * 100
            g_ea = df_cur[(df_cur.dataset == ds) & (df_cur.model == mname) & (df_cur.method == "online_ea_scaled")].groupby("seed_base")["acc_all"].mean() * 100
            print(
                f"  [5-Seed|{ds:6s}|{mname:6s}] S-CPDSA-EMA={g_our.mean():.2f}+/-{g_our.std(ddof=1):.2f}% | "
                f"O-EA(matched)={g_ea.mean():.2f}+/-{g_ea.std(ddof=1):.2f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )
            df_cur.to_csv(out_csv, index=False)


if __name__ == "__main__":
    run_broadband_cnns(["2a", "2a_4class", "2b", "weibo", "stroke"], RES1 / "deep_baselines_bb.csv", epochs=30)
    run_multiseed_online(["weibo", "stroke"], RES2 / "online_multiseed_noncho.csv")
    run_stroke_lora_a08(RES1 / "reve_lora_stroke_a08.csv")
    print("\nALL ROUND-3 NON-CHO EXPERIMENTS COMPLETE!", flush=True)
