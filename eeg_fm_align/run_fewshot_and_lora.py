"""Few-shot calibration budget curves (k = 0..32) and LoRA fine-tuning ablation.

Evaluates:
  1. Few-shot calibration curves on 2a (k=0,2,4,8,16,32) and acute stroke (k=0,2,4,8; 50 patients)
     comparing frozen REVE-base & LaBraM under Native, Standard EA, and CP-DSA vs. classical TS-EA
     (both target-only and pooled source+target with 50% target weight).
  2. Lightweight LoRA fine-tuning (rank r=4 on Transformer attention QKV projections) on 2a & stroke
     with Native vs. Standard EA vs. CP-DSA input alignment, recording accuracy, trainable params,
     VRAM, and wall-clock time on RTX 4060.
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from eeg_fm_align.alignment import apply_input_alignment, apply_latent_alignment
from eeg_fm_align.datasets import get_subject_pool_test_split, load_dataset
from eeg_fm_align.fast_probe import fit_predict_ridge_gpu
from eeg_fm_align.fm_wrappers import EEGFoundationExtractor
from eeg_fm_align.pilot_alignment import compute_ts_features_subject
from eeg_fm_align.run_benchmark import MODEL_SIGMA


def sample_k_per_class(y_pool: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Return local indices into pool selecting k trials per class without replacement."""
    idxs = []
    for c in np.unique(y_pool):
        c_idx = np.where(y_pool == c)[0]
        chosen = rng.choice(c_idx, size=min(k, len(c_idx)), replace=False)
        idxs.append(chosen)
    return np.concatenate(idxs)


def run_fewshot(
    dataset_name: str,
    band: str,
    ks: list[int],
    n_repeats: int,
    models: list[str],
    out_csv: Path,
) -> None:
    print(f"\n=== FEW-SHOT CALIBRATION: {dataset_name} ({band}), ks={ks}, repeats={n_repeats} ===", flush=True)
    data = load_dataset(dataset_name, band=band, target_fs=200)
    subjects = sorted(np.unique(data["subject"]).tolist())
    X_by, y_by, pool_by, test_by = {}, {}, {}, {}
    for s in subjects:
        m = data["subject"] == s
        X_by[s] = data["X"][m]
        y_by[s] = data["y"][m]
        pool_by[s], test_by[s] = get_subject_pool_test_split(dataset_name, data["session"][m], data["y"][m], seed=42)

    rows = []

    def eval_embedding_fewshot(
        label_model: str,
        label_cond: str,
        Z_src: dict[int, np.ndarray],
        Z_tgt: dict[int, np.ndarray],
        lat_mode: str,
        reg_scale: float = 1.0,
    ) -> None:
        Z_src_al = {
            s: apply_latent_alignment(Z_src[s], np.ones(len(y_by[s]), dtype=bool), mode=lat_mode)
            for s in subjects
        }
        Z_tgt_al = {
            s: apply_latent_alignment(Z_tgt[s], pool_by[s], mode=lat_mode)
            for s in subjects
        }
        for k in ks:
            subj_accs_pool, subj_accs_tgt = [], []
            for tgt in subjects:
                X_src_all = np.concatenate([Z_src_al[s] for s in subjects if s != tgt], axis=0)
                y_src_all = np.concatenate([y_by[s] for s in subjects if s != tgt], axis=0)
                Z_pool = Z_tgt_al[tgt][pool_by[tgt]]
                y_pool = y_by[tgt][pool_by[tgt]]
                Z_te = Z_tgt_al[tgt][test_by[tgt]]
                y_te = y_by[tgt][test_by[tgt]]

                if k == 0:
                    preds, _ = fit_predict_ridge_gpu(X_src_all, y_src_all, Z_te, reg_scale=reg_scale)
                    a = float((preds == y_te).mean())
                    subj_accs_pool.append(a)
                    rows.append(dict(dataset=dataset_name, band=band, model=label_model, condition=label_cond, regime="pooled", k=0, subject=tgt, acc=a))
                    continue

                reps_pool, reps_tgt = [], []
                for rep in range(n_repeats):
                    rng = np.random.default_rng(1000 + tgt * 37 + k * 7 + rep)
                    idx = sample_k_per_class(y_pool, k, rng)
                    X_k, y_k = Z_pool[idx], y_pool[idx]

                    # Target-only
                    preds_t, _ = fit_predict_ridge_gpu(X_k, y_k, Z_te, reg_scale=reg_scale)
                    reps_tgt.append(float((preds_t == y_te).mean()))

                    # Pooled source + target (target carries 50% total weight, fixed a priori)
                    X_comb = np.concatenate([X_src_all, X_k], axis=0)
                    y_comb = np.concatenate([y_src_all, y_k], axis=0)
                    w_src = np.full(len(y_src_all), 0.5 / len(y_src_all), dtype=np.float32)
                    w_tgt = np.full(len(y_k), 0.5 / len(y_k), dtype=np.float32)
                    sw = np.concatenate([w_src, w_tgt])
                    preds_p, _ = fit_predict_ridge_gpu(X_comb, y_comb, Z_te, reg_scale=reg_scale, sample_weight=sw)
                    reps_pool.append(float((preds_p == y_te).mean()))

                ap_mean = float(np.mean(reps_pool))
                at_mean = float(np.mean(reps_tgt))
                subj_accs_pool.append(ap_mean)
                subj_accs_tgt.append(at_mean)
                rows.append(dict(dataset=dataset_name, band=band, model=label_model, condition=label_cond, regime="pooled", k=k, subject=tgt, acc=ap_mean))
                rows.append(dict(dataset=dataset_name, band=band, model=label_model, condition=label_cond, regime="target_only", k=k, subject=tgt, acc=at_mean))

            if k == 0:
                print(f"  [{label_model:8s}|{label_cond:10s}] k={k:2d}: zero-cal={np.mean(subj_accs_pool)*100:5.2f}%", flush=True)
            else:
                print(f"  [{label_model:8s}|{label_cond:10s}] k={k:2d}: pooled={np.mean(subj_accs_pool)*100:5.2f}%  tgt_only={np.mean(subj_accs_tgt)*100:5.2f}%", flush=True)

    # 1. Classical TS-EA baseline (on 8-30 Hz MI band if available for strongest classical baseline, else current band)
    ts_src = {s: compute_ts_features_subject(X_by[s], np.ones(len(y_by[s]), dtype=bool), True) for s in subjects}
    ts_tgt = {s: compute_ts_features_subject(X_by[s], pool_by[s], True) for s in subjects}
    eval_embedding_fewshot("TS-EA", "ea", ts_src, ts_tgt, lat_mode="none", reg_scale=0.5)

    # 2. Foundation Models: native vs std_ea vs scale_zscore (alpha=0) vs cpdsa (alpha=0.8)
    conds = [
        ("native",       "raw_uv",    0.0, False, "none"),
        ("std_ea",       "shrunk_ea", 1.0, False, "none"),
        ("scale_zscore", "shrunk_ea", 0.0, True,  "zscore"),
        ("cpdsa",        "shrunk_ea", 0.8, True,  "zscore"),
    ]
    for model_name in models:
        ext = EEGFoundationExtractor(model_name, data["ch_names"], device="cuda")
        if ext.target_fs == 200:
            Xm_by = X_by
        else:
            dfs = load_dataset(dataset_name, band=band, target_fs=ext.target_fs)
            Xm_by = {s: dfs["X"][dfs["subject"] == s] for s in subjects}

        sigma_m = MODEL_SIGMA[model_name]
        for cname, imode, alpha, use_sig, lmode in conds:
            sig = sigma_m if use_sig else 1.0
            Z_src, Z_tgt = {}, {}
            for s in subjects:
                if imode == "raw_uv":
                    Xs = apply_input_alignment(Xm_by[s], np.ones(len(y_by[s]), dtype=bool), "raw_uv")
                    Z_src[s] = ext.extract(Xs)
                    Z_tgt[s] = Z_src[s]
                else:
                    Xs = apply_input_alignment(Xm_by[s], np.ones(len(y_by[s]), dtype=bool), imode, alpha=alpha) * sig
                    Xt = apply_input_alignment(Xm_by[s], pool_by[s], imode, alpha=alpha) * sig
                    Z_src[s] = ext.extract(Xs)
                    Z_tgt[s] = ext.extract(Xt)
            eval_embedding_fewshot(model_name, cname, Z_src, Z_tgt, lat_mode=lmode, reg_scale=1.0)
        ext.release()

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}", flush=True)


class LoRALinear(nn.Module):
    """Minimal self-contained LoRA wrapper for any nn.Linear layer (rank r, alpha=2r)."""

    def __init__(self, base: nn.Linear, r: int = 4, lora_alpha: float = 8.0, dropout: float = 0.1):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = lora_alpha / r
        self.drop = nn.Dropout(dropout)
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight + (self.B @ self.A) * self.scale

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.drop(x), self.weight, self.bias)


def inject_lora_labram(model: nn.Module, r: int = 4) -> int:
    """Freeze entire LaBraM backbone and inject LoRA into all Transformer qkv & proj layers."""
    for p in model.parameters():
        p.requires_grad = False
    n_injected = 0
    for blk in model.blocks:
        if hasattr(blk, "attn"):
            for attr in ("qkv", "proj"):
                lin = getattr(blk.attn, attr, None)
                if isinstance(lin, nn.Linear):
                    setattr(blk.attn, attr, LoRALinear(lin, r=r, lora_alpha=2.0 * r))
                    n_injected += 1
    return n_injected


def run_lora_ablation_2a(out_csv: Path, epochs: int = 12, r: int = 4, lr: float = 3e-4) -> None:
    """Compare Frozen Linear Probe vs. LoRA Fine-Tuning on LaBraM (BCI IV 2a bb, LOSO)."""
    print(f"\n=== LoRA FINE-TUNING ABLATION: LaBraM on 2a (bb), r={r}, epochs={epochs} ===", flush=True)
    from braindecode.models import Labram

    data = load_dataset("2a", band="bb", target_fs=200)
    subjects = sorted(np.unique(data["subject"]).tolist())
    chs = [c.upper() for c in data["ch_names"]]
    X_by, y_by, pool_by, test_by = {}, {}, {}, {}
    for s in subjects:
        m = data["subject"] == s
        X_by[s] = data["X"][m]
        y_by[s] = data["y"][m]
        pool_by[s], test_by[s] = get_subject_pool_test_split("2a", data["session"][m], data["y"][m], seed=42)

    base_model = Labram.from_pretrained("braindecode/labram-pretrained").cpu().eval()
    base_model.patch_embed[0].n_patchs = 4
    base_model.temporal_embedding = nn.Parameter(base_model.temporal_embedding[:, :5, :].clone())

    configs = [
        ("native",    "raw_uv",    0.0),
        ("std_ea",    "shrunk_ea", 1.0),
        ("cpdsa_0.8", "shrunk_ea", 0.8),
    ]
    rows = []
    device = "cuda"

    for cname, imode, alpha in configs:
        t0 = time.time()
        # Pre-align inputs per subject cleanly (leak-free!)
        X_src_al, X_tgt_al = {}, {}
        for s in subjects:
            if imode == "raw_uv":
                X_src_al[s] = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "raw_uv")
                X_tgt_al[s] = X_src_al[s]
            else:
                X_src_al[s] = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), imode, alpha=alpha)
                X_tgt_al[s] = apply_input_alignment(X_by[s], pool_by[s], imode, alpha=alpha)

        accs = []
        for tgt in subjects:
            torch.manual_seed(42 + tgt)
            m = copy.deepcopy(base_model).to(device)
            inject_lora_labram(m, r=r)
            head = nn.Linear(len(chs) * 200, 2).to(device)
            trainable = [p for p in m.parameters() if p.requires_grad] + list(head.parameters())
            n_train_params = sum(p.numel() for p in trainable)
            opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            X_tr = np.concatenate([X_src_al[s] for s in subjects if s != tgt], axis=0)
            y_tr = np.concatenate([y_by[s] for s in subjects if s != tgt], axis=0)
            X_te = X_tgt_al[tgt][test_by[tgt]]
            y_te = y_by[tgt][test_by[tgt]]

            ds_tr = torch.utils.data.TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
            loader = torch.utils.data.DataLoader(ds_tr, batch_size=48, shuffle=True)

            m.train()
            head.train()
            for ep in range(epochs):
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h = m(xb, return_patch_tokens=True, ch_names=chs)
                        h = h.view(xb.shape[0], len(chs), -1, 200).mean(dim=2).flatten(1)
                        logits = head(h)
                        loss = F.cross_entropy(logits, yb)
                    loss.backward()
                    opt.step()
                sched.step()

            m.eval()
            head.eval()
            preds = []
            with torch.no_grad():
                for i in range(0, len(X_te), 64):
                    xb = torch.from_numpy(X_te[i : i + 64]).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h = m(xb, return_patch_tokens=True, ch_names=chs)
                        h = h.view(xb.shape[0], len(chs), -1, 200).mean(dim=2).flatten(1)
                        logits = head(h)
                    preds.append(logits.argmax(dim=-1).cpu().numpy())
            pred = np.concatenate(preds)
            a = float((pred == y_te).mean())
            accs.append(a)
            rows.append(dict(dataset="2a", band="bb", model="labram_lora", condition=cname, subject=tgt, acc=a, trainable_params=n_train_params))
            del m, head, opt
            torch.cuda.empty_cache()

        print(f"  [LaBraM-LoRA r={r}] {cname:10s} -> mean={np.mean(accs)*100:5.2f}%  (dt={time.time()-t0:.1f}s, trainable={n_train_params:,})", flush=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fewshot_2a", "fewshot_stroke", "lora_2a", "all"], default="all")
    args = ap.parse_args()
    if args.mode in ("fewshot_2a", "all"):
        run_fewshot("2a", "bb", [0, 2, 4, 8, 16, 32], 5, ["labram", "eegpt", "reve"], Path("eeg_fm_align/results/fewshot_2a_bb.csv"))
    if args.mode in ("fewshot_stroke", "all"):
        run_fewshot("stroke", "bb", [0, 2, 4, 8], 5, ["labram", "eegpt", "reve"], Path("eeg_fm_align/results/fewshot_stroke_bb.csv"))
    if args.mode in ("lora_2a", "all"):
        run_lora_ablation_2a(Path("eeg_fm_align/results/lora_2a_bb.csv"))
