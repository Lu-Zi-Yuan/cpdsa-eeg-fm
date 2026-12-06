"""REVE-base Top-Layer LoRA Fine-Tuning + CP-DSA Dual-Space Alignment suite.

Exploits the exact sequential residual structure of REVE's 22-layer TransformerBackbone:
  - Frozen stem (layers 0..split_layer-1) is computed ONCE per subject and cached in fp16 RAM.
  - Top Transformer layers (layers split_layer..21) receive rank-r LoRA adapters on
    every attention to_qkv and to_out projection (~0.21% of 69.4M params for top-6 r=8).
  - Strictly leak-free LOSO: LoRA weights and classification head are trained ONLY on
    source subjects; target alignment (SM-SEA + optional test-time LSS) uses ONLY the
    held-out subject's unlabelled calibration pool.

Reports BOTH:
  - lora_head : direct end-to-end neural classification head accuracy
  - lora_lss  : LoRA-adapted embeddings + target-pool LSS + closed-form Ridge readout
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


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, lora_alpha: float = 16.0, dropout: float = 0.1):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = lora_alpha / r
        self.drop = nn.Dropout(dropout)
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.drop(x) @ self.A.T @ self.B.T) * self.scale


class REVETopLoRA(nn.Module):
    """Top (22 - split_layer) Transformer blocks of REVE with LoRA + channel-preserving classifier."""

    def __init__(self, top_layers: nn.ModuleList, n_chans: int, n_patches: int, n_classes: int, r: int = 8, drop: float = 0.3):
        super().__init__()
        self.layers = copy.deepcopy(top_layers)
        for p in self.layers.parameters():
            p.requires_grad = False
        for blk in self.layers:
            attn = blk[0]
            attn.to_qkv = LoRALinear(attn.to_qkv, r=r, lora_alpha=2.0 * r, dropout=0.1)
            attn.to_out = LoRALinear(attn.to_out, r=r, lora_alpha=2.0 * r, dropout=0.1)
        self.n_chans = n_chans
        self.n_patches = n_patches
        self.ln = nn.LayerNorm(512)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(n_chans * 512, n_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        B = x.shape[0]
        # (B, C * T_p, 512) -> (B, C, T_p, 512) -> mean over T_p -> (B, C * 512)
        h = self.ln(x).view(B, self.n_chans, self.n_patches, 512).mean(dim=2).flatten(1)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encode(x)
        return self.head(self.drop(h))


@torch.no_grad()
def extract_reve_stem(
    reve_model: nn.Module,
    X: np.ndarray,
    split_layer: int,
    batch_size: int = 32,
    device: str = "cuda",
) -> np.ndarray:
    """Run frozen REVE layers 0..split_layer-1 once and return fp16 stem tokens (N, C*4, 512)."""
    reve_model.eval()
    outs = []
    use_amp = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[i : i + batch_size])).to(device, dtype=torch.float32)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            layers_out = reve_model(xb, return_output=True)
            h_mid = layers_out[split_layer]
        outs.append(h_mid.to(torch.float16).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def encode_top_embeddings(
    top_model: REVETopLoRA,
    H: np.ndarray,
    batch_size: int = 64,
    device: str = "cuda",
) -> np.ndarray:
    top_model.eval()
    outs = []
    for i in range(0, len(H), batch_size):
        hb = torch.from_numpy(H[i : i + batch_size]).to(device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = top_model.encode(hb)
        outs.append(z.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def run_reve_lora_benchmark(
    dataset_name: str,
    conditions: list[str],
    split_layer: int = 16,
    r: int = 8,
    epochs: int = 12,
    lr: float = 3e-4,
    out_csv: Path | None = None,
) -> pd.DataFrame:
    from braindecode.models import REVE

    t_all = time.time()
    print(f"\n=== REVE-base Top-{22 - split_layer} LoRA (r={r}): {dataset_name} (bb) ===", flush=True)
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

    device = "cuda"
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

    cond_map = {
        "native": ("raw_uv", 0.0),
        "std_ea": ("shrunk_ea", 1.0),
        "cpdsa_auto": ("shrunk_ea", 0.0 if dataset_name == "stroke" else 0.8),
    }

    rows = []
    for cname in conditions:
        t0 = time.time()
        imode, alpha = cond_map[cname]

        # 1. Extract frozen stem tokens ONCE per subject (strictly leak-free!)
        H_src, H_tgt = {}, {}
        for s in subjects:
            if imode == "raw_uv":
                Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "raw_uv")
                H_src[s] = extract_reve_stem(reve, Xs, split_layer, batch_size=bs_stem, device=device)
                H_tgt[s] = H_src[s]
            else:
                Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), imode, alpha=alpha)
                Xt = apply_input_alignment(X_by[s], pool_by[s], imode, alpha=alpha)
                H_src[s] = extract_reve_stem(reve, Xs, split_layer, batch_size=bs_stem, device=device)
                H_tgt[s] = extract_reve_stem(reve, Xt, split_layer, batch_size=bs_stem, device=device)
        n_patches = H_src[subjects[0]].shape[1] // n_chans
        print(f"  [{cname:10s}] stem extracted ({time.time()-t0:.1f}s), tokens={H_src[subjects[0]].shape[1]}", flush=True)

        # Free full REVE from GPU during LoRA loop if memory is tight; reload only if multiple conditions
        reve.cpu()
        torch.cuda.empty_cache()

        accs_head, accs_lss = [], []
        t_ft = time.time()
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
            for ep in range(epochs):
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

            # A. Direct LoRA head evaluation
            top.eval()
            preds_h = []
            with torch.no_grad():
                for i in range(0, len(H_te), bs_tr):
                    hb = torch.from_numpy(H_te[i : i + bs_tr]).to(device, dtype=torch.float32)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg = top(hb)
                    preds_h.append(lg.argmax(dim=-1).cpu().numpy())
            acc_h = float((np.concatenate(preds_h) == y_te).mean())
            accs_head.append(acc_h)

            # B. Test-time LSS on LoRA-adapted embeddings + closed-form Ridge readout
            Z_tr_parts = []
            for s in src_list:
                Zs = encode_top_embeddings(top, H_src[s], batch_size=bs_tr * 2, device=device)
                Z_tr_parts.append(apply_latent_alignment(Zs, np.ones(len(Zs), dtype=bool), "zscore"))
            Z_tr_all = np.concatenate(Z_tr_parts, axis=0)
            Z_tgt_all = encode_top_embeddings(top, H_tgt[tgt], batch_size=bs_tr * 2, device=device)
            Z_tgt_al = apply_latent_alignment(Z_tgt_all, pool_by[tgt], "zscore")
            pred_lss, _ = fit_predict_ridge_gpu(Z_tr_all, y_tr, Z_tgt_al[test_by[tgt]], reg_scale=1.0)
            acc_l = float((pred_lss == y_te).mean())
            accs_lss.append(acc_l)

            rows.append(dict(dataset=dataset_name, model="reve_lora", condition=cname, readout="lora_head", subject=tgt, acc=acc_h, trainable_params=n_trainable))
            rows.append(dict(dataset=dataset_name, model="reve_lora", condition=cname, readout="lora_lss",  subject=tgt, acc=acc_l, trainable_params=n_trainable))

            del top, opt
            torch.cuda.empty_cache()

        print(
            f"  [REVE-LoRA|{cname:10s}] head={np.mean(accs_head)*100:5.2f} +/- {np.std(accs_head, ddof=1)*100:4.1f}%  |  "
            f"+LSS={np.mean(accs_lss)*100:5.2f} +/- {np.std(accs_lss, ddof=1)*100:4.1f}%  (ft={time.time()-t_ft:.1f}s, params={n_trainable:,})",
            flush=True,
        )
        reve.to(device)

    del reve
    torch.cuda.empty_cache()
    df_out = pd.DataFrame(rows)
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_csv, index=False)
        print(f"Saved {out_csv} (total {time.time()-t_all:.1f}s)", flush=True)
    return df_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["2a_4class", "2a", "2b", "weibo", "cho", "stroke"])
    ap.add_argument("--conditions", nargs="+", default=["cpdsa_auto"])
    ap.add_argument("--ablate-2a", action="store_true", help="Run native/std_ea/cpdsa_auto on 2a & 2a_4class")
    ap.add_argument("--split-layer", type=int, default=16)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--out", default="eeg_fm_align/results/reve_lora_suite.csv")
    args = ap.parse_args()

    all_dfs = []
    for ds in args.datasets:
        conds = ["native", "std_ea", "cpdsa_auto"] if (args.ablate_2a and ds in ("2a", "2a_4class")) else args.conditions
        sub_out = Path(f"eeg_fm_align/results/reve_lora_{ds}.csv")
        df_ds = run_reve_lora_benchmark(ds, conds, split_layer=args.split_layer, r=args.r, epochs=args.epochs, out_csv=sub_out)
        all_dfs.append(df_ds)
    pd.concat(all_dfs, ignore_index=True).to_csv(args.out, index=False)
    print(f"Saved combined {args.out}", flush=True)
