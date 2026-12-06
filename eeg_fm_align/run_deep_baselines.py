"""Protocol-matched end-to-end supervised deep baselines across all 6 benchmarks (N=125).

Evaluates three strong zero-calibration deep decoders with Euclidean Alignment (EA)
and unsupervised target-pool BatchNorm re-estimation (AdaBN, strictly label-free):
  1. EEGNet (Lawhern et al., 2018) + EA + AdaBN
  2. ShallowConvNet (Schirrmeister et al., 2017) + EA + AdaBN
  3. Compact Multi-Scale EA-CNN (cropped training + EA + AdaBN)

All models use optimal 8-30 Hz motor-imagery band and the EXACT SAME leak-free
pool/test splits (seed 42) as the EEG foundation model benchmark.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
import torch
import torch.nn as nn
import torch.nn.functional as F

from eeg_fm_align.alignment import apply_input_alignment
from eeg_fm_align.datasets import get_subject_pool_test_split, load_dataset


def bandpass_8_30(X: np.ndarray, fs: float = 200.0) -> np.ndarray:
    """Zero-phase 4th-order Butterworth 8-30 Hz band-pass filter on (N, C, T)."""
    sos = butter(4, [8.0, 30.0], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, X.astype(np.float64), axis=-1).astype(np.float32)


class CompactEACNN(nn.Module):
    """Compact multi-scale temporal + depthwise spatial + separable CNN (cropped 2s)."""

    def __init__(self, n_chans: int, n_classes: int, f1: int = 8, d: int = 2, drop: float = 0.35):
        super().__init__()
        self.t1 = nn.Conv2d(1, f1, (1, 13), padding=(0, 6), bias=False)
        self.t2 = nn.Conv2d(1, f1, (1, 25), padding=(0, 12), bias=False)
        self.t3 = nn.Conv2d(1, f1, (1, 51), padding=(0, 25), bias=False)
        c_ms = 3 * f1
        self.bn1 = nn.BatchNorm2d(c_ms)
        self.spatial = nn.Conv2d(c_ms, c_ms * d, (n_chans, 1), groups=c_ms, bias=False)
        self.bn2 = nn.BatchNorm2d(c_ms * d)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(drop)
        self.sep_dw = nn.Conv2d(c_ms * d, c_ms * d, (1, 15), padding=(0, 7), groups=c_ms * d, bias=False)
        self.sep_pw = nn.Conv2d(c_ms * d, c_ms * d, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(c_ms * d)
        self.pool2 = nn.AdaptiveAvgPool2d((1, 4))
        self.drop2 = nn.Dropout(drop)
        self.head = nn.Linear(c_ms * d * 4, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        x = x.unsqueeze(1)
        x = torch.cat([self.t1(x), self.t2(x), self.t3(x)], dim=1)
        x = self.bn1(x)
        x = F.elu(self.bn2(self.spatial(x)))
        x = self.drop1(self.pool1(x))
        x = F.elu(self.bn3(self.sep_pw(self.sep_dw(x))))
        x = self.drop2(self.pool2(x)).flatten(1)
        return self.head(x)


def build_model(arch: str, n_chans: int, n_times: int, n_classes: int) -> nn.Module:
    if arch == "eacnn":
        return CompactEACNN(n_chans, n_classes)
    if arch == "eegnet":
        from braindecode.models import EEGNet
        return EEGNet(n_chans=n_chans, n_outputs=n_classes, n_times=n_times, F1=8, D=2, F2=16, kernel_length=50, drop_prob=0.35)
    if arch == "shallow":
        from braindecode.models import ShallowFBCSPNet
        return ShallowFBCSPNet(n_chans=n_chans, n_outputs=n_classes, n_times=n_times, n_filters_time=32, filter_time_length=21, n_filters_spat=32, pool_time_length=60, pool_time_stride=12, drop_prob=0.5)
    raise ValueError(arch)


@torch.no_grad()
def reestimate_bn(model: nn.Module, X_pool: np.ndarray, crop_len: int | None, device: str) -> None:
    """Strictly label-free AdaBN: re-estimate running mean/var on unlabelled target pool."""
    # Reset BN running stats
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.reset_running_stats()
            m.momentum = None  # exact cumulative mean/var over pool
    model.train()
    N, C, T = X_pool.shape
    if crop_len is not None and crop_len < T:
        # Use 3 evenly spaced crops across each pool trial
        starts = [0, (T - crop_len) // 2, T - crop_len]
        chunks = [X_pool[:, :, st : st + crop_len] for st in starts]
        X_bn = np.concatenate(chunks, axis=0)
    else:
        X_bn = X_pool
    for i in range(0, len(X_bn), 128):
        xb = torch.from_numpy(X_bn[i : i + 128]).to(device)
        _ = model(xb)
    model.eval()


@torch.no_grad()
def predict_crops(model: nn.Module, X_te: np.ndarray, crop_len: int | None, device: str) -> np.ndarray:
    model.eval()
    N, C, T = X_te.shape
    if crop_len is not None and crop_len < T:
        starts = np.linspace(0, T - crop_len, 5, dtype=int)
        logits_sum = None
        for st in starts:
            preds = []
            for i in range(0, N, 128):
                xb = torch.from_numpy(X_te[i : i + 128, :, st : st + crop_len]).to(device)
                preds.append(model(xb).cpu().numpy())
            lg = np.concatenate(preds, axis=0)
            logits_sum = lg if logits_sum is None else (logits_sum + lg)
        return logits_sum.argmax(axis=-1)
    preds = []
    for i in range(0, N, 128):
        xb = torch.from_numpy(X_te[i : i + 128]).to(device)
        preds.append(model(xb).cpu().numpy())
    return np.concatenate(preds, axis=0).argmax(axis=-1)


def run_deep_suite(datasets: list[str], archs: list[str], out_csv: Path, epochs: int = 30) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        existing_df = pd.read_csv(out_csv)
        rows = existing_df.to_dict("records")
        done_pairs = set(zip(existing_df["dataset"].astype(str), existing_df["model"].astype(str)))
    else:
        rows = []
        done_pairs = set()

    for ds in datasets:
        t0 = time.time()
        if ds == "2a_4class":
            data = load_dataset("2a_4class", band="bb", target_fs=200)
            data["X"] = bandpass_8_30(data["X"], fs=200.0)
        else:
            data = load_dataset(ds, band="mi", target_fs=200)

        subjects = sorted(np.unique(data["subject"]).tolist())
        n_chans = data["X"].shape[1]
        n_times = data["X"].shape[2]
        n_classes = data["n_classes"]

        # Leak-free EA per subject (pool-only reference for target; all trials for source)
        # Note: for stroke (N_pool=20 < C=29), test standard EA (matching standard literature)
        X_src_ea, X_tgt_ea, y_by, pool_by, test_by = {}, {}, {}, {}, {}
        for s in subjects:
            m = data["subject"] == s
            Xs = data["X"][m]
            ys = data["y"][m]
            pm, tm = get_subject_pool_test_split(ds, data["session"][m], ys, seed=42)
            X_src_ea[s] = apply_input_alignment(Xs, np.ones(len(ys), dtype=bool), "ea")
            X_tgt_ea[s] = apply_input_alignment(Xs, pm, "ea")
            y_by[s], pool_by[s], test_by[s] = ys, pm, tm

        for arch in archs:
            if (ds, arch) in done_pairs:
                print(f"[skip] {ds} / {arch} already in {out_csv}", flush=True)
                continue
            t_a = time.time()
            crop_len = 400 if arch == "eacnn" else None  # 2s crops for EA-CNN; full 4s for EEGNet/Shallow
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
                for ep in range(epochs):
                    perm = torch.randperm(N_tr, device=device)
                    for i in range(0, N_tr, bs):
                        idx = perm[i : i + bs]
                        xb = xtr_t[idx]
                        if crop_len is not None:
                            st = int(torch.randint(0, n_times - crop_len + 1, (1,)).item())
                            xb = xb[:, :, st : st + crop_len]
                        yb = ytr_t[idx]
                        opt.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(model(xb), yb)
                        loss.backward()
                        opt.step()
                    sched.step()
                del xtr_t, ytr_t

                # Unsupervised target-pool AdaBN
                reestimate_bn(model, X_pool, crop_len, device)
                pred = predict_crops(model, X_te, crop_len, device)
                a = float((pred == y_te).mean())
                accs.append(a)
                rows.append(dict(dataset=ds, band="mi", model=arch, condition="ea_adabn", subject=tgt, acc=a))

            print(f"[{ds:9s}] {arch:8s} (EA+AdaBN, 8-30Hz) -> {np.mean(accs)*100:5.2f} +/- {np.std(accs, ddof=1)*100:4.1f}%  ({time.time()-t_a:.1f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"Finished {ds} in {time.time()-t0:.1f}s", flush=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["2a", "2a_4class", "2b", "weibo", "cho", "stroke"])
    ap.add_argument("--archs", nargs="+", default=["eegnet", "shallow", "eacnn"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default="eeg_fm_align/results/deep_baselines_mi.csv")
    args = ap.parse_args()
    run_deep_suite(args.datasets, args.archs, Path(args.out), epochs=args.epochs)
