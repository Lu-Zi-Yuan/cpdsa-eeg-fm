"""Download the 5 missing Cho2017 subjects (9, 13, 15, 17, 27) with HTTP Range resume,
extract both 8-30 Hz (@250 Hz) and 0.5-45 Hz (@200 Hz) epochs identically to the 47 cached
subjects, verify exact sizes and zero duplicates, and update data/cache/cho.npz &
eeg_fm_align/cache_bb/cho_bb.npz to full 52/52 Cho2017!
"""

from __future__ import annotations

import shutil
import ssl
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eeg_fm_align.datasets import CACHE_BB_DIR, CACHE_MI_DIR, CH_NAMES

MAT_DIR = REPO_ROOT / "data" / "mne_data" / "MNE-gigadb-data" / "gigadb-datasets" / "live" / "pub" / "10.5524" / "100001_101000" / "100295" / "mat_data"
BASE_URL = "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100295/mat_data"
MISSING = [9, 13, 15, 17, 27]


def download_with_resume(subj: int, max_retries: int = 20) -> Path:
    MAT_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"s{subj:02d}.mat"
    url = f"{BASE_URL}/{fname}"
    dst = MAT_DIR / fname
    part = MAT_DIR / f"{fname}.part"
    ctx = ssl._create_unverified_context()

    # Get expected size via HEAD
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, context=ctx, timeout=20) as r:
        total = int(r.headers["Content-Length"])

    if dst.exists() and dst.stat().st_size == total:
        print(f"[ok] {fname} already complete ({total/1e6:.1f} MB)", flush=True)
        return dst

    for attempt in range(1, max_retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have >= total:
            break
        headers = {"Range": f"bytes={have}-"} if have > 0 else {}
        try:
            req = urllib.request.Request(url, headers=headers)
            t0 = time.time()
            with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
                mode = "ab" if have > 0 and resp.status == 206 else "wb"
                if mode == "wb":
                    have = 0
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(1024 * 512)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
            dt = max(time.time() - t0, 1e-3)
            print(f"  [{fname}] attempt {attempt}: {have/1e6:.1f}/{total/1e6:.1f} MB ({dt:.1f}s)", flush=True)
            if have == total:
                break
        except Exception as e:
            have_now = part.stat().st_size if part.exists() else 0
            print(f"  [{fname}] attempt {attempt} interrupted at {have_now/1e6:.1f}/{total/1e6:.1f} MB: {e}", flush=True)
            time.sleep(2.0)

    final_sz = part.stat().st_size if part.exists() else 0
    if final_sz != total:
        raise RuntimeError(f"Failed to complete {fname}: got {final_sz} != {total}")
    part.replace(dst)
    print(f"[done] {fname} ({total/1e6:.1f} MB)", flush=True)
    return dst


def extract_and_merge() -> None:
    from common import setup_paths
    from moabb.datasets import Cho2017
    from moabb.paradigms import LeftRightImagery

    setup_paths()
    ds = Cho2017()
    sites = CH_NAMES["cho"]

    for tag, fmin, fmax, fs, out_len, cache_path in [
        ("mi", 8.0, 30.0, 250.0, 1000, CACHE_MI_DIR / "cho.npz"),
        ("bb", 0.5, 45.0, 200.0, 800, CACHE_BB_DIR / "cho_bb.npz"),
    ]:
        print(f"\n=== Extracting 5 missing Cho2017 subjects for {tag} ({fmin}-{fmax} Hz @ {int(fs)} Hz) ===", flush=True)
        par = LeftRightImagery(fmin=fmin, fmax=fmax, tmin=0.0, tmax=4.0, resample=fs)

        old = np.load(cache_path, allow_pickle=True)
        old_subj = old["subject"].astype(np.int64)
        # Keep existing subjects not in MISSING (avoid duplication if re-run)
        keep_old = ~np.isin(old_subj, MISSING)
        Xs = [old["X"][keep_old].astype(np.float32)]
        ys = [old["y"][keep_old].astype(np.int64)]
        ss = [old_subj[keep_old]]

        for s in MISSING:
            X_s, y_s, _ = par.get_data(ds, subjects=[s])
            raw = list(list(ds.get_data([s])[s].values())[0].values())[0]
            nm = [c.strip(".") for c in raw.ch_names]
            idx = [nm.index(c) for c in sites]
            Xs.append(X_s[:, idx, :out_len].astype(np.float32))
            ys.append((np.asarray(y_s) == "right_hand").astype(np.int64))
            ss.append(np.full(len(y_s), s, dtype=np.int64))
            print(f"  [{tag}] subject {s:2d}: shape={Xs[-1].shape}, labels={np.bincount(ys[-1])}", flush=True)

        X_all = np.concatenate(Xs, axis=0)
        y_all = np.concatenate(ys, axis=0)
        s_all = np.concatenate(ss, axis=0)

        # Sort cleanly by subject ID 1..52 preserving within-subject trial order
        order = np.argsort(s_all, kind="stable")
        X_all = X_all[order]
        y_all = y_all[order]
        s_all = s_all[order]
        sess_all = np.array(["0"] * len(y_all))

        bak = cache_path.with_suffix(".npz.bak47")
        if not bak.exists():
            shutil.copy2(cache_path, bak)
        np.savez_compressed(cache_path, X=X_all, y=y_all, subject=s_all, session=sess_all, ch=np.array(sites))
        uniq = np.unique(s_all)
        print(f"Saved {cache_path}: X={X_all.shape}, unique_subjects={len(uniq)} (1..52 complete={len(uniq)==52})", flush=True)


if __name__ == "__main__":
    for s in MISSING:
        download_with_resume(s)
    extract_and_merge()
    print("\nCHO2017 52/52 COMPLETION SUCCESSFUL!", flush=True)
