"""Generate ALL revised Paper #1 publication figures (PDF+PNG), complete N=122 statistical report,
and 100% auto-generated LaTeX table snippets directly from raw per-subject CSVs.

Key scientific upgrades reflected here:
  1. Deduplicated Liu2024 Acute Stroke (n=47 unique patients; pooled binary N=122).
  2. Repaired Weibo2014 8-30 Hz narrowband (exact 60 physical channels matching broadband).
  3. Clean pre-proj_out CBraMod encoder features (+ explicit pre- vs post-proj_out audit).
  4. Unified, zero-branching fixed CP-DSA (alpha=0.8 + model-intrinsic sigma_m + LSS) across all
     6 benchmarks, backed by the controlled within-cohort target-pool-size sweep (2a C=22, Weibo C=60).
  5. True published official model preprocessing baselines (EEGPT CAR+mV; REVE per-recording z-score
     + [-15,15] clip) compared directly against Uniform uV/100, Standard EA, and CP-DSA.
  6. Programmatic LaTeX table generation ensuring exact means, SDs, bold/underline winners, and p-values.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES_DIR = Path("eeg_fm_align/results")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

COLORS = {
    "native": "#888888",
    "official": "#9467bd",
    "std_ea": "#d55e00",
    "scale_zscore": "#56b4e9",
    "scale_full_ea": "#e69f00",
    "cpdsa": "#0072b2",
    "ts_ea": "#2ca02c",
    "cbramod": "#cc79a7",
    "labram": "#009e73",
    "eegpt": "#e69f00",
    "reve": "#0072b2",
}

MODEL_LABELS = {
    "cbramod": "CBraMod (4.9M)",
    "labram": "LaBraM (5.8M)",
    "eegpt": "EEGPT (25.3M)",
    "reve": "REVE-base (69.4M)",
}


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    rm = 0.0
    for rank, idx in enumerate(order):
        rm = max(rm, min(1.0, pvals[idx] * (m - rank)))
        adj[idx] = rm
    return adj.tolist()


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 5000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def fmt_p_tex(p: float) -> str:
    if p < 1e-3:
        s = f"{p:.2e}"
        mant, exp = s.split("e")
        return f"${mant}\\times 10^{{{int(exp)}}}$"
    return f"${p:.3f}$"


def load_all() -> dict[str, pd.DataFrame]:
    main_dfs = [pd.read_csv(RES_DIR / f"bench_{ds}_bb.csv") for ds in ["2a", "2a_4class", "2b", "weibo", "cho", "stroke"]]
    # Use unified fixed alpha=0.8 REVE-LoRA across ALL 6 benchmarks (stroke uses reve_lora_stroke_a08.csv!)
    lora_dfs = []
    for ds in ["2a", "2a_4class", "2b", "weibo", "cho"]:
        df_l = pd.read_csv(RES_DIR / f"reve_lora_{ds}.csv")
        lora_dfs.append(df_l)
    st_a08_p = RES_DIR / "reve_lora_stroke_a08.csv"
    if st_a08_p.exists():
        df_st_l = pd.read_csv(st_a08_p)
        df_st_l["condition"] = "cpdsa_auto"  # normalize key: now unified fixed alpha=0.8 everywhere!
        lora_dfs.append(df_st_l)
    else:
        lora_dfs.append(pd.read_csv(RES_DIR / "reve_lora_stroke.csv"))

    mi_df = pd.read_csv(RES_DIR / "ablation_mi_band.csv")
    tsea_4c_p = RES_DIR / "tsea_2a_4class_mi.csv"
    if tsea_4c_p.exists():
        t4 = pd.read_csv(tsea_4c_p)
        t4["condition"] = "ea"
        mi_df = pd.concat([mi_df, t4[["dataset", "model", "condition", "subject", "acc"]]], ignore_index=True)
    return {
        "main": pd.concat(main_dfs, ignore_index=True),
        "mi": mi_df,
        "deep": pd.read_csv(RES_DIR / "deep_baselines_mi.csv"),
        "deep_bb": pd.read_csv(RES_DIR / "deep_baselines_bb.csv") if (RES_DIR / "deep_baselines_bb.csv").exists() else pd.DataFrame(),
        "lora": pd.concat(lora_dfs, ignore_index=True),
        "lora_stroke_a0": pd.read_csv(RES_DIR / "reve_lora_stroke.csv"),
        "lora_decoupled": pd.read_csv(RES_DIR / "reve_lora_decoupled.csv") if (RES_DIR / "reve_lora_decoupled.csv").exists() else pd.DataFrame(),
        "official": pd.read_csv(RES_DIR / "official_preprocessing_bench.csv"),
        "cbramod_audit": pd.read_csv(RES_DIR / "cbramod_proj_audit.csv"),
        "pool_sweep": pd.read_csv(RES_DIR / "ablation_pool_size.csv"),
        "alpha_mech": pd.read_csv(RES_DIR / "ablation_alpha_mech.csv"),
        "diag2a": pd.read_csv(RES_DIR / "diag_2a_bb.csv"),
        "fs2a": pd.read_csv(RES_DIR / "fewshot_2a_bb.csv"),
        "fsst": pd.read_csv(RES_DIR / "fewshot_stroke_bb.csv"),
        "labram_lora": pd.read_csv(RES_DIR / "lora_2a_bb.csv"),
        "timing": pd.read_csv(RES_DIR / "offline_timing.csv") if (RES_DIR / "offline_timing.csv").exists() else pd.DataFrame(),
        "rank_cond": pd.read_csv(RES_DIR / "empirical_rank_cond.csv") if (RES_DIR / "empirical_rank_cond.csv").exists() else pd.DataFrame(),
        "drift_heldout": pd.read_csv(RES_DIR / "latent_drift_heldout.csv") if (RES_DIR / "latent_drift_heldout.csv").exists() else pd.DataFrame(),
    }


def get_official_series(d: dict[str, pd.DataFrame], ds: str, model: str, with_lss: bool = False) -> pd.Series:
    """Return per-subject accuracy under each model's published official preprocessing."""
    if model in ("cbramod", "labram"):
        c = "native_latz" if with_lss else "native"
        sub = d["main"][(d["main"].dataset == ds) & (d["main"].model == model) & (d["main"].condition == c)]
        return sub.set_index("subject")["acc"]
    if model == "eegpt":
        c = "eegpt_official_latz" if with_lss else "eegpt_official"
    elif model == "reve":
        c = "reve_official_latz" if with_lss else "reve_official"
    else:
        raise ValueError(model)
    sub = d["official"][(d["official"].dataset == ds) & (d["official"].model == model) & (d["official"].condition == c)]
    return sub.set_index("subject")["acc"]


# ==================== FIGURES ====================

def plot_fig1_mechanism(d: dict[str, pd.DataFrame]) -> None:
    df = d["diag2a"]
    df_z = df[df["latent"] == "zscore"].copy()
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.25), sharey=True)
    sig_styles = {
        0.05: ("#0072b2", "o-", r"$\sigma = 0.05$ (mV-scale)"),
        0.20: ("#009e73", "s--", r"$\sigma = 0.20$"),
        1.00: ("#d55e00", "^:", r"$\sigma = 1.00$ (unit-RMS)"),
    }
    models = ["cbramod", "labram", "eegpt", "reve"]
    titles = [
        "CBraMod (4.9M, pre-proj)\nChannel-Agnostic",
        "LaBraM (5.8M)\n10-20 Name Emb.",
        "EEGPT (25.3M)\n10-20 Name Emb.",
        "REVE-base (69.4M)\n4D-Fourier Coords",
    ]
    for ax, m, title in zip(axes, models, titles):
        sub_m = df_z[df_z.model == m]
        raw_val = df[(df.model == m) & (df.sigma == -1.0) & (df.latent == "none")]["acc"].mean() * 100
        ax.axhline(raw_val, color="#7f7f7f", linestyle="-.", linewidth=1.2, label=r"Uniform $\mu\mathrm{V}/100$ (no LSS)")
        for sig, (col, sty, lbl) in sig_styles.items():
            sub_s = sub_m[sub_m.sigma == sig].groupby("alpha")["acc"].mean() * 100
            ax.plot(sub_s.index, sub_s.values, sty, color=col, linewidth=1.8, markersize=5, label=lbl)
        ax.axvline(0.8, color="#333333", linestyle=":", linewidth=1.0, alpha=0.65)
        ax.set_title(title)
        ax.set_xlabel(r"Shrinkage strength $\alpha$")
        ax.set_xticks([0.0, 0.3, 0.5, 0.7, 0.9, 1.0])
        ax.set_ylim(49, 78)

    axes[0].set_ylabel("Label-Free LOSO Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=4, frameon=False)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_scale_alpha_mechanism.{ext}")
    plt.close(fig)


def plot_fig2_main_benchmark(d: dict[str, pd.DataFrame]) -> None:
    df = d["main"]
    mi_df = d["mi"]
    n_cho = int(df[df.dataset == "cho"]["subject"].nunique())
    benchmarks = [
        ("2a", "BCI IV 2a\n(2-cl, 22ch, n=9)"),
        ("2a_4class", "BCI IV 2a\n(4-cl, 22ch, n=9)"),
        ("2b", "BCI IV 2b\n(2-cl, 3ch, n=9)"),
        ("weibo", "Weibo2014\n(2-cl, 60ch, n=10)"),
        ("cho", f"Cho2017\n(2-cl, 21ch, n={n_cho})"),
        ("stroke", "Acute Stroke\n(2-cl, 29ch, n=47)"),
    ]
    models = ["cbramod", "labram", "eegpt", "reve"]
    m_short = ["CBraMod", "LaBraM", "EEGPT", "REVE"]

    fig, axes = plt.subplots(2, 3, figsize=(13.4, 6.5))
    axes = axes.flatten()
    x = np.arange(len(models))
    w = 0.20

    for idx, (ds, title) in enumerate(benchmarks):
        ax = axes[idx]
        sub_ds = df[df.dataset == ds]
        v_uni, v_off, v_ea, v_cp = [], [], [], []
        for m in models:
            sm = sub_ds[sub_ds.model == m]
            v_uni.append(sm[sm.condition == "native"]["acc"].mean() * 100)
            v_off.append(get_official_series(d, ds, m, with_lss=False).mean() * 100)
            v_ea.append(sm[sm.condition == "std_ea"]["acc"].mean() * 100)
            v_cp.append(sm[sm.condition == "cpdsa"]["acc"].mean() * 100)

        ax.bar(x - 1.5 * w, v_uni, width=w, color="#999999", label=r"Uniform $\mu\mathrm{V}/100$")
        ax.bar(x - 0.5 * w, v_off, width=w, color="#9467bd", label="Official Preproc (no LSS)")
        ax.bar(x + 0.5 * w, v_ea,  width=w, color="#d55e00", label="Standard EA (textbook)")
        ax.bar(x + 1.5 * w, v_cp,  width=w, color="#0072b2", label=r"CP-DSA ($\alpha=0.8$ + LSS)")

        if ds in mi_df.dataset.unique():
            ts_val = mi_df[(mi_df.dataset == ds) & (mi_df.model == "TS-EA")]["acc"].mean() * 100
            ts_lbl = "TS-EA (8–30 Hz)"
        else:
            ts_val = sub_ds[sub_ds.model == "TS-EA"]["acc"].mean() * 100
            ts_lbl = "TS-EA (0.5–45 Hz)"
        ax.axhline(ts_val, color="#2ca02c", linestyle="--", linewidth=1.4, label=ts_lbl)

        for i, val in enumerate(v_cp):
            ax.text(x[i] + 1.5 * w, val + 0.7, f"{val:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#004c7a")

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(m_short)
        if idx % 3 == 0:
            ax.set_ylabel("Label-Free LOSO Accuracy (%)")
        if ds == "2a_4class":
            ax.set_ylim(25, 62)
        elif ds == "stroke":
            ax.set_ylim(45, 61)
        else:
            ax.set_ylim(48, 82)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=5, frameon=False)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_main_benchmark.{ext}")
    plt.close(fig)


def plot_fig3_forest_and_cbramod_audit(d: dict[str, pd.DataFrame]) -> None:
    """Fig 3: (a) Pooled N=122 paired forest plot for fixed CP-DSA across all 4 FMs;
              (b) CBraMod pre-proj_out vs post-proj_out readout audit across all 6 benchmarks."""
    df = d["main"]
    binary_ds = ["2a", "2b", "weibo", "cho", "stroke"]
    models = ["reve", "eegpt", "labram", "cbramod"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # --- Panel A: Pooled N=122 paired gains (Fixed CP-DSA alpha=0.8 + LSS) ---
    contrasts = [
        ("official",      "CP-DSA vs. Official Preproc",   "#9467bd", "D"),
        ("native",        r"CP-DSA vs. Uniform $\mu$V/100", "#0072b2", "o"),
        ("std_ea",        "CP-DSA vs. Standard EA",        "#d55e00", "s"),
        ("scale_full_ea", "CP-DSA vs. Scale-Full-EA+LSS",  "#009e73", "^"),
    ]
    y_positions = np.arange(len(models))[::-1]
    offsets = [0.27, 0.09, -0.09, -0.27]

    for c_idx, (base_c, c_lbl, col, mk) in enumerate(contrasts):
        pvals, stats = [], []
        for m in models:
            diffs = []
            for ds in binary_ds:
                sub = df[(df.dataset == ds) & (df.model == m)]
                a = sub[sub.condition == "cpdsa"].set_index("subject")["acc"]
                if base_c == "official":
                    b = get_official_series(d, ds, m, with_lss=False)
                else:
                    b = sub[sub.condition == base_c].set_index("subject")["acc"]
                common = a.index.intersection(b.index)
                diffs.append((a.loc[common] - b.loc[common]).values * 100)
            dd = np.concatenate(diffs)
            _, p = wilcoxon(dd)
            lo, hi = bootstrap_ci(dd)
            pvals.append(float(p))
            stats.append((float(dd.mean()), lo, hi))
        padj = holm_adjust(pvals)

        for m_idx, ((mean_d, lo, hi), pa) in enumerate(zip(stats, padj)):
            yp = y_positions[m_idx] + offsets[c_idx]
            ax1.errorbar(
                mean_d, yp, xerr=[[mean_d - lo], [hi - mean_d]],
                fmt=mk, color=col, capsize=3.0, markersize=5.2, linewidth=1.5,
                label=c_lbl if m_idx == 0 else None,
            )
            star = "***" if pa < 0.001 else ("**" if pa < 0.01 else ("*" if pa < 0.05 else "n.s."))
            txt_x = hi + 0.30 if mean_d >= 0 else lo - 0.30
            ha = "left" if mean_d >= 0 else "right"
            ax1.text(txt_x, yp, f"{mean_d:+.2f} pp ({star})", va="center", ha=ha, fontsize=7.3, color=col)

    n_tot = sum(int(df[df.dataset == ds]["subject"].nunique()) for ds in binary_ds)
    n_cho = int(df[df.dataset == "cho"]["subject"].nunique())
    ax1.axvline(0.0, color="#333333", linestyle="--", linewidth=1.1)
    ax1.set_yticks(y_positions)
    ax1.set_yticklabels([MODEL_LABELS[m] for m in models], fontweight="bold")
    ax1.set_xlabel(f"Paired Accuracy Difference across N = {n_tot} Unique Subjects (pp, 95% CI)")
    ax1.set_title(f"(a) Pooled Paired Gains for Fixed CP-DSA (N = {n_tot}, 5 Binary Cohorts)")
    ax1.set_xlim(-2.5, 17.5)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)

    # --- Panel B: CBraMod pre-proj_out vs post-proj_out audit ---
    aud = d["cbramod_audit"]
    benches = [("2a", "2a\n(2-cl)"), ("2a_4class", "2a\n(4-cl)"), ("2b", "2b\n(3ch)"),
               ("weibo", "Weibo\n(60ch)"), ("cho", f"Cho\n(n={n_cho})"), ("stroke", "Stroke\n(n=47)")]
    xb = np.arange(len(benches))
    wb = 0.20
    v_post_full = [aud[(aud.dataset == ds) & (aud.variant == "post_proj") & (aud.condition == "scale_full_ea")]["acc"].mean() * 100 for ds, _ in benches]
    v_post_cp   = [aud[(aud.dataset == ds) & (aud.variant == "post_proj") & (aud.condition == "cpdsa")]["acc"].mean() * 100 for ds, _ in benches]
    v_pre_full  = [aud[(aud.dataset == ds) & (aud.variant == "pre_proj")  & (aud.condition == "scale_full_ea")]["acc"].mean() * 100 for ds, _ in benches]
    v_pre_cp    = [aud[(aud.dataset == ds) & (aud.variant == "pre_proj")  & (aud.condition == "cpdsa")]["acc"].mean() * 100 for ds, _ in benches]

    ax2.bar(xb - 1.5 * wb, v_post_full, width=wb, color="#f4b183", label="Post-proj_out: Full EA+LSS")
    ax2.bar(xb - 0.5 * wb, v_post_cp,   width=wb, color="#d9d9d9", label="Post-proj_out: CP-DSA")
    ax2.bar(xb + 0.5 * wb, v_pre_full,  width=wb, color="#cc79a7", label="Pre-proj_out: Full EA+LSS")
    ax2.bar(xb + 1.5 * wb, v_pre_cp,    width=wb, color="#0072b2", label="Pre-proj_out: CP-DSA")
    for i in range(len(benches)):
        gain = v_pre_cp[i] - v_post_cp[i]
        ax2.text(xb[i] + 1.5 * wb, v_pre_cp[i] + 0.7, f"+{gain:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#004c7a")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([b[1] for b in benches])
    ax2.set_ylabel("CBraMod LOSO Accuracy (%)")
    ax2.set_ylim(35, 79)
    ax2.set_title("(b) CBraMod Feature-Extraction Audit:\nPre- vs. Post-proj_out Reconstruction Head")
    ax2.legend(loc="lower right", fontsize=7.0, framealpha=0.94)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_double_dissociation.{ext}")
    plt.close(fig)


def plot_fig4_alpha_and_pool_sweep(d: dict[str, pd.DataFrame]) -> None:
    """Fig 4: (a) Fine-grained alpha sweep + kappa(R_alpha) on healthy EEG;
              (b) Controlled within-cohort pool-size sweep on BCI IV 2a (C=22);
              (c) Controlled within-cohort pool-size sweep on Weibo2014 (C=60)."""
    am = d["alpha_mech"]
    ps = d["pool_sweep"]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.85))

    # Panel A: Alpha sweep (average of 2a & Weibo) + kappa on twinx
    ax = axes[0]
    for m, lbl in [("cbramod", "CBraMod (pre-proj)"), ("labram", "LaBraM"), ("eegpt", "EEGPT"), ("reve", "REVE-base")]:
        s2a = am[(am.dataset == "2a") & (am.model == m)].groupby("alpha")["acc_z"].mean() * 100
        swe = am[(am.dataset == "weibo") & (am.model == m)].groupby("alpha")["acc_z"].mean() * 100
        avg = 0.5 * (s2a + swe)
        ax.plot(avg.index, avg.values, "o-", color=COLORS[m], linewidth=1.7, markersize=4.2, label=lbl)
    ax.axvline(0.8, color="#333333", linestyle="--", linewidth=1.1, label=r"Fixed $\alpha=0.8$")
    ax2 = ax.twinx()
    kw = am[(am.dataset == "weibo") & (am.model == "reve")].groupby("alpha")["median_kappa"].first()
    ax2.semilogy(kw.index, kw.values, ":", color="#666666", linewidth=1.5, label=r"Weibo $\kappa(\bar{R}_\alpha)$")
    ax2.set_ylabel(r"Weibo 60ch $\kappa(\bar{R}_\alpha)$ (log)", color="#555555", fontsize=8.3)
    ax2.spines["top"].set_visible(False)
    ax.set_title(r"(a) Shrinkage $\alpha$ Sweep & Conditioning" + "\n(Mean of 2a & Weibo 60ch)")
    ax.set_xlabel(r"Shrinkage strength $\alpha$")
    ax.set_ylabel("Label-Free LOSO Accuracy (%)")
    ax.set_ylim(59.5, 76.5)
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.92)

    # Panel B & C: Controlled Within-Cohort Pool-Size Sweep (mean across LaBraM, EEGPT, REVE)
    alpha_styles = [
        (0.0, "#56b4e9", "s--", r"$\alpha = 0.0$ (Diagonal z-score + LSS)"),
        (0.5, "#009e73", "^-.", r"$\alpha = 0.5$ (Moderate shrinkage + LSS)"),
        (0.8, "#0072b2", "o-",  r"$\alpha = 0.8$ (Fixed CP-DSA + LSS)"),
        (1.0, "#d55e00", "x:",  r"$\alpha = 1.0$ (Full EA + LSS)"),
    ]
    for ax_p, (ds, C, title_p, xticks_p) in zip(
        [axes[1], axes[2]],
        [
            ("2a",    22, "(b) Within-Cohort Pool Sweep: 2a ($C=22$)\nFixed Subjects & Test Set (Mean of 3 FMs)", [6, 12, 22, 44, 88, 144]),
            ("weibo", 60, "(c) Within-Cohort Pool Sweep: Weibo ($C=60$)\nFixed Subjects & Test Set (Mean of 3 FMs)", [10, 20, 40, 60, 79]),
        ],
    ):
        sub_ds = ps[ps.dataset == ds]
        for a, col, sty, lbl in alpha_styles:
            # Average over subjects and the 3 models (LaBraM, EEGPT, REVE)
            g = sub_ds[sub_ds.alpha == a].groupby("n_pool")["acc"].mean() * 100
            lw = 2.2 if a == 0.8 else 1.5
            ax_p.plot(g.index, g.values, sty, color=col, linewidth=lw, markersize=5.0, label=lbl)
        ax_p.axvline(C, color="#333333", linestyle="--", linewidth=1.1, alpha=0.75)
        ax_p.set_title(title_p)
        ax_p.set_xlabel(r"Unlabelled Target Pool Size $N_{\mathrm{pool}}$ (trials)")
        ax_p.set_ylabel("Mean Accuracy across 3 FMs (%)")
        ax_p.set_xticks(xticks_p)
        if ds == "2a":
            ax_p.set_ylim(64.0, 74.2)
            ax_p.text(C + 3, 64.5, f"$N_{{\\mathrm{{pool}}}}=C={C}$", fontsize=7.6, color="#333333", va="bottom", ha="left")
        else:
            ax_p.set_ylim(64.5, 72.1)
            ax_p.text(C - 2, 71.45, f"$N_{{\\mathrm{{pool}}}}=C={C}$", fontsize=7.6, color="#333333", va="top", ha="right")
        ax_p.legend(loc="lower right", fontsize=6.9, framealpha=0.92)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_alpha_regime_latent.{ext}")
    plt.close(fig)


def plot_fig5_fewshot_lora(d: dict[str, pd.DataFrame]) -> None:
    fs2a = d["fs2a"]
    fsst = d["fsst"]
    lora_df = d["labram_lora"]
    df2a = d["main"][d["main"].dataset == "2a"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6))

    # Panel A: 2a few-shot
    ax = axes[0]
    curves_2a = [
        ("reve",   "cpdsa",  "REVE + CP-DSA",   "#0072b2", "o-"),
        ("reve",   "native", r"REVE + $\mu$V/100", "#0072b2", "o--"),
        ("labram", "cpdsa",  "LaBraM + CP-DSA", "#009e73", "s-"),
        ("labram", "native", r"LaBraM + $\mu$V/100", "#009e73", "s--"),
        ("eegpt",  "cpdsa",  "EEGPT + CP-DSA",  "#e69f00", "^-"),
        ("eegpt",  "std_ea", "EEGPT + Std-EA",  "#d55e00", "^:"),
        ("TS-EA",  "ea",     "TS-EA (bb)",      "#555555", "d-."),
    ]
    for m, c, lbl, col, sty in curves_2a:
        s = fs2a[(fs2a.model == m) & (fs2a.condition == c) & (fs2a.regime == "pooled")].groupby("k")["acc"].mean() * 100
        ax.plot(s.index, s.values, sty, color=col, linewidth=1.7, markersize=4.5, label=lbl)
    ax.set_title("(a) BCI IV 2a Few-Shot Calibration\n(9 Subjects, Cross-Session)")
    ax.set_xlabel("Labelled target trials per class (k)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks([0, 2, 4, 8, 16, 32])
    ax.set_ylim(50.5, 80.5)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.36), fontsize=7.0, framealpha=0.92)

    # Panel B: Deduplicated Acute Stroke few-shot (n=47)
    ax = axes[1]
    curves_st = [
        ("reve",   "scale_zscore", r"REVE ($\alpha=0$+LSS)", "#0072b2", "o-"),
        ("reve",   "cpdsa",        r"REVE (CP-DSA $\alpha=0.8$)", "#56b4e9", "o-."),
        ("reve",   "native",       r"REVE ($\mu$V/100)",     "#0072b2", "o--"),
        ("labram", "cpdsa",        "LaBraM (CP-DSA)",        "#009e73", "s-"),
        ("eegpt",  "cpdsa",        "EEGPT (CP-DSA)",         "#e69f00", "^-"),
        ("TS-EA",  "ea",           "TS-EA (bb)",             "#555555", "d-."),
    ]
    for m, c, lbl, col, sty in curves_st:
        s = fsst[(fsst.model == m) & (fsst.condition == c) & (fsst.regime == "pooled")].groupby("k")["acc"].mean() * 100
        ax.plot(s.index, s.values, sty, color=col, linewidth=1.7, markersize=4.5, label=lbl)
    ax.set_title("(b) Deduplicated Acute Stroke Few-Shot\n(47 Independent Patients, 29ch)")
    ax.set_xlabel("Labelled target trials per class (k)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks([0, 2, 4, 8])
    ax.set_ylim(49.5, 61.5)
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.92)

    # Panel C: Frozen vs LoRA on LaBraM (2a) — honest labels!
    ax = axes[2]
    sl = df2a[df2a.model == "labram"]
    frozen_vals = [
        sl[sl.condition == "native"]["acc"].mean() * 100,
        sl[sl.condition == "std_ea"]["acc"].mean() * 100,
        sl[sl.condition == "cpdsa"]["acc"].mean() * 100,
    ]
    lora_vals = [
        lora_df[lora_df.condition == "native"]["acc"].mean() * 100,
        lora_df[lora_df.condition == "std_ea"]["acc"].mean() * 100,
        lora_df[lora_df.condition == "cpdsa_0.8"]["acc"].mean() * 100,
    ]
    xpos = np.arange(3)
    bw = 0.34
    ax.bar(xpos - bw / 2, frozen_vals, width=bw, color="#0072b2", label="Frozen + LSS + Ridge")
    ax.bar(xpos + bw / 2, lora_vals,   width=bw, color="#e69f00", label="LoRA r=4 (input align only)")
    for i in range(3):
        ax.text(xpos[i] - bw / 2, frozen_vals[i] + 0.6, f"{frozen_vals[i]:.1f}", ha="center", fontsize=7.8, fontweight="bold")
        ax.text(xpos[i] + bw / 2, lora_vals[i] + 0.6, f"{lora_vals[i]:.1f}", ha="center", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xpos)
    ax.set_xticklabels([r"$\mu$V/100", "Std-EA", r"SM-SEA ($\alpha{=}0.8$)"])
    ax.set_ylim(55, 80)
    ax.set_ylabel("Label-Free LOSO Accuracy (%)")
    ax.set_title("(c) Frozen CP-DSA vs. LaBraM-LoRA\n(BCI IV 2a, 9 Subjects)")
    ax.legend(loc="upper left", fontsize=7.3)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_fewshot_lora.{ext}")
    plt.close(fig)


def plot_fig6_sota_and_lora(d: dict[str, pd.DataFrame]) -> None:
    df_main, df_deep, df_deep_bb, df_lora, mi_df = d["main"], d["deep"], d["deep_bb"], d["lora"], d["mi"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.6), gridspec_kw={"width_ratios": [1.65, 1.0]})

    n_cho = int(df_main[df_main.dataset == "cho"]["subject"].nunique())
    benchmarks = [
        ("2a", "2a (2-cl)\nn=9"),
        ("2a_4class", "2a (4-cl)\nn=9"),
        ("2b", "2b (3ch)\nn=9"),
        ("weibo", "Weibo (60ch)\nn=10"),
        ("cho", f"Cho (21ch)\nn={n_cho}"),
        ("stroke", "Stroke (29ch)\nn=47"),
    ]
    x = np.arange(len(benchmarks))
    w = 0.115

    v_ts, v_eeg_mi, v_sh_mi, v_eeg_bb, v_sh_bb, v_frozen, v_lora = [], [], [], [], [], [], []
    for ds, _ in benchmarks:
        if ds in mi_df.dataset.unique():
            v_ts.append(mi_df[(mi_df.dataset == ds) & (mi_df.model == "TS-EA")]["acc"].mean() * 100)
        else:
            v_ts.append(df_main[(df_main.dataset == ds) & (df_main.model == "TS-EA")]["acc"].mean() * 100)
        v_eeg_mi.append(df_deep[(df_deep.dataset == ds) & (df_deep.model == "eegnet")]["acc"].mean() * 100)
        v_sh_mi.append(df_deep[(df_deep.dataset == ds) & (df_deep.model == "shallow")]["acc"].mean() * 100)
        v_eeg_bb.append(df_deep_bb[(df_deep_bb.dataset == ds) & (df_deep_bb.model == "eegnet")]["acc"].mean() * 100)
        v_sh_bb.append(df_deep_bb[(df_deep_bb.dataset == ds) & (df_deep_bb.model == "shallow")]["acc"].mean() * 100)
        sub_r = df_main[(df_main.dataset == ds) & (df_main.model == "reve") & (df_main.condition == "cpdsa")]
        v_frozen.append(sub_r["acc"].mean() * 100)
        sub_l = df_lora[(df_lora.dataset == ds) & (df_lora.condition == "cpdsa_auto") & (df_lora.readout == "lora_lss")]
        v_lora.append(sub_l["acc"].mean() * 100 if len(sub_l) else np.nan)

    series = [
        (v_ts,     -3 * w, "#888888", None,  "TS-EA (8–30 Hz)"),
        (v_eeg_mi, -2 * w, "#f0c060", "///", "EEGNet (8–30 Hz)"),
        (v_sh_mi,  -1 * w, "#dda5c4", "///", "ShallowConvNet (8–30 Hz)"),
        (v_eeg_bb,  0 * w, "#d55e00", None,  "EEGNet (0.5–45 Hz)"),
        (v_sh_bb,  +1 * w, "#9e2a6b", None,  "ShallowConvNet (0.5–45 Hz)"),
        (v_frozen, +2 * w, "#56b4e9", None,  r"Frozen REVE + CP-DSA ($\alpha=0.8$)"),
        (v_lora,   +3 * w, "#0072b2", None,  r"REVE-LoRA ($\alpha=0.8$, LSS+Ridge)"),
    ]
    for vals, off, col, hatch, lbl in series:
        ax1.bar(x + off, vals, width=w, color=col, hatch=hatch, edgecolor="white" if hatch else "none", linewidth=0.4, label=lbl)

    # Label the top-performing bar per benchmark honestly across ALL 7 methods
    for i in range(len(benchmarks)):
        col_vals = [s[0][i] for s in series]
        best_j = int(np.nanargmax(col_vals))
        best_val = col_vals[best_j]
        best_off = series[best_j][1]
        best_col = series[best_j][2]
        ax1.text(x[i] + best_off, best_val + 0.8, f"{best_val:.1f}", ha="center", va="bottom",
                 fontsize=7.0, fontweight="bold", color=best_col)

    ax1.set_xticks(x)
    ax1.set_xticklabels([b[1] for b in benchmarks])
    ax1.set_ylabel("Label-Free LOSO Accuracy (%)")
    ax1.set_ylim(40, 94)
    ax1.set_title("(a) MI-Band & Broadband CNNs vs. REVE (Frozen & Unified LoRA)")
    ax1.legend(loc="upper center", fontsize=6.6, ncol=3, framealpha=0.95, columnspacing=0.9)

    # Panel B: Decoupled REVE-LoRA readout & alignment ablation on strictly unseen 2a (2-cl & 4-cl)
    df_dec = d["lora_decoupled"]
    tasks = [("2a", "BCI IV 2a\n(2-class, unseen)"), ("2a_4class", "BCI IV 2a\n(4-class, unseen)")]
    conds = [
        ("orig", "native",     "lora_head",        r"$\mu$V/100 + LoRA (head)",        "#999999"),
        ("orig", "native",     "lora_lss",         r"$\mu$V/100 + LoRA (LSS+Ridge)",   "#bdbdbd"),
        ("orig", "cpdsa_auto", "lora_head",        "CP-DSA + LoRA (head)",             "#56b4e9"),
        ("dec",  "cpdsa_a0.8", "lora_ridge_nolss", "CP-DSA + LoRA + Ridge (no LSS)",   "#e69f00"),
        ("dec",  "cpdsa_a0.8", "lora_ridge_lss",   "CP-DSA + LoRA + Ridge + LSS",      "#0072b2"),
    ]
    xt = np.arange(len(tasks))
    bw = 0.15
    for idx, (src_t, c, rd, lbl, col) in enumerate(conds):
        src_df = df_dec if (src_t == "dec" and len(df_dec)) else df_lora
        vals = [src_df[(src_df.dataset == ds) & (src_df.condition == c) & (src_df.readout == rd)]["acc"].mean() * 100 for ds, _ in tasks]
        offset = (idx - 2) * bw
        ax2.bar(xt + offset, vals, width=bw, color=col, label=lbl)
        for ti, val in enumerate(vals):
            ax2.text(xt[ti] + offset, val + 0.7, f"{val:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if idx == 4 else "normal")

    ax2.set_xticks(xt)
    ax2.set_xticklabels([t[1] for t in tasks])
    ax2.set_ylabel("Label-Free LOSO Accuracy (%)")
    ax2.set_ylim(42, 89)
    ax2.set_title("(b) Decoupled REVE Top-6 LoRA Readout & LSS Ablation\n(Strictly Unseen BCI IV 2a)")
    ax2.legend(loc="upper right", fontsize=6.9, framealpha=0.92)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig6_sota_deep_and_reve_lora.{ext}")
    plt.close(fig)


# ==================== AUTO-GENERATED STATS & LATEX TABLES ====================

def generate_stats_and_latex(d: dict[str, pd.DataFrame]) -> None:
    df_main, df_mi, df_deep, df_lora, df_off, df_aud, df_ps = (
        d["main"], d["mi"], d["deep"], d["lora"], d["official"], d["cbramod_audit"], d["pool_sweep"]
    )
    all_ds = ["2a", "2a_4class", "2b", "weibo", "cho", "stroke"]
    bin_ds = ["2a", "2b", "weibo", "cho", "stroke"]
    hlth_ds = ["2a", "2b", "weibo", "cho"]

    md = ["# Complete Verified Statistical Summary Report (Revised N=122, Clean 60ch Weibo, Pre-proj CBraMod)\n"]
    tex = ["% AUTO-GENERATED LATEX TABLES FROM RAW CSVs — DO NOT EDIT NUMBERS BY HAND\n"]

    # Helper to compute mean/sd
    def ms(arr: np.ndarray) -> tuple[float, float]:
        return float(arr.mean() * 100.0), float(arr.std(ddof=1) * 100.0)

    # --- TABLE: Main 6-benchmark table ---
    # Collect all rows first so we can programmatically bold best-within-FM and underline overall-best per dataset!
    row_specs = [
        ("header", r"\multicolumn{8}{l}{\textit{Classical \& End-to-End Deep Baselines (8--30\,Hz, EA + Target-Pool AdaBN)}} \\"),
        ("ts_bb",   "TS-EA",          "Broadband (0.5--45\\,Hz)"),
        ("ts_mi",   "TS-EA",          "MI-band (8--30\\,Hz)"),
        ("eegnet",  "EEGNet",         "End-to-end EA+AdaBN"),
        ("shallow", "ShallowConvNet", "End-to-end EA+AdaBN"),
        ("eacnn",   "EA-CNN",         "End-to-end EA+AdaBN"),
        ("mid", ""),
        ("header", r"\multicolumn{8}{l}{\textit{Frozen Pretrained EEG Foundation Models (0.5--45\,Hz, Closed-Form Ridge Probe)}} \\"),
    ]

    def fetch_arr(kind: str, ds: str, model: str = "", cond: str = "") -> np.ndarray | None:
        if kind == "ts_bb":
            return df_main[(df_main.dataset == ds) & (df_main.model == "TS-EA")]["acc"].values
        if kind == "ts_mi":
            sub = df_mi[(df_mi.dataset == ds) & (df_mi.model == "TS-EA")]
            return sub["acc"].values if len(sub) else None
        if kind in ("eegnet", "shallow", "eacnn"):
            return df_deep[(df_deep.dataset == ds) & (df_deep.model == kind)]["acc"].values
        if kind == "fm":
            if cond == "official":
                return get_official_series(d, ds, model, with_lss=False).values
            if cond == "official_latz":
                return get_official_series(d, ds, model, with_lss=True).values
            return df_main[(df_main.dataset == ds) & (df_main.model == model) & (df_main.condition == cond)]["acc"].values
        if kind == "lora":
            sub = df_lora[(df_lora.dataset == ds) & (df_lora.condition == "cpdsa_auto") & (df_lora.readout == cond)]
            return sub["acc"].values if len(sub) else None
        return None

    # Compute exact table matrix & track overall max per dataset
    fm_blocks = [
        ("cbramod", "CBraMod (pre-proj)", [
            ("native",        r"Uniform $\mu$V/100 (official)"),
            ("std_ea",        r"Standard EA ($\sigma{=}1,\alpha{=}1$)"),
            ("scale_full_ea", r"Scale-Full-EA + LSS ($\alpha{=}1$)"),
            ("cpdsa",         r"CP-DSA ($\alpha{=}0.8$ + LSS)"),
        ]),
        ("labram", "LaBraM", [
            ("native",        r"Uniform $\mu$V/100 (official)"),
            ("std_ea",        r"Standard EA ($\sigma{=}1,\alpha{=}1$)"),
            ("scale_full_ea", r"Scale-Full-EA + LSS ($\alpha{=}1$)"),
            ("cpdsa",         r"CP-DSA ($\alpha{=}0.8$ + LSS)"),
        ]),
        ("eegpt", "EEGPT", [
            ("native",        r"Uniform $\mu$V/100 (no LSS)"),
            ("official",      r"Official CAR+mV (no LSS)"),
            ("std_ea",        r"Standard EA ($\sigma{=}1,\alpha{=}1$)"),
            ("scale_full_ea", r"Scale-Full-EA + LSS ($\alpha{=}1$)"),
            ("cpdsa",         r"CP-DSA ($\alpha{=}0.8$ + LSS)"),
        ]),
        ("reve", "REVE-base", [
            ("native",        r"Uniform $\mu$V/100 (no LSS)"),
            ("official",      r"Official z-score+clip (no LSS)"),
            ("std_ea",        r"Standard EA ($\sigma{=}1,\alpha{=}1$)"),
            ("scale_full_ea", r"Scale-Full-EA + LSS ($\alpha{=}1$)"),
            ("cpdsa",         r"CP-DSA ($\alpha{=}0.8$ + LSS)"),
        ]),
    ]

    # Collect every cell mean to find exact overall best per ds
    all_means_by_ds: dict[str, list[float]] = {ds: [] for ds in all_ds}
    for kind in ("ts_bb", "ts_mi", "eegnet", "shallow", "eacnn"):
        for ds in all_ds:
            arr = fetch_arr(kind, ds)
            if arr is not None:
                all_means_by_ds[ds].append(float(arr.mean() * 100))
    for m, _, clist in fm_blocks:
        for c, _ in clist:
            for ds in all_ds:
                arr = fetch_arr("fm", ds, m, c)
                all_means_by_ds[ds].append(float(arr.mean() * 100))
    for rd in ("lora_head", "lora_lss"):
        for ds in all_ds:
            arr = fetch_arr("lora", ds, "", rd)
            all_means_by_ds[ds].append(float(arr.mean() * 100))
    overall_max = {ds: max(vals) for ds, vals in all_means_by_ds.items()}

    tex.append("% === TABLE MAIN BENCHMARK ===")
    tex.append(r"\begin{tabular}{llcccccc}")
    tex.append(r"\toprule")
    tex.append(r"Model & Condition / Regime & 2a (2-cl, $n{=}9$) & 2a (4-cl, $n{=}9$) & 2b ($n{=}9$) & Weibo ($n{=}10$) & Cho ($n{=}47$) & Stroke ($n{=}47$) \\")
    tex.append(r"\midrule")
    tex.append(r"\multicolumn{8}{l}{\textit{Classical \& End-to-End Deep Baselines (8--30\,Hz, EA + Target-Pool AdaBN)}} \\")
    for kind, mlbl, clbl in [("ts_bb", "TS-EA", "Broadband (0.5--45\\,Hz)"),
                             ("ts_mi", "TS-EA", "MI-band (8--30\\,Hz)"),
                             ("eegnet", "EEGNet", "End-to-end EA+AdaBN"),
                             ("shallow", "ShallowConvNet", "End-to-end EA+AdaBN"),
                             ("eacnn", "EA-CNN", "End-to-end EA+AdaBN")]:
        cells = []
        for ds in all_ds:
            arr = fetch_arr(kind, ds)
            if arr is None:
                cells.append("---")
            else:
                mu, sd = ms(arr)
                s = f"{mu:.2f} $\\pm$ {sd:.1f}"
                if abs(mu - overall_max[ds]) < 1e-6:
                    s = f"\\underline{{{s}}}"
                cells.append(s)
        tex.append(f"{mlbl} & {clbl} & " + " & ".join(cells) + r" \\")

    tex.append(r"\midrule")
    tex.append(r"\multicolumn{8}{l}{\textit{Frozen Pretrained EEG Foundation Models (0.5--45\,Hz, Closed-Form Ridge Probe)}} \\")
    for bi, (m, mlbl, clist) in enumerate(fm_blocks):
        if bi > 0:
            tex.append(r"\midrule")
        # Find best within this FM block per ds
        block_max = {}
        for ds in all_ds:
            block_max[ds] = max(float(fetch_arr("fm", ds, m, c).mean() * 100) for c, _ in clist)
        tex.append(f"\\multirow{{{len(clist)}}}{{*}}{{{mlbl}}}")
        for c, clbl in clist:
            cells = []
            for ds in all_ds:
                mu, sd = ms(fetch_arr("fm", ds, m, c))
                s = f"{mu:.2f} $\\pm$ {sd:.1f}"
                is_blk = abs(mu - block_max[ds]) < 1e-6
                is_all = abs(mu - overall_max[ds]) < 1e-6
                if is_all and is_blk:
                    s = f"\\textbf{{\\underline{{{s}}}}}"
                elif is_all:
                    s = f"\\underline{{{s}}}"
                elif is_blk:
                    s = f"\\textbf{{{s}}}"
                cells.append(s)
            tex.append(f" & {clbl} & " + " & ".join(cells) + r" \\")

    tex.append(r"\midrule")
    tex.append(r"\multicolumn{8}{l}{\textit{Parameter-Efficient Top-6 LoRA Adaptation on REVE-base ($r=8$, $<0.30\%$ Trainable Params)$^{\dagger}$}} \\")
    lora_block_max = {ds: max(float(fetch_arr("lora", ds, "", rd).mean() * 100) for rd in ("lora_head", "lora_lss")) for ds in all_ds}
    tex.append(r"\multirow{2}{*}{REVE-LoRA}")
    for rd, clbl in [("lora_head", "CP-DSA + LoRA (head)"), ("lora_lss", "CP-DSA + LoRA + LSS")]:
        cells = []
        for ds in all_ds:
            mu, sd = ms(fetch_arr("lora", ds, "", rd))
            s = f"{mu:.2f} $\\pm$ {sd:.1f}"
            is_blk = abs(mu - lora_block_max[ds]) < 1e-6
            is_all = abs(mu - overall_max[ds]) < 1e-6
            if is_all and is_blk:
                s = f"\\textbf{{\\underline{{{s}}}}}"
            elif is_all:
                s = f"\\underline{{{s}}}"
            elif is_blk:
                s = f"\\textbf{{{s}}}"
            cells.append(s)
        tex.append(f" & {clbl} & " + " & ".join(cells) + r" \\")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append("")

    # --- MD: Detailed per-dataset numbers ---
    md.append("## 1. Per-Dataset Means +/- SD (All 6 Benchmarks, N=122 Unique Binary Subjects)\n")
    for ds in all_ds:
        n_s = df_main[df_main.dataset == ds]["subject"].nunique()
        md.append(f"### {ds} (n={n_s})")
        for kind, lbl in [("ts_bb", "TS-EA (bb)"), ("ts_mi", "TS-EA (8-30Hz)"), ("eegnet", "EEGNet"), ("shallow", "ShallowConvNet"), ("eacnn", "EA-CNN")]:
            arr = fetch_arr(kind, ds)
            if arr is not None:
                mu, sd = ms(arr)
                md.append(f"- {lbl:18s}: {mu:5.2f} +/- {sd:5.2f}%")
        for m in ["cbramod", "labram", "eegpt", "reve"]:
            parts = []
            for c in ["native", "native_latz", "std_zscore", "std_ea", "scale_zscore", "scale_full_ea", "cpdsa_a0.8", "cpdsa"]:
                arr = fetch_arr("fm", ds, m, c)
                mu, sd = ms(arr)
                parts.append(f"{c}={mu:.2f}({sd:.1f})")
            if m in ("eegpt", "reve"):
                for c in ["official", "official_latz"]:
                    arr = fetch_arr("fm", ds, m, c)
                    mu, sd = ms(arr)
                    parts.append(f"{c}={mu:.2f}({sd:.1f})")
            md.append(f"- {m:8s}: " + " | ".join(parts))
        for rd in ("lora_head", "lora_lss"):
            mu, sd = ms(fetch_arr("lora", ds, "", rd))
            md.append(f"- REVE-LoRA {rd:9s}: {mu:5.2f} +/- {sd:5.2f}%")
        md.append("")

    # --- TABLE: Pooled N=122 paired stats for Fixed CP-DSA ---
    md.append("## 2. Pooled Paired Wilcoxon Statistics for Fixed CP-DSA (alpha=0.8 + LSS)\n")
    tex.append("% === TABLE POOLED STATS (N=122) ===")
    tex.append(r"\begin{tabular}{llccccc}")
    tex.append(r"\toprule")
    tex.append(r"Contrast (Fixed CP-DSA vs.) & Model & Mean A vs.\ B (\%) & $\Delta$ (95\% CI, pp) & W / L & $p_{\mathrm{raw}}$ & $p_{\mathrm{Holm}}$ \\")

    for tag, ds_list, write_tex in [
        ("All 5 Binary Cohorts (N=122)", bin_ds, True),
        ("Healthy 4 Binary Cohorts (N=75)", hlth_ds, False),
        ("Clean Unconfounded Sensitivity Check (2a+2b+Cho, N=65)", ["2a", "2b", "cho"], False),
        ("Acute Stroke Deduplicated (N=47)", ["stroke"], False),
    ]:
        md.append(f"### {tag}")
        contrast_list = [
            ("native",        r"Uniform $\mu$V/100 (no LSS)"),
            ("official",      r"Official Preproc (no LSS)"),
            ("official_latz", r"Official Preproc + LSS"),
            ("std_ea",        r"Standard EA ($\sigma{=}1, \alpha{=}1$)"),
            ("scale_full_ea", r"Scale-Full-EA + LSS ($\alpha{=}1$)"),
            ("cpdsa_a0.8",    r"SM-SEA ($\alpha{=}0.8$, no LSS)"),
        ]
        for base_c, tex_lbl in contrast_list:
            pvals, recs = [], []
            for m in ["cbramod", "labram", "eegpt", "reve"]:
                diffs, va, vb = [], [], []
                for ds in ds_list:
                    sub = df_main[(df_main.dataset == ds) & (df_main.model == m)]
                    a = sub[sub.condition == "cpdsa"].set_index("subject")["acc"]
                    if base_c == "official":
                        b = get_official_series(d, ds, m, with_lss=False)
                    elif base_c == "official_latz":
                        b = get_official_series(d, ds, m, with_lss=True)
                    else:
                        b = sub[sub.condition == base_c].set_index("subject")["acc"]
                    idx = a.index.intersection(b.index)
                    diffs.append((a.loc[idx] - b.loc[idx]).values * 100)
                    va.append(a.loc[idx].values * 100)
                    vb.append(b.loc[idx].values * 100)
                dd = np.concatenate(diffs)
                _, p = wilcoxon(dd) if not np.allclose(dd, 0) else (0, 1.0)
                lo, hi = bootstrap_ci(dd)
                pvals.append(float(p))
                recs.append((m, float(np.concatenate(va).mean()), float(np.concatenate(vb).mean()),
                             float(dd.mean()), lo, hi, int((dd > 0).sum()), int((dd < 0).sum()), len(dd)))
            padj = holm_adjust(pvals)
            for (m, ma, mb, md_v, lo, hi, w_c, l_c, n_c), p, pa in zip(recs, pvals, padj):
                md.append(f"- {m:8s} vs {base_c:13s}: {ma:5.2f}% vs {mb:5.2f}% | d={md_v:+5.2f}% [{lo:+5.2f},{hi:+5.2f}] | W/L={w_c}/{l_c} (n={n_c}) | p={p:.2e} | p_h={pa:.2e}")

            if write_tex and base_c in ("native", "official", "std_ea", "scale_full_ea"):
                tex.append(r"\midrule")
                tex.append(f"\\multirow{{4}}{{*}}{{{tex_lbl}}}")
                m_disp = {"cbramod": "CBraMod (pre-proj)", "labram": "LaBraM", "eegpt": "EEGPT", "reve": "REVE-base"}
                for (m, ma, mb, md_v, lo, hi, w_c, l_c, _), p, pa in zip(recs, pvals, padj):
                    p_h_str = fmt_p_tex(pa)
                    if pa < 0.05 and md_v > 0:
                        p_h_str = f"\\textbf{{{p_h_str}}}"
                    tex.append(
                        f" & {m_disp[m]} & {ma:.2f} vs.\\ {mb:.2f} & ${md_v:+.2f}$ $[{lo:+.2f}, {hi:+.2f}]$ & "
                        f"{w_c} / {l_c} & {fmt_p_tex(p)} & {p_h_str} \\\\"
                    )
        md.append("")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append("")

    # --- TABLE: Spectral contract (8-30 Hz vs 0.5-45 Hz) on clean 60-ch Weibo & 47-subj Stroke ---
    md.append("## 3. Spectral Contract Comparison (Exact Matched Channels, N=122)\n")
    tex.append("% === TABLE SPECTRAL CONTRACT (N=122) ===")
    tex.append(r"\begin{tabular}{lccccccc}")
    tex.append(r"\toprule")
    tex.append(r"Model & Band & 2a ($n{=}9$) & 2b ($n{=}9$) & Weibo 60ch ($n{=}10$) & Cho ($n{=}47$) & Stroke ($n{=}47$) & Pooled $N{=}122$ \\")

    for mi_idx, (m_key, m_disp, cond_use) in enumerate([("TS-EA", "TS-EA", "ea"), ("labram", "LaBraM", "cpdsa"), ("reve", "REVE-base", "cpdsa")]):
        tex.append(r"\midrule")
        v_mi_list, v_bb_list = [], []
        arr_mi_all, arr_bb_all = [], []
        for ds in bin_ds:
            a_mi = df_mi[(df_mi.dataset == ds) & (df_mi.model == m_key) & (df_mi.condition == cond_use)].set_index("subject")["acc"]
            a_bb = df_main[(df_main.dataset == ds) & (df_main.model == m_key) & (df_main.condition == cond_use)].set_index("subject")["acc"]
            idx = a_mi.index.intersection(a_bb.index)
            v_mi_list.append(float(a_mi.loc[idx].mean() * 100))
            v_bb_list.append(float(a_bb.loc[idx].mean() * 100))
            arr_mi_all.append(a_mi.loc[idx].values * 100)
            arr_bb_all.append(a_bb.loc[idx].values * 100)
        p_mi = np.concatenate(arr_mi_all)
        p_bb = np.concatenate(arr_bb_all)
        diff = p_bb - p_mi
        _, pval = wilcoxon(diff)
        lo, hi = bootstrap_ci(diff)
        md.append(f"- {m_disp:10s}: 8-30Hz={p_mi.mean():.2f}% vs 0.5-45Hz={p_bb.mean():.2f}% | d_bb={diff.mean():+.2f}% [{lo:+.2f},{hi:+.2f}] | W/L={(diff>0).sum()}/{(diff<0).sum()} | p={pval:.2e}")
        md.append("  per-ds mi: " + ", ".join(f"{ds}={v:.2f}" for ds, v in zip(bin_ds, v_mi_list)))
        md.append("  per-ds bb: " + ", ".join(f"{ds}={v:.2f}" for ds, v in zip(bin_ds, v_bb_list)))

        tex.append(f"\\multirow{{2}}{{*}}{{{m_disp}}}")
        c_mi = [f"\\textbf{{{vm:.2f}}}" if vm >= vb else f"{vm:.2f}" for vm, vb in zip(v_mi_list, v_bb_list)]
        c_bb = [f"\\textbf{{{vb:.2f}}}" if vb > vm else f"{vb:.2f}" for vm, vb in zip(v_mi_list, v_bb_list)]
        pool_mi_str = f"\\textbf{{{p_mi.mean():.2f}}}" if p_mi.mean() >= p_bb.mean() else f"{p_mi.mean():.2f}"
        pool_bb_str = f"\\textbf{{{p_bb.mean():.2f}}} ({fmt_p_tex(pval)})" if p_bb.mean() > p_mi.mean() else f"{p_bb.mean():.2f}"
        tex.append(f" & 8--30\\,Hz & " + " & ".join(c_mi) + f" & {pool_mi_str} \\\\")
        tex.append(f" & 0.5--45\\,Hz & " + " & ".join(c_bb) + f" & {pool_bb_str} \\\\")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append("")

    # --- TABLE: SOTA Comparison (Frozen REVE & REVE-LoRA vs TS-EA & Deep CNNs) ---
    md.append("\n## 4. Pooled SOTA Comparisons (Frozen REVE & REVE-LoRA vs TS-EA and Deep CNNs)\n")
    tex.append("% === TABLE SOTA STATS (N=122 & N=75) ===")
    tex.append(r"\begin{tabular}{llccccc}")
    tex.append(r"\toprule")
    tex.append(r"Target Model & Baseline & Mean A vs.\ B (\%) & $\Delta$ (95\% CI, pp) & W / L & $p_{\mathrm{raw}}$ & $p_{\mathrm{Holm}}$ \\")

    def get_sota_series(kind: str, ds: str) -> pd.Series:
        if kind == "ts_mi":
            return df_mi[(df_mi.dataset == ds) & (df_mi.model == "TS-EA")].set_index("subject")["acc"]
        if kind in ("eegnet", "shallow", "eacnn"):
            return df_deep[(df_deep.dataset == ds) & (df_deep.model == kind)].set_index("subject")["acc"]
        if kind == "reve_frozen":
            return df_main[(df_main.dataset == ds) & (df_main.model == "reve") & (df_main.condition == "cpdsa")].set_index("subject")["acc"]
        if kind == "reve_lora_head":
            return df_lora[(df_lora.dataset == ds) & (df_lora.condition == "cpdsa_auto") & (df_lora.readout == "lora_head")].set_index("subject")["acc"]
        if kind == "reve_lora_lss":
            return df_lora[(df_lora.dataset == ds) & (df_lora.condition == "cpdsa_auto") & (df_lora.readout == "lora_lss")].set_index("subject")["acc"]
        raise ValueError(kind)

    base_disp = {
        "ts_mi": "TS-EA (8--30\\,Hz)",
        "eegnet": "EEGNet (EA+AdaBN)",
        "shallow": "ShallowConvNet",
        "eacnn": "EA-CNN",
        "reve_frozen": "Frozen REVE (CP-DSA)",
    }
    tgt_disp = {
        "reve_frozen": "Frozen REVE + CP-DSA",
        "reve_lora_head": "REVE + CP-DSA + LoRA (head)",
        "reve_lora_lss": r"\textbf{REVE + CP-DSA + LoRA + LSS}",
    }

    for tag, dlist, tgts in [
        ("All 5 Binary Cohorts (N=122)", bin_ds, ["reve_frozen", "reve_lora_head", "reve_lora_lss"]),
        ("Healthy 4 Binary Cohorts (N=75)", hlth_ds, ["reve_frozen", "reve_lora_lss"]),
    ]:
        md.append(f"### {tag}")
        tex.append(r"\midrule")
        tex.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{tag}}}}} \\\\")
        for ti, tgt in enumerate(tgts):
            if ti > 0:
                tex.append(r"\midrule")
            bases = ["ts_mi", "eegnet", "shallow", "eacnn"] + (["reve_frozen"] if tgt != "reve_frozen" else [])
            pvals, recs = [], []
            for base in bases:
                diffs, va, vb = [], [], []
                for ds in dlist:
                    a, b = get_sota_series(tgt, ds), get_sota_series(base, ds)
                    idx = a.index.intersection(b.index)
                    diffs.append((a.loc[idx] - b.loc[idx]).values * 100)
                    va.append(a.loc[idx].values * 100)
                    vb.append(b.loc[idx].values * 100)
                dd = np.concatenate(diffs)
                _, p = wilcoxon(dd)
                lo, hi = bootstrap_ci(dd)
                pvals.append(float(p))
                recs.append((base, float(np.concatenate(va).mean()), float(np.concatenate(vb).mean()),
                             float(dd.mean()), lo, hi, int((dd > 0).sum()), int((dd < 0).sum()), len(dd)))
            padj = holm_adjust(pvals)
            for (base, ma, mb, md_v, lo, hi, w_c, l_c, n_c), p, pa in zip(recs, pvals, padj):
                md.append(f"- {tgt:14s} vs {base:11s}: {ma:5.2f}% vs {mb:5.2f}% | d={md_v:+5.2f}% [{lo:+5.2f},{hi:+5.2f}] | W/L={w_c}/{l_c} (n={n_c}) | p={p:.2e} | p_h={pa:.2e}")
            if not (tag.startswith("Healthy") and tgt == "reve_frozen"):
                tex.append(f"\\multirow{{{len(bases)}}}{{*}}{{{tgt_disp[tgt]}}}")
                for (base, ma, mb, md_v, lo, hi, w_c, l_c, _), p, pa in zip(recs, pvals, padj):
                    p_h_str = fmt_p_tex(pa)
                    if pa < 0.05 and md_v > 0:
                        p_h_str = f"\\textbf{{{p_h_str}}}"
                    tex.append(
                        f" & {base_disp[base]} & {ma:.2f} vs.\\ {mb:.2f} & ${md_v:+.2f}$ $[{lo:+.2f}, {hi:+.2f}]$ & "
                        f"{w_c} / {l_c} & {fmt_p_tex(p)} & {p_h_str} \\\\"
                    )
        md.append("")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append("")

    # --- SECTION 5: CBraMod Pre- vs Post-proj_out Audit ---
    md.append("## 5. CBraMod Pre- vs. Post-proj_out Audit (N=122)\n")
    for cond in ["native", "std_ea", "scale_full_ea", "cpdsa"]:
        d_all = []
        v_pre_all, v_post_all = [], []
        for ds in bin_ds:
            a = df_aud[(df_aud.dataset == ds) & (df_aud.variant == "pre_proj") & (df_aud.condition == cond)].set_index("subject")["acc"]
            b = df_aud[(df_aud.dataset == ds) & (df_aud.variant == "post_proj") & (df_aud.condition == cond)].set_index("subject")["acc"]
            idx = a.index.intersection(b.index)
            d_all.append((a.loc[idx] - b.loc[idx]).values * 100)
            v_pre_all.append(a.loc[idx].values * 100)
            v_post_all.append(b.loc[idx].values * 100)
        dd = np.concatenate(d_all)
        _, p = wilcoxon(dd)
        md.append(f"- CBraMod {cond:13s}: pre_proj={np.concatenate(v_pre_all).mean():.2f}% vs post_proj={np.concatenate(v_post_all).mean():.2f}% | delta={dd.mean():+.2f}% | W/L={(dd>0).sum()}/{(dd<0).sum()} | p={p:.2e}")
    md.append("")

    # --- SECTION 6: Within-Cohort Pool-Size Sweep Summary ---
    md.append("## 6. Controlled Within-Cohort Pool-Size Sweep Summary\n")
    for ds in ["2a", "weibo"]:
        md.append(f"### {ds}")
        piv = df_ps[df_ps.dataset == ds].groupby(["n_pool", "alpha"])["acc"].mean().unstack() * 100
        md.append(piv.round(2).to_string())
        md.append("")

    # --- SECTION 7: Clean Single-Factor Amplitude Isolation on 2a (EEGPT) ---
    md.append("## 7. Pure Single-Factor Amplitude Scale Isolation on BCI IV 2a (Fixed alpha=1.0 + LSS)\n")
    d2a = d["diag2a"]
    for m in ["cbramod", "labram", "eegpt", "reve"]:
        v005 = d2a[(d2a.model == m) & (d2a.alpha == 1.0) & (d2a.sigma == 0.05) & (d2a.latent == "zscore")]["acc"].mean() * 100
        v020 = d2a[(d2a.model == m) & (d2a.alpha == 1.0) & (d2a.sigma == 0.20) & (d2a.latent == "zscore")]["acc"].mean() * 100
        v100 = d2a[(d2a.model == m) & (d2a.alpha == 1.0) & (d2a.sigma == 1.00) & (d2a.latent == "zscore")]["acc"].mean() * 100
        md.append(f"- {m:8s} (alpha=1.0 + LSS): sigma=0.05 -> {v005:.2f}% | sigma=0.20 -> {v020:.2f}% | sigma=1.00 -> {v100:.2f}% | delta(0.05-1.00)={v005-v100:+.2f}%")

    # --- SECTION 8: Direct LoRA LSS+Ridge vs Head paired test + Decoupled 2a/2a_4class + Timing + Drift + Rank ---
    md.append("\n## 8. Direct REVE-LoRA Readout Paired Tests & Round-2 Audit Tables\n")
    for tag, dlist in [("All 5 Binary (N=122)", bin_ds), ("Healthy 4 Binary (N=75)", hlth_ds)]:
        diffs = []
        for ds in dlist:
            a = df_lora[(df_lora.dataset == ds) & (df_lora.condition == "cpdsa_auto") & (df_lora.readout == "lora_lss")].set_index("subject")["acc"]
            b = df_lora[(df_lora.dataset == ds) & (df_lora.condition == "cpdsa_auto") & (df_lora.readout == "lora_head")].set_index("subject")["acc"]
            idx = a.index.intersection(b.index)
            diffs.append((a.loc[idx] - b.loc[idx]).values * 100)
        dd = np.concatenate(diffs)
        _, p = wilcoxon(dd)
        lo, hi = bootstrap_ci(dd)
        md.append(f"- Direct LoRA (LSS+Ridge) vs (head) [{tag}]: delta={dd.mean():+.2f} pp [{lo:+.2f},{hi:+.2f}] | W/L={(dd>0).sum()}/{(dd<0).sum()} | p={p:.2e}")

    if len(d["lora_decoupled"]):
        md.append("\n### Decoupled REVE-LoRA on Strictly Unseen BCI IV 2a")
        dec = d["lora_decoupled"]
        for ds in dec["dataset"].unique():
            h = dec[(dec.dataset == ds) & (dec.readout == "lora_head")].set_index("subject")["acc"] * 100
            r0 = dec[(dec.dataset == ds) & (dec.readout == "lora_ridge_nolss")].set_index("subject")["acc"] * 100
            r1 = dec[(dec.dataset == ds) & (dec.readout == "lora_ridge_lss")].set_index("subject")["acc"] * 100
            d_lss = (r1 - r0).values
            _, p_lss = wilcoxon(d_lss) if not np.allclose(d_lss, 0) else (0, 1.0)
            md.append(f"- {ds:9s}: head={h.mean():.2f}% | ridge_noLSS={r0.mean():.2f}% ({(r0-h).mean():+.2f} pp) | ridge+LSS={r1.mean():.2f}% (pure LSS={(r1-r0).mean():+.2f} pp, W/L={(d_lss>0).sum()}/{(d_lss<0).sum()}, p={p_lss:.3f})")

    if len(d["timing"]):
        md.append("\n### Offline CP-DSA CPU Timing (ms/subject)")
        md.append(d["timing"].to_string(index=False))

    if len(d["rank_cond"]):
        md.append("\n### Empirical Unregularized Pool Covariance Rank & Conditioning")
        rc = d["rank_cond"]
        for ds, g in rc.groupby("dataset"):
            md.append(f"- {ds:6s}: C={g['n_chans'].iloc[0]}, full_rank={(g['rank_raw']==g['n_chans']).sum()}/{len(g)}, median kappa_raw={g['kappa_raw'].median():.1f}, median kappa_a0.8={g['kappa_a08'].median():.1f}")

    if len(d["drift_heldout"]):
        md.append("\n### Held-out Test-Set Latent Centroid Variance Fraction (Pool-fitted LSS)")
        md.append(d["drift_heldout"].to_string(index=False))

    # --- SECTION 9: Broadband (0.5-45 Hz) CNN Baselines & Cohort-Stratified / Random-Effects Analysis ---
    if len(d["deep_bb"]):
        md.append("\n## 9. Broadband (0.5-45 Hz) End-to-End CNN Baselines & Paired Contrasts\n")
        dbb = d["deep_bb"]
        for ds in all_ds:
            parts = []
            for arch in ["eegnet", "shallow", "eacnn"]:
                sub = dbb[(dbb.dataset == ds) & (dbb.model == arch)]["acc"].values * 100
                if len(sub):
                    parts.append(f"{arch}={sub.mean():.2f}({sub.std(ddof=1):.1f})")
            md.append(f"- {ds:9s}: " + " | ".join(parts))

        for tag, dlist in [("All 5 Binary", bin_ds), ("Healthy 4 Binary", hlth_ds)]:
            md.append(f"\n### Paired Contrasts vs Broadband (0.5-45 Hz) CNNs [{tag}]")
            for tgt in ["reve_frozen", "reve_lora_head", "reve_lora_lss"]:
                pvals, recs = [], []
                for arch in ["eegnet", "shallow", "eacnn"]:
                    diffs, va, vb = [], [], []
                    for ds in dlist:
                        a = get_sota_series(tgt, ds)
                        b = dbb[(dbb.dataset == ds) & (dbb.model == arch)].set_index("subject")["acc"]
                        idx = a.index.intersection(b.index)
                        diffs.append((a.loc[idx] - b.loc[idx]).values * 100)
                        va.append(a.loc[idx].values * 100)
                        vb.append(b.loc[idx].values * 100)
                    dd = np.concatenate(diffs)
                    _, p = wilcoxon(dd)
                    lo, hi = bootstrap_ci(dd)
                    pvals.append(float(p))
                    recs.append((arch, float(np.concatenate(va).mean()), float(np.concatenate(vb).mean()),
                                 float(dd.mean()), lo, hi, int((dd > 0).sum()), int((dd < 0).sum()), len(dd)))
                padj = holm_adjust(pvals)
                for (arch, ma, mb, md_v, lo, hi, wc, lc, nc), p, pa in zip(recs, pvals, padj):
                    md.append(f"- {tgt:14s} vs BB-{arch:7s}: {ma:5.2f}% vs {mb:5.2f}% | d={md_v:+5.2f} pp [{lo:+5.2f},{hi:+5.2f}] | W/L={wc}/{lc} (n={nc}) | p={p:.2e} | p_h={pa:.2e}")

    # Cohort-Equal Macro-Average & DerSimonian-Laird Random-Effects Meta-Analysis across 5 binary cohorts
    md.append("\n## 10. Cohort-Stratified & Random-Effects Cohort Meta-Analysis (Equal-Weight Macro vs DL-RE)\n")
    from scipy.stats import norm
    def dl_random_effects(cohort_diffs: list[np.ndarray]) -> tuple[float, float, float, float, float]:
        # Each entry is per-subject paired differences (in pp) within one cohort
        yi = np.array([c.mean() for c in cohort_diffs])
        vi = np.array([c.var(ddof=1) / len(c) for c in cohort_diffs])
        wi = 1.0 / np.maximum(vi, 1e-9)
        mu_fe = float(np.sum(wi * yi) / np.sum(wi))
        Q = float(np.sum(wi * (yi - mu_fe) ** 2))
        df_q = len(yi) - 1
        c_denom = float(np.sum(wi) - np.sum(wi ** 2) / np.sum(wi))
        tau2 = max(0.0, (Q - df_q) / max(c_denom, 1e-9))
        w_re = 1.0 / (vi + tau2)
        mu_re = float(np.sum(w_re * yi) / np.sum(w_re))
        se_re = float(np.sqrt(1.0 / np.sum(w_re)))
        z = mu_re / max(se_re, 1e-12)
        p_re = float(2.0 * (1.0 - norm.cdf(abs(z))))
        macro = float(yi.mean())
        return macro, mu_re, mu_re - 1.96 * se_re, mu_re + 1.96 * se_re, p_re

    for m in ["cbramod", "labram", "eegpt", "reve"]:
        for base_c in ["native", "official"]:
            c_diffs = []
            for ds in bin_ds:
                sub = df_main[(df_main.dataset == ds) & (df_main.model == m)]
                a = sub[sub.condition == "cpdsa"].set_index("subject")["acc"]
                b = get_official_series(d, ds, m, with_lss=False) if base_c == "official" else sub[sub.condition == base_c].set_index("subject")["acc"]
                idx = a.index.intersection(b.index)
                c_diffs.append((a.loc[idx] - b.loc[idx]).values * 100)
            mac, re_m, lo, hi, p_re = dl_random_effects(c_diffs)
            md.append(f"- Fixed CP-DSA ({m:7s}) vs {base_c:8s}: cohort-macro={mac:+5.2f} pp | DL-RE={re_m:+5.2f} pp [{lo:+5.2f},{hi:+5.2f}] | p_RE={p_re:.2e}")

    for tgt in ["reve_frozen", "reve_lora_lss"]:
        for base in ["ts_mi", "eegnet", "shallow", "eacnn"]:
            c_diffs = []
            for ds in bin_ds:
                a, b = get_sota_series(tgt, ds), get_sota_series(base, ds)
                idx = a.index.intersection(b.index)
                c_diffs.append((a.loc[idx] - b.loc[idx]).values * 100)
            mac, re_m, lo, hi, p_re = dl_random_effects(c_diffs)
            md.append(f"- {tgt:13s} vs {base:8s} (MI): cohort-macro={mac:+5.2f} pp | DL-RE={re_m:+5.2f} pp [{lo:+5.2f},{hi:+5.2f}] | p_RE={p_re:.2e}")

    (RES_DIR / "revised_full_stats_report.md").write_text("\n".join(md), encoding="utf-8")
    (RES_DIR / "revised_auto_tables.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"Wrote {RES_DIR / 'revised_full_stats_report.md'} and {RES_DIR / 'revised_auto_tables.tex'}")


def main() -> None:
    d = load_all()
    plot_fig1_mechanism(d)
    plot_fig2_main_benchmark(d)
    plot_fig3_forest_and_cbramod_audit(d)
    plot_fig4_alpha_and_pool_sweep(d)
    plot_fig5_fewshot_lora(d)
    plot_fig6_sota_and_lora(d)
    generate_stats_and_latex(d)
    print("Generated ALL revised Paper #1 figures, stats report, and auto-generated LaTeX tables.")


if __name__ == "__main__":
    main()
