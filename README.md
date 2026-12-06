# Contract-Preserving Dual-Space Alignment (CP-DSA) for Pretrained EEG Foundation Models

Official code and per-subject benchmark results for:

> **Contract-Preserving Dual-Space Alignment for Pretrained EEG Foundation Models in Cross-Subject Motor-Imagery Decoding**  
> Fang Ren*, Ruihong Liu, Shengcong Huang (*Lanzhou University, Lanzhou, China*)  
> *Submitted to IEEE Transactions on Neural Systems and Rehabilitation Engineering (IEEE TNSRE), 2026.*

---

## Overview

We audit four open-weight EEG foundation models (**CBraMod**, **LaBraM**, **EEGPT**, and **REVE-base**; 4.9M–69.4M parameters) across six leave-one-subject-out (LOSO) motor-imagery benchmarks spanning five complete public cohorts (**N = 127 verified unique subjects**, **25,684 unique EEG trials**, including all 52 Cho2017 subjects and 47 MOABB-deduplicated Liu2024 acute-stroke patients):

1. **Amplitude Scale & Conditioning Isolation:** Pure input scaling ($\sigma = 1.0 \to 0.05$) shifts EEGPT by $+16.05$ pp on BCI IV 2a under fixed full whitening and latent standardization.
2. **Wrapper Readout Audit (`braindecode 1.7.0`):** Bypassing CBraMod's masked-reconstruction `proj_out` head recovers $+3.54$ pp across $N=127$ ($p=3.82\times 10^{-6}$) and eliminates a spurious preference reversal.
3. **Contract-Preserving Dual-Space Alignment (CP-DSA):** Globally fixed diagonally shrunk scale-matched alignment ($\alpha = 0.8$, $\sigma_m$) + unsupervised target-pool latent-space standardization (LSS) significantly outperforms uniform $\mu$V/100 across all four models ($+2.53$ to $+9.72$ pp, $p_{\mathrm{Holm}} \le 0.013$, confirmed by DerSimonian–Laird random-effects meta-analysis) and published preprocessing on healthy cohorts ($N=80$, $p_{\mathrm{Holm}} \le 0.002$).
4. **Bandwidth-Matched Deep CNNs & Unified Top-6 REVE-LoRA:** Evaluates EEGNet, ShallowConvNet, and EA-CNN (EA+AdaBN) in both 8–30 Hz and 0.5–45 Hz bands alongside unified $\alpha=0.8$ Top-6 REVE-LoRA ($<0.30\%$ trainable parameters).

---

## Repository Structure

```text
cpdsa-eeg-fm/
├── eeg_fm_align/
│   ├── alignment.py                # Stage 1 (SM-SEA) & Stage 2 (LSS) implementation
│   ├── datasets.py                 # MOABB 1.5.0 loaders + Liu2024 deduplication ({5,15,49} excluded)
│   ├── complete_cho52.py           # Completes all 52/52 Cho2017 subjects from GigaDB
│   ├── fm_wrappers.py              # CBraMod (pre-/post-proj_out), LaBraM, EEGPT, REVE-base wrappers
│   ├── fast_probe.py               # Closed-form GPU Ridge probe (primal/dual Woodbury)
│   ├── diag_scale_alpha.py         # Single-factor scale x shrinkage diagnostic (Fig. 1)
│   ├── run_benchmark.py            # Main 6-benchmark LOSO evaluation
│   ├── run_ablations.py            # Fine-grid alpha, pool-size sweep, spectral bandwidth ablations
│   ├── run_deep_baselines.py       # End-to-end 8-30 Hz CNN baselines (EEGNet, ShallowConvNet, EA-CNN)
│   ├── run_fewshot_and_lora.py     # Few-shot label-savings curves & LaBraM-LoRA
│   ├── run_reve_lora.py            # Top-6 REVE-LoRA adaptation
│   ├── run_revision_part1.py       # Official preprocessing, CBraMod proj_out audit, 60ch Weibo
│   ├── run_revision_part2.py       # Controlled pool-size sweep & deduplicated Stroke re-runs
│   ├── run_revision2_paper1.py     # 3-way LoRA readout decoupling, CPU timing, held-out drift
│   ├── run_revision3_noncho.py     # Broadband 0.5-45 Hz CNNs & unified alpha=0.8 Stroke LoRA
│   ├── run_cho52_all.py            # Complete 52/52 Cho2017 suite
│   ├── build_revised_assets.py     # Reproduces all 6 figures, tables & stats directly from CSVs
│   └── results/                    # Verified per-subject CSVs for all N=127 subjects
├── figures/                        # Generated PDF/PNG publication figures
├── requirements.txt
└── LICENSE
```

---

## Quick Start: Reproduce All Figures, Tables, and Statistics (CPU, < 10 s)

All per-subject CSV results for all $N=127$ unique subjects are included in `eeg_fm_align/results/`. You can immediately reproduce every figure (`figures/fig1..fig6.{pdf,png}`), Wilcoxon/Holm/bootstrap test, and DerSimonian–Laird random-effects meta-analysis on CPU without downloading raw EEG datasets or GPU weights:

```bash
pip install numpy scipy pandas matplotlib
python -m eeg_fm_align.build_revised_assets
```

Outputs are written to `figures/` and `eeg_fm_align/results/revised_full_stats_report.md`.

---

## Full End-to-End GPU Reproduction

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Download public datasets via MOABB 1.5.0:**  
   All five cohorts (`BNCI2014_001` [2a], `BNCI2014_004` [2b], `Weibo2014`, `Cho2017`, `Liu2024`) are fetched automatically on first run. Pretrained weights are fetched from Hugging Face Hub (`braindecode/cbramod-pretrained`, `braindecode/labram-pretrained`, `braindecode/eegpt-pretrained`, `brain-bzh/reve-base`).  
   *(Note: `datasets.py` automatically excludes MOABB-documented duplicate subject IDs `{5, 15, 49}` in `Liu2024` prior to fold construction.)*
3. **Run benchmarks:**
   ```bash
   python -m eeg_fm_align.run_benchmark
   python -m eeg_fm_align.run_deep_baselines
   python -m eeg_fm_align.run_revision3_noncho
   python -m eeg_fm_align.run_reve_lora
   ```

---

## Companion Work (Online Cold-Start Streaming)

For strictly trial-level causal cold-start streaming from Trial 1 without an offline calibration pool (**S-CPDSA-EMA / PA-LSS**, submitted concurrently to *Biomedical Signal Processing and Control*), please see our companion repository: [https://github.com/Lu-Zi-Yuan/scpdsa-ema-online](https://github.com/Lu-Zi-Yuan/scpdsa-ema-online).

## Citation

```bibtex
@article{ren2026cpdsa,
  title={Contract-Preserving Dual-Space Alignment for Pretrained {EEG} Foundation Models in Cross-Subject Motor-Imagery Decoding},
  author={Ren, Fang and Liu, Ruihong and Huang, Shengcong},
  journal={Submitted to IEEE Transactions on Neural Systems and Rehabilitation Engineering},
  year={2026}
}
```
