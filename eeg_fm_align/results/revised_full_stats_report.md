# Complete Verified Statistical Summary Report (Revised N=122, Clean 60ch Weibo, Pre-proj CBraMod)

## 1. Per-Dataset Means +/- SD (All 6 Benchmarks, N=122 Unique Binary Subjects)

### 2a (n=9)
- TS-EA (bb)        : 61.42 +/- 12.31%
- TS-EA (8-30Hz)    : 71.22 +/-  9.67%
- EEGNet            : 75.46 +/- 11.03%
- ShallowConvNet    : 73.69 +/- 10.17%
- EA-CNN            : 70.45 +/- 10.98%
- cbramod : native=64.12(7.6) | native_latz=66.36(8.3) | std_zscore=63.19(5.0) | std_ea=66.82(7.4) | scale_zscore=62.35(5.7) | scale_full_ea=67.52(8.4) | cpdsa_a0.8=68.06(8.9) | cpdsa=68.36(8.2)
- labram  : native=61.88(5.2) | native_latz=62.04(4.3) | std_zscore=62.65(6.6) | std_ea=68.21(11.5) | scale_zscore=63.58(5.0) | scale_full_ea=66.13(8.7) | cpdsa_a0.8=69.52(8.0) | cpdsa=72.38(7.4)
- eegpt   : native=55.79(7.7) | native_latz=58.49(7.8) | std_zscore=51.54(4.9) | std_ea=52.62(2.5) | scale_zscore=63.89(12.1) | scale_full_ea=68.75(10.4) | cpdsa_a0.8=71.30(12.8) | cpdsa=71.84(11.9) | official=67.28(11.2) | official_latz=70.45(11.9)
- reve    : native=68.13(10.7) | native_latz=72.22(9.9) | std_zscore=70.83(10.1) | std_ea=72.69(11.7) | scale_zscore=74.46(7.9) | scale_full_ea=74.46(11.2) | cpdsa_a0.8=72.76(11.4) | cpdsa=75.15(9.2) | official=69.37(9.9) | official_latz=72.38(8.8)
- REVE-LoRA lora_head: 79.32 +/- 10.51%
- REVE-LoRA lora_lss : 80.71 +/-  8.16%

### 2a_4class (n=9)
- TS-EA (bb)        : 43.29 +/- 13.21%
- TS-EA (8-30Hz)    : 43.06 +/- 13.11%
- EEGNet            : 48.88 +/- 14.96%
- ShallowConvNet    : 48.42 +/- 16.07%
- EA-CNN            : 46.60 +/- 14.16%
- cbramod : native=39.12(7.8) | native_latz=46.57(9.8) | std_zscore=41.63(8.1) | std_ea=46.53(13.3) | scale_zscore=43.67(10.3) | scale_full_ea=46.60(12.7) | cpdsa_a0.8=45.37(13.7) | cpdsa=47.88(15.1)
- labram  : native=36.30(7.4) | native_latz=39.08(9.1) | std_zscore=39.78(8.0) | std_ea=41.82(12.3) | scale_zscore=40.08(8.9) | scale_full_ea=41.55(12.5) | cpdsa_a0.8=48.03(12.8) | cpdsa=48.11(14.0)
- eegpt   : native=32.18(6.2) | native_latz=40.39(9.2) | std_zscore=31.02(4.7) | std_ea=34.80(8.2) | scale_zscore=45.06(12.7) | scale_full_ea=49.27(14.5) | cpdsa_a0.8=48.73(16.8) | cpdsa=51.89(15.6) | official=45.18(15.9) | official_latz=50.62(15.9)
- reve    : native=47.61(14.9) | native_latz=53.86(14.2) | std_zscore=47.18(13.1) | std_ea=52.74(13.6) | scale_zscore=54.90(14.0) | scale_full_ea=52.93(13.9) | cpdsa_a0.8=51.77(14.6) | cpdsa=55.71(13.2) | official=47.03(13.2) | official_latz=54.17(14.1)
- REVE-LoRA lora_head: 59.65 +/- 15.86%
- REVE-LoRA lora_lss : 63.70 +/- 12.42%

### 2b (n=9)
- TS-EA (bb)        : 61.30 +/- 13.55%
- TS-EA (8-30Hz)    : 71.28 +/- 13.33%
- EEGNet            : 76.02 +/- 15.77%
- ShallowConvNet    : 75.36 +/- 15.22%
- EA-CNN            : 74.52 +/- 15.24%
- cbramod : native=69.52(11.2) | native_latz=70.82(11.9) | std_zscore=74.40(14.6) | std_ea=71.81(13.3) | scale_zscore=72.71(13.1) | scale_full_ea=71.85(13.0) | cpdsa_a0.8=72.88(14.2) | cpdsa=71.26(13.3)
- labram  : native=69.95(9.3) | native_latz=71.10(12.9) | std_zscore=72.21(13.4) | std_ea=73.16(12.3) | scale_zscore=71.54(13.4) | scale_full_ea=72.43(13.0) | cpdsa_a0.8=72.81(12.8) | cpdsa=72.53(13.8)
- eegpt   : native=73.18(10.3) | native_latz=74.74(13.9) | std_zscore=51.93(4.1) | std_ea=56.60(3.3) | scale_zscore=74.40(13.9) | scale_full_ea=74.98(13.3) | cpdsa_a0.8=74.98(11.9) | cpdsa=75.31(13.5) | official=67.86(11.8) | official_latz=67.36(12.5)
- reve    : native=73.55(11.1) | native_latz=75.36(13.1) | std_zscore=76.42(12.3) | std_ea=76.04(12.3) | scale_zscore=76.32(11.6) | scale_full_ea=75.72(12.4) | cpdsa_a0.8=75.60(12.4) | cpdsa=75.58(12.5) | official=76.42(12.6) | official_latz=76.31(12.5)
- REVE-LoRA lora_head: 79.19 +/- 12.41%
- REVE-LoRA lora_lss : 78.37 +/- 12.96%

### weibo (n=10)
- TS-EA (bb)        : 61.14 +/- 10.23%
- TS-EA (8-30Hz)    : 64.93 +/- 13.44%
- EEGNet            : 64.34 +/- 11.35%
- ShallowConvNet    : 69.14 +/- 12.17%
- EA-CNN            : 71.30 +/- 16.52%
- cbramod : native=62.79(8.5) | native_latz=62.30(7.5) | std_zscore=61.75(6.4) | std_ea=65.77(12.3) | scale_zscore=63.07(7.4) | scale_full_ea=66.14(13.7) | cpdsa_a0.8=63.55(11.0) | cpdsa=64.96(11.6)
- labram  : native=55.04(6.1) | native_latz=56.75(7.0) | std_zscore=58.54(7.9) | std_ea=67.25(11.1) | scale_zscore=59.91(6.8) | scale_full_ea=67.14(13.6) | cpdsa_a0.8=67.88(11.1) | cpdsa=68.02(8.6)
- eegpt   : native=57.09(7.5) | native_latz=58.61(8.5) | std_zscore=51.68(3.9) | std_ea=51.00(5.2) | scale_zscore=67.61(11.1) | scale_full_ea=67.57(11.9) | cpdsa_a0.8=64.55(12.3) | cpdsa=70.32(13.0) | official=60.89(12.1) | official_latz=65.98(13.9)
- reve    : native=65.16(12.1) | native_latz=68.27(14.2) | std_zscore=64.66(10.3) | std_ea=68.86(11.5) | scale_zscore=70.64(12.5) | scale_full_ea=69.84(10.9) | cpdsa_a0.8=71.21(12.8) | cpdsa=73.64(11.0) | official=66.20(10.1) | official_latz=70.27(14.0)
- REVE-LoRA lora_head: 70.71 +/-  9.73%
- REVE-LoRA lora_lss : 76.12 +/- 13.25%

### cho (n=52)
- TS-EA (bb)        : 62.57 +/- 13.87%
- TS-EA (8-30Hz)    : 64.34 +/- 12.22%
- EEGNet            : 71.81 +/- 14.40%
- ShallowConvNet    : 68.75 +/- 13.02%
- EA-CNN            : 71.39 +/- 14.07%
- cbramod : native=61.97(13.9) | native_latz=62.57(13.3) | std_zscore=62.73(14.4) | std_ea=63.93(11.2) | scale_zscore=64.41(13.6) | scale_full_ea=64.89(10.9) | cpdsa_a0.8=63.89(12.6) | cpdsa=64.97(13.4)
- labram  : native=62.24(12.8) | native_latz=62.86(12.8) | std_zscore=63.02(13.3) | std_ea=62.80(9.1) | scale_zscore=63.50(13.2) | scale_full_ea=63.96(9.9) | cpdsa_a0.8=63.95(11.2) | cpdsa=65.34(11.9)
- eegpt   : native=52.90(5.7) | native_latz=55.17(6.2) | std_zscore=54.10(5.3) | std_ea=55.48(5.8) | scale_zscore=65.86(12.9) | scale_full_ea=67.26(11.4) | cpdsa_a0.8=68.28(11.9) | cpdsa=69.50(12.5) | official=64.47(12.4) | official_latz=64.80(13.8)
- reve    : native=66.78(12.4) | native_latz=69.08(12.5) | std_zscore=67.46(12.6) | std_ea=67.92(12.8) | scale_zscore=70.77(12.4) | scale_full_ea=69.21(12.8) | cpdsa_a0.8=68.21(12.7) | cpdsa=70.52(11.8) | official=67.37(13.1) | official_latz=70.31(12.7)
- REVE-LoRA lora_head: 73.07 +/- 12.27%
- REVE-LoRA lora_lss : 74.81 +/- 10.92%

### stroke (n=47)
- TS-EA (bb)        : 51.60 +/-  9.84%
- TS-EA (8-30Hz)    : 53.83 +/-  9.34%
- EEGNet            : 50.74 +/-  9.89%
- ShallowConvNet    : 49.26 +/- 10.27%
- EA-CNN            : 52.02 +/- 12.50%
- cbramod : native=51.06(10.8) | native_latz=52.66(12.5) | std_zscore=52.34(10.5) | std_ea=54.15(11.0) | scale_zscore=51.91(11.9) | scale_full_ea=52.77(12.1) | cpdsa_a0.8=52.34(11.1) | cpdsa=52.98(11.8)
- labram  : native=50.64(10.9) | native_latz=53.94(10.9) | std_zscore=52.23(10.7) | std_ea=51.28(9.6) | scale_zscore=52.98(10.9) | scale_full_ea=49.68(9.3) | cpdsa_a0.8=53.51(8.5) | cpdsa=53.62(10.7)
- eegpt   : native=50.53(10.1) | native_latz=51.49(10.2) | std_zscore=50.85(11.2) | std_ea=53.62(11.7) | scale_zscore=51.38(9.8) | scale_full_ea=51.70(10.6) | cpdsa_a0.8=50.96(11.7) | cpdsa=52.13(10.9) | official=52.34(10.7) | official_latz=52.55(12.2)
- reve    : native=53.83(9.5) | native_latz=55.11(12.4) | std_zscore=55.00(10.6) | std_ea=52.34(11.9) | scale_zscore=54.68(10.9) | scale_full_ea=54.15(12.8) | cpdsa_a0.8=52.55(9.8) | cpdsa=52.98(11.9) | official=56.38(11.9) | official_latz=54.57(13.1)
- REVE-LoRA lora_head: 53.72 +/- 10.55%
- REVE-LoRA lora_lss : 52.55 +/- 11.56%

## 2. Pooled Paired Wilcoxon Statistics for Fixed CP-DSA (alpha=0.8 + LSS)

### All 5 Binary Cohorts (N=122)
- cbramod  vs native       : 61.22% vs 58.68% | d=+2.53% [+0.69,+4.51] | W/L=68/49 (n=127) | p=1.35e-02 | p_h=1.35e-02
- labram   vs native       : 62.22% vs 57.90% | d=+4.32% [+2.48,+6.10] | W/L=79/31 (n=127) | p=1.15e-05 | p_h=3.46e-05
- eegpt    vs native       : 63.71% vs 53.99% | d=+9.72% [+7.34,+11.99] | W/L=93/29 (n=127) | p=1.19e-11 | p_h=4.76e-11
- reve     vs native       : 64.96% vs 62.43% | d=+2.53% [+0.92,+4.13] | W/L=68/39 (n=127) | p=8.56e-04 | p_h=1.71e-03
- cbramod  vs official     : 61.22% vs 58.68% | d=+2.53% [+0.69,+4.51] | W/L=68/49 (n=127) | p=1.35e-02 | p_h=2.69e-02
- labram   vs official     : 62.22% vs 57.90% | d=+4.32% [+2.48,+6.10] | W/L=79/31 (n=127) | p=1.15e-05 | p_h=4.61e-05
- eegpt    vs official     : 63.71% vs 60.14% | d=+3.57% [+1.89,+5.24] | W/L=83/32 (n=127) | p=1.53e-05 | p_h=4.61e-05
- reve     vs official     : 64.96% vs 63.99% | d=+0.97% [-0.85,+2.76] | W/L=64/49 (n=127) | p=9.67e-02 | p_h=9.67e-02
- cbramod  vs official_latz: 61.22% vs 59.74% | d=+1.48% [-0.28,+3.32] | W/L=63/54 (n=127) | p=1.18e-01 | p_h=2.36e-01
- labram   vs official_latz: 62.22% vs 59.60% | d=+2.62% [+0.79,+4.39] | W/L=75/42 (n=127) | p=2.10e-03 | p_h=6.31e-03
- eegpt    vs official_latz: 63.71% vs 60.94% | d=+2.77% [+1.12,+4.36] | W/L=76/35 (n=127) | p=1.86e-04 | p_h=7.44e-04
- reve     vs official_latz: 64.96% vs 65.06% | d=-0.10% [-1.90,+1.72] | W/L=54/58 (n=127) | p=8.65e-01 | p_h=8.65e-01
- cbramod  vs std_ea       : 61.22% vs 61.22% | d=+0.00% [-1.41,+1.40] | W/L=60/52 (n=127) | p=7.44e-01 | p_h=7.44e-01
- labram   vs std_ea       : 62.22% vs 60.00% | d=+2.22% [+0.91,+3.53] | W/L=70/46 (n=127) | p=2.00e-03 | p_h=3.99e-03
- eegpt    vs std_ea       : 63.71% vs 54.32% | d=+9.40% [+6.61,+12.17] | W/L=87/32 (n=127) | p=1.07e-08 | p_h=4.26e-08
- reve     vs std_ea       : 64.96% vs 63.14% | d=+1.82% [+0.05,+3.51] | W/L=74/43 (n=127) | p=9.37e-04 | p_h=2.81e-03
- cbramod  vs scale_full_ea: 61.22% vs 61.18% | d=+0.04% [-1.25,+1.39] | W/L=58/56 (n=127) | p=9.55e-01 | p_h=9.55e-01
- labram   vs scale_full_ea: 62.22% vs 59.68% | d=+2.54% [+1.20,+3.90] | W/L=74/41 (n=127) | p=4.00e-04 | p_h=1.60e-03
- eegpt    vs scale_full_ea: 63.71% vs 62.18% | d=+1.53% [+0.34,+2.68] | W/L=69/40 (n=127) | p=4.85e-03 | p_h=1.45e-02
- reve     vs scale_full_ea: 64.96% vs 64.52% | d=+0.44% [-1.35,+2.09] | W/L=66/46 (n=127) | p=7.55e-02 | p_h=1.51e-01
- cbramod  vs cpdsa_a0.8   : 61.22% vs 60.52% | d=+0.70% [-0.30,+1.74] | W/L=55/47 (n=127) | p=4.39e-01 | p_h=4.39e-01
- labram   vs cpdsa_a0.8   : 62.22% vs 61.42% | d=+0.80% [-0.26,+1.84] | W/L=66/41 (n=127) | p=5.60e-02 | p_h=1.12e-01
- eegpt    vs cpdsa_a0.8   : 63.71% vs 62.26% | d=+1.45% [+0.34,+2.53] | W/L=60/41 (n=127) | p=2.75e-02 | p_h=8.25e-02
- reve     vs cpdsa_a0.8   : 64.96% vs 63.50% | d=+1.46% [+0.44,+2.50] | W/L=67/38 (n=127) | p=1.53e-03 | p_h=6.11e-03

### Healthy 4 Binary Cohorts (N=75)
- cbramod  vs native       : 66.06% vs 63.16% | d=+2.90% [+1.31,+4.45] | W/L=49/28 (n=80) | p=1.19e-03 | p_h=1.19e-03
- labram   vs native       : 67.28% vs 62.17% | d=+5.11% [+3.45,+6.82] | W/L=56/15 (n=80) | p=9.17e-07 | p_h=1.83e-06
- eegpt    vs native       : 70.52% vs 56.03% | d=+14.49% [+11.79,+17.15] | W/L=69/10 (n=80) | p=7.66e-13 | p_h=3.06e-12
- reve     vs native       : 72.00% vs 67.49% | d=+4.51% [+3.24,+5.85] | W/L=56/17 (n=80) | p=1.07e-07 | p_h=3.21e-07
- cbramod  vs official     : 66.06% vs 63.16% | d=+2.90% [+1.31,+4.45] | W/L=49/28 (n=80) | p=1.19e-03 | p_h=1.19e-03
- labram   vs official     : 67.28% vs 62.17% | d=+5.11% [+3.45,+6.82] | W/L=56/15 (n=80) | p=9.17e-07 | p_h=2.75e-06
- eegpt    vs official     : 70.52% vs 64.72% | d=+5.80% [+4.36,+7.37] | W/L=62/13 (n=80) | p=5.73e-10 | p_h=2.29e-09
- reve     vs official     : 72.00% vs 68.46% | d=+3.54% [+2.25,+4.81] | W/L=51/24 (n=80) | p=4.19e-06 | p_h=8.37e-06
- cbramod  vs official_latz: 66.06% vs 63.89% | d=+2.16% [+0.57,+3.74] | W/L=45/34 (n=80) | p=1.92e-02 | p_h=3.84e-02
- labram   vs official_latz: 67.28% vs 62.93% | d=+4.35% [+2.71,+5.99] | W/L=54/21 (n=80) | p=4.85e-06 | p_h=1.45e-05
- eegpt    vs official_latz: 70.52% vs 65.87% | d=+4.65% [+3.35,+6.00] | W/L=60/15 (n=80) | p=3.12e-08 | p_h=1.25e-07
- reve     vs official_latz: 72.00% vs 71.22% | d=+0.78% [-0.20,+1.79] | W/L=38/33 (n=80) | p=1.94e-01 | p_h=1.94e-01
- cbramod  vs std_ea       : 66.06% vs 65.37% | d=+0.69% [-0.66,+1.99] | W/L=42/33 (n=80) | p=3.43e-01 | p_h=3.43e-01
- labram   vs std_ea       : 67.28% vs 65.13% | d=+2.15% [+0.85,+3.45] | W/L=45/30 (n=80) | p=8.86e-03 | p_h=1.77e-02
- eegpt    vs std_ea       : 70.52% vs 54.73% | d=+15.79% [+12.96,+18.62] | W/L=67/9 (n=80) | p=1.41e-12 | p_h=5.64e-12
- reve     vs std_ea       : 72.00% vs 69.49% | d=+2.51% [+1.46,+3.60] | W/L=51/24 (n=80) | p=6.66e-05 | p_h=2.00e-04
- cbramod  vs scale_full_ea: 66.06% vs 66.12% | d=-0.07% [-1.35,+1.24] | W/L=38/37 (n=80) | p=8.82e-01 | p_h=8.82e-01
- labram   vs scale_full_ea: 67.28% vs 65.55% | d=+1.72% [+0.40,+3.12] | W/L=45/30 (n=80) | p=3.44e-02 | p_h=6.88e-02
- eegpt    vs scale_full_ea: 70.52% vs 68.34% | d=+2.18% [+1.19,+3.23] | W/L=50/21 (n=80) | p=6.71e-05 | p_h=2.68e-04
- reve     vs scale_full_ea: 72.00% vs 70.61% | d=+1.39% [+0.43,+2.43] | W/L=46/28 (n=80) | p=1.50e-02 | p_h=4.51e-02
- cbramod  vs cpdsa_a0.8   : 66.06% vs 65.33% | d=+0.73% [-0.19,+1.62] | W/L=40/29 (n=80) | p=1.18e-01 | p_h=1.18e-01
- labram   vs cpdsa_a0.8   : 67.28% vs 66.06% | d=+1.21% [+0.44,+2.01] | W/L=49/25 (n=80) | p=2.74e-03 | p_h=8.23e-03
- eegpt    vs cpdsa_a0.8   : 70.52% vs 68.91% | d=+1.61% [+0.46,+2.83] | W/L=42/27 (n=80) | p=2.61e-02 | p_h=5.21e-02
- reve     vs cpdsa_a0.8   : 72.00% vs 69.93% | d=+2.07% [+1.21,+2.96] | W/L=48/23 (n=80) | p=7.36e-05 | p_h=2.94e-04

### Clean Unconfounded Sensitivity Check (2a+2b+Cho, N=65)
- cbramod  vs native       : 66.21% vs 63.22% | d=+3.00% [+1.43,+4.59] | W/L=43/24 (n=70) | p=1.41e-03 | p_h=1.41e-03
- labram   vs native       : 67.17% vs 63.19% | d=+3.98% [+2.29,+5.66] | W/L=46/15 (n=70) | p=6.88e-05 | p_h=1.38e-04
- eegpt    vs native       : 70.55% vs 55.88% | d=+14.67% [+11.84,+17.55] | W/L=60/9 (n=70) | p=2.67e-11 | p_h=1.07e-10
- reve     vs native       : 71.77% vs 67.82% | d=+3.94% [+2.56,+5.30] | W/L=47/17 (n=70) | p=4.90e-06 | p_h=1.47e-05
- cbramod  vs official     : 66.21% vs 63.22% | d=+3.00% [+1.43,+4.59] | W/L=43/24 (n=70) | p=1.41e-03 | p_h=1.41e-03
- labram   vs official     : 67.17% vs 63.19% | d=+3.98% [+2.29,+5.66] | W/L=46/15 (n=70) | p=6.88e-05 | p_h=2.06e-04
- eegpt    vs official     : 70.55% vs 65.27% | d=+5.28% [+3.85,+6.72] | W/L=55/12 (n=70) | p=1.28e-08 | p_h=5.12e-08
- reve     vs official     : 71.77% vs 68.79% | d=+2.98% [+1.80,+4.19] | W/L=43/24 (n=70) | p=8.53e-05 | p_h=2.06e-04
- cbramod  vs official_latz: 66.21% vs 64.12% | d=+2.09% [+0.61,+3.61] | W/L=40/29 (n=70) | p=1.94e-02 | p_h=3.87e-02
- labram   vs official_latz: 67.17% vs 63.81% | d=+3.36% [+1.79,+4.94] | W/L=45/20 (n=70) | p=2.16e-04 | p_h=6.47e-04
- eegpt    vs official_latz: 70.55% vs 65.85% | d=+4.69% [+3.26,+6.06] | W/L=54/12 (n=70) | p=1.59e-07 | p_h=6.34e-07
- reve     vs official_latz: 71.77% vs 71.35% | d=+0.41% [-0.51,+1.36] | W/L=32/30 (n=70) | p=4.63e-01 | p_h=4.63e-01
- cbramod  vs std_ea       : 66.21% vs 65.31% | d=+0.90% [-0.45,+2.19] | W/L=39/27 (n=70) | p=2.10e-01 | p_h=2.10e-01
- labram   vs std_ea       : 67.17% vs 64.83% | d=+2.34% [+0.98,+3.72] | W/L=40/25 (n=70) | p=6.93e-03 | p_h=1.39e-02
- eegpt    vs std_ea       : 70.55% vs 55.26% | d=+15.29% [+12.19,+18.36] | W/L=57/9 (n=70) | p=8.55e-11 | p_h=3.42e-10
- reve     vs std_ea       : 71.77% vs 69.58% | d=+2.19% [+1.21,+3.19] | W/L=45/21 (n=70) | p=1.78e-04 | p_h=5.35e-04
- cbramod  vs scale_full_ea: 66.21% vs 66.12% | d=+0.09% [-1.25,+1.42] | W/L=33/33 (n=70) | p=9.54e-01 | p_h=9.54e-01
- labram   vs scale_full_ea: 67.17% vs 65.32% | d=+1.84% [+0.34,+3.31] | W/L=40/26 (n=70) | p=3.50e-02 | p_h=1.05e-01
- eegpt    vs scale_full_ea: 70.55% vs 68.45% | d=+2.10% [+1.08,+3.16] | W/L=44/18 (n=70) | p=1.06e-04 | p_h=4.26e-04
- reve     vs scale_full_ea: 71.77% vs 70.72% | d=+1.04% [+0.10,+2.03] | W/L=39/25 (n=70) | p=4.32e-02 | p_h=1.05e-01
- cbramod  vs cpdsa_a0.8   : 66.21% vs 65.58% | d=+0.63% [-0.28,+1.57] | W/L=35/26 (n=70) | p=1.55e-01 | p_h=2.05e-01
- labram   vs cpdsa_a0.8   : 67.17% vs 65.80% | d=+1.36% [+0.62,+2.12] | W/L=45/21 (n=70) | p=1.27e-03 | p_h=3.80e-03
- eegpt    vs cpdsa_a0.8   : 70.55% vs 69.53% | d=+1.02% [-0.05,+2.07] | W/L=35/25 (n=70) | p=1.03e-01 | p_h=2.05e-01
- reve     vs cpdsa_a0.8   : 71.77% vs 69.75% | d=+2.02% [+1.14,+2.95] | W/L=42/20 (n=70) | p=1.67e-04 | p_h=6.68e-04

### Acute Stroke Deduplicated (N=47)
- cbramod  vs native       : 52.98% vs 51.06% | d=+1.91% [-2.34,+6.38] | W/L=19/21 (n=47) | p=4.23e-01 | p_h=1.00e+00
- labram   vs native       : 53.62% vs 50.64% | d=+2.98% [-0.96,+6.81] | W/L=23/16 (n=47) | p=1.38e-01 | p_h=5.54e-01
- eegpt    vs native       : 52.13% vs 50.53% | d=+1.60% [-1.60,+4.58] | W/L=24/19 (n=47) | p=4.00e-01 | p_h=1.00e+00
- reve     vs native       : 52.98% vs 53.83% | d=-0.85% [-4.26,+2.55] | W/L=12/22 (n=47) | p=6.69e-01 | p_h=1.00e+00
- cbramod  vs official     : 52.98% vs 51.06% | d=+1.91% [-2.34,+6.38] | W/L=19/21 (n=47) | p=4.23e-01 | p_h=8.46e-01
- labram   vs official     : 53.62% vs 50.64% | d=+2.98% [-0.96,+6.81] | W/L=23/16 (n=47) | p=1.38e-01 | p_h=4.93e-01
- eegpt    vs official     : 52.13% vs 52.34% | d=-0.21% [-3.72,+3.09] | W/L=21/19 (n=47) | p=8.24e-01 | p_h=8.46e-01
- reve     vs official     : 52.98% vs 56.38% | d=-3.40% [-7.55,+0.85] | W/L=13/25 (n=47) | p=1.23e-01 | p_h=4.93e-01
- cbramod  vs official_latz: 52.98% vs 52.66% | d=+0.32% [-3.62,+4.47] | W/L=18/20 (n=47) | p=8.73e-01 | p_h=1.00e+00
- labram   vs official_latz: 53.62% vs 53.94% | d=-0.32% [-4.15,+3.51] | W/L=21/21 (n=47) | p=8.27e-01 | p_h=1.00e+00
- eegpt    vs official_latz: 52.13% vs 52.55% | d=-0.43% [-3.94,+2.98] | W/L=16/20 (n=47) | p=8.07e-01 | p_h=1.00e+00
- reve     vs official_latz: 52.98% vs 54.57% | d=-1.60% [-6.17,+3.09] | W/L=16/25 (n=47) | p=4.88e-01 | p_h=1.00e+00
- cbramod  vs std_ea       : 52.98% vs 54.15% | d=-1.17% [-4.15,+1.70] | W/L=18/19 (n=47) | p=4.01e-01 | p_h=9.99e-01
- labram   vs std_ea       : 53.62% vs 51.28% | d=+2.34% [-0.32,+5.00] | W/L=25/16 (n=47) | p=8.76e-02 | p_h=3.50e-01
- eegpt    vs std_ea       : 52.13% vs 53.62% | d=-1.49% [-5.32,+2.34] | W/L=20/23 (n=47) | p=3.33e-01 | p_h=9.99e-01
- reve     vs std_ea       : 52.98% vs 52.34% | d=+0.64% [-3.62,+4.79] | W/L=23/19 (n=47) | p=4.26e-01 | p_h=9.99e-01
- cbramod  vs scale_full_ea: 52.98% vs 52.77% | d=+0.21% [-2.66,+3.19] | W/L=20/19 (n=47) | p=9.66e-01 | p_h=1.00e+00
- labram   vs scale_full_ea: 53.62% vs 49.68% | d=+3.94% [+1.06,+6.81] | W/L=29/11 (n=47) | p=1.61e-02 | p_h=6.42e-02
- eegpt    vs scale_full_ea: 52.13% vs 51.70% | d=+0.43% [-2.34,+2.98] | W/L=19/19 (n=47) | p=7.16e-01 | p_h=1.00e+00
- reve     vs scale_full_ea: 52.98% vs 54.15% | d=-1.17% [-5.43,+2.87] | W/L=20/18 (n=47) | p=9.36e-01 | p_h=1.00e+00
- cbramod  vs cpdsa_a0.8   : 52.98% vs 52.34% | d=+0.64% [-1.49,+3.09] | W/L=15/18 (n=47) | p=9.07e-01 | p_h=1.00e+00
- labram   vs cpdsa_a0.8   : 53.62% vs 53.51% | d=+0.11% [-2.34,+2.55] | W/L=17/16 (n=47) | p=8.16e-01 | p_h=1.00e+00
- eegpt    vs cpdsa_a0.8   : 52.13% vs 50.96% | d=+1.17% [-1.06,+3.40] | W/L=18/14 (n=47) | p=4.99e-01 | p_h=1.00e+00
- reve     vs cpdsa_a0.8   : 52.98% vs 52.55% | d=+0.43% [-1.91,+2.66] | W/L=19/15 (n=47) | p=6.07e-01 | p_h=1.00e+00

## 3. Spectral Contract Comparison (Exact Matched Channels, N=122)

- TS-EA     : 8-30Hz=61.47% vs 0.5-45Hz=58.22% | d_bb=-3.25% [-5.71,-0.72] | W/L=38/79 | p=2.97e-03
  per-ds mi: 2a=71.22, 2b=71.28, weibo=64.93, cho=64.34, stroke=53.83
  per-ds bb: 2a=61.42, 2b=61.30, weibo=61.14, cho=62.57, stroke=51.60
- LaBraM    : 8-30Hz=59.67% vs 0.5-45Hz=62.22% | d_bb=+2.55% [+0.59,+4.54] | W/L=68/46 | p=2.24e-02
  per-ds mi: 2a=67.05, 2b=71.61, weibo=70.79, cho=61.19, stroke=51.91
  per-ds bb: 2a=72.38, 2b=72.53, weibo=68.02, cho=65.34, stroke=53.62
- REVE-base : 8-30Hz=61.97% vs 0.5-45Hz=64.96% | d_bb=+2.99% [+0.85,+5.07] | W/L=72/45 | p=6.93e-03
  per-ds mi: 2a=69.44, 2b=71.63, weibo=70.95, cho=65.31, stroke=53.09
  per-ds bb: 2a=75.15, 2b=75.58, weibo=73.64, cho=70.52, stroke=52.98

## 4. Pooled SOTA Comparisons (Frozen REVE & REVE-LoRA vs TS-EA and Deep CNNs)

### All 5 Binary Cohorts (N=122)
- reve_frozen    vs ts_mi      : 64.96% vs 61.47% | d=+3.49% [+1.13,+5.80] | W/L=76/41 (n=127) | p=9.45e-04 | p_h=3.78e-03
- reve_frozen    vs eegnet     : 64.96% vs 63.98% | d=+0.98% [-1.41,+3.39] | W/L=64/57 (n=127) | p=5.99e-01 | p_h=1.00e+00
- reve_frozen    vs shallow    : 64.96% vs 62.38% | d=+2.58% [+0.48,+4.73] | W/L=63/49 (n=127) | p=3.88e-02 | p_h=1.16e-01
- reve_frozen    vs eacnn      : 64.96% vs 64.37% | d=+0.59% [-1.61,+2.89] | W/L=56/60 (n=127) | p=9.51e-01 | p_h=1.00e+00
- reve_lora_head vs ts_mi      : 66.60% vs 61.47% | d=+5.13% [+2.71,+7.51] | W/L=75/41 (n=127) | p=1.39e-05 | p_h=6.94e-05
- reve_lora_head vs eegnet     : 66.60% vs 63.98% | d=+2.62% [+0.26,+5.04] | W/L=59/57 (n=127) | p=1.24e-01 | p_h=2.48e-01
- reve_lora_head vs shallow    : 66.60% vs 62.38% | d=+4.22% [+1.96,+6.43] | W/L=69/54 (n=127) | p=1.97e-03 | p_h=7.87e-03
- reve_lora_head vs eacnn      : 66.60% vs 64.37% | d=+2.23% [-0.11,+4.63] | W/L=57/61 (n=127) | p=2.55e-01 | p_h=2.55e-01
- reve_lora_head vs reve_frozen: 66.60% vs 64.96% | d=+1.64% [+0.15,+3.09] | W/L=67/43 (n=127) | p=1.68e-02 | p_h=5.04e-02
- reve_lora_lss  vs ts_mi      : 67.35% vs 61.47% | d=+5.87% [+3.49,+8.31] | W/L=90/31 (n=127) | p=2.39e-06 | p_h=1.19e-05
- reve_lora_lss  vs eegnet     : 67.35% vs 63.98% | d=+3.36% [+0.99,+5.82] | W/L=64/55 (n=127) | p=2.60e-02 | p_h=5.19e-02
- reve_lora_lss  vs shallow    : 67.35% vs 62.38% | d=+4.96% [+2.94,+6.99] | W/L=79/37 (n=127) | p=3.60e-06 | p_h=1.44e-05
- reve_lora_lss  vs eacnn      : 67.35% vs 64.37% | d=+2.98% [+0.71,+5.36] | W/L=65/53 (n=127) | p=3.85e-02 | p_h=5.19e-02
- reve_lora_lss  vs reve_frozen: 67.35% vs 64.96% | d=+2.39% [+1.05,+3.72] | W/L=82/30 (n=127) | p=2.11e-05 | p_h=6.34e-05

### Healthy 4 Binary Cohorts (N=75)
- reve_frozen    vs ts_mi      : 72.00% vs 65.97% | d=+6.03% [+3.72,+8.64] | W/L=55/22 (n=80) | p=9.29e-06 | p_h=3.72e-05
- reve_frozen    vs eegnet     : 72.00% vs 71.76% | d=+0.24% [-2.50,+3.22] | W/L=39/38 (n=80) | p=7.70e-01 | p_h=1.00e+00
- reve_frozen    vs shallow    : 72.00% vs 70.10% | d=+1.90% [-0.53,+4.48] | W/L=40/33 (n=80) | p=2.67e-01 | p_h=8.00e-01
- reve_frozen    vs eacnn      : 72.00% vs 71.63% | d=+0.37% [-2.13,+3.06] | W/L=35/41 (n=80) | p=8.54e-01 | p_h=1.00e+00
- reve_lora_lss  vs ts_mi      : 76.04% vs 65.97% | d=+10.07% [+7.75,+12.70] | W/L=68/10 (n=80) | p=3.65e-11 | p_h=1.83e-10
- reve_lora_lss  vs eegnet     : 76.04% vs 71.76% | d=+4.28% [+1.52,+7.27] | W/L=42/36 (n=80) | p=2.82e-02 | p_h=2.82e-02
- reve_lora_lss  vs shallow    : 76.04% vs 70.10% | d=+5.94% [+3.50,+8.54] | W/L=53/26 (n=80) | p=5.46e-05 | p_h=1.64e-04
- reve_lora_lss  vs eacnn      : 76.04% vs 71.63% | d=+4.41% [+1.75,+7.23] | W/L=46/33 (n=80) | p=1.02e-02 | p_h=2.04e-02
- reve_lora_lss  vs reve_frozen: 76.04% vs 72.00% | d=+4.04% [+3.06,+5.01] | W/L=64/12 (n=80) | p=5.00e-10 | p_h=2.00e-09

## 5. CBraMod Pre- vs. Post-proj_out Audit (N=122)

- CBraMod native       : pre_proj=58.68% vs post_proj=58.58% | delta=+0.10% | W/L=65/45 | p=5.09e-01
- CBraMod std_ea       : pre_proj=61.22% vs post_proj=59.48% | delta=+1.74% | W/L=76/39 | p=4.40e-03
- CBraMod scale_full_ea: pre_proj=61.18% vs post_proj=59.15% | delta=+2.03% | W/L=72/41 | p=6.04e-03
- CBraMod cpdsa        : pre_proj=61.22% vs post_proj=57.68% | delta=+3.54% | W/L=88/32 | p=3.82e-06

## 6. Controlled Within-Cohort Pool-Size Sweep Summary

### 2a
alpha     0.0    0.5    0.8    1.0
n_pool                            
6       65.08  69.68  71.02  68.65
12      66.24  70.33  72.12  69.19
22      66.91  71.04  72.57  69.39
44      67.15  71.23  72.59  69.64
88      67.01  71.24  72.69  69.84
144     67.31  71.12  73.12  69.78

### weibo
alpha     0.0    0.5    0.8    1.0
n_pool                            
10      65.24  68.87  69.82  66.35
20      65.75  69.08  70.34  66.91
40      65.75  69.39  70.76  67.54
60      65.49  69.19  70.74  67.82
79      66.10  69.23  70.74  67.68

## 7. Pure Single-Factor Amplitude Scale Isolation on BCI IV 2a (Fixed alpha=1.0 + LSS)

- cbramod  (alpha=1.0 + LSS): sigma=0.05 -> 68.21% | sigma=0.20 -> 68.06% | sigma=1.00 -> 67.52% | delta(0.05-1.00)=+0.69%
- labram   (alpha=1.0 + LSS): sigma=0.05 -> 67.44% | sigma=0.20 -> 65.97% | sigma=1.00 -> 66.13% | delta(0.05-1.00)=+1.31%
- eegpt    (alpha=1.0 + LSS): sigma=0.05 -> 68.75% | sigma=0.20 -> 61.57% | sigma=1.00 -> 52.70% | delta(0.05-1.00)=+16.05%
- reve     (alpha=1.0 + LSS): sigma=0.05 -> 69.37% | sigma=0.20 -> 72.99% | sigma=1.00 -> 74.46% | delta(0.05-1.00)=-5.09%

## 8. Direct REVE-LoRA Readout Paired Tests & Round-2 Audit Tables

- Direct LoRA (LSS+Ridge) vs (head) [All 5 Binary (N=122)]: delta=+0.74 pp [-0.40,+1.92] | W/L=62/46 | p=1.22e-01
- Direct LoRA (LSS+Ridge) vs (head) [Healthy 4 Binary (N=75)]: delta=+1.87 pp [+0.81,+2.98] | W/L=47/27 | p=2.34e-03

### Decoupled REVE-LoRA on Strictly Unseen BCI IV 2a
- 2a       : head=79.32% | ridge_noLSS=79.55% (+0.23 pp) | ridge+LSS=80.71% (pure LSS=+1.16 pp, W/L=2/5, p=0.672)
- 2a_4class: head=59.65% | ridge_noLSS=59.99% (+0.35 pp) | ridge+LSS=63.70% (pure LSS=+3.70 pp, W/L=7/2, p=0.098)

### Offline CP-DSA CPU Timing (ms/subject)
dataset  n_chans  n_trials_subj  n_pool  model  embed_dim  stage1_med_ms  stage1_p95_ms  stage2_med_ms  stage2_p95_ms  total_med_ms  total_p95_ms
     2b        3            720     400  eegpt       2048        36.5744      43.209120       20.84685      24.200040      57.42125     67.409160
     2b        3            720     400 labram        600        36.5744      43.209120        6.07410       7.019500      42.64850     50.228620
     2b        3            720     400   reve       1536        36.5744      43.209120       15.92725      20.934380      52.50165     64.143500
    cho       21            200     100  eegpt       2048       137.4099     174.823120        5.72300       7.557205     143.13290    182.380325
    cho       21            200     100 labram       4200       137.4099     174.823120       11.97540      13.197825     149.38530    188.020945
    cho       21            200     100   reve      10752       137.4099     174.823120       28.84090      38.526380     166.25080    213.349500
     2a       22            288     144  eegpt       2048       207.9365     247.252240        8.17335       9.475730     216.10985    256.727970
     2a       22            288     144 labram       4400       207.9365     247.252240       17.41880      19.700420     225.35530    266.952660
     2a       22            288     144   reve      11264       207.9365     247.252240       43.74140      49.942955     251.67790    297.195195
 stroke       29             40      20  eegpt       2048        50.7700      59.409950        0.37940       0.533475      51.14940     59.943425
 stroke       29             40      20 labram       5800        50.7700      59.409950        3.16395       4.035945      53.93395     63.445895
 stroke       29             40      20   reve      14848        50.7700      59.409950        7.79595       9.968835      58.56595     69.378785
  weibo       60            160      80  eegpt       2048       666.9041     734.025095        5.28415       5.831010     672.18825    739.856105
  weibo       60            160      80 labram      12000       666.9041     734.025095       25.97245      32.827060     692.87655    766.852155
  weibo       60            160      80   reve      30720       666.9041     734.025095       64.73650      71.794810     731.64060    805.819905

### Empirical Unregularized Pool Covariance Rank & Conditioning
- 2a    : C=22, full_rank=9/9, median kappa_raw=8407.4, median kappa_a0.8=92.7
- stroke: C=29, full_rank=47/47, median kappa_raw=3695.9, median kappa_a0.8=427.8
- weibo : C=60, full_rank=10/10, median kappa_raw=1252218.4, median kappa_a0.8=448.7

### Held-out Test-Set Latent Centroid Variance Fraction (Pool-fitted LSS)
dataset   model  alpha  pool_var_frac_raw  pool_var_frac_lss  test_var_frac_raw  test_var_frac_lss
     2a cbramod    0.8           0.081544       3.954815e-18           0.149710           0.120582
     2a  labram    0.8           0.093387       3.946413e-18           0.128916           0.112982
     2a   eegpt    0.8           0.287866       3.887452e-18           0.328066           0.105126
     2a    reve    0.8           0.169554       3.984952e-18           0.223806           0.178233
  weibo cbramod    0.8           0.228386       7.364202e-18           0.230579           0.022196
  weibo  labram    0.8           0.223924       7.292519e-18           0.223945           0.022133
  weibo   eegpt    0.8           0.421763       7.369178e-18           0.420123           0.023092
  weibo    reve    0.8           0.517432       7.312262e-18           0.511694           0.021415
 stroke cbramod    0.8           0.378172       3.160581e-17           0.300624           0.069950
 stroke  labram    0.8           0.244695       3.161436e-17           0.244813           0.089537
 stroke   eegpt    0.8           0.531809       3.140779e-17           0.510451           0.082513
 stroke    reve    0.8           0.344247       3.147409e-17           0.316193           0.084339

## 9. Broadband (0.5-45 Hz) End-to-End CNN Baselines & Paired Contrasts

- 2a       : eegnet=77.55(6.3) | shallow=80.63(10.1) | eacnn=69.21(12.8)
- 2a_4class: eegnet=59.38(11.4) | shallow=54.71(20.3) | eacnn=47.53(17.6)
- 2b       : eegnet=80.87(14.8) | shallow=79.87(15.1) | eacnn=74.39(14.8)
- weibo    : eegnet=65.04(5.5) | shallow=70.79(10.9) | eacnn=66.48(11.6)
- cho      : eegnet=73.02(12.6) | shallow=75.96(12.6) | eacnn=73.80(14.1)
- stroke   : eegnet=55.00(11.8) | shallow=48.72(11.3) | eacnn=49.36(11.1)

### Paired Contrasts vs Broadband (0.5-45 Hz) CNNs [All 5 Binary]
- reve_frozen    vs BB-eegnet : 64.96% vs 66.60% | d=-1.64 pp [-3.78,+0.53] | W/L=50/72 (n=127) | p=7.47e-02 | p_h=2.24e-01
- reve_frozen    vs BB-shallow: 64.96% vs 66.08% | d=-1.12 pp [-3.09,+0.97] | W/L=45/71 (n=127) | p=9.31e-02 | p_h=2.24e-01
- reve_frozen    vs BB-eacnn  : 64.96% vs 63.90% | d=+1.06 pp [-0.88,+3.06] | W/L=57/59 (n=127) | p=4.44e-01 | p_h=4.44e-01
- reve_lora_head vs BB-eegnet : 66.60% vs 66.60% | d=+0.01 pp [-2.10,+2.10] | W/L=54/61 (n=127) | p=6.70e-01 | p_h=1.00e+00
- reve_lora_head vs BB-shallow: 66.60% vs 66.08% | d=+0.52 pp [-1.35,+2.46] | W/L=50/62 (n=127) | p=8.89e-01 | p_h=1.00e+00
- reve_lora_head vs BB-eacnn  : 66.60% vs 63.90% | d=+2.70 pp [+0.72,+4.68] | W/L=65/53 (n=127) | p=2.16e-02 | p_h=6.47e-02
- reve_lora_lss  vs BB-eegnet : 67.35% vs 66.60% | d=+0.75 pp [-1.35,+2.78] | W/L=58/56 (n=127) | p=5.34e-01 | p_h=8.65e-01
- reve_lora_lss  vs BB-shallow: 67.35% vs 66.08% | d=+1.27 pp [-0.69,+3.24] | W/L=57/62 (n=127) | p=4.32e-01 | p_h=8.65e-01
- reve_lora_lss  vs BB-eacnn  : 67.35% vs 63.90% | d=+3.45 pp [+1.31,+5.63] | W/L=68/49 (n=127) | p=2.10e-03 | p_h=6.31e-03

### Paired Contrasts vs Broadband (0.5-45 Hz) CNNs [Healthy 4 Binary]
- reve_frozen    vs BB-eegnet : 72.00% vs 73.41% | d=-1.41 pp [-3.66,+0.85] | W/L=31/48 (n=80) | p=6.68e-02 | p_h=1.34e-01
- reve_frozen    vs BB-shallow: 72.00% vs 76.28% | d=-4.28 pp [-5.66,-2.84] | W/L=18/57 (n=80) | p=5.17e-07 | p_h=1.55e-06
- reve_frozen    vs BB-eacnn  : 72.00% vs 72.44% | d=-0.44 pp [-2.34,+1.50] | W/L=34/43 (n=80) | p=7.32e-01 | p_h=7.32e-01
- reve_lora_head vs BB-eegnet : 74.17% vs 73.41% | d=+0.76 pp [-1.18,+2.77] | W/L=36/38 (n=80) | p=9.33e-01 | p_h=9.33e-01
- reve_lora_head vs BB-shallow: 74.17% vs 76.28% | d=-2.11 pp [-3.38,-0.72] | W/L=23/49 (n=80) | p=2.77e-03 | p_h=8.32e-03
- reve_lora_head vs BB-eacnn  : 74.17% vs 72.44% | d=+1.73 pp [-0.18,+3.72] | W/L=40/38 (n=80) | p=2.13e-01 | p_h=4.26e-01
- reve_lora_lss  vs BB-eegnet : 76.04% vs 73.41% | d=+2.63 pp [+0.71,+4.66] | W/L=39/34 (n=80) | p=1.17e-01 | p_h=2.34e-01
- reve_lora_lss  vs BB-shallow: 76.04% vs 76.28% | d=-0.24 pp [-1.59,+1.21] | W/L=30/46 (n=80) | p=4.42e-01 | p_h=4.42e-01
- reve_lora_lss  vs BB-eacnn  : 76.04% vs 72.44% | d=+3.60 pp [+1.51,+5.78] | W/L=44/34 (n=80) | p=7.81e-03 | p_h=2.34e-02

## 10. Cohort-Stratified & Random-Effects Cohort Meta-Analysis (Equal-Weight Macro vs DL-RE)

- Fixed CP-DSA (cbramod) vs native  : cohort-macro=+2.62 pp | DL-RE=+2.91 pp [+1.45,+4.37] | p_RE=9.73e-05
- Fixed CP-DSA (cbramod) vs official: cohort-macro=+2.62 pp | DL-RE=+2.91 pp [+1.45,+4.37] | p_RE=9.73e-05
- Fixed CP-DSA (labram ) vs native  : cohort-macro=+6.43 pp | DL-RE=+6.28 pp [+2.30,+10.26] | p_RE=1.98e-03
- Fixed CP-DSA (labram ) vs official: cohort-macro=+6.43 pp | DL-RE=+6.28 pp [+2.30,+10.26] | p_RE=1.98e-03
- Fixed CP-DSA (eegpt  ) vs native  : cohort-macro=+9.92 pp | DL-RE=+9.80 pp [+2.57,+17.03] | p_RE=7.89e-03
- Fixed CP-DSA (eegpt  ) vs official: cohort-macro=+5.25 pp | DL-RE=+4.74 pp [+2.05,+7.43] | p_RE=5.45e-04
- Fixed CP-DSA (reve   ) vs native  : cohort-macro=+4.08 pp | DL-RE=+3.91 pp [+1.11,+6.71] | p_RE=6.16e-03
- Fixed CP-DSA (reve   ) vs official: cohort-macro=+2.43 pp | DL-RE=+2.22 pp [-0.88,+5.32] | p_RE=1.61e-01
- reve_frozen   vs ts_mi    (MI): cohort-macro=+4.45 pp | DL-RE=+4.49 pp [+1.85,+7.14] | p_RE=8.51e-04
- reve_frozen   vs eegnet   (MI): cohort-macro=+1.90 pp | DL-RE=+1.15 pp [-1.77,+4.07] | p_RE=4.39e-01
- reve_frozen   vs shallow  (MI): cohort-macro=+2.34 pp | DL-RE=+2.44 pp [+0.60,+4.28] | p_RE=9.43e-03
- reve_frozen   vs eacnn    (MI): cohort-macro=+1.64 pp | DL-RE=+1.34 pp [-0.72,+3.41] | p_RE=2.03e-01
- reve_lora_lss vs ts_mi    (MI): cohort-macro=+7.39 pp | DL-RE=+7.38 pp [+2.57,+12.20] | p_RE=2.62e-03
- reve_lora_lss vs eegnet   (MI): cohort-macro=+4.84 pp | DL-RE=+3.76 pp [+1.08,+6.43] | p_RE=5.91e-03
- reve_lora_lss vs shallow  (MI): cohort-macro=+5.28 pp | DL-RE=+5.17 pp [+3.20,+7.14] | p_RE=2.67e-07
- reve_lora_lss vs eacnn    (MI): cohort-macro=+4.58 pp | DL-RE=+3.88 pp [+1.07,+6.69] | p_RE=6.83e-03