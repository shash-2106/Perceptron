# IDD-AW Failure Analysis (`IDD-R0` through `IDD-R4` & `IDD-P3-1` through `IDD-P3-4`)

## 1. Complete Candidate Comparison (`promotion_val`, 192 images: 48 clean + 144 stressed)

| Run | HC / Replay (Seqs) | Steps | Weight L2 Δ | BN L2 Δ | Clean P / R / F1 | Stressed P / R / F1 | TP / FP / FN (Stressed) | Recov. / Broken | Gate |
|---|---|---:|---:|---:|---|---|---|---|---:|---|
| **IDD-R0** | Baseline | — | — | — | 0.7562 / 0.6104 / 0.6756 | 0.7763 / 0.5622 / 0.6522 | 420 / 121 / 327 | — | BASE |
| **IDD-R1** | 24 / 24 (5 probes, 19 seq) | 60 | 0.7957 | 2.2081 | 0.7042 / 0.6024 / 0.6494 | 0.7274 / 0.5609 / 0.6334 | 419 / 157 / 328 | 26 / 29 | **FAIL** |
| **IDD-R2** | 24 / 48 (5 probes, 29 seq) | 90 | 0.9261 | 2.2983 | 0.7222 / 0.6265 / 0.6710 | 0.7509 / 0.5770 / 0.6525 | 431 / 143 / 316 | 43 / 28 | **FAIL** |
| **IDD-R3** | 24 / 48+7neg (6 probes) | 90 | 0.9210 | 2.2497 | 0.7273 / 0.6104 / 0.6638 | 0.7306 / 0.5663 / 0.6380 | 423 / 156 / 324 | 39 / 36 | **FAIL** |
| **IDD-R4** | 24 / 48+7neg (`lr0=5e-4,f=12`) | 90 | 0.3859 | 2.1251 | 0.7427 / 0.6145 / 0.6725 | 0.7433 / 0.5582 / 0.6376 | 417 / 144 / 330 | 24 / 26 | **FAIL** |
| **IDD-P3-1** | 20 / 48 bal (6 seq, `lr0=2e-3`) | 90 | 0.9712 | 2.2344 | 0.7014 / 0.6225 / 0.6596 | 0.7129 / 0.5783 / 0.6386 | 432 / 174 / 315 | 40 / 25 | **FAIL** |
| **IDD-P3-2** | 20 / 48 bal (`lr0=5e-4,f=10`) | 90 | 0.3987 | 2.0186 | 0.7264 / 0.6185 / 0.6681 | 0.7409 / 0.5703 / 0.6445 | 426 / 149 / 321 | 28 / 20 | **FAIL** |
| **IDD-P3-3** | 20 / 48 bal (`lr0=1e-3,f=15`) | 90 | 0.5824 | 1.9900 | 0.7302 / 0.6305 / 0.6767 | 0.7267 / 0.5730 / 0.6407 | 428 / 161 / 319 | 33 / 20 | **FAIL** |
| **IDD-P3-4** | 20 / 48 bal (`lr0=5e-4,f=15,BN`) | 90 | 0.3649 | 1.9007 | 0.7277 / 0.6225 / 0.6710 | 0.7435 / 0.5703 / 0.6455 | 426 / 147 / 321 | 26 / 17 | **FAIL** |

Machine-readable table: [comparison_table.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase3/comparison_table.json) and [comparison_table.csv](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase3/comparison_table.csv).

## 2. Exact Rejection Rules per Candidate

- **`IDD-R1`**: Failed `stressed_f1_gain` (`-0.0188 < 0.01`), `recovered_exceeds_newly_broken` (`26 vs 29 = -3 <= 0`), and `clean_precision_drop` (`0.0520 > 0.03`).
- **`IDD-R2`**: Passed `recovered_exceeds_newly_broken` (`43 vs 28 = +15`), `clean_recall_drop` (`-0.0161`), `stressed_precision_drop` (`0.0255`), and `stressed_recall_drop` (`-0.0147`), but failed `stressed_f1_gain` (`+0.0004 < 0.01`) and `clean_precision_drop` (`0.0340 > 0.03`).
- **`IDD-R3`**: Passed all precision/recall/recovery checks, but failed `stressed_f1_gain` (`-0.0142 < 0.01`).
- **`IDD-R4`**: Passed all precision/recall checks (`clean_precision_drop = 0.0135`), but failed `stressed_f1_gain` (`-0.0146 < 0.01`) and `recovered_exceeds_newly_broken` (`24 vs 26 = -2`).
- **`IDD-P3-1`**: Failed `stressed_f1_gain` (`-0.0136`), `clean_precision_drop` (`0.0548`), and `stressed_precision_drop` (`0.0634`).
- **`IDD-P3-2`, `IDD-P3-3`, `IDD-P3-4`**: All passed clean/stressed precision, clean/stressed recall, and net recovery (`+8`, `+13`, `+9`), but failed `stressed_f1_gain` (`-0.0077`, `-0.0115`, `-0.0067` vs `+0.01`).

## 3. Root Causes Identified

1. **Sequence concentration & hard-case coverage**: In Phase 2, `pools("idd")["probe"][:8]` drew from only 1–2 driving sequences, producing 24 hard cases from just 5–6 frames. In contrast, DeepPCB had 15 independent boards (`81` hard cases).
2. **Catastrophic forgetting on rare `bus` class**: Inspecting `IDD-R2`'s 25 newly broken cases revealed **10/25 (40%) were `bus`** (`wrong_class=10`, `missed_detection=14`, `localization_error=1`), dropping `bus` stressed recall from `0.9825 → 0.8596` (`bus` is only 1.7% of IDD-AW `train` boxes).
3. **Background hallucinations under `rain` and `low_light`**: Across `IDD-R1..R4`, background hallucinations rose from `99` (`IDD-R0`) to `108–121`, and duplicate detections rose from `22` to `26–37`, with `rain` precision dropping `0.7665 → 0.6967–0.7427`.
4. **Confidence distribution shift & BN stat drift**: `IDD-R0` TP mean confidence was `0.7332` vs FP `0.4321`; after fine-tuning, TP mean confidence dropped to `0.7074–0.7217` while `bn_stat_l2_delta` shifted by `1.90–2.30`.

## 4. Candidate-Specific Calibration (`IDD-CANDIDATE-CAL.json`)

Evaluated strictly on `calibration` (`phase2-idd-cal-v1`, 192 images):
- `IDD-R0` fixed `(0.25/0.45)`: `P=0.7308, R=0.3543, F1=0.4772`.
- `IDD-R2` fixed `(0.25/0.45)`: `P=0.7127, R=0.3705, F1=0.4876`; at `conf=0.35, nms=0.30`: `P=0.7935, R=0.3443, F1=0.4803`.
- `IDD-P3-1..4` calibrated F1 on `promotion_val`: `0.6494` (`P3-1` at `0.30/0.45`), `0.6422` (`P3-2`), `0.6431` (`P3-3`), `0.6455` (`P3-4`), confirming that threshold calibration alone cannot turn a small-batch fine-tune into a `+0.01` stressed F1 gain over `IDD-R0` (`0.6522`).
