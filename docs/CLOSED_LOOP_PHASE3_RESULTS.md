# Perceptron — Phase 3: Final Experimental Closure & Results

## 1. Executive Summary

Across Phases 1–3, Perceptron's closed-loop pipeline was remediated, benchmarked on Apple M5 MPS (`.venv_arm64`), and validated end-to-end across both domains:

1. **Checkpoint compatibility correction (DeepPCB)**: Replaced the mismatched IEEE-PCB checkpoint (`experiments/domain1_pcb/best.pt`, `0.0000` recall on DeepPCB) with the verified DeepPCB checkpoint (`experiments/domain1_pcb/best_trained_pcb.pt`) and aligned [domain1_deeppcb.yaml](file:///Users/shash/Downloads/5th_el/Perceptron/configs/domain1_deeppcb.yaml).
2. **Threshold calibration (IDD-AW)**: On `calibration`, adjusting `(conf=0.25, nms_iou=0.45)` → `(0.35, 0.30)` raised `idd-base` precision `+0.0585` (`0.7308 → 0.7893`) by suppressing background hallucinations (`148 → 92`) and duplicates (`24 → 12`).
3. **Genuine weight-based learning (DeepPCB)**: Closed-loop fine-tuning (`PCB-R2-R3`) **PASSED** all regression gates and generalized to the untouched `final_test` partition (45 independent boards):
   - Stressed F1: `0.7711 → 0.8718` (**`+0.1007`**, 95% group-bootstrap CI `[+0.0694, +0.1296]`).
   - Clean F1: `0.7989 → 0.8985` (**`+0.0996`**).
4. **Safe rejection of unsuccessful candidates (IDD-AW)**: Across 8 controlled IDD-AW experiments (`IDD-R1..R4`, `IDD-P3-1..4`), none cleared the `+0.01` stressed F1 gate without precision trade-off (`IDD-P3-4` achieved `0.6455` vs `0.6522` with `26` recovered vs `17` newly broken and clean mAP@50:95 `0.5391` vs `0.5240`). **`idd-base` is safely retained.**

## 2. Final-Test Integrity & Provenance Statement

- **DeepPCB (`final_test`, 45 independent board groups)**: Verified **0 overlap** between `final_test` and `PCB-R1` hard cases (15 groups) or `PCB-R2` replay (30 groups). Unresolved historical limitation: `best_trained_pcb.pt` originally used `data/processed/pcb/images/val` for `best_fitness` checkpoint selection during its 5-epoch baseline run, and `data/processed/pcb` pooled `DeepPCB/{train,valid,test}` across `train` and `val`.
- **IDD-AW (`final_test`, 2 sequence groups)**: Phase 2 evaluated `idd-idd-r2` diagnostically on `final_test` (`+0.0049` stressed F1, CI `[-0.0016, +0.0028]`). Phase 3 experiments (`IDD-P3-1..4`) were evaluated strictly on `promotion_val` (`phase2-idd-v1`) and `calibration` (`phase2-idd-cal-v1`), never touching `final_test`. Because `idd-base` is retained and no Phase 3 candidate is promoted, no further `final_test` evaluation was needed.

## 3. Consolidated Artifacts

- Comparison table: [comparison_table.json](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase3/comparison_table.json), [comparison_table.csv](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase3/comparison_table.csv)
- Failure analysis: [IDD_AW_FAILURE_ANALYSIS.md](file:///Users/shash/Downloads/5th_el/Perceptron/docs/IDD_AW_FAILURE_ANALYSIS.md)
- Demo runbook: [DEMO_RUNBOOK.md](file:///Users/shash/Downloads/5th_el/Perceptron/docs/DEMO_RUNBOOK.md)
- Phase 2 metrics: [experiments/phase2/metrics/](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase2/metrics)
- Phase 3 metrics: [experiments/phase3/metrics/](file:///Users/shash/Downloads/5th_el/Perceptron/experiments/phase3/metrics)
