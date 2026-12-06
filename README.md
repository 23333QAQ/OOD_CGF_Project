# CGF: Consistency-Guided Fusion for Out-of-Distribution Detection

Course project investigating test-time prediction consistency and feature-logit score fusion for post-hoc OOD detection on CIFAR-10 (ResNet-18, 3 seeds: 42/43/44) evaluated against CIFAR-100, SVHN, and DTD.

## Repository Structure

- `CGF_Project_技术交接说明.pdf`: Handover report covering V1/V2 methodology, diagnostics, and 3-seed ablations.
- `Final_Analysis/cgf_final_analysis/`: Aggregated CSV tables and publication-ready PDF/PNG figures for V1/V2.
- `OOD_step1_baselines_copy/`:
  - `train.py`, `ood_core.py`: CIFAR-10 ResNet-18 training and shared OOD metrics.
  - `evaluate.py`: MSP / Energy / kNN baselines.
  - `evaluate_cgf.py`: **CGF V1** (raw JS consistency weighting).
  - `evaluate_cgf_diagnostics.py` & `evaluate_cgf_generalization.py`: **CGF V2** (`CGF_Rank`, ID-val ECDF rank + 0.5 cap) and full ablation controls (`FixedRankMatched`, `CGF_Reverse`, `FixedRankTTA`).
  - `evaluate_cgf_v3.py`: **CGF V3** (Log-ECDF Fisher tail-aligned fusion + non-diluting inconsistency gating + zero-extra-forward-pass `kNN_TTA` and feature cosine consistency).
  - `verify_v3_offline.py`: Zero-dependency offline verification of single-view-kNN CGF V3 on saved 3-seed per-sample CSVs.

## Evolution: V1 → V2 → V3

1. **CGF V1 (`CGF`)**: $S_{\text{V1}}(x) = c(x) E_z(x) + (1 - c(x)) K_z(x)$. Suffered from consistency saturation ($\bar{c} \approx 0.98$ on ID), collapsing toward weak Energy.
2. **CGF V2 (`CGF_Rank`)**: Applied ID-val ECDF mid-rank and capped Energy weight at $0.5$. Improved substantially over V1 (+3.35 pp Macro AUROC), but did not beat matched fixed weighting (`FixedRankMatched`), pure `kNN`, or two-view `FixedRankTTA`.
3. **CGF V3 (`evaluate_cgf_v3.py`)**: Diagnosed three root causes of V2's ceiling and resolved them without using any OOD data for calibration:
   - **Tail-Aligned Log-ECDF Calibration (Fisher's p-value combination)**: Maps scores to $\log \hat{F}_{\text{ID,val}}(\cdot) \le 0$, fixing left-tail skewness mismatch between `kNN` and `Energy`, and preventing overconfident OOD samples from masking `kNN` alarms.
   - **Non-Diluting Fusion & Inconsistency Gating**: Keeps `kNN` at full strength instead of diluting it in a convex combination; uses `Energy_TTA` as an asymmetric tail veto (`CGF_V3_Fisher`: $\log u_K + 0.5 \log u_{E_{\text{TTA}}}$; `CGF_V3_InconsistencyGate`: $\log u_K + 0.5(1 - r_c)\log u_{E_{\text{TTA}}}$).
   - **Two-View Feature Reuse (`kNN_TTA`)**: Reuses augmented-view features already produced by the second forward pass (zero extra forward-pass overhead) and adds feature cosine consistency.

## Offline Verification Results (3-Seed Mean, Single-View kNN)

Run `python3 OOD_step1_baselines_copy/verify_v3_offline.py` to reproduce from saved per-sample scores (calibrated strictly on `ID_Validation`):

| Method | CIFAR-100 (AUC / FPR95) | SVHN (AUC / FPR95) | DTD (AUC / FPR95) | Macro (AUC / FPR95) |
| :--- | :---: | :---: | :---: | :---: |
| kNN | 89.14 / 53.85 | 94.90 / 34.37 | **92.69** / 43.51 | 92.24 / 43.91 |
| CGF V1 | 85.71 / 55.31 | 92.48 / 40.23 | 87.37 / 50.55 | 88.52 / 48.70 |
| CGF V2 (`CGF_Rank`) | 88.67 / 53.76 | 94.75 / 34.53 | 92.17 / 44.02 | 91.87 / 44.10 |
| FixedRankTTA | 89.00 / 52.80 | 94.99 / 32.78 | 92.47 / 43.17 | 92.15 / 42.92 |
| **CGF V3 Fisher (1vK)** | 89.22 / **52.04** | **95.09** / **31.78** | 92.56 / **42.85** | 92.29 / **42.22** |
| **CGF V3 InconsistencyGate (1vK)** | **89.37** / 52.13 | 94.98 / 32.88 | 92.58 / 43.53 | **92.31** / 42.85 |

## Running Full Two-View CGF V3 on GPU

```bash
cd OOD_step1_baselines_copy
for SEED in 42 43 44; do
  python evaluate_cgf_v3.py \
    --checkpoint outputs/01_checkpoints/resnet18_cifar10_seed${SEED}.pt \
    --ood cifar100 svhn dtd fashionmnist \
    --output outputs/06_v3_full/cgf_v3_seed${SEED}.csv
done
```
