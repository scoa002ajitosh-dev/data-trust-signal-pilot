# Technical note

Method: see README. Means across 8 seeds; per-seed rows in
`results/results.csv`, CIs, gate sensitivity and matched detection
AUROC in `results/summary.json`. Material cell = AUC drop >= 0.01;
severe cell = AUC drop >= 0.05. The four 0% rows below are the same
clean cell under four fault labels, shown per fault for readability;
pooled statistics dedupe them to one 0% cell per seed and model
(232 cells per model).

| Fault | Severity | Composite (mean) | Gate 0.95 pass | Logistic AUC drop mean ± sd | Stumps AUC drop mean ± sd |
|---|---:|---:|---:|---:|---:|
| missingness | 0% | 0.986 | 8/8 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| missingness | 5% | 0.971 | 6/8 | 0.0003 ± 0.0008 | 0.0013 ± 0.0018 |
| missingness | 10% | 0.956 | 0/8 | 0.001 ± 0.0012 | 0.0028 ± 0.0024 |
| missingness | 20% | 0.926 | 0/8 | 0.0046 ± 0.0039 | 0.0083 ± 0.0038 |
| missingness | 35% | 0.880 | 0/8 | 0.0117 ± 0.005 | 0.0136 ± 0.0041 |
| missingness | 50% | 0.833 | 0/8 | 0.0243 ± 0.0083 | 0.0218 ± 0.0044 |
| missingness | 65% | 0.713 | 0/8 | 0.0455 ± 0.01 | 0.0397 ± 0.008 |
| missingness | 80% | 0.540 | 0/8 | 0.068 ± 0.012 | 0.0436 ± 0.008 |
| duplicates | 0% | 0.986 | 8/8 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| duplicates | 5% | 0.975 | 7/8 | 0.0002 ± 0.0002 | 0.0006 ± 0.0011 |
| duplicates | 10% | 0.964 | 0/8 | 0.0001 ± 0.0003 | 0.0014 ± 0.0013 |
| duplicates | 20% | 0.940 | 0/8 | 0.0001 ± 0.0004 | 0.0005 ± 0.0032 |
| duplicates | 35% | 0.907 | 0/8 | 0.0004 ± 0.0004 | 0.0044 ± 0.0038 |
| duplicates | 50% | 0.879 | 0/8 | 0.0001 ± 0.0006 | 0.0075 ± 0.0048 |
| duplicates | 65% | 0.852 | 0/8 | 0.0002 ± 0.0004 | 0.0144 ± 0.0037 |
| duplicates | 80% | 0.823 | 0/8 | 0.0008 ± 0.0006 | 0.0262 ± 0.0028 |
| staleness | 0% | 0.986 | 8/8 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| staleness | 5% | 0.980 | 3/8 | 0.0002 ± 0.0006 | -0.0018 ± 0.0033 |
| staleness | 10% | 0.966 | 0/8 | 0.0009 ± 0.0013 | -0.0023 ± 0.0054 |
| staleness | 20% | 0.937 | 0/8 | 0.0022 ± 0.002 | -0.0052 ± 0.0059 |
| staleness | 35% | 0.892 | 0/8 | 0.0043 ± 0.0032 | -0.0003 ± 0.0046 |
| staleness | 50% | 0.848 | 0/8 | 0.0052 ± 0.0031 | 0.0097 ± 0.0083 |
| staleness | 65% | 0.803 | 0/8 | 0.0039 ± 0.0027 | 0.0101 ± 0.004 |
| staleness | 80% | 0.758 | 0/8 | 0.0015 ± 0.0015 | 0.0234 ± 0.0059 |
| noise | 0% | 0.986 | 8/8 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| noise | 5% | 0.969 | 0/8 | 0.0005 ± 0.001 | 0.0013 ± 0.001 |
| noise | 10% | 0.947 | 0/8 | 0.002 ± 0.0026 | 0.0026 ± 0.0013 |
| noise | 20% | 0.914 | 0/8 | 0.0075 ± 0.0046 | 0.004 ± 0.0035 |
| noise | 35% | 0.878 | 0/8 | 0.0168 ± 0.0055 | 0.0072 ± 0.0038 |
| noise | 50% | 0.850 | 0/8 | 0.0285 ± 0.0089 | 0.0076 ± 0.0039 |
| noise | 65% | 0.832 | 0/8 | 0.0373 ± 0.0108 | 0.0119 ± 0.0023 |
| noise | 80% | 0.815 | 0/8 | 0.0415 ± 0.0096 | 0.0129 ± 0.0057 |

## Reading

- Independent reference/train/test splits: clean composite mean 0.986,
  not 1.0. Sampling variation against the reference is real and kept.
- Severe cells observed: 12 of 232 deduped logistic cells and 4 of
  232 deduped stump cells have AUC drop >= 0.05 (material cells:
  62 logistic, 87 stumps). Max logistic drop 0.092 (missingness,
  high severity). Max stump drop 0.054.
- Composite tracks missingness (Spearman -0.98) and noise (-0.96),
  logistic, mean across seeds. Staleness -0.58, duplicates -0.34.
- Pooled Spearman on deduped cells: logistic -0.64 [-0.73, -0.54],
  stumps -0.82 [-0.86, -0.79]. Counting all four identical 0% copies
  had inflated logistic Spearman to -0.67.
- Gate thresholds 0.95/0.90/0.85 on deduped cells: missed rate 0.00
  at every threshold, both models. False-alarm rate (over
  non-material cells) falls 0.86 to 0.62 logistic, 0.83 to 0.55
  stumps as the threshold loosens. Safe at every threshold, blunt
  at every threshold.
- Matched detection AUROC, same deduped cells and cutoff for all
  scorers: material cells, composite 0.857 logistic / 0.941 stumps
  vs best gate (0.85) 0.691 / 0.724. Severe cells, composite 0.972 /
  0.986 vs best gate 0.648 / 0.643. Severe stump figure rests on
  4 positive cells.
- Exact-dedupe remediation baseline: stumps at 80% duplicates recover from drop 0.0262
  to 0.0133 after exact dedupe (mean 2,037 rows kept). Logistic
  duplicate drop stays near 0.0008 raw and deduped. Model-dependent.
- Staleness logistic drop is non-monotonic: peak 0.0052 at 50%,
  0.0015 at 80%. A stable lagged transform is learnable.

## Leakage controls

- Reference (2,000), train (4,000), test (2,000) are disjoint draws
  per seed. Quality profile, imputation and standardisation use
  reference statistics only.
- Weights, thresholds 0.95/0.90/0.85 and material cutoff 0.01 are
  fixed a priori in `src/pilot.py`. No tuning on test outcomes.
- Fault RNG streams are independent of data-generation streams.
- Test labels compute final AUC only.

## Reproducibility

8 fixed seeds, numpy only, no downloads, ~23 s runtime.
Re-running `./run.sh` reproduces `results/` byte-for-byte (verified).
12 tests pass. Negative zero is normalised to 0.0 in all outputs.
