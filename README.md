# data-trust-signal-pilot

Does a graded data-quality composite predict downstream model degradation
better than a binary pass/fail gate? Small deterministic pilot for the
RC Trust internship proposal (Prof. Emmanuel Müller group, TU Dortmund).

**Bridge to the group's work.** Rutinowski et al. (xAI 2024, Müller
group) propose the FRIES Trust Score to benchmark trustworthiness of
models and datasets across fairness, robustness, integrity,
explainability and safety. This pilot probes one measurable slice
under integrity and robustness: whether graded data-quality evidence
predicts observed model degradation. It does not implement FRIES and
scores no fairness, explainability or safety pillar. Wischnewski,
Krämer and Müller (CHI 2023) define trust calibration as users' trust
matched to a system's actual capability. This pilot measures evidence
calibration only: a data-integrity signal against observed AUC drop.
Such evidence could ground downstream human trust calibration. It is
not itself human trust calibration, and no user reliance is measured.

## Run

```bash
python3 -m pip install -r requirements.txt
./run.sh          # ~23 seconds, numpy only, no data downloads
python3 tests/test_pilot.py
```

Tested with Python 3.12.3 and NumPy 1.26.4. Outputs land in
`results/`: `results.csv` (512 raw rows, pooled statistics deduped
as below), `summary.json`, `chart.svg`. The 12 tests also run under
pytest when pytest is installed.

## Design

- Synthetic tabular classification, known generating process, **8 seeds**.
- **Three independent splits per seed**: reference 2,000 rows (quality
  profile + imputation/standardisation statistics only), train 4,000
  rows (fault injection + fitting), test 2,000 clean rows (final AUC
  only). No split shares rows with another.
- Train on fault-injected data, evaluate on clean test data.
- Faults at severities 0/5/10/20/35/50/65/80%: missingness, duplicates
  (biased slice), staleness (lagged distribution), noise. Terms used
  throughout: **material** cell = AUC drop >= 0.01; **severe** cell =
  AUC drop >= 0.05. The 65/80% severities exist so severe cells are
  observed, not extrapolated.
- **Zero-cell dedupe**: at 0% severity every fault label yields the
  identical clean train set. Pooled Spearman, gate counts and
  detection AUROC keep one 0% cell per seed and model and drop the
  other three copies (232 cells per model, not 256). Per-fault
  Spearman keeps that fault's single 0% point.
- Four quality dimensions estimated against the independent reference
  split: completeness, uniqueness, freshness (mean drift), conformance
  (spread deviation). Composite = fixed weighted mean
  (0.30/0.20/0.25/0.25), weights set before seeing results.
- Binary gate: PASS only if every dimension clears the threshold.
  Sensitivity reported at **0.95 / 0.90 / 0.85**.
- **Exact-dedupe remediation baseline**: duplicate-fault cells also
  train after exact deduplication, as a remediation comparator.
  Distinct from zero-cell dedupe above.
- Models implemented in-repo on numpy (scikit-learn not required):
  logistic regression and gradient-boosted decision stumps.

### Leakage controls

- Reference, train and test are disjoint draws. Reference statistics
  never come from train or test rows.
- Imputation and standardisation use reference statistics only.
- Weights, gate thresholds and the material-drop cutoff (AUC drop
  >= 0.01) are fixed a priori in `src/pilot.py`, not tuned on outcomes.
- Fault-injection RNG streams are independent of data-generation streams.
- Test labels compute final AUC only. Nothing is selected on test.

## Headline results (8 seeds, mean [95% CI])

| Measure | Logistic | Boosted stumps |
|---|---:|---:|
| Clean baseline AUC | 0.869 [0.863, 0.875] | 0.802 [0.793, 0.811] |
| Spearman(composite, AUC drop), deduped cells | -0.64 [-0.73, -0.54] | -0.82 [-0.86, -0.79] |
| Severe cells (AUC drop >= 0.05) | 12 of 232 | 4 of 232 |
| Max AUC drop | 0.092 | 0.054 |

Severe cells by fault, logistic: missingness 10, noise 2,
duplicates 0, staleness 0. Stumps: missingness 4, others 0. Severe
is a subset of material (12 of 62 material logistic cells; 4 of 87
material stump cells).

Per-fault Spearman, logistic mean [95% CI]: missingness -0.98
[-1.00, -0.95], noise -0.96 [-1.00, -0.92], staleness -0.58
[-0.86, -0.29], duplicates -0.34 [-0.66, -0.03].

### Gate sensitivity (232 deduped cells per model, material = drop >= 0.01)

False-alarm rate = false alarms / non-material cells. Missed rate =
missed / material cells. Denominators are the relevant subsets, not
all cells. Zero-cell dedupe removes 24 duplicate clean PASS cells per
model, so false-alarm rates are higher than a 256-cell count suggests.

| Model | Threshold | Pass | False alarms | False-alarm rate | Missed | Missed rate | Alarm precision | Max drop under PASS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic | 0.95 | 24 | 146 | 0.86 | 0 | 0.00 | 0.30 | 0.0018 |
| Logistic | 0.90 | 53 | 117 | 0.69 | 0 | 0.00 | 0.35 | 0.0023 |
| Logistic | 0.85 | 65 | 105 | 0.62 | 0 | 0.00 | 0.37 | 0.0035 |
| Stumps | 0.95 | 24 | 121 | 0.83 | 0 | 0.00 | 0.42 | 0.0035 |
| Stumps | 0.90 | 53 | 92 | 0.63 | 0 | 0.00 | 0.49 | 0.0060 |
| Stumps | 0.85 | 65 | 80 | 0.55 | 0 | 0.00 | 0.52 | 0.0060 |

No threshold misses a material or severe cell. Every threshold alarms
on most non-material cells. Loosening 0.95 to 0.85 cuts false alarms
but does not fix bluntness. The gate gives no ranking among failures.
The composite ranks severity within missingness and noise almost
perfectly.

### Matched detection AUROC: composite vs binary gate

Same 232 deduped cells and same cutoff for every scorer. Composite
score = -composite. Gate score = 1 on FAIL, 0 on PASS, so gate AUROC
equals (true-alarm rate + true-pass rate) / 2. Pooled across seeds;
composite per-seed mean in brackets where defined for all 8 seeds.

| Model | Cutoff | Positive cells | Composite AUROC | Gate 0.95 | Gate 0.90 | Gate 0.85 |
|---|---|---:|---:|---:|---:|---:|
| Logistic | material >= 0.01 | 62 | 0.857 [per-seed 0.863] | 0.571 | 0.656 | 0.691 |
| Logistic | severe >= 0.05 | 12 | 0.972 [per-seed 0.991] | 0.555 | 0.621 | 0.648 |
| Stumps | material >= 0.01 | 87 | 0.941 [per-seed 0.950] | 0.583 | 0.683 | 0.724 |
| Stumps | severe >= 0.05 | 4 | 0.986 | 0.553 | 0.616 | 0.643 |

The graded composite detects both material and severe degradation far
better than any binary gate threshold on identical cells. The gate
never misses, because it alarms on almost everything; AUROC exposes
that bluntness. Severe stump AUROC rests on only 4 positive cells
(3 seeds), so treat it as indicative, not precise.

### Exact-dedupe remediation baseline (duplicate fault)

Mean AUC drop over duplicate cells: logistic raw 0.0003, deduped
0.0002 (no material difference). Stumps raw 0.0079, deduped 0.0032.
At 80% duplicates, stumps raw drop 0.0262 [0.0239, 0.0286], deduped
0.0133 [0.0082, 0.0184], keeping mean 2,037 of 4,000 rows. Dedupe
recovers about half the stump loss. It does not restore replaced rows.

![chart](results/chart.svg)

## Honest failures

Duplicates break the signal for logistic regression. At 80% duplicated
rows the composite falls to 0.823 and the gate fails in all 8 seeds,
yet mean logistic AUC drop is 0.0008. Duplicating a biased slice
reweights the sample. It barely moves a linear boundary. A uniqueness
dimension overstates model risk for this fault class and model, while
it may still matter for counts, joins and reporting. Stumps do degrade
(0.0262 at 80%), so the failure is model-dependent, not universal.

Staleness is non-monotonic for logistic regression. Mean drop peaks at
50% severity (0.0052) and falls at 80% (0.0015), because a near-uniform
lagged transform is learnable. The composite keeps falling to 0.758.
Freshness therefore overstates risk when the stale transform is stable.

Any production trust signal needs fault-class- and model-specific
calibration, not one universal weight.

## Limits

- Synthetic data, one DGP. Effect sizes do not transfer.
- Reference split assumes a trusted clean profile exists.
- 8 seeds give CIs, still wide for staleness and duplicates.
- Next step in the proposal: OpenML/UCI tabular sets, calibration of
  composite to predicted AUC-drop interval.

See `TECHNICAL_NOTE.md` for method detail and the full table.
