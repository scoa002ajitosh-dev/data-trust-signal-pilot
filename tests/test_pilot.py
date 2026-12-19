import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pilot


def test_auc_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert pilot.auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert pilot.auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0


def test_spearman_monotonic_and_ties():
    assert abs(pilot.spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-9
    assert abs(pilot.spearman([1, 2, 3], [30, 20, 10]) + 1.0) < 1e-9
    # Tied values get average ranks; no crash, bounded result.
    assert -1.0 <= pilot.spearman([1, 1, 2, 3], [0.0, 0.0, 1.0, 2.0]) <= 1.0


def test_independent_splits():
    X_ref, X_train, y_train, X_test, y_test = pilot.make_splits(pilot.SEED)
    assert len(X_ref) == pilot.N_REFERENCE
    assert len(X_train) == len(y_train) == pilot.N_TRAIN
    assert len(X_test) == len(y_test) == pilot.N_TEST
    # Disjoint draws: no exact row shared between reference and train/test.
    ref_rows = {row.tobytes() for row in np.round(X_ref, 8)}
    assert not any(row.tobytes() in ref_rows
                   for row in np.round(X_train[:200], 8))
    assert not any(row.tobytes() in ref_rows
                   for row in np.round(X_test[:200], 8))
    # Clean train vs independent reference: composite high, not exactly 1.
    dims = pilot.quality_dimensions(X_train, X_ref.mean(0), X_ref.std(0))
    assert pilot.composite(dims) > 0.95


def test_missingness_lowers_completeness():
    X_ref, X_train, y_train, _, _ = pilot.make_splits(pilot.SEED)
    rng = np.random.default_rng(1)
    Xc, _ = pilot.inject(X_train, y_train, "missingness", 0.5, rng)
    dims = pilot.quality_dimensions(Xc, X_ref.mean(0), X_ref.std(0))
    assert abs(dims["completeness"] - 0.5) < 0.03
    assert not pilot.gate_pass(dims, 0.95)


def test_gate_threshold_sensitivity():
    dims = {"completeness": 0.92, "uniqueness": 0.99,
            "freshness": 0.99, "conformance": 0.99}
    assert not pilot.gate_pass(dims, 0.95)
    assert pilot.gate_pass(dims, 0.90)
    assert pilot.gate_pass(dims, 0.85)
    assert pilot.GATE_THRESHOLDS == [0.95, 0.90, 0.85]


def test_false_alarm_rate_denominator():
    # 1 false alarm, 3 true passes, 1 true alarm, 1 missed.
    base = {"completeness": 1.0, "uniqueness": 1.0,
            "freshness": 1.0, "conformance": 1.0}
    bad = dict(base, completeness=0.5)
    rows = [dict(bad, auc_drop=0.001),          # false alarm
            dict(base, auc_drop=0.0), dict(base, auc_drop=0.002),
            dict(base, auc_drop=0.005),          # true passes
            dict(bad, auc_drop=0.06),            # true alarm, severe
            dict(base, auc_drop=0.02)]           # missed
    c = pilot.gate_confusion(rows, 0.95)
    assert (c["false_alarm"], c["true_pass"]) == (1, 3)
    assert c["false_alarm_rate"] == 0.25        # 1/(1+3), not 1/6
    assert c["missed_rate"] == 0.5              # 1/(1+1)
    assert c["severe_cells_drop_ge_0.05"] == 1
    assert c["severe_missed_by_gate"] == 0


def test_dedupe_baseline_removes_exact_duplicates():
    X = np.array([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [1.0, 2.0]])
    y = np.array([1, 1, 0, 0])  # same X, different label: kept
    Xd, yd = pilot.dedupe(X, y)
    assert len(yd) == 3
    assert sorted(yd.tolist()) == [0, 0, 1]


def test_stronger_severities_and_multiseed():
    assert max(pilot.SEVERITIES) >= 0.8
    assert len(pilot.SEEDS) >= 5
    ci = pilot.mean_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert ci["mean"] == 3.0 and ci["ci95"][0] < 3.0 < ci["ci95"][1]


def test_no_negative_zero_format():
    assert pilot.r4(-0.00001) == 0.0
    assert str(pilot.r4(-0.00001)) == "0.0"
    assert pilot.r4(-0.12345) < 0


def test_deterministic_data():
    a, _ = pilot.make_data(np.random.default_rng(7), 100)
    b, _ = pilot.make_data(np.random.default_rng(7), 100)
    assert np.array_equal(a, b)


def _cell(seed=1, model="logistic", fault="missingness", sev=0.0,
          composite=0.99, drop=0.0):
    return {"seed": seed, "model": model, "fault": fault, "severity": sev,
            "composite": composite, "auc_drop": drop,
            "completeness": composite, "uniqueness": 1.0,
            "freshness": 1.0, "conformance": 1.0}


def test_dedupe_zero_cells():
    rows = [_cell(fault=f) for f in pilot.FAULTS]          # 4 copies, 1 seed
    rows += [_cell(seed=2, fault=f) for f in pilot.FAULTS]
    rows += [_cell(fault="noise", sev=0.5, composite=0.8, drop=0.06),
             _cell(fault="missingness", sev=0.5, composite=0.7, drop=0.08)]
    kept = pilot.dedupe_zero_cells(rows)
    assert len(kept) == 4                                  # 2 clean + 2 faulted
    assert sum(1 for r in kept if r["severity"] == 0) == 2
    # Non-zero cells untouched, order preserved.
    assert [r["fault"] for r in kept if r["severity"] > 0] == \
        ["noise", "missingness"]


def test_matched_detection_auroc():
    rows = [_cell(sev=0.0, composite=0.99, drop=0.0),
            _cell(fault="noise", sev=0.1, composite=0.95, drop=0.002),
            _cell(fault="noise", sev=0.5, composite=0.80, drop=0.03),
            _cell(fault="missingness", sev=0.8, composite=0.60, drop=0.09)]
    m = pilot.matched_detection(rows, [1])
    mat, sev = m["material_drop_ge_0.01"], m["severe_drop_ge_0.05"]
    assert (mat["positive_cells"], mat["negative_cells"]) == (2, 2)
    assert (sev["positive_cells"], sev["negative_cells"]) == (1, 3)
    # Composite ranks both cutoffs perfectly here.
    assert mat["composite_auroc_pooled"] == 1.0
    assert sev["composite_auroc_pooled"] == 1.0
    # Binary gate AUROC = (TPR+TNR)/2 on the same cells: gate 0.95
    # fails the two material cells (completeness=composite<0.95) and
    # passes both non-material cells (0.99, 0.95) -> also 1.0.
    assert mat["gate_auroc_pooled"]["0.95"] == 1.0
    # Undefined when a class is absent.
    assert pilot.detection_auroc(rows[:2], 0.05,
                                 lambda r: -r["composite"]) is None


if __name__ == "__main__":
    tests = [
        (name, value)
        for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    for name, test in tests:
        test()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")
