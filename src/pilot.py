#!/usr/bin/env python3
"""Data-trust signal pilot.

Question: does a graded data-quality composite predict downstream model
degradation earlier / more informatively than a binary pass-fail gate?

Design (deterministic, multi-seed, no downloads):
- Synthetic tabular classification data, known generating process.
- Three INDEPENDENT splits per seed: reference (quality profile +
  imputation/standardisation statistics only), train (fault injection
  + model fitting), test (clean, touched only for final AUC).
- Faults: missingness, duplicates, staleness (distribution lag), noise.
  Severities: 0, 5, 10, 20, 35, 50, 65, 80 percent. The 65/80% cells
  exist so materially degraded cells (AUC drop >= 0.05) are observed,
  not extrapolated.
- Quality dimensions estimated from corrupted train vs the independent
  reference split: completeness, uniqueness, freshness, conformance.
- Graded composite = weighted mean of dimensions (weights fixed a priori).
- Binary gate = PASS only if every dimension >= threshold; sensitivity
  reported at thresholds 0.95 / 0.90 / 0.85.
- Dedupe baseline: for duplicate-fault cells, also train after exact
  deduplication (remediation comparator).
- Models: logistic regression (gradient descent) and gradient-boosted
  decision stumps, both implemented here on numpy only.
- Metrics: AUC drop vs clean-trained baseline, Spearman(composite,
  AUC drop) per seed with mean + 95% CI, gate confusion rates with
  correct denominators (false-alarm rate over non-material cells,
  missed rate over material cells; material = AUC drop >= 0.01,
  severe = AUC drop >= 0.05).
- The 0% severity cell is the same clean train set under every fault
  label. Pooled Spearman, gate confusion and detection AUROC use
  deduped cells: one 0% cell kept per seed and model, the other
  three identical copies dropped. Per-fault Spearman keeps that
  fault's single 0% point, which is not a duplicate within its series.
- Matched detection comparison: on the same deduped cells and the
  same drop cutoff, detection AUROC for the graded composite
  (score = -composite) versus each binary gate (score = 1 on FAIL,
  0 on PASS; AUROC then equals (TPR + TNR) / 2).

Leakage controls:
- Reference, train and test are disjoint draws; reference statistics
  never come from train or test rows.
- Imputation/standardisation use reference statistics only.
- Weights, gate thresholds and the material-drop cutoff are fixed
  a priori in this file, not tuned on test outcomes.
- Fault-injection RNG streams are independent of data-generation streams.
- Test labels are used only to compute final AUC per cell.
"""
import csv
import json
import math
import os

import numpy as np

SEED = 20261219
SEEDS = [SEED, 11, 23, 37, 41, 53, 67, 71]
N_REFERENCE, N_TRAIN, N_TEST, N_FEATURES = 2000, 4000, 2000, 8
SEVERITIES = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80]
FAULTS = ["missingness", "duplicates", "staleness", "noise"]
WEIGHTS = {"completeness": 0.30, "uniqueness": 0.20,
           "freshness": 0.25, "conformance": 0.25}
GATE_THRESHOLD = 0.95
GATE_THRESHOLDS = [0.95, 0.90, 0.85]
MATERIAL_DROP = 0.01
SEVERE_DROP = 0.05
MODELS = ["logistic", "boosted_stumps"]
# Student-t 97.5th percentile by degrees of freedom (for seed CIs).
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
          6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def r4(x):
    """Round to 4 dp, normalising -0.0 to 0.0."""
    if x is None:
        return None
    v = round(float(x), 4)
    return 0.0 if v == 0 else v


def mean_ci(values, bounds=None):
    """Mean, sd and 95% CI (t-based) across seeds."""
    v = [float(x) for x in values]
    n = len(v)
    mean = sum(v) / n
    if n < 2:
        return {"mean": r4(mean), "sd": 0.0, "ci95": [r4(mean), r4(mean)],
                "n_seeds": n, "per_seed": [r4(x) for x in v]}
    sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1))
    half = T_CRIT.get(n - 1, 1.96) * sd / math.sqrt(n)
    lo, hi = mean - half, mean + half
    if bounds is not None:
        lo, hi = max(bounds[0], lo), min(bounds[1], hi)
    return {"mean": r4(mean), "sd": r4(sd),
            "ci95": [r4(lo), r4(hi)],
            "n_seeds": n, "per_seed": [r4(x) for x in v]}


def make_data(rng, n):
    """Known DGP: correlated Gaussian features, logistic label."""
    corr = 0.35
    cov = np.full((N_FEATURES, N_FEATURES), corr)
    np.fill_diagonal(cov, 1.0)
    X = rng.multivariate_normal(np.zeros(N_FEATURES), cov, size=n)
    true_w = np.array([1.4, -1.1, 0.9, 0.7, -0.6, 0.4, 0.0, 0.0])
    logit = X @ true_w - 0.2
    p = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)
    return X, y


def make_splits(seed):
    """Independent reference / train / test draws for one seed."""
    streams = np.random.SeedSequence(seed).spawn(3)
    X_ref, _ = make_data(np.random.default_rng(streams[0]), N_REFERENCE)
    X_train, y_train = make_data(np.random.default_rng(streams[1]), N_TRAIN)
    X_test, y_test = make_data(np.random.default_rng(streams[2]), N_TEST)
    return X_ref, X_train, y_train, X_test, y_test


def inject(X, y, fault, sev, rng):
    """Return corrupted copy. sev = fraction of rows/cells affected."""
    Xc, yc = X.copy(), y.copy()
    n = len(Xc)
    if sev == 0:
        return Xc, yc
    k = int(round(sev * n))
    if fault == "missingness":
        mask = rng.random(Xc.shape) < sev
        Xc[mask] = np.nan
    elif fault == "duplicates":
        # Duplicate a biased slice (positives over-represented), replacing
        # other rows: row count constant, class balance and uniqueness fall.
        pos = np.where(yc == 1)[0]
        src = rng.choice(pos, size=k, replace=True)
        dst = rng.choice(n, size=k, replace=False)
        Xc[dst], yc[dst] = Xc[src], yc[src]
    elif fault == "staleness":
        # Stale snapshot: affected rows carry lagged values = shrunk toward
        # an old mean with extra lag noise (distribution no longer current).
        idx = rng.choice(n, size=k, replace=False)
        Xc[idx] = 0.45 * Xc[idx] - 0.8 + rng.normal(0, 0.35, (k, N_FEATURES))
    elif fault == "noise":
        idx = rng.choice(n, size=k, replace=False)
        Xc[idx] += rng.normal(0, 1.6, (k, N_FEATURES))
    return Xc, yc


def dedupe(Xc, yc):
    """Exact deduplication on (features, label); remediation baseline."""
    key = np.hstack([np.round(Xc, 6), yc.reshape(-1, 1).astype(float)])
    _, idx = np.unique(key, axis=0, return_index=True)
    idx.sort()
    return Xc[idx], yc[idx]


def quality_dimensions(Xc, ref_mean, ref_std):
    """Estimate four dimensions in [0,1] from data vs reference split."""
    completeness = 1.0 - float(np.isnan(Xc).mean())
    # Uniqueness: exact duplicate rows (rounded), NaN rows excluded.
    finite = Xc[~np.isnan(Xc).any(axis=1)]
    if len(finite):
        uniq = len(np.unique(np.round(finite, 6), axis=0))
        uniqueness = uniq / len(finite)
    else:
        uniqueness = 0.0
    col_mean = np.nanmean(Xc, axis=0)
    col_std = np.nanstd(Xc, axis=0)
    # Freshness: mean drift vs reference, scaled; 1 = no drift.
    drift = float(np.mean(np.abs(col_mean - ref_mean) / ref_std))
    freshness = float(math.exp(-1.6 * drift))
    # Conformance: spread deviation vs reference (noise inflates variance).
    spread = float(np.mean(np.abs(col_std / ref_std - 1.0)))
    conformance = float(math.exp(-1.6 * spread))
    return {"completeness": completeness, "uniqueness": float(uniqueness),
            "freshness": freshness, "conformance": conformance}


def composite(dims):
    return sum(WEIGHTS[k] * dims[k] for k in WEIGHTS)


def gate_pass(dims, threshold=GATE_THRESHOLD):
    return all(v >= threshold for v in dims.values())


def prepare(Xc, ref_mean, ref_std):
    """Impute with reference mean and standardise by reference stats."""
    X = np.where(np.isnan(Xc), ref_mean, Xc)
    return (X - ref_mean) / ref_std


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_logistic(X, y, epochs=300, lr=0.25, l2=1e-3):
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(epochs):
        p = sigmoid(X @ w + b)
        err = p - y
        w -= lr * (X.T @ err / len(y) + l2 * w)
        b -= lr * err.mean()
    return lambda Xt: sigmoid(Xt @ w + b)


def fit_boosted_stumps(X, y, rounds=120, lr=0.12):
    """Gradient boosting on log-loss with depth-1 trees (stumps)."""
    base = math.log((y.mean() + 1e-9) / (1 - y.mean() + 1e-9))
    F = np.full(len(y), base, dtype=float)
    stumps = []
    thresholds = np.quantile(X, [0.2, 0.35, 0.5, 0.65, 0.8], axis=0)
    # Candidate left-masks, precomputed once: shape (n_candidates, n).
    masks, cand = [], []
    for j in range(X.shape[1]):
        for t in thresholds[:, j]:
            masks.append(X[:, j] <= t)
            cand.append((j, t))
    masks = np.asarray(masks, dtype=float)
    n_left = masks.sum(axis=1)
    valid = (n_left >= 30) & (len(y) - n_left >= 30)
    for _ in range(rounds):
        resid = y - sigmoid(F)
        left_sum = masks @ resid
        total = resid.sum()
        lv = left_sum / np.maximum(n_left, 1)
        rv = (total - left_sum) / np.maximum(len(y) - n_left, 1)
        # SSE reduction vs single mean; maximise.
        gain = n_left * lv ** 2 + (len(y) - n_left) * rv ** 2
        gain = np.where(valid, gain, -np.inf)
        best = int(np.argmax(gain))
        j, t = cand[best]
        lv_b, rv_b = float(lv[best]), float(rv[best])
        F += lr * np.where(X[:, j] <= t, lv_b, rv_b)
        stumps.append((j, t, lv_b, rv_b))

    def predict(Xt):
        Ft = np.full(len(Xt), base, dtype=float)
        for j, t, lv, rv in stumps:
            Ft += lr * np.where(Xt[:, j] <= t, lv, rv)
        return sigmoid(Ft)
    return predict


FITTERS = {"logistic": fit_logistic, "boosted_stumps": fit_boosted_stumps}


def auc(y, scores):
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # Average ranks for ties.
    s = scores[order]
    sorted_ranks = ranks[order].copy()
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            sorted_ranks[i:j + 1] = sorted_ranks[i:j + 1].mean()
        i = j + 1
    ranks[order] = sorted_ranks
    pos, neg = y == 1, y == 0
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2)
                 / (pos.sum() * neg.sum()))


def _rank(v):
    v = np.asarray(v, dtype=float)
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v), dtype=float)
    r[order] = np.arange(len(v), dtype=float)
    s = v[order]
    sr = r[order].copy()
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            sr[i:j + 1] = sr[i:j + 1].mean()
        i = j + 1
    r[order] = sr
    return r


def spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def gate_confusion(rows, threshold):
    """Confusion counts/rates for one gate threshold.

    Alarm = gate FAIL. Material degradation = AUC drop >= MATERIAL_DROP.
    False-alarm rate denominator = non-material cells (FP+TN);
    missed rate denominator = material cells (FN+TP). Not all cells.
    """
    tp = fp = tn = fn = 0
    severe = severe_missed = 0
    max_drop_pass = None
    for r in rows:
        passed = all(r[k] >= threshold for k in WEIGHTS)
        material = r["auc_drop"] >= MATERIAL_DROP
        if not passed and material:
            tp += 1
        elif not passed and not material:
            fp += 1
        elif passed and material:
            fn += 1
        else:
            tn += 1
        if r["auc_drop"] >= SEVERE_DROP:
            severe += 1
            if passed:
                severe_missed += 1
        if passed:
            max_drop_pass = r["auc_drop"] if max_drop_pass is None \
                else max(max_drop_pass, r["auc_drop"])
    return {
        "threshold": threshold,
        "pass_cells": tn + fn, "fail_cells": tp + fp,
        "true_alarm": tp, "false_alarm": fp,
        "true_pass": tn, "missed": fn,
        "false_alarm_rate": r4(fp / (fp + tn)) if fp + tn else None,
        "missed_rate": r4(fn / (fn + tp)) if fn + tp else None,
        "alarm_precision": r4(tp / (tp + fp)) if tp + fp else None,
        "max_auc_drop_gate_pass": r4(max_drop_pass),
        "severe_cells_drop_ge_0.05": severe,
        "severe_missed_by_gate": severe_missed,
    }


def dedupe_zero_cells(rows):
    """Keep one 0%-severity cell per (seed, model); drop identical copies.

    At severity 0 every fault label yields the same clean train set, so
    counting all four copies inflates pooled Spearman and gate counts.
    """
    seen, kept = set(), []
    for r in rows:
        if r["severity"] == 0:
            key = (r["seed"], r["model"])
            if key in seen:
                continue
            seen.add(key)
        kept.append(r)
    return kept


def detection_auroc(rows, cutoff, score):
    """AUROC for detecting auc_drop >= cutoff with a per-row score.

    Returns None when either class is absent (AUROC undefined).
    """
    y = np.array([1 if r["auc_drop"] >= cutoff else 0 for r in rows])
    if y.sum() == 0 or y.sum() == len(y):
        return None
    return auc(y, np.array([score(r) for r in rows], dtype=float))


def matched_detection(rows, seeds):
    """Composite vs binary-gate detection AUROC on identical cells.

    Same deduped rows, same material (>=0.01) and severe (>=0.05)
    cutoffs for every scorer, so the comparison is matched.
    """
    out = {}
    for label, cutoff in (("material_drop_ge_0.01", MATERIAL_DROP),
                          ("severe_drop_ge_0.05", SEVERE_DROP)):
        pos = sum(1 for r in rows if r["auc_drop"] >= cutoff)
        entry = {
            "cutoff": cutoff,
            "positive_cells": pos,
            "negative_cells": len(rows) - pos,
            "composite_auroc_pooled": r4(detection_auroc(
                rows, cutoff, lambda r: -r["composite"])),
            "gate_auroc_pooled": {
                str(t): r4(detection_auroc(
                    rows, cutoff,
                    lambda r, t=t: 0.0 if all(r[k] >= t for k in WEIGHTS)
                    else 1.0))
                for t in GATE_THRESHOLDS},
        }
        per_seed = []
        for seed in seeds:
            sub = [r for r in rows if r["seed"] == seed]
            v = detection_auroc(sub, cutoff, lambda r: -r["composite"])
            if v is not None:
                per_seed.append(v)
        entry["composite_auroc_per_seed"] = (
            mean_ci(per_seed, (0, 1)) if per_seed else None)
        entry["composite_auroc_seeds_defined"] = len(per_seed)
        out[label] = entry
    return out


def run_seed(seed):
    X_ref, X_train, y_train, X_test, y_test = make_splits(seed)
    ref_mean, ref_std = X_ref.mean(0), X_ref.std(0)
    X_test_p = prepare(X_test, ref_mean, ref_std)

    baselines = {}
    for name in MODELS:
        pred = FITTERS[name](prepare(X_train, ref_mean, ref_std), y_train)
        baselines[name] = auc(y_test, pred(X_test_p))

    rows = []
    for fault in FAULTS:
        for sev in SEVERITIES:
            frng = np.random.default_rng(
                np.random.SeedSequence([seed, FAULTS.index(fault),
                                        int(sev * 100)]))
            Xc, yc = inject(X_train, y_train, fault, sev, frng)
            dims = quality_dimensions(Xc, ref_mean, ref_std)
            comp = composite(dims)
            Xp = prepare(Xc, ref_mean, ref_std)
            # Dedupe remediation baseline, duplicate fault only.
            deduped = dedupe(Xc, yc) if fault == "duplicates" and sev > 0 \
                else None
            for name in MODELS:
                a = auc(y_test, FITTERS[name](Xp, yc)(X_test_p))
                dedupe_drop = None
                if deduped is not None:
                    Xd, yd = deduped
                    ad = auc(y_test, FITTERS[name](
                        prepare(Xd, ref_mean, ref_std), yd)(X_test_p))
                    dedupe_drop = r4(baselines[name] - ad)
                rows.append({
                    "seed": seed, "fault": fault, "severity": sev,
                    "model": name,
                    **{k: r4(v) for k, v in dims.items()},
                    "composite": r4(comp),
                    "gate_0.95": "PASS" if gate_pass(dims, 0.95) else "FAIL",
                    "auc": r4(a),
                    "auc_drop": r4(baselines[name] - a),
                    "dedupe_auc_drop": dedupe_drop,
                    "dedupe_rows_kept": (len(deduped[1])
                                         if deduped is not None else None),
                })
    return rows, baselines


def run(seeds=SEEDS):
    all_rows, baselines_by_seed = [], {m: [] for m in MODELS}
    for seed in seeds:
        rows, baselines = run_seed(seed)
        all_rows.extend(rows)
        for m in MODELS:
            baselines_by_seed[m].append(baselines[m])

    summary = {
        "seeds": list(seeds),
        "splits": {"reference": N_REFERENCE, "train": N_TRAIN,
                   "test": N_TEST, "independent": True},
        "severities": SEVERITIES,
        "weights": WEIGHTS,
        "gate_thresholds": GATE_THRESHOLDS,
        "material_drop": MATERIAL_DROP,
        "severe_drop": SEVERE_DROP,
        "baselines_auc": {m: mean_ci(baselines_by_seed[m], (0, 1))
                          for m in MODELS},
    }
    for name in MODELS:
        raw = [r for r in all_rows if r["model"] == name]
        # Pooled stats on deduped cells: one 0% cell per seed.
        sub = dedupe_zero_cells(raw)
        per_seed_spearman = [
            spearman([r["composite"] for r in sub if r["seed"] == s],
                     [r["auc_drop"] for r in sub if r["seed"] == s])
            for s in seeds]
        severe = [r for r in sub if r["auc_drop"] >= SEVERE_DROP]
        summary[name] = {
            "spearman_composite_vs_auc_drop": mean_ci(
                per_seed_spearman, (-1, 1)),
            "cells_total": len(sub),
            "cells_total_before_zero_dedupe": len(raw),
            "zero_cells_removed": len(raw) - len(sub),
            "cells_drop_ge_0.05": len(severe),
            "cells_drop_ge_0.05_by_fault": {
                f: sum(1 for r in severe if r["fault"] == f)
                for f in FAULTS},
            "max_auc_drop": r4(max(r["auc_drop"] for r in sub)),
            "gate_sensitivity": {
                str(t): gate_confusion(sub, t) for t in GATE_THRESHOLDS},
            "matched_detection_auroc": matched_detection(sub, seeds),
        }
    summary["per_fault_spearman"] = {
        name: {f: mean_ci([
            spearman([r["composite"] for r in all_rows
                      if r["model"] == name and r["fault"] == f
                      and r["seed"] == s],
                     [r["auc_drop"] for r in all_rows
                      if r["model"] == name and r["fault"] == f
                      and r["seed"] == s])
            for s in seeds], (-1, 1)) for f in FAULTS}
        for name in MODELS}
    # Dedupe baseline: duplicate cells, raw vs deduped AUC drop.
    dup = [r for r in all_rows if r["fault"] == "duplicates"
           and r["dedupe_auc_drop"] is not None]
    summary["dedupe_baseline"] = {
        name: {
            "cells": sum(1 for r in dup if r["model"] == name),
            "mean_raw_auc_drop": r4(np.mean(
                [r["auc_drop"] for r in dup if r["model"] == name])),
            "mean_deduped_auc_drop": r4(np.mean(
                [r["dedupe_auc_drop"] for r in dup if r["model"] == name])),
            "by_severity": {
                str(sev): {
                    "raw_drop": mean_ci([r["auc_drop"] for r in dup
                                         if r["model"] == name
                                         and r["severity"] == sev]),
                    "deduped_drop": mean_ci(
                        [r["dedupe_auc_drop"] for r in dup
                         if r["model"] == name and r["severity"] == sev]),
                    "rows_kept_mean": r4(np.mean(
                        [r["dedupe_rows_kept"] for r in dup
                         if r["model"] == name and r["severity"] == sev])),
                } for sev in SEVERITIES if sev > 0},
        } for name in MODELS}
    return all_rows, summary


def write_outputs(rows, summary, outdir):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(outdir, "chart.svg"), "w") as f:
        f.write(chart_svg(rows))


def chart_svg(rows):
    """Scatter: mean composite vs mean AUC drop (logistic, across seeds)."""
    cells = {}
    for r in rows:
        if r["model"] != "logistic":
            continue
        # One clean (0%) point only; four fault labels share it.
        if r["severity"] == 0 and r["fault"] != FAULTS[0]:
            continue
        cells.setdefault((r["fault"], r["severity"]), []).append(r)
    pts_data = []
    for (fault, sev), rs in sorted(cells.items()):
        pts_data.append({
            "fault": fault, "severity": sev,
            "composite": float(np.mean([r["composite"] for r in rs])),
            "auc_drop": float(np.mean([r["auc_drop"] for r in rs])),
            "passed": all(r["gate_0.95"] == "PASS" for r in rs),
        })
    W, H, pad = 720, 440, 56
    ymax = max(0.06, max(p["auc_drop"] for p in pts_data) * 1.15)
    xmin = min(0.5, min(p["composite"] for p in pts_data) - 0.03)
    xmax = 1.0
    def X(v): return pad + (v - xmin) / (xmax - xmin) * (W - 2 * pad)
    def Y(v): return H - pad - v / ymax * (H - 2 * pad)
    pts = []
    for p in pts_data:
        colour = "#1a7f37" if p["passed"] else "#cf222e"
        pts.append(f'<circle cx="{X(p["composite"]):.1f}" '
                   f'cy="{Y(max(p["auc_drop"], 0)):.1f}" r="5" '
                   f'fill="{colour}" fill-opacity="0.75">'
                   f'<title>{p["fault"]} sev={p["severity"]} '
                   f'composite={p["composite"]:.4f} '
                   f'drop={p["auc_drop"]:.4f}</title></circle>')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">
<rect width="100%" height="100%" fill="white"/>
<text x="{W/2}" y="26" text-anchor="middle" font-family="sans-serif"
 font-size="15">Graded composite vs AUC drop (logistic, mean of {len(SEEDS)} seeds)</text>
<line x1="{pad}" y1="{H-pad}" x2="{W-pad}" y2="{H-pad}" stroke="#333"/>
<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{H-pad}" stroke="#333"/>
<line x1="{pad}" y1="{Y(SEVERE_DROP)}" x2="{W-pad}" y2="{Y(SEVERE_DROP)}"
 stroke="#999" stroke-dasharray="4 3"/>
<text x="{W-pad}" y="{Y(SEVERE_DROP)-4}" text-anchor="end"
 font-family="sans-serif" font-size="11">AUC drop 0.05</text>
{''.join(pts)}
<text x="{W/2}" y="{H-14}" text-anchor="middle" font-family="sans-serif"
 font-size="12">composite quality score (1 = clean)</text>
<text x="16" y="{H/2}" transform="rotate(-90 16 {H/2})" text-anchor="middle"
 font-family="sans-serif" font-size="12">mean AUC drop vs clean baseline</text>
<circle cx="{W-190}" cy="48" r="5" fill="#1a7f37"/>
<text x="{W-180}" y="52" font-family="sans-serif" font-size="11">gate PASS all seeds</text>
<circle cx="{W-190}" cy="66" r="5" fill="#cf222e"/>
<text x="{W-180}" y="70" font-family="sans-serif" font-size="11">gate FAIL some seed</text>
</svg>'''


if __name__ == "__main__":
    rows, summary = run()
    out = os.path.join(os.path.dirname(__file__), "..", "results")
    write_outputs(rows, summary, os.path.normpath(out))
    print(json.dumps(summary, indent=2))
