"""Simulate abstention gaps with a binormal score model and the final cohort sizes. No ECG model or label is used.

Purpose: size the measurement noise of the abstention gap, the gap produced by prevalence shift alone, and the number
of unlabelled records a target-site quantile needs. Fixed before running: seed 42, 300 repetitions, target abstention 20%.
The decision boundary is the validation score at 95% specificity, and confidence is the distance from that boundary.

Usage: python scripts/phase2_sesoi_simulation.py <cohort_json> <out_json>
"""
import json
import pathlib
import sys

import numpy as np
from scipy.stats import norm

SEED = 42
REPS = 300
TARGET = 0.20
VALIDATION_SHARE = 0.20
PRIMARY = ("ptb-xl", "chapman", "sph", "code-15")
AUCS = (0.90, 0.95, 0.98)
LOCATION_SHIFTS = (-0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
SCALE_SHIFTS = (1.0, 1.25)
LABEL_FREE_SIZES = (100, 250, 500, 1000, 2000)
SESOI_POINTS = 5.0
REPAIR_SIZE = 500
SPECIFICITY = 0.95


def draw(rng, n, prevalence, d, shift=0.0, scale=1.0):
    y = rng.random(n) < prevalence
    x = rng.standard_normal(n, dtype=np.float32) * scale + shift
    return x + y * d, y


def logit(x, d, prior):
    return np.log(prior / (1 - prior)) + d * x - d * d / 2


def missed_among_accepted(score, y, boundary, tau):
    accepted = np.abs(score - boundary) >= tau
    positives = accepted & y
    return float(((score < boundary) & positives).sum() / max(positives.sum(), 1))


def accepted_rates(score, y, boundary, tau):
    """Return false-negative rate among accepted AF and specificity among accepted non-AF, in percent."""
    accepted = np.abs(score - boundary) >= tau
    called = score >= boundary
    af = accepted & y
    other = accepted & ~y
    return 100 * float((~called & af).sum() / max(af.sum(), 1)), 100 * float((~called & other).sum() / max(other.sum(), 1))


def main(cohort_path, out_path):
    units = json.loads(cohort_path.read_text())["units"]
    rng = np.random.default_rng(SEED)
    results, label_free = [], {m: [] for m in LABEL_FREE_SIZES}
    for auc in AUCS:
        d = float(np.sqrt(2) * norm.ppf(auc))
        for shift in LOCATION_SHIFTS:
            for scale in SCALE_SHIFTS:
                for held in PRIMARY:
                    train = [u for u in PRIMARY if u != held]
                    pool_n = sum(units[u]["final_records"] for u in train)
                    prior = sum(units[u]["final_af"] for u in train) / pool_n
                    n = units[held]["final_records"]
                    prevalence = units[held]["final_af"] / n
                    gaps, missed, regret, specificity_change = [], [], [], []
                    for _ in range(REPS):
                        x_val, y_val = draw(rng, int(pool_n * VALIDATION_SHARE), prior, d)
                        score_val = logit(x_val, d, prior)
                        boundary = np.quantile(score_val[~y_val], SPECIFICITY)
                        tau = np.quantile(np.abs(score_val - boundary), TARGET)
                        x, y = draw(rng, n, prevalence, d, shift, scale)
                        score = logit(x, d, prior)
                        confidence = np.abs(score - boundary)
                        gaps.append(100 * (float((confidence < tau).mean()) - TARGET))
                        missed.append(100 * missed_among_accepted(score, y, boundary, tau))
                        rest, rest_y = score[REPAIR_SIZE:], y[REPAIR_SIZE:]
                        tau_free = np.quantile(np.abs(score[:REPAIR_SIZE] - boundary), TARGET)
                        fnr_free, spec_free = accepted_rates(rest, rest_y, boundary, tau_free)
                        oracle = np.quantile(score[~y], SPECIFICITY)
                        tau_oracle = np.quantile(np.abs(score - oracle), TARGET)
                        fnr_oracle, spec_oracle = accepted_rates(score, y, oracle, tau_oracle)
                        regret.append(fnr_free - fnr_oracle)
                        specificity_change.append(spec_free - spec_oracle)
                        for m in LABEL_FREE_SIZES:
                            local = np.quantile(confidence[:m], TARGET)
                            label_free[m].append(100 * abs(float((confidence[m:] < local).mean()) - TARGET))
                    results.append({
                        "auc": auc, "location_shift": shift, "scale_shift": scale, "held_out": held,
                        "gap_mean_points": round(float(np.mean(gaps)), 2), "gap_sd_points": round(float(np.std(gaps)), 3),
                        "missed_af_among_accepted_pct": round(float(np.mean(missed)), 2),
                        "regret_mean_points": round(float(np.mean(regret)), 2), "regret_sd_points": round(float(np.std(regret)), 2),
                        "specificity_change_mean_points": round(float(np.mean(specificity_change)), 2),
                    })
    no_shift = [r for r in results if r["location_shift"] == 0 and r["scale_shift"] == 1]
    report = {
        "repetitions": REPS, "target_abstention": TARGET, "candidate_sesoi_points": SESOI_POINTS,
        "prevalence_only": no_shift,
        "repair_size": REPAIR_SIZE,
        "largest_regret_sd_points": max(r["regret_sd_points"] for r in results),
        "largest_measurement_sd_points": max(r["gap_sd_points"] for r in results),
        "scenarios_with_abs_gap_above_candidate": sum(abs(r["gap_mean_points"]) > SESOI_POINTS for r in results),
        "scenarios_total": len(results),
        "label_free_quantile_abs_gap_points": {
            str(m): {"mean": round(float(np.mean(v)), 2), "p95": round(float(np.percentile(v, 95)), 2)}
            for m, v in label_free.items()
        },
        "all_scenarios": results,
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "all_scenarios"}, indent=1))
    for auc in AUCS:
        print("\nAUC", auc, "scale 1.0: gap by location shift")
        for held in PRIMARY:
            row = [r for r in results if r["auc"] == auc and r["held_out"] == held and r["scale_shift"] == 1]
            print(f"  {held:8s}", [(r["location_shift"], r["gap_mean_points"], r["regret_mean_points"], r["regret_sd_points"], r["specificity_change_mean_points"]) for r in row])


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
