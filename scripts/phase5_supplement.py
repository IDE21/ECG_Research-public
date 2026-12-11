"""Baselines and calibration of the labelled policy (EVALUATION.md, items 21 to 24). Fixed after the primary run.

Usage: python scripts/phase5_supplement.py <store_dir> <work_dir> <out_json>
"""
import json
import pathlib
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from phase3_signal import TARGET_FS, WINDOW  # noqa: E402
from phase3_splits import fold_masks  # noqa: E402
from phase4_train import ARM_FOLDS  # noqa: E402
from phase5_evaluate import (  # noqa: E402
    M_VALUES, SINGLE, jsonable, load_fold, load_manifest, make_draws, scaled_brier, sigmoid, summary, temperature,
)

IRREGULAR_CV = 0.10
MIN_PEAKS = 5
LEAD_II = 1
CALIBRATION_DRAWS = 200
SLOPE_MIN_AF = 50
MAX_STEP = 2.0


def rr_cv(lead):
    import neurokit2 as nk
    warnings.filterwarnings("ignore")
    try:
        cleaned = nk.ecg_clean(lead, sampling_rate=TARGET_FS)
        _, info = nk.ecg_peaks(cleaned, sampling_rate=TARGET_FS)
        peaks = np.asarray(info["ECG_R_Peaks"])
    except Exception:
        return np.nan
    if len(peaks) < MIN_PEAKS:
        return np.nan
    rr = np.diff(peaks)
    return float(np.std(rr) / np.mean(rr))


def _unit_cv(args):
    path, count, rows = args
    data = np.memmap(path, dtype=np.float32, mode="r", shape=(count, 12, WINDOW))
    return [rr_cv(np.asarray(data[i, LEAD_II], dtype=float)) for i in rows]


def rr_table(store, manifest, cache):
    """CV of RR intervals for every A_s record, cached outside the repository."""
    if cache.exists():
        return pd.read_csv(cache, dtype={"record": str})
    used = manifest[manifest.in_a]
    parts = []
    for unit, part in used.groupby("unit"):
        indices = part["index"].to_numpy()
        chunks = np.array_split(indices, 64)
        with Pool(16) as pool:
            values = pool.map(_unit_cv, [(store / f"{unit}.f32", len(part), c) for c in chunks])
        parts.append(pd.DataFrame({"unit": unit, "record": part.record.to_numpy(str), "rr_cv": np.concatenate(values)}))
        print(unit, "rr done", flush=True)
    table = pd.concat(parts)
    table.to_csv(cache, index=False)
    return table


def firth_logistic(x, y, offset):
    """Firth-penalised logistic regression with an offset. x has one column per parameter."""
    beta = np.zeros(x.shape[1])
    for _ in range(200):
        p = np.clip(sigmoid(offset + x @ beta), 1e-12, 1 - 1e-12)
        w = p * (1 - p)
        info = x.T @ (x * w[:, None]) + 1e-10 * np.eye(x.shape[1])
        inv = np.linalg.inv(info)
        h = w * np.einsum("ij,jk,ik->i", x, inv, x)
        step = inv @ (x.T @ (y - p + h * (0.5 - p)))
        largest = np.max(np.abs(step))
        if largest > MAX_STEP:
            step = step * MAX_STEP / largest
        beta = beta + step
        if largest < 1e-8:
            break
    return beta


def recalibrated(z_draw, y_draw, z_rest):
    """Intercept always, slope when the draw holds enough AF. Returns recalibrated probabilities for the rest."""
    if y_draw.sum() >= SLOPE_MIN_AF:
        a, b = firth_logistic(np.column_stack([np.ones_like(z_draw), z_draw]), y_draw, np.zeros_like(z_draw))
        return sigmoid(a + b * z_rest), True
    (a,) = firth_logistic(np.ones((len(z_draw), 1)), y_draw, z_draw)
    return sigmoid(a + z_rest), False


def calibration(target, z, draws):
    """Calibration of the labelled policy on the remaining B_s records, before and after recalibration."""
    rows = []
    for m, drawn_list in draws.items():
        for drawn in drawn_list[:CALIBRATION_DRAWS]:
            keep = np.ones(len(z), bool)
            keep[drawn] = False
            inside = drawn[target.in_b[drawn]]
            rest = keep & target.in_b
            y_rest = target.af[rest].astype(float)
            p_after, used_slope = recalibrated(z[inside], target.af[inside].astype(float), z[rest])
            p_before = sigmoid(z[rest])
            rows.append({"m": m, "citl_before": 100 * (p_before.mean() - y_rest.mean()), "citl_after": 100 * (p_after.mean() - y_rest.mean()),
                         "sbrier_before": scaled_brier(p_before, y_rest), "sbrier_after": scaled_brier(p_after, y_rest), "slope": used_slope})
    return pd.DataFrame(rows)


def age_sex_features(rows, age_median):
    age = rows.age.to_numpy(float)
    missing = np.isnan(age)
    return np.column_stack([np.where(missing, age_median, age), missing, rows.sex.to_numpy(str) == "M"])


def main(store, work, out_path):
    manifest = load_manifest(store)
    rr = rr_table(store, manifest, store / "rr_cv.csv.gz")
    rr_of = dict(zip(zip(rr.unit, rr.record), rr.rr_cv))
    report = {"constants": {"irregular_cv": IRREGULAR_CV, "min_peaks": MIN_PEAKS, "calibration_draws": CALIBRATION_DRAWS,
                            "slope_min_af": SLOPE_MIN_AF}, "baselines": {}, "calibration": {}}
    ensembles = {}
    for arch, folds in ARM_FOLDS.items():
        for fold in folds:
            reference, targets, _, _ = load_fold(manifest, work, arch, fold)
            t_ens = temperature(reference.z["ensemble"], reference.af.astype(float))
            train_rows = manifest[fold_masks(manifest, fold)["train"]]
            for unit, target in targets.items():
                b = target.in_b
                y = target.af[b]
                ensembles.setdefault(unit, {})[arch] = float(roc_auc_score(y, target.z["ensemble"][b]))
                if unit not in report["baselines"]:
                    age_median = float(np.nanmedian(train_rows.age.to_numpy(float)))
                    model = LogisticRegression(max_iter=1000).fit(age_sex_features(train_rows, age_median), train_rows.af.to_numpy(bool))
                    age_sex_score = model.predict_proba(age_sex_features(target.rows[b], age_median))[:, 1]
                    cv = np.array([rr_of[(unit, r)] for r in target.rows.record[b]])
                    failed = np.isnan(cv)
                    cv = np.where(failed, 0.0, cv)
                    irregular = cv > IRREGULAR_CV
                    report["baselines"][unit] = {
                        "fold": fold, "records_b": int(b.sum()), "af_b": int(y.sum()),
                        "age_sex_auroc": float(roc_auc_score(y, age_sex_score)),
                        "rr_cv_auroc": float(roc_auc_score(y, cv)), "rr_peak_detection_failed": int(failed.sum()),
                        "rr_rule_sensitivity_pct": float(100 * irregular[y].mean()), "rr_rule_specificity_pct": float(100 * (~irregular[~y]).mean()),
                    }
                draws = make_draws(target.clusters, target.unit, M_VALUES, CALIBRATION_DRAWS)
                out = {}
                for label, z in (("ensemble", target.z["ensemble"] / t_ens),):
                    out[label] = calibration(target, z, draws)
                seed_tables = [calibration(target, target.z[n], draws) for n in SINGLE]
                mean_table = seed_tables[0][["m", "slope"]].copy()
                for col in ("citl_before", "citl_after", "sbrier_before", "sbrier_after"):
                    mean_table[col] = np.mean([t[col].to_numpy() for t in seed_tables], axis=0)
                out["single"] = mean_table
                report["calibration"].setdefault(arch, {})[unit] = {
                    label: {str(m): {"citl_before_pct": summary(g.citl_before), "citl_after_pct": summary(g.citl_after),
                                     "scaled_brier_before": summary(g.sbrier_before), "scaled_brier_after": summary(g.sbrier_after),
                                     "share_with_slope": float(g.slope.mean())} for m, g in table.groupby("m")}
                    for label, table in out.items()}
                print(time.strftime("%H:%M:%S"), arch, unit, "done", flush=True)
    for unit, values in ensembles.items():
        report["baselines"][unit]["ensemble_auroc"] = values
    pathlib.Path(out_path).write_text(json.dumps(jsonable(report), indent=1))
    return report


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3])
