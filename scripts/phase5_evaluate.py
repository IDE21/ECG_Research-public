"""Pre-specified evaluation of the held-out sources. Implements PROTOCOL.md and ADDENDUM.md; details in EVALUATION.md.

Nothing here trains or tunes a model. Every constant is fixed before the first run on held-out logits.

Usage: python scripts/phase5_evaluate.py <store_dir> <work_dir> <out_json> [--bootstrap N] [--draws N] [--arch NAME]
"""
import argparse
import json
import pathlib
import sys
import time
import zlib

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from phase3_splits import ALL_PRIMARY, EXTERNAL, PRIMARY, fold_masks  # noqa: E402
from phase4_train import ARM_FOLDS, SEEDS  # noqa: E402

REFERRAL = 0.20
SPECIFICITY = 0.95
SENSITIVITY = 0.90
M_VALUES = (250, 500, 1000, 2000)
PRIMARY_M = 500
DRAWS = 1000
BOOTSTRAP = 2000
BOOTSTRAP_DRAWS = 100
MARGIN = 5.0
T_CRITICAL = 2.776
SEED = 20261109
MIN_SUBGROUP_AF = 20
MIN_SITE_AF = 50
OLDEST = 500
AGE_CUT = 65
CLOSING_SHARE = 0.95
EPS = 1e-7
NAN3 = (np.nan, np.nan, np.nan)


def rng_for(*parts):
    return np.random.default_rng([SEED] + [zlib.crc32(str(p).encode()) for p in parts])


def to_logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def weighted_quantile(values, q, weights=None):
    """Smallest value whose weighted cumulative share reaches q."""
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    w = np.ones(len(ordered)) if weights is None else np.asarray(weights, dtype=float)[order]
    share = np.cumsum(w) / w.sum()
    return float(ordered[min(int(np.searchsorted(share, q, side="left")), len(ordered) - 1)])


def decision_threshold(z, af, units=None, rule="specificity"):
    """Threshold on the logit scale. Positive means z > t. Each source gets equal weight when units are given."""
    chosen = ~af if rule == "specificity" else af
    if chosen.sum() == 0:
        return np.nan
    q = SPECIFICITY if rule == "specificity" else 1 - SENSITIVITY
    weights = None
    if units is not None:
        u = units[chosen]
        weights = 1.0 / pd.Series(u).map(pd.Series(u).value_counts()).to_numpy()
    return weighted_quantile(z[chosen], q, weights)


def temperature(z, y):
    def nll(log_t):
        s = z / np.exp(log_t)
        return float(np.mean(np.logaddexp(0, s) - y * s))
    return float(np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))


def scaled_brier(p, y):
    prevalence = y.mean()
    return float(1 - np.mean((p - y) ** 2) / (prevalence * (1 - prevalence)))


class Clusters:
    """Records grouped by cluster, for whole-cluster draws and cluster bootstrap."""

    def __init__(self, codes):
        self.order = np.argsort(codes, kind="stable")
        _, self.starts, self.sizes = np.unique(np.asarray(codes)[self.order], return_index=True, return_counts=True)

    def expand(self, chosen):
        sizes = self.sizes[chosen]
        offsets = np.repeat(np.cumsum(sizes) - sizes, sizes)
        return self.order[np.repeat(self.starts[chosen], sizes) + np.arange(sizes.sum()) - offsets]

    def draw_until(self, rng, m):
        """Whole clusters in random order, without replacement, until at least m records."""
        perm = rng.permutation(len(self.sizes))
        k = int(np.searchsorted(np.cumsum(self.sizes[perm]), m, side="left")) + 1
        return self.expand(perm[:k])

    def resample(self, rng):
        """Clusters drawn with replacement. Returns record positions and a new cluster code per drawn instance."""
        chosen = rng.integers(0, len(self.sizes), len(self.sizes))
        return self.expand(chosen), np.repeat(np.arange(len(chosen)), self.sizes[chosen])


class Target:
    """Records of one held-out source: all of A_s, with flags for B_s."""

    def __init__(self, unit, rows, z, cluster_codes):
        self.unit, self.rows, self.z = unit, rows.reset_index(drop=True), z
        self.in_b = self.rows.in_b.to_numpy(bool)
        self.af = self.rows.af.to_numpy(bool)
        self.codes = np.asarray(cluster_codes)
        self.clusters = Clusters(self.codes)

    def take(self, index, codes):
        return Target(self.unit, self.rows.iloc[index], {k: v[index] for k, v in self.z.items()}, codes)

    def variant(self, in_b, af):
        new = Target(self.unit, self.rows, self.z, self.codes)
        new.in_b, new.af = np.asarray(in_b, bool), np.asarray(af, bool)
        return new


class Reference:
    """The threshold partition of the training sources."""

    def __init__(self, rows, z):
        self.rows, self.z = rows.reset_index(drop=True), z
        self.af = self.rows.af.to_numpy(bool)
        self.units = self.rows.unit.to_numpy(str)
        has_af = self.rows.groupby("cluster").af.transform("any").to_numpy(bool)
        self.strata = pd.factorize(pd.Series(self.units) + "|" + pd.Series(has_af).astype(str))[0]
        self.codes = pd.factorize(self.rows.cluster)[0]

    def resample(self, rng):
        parts = []
        for stratum in np.unique(self.strata):
            positions = np.flatnonzero(self.strata == stratum)
            groups = Clusters(self.codes[positions])
            parts.append(positions[groups.resample(rng)[0]])
        index = np.concatenate(parts)
        new = Reference.__new__(Reference)
        new.rows, new.z = self.rows.iloc[index].reset_index(drop=True), {k: v[index] for k, v in self.z.items()}
        new.af, new.units, new.strata, new.codes = self.af[index], self.units[index], self.strata[index], self.codes[index]
        return new


class Policy:
    """A decision threshold applied to a whole target, with sorted confidence scores per outcome category."""

    def __init__(self, z, t, target):
        self.t, self.c, self.n = t, np.abs(z - t), len(z)
        missed = z <= t
        self.cats = {
            "all": np.ones(self.n, bool), "af": target.in_b & target.af, "af_missed": target.in_b & target.af & missed,
            "neg": target.in_b & ~target.af, "neg_kept": target.in_b & ~target.af & missed,
        }
        self.sorted = {k: np.sort(self.c[m]) for k, m in self.cats.items()}

    def rates(self, cut, drawn=None):
        """Referral, FNR among accepted and specificity among accepted, on the target minus the drawn records."""
        accepted = {k: len(a) - int(np.searchsorted(a, cut, side="left")) for k, a in self.sorted.items()}
        total = self.n
        if drawn is not None:
            kept = self.c[drawn] >= cut
            for k in accepted:
                accepted[k] -= int((kept & self.cats[k][drawn]).sum())
            total -= len(drawn)
        return (1 - accepted["all"] / total,
                accepted["af_missed"] / accepted["af"] if accepted["af"] else np.nan,
                accepted["neg_kept"] / accepted["neg"] if accepted["neg"] else np.nan)


def labelled_rates(z, target, drawn, rule):
    """The labelled policy: t and tau from the m drawn records, evaluated on the rest."""
    inside = target.in_b[drawn]
    zs, ys = z[drawn][inside], target.af[drawn][inside]
    t = decision_threshold(zs, ys, None, rule)
    if not np.isfinite(t):
        return NAN3
    c = np.abs(z - t)
    cut = weighted_quantile(c[drawn], REFERRAL)
    keep = np.ones(len(z), bool)
    keep[drawn] = False
    accepted = keep & (c >= cut)
    missed = z <= t
    af, neg = accepted & target.in_b & target.af, accepted & target.in_b & ~target.af
    return (1 - accepted.sum() / keep.sum(),
            (af & missed).sum() / af.sum() if af.sum() else np.nan,
            (neg & missed).sum() / neg.sum() if neg.sum() else np.nan)


def reweighted_referral(refer, af, reference_prevalence):
    prevalence = af.mean()
    w = np.where(af, reference_prevalence / prevalence, (1 - reference_prevalence) / (1 - prevalence))
    return float((w * refer).sum() / w.sum())


def assess(z, target, z_reference, reference, draws, rule="specificity", labelled=True, reference_prevalence=None):
    """All policies for one model on one target. draws maps m to a list of drawn record positions."""
    t = decision_threshold(z_reference, reference.af, reference.units, rule)
    tau = weighted_quantile(np.abs(z_reference - t), REFERRAL)
    frozen = Policy(z, t, target)
    out = {"t": t, "tau": tau, "frozen": frozen.rates(tau)}
    out["G"] = 100 * (out["frozen"][0] - REFERRAL)
    out["accepted_af_frozen"] = int(((frozen.c >= tau) & frozen.cats["af"]).sum())
    if reference_prevalence is not None:
        refer_b = frozen.c[target.in_b] < tau
        out["G_rw"] = 100 * (reweighted_referral(refer_b, target.af[target.in_b], reference_prevalence) - REFERRAL)
        out["G_b"] = 100 * (refer_b.mean() - REFERRAL)
    t_oracle = decision_threshold(z[target.in_b], target.af[target.in_b], None, rule)
    oracle = Policy(z, t_oracle, target)
    tau_oracle = weighted_quantile(oracle.c, REFERRAL)
    out["oracle"] = oracle.rates(tau_oracle)
    out["accepted_af_oracle"] = int(((oracle.c >= tau_oracle) & oracle.cats["af"]).sum())
    out["draws"] = {}
    for m, drawn_list in draws.items():
        rows = []
        for drawn in drawn_list:
            row = list(frozen.rates(weighted_quantile(frozen.c[drawn], REFERRAL), drawn)) + list(oracle.rates(tau_oracle, drawn))
            row += list(labelled_rates(z, target, drawn, rule)) if labelled else list(NAN3)
            rows.append(row)
        out["draws"][m] = np.array(rows)  # columns: unlabeled r,f,s | oracle r,f,s | labelled r,f,s
    return out


def regret(draw_table):
    """R and delta specificity in points for the unlabeled and labelled policies, per draw."""
    return {
        "R_unlabeled": 100 * (draw_table[:, 1] - draw_table[:, 4]), "dspec_unlabeled": 100 * (draw_table[:, 2] - draw_table[:, 5]),
        "R_labelled": 100 * (draw_table[:, 7] - draw_table[:, 4]), "dspec_labelled": 100 * (draw_table[:, 8] - draw_table[:, 5]),
        "referral_unlabeled": 100 * draw_table[:, 0], "referral_labelled": 100 * draw_table[:, 6],
    }


def models_for(z_seeds):
    """Single models, the ensemble and the leave-one-seed-out ensembles, all on the logit scale."""
    out = {f"seed{s}": z for s, z in zip(SEEDS, z_seeds)}
    p = sigmoid(np.stack(z_seeds))
    out["ensemble"] = to_logit(p.mean(axis=0))
    for i, s in enumerate(SEEDS):
        out[f"loo{s}"] = to_logit(np.delete(p, i, axis=0).mean(axis=0))
    return out


def combine(seed_values, boot_seed_means, ensemble_value=None, loo_values=None, boot_ensemble=None):
    """Interval rule of the protocol: single = seed mean with V_boot + S2/5; ensemble = one value with V_boot + jackknife."""
    seed_values, boot_seed_means = np.asarray(seed_values, float), np.asarray(boot_seed_means, float)
    single = float(np.nanmean(seed_values))
    v = float(np.nanvar(boot_seed_means, ddof=1) + np.nanvar(seed_values, ddof=1) / len(seed_values))
    out = {"single": {"estimate": single, "ci": [single - T_CRITICAL * v ** 0.5, single + T_CRITICAL * v ** 0.5],
                      "seeds": [float(x) for x in seed_values]}}
    if ensemble_value is not None:
        loo = np.asarray(loo_values, float)
        jack = (len(loo) - 1) / len(loo) * float(np.sum((loo - loo.mean()) ** 2))
        v = float(np.nanvar(np.asarray(boot_ensemble, float), ddof=1) + jack)
        out["ensemble"] = {"estimate": float(ensemble_value),
                           "ci": [float(ensemble_value) - T_CRITICAL * v ** 0.5, float(ensemble_value) + T_CRITICAL * v ** 0.5]}
    return out


def classify_sufficiency(r_ci, s_ci):
    if r_ci[1] <= MARGIN and s_ci[0] >= -MARGIN:
        return "sufficient"
    if r_ci[0] > MARGIN or s_ci[1] < -MARGIN:
        return "not sufficient"
    return "inconclusive"


def classify_gap(ci):
    if ci[0] >= -MARGIN and ci[1] <= MARGIN:
        return "within margin"
    if ci[0] > MARGIN or ci[1] < -MARGIN:
        return "outside margin"
    return "inconclusive"


def summary(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None
    return {"median": float(np.median(v)), "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)), "draws": int(len(v))}


def make_draws(clusters, tag, m_values, count):
    """Paired draws per m. An m above half of the records leaves too little to evaluate and is skipped."""
    total = int(clusters.sizes.sum())
    return {m: [clusters.draw_until(rng, m) for rng in [rng_for("draws", tag, m)] for _ in range(count)]
            for m in m_values if m <= total / 2}


def load_manifest(store):
    return pd.read_csv(store / "manifest.csv.gz", dtype={"record": str, "patient": str, "partition": str, "cluster": str, "date": str,
                                                          "site": str, "device": str, "sex": str},
                       keep_default_na=False, na_values={"age": [""], "sd_mv": [""], "max_abs": [""], "einthoven": [""], "goldberger": [""]})


def load_fold(manifest, work, arch, fold):
    masks = fold_masks(manifest, fold)
    saved = [np.load(work / "predictions" / arch / fold / f"seed{s}.npz") for s in SEEDS]
    for part in ("threshold_record", "target_a_record", "internal_test_record"):
        if any(not np.array_equal(saved[0][part], other[part]) for other in saved[1:]):
            raise ValueError(f"{arch}/{fold}: {part} differs between seeds")
    reference_rows = manifest[masks["threshold"]]
    if not np.array_equal(reference_rows.record.to_numpy(str), saved[0]["threshold_record"]):
        raise ValueError(f"{arch}/{fold}: threshold records do not match the fold")
    target_rows = manifest[masks["target_a"]]
    if not np.array_equal(target_rows.record.to_numpy(str), saved[0]["target_a_record"]):
        raise ValueError(f"{arch}/{fold}: target records do not match the fold")
    reference = Reference(reference_rows, models_for([s["threshold_logit"].astype(float) for s in saved]))
    target_z = models_for([s["target_a_logit"].astype(float) for s in saved])
    internal = models_for([s["internal_test_logit"].astype(float) for s in saved])
    targets = {}
    for unit in pd.unique(target_rows.unit):
        keep = (target_rows.unit == unit).to_numpy()
        targets[unit] = Target(unit, target_rows[keep], {k: v[keep] for k, v in target_z.items()}, pd.factorize(target_rows.cluster[keep])[0])
    prevalence = float(manifest[masks["train"]].af.mean())
    return reference, targets, internal, prevalence


SINGLE = [f"seed{s}" for s in SEEDS]
LOO = [f"loo{s}" for s in SEEDS]


def primary(arch, fold, target, reference, prevalence, n_boot, n_draws, log):
    """Q1, P (m = 500), Q4, Q5 with bootstrap intervals; Q2 and Q3 curves from the draws."""
    draws = make_draws(target.clusters, target.unit, M_VALUES, n_draws)
    names = SINGLE + ["ensemble"] + LOO
    t_ens = temperature(reference.z["ensemble"], reference.af.astype(float))
    point = {}
    for name in names:
        res = assess(target.z[name], target, reference.z[name], reference, draws if name in SINGLE + ["ensemble"] else {PRIMARY_M: draws[PRIMARY_M]},
                     labelled=name in SINGLE + ["ensemble"], reference_prevalence=prevalence)
        reg = regret(res["draws"][PRIMARY_M])
        p = sigmoid(target.z[name][target.in_b] / (t_ens if name == "ensemble" else 1.0))
        point[name] = {"G": res["G"], "G_rw": res["G_rw"], "G_b": res["G_b"], "R": float(np.nanmean(reg["R_unlabeled"])),
                       "dspec": float(np.nanmean(reg["dspec_unlabeled"])), "brier": scaled_brier(p, target.af[target.in_b].astype(float)),
                       "fnr_unlabeled": float(np.nanmean(res["draws"][PRIMARY_M][:, 1])) * 100, "fnr_oracle": float(np.nanmean(res["draws"][PRIMARY_M][:, 4])) * 100,
                       "share_draws_R_defined": float(np.isfinite(reg["R_unlabeled"]).mean()),
                       "accepted_af_frozen": res["accepted_af_frozen"], "accepted_af_oracle": res["accepted_af_oracle"], "res": res}
    log(f"{arch}/{target.unit}: point estimates done")
    keys = ("G", "G_rw", "R", "dspec", "brier")
    boot = {k: {n: [] for n in SINGLE + ["ensemble"]} for k in keys}
    started = time.time()
    for b in range(n_boot):
        rng = rng_for("bootstrap", fold, target.unit, b)
        index, codes = target.clusters.resample(rng)
        sub = target.take(index, codes)
        ref = reference.resample(rng)
        drng = rng_for("bootstrap-draws", fold, target.unit, b)
        sub_draws = {PRIMARY_M: [sub.clusters.draw_until(drng, PRIMARY_M) for _ in range(BOOTSTRAP_DRAWS)]}
        t_b = temperature(ref.z["ensemble"], ref.af.astype(float))
        for name in SINGLE + ["ensemble"]:
            res = assess(sub.z[name], sub, ref.z[name], ref, sub_draws, labelled=False, reference_prevalence=prevalence)
            reg = regret(res["draws"][PRIMARY_M])
            p = sigmoid(sub.z[name][sub.in_b] / (t_b if name == "ensemble" else 1.0))
            values = {"G": res["G"], "G_rw": res["G_rw"], "R": np.nanmean(reg["R_unlabeled"]), "dspec": np.nanmean(reg["dspec_unlabeled"]),
                      "brier": scaled_brier(p, sub.af[sub.in_b].astype(float))}
            for k in keys:
                boot[k][name].append(values[k])
        if (b + 1) % 100 == 0:
            log(f"{arch}/{target.unit}: bootstrap {b + 1}/{n_boot}, {time.time() - started:.0f} s")

    def interval(key, transform=lambda x: x):
        seed_boot = np.nanmean(np.array([[transform(v) for v in boot[key][n]] for n in SINGLE]), axis=0) if n_boot > 1 else [np.nan]
        return combine([transform(point[n][key]) for n in SINGLE], seed_boot, transform(point["ensemble"][key]),
                       [transform(point[n][key]) for n in LOO], [transform(v) for v in boot[key]["ensemble"]] if n_boot > 1 else [np.nan])

    out = {"records_a": int(len(target.in_b)), "records_b": int(target.in_b.sum()), "af_b": int((target.in_b & target.af).sum()),
           "prevalence_b": float(target.af[target.in_b].mean()), "reference_prevalence": prevalence, "temperature": t_ens,
           "Q1_G": interval("G"), "P_R": interval("R"), "P_dspec": interval("dspec"), "Q4_G_reweighted": interval("G_rw"),
           "Q4_prevalence_effect": None, "Q5_scaled_brier": interval("brier"), "Q5_abs_G": interval("G", abs)}
    for which in ("single", "ensemble"):
        out["Q1_G"][which]["class"] = classify_gap(out["Q1_G"][which]["ci"])
        out["P_R"][which]["class"] = classify_sufficiency(out["P_R"][which]["ci"], out["P_dspec"][which]["ci"])
    eff_seed = [point[n]["G"] - point[n]["G_rw"] for n in SINGLE]
    eff_boot = np.nanmean(np.array([np.array(boot["G"][n]) - np.array(boot["G_rw"][n]) for n in SINGLE]), axis=0) if n_boot > 1 else [np.nan]
    out["Q4_prevalence_effect"] = combine(eff_seed, eff_boot)
    out["defined"] = {k: {"single": float(np.mean([point[n][k] for n in SINGLE])), "ensemble": point["ensemble"][k]}
                      for k in ("share_draws_R_defined", "accepted_af_frozen", "accepted_af_oracle")}
    out["G_on_B_unweighted"] = {"single": float(np.mean([point[n]["G_b"] for n in SINGLE])), "ensemble": point["ensemble"]["G_b"]}
    out["absolute_fnr_accepted_pct"] = {
        "single": {"unlabeled": float(np.mean([point[n]["fnr_unlabeled"] for n in SINGLE])), "oracle": float(np.mean([point[n]["fnr_oracle"] for n in SINGLE]))},
        "ensemble": {"unlabeled": point["ensemble"]["fnr_unlabeled"], "oracle": point["ensemble"]["fnr_oracle"]}}
    for name in ("ensemble",):
        f = point[name]["res"]["frozen"]
        out["frozen_policy_pct"] = {"referral": 100 * f[0], "fnr_accepted": 100 * f[1], "spec_accepted": 100 * f[2]}
    curves = {"skipped_m": [m for m in M_VALUES if m not in draws]}
    for m in draws:
        single_draws = [regret(point[n]["res"]["draws"][m]) for n in SINGLE]
        mean_draws = {k: np.nanmean(np.stack([d[k] for d in single_draws]), axis=0) for k in single_draws[0]}
        ens_draws = regret(point["ensemble"]["res"]["draws"][m])
        entry = {}
        for label, d in (("single", mean_draws), ("ensemble", ens_draws)):
            within_u = (d["R_unlabeled"] <= MARGIN) & (d["dspec_unlabeled"] >= -MARGIN)
            within_l = (d["R_labelled"] <= MARGIN) & (d["dspec_labelled"] >= -MARGIN)
            entry[label] = {
                "Q2_referral_unlabeled_pct": summary(d["referral_unlabeled"]),
                "Q2_expected_half_width_pct": 100 * 1.96 * (REFERRAL * (1 - REFERRAL) / m) ** 0.5,
                "R_unlabeled": summary(d["R_unlabeled"]), "dspec_unlabeled": summary(d["dspec_unlabeled"]),
                "R_labelled": summary(d["R_labelled"]), "dspec_labelled": summary(d["dspec_labelled"]),
                "referral_labelled_pct": summary(d["referral_labelled"]),
                "Q3_paired_R_unlabeled_minus_labelled": summary(d["R_unlabeled"] - d["R_labelled"]),
                "share_within_margin_unlabeled": float(np.mean(within_u)), "share_within_margin_labelled": float(np.mean(within_l)),
            }
        curves[str(m)] = entry
    out["curves"] = curves
    for label in ("single", "ensemble"):
        closing = [m for m in draws if curves[str(m)][label]["share_within_margin_labelled"] >= CLOSING_SHARE]
        out.setdefault("Q3_smallest_m_closing", {})[label] = closing[0] if closing else None
    return out, point


def internal_gap(reference, internal_z, internal_rows):
    out = {}
    for name in SINGLE + ["ensemble"]:
        t = decision_threshold(reference.z[name], reference.af, reference.units)
        tau = weighted_quantile(np.abs(reference.z[name] - t), REFERRAL)
        out[name] = 100 * (np.mean(np.abs(internal_z[name] - t) < tau) - REFERRAL)
    return {"single": float(np.mean([out[n] for n in SINGLE])), "ensemble": float(out["ensemble"]), "records": int(len(internal_rows))}


def seed_and_ensemble(target, reference, draws, rule="specificity"):
    vals = {}
    for name in SINGLE + ["ensemble"]:
        res = assess(target.z[name], target, reference.z[name], reference, draws, rule=rule, labelled=False)
        reg = regret(res["draws"][PRIMARY_M])
        defined = np.isfinite(reg["R_unlabeled"])
        vals[name] = {"G": res["G"], "R": float(np.mean(reg["R_unlabeled"][defined])) if defined.any() else np.nan,
                      "dspec": float(np.nanmean(reg["dspec_unlabeled"])), "share_draws_R_defined": float(defined.mean()),
                      "accepted_af_frozen": res["accepted_af_frozen"], "accepted_af_oracle": res["accepted_af_oracle"]}
    keys = ("G", "R", "dspec", "share_draws_R_defined", "accepted_af_frozen", "accepted_af_oracle")
    return {"single": {k: float(np.nanmean([vals[n][k] for n in SINGLE])) if any(np.isfinite(vals[n][k]) for n in SINGLE) else np.nan for k in keys},
            "ensemble": vals["ensemble"]}


def exchangeability(target, reference):
    """Tau from the oldest records only, evaluated on the newer records, against the oracle on the same records."""
    order = np.lexsort((target.rows.record.to_numpy(str), target.rows.date.to_numpy(str)))
    oldest = order[:OLDEST]
    vals = {}
    for name in SINGLE + ["ensemble"]:
        res = assess(target.z[name], target, reference.z[name], reference, {PRIMARY_M: [oldest]}, labelled=False)
        d = res["draws"][PRIMARY_M][0]
        vals[name] = {"referral_pct": 100 * d[0], "R": 100 * (d[1] - d[4]), "dspec": 100 * (d[2] - d[5])}
    return {"single": {k: float(np.mean([vals[n][k] for n in SINGLE])) for k in vals["ensemble"]}, "ensemble": vals["ensemble"],
            "oldest_dates": [str(target.rows.date.iloc[oldest[0]]), str(target.rows.date.iloc[oldest[-1]])]}


def group_report(target, reference, t_ens, groups, minimum_af):
    """Frozen and oracle policies inside groups, using the parameters estimated for the whole source."""
    out = {}
    for label, mask in groups.items():
        b = mask & target.in_b
        af_count = int((b & target.af).sum())
        entry = {"records_a": int(mask.sum()), "af_b": af_count}
        if af_count < minimum_af:
            entry["reported"] = False
            out[label] = entry
            continue
        entry["reported"] = True
        per = {}
        for name in SINGLE + ["ensemble"]:
            z = target.z[name]
            t = decision_threshold(reference.z[name], reference.af, reference.units)
            tau = weighted_quantile(np.abs(reference.z[name] - t), REFERRAL)
            t_o = decision_threshold(z[target.in_b], target.af[target.in_b])
            tau_o = weighted_quantile(np.abs(z - t_o), REFERRAL)
            accepted, accepted_o = np.abs(z - t) >= tau, np.abs(z - t_o) >= tau_o
            af_acc, af_acc_o = b & target.af & accepted, b & target.af & accepted_o
            per[name] = {"G": 100 * (1 - accepted[mask].mean() - REFERRAL),
                         "fnr_frozen": 100 * (af_acc & (z <= t)).sum() / af_acc.sum() if af_acc.sum() >= minimum_af else np.nan,
                         "fnr_oracle": 100 * (af_acc_o & (z <= t_o)).sum() / af_acc_o.sum() if af_acc_o.sum() >= minimum_af else np.nan}
        p_ens = sigmoid(target.z["ensemble"][b] / t_ens)
        entry["single"] = {k: float(np.nanmean([per[n][k] for n in SINGLE])) for k in ("G", "fnr_frozen", "fnr_oracle")}
        entry["ensemble"] = {k: float(per["ensemble"][k]) for k in ("G", "fnr_frozen", "fnr_oracle")}
        entry["ensemble"]["calibration_in_the_large_pct"] = float(100 * (p_ens.mean() - target.af[b].mean()))
        out[label] = entry
    return out


def secondary(arch, fold, target, reference, n_draws):
    rows = target.rows
    t_ens = temperature(reference.z["ensemble"], reference.af.astype(float))
    draws = make_draws(target.clusters, target.unit, (PRIMARY_M,), n_draws)
    out = {"t_at_90pct_sensitivity": seed_and_ensemble(target, reference, draws, rule="sensitivity")}
    if target.unit in ("ptb-xl", "sph"):
        out["exchangeability_oldest_500"] = exchangeability(target, reference)
    variants = {}
    base = rows.in_a.to_numpy(bool) & ~rows.discordant.to_numpy(bool)
    af, afl, sinus = target.af, rows.afl.to_numpy(bool), rows.sinus.to_numpy(bool)
    variants["af_with_sinus_kept"] = target.variant(base & ~(afl & ~af), af)
    if target.unit in ("ptb-xl", "chapman", "sph"):
        variants["afl_as_negative"] = target.variant(base & ~(af & sinus), af)
    for label, variant in variants.items():
        variant_draws = make_draws(variant.clusters, target.unit, (PRIMARY_M,), n_draws)
        out[label] = seed_and_ensemble(variant, reference, variant_draws)
        out[label]["records_b"], out[label]["af_b"] = int(variant.in_b.sum()), int((variant.in_b & variant.af).sum())
    if target.unit == "sph":
        keep = np.flatnonzero(rows.samples.to_numpy() == 5000)
        ten = target.take(keep, pd.factorize(target.codes[keep])[0])
        out["sph_10s_only"] = seed_and_ensemble(ten, reference, make_draws(ten.clusters, "sph-10s", (PRIMARY_M,), n_draws))
        out["sph_10s_only"]["records_b"], out["sph_10s_only"]["af_b"] = int(ten.in_b.sum()), int((ten.in_b & ten.af).sum())
    sex = rows.sex.to_numpy(str)
    age = rows.age.to_numpy(float)
    groups = {"sex_F": sex == "F", "sex_M": sex == "M", f"age_lt_{AGE_CUT}": age < AGE_CUT, f"age_ge_{AGE_CUT}": age >= AGE_CUT}
    out["subgroups"] = group_report(target, reference, t_ens, groups, MIN_SUBGROUP_AF)
    out["subgroups"]["age_missing_records"] = int(np.isnan(age).sum())
    if target.unit == "ptb-xl":
        sites = {f"site_{v}": rows.site.to_numpy(str) == v for v in pd.unique(rows.site) if v not in ("", "nan")}
        devices = {f"device_{v}": rows.device.to_numpy(str) == v for v in pd.unique(rows.device) if v not in ("", "nan")}
        out["ptbxl_sites_devices"] = group_report(target, reference, t_ens, {**sites, **devices}, MIN_SITE_AF)
    return out


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if k != "res"}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, np.integer):
        return int(x)
    return x


def main(store, work, out_path, n_boot=BOOTSTRAP, n_draws=DRAWS, arches=None, log=print):
    manifest = load_manifest(store)
    report = {"constants": {"referral": REFERRAL, "specificity": SPECIFICITY, "sensitivity_rule": SENSITIVITY, "m_values": M_VALUES,
                            "primary_m": PRIMARY_M, "draws": n_draws, "bootstrap": n_boot, "bootstrap_draws": BOOTSTRAP_DRAWS,
                            "margin_points": MARGIN, "t_critical": T_CRITICAL, "seed": SEED}, "results": {}}
    for arch, folds in ARM_FOLDS.items():
        if arches and arch not in arches:
            continue
        for fold in folds:
            reference, targets, internal, prevalence = load_fold(manifest, work, arch, fold)
            internal_rows = manifest[fold_masks(manifest, fold)["internal_test"]]
            for unit, target in targets.items():
                res, _ = primary(arch, fold, target, reference, prevalence, n_boot, n_draws, log)
                res["secondary"] = secondary(arch, fold, target, reference, n_draws)
                res["fold"] = fold
                report["results"].setdefault(arch, {})[unit] = res
            report["results"][arch].setdefault("internal_G", {})[fold] = internal_gap(reference, internal, internal_rows)
            log(f"{arch}/{fold}: done")
    pathlib.Path(out_path).write_text(json.dumps(jsonable(report), indent=1))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("store")
    parser.add_argument("work")
    parser.add_argument("out")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--arch", action="append")
    args = parser.parse_args()
    main(pathlib.Path(args.store), pathlib.Path(args.work), args.out, args.bootstrap, args.draws, args.arch,
         log=lambda msg: print(time.strftime("%H:%M:%S"), msg, flush=True))
