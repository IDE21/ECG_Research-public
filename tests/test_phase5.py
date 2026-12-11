"""Tests of the evaluation code on synthetic scores only. No ECG prediction is read.

Usage: python tests/test_phase5.py
"""
import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "scripts"))
import phase3_splits as splits  # noqa: E402
import phase4_train as train  # noqa: E402
import phase5_evaluate as ev  # noqa: E402


def synthetic_target(n=20000, prevalence=0.05, shift=0.0, scale=1.0, seed=0, unit="u"):
    rng = np.random.default_rng(seed)
    af = rng.random(n) < prevalence
    z = np.where(af, rng.normal(3, 1, n), rng.normal(-3, 1, n)) * scale + shift
    in_b = rng.random(n) > 0.02
    clusters = np.arange(n) // 2
    rows = pd.DataFrame({"unit": unit, "record": [f"r{i}" for i in range(n)], "af": af, "in_b": in_b})
    return ev.Target(unit, rows, {"m": z}, clusters)


def synthetic_reference(n=8000, seed=1):
    rng = np.random.default_rng(seed)
    units = np.where(np.arange(n) < n * 0.7, "a", "b")
    af = rng.random(n) < np.where(units == "a", 0.03, 0.15)
    z = np.where(af, rng.normal(3, 1, n), rng.normal(-3, 1, n)) + np.where(units == "a", 0.0, 0.5)
    rows = pd.DataFrame({"unit": units, "record": [f"t{i}" for i in range(n)], "af": af, "cluster": [f"c{i // 2}" for i in range(n)]})
    return ev.Reference(rows, {"m": z})


class Quantiles(unittest.TestCase):
    def test_weighted_quantile_plain(self):
        v = np.arange(1, 101, dtype=float)
        self.assertEqual(ev.weighted_quantile(v, 0.2), 20.0)
        self.assertEqual(ev.weighted_quantile(v, 0.95), 95.0)

    def test_source_balanced_specificity(self):
        ref = synthetic_reference()
        t = ev.decision_threshold(ref.z["m"], ref.af, ref.units)
        neg = ~ref.af
        spec = [np.mean(ref.z["m"][neg & (ref.units == u)] <= t) for u in ("a", "b")]
        self.assertAlmostEqual(np.mean(spec), 0.95, delta=0.003)
        self.assertGreater(abs(spec[0] - spec[1]), 0.02)

    def test_sensitivity_rule(self):
        ref = synthetic_reference()
        t = ev.decision_threshold(ref.z["m"], ref.af, ref.units, rule="sensitivity")
        sens = [np.mean(ref.z["m"][ref.af & (ref.units == u)] > t) for u in ("a", "b")]
        self.assertAlmostEqual(np.mean(sens), 0.90, delta=0.01)

    def test_referral_on_reference_is_twenty_percent(self):
        ref = synthetic_reference()
        t = ev.decision_threshold(ref.z["m"], ref.af, ref.units)
        c = np.abs(ref.z["m"] - t)
        self.assertAlmostEqual(np.mean(c < ev.weighted_quantile(c, ev.REFERRAL)), 0.20, delta=0.002)


class Counting(unittest.TestCase):
    def brute(self, z, target, t, cut, drawn):
        keep = np.ones(len(z), bool)
        keep[drawn] = False
        c = np.abs(z - t)
        acc = keep & (c >= cut)
        af, neg, missed = acc & target.in_b & target.af, acc & target.in_b & ~target.af, z <= t
        return (1 - acc.sum() / keep.sum(), (af & missed).sum() / af.sum(), (neg & missed).sum() / neg.sum())

    def test_remainder_counts_match_brute_force(self):
        target = synthetic_target()
        z = target.z["m"]
        policy = ev.Policy(z, 0.4, target)
        drawn = target.clusters.draw_until(np.random.default_rng(3), 500)
        cut = ev.weighted_quantile(policy.c[drawn], 0.2)
        self.assertTrue(np.allclose(policy.rates(cut, drawn), self.brute(z, target, 0.4, cut, drawn)))

    def test_labelled_policy_matches_brute_force(self):
        target = synthetic_target(shift=1.0)
        z = target.z["m"]
        drawn = target.clusters.draw_until(np.random.default_rng(4), 500)
        inside = target.in_b[drawn]
        t = ev.decision_threshold(z[drawn][inside], target.af[drawn][inside])
        cut = ev.weighted_quantile(np.abs(z - t)[drawn], 0.2)
        self.assertTrue(np.allclose(ev.labelled_rates(z, target, drawn, "specificity"), self.brute(z, target, t, cut, drawn)))

    def test_draws_take_whole_clusters(self):
        target = synthetic_target()
        drawn = target.clusters.draw_until(np.random.default_rng(5), 501)
        self.assertGreaterEqual(len(drawn), 501)
        self.assertLessEqual(len(drawn), 502)
        self.assertEqual(len(np.unique(drawn)), len(drawn))
        codes = target.codes[drawn]
        self.assertTrue(all((target.codes == c).sum() == (codes == c).sum() for c in np.unique(codes)))

    def test_cluster_bootstrap_keeps_cluster_count(self):
        target = synthetic_target(n=1000)
        index, codes = target.clusters.resample(np.random.default_rng(6))
        self.assertEqual(len(np.unique(codes)), 500)
        self.assertEqual(len(index), 1000)

    def test_stratified_reference_bootstrap(self):
        ref = synthetic_reference()
        new = ref.resample(np.random.default_rng(7))
        for s in np.unique(ref.strata):
            self.assertEqual(len(np.unique(new.codes[new.strata == s])) <= len(np.unique(ref.codes[ref.strata == s])), True)
        self.assertEqual(set(new.units), {"a", "b"})


class Behaviour(unittest.TestCase):
    def draws(self, target, m=500, n=200):
        return {m: [target.clusters.draw_until(np.random.default_rng(i), m) for i in range(n)]}

    def test_no_shift_gives_small_gap_and_regret(self):
        ref = synthetic_reference()
        target = synthetic_target(prevalence=0.067, shift=0.15)
        res = ev.assess(target.z["m"], target, ref.z["m"], ref, self.draws(target), reference_prevalence=0.067)
        self.assertLess(abs(res["G"]), 3)
        reg = ev.regret(res["draws"][500])
        self.assertLess(abs(np.nanmean(reg["R_unlabeled"])), 3)

    def test_unlabeled_repairs_referral_rate(self):
        ref = synthetic_reference()
        target = synthetic_target(scale=0.5)
        res = ev.assess(target.z["m"], target, ref.z["m"], ref, self.draws(target))
        self.assertGreater(abs(res["G"]), 10)
        referral = res["draws"][500][:, 0]
        self.assertAlmostEqual(np.mean(referral), 0.20, delta=0.01)
        half = 1.96 * (0.16 / 500) ** 0.5
        self.assertGreater(np.mean(np.abs(referral - 0.20) <= half + 0.005), 0.9)

    def test_labelled_beats_unlabeled_under_shift_of_location(self):
        ref = synthetic_reference()
        target = synthetic_target(shift=2.0)
        reg = ev.regret(ev.assess(target.z["m"], target, ref.z["m"], ref, self.draws(target, n=100))["draws"][500])
        self.assertGreater(np.nanmean(np.abs(reg["dspec_unlabeled"])), np.nanmean(np.abs(reg["dspec_labelled"])))

    def test_oracle_is_its_own_reference(self):
        target = synthetic_target()
        z = target.z["m"]
        t = ev.decision_threshold(z[target.in_b], target.af[target.in_b])
        self.assertAlmostEqual(np.mean(z[target.in_b & ~target.af] <= t), 0.95, delta=0.002)

    def test_reweighting_is_neutral_at_equal_prevalence(self):
        rng = np.random.default_rng(8)
        af, refer = rng.random(5000) < 0.1, rng.random(5000) < 0.2
        self.assertAlmostEqual(ev.reweighted_referral(refer, af, af.mean()), refer.mean(), places=10)

    def test_temperature_recovers_scale(self):
        rng = np.random.default_rng(9)
        z = rng.normal(0, 2, 20000)
        y = (rng.random(20000) < ev.sigmoid(z)).astype(float)
        self.assertAlmostEqual(ev.temperature(z * 3, y), 3.0, delta=0.15)


class Rules(unittest.TestCase):
    def test_sufficiency(self):
        self.assertEqual(ev.classify_sufficiency([0, 4.9], [-4, 1]), "sufficient")
        self.assertEqual(ev.classify_sufficiency([5.1, 9], [-1, 1]), "not sufficient")
        self.assertEqual(ev.classify_sufficiency([0, 3], [-9, -5.1]), "not sufficient")
        self.assertEqual(ev.classify_sufficiency([3, 7], [-1, 1]), "inconclusive")
        self.assertEqual(ev.classify_sufficiency([0, 3], [-6, -1]), "inconclusive")

    def test_gap(self):
        self.assertEqual(ev.classify_gap([-4, 4]), "within margin")
        self.assertEqual(ev.classify_gap([6, 9]), "outside margin")
        self.assertEqual(ev.classify_gap([-8, -6]), "outside margin")
        self.assertEqual(ev.classify_gap([3, 7]), "inconclusive")

    def test_interval_formula(self):
        seeds, boot = [1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 3.0, 3.0]
        out = ev.combine(seeds, boot, 3.5, [3.0, 3.2, 3.4, 3.6, 3.8], [3.0, 4.0, 3.5])
        v = np.var(boot, ddof=1) + np.var(seeds, ddof=1) / 5
        self.assertAlmostEqual(out["single"]["ci"][1] - 3.0, 2.776 * v ** 0.5)
        loo = np.array([3.0, 3.2, 3.4, 3.6, 3.8])
        v_e = np.var([3.0, 4.0, 3.5], ddof=1) + 4 / 5 * np.sum((loo - loo.mean()) ** 2)
        self.assertAlmostEqual(out["ensemble"]["ci"][1] - 3.5, 2.776 * v_e ** 0.5)


def build_store(root, per_unit=2400):
    rng = np.random.default_rng(0)
    rows = []
    for unit in splits.PRIMARY + splits.EXTERNAL:
        for i in range(per_unit):
            af = rng.random() < 0.08
            rows.append({"unit": unit, "record": f"{unit}{i}", "patient": f"p{i // 2}", "cluster": f"{unit}:{i // 2}", "af": af,
                         "afl": (not af) and rng.random() < 0.01, "sinus": rng.random() < 0.6, "discordant": False, "in_a": True,
                         "index": i, "age": float(rng.integers(20, 90)), "sex": "F" if rng.random() < 0.5 else "M",
                         "date": f"2020-01-{1 + i % 28:02d}", "site": str(i % 3), "device": "d" + str(i % 2), "samples": 5000 if i % 3 else 6000})
    manifest = pd.DataFrame(rows)
    manifest["in_b"] = manifest.in_a & ~(manifest.afl & ~manifest.af) & ~(manifest.af & manifest.sinus & (np.arange(len(manifest)) % 7 == 0))
    manifest["partition"] = splits.assign_partitions(manifest)
    manifest.to_csv(root / "manifest.csv.gz", index=False)
    shift = {"ptb-xl": 0.0, "chapman": 0.8, "sph": -0.5, "code-15": 0.3, "georgia": 1.0, "cpsc": -1.0}
    for arch, folds in train.ARM_FOLDS.items():
        for fold in folds:
            masks = splits.fold_masks(manifest, fold)
            for seed in train.SEEDS:
                out = {}
                for name in train.SAVED_PARTITIONS:
                    part = manifest[masks[name]]
                    noise = np.random.default_rng([seed, len(part)]).normal(0, 1, len(part))
                    out[f"{name}_logit"] = np.where(part.af, 2.5, -2.5) + noise + part.unit.map(shift).to_numpy()
                    out[f"{name}_unit"] = part.unit.to_numpy(str)
                    out[f"{name}_record"] = part.record.to_numpy(str)
                path = root / "predictions" / arch / fold / f"seed{seed}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, **out)


class EndToEnd(unittest.TestCase):
    def test_full_run_on_synthetic_store(self):
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name)
            build_store(root)
            out = root / "results.json"
            ev.main(root, root, out, n_boot=3, n_draws=20, log=lambda *_: None)
            report = json.loads(out.read_text())
        res = report["results"]
        self.assertEqual(set(res["resnet"]) - {"internal_G"}, set(splits.PRIMARY + splits.EXTERNAL))
        self.assertEqual(set(res["cnn_bigru"]) - {"internal_G"}, set(splits.PRIMARY))
        unit = res["resnet"]["chapman"]
        for key in ("Q1_G", "P_R", "P_dspec", "Q4_G_reweighted", "Q4_prevalence_effect", "Q5_scaled_brier", "curves", "secondary"):
            self.assertIn(key, unit)
        self.assertIn(unit["P_R"]["single"]["class"], ("sufficient", "not sufficient", "inconclusive"))
        self.assertIn("exchangeability_oldest_500", res["resnet"]["sph"]["secondary"])
        self.assertIn("sph_10s_only", res["resnet"]["sph"]["secondary"])
        self.assertIn("ptbxl_sites_devices", res["resnet"]["ptb-xl"]["secondary"])
        self.assertNotIn("afl_as_negative", res["resnet"]["code-15"]["secondary"])
        self.assertEqual(unit["curves"]["skipped_m"], [2000])
        self.assertIn("500", unit["curves"])
        self.assertIsNotNone(unit["P_R"]["single"]["estimate"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
