"""Tests of baselines and labelled-policy calibration on synthetic data only.

Usage: python tests/test_phase5_supplement.py
"""
import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "scripts"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import phase5_supplement as sup  # noqa: E402
import test_phase5  # noqa: E402
from phase3_signal import WINDOW  # noqa: E402


def regular_ecg(rate=70, jitter=0.0, seed=0):
    import neurokit2 as nk
    return nk.ecg_simulate(duration=7, sampling_rate=400, heart_rate=rate, heart_rate_std=jitter, random_state=seed)[:WINDOW]


class Firth(unittest.TestCase):
    def test_close_to_maximum_likelihood_in_large_samples(self):
        rng = np.random.default_rng(0)
        z = rng.normal(0, 1, 20000)
        y = (rng.random(20000) < sup.sigmoid(0.5 + 1.5 * z)).astype(float)
        a, b = sup.firth_logistic(np.column_stack([np.ones_like(z), z]), y, np.zeros_like(z))
        self.assertAlmostEqual(a, 0.5, delta=0.06)
        self.assertAlmostEqual(b, 1.5, delta=0.08)

    def test_intercept_with_offset_recovers_shift(self):
        rng = np.random.default_rng(1)
        z = rng.normal(-2, 1, 20000)
        y = (rng.random(20000) < sup.sigmoid(z - 0.7)).astype(float)
        (a,) = sup.firth_logistic(np.ones((len(z), 1)), y, z)
        self.assertAlmostEqual(a, -0.7, delta=0.06)

    def test_finite_under_separation(self):
        z = np.array([-2.0, -1.0, 1.0, 2.0])
        y = np.array([0.0, 0.0, 1.0, 1.0])
        beta = sup.firth_logistic(np.column_stack([np.ones(4), z]), y, np.zeros(4))
        self.assertTrue(np.all(np.isfinite(beta)))

    def test_stable_with_extreme_logits(self):
        rng = np.random.default_rng(3)
        y = (rng.random(500) < 0.05).astype(float)
        z = np.where(y > 0, 12.0, -14.0) + rng.normal(0, 0.5, 500)
        for x in (np.ones((500, 1)), np.column_stack([np.ones(500), z])):
            beta = sup.firth_logistic(x, y, z if x.shape[1] == 1 else np.zeros(500))
            self.assertTrue(np.all(np.isfinite(beta)))

    def test_slope_only_with_enough_af(self):
        rng = np.random.default_rng(2)
        z = rng.normal(0, 1, 400)
        _, used = sup.recalibrated(z, (z > 2.5).astype(float), z)
        self.assertFalse(used)
        _, used = sup.recalibrated(z, (z > 0).astype(float), z)
        self.assertTrue(used)


class RR(unittest.TestCase):
    def test_regular_rhythm_has_low_cv(self):
        self.assertLess(sup.rr_cv(regular_ecg()), sup.IRREGULAR_CV)

    def test_flat_signal_fails_detection(self):
        self.assertTrue(np.isnan(sup.rr_cv(np.zeros(WINDOW))))


class Calibration(unittest.TestCase):
    def test_recalibration_removes_a_known_offset(self):
        target = test_phase5.synthetic_target(n=20000, prevalence=0.1)
        z = target.z["m"] * 0.5 + 1.0
        draws = {500: [target.clusters.draw_until(np.random.default_rng(i), 500) for i in range(30)]}
        table = sup.calibration(target, z, draws)
        self.assertGreater(table.citl_before.abs().mean(), 3 * table.citl_after.abs().mean())
        self.assertGreater(table.sbrier_after.mean(), table.sbrier_before.mean())


class EndToEnd(unittest.TestCase):
    def test_full_run_on_synthetic_store(self):
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name)
            test_phase5.build_store(root, per_unit=1200)
            manifest = pd.read_csv(root / "manifest.csv.gz", dtype={"record": str})
            beat = regular_ecg()
            for unit, part in manifest[manifest.in_a].groupby("unit"):
                data = np.tile(beat.astype(np.float32), (len(part), 12, 1))
                data.tofile(root / f"{unit}.f32")
            out = root / "supplement.json"
            sup.main(root, root, out)
            report = json.loads(out.read_text())
        self.assertEqual(set(report["baselines"]), {"ptb-xl", "chapman", "sph", "code-15", "georgia", "cpsc"})
        entry = report["baselines"]["chapman"]
        for key in ("age_sex_auroc", "rr_cv_auroc", "rr_rule_sensitivity_pct", "ensemble_auroc"):
            self.assertIn(key, entry)
        self.assertEqual(set(entry["ensemble_auroc"]), {"resnet", "cnn_bigru"})
        self.assertIn("500", report["calibration"]["resnet"]["sph"]["ensemble"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
