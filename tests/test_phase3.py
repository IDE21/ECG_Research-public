"""Unit tests on synthetic data. Each leakage test plants one fault and requires the check to report it.

Usage: python tests/test_phase3.py
"""
import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "scripts"))
import phase3_signal as signal  # noqa: E402
import phase3_splits as splits  # noqa: E402


def sine(freq, fs, seconds, amplitude=1.0, leads=12):
    time = np.arange(int(fs * seconds)) / fs
    return np.tile(amplitude * np.sin(2 * np.pi * freq * time), (leads, 1))


def band_noise(fs, seconds, seed=0):
    return np.random.default_rng(seed).normal(size=(12, int(fs * seconds)))


class SignalChain(unittest.TestCase):
    def test_shape_for_every_rate_and_length(self):
        for fs, seconds in ((500, 7), (500, 10), (500, 56), (400, 7), (400, 10.24)):
            out, _ = signal.transform(band_noise(fs, seconds), fs)
            self.assertEqual(out.shape, (12, 2800))
            self.assertEqual(out.dtype, np.float32)

    def test_record_is_normalised_with_one_scale(self):
        noise = band_noise(500, 10)
        noise[0] *= 5
        out, scale = signal.transform(noise, 500)
        self.assertAlmostEqual(float(out.std()), 1.0, places=3)
        self.assertGreater(float(out[0].std()), 2 * float(out[1].std()))
        self.assertGreater(scale, 0)

    def test_amplitude_scale_does_not_change_output(self):
        noise = band_noise(500, 10)
        first, scale_a = signal.transform(noise, 500)
        second, scale_b = signal.transform(noise * 1000, 500)
        self.assertLess(float(np.abs(first - second).max()), 1e-3)
        self.assertAlmostEqual(scale_b / scale_a, 1000, places=3)

    def gain(self, freq):
        probe = sine(freq, 400, 7)
        return signal.scipy.signal.sosfiltfilt(signal.SOS, probe, axis=1)[:, 700:2100].std() / probe.std()

    def test_passband_and_stopbands(self):
        self.assertGreater(self.gain(6), 0.95)
        self.assertGreater(self.gain(15), 0.95)
        self.assertLess(self.gain(0.1), 0.05)
        self.assertLess(self.gain(50), 0.25)
        self.assertLess(self.gain(60), 0.10)

    def test_resampling_keeps_frequency(self):
        out, _ = signal.transform(sine(10, 500, 10), 500)
        spectrum = np.abs(np.fft.rfft(out[0]))
        self.assertAlmostEqual(float(np.fft.rfftfreq(2800, 1 / 400)[spectrum.argmax()]), 10, delta=0.2)

    def test_central_window_is_centred(self):
        record = np.arange(5000, dtype=float)[None, :]
        window = signal.central(record, 3500)
        self.assertEqual(window[0, 0], 750)
        self.assertEqual(window.shape[1], 3500)

    def test_flat_lead_rules(self):
        record = band_noise(500, 10)
        self.assertFalse(signal.has_flat_lead(record, 500))
        record[3] = 0.37
        self.assertTrue(signal.has_flat_lead(record, 500))
        self.assertTrue(signal.has_flat_lead(record.astype(np.float16), 500))

    def test_flat_outside_central_window_is_kept(self):
        record = band_noise(500, 10)
        record[3, :500] = 0
        self.assertFalse(signal.has_flat_lead(record, 500))

    def test_short_rule(self):
        self.assertTrue(signal.is_short(3499, 500))
        self.assertFalse(signal.is_short(3500, 500))
        self.assertFalse(signal.is_short(2800, 400))

    def test_limb_lead_order_check(self):
        record = band_noise(500, 10)
        record[2] = record[1] - record[0]
        record[3] = -(record[0] + record[1]) / 2
        first, second = signal.limb_lead_residuals(record, 500)
        self.assertLess(max(first, second), 1e-9)
        swapped = record[[1, 0, *range(2, 12)]]
        self.assertGreater(signal.limb_lead_residuals(swapped, 500)[0], 0.5)


def toy_manifest():
    rows = []
    for unit in splits.PRIMARY + splits.EXTERNAL:
        for number in range(2000):
            patient = f"p{number // 2}"
            rows.append({"unit": unit, "record": f"r{number}", "patient": patient, "af": number % 20 < 2,
                         "in_a": number % 97 != 0, "in_b": number % 97 != 0 and number % 31 != 0})
    manifest = pd.DataFrame(rows)
    manifest["cluster"] = splits.merge_clusters(manifest, [])
    manifest["partition"] = splits.assign_partitions(manifest)
    return manifest


class Partitions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = toy_manifest()

    def fresh(self):
        return self.manifest.copy()

    def test_clean_manifest_has_no_problems(self):
        self.assertEqual(splits.find_leakage(self.fresh(), []), [])

    def test_fractions(self):
        table = self.manifest[self.manifest.unit == "sph"].partition.value_counts(normalize=True)
        self.assertAlmostEqual(table["train"], 0.70, delta=0.02)
        for name in ("early_stop", "threshold", "internal_test"):
            self.assertAlmostEqual(table[name], 0.10, delta=0.02)

    def test_deterministic_and_order_free(self):
        shuffled = self.fresh().sample(frac=1, random_state=3)
        shuffled["cluster"] = splits.merge_clusters(shuffled, [])
        shuffled["partition"] = splits.assign_partitions(shuffled)
        self.assertEqual(splits.partition_hash(shuffled), splits.partition_hash(self.manifest))

    def test_transitive_merge_keeps_a_patient_together(self):
        table = pd.DataFrame({"unit": ["x"] * 4, "record": list("abcd"), "patient": ["p1", "p1", "p2", "p3"]})
        clusters = splits.merge_clusters(table, [{("x", "b"), ("x", "c")}])
        self.assertEqual(clusters[0], clusters[2])
        self.assertNotEqual(clusters[0], clusters[3])

    def test_detects_patient_in_two_partitions(self):
        bad = self.fresh()
        used = bad[bad.unit.eq("sph") & bad.in_a]
        cluster = used.cluster[used.groupby("cluster").record.transform("size") == 2].iloc[0]
        rows = used.index[used.cluster == cluster]
        bad.loc[rows[0], "partition"] = "train"
        bad.loc[rows[1], "partition"] = "internal_test"
        self.assertTrue(splits.find_leakage(bad, []))

    def test_detects_split_duplicate_group(self):
        bad = self.fresh()
        one = bad[bad.unit.eq("ptb-xl") & bad.partition.eq("train")].iloc[0]
        two = bad[bad.unit.eq("ptb-xl") & bad.partition.eq("threshold")].iloc[0]
        problems = splits.find_leakage(bad, [{("ptb-xl", one.record), ("ptb-xl", two.record)}])
        self.assertTrue(any("duplicate" in item for item in problems))

    def test_detects_external_record_in_development(self):
        bad = self.fresh()
        bad.loc[bad[bad.unit.eq("georgia") & bad.in_a].index[0], "partition"] = "train"
        self.assertTrue(any("external" in item for item in splits.find_leakage(bad, [])))

    def test_detects_record_outside_a_with_partition(self):
        bad = self.fresh()
        bad.loc[bad[~bad.in_a].index[0], "partition"] = "train"
        self.assertTrue(any("outside A_s" in item for item in splits.find_leakage(bad, [])))

    def test_fold_excludes_held_out_source(self):
        for fold in splits.PRIMARY:
            masks = splits.fold_masks(self.manifest, fold)
            for name in splits.PARTITIONS:
                self.assertFalse(self.manifest[masks[name]].unit.isin((fold,) + splits.EXTERNAL).any())
            self.assertTrue(self.manifest[masks["target_a"]].unit.eq(fold).all())

    def test_all_primary_fold_targets_external_only(self):
        masks = splits.fold_masks(self.manifest, splits.ALL_PRIMARY)
        self.assertEqual(set(self.manifest[masks["train"]].unit), set(splits.PRIMARY))
        self.assertEqual(set(self.manifest[masks["target_a"]].unit), set(splits.EXTERNAL))

    def test_development_uses_final_cohort_only(self):
        masks = splits.fold_masks(self.manifest, "sph")
        self.assertTrue(self.manifest[masks["train"]].in_b.all())
        self.assertGreater(int((self.manifest[masks["target_a"]].in_b == False).sum()), 0)  # noqa: E712

    def test_unknown_fold_is_refused(self):
        with self.assertRaises(ValueError):
            splits.fold_masks(self.manifest, "ningbo")


if __name__ == "__main__":
    unittest.main(verbosity=1)
