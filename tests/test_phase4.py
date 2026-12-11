"""Tests of the model and training code on random numbers only. No ECG record is read.

Usage: python tests/test_phase4.py
"""
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "scripts"))
import phase3_signal as signal  # noqa: E402
import phase3_splits as splits  # noqa: E402
import phase4_models as models  # noqa: E402
import phase4_train as train  # noqa: E402


class Spy(train.Store):
    """Record which sources are read."""

    def __init__(self, manifest, store_dir):
        super().__init__(manifest, store_dir)
        self.seen = set()

    def read(self, units, indices):
        self.seen |= set(units)
        return super().read(units, indices)


def build(directory, per_unit=24):
    rng = np.random.default_rng(0)
    rows = []
    for unit in splits.PRIMARY + splits.EXTERNAL:
        data = rng.normal(size=(per_unit, 12, signal.WINDOW)).astype(np.float32)
        labels = np.arange(per_unit) % 2 == 0
        data[labels] += 0.8
        data.tofile(directory / f"{unit}.f32")
        for number in range(per_unit):
            rows.append({"unit": unit, "record": f"r{number}", "patient": f"p{number}", "cluster": f"{unit}:{number}",
                         "af": bool(labels[number]), "in_a": True, "in_b": True, "index": number})
    manifest = pd.DataFrame(rows)
    manifest["partition"] = "external"
    primary = manifest.unit.isin(splits.PRIMARY)
    names = np.array(["train", "train", "train", "train", "early_stop", "threshold", "internal_test", "train"], dtype=object)
    manifest.loc[primary, "partition"] = names[manifest[primary].index.to_numpy() % 8]
    return manifest


def part_of(manifest, mask):
    return train.Part(manifest[mask])


class Architectures(unittest.TestCase):
    def test_output_is_one_logit_per_record(self):
        x = torch.randn(3, 12, signal.WINDOW)
        for name, build_model in models.ARCHITECTURES.items():
            model = build_model().eval()
            with torch.no_grad():
                self.assertEqual(model(x).shape, torch.Size([3]), name)

    def test_only_the_two_registered_architectures_exist(self):
        self.assertEqual(set(models.ARCHITECTURES), {"resnet", "cnn_bigru"})

    def test_registered_model_counts(self):
        self.assertEqual(len(train.ARM_FOLDS["resnet"]) * len(train.SEEDS), 25)
        self.assertEqual(len(train.ARM_FOLDS["cnn_bigru"]) * len(train.SEEDS), 20)
        self.assertNotIn(splits.ALL_PRIMARY, train.ARM_FOLDS["cnn_bigru"])

    def test_registered_settings(self):
        self.assertEqual((train.BATCH, train.LEARNING_RATE, train.LR_FACTOR, train.LR_PATIENCE, train.STOP_PATIENCE, train.MAX_EPOCHS),
                         (64, 1e-3, 0.1, 3, 7, 40))
        self.assertEqual(train.SEEDS, (1, 2, 3, 4, 5))


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.directory = pathlib.Path(cls.temporary.name)
        cls.manifest = build(cls.directory)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def masks(self, fold="sph"):
        return splits.fold_masks(self.manifest, fold)

    def test_loss_matches_torch_within_each_source(self):
        logits = np.array([2.0, -1.0, 0.5, 3.0, -2.0, -0.5])
        table = pd.DataFrame({"unit": ["a", "a", "a", "b", "b", "b"], "index": range(6), "record": list("uvwxyz"),
                              "af": [True, False, True, False, False, True]})
        part = train.Part(table)
        criterion = nn.BCEWithLogitsLoss()
        expected = np.mean([float(criterion(torch.tensor(logits[i:i + 3]), torch.tensor(part.labels[i:i + 3], dtype=torch.float64))) for i in (0, 3)])
        self.assertAlmostEqual(train.source_averaged_loss(logits, part), expected, places=6)

    def test_extreme_logits_do_not_overflow(self):
        table = pd.DataFrame({"unit": ["a", "a"], "index": [0, 1], "record": ["x", "y"], "af": [True, False]})
        self.assertLess(train.source_averaged_loss(np.array([500.0, -500.0]), train.Part(table)), 1e-6)

    def test_store_returns_requested_records_in_order(self):
        store = train.Store(self.manifest, self.directory)
        units = np.array(["sph", "chapman", "sph"], dtype=object)
        out = store.read(units, np.array([5, 2, 1]))
        self.assertTrue(np.array_equal(out[0], store.arrays["sph"][5]))
        self.assertTrue(np.array_equal(out[1], store.arrays["chapman"][2]))
        self.assertTrue(np.array_equal(out[2], store.arrays["sph"][1]))

    def test_fitting_never_reads_held_out_or_external_sources(self):
        masks = self.masks("sph")
        spy = Spy(self.manifest, self.directory)
        train.fit("resnet", 1, spy, part_of(self.manifest, masks["train"]), part_of(self.manifest, masks["early_stop"]), "cpu", max_epochs=1)
        self.assertTrue(spy.seen)
        self.assertFalse(spy.seen & {"sph", "georgia", "cpsc"})

    def test_learning_reduces_loss(self):
        masks = self.masks("sph")
        _, history, _ = train.fit("resnet", 1, train.Store(self.manifest, self.directory), part_of(self.manifest, masks["train"]),
                                  part_of(self.manifest, masks["early_stop"]), "cpu", max_epochs=4)
        self.assertLess(history[-1]["train_loss"], history[0]["train_loss"])

    def test_same_seed_repeats_on_cpu(self):
        masks = self.masks("code-15")
        store = train.Store(self.manifest, self.directory)
        results = []
        for _ in range(2):
            model, _, _ = train.fit("cnn_bigru", 3, store, part_of(self.manifest, masks["train"]), part_of(self.manifest, masks["early_stop"]), "cpu", max_epochs=1)
            results.append(train.logits_of(model, store, part_of(self.manifest, masks["threshold"]), "cpu"))
        self.assertTrue(np.allclose(results[0], results[1], atol=1e-4))

    def test_stops_after_patience_and_restores_best(self):
        masks = self.masks("sph")
        losses = iter([1.0, 0.5] + [0.9] * 30)
        with mock.patch.object(train, "source_averaged_loss", lambda *_: next(losses)):
            _, history, best = train.fit("resnet", 1, train.Store(self.manifest, self.directory), part_of(self.manifest, masks["train"]),
                                         part_of(self.manifest, masks["early_stop"]), "cpu", max_epochs=40)
        self.assertEqual(best, 1)
        self.assertEqual(len(history), 1 + train.STOP_PATIENCE + 1)

    def test_run_saves_every_partition_and_resumes(self):
        with tempfile.TemporaryDirectory() as work_name, mock.patch.object(train, "device_name", lambda: "cpu"), mock.patch.object(train, "MAX_EPOCHS", 1):
            work = pathlib.Path(work_name)
            store = train.Store(self.manifest, self.directory)
            fit = train.fit
            with mock.patch.object(train, "fit", lambda *a, **k: fit(*a, **{**k, "max_epochs": 1})) as patched:
                train.run_one("resnet", "chapman", 1, self.manifest, store, work)
                self.assertTrue(patched)
            saved = np.load(work / "predictions/resnet/chapman/seed1.npz")
            masks = self.masks("chapman")
            for name in train.SAVED_PARTITIONS:
                self.assertEqual(len(saved[f"{name}_logit"]), int(masks[name].sum()))
            self.assertEqual(set(saved["target_a_unit"]), {"chapman"})
            self.assertTrue((work / "models/resnet/chapman/seed1.pt").exists())
            with mock.patch.object(train, "fit", side_effect=AssertionError("retrained")):
                train.run_one("resnet", "chapman", 1, self.manifest, store, work)


if __name__ == "__main__":
    unittest.main(verbosity=1)
