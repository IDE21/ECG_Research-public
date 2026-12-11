"""Train the pre-specified models on the frozen partitions and save logits. All settings are constants; there is no search.

A completed model is never retrained, so an interrupted run resumes from the next unfinished model.
Weights go to <work_dir>/models and logits to <work_dir>/predictions, both kept out of the repository.

Usage: python scripts/phase4_train.py <store_dir> <work_dir> --run <arch|all> <fold|all> <seed|all>
"""
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from phase3_signal import WINDOW  # noqa: E402
from phase3_splits import FOLDS, PRIMARY, fold_masks  # noqa: E402
from phase4_models import ARCHITECTURES  # noqa: E402

SEEDS = (1, 2, 3, 4, 5)
BATCH = 64
EVAL_BATCH = 256
LEARNING_RATE = 1e-3
LR_FACTOR = 0.1
LR_PATIENCE = 3
STOP_PATIENCE = 7
MAX_EPOCHS = 40
ARM_FOLDS = {"resnet": FOLDS, "cnn_bigru": PRIMARY}
SAVED_PARTITIONS = ("early_stop", "threshold", "internal_test", "target_a")


def device_name():
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Store:
    """Read batches of records from the per-source arrays."""

    def __init__(self, manifest, store_dir):
        counts = manifest[manifest.in_a].groupby("unit").size()
        self.arrays = {unit: np.memmap(store_dir / f"{unit}.f32", dtype=np.float32, mode="r", shape=(int(n), 12, WINDOW))
                       for unit, n in counts.items()}

    def read(self, units, indices):
        out = np.empty((len(units), 12, WINDOW), dtype=np.float32)
        for unit in np.unique(units):
            where = np.flatnonzero(units == unit)
            order = np.argsort(indices[where])
            out[where[order]] = self.arrays[unit][indices[where][order]]
        return out


class Part:
    """One set of records: source names, array positions and labels."""

    def __init__(self, table):
        self.units = table.unit.to_numpy(dtype=object)
        self.indices = table["index"].to_numpy()
        self.labels = table.af.to_numpy(dtype=np.float32)
        self.keys = table.record.to_numpy(dtype=object)

    def __len__(self):
        return len(self.indices)


def batches(part, size, order=None):
    positions = np.arange(len(part)) if order is None else order
    for start in range(0, len(part), size):
        yield positions[start:start + size]


def logits_of(model, store, part, device):
    model.eval()
    out = np.empty(len(part), dtype=np.float32)
    with torch.no_grad():
        for chosen in batches(part, EVAL_BATCH):
            x = torch.from_numpy(store.read(part.units[chosen], part.indices[chosen])).to(device)
            out[chosen] = model(x).float().cpu().numpy()
    return out


def source_averaged_loss(logits, part):
    """Binary cross-entropy averaged within each source, then across sources."""
    negative_term = np.logaddexp(0, logits)
    per_record = part.labels * (negative_term - logits) + (1 - part.labels) * negative_term
    return float(np.mean([per_record[part.units == unit].mean() for unit in np.unique(part.units)]))


def fit(arch, seed, store, train, early_stop, device, max_epochs=MAX_EPOCHS, log=None):
    """Train one model using only the training and early-stopping partitions, and return it with its history."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ARCHITECTURES[arch]().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE)
    criterion = nn.BCEWithLogitsLoss()
    best_loss, best_epoch, best_state, history = float("inf"), -1, None, []
    for epoch in range(max_epochs):
        started = time.perf_counter()
        model.train()
        total, used = 0.0, 0
        for chosen in batches(train, BATCH, rng.permutation(len(train))):
            if len(chosen) < 2:  # batch normalisation cannot use a single record
                continue
            x = torch.from_numpy(store.read(train.units[chosen], train.indices[chosen])).to(device)
            y = torch.from_numpy(train.labels[chosen]).to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(chosen)
            used += len(chosen)
        val = source_averaged_loss(logits_of(model, store, early_stop, device).astype(np.float64), early_stop)
        scheduler.step(val)
        history.append({"epoch": epoch, "train_loss": total / used, "early_stop_loss": val,
                        "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.perf_counter() - started, 1)})
        if log:
            log(history[-1])
        if val < best_loss:
            best_loss, best_epoch = val, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= STOP_PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, history, best_epoch


def run_one(arch, fold, seed, manifest, store, work):
    """Train and predict one model unless it has already been completed."""
    tag = f"{arch}/{fold}/seed{seed}"
    done = work / "predictions" / arch / fold / f"seed{seed}.npz"
    if done.exists():
        print("skip", tag, flush=True)
        return
    masks = fold_masks(manifest, fold)
    parts = {name: Part(manifest[masks[name]]) for name in ("train", *SAVED_PARTITIONS)}
    device = device_name()
    print("train", tag, device, len(parts["train"]), flush=True)
    model, history, best_epoch = fit(arch, seed, store, parts["train"], parts["early_stop"], device,
                                     log=lambda row: print(tag, json.dumps(row), flush=True))
    saved = {}
    for name in SAVED_PARTITIONS:
        saved[f"{name}_logit"] = logits_of(model, store, parts[name], device)
        saved[f"{name}_unit"] = parts[name].units.astype(str)
        saved[f"{name}_record"] = parts[name].keys.astype(str)
    weights = work / "models" / arch / fold / f"seed{seed}.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    done.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights)
    weights.with_suffix(".json").write_text(json.dumps({"best_epoch": best_epoch, "device": device, "torch": torch.__version__, "history": history}))
    temporary = done.with_suffix(".partial.npz")
    np.savez(temporary, **saved)
    temporary.replace(done)


def expand(value, options):
    return [value] if value != "all" else list(options)


def main(store_dir, work, arch, fold, seed):
    manifest = pd.read_csv(store_dir / "manifest.csv.gz", dtype={"record": str, "patient": str, "partition": str, "cluster": str},
                           keep_default_na=False, na_values={"age": [""], "sd_mv": [""], "max_abs": [""], "einthoven": [""], "goldberger": [""]})
    store = Store(manifest, store_dir)
    for name in expand(arch, ARCHITECTURES):
        for chosen in expand(fold, ARM_FOLDS[name]):
            if chosen not in ARM_FOLDS[name]:
                raise ValueError(f"{chosen} is not a registered fold for {name}")
            for number in expand(seed, SEEDS):
                run_one(name, chosen, int(number), manifest, store, work)


if __name__ == "__main__":
    if len(sys.argv) != 7 or sys.argv[3] != "--run":
        sys.exit("Usage: phase4_train.py <store_dir> <work_dir> --run <arch|all> <fold|all> <seed|all>")
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[4], sys.argv[5], sys.argv[6])
