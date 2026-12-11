"""Patient-level partitions, leave-one-source-out folds, and the leakage checks that guard them."""
import hashlib
import zlib

import numpy as np
import pandas as pd

PRIMARY = ("ptb-xl", "chapman", "sph", "code-15")
EXTERNAL = ("georgia", "cpsc")
ALL_PRIMARY = "all-primary"
FOLDS = PRIMARY + (ALL_PRIMARY,)
SEED = 20261109
PARTITIONS = ("train", "early_stop", "threshold", "internal_test")
FRACTIONS = (0.70, 0.10, 0.10, 0.10)
DEVELOPMENT = PARTITIONS


def merge_clusters(manifest, duplicate_groups):
    """Join patients linked by a confirmed duplicate, so that one patient's records cannot be separated."""
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    patient_of = dict(zip(zip(manifest.unit, manifest.record), zip(manifest.unit, manifest.patient)))
    for node in patient_of.values():
        find(node)
    for group in duplicate_groups:
        nodes = [patient_of[key] for key in sorted(group) if key in patient_of]
        for other in nodes[1:]:
            parent[find(other)] = find(nodes[0])
    numbers = {root: index for index, root in enumerate(sorted({find(node) for node in patient_of.values()}))}
    return pd.Series([f"{unit}:{numbers[find((unit, patient))]}" for unit, patient in zip(manifest.unit, manifest.patient)],
                     index=manifest.index, dtype=object)


def assign_partitions(manifest):
    """Assign each cluster to one partition, stratified by source and by whether the cluster has an AF record."""
    result = pd.Series("excluded", index=manifest.index, dtype=object)
    result[manifest.in_a & manifest.unit.isin(EXTERNAL)] = "external"
    usable = manifest[manifest.in_a & manifest.unit.isin(PRIMARY)]
    has_af = (usable.af & usable.in_b).groupby(usable.cluster).any()
    unit_of = usable.groupby("cluster").unit.first()
    table = pd.DataFrame({"unit": unit_of, "af": has_af})
    chosen = {}
    for (unit, af), part in table.groupby(["unit", "af"]):
        clusters = np.array(sorted(part.index), dtype=object)
        rng = np.random.default_rng([SEED, zlib.crc32(unit.encode()), int(af)])
        clusters = clusters[rng.permutation(len(clusters))]
        edges = np.rint(np.cumsum(FRACTIONS) * len(clusters)).astype(int)
        start = 0
        for name, stop in zip(PARTITIONS, edges):
            chosen.update(dict.fromkeys(clusters[start:stop], name))
            start = stop
    result.loc[usable.index] = usable.cluster.map(chosen).astype(object)
    return result


def fold_masks(manifest, held_out):
    """Return boolean masks for one fold. Development partitions hold final-cohort records of training sources only."""
    if held_out not in FOLDS:
        raise ValueError(f"unknown fold {held_out}")
    sources = [u for u in PRIMARY if u != held_out]
    targets = EXTERNAL if held_out == ALL_PRIMARY else (held_out,)
    development = manifest.unit.isin(sources) & manifest.in_b
    masks = {name: development & (manifest.partition == name) for name in PARTITIONS}
    in_target = manifest.unit.isin(targets)
    masks["target_a"] = in_target & manifest.in_a
    masks["target_b"] = in_target & manifest.in_b
    return masks


def partition_hash(manifest):
    """Return a hash of the record-to-partition assignment that does not depend on row order."""
    ordered = manifest.sort_values(["unit", "record"])
    text = "\n".join(f"{u},{r},{p}" for u, r, p in zip(ordered.unit, ordered.record, ordered.partition))
    return hashlib.sha256(text.encode()).hexdigest()


def find_leakage(manifest, duplicate_groups):
    """Return a list of problems. An empty list means none of the checked forms of leakage is present."""
    problems = []
    used = manifest[manifest.in_a]
    if not used[used.unit.isin(EXTERNAL)].partition.eq("external").all():
        problems.append("external source record outside the external partition")
    if not used[used.unit.isin(PRIMARY)].partition.isin(PARTITIONS).all():
        problems.append("primary source record without a development partition")
    if manifest[~manifest.in_a].partition.ne("excluded").any():
        problems.append("record outside A_s has a partition")
    if (manifest.in_b & ~manifest.in_a).any():
        problems.append("record in B_s but not in A_s")
    for column in ("cluster", "patient"):
        keys = [used[column]] if column == "cluster" else [used.unit, used[column]]
        spread = used.groupby(keys).partition.nunique()
        if (spread > 1).any():
            problems.append(f"{int((spread > 1).sum())} {column} values span several partitions")
    if (used.groupby("cluster").unit.nunique() > 1).any():
        problems.append("cluster spans several sources")
    partition_of = dict(zip(zip(used.unit, used.record), used.partition))
    split_groups = sum(len({partition_of[k] for k in group if k in partition_of}) > 1 for group in duplicate_groups)
    if split_groups:
        problems.append(f"{split_groups} duplicate groups span several partitions")
    for fold in FOLDS:
        masks = fold_masks(manifest, fold)
        held = set(EXTERNAL) if fold == ALL_PRIMARY else {fold}
        total = sum(masks[name].astype(int) for name in PARTITIONS)
        if (total > 1).any():
            problems.append(f"{fold}: record in more than one development partition")
        for name in PARTITIONS:
            chosen = manifest[masks[name]]
            if chosen.unit.isin(held | set(EXTERNAL)).any():
                problems.append(f"{fold}: held-out or external record in {name}")
            if not chosen.in_b.all():
                problems.append(f"{fold}: record outside B_s in {name}")
        if (total.astype(bool) & masks["target_a"]).any():
            problems.append(f"{fold}: target record also in development")
    return problems
