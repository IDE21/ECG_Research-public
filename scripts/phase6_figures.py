"""Draw the four manuscript figures from the result files and saved predictions. No estimate is recomputed;
Figure 4 (post hoc, descriptive) computes score histograms and the share of negatives above t, written to audit/phase6_figure4.json.

Usage: python scripts/phase6_figures.py <store_dir> <work_dir> <audit_dir> <out_dir>
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from phase5_evaluate import decision_threshold, load_fold, load_manifest  # noqa: E402

UNITS = ("ptb-xl", "chapman", "sph", "code-15", "georgia", "cpsc")
EXTERNAL = ("georgia", "cpsc")
NAMES = {"ptb-xl": "PTB-XL", "chapman": "Chapman-Shaoxing", "sph": "SPH", "code-15": "CODE-15%", "georgia": "Georgia*", "cpsc": "CPSC 2018*"}
COLORS = {"resnet": "#0072B2", "cnn_bigru": "#D55E00", "unlabeled": "#0072B2", "labelled": "#009E73", "frozen": "#555555"}
MARGIN = 5.0
XLIM4 = (-8.0, 4.0)
plt.rcParams.update({"font.size": 9, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def figure1(results, out):
    """Primary estimand with margins: R_s and ΔSpec_s per source, both architectures, seed mean."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    y_of = {u: len(UNITS) - 1 - i for i, u in enumerate(UNITS)}
    offset = {"resnet": 0.15, "cnn_bigru": -0.15}
    for ax, key, xlabel, side, span in ((axes[0], "P_R", r"$R_s$ (percentage points)", 1, (-6, 7)),
                                        (axes[1], "P_dspec", r"$\Delta\mathrm{Spec}_s$ (percentage points)", -1, (-13, 6))):
        for arch in ("resnet", "cnn_bigru"):
            for u in UNITS:
                if u not in results[arch]:
                    continue
                e = results[arch][u][key]["single"]
                ax.errorbar(e["estimate"], y_of[u] + offset[arch], xerr=[[e["estimate"] - e["ci"][0]], [e["ci"][1] - e["estimate"]]],
                            fmt="o" if arch == "resnet" else "s", color=COLORS[arch], ms=4, capsize=2, lw=1)
        edge = side * MARGIN
        ax.axvline(edge, color="black", ls="--", lw=0.8)
        ax.axvline(0, color="grey", lw=0.5)
        ax.set_xlim(*span)
        ax.axvspan(edge, span[1] if side > 0 else span[0], facecolor="none", edgecolor="#999999", hatch="///", lw=0)
        ax.axhline(len(EXTERNAL) - 0.5, color="grey", lw=0.5, ls=":")
        ax.set_xlabel(xlabel)
    axes[0].set_yticks([y_of[u] for u in UNITS])
    axes[0].set_yticklabels([NAMES[u] for u in UNITS])
    handles = [plt.Line2D([], [], marker=m, color=COLORS[a], ls="", label=l) for a, m, l in (("resnet", "o", "ResNet"), ("cnn_bigru", "s", "CNN-BiGRU"))]
    axes[0].legend(handles=handles, loc="lower right", bbox_to_anchor=(0.84, 0.02), frameon=False)
    save(fig, out, "figure1_primary_estimand")


def figure2(results, out):
    """Referral rate: frozen policy against unlabeled repair (ResNet, seed mean)."""
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for i, u in enumerate(UNITS):
        r = results["resnet"][u]
        g = r["Q1_G"]["single"]
        ax.errorbar(i - 0.15, 20 + g["estimate"], yerr=[[g["estimate"] - g["ci"][0]], [g["ci"][1] - g["estimate"]]],
                    fmt="s", color=COLORS["frozen"], ms=5, capsize=2, label="Frozen policy (95% CI)" if i == 0 else None)
        q = r["curves"]["500"]["single"]["Q2_referral_unlabeled_pct"]
        ax.errorbar(i + 0.15, q["median"], yerr=[[q["median"] - q["p5"]], [q["p95"] - q["median"]]],
                    fmt="o", color=COLORS["unlabeled"], ms=5, capsize=2, label="Unlabeled repair, m = 500 (median, P5 to P95)" if i == 0 else None)
    ax.axhline(20, color="black", lw=0.8)
    for edge in (15, 25):
        ax.axhline(edge, color="black", ls="--", lw=0.6)
    ax.set_xticks(range(len(UNITS)))
    ax.set_xticklabels([NAMES[u] for u in UNITS])
    ax.set_ylabel("Referral rate on held-out source (%)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, out, "figure2_referral")


def figure3(results, out):
    """Share of draws within both margins against m, labelled and unlabeled repair (ResNet, seed mean)."""
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2), sharex=True, sharey=True)
    ms = [250, 500, 1000, 2000]
    for ax, u in zip(axes.flat, UNITS):
        c = results["resnet"][u]["curves"]
        for policy, ls in (("unlabeled", "-"), ("labelled", "--")):
            ax.plot(ms, [c[str(m)]["single"][f"share_within_margin_{policy}"] for m in ms], marker="o", ms=3, ls=ls,
                    color=COLORS[policy], label={"unlabeled": "Unlabeled repair", "labelled": "Labeled repair"}[policy])
        first = c["250"]["single"]["share_within_margin_labelled"]
        ax.annotate(f"{first:.3f}", (250, first), xytext=(0, -12), textcoords="offset points", fontsize=7.5, color=COLORS["labelled"])
        ax.axhline(0.95, color="black", ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks(ms)
        ax.set_xticklabels([str(m) for m in ms])
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(NAMES[u], fontsize=9)
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.supxlabel("Number of target recordings m")
    fig.supylabel("Share of draws within both margins")
    save(fig, out, "figure3_labels_needed")


def figure4(store, work, out):
    """Post hoc, descriptive: negative scores around the frozen threshold, Chapman-Shaoxing against the training sources (ResNet ensemble)."""
    manifest = load_manifest(store)
    reference, targets, _, _ = load_fold(manifest, work, "resnet", "chapman")
    z_ref = reference.z["ensemble"]
    t = decision_threshold(z_ref, reference.af, reference.units)
    target = targets["chapman"]
    groups = {u: z_ref[(reference.units == u) & ~reference.af] for u in sorted(set(reference.units))}
    groups["chapman"] = target.z["ensemble"][target.in_b & ~target.af]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    bins = np.linspace(*XLIM4, 61)
    for u, color in zip(sorted(set(reference.units)), ("#56B4E9", "#E69F00", "#CC79A7")):
        z = groups[u]
        ax.hist(z[(z >= XLIM4[0]) & (z <= XLIM4[1])], bins=bins, weights=np.full(((z >= XLIM4[0]) & (z <= XLIM4[1])).sum(), 1 / len(z)),
                histtype="step", lw=1.2, color=color, label=f"{NAMES[u]}, training source, threshold partition (n = {len(z):,})")
    z = groups["chapman"]
    inside = (z >= XLIM4[0]) & (z <= XLIM4[1])
    ax.hist(z[inside], bins=bins, weights=np.full(inside.sum(), 1 / len(z)), histtype="stepfilled", alpha=0.35, color="#D55E00",
            label=f"Chapman-Shaoxing, held out (n = {len(z):,})")
    ax.axvline(t, color="black", lw=1)
    ax.text(t - 0.1, ax.get_ylim()[1] * 0.92, "frozen threshold t", fontsize=8, ha="right")
    ax.set_xlim(*XLIM4)
    ax.set_xlabel("Ensemble logit of negative recordings")
    ax.set_ylabel("Share of negatives per bin")
    ax.legend(frameon=False, loc="upper right")
    save(fig, out, "figure4_chapman_negatives")
    return {"note": "Post hoc, descriptive. ResNet ensemble, fold with Chapman-Shaoxing held out. Negatives of each training source on the threshold partition; Chapman-Shaoxing negatives on B_s.",
            "t": float(t), "x_range_drawn": list(XLIM4),
            "n_negatives": {u: int(len(z)) for u, z in groups.items()},
            "share_above_t_pct": {u: 100 * float(np.mean(z > t)) for u, z in groups.items()},
            "share_below_drawn_range_pct": {u: 100 * float(np.mean(z < XLIM4[0])) for u, z in groups.items()},
            "share_above_drawn_range_pct": {u: 100 * float(np.mean(z > XLIM4[1])) for u, z in groups.items()}}


def main(store, work, audit, out):
    out.mkdir(parents=True, exist_ok=True)
    results = json.loads((audit / "phase5_results.json").read_text())["results"]
    figure1(results, out)
    figure2(results, out)
    figure3(results, out)
    summary = figure4(store, work, out)
    (audit / "phase6_figure4.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4]))
