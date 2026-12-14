"""Plot the complete frozen comparison; never generate/select trajectories."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from visualize import paper_style, save_vector_figure
from vector_cyclic import all_policy_lower_bound


def load(path):
    manifest = json.loads((path / "manifest.json").read_text())
    with (path / "summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if manifest["status"] != "COMPLETED" or manifest["completed_cases"] != 1098:
        raise ValueError("the complete prospective study is required")
    if manifest["failures"] or any(int(r["failures"]) for r in rows):
        raise ValueError("failed runs require an explicit failure figure, not successful-only curves")
    if len(rows) != 61 or any(int(r["case_count"]) != 18 for r in rows):
        raise ValueError("missing frozen group(s)")
    return manifest, rows


def group(rows, family, policy, plant="linear", regime="nominal"):
    return sorted((r for r in rows if (r["family"], r["controller"], r["plant"], r["regime"])
                   == (family, policy, plant, regime)), key=lambda r: float(r["epsilon"]))


def values(rows, name):
    return np.array([float(r[name]) for r in rows])


def draw(manifest, rows, output):
    design = manifest["design"]
    A, b, C = (np.array(design[k]) for k in ("A", "b", "C"))
    with paper_style() as plt:
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.75))
        ax = axes[0]
        for policy, label, color, marker in (("cyclic", "Cyclic", "#426A8C", "o"),
                                            ("floor", "Observer + floor", "#B45D34", "s")):
            linear = group(rows, "matched", policy)
            nonlinear = group(rows, "matched", policy, "mujoco")
            eps = values(linear, "epsilon")
            if not np.array_equal(eps, values(nonlinear, "epsilon")):
                raise ValueError("linear/nonlinear sweep mismatch")
            ax.loglog(eps, values(linear, "specific_radius"), "--", color=color,
                      linewidth=1.1, label=f"{label}: upper bound")
            ax.loglog(eps, values(linear, "tail_peak"), "-", color=color,
                      marker=marker, markersize=3, label=f"{label}: linear tail")
            ax.loglog(eps, values(nonlinear, "tail_peak"), linestyle="none", color=color,
                      marker="x", markersize=4, label="MuJoCo tails" if policy == "cyclic" else None)
        lower = np.array([all_policy_lower_bound(A, b, C, e, 0).bound for e in eps])
        ax.loglog(eps, lower, ":", color="#30353A", label="All-policy lower (linear)")
        ax.set_title("(a) Matched nominal comparison", loc="left")
        fig.legend(*ax.get_legend_handles_labels(), loc="lower left", ncol=2,
                   bbox_to_anchor=(0.072, 0.005), fontsize=5.8, frameon=False,
                   handlelength=1.5, columnspacing=0.8, labelspacing=0.4)
        ax.set_ylabel("Normalized state radius / finite-tail peak")

        ax = axes[1]
        colors = {"nominal": "#426A8C", "relative": "#967346", "additive": "#77934F", "combined": "#97485D"}
        markers = {"nominal": "o", "relative": "^", "additive": "s", "combined": "D"}
        names = {"nominal": "Nominal", "relative": "Relative model residual", "additive": "Process disturbance", "combined": "Both uncertainties"}
        for regime in ("nominal", "relative", "additive", "combined"):
            selected = group(rows, "extended", "floor", regime=regime)
            eps = values(selected, "epsilon")
            ax.loglog(eps, values(selected, "tail_peak"), "-", color=colors[regime],
                      marker=markers[regime], markersize=3.2, label=names[regime])
        ax.loglog(eps, values(selected, "common_robust_radius"), "--", color="#30353A",
                  label="Common robust upper bound")
        robust_lower = np.maximum([all_policy_lower_bound(A, b, C, e, 0).bound for e in eps], design["w_test"])
        ax.loglog(eps, robust_lower, ":", color="#30353A", label="Combined-class lower bound")
        nonlinear = group(rows, "extended", "floor", "mujoco")
        ax.loglog(values(nonlinear, "epsilon"), values(nonlinear, "tail_peak"), linestyle="none",
                  marker="x", markersize=4, color=colors["nominal"], label="Nominal MuJoCo transfer")
        ax.set_title("(b) Fixed nonzero uncertainty budgets", loc="left")
        fig.legend(*ax.get_legend_handles_labels(), loc="lower left", ncol=2,
                   bbox_to_anchor=(0.545, 0.005), fontsize=5.8, frameon=False,
                   handlelength=1.5, columnspacing=0.8, labelspacing=0.4)
        for ax in axes:
            ax.set_xlabel(r"Measurement-error bound $\varepsilon$")
            ax.grid(True, which="major", color="#DADFE3", linewidth=0.5)
            ax.tick_params(which="both", direction="out")
            ax.margins(x=0.06, y=0.12)
        fig.subplots_adjust(left=0.075, right=0.99, bottom=0.29, top=0.93, wspace=0.27)
        save_vector_figure(fig, output / "floor_comparison.pdf")
        fig.savefig(output / "floor_comparison.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest, rows = load(args.run)
    args.output.mkdir(parents=True)
    draw(manifest, rows, args.output)
    provenance = {"run": str(args.run), "manifest_sha256": hashlib.sha256((args.run / "manifest.json").read_bytes()).hexdigest(),
                  "summary_sha256": hashlib.sha256((args.run / "summary.csv").read_bytes()).hexdigest(),
                  "plot_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "scope": "all61 predeclared groups; finite tail not limsup; no nonlinear certificate"}
    (args.output / "figure_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
