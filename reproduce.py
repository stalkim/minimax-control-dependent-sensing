"""Reproduce the cart-pole results from recorded trajectories or a fresh simulation."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

MODEL = Path(__file__).resolve().parent / "experiments" / "sensing_mujoco"
ARCHIVE = MODEL / "results"


def simulate(results):
    from analysis.records import campaign_paths

    def run(script, *args):
        subprocess.run([sys.executable, MODEL / script, *args], check=True)

    cyclic, observer = campaign_paths(results)
    cyclic_design = results / "cyclic_design"
    observer_design = results / "observer_design"
    print("Running the cyclic controller …", flush=True)
    run("admit_vector.py", "--output", cyclic_design)
    run("run.py", "--admission", cyclic_design / "admission.json", "--output", cyclic)
    print("Running the observer comparison …", flush=True)
    run("admit_floor.py", "--reference", cyclic / "manifest.json", "--output", observer_design)
    run("run_floor.py", "--admission", observer_design / "admission.json", "--output", observer)


def compare_peaks(results):
    """Compare the plotted group maxima, allowing for different switching histories."""
    from analysis.records import campaign_paths, read_rows

    def peaks(run):
        rows = read_rows(run / "summary.csv")
        keys = (
            ("family", "noise_index", "controller", "plant", "regime")
            if "family" in rows[0]
            else ("epsilon", "mode", "plant")
        )
        return {tuple(row[k] for k in keys): float(row["tail_peak"]) for row in rows}

    differences = []
    for original, rerun in zip(campaign_paths(ARCHIVE), campaign_paths(results)):
        before, after = peaks(original), peaks(rerun)
        if before.keys() != after.keys():
            raise ValueError(f"Different experiment groups in {rerun}")
        differences.extend(abs(after[k] - v) for k, v in before.items())
    print(f"{len(differences)} groups, largest change in peak norm {max(differences):.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["saved", "full"])
    parser.add_argument("--output", required=True, type=Path, help="new directory for the results")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"{output} already exists. Choose a new output directory.")
    output.mkdir(parents=True)

    # Select headless rendering and a single BLAS thread before importing NumPy or MuJoCo.
    os.environ.update(
        MUJOCO_GL="disable", MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    from analysis import bounds, plots, sensitivity, tables
    from analysis.records import write_json

    results = ARCHIVE
    if args.action == "full":
        results = output / "results"
        simulate(results)
        compare_peaks(results)

    tables.generate(results, output / "design_tables")
    write_json(output / "bounds.json", bounds.evaluate(results))
    plots.generate(results, output / "figures")
    sensitivity.generate(results, output / "sensitivity.json")
    print(f"Figures and numerical results written to {output}")


if __name__ == "__main__":
    main()
