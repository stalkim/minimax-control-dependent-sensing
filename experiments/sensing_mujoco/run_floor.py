"""Compare the two policies and simulate the observer under process disturbances."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from floor import FloorController, certificate
from model import CartpolePlant
from run import ERRORS, simulate, write_csv, write_json
from vector_cyclic import CyclicController, build_maps

STEPS = 720
TAIL_STEPS = 72
INITIAL_IDS = ("zero", "angle_plus", "angle_minus")
EXTENDED_REGIMES = (
    ("linear", "nominal"),
    ("linear", "additive"),
    ("linear", "relative"),
    ("linear", "combined"),
    ("mujoco", "nominal"),
)


def cases():
    rows = []
    for k, initial_id, noise_id, controller, plant in itertools.product(
        range(9), INITIAL_IDS, ERRORS, ("cyclic", "floor"), ("linear", "mujoco")
    ):
        rows.append(
            dict(
                family="matched",
                noise_index=k,
                initial_id=initial_id,
                noise_id=noise_id,
                controller=controller,
                plant=plant,
                regime="nominal",
            )
        )
    for k, initial_id, noise_id, (plant, regime) in itertools.product(
        range(5), INITIAL_IDS, ERRORS, EXTENDED_REGIMES
    ):
        rows.append(
            dict(
                family="extended",
                noise_index=k,
                initial_id=initial_id,
                noise_id=noise_id,
                controller="floor",
                plant=plant,
                regime=regime,
            )
        )
    for row in rows:
        endpoints = (0, 8) if row["family"] == "matched" else (0, 4)
        row["sentinel"] = row["noise_index"] in endpoints and row["initial_id"] != "zero"
        row["case_id"] = (
            "{family}_e{noise_index}_{initial_id}_{noise_id}_{controller}_{plant}_{regime}".format(
                **row
            )
        )
    rows.sort(key=lambda row: not row["sentinel"])
    return rows


def certificate_id(family, index, controller, regime):
    return f"{family}_e{index}_{controller}_{regime}"


def prepare(admission):
    design, selected = admission["design"], admission["selected"]
    if selected is None or selected["status"] != "ADMITTED":
        raise ValueError("missing admitted fixed gains")
    A, b, C = (np.array(design[key], dtype=float) for key in ("A", "b", "C"))
    K, L = np.array(selected["K"]), np.array(selected["L"])
    maps = build_maps(A, b, C, design["H"])
    cert = certificate(A, b, C, K, L)
    X, U = design["X"], design["U"]
    cx = cert.gains_x[2]
    a_test, beta_unc, rho = 1 / (8 * cx), 0.0, 1 / 8
    w_test = X * (1 - rho) / (8 * cx)
    effective = cert.robust(a_test, beta_unc)
    beta_probe = float(np.sqrt(effective["x_noise"] / effective["x_alpha"]))
    limits = [
        (X / 2 - effective["x_w"] * w_test)
        / (effective["x_alpha"] * beta_probe + effective["x_noise"] / beta_probe),
        (U - effective["initial_v"] * X - effective["v_w"] * w_test)
        / (effective["v_alpha"] * beta_probe + effective["v_noise"] / beta_probe),
        U / beta_probe,
    ]
    if min(limits) <= 0 or not np.all(np.isfinite(limits)):
        raise ValueError("uncertainty budget is not admissible")
    epsilon_robust_top = float(min(limits) ** 2)
    levels = {
        "matched": list(design["noise_levels"]),
        "extended": (epsilon_robust_top * 10.0 ** (-np.arange(5))).tolist(),
    }
    certificates, witnesses = {}, {}
    for family, epsilons in levels.items():
        for index, epsilon in enumerate(epsilons):
            alpha_cyclic = maps.bound_optimal_alpha(epsilon, 0.0)
            witness = maps.feasible_witness(alpha_cyclic, epsilon, 0.0)
            witnesses[f"{family}_e{index}"] = {
                "vector": witness.vector.tolist(),
                "cyclic_reference_alpha": alpha_cyclic,
                "cyclic_reference_phase": witness.phase,
                "meaning": "cyclic test error shared by both policies",
                "reference_cyclic_policy_admitted": family == "matched",
            }
            alpha = beta_probe * np.sqrt(epsilon)
            common = cert.bounds(X, alpha, epsilon, w_test, a_test, 0.0)
            regime_list = (
                ("nominal",)
                if family == "matched"
                else ("nominal", "additive", "relative", "combined")
            )
            for regime in regime_list:
                a = a_test if regime in ("relative", "combined") else 0.0
                w = w_test if regime in ("additive", "combined") else 0.0
                specific = cert.bounds(X, alpha, epsilon, w, a, 0.0)
                # Matched trials require nominal admission; all extended trials
                # use the same stronger uncertainty-budget admission.
                governing = specific if family == "matched" else common
                if governing["all_input"] > U * (1 + 1e-12):
                    raise ValueError("declared floor certificate exceeds input budget")
                key = certificate_id(family, index, "floor", regime)
                certificates[key] = {
                    "family": family,
                    "noise_index": index,
                    "controller": "floor",
                    "regime": regime,
                    "epsilon": epsilon,
                    "alpha": float(alpha),
                    "delta": 0.0,
                    "a": float(a),
                    "w": float(w),
                    "beta_unc": 0.0,
                    "specific": specific,
                    "common_uncertainty_budget": common,
                    "small_gain": cert.robust(a, 0.0),
                    "applies_to": "linear plant with declared disturbance only",
                }
            if family == "matched":
                inp = maps.input_bounds(X, alpha_cyclic, epsilon, 0.0)
                if not inp.admissible(U):
                    raise ValueError("cyclic matched case outside original input admission")
                startup = []
                for phase in range(maps.N):
                    noise_gain = sum(
                        np.linalg.norm(maps.T[phase, :, j * maps.d : (j + 1) * maps.d], 2)
                        for j in range(maps.n)
                    )
                    startup.append(
                        np.linalg.norm(maps.P[phase], 2) * X
                        + alpha_cyclic * np.linalg.norm(maps.z[phase])
                        + epsilon / alpha_cyclic * noise_gain
                    )
                radius = maps.upper_bound(alpha_cyclic, epsilon, 0.0)
                certificates[certificate_id(family, index, "cyclic", "nominal")] = {
                    "family": family,
                    "noise_index": index,
                    "controller": "cyclic",
                    "regime": "nominal",
                    "epsilon": epsilon,
                    "alpha": alpha_cyclic,
                    "delta": 0.0,
                    "a": 0.0,
                    "w": 0.0,
                    "beta_unc": 0.0,
                    "specific": {
                        "radius": radius,
                        "all_input": max(inp),
                        "all_state": max(radius, max(startup)),
                        "I0": inp.I0,
                        "Ir": inp.Ir,
                    },
                    "applies_to": "exact linear plant only",
                }
    design = {
        **design,
        "delta": 0.0,
        "steps": STEPS,
        "tail_steps": TAIL_STEPS,
        "tail_start": STEPS - TAIL_STEPS,
        "K": K.tolist(),
        "L_observer": L.tolist(),
        "levels": levels,
        "a_test": float(a_test),
        "beta_unc": 0.0,
        "rho": rho,
        "w_test": float(w_test),
        "beta_probe": beta_probe,
        "epsilon_robust_top": epsilon_robust_top,
        "robust_root_limits": [float(value) for value in limits],
        "floor_convolution": {
            "gains_x": cert.gains_x.tolist(),
            "gains_v": cert.gains_v.tolist(),
            "initial_x": cert.initial_x,
            "initial_v": cert.initial_v,
            "block": cert.block,
            "theta": cert.theta,
            "terms": cert.terms,
            "tails_x": cert.tails_x.tolist(),
            "tails_v": cert.tails_v.tolist(),
        },
        "combined_effective_coefficients": effective,
    }
    return design, maps, K, L, certificates, witnesses


def summarize(rows, certificates):
    summaries = []
    group_keys = sorted(
        {(r["family"], r["noise_index"], r["controller"], r["plant"], r["regime"]) for r in rows}
    )
    for family, k, controller, plant, regime in group_keys:
        group = [
            r
            for r in rows
            if (r["family"], r["noise_index"], r["controller"], r["plant"], r["regime"])
            == (family, k, controller, plant, regime)
        ]
        c = certificates[group[0]["certificate_id"]]
        summaries.append(
            {
                "family": family,
                "noise_index": k,
                "epsilon": group[0]["epsilon"],
                "controller": controller,
                "plant": plant,
                "regime": regime,
                "case_count": len(group),
                "failures": 0,
                "tail_peak": max(r["tail_peak"] for r in group),
                "max_state": max(r["max_state"] for r in group),
                "max_input": max(r["max_input"] for r in group),
                "max_model_residual": max(r["max_model_residual"] for r in group),
                "max_disturbance": max(r["max_disturbance"] for r in group),
                "specific_radius": c["specific"]["radius"] if plant == "linear" else "",
                "specific_all_state": c["specific"]["all_state"] if plant == "linear" else "",
                "specific_all_input": c["specific"]["all_input"] if plant == "linear" else "",
                "common_robust_radius": c.get("common_uncertainty_budget", {}).get("radius", "")
                if plant == "linear"
                else "",
            }
        )
    comparison = []
    for k, plant in itertools.product(range(9), ("linear", "mujoco")):
        group = {
            (r["controller"]): r
            for r in summaries
            if r["family"] == "matched" and r["noise_index"] == k and r["plant"] == plant
        }
        if set(group) == {"floor", "cyclic"} and all(r["tail_peak"] != "" for r in group.values()):
            ratio = group["floor"]["tail_peak"] / group["cyclic"]["tail_peak"]
            comparison.append(
                {
                    "noise_index": k,
                    "plant": plant,
                    "epsilon": group["floor"]["epsilon"],
                    "floor_group_tail_peak": group["floor"]["tail_peak"],
                    "cyclic_group_tail_peak": group["cyclic"]["tail_peak"],
                    "floor_over_cyclic": ratio,
                    "comparison_complete": all(
                        r["failures"] == 0 and r["case_count"] == 18 for r in group.values()
                    ),
                }
            )
    return summaries, comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    admission = json.loads(args.admission.read_text())
    design, maps, K, L, certificates, witnesses = prepare(admission)
    plant = CartpolePlant(design["dt"])
    scale, X = np.array(design["state_scale"]), design["X"]
    plan = cases()
    args.output.mkdir(parents=True)
    (args.output / "trajectories").mkdir()
    rows = []
    for case in plan:
        key = certificate_id(
            case["family"], case["noise_index"], case["controller"], case["regime"]
        )
        c = certificates[key]
        controller = (
            FloorController(maps.A, maps.b, maps.C, K, L, c["alpha"])
            if case["controller"] == "floor"
            else CyclicController(maps, c["alpha"], 0.0)
        )
        initial = np.zeros(maps.n)
        if case["initial_id"] != "zero":
            initial[1] = X if case["initial_id"] == "angle_plus" else -X
        witness = np.array(witnesses[f"{case['family']}_e{case['noise_index']}"]["vector"]).reshape(
            2, maps.n, maps.d
        )
        metrics, arrays = simulate(
            maps,
            scale,
            plant,
            controller,
            case["plant"],
            initial,
            c["epsilon"],
            case["noise_id"],
            witness,
            STEPS,
            TAIL_STEPS,
            a=c["a"],
            w=c["w"],
            record_process=True,
        )
        row = {
            **case,
            "epsilon": c["epsilon"],
            "alpha": c["alpha"],
            "a": c["a"],
            "w": c["w"],
            "certificate_id": key,
            "certificate_applies": case["plant"] == "linear",
            **metrics,
        }
        rows.append(row)
        np.savez_compressed(args.output / "trajectories" / (case["case_id"] + ".npz"), **arrays)

    write_csv(args.output / "cases.csv", rows)
    summary, comparison = summarize(rows, certificates)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "matched_comparison.csv", comparison)
    write_json(
        args.output / "manifest.json",
        {
            "status": "COMPLETED",
            "design": design,
            "source": plant.source_metadata(),
            "completed_cases": len(rows),
            "failures": 0,
            "certificates": certificates,
            "witnesses": witnesses,
            "case_plan": plan,
        },
    )


if __name__ == "__main__":
    main()
