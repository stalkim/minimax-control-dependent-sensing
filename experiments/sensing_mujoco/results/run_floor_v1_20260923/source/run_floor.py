"""Frozen 1098-case floored-controller study; no trajectory-based tuning."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import time

import numpy as np

from floor import FloorController, certificate
from model import CartpolePlant
from run import ERRORS, error_at, write_csv, write_json
from vector_cyclic import CyclicController, build_maps


STEPS = 720
TAIL_STEPS = 72
BUDGET_SECONDS = 600
INITIAL_IDS = ("zero", "angle_plus", "angle_minus")
EXTENDED_REGIMES = (("linear", "nominal"), ("linear", "additive"),
                    ("linear", "relative"), ("linear", "combined"), ("mujoco", "nominal"))


def cases():
    rows = []
    for k, initial_id, noise_id, controller, plant in itertools.product(
            range(9), INITIAL_IDS, ERRORS, ("cyclic", "floor"), ("linear", "mujoco")):
        rows.append(dict(family="matched", noise_index=k, initial_id=initial_id, noise_id=noise_id,
                         controller=controller, plant=plant, regime="nominal"))
    for k, initial_id, noise_id, (plant, regime) in itertools.product(
            range(5), INITIAL_IDS, ERRORS, EXTENDED_REGIMES):
        rows.append(dict(family="extended", noise_index=k, initial_id=initial_id, noise_id=noise_id,
                         controller="floor", plant=plant, regime=regime))
    for row in rows:
        endpoints = (0, 8) if row["family"] == "matched" else (0, 4)
        row["sentinel"] = row["noise_index"] in endpoints and row["initial_id"] != "zero"
        row["case_id"] = "{family}_e{noise_index}_{initial_id}_{noise_id}_{controller}_{plant}_{regime}".format(**row)
    rows.sort(key=lambda row: not row["sentinel"])
    assert len(rows) == 1098 and sum(row["sentinel"] for row in rows) == 216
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
    for key in ("gains_x", "gains_v", "initial_x", "initial_v", "theta", "terms"):
        if not np.allclose(getattr(cert, key), selected[key], rtol=1e-13, atol=1e-14):
            raise ValueError(f"admitted certificate mismatch: {key}")
    X, U = design["X"], design["U"]
    cx = cert.gains_x[2]
    a_test, beta_unc, rho = 1 / (8 * cx), 0.0, 1 / 8
    w_test = X * (1 - rho) / (8 * cx)
    effective = cert.robust(a_test, beta_unc)
    beta_probe = float(np.sqrt(effective["x_noise"] / effective["x_alpha"]))
    limits = [(X / 2 - effective["x_w"] * w_test)
              / (effective["x_alpha"] * beta_probe + effective["x_noise"] / beta_probe),
              (U - effective["initial_v"] * X - effective["v_w"] * w_test)
              / (effective["v_alpha"] * beta_probe + effective["v_noise"] / beta_probe),
              U / beta_probe]
    if min(limits) <= 0 or not np.all(np.isfinite(limits)):
        raise ValueError("frozen uncertainty budget is not admissible")
    epsilon_robust_top = float(min(limits) ** 2)
    levels = {"matched": list(design["noise_levels"]),
              "extended": (epsilon_robust_top * 10.0 ** (-np.arange(5))).tolist()}
    certificates, witnesses = {}, {}
    for family, epsilons in levels.items():
        for index, epsilon in enumerate(epsilons):
            alpha_old = maps.bound_optimal_alpha(epsilon, 0.0)
            witness = maps.feasible_witness(alpha_old, epsilon, 0.0)
            witnesses[f"{family}_e{index}"] = {
                "vector": witness.vector.tolist(), "cyclic_reference_alpha": alpha_old,
                "cyclic_reference_phase": witness.phase,
                "meaning": "common admissible error history, NOT a worst-case witness for floor",
                "reference_cyclic_policy_admitted": family == "matched"}
            alpha = beta_probe * np.sqrt(epsilon)
            regime_list = ("nominal",) if family == "matched" else ("nominal", "additive", "relative", "combined")
            for regime in regime_list:
                a = a_test if regime in ("relative", "combined") else 0.0
                w = w_test if regime in ("additive", "combined") else 0.0
                specific = cert.bounds(X, alpha, epsilon, w, a, 0.0)
                common = cert.bounds(X, alpha, epsilon, w_test, a_test, 0.0)
                # Matched trials require nominal admission; all extended trials
                # use the same stronger uncertainty-budget admission.
                governing = specific if family == "matched" else common
                if governing["all_input"] > U * (1 + 1e-12):
                    raise ValueError("declared floor certificate exceeds input budget")
                key = certificate_id(family, index, "floor", regime)
                certificates[key] = {"family": family, "noise_index": index, "controller": "floor",
                    "regime": regime, "epsilon": epsilon, "alpha": float(alpha), "delta": 0.0,
                    "a": float(a), "w": float(w), "beta_unc": 0.0,
                    "specific": specific, "common_uncertainty_budget": common,
                    "small_gain": cert.robust(a, 0.0), "applies_to": "linear plant with declared disturbance only"}
            if family == "matched":
                inp = maps.input_bounds(X, alpha_old, epsilon, 0.0)
                if not inp.admissible(U):
                    raise ValueError("cyclic matched case outside original input admission")
                startup = []
                for phase in range(maps.N):
                    noise_gain = sum(np.linalg.norm(maps.T[phase, :, j * maps.d:(j + 1) * maps.d], 2)
                                     for j in range(maps.n))
                    startup.append(np.linalg.norm(maps.P[phase], 2) * X
                                   + alpha_old * np.linalg.norm(maps.z[phase]) + epsilon / alpha_old * noise_gain)
                radius = maps.upper_bound(alpha_old, epsilon, 0.0)
                certificates[certificate_id(family, index, "cyclic", "nominal")] = {
                    "family": family, "noise_index": index, "controller": "cyclic", "regime": "nominal",
                    "epsilon": epsilon, "alpha": alpha_old, "delta": 0.0, "a": 0.0, "w": 0.0,
                    "beta_unc": 0.0, "specific": {"radius": radius, "all_input": max(inp),
                    "all_state": max(radius, max(startup)), "I0": inp.I0, "Ir": inp.Ir},
                    "applies_to": "exact linear plant only"}
    frozen = {**design, "delta": 0.0, "steps": STEPS, "tail_steps": TAIL_STEPS,
              "tail_start": STEPS - TAIL_STEPS, "K": K.tolist(), "L_observer": L.tolist(),
              "levels": levels, "a_test": float(a_test), "beta_unc": 0.0, "rho": rho,
              "w_test": float(w_test), "beta_probe": beta_probe,
              "epsilon_robust_top": epsilon_robust_top, "robust_root_limits": [float(value) for value in limits],
              "floor_convolution": {"gains_x": cert.gains_x.tolist(), "gains_v": cert.gains_v.tolist(),
                 "initial_x": cert.initial_x, "initial_v": cert.initial_v, "block": cert.block,
                 "theta": cert.theta, "terms": cert.terms, "tails_x": cert.tails_x.tolist(),
                 "tails_v": cert.tails_v.tolist()}, "combined_effective_coefficients": effective}
    return frozen, maps, K, L, certificates, witnesses


def disturbance(predicted, state, a, w):
    amplitude = a * np.linalg.norm(state) + w
    norm = np.linalg.norm(predicted)
    if norm > 0:
        return amplitude * predicted / norm
    result = np.zeros_like(state)
    result[1] = amplitude
    return result


def finite_max(values, default=""):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return float(values.max()) if values.size else default


def one_case(maps, scale, plant, controller, kind, initial, epsilon, noise_id,
             witness, a=0.0, w=0.0, steps=STEPS, tail_steps=TAIL_STEPS, deadline=None):
    """Truth/disturbance remain in the driver; only y enters the controller."""
    n, d = maps.A.shape[0], maps.C.shape[0]
    arrays = {"states": np.full((steps + 1, n), np.nan), "commands": np.full(steps, np.nan),
              "observations": np.full((steps, d), np.nan), "errors": np.full((steps, d), np.nan),
              "actual_disturbance": np.full((steps, n), np.nan),
              "total_residual_vectors": np.full((steps, n), np.nan), "model_residuals": np.full(steps, np.nan),
              "native_max_position": np.full(steps, np.nan), "native_max_angle": np.full(steps, np.nan),
              "native_limit_events": np.zeros(steps, dtype=int), "native_warning_count": np.zeros(steps, dtype=int),
              "native_steps_completed": np.zeros(steps, dtype=int), "command_applied": np.zeros(steps, dtype=bool)}
    state = np.asarray(initial).copy()
    arrays["states"][0] = state
    if kind == "mujoco":
        if a != 0 or w != 0:
            raise ValueError("nonlinear transfer receives no external disturbance")
        plant.reset(scale * state)
    status, reason, done, attempted, partial = "PASS", "", 0, 0, 0
    for step in range(steps):
        positions, angles = [], []
        try:
            if deadline is not None and time.monotonic() >= deadline:
                status, reason = "FAIL_BUDGET", "prospective 600-second batch budget exhausted"
                break
            u = float(controller.command())
            attempted = step + 1
            arrays["commands"][step] = u  # Keep rejected commands too; applied flag distinguishes them.
            if not np.isfinite(u) or abs(u) > 1.0:
                status, reason = "FAIL_INPUT", f"unclipped command {u:.17g} outside [-1,1]"
                break
            error = error_at(noise_id, step, maps, epsilon, witness)
            if np.linalg.norm(error) > epsilon * (1 + 1e-12):
                raise ValueError("measurement error left declared Euclidean ball")
            y = u * (maps.C @ state) + error
            arrays["errors"][step], arrays["observations"][step] = error, y
            controller.observe(y)
            predicted = maps.A @ state + maps.b * u
            process = disturbance(predicted, state, a, w) if kind == "linear" else np.zeros(n)
            arrays["actual_disturbance"][step] = process
            native_failure = None
            if kind == "linear":
                next_state = predicted + process
                arrays["command_applied"][step] = True
            else:
                plant.physics.set_control(np.array([u]))
                for _ in range(plant.substeps):
                    plant.physics.step(nstep=1)
                    arrays["command_applied"][step] = True
                    arrays["native_steps_completed"][step] += 1
                    physical = plant.state()
                    positions.append(abs(float(physical[0])))
                    angles.append(abs(float(physical[1])))
                    arrays["native_limit_events"][step] += int(plant.physics.data.nefc > 0)
                    arrays["native_warning_count"][step] = int(np.sum(plant.physics.data.warning.number))
                    if not np.all(np.isfinite(physical)):
                        native_failure = ("FAIL_NONFINITE", "nonfinite native state")
                    elif positions[-1] >= 1.8 or angles[-1] >= np.pi / 2 or arrays["native_limit_events"][step]:
                        native_failure = ("FAIL_NATIVE_DOMAIN", "native endpoint left chart or activated a constraint")
                    elif arrays["native_warning_count"][step]:
                        native_failure = ("FAIL_SIMULATOR_WARNING", "native warning counter incremented")
                    if native_failure:
                        break
                next_state = plant.state() / scale
                arrays["native_max_position"][step] = max(positions)
                arrays["native_max_angle"][step] = max(angles)
                if native_failure and arrays["native_steps_completed"][step] < plant.substeps:
                    partial = int(arrays["native_steps_completed"][step])
            residual = next_state - predicted
            arrays["states"][step + 1] = next_state
            arrays["total_residual_vectors"][step] = residual
            arrays["model_residuals"][step] = np.linalg.norm(residual)
            done = step + 1
            state = next_state
            if native_failure:
                status, reason = native_failure
                break
            if not np.all(np.isfinite(state)):
                status, reason = "FAIL_NONFINITE", "nonfinite control-endpoint state"
                break
            if abs(state[0] * scale[0]) >= 1.8 or abs(state[1]) >= np.pi / 2:
                status, reason = "FAIL_DOMAIN", "control endpoint left source rail or upright chart"
                break
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            status, reason = "FAIL_EXCEPTION", str(exc)
            if kind == "mujoco" and arrays["native_steps_completed"][step] > 0:
                # Preserve successful native prefixes even if a later native
                # step raises before the held-command interval is complete.
                next_state = plant.state() / scale
                arrays["states"][step + 1] = next_state
                arrays["total_residual_vectors"][step] = next_state - predicted
                arrays["model_residuals"][step] = np.linalg.norm(next_state - predicted)
                arrays["native_max_position"][step] = finite_max(positions, np.nan)
                arrays["native_max_angle"][step] = finite_max(angles, np.nan)
                done = step + 1
                partial = int(arrays["native_steps_completed"][step])
            break
    start = steps - tail_steps
    norms = np.linalg.norm(arrays["states"][:done + 1], axis=1)
    metrics = {"status": status, "reason": reason, "completed_steps": done, "attempted_steps": attempted,
        "partial_native_steps": partial,
        "tail_peak": finite_max(norms[start:]) if status == "PASS" else "",
        "max_state": finite_max(norms), "max_input": finite_max(np.abs(arrays["commands"]), 0.0),
        "max_model_residual": finite_max(arrays["model_residuals"], 0.0),
        "tail_model_residual": finite_max(arrays["model_residuals"][start:]) if status == "PASS" else "",
        "max_disturbance": finite_max(np.linalg.norm(arrays["actual_disturbance"], axis=1), 0.0),
        "tail_disturbance": finite_max(np.linalg.norm(arrays["actual_disturbance"][start:], axis=1)) if status == "PASS" else "",
        "native_limit_events": int(arrays["native_limit_events"].sum()),
        "native_warning_count": int(arrays["native_warning_count"].max()),
        "native_max_position": finite_max(arrays["native_max_position"]),
        "native_max_angle": finite_max(arrays["native_max_angle"])}
    return metrics, arrays


def summarize(rows, certificates):
    summaries = []
    group_keys = sorted({(r["family"], r["noise_index"], r["controller"], r["plant"], r["regime"]) for r in rows})
    for family, k, controller, plant, regime in group_keys:
        group = [r for r in rows if (r["family"], r["noise_index"], r["controller"], r["plant"], r["regime"])
                 == (family, k, controller, plant, regime)]
        passed = [r for r in group if r["status"] == "PASS"]
        c = certificates[group[0]["certificate_id"]]
        summaries.append({"family": family, "noise_index": k, "epsilon": group[0]["epsilon"],
            "controller": controller, "plant": plant, "regime": regime,
            "case_count": len(group), "failures": len(group) - len(passed),
            "tail_peak": max((r["tail_peak"] for r in passed), default=""),
            "max_state": max((r["max_state"] for r in group if r["max_state"] != ""), default=""),
            "max_input": max(r["max_input"] for r in group),
            "max_model_residual": max(r["max_model_residual"] for r in group),
            "max_disturbance": max(r["max_disturbance"] for r in group),
            "specific_radius": c["specific"]["radius"] if plant == "linear" else "",
            "specific_all_state": c["specific"]["all_state"] if plant == "linear" else "",
            "specific_all_input": c["specific"]["all_input"] if plant == "linear" else "",
            "common_robust_radius": c.get("common_uncertainty_budget", {}).get("radius", "") if plant == "linear" else ""})
    comparison = []
    for k, plant in itertools.product(range(9), ("linear", "mujoco")):
        group = {(r["controller"]): r for r in summaries if r["family"] == "matched" and r["noise_index"] == k and r["plant"] == plant}
        if set(group) == {"floor", "cyclic"} and all(r["tail_peak"] != "" for r in group.values()):
            ratio = group["floor"]["tail_peak"] / group["cyclic"]["tail_peak"]
            comparison.append({"noise_index": k, "plant": plant, "epsilon": group["floor"]["epsilon"],
                               "floor_group_tail_peak": group["floor"]["tail_peak"],
                               "cyclic_group_tail_peak": group["cyclic"]["tail_peak"],
                               "floor_over_cyclic": ratio,
                               "comparison_complete": all(r["failures"] == 0 and r["case_count"] == 18 for r in group.values())})
    return summaries, comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    admission = json.loads(args.admission.read_text())
    reference = Path(admission["reference_manifest"])
    if hashlib.sha256(reference.read_bytes()).hexdigest() != admission["reference_sha256"]:
        raise ValueError("reference manifest differs from analytical admission")
    frozen, maps, K, L, certificates, witnesses = prepare(admission)
    plant = CartpolePlant(frozen["dt"])
    scale, X = np.array(frozen["state_scale"]), frozen["X"]
    plan = cases()
    args.output.mkdir(parents=True)
    for directory in ("source", "trajectories"):
        (args.output / directory).mkdir()
    base = Path(__file__).parent
    source_names = ("run_floor.py", "run.py", "floor.py", "model.py", "vector_cyclic.py", "cyclic.py",
                    "admit_floor.py", "protocol_floor_20260923.md", "protocol_floor_performance_20260923.md")
    hashes = {}
    for name in source_names:
        shutil.copy2(base / name, args.output / "source" / name)
        hashes[name] = hashlib.sha256((args.output / "source" / name).read_bytes()).hexdigest()
    shutil.copy2(args.admission, args.output / "admission.json")
    shutil.copy2(reference, args.output / "reference_manifest.json")
    manifest = {"status": "DESIGN_FROZEN_BEFORE_TRAJECTORIES", "design": frozen,
        "source": plant.source_metadata(), "admission_path": str(args.admission),
        "admission_sha256": hashlib.sha256(args.admission.read_bytes()).hexdigest(),
        "source_sha256": hashes, "planned_cases": len(plan), "sentinel_cases": 216,
        "certificates": certificates, "witnesses": witnesses, "case_plan": plan,
        "tail_definition": "max norm over states[648:721], 73 samples spanning last72 transitions; not limsup",
        "uncertainty_scope": "linear declared adversarial residual; nonlinear transfer is not automatically certified",
        "certificate_arithmetic": "scientific floating point with declared inflation; not interval-certified",
        "batch_budget_seconds": BUDGET_SECONDS}
    write_json(args.output / "manifest.json", manifest)
    rows = []
    started = time.monotonic()
    for index, case in enumerate(plan):
        key = certificate_id(case["family"], case["noise_index"], case["controller"], case["regime"])
        c = certificates[key]
        controller = (FloorController(maps.A, maps.b, maps.C, K, L, c["alpha"]) if case["controller"] == "floor"
                      else CyclicController(maps, c["alpha"], 0.0))
        initial = np.zeros(maps.n)
        if case["initial_id"] != "zero":
            initial[1] = X if case["initial_id"] == "angle_plus" else -X
        witness = np.array(witnesses[f"{case['family']}_e{case['noise_index']}"]["vector"]).reshape(2, maps.n, maps.d)
        metrics, arrays = one_case(maps, scale, plant, controller, case["plant"], initial,
            c["epsilon"], case["noise_id"], witness, c["a"], c["w"], deadline=started + BUDGET_SECONDS)
        row = {**case, "epsilon": c["epsilon"], "alpha": c["alpha"], "a": c["a"], "w": c["w"],
               "certificate_id": key, "certificate_applies": case["plant"] == "linear", **metrics}
        rows.append(row)
        np.savez_compressed(args.output / "trajectories" / (case["case_id"] + ".npz"), **arrays)
        if (index + 1) % 18 == 0:
            write_csv(args.output / "cases.csv", rows)
            print(f"Completed {index+1}/{len(plan)}; failures={sum(r['status']!='PASS' for r in rows)}", flush=True)
        if metrics["status"] == "FAIL_BUDGET" or time.monotonic() - started > BUDGET_SECONDS:
            manifest["status"] = "STOPPED_BUDGET"
            break
        if index + 1 == 216 and any(r["status"] != "PASS" for r in rows):
            manifest["status"] = "STOPPED_SENTINEL_FAILURE"
            break
    else:
        manifest["status"] = "COMPLETED"
    write_csv(args.output / "cases.csv", rows)
    summary, comparison = summarize(rows, certificates)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "matched_comparison.csv", comparison)
    manifest.update(completed_cases=len(rows), failures=sum(r["status"] != "PASS" for r in rows),
                    elapsed_seconds=time.monotonic() - started)
    write_json(args.output / "manifest.json", manifest)
    print(json.dumps({key: manifest[key] for key in ("status", "completed_cases", "failures", "elapsed_seconds")}, indent=2))
    if manifest["status"] != "COMPLETED" or manifest["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
