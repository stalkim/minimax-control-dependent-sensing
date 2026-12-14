"""Audit saved paired study records without rerunning either plant.

This is a separately implemented record/identity audit, not an independent
mathematical review.  Causal replay deliberately uses the source-hashed
controller, with saved observations as its only input.  The nonlinear plant is
never rerun and is never claimed to satisfy the linear theorem.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np

from vector_cyclic import CyclicController, all_policy_lower_bound, build_maps


ERROR_IDS = ("zero", "constant_0", "constant_1", "alternating_0", "alternating_1", "witness")
MODES = ("active", "passive")
PLANTS = ("linear", "mujoco")
BOUND_RTOL, BOUND_ATOL = 1e-8, 1e-12
METRIC_RTOL, METRIC_ATOL = 1e-10, 1e-15
ROUNDING_FACTOR = 128.0


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def audit(run, compare_run=None):
    started = time.monotonic()
    base = Path(__file__).resolve().parent
    run = run.resolve()
    manifest_path = run / "manifest.json"
    manifest_hash = sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "COMPLETED":
        raise ValueError("audit requires a completed full run; no partial audit is written")
    rows = read_csv(run / "cases.csv")
    summaries = read_csv(run / "summary.csv")
    design = manifest["design"]
    A, b, C = (np.asarray(design[key], dtype=float) for key in ("A", "b", "C"))
    n, d, H, N = (int(design[key]) for key in ("n", "d", "H", "N"))
    steps, X, U = int(design["blocks"]) * N, float(design["X"]), float(design["U"])
    tail_start = (int(design["blocks"]) - 2) * N
    maps = build_maps(A, b, C, H)
    checks, failures, notes = {}, [], []
    witness_diagnostics = []
    maxima = {}
    file_hashes = {}
    compared_arrays, changed_arrays = 0, []
    if compare_run is not None:
        compare_run = compare_run.resolve()
        prior_manifest = json.loads((compare_run / "manifest.json").read_text())
        if prior_manifest["design"] != design:
            raise ValueError("comparison run has a different frozen scientific design")

    def check(category, condition, detail):
        counters = checks.setdefault(category, {"checked": 0, "failed": 0})
        counters["checked"] += 1
        if not bool(condition):
            counters["failed"] += 1
            failures.append({"category": category, "detail": detail})

    def record(name, value):
        maxima[name] = max(maxima.get(name, 0.0), float(value))

    def close(category, actual, expected, detail, rtol=METRIC_RTOL, atol=METRIC_ATOL):
        actual, expected = np.asarray(actual), np.asarray(expected)
        discrepancy = float(np.max(np.abs(actual - expected))) if actual.size else 0.0
        record(category + "_max_abs_difference", discrepancy)
        check(category, np.allclose(actual, expected, rtol=rtol, atol=atol), detail)

    def upper(category, actual, limit, detail):
        actual, limit = np.asarray(actual), np.asarray(limit)
        excess = float(np.max(actual - limit)) if actual.size else 0.0
        record(category + "_max_positive_excess", max(0.0, excess))
        check(category, np.all(actual <= limit + BOUND_ATOL + BOUND_RTOL * np.abs(limit)), detail)

    initial_ids = ["zero"] + [f"axis{j}_{sign}" for j in range(n) for sign in ("plus", "minus")]
    expected_keys = set(itertools.product(range(len(design["noise_levels"])), initial_ids,
                                          ERROR_IDS, MODES, PLANTS))
    keys = [(int(r["noise_index"]), r["initial_id"], r["noise_id"], r["mode"], r["plant"])
            for r in rows]
    check("complete_design", len(expected_keys) == 1944, "expected factorial design must contain 1944 cases")
    check("complete_design", len(keys) == len(set(keys)) == len(expected_keys), "unique complete case count")
    check("complete_design", set(keys) == expected_keys, "all frozen case combinations retained")
    check("complete_design", manifest["planned_cases"] == manifest["completed_cases"] == len(rows),
          "manifest counts agree with cases.csv")
    check("complete_design", len(list((run / "trajectories").glob("*.npz"))) == len(rows), "NPZ count")
    check("complete_design", sum(r["status"] != "PASS" for r in rows) == manifest["failures"],
          "failure count, including any retained failed cases")
    check("dimensions", n == maps.n and d == maps.d and N == maps.N, "map dimensions")

    source_hashes = {}
    for name, frozen_hash in manifest["source_sha256"].items():
        path = base / name
        current_hash = sha256(path) if path.exists() else None
        snapshot_path = run / "source" / name
        snapshot_hash = sha256(snapshot_path) if snapshot_path.exists() else None
        source_hashes[name] = {"frozen_sha256": frozen_hash, "current_sha256": current_hash,
                               "current_matches_frozen": current_hash == frozen_hash,
                               "snapshot_sha256": snapshot_hash,
                               "snapshot_matches_frozen": snapshot_hash == frozen_hash}
        check("frozen_source_available", snapshot_hash == frozen_hash or current_hash == frozen_hash, name)
        if name in ("vector_cyclic.py", "cyclic.py"):
            check("replay_source_hash", current_hash == frozen_hash, name)
        elif current_hash != frozen_hash:
            notes.append({"type": "SOURCE_VERSION_DIFFERENCE", "file": name,
                          "meaning": "current source differs from frozen run hash; records remain unchanged"})
    source = manifest["source"]
    source_interval = source.get("control_interval")
    if source_interval != design["dt"]:
        notes.append({"type": "SOURCE_INTERVAL_MISMATCH", "design_interval": design["dt"],
                      "source_interval": source_interval,
                      "source_substeps": source.get("native_substeps_per_command"),
                      "meaning": "source metadata does not describe the selected command interval"})
    admission_path = Path(manifest["admission_path"])
    if not admission_path.is_absolute():
        admission_path = base.parents[1] / admission_path
    admission = json.loads(admission_path.read_text())
    check("admission_hash", sha256(admission_path) == manifest["admission_sha256"], str(admission_path))
    selected = admission["selected"]
    close("selected_design", design["dt"], selected["dt"], "dt", rtol=0, atol=0)
    close("selected_design", H, selected["H"], "H", rtol=0, atol=0)
    selected_model = admission["models"][str(selected["dt"])]
    for name, value in (("A", A), ("b", b), ("C", C)):
        close("selected_design", value, selected_model[name], name, rtol=0, atol=0)
    close("selected_design", design["state_scale"], selected_model["scale"], "scale", rtol=0, atol=0)
    close("map_constants", [maps.Q, maps.L], [design["Q"], design["L"]], "Q,L")

    bounds, certificate_audit = {}, []
    for entry in manifest["bounds"]:
        epsilon, alpha, delta = (float(entry[key]) for key in ("epsilon", "alpha", "delta"))
        indices = np.flatnonzero(np.array(design["noise_levels"]) == epsilon)
        check("certificate_grid", len(indices) == 1, f"epsilon={epsilon}")
        if len(indices) != 1:
            continue
        key = (int(indices[0]), entry["mode"])
        check("certificate_grid", key not in bounds, str(key))
        bounds[key] = entry
        sigma = delta + alpha
        close("probe_formula", alpha, maps.bound_optimal_alpha(epsilon, delta), str(key))
        close("passive_gain", delta, 0 if entry["mode"] == "active" else design["delta_passive"], str(key))
        # Re-evaluate product-ball row supports directly, not from saved gains.
        kx = np.linalg.norm(maps.Ss, axis=1)
        ka = np.abs(maps.Sa)
        k0 = np.linalg.norm(maps.Se.reshape(H, n, d), axis=2).sum(axis=1)
        joined = np.column_stack((maps.Ss @ maps.T[-1], maps.Se))
        kr = np.linalg.norm(joined.reshape(H, 2 * n, d), axis=2).sum(axis=1)
        I0 = max(alpha, float(np.max(X * kx + alpha * ka + epsilon / sigma * k0)))
        Ir = max(alpha, float(np.max(alpha * ka + epsilon / sigma * kr)))
        radius_upper = maps.Q * alpha + maps.L * epsilon / sigma
        close("input_certificates", [I0, Ir], [entry["I0"], entry["Ir"]], str(key))
        close("radius_upper", radius_upper, entry["upper_bound"], str(key))
        check("certificate_input_budget", I0 <= U and Ir <= U, str(key))
        lower = all_policy_lower_bound(A, b, C, epsilon, delta)
        close("all_policy_lower", lower.bound, entry["lower_bound"], str(key))
        vector = np.asarray(entry["witness_vector"])
        check("witness_shape", vector.shape == (2 * n * d,), str(key))
        norms = np.linalg.norm(vector.reshape(2 * n, d), axis=1)
        check("witness_error_balls", np.all(norms <= 1.0), str(key))
        phase = int(entry["witness_phase"])
        check("witness_phase", 0 <= phase < N, str(key))
        value = np.linalg.norm(alpha * maps.z[phase] + epsilon / sigma * maps.noise_maps[phase] @ vector)
        close("analytic_witness", value, entry["witness_radius"], str(key))
        upper("witness_below_upper", value, radius_upper, str(key))
        certificate_audit.append({"noise_index": key[0], "mode": key[1], "epsilon": epsilon,
                                  "I0": I0, "Ir": Ir, "upper": radius_upper,
                                  "analytic_witness": float(value), "lower": lower.bound})
    check("certificate_grid", len(bounds) == 2 * len(design["noise_levels"]), "complete bound grid")

    case_audit, pairs = [], {}
    machine_epsilon = np.finfo(float).eps
    for index, row in enumerate(rows):
        case_id = row["case_id"]
        key = (int(row["noise_index"]), row["mode"])
        cert = bounds[key]
        epsilon, alpha, delta = (float(cert[name]) for name in ("epsilon", "alpha", "delta"))
        sigma = delta + alpha
        path = run / "trajectories" / (case_id + ".npz")
        file_hashes[str(path.relative_to(run))] = sha256(path)
        with np.load(path, allow_pickle=False) as archive:
            states, commands, observations, errors, saved_residuals = (
                archive[name].copy() for name in ("states", "commands", "observations", "errors", "model_residuals"))
            native = {name: archive[name].copy() for name in
                      ("native_max_position", "native_max_angle", "native_limit_events") if name in archive.files}
        if compare_run is not None:
            previous_path = compare_run / "trajectories" / path.name
            with np.load(previous_path, allow_pickle=False) as previous:
                for name, array in (("states", states), ("commands", commands),
                                    ("observations", observations), ("errors", errors)):
                    compared_arrays += 1
                    old = previous[name]
                    difference = float(np.max(np.abs(array - old)))
                    record("comparison_" + name + "_max_abs_difference", difference)
                    equal = np.array_equal(array, old, equal_nan=True)
                    if not equal:
                        changed_arrays.append({"case_id": case_id, "array": name, "max_abs_difference": difference})
                    close("prior_run_" + name, array, old, case_id, rtol=BOUND_RTOL, atol=BOUND_ATOL)
        expected_shapes = ((steps + 1, n), (steps,), (steps, d), (steps, d), (steps,))
        check("array_shapes", all(array.shape == shape for array, shape in zip(
            (states, commands, observations, errors, saved_residuals), expected_shapes)), case_id)
        done = int(row["completed_steps"])
        check("completed_steps", 0 <= done <= steps and (row["status"] != "PASS" or done == steps), case_id)
        if not 0 <= done <= steps:
            continue
        states, commands, observations, errors, saved_residuals = (
            states[:done + 1], commands[:done], observations[:done], errors[:done], saved_residuals[:done])
        check("finite_saved_prefix", all(np.all(np.isfinite(value)) for value in
              (states, commands, observations, errors, saved_residuals)), case_id)
        if row["plant"] == "mujoco" and native:
            check("native_schema", len(native) == 3 and all(a.shape == (steps,) for a in native.values()), case_id)
            position = native["native_max_position"][:done]
            angle = native["native_max_angle"][:done]
            events = native["native_limit_events"][:done]
            check("native_finite", np.all(np.isfinite(position)) and np.all(np.isfinite(angle)), case_id)
            check("native_domain", np.all(position < 1.8) and np.all(angle < np.pi / 2), case_id)
            check("native_limit_events", np.all(events == 0), case_id)
            close("native_event_metric", int(events.sum()), int(row["native_limit_events"]), case_id, rtol=0, atol=0)
            close("native_position_metric", position.max(initial=0), float(row["native_max_position"]), case_id)
            close("native_angle_metric", angle.max(initial=0), float(row["native_max_angle"]), case_id)
            record("native_max_position_m", position.max(initial=0))
            record("native_max_angle_rad", angle.max(initial=0))
            check("native_includes_saved_endpoints", np.all(position + 1e-14 >= np.abs(states[1:, 0] * design["state_scale"][0]))
                  and np.all(angle + 1e-14 >= np.abs(states[1:, 1])), case_id)
        close("case_epsilon", float(row["epsilon"]), epsilon, case_id, rtol=0, atol=0)
        expected_initial = np.zeros(n)
        if row["initial_id"] != "zero":
            axis, sign = row["initial_id"].split("_")
            expected_initial[int(axis[4:])] = X * (1 if sign == "plus" else -1)
        close("initial_state", states[0], expected_initial, case_id, rtol=0, atol=0)
        upper("initial_ball", np.linalg.norm(states[0]), X, case_id)
        error_norms = np.linalg.norm(errors, axis=1)
        record("error_norm_over_epsilon", error_norms.max(initial=0) / epsilon)
        check("error_balls", np.all(error_norms <= epsilon * (1 + 32 * machine_epsilon)), case_id)
        generated_errors = np.zeros_like(errors)
        witness = np.asarray(cert["witness_vector"]).reshape(2, n, d)
        for t in range(done):
            noise_id = row["noise_id"]
            if noise_id == "witness":
                if t % N < n:
                    generated_errors[t] = epsilon * witness[(t // N) % 2, t % N]
            elif noise_id != "zero":
                generated_errors[t, int(noise_id[-1])] = epsilon * (
                    (-1.0 if t % 2 else 1.0) if noise_id.startswith("alternating") else 1.0)
        close("declared_error_history", errors, generated_errors, case_id, rtol=0, atol=0)
        upper("hard_input_budget", np.abs(commands), U, case_id)
        signal = (delta + commands[:, None]) * (states[:-1] @ C.T)
        output_residual = np.linalg.norm(observations - (signal + errors), axis=1)
        output_scale = np.maximum.reduce((np.linalg.norm(observations, axis=1),
                                         np.linalg.norm(signal, axis=1), error_norms,
                                         np.full(done, np.finfo(float).tiny)))
        allowed_output = ROUNDING_FACTOR * machine_epsilon * output_scale
        record("output_identity_max_residual", output_residual.max(initial=0))
        check("output_identity", np.all(output_residual <= allowed_output), case_id)

        # Fresh controller receives ONLY y; state, errors and x0 never enter.
        controller = CyclicController(maps, alpha, delta)
        replayed = np.empty(done)
        for t in range(done):
            replayed[t] = controller.command()
            controller.observe(observations[t])
        close("causal_measurement_only_replay", commands, replayed, case_id, rtol=0, atol=0)
        predicted = states[:-1] @ A.T + commands[:, None] * b
        residuals = np.linalg.norm(states[1:] - predicted, axis=1)
        prefix = "linear" if row["plant"] == "linear" else "nonlinear"
        record(prefix + "_max_model_residual", residuals.max(initial=0))
        close("saved_model_residual", saved_residuals, residuals, case_id)
        if row["plant"] == "linear":
            # Cancellation requires an operand-based scale, not ||Ax+bu||.
            arithmetic_scale = (np.linalg.norm(states[1:], axis=1)
                                + np.linalg.norm(A, 2) * np.linalg.norm(states[:-1], axis=1)
                                + np.linalg.norm(b) * np.abs(commands))
            check("linear_dynamics", np.all(residuals <= ROUNDING_FACTOR * machine_epsilon
                                             * np.maximum(arithmetic_scale, np.finfo(float).tiny)), case_id)
            upper("linear_startup_input", np.abs(commands[:N]), cert["I0"], case_id)
            upper("linear_recurrent_input", np.abs(commands[N:]), cert["Ir"], case_id)
            upper("linear_recurrent_state", np.linalg.norm(states[N:], axis=1), cert["upper_bound"], case_id)
            for phase in range(min(N, done + 1)):
                initial_support = np.linalg.norm(maps.P[phase], 2) * X
                noise_support = sum(np.linalg.norm(maps.T[phase, :, j*d:(j+1)*d], 2) for j in range(n))
                cap = initial_support + alpha * np.linalg.norm(maps.z[phase]) + epsilon / sigma * noise_support
                upper("linear_startup_state", np.linalg.norm(states[phase]), cap, f"{case_id}/{phase}")
            if row["noise_id"] == "witness":
                phase = int(cert["witness_phase"])
                at = np.arange(N + phase, done + 1, 2 * N)
                achieved = np.linalg.norm(states[at], axis=1)
                differences = achieved - cert["witness_radius"]
                threshold = BOUND_ATOL + BOUND_RTOL * abs(cert["witness_radius"])
                violations = np.abs(differences) > threshold
                record("witness_all_odd_blocks_max_abs_discrepancy", np.max(np.abs(differences), initial=0))
                record("witness_after_first_odd_block_max_abs_discrepancy", np.max(np.abs(differences[1:]), initial=0))
                record("witness_all_odd_blocks_max_relative_discrepancy",
                       np.max(np.abs(differences), initial=0) / cert["witness_radius"])
                witness_diagnostics.append({"case_id": case_id, "phase": phase,
                    "analytic_feasible_radius": cert["witness_radius"], "odd_block_state_indices": at.tolist(),
                    "signed_discrepancies": differences.tolist(), "original_numerical_threshold": threshold,
                    "threshold_violations": int(violations.sum()),
                    "post_first_odd_block_threshold_violations": int(violations[1:].sum())})
        else:
            # Diagnostic only: the nonlinear plant is outside the linear guarantee.
            if done >= tail_start:
                record("nonlinear_tail_model_residual", residuals[tail_start:].max(initial=0))
        norms = np.linalg.norm(states, axis=1)
        metrics = {"max_state": float(norms.max()), "max_input": float(np.abs(commands).max(initial=0)),
                   "max_model_residual": float(residuals.max(initial=0))}
        if row["status"] == "PASS":
            metrics.update(tail_peak=float(norms[tail_start:].max()),
                           tail_model_residual=float(residuals[tail_start:].max()))
        for name, value in metrics.items():
            close("case_metric_" + name, value, float(row[name]), case_id)
        item = {"case_id": case_id, "plant": row["plant"], "mode": row["mode"],
                "noise_index": int(row["noise_index"]), "status": row["status"], **metrics}
        case_audit.append(item)
        pair_key = (int(row["noise_index"]), row["initial_id"], row["noise_id"], row["mode"])
        if pair_key in pairs:
            previous = pairs[pair_key]
            check("paired_plant_identity", previous["plant"] != row["plant"], str(pair_key))
            close("paired_initials", states[0], previous["initial"], str(pair_key), rtol=0, atol=0)
            common = min(done, previous["done"])
            close("paired_errors", errors[:common], previous["errors"][:common], str(pair_key), rtol=0, atol=0)
            previous["matched"] = True
        else:
            pairs[pair_key] = {"plant": row["plant"], "initial": states[0], "errors": errors,
                               "done": done, "matched": False}
        if (index + 1) % 324 == 0:
            print(f"Audited {index + 1}/{len(rows)} saved cases; failed checks={len(failures)}", flush=True)
    check("pair_count", len(pairs) == 972 and all(pair["matched"] for pair in pairs.values()), "972 matched pairs")
    check("summary_count", len(summaries) == len(design["noise_levels"]) * 4, "36 summary rows")
    group_tails = {}
    for summary in summaries:
        epsilon = float(summary["epsilon"])
        indices = np.flatnonzero(np.array(design["noise_levels"]) == epsilon)
        if len(indices) != 1:
            check("summary_epsilon", False, str(epsilon))
            continue
        k = int(indices[0])
        group = [row for row in case_audit if row["noise_index"] == k and row["mode"] == summary["mode"]
                 and row["plant"] == summary["plant"]]
        passed = [row for row in group if row["status"] == "PASS"]
        check("summary_counts", len(group) == int(summary["case_count"]), str((k, summary["mode"], summary["plant"])))
        check("summary_counts", len(group) - len(passed) == int(summary["failures"]), "summary failures")
        for name in ("max_input", "max_model_residual"):
            close("summary_" + name, max(row[name] for row in group), float(summary[name]), str(k))
        if passed:
            peak = max(row["tail_peak"] for row in passed)
            close("summary_tail_peak", peak, float(summary["tail_peak"]), str(k))
            group_tails[k, summary["mode"], summary["plant"]] = peak
    group_comparison = []
    for k, mode, plant in sorted(group_tails):
        if plant == "linear":
            linear = group_tails[k, mode, "linear"]
            nonlinear = group_tails[k, mode, "mujoco"]
            relative = abs(nonlinear / linear - 1) if linear else None
            if relative is not None:
                record("group_tail_peak_max_relative_nonlinear_difference", relative)
            group_comparison.append({"noise_index": k, "mode": mode, "linear_group_peak": linear,
                                     "nonlinear_group_peak": nonlinear, "relative_difference": relative})
    strict_violations = sum(item["threshold_violations"] for item in witness_diagnostics)
    if strict_violations:
        notes.append({"type": "WITNESS_NUMERICAL_THRESHOLD_EXCEEDANCE",
                      "evaluated_odd_block_samples": sum(len(item["signed_discrepancies"]) for item in witness_diagnostics),
                      "original_threshold_violations": strict_violations,
                      "post_first_odd_block_violations": sum(item["post_first_odd_block_threshold_violations"] for item in witness_diagnostics),
                      "meaning": "raw discrepancies retained; original tolerance not relaxed; no boolean numeric-attainment PASS claimed"})
    check("unchanged_manifest", sha256(manifest_path) == manifest_hash, "manifest did not change during audit")
    for name in ("manifest.json", "cases.csv", "summary.csv", "traces.csv"):
        if (run / name).exists():
            file_hashes[name] = sha256(run / name)
    limitations = ["floating-point audit, not a new proof or interval certificate",
                   "finite last-two-block peaks are not limsup estimates",
                   "nonlinear residuals are diagnostics; linear guarantees are not transferred",
                   "controller replay shares implementation; no simulator truth is passed",
                   "numeric witness matching is reported unconditionally, not certified as exact"]
    if "native_domain" not in checks:
        limitations.append("no per-native-step constraint trace; saved observation endpoints alone cannot exclude intersample contact")
    else:
        limitations.append("native-step maxima/constraint counts are audited saved logs, not a second MuJoCo execution")
    return {"audit_status": "FAIL" if failures else ("RECORD_INVARIANTS_PASS_WITH_NOTES" if notes else "PASS"),
            "run": str(run), "case_count": len(rows), "matched_pair_count": len(pairs),
            "trajectory_performance_rerun": False,
            "scope": "saved-record identities, measured-only controller replay, bounds, metrics and pairing",
            "limitations": limitations,
            "tolerances": {"bounds_and_witness": {"rtol": BOUND_RTOL, "atol": BOUND_ATOL},
                           "saved_metrics": {"rtol": METRIC_RTOL, "atol": METRIC_ATOL},
                           "error_balls_relative": 32 * machine_epsilon,
                           "output_and_linear_dynamics_rounding_factor": ROUNDING_FACTOR,
                           "linear_roundoff_scale": "||x_next||+||A||_2||x||+||b||_2|u|; handles cancellation",
                           "causal_replay_and_pairing": "bitwise numerical equality"},
            "checks": checks, "measured_maxima": maxima, "failures": failures, "provenance_notes": notes,
            "source_hashes": source_hashes, "file_sha256": file_hashes,
            "audit_source_sha256": sha256(Path(__file__)),
            "certificate_recomputations": certificate_audit, "case_metric_recomputations": case_audit,
            "witness_numeric_diagnostics": witness_diagnostics,
            "group_tail_comparisons": group_comparison,
            "prior_run_comparison": {"run": str(compare_run) if compare_run is not None else None,
                                      "arrays_compared": compared_arrays,
                                      "bitwise_equal_arrays": compared_arrays - len(changed_arrays),
                                      "changed_arrays": changed_arrays},
            "elapsed_seconds": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-run", type=Path)
    args = parser.parse_args()
    output = args.output or args.run / "audit.json"
    if output.exists():
        raise FileExistsError(output)
    report = audit(args.run, args.compare_run)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("audit_status", "case_count", "matched_pair_count", "elapsed_seconds")}, indent=2))
    print(json.dumps(report["measured_maxima"], indent=2))
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
