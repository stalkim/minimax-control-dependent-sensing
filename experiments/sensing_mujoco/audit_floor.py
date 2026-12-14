"""Read-only audit of saved floor/cyclic study records.

No plant is rerun and no result file is changed.  The floored observer is
replayed independently from saved outputs; the older cyclic controller uses
its source-hashed implementation.  Finite peaks are not limsups, and observed
MuJoCo residuals are not uniform nonlinear model-error certificates.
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

try:
    from .vector_cyclic import CyclicController, build_maps
except ImportError:
    from vector_cyclic import CyclicController, build_maps


NOISE_IDS = ("zero", "constant_0", "constant_1", "alternating_0", "alternating_1", "witness")
INITIAL_IDS = ("zero", "angle_plus", "angle_minus")
STEPS, TAIL_START = 720, 648


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


class Checks:
    def __init__(self):
        self.counts, self.failures, self.maxima = {}, [], {}

    def check(self, category, condition, detail):
        record = self.counts.setdefault(category, {"checked": 0, "failed": 0})
        record["checked"] += 1
        if not bool(condition):
            record["failed"] += 1
            self.failures.append({"category": category, "detail": str(detail)})

    def maximum(self, category, value):
        self.maxima[category] = max(self.maxima.get(category, 0.0), float(value))

    def close(self, category, actual, expected, detail, rtol=1e-10, atol=1e-14):
        actual, expected = np.asarray(actual), np.asarray(expected)
        if actual.shape != expected.shape:
            self.check(category, False, f"{detail}: shapes {actual.shape} != {expected.shape}")
            return
        difference = np.max(np.abs(actual - expected)) if actual.size else 0.0
        self.maximum(category + "_max_abs_difference", difference)
        self.check(category, np.allclose(actual, expected, rtol=rtol, atol=atol), detail)

    def upper(self, category, actual, limit, detail, rtol=1e-9, atol=1e-14):
        actual, limit = np.asarray(actual), np.asarray(limit)
        excess = np.max(actual - limit) if actual.size else 0.0
        self.maximum(category + "_max_positive_excess", max(0.0, excess))
        self.check(category, np.all(actual <= limit + atol + rtol * np.abs(limit)), detail)


def independent_floor_bounds(A, b, C, K, L, selected):
    """Recompute matrix sums/tails, without importing floor.py/certificate."""
    n = len(b)
    F = np.block([[A + b[:, None] @ K, -b[:, None] @ K],
                  [np.zeros((n, n)), A - L @ C]])
    if np.max(np.abs(np.linalg.eigvals(F))) >= 1:
        raise ValueError("non-Schur frozen augmented matrix")
    m, J = int(selected["block"]), int(selected["terms"])
    powers = [np.eye(2 * n)]
    for _ in range(J):
        powers.append(powers[-1] @ F)
    theta = np.linalg.norm(powers[m], 2)
    if not 0 <= theta < 1 or J % m:
        raise ValueError("invalid contraction/tail indices")
    D = np.r_[np.eye(n), np.eye(n)]
    G = (np.r_[b, np.zeros(n)][:, None], np.r_[np.zeros_like(L), -L], D)
    answer = {"F": F, "theta": theta}
    for name, H in (("x", np.c_[np.eye(n), np.zeros((n, n))]), ("v", np.c_[K, -K])):
        partial = np.array([sum(np.linalg.norm(H @ P @ B, 2) for P in powers[:J]) for B in G])
        tails = np.array([np.linalg.norm(H, 2) * np.linalg.norm(powers[J], 2)
                          * sum(np.linalg.norm(P @ B, 2) for P in powers[:m]) / (1 - theta)
                          for B in G])
        initial = max(max(np.linalg.norm(H @ P @ D, 2) for P in powers[:J]),
                      np.linalg.norm(H, 2) * np.linalg.norm(powers[J], 2)
                      * max(np.linalg.norm(P @ D, 2) for P in powers[:m]))
        answer["gains_" + name] = (partial + tails) * (1 + 1e-10)
        answer["tails_" + name] = tails
        answer["initial_" + name] = initial * (1 + 1e-10)
    return answer


def robust_bounds(coefficients, X, alpha, epsilon, a, beta, w):
    """Independent scalar small-gain elimination, including startup terms."""
    gx, gv = coefficients["gains_x"], coefficients["gains_v"]
    mx, mv = coefficients["initial_x"], coefficients["initial_v"]
    rho = a * gx[2] + beta * gv[2]
    if alpha <= 0 or min(a, beta, w, epsilon, X) < 0 or rho >= 1:
        raise ValueError("unadmitted floor/uncertainty parameters")
    base_x = gx[0] * alpha + gx[1] * epsilon / alpha
    base_v = gv[0] * alpha + gv[1] * epsilon / alpha
    recurrent_r = (a * base_x + beta * (base_v + alpha) + w) / (1 - rho)
    all_r = (a * (mx * X + base_x) + beta * (mv * X + base_v + alpha) + w) / (1 - rho)
    return {"rho": float(rho), "radius": float(base_x + gx[2] * recurrent_r),
            "all_state": float(mx * X + base_x + gx[2] * all_r),
            "all_input": float(max(alpha, mv * X + base_v + gv[2] * all_r)),
            "asymptotic_input": float(max(alpha, base_v + gv[2] * recurrent_r))}


def expected_cases():
    matched = set(itertools.product(("matched",), range(9), INITIAL_IDS, NOISE_IDS,
                                    ("cyclic", "floor"), ("linear", "mujoco"), ("nominal",)))
    extended = set(itertools.product(("extended",), range(5), INITIAL_IDS, NOISE_IDS,
                                     ("floor",), ("linear",),
                                     ("nominal", "additive", "relative", "combined")))
    extended |= set(itertools.product(("extended",), range(5), INITIAL_IDS, NOISE_IDS,
                                      ("floor",), ("mujoco",), ("nominal",)))
    return matched | extended


def case_key(row):
    return (row["family"], int(row["noise_index"]), row["initial_id"], row["noise_id"],
            row["controller"], row["plant"], row["regime"])


def is_sentinel(row):
    endpoints = (0, 8) if row["family"] == "matched" else (0, 4)
    return row["initial_id"] != "zero" and int(row["noise_index"]) in endpoints


def replay_floor(A, b, C, K, L, alpha, observations):
    xhat, commands = np.zeros(len(b)), []
    for y in observations:
        v = (K @ xhat).item()
        u = max(v, alpha) if v >= 0 else min(v, -alpha)
        commands.append(u)
        xhat = A @ xhat + b * u + L @ (y / u - C @ xhat)
    return np.asarray(commands)


def cyclic_all_state_bound(maps, X, alpha, epsilon):
    first = []
    for P, z, T in zip(maps.P, maps.z, maps.T):
        noise = sum(np.linalg.norm(T[:, j * maps.d:(j + 1) * maps.d], 2)
                    for j in range(maps.n))
        first.append(np.linalg.norm(P, 2) * X + np.linalg.norm(z) * alpha + epsilon / alpha * noise)
    return max(max(first), maps.Q * alpha + maps.L * epsilon / alpha)


def audit_case(run, row, design, K, L, maps, coefficients, checks):
    case_id = row["case_id"]
    path = run / "trajectories" / (case_id + ".npz")
    with np.load(path, allow_pickle=False) as saved:
        arrays = {name: saved[name].copy() for name in saved.files}
    n, d = maps.n, maps.d
    shape_map = {"states": (STEPS + 1, n), "commands": (STEPS,),
                 "observations": (STEPS, d), "errors": (STEPS, d),
                 "actual_disturbance": (STEPS, n), "model_residuals": (STEPS,),
                 "native_max_position": (STEPS,), "native_max_angle": (STEPS,),
                 "native_limit_events": (STEPS,), "native_warning_count": (STEPS,),
                 "native_steps_completed": (STEPS,), "command_applied": (STEPS,),
                 "total_residual_vectors": (STEPS, n)}
    shape_ok = all(name in arrays and arrays[name].shape == shape for name, shape in shape_map.items())
    checks.check("array_shapes", shape_ok, case_id)
    if not shape_ok:
        return None
    done, attempted = int(row["completed_steps"]), int(row["attempted_steps"])
    success = row["status"] == "PASS"
    checks.check("completed_steps", 0 <= done <= attempted <= STEPS
                 and (not success or done == attempted == STEPS), case_id)
    if not 0 <= done <= STEPS:
        return None
    checks.check("completed_command_applied", np.all(arrays["command_applied"][:done]), case_id)
    checks.check("unattempted_command_not_applied", not np.any(arrays["command_applied"][attempted:]), case_id)
    checks.check("unattempted_command_not_fabricated", np.all(np.isnan(arrays["commands"][attempted:])), case_id)
    x = arrays["states"][:done + 1]
    u, y, e, residual_norm, w = (arrays[key][:done] for key in
                                ("commands", "observations", "errors", "model_residuals", "actual_disturbance"))
    finite = all(np.isfinite(value).all() for value in (x, u, y, e, residual_norm, w))
    checks.check("finite_completed_prefix", finite, case_id)
    if not finite:
        return None
    X, U = float(design["X"]), float(design["U"])
    epsilon, alpha, a, w_cap = (float(row[key]) for key in ("epsilon", "alpha", "a", "w"))
    beta = float(row.get("beta", 0.0))
    initial = np.zeros(n)
    if row["initial_id"] != "zero":
        initial[1] = X if row["initial_id"] == "angle_plus" else -X
    checks.close("declared_initial", x[0], initial, case_id, rtol=0, atol=0)
    checks.upper("initial_ball", np.linalg.norm(x[0]), X, case_id)
    checks.upper("hard_input_cap", np.abs(u), U, case_id, rtol=0, atol=0)
    checks.upper("sensor_error_balls", np.linalg.norm(e, axis=1), epsilon, case_id,
                 rtol=1e-12, atol=1e-30)
    checks.close("measurement_identity", y, u[:, None] * (x[:-1] @ maps.C.T) + e,
                 case_id, rtol=2e-13, atol=1e-25)
    if row["noise_id"] != "witness":
        expected_e = np.zeros_like(e)
        if row["noise_id"] != "zero":
            sign = (-1.0) ** np.arange(done) if row["noise_id"].startswith("alternating") else 1.0
            expected_e[:, int(row["noise_id"][-1])] = epsilon * sign
        checks.check("declared_noise_history", np.array_equal(e, expected_e), case_id)
    else:
        # Verify structure independently of the saved witness vector.
        times = np.arange(done)
        checks.check("witness_zero_steering_errors", np.array_equal(
            e[times % maps.N >= maps.n], np.zeros_like(e[times % maps.N >= maps.n])), case_id)
        if done > 2 * maps.N:
            checks.check("witness_two_block_period", np.array_equal(e[2 * maps.N:], e[:-2 * maps.N]), case_id)

    if row["controller"] == "floor":
        replay = replay_floor(maps.A, maps.b, maps.C, K, L, alpha, y)
        checks.upper("nonzero_gain_floor", alpha, np.abs(u), case_id, rtol=0, atol=0)
        checks.upper("normalized_error_bound", np.linalg.norm(e / u[:, None], axis=1),
                     epsilon / alpha, case_id, rtol=1e-12, atol=1e-24)
    else:
        controller = CyclicController(maps, alpha, 0.0)
        replay = []
        for observation in y:
            replay.append(controller.command())
            controller.observe(observation)
        replay = np.asarray(replay)
    checks.close("causal_output_only_replay", u, replay, case_id, rtol=1e-11, atol=1e-13)

    predicted = x[:-1] @ maps.A.T + u[:, None] * maps.b
    total_residual = x[1:] - predicted
    checks.close("saved_total_residual_vector", arrays["total_residual_vectors"][:done], total_residual,
                 case_id, rtol=1e-9, atol=1e-14)
    checks.close("saved_model_residual_norm", residual_norm,
                 np.linalg.norm(total_residual, axis=1), case_id, rtol=1e-9, atol=1e-14)
    checks.upper("declared_process_error_bound", np.linalg.norm(w, axis=1),
                 a * np.linalg.norm(x[:-1], axis=1) + beta * np.abs(u) + w_cap,
                 case_id, rtol=1e-11, atol=1e-25)
    if row["plant"] == "linear":
        expected_w = np.zeros_like(w)
        for t in range(done):
            p = maps.A @ x[t] + maps.b * u[t]
            direction = p / np.linalg.norm(p) if np.linalg.norm(p) > 0 else np.eye(n)[1]
            expected_w[t] = (a * np.linalg.norm(x[t]) + w_cap) * direction
        checks.close("declared_disturbance_history", w, expected_w, case_id, rtol=1e-11, atol=1e-25)
        dynamics_error = np.linalg.norm(total_residual - w, axis=1)
        scale = (np.linalg.norm(x[1:], axis=1) + np.linalg.norm(x[:-1], axis=1) * np.linalg.norm(maps.A, 2)
                 + np.abs(u) * np.linalg.norm(maps.b) + np.linalg.norm(w, axis=1))
        checks.upper("linear_transition_identity", dynamics_error,
                     128 * np.finfo(float).eps * np.maximum(1e-12, scale),
                     case_id, rtol=0, atol=0)
        checks.maximum("linear_transition_max_abs_residual", np.max(dynamics_error, initial=0))
        if row["controller"] == "floor":
            sufficient = robust_bounds(coefficients, X, alpha, epsilon, a, beta, w_cap)
            input_bound, state_bound = sufficient["all_input"], sufficient["all_state"]
        else:
            input_bound = max(maps.input_bounds(X, alpha, epsilon, 0.0))
            state_bound = cyclic_all_state_bound(maps, X, alpha, epsilon)
        checks.upper("analytical_all_time_input", np.abs(u), input_bound, case_id)
        checks.upper("analytical_all_time_state", np.linalg.norm(x, axis=1), state_bound, case_id)
        checks.upper("analytical_input_admission", input_bound, U, case_id)
    else:
        checks.check("nonlinear_no_external_disturbance", np.array_equal(w, np.zeros_like(w)), case_id)
        checks.maximum("nonlinear_observed_residual_max", np.max(residual_norm, initial=0))

    norms, disturbance_norms = np.linalg.norm(x, axis=1), np.linalg.norm(w, axis=1)
    attempted_u = arrays["commands"][:attempted]
    finite_attempted_u = attempted_u[np.isfinite(attempted_u)]
    metrics = {"max_state": np.max(norms), "max_input": np.max(np.abs(finite_attempted_u), initial=0),
               "max_model_residual": np.max(residual_norm, initial=0),
               "max_disturbance": np.max(disturbance_norms, initial=0)}
    if success:
        metrics.update(tail_peak=np.max(norms[TAIL_START:]),
                       tail_model_residual=np.max(residual_norm[TAIL_START:]),
                       tail_disturbance=np.max(disturbance_norms[TAIL_START:]))
    else:
        checks.check("failed_tail_metrics_not_reported", all(row[key] == "" for key in
                     ("tail_peak", "tail_model_residual", "tail_disturbance")), case_id)
    for key, value in metrics.items():
        checks.close("finite_window_metrics", float(row[key]), value, case_id + ":" + key,
                     rtol=1e-10, atol=1e-15)
    if row["plant"] == "mujoco":
        substeps = int(round(float(design["dt"]) / 0.01))
        pos, angle, events, warnings, native_steps = (arrays[key][:done] for key in
            ("native_max_position", "native_max_angle", "native_limit_events", "native_warning_count", "native_steps_completed"))
        checks.check("native_finite", np.isfinite(pos).all() and np.isfinite(angle).all(), case_id)
        checks.check("native_completed_steps", np.all(native_steps == substeps)
                     if success else np.all((native_steps > 0) & (native_steps <= substeps)), case_id)
        checks.check("native_domain", np.all(pos < 1.8) and np.all(angle < np.pi / 2), case_id)
        checks.check("native_no_active_constraints", np.all(events == 0), case_id)
        checks.check("native_no_warnings", np.all(warnings == 0), case_id)
        checks.upper("native_logged_endpoints", np.abs(x[1:, 0] * design["state_scale"][0]), pos, case_id)
        checks.upper("native_logged_endpoints", np.abs(x[1:, 1] * design["state_scale"][1]), angle, case_id)
        checks.close("native_metric", float(row["native_max_position"]), np.max(pos, initial=0), case_id)
        checks.close("native_metric", float(row["native_max_angle"]), np.max(angle, initial=0), case_id)
        checks.close("native_metric", int(row["native_limit_events"]), np.sum(events), case_id, rtol=0, atol=0)
        checks.close("native_metric", int(row["native_warning_count"]), np.max(warnings, initial=0), case_id,
                     rtol=0, atol=0)
        checks.maximum("native_max_position_m", np.max(pos, initial=0))
        checks.maximum("native_max_angle_rad", np.max(angle, initial=0))
    checks.maximum("all_cases_max_input", metrics["max_input"])
    return {"case_id": case_id, "initial": x[0], "errors": e, "metrics": metrics,
            "sha256": sha256(path), "completed_steps": done}


def audit(run):
    started = time.monotonic()
    run, base = Path(run).resolve(), Path(__file__).resolve().parent
    manifest_path = run / "manifest.json"
    manifest_hash = sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    rows = rows_csv(run / "cases.csv")
    summaries = rows_csv(run / "summary.csv")
    checks, notes = Checks(), []
    design = manifest["design"]
    A, b, C, K, L = (np.asarray(design[key], dtype=float) for key in ("A", "b", "C", "K", "L_observer"))
    maps = build_maps(A, b, C, design["H"])
    frozen = manifest["certificates"]
    checks.check("frozen_scope", design["delta"] == 0 and design["steps"] == STEPS
                 and design["tail_start"] == TAIL_START and design["tail_steps"] == 72, "active-only/full-time/tail")
    if "blocks" in design and design["blocks"] * maps.N != STEPS:
        notes.append({"type": "INHERITED_REFERENCE_FIELD", "field": "design.blocks",
                      "stored": design["blocks"], "actual_cyclic_blocks": STEPS // maps.N,
                      "meaning": "legacy reference field; actual run duration is design.steps=720"})
    if design.get("delta_passive", 0.0) != 0.0:
        notes.append({"type": "INHERITED_REFERENCE_FIELD", "field": "design.delta_passive",
                      "stored": design["delta_passive"], "actual_delta": design["delta"],
                      "meaning": "legacy prior-study field; this entire run uses active-only delta=0"})
    checks.close("output_channels", C, np.c_[np.eye(2), np.zeros((2, 2))], "C=[I2,0]", rtol=0, atol=0)
    source_checks = {}
    for name, frozen_hash in manifest["source_sha256"].items():
        snapshot = run / "source" / name
        current = base / name
        snapshot_hash = sha256(snapshot) if snapshot.exists() else None
        current_hash = sha256(current) if current.exists() else None
        checks.check("source_snapshot_hash", snapshot_hash == frozen_hash, name)
        if name in ("cyclic.py", "vector_cyclic.py"):
            checks.check("cyclic_replay_source_hash", current_hash == frozen_hash, name)
        source_checks[name] = {"snapshot_matches_frozen": snapshot_hash == frozen_hash,
                               "current_matches_frozen": current_hash == frozen_hash}
    source = manifest["source"]
    checks.close("native_interval", source["control_interval"], design["dt"], "selected dt", rtol=0, atol=0)
    checks.close("native_interval", source["native_dt"] * source["native_substeps_per_command"],
                 design["dt"], "native substeps", rtol=0, atol=1e-15)
    checks.close("physical_state_scale", source["state_scale_diagonal"], design["state_scale"], "normalization")
    checks.close("source_input_range", source["control_bounds"], [-design["U"], design["U"]], "input U")
    admission_path = run / "admission.json"
    checks.check("frozen_admission_hash", sha256(admission_path) == manifest["admission_sha256"], str(admission_path))
    admission = json.loads(admission_path.read_text())
    for name in ("A", "b", "C", "state_scale", "dt", "X", "U", "H"):
        checks.close("unchanged_source_design", design[name], admission["design"][name], name, rtol=0, atol=0)
    for name, value in (("K", K), ("L", L)):
        checks.close("admitted_gain", value, admission["selected"][name], name, rtol=0, atol=0)
    coefficients = independent_floor_bounds(A, b, C, K, L, admission["selected"])
    for name in ("gains_x", "gains_v", "initial_x", "initial_v", "tails_x", "tails_v", "theta"):
        checks.close("independent_convolution_coefficient", coefficients[name], design["floor_convolution"][name], name,
                     rtol=1e-12, atol=1e-15)
        checks.close("independent_convolution_coefficient", coefficients[name], admission["selected"][name], name,
                     rtol=1e-12, atol=1e-15)

    X, U = float(design["X"]), float(design["U"])
    cx = coefficients["gains_x"][2]
    a_test, w_test = 1 / (8 * cx), X * (1 - 1 / 8) / (8 * cx)
    checks.close("uncertainty_level_rule", [design["a_test"], design["w_test"], design["rho"], design["beta_unc"]],
                 [a_test, w_test, 1 / 8, 0.0], "prospective uncertainty budget")
    checks.close("matched_noise_grid", design["levels"]["matched"], admission["design"]["noise_levels"],
                 "no changed matched interval", rtol=0, atol=0)
    gx, gv = coefficients["gains_x"], coefficients["gains_v"]
    rho = a_test * cx
    ax, bx, cw = gx[0] / (1 - rho), gx[1] / (1 - rho), cx / (1 - rho)
    av, bv = gv[0] + gv[2] * a_test * gx[0] / (1 - rho), gv[1] + gv[2] * a_test * gx[1] / (1 - rho)
    mv = coefficients["initial_v"] + gv[2] * a_test * coefficients["initial_x"] / (1 - rho)
    vw = gv[2] / (1 - rho)
    beta_probe = np.sqrt(bx / ax)
    limits = [(X / 2 - cw * w_test) / (ax * beta_probe + bx / beta_probe),
              (U - mv * X - vw * w_test) / (av * beta_probe + bv / beta_probe), U / beta_probe]
    checks.close("extended_noise_rule", design["beta_probe"], beta_probe, "balanced robust coefficients")
    checks.close("extended_noise_rule", design["robust_root_limits"], limits, "all three admission limits")
    checks.close("extended_noise_rule", design["epsilon_robust_top"], min(limits) ** 2, "epsilon top")
    checks.close("extended_noise_grid", design["levels"]["extended"], min(limits) ** 2 * 10.0 ** -np.arange(5), "five levels")

    reference_path = run / "reference_manifest.json"
    if not reference_path.exists():
        reference_path = Path(admission["reference_manifest"])
        if not reference_path.is_absolute():
            reference_path = base.parents[1] / reference_path
    reference = None
    if reference_path.exists():
        checks.check("old_reference_hash", sha256(reference_path) == admission["reference_sha256"], str(reference_path))
        reference = json.loads(reference_path.read_text())
    else:
        notes.append("Prior manifest unavailable: direct old-witness byte comparison not performed.")
    for key, witness in manifest["witnesses"].items():
        family, index = key.rsplit("_e", 1)
        epsilon = design["levels"][family][int(index)]
        vector = np.asarray(witness["vector"]).reshape(2, maps.n, maps.d)
        checks.upper("frozen_witness_balls", np.linalg.norm(vector, axis=2), 1.0, key, rtol=0, atol=0)
        checks.close("cyclic_witness_reference_alpha", witness["cyclic_reference_alpha"],
                     np.sqrt(maps.L * epsilon / maps.Q), key)
        if family == "matched" and reference is not None:
            previous = [r for r in reference["bounds"] if r["mode"] == "active" and r["epsilon"] == epsilon]
            checks.check("old_witness_unique", len(previous) == 1, key)
            if len(previous) == 1:
                checks.check("old_witness_preserved", np.array_equal(np.asarray(witness["vector"]),
                             np.asarray(previous[0]["witness_vector"])), key)

    for key, entry in frozen.items():
        epsilon, alpha, a, w = (float(entry[name]) for name in ("epsilon", "alpha", "a", "w"))
        checks.close("certificate_noise_grid", epsilon, design["levels"][entry["family"]][entry["noise_index"]], key)
        checks.check("certificate_active_only", entry["delta"] == entry["beta_unc"] == 0.0, key)
        if entry["controller"] == "floor":
            checks.close("floor_probe_rule", alpha, beta_probe * np.sqrt(epsilon), key)
            expected = robust_bounds(coefficients, X, alpha, epsilon, a, 0.0, w)
            common = robust_bounds(coefficients, X, alpha, epsilon, a_test, 0.0, w_test)
            for name in ("radius", "all_state", "all_input", "asymptotic_input"):
                checks.close("specific_floor_certificate", entry["specific"][name], expected[name], key + ":" + name)
                checks.close("common_floor_certificate", entry["common_uncertainty_budget"][name], common[name], key + ":" + name)
            governing = expected if entry["family"] == "matched" else common
            checks.upper("floor_input_certificate_admission", governing["all_input"], U, key)
        else:
            inputs = maps.input_bounds(X, alpha, epsilon, 0.0)
            expected = {"radius": maps.Q * alpha + maps.L * epsilon / alpha,
                        "all_state": cyclic_all_state_bound(maps, X, alpha, epsilon),
                        "all_input": max(inputs), "I0": inputs.I0, "Ir": inputs.Ir}
            for name, value in expected.items():
                checks.close("specific_cyclic_certificate", entry["specific"][name], value, key + ":" + name)
            checks.upper("cyclic_input_certificate_admission", max(inputs), U, key)

    plan = manifest["case_plan"]
    expected = expected_cases()
    certificate_keys = {f"{r['family']}_e{r['noise_index']}_{r['controller']}_{r['regime']}" for r in plan}
    checks.check("certificate_coverage", set(frozen) == certificate_keys and len(frozen) == 38,
                 "exactly the 38 planned coefficient/regime certificates")
    checks.check("frozen_factorial_plan", len(plan) == len({case_key(r) for r in plan}) == 1098
                 and {case_key(r) for r in plan} == expected, "1098 declared cases")
    checks.check("sentinel_design", sum(is_sentinel(r) for r in plan) == 216
                 and all(is_sentinel(r) for r in plan[:216])
                 and not any(is_sentinel(r) for r in plan[216:]), "all sentinels precede other cases")
    checks.check("retained_case_order", [r["case_id"] for r in rows] == [r["case_id"] for r in plan[:len(rows)]],
                 "executed prefix retained, with no replacement")
    checks.check("retained_case_count", len(rows) == manifest["completed_cases"]
                 == len(list((run / "trajectories").glob("*.npz"))), "manifest/CSV/NPZ counts")
    failed_cases = sum(r["status"] != "PASS" for r in rows)
    checks.check("retained_failure_count", failed_cases == manifest["failures"], "retained failures")
    if manifest["status"] == "COMPLETED":
        checks.check("complete_design", {case_key(r) for r in rows} == expected and len(rows) == 1098, "complete run")
    else:
        notes.append("Partial/stopped run: no full-design completion is asserted.")
    pairs, record_hashes, recomputed_metrics = {}, {}, {}
    for row in rows:
        case_id = row["case_id"]
        key = f"{row['family']}_e{row['noise_index']}_{row['controller']}_{row['regime']}"
        checks.check("case_certificate_id", row["certificate_id"] == key, case_id)
        c = frozen[key]
        for name in ("epsilon", "alpha", "a", "w"):
            checks.close("case_certificate_parameters", float(row[name]), c[name], case_id + ":" + name, rtol=0, atol=0)
        checks.check("certificate_scope_label", row["certificate_applies"].lower() == str(row["plant"] == "linear").lower(), case_id)
        checks.check("sentinel_label", row["sentinel"].lower() == str(is_sentinel(row)).lower(), case_id)
        result = audit_case(run, row, design, K, L, maps, coefficients, checks)
        if result is None:
            continue
        record_hashes[case_id] = result["sha256"]
        recomputed_metrics[case_id] = result["metrics"]
        pair_key = (row["family"], row["noise_index"], row["initial_id"], row["noise_id"])
        if pair_key not in pairs:
            pairs[pair_key] = result
        else:
            previous = pairs[pair_key]
            checks.check("paired_identical_initial", np.array_equal(result["initial"], previous["initial"]), case_id)
            common_steps = min(result["completed_steps"], previous["completed_steps"])
            checks.check("paired_identical_errors", np.array_equal(result["errors"][:common_steps],
                         previous["errors"][:common_steps]), case_id)
        if row["noise_id"] == "witness":
            vector = np.asarray(manifest["witnesses"][f"{row['family']}_e{row['noise_index']}"]["vector"]).reshape(2, maps.n, maps.d)
            expected_e = np.zeros_like(result["errors"])
            for t in range(len(expected_e)):
                if t % maps.N < maps.n:
                    expected_e[t] = float(row["epsilon"]) * vector[(t // maps.N) % 2, t % maps.N]
            checks.check("saved_frozen_witness_history", np.array_equal(result["errors"], expected_e), case_id)

    group = lambda r: (r["family"], int(r["noise_index"]), r["controller"], r["plant"], r["regime"])
    checks.check("summary_group_coverage", {group(r) for r in summaries} == {group(r) for r in rows}
                 and len(summaries) == len({group(r) for r in summaries}), "all executed groups once")
    for row in summaries:
        members = [r for r in rows if group(r) == group(row)]
        passed = [r for r in members if r["status"] == "PASS"]
        checks.check("summary_counts", int(row["case_count"]) == len(members)
                     and int(row["failures"]) == len(members) - len(passed), str(group(row)))
        for name in ("tail_peak", "max_state", "max_input", "max_model_residual", "max_disturbance"):
            eligible = passed if name == "tail_peak" else members
            available = [recomputed_metrics[r["case_id"]][name] for r in eligible if r["case_id"] in recomputed_metrics]
            if available:
                checks.close("summary_metrics", float(row[name]), max(available), str(group(row)) + ":" + name)
        c = frozen[members[0]["certificate_id"]]
        for name in ("radius", "all_state", "all_input"):
            if row["plant"] == "linear":
                checks.close("summary_certificate", float(row["specific_" + name]), c["specific"][name], str(group(row)))
            else:
                checks.check("nonlinear_not_certified", row["specific_" + name] == "", str(group(row)))
        if row["plant"] == "mujoco":
            checks.check("nonlinear_not_certified", row["common_robust_radius"] == "", str(group(row)))
    comparisons = rows_csv(run / "matched_comparison.csv")
    for row in comparisons:
        candidates = {r["controller"]: r for r in summaries if r["family"] == "matched"
                      and r["noise_index"] == row["noise_index"] and r["plant"] == row["plant"]}
        checks.check("matched_comparison_pair", set(candidates) == {"floor", "cyclic"}, str(row))
        if set(candidates) != {"floor", "cyclic"}:
            continue
        floor_peak, cyclic_peak = (float(candidates[name]["tail_peak"]) for name in ("floor", "cyclic"))
        checks.close("matched_comparison_metric", [float(row["floor_group_tail_peak"]), float(row["cyclic_group_tail_peak"]),
                     float(row["floor_over_cyclic"])], [floor_peak, cyclic_peak, floor_peak / cyclic_peak],
                     f"e{row['noise_index']} {row['plant']}")
        complete = all(int(r["case_count"]) == 18 and int(r["failures"]) == 0 for r in candidates.values())
        checks.check("matched_comparison_completeness", row["comparison_complete"].lower() == str(complete).lower(), str(row))
    checks.check("manifest_unchanged_during_audit", sha256(manifest_path) == manifest_hash, str(manifest_path))
    record_hash_digest = hashlib.sha256(json.dumps(record_hashes, sort_keys=True).encode()).hexdigest()
    passed_status = "RECORD_INVARIANTS_PASS_WITH_NOTES" if notes else "RECORD_INVARIANTS_PASS"
    return {"status": passed_status if not checks.failures else "RECORD_CHECKS_FAILED",
            "run_status": manifest["status"], "run": str(run), "manifest_sha256": manifest_hash,
            "cases_audited": len(recomputed_metrics), "recorded_failed_cases": failed_cases,
            "paired_initial_error_groups": len(pairs), "checks": checks.counts,
            "failures": checks.failures, "maxima": checks.maxima, "source_hash_checks": source_checks,
            "record_hash_digest": record_hash_digest, "notes": notes,
            "limits": ["No MuJoCo trajectory was rerun.", "Finite 720-step metrics are not limsups.",
                       "Observed nonlinear residuals are not uniform model-error bounds.",
                       "Floating-point bound evaluation is not interval certification.",
                       "Cyclic replay shares its frozen implementation; floor replay is independently coded."],
            "elapsed_seconds": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    report = audit(args.run)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
