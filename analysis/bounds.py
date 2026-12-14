"""Evaluate radius bounds, the periodic error and the recorded control effort."""

import numpy as np

from experiments.sensing_mujoco.floor import certificate
from experiments.sensing_mujoco.vector_cyclic import (
    CyclicController,
    all_policy_curve,
    build_maps,
)

from .records import campaign_paths, manifest, read_rows


def paired_effort(run, design):
    effort = {}
    for policy in ("cyclic", "floor"):
        case = f"matched_e0_angle_plus_alternating_0_{policy}_linear_nominal"
        with np.load(run / "trajectories" / f"{case}.npz") as record:
            commands = record["commands"]
        tail = commands[design["tail_start"] :]
        effort[policy] = {
            "case": case,
            "startup_peak": np.max(abs(commands[: design["N"]])),
            "tail_rms": np.sqrt(np.mean(tail**2)),
            "tail_mean_abs_du": np.mean(abs(np.diff(tail))),
        }
    return effort


def evaluate(results):
    cyclic, observer = campaign_paths(results)
    cyclic_run, observer_run = manifest(cyclic), manifest(observer)
    design = observer_run["design"]
    A, b, C, K, L = (np.array(design[k]) for k in ("A", "b", "C", "K", "L_observer"))
    X, U, eps = design["X"], design["U"], design["epsilon_top"]
    maps = build_maps(A, b, C, design["H"])
    cert = certificate(A, b, C, K, L)
    ax, bx, _ = cert.gains_x
    d0, df = np.sqrt(maps.L / maps.Q), np.sqrt(bx / ax)
    alpha = d0 * np.sqrt(eps)
    pair = np.zeros((2, maps.n, maps.d))
    pair[0, :, 1] = [-1, -1, 1, 1]
    pair[1] = -pair[0]
    phase = 9
    pair_coefficient = np.linalg.norm(
        d0 * maps.z[phase] + maps.noise_maps[phase] @ pair.ravel() / d0
    )
    expected = np.sqrt(eps) * pair_coefficient
    ctrl = CyclicController(maps, alpha, 0)
    x = np.array([0, X, 0, 0])
    peaks = []
    for t in range(maps.N * 6):
        block, i = divmod(t, maps.N)
        if block % 2 and i == phase:
            peaks.append(np.linalg.norm(x))
        u = ctrl.command()
        e = eps * pair[block % 2, i] if i < maps.n else np.zeros(maps.d)
        ctrl.observe(u * (C @ x) + e)
        x = A @ x + b * u
    inp = maps.input_bounds(X, alpha, eps, 0)
    obs = cert.bounds(X, df * np.sqrt(eps), eps)
    if max(*inp, obs["all_input"]) > U:
        raise ValueError("policy comparison outside common admissibility")
    cond = {}
    for key, mat in (("Gamma", maps.Gamma), ("O", maps.observability)):
        s = np.linalg.svd(mat, compute_uv=False)
        cutoff = max(mat.shape) * np.finfo(float).eps * s[0]
        cond[key] = {"rank": int((s > cutoff).sum()), "smin": s[-1], "smax": s[0], "cutoff": cutoff}

    groups = {
        (r["mode"], float(r["epsilon"]), r["plant"]): float(r["tail_peak"])
        for r in read_rows(cyclic / "summary.csv")
    }
    gaps = [
        abs(peak - groups[mode, e, "mujoco"]) / peak
        for (mode, e, plant), peak in groups.items()
        if plant == "linear"
    ]
    obs_coeff = 2 * np.sqrt(ax * bx)
    all_coeff = all_policy_curve(design, 1.0, 0)
    matched = read_rows(observer / "matched_comparison.csv")
    top = next(r for r in matched if int(r["noise_index"]) == 0 and r["plant"] == "linear")
    common_lower = all_policy_curve(design, eps, 0)
    return {
        "Q": maps.Q,
        "L": maps.L,
        "d0": d0,
        "observer_multiplier": df,
        "svd": cond,
        "epsilon_common": eps,
        "root_robust_constraints_state_input_floor": design["robust_root_limits"],
        "all_lower_coefficient": all_coeff,
        "observer_upper_coefficient": obs_coeff,
        "cyclic_pair_coefficient": pair_coefficient,
        "cyclic_upper_coefficient": 2 * np.sqrt(maps.Q * maps.L),
        "periodic_error": pair.tolist(),
        "phase_zero_based": phase,
        "pair_peak_predicted": expected,
        "pair_peaks_by_step": peaks,
        "max_pair_absolute_difference": np.max(np.abs(peaks - expected)),
        "pair_ratio_rhs": pair_coefficient / obs_coeff,
        "upper_to_lower_observer": obs_coeff / all_coeff,
        "common_input_bounds_cyclic": list(inp),
        "common_input_bound_observer": obs["all_input"],
        "nominal_observer_peak_upper": obs["all_state"],
        "nominal_initial_input_term": cert.initial_v * X,
        "robust_initial_input_term": design["combined_effective_coefficients"]["initial_v"] * X,
        "common_cyclic_startup_state_bound": observer_run["certificates"][
            "matched_e0_cyclic_nominal"
        ]["specific"]["all_state"],
        "max_relative_model_tail_gap": max(gaps),
        "matched_lower_ratios_cyclic_floor": [
            float(top[key]) / common_lower
            for key in ("cyclic_group_tail_peak", "floor_group_tail_peak")
        ],
        "cyclic_noise_over_gain_at_cap": eps / alpha,
        "paired_command_effort": paired_effort(observer, design),
        "observed_nominal_linear_cyclic_peak": max(
            float(r["max_state"]) for r in read_rows(cyclic / "cases.csv") if r["plant"] == "linear"
        ),
        "observed_followup_state_peak": max(
            float(r["max_state"]) for r in read_rows(observer / "summary.csv")
        ),
        "revised_first_study_curves": [
            {
                "epsilon": r["epsilon"],
                "delta": r["delta"],
                "mode": r["mode"],
                "all_policy_lower": all_policy_curve(design, r["epsilon"], r["delta"]),
                "linear_cyclic_upper": r["upper_bound"],
            }
            for r in cyclic_run["bounds"]
        ],
    }
