"""Sensitivity of the observer to the linearization step at the smallest common noise level."""

import numpy as np

from experiments.sensing_mujoco.floor import FloorController, certificate, gains
from experiments.sensing_mujoco.model import FD_STEPS, CartpolePlant, _jacobian
from experiments.sensing_mujoco.vector_cyclic import build_maps

from .records import admission, campaign_paths, manifest, poles, write_json


def as_design(jac, scale, c, horizon, weights, eps):
    A = jac[:, :4] * scale[None, :] / scale[:, None]
    b = jac[:, 4] / scale
    K, L = gains(A, b, c, *weights)
    cert = certificate(A, b, c, K, L)
    maps = build_maps(A, b, c, horizon)
    ax, bx, _ = cert.gains_x
    return (
        A,
        b,
        K,
        L,
        np.sqrt(bx / ax) * np.sqrt(eps),
        {
            "cyclic_upper": float(2 * np.sqrt(maps.Q * maps.L)),
            "observer_upper": float(2 * np.sqrt(ax * bx)),
            "spectral_radius": float(max(abs(np.linalg.eigvals(A)))),
            "observation_condition": float(np.linalg.cond(maps.observability)),
            "contraction": cert.theta,
            "feedback_poles": poles(A + np.outer(b, K)),
            "observer_poles": poles(A - L @ c),
        },
    )


def simulate(design, c, errors, x0, tail_start):
    A, b, K, L, alpha, _ = design
    ctrl = FloorController(A, b, c, K, L, alpha)
    x = np.array(x0)
    states = [x]
    v, u = [], []
    for err in errors:
        v.append((K @ ctrl.xhat).item())
        cmd = ctrl.command()
        u.append(cmd)
        ctrl.observe(cmd * (c @ x) + err)
        x = A @ x + b * cmd
        states.append(x)
    return np.array(u), np.array(v), np.linalg.norm(states[tail_start:], axis=1).max()


def switches(design, c):
    A, b, K, L, alpha, _ = design
    unit = K.ravel() / np.inner(K.ravel(), K.ravel())
    values = []
    for target in (-np.finfo(float).eps * alpha, 0, np.finfo(float).eps * alpha):
        ctrl = FloorController(A, b, c, K, L, alpha)
        ctrl.xhat = unit * target
        values.append({"v": float((K @ ctrl.xhat).item()), "u": ctrl.command()})
    return values


def compare_case(run, case, designs, c, tail_start):
    with np.load(run / "trajectories" / f"{case}.npz") as record:
        states, errors = record["states"], record["errors"]
        saved_commands = record["commands"]
    fine, coarse = (simulate(d, c, errors, states[0], tail_start) for d in designs)
    fine_commands, nominal, fine_peak = fine
    coarse_commands, _, coarse_peak = coarse
    flips = np.signbit(fine_commands) != np.signbit(coarse_commands)
    replay_flips = np.signbit(saved_commands) != np.signbit(fine_commands)
    return {
        "id": case,
        "peak_h_fine": fine_peak,
        "peak_h_coarse": coarse_peak,
        "saved_peak": np.linalg.norm(states[tail_start:], axis=1).max(),
        "fine_saved_sign_differences": int(replay_flips.sum()),
        "sign_differences": int(flips.sum()),
        "first_difference": int(np.argmax(flips)) if flips.any() else None,
        "smallest_nonzero_abs_v": np.abs(nominal[nominal != 0]).min(),
        "exact_zeros": int((nominal == 0).sum()),
        "max_abs_u_fine": abs(fine_commands).max(),
        "max_abs_u_coarse": abs(coarse_commands).max(),
    }


def generate(results, output):
    _, run = campaign_paths(results)
    data = manifest(run)
    design = data["design"]
    selected = admission(results, "observer")["selected"]
    weights = selected["input_weight"], selected["observer_weight"]
    c, scale = np.array(design["C"]), np.array(design["state_scale"])
    levels = design["levels"]["matched"]
    eps = levels[-1]
    plant = CartpolePlant(design["dt"])
    jac = [_jacobian(plant, h) for h in FD_STEPS]
    designs = [
        as_design(matrix, scale, c, design["H"], weights, eps) for matrix in (jac[-1], jac[-2])
    ]
    columns = [item[-1] for item in designs]
    run_ids = [
        case["case_id"]
        for case in data["case_plan"]
        if case["family"] == "matched"
        and case["noise_index"] == len(levels) - 1
        and case["controller"] == "floor"
        and case["plant"] == "linear"
    ]
    rows = [compare_case(run, case, designs, c, design["tail_start"]) for case in run_ids]
    maxima = [max(r[key] for r in rows) for key in ["peak_h_fine", "peak_h_coarse", "saved_peak"]]
    relative = {
        k: abs(columns[1][k] / columns[0][k] - 1)
        for k in [
            "cyclic_upper",
            "observer_upper",
            "spectral_radius",
            "observation_condition",
            "contraction",
        ]
    }
    report = {
        "scope": "Matched linear observer runs with identical initial states and errors at two differentiation steps.",
        "epsilon": eps,
        "step_fine": FD_STEPS[-1],
        "step_alternate": FD_STEPS[-2],
        "X": design["X"],
        "alpha_fine": designs[0][4],
        "cases": len(rows),
        "commands_per_case": design["steps"],
        "peak_window_states": [design["tail_start"], design["steps"]],
        "per_step_input_test": switches(designs[0], c),
        "fine_coefficients": columns[0],
        "alternate_coefficients": columns[1],
        "absolute_relative_changes": relative,
        "fine_tail_group_max": maxima[0],
        "alternate_tail_group_max": maxima[1],
        "saved_tail_group_max": maxima[2],
        "tail_max_rel_difference": float(abs(maxima[1] / maxima[0] - 1)),
        "sign_differences": sum(r["sign_differences"] for r in rows),
        "cases_with_differences": sum(r["sign_differences"] > 0 for r in rows),
        "fine_vs_archived_sign_differences": sum(r["fine_saved_sign_differences"] for r in rows),
        "per_case": rows,
        "fd_all_steps": list(FD_STEPS),
        "fd_successive_relative_inf": [
            float(np.linalg.norm(y - x, np.inf) / max(1, np.linalg.norm(y, np.inf)))
            for x, y in zip(jac, jac[1:])
        ],
    }
    write_json(output, report)
