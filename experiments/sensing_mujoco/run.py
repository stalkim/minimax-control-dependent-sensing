"""Run the cyclic controller with active and passive-assisted sensing."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from model import CartpolePlant
from vector_cyclic import CyclicController, all_policy_curve, build_maps

ERRORS = ("zero", "constant_0", "constant_1", "alternating_0", "alternating_1", "witness")
MODES = ("active", "passive")
PLANTS = ("linear", "mujoco")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def error_at(kind, step, maps, epsilon, witness):
    if kind == "witness":
        block, phase = divmod(step, maps.N)
        return epsilon * witness[block % 2, phase] if phase < maps.n else np.zeros(maps.d)
    error = np.zeros(maps.d)
    if kind != "zero":
        sign = (-1.0) ** step if kind.startswith("alternating") else 1.0
        error[int(kind[-1])] = epsilon * sign
    return error


def disturbance(predicted, state, a, w):
    amplitude = a * np.linalg.norm(state) + w
    norm = np.linalg.norm(predicted)
    if norm > 0:
        return amplitude * predicted / norm
    result = np.zeros_like(state)
    result[1] = amplitude
    return result


def check_state(physical):
    if not np.all(np.isfinite(physical)):
        raise ValueError("nonfinite state")
    if abs(physical[0]) >= 1.8 or abs(physical[1]) >= np.pi / 2:
        raise ValueError("cart rail or upright angle limit reached")


def native_step(plant, command):
    """Hold the command and inspect every native integration endpoint."""
    physics = plant.physics
    physics.set_control(np.array([command]))
    max_position = max_angle = 0.0
    for substep in range(1, plant.substeps + 1):
        physics.step(nstep=1)
        physical = plant.state()
        check_state(physical)
        limits = int(physics.data.nefc > 0)
        warnings = int(np.sum(physics.data.warning.number))
        if limits or warnings:
            raise RuntimeError("MuJoCo constraint or warning during command")
        max_position = max(max_position, abs(physical[0]))
        max_angle = max(max_angle, abs(physical[1]))
    return physical, max_position, max_angle, limits, warnings, substep


def simulate(
    maps,
    scale,
    plant,
    controller,
    kind,
    initial,
    epsilon,
    noise_id,
    witness,
    steps,
    tail_steps,
    *,
    delta=0.0,
    a=0.0,
    w=0.0,
    record_process=False,
):
    """The controller chooses u before receiving the current measurement."""
    states = np.empty((steps + 1, maps.n))
    commands = np.empty(steps)
    errors = np.empty((steps, maps.d))
    observations = np.empty_like(errors)
    residuals = np.empty(steps)
    positions = np.full(steps, np.nan)
    angles = np.full(steps, np.nan)
    process = np.zeros((steps, maps.n))
    predictions = np.empty_like(process)
    limits = np.zeros(steps, dtype=int)
    warnings = np.zeros(steps, dtype=int)
    completed = np.zeros(steps, dtype=int)
    nonlinear = kind == "mujoco"
    if nonlinear:
        if a or w:
            raise ValueError("external disturbances apply only to the linear model")
        plant.reset(scale * initial)
    states[0] = initial

    for t in range(steps):
        state = states[t]
        u = controller.command()
        if not np.isfinite(u) or abs(u) > 1:
            raise ValueError(f"step {t}: inadmissible command {u}")
        error = error_at(noise_id, t, maps, epsilon, witness)
        if not np.linalg.norm(error) <= epsilon * (1 + 1e-12):
            raise ValueError(f"step {t}: measurement error outside its ball")
        y = (delta + u) * (maps.C @ state) + error
        controller.observe(y)
        commands[t], errors[t], observations[t] = u, error, y
        predicted = maps.A @ state + maps.b * u
        predictions[t] = predicted
        if nonlinear:
            physical, positions[t], angles[t], limits[t], warnings[t], completed[t] = native_step(
                plant, u
            )
            states[t + 1] = physical / scale
        else:
            if record_process or a or w:
                process[t] = disturbance(predicted, state, a, w)
            states[t + 1] = predicted + process[t]
            check_state(states[t + 1] * scale)
        residuals[t] = np.linalg.norm(states[t + 1] - predicted)

    start = steps - tail_steps
    norms = np.linalg.norm(states, axis=1)
    arrays = {
        "states": states,
        "commands": commands,
        "observations": observations,
        "errors": errors,
        "model_residuals": residuals,
        "native_max_position": positions,
        "native_max_angle": angles,
        "native_limit_events": limits,
    }
    metrics = {
        "status": "PASS",
        "reason": "",
        "completed_steps": steps,
        "tail_peak": norms[start:].max(),
        "max_state": norms.max(),
        "max_input": np.abs(commands).max(),
        "max_model_residual": residuals.max(),
        "tail_model_residual": residuals[start:].max(),
        "native_limit_events": int(limits.sum()),
        "native_max_position": positions.max() if nonlinear else "",
        "native_max_angle": angles.max() if nonlinear else "",
    }
    if record_process:
        process_norm = np.linalg.norm(process, axis=1)
        arrays.update(
            actual_disturbance=process,
            total_residual_vectors=states[1:] - predictions,
            native_warning_count=warnings,
            native_steps_completed=completed,
            command_applied=np.isfinite(commands),
        )
        metrics.update(
            attempted_steps=steps,
            partial_native_steps=0,
            native_warning_count=int(warnings.max()),
            max_disturbance=process_norm.max(),
            tail_disturbance=process_norm[start:].max(),
        )
    return metrics, arrays


def prepare(admission):
    choice = admission["selected"]
    model = admission["models"][str(choice["dt"])]
    A, b, C, scale = (np.asarray(model[key]) for key in ("A", "b", "C", "scale"))
    maps = build_maps(A, b, C, choice["H"])
    levels = choice["epsilon_top"] * 10.0 ** (-np.arange(9) / 2)
    passive = float(np.sqrt(maps.L * levels[4] / maps.Q))
    X = admission["initial_radius"]
    design = {
        "dt": choice["dt"],
        "H": maps.H,
        "N": maps.N,
        "n": maps.n,
        "d": maps.d,
        "X": X,
        "U": 1.0,
        "epsilon_top": choice["epsilon_top"],
        "delta_passive": passive,
        "state_scale": scale.tolist(),
        "output": choice["output"],
        "noise_levels": levels.tolist(),
        "blocks": 12,
        "Q": maps.Q,
        "L": maps.L,
        "A": model["A"],
        "b": model["b"],
        "C": model["C"],
    }
    bounds, witnesses = {}, {}
    for k, eps in enumerate(levels):
        for mode in MODES:
            delta = 0.0 if mode == "active" else passive
            alpha = maps.bound_optimal_alpha(eps, delta)
            ib = maps.input_bounds(X, alpha, eps, delta)
            if not ib.admissible(design["U"]):
                raise ValueError("cyclic design exceeds input limit")
            witness = maps.feasible_witness(alpha, eps, delta)
            witnesses[k, mode] = witness.vector.reshape(2, maps.n, maps.d)
            bounds[k, mode] = {
                "epsilon": float(eps),
                "mode": mode,
                "alpha": alpha,
                "delta": delta,
                "I0": ib.I0,
                "Ir": ib.Ir,
                "lower_bound": float(all_policy_curve(design, eps, delta)),
                "upper_bound": maps.upper_bound(alpha, eps, delta),
                "witness_radius": witness.radius_feasible,
                "witness_phase": int(witness.phase),
                "witness_vector": witness.vector.tolist(),
                "witness_converged": bool(witness.converged),
            }
    return design, maps, scale, bounds, witnesses


def summarize(rows, bounds):
    summary = []
    for (k, mode), bound in bounds.items():
        for kind in PLANTS:
            group = [
                r for r in rows if (r["noise_index"], r["mode"], r["plant"]) == (k, mode, kind)
            ]
            if not group:
                continue
            summary.append(
                {
                    "epsilon": bound["epsilon"],
                    "mode": mode,
                    "plant": kind,
                    "case_count": len(group),
                    "failures": 0,
                    "tail_peak": max(r["tail_peak"] for r in group),
                    "max_input": max(r["max_input"] for r in group),
                    "max_model_residual": max(r["max_model_residual"] for r in group),
                    **{
                        name: bound[name] if kind == "linear" else ""
                        for name in ("lower_bound", "upper_bound", "witness_radius")
                    },
                }
            )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design, maps, scale, bounds, witnesses = prepare(json.loads(args.admission.read_text()))
    plant = CartpolePlant(design["dt"])
    args.output.mkdir(parents=True)
    (args.output / "trajectories").mkdir()
    initials = {"zero": np.zeros(maps.n)}
    for axis, vector in enumerate(design["X"] * np.eye(maps.n)):
        initials[f"axis{axis}_plus"] = vector
        initials[f"axis{axis}_minus"] = -vector

    rows = []
    levels = range(len(design["noise_levels"]))
    for k, initial_id, noise_id, mode, kind in itertools.product(
        levels, initials, ERRORS, MODES, PLANTS
    ):
        sentinel = k in (0, 8) and initial_id.startswith("axis1_")
        bound = bounds[k, mode]
        case_id = f"e{k}_{initial_id}_{noise_id}_{mode}_{kind}"
        controller = CyclicController(maps, bound["alpha"], bound["delta"])
        metrics, arrays = simulate(
            maps,
            scale,
            plant,
            controller,
            kind,
            initials[initial_id],
            bound["epsilon"],
            noise_id,
            witnesses[k, mode],
            design["blocks"] * maps.N,
            2 * maps.N,
            delta=bound["delta"],
        )
        rows.append(
            {
                "case_id": case_id,
                "plant": kind,
                "mode": mode,
                "noise_index": k,
                "epsilon": bound["epsilon"],
                "initial_id": initial_id,
                "noise_id": noise_id,
                "sentinel": sentinel,
                **metrics,
            }
        )
        np.savez_compressed(args.output / "trajectories" / f"{case_id}.npz", **arrays)

    write_csv(args.output / "cases.csv", rows)
    write_csv(args.output / "summary.csv", summarize(rows, bounds))
    write_json(
        args.output / "manifest.json",
        {
            "status": "COMPLETED",
            "design": design,
            "source": plant.source_metadata(),
            "completed_cases": len(rows),
            "failures": 0,
            "bounds": list(bounds.values()),
        },
    )


if __name__ == "__main__":
    main()
