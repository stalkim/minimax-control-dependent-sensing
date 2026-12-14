"""Write portable design decisions, model matrices and numerical-library information."""

import csv
import platform
import sys

import numpy as np
import scipy

from .records import admission, campaign_paths, manifest, poles, write_json


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def selected(row, selection, keys):
    return all(row[key] == selection[key] for key in keys)


def cyclic_candidates(cyclic):
    rows = []
    for r in cyclic["rows"]:
        b0, br = r.get("input_first_at_top"), r.get("input_recurrent_at_top")
        rows.append(
            dict(
                dt=r["dt"],
                H=r["H"],
                decision=r["status"],
                selected=selected(r, cyclic["selected"], ["dt", "H"]),
                eps_top=r.get("epsilon_top"),
                K_R=r.get("radius_coefficient"),
                initial_input_floor=r.get("initial_input_floor"),
                reserve_at_cap=None if b0 is None else 1 - max(b0, br),
                left_inverse_residual=r.get("observability_inverse_residual"),
                right_inverse_residual=r.get("steering_inverse_residual"),
            )
        )
    return rows


def observer_candidates(observer):
    rows = []
    for r in observer["rows"]:
        bounds = r.get("bounds_top", {})
        rows.append(
            dict(
                input_weight=r["input_weight"],
                observer_weight=r["observer_weight"],
                selected=selected(r, observer["selected"], ["input_weight", "observer_weight"]),
                status=r["status"],
                reason=r.get("reason"),
                eps_top=r.get("epsilon_top"),
                K_R=r.get("radius_coefficient"),
                initial_input_floor=r.get("initial_input_floor"),
                reserve_at_cap=1 - bounds["all_input"] if bounds else None,
            )
        )
    return rows


def finite_differences(cyclic):
    models = []
    for dt, m in cyclic["models"].items():
        d = m["physical"]["diagnostics"]
        for h, change in zip(d["fd_steps"], [None] + d["fd_relative_changes"]):
            models.append(
                {
                    "dt": dt,
                    "h": h,
                    "successive_relative_inf": change,
                    "gate_finest_pair": d["fd_convergence_tolerance"],
                }
            )
    return models


def generate(results, output):
    cyclic = admission(results, "cyclic")
    observer = admission(results, "observer")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cyclic_candidates.csv", cyclic_candidates(cyclic))
    write_csv(output / "observer_candidates.csv", observer_candidates(observer))
    write_csv(output / "finite_differences.csv", finite_differences(cyclic))
    d = observer["design"]
    A, b, C = np.array(d["A"]), np.array(d["b"]), np.array(d["C"])
    r = observer["selected"]
    K, L = np.array(r["K"]), np.array(r["L"])
    cyclic_run, _ = campaign_paths(results)
    actual = manifest(cyclic_run)["source"]
    model = {
        "normalized_coordinates": True,
        "order": ["cart position", "upright pole angle", "cart velocity", "pole angular velocity"],
        "A": A.tolist(),
        "b": b.tolist(),
        "Cbar": C.tolist(),
        "D": np.diag(d["state_scale"]).tolist(),
        "K_f": K.tolist(),
        "L_f": L.tolist(),
        "poles_A": poles(A),
        "poles_A_plus_bK": poles(A + np.outer(b, K.ravel())),
        "poles_A_minus_LC": poles(A - L @ C),
        "dt": d["dt"],
        "H": d["H"],
        "input_weight": r["input_weight"],
        "observer_weight": r["observer_weight"],
        "observer_initial_state": "zero",
        "source": actual,
    }
    write_json(output / "selected_model.json", model)
    versions = {
        "python": sys.version.split()[0],
        "platform_machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numpy_build": np.show_config(mode="dicts")["Build Dependencies"],
    }
    try:
        versions["scipy_build"] = scipy.show_config(mode="dicts")["Build Dependencies"]
    except TypeError:
        versions["scipy_build"] = "See scipy.show_config() with the pinned SciPy wheel."
    write_json(output / "numerical_environment.json", versions)
