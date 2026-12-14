"""Select the sampling interval and steering horizon for two position measurements."""

import argparse
import json
from pathlib import Path

import numpy as np
from model import CartpolePlant, linearize
from vector_cyclic import build_maps

INTERVALS = (0.01, 0.05, 0.1, 0.2)
HORIZONS = (4, 8, 16, 32)
INITIAL_RADIUS = 0.034


def design_cap(maps, X=INITIAL_RADIUS, U=1.0):
    beta = float(np.sqrt(maps.L / maps.Q))
    startup = U - X * maps.kx
    identity = np.eye(maps.n)
    residuals = {
        "observability_inverse_residual": float(
            np.linalg.norm(maps.observability_pinv @ maps.observability - identity, 2)
        ),
        "steering_inverse_residual": float(
            np.linalg.norm(maps.Gamma @ maps.Gamma_right - identity, 2)
        ),
    }
    if max(residuals.values()) > 1e-7:
        return {"status": "REJECTED_INVERSE_RESIDUAL", **residuals}
    if np.any(startup <= 0):
        return {
            "status": "REJECTED_INITIAL_INPUT",
            "initial_input_floor": float(X * maps.kx.max()),
            **residuals,
        }

    first = beta * maps.ka + maps.k0 / beta
    recurrent = beta * maps.ka + maps.kr / beta
    coefficient = maps.Q * beta + maps.L / beta
    root_cap = float(np.min(np.r_[U / beta, startup / first, U / recurrent, X / coefficient]))
    if not np.isfinite(root_cap) or root_cap <= 0:
        return {"status": "REJECTED_NUMERICAL", **residuals}
    eps = (root_cap / 2) ** 2
    bounds = maps.input_bounds(X, beta * np.sqrt(eps), eps, 0)
    return {
        "status": "ADMITTED",
        "epsilon_top": eps,
        "beta": beta,
        "radius_coefficient": coefficient,
        "radius_upper_at_top": coefficient * np.sqrt(eps),
        "initial_input_floor": float(X * maps.kx.max()),
        "input_first_at_top": bounds.I0,
        "input_recurrent_at_top": bounds.Ir,
        "observability_condition": float(np.linalg.cond(maps.observability)),
        "Q": maps.Q,
        "L": maps.L,
        **residuals,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    rows, models = [], {}
    C = np.eye(4)[:2]
    for dt in INTERVALS:
        plant = CartpolePlant(dt)
        linear = linearize(plant)
        scale = np.asarray(plant.source_metadata()["state_scale_diagonal"])
        A = linear.A * scale[None, :] / scale[:, None]
        b = linear.b / scale
        models[str(dt)] = {
            "A": A.tolist(),
            "b": b.tolist(),
            "C": C.tolist(),
            "scale": scale.tolist(),
            "physical": linear.as_dict(),
        }
        for H in HORIZONS:
            row = {"dt": dt, "H": H, "output": "cart_and_angle", "block_seconds": dt * (4 + H)}
            try:
                row.update(design_cap(build_maps(A, b, C, H)))
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                row.update(status="REJECTED_MAP", reason=str(exc))
            rows.append(row)

    admitted = [r for r in rows if r["status"] == "ADMITTED"]
    if not admitted:
        raise RuntimeError("no admissible cyclic design")
    selected = min(admitted, key=lambda r: (-r["epsilon_top"], r["block_seconds"]))
    report = {
        "initial_radius": INITIAL_RADIUS,
        "rows": rows,
        "models": models,
        "selected": selected,
    }
    (args.output / "admission.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(f"Selected dt={selected['dt']} s, H={selected['H']}")


if __name__ == "__main__":
    main()
