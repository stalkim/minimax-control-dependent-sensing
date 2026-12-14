"""Select feedback and observer gains from nine Riccati weight pairs."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from floor import certificate, gains


def candidate(A, b, C, X, U, input_weight, observer_weight):
    K, L = gains(A, b, C, input_weight, observer_weight)
    cert = certificate(A, b, C, K, L)
    ax, bx, cx = cert.gains_x
    av, bv, _ = cert.gains_v
    beta = np.sqrt(bx / ax)
    coefficient = ax * beta + bx / beta
    startup = cert.initial_v * X
    row = {
        "K": K.tolist(),
        "L": L.tolist(),
        "gains_x": cert.gains_x.tolist(),
        "gains_v": cert.gains_v.tolist(),
        "initial_x": cert.initial_x,
        "initial_v": cert.initial_v,
        "block": cert.block,
        "theta": cert.theta,
        "terms": cert.terms,
        "tails_x": cert.tails_x.tolist(),
        "tails_v": cert.tails_v.tolist(),
        "radius_coefficient": float(coefficient),
        "beta": float(beta),
        "initial_input_floor": startup,
        "model_error_threshold": 1 / cx,
    }
    if startup >= U:
        return {**row, "status": "REJECTED_INITIAL_INPUT"}
    root = min(U / beta, (U - startup) / (av * beta + bv / beta), X / coefficient)
    eps = (root / 2) ** 2
    return {
        **row,
        "status": "ADMITTED",
        "epsilon_top": float(eps),
        "bounds_top": cert.bounds(X, beta * np.sqrt(eps), eps),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design = json.loads(args.reference.read_text())["design"]
    A, b, C = (np.array(design[k]) for k in ("A", "b", "C"))
    rows = []
    for r, o in product((0.1, 1.0, 10.0), repeat=2):
        row = {"input_weight": r, "observer_weight": o}
        try:
            row.update(candidate(A, b, C, design["X"], design["U"], r, o))
        except (ValueError, np.linalg.LinAlgError) as exc:
            row.update(status="REJECTED", reason=str(exc))
        rows.append(row)

    admitted = [r for r in rows if r["status"] == "ADMITTED"]
    if not admitted:
        raise RuntimeError("no admissible observer design")
    selected = min(admitted, key=lambda r: (-r["epsilon_top"], r["radius_coefficient"]))
    args.output.mkdir(parents=True)
    report = {"design": design, "rows": rows, "selected": selected}
    (args.output / "admission.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"Selected input weight {selected['input_weight']}, observer weight {selected['observer_weight']}"
    )


if __name__ == "__main__":
    main()
