"""Prospective finite design admission; never uses trajectory performance."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from model import CartpolePlant, linearize
from cyclic import build_maps


INTERVALS = (0.01, 0.05, 0.1, 0.2)
HORIZONS = (4, 8, 16, 32)
OUTPUTS = ("cart", "tip")
# Source balance reset angle range; this is a declared deterministic ball,
# not a reproduction of the source's joint random initialization distribution.
INITIAL_RADIUS = 0.034


def normalized_model(plant, output):
    linear = linearize(plant, output=output)
    scale = np.asarray(plant.source_metadata()["state_scale_diagonal"])
    A = linear.A * scale[np.newaxis, :] / scale[:, np.newaxis]
    b = linear.b / scale
    c = linear.c * scale / plant.pole_length
    return linear, scale, A, b, c


def design_cap(maps, X=INITIAL_RADIUS, U=1.0):
    beta = float(np.sqrt(maps.L / maps.Q))
    kx = np.linalg.norm(maps.Ss, axis=1)
    ka = np.abs(maps.Sa)
    k0 = np.sum(np.abs(maps.Se), axis=1)
    kr = np.sum(np.abs(np.column_stack((maps.Ss @ maps.T[-1], maps.Se))), axis=1)
    startup = U - X * kx
    if np.any(startup <= 0):
        return {"status": "REJECTED_INITIAL_INPUT", "initial_input_floor": float(X * kx.max())}
    d0, dr = beta * ka + k0 / beta, beta * ka + kr / beta
    KR = maps.Q * beta + maps.L / beta
    limits = np.r_[U / beta, startup / d0, U / dr, X / KR]
    root_cap = float(np.min(limits))
    if not np.isfinite(root_cap) or root_cap <= 0:
        return {"status": "REJECTED_NUMERICAL", "root_cap": root_cap}
    epsilon_top = (root_cap / 2.0)**2
    alpha = beta * np.sqrt(epsilon_top)
    bounds = maps.input_bounds(X, alpha, epsilon_top, 0.0)
    return {"status": "ADMITTED", "epsilon_top": epsilon_top, "beta": beta,
            "radius_coefficient": float(KR), "radius_upper_at_top": float(KR*np.sqrt(epsilon_top)),
            "initial_input_floor": float(X*kx.max()),
            "input_first_at_top": float(bounds.I0), "input_recurrent_at_top": float(bounds.Ir),
            "observability_condition": float(np.linalg.cond(maps.O)),
            "Q": float(maps.Q), "L": float(maps.L)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    started = time.monotonic()
    rows, models = [], {}
    source = CartpolePlant().source_metadata()
    for dt in INTERVALS:
        for output in OUTPUTS:
            plant = CartpolePlant(dt)
            linear, scale, A, b, c = normalized_model(plant, output)
            models[f"{dt}/{output}"] = {"A": A.tolist(), "b": b.tolist(), "c": c.tolist(),
                                       "scale": scale.tolist(), "physical": linear.as_dict()}
            for H in HORIZONS:
                if time.monotonic()-started > 300:
                    raise TimeoutError("model admission budget exhausted")
                row = {"dt": dt, "H": H, "output": output, "block_seconds": dt*(4+H)}
                try:
                    maps = build_maps(A, b, c, H)
                    row.update(design_cap(maps))
                except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                    row.update(status="REJECTED_MAP", reason=str(exc))
                rows.append(row)
    admissible = [r for r in rows if r["status"] == "ADMITTED"]
    if not admissible:
        selected = None
    else:
        selected = sorted(admissible, key=lambda r: (-r["epsilon_top"],r["block_seconds"],r["output"] != "cart"))[0]
    report = {"source": source, "initial_radius": INITIAL_RADIUS,
              "initial_domain_provenance": "source balance angular reset bound; deterministic natural-coordinate ball adaptation",
              "rows": rows, "models": models, "selected": selected,
              "elapsed_seconds": time.monotonic()-started,
              "protocol_sha256": hashlib.sha256(Path(__file__).with_name("protocol.md").read_bytes()).hexdigest()}
    (args.output / "admission.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"selected": selected, "statuses": {s: sum(r["status"]==s for r in rows)
                 for s in sorted({r["status"] for r in rows})}},indent=2))
    if selected is None:
        raise RuntimeError("no admissible design; do not start trajectories")


if __name__ == "__main__":
    main()
