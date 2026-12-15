"""Compare all fixed horizons on the archived 50 ms active-sensor model.

This extends the interval calculation in verify_comparison.py to every
admissible constant probe and every integer steering horizon.
"""

import json
from pathlib import Path

import numpy as np

from verify_comparison import (
    Interval, check, eye, interval, inverse, largest, matrix,
    norm, pair_sum, powers, verify, zeros,
)


def phase_maps(A, b, Ss, Sa, Se, end):
    """Propagate the response to a unit probe and the two error blocks."""
    P, z, T = eye(4), zeros(4, 1), zeros(4, 8)
    for i in range(4 + len(Ss)):
        yield i, z, np.hstack((P @ end, T))
        if i < 4:
            P, z = A @ P, A @ z + b
        else:
            row = slice(i - 4, i - 3)
            P = A @ P + b @ Ss[row]
            z = A @ z + b @ Sa[row]
            T = A @ T + b @ Se[row]


def tuned_bounds(Ss, Sa, Se, end, phases, X, root):
    """Balance the upper bound. This need not minimize the actual radius."""
    Q = largest(norm(z) for _, z, _ in phases)
    L = largest(pair_sum(M) for _, _, M in phases)
    d = (L / Q).sqrt()
    prev = Ss @ end
    first, recurrent = [root * d], [root * d]
    for j in range(len(Ss)):
        row = slice(j, j + 1)
        shared = root * (d * abs(Sa[j, 0]) + pair_sum(Se[row]) / d)
        first.append(shared + X * norm(Ss[row]))
        recurrent.append(shared + root * pair_sum(prev[row]) / d)
    return dict(d=d, upper=Q * d + L / d, I0=largest(first), Irec=largest(recurrent))


def main():
    directory = Path(__file__).parent / "reference_tables"
    file = directory / "selected_model.json"
    nominal = verify(file)  # Also certifies Kx < 15 and 1.21 < lambda < 1.22.
    check(nominal == json.loads((directory / "intervals.json").read_text()),
          "expected the archived comparison")
    model = json.loads(file.read_bytes())
    check(model["Cbar"] == [[1, 0, 0, 0], [0, 1, 0, 0]], "position selector")
    A, b, C = matrix(model["A"]), matrix([model["b"]]).T, matrix(model["Cbar"])
    # Cover both 17/500 and its nearest binary64 value.
    X = Interval(interval("0.034").lo, interval(0.034).hi)
    root = interval(nominal["epsilon_ceiling_exact"]).sqrt()
    Ap = powers(A, 46)
    O = np.vstack([C @ Ap[j] for j in range(4)])
    R = inverse(O.T @ O) @ O.T
    h = sum(Ap[j] @ b for j in range(4))
    p = matrix([[0, -1, 0, -1, 0, 1, 0, 1, 0, 1, 0, 1, 0, -1, 0, -1]]).T
    # Strict decimal ceilings for the tuned designs, written outwards.
    ceilings = {
        22: ("144.978", "0.999"),
        23: ("152.464", "0.919"),
        24: ("161.543", "0.852"),
        32: ("287.631", "0.555"),
    }
    results = {}
    for H in range(4, 43):
        G = np.hstack([Ap[j] @ b for j in reversed(range(H))])
        right = G.T @ inverse(G @ G.T)
        Ss = -right @ Ap[H + 4]
        if H < 22:
            # Opposite initial states with zero errors defeat any probe offset.
            needed = X * largest(norm(Ss[j:j+1]) for j in range(H))
            check(needed.lo > interval("1.075").hi, f"H={H} startup")
            results[H] = {"initial_term": needed.print_bounds()}
            continue

        Sa, Se, end = -right @ Ap[H] @ h, Ss @ R, -Ap[H + 4] @ R
        phases = list(phase_maps(A, b, Ss, Sa, Se, end))
        bounds = {}
        for i in ([7, 9] if H <= 32 else [7]):
            _, z, M = phases[i]
            w = M @ p
            # min_{d>0} ||d z + w/d||^2 = 2 (||z|| ||w|| + z' w).
            lower = (2 * (norm(z) * norm(w) + (z.T @ w)[0, 0])).sqrt()
            # Phase 7 suffices for the family result. The plot also checks phase 9.
            target = ("143.5" if H == 22 else 150) if i == 7 else (273 if H == 32 else 0)
            check(lower.lo > interval(target).hi, f"H={H} phase {i}")
            bounds[f"lower_phase_{i}"] = lower
        if 22 <= H <= 32:
            bounds.update(tuned_bounds(Ss, Sa, Se, end, phases, X, root))
            for key in ("I0", "Irec"):
                check(bounds[key].hi < interval(1).lo, f"H={H} feasibility of {key}")
        if H in ceilings:
            radius, command = map(interval, ceilings[H])
            check(bounds["upper"].hi < radius.lo, f"H={H} upper")
            for key in ("I0", "Irec"):
                check(bounds[key].hi < command.lo, f"H={H} {key}")
        results[H] = {k: v.print_bounds() for k, v in bounds.items()}

    # For H >= 43, previous errors +/- O v / lambda^3 yield the two
    # phase-4 states d h +/- lambda^(H+5) v / d in units of sqrt(epsilon).
    # Average the squared norms and apply AM-GM.
    check(norm(h).lo > interval("1.23").hi, "four-step probe response")
    tail = 2 * interval("1.23")
    for _ in range(48):
        tail = tail * interval("1.21")
    check(tail.lo > interval(150**2).hi, "tail starting at H=43")
    return dict(
        selected_model_sha256=nominal["selected_model_sha256"],
        epsilon_ceiling_exact=nominal["epsilon_ceiling_exact"],
        X_exact="17/500",
        observer_upper=nominal["intervals"]["Kx"],
        strict_upper_at_balanced_probe={
            H: dict(normalized_radius=radius, input=command)
            for H, (radius, command) in ceilings.items()
        },
        h4_norm=norm(h).print_bounds(),
        lower_squared_from_H43=tail.print_bounds(),
        horizons=results,
    )


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
