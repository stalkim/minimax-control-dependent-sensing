"""Recompute the revised analytical curves and six-block comparison on the frozen matrices."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def campaign_paths(base):
    results = Path(base) / "results"
    return results / "run_vector_v2_20260923", results / "run_floor_v1_20260923"


def all_policy_curve(design, epsilon, delta):
    A, b, C = (np.array(design[key]) for key in ("A", "b", "C"))
    vals, vecs = np.linalg.eig(A)
    eligible = np.flatnonzero((np.abs(vals.imag) < 1e-12) & (vals.real > 1+1e-9))
    if len(eligible) != 1:
        raise ValueError("the reviewed design uses a simple real unstable eigenvalue")
    idx = eligible[0]
    lam, v = vals[idx].real, vecs[:, idx].real
    sensitivity = np.linalg.norm(C @ v) / np.linalg.norm(v)
    kappa = (1 + np.linalg.norm(A, 2)) / np.linalg.norm(b)
    q = lam**2 * np.asarray(epsilon) / sensitivity
    return 2*q/(delta + np.sqrt(delta**2 + 4*kappa*q))


def review(base):
    sys.path.insert(0, str(base.resolve()))
    from floor import certificate
    from vector_cyclic import build_maps, CyclicController

    first, second = campaign_paths(base)
    vm, fm = [json.loads((d / "manifest.json").read_text()) for d in (first, second)]
    design = fm["design"]
    A, b, C, K, L = (np.array(design[k]) for k in ("A", "b", "C", "K", "L_observer"))
    X, U, eps = design["X"], design["U"], design["epsilon_top"]
    maps = build_maps(A, b, C, design["H"])
    cert = certificate(A, b, C, K, L)
    ax, bx, cx = cert.gains_x
    d0, df = np.sqrt(maps.L/maps.Q), np.sqrt(bx/ax)
    alpha = d0*np.sqrt(eps)
    pair = np.zeros((2, maps.n, maps.d))
    pair[0, :, 1] = [-1, -1, 1, 1]
    pair[1] = -pair[0]
    phase = 9
    pair_coefficient = np.linalg.norm(d0*maps.z[phase] + maps.noise_maps[phase] @ pair.ravel()/d0)
    expected = np.sqrt(eps)*pair_coefficient
    ctrl = CyclicController(maps, alpha, 0)
    x = np.array([0, X, 0, 0])
    peaks = []
    for t in range(maps.N*6):
        i, block = t % maps.N, t // maps.N
        if block%2 and i == phase:
            peaks.append(np.linalg.norm(x))
        u = ctrl.command()
        e = eps*pair[block % 2, i] if i < maps.n else np.zeros(maps.d)
        ctrl.observe(u*(C @ x) + e)
        x = A @ x + b*u
    np.testing.assert_allclose(peaks, expected, rtol=2e-9, atol=1e-14)
    inp = maps.input_bounds(X, alpha, eps, 0)
    obs = cert.bounds(X, df*np.sqrt(eps), eps)
    if max(*inp, obs["all_input"]) > U:
        raise ValueError("policy comparison outside common admissibility")
    cond = {}
    for key, mat in (("Gamma", maps.Gamma), ("O", maps.O)):
        s = np.linalg.svd(mat, compute_uv=False)
        cutoff = max(mat.shape)*np.finfo(float).eps*s[0]
        cond[key] = {"rank": int((s > cutoff).sum()), "smin": s[-1], "smax": s[0], "cutoff": cutoff}

    rows1, rows2 = read_rows(first / "summary.csv"), read_rows(second / "summary.csv")
    if len(rows1) != 36 or len(rows2) != 61:
        raise ValueError("incomplete group data")
    groups = {(r["mode"], float(r["epsilon"]), r["plant"]): r for r in rows1}
    gaps = [abs(float(r["tail_peak"]) - float(groups[mode, e, "mujoco"]["tail_peak"]))/float(r["tail_peak"])
            for (mode, e, plant), r in groups.items() if plant == "linear"]
    obs_coeff = 2*np.sqrt(ax*bx)
    all_coeff = all_policy_curve(design, 1., 0)
    matched = read_rows(second/"matched_comparison.csv")
    top = next(r for r in matched if int(r["noise_index"])==0 and r["plant"]=="linear")
    paired_effort = {}
    for policy in ("cyclic", "floor"):
        case = f"matched_e0_angle_plus_alternating_0_{policy}_linear_nominal"
        with np.load(second / "trajectories" / f"{case}.npz") as record:
            u = record["commands"]
            assert len(u)==720
            paired_effort[policy] = {"case": case, "startup_peak": np.max(abs(u[:36])),
                                     "tail_rms": np.sqrt(np.mean(u[648:720]**2)),
                                     "tail_mean_abs_du": np.mean(abs(np.diff(u[648:720])))}
    roots = design["robust_root_limits"]
    return {
        "Q": maps.Q, "L": maps.L, "d0": d0, "observer_multiplier": df,
        "svd": cond, "epsilon_common": eps, "root_robust_constraints_state_input_floor": roots,
        "all_lower_coefficient": all_coeff, "observer_upper_coefficient": obs_coeff,
        "cyclic_pair_coefficient": pair_coefficient, "cyclic_upper_coefficient": 2*np.sqrt(maps.Q*maps.L),
        "periodic_error": pair.tolist(), "phase_zero_based": phase,
        "pair_peak_predicted": expected, "pair_peaks_by_step": peaks,
        "max_pair_absolute_difference": np.max(np.abs(peaks-expected)),
        "pair_ratio_rhs": pair_coefficient/obs_coeff, "upper_to_lower_observer": obs_coeff/all_coeff,
        "common_input_bounds_cyclic": list(inp), "common_input_bound_observer": obs["all_input"],
        "nominal_observer_peak_upper": obs["all_state"],
        "nominal_initial_input_term": cert.initial_v*X,
        "robust_initial_input_term": design['combined_effective_coefficients']['initial_v']*X,
        "common_cyclic_startup_state_bound": fm['certificates']['matched_e0_cyclic_nominal']['specific']['all_state'],
        "max_relative_model_tail_gap": max(gaps),
        "matched_lower_ratios_cyclic_floor": [float(top[key])/all_policy_curve(design,eps,0)
                                    for key in ('cyclic_group_tail_peak','floor_group_tail_peak')],
        "cyclic_noise_over_gain_at_cap": eps/alpha, "paired_command_effort": paired_effort,
        "observed_nominal_linear_cyclic_peak": max(float(r['max_state']) for r in read_rows(first/'cases.csv') if r['plant']=='linear'),
        "observed_followup_state_peak": max(float(r['max_state']) for r in rows2),
        "revised_first_study_curves": [
            {"epsilon": r["epsilon"], "delta": r["delta"], "mode": r["mode"],
             "all_policy_lower": all_policy_curve(design,r["epsilon"],r["delta"]),
             "linear_cyclic_upper": r["upper_bound"]} for r in vm["bounds"]
        ]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="directory containing vector_cyclic.py and results/")
    parser.add_argument("--output", type=Path, required=True, help="write the derived JSON")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(review(args.base), indent=2, allow_nan=False)+"\n")
