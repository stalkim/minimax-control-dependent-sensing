"""Supplementary Figure S1. Recorded peaks and process disturbances."""

import matplotlib.pyplot as plt
import numpy as np

from experiments.sensing_mujoco.vector_cyclic import all_policy_curve
from .records import manifest, read_rows

BLUE, RUST, INK = "#005A8D", "#994020", "#222222"
DASH = (0, (4, 2.1))


def _ratios(cases, include_selected):
    maxima = {}
    for row in cases:
        if row["family"] != "matched" or (not include_selected and row["noise_id"] == "witness"):
            continue
        key = float(row["epsilon"]), row["plant"], row["controller"]
        maxima[key] = max(maxima.get(key, 0), float(row["tail_peak"]))
    eps = np.unique([e for e, _, _ in maxima])
    ratios = [
        [maxima[e, plant, "cyclic"] / maxima[e, plant, "floor"] for e in eps]
        for plant in ("linear", "mujoco")
    ]
    return eps / eps.max(), *ratios


def _pair(ax, x, line, points, first):
    color = BLUE if first else RUST
    ax.plot(x, line, color=color, lw=1.05, ls="-" if first else DASH)
    ax.plot(x, points, marker="o" if first else "s", ls="none",
            ms=3.65, mec=color, mew=0.9, mfc="white")


def _matched(ax, cases):
    for include in (True, False):
        _pair(ax, *_ratios(cases, include), include)
    ax.set(ylim=(50, 124), yticks=[60, 80, 100, 120],
           ylabel=r"$P_{\rm cyc}/P_{\rm obs}$", xlabel=r"$\varepsilon/\varepsilon_{\max}$")
    ax.text(1.05e-4, 114, "Six histories", color=BLUE)
    ax.text(1.05e-4, 73, "Five histories", color=RUST)


def _disturbances(ax, design, rows):
    cases = {(r["regime"], float(r["epsilon"])): float(r["tail_peak"])
             for r in rows if r["family"] == "extended" and r["controller"] == "floor"
             and r["plant"] == "linear"}
    eps = np.unique([e for _, e in cases])
    for a0, a1 in (("nominal", "relative"), ("additive", "combined")):
        _pair(ax, eps / eps.max(), [cases[a1, e] for e in eps],
              [cases[a0, e] for e in eps], a0 == "nominal")
    c = design["combined_effective_coefficients"]
    d, w = design["beta_probe"], design["w_test"]
    grid = np.geomspace(eps[0], eps[-1], 401)
    upper = (c["x_alpha"] * d + c["x_noise"] / d) * np.sqrt(grid) + c["x_w"] * w
    lower = np.maximum(w, all_policy_curve(design, grid, 0))
    ax.plot(grid / eps.max(), upper, lw=0.95, color=INK, ls="-")
    ax.plot(grid / eps.max(), lower, lw=1.0, color=INK, ls=(0, (1.2, 1.8)))
    ax.set(yscale="log", ylim=(8e-6, 3e-2), yticks=10. ** np.arange(-5, -1),
           ylabel="Radius or peak norm", xlabel=r"$\varepsilon/\varepsilon_{\rm rob}$")
    ax.text(1.05e-4, 8e-3, "Upper bound")
    ax.text(1.05e-4, 5e-4, r"$w=w_{\rm test}$", color=RUST)
    ax.text(8e-4, 1.55e-4, r"$w=0$", color=BLUE)
    ax.text(1.3e-3, 1.3e-5, "Lower bound")


def trial_figure(run, path):
    fig, grid = plt.subplots(1, 2, figsize=(6.25, 2.66))
    _matched(grid[0], read_rows(run / "cases.csv"))
    _disturbances(grid[1], manifest(run)["design"], read_rows(run / "summary.csv"))
    for ax, title in zip(grid, ["(a)  Matched trials", "(b)  Observer with process disturbances"]):
        ax.set(xscale="log", xlim=(6.7e-5, 1.5), xticks=10. ** np.arange(-4, 1))
        ax.set_title(title, loc="left", pad=16)
        key = ("Lines: linear     Symbols: MuJoCo" if ax is grid[0] else
               r"Lines: $a=a_{\mathrm{test}}$     Symbols: $a=0$")
        ax.text(0, 1.035, key, fontsize=8.5, transform=ax.transAxes)
        ax.minorticks_off()
        ax.tick_params(direction="in", top=True, right=True, length=3, width=.6, pad=2.7)
    fig.subplots_adjust(left=.1, right=.985, top=.805, bottom=.17, wspace=.32)
    fig.savefig(path, facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
