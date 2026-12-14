"""Cart-pole transients, worst-case bounds and maxima over matched trials."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.sensing_mujoco.vector_cyclic import all_policy_curve

from .records import campaign_paths, manifest, read_rows

BLUE, RUST, INK = "#124F83", "#AD4213", "#1D252B"
DASH, DOT = (0, (5, 2.5)), (0, (1.2, 1.9))
SHADE = "#E3E9EE"


def select(rows, **spec):
    match = [r for r in rows if all(r[k] == v for k, v in spec.items())]
    return sorted(match, key=lambda r: float(r["epsilon"]))


def values(rows, key):
    return np.array([float(r[key]) for r in rows])


def save(fig, path):
    fig.savefig(path, facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def tidy(ax):
    ax.set_axisbelow(True)
    ax.grid(which="major", axis="y", color="#DCE2E6", linewidth=0.5)
    ax.minorticks_off()
    ax.tick_params(length=3, width=0.7, color=INK, pad=3)
    for spine in ax.spines.values():
        spine.set_color(INK)


def noise_axis(ax, label, start=-4):
    ax.set_xscale("log")
    ticks = 10.0 ** np.arange(start, start + 5)
    ax.set_xlim(ticks[0] / 1.45, ticks[-1] * 1.45)
    ax.set_xticks(
        ticks,
        labels=[
            f"$10^{{{k}}}$" if k not in (0, 1) else str(10**k) for k in range(start, start + 5)
        ],
    )
    ax.set_xlabel(label)
    tidy(ax)


def rate(design, summary, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.55, 3.38))
    switch = design["noise_levels"][4]
    Q, L = design["Q"], design["L"]
    peaks = {}
    handles = []
    eps = np.sort(design["noise_levels"])
    grid = np.geomspace(eps[0], eps[-1], 401)
    for mode, c, m, ls, label in (
        ("active", BLUE, "o", "-", "Active only"),
        ("passive", RUST, "s", DASH, "Passive gain"),
    ):
        handles.append(
            Line2D(
                [], [], label=label, color=c, marker=m, ls=ls, lw=1.4, ms=4.5, mfc="white", mew=1.1
            )
        )
        for plant in ("linear", "mujoco"):
            rows = select(summary, mode=mode, plant=plant)
            peaks[mode, plant] = values(rows, "tail_peak")
        delta = design["delta_passive"] if mode == "passive" else 0
        probe = np.maximum(0, np.sqrt(L * grid / Q) - delta)
        upper = Q * probe + L * grid / (delta + probe)
        left.loglog(grid / switch, upper, ls=ls, color=c, lw=1.5)
        left.plot(
            eps / switch,
            peaks[mode, "linear"],
            ls="none",
            marker=m,
            color=c,
            mfc="white",
            mew=1.15,
            ms=6.2 if mode == "active" else 4.1,
        )
    left.set_ylim(4e-6, 0.048)
    left.set_yticks(10.0 ** np.arange(-5, -1))
    left.set_ylabel("Peak state norm")
    left.set_title("(a)  Cyclic control", loc="left", pad=8)
    left.text(0.06, 0.68, r"$\propto\sqrt{\varepsilon}$", transform=left.transAxes, color=BLUE)
    left.text(0.23, 0.115, r"$\propto\varepsilon$", transform=left.transAxes, color=RUST)
    right.set_title("(b)  Effect of passive gain", loc="left", pad=8)
    ratios_by_plant = {}
    for plant, style in (
        ("linear", dict(ls="-", label="Linear")),
        ("mujoco", dict(ls="none", marker="o", mfc="white", ms=5, mew=1.15, label="MuJoCo")),
    ):
        ratio = peaks["active", plant] / peaks["passive", plant]
        ratios_by_plant[plant] = ratio
        right.plot(eps / switch, ratio, lw=1.5, color=INK, **style)
    right.set_yscale("log")
    right.set_ylabel(r"Peak ratio  $P_{\rm active}/P_{\rm passive}$")
    right.set_yticks([1, 2, 5, 10, 20], labels=["1", "2", "5", "10", "20"])
    right.set_ylim(0.84, 28)
    ratio = ratios_by_plant["linear"]
    right.text(0.13, 0.825, f"{ratio[0]:.0f}" + r"$\times$", transform=right.transAxes)
    right.text(0.555, 0.286, f"{ratio[4]:.1f}" + r"$\times$", transform=right.transAxes)
    for ax in (left, right):
        noise_axis(ax, r"Noise level $\varepsilon/\varepsilon_4$", -2)
        ax.axvline(1, ls=DOT, lw=1.0, color="#626E77", zorder=0.6)
    opts = dict(
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.295),
        columnspacing=1.1,
        handletextpad=0.45,
        handlelength=1.95,
        borderaxespad=0,
    )
    left.legend(handles=handles, **opts)
    right.legend(**opts)
    fig.subplots_adjust(left=0.107, right=0.975, top=0.88, bottom=0.294, wspace=0.385)
    save(fig, path)


def traces(design, run, path):
    fig, grid = plt.subplots(
        2, 2, figsize=(6.55, 4.52), sharex="col", gridspec_kw={"height_ratios": [1.08, 1]}
    )
    N, n = design["N"], design["n"]
    first_late = (design["blocks"] - 2) * N
    windows = [(0, 4 * N), (first_late, first_late + N)]
    labels = []
    for mode, plant, style, color, label in (
        ("active", "mujoco", "-", BLUE, "Active, MuJoCo"),
        ("active", "linear", "-.", INK, "Active, linear"),
        ("passive", "mujoco", DASH, RUST, "Passive gain, MuJoCo"),
    ):
        key = f"e4_axis1_plus_alternating_0_{mode}_{plant}"
        with np.load(run / "trajectories" / f"{key}.npz") as data:
            states = np.linalg.norm(data["states"], axis=1)
            u = data["commands"] / design["U"]
        if mode == "active" and plant == "mujoco":
            correction = u[N + design["n"]]
        labels.append(Line2D([], [], color=color, ls=style, lw=1.5, label=label))
        for j, (start, end) in enumerate(windows):
            if (j == 0 and mode == "passive") or (j == 1 and plant == "linear"):
                continue
            t = np.arange(start, end + 1)
            grid[0, j].plot(t, states[t], color=color, lw=1.4, ls=style)
            grid[1, j].stairs(
                u[start:end] * (1000 if j else 1), t, baseline=None, color=color, lw=1.3, ls=style
            )
    for j, (start, end) in enumerate(windows):
        for ax in grid[:, j]:
            for k in range(start, end, N):
                ax.axvspan(k, k + n, facecolor=SHADE, edgecolor="none", zorder=0)
            ax.set_xlim(start - (end - start) * 0.015, end + (end - start) * 0.015)
            ax.set_xticks(np.linspace(start, end, 5))
            tidy(ax)
        grid[0, j].set_yscale("log")
        grid[0, j].minorticks_off()
        grid[0, j].set_ylim((2e-7, 2.4e-3) if j else (2e-7, 0.48))
        grid[0, j].set_yticks([1e-6, 1e-5, 1e-4, 1e-3] if j else [1e-6, 1e-4, 1e-2, 1])
        grid[0, j].set_ylabel(r"$\|x_t\|_2$")
        grid[1, j].set_xlabel(r"Sample $t$")
    grid[0, 0].set_title("(a)  Startup", loc="left", pad=8)
    grid[0, 1].set_title("(b)  One late block", loc="left", pad=8)
    grid[1, 0].set_ylabel(r"$u_t/U$")
    grid[1, 0].set_ylim(-0.19, 0.47)
    grid[1, 0].set_yticks([-0.1, 0, 0.2, 0.4], labels=[r"$-0.1$", "0", "0.2", "0.4"])
    grid[1, 1].set_ylabel(r"$10^3 u_t/U$")
    grid[1, 1].set_ylim(-3.2, 1.3)
    grid[1, 1].set_yticks([-3, -2, -1, 0, 1])
    grid[1, 0].annotate(
        rf"$t={N + n}$",
        xy=(N + n, correction),
        xytext=(54, 0.36),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9),
        color=BLUE,
        fontsize=10.5,
    )
    grid[1, 1].text(
        0.195,
        0.145,
        r"$|u_t|/U<10^{-6}$ with passive gain",
        transform=grid[1, 1].transAxes,
        color=RUST,
        fontsize=10.2,
    )
    labels.append(Patch(facecolor=SHADE, edgecolor=".8", lw=0.5, label="Observation steps"))
    fig.legend(
        handles=labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.53, -0.01),
        handlelength=2.4,
        handletextpad=0.58,
        columnspacing=2.0,
    )
    fig.subplots_adjust(left=0.108, right=0.965, top=0.913, bottom=0.247, hspace=0.22, wspace=0.395)
    save(fig, path)


def nominal_comparison(ax):
    # Open endpoints follow from verify_comparison.py and positivity of the minimax radius.
    ax.set_xlim(-8, 305)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
    ax.minorticks_off()
    ax.spines["left"].set_visible(False)
    ax.set_title(
        r"(a)  Bounds on $J_\varepsilon/\sqrt{\varepsilon}$ for the nominal linear plant",
        loc="left",
        pad=5,
    )
    y = 0.32
    for lo, hi, c, label in [(0, 15, RUST, "Observer"), (273, 288, BLUE, "Cyclic")]:
        ax.plot([lo, hi], [y, y], color=c, lw=3.0, marker="o", mec=c, mew=1.35, mfc="white", ms=5.1)
        ax.text(
            lo if not lo else hi,
            y + 0.23,
            rf"{label}  $({lo},\,{hi})$",
            color=c,
            ha="left" if not lo else "right",
            fontsize=11.2,
        )
    ax.plot([20, 268], [y, y], ls=DOT, lw=0.85, color="#838E94")
    ax.text(144, y + 0.21, r"$J_{\rm cyc}/J_{\rm obs}>18.2$", ha="center", color=INK, fontsize=11.6)


def ratios(rows, plant, include_periodic):
    peaks = {}
    for row in select(rows, family="matched", plant=plant):
        if not include_periodic and row["noise_id"] == "witness":
            continue
        key = float(row["epsilon"]), row["controller"]
        peaks[key] = max(peaks.get(key, 0), float(row["tail_peak"]))
    eps = np.unique([e for e, _ in peaks])
    return eps, np.array([peaks[e, "cyclic"] / peaks[e, "floor"] for e in eps])


def matched(ax, rows):
    for include, c in [(True, BLUE), (False, RUST)]:
        eps, p = ratios(rows, "linear", include)
        _, q = ratios(rows, "mujoco", include)
        x = eps / eps.max()
        ax.plot(x, p, color=c, ls="-" if include else DASH, lw=1.4)
        ax.plot(x, q, ls="none", marker="o", color=c, mfc="white", mew=1.05, ms=4.8)
    noise_axis(ax, r"$\varepsilon/\varepsilon_{\max}$")
    ax.set_ylim(0, 133)
    ax.set_yticks([0, 25, 50, 75, 100, 125])
    ax.set_title("(b)  Matched trials", loc="left", pad=8)
    ax.set_ylabel(r"Peak ratio  $P_{\rm cyc}/P_{\rm obs}$")
    ax.text(
        0.06, 0.413, "Without the tailored error", transform=ax.transAxes, color=RUST, fontsize=10.4
    )
    ax.text(0.06, 0.875, "All six histories", transform=ax.transAxes, color=BLUE, fontsize=10.4)


def disturbances(ax, design, rows):
    for a0, a1, c, ls in [("nominal", "relative", BLUE, "-"), ("additive", "combined", RUST, DASH)]:
        series = [
            select(rows, family="extended", controller="floor", plant="linear", regime=k)
            for k in (a0, a1)
        ]
        eps = values(series[0], "epsilon")
        x = eps / eps.max()
        pair = [values(r, "tail_peak") for r in series]
        ax.plot(x, pair[1], color=c, ls=ls, lw=1.5)
        ax.plot(x, pair[0], color=c, ls="none", marker="o", ms=4.8, mew=1.1, mfc="white")
    grid = np.geomspace(eps[0], eps[-1], 401)
    coeff = design["combined_effective_coefficients"]
    d = design["beta_probe"]
    robust = (coeff["x_alpha"] * d + coeff["x_noise"] / d) * np.sqrt(grid) + coeff["x_w"] * design[
        "w_test"
    ]
    ax.loglog(grid / eps.max(), robust, ls=DASH, color=INK, lw=1.5)
    ax.loglog(
        grid / eps.max(),
        np.maximum(design["w_test"], all_policy_curve(design, grid, 0)),
        ls=DOT,
        color=INK,
        lw=1.55,
    )
    ax.set_title("(c)  Process disturbances", loc="left", pad=8)
    ax.set_ylabel("Radius or peak norm")
    ax.set_ylim(1.05e-5, 0.033)
    ax.text(0.045, 0.882, "Robust upper bound", transform=ax.transAxes, color=INK, fontsize=10)
    ax.text(0.07, 0.482, r"$w=w_{\rm test}$", transform=ax.transAxes, color=RUST)
    ax.text(0.10, 0.31, r"$w=0$", transform=ax.transAxes, color=BLUE)
    ax.text(0.32, 0.048, "Robust lower bound", transform=ax.transAxes, color=INK, fontsize=10)
    noise_axis(ax, r"$\varepsilon/\varepsilon_{\rm rob}$")


def floor_figure(run, path):
    fig = plt.figure(figsize=(6.55, 4.98))
    g = fig.add_gridspec(
        2,
        2,
        height_ratios=[0.27, 1],
        wspace=0.40,
        hspace=0.515,
        left=0.112,
        right=0.97,
        top=0.934,
        bottom=0.196,
    )
    nominal_comparison(fig.add_subplot(g[0, :]))
    left, right = fig.add_subplot(g[1, 0]), fig.add_subplot(g[1, 1])
    matched(left, read_rows(run / "cases.csv"))
    disturbances(right, manifest(run)["design"], read_rows(run / "summary.csv"))
    for ax, line, point in [(left, "Linear", "MuJoCo"), (right, r"$a=a_{\rm test}$", r"$a=0$")]:
        handles = [
            Line2D([], [], color=INK, ls="-", lw=1.35, label=line),
            Line2D(
                [], [], color=INK, ls="none", marker="o", mfc="white", mew=1.1, ms=4.6, label=point
            ),
        ]
        ax.legend(
            handles=handles,
            loc="upper center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, -0.295),
            columnspacing=1.1,
            handletextpad=0.45,
            handlelength=1.95,
            borderaxespad=0,
        )
    save(fig, path)


def generate(results, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 11,
            "axes.labelsize": 11.6,
            "xtick.labelsize": 10.4,
            "ytick.labelsize": 10.4,
            "legend.fontsize": 10.5,
            "axes.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
        }
    )
    cyclic, observer = campaign_paths(results)
    design = manifest(cyclic)["design"]
    rate(design, read_rows(cyclic / "summary.csv"), output / "cartpole_noise_rate.pdf")
    traces(design, cyclic, output / "cartpole_traces.pdf")
    floor_figure(observer, output / "cartpole_floor_comparison.pdf")
