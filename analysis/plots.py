"""Figures 2, 3, S1 and S2. Analytical curves, recorded samples and verified horizon bounds."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .horizon_plot import horizon_figure
from .trials import trial_figure
from .records import campaign_paths, manifest, read_rows

BLUE, RUST, INK = "#005A8D", "#994020", "#222222"
DASH, DOT = (0, (4, 2.2)), (0, (1.3, 1.8))


def finish(fig, axes, path):
    for ax in axes.flat:
        ax.minorticks_off()
        ax.tick_params(direction="in", top=True, right=True, length=3, width=.6, pad=2.7)
    fig.savefig(path, facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def rate(design, summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.64))
    a, b = axes
    # At zero passive gain, normalize amplitude and bound by alpha_* and Q alpha_*.
    ratio = np.geomspace(.20, 5, 401)
    a.plot(ratio, ratio + 1 / ratio, color=INK, lw=1.2)
    a.plot(ratio, 1 / ratio, ls=DASH, color=RUST, lw=1.1)
    a.plot(ratio, ratio, ls="-.", color=BLUE, lw=1.15)
    a.plot(1, 2, "o", ms=4, color=INK)
    a.set(xscale="log", xlim=(.2, 5), ylim=(0, 5.4), yticks=range(6),
          xlabel=r"Probe amplitude  $\alpha/\alpha_\star$",
          ylabel=r"Bound in units of $Q_{\rm cyc}\alpha_\star$")
    a.set_xticks([.25, .5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    a.set_title("(a)  Cost of probing", loc="left", pad=5)
    a.text(1, 3.65, "Sum", ha="center")
    a.annotate("Probe", xy=(.32, .32), xytext=(.32, 1.02), ha="center",
               color=BLUE, arrowprops=dict(arrowstyle="-", lw=.65, color=BLUE))
    a.annotate("Error", xy=(3.125, .32), xytext=(3.125, 1.02), ha="center",
               color=RUST, arrowprops=dict(arrowstyle="-", lw=.65, color=RUST))
    a.annotate("", xy=(1, 2.14), xytext=(1, 3.48),
               arrowprops=dict(arrowstyle="-", lw=.65, color=INK))

    Q, L = design["Q"], design["L"]
    eps = np.sort(design["noise_levels"])
    switch = design["noise_levels"][4]
    grid = np.geomspace(eps[0], eps[-1], 401)
    b.axvline(1, color=INK, ls=DOT, lw=.8, ymax=.875)
    for mode, color, marker, style in (
        ("active", BLUE, "o", "-"), ("passive", RUST, "s", DASH)
    ):
        peaks = {float(r["epsilon"]): float(r["tail_peak"]) for r in summary
                 if r["mode"] == mode and r["plant"] == "linear"}
        delta = design["delta_passive"] if mode == "passive" else 0
        probe = np.maximum(0, np.sqrt(L * grid / Q) - delta)
        upper = Q * probe + L * grid / (delta + probe)
        b.loglog(grid / switch, upper, ls=style, color=color, lw=1.05)
        # Concentric open symbols keep both measurements visible at the upper end.
        b.plot(eps / switch, [peaks[e] for e in eps], ls="none", marker=marker,
               color=color, mfc="white", mew=.88, ms=5.1 if mode == "active" else 2.5)
    b.set(xlim=(.0067, 150), ylim=(4.e-6, .05), yticks=10. ** np.arange(-5, -1),
          xticks=10. ** np.arange(-2, 3), xlabel=r"Noise level  $\varepsilon/\varepsilon_4$",
          ylabel="Bound or peak norm")
    b.set_title("(b)  Effect of passive sensing", loc="left", pad=5)
    b.text(.010, .025, "Lines: bound     Symbols: peak", va="center", fontsize=8.5)
    # Label both the analytical curve and the measured peak inside the panel.
    for left, y, color, marker, style, label, size in (
        (.011, .009, BLUE, "o", "-", r"$\delta=0$", 5.1),
        (1.7, .000052, RUST, "s", DASH, r"$\delta=\delta_{\rm p}$", 2.5),
    ):
        b.plot(left * np.array([1., 1.8, 3.24]), [y] * 3, ls=style,
               color=color, lw=1.05, marker=marker, markevery=[1], ms=size,
               mfc="white", mew=.88)
        b.text(left * 4.25, y, label, color=color, va="center")
    b.text(.014, .002, r"$\propto\sqrt{\varepsilon}$", color=BLUE)
    b.text(.115, .000014, r"$\propto\varepsilon$", color=RUST)
    fig.subplots_adjust(left=.085, right=.985, top=.89, bottom=.185, wspace=.34)
    finish(fig, axes, path)


def traces(design, run, path):
    fig, grid = plt.subplots(2, 2, figsize=(6.25, 3.9), sharex="col",
                             gridspec_kw={"height_ratios": [1.12, 1]})
    N = design["N"]
    late = (design["blocks"] - 2) * N
    windows = [(0, 4 * N), (late, late + N)]
    for mode, plant, color, style, column in (
        ("active", "mujoco", BLUE, "-", 0),
        ("active", "linear", RUST, DASH, 0),
        ("active", "mujoco", BLUE, "-", 1),
        ("passive", "mujoco", RUST, DASH, 1),
    ):
        key = f"e4_axis1_plus_alternating_0_{mode}_{plant}"
        with np.load(run / "trajectories" / f"{key}.npz") as data:
            states = np.linalg.norm(data["states"], axis=1)
            u = data["commands"] / design["U"]
        start, end = windows[column]
        t = np.arange(start, end + 1)
        grid[0, column].plot(t, states[t], color=color, lw=1.05, ls=style)
        grid[1, column].stairs(u[start:end] * (1000 if column else 1), t,
                               baseline=None, color=color, lw=1.05, ls=style)
    for j, (start, end) in enumerate(windows):
        state, command = grid[:, j]
        command.set_xlim(start, end)
        command.set_xticks(np.arange(start, end + 1, 6 if j else N))
        state.set_yscale("log")
        state.set_ylim((2e-7, 2.5e-3) if j else (2e-7, 1))
        state.set_yticks([1e-6, 1e-5, 1e-4, 1e-3] if j else [1e-6, 1e-4, 1e-2, 1])
        state.set_ylabel(r"$\|x_t\|_2$")
        command.set_xlabel(r"Sample $t$")
    grid[0, 0].set_title("(a)  Initial tilt, active sensing", loc="left", pad=5)
    grid[0, 1].set_title("(b)  One late block in MuJoCo", loc="left", pad=5)
    grid[1, 0].set(ylabel=r"$u_t/U$", ylim=(-.19, .47), yticks=[-.1, 0, .2, .4])
    grid[1, 1].set(ylabel=r"$10^3 u_t/U$", ylim=(-3.2, 1.3), yticks=[-3, -2, -1, 0, 1])
    # Label the two trajectories directly where their values are well separated.
    grid[0, 0].text(54, .28, "MuJoCo", ha="center", va="center", color=BLUE)
    grid[0, 0].text(54, 3.8e-5, "Linear", ha="center", va="center", color=RUST)
    grid[0, 1].text(late + 15, 1.15e-3, r"$\delta=0$", ha="center", va="center", color=BLUE)
    grid[0, 1].text(late + 15, 2.25e-6, r"$\delta=\delta_{\rm p}$", ha="center", va="center", color=RUST)
    fig.subplots_adjust(left=.087, right=.963, top=.93, bottom=.12, hspace=.15, wspace=.33)
    finish(fig, grid, path)


def generate(results, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.linewidth": .6,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
    })
    cyclic, observer = campaign_paths(results)
    design = manifest(cyclic)["design"]
    rate(design, read_rows(cyclic / "summary.csv"), output / "cartpole_noise_rate.pdf")
    traces(design, cyclic, output / "cartpole_traces.pdf")
    horizon_figure(output / "cartpole_horizons.pdf")
    trial_figure(observer, output / "cartpole_trials.pdf")
