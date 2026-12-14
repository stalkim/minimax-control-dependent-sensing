"""Publication plots and MuJoCo replay of saved experiment traces.

The renderer never integrates dynamics. A smoke image is a technical model
showcase, not a scientific result. Scientific figures require driver outputs.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np


COLORS = {"active": "#35618D", "passive": "#B56A32"}
MODE_LABELS = {"active": "Active only", "passive": "Passive assisted"}


@dataclass(frozen=True)
class SavedTrace:
    """A single saved run, separating physical xi from declared normalized x."""

    case_id: str
    plant: str
    mode: str
    epsilon: float
    time: np.ndarray
    physical_state: np.ndarray
    normalized_state: np.ndarray
    command: np.ndarray
    gain: np.ndarray
    phase: np.ndarray
    input_limit: float

    def __post_init__(self):
        n = len(self.time)
        if n < 2 or self.mode not in MODE_LABELS:
            raise ValueError("a trace needs at least two samples and a known sensing mode")
        for name in ("time", "physical_state", "normalized_state", "command", "gain"):
            value = np.asarray(getattr(self, name), dtype=float)
            expected = (n, 4) if name.endswith("state") else (n,)
            if value.shape != expected or not np.all(np.isfinite(value)):
                raise ValueError(f"invalid saved {name}: expected finite {expected}")
        if np.any(np.diff(self.time) <= 0):
            raise ValueError("saved times must be strictly increasing")
        if len(self.phase) != n or not set(self.phase).issubset({"probe", "steer", "terminal"}):
            raise ValueError("unrecognized or missing saved phase")
        if not np.isfinite(self.input_limit) or self.input_limit <= 0:
            raise ValueError("input_limit must be positive")
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be positive")


class ReplayRenderer:
    """Render physical saved states using the unchanged source-model geometry."""

    def __init__(self, width=640, height=400, control_interval=0.01, camera="fixed"):
        os.environ.setdefault("MUJOCO_GL", "egl")
        import mujoco
        from model import CartpolePlant

        self.mujoco = mujoco
        self.plant = CartpolePlant(control_interval)
        self.model = self.plant.physics.model.ptr
        self.data = self.plant.physics.data.ptr
        self.camera = camera
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)

    def frame(self, physical_state, command=0.0, time=0.0):
        state = np.asarray(physical_state, dtype=float)
        if state.shape != (4,) or not np.all(np.isfinite(state)):
            raise ValueError("replay requires a finite physical state of shape (4,)")
        if not np.isfinite(command) or not np.isfinite(time):
            raise ValueError("replay command and time must be finite")
        self.data.qpos[:] = state[:2]
        self.data.qvel[:] = state[2:]
        self.data.ctrl[:] = command
        self.data.time = time
        # Forward kinematics/dynamics only: mj_step is deliberately never used.
        self.mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera)
        return self.renderer.render().copy()

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@contextmanager
def paper_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "lines.linewidth": 1.2,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.025,
    }):
        yield plt


def save_vector_figure(fig, path):
    """Stable vector output, without environment-dependent creation dates."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})


def load_run(run_dir):
    """Validate the saved schema; never select a favorable trajectory here."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    design = manifest["design"]
    scale = np.asarray(design["state_scale"], dtype=float)
    if scale.shape != (4,) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("manifest design.state_scale must give four positive physical scales")
    with (run_dir / "traces.csv").open(newline="") as stream:
        grouped = defaultdict(list)
        for row in csv.DictReader(stream):
            grouped[row["case_id"]].append(row)
    traces = []
    for case_id, rows in sorted(grouped.items()):
        rows.sort(key=lambda row: int(row["step"]))
        if len({(r["plant"], r["mode"], r["epsilon"], r["noise_id"]) for r in rows}) != 1:
            raise ValueError("case metadata changed inside a saved trace")
        time = np.array([float(r["time"]) for r in rows])
        physical = np.array([[float(r[f"x{j}"]) for j in range(4)] for r in rows])
        normalized = physical / scale
        logged_norm = np.array([float(r["state_norm"]) for r in rows])
        if not np.allclose(np.linalg.norm(normalized, axis=1), logged_norm, rtol=1e-9, atol=1e-14):
            raise ValueError("physical states and logged normalized state norms disagree")
        traces.append(SavedTrace(
            case_id=case_id, plant=rows[0]["plant"], mode=rows[0]["mode"],
            epsilon=float(rows[0]["epsilon"]), time=time, physical_state=physical,
            normalized_state=normalized,
            command=np.array([float(r["u"]) for r in rows]),
            gain=np.array([float(r["gain"]) for r in rows]),
            phase=np.array([r["phase"] for r in rows]), input_limit=float(design["U"]),
        ))
    expected = {(plant, mode) for plant in ("linear", "mujoco") for mode in MODE_LABELS}
    if len(traces) != 4 or {(t.plant, t.mode) for t in traces} != expected:
        raise ValueError("traces.csv must contain exactly the four predeclared matched traces")
    for trace in traces[1:]:
        if trace.epsilon != traces[0].epsilon or not np.array_equal(trace.time, traces[0].time):
            raise ValueError("showcase traces must have equal epsilon and synchronized saved times")
        if not np.array_equal(trace.physical_state[0], traces[0].physical_state[0]):
            raise ValueError("showcase traces must share their initial physical state")
        if not np.array_equal(trace.phase, traces[0].phase):
            raise ValueError("matched showcase traces must use the same recorded phase schedule")
    with (run_dir / "summary.csv").open(newline="") as stream:
        summary = list(csv.DictReader(stream))
    return manifest, traces, summary


def _column(rows, name):
    return np.array([float(r[name]) if str(r.get(name, "")).strip() else np.nan for r in rows])


def noise_rate_figure(summary, output):
    """Theory curves come only from saved analytical columns, not fitted slopes."""
    with paper_style() as plt:
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95), sharey=True)
        handles, labels, failures = [], [], 0
        for ax, mode in zip(axes, MODE_LABELS):
            linear = sorted([r for r in summary if r["mode"] == mode and r["plant"] == "linear"],
                            key=lambda r: float(r["epsilon"]))
            if not linear:
                raise ValueError(f"no saved linear-model summary for {mode}")
            epsilon = _column(linear, "epsilon")
            for field, label, style in (
                ("lower_bound", "All-policy lower (linear)", ":"),
                ("cyclic_radius", "Cyclic radius (linear)", "--"),
                ("upper_bound", "Certificate (linear)", "-."),
            ):
                values = _column(linear, field)
                if field == "cyclic_radius" and np.all(np.isnan(values)):
                    # A vector-output error ball is not a scalar-error box.
                    # Do not manufacture an exact radius from box vertices.
                    continue
                if not np.all(np.isfinite(values)) or np.any(values <= 0):
                    raise ValueError(f"missing/nonpositive analytical {field}")
                line, = ax.loglog(epsilon, values, style, color="#65717B", linewidth=1.0)
                if mode == "active":
                    handles.append(line)
                    labels.append(label)
            for plant, marker, label in (("linear", "o", "Linear saved tail peak"),
                                         ("mujoco", "x", "MuJoCo saved tail peak")):
                rows = sorted([r for r in summary if r["mode"] == mode and r["plant"] == plant],
                              key=lambda r: float(r["epsilon"]))
                values, eps = _column(rows, "tail_peak"), _column(rows, "epsilon")
                failed = _column(rows, "failures") > 0
                failures += int(failed.sum())
                valid = np.isfinite(values) & (values > 0) & ~failed
                shown = values.copy()
                shown[~valid] = np.nan
                line, = ax.loglog(eps, shown, marker=marker, linestyle="-" if plant == "linear" else "none",
                                 color=COLORS[mode], markersize=4, markerfacecolor="white", linewidth=0.9)
                if mode == "active":
                    handles.append(line)
                    labels.append(label)
            ax.set_title(MODE_LABELS[mode])
            ax.set_xlabel(r"Noise bound $\varepsilon$")
            ax.grid(True, which="major", color="#E4E8EC", linewidth=0.5)
            ax.minorticks_off()
        axes[0].set_ylabel("Normalized state radius / peak")
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
                   bbox_to_anchor=(0.5, 1.015), columnspacing=1.0, handlelength=2.2)
        note = "Markers: maxima over saved tail windows, not asymptotic or statistical certificates."
        if failures:
            note += f" {failures} failed settings are not plotted."
        fig.text(0.5, 0.015, note, ha="center", fontsize=6.6)
        fig.subplots_adjust(left=0.105, right=0.98, bottom=0.20, top=0.75, wspace=0.17)
        save_vector_figure(fig, output)
        plt.close(fig)


def trace_figure(traces, output):
    """Saved linear/nonlinear comparisons; state norm uses declared scales."""
    with paper_style() as plt:
        fig, axes = plt.subplots(3, 2, figsize=(7.0, 4.35), sharex="col")
        phase_trace = traces[0]
        flags = np.r_[False, phase_trace.phase == "probe", False].astype(int)
        starts, ends = np.flatnonzero(np.diff(flags) == 1), np.flatnonzero(np.diff(flags) == -1)
        if len(starts) < 2:
            raise ValueError("the declared tail zoom requires at least two saved blocks")
        tail_start = phase_trace.time[starts[-2]]
        for col in range(2):
            window_start = phase_trace.time[0] if col == 0 else tail_start
            for end in ends:
                right = phase_trace.time[min(end, len(phase_trace.time) - 1)]
                if right < window_start:
                    continue
                for ax in axes[:, col]:
                    ax.axvline(right, color="#515B65", linestyle=":", linewidth=0.65, zorder=1)
            for trace in traces:
                style = "-" if trace.plant == "linear" else "--"
                label = f"{MODE_LABELS[trace.mode]}: {'linear' if trace.plant == 'linear' else 'MuJoCo'}"
                values = (np.linalg.norm(trace.normalized_state, axis=1),
                          trace.command / trace.input_limit, trace.gain)
                selected = trace.time >= window_start
                for row, value in enumerate(values):
                    axes[row, col].plot(trace.time[selected], value[selected], style, color=COLORS[trace.mode],
                                        label=label, linewidth=1.15,
                                        drawstyle="default" if row == 0 else "steps-post")
            axes[2, col].set_xlabel("Time (s)")
            for ax in axes[:, col]:
                ax.set_xlim(window_start, phase_trace.time[-1])
        axes[0, 0].set_title("Full saved record")
        axes[0, 1].set_title("Final two blocks: same traces, rescaled axes")
        # Positive measured norms may span several orders. A log axis exposes
        # small nonzero passive errors without adding floors or magnifying motion.
        if all(np.all(np.linalg.norm(t.normalized_state[t.time >= tail_start], axis=1) > 0)
               for t in traces):
            axes[0, 1].set_yscale("log")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.025), ncol=2,
                   frameon=False, columnspacing=1.5, handlelength=2.5)
        for ax, ylabel in zip(axes[:, 0], (r"$\|x_t\|_2$", r"$u_t/U$", r"Sensor gain $\sigma_t$")):
            ax.set_ylabel(ylabel)
        for ax in axes.flat:
            ax.grid(True, color="#E4E8EC", linewidth=0.5)
            if ax.get_yscale() == "linear":
                ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
        fig.text(0.5, 0.015, "Dotted vertical lines: ends of observation stages. State norm uses the declared physical normalization.",
                 ha="center", fontsize=6.6)
        fig.subplots_adjust(left=0.105, right=0.98, bottom=0.15, top=0.82, wspace=0.25, hspace=0.30)
        save_vector_figure(fig, output)
        plt.close(fig)


def replay_indices(saved_time, fps, duration=None):
    """Causal zero-order-held playback; do not invent intermediate states."""
    saved_time = np.asarray(saved_time, dtype=float)
    if len(saved_time) < 2 or np.any(np.diff(saved_time) <= 0) or not np.isfinite(fps) or fps <= 0:
        raise ValueError("replay requires increasing saved times and positive fps")
    if duration is not None and (not np.isfinite(duration) or duration <= 0):
        raise ValueError("duration must be finite and positive")
    end = saved_time[-1] if duration is None else min(saved_time[-1], saved_time[0] + duration)
    frame_time = np.arange(saved_time[0], end + 1e-10, 1.0 / fps)
    indices = np.searchsorted(saved_time, frame_time, side="right") - 1
    return frame_time, indices


def movie(traces, output, dt, fps=10.0, duration=None):
    """Synchronized physical-scale MuJoCo states with measured-signal panels."""
    from PIL import Image, ImageDraw, ImageFont
    import imageio.v2 as imageio

    output = Path(output)
    selected = [next(t for t in traces if t.mode == mode and t.plant == "mujoco") for mode in MODE_LABELS]
    times, indices = replay_indices(selected[0].time, fps, duration)
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    titlefont = ImageFont.truetype("DejaVuSans.ttf", 23)
    with paper_style() as plt, ReplayRenderer(control_interval=dt, width=640, height=360) as renderer:
        fig, axes = plt.subplots(1, 3, figsize=(12.8, 2.45), dpi=100)
        cursors = []
        end = times[-1]
        for ax in axes:
            ax.grid(True, color="#E4E8EC", linewidth=0.6)
        for trace in selected:
            values = (np.linalg.norm(trace.normalized_state, axis=1),
                      trace.command / trace.input_limit, trace.gain)
            shown = trace.time <= end
            for row, (ax, value) in enumerate(zip(axes, values)):
                ax.plot(trace.time[shown], value[shown], color=COLORS[trace.mode],
                        label=MODE_LABELS[trace.mode], linewidth=1.3,
                        drawstyle="default" if row == 0 else "steps-post")
        for ax, ylabel in zip(axes, (r"$\|x_t\|_2$", r"$u_t/U$", r"$\sigma_t$ (emulated gain)")):
            ax.set(xlabel="Time (s)", ylabel=ylabel, xlim=(times[0], max(end, times[0] + 0.1)))
            ax.xaxis.label.set_size(10)
            ax.yaxis.label.set_size(10)
            ax.tick_params(labelsize=9)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
            cursors.append(ax.axvline(times[0], color="#38434C", linewidth=0.9))
        if all(np.all(np.linalg.norm(t.normalized_state, axis=1) > 0) for t in selected):
            axes[0].set_yscale("log")
            axes[0].set_ylabel(r"$\|x_t\|_2$ (log axis)", fontsize=10)
        axes[0].legend(frameon=False)
        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.23, top=0.91, wspace=0.3)
        with imageio.get_writer(output, fps=fps, codec="libx264", quality=8, macro_block_size=1) as writer:
            for frame_number, (frame_time, index) in enumerate(zip(times, indices)):
                canvas = Image.new("RGB", (1280, 710), "white")
                draw = ImageDraw.Draw(canvas)
                draw.text((22, 10), "Simulation | emulated sensor | physical state scale ×1", font=titlefont, fill="#172B3A")
                draw.text((22, 40), f"Saved-state replay (no interpolation)  |  t = {frame_time:.2f} s  |  sample t = {selected[0].time[index]:.2f} s  |  epsilon = {selected[0].epsilon:.3g}", font=font, fill="#364D5E")
                for col, trace in enumerate(selected):
                    image = renderer.frame(trace.physical_state[index], trace.command[index], trace.time[index])
                    canvas.paste(Image.fromarray(image), (640 * col, 100))
                    draw.text((640 * col + 20, 74), f"{MODE_LABELS[trace.mode]}   |   {trace.phase[index]}   |   gain {trace.gain[index]:.3g}", font=font, fill=COLORS[trace.mode])
                    draw.rectangle((640 * col, 431, 640 * (col + 1), 460), fill="white")
                    position, angle = trace.physical_state[index, :2]
                    draw.text((640 * col + 20, 434), f"Cart position {position:.4g} m   |   Pole angle {angle:.4g} rad", font=font, fill="#364D5E")
                for cursor in cursors:
                    cursor.set_xdata([frame_time, frame_time])
                fig.canvas.draw()
                chart = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
                canvas.paste(Image.fromarray(chart), (0, 465))
                writer.append_data(np.asarray(canvas))
                if frame_number == 0:
                    canvas.save(output.with_suffix(".png"))
        plt.close(fig)
    return {"frames": len(indices), "fps": fps, "first_time": float(times[0]),
            "last_time": float(times[-1]), "physical_state_amplification": 1.0,
            "replay": "zero-order hold of saved physical states; no integration or interpolation",
            "case_ids": [t.case_id for t in selected]}


def export_run(run_dir, output_dir, with_movie=False, fps=10.0, duration=None):
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    manifest, traces, summary = load_run(run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    noise_rate_figure(summary, output_dir / "noise_rate.pdf")
    trace_figure(traces, output_dir / "linear_nonlinear_traces.pdf")
    result = {"source_files": {name: hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
                               for name in ("manifest.json", "traces.csv", "summary.csv")},
              "exporter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "trace_case_ids": [t.case_id for t in traces],
              "scope": "saved finite-window trajectories; theoretical curves apply to the linear surrogate"}
    if with_movie:
        result["movie"] = movie(traces, output_dir / "sensing_comparison.mp4", manifest["design"]["dt"], fps, duration)
    artifacts = ["noise_rate.pdf", "linear_nonlinear_traces.pdf"]
    if with_movie:
        artifacts.extend(["sensing_comparison.mp4", "sensing_comparison.png"])
    result["artifacts"] = {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
                           for name in artifacts}
    (output_dir / "visual_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def smoke(output_dir):
    """One source-equilibrium image; explicitly not an experimental result."""
    from PIL import Image, ImageDraw, ImageFont

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with ReplayRenderer(width=640, height=360) as renderer:
        pixels = renderer.frame(np.zeros(4))
        source = renderer.plant.source_metadata()
    canvas = Image.new("RGB", (640, 450), "white")
    canvas.paste(Image.fromarray(pixels), (0, 90))
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.truetype("DejaVuSans.ttf", 19)
    label = ImageFont.truetype("DejaVuSans.ttf", 14)
    draw.text((18, 12), "DM Control cartpole | Headless MuJoCo", font=heading, fill="#172B3A")
    draw.text((18, 42), "TECHNICAL SHOWCASE ONLY — source upright equilibrium", font=label, fill="#172B3A")
    draw.text((18, 63), "No control experiment. Physical geometry and state scale unchanged.", font=label, fill="#172B3A")
    image_path = output_dir / "render_smoke.png"
    canvas.save(image_path)
    manifest = {
        "kind": "technical rendering smoke, not scientific evidence",
        "backend": os.environ.get("MUJOCO_GL"), "camera": "fixed",
        "physical_state": [0.0] * 4, "command": 0.0, "state_amplification": 1.0,
        "source_xml_sha256": source["xml_sha256"],
        "versions": source["versions"], "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
    }
    (output_dir / "render_smoke.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="render only the source equilibrium")
    parser.add_argument("--run", type=Path, help="directory containing saved manifest/traces/summary")
    parser.add_argument("--movie", action="store_true", help="also render synchronized MuJoCo replay")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--duration", type=float, help="optional excerpt duration in physical seconds")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.smoke:
        print(json.dumps(smoke(args.output), indent=2))
    elif args.run:
        print(json.dumps(export_run(args.run, args.output, args.movie, args.fps, args.duration), indent=2))
    else:
        parser.error("scientific replay requires a saved experiment run")


if __name__ == "__main__":
    main()
