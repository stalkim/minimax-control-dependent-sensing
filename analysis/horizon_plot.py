"""Performance and actuation trade-off on the nominal linear plant (Figure S2)."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import json
from decimal import Decimal as D, ROUND_DOWN, ROUND_UP

def horizon_data():
    report = json.loads((Path(__file__).resolve().parents[1] / "reference_tables/horizons.json").read_text())
    h = np.arange(22, 33)
    rows = [report["horizons"][str(k)] for k in h]
    observer = D(report["observer_upper"][1])
    radius = [max(D(r["lower_phase_7"][0]), D(r["lower_phase_9"][0])) for r in rows]
    # For every amplitude, take the stronger of the two lower bounds from (63).
    # Divide by an upper endpoint for the observer and truncate towards zero.
    ratio = [float((v / observer).quantize(D("0.0001"), rounding=ROUND_DOWN)) for v in radius]
    # The input test is for the balanced probe, at the common noise ceiling.
    command = [float(max(D(r[k][1]) for k in ("I0", "Irec")).quantize(D("0.0001"), rounding=ROUND_UP)) for r in rows]
    return h, ratio, command

def horizon_figure(path):
    h, ratio, command = horizon_data()
    blue, black = "#005A8D", "#222222"
    style = dict(lw=1.05, ms=4.5, marker="o", mfc="white", mew=1)
    fig, a = plt.subplots(figsize=(4.8, 2.66))
    a.plot(command, ratio, color=blue, **style)
    a.set(xlim=(.5,1.02), ylim=(8.65,19.8), yticks=[10,12,14,16,18],
          ylabel="Lower bound on the radius ratio",
          xlabel=r"Normalized input bound, $\max\{I_0,I_{\rm rec}\}/U$")
    for k in [0,10]:
        a.annotate(r"$H="+str(h[k])+"$", xy=(command[k], ratio[k]),
                   xytext=(-6,10) if k==0 else (7,4), textcoords="offset points",ha="right" if k==0 else "left",fontsize=9.5)
    a.axvline(1, color=black, lw=.7, ls=(0, (5, 3)), zorder=0)
    a.tick_params(direction="in", top=True, right=True, length=3, width=.6, pad=3)
    fig.subplots_adjust(left=.128, right=.98, top=.96, bottom=.195)
    fig.savefig(path, facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
