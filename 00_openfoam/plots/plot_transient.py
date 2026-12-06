"""Plot every saved time for each geometry from the original transient campaign."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

data = pd.read_csv(args.csv)
for aspect, case in data.groupby("H_W", sort=True):
    times = list(case.groupby("time_s", sort=True))
    fig, axes = plt.subplots((len(times)+3)//4, 4, figsize=(11, 8), layout="constrained")
    visible = list(axes.flat)[:len(times)]
    for ax, (time, field) in zip(visible, times):
        u = field.pivot(index="y", columns="x", values="u")
        v = field.pivot(index="y", columns="x", values="v")
        image = ax.pcolormesh(u.columns, u.index, np.hypot(u, v), shading="auto",
                              cmap="viridis", vmin=0, vmax=1)
        if np.any(u) or np.any(v):
            ax.streamplot(u.columns, u.index, u, v, color="white", density=.65, linewidth=.5)
        ax.set(title=f"t = {time:g} s", aspect="equal", xlim=(0, 1), ylim=(0, aspect),
               xlabel="x (m)", ylabel="y (m)")
    for ax in list(axes.flat)[len(times):]:
        ax.set_visible(False)
    fig.colorbar(image, ax=visible, label="Speed (m/s)", shrink=.70)
    fig.suptitle(f"OpenFOAM transient fields | H/W = {aspect:g}")
    fig.savefig(args.output / f"transient_AR_{aspect:.2f}.png", dpi=160)
    plt.close(fig)
