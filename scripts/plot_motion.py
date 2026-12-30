#!/usr/bin/env python3
"""Draw the ten motion tracks on the corridor plan: figures/motion_tracks.png."""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cs_twin.data import DATA, SPOTS, load_track, reflector


def walls():
    svg = (DATA / "map" / "corridor-plan.svg").read_text()
    d = re.search(r'id="walls"[^>]* d="([^"]*)"', svg).group(1)
    for seg in re.findall(r"M[^M]*", d):
        yield zip(*[map(float, p.split()) for p in re.split(r"[ML]", seg) if p.strip()])


days = {"261217": "17 Dec 2026", "261218": "18 Dec 2026"}
fig, axs = plt.subplots(5, 2, figsize=(9, 6.4), sharex=True, sharey=True, layout="constrained")
for i, spot in enumerate(SPOTS):
    for j, (day, label) in enumerate(days.items()):
        ax, t = axs[i, j], load_track(day, spot)
        for w in walls():
            ax.plot(*w, color="#3c3c38", lw=1.2)
        ax.plot(t.y, t.x, ",", color="#2e6f9e", alpha=0.6, rasterized=True)
        x, y, _ = reflector(day, spot)
        ax.plot(y, x, "*", ms=10, mfc="#e8542f", mec="white")
        ax.set(xlim=(2, 25), ylim=(4.5, -2.2), aspect="equal")
        if i == 0:
            ax.set_title(label)
        if j == 0:
            ax.set_ylabel(f"spot {spot}\nx (m)")
        if i == 4:
            ax.set_xlabel("y (m), along the corridor")
out = ROOT / "figures" / "motion_tracks.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=200)
print(f"wrote {out}")
