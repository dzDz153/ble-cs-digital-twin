#!/usr/bin/env python3
"""Run recorded procedures through the corridor twin and compare the distances.

    python scripts/replay_recordings.py --run 261217-1reflC --n 100

For every chosen procedure the twin starts at the recorded pose and velocity and visits
the channels in the recorded order. Path amplitudes and phases are drawn at random, so
compare the distributions, not single values. The .dmodl holds the distinct paths only:
the random echo tail and the receiver noise of the paper are not part of it.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cs_twin import CorridorTwin, ifft_distance
from cs_twin.data import load_cs, paper_selection, poses, recorded_tones

T_STEP = 0.273e-3       # s, apparent time between two tones in the recordings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="261217-1reflC")
    ap.add_argument("--ap", type=int, default=0, choices=range(4), help="antenna path")
    ap.add_argument("--n", type=int, default=100, help="number of procedures, about 1 s each")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    a = ap.parse_args()

    d = load_cs(a.run)
    if d.empty:
        sys.exit(f"no run {a.run}")
    d = paper_selection(d)
    d = d[d[f"ap{a.ap}_tq"].eq("ok")]
    if d.empty:
        sys.exit(f"no usable rows for run {a.run}, antenna path {a.ap}")
    d = d.sample(min(a.n, len(d)), random_state=a.seed).sort_values("mocap_time")

    twin = CorridorTwin()
    twin.set_antenna_path(a.ap)
    rng, rows = np.random.default_rng(a.seed), []
    for (_, row), refl, tag, vel in zip(d.iterrows(), *poses(d)):
        twin.set_params(ax=refl[0], ay=refl[1], az=refl[2], zt=tag[2], vcx=vel[0], vcy=vel[1])
        twin.draw_paths(rng)
        start = tag - 36 * T_STEP * vel             # tag is the position in the middle of the procedure
        twin.reset(T_STEP, px=start[0], py=start[1], vx=vel[0], vy=vel[1])
        sim, rec = twin.procedure(T_STEP, hop=row.ch)["H"], recorded_tones(row, a.ap)
        rows.append((row.mocap_time, np.linalg.norm(tag - refl), ifft_distance(rec),
                     ifft_distance(np.where(rec != 0, sim, 0)), row[f"ap{a.ap}_ifft"]))
    r = pd.DataFrame(rows, columns=["mocap_time", "true_m", "recorded_m", "twin_m", "device_m"])

    a.out.mkdir(parents=True, exist_ok=True)
    name = a.out / f"replay_{a.run}_ap{a.ap}"
    r.round(4).to_csv(f"{name}.csv", index=False)
    print(f"{a.run}, antenna path {a.ap}, {len(r)} procedures")
    fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
    for col, label, color in (("device_m", "device, recorded", "#3c3c38"), ("recorded_m", "IFFT, recorded tones", "#2e6f9e"),
                              ("twin_m", "IFFT, twin", "#d08a1e")):
        e = (r[col] - r.true_m).dropna()
        off = e.median()
        print(f"  {label:21s} median offset {off:5.2f} m, mean error without it {(e - off).abs().mean():.2f} m")
        x = np.sort((e - off).abs())
        ax.step(x, np.arange(1, len(x) + 1) / len(x), color=color, label=label)
    ax.set(xlim=(0, 5), ylim=(0, 1), xlabel="absolute error without median offset (m)", ylabel="share of procedures",
           title=f"{a.run}, antenna path {a.ap}")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(f"{name}.png", dpi=200)
    print(f"wrote {name}.csv and .png")


if __name__ == "__main__":
    main()
