#!/usr/bin/env python3
"""Smallest example: one Channel Sounding procedure with a moving tag, in both models."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cs_twin import CorridorTwin, RoomTwin, ifft_distance

rng = np.random.default_rng(1)

room = RoomTwin(Lx=20.0, Ly=8.0, ax=1.0, ay=4.0, tau_hw=0.0, vcx=1.0)    # your own room
room.reset(px=6.0, py=3.0, vx=1.0)                                       # walks away at 1 m/s
corridor = CorridorTwin(ax=1.09, ay=14.53, az=1.40, zt=1.2, vcy=1.0)     # reflector at spot C
corridor.draw_paths(rng)                                                 # random path amplitudes and phases
corridor.reset(px=1.3, py=19.0, vy=1.0)

for name, twin in (("room", room), ("corridor", corridor)):
    r = twin.procedure(rng=rng)
    print(f"{name:9s} direct {r['distance']:.2f} m, IFFT {ifft_distance(r['H']):.2f} m")
print("The corridor model contains the fitted hardware delay, so its distances read long.")
