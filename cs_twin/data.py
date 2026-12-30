"""Load the recordings and map them to the testbed frame of the corridor model."""
from pathlib import Path

import numpy as np
import pandas as pd

from .physics import CHANNELS

DATA = Path(__file__).resolve().parents[1] / "data"
SPOTS = "ABCDE"
CS_DELAY = 0.07   # s, the procedure ran about 70 ms before the logged time (see the dataset README)


def fit_rigid(q, t):
    """Rotation R and shift s with t = R q + s (least squares, no scale, no mirroring)."""
    qc, tc = q.mean(0), t.mean(0)
    u, _, vt = np.linalg.svd((q - qc).T @ (t - tc))
    d = np.ones(q.shape[1])
    d[-1] = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag(d) @ u.T
    return r, tc - r @ qc


def runs():
    return pd.read_csv(DATA / "motion" / "runs.csv", dtype={"day": str})


def frame(day):
    """Rotation R and shift s from the Qualisys frame of one day to the testbed frame (m).

    Fitted to the five surveyed reflector spots. z becomes the height above the floor.
    """
    r = runs()
    r = r[r.day == day].set_index("refl").loc[list(SPOTS)]
    s = pd.read_csv(DATA / "map" / "reflectors_2026-12-18.csv")
    s = s.set_index(s.name.str[-1]).loc[list(SPOTS)]
    return fit_rigid(r[["refl_x_mm", "refl_y_mm", "refl_z_mm"]].to_numpy() / 1000,
                     s[["x_m", "y_m", "z_m"]].to_numpy())


def load_track(day, spot):
    """Motion of one run at 20 Hz: t_s and x, y, z in the testbed frame (m)."""
    d = pd.read_csv(DATA / "motion" / f"{day}_{spot}.csv")
    R, s = frame(day)
    p = d[["x_mm", "y_mm", "z_mm"]].to_numpy() / 1000 @ R.T + s
    return pd.DataFrame(dict(t_s=d.t_s, x=p[:, 0], y=p[:, 1], z=p[:, 2]))


def reflector(day, spot):
    """Reflector position in the testbed frame (m), as seen by the cameras."""
    r = runs().set_index(["day", "refl"]).loc[(day, spot)]
    R, s = frame(day)
    return R @ np.array([r.refl_x_mm, r.refl_y_mm, r.refl_z_mm], float) / 1000 + s


def load_cs(run=None, columns=None, path=DATA / "channel_sounding" / "cs-mocap.parquet"):
    """Channel Sounding table, one row per procedure. run: for example '261217-1reflC'."""
    return pd.read_parquet(path, columns=columns, filters=None if run is None else [("dataset", "==", run)])


def paper_selection(d, min_tones=20):
    """The procedures used in the paper: 37,848 of the 38,906 recorded ones.

    Kept are rows with a known tag position and at least `min_tones` tones of high quality
    on both devices for one or more antenna paths.
    """
    known = d[["initiator_x", "initiator_y", "initiator_z", "vx", "vy", "vz"]].notna().all(axis=1).to_numpy()
    tones = np.zeros(len(d), int)
    for ap in range(4):
        f = {k: np.stack(d[f"ap{ap}_{k}"].to_numpy()) for k in ("i_l", "q_l", "i_p", "q_p", "tqi_l", "tqi_p")}
        good = ((f["tqi_l"] == 0) & (f["tqi_p"] == 0)
                & ((f["i_l"] != 0) | (f["q_l"] != 0)) & ((f["i_p"] != 0) | (f["q_p"] != 0)))
        tones = np.maximum(tones, good.sum(1))
    return d[known & (tones >= min_tones)]


def poses(d, delay=CS_DELAY):
    """Reflector position, tag position and tag velocity of every row, testbed frame.

    The tag is moved back by `delay` seconds to where it was during the procedure.
    """
    day = d.dataset.iloc[0][:6]
    if (d.dataset.str[:6] != day).any():
        raise ValueError("rows of one day only, the camera frame changes between days")
    R, s = frame(day)
    refl = d[["reflector_x", "reflector_y", "reflector_z"]].to_numpy(float) @ R.T + s
    tag = d[["initiator_x", "initiator_y", "initiator_z"]].to_numpy(float) @ R.T + s
    vel = d[["vx", "vy", "vz"]].to_numpy(float) @ R.T
    return refl, tag - delay * vel, vel


def recorded_tones(row, ap=0):
    """Round-trip product of one antenna path in the order of CHANNELS, 0 where quality is not high."""
    f = {k: np.asarray(row[f"ap{ap}_{k}"], float) for k in ("i_l", "q_l", "i_p", "q_p", "tqi_l", "tqi_p")}
    h = (f["i_l"] + 1j * f["q_l"]) * (f["i_p"] + 1j * f["q_p"])
    h[(f["tqi_l"] != 0) | (f["tqi_p"] != 0)] = 0
    grid = np.zeros(79, complex)
    grid[np.asarray(row["ch"], int)] = h
    return grid[CHANNELS]
