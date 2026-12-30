"""Python interface to the two .dmodl files, using the modelSolver core in the dTwin package."""
import json
import sys
from pathlib import Path

import dTwin
import numpy as np

from . import physics as room

MODEL = Path(__file__).resolve().parents[1] / "model"
sys.path.insert(0, str(MODEL / "corridor"))
import corridor_physics as corridor  # noqa: E402


class _Twin:
    """Shared solver handling. Subclasses set the file, the defaults and the start values."""

    dmodl = None
    state = {}

    def __init__(self, dmodl=None, **params):
        path = Path(dmodl or self.dmodl)
        self.model = dTwin.createRealDynamicModel(dTwin.DynamicProblem.DAE, dTwin.getConsoleLogger())
        if not self.model.initFromFile(str(path)):
            raise RuntimeError(f"dTwin could not load {path}")
        self.solver = self.model.getSolverInterface()
        self._var = {str(n): i for i, n in enumerate(self.model.getVariableNames())}
        self._out = self.model.getOutputSymbolIndices()
        self.column = {str(n): i for i, n in enumerate(self.model.getOutputSymbolNames(self._out))}
        self._col = {s: np.array([self.column[f"{s}{k}"] for k in room.CHANNELS])
                     for s in ("Gr", "Gi", "Hr", "Hi", "Int")}
        self._par, self._dt = {}, None
        self.params = self.defaults()
        self.set_params(**{**self.params, **params})

    def set_params(self, **kw):
        """Change model parameters, also between two steps."""
        unknown = set(kw) - set(self.params)
        if unknown:
            raise KeyError(f"unknown parameters: {sorted(unknown)}")
        self.params.update(kw)
        values = {k: v for k, v in kw.items() if not self.is_phase(k)}
        if len(values) < len(kw):       # the model holds one phase per path
            values.update({f"ph{i}": p for i, p in enumerate(self.phases(), 1)})
        idx, val = dTwin.UintVector(len(values)), dTwin.DoubleVector(len(values))
        for j, (k, v) in enumerate(values.items()):
            if k not in self._par:
                self._par[k] = self.model.getParameterIndex(k)
                if self._par[k] < 0:
                    raise KeyError(f"parameter {k} is not in the .dmodl")
            idx[j], val[j] = self._par[k], float(v)
        self.model.setParameterValues(idx, val)

    def _set_dt(self, dt):
        if dt != self._dt:
            self.solver.setStepSize(dt)
            self._dt = dt

    def reset(self, dt=2.73e-4, **state):
        """Start at the given states, for example px, py, vx, vy. Others take their defaults."""
        unknown = set(state) - set(self.state)
        if unknown:
            raise KeyError(f"unknown states: {sorted(unknown)}")
        self._set_dt(dt)
        self.solver.reset(0.0)
        x = {**self.state, **state}
        L, a, G, H, more = self.reference(x)
        x.update(more, pwr_sum=np.sum(a ** 2), k_los=a[0] ** 2 / np.sum(a ** 2),
                 psi_lo=2 * np.pi * x["dflo"] * self.params["T_delta"])
        for i, (l, b) in enumerate(zip(L, a), 1):
            x[f"L{i}"], x[f"a{i}"] = l, b
        for s, arr in (("Gr", G.real), ("Gi", G.imag), ("Hr", H.real), ("Hi", H.imag)):
            x.update({f"{s}{k}": arr[j] for j, k in enumerate(room.CHANNELS)})
        v = self.model.getVariableValues()
        for k, val in x.items():
            v[self._var[k]] = float(val)
        self.model.setVariableValues(v)

    def step(self, dt=None):
        """Advance one solver step and return all outputs (`column` gives the order)."""
        if dt is not None:
            self._set_dt(dt)
        r = self.solver.step()
        if r != dTwin.Solution.OK:
            raise RuntimeError(f"solver step failed: {r}")
        return np.fromiter(self.model.getOutputSymbolValues(self._out), float, len(self.column))

    def tones(self, out):
        """Complex one-way channel G and round-trip product H on the 72 channels."""
        c = self._col
        return out[c["Gr"]] + 1j * out[c["Gi"]], out[c["Hr"]] + 1j * out[c["Hi"]]

    def procedure(self, t_step=2.73e-4, hop=None, rng=None):
        """Run one CS procedure: one solver step per channel while the tag moves.

        hop: order of the 72 channels (default: random).
        Returns H and G in the order of CHANNELS, the time of each tone,
        the mean direct distance and the noise-free RTT distance.
        """
        if hop is None:
            hop = (rng or np.random.default_rng()).permutation(room.CHANNELS)
        if sorted(hop) != list(room.CHANNELS):
            raise ValueError("hop must contain each of the 72 channels once")
        pos = {k: j for j, k in enumerate(room.CHANNELS)}
        G, H, t = np.zeros(72, complex), np.zeros(72, complex), np.zeros(72)
        L1, rtt = np.zeros(72), np.zeros(72)
        for i, k in enumerate(hop):
            out = self.step(t_step)
            g, h = self.tones(out)
            j = pos[k]
            G[j], H[j], t[j] = g[j], h[j], (i + 1) * t_step
            L1[i], rtt[i] = out[self.column["L1"]], out[self.column["d_rtt"]]
        if not np.isfinite(H).all():
            raise RuntimeError("solver returned non-finite tones")
        return dict(H=H, G=G, t=t, distance=L1.mean(), rtt=rtt.mean())


class RoomTwin(_Twin):
    """General box-shaped room: 12 paths, generic coefficients, not fitted to recordings.

    x and y run along the walls, the anchor is at (ax, ay, az).
    """

    dmodl = MODEL / "room" / "bt_cs_kinematic_multipath.dmodl"
    state = dict(px=3.0, py=2.0, vx=0.0, vy=0.0, bx=2.0, by=3.0, bvx=0.0, bvy=0.0, dflo=0.0, eps=0.0, Ecs=0.0)

    def defaults(self):
        return dict(room.DEFAULTS)

    def is_phase(self, k):
        return k in ("phb", "phB")

    def phases(self):
        return room.path_phases(self.params)

    def reference(self, x):
        """NumPy values of the algebraic variables at the states x."""
        P, pos = self.params, (x["px"], x["py"], x["bx"], x["by"])
        L, shg = room.path_lengths(*pos, P), room.shadow_gain(*pos, P)
        a = room.amplitudes(L, shg, P)
        G = room.one_way(L, a, P)
        more = dict(shg=shg, nlos=float(P["shs"] * shg < 0.5), d_rtt=room.rtt_proxy(L, a, x["eps"], P))
        more.update({f"Int{k}": v for k, v in zip(room.CHANNELS, room.wifi_inr(P))})
        return L, a, G, room.round_trip(G, x["dflo"], P), more


class CorridorTwin(_Twin):
    """Surveyed corridor with 40 paths and the values fitted to the recordings.

    x runs across and y along the corridor, z is the height above the floor (testbed frame).
    Starts with the values of antenna path 0.
    """

    dmodl = MODEL / "corridor" / "bt_cs_kinematic_multipath_fitted.dmodl"
    fitted = json.loads((MODEL / "corridor" / "params_fitted.json").read_text(encoding="utf-8"))
    state = dict(px=1.3, py=10.0, vx=0.0, vy=0.0, dflo=0.0, eps=0.0, Ecs=0.0)

    def defaults(self):
        return {**corridor.DEFAULT_PARAMS, **self.fitted["dmodl_defaults"]}

    def is_phase(self, k):
        return k == "phb" or k.startswith("fp")

    def phases(self):
        return corridor.path_phases(self.params)

    def reference(self, x):
        """NumPy values of the algebraic variables at the states x."""
        P, px, py = self.params, x["px"], x["py"]
        L, vis = corridor.path_lengths(px, py, P), corridor.visibility(px, py, P)
        a = corridor.amplitudes(L, vis, P)
        G = corridor.one_way_channel(L, a, P)
        more = {f"vis{i}": v for i, v in enumerate(vis, 1)}
        more["d_rtt"] = corridor.rtt_proxy(L, a, x["eps"], P)
        return L, a, G, G ** 2 * corridor.hardware_factor(P, x["dflo"]), more

    def set_antenna_path(self, ap):
        """Use the fitted hardware values of antenna path 0 to 3."""
        self.set_params(**self.fitted["per_antenna_path"][ap])

    def draw_paths(self, rng):
        """Draw amplitude and phase of every path for one procedure, with the fitted spreads."""
        q, n = self.fitted["per_procedure"]["values"], corridor.NP
        db = np.r_[q["mL"] + q["sL"] * rng.normal(), q["sS"] * rng.normal(size=n - 1)]
        amp, ph = 10 ** (db / 20) * np.sqrt(rng.exponential(size=n)), rng.uniform(0, 2 * np.pi, n)
        self.set_params(**{f"fa{i}": v for i, v in enumerate(amp, 1)}, **{f"fp{i}": v for i, v in enumerate(ph, 1)})
