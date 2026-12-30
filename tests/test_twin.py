"""Check both .dmodl files, solved by dTwin, against the NumPy equations and closed-form motion."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "model" / "room"), str(ROOT / "model" / "corridor")]
import build_dmodl
import build_dmodl_fitted
from cs_twin import CorridorTwin, RoomTwin, ifft_distance, physics as ph
from cs_twin.data import SPOTS, load_cs, load_track, paper_selection, poses, recorded_tones, reflector
from cs_twin.twin import corridor

DT, N = 2.73e-4, 100


@pytest.fixture(scope="module")
def room():
    return RoomTwin()


@pytest.fixture(scope="module")
def hall():
    return CorridorTwin()


def check(twin, state, motion):
    """Run N steps, then compare motion with the closed form and all tones with NumPy."""
    P = twin.params
    twin.reset(DT, **state)
    for _ in range(N):
        out = twin.step()
    now = {k: out[twin.column[k]] for k in twin.state}
    for p, v, c, tau in motion:
        T, t = P[tau], N * DT
        want = state[p] + P[c] * t + (state[v] - P[c]) * T * (1 - np.exp(-t / T))
        assert now[p] == pytest.approx(want, abs=1e-7)
    L, a, G, H, more = twin.reference(now)
    g, h = twin.tones(out)
    # the solver stops at a finite tolerance, a relative error of about 1e-8 is normal
    assert np.abs(g - G).max() < 1e-7 * np.abs(G).max()
    assert np.abs(h - H).max() < 1e-7 * np.abs(H).max()
    assert out[twin.column["d_rtt"]] == pytest.approx(more["d_rtt"], abs=1e-7)


def test_model_files_are_current():
    assert build_dmodl.OUT.read_text(encoding="utf-8") == build_dmodl.build()
    text = build_dmodl_fitted.build(CorridorTwin.fitted["dmodl_defaults"])
    assert CorridorTwin.dmodl.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("seed", range(15))
def test_room(room, seed):
    r = np.random.default_rng(seed)
    u = r.uniform
    P = dict(Lx=u(6, 30), Ly=u(4, 20), Hh=u(2.4, 4.5), ax=u(.3, 2), ay=u(.3, 2), az=u(.8, 2.2), zt=u(.3, 1.8),
             gW=u(.3, .8), gE=u(.3, .8), gS=u(.3, .8), gN=u(.3, .8), gF=u(.1, .5), gC=u(.2, .6), gB=u(.1, .5),
             phb=u(2.8, 3.5), phB=u(0, 6), n_exp=u(.8, 1.2), shs=r.choice([1.0, 0.4]), sh_min=u(.1, .3),
             tau_hw=u(0, 3e-9), rip_amp=u(0, .2), rip_ph=u(0, 6), wf_on1=1.0, wf_on3=1.0,
             vcx=u(-2, 2), vcy=u(-2, 2), bcx=u(-1, 1), bcy=u(-1, 1))
    room.set_params(**{**ph.DEFAULTS, **P})
    check(room, dict(px=u(1, P["Lx"] - 1), py=u(1, P["Ly"] - 1), vx=u(-1, 1), vy=u(-1, 1), bx=u(1, 5), by=u(1, 3),
                     bvx=.3, bvy=-.2, dflo=u(-200, 200), eps=u(-20, 20)),
          [("px", "vx", "vcx", "tau_v"), ("py", "vy", "vcy", "tau_v"),
           ("bx", "bvx", "bcx", "tau_b"), ("by", "bvy", "bcy", "tau_b")])


@pytest.mark.parametrize("seed", range(20))
def test_corridor(hall, seed):
    r = np.random.default_rng(seed)
    u = r.uniform
    refl = reflector("261217", SPOTS[seed % 5])
    hall.set_antenna_path(seed % 4)
    hall.set_params(ax=refl[0], ay=refl[1], az=refl[2], zt=u(.8, 1.9), vcx=u(-1, 1), vcy=u(-1, 1))
    hall.draw_paths(r)
    check(hall, dict(px=u(.1, 2.6), py=u(5.2, 22), vx=u(-1, 1), vy=u(-1, 1), dflo=r.normal(0, 150), eps=r.normal(0, 8)),
          [("px", "vx", "vcx", "tau_v"), ("py", "vy", "vcy", "tau_v")])


def test_free_space_distance(room):
    off = dict.fromkeys(("gW", "gE", "gS", "gN", "gF", "gC", "gB"), 0.0)
    room.set_params(**{**ph.DEFAULTS, **off, "sh_min": 1.0, "tau_hw": 0.0, "rip_amp": 0.0})
    room.reset(px=8.0, py=3.0)
    r = room.procedure(rng=np.random.default_rng(0))
    assert ifft_distance(r["H"]) == pytest.approx(r["distance"], abs=0.03)


def test_unknown_names(room):
    with pytest.raises(KeyError):
        room.set_params(nope=1)
    with pytest.raises(KeyError):
        room.reset(nope=1)


@pytest.mark.parametrize("day", ["261217", "261218"])
@pytest.mark.parametrize("spot", SPOTS)
def test_recordings(day, spot):
    """Motion track, reflector survey and Channel Sounding table of one run agree."""
    track = load_track(day, spot)
    assert len(track) > 11000 and track.t_s.is_monotonic_increasing
    d = load_cs(f"{day}-1refl{spot}").dropna(subset=["true_distance"])
    refl, tag, _ = poses(d, delay=0)
    assert np.allclose(refl[0], reflector(day, spot), atol=1e-3)
    assert np.allclose(np.linalg.norm(tag - refl, axis=1), d.true_distance, atol=1e-6)
    # tag position in the table against the 20 Hz track at the same time
    t = track.t_s.to_numpy()
    near = np.abs(t[:, None] - d.mocap_time.to_numpy()[None, ::40]).min(0) < 0.03
    at = np.stack([np.interp(d.mocap_time[::40], t, track[c]) for c in "xyz"], 1)
    assert np.median(np.linalg.norm(at - tag[::40], axis=1)[near]) < 0.02


def test_paper_selection():
    """Number of procedures given in the paper."""
    n = [len(paper_selection(load_cs(f"{day}-1refl{s}"))) for day in ("261217", "261218") for s in SPOTS]
    assert n == [3551, 3753, 4174, 3771, 3697, 3479, 4060, 4013, 3709, 3641]
    assert sum(n) == 37848


def test_recorded_tones():
    """Phase sign: the IFFT of recorded tones gives about the distance the device logged."""
    d = load_cs("261217-1reflC")
    d = d[d.ap0_tq.eq("ok")].sample(300, random_state=0)
    e = [abs(ifft_distance(recorded_tones(row)) - row.ap0_ifft) for _, row in d.iterrows()]
    assert np.nanmedian(e) < 0.5
