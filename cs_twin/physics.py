"""NumPy reference of the equations in bt_cs_kinematic_multipath.dmodl.

Used for a consistent start of the solver and as an independent check of the
model (tests/test_twin.py). Symbol names match the .dmodl file.
"""
import numpy as np

C = 299792458.0
F0, DF = 2.402e9, 1.0e6
EXCLUDED = (0, 1, 23, 24, 25, 77, 78)
CHANNELS = np.array([k for k in range(79) if k not in EXCLUDED])
FREQ = F0 + CHANNELS * DF
BOUNCES = np.array([0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1])

# Generic starting values. They are not fitted to the recordings.
DEFAULTS = dict(
    Lx=12.0, Ly=8.0, Hh=3.0, ax=1.0, ay=1.0, az=1.2, zt=1.0, zb=1.1,
    gW=0.60, gE=0.60, gS=0.60, gN=0.60, gF=0.35, gC=0.45, gB=0.30,
    phb=np.pi, phB=1.2, n_exp=1.0, sh_min=0.15, shw=0.35, shs=1.0,
    vcx=0.0, vcy=0.0, bcx=0.0, bcy=0.0, tau_v=0.8, tau_b=0.6,
    tau_osc=2.0, eta_osc=0.0, tau_clk=30.0, eta_clk=0.0, T_delta=8.0e-5, T_turn=1.5e-4,
    tau_hw=1.0e-9, rip_amp=0.10, rip_per=18.0, rip_ph=0.0, pt_dbm=0.0,
    wf_on1=0.0, wf_on2=0.0, wf_on3=0.0, wf_c1=10.0, wf_c2=35.0, wf_c3=60.0, wf_hw=11.0,
    wf_inr1=15.0, wf_inr2=15.0, wf_inr3=15.0,
    P_sleep=0.006, P_rf=18.0, P_cpu=12.0, duty_rf=0.0, duty_cpu=0.0,
)


def path_lengths(px, py, bx, by, P):
    """One-way lengths of the 12 paths (image sources) in metres."""
    ax, ay, az, zt, zb = (P[k] for k in ("ax", "ay", "az", "zt", "zb"))
    west, east = -ax, 2 * P["Lx"] - ax
    south, north = -ay, 2 * P["Ly"] - ay
    images = [(ax, ay, az), (west, ay, az), (east, ay, az), (ax, south, az), (ax, north, az),
              (ax, ay, -az), (ax, ay, 2 * P["Hh"] - az),
              (west, south, az), (west, north, az), (east, south, az), (east, north, az)]
    L = [np.sqrt((px - x) ** 2 + (py - y) ** 2 + (zt - z) ** 2) for x, y, z in images]
    L.append(np.sqrt((bx - ax) ** 2 + (by - ay) ** 2 + (zb - az) ** 2)
             + np.sqrt((px - bx) ** 2 + (py - by) ** 2 + (zt - zb) ** 2))
    return np.array(L)


def shadow_gain(px, py, bx, by, P):
    ax, ay = P["ax"], P["ay"]
    r2 = (px - ax) ** 2 + (py - ay) ** 2 + 1e-4
    s = ((bx - ax) * (px - ax) + (by - ay) * (py - ay)) / r2
    d2 = ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) ** 2 / r2
    gate = 1 / ((1 + np.exp(-20 * s)) * (1 + np.exp(-20 * (1 - s))))
    return 1 - (1 - P["sh_min"]) * np.exp(-d2 / P["shw"] ** 2) * gate


def amplitudes(L, shg, P):
    w, e, s, n = P["gW"], P["gE"], P["gS"], P["gN"]
    g = np.array([P["shs"] * shg, w, e, s, n, P["gF"], P["gC"], w * s, w * n, e * s, e * n, P["gB"]])
    return g / np.maximum(L, 0.25) ** P["n_exp"]


def path_phases(P):
    ph = BOUNCES * P["phb"]
    ph[11] = P["phB"]
    return ph


def one_way(L, a, P):
    """One-way channel G on the 72 channels."""
    return np.exp(1j * (path_phases(P) - 2 * np.pi * FREQ[:, None] / C * L)) @ a


def round_trip(G, dflo, P):
    """Product of the two phase correction terms, H = G^2 times the front end."""
    th = 2 * np.pi * dflo * P["T_delta"] - 4 * np.pi * FREQ * P["tau_hw"]
    ripple = 1 + P["rip_amp"] * np.cos(2 * np.pi * CHANNELS / P["rip_per"] + P["rip_ph"])
    return G ** 2 * ripple * np.exp(1j * th)


def wifi_inr(P):
    return sum(P[f"wf_on{j}"] * 10 ** (P[f"wf_inr{j}"] / 10)
               / (1 + ((CHANNELS - P[f"wf_c{j}"]) / P["wf_hw"]) ** 8) for j in (1, 2, 3))


def rtt_proxy(L, a, eps, P):
    return np.sum(a ** 2 * L) / np.sum(a ** 2) + 0.5 * C * eps * 1e-6 * P["T_turn"]


def ifft_distance(H, threshold=0.4, n_fft=4096):
    """Distance in metres at the first strong peak of the IFFT of the round-trip tones.

    H holds the 72 tones in the order of CHANNELS, missing tones are 0. The result is the
    earliest peak above `threshold` times the highest one. This is a simple stand-in for the
    estimator on the device, whose results are in the columns ap<i>_ifft of the recordings.
    """
    grid = np.zeros(79, complex)
    grid[CHANNELS] = H
    bin_m = C / (2 * n_fft * DF)
    lead = int(5 / bin_m)                           # allow peaks down to -5 m
    m = np.roll(np.abs(np.fft.ifft(grid, n_fft)), lead)
    peak = (m >= np.roll(m, 1)) & (m > np.roll(m, -1)) & (m >= threshold * m.max())
    return (np.argmax(peak) - lead) * bin_m
