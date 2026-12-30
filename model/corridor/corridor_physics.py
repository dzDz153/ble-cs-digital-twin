"""corridor_physics.py -- NumPy reference of bt_cs_kinematic_multipath_fitted.dmodl (surveyed corridor).

Frame: x across, y along the corridor, z up from the floor [m].  Anchor = static reflector, tag = carried initiator.
Every path is an anchor image (ix, iy, iz) plus visibility factors; a visibility factor is 1 when a bounce point falls on
the surveyed wall segment, else 0 (if/else in the dmodl).  Same symbol names as the dmodl."""
import numpy as np

C_LIGHT = 299792458.0
F0, DF, N_SLOT = 2.402e9, 1.0e6, 79
CS_CH = np.array([k for k in range(79) if k not in (0, 1, 23, 24, 25, 77, 78)])
FREQ = F0 + np.arange(N_SLOT) * DF

# (name, wall sequence from the anchor, floor bounce)
PLAN = [("", ()), ("F", ("far",)), ("N", ("near",)), ("A", ("alc",)), ("W", ("wid",)), ("NF", ("near", "far")), ("FN", ("far", "near")),
        ("FA", ("far", "alc")), ("AF", ("alc", "far")), ("AR", ("alc", "aR")), ("AL", ("alc", "aL")), ("E0", ("e0",)), ("E1", ("e1",))]
FLOOR = ["", "F", "N", "A", "NF", "FN", "FA", "AF", "AR", "AL"]
PATHS = [(nm or "LoS", seq, 0) for nm, seq in PLAN] + [((nm + "g") if nm else "G", dict(PLAN)[nm], 1) for nm in FLOOR]
# added 24 Dec 2026, numbers 1..23 unchanged: the two short walls that close the wide section (stp at yF1, wR at yW1), single
# bounces on the alcove sides, and double bounces that involve the wide section
MORE = [("aR", ("aR",)), ("aL", ("aL",)), ("S", ("stp",)), ("R", ("wR",)), ("NW", ("near", "wid")), ("WN", ("wid", "near")), ("WS", ("wid", "stp")), ("WR", ("wid", "wR"))]
PATHS += [(nm, seq, 0) for nm, seq in MORE] + [("Wg", ("wid",), 1)] + [(nm + "g", seq, 1) for nm, seq in MORE]
CORNER = (("alc", "aR"), ("alc", "aL"), ("wid", "stp"), ("wid", "wR"))       # may bounce in either order (same image)
NP = len(PATHS)
AXIS = dict(near="x", far="x", alc="x", wid="x", aR="y", aL="y", e0="y", e1="y", stp="y", wR="y")
POS = dict(near="xN", far="xF", alc="xA", wid="xW", aR="yR", aL="yL", e0="y0", e1="y1", stp="yF1", wR="yW1")
# a leg that leaves the alcove or the wide section must pass through its opening in the long wall: (plane, side, from, to)
MOUTH = {**{k: ("xN", +1, "yL", "yR") for k in ("alc", "aR", "aL")}, **{k: ("xF", -1, "yF1", "yW1") for k in ("wid", "stp", "wR")}}
# segments a bounce may fall on, along the other axis (parameter names); a wall with two pieces has two entries
SEG = dict(near=[("yN0", "yL"), ("yR", "yN1")], far=[("yF0", "yF1")], alc=[("yL", "yR")], wid=[("yF1", "yW1")], aR=[("xA", "xN")], aL=[("xA", "xN")], e0=None, e1=None, stp=[("xF", "xW")], wR=[("xF", "xW")])
GAIN = dict(near="gN", far="gF", alc="gA", wid="gW", aR="gA", aL="gA", e0="gE", e1="gE", stp="gW", wR="gW")

DEFAULT_PARAMS = dict(
    xN=-0.135, xF=2.755, xA=-1.820, xW=4.198, yN0=-0.170, yL=10.370, yR=16.060, yN1=27.700, yF0=-0.163, yF1=19.800, yW1=29.976, y0=-3.7, y1=33.1,
    ax=0.78, ay=5.79, az=1.41, zt=1.40, gN=.36, gF=.69, gA=.74, gW=.50, gG=.63, gE=.24, phb=np.pi, n_exp=.55, A0=1.0, tau_hw=5e-9,
    fe_a1=0., fe_a2=0., fe_a3=0., fe_p2=0., fe_p3=0., T_delta=8.0e-5, T_turn=1.5e-4, rtt_off=0.,
    vcx=0., vcy=0., tau_v=1.0, tau_osc=2., eta_osc=0., tau_clk=30., eta_clk=0., P_sleep=.006, P_rf=18., P_cpu=12., duty_rf=0., duty_cpu=0.,
    **{f"fa{i+1}": 1.0 for i in range(NP)}, **{f"fp{i+1}": 0.0 for i in range(NP)}, **{f"wf_on{j}": 0. for j in (1, 2, 3)}, wf_c1=10., wf_c2=35., wf_c3=60., wf_hw=8.9, **{f"wf_inr{j}": 15. for j in (1, 2, 3)})


def images(P):
    """Anchor images after each reflection: list over paths of [(x, y), ...] (first = anchor)."""
    out = []
    for _, seq, _ in PATHS:
        im = [(P["ax"], P["ay"])]
        for w in seq:
            x, y = im[-1]; c = P[POS[w]]; im.append((2 * c - x, y) if AXIS[w] == "x" else (x, 2 * c - y))
        out.append(im)
    return out


def vis_seq(seq, im, px, py, g):
    """1 when every bounce, walking back from the tag, lands on its wall segment and every leg out of the alcove or the wide
    section passes through the opening.  Scalars or arrays; g(name) returns a parameter."""
    v = 1.0; qx, qy, last = px, py, None
    def mouth(room, bx, by, ox, oy):                                          # leg from (bx,by) inside 'room' to (ox,oy)
        c, side, lo, hi = MOUTH[room]; c = g(c); m = oy + (by - oy) * (c - ox) / (bx - ox); out = (side * (ox - c) > 0) * 1.0
        return 1 - out * (1 - (m > g(lo)) * 1.0 * (m < g(hi)))
    room = lambda w: MOUTH[w][0] if w in MOUTH else None
    with np.errstate(all="ignore"):
        for j in range(len(seq) - 1, -1, -1):
            w = seq[j]; ix, iy = im[j + 1]; c = g(POS[w])
            if AXIS[w] == "x": o = qy + (iy - qy) * (c - qx) / (ix - qx); nx, ny = c, o
            else: o = qx + (ix - qx) * (c - qy) / (iy - qy); nx, ny = o, c
            if SEG[w] is not None: v = v * sum((g(a) < o) * 1.0 * (o < g(b)) for a, b in SEG[w])
            if room(w) and room(w) != room(last): v = v * mouth(w, nx, ny, qx, qy)
            if room(last) and room(w) != room(last): v = v * mouth(last, qx, qy, nx, ny)
            qx, qy, last = nx, ny, w
        if room(last): v = v * mouth(last, qx, qy, *im[0])
    return v


def vis_path(seq, im, px, py, g):
    if seq not in CORNER: return vis_seq(seq, im, px, py, g)
    s2 = (seq[1], seq[0]); x, y = im[0]; return np.minimum(1.0, vis_seq(seq, im, px, py, g) + vis_seq(s2, [(x, y), (x, 2 * g(POS[seq[1]]) - y), im[2]], px, py, g))


def visibility(px, py, P):
    """Visibility of every path."""
    return np.array([float(vis_path(seq, im, px, py, P.__getitem__)) for (_, seq, _), im in zip(PATHS, images(P))])


def path_lengths(px, py, P):
    L = np.empty(NP)
    for i, ((_, seq, fl), im) in enumerate(zip(PATHS, images(P))):
        x, y = im[-1]; L[i] = np.sqrt((px - x) ** 2 + (py - y) ** 2 + (P["zt"] + (P["az"] if fl else -P["az"])) ** 2)
    return L


def amplitudes(L, vis, P):
    g = np.array([np.prod([P[GAIN[w]] for w in seq]) * (P["gG"] if fl else 1.0) for _, seq, fl in PATHS])
    return P["A0"] * g * vis * np.array([P[f"fa{i+1}"] for i in range(NP)]) / np.maximum(L, .25) ** P["n_exp"]


def path_phases(P):
    return np.array([(len(seq) + fl) * P["phb"] + P[f"fp{i+1}"] for i, (_, seq, fl) in enumerate(PATHS)])


def one_way_channel(L, a, P, ch=CS_CH):
    k = 2 * np.pi * FREQ[ch] / C_LIGHT
    return np.sum(a[None] * np.exp(1j * (path_phases(P)[None] - k[:, None] * L[None])), 1)


def front_end(P, ch=CS_CH):
    x = (ch - 39) / 37.5; p2, p3 = 1.5 * x * x - .5, 2.5 * x ** 3 - 1.5 * x
    return np.exp(P["fe_a1"] * x + P["fe_a2"] * p2 + P["fe_a3"] * p3), P["fe_p2"] * p2 + P["fe_p3"] * p3


def hardware_factor(P, dflo, ch=CS_CH):
    m, ph = front_end(P, ch)
    return m ** 2 * np.exp(1j * (2 * np.pi * dflo * P["T_delta"] - 4 * np.pi * FREQ[ch] * P["tau_hw"] + 2 * ph))


def wifi_inr(P, ch=CS_CH):
    return sum(P[f"wf_on{j}"] * 10 ** (P[f"wf_inr{j}"] / 10) / (1 + (((ch - P[f"wf_c{j}"]) / P["wf_hw"]) ** 2) ** 4) for j in (1, 2, 3))


def rtt_proxy(L, a, eps, P):
    p = a ** 2; return np.sum(p * L) / np.sum(p) + .5 * C_LIGHT * eps * 1e-6 * P["T_turn"] + P["rtt_off"]
