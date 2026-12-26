"""Hair for people: some ten thousand fine hairs that grow out of the skin, gathered in locks. The skin below is tinted (scalp), so the hairline is soft.

    hair=dict(style="short", colour="#17100c", length=1.0, bangs=False, tie="#d8342b")

Styles: short, side, messy, spiky, quiff, curly, afro, bald, bob, long, ponytail, pigtails, braid, braids, bun.
Loose parts (ponytail, braids, long hair) hang on small bones, so they swing when the head turns (Figure.dangly).
"""
import numpy as np

from . import core, fur, materials
from .sdf import Shape, ellipsoid, fbm, gradient, noise3, polygonize, round_cone, smoothstep, sphere, unit
from .wardrobe import spline

F32 = np.float32
v3 = lambda *a: np.array(a, float)

#   free: locks that stand up from the skin (see _locks). comb: single hairs combed over the head or over a solid of thickness t. coil: little curls on a solid.
STYLES = {
    "short":    dict(way="free", t=0.0, rise=0.050, n=40000, per=150, wave=0.05),
    "messy":    dict(way="free", t=0.0, rise=0.085, n=42000, per=230, wave=0.09),
    "spiky":    dict(way="free", t=0.0, rise=0.110, n=42000, per=270, wave=0.05),
    "quiff":    dict(way="free", t=0.0, rise=0.100, n=42000, per=230, wave=0.05),
    "side":     dict(way="comb", t=0.022, length=0.30, rise=0.036, n=40000, wave=0.05, flow="parted", clumps=((160, 0.55, 1.8), (26, 0.35, 1.5))),
    "bald":     dict(way="comb", t=0.010, length=0.15, rise=0.035, n=15000, wave=0.14, flow="down", clumps=((60, 0.55, 1.5), (14, 0.3, 1.5))),
    "curly":    dict(way="coil", t=0.070, length=0.18, rise=0.05, n=44000, curl=0.018, clumps=((28, 0.88, 0.45),), bumpy=0.040),
    "afro":     dict(way="coil", t=0.185, length=0.17, rise=0.06, n=56000, curl=0.013, clumps=((25, 0.86, 0.45),), bumpy=0.045),
    "bob":      dict(way="comb", t=0.040, length=0.46, rise=0.026, n=44000, wave=0.05, flow="fall", clumps=((170, 0.50, 1.6), (30, 0.35, 1.5))),
    "long":     dict(way="comb", t=0.040, length=0.62, rise=0.026, n=52000, wave=0.06, flow="fall", clumps=((190, 0.50, 1.6), (30, 0.35, 1.5))),
    "ponytail": dict(way="comb", t=0.022, length=0.62, rise=0.012, n=36000, wave=0.02, flow="tie", clumps=((60, 0.35, 1.4),)),
    "pigtails": dict(way="comb", t=0.022, length=0.55, rise=0.012, n=36000, wave=0.02, flow="tie", clumps=((60, 0.35, 1.4),)),
    "braid":    dict(way="comb", t=0.022, length=0.62, rise=0.010, n=36000, wave=0.02, flow="tie", clumps=((60, 0.35, 1.4),)),
    "braids":   dict(way="comb", t=0.022, length=0.55, rise=0.010, n=36000, wave=0.02, flow="tie", clumps=((60, 0.35, 1.4),)),
    "bun":      dict(way="comb", t=0.022, length=0.62, rise=0.012, n=36000, wave=0.02, flow="tie", clumps=((60, 0.35, 1.4),)),
}

#                 path of the hanging part, measured from the centre of the head in head heights (left side; mirrored when `both`)
TAILS = {
    "ponytail": dict(both=False, path=[(0, 0.425, 0.20), (0, 0.60, 0.17), (0, 0.72, -0.03), (0, 0.74, -0.29), (0, 0.68, -0.55)], r=[0.045, 0.105, 0.120, 0.085, 0.012]),
    "pigtails": dict(both=True, path=[(0.405, 0.13, 0.17), (0.54, 0.16, 0.14), (0.64, 0.18, -0.05), (0.63, 0.17, -0.30)], r=[0.040, 0.092, 0.098, 0.012]),
    "braid":    dict(both=False, plait=True, path=[(0, 0.41, -0.17), (0, 0.46, -0.36), (0, 0.46, -0.66), (0, 0.45, -0.98)], r=[0.075, 0.080, 0.070, 0.050]),
    "braids":   dict(both=True, plait=True, path=[(0.35, 0.20, -0.22), (0.425, 0.08, -0.42), (0.405, -0.14, -0.60), (0.36, -0.26, -0.80), (0.35, -0.28, -1.00)], r=[0.065, 0.070, 0.066, 0.060, 0.045]),
}


def _style(f):
    h = dict(f.spec.get("hair") or {})
    h.setdefault("style", "short")
    if h["style"] not in STYLES:
        raise SystemExit(f"Unknown hair style: {h['style']}. There is: {', '.join(STYLES)}")
    return h


def bones(f):
    """Bones for the parts that swing. Called before the rig is made."""
    out = []
    if not f.spec.get("hair"):
        return out
    st = _style(f)["style"]
    if st in TAILS:
        for side in ("L", "R") if TAILS[st]["both"] else ("",):
            out += _chain(f, st + side, np.array(TAILS[st]["path"]) * ([-1, 1, 1] if side == "R" else [1, 1, 1]))
    if st == "long":
        out += _chain(f, "long", np.array([(0, 0.34, -0.20), (0, 0.38, -0.44), (0, 0.38, -0.70), (0, 0.38, -0.95)]))
    return out


def _chain(f, tag, path):
    P = f.hc + path * f.u
    names = [f"{tag}{i + 1}" for i in range(len(P) - 1)]
    f.dangly.append(names)
    return [(n, P[i], P[i + 1], "head" if i == 0 else names[i - 1]) for i, n in enumerate(names)]


# ---------------------------------------------------------------- where hair grows

def hairline(style):
    """Height of the hairline (head heights above the centre) for an angle round the head: 0 = front, 180 = back."""
    a = [0, 25, 45, 62, 74, 84, 104, 122, 150, 180]
    z = [0.245, 0.235, 0.205, 0.10, -0.08, 0.03, 0.07, -0.11, -0.24, -0.27]
    if style == "bald":
        z = [0.80, 0.80, 0.75, 0.45, -0.08, 0.02, 0.06, -0.11, -0.24, -0.27]
    return lambda ang: np.interp(ang, a, z)


def region(f, P, style):
    """Signed distance-like field: above 0 where hair grows."""
    q = (P - f.hc) / f.u
    ang = np.degrees(np.arctan2(np.abs(q[:, 0]), -q[:, 1]))
    d = q[:, 2] - hairline(style)(ang)
    if style == "bald":
        capped = {w if isinstance(w, str) else w["kind"] for w in f.spec.get("wear", [])} & {"cap", "topi", "strawhat", "beanie", "nightcap"}
        d = np.minimum(d, (0.27 if capped else 0.17) - q[:, 2])
    return d


def flow_field(f, st, h):
    """The combing direction at any point near the head."""
    u, hc = f.u, f.hc
    kind = STYLES[st]["flow"]
    part = part_of(f, st) * u

    def fn(P):
        q = P - hc
        if kind == "whorl":                                  # out of the crown, turning a little, swept to one side in front
            w = v3(0.05, 0.16, 0.44) * u
            d = unit(q - w)
            d = d + np.cross(d, v3(0, 0, 1)) * 0.35
            front = smoothstep(0.05 * u, -0.35 * u, q[:, 1])[:, None]
            return d + front * v3(h.get("sweep", 0.45), -0.10, -0.15)
        if kind == "parted":
            s = np.where(q[:, 0] > part, 1.0, -1.0)
            over = np.stack([s * 1.0, 0.10 + 0.25 * smoothstep(-0.1 * u, -0.4 * u, q[:, 1]), -0.35 - 0.8 * np.abs(q[:, 0]) / (0.45 * u)], -1)
            behind = smoothstep(0.06 * u, 0.30 * u, q[:, 1])[:, None]
            return over * (1 - behind) + np.stack([0.5 * q[:, 0] / u, 0.35 + 0 * s, -1.0 + 0 * s], -1) * behind
        if kind == "up":
            return unit(q) * v3(1, 1, 1) + v3(0, -0.10, 0.55)
        if kind == "back":
            side = smoothstep(0.22 * u, 0.40 * u, np.abs(q[:, 0]))[:, None]
            return v3(0, 1.0, 0.25) * (1 - side) + v3(0, 0.75, -0.5) * side + np.stack([0.25 * np.sign(q[:, 0]), 0 * q[:, 0], 0 * q[:, 0]], -1)
        if kind == "down":
            return np.tile(v3(0, 0.25, -1.0), (len(P), 1))
        if kind == "fall":                                   # from the parting over the sides, then straight down
            s = np.where(q[:, 0] > part, 1.0, -1.0)
            top = smoothstep(0.20 * u, 0.46 * u, q[:, 2])[:, None]
            back = smoothstep(-0.05 * u, 0.25 * u, q[:, 1])[:, None]
            over = np.stack([s * 1.0, 0 * s + 0.12, -0.15 + 0 * s], -1) * (1 - 0.6 * back) + v3(0, 0.9, -0.2) * back
            way = over * top + v3(0, 0.02, -1.0) * (1 - top)
            brow = (smoothstep(0.40 * u, 0.31 * u, np.abs(q[:, 0])) * smoothstep(-0.12 * u, -0.24 * u, q[:, 1]))[:, None]
            return way * (1 - brow) + np.stack([s * 1.0, 0.30 + 0 * s, -0.10 - 0.45 * np.abs(q[:, 0]) / (0.36 * u)], -1) * brow
        # "tie": everything runs to where the hair is gathered
        ties = _ties(f, st)
        if len(ties) == 2:
            t = np.where((q[:, 0] > 0)[:, None], ties[0], ties[1])
        else:
            t = np.broadcast_to(ties[0][None], q.shape)
        a, b = unit(q), unit(t)
        way = b - a * np.einsum("ij,ij->i", a, b)[:, None]
        far = smoothstep(0.10 * u, 0.25 * u, np.linalg.norm(t - q, axis=1))[:, None]
        way = unit(way + 1e-6)
        if len(ties) == 1 and is_parted(f, st):                           # from the parting over the temples to the back
            s = np.where(q[:, 0] > part, 1.0, -1.0) * smoothstep(0.34 * u, 0.02 * u, np.abs(q[:, 0] - part)) * smoothstep(0.22 * u, -0.10 * u, q[:, 1])
            way = unit(way + v3(1.5, 0, 0) * s[:, None])
        return way * far + unit(t - q) * (1 - far)
    return fn


def _ties(f, st):
    u = f.u
    if st == "bun":
        return [v3(*BUN) * u * v3(1, 0.86, 1)]
    if st not in TAILS:
        return []
    p = v3(*TAILS[st]["path"][0]) * u
    return [p, p * [-1, 1, 1]] if TAILS[st]["both"] else [p]


# ---------------------------------------------------------------- building

def thickness(f):
    """How far the hair stands off the head, for hats, goggles and headphones (they press it down)."""
    if not f.spec.get("hair"):
        return 0.0
    st = _style(f)["style"]
    return {"free": 0.022, "comb": STYLES[st]["t"] + 0.012, "coil": STYLES[st]["t"]}[STYLES[st]["way"]]


def scalp(f, V):
    """0..1: how much of the hair colour the skin takes on, for the paint of the head."""
    if not f.spec.get("hair"):
        return np.zeros(len(V))
    st = _style(f)["style"]
    r = region(f, V, st) + 0.020 * noise3(V.astype(F32), 16 / f.u * 0.36, 4)
    on = smoothstep(-0.012, 0.075, r) * (f.head(V.astype(F32)) < 0.02 * f.u) * (V[:, 2] > f.hc[2] - 0.30 * f.u)
    if STYLES[st].get("flow") in ("tie", "fall", "parted"):               # the parting stays skin
        x = part_of(f, st) * f.u
        on = on * (1 - 0.80 * is_parted(f, st) * np.exp(-((V[:, 0] - x) / (0.007 * f.u)) ** 2) * smoothstep(0.30, 0.10, (V[:, 1] - f.hc[1]) / f.u))
    return on


def part_of(f, st):
    return (f.spec.get("hair") or {}).get("part", 0.16 if st == "side" else 0.0)


def is_parted(f, st):
    """Has the hair a line where it falls to both sides?"""
    return st in ("side", "bob", "long") or len(_ties(f, st)) == 2 or (st in TIED and "part" in (f.spec.get("hair") or {}))


def open_shell(V, Q, keep):
    """Only the faces whose corners are all kept."""
    Q = Q[keep[Q].all(1)]
    used = np.unique(Q)
    new = np.zeros(len(V), np.int64)
    new[used] = np.arange(len(used))
    return V[used], new[Q].astype(np.int32)


def tones(f, root, colour, tip, amount=0.20):
    """No two locks have quite the same colour."""
    k = 1 + amount * noise3(root.astype(F32), 7.5 / f.u * 0.36, 8) + 0.5 * amount * noise3(root.astype(F32), 30 / f.u * 0.36, 9) + f.rng.normal(0, 0.07, len(root))
    k = np.clip(k, 0.55, 1.6)[:, None].astype(F32)
    return np.clip(colour * k + 0.0015 * (k - 1), 0, 1), np.clip(tip * k, 0, 1)


def crowd(P, r):
    """How many others stand around every point (in the cells of size r next to its own)."""
    c = np.floor(P / r).astype(np.int64)
    c -= c.min(0) - 1
    d = c.max(0) + 2
    key = lambda q: (q[:, 0] * d[1] + q[:, 1]) * d[2] + q[:, 2]
    ids, n = np.unique(key(c), return_counts=True)
    total = np.zeros(len(P), np.int64)
    for i in range(27):
        k = key(c + [i // 9 - 1, i // 3 % 3 - 1, i % 3 - 1])
        at = np.minimum(np.searchsorted(ids, k), len(ids) - 1)
        total += np.where(ids[at] == k, n[at], 0)
    return total - 1


def tidy(f, P):
    """Without the single hairs that stand alone at the edge or hang alone below the ears: they look like scratches in the picture."""
    u, end = f.u, P[:, -1]
    return (crowd(P[:, 0], 0.040 * u) >= 12) & ((crowd(end, 0.040 * u) >= 5) | (end[:, 2] > f.hc[2] - 0.12 * u))


def style(f):
    if not f.spec.get("hair"):
        return
    h = _style(f)
    st = h["style"]
    d = STYLES[st] | {k: h[k] for k in ("t", "rise", "wave", "n", "curl", "per") if k in h}
    u, hc, rng = f.u, f.hc, f.rng
    colour = np.array(core.hex_lin(h.get("colour", "#17100c")), F32)
    tip = np.array(core.hex_lin(h["tip"]), F32) if "tip" in h else np.clip(colour * 1.45 + 0.003, 0, 1)
    hats = {w if isinstance(w, str) else w["kind"] for w in f.spec.get("wear", [])} & {"cap", "topi", "strawhat", "beanie", "nightcap"}
    way = d["way"]
    if hats and way == "free":                                            # flat under a hat
        way, d = "comb", d | dict(length=0.15, rise=0.016, flow="down", clumps=((90, 0.5, 1.6), (20, 0.3, 1.5)), n=20000)
    n = int(d["n"] * h.get("thickness", 1.0))
    # the skin under the hair: roots stand on it
    V, Q = polygonize(_above(f.head.grow(-0.005 * u), hc[2] - 0.34 * u), 0.020 * u)
    V, Q = open_shell(V, Q, (region(f, V, st) > -0.035) & (V[:, 2] > hc[2] - 0.325 * u))
    mat = materials.painted("HairMass", 0.95, 0.0, 0.8, 90)
    solid, masses, W, surface = f.head, None, None, None
    if st in ("bob", "long"):                                             # nothing hangs into the face
        f.presses.append(ellipsoid(hc + v3(0, -0.50, -0.15) * u, v3(0.318, 0.30, 0.325) * u))
    if way != "free":
        solid, masses = _solid(f, st, h, d)
        V2, Q2 = polygonize(masses, 0.0165 * u)
        W = _long_weights(f, V2) if st == "long" else None
        surface = f.solid("hair", V2, Q2, mat, W, None if W else "head", colour=colour * 0.45)
    o = f.solid("scalp", V, Q, mat, bone="head", colour=colour * 0.45)
    T = fur.triangulate(Q)
    r = region(f, V, st) + 0.018 * noise3(V, 22 / u * 0.36, 4)
    dens = 0.45 * smoothstep(-0.022, 0.020, r) + 0.55 * smoothstep(0.012, 0.075, r)
    if is_parted(f, st):                                                  # no bare strip beside the parting
        dens = dens * (1 + 1.6 * np.exp(-((V[:, 0] - part_of(f, st) * u) / (0.055 * u)) ** 2))
    if hats:
        dens = dens * ((V - hc)[:, 2] < 0.30 * u)
    if way == "free":
        tri, bary, P0, N0 = fur.scatter(V, T, n, dens, rng)
        P = _locks(f, st, h, d, P0, N0)
        P = _press(f, off_skin(f, P, 0.004)[0])
        P = P[tidy(f, P)]
        strands(f, "hair", P, o, *tones(f, P[:, 0], colour, tip))
    else:
        flow = flow_field(f, st, h) if "flow" in d else None

        def lift(p):
            a, b, k = gradient(f.head, p, 2e-3), gradient(solid, p, 2e-3), smoothstep(2.4 * d["t"] + 0.05, 1.3 * d["t"] + 0.02, f.head(p) / u)[:, None]
            return unit(a * k + b * (1 - k))
        g = lambda P: gradient(f.head, P, 2e-3)
        if way == "coil":
            T2 = fur.triangulate(Q2)
            N = fur.vertex_normals(V2, T2)
            on = (np.einsum("ij,ij->i", N, g(V2)) > -0.25) * (f.head(V2) > 0.35 * d["t"] * u * smoothstep(0.0, 0.10, region(f, V2, st)))
            tri, bary, P0, N0 = fur.scatter(V2, T2, n, on.astype(float), rng)
            P0 = P0 - N0 * (rng.uniform(0, 0.035, n) * u)[:, None].astype(F32)
            ln = (d["length"] * h.get("length", 1.0) * u * rng.uniform(0.6, 1.1, n)).astype(F32)
            P = _coils(f, P0, N0, ln, d["curl"] * u, d["clumps"])
            P = _press(f, off_skin(f, P, 0.004)[0])
            strands(f, "hair", P, surface, *tones(f, P[:, 0], colour, tip, 0.25), r=0.0013)
        else:
            many = [(o, V, Q, T, dens, n if W is None and st != "bob" else int(n * 0.45), False)]
            if st in ("bob", "long"):                                     # the curtain around the face grows its own hair, it would need very long ones otherwise
                T2 = fur.triangulate(Q2)
                N = fur.vertex_normals(V2, T2)
                on = (np.einsum("ij,ij->i", N, g(V2)) > 0.05) * smoothstep(0.05 * u, 0.09 * u, f.head(V2)) * 1.0
                many.append((surface, V2, Q2, T2, on, int(n * 0.55), W is not None))
            for k, (own, Va, Qa, Ta, da, m, bind) in enumerate(many):
                tri, bary, P0, N0 = fur.scatter(Va, Ta, m, da, rng)
                q = (P0 - hc) / u
                length = (d["length"] * h.get("length", 1.0) * u * (rng.uniform(0.72, 1.08, m) if st not in ("bob", "long") else rng.uniform(0.55, 1.12, m))).astype(F32)
                if d["flow"] == "tie":
                    far = []
                    for t in _ties(f, st):
                        arc = np.arccos(np.clip(unit(P0 - hc) @ unit(t), -1, 1)) * 0.53 * u
                        far.append(np.maximum(np.linalg.norm(P0 - hc - t, axis=1), arc))
                    length = (np.min(far, 0) * rng.uniform(0.90, 1.0, m) * np.where(rng.random(m) < 0.03, rng.uniform(0.3, 0.7, m), 1.0)).astype(F32)
                if st == "side":
                    length *= np.interp(q[:, 2], [-0.3, 0.02, 0.16, 0.30], [0.22, 0.30, 0.55, 1.0]).astype(F32)
                length *= (0.55 + 0.45 * smoothstep(0.0, 0.10, region(f, P0, st))).astype(F32) if k == 0 else 1.0
                P = fur.comb(P0, length, flow, solid, rng, segs=9, rise=d["rise"] * u, start=0.006 * u, wave=d["wave"], wave_scale=4.2 / u * 0.6, frizz=0.030, drop=0.06, clumps=d["clumps"], strays=0.02, settle=4, push=lift, wild=0.05)
                P, i = off_skin(f, P, 0.004)
                P, j_ = _press(f, P, True)
                j = tidy(f, P)
                P, i = P[j], i[j_][j]
                strands(f, "hair" if k == 0 else "curtain", P, own, *tones(f, P[:, 0], colour, tip), tri=tri[i], bary=bary[i], bind=bind)
    if h.get("bangs", f.female and not f.grown and st in ("bob", "long", "ponytail", "pigtails", "bun")) and not hats:
        bangs(f, h, solid, o, colour, tip)
    if st == "bun":
        c = hc + v3(*BUN) * u
        ball(f, "bun", c, 0.165 * u, colour, tip, h)
    if st in TAILS:
        for side in ("L", "R") if TAILS[st]["both"] else ("",):
            tail(f, st, side, colour, tip, h)


TIED = ("ponytail", "braid", "bun", "pigtails", "braids")
BUN = (0, 0.475, 0.10)                                                    # where a bun sits


def _above(shape, z):
    from .figure import keep_below, limit
    return limit(keep_below(shape, (0, 0, z), (0, 0, -1)), lo=(-9, -9, z))


def _solid(f, st, h, d):
    """What the hair is combed over (head and hair together), and the dark mass below the hairs alone. It ends well behind the hairline."""
    u, hc = f.u, f.hc
    h0 = f.head.fn
    edge = 0.040 if d["way"] == "comb" else 0.0
    x0, split = part_of(f, st), is_parted(f, st)
    fore = lambda P: smoothstep(0.26, 0.08, (P[:, 1] - hc[1]) / u) if st == "side" else 1.0
    beside = lambda P: 1 - (1 - smoothstep(0.006, 0.12, np.abs(P[:, 0] / u - x0))) * fore(P) if split else 1.0       # it dips below the skin at the parting
    skull = Shape(lambda P: h0(P) - u * (-0.005 + (d["t"] + 0.005) * smoothstep(0.0, 0.16, region(f, P, st) - edge) * beside(P)), f.head.lo - d["t"] * u, f.head.hi + d["t"] * u)
    if d.get("bumpy"):
        skull = skull.bump(lambda P: fbm(P, 7.5 / u * 0.36, 2, seed=3), d["bumpy"] * u)
    g = skull.fn
    solid = Shape(lambda P: np.maximum(np.maximum(g(P), -(region(f, P, st) - edge) * u * 0.8), -h0(P) - 0.03 * u), skull.lo, skull.hi)
    if st in ("bob", "long"):
        from .figure import both
        k = h.get("length", 1.0)
        zb = -0.40 if st == "bob" else -0.86 * k
        side = ellipsoid(hc + v3(0.355, 0.10, -0.10) * u, v3(0.105, 0.27, 0.40) * u)
        side = side.join(round_cone(hc + v3(0.36, 0.13, -0.15) * u, hc + v3(0.33, 0.17, max(zb, -0.45) + 0.05) * u, 0.12 * u, 0.085 * u), 0.08 * u)
        back = round_cone(hc + v3(0, 0.27, -0.10) * u, hc + v3(0, 0.30, zb + 0.10) * u, 0.25 * u, (0.20 if st == "bob" else 0.13) * u)
        back = back.join(both(round_cone(hc + v3(0.20, 0.24, -0.10) * u, hc + v3(0.19, 0.31, zb + 0.10) * u, 0.20 * u, (0.17 if st == "bob" else 0.10) * u)), 0.10 * u)
        for m in (both(side), back):
            solid = solid.join(m, 0.07 * u)
        keep = ellipsoid(hc + v3(0, -0.42, -0.10) * u, v3(0.335, 0.42, 0.36) * u)          # leave the face free
        solid = solid.cut(keep, 0.05 * u)
    if d["way"] == "coil":                                                # a band or cups sink in
        for p in getattr(f, "presses", []):
            if (p.hi - p.lo).max() < 2.5 * u:
                solid = solid.cut(p.grow(0.026 * u), 0.035 * u)
    return f.head.join(solid, 0.0), solid


def _spread(P, m, rng):
    """m of the points, evenly spread."""
    pool = rng.choice(len(P), min(len(P), 14 * m), replace=False)
    X = P[pool]
    out, dist = [int(rng.integers(len(X)))], np.full(len(X), np.inf)
    for _ in range(m - 1):
        dist = np.minimum(dist, ((X - X[out[-1]]) ** 2).sum(1) * rng.uniform(0.75, 1.0, len(X)))
        out.append(int(dist.argmax()))
    return pool[np.array(out)]


def _ways(f, st, q, rng):
    """For locks rooted at q (head heights): where they lie, their angle to the skin at the root and at the tip, their length."""
    x, y, z = q.T
    n = len(q)
    top, front = smoothstep(-0.02, 0.26, z), smoothstep(-0.02, -0.34, y)
    nape = smoothstep(0.10, 0.34, y) * (1 - top)
    mix = lambda a, b, k: np.asarray(a) * (1 - k[:, None]) + np.asarray(b) * k[:, None]
    sg = np.sign(x)
    side = np.stack([0 * x, 0.80 + 0 * x, -0.55 + 0 * x], -1)
    low = np.tile(v3(0, 0.15, -1.0), (n, 1))
    if st == "spiky":
        lay = np.stack([1.35 * x + 0.16, 0.42 + 0.55 * y, 0.30 + 0 * x], -1)
        lay = mix(mix(side, low, nape), lay, top)
        a0, a1 = 42 - 32 * top + 14 * nape, 82 - 42 * top + 4 * nape
        ln, turn = 0.15 + 0.20 * top + 0.03 * top * (1 - front) - 0.03 * nape, 15
    elif st == "messy":
        lay = np.stack([1.0 * x + 0.40 * front + 0.08, 0.55 * y - 0.42 * front + 0.10, -0.10 + 0 * x], -1)
        lay = mix(mix(np.stack([0.15 * sg, 0.25 + 0 * x, -1.0 + 0 * x], -1), low, nape), lay, top)
        a0, a1 = 48 - 24 * top, 92 - 8 * top
        ln, turn = 0.17 + 0.13 * top - 0.05 * front * top - 0.03 * nape, 34
    elif st == "quiff":
        lay = np.stack([0.55 * x + 0.10, 1.0 + 0 * x, 0.10 + 0 * x], -1)
        lay = mix(mix(np.stack([0 * x, 0.95 + 0 * x, -0.35 + 0 * x], -1), low, nape), lay, top)
        a0, a1 = 58 - 72 * top * front - 18 * top, 88 + 4 * top * front
        ln, turn = 0.15 + 0.12 * top + 0.17 * top * front - 0.04 * nape, 6
    else:                                                                  # short: out of the crown, over the forehead to one side
        lay = np.stack([x * (1 - 0.45 * front) + 0.62 * front, 0.75 * y - 0.10 - 0.25 * front, -0.05 - 0.22 * front], -1)
        lay = mix(mix(np.stack([0 * x, 0.10 - 0.45 * front, -1.0 + 0 * x], -1), low, nape), lay, top)
        a0, a1 = 60 - 26 * top + 8 * top * front, 86 - 12 * top + 16 * top * front
        ln, turn = 0.070 + 0.105 * top + 0.085 * top * front - 0.01 * nape, 15 - 5 * front
    return unit(lay + 1e-4), np.radians(a0), np.radians(a1), ln, turn


def _locks(f, st, h, d, P0, N0, segs=10):
    """Hair that stands: a few hundred leading hairs grow in the way of the style, all others go with the nearest one. A lock is round, a little swollen and runs to a point."""
    u, hc, rng = f.u, f.hc, f.rng
    S = len(P0)
    M = max(24, S // d["per"])
    C = _spread(P0, M, rng)
    pc, nc = P0[C].astype(float), N0[C].astype(float)
    q = (pc - hc) / u
    lay, a0, a1, ln, turn = _ways(f, st, q, rng)
    r = region(f, pc.astype(F32), st)
    flat = np.radians(78) - a0
    a0 = a0 + np.maximum(flat, 0) * 0.75 * smoothstep(0.11, 0.01, r)
    ln = ln * h.get("length", 1.0) * u * rng.uniform(0.78, 1.18, M)
    a0, a1 = a0 + np.radians(rng.normal(0, turn * 0.30, M)), a1 + np.radians(rng.normal(0, turn * 0.45, M))
    lay = unit(lay - nc * np.einsum("ij,ij->i", lay, nc)[:, None])
    side = np.cross(nc, lay)
    w = np.radians(np.clip(rng.normal(0, turn, M), -2 * turn, 2 * turn))[:, None]
    lay = lay * np.cos(w) + side * np.sin(w)
    ln = ln * (0.62 + 0.38 * smoothstep(0.0, 0.11, r))
    L = np.empty((M, segs + 1, 3))
    L[:, 0] = p = pc
    bend = rng.normal(0, 0.10, (M, 1)) * side
    for k in range(1, segs + 1):
        t = (k - 0.5) / segs
        a = (a0 + (a1 - a0) * t ** 0.9)[:, None]
        e = unit(nc * np.cos(a) + lay * np.sin(a) + bend * t)
        p = p + e * (ln / segs)[:, None]
        dist = f.head(p.astype(F32))
        need = 0.012 * u + 0.35 * d["rise"] * u * min(1.0, 1.6 * t)
        i = np.nonzero(dist < need)[0]
        if len(i):
            p = p.copy()
            p[i] += gradient(f.head, p[i].astype(F32), 2e-3) * (need - dist[i])[:, None]
        L[:, k] = p
    own = fur.nearest(P0[C], P0 + rng.normal(0, 0.006 * u, P0.shape).astype(F32))
    off = P0 - P0[C][own]
    R = np.percentile(np.linalg.norm(off, axis=1), 88)
    e = np.clip(np.linalg.norm(off, axis=1) / R, 0, 1.3)
    t = np.linspace(0, 1, segs + 1)
    # every hair ends a little earlier or later: the ones at the rim of a lock first
    share = (1 - 0.30 * np.clip(e, 0, 1) ** 2) * rng.uniform(0.80, 1.06, S)
    s = np.clip(t[None] * share[:, None], 0, 1) * segs
    i = np.minimum(s.astype(int), segs - 1)
    fr = (s - i)[..., None]
    lead = L[own[:, None], i] * (1 - fr) + L[own[:, None], i + 1] * fr
    D = unit(np.gradient(L, axis=1))
    D = D[own[:, None], i]
    d0 = D[:, :1]
    c = np.einsum("nkj,nkj->nk", np.broadcast_to(d0, D.shape), D)[..., None]
    ax = np.cross(np.broadcast_to(d0, D.shape), D)
    o3 = np.broadcast_to(off[:, None], D.shape)
    turned = o3 + np.cross(ax, o3) + np.cross(ax, np.cross(ax, o3)) / np.maximum(1 + c, 0.2)     # the cross-section turns with the lock
    hold = 1 - 0.93 * (t ** 1.9)[None, :, None] * rng.uniform(0.85, 1.05, (S, 1, 1))
    puff = (0.40 * R * (1 - np.clip(e, 0, 1) ** 2))[:, None, None] * np.sin(np.pi * t ** 0.75)[None, :, None] * N0[:, None]
    P = lead + turned * hold + puff
    own_way = np.stack([noise3(P0, 5.0 / u * 0.6, 21 + j) for j in range(3)], -1)[:, None] * d["wave"] * 0.35 * u + rng.normal(0, 0.0045 * u, (S, 1, 3))
    P = P + own_way * (t ** 1.3)[None, :, None]
    fly = rng.random(S) < 0.012                                            # a few that will not stay in line
    P[fly] += (rng.normal(0, 0.035 * u, (int(fly.sum()), 1, 3)) + 0.02 * u * N0[fly][:, None]) * (t ** 1.4)[None, :, None]
    P[:, 0] = P0
    return fur.clump(P.astype(F32), (ln[own] * share).astype(F32), rng, ((22, 0.42, 1.5),), 0.02)


def _coils(f, P0, N0, ln, r, clumps, segs=16, turns=2.6):
    """Tight little curls."""
    rng, S = f.rng, len(P0)
    M = max(16, S // clumps[0][0])
    C = _spread(P0, M, rng) if M < 2600 else rng.choice(S, M, replace=False)
    own = fur.nearest(P0[C], P0)
    nc = unit(N0[C] + rng.normal(0, 0.45, (M, 3)))
    a = unit(np.cross(nc, unit(rng.normal(0, 1, (M, 3)))))
    b = np.cross(nc, a)
    ph, tw = rng.random(M) * 6.283, turns * rng.uniform(0.8, 1.25, M) * np.where(rng.random(M) < 0.5, -1, 1)
    t = np.linspace(0, 1, segs)[None, :, None]
    w = (ph[own, None] + tw[own, None] * 6.283 * t[..., 0] + rng.normal(0, 0.30, (S, 1)))[..., None]
    rr = r * rng.uniform(0.75, 1.2, (S, 1, 1)) * np.minimum(1.0, 3 * t)
    off = (P0 - P0[C][own])[:, None]
    P = P0[C][own][:, None] + off * (1 - 0.80 * np.minimum(1, 2.2 * t)) + nc[own][:, None] * t * (0.62 * ln)[:, None, None] + (a[own][:, None] * np.cos(w) + b[own][:, None] * np.sin(w)) * rr
    P[:, 0] = P0
    return P.astype(F32)


def _press(f, P, index=False):
    """Hair ends where a hat, goggles or a strap press it down."""
    k = np.arange(len(P))
    for s in getattr(f, "presses", []):
        n, m = P.shape[:2]
        inside = (s(P.reshape(-1, 3).astype(F32)) < 0.004 * f.u).reshape(n, m)
        first = np.where(inside.any(1), inside.argmax(1), m)
        ok = first > 1
        P, first, k = P[ok], first[ok], k[ok]
        cut = np.nonzero(first < m)[0]
        if len(cut):
            t = np.linspace(0, 1, m)[None] * (first[cut] - 1)[:, None]
            i = np.minimum(t.astype(int), m - 2)
            fr = (t - i)[..., None]
            P[cut] = P[cut[:, None], i] * (1 - fr) + P[cut[:, None], i + 1] * fr
    return (P, k) if index else P


def off_skin(f, P, gap=0.006):
    """Strands that scrape through the skin (at the hairline) lie on top of it; otherwise only bits of them show, like dashes. Those that run right
    into the head are left out. Returns the strands and which of the old ones they are."""
    n, m = P.shape[:2]
    X = P.reshape(-1, 3).astype(F32)
    d = f.head(X)
    keep = d.reshape(n, m)[:, 1:].min(1) > -0.018 * f.u
    k = np.nonzero((d < gap * f.u) & np.repeat(keep, m))[0]
    if len(k):
        N = gradient(f.head, X[k], 2e-3)
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6)
        X[k] += (N * (gap * f.u - d[k])[:, None]).astype(F32)
    Y = X.reshape(n, m, 3)
    Y[:, 0] = P[:, 0]                                                     # the root stays in the skin
    return Y[keep], np.nonzero(keep)[0]


def strands(f, tag, P, surface, colour, tip, tri=None, bary=None, bind=False, Q=None, r=0.0013):
    o = fur.curves_object(f"{f.name}_{tag}_fur", P, f.coll, f.hair_mat, r * f.u, 0.30, colour, tip)
    if tag == "hair":                                                     # at the hairline they are finer
        thin = 0.38 + 0.62 * smoothstep(-0.01, 0.11, region(f, P[:, 0], _style(f)["style"]))
        a = o.data.attributes["radius"].data
        v = np.empty(len(a), F32)
        a.foreach_get("value", v)
        a.foreach_set("value", (v.reshape(len(P), -1) * thin[:, None]).ravel().astype(F32))
    if bind:
        uv = fur.atlas_uv(surface, None)
        fur.bind(o, surface, uv, tri, bary)
    else:
        o.parent = surface
    f.hairs.append(o)
    return o


def _long_weights(f, V):
    z = (V[:, 2] - f.hc[2]) / f.u
    y = (V[:, 1] - f.hc[1]) / f.u
    back = smoothstep(0.02, 0.16, y)
    out, prev = {}, np.ones(len(V))
    for i, z0 in enumerate((-0.20, -0.44, -0.70)):
        k = smoothstep(z0 + 0.12, z0 - 0.12, z) * back
        out[f"long{i + 1}"] = k
    w3, w2, w1 = out["long3"], out["long2"], out["long1"]
    return {"head": 1 - w1, "long1": w1 - w2 * (w1 > 0), "long2": np.clip(w2 - w3, 0, 1), "long3": w3}


def bangs(f, h, solid, parent, colour, tip):
    """A fringe over the forehead, ending just above the brows."""
    u, hc, rng = f.u, f.hc, f.rng
    n = 11000
    x = rng.uniform(-0.265, 0.265, n) * u
    zc = hc[2] + (0.285 + 0.02 * np.cos(x / u * 6)) * u + rng.uniform(0, 0.06, n) * u
    P = np.stack([x, np.full(n, hc[1] - 1.2 * u), zc], -1).astype(F32)
    s = f.head.grow(0.040 * u)
    for _ in range(40):
        dd = s(P)
        P[:, 1] += dd * 0.9
    end = hc[2] + (0.105 + 0.35 * (x / u) ** 2) * u                       # a soft arch
    length = ((zc - end) * rng.uniform(0.86, 1.06, n) * 1.06).astype(F32)
    flow = lambda p: np.stack([p[:, 0] * 0.55 / u * 0.5 + 0.05, np.full(len(p), -0.05), np.full(len(p), -1.0)], -1)
    S = fur.comb(P, length, flow, f.head.grow(0.026 * u), rng, segs=8, rise=0.030 * u, start=0.010 * u, wave=0.05, wave_scale=3 / u, frizz=0.03, clumps=((260, 0.75, 1.8), (30, 0.40, 1.5)), settle=3)
    S = _press(f, S)
    strands(f, "bangs", S, parent, *tones(f, S[:, 0], colour, tip))


def _along_tail(f, P0, N0, tr, C, R, s, span=(0.22, 0.42), loose=1.0, segs=9):
    """Hairs of a ponytail: from the root on along the tail, keeping their place in its cross-section, and thinning out to a point."""
    rng, n, u = f.rng, len(P0), f.u
    long_ = rng.uniform(*span, n)
    t = np.linspace(0, 1, segs)[None]
    x = np.clip(tr[:, None] + t * np.minimum(long_, 1.04 - tr)[:, None], 0, 1)
    at = lambda F: np.stack([np.interp(x, s, F[:, i]) for i in range(3)], -1)
    T = unit(np.gradient(C, axis=0))
    c0 = np.stack([np.interp(tr, s, C[:, i]) for i in range(3)], -1)
    off = (P0 - c0)[:, None]
    A, B = at(T), np.broadcast_to(unit(np.stack([np.interp(tr, s, T[:, i]) for i in range(3)], -1))[:, None], x.shape + (3,))
    ax, c = np.cross(B, A), np.einsum("nkj,nkj->nk", A, B)[..., None]
    o = np.broadcast_to(off, A.shape)
    o = o + np.cross(ax, o) + np.cross(ax, np.cross(ax, o)) / np.maximum(1 + c, 0.2)
    size = np.interp(x, s, R) / np.maximum(np.interp(tr, s, R), 1e-4)[:, None]
    deep = 1 + 0.10 * noise3(P0, 16 / u * 0.36, 6)[:, None] - 0.10 * t
    P = at(C) + o * (np.clip(size, 0, 1.6) * deep)[..., None]
    P = P + (np.stack([noise3(P0, 9 / u * 0.36, 41 + j) for j in range(3)], -1)[:, None] * 0.030 * u + rng.normal(0, 0.004 * u, (n, 1, 3))) * loose * (t ** 1.4)[..., None]
    P[:, 0] = P0
    return fur.clump(P.astype(F32), (long_ * u).astype(F32), rng, ((240, 0.45, 1.8), (30, 0.35, 1.5)), 0.012)


def ball(f, tag, c, r, colour, tip, h):
    """A bun: hair wound round into a ball, with a ribbon at its foot."""
    from .wardrobe import ring
    u, rng = f.u, f.rng
    axis = unit(v3(0, 1.0, 0.18))
    s = ellipsoid(c, (r, r * 0.86, r * 0.98), (10, 0, 0))
    s = s.bump(lambda P: np.cos(7 * np.arctan2((P - c)[:, 0], (P - c)[:, 1]) + 26 * norm3(P - c) / r * 0.25), 0.02 * u)
    V, Q = polygonize(s, 0.014 * u)
    o = f.solid(tag, V, Q, materials.painted("HairBase", 0.6), bone="head", colour=colour * 0.55)
    tri, bary, P0, N0 = fur.scatter(V, fur.triangulate(Q), 15000, np.ones(len(V)), rng)
    flow = lambda p: np.cross(p - c, axis) + 0.35 * axis * np.sin(9 * np.arctan2((p - c)[:, 0], (p - c)[:, 1]))[:, None] * r
    P = fur.comb(P0, (r * rng.uniform(0.8, 1.5, len(P0))).astype(F32), flow, s, rng, segs=7, rise=0.012 * u, wave=0.05, wave_scale=3 / u, frizz=0.03, clumps=((90, 0.45, 1.4),))
    strands(f, tag, P, o, *tones(f, P0, colour, tip))
    if h.get("tie", "#d8342b"):
        t = ring(c - axis * r * 0.72, axis, r * 0.62, 0.022 * u)
        f.mesh(tag + "_tie", t, 0.009 * u, materials.painted("Ribbon", 0.5, 0.1), bone="head", colour=np.array(core.hex_lin(h.get("tie", "#d8342b")), F32))


def norm3(v):
    return np.sqrt((v * v).sum(-1))


def tail(f, st, side, colour, tip, h):
    """A ponytail or a plait on its chain of bones, with a hair tie."""
    from .wardrobe import ring
    u, rng, d = f.u, f.rng, TAILS[st]
    k = -1 if side == "R" else 1
    path = f.hc + np.array(d["path"]) * [k, 1, 1] * u
    n = 64
    C = spline(path, n)
    s = np.linspace(0, 1, n)
    R = np.interp(s, np.linspace(0, 1, len(d["r"])), d["r"]) * u
    m = len(path) - 1
    names = [f"{st}{side}{i + 1}" for i in range(m)]

    def weights(t):
        x = np.clip(t * m, 0, m - 1e-6)
        W = {}
        for i, b in enumerate(names):
            up = smoothstep(i - 0.28, i + 0.28, x) if i else np.ones(len(x))
            dn = smoothstep(i + 1 - 0.28, i + 1 + 0.28, x) if i < m - 1 else np.zeros(len(x))
            W[b] = up - dn
        return W
    T = unit(np.gradient(C, axis=0))
    if d.get("plait"):                                                   # three strands crossing each other
        A = unit(np.cross(T, v3(0, 1, 0) if abs(T[:, 1]).mean() < 0.7 else v3(1, 0, 0)))
        B = np.cross(T, A)
        turns = np.linalg.norm(np.diff(C, axis=0), axis=1).sum() / (0.17 * u)
        VV, QQ, tt, dd, lines, c = [], [], [], [], [], 0
        for j in range(3):
            ph = 2 * np.pi * (s * turns / 1.0 * 0.5 + j / 3)
            pts = C + A * (np.sin(ph) * R * 0.62)[:, None] + B * (np.sin(2 * ph) * R * 0.36)[:, None]
            pts = spline(pts[::2], 150)
            rr = np.interp(np.linspace(0, 1, 150), s, R) * 0.60
            V, Q = core.sweep(pts, rr, 14)
            lines.append((pts, rr))
            VV.append(V)
            QQ.append(np.concatenate([Q[0], np.concatenate([Q[1], Q[1][:, 2:]], 1)]) + c)
            tt.append(np.concatenate([np.repeat(np.linspace(0, 1, 150), 14), [0, 1]]))
            g = unit(np.gradient(pts, axis=0))
            dd.append(np.concatenate([np.repeat(g, 14, 0), g[:1], g[-1:]]))
            c += len(V)
        V, Q, t, D = np.concatenate(VV), np.concatenate(QQ), np.concatenate(tt), np.concatenate(dd)
    else:
        V, Q = core.sweep(C, R, 26)
        Q = np.concatenate([Q[0], np.concatenate([Q[1], Q[1][:, 2:]], 1)])
        t = np.concatenate([np.repeat(s, 26), [0, 1]])
        D = np.concatenate([np.repeat(T, 26, 0), T[:1], T[-1:]])
        V = V + fur.vertex_normals(V, fur.triangulate(Q)) * (0.012 * u * noise3(V, 9 / u * 0.36, 5))[:, None]
    V = V.astype(F32)
    o = f.solid(f"{st}{side}", V, Q.astype(np.int32), materials.painted("HairBase", 0.6), weights(t), colour=colour * 0.55)
    tq = fur.triangulate(Q)
    tri, bary, P0, N0 = fur.scatter(V, tq, 20000 if not d.get("plait") else 24000, np.ones(len(V)), rng)
    fl = np.einsum("nij,ni->nj", D[tq[tri]], bary)
    tr = np.einsum("ni,ni->n", t[tq[tri]], bary)
    if d.get("plait"):
        P = np.empty((len(P0), 9, 3), F32)
        which = np.minimum(tq[tri][:, 0] // (150 * 14 + 2), 2)            # the strand of the plait a hair grows on
        for j in range(3):
            k = np.nonzero(which == j)[0]
            P[k] = _along_tail(f, P0[k], N0[k], tr[k], lines[j][0], lines[j][1], np.linspace(0, 1, 150), (0.05, 0.13), 0.35)
    else:
        P = _along_tail(f, P0, N0, tr, C, R, s)
    strands(f, f"{st}{side}", P, o, *tones(f, P0, colour, tip), tri, bary, bind=True)
    c = np.array(core.hex_lin(h.get("tie", "#d8342b")), F32)
    m1 = materials.painted("Ribbon", 0.5, 0.1)
    f.mesh(f"tie{side}a", ring(C[1] if not d.get("plait") else C[3], T[2], R[1] * 1.02 + 0.006 * u, 0.020 * u), 0.009 * u, m1, bone="head" if not d.get("plait") else names[0], colour=c)
    if d.get("plait"):
        i = n - 5
        f.mesh(f"tie{side}b", ring(C[i], T[i], R[i] * 0.95, 0.018 * u), 0.008 * u, m1, bone=names[-1], colour=c)
        tuft = [C[-3] + T[-1] * u * x for x in (0.0, 0.07, 0.15)]
        s2 = round_cone(tuft[0], tuft[1], 0.040 * u, 0.050 * u).join(round_cone(tuft[1], tuft[2], 0.050 * u, 0.008 * u), 0.01 * u)
        f.mesh(f"end{side}", s2, 0.010 * u, materials.painted("HairBase", 0.6), bone=names[-1], colour=colour * 0.8)
