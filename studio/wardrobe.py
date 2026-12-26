"""Clothes, shoes and things to wear, cut to fit any two-legged figure (figure.py).

A garment is the body's own shape grown a little, with sleeves, hems and folds added, so it fits every size and build and
moves with the same bones. Choices (each with colour, colour2, pattern, period, trim):

    top     tshirt shirt longshirt kurta kameez hoodie sweater vest frock blouse
    bottom  trousers jeans shorts salwar skirt longskirt lungi saree
    shoes   sneakers sandals boots shoes bare
    wear    list of extras: glasses, cap, topi, strawhat, beanie, nightcap, gamcha, scarf, moustache, beard, bindi, bangles, bag, bow, crown
"""
import numpy as np

from . import core, fur, materials
from .sdf import Shape, capsule, ellipsoid, fbm, noise3, polygonize, round_cone, rounded_box, smoothstep, unit

F32 = np.float32
v3 = lambda *a: np.array(a, float)

#              sleeve hem   loose flare collar   extras           (hem: 0 = waist, 1 = crotch, 2 = knee, 3 = ankle)
TOPS = {
    "tshirt":    dict(sleeve=0.66, hem=1.02, loose=1.0, collar="round", crease=1.0),
    "shirt":     dict(sleeve=0.72, hem=1.10, loose=1.0, collar="shirt", buttons=5, crease=1.15),
    "longshirt": dict(sleeve=1.86, hem=1.10, loose=1.0, collar="shirt", buttons=5, crease=1.2),
    "kurta":     dict(sleeve=1.88, hem=2.05, loose=1.1, flare=1.10, collar="band", buttons=3, slit=True, crease=1.1),
    "kameez":    dict(sleeve=1.55, hem=2.00, loose=0.9, flare=1.22, collar="round", slit=True, crease=0.9),
    "hoodie":    dict(sleeve=1.90, hem=1.05, loose=1.9, collar="hood", cuffs=True, crease=1.4),
    "sweater":   dict(sleeve=1.90, hem=1.02, loose=1.6, collar="round", cuffs=True, crease=1.15),
    "vest":      dict(sleeve=0.0, hem=1.02, loose=0.8, collar="low", crease=0.7),
    "frock":     dict(sleeve=0.45, hem=1.85, loose=0.8, flare=2.15, collar="round", folds=11, waist=True, crease=0.6),
    "jacket":    dict(sleeve=1.90, hem=1.00, loose=1.7, collar="shirt", cuffs=True, open=0.105, crease=1.45),
    "suit":      dict(sleeve=1.96, hem=1.00, loose=0.42, collar="round", crease=0.4),
    "robe":      dict(sleeve=1.85, hem=2.85, loose=1.3, flare=1.40, collar="band", folds=9, crease=0.9),
    "blouse":    dict(sleeve=0.55, hem=0.10, loose=0.5, collar="low", crease=0.45),
}
BOTTOMS = {
    "trousers":  dict(length=2.96, loose=1.0, crease=1.0),
    "leggings":  dict(length=2.98, loose=0.35, crease=0.35),
    "jeans":     dict(length=2.96, loose=0.7, cuffs=True, crease=1.05),
    "shorts":    dict(length=1.92, loose=1.3, cuffs=True, crease=0.9),
    "salwar":    dict(length=2.96, loose=2.4, gather=True, crease=0.9),
    "skirt":     dict(skirt=1.80, flare=1.85, folds=12),
    "longskirt": dict(skirt=2.90, flare=1.75, folds=13),
    "lungi":     dict(skirt=2.62, flare=1.16, folds=5),
    "saree":     dict(skirt=2.95, flare=1.42, folds=9),
}


# ---------------------------------------------------------------- measuring and cutting

def level(f, h):
    """Height for a hem given in body steps: 0 waist, 1 crotch, 2 knee, 3 ankle."""
    return float(np.interp(h, [0, 1, 2, 3], [f.waist, f.crotch, f.knee[2], f.ankle * 0.75]))


def girth(shape, z, u):
    """Half width, front and back of a shape at height z."""
    def hit(p, d):
        p, d = np.array([p], F32), np.array([d], F32)
        for _ in range(60):
            s = float(shape(p)[0])
            p = p + d * s
            if abs(s) < 1e-4:
                break
        return p[0]
    return abs(hit((3 * u, 0, z), (-1, 0, 0))[0]), hit((0, -3 * u, z), (0, 1, 0))[1], hit((0, 3 * u, z), (0, -1, 0))[1]


def flare(levels, folds=0, amp=0.0, phase=0.4):
    """A hanging wall of cloth given by levels (z, rx, ry, cy) from top to hem, with folds deepening towards the hem."""
    L = np.array(sorted(levels, key=lambda q: q[0]), float)
    z1, z0 = L[0, 0], L[-1, 0]
    zs = np.linspace(z1, z0, 80)
    tab = np.stack([np.interp(zs, L[:, 0], L[:, i]) for i in (1, 2, 3)])
    k = np.exp(-0.5 * (np.arange(-9, 10) / 4.0) ** 2)
    tab = np.stack([np.convolve(np.pad(c, 9, mode="reflect", reflect_type="odd"), k / k.sum(), "valid") for c in tab])

    def fn(P):
        rx, ry, cy = (np.interp(P[:, 2], zs, c) for c in tab)
        t = np.clip((z0 - P[:, 2]) / (z0 - z1), 0, 1)
        x, y = P[:, 0], P[:, 1] - cy
        th = np.arctan2(x, -y)
        k = 1 + amp * t ** 1.3 * (np.cos(folds * th + phase + 1.3 * np.sin(2 * th)) + 0.4 * np.cos((2 * folds + 3) * th + 2 * phase)) if folds else 1.0
        r = np.sqrt((x / (rx * k)) ** 2 + (y / (ry * k)) ** 2)
        d = (r - 1) * np.minimum(rx, ry) * 0.85
        return np.maximum(d, np.maximum(P[:, 2] - z0, z1 - P[:, 2]))
    m = 1 + 1.4 * amp
    X, Y0, Y1 = L[:, 1].max() * m, (L[:, 3] - L[:, 2] * m).min(), (L[:, 3] + L[:, 2] * m).max()
    return Shape(fn, (-X, Y0, z1), (X, Y1, z0))


def shrink(levels, k):
    return [(z, rx * k, ry * k, cy) for z, rx, ry, cy in levels]


def ring(c, axis, R, r, squash=1.0):
    """A torus around `axis`; squash < 1 makes it narrower along world y."""
    c, n = np.asarray(c, F32), unit(np.asarray(axis, F32))
    s = np.array([1, 1 / squash, 1], F32)

    def fn(P):
        q = (P - c) * s
        h = q @ n
        return np.sqrt((np.linalg.norm(q - h[:, None] * n, axis=1) - R) ** 2 + h ** 2) - r
    return Shape(fn, c - R - r, c + R + r)


def neckline(shape, c, R, u, deep=0.0, n=30):
    """Points on top of a garment on a circle round the neck (deep: how much further down and out the front goes)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    front = np.clip(np.cos(a), 0, 1) ** 2
    P = np.stack([c[0] + R * np.sin(a), c[1] - R * np.cos(a) * (1 + deep * front), np.full(n, c[2] + 0.5 * u)], -1).astype(F32)
    low = c[2] - 0.34 * u
    for _ in range(60):
        P[:, 2] = np.maximum(P[:, 2] - shape(P) * 0.9, low)
    for _ in range(30):                                                   # beyond the chest: come back to its front
        far = P[:, 2] <= low + 1e-6
        P[far, :2] -= (P[far, :2] - np.array(c[:2], F32)) * np.clip(shape(P[far]), 0, None)[:, None] / R * 0.7
    k = np.array([0.25, 0.5, 0.25])
    P[:, 2] = np.convolve(np.concatenate([P[-1:, 2], P[:, 2], P[:1, 2]]), k, "valid")
    return P


def loop(P, r):
    """A closed tube through the points."""
    from .figure import join
    return join([round_cone(a, b, r, r) for a, b in zip(P, np.roll(P, -1, 0))])


def slab(shape, p, n, half):
    """The part of a shape within `half` of the plane through p."""
    p, n = np.asarray(p, F32), unit(np.asarray(n, F32))
    f = shape.fn
    return Shape(lambda P: np.maximum(f(P), np.abs((P - p) @ n) - half), shape.lo, shape.hi)


def smax(a, b, k):
    """The larger of two distances with a rounded edge between them."""
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.maximum(a, b) + h * h * k * 0.25


def cut_plane(shape, p, n, k=0.0):
    p, n = np.asarray(p, F32), unit(np.asarray(n, F32))
    f = shape.fn
    if k:
        return Shape(lambda P: smax(f(P), (P - p) @ n, k), shape.lo, shape.hi)
    return Shape(lambda P: np.maximum(f(P), (P - p) @ n), shape.lo, shape.hi)


def hollow(shape, core_, p, n, depth):
    """Open a sleeve or a hem: near the end plane (p, normal n outwards) only a wall around `core_` is left."""
    p, n = np.asarray(p, F32), unit(np.asarray(n, F32))
    f, c = shape.fn, core_.fn
    return Shape(lambda P: smax(f(P), -np.maximum(c(P), -((P - p) @ n) - depth), 0.004), shape.lo, shape.hi)


def both(shape):
    from .figure import both as b
    return b(shape)


# ---------------------------------------------------------------- weights and cloth space

def trunk_weights(f, V, sleeve=None, skirt=None):
    """Weights of a garment around the trunk: hips and spine by height, arms by closeness, legs on whatever hangs below."""
    u, z = f.u, V[:, 2]
    A = V.astype(F32) * np.array([1, 1, 1], F32)
    A[:, 0] = np.abs(A[:, 0])
    left = V[:, 0] > 0
    out = {}
    hp = 1 - smoothstep(f.waist - 0.10 * u, f.waist + 0.16 * u, z)
    ar = np.zeros(len(V))
    if sleeve is not None:
        arm = round_cone(f.shoulder, f.elbow, f.ra * 1.2, f.ra).join(round_cone(f.elbow, f.wrist, f.ra, f.ra * 0.8))
        end = f.shoulder + (f.elbow - f.shoulder) * min(sleeve, 1.0) if sleeve <= 1 else f.elbow + (f.wrist - f.elbow) * (sleeve - 1)
        worn = round_cone(f.shoulder, end if sleeve <= 1 else f.elbow, f.ra * 1.2, f.ra)
        if sleeve > 1:
            worn = worn.join(round_cone(f.elbow, end, f.ra, f.ra * 0.8))
        ar = smoothstep(-0.055 * u, 0.065 * u, f.trunk()(A) - arm(A)) * smoothstep(0.17 * u, 0.09 * u, worn(A))
        W = f.arm_weights(A, fingers=False)
        for n in ("arm", "fore", "hand"):
            w = W[n + ".*"] * ar
            if n == "hand":
                out["fore.L"] = out["fore.L"] + w * left
                out["fore.R"] = out["fore.R"] + w * ~left
            else:
                out[n + ".L"], out[n + ".R"] = w * left, w * ~left
    lg = np.zeros(len(V))
    if skirt is not None:
        lg = smoothstep(f.crotch + 0.16 * u, f.crotch - 0.16 * u, z)
        low = smoothstep(f.knee[2] + 0.13 * u, f.knee[2] - 0.13 * u, z)
        ph = (np.arctan2(V[:, 0], -V[:, 1]) / (2 * np.pi) * SKIRT) % SKIRT
        for j in range(SKIRT):
            d = np.abs((ph - j + SKIRT / 2) % SKIRT - SKIRT / 2)
            w = smoothstep(1.0, 0.0, d) * lg * (1 - ar)
            out[f"sk{j}1"], out[f"sk{j}2"] = w * (1 - low), w * low
    out["hips"], out["spine"] = hp * (1 - ar) * (1 - lg), (1 - hp) * (1 - ar)
    return out


def cloth_space(f, V, sleeve=None, legs=False):
    """Attributes for materials.cloth: coordinates round and along the trunk (cloth) and along a sleeve or leg (cloth2);
    `seam` tells which of the two a point belongs to."""
    A = V.astype(F32).copy()
    A[:, 0] = np.abs(A[:, 0])
    q2, r2, seam = A.astype(float), f.ra * 1.25, np.full(len(V), -1.0)
    if sleeve:
        d = unit(f.wrist - f.shoulder)
        x = unit(np.cross(v3(0, 1, 0), d))
        y = np.cross(d, x)
        P = A - f.shoulder
        q2 = np.stack([P @ x, P @ y, P @ d], -1)
        arm = round_cone(f.shoulder, f.elbow, f.ra * 1.2, f.ra).join(round_cone(f.elbow, f.wrist, f.ra, f.ra * 0.8))
        p, n = sleeve                                                     # where the sleeve ends, and which way it points
        seam = np.minimum(np.minimum(f.trunk()(A) - arm(A), 0.10 * f.u - arm(A)), (p - A) @ n + 0.08 * f.u)
    if legs:
        q2, r2 = A - [f.foot_x, 0, 0], f.rl
        seam = f.crotch + 0.05 * f.u - V[:, 2]
        seam = np.where(np.abs(seam) < 0.03 * f.u, np.sign(seam + 1e-9) * 0.03 * f.u, seam)        # legs are cut in one piece: no stitches
    if f.kind == "person" and not legs:
        return dict(cloth=wrap(f, V, seam < 0), cloth2=q2, girth=np.full(len(V), 0.95 * f.sw), girth2=np.full(len(V), r2), seam=seam)
    return dict(cloth=V.astype(float), cloth2=q2, girth=np.full(len(V), 0.95 * f.sw), girth2=np.full(len(V), r2), seam=seam)


def wrap(f, V, on):
    """Woven cloth lies flat over chest and back and hangs straight down: the angle round the body comes from how far out a point is at its height,
    and the shoulders carry on the lines of the chest instead of running together at the neck."""
    u, x, y, z = f.u, V[:, 0].astype(float), V[:, 1].astype(float), V[:, 2].astype(float)
    if on.sum() < 50:
        return V.astype(float)
    zc = f.neck - 0.30 * (f.neck - f.crotch)
    e = np.linspace(z[on].min() - 1e-4, max(zc, z[on].min() + 0.1 * u), 33)
    k = np.clip(np.digitize(z, e) - 1, 0, 31)
    R = np.full((32, 3), np.nan)
    for i in range(32):
        m = on & (k == i) & (z <= zc)
        if m.sum() > 8:
            R[i] = [np.abs(x[m]).max(), y[m].min(), y[m].max()]
    ok = np.nonzero(~np.isnan(R[:, 0]))[0]
    if not len(ok):
        return V.astype(float)
    R = np.stack([np.interp(np.arange(32), ok, R[ok, j]) for j in range(3)], 1)
    R[1:-1] = 0.5 * R[1:-1] + 0.25 * (R[:-2] + R[2:])
    zm = (e[1:] + e[:-1]) / 2
    X, Y0, Y1 = (np.interp(z, zm, R[:, j]) for j in range(3))
    cy, Y = (Y0 + Y1) / 2, (Y1 - Y0) / 2
    round_ = unit(np.stack([x / X, -(y - cy) / Y], -1))
    s = np.clip(x / (1.04 * X), -0.98, 0.98)
    flat = np.stack([s, np.sqrt(1 - s * s) * np.where(y < 0.015 * u, 1.0, -1.0)], -1)
    top = smoothstep(zc - 0.06 * u, zc + 0.06 * u, z)
    q = unit(round_ * (1 - top[:, None]) + flat * top[:, None])
    over = np.clip(Y - np.abs(y - 0.015 * u), 0, None) * top * 0.8        # over the shoulder the cloth goes on by its own length, not by height
    return np.stack([q[:, 0], -q[:, 1], z + over], -1)


def set_cloth(o, q, trim=None):
    n = len(o.data.vertices)
    for k in ("cloth", "cloth2"):
        core.set_attr(o.data, k, q.get(k, np.zeros((n, 3))), "FLOAT_VECTOR")
    core.set_attr(o.data, "girth", q["girth"])
    core.set_attr(o.data, "girth2", q.get("girth2", q["girth"]))
    core.set_attr(o.data, "seam", q.get("seam", np.full(n, -1.0)))
    core.set_attr(o.data, "trim", np.full(n, -1.0) if trim is None else np.asarray(trim, float))


def crest(P, seed):
    """Folds: soft valleys with a narrow crest between them, about -1..1. P in fold widths."""
    n = noise3(P.astype(F32), 1.0, seed)
    return 0.9 - 3.0 * np.sqrt(n * n + 0.004)


def folds(f, V, sleeve=None, legs=False):
    """How the cloth creases: rings that pile up at the elbow, over the cuff, at the knee and the ankle, pulls that run out of the armpit and the crotch,
    and soft waves elsewhere. Returns the height, about -1..1."""
    u = f.u
    A = V.astype(float).copy()
    A[:, 0] = np.abs(A[:, 0])
    odd = np.where(V[:, 0] > 0, 0.0, 7.3)[:, None]                        # left and right do not match
    th = np.arctan2(V[:, 0], -V[:, 1])
    z = V[:, 2] / u
    waist, crotch = f.waist / u, f.crotch / u
    body = crest(np.stack([1.1 * np.sin(th), 1.1 * np.cos(th), 5.2 * z + 0.9 * np.sin(2 * th)], -1), 31) * (0.22 + 0.78 * np.exp(-((z - waist) / 0.15) ** 2))
    hang = crest(np.stack([3.2 * np.sin(th), 3.2 * np.cos(th), 0.9 * z], -1), 32) * 0.55 * smoothstep(waist + 0.05, waist - 0.25, z)
    pit = f.shoulder + v3(-0.55 * f.ra, 0, -1.15 * f.ra)
    q = (A - pit) / u
    r = np.hypot(q[:, 0], q[:, 2])
    pull = crest(np.stack([2.0 * np.arctan2(q[:, 2], -q[:, 0]) + 3 * np.sign(V[:, 1]), 0.8 * r, 0 * r], -1) + odd, 33) * 0.60 * np.exp(-((r - 0.17) / 0.105) ** 2) * smoothstep(0.05, 0.16, r)
    still = np.exp(-(V[:, 0] / (0.16 * u)) ** 2) * smoothstep(waist + 0.10, waist + 0.28, z)      # the middle of the chest stays calm
    calm = 0.65 * still
    if (getattr(f, "outfit_top", None) or {}).get("open"):                # no folds under the zip of an open jacket
        calm = np.maximum(calm, 0.92 * np.exp(-(V[:, 0] / (0.20 * u)) ** 4) * (V[:, 1] < 0))
    h = (body + hang) * 0.72 * (1 - calm) + pull * 0.62 * (1 - np.maximum(still, calm))
    if sleeve:
        s, off, inner = _along(A, f.shoulder, f.elbow, f.wrist, v3(0, -1, 0.3))
        ln = np.linalg.norm(f.elbow - f.shoulder) / u
        end = float(_along(np.asarray(sleeve[0], float)[None], f.shoulder, f.elbow, f.wrist, v3(0, -1, 0.3))[0][0])
        m = 0.20 + 0.95 * np.exp(-((s - 1.0) / 0.26) ** 2) * (0.55 + 0.45 * inner) * (end > 0.95) + 0.75 * np.exp(-((s - end + 0.20) / 0.17) ** 2) * (end > 0.6) + 0.35 * np.exp(-((s - 0.18) / 0.16) ** 2)
        rings = crest(np.stack([0.75 * off[:, 0], 0.75 * off[:, 1], 6.8 * ln * s + 0.55 * inner], -1) + odd, 34) * m
        on = smoothstep(-0.03 * u, 0.05 * u, cloth_space(f, V, sleeve)["seam"])
        h = h * (1 - on) + rings * on
    if legs:
        s, off, inner = _along(A, f.hip, f.knee, f.foot, v3(0, 1, 0))
        ln = np.linalg.norm(f.knee - f.hip) / u
        low = np.exp(-((V[:, 2] - V[:, 2].min()) / (0.17 * u)) ** 2)
        m = 0.16 + 0.70 * np.exp(-((s - 1.0) / 0.24) ** 2) * (0.5 + 0.5 * inner) + 0.80 * low
        rings = crest(np.stack([0.7 * off[:, 0], 0.7 * off[:, 1], 6.2 * ln * s + 0.5 * inner], -1) + odd, 35) * m
        q = (V - v3(0, -0.6 * f.rl, f.crotch)) / u
        r = np.hypot(q[:, 0], q[:, 2])
        star = crest(np.stack([2.4 * np.arctan2(q[:, 2], q[:, 0]) + 3 * np.sign(V[:, 1]), 0.9 * r, 0 * r], -1), 36) * 0.60 * np.exp(-((r - 0.18) / 0.15) ** 2) * smoothstep(0.05, 0.15, r)
        on = smoothstep(crotch + 0.06, crotch - 0.10, z)
        h = star + rings * on
    return h


def _along(A, S, E, W, inside):
    """For points near a limb: how far down (0 root, 1 joint, 2 end), the direction round it, and 1 on the inside of the bend."""
    d1, d2 = E - S, W - E
    l1, l2 = np.linalg.norm(d1), np.linalg.norm(d2)
    t1, t2 = (A - S) @ d1 / l1 ** 2, (A - E) @ d2 / l2 ** 2
    first = t2 < 0
    s = np.where(first, np.minimum(t1, 1.0), 1 + np.maximum(t2, 0))
    c = np.where(first[:, None], S + np.minimum(t1, 1.0)[:, None] * d1, E + np.maximum(t2, 0)[:, None] * d2)
    d = unit(d1 / l1 + d2 / l2)
    x = unit(np.cross(v3(0, 1, 0), d)) if abs(d[1]) < 0.9 else v3(1, 0, 0)
    y = np.cross(d, x)
    q = unit(A - c + 1e-9)
    return s, np.stack([q @ x, q @ y], -1), 0.5 + 0.5 * q @ unit(np.asarray(inside, float))


def crease(f, V, N, sleeve, legs, wrinkle):
    h = folds(f, V, sleeve, legs)
    w = fbm(V * np.array([1.0, 1.0, 1.6], F32), 4.2 / f.u * 0.6, 3, seed=9)
    return (V + N * (wrinkle * f.u * (2.1 * h + 0.6 * w))[:, None]).astype(F32), h


#           how long the fibres on it are (1 = 4 mm on a child), and how much wool its borders have (a jacket is lined with lamb's wool)
NAP = dict(jacket=(0.90, 1.0), hoodie=(0.75, 0.0), sweater=(1.3, 0.0), robe=(0.75, 0.0), suit=(0.42, 0.0), scarf=(0.75, 0.0), jeans=(0.35, 0.0))


def nap(f, o, tag, V, Q, mat, q, trim, h):
    """Short fibres that stand on the cloth: against the light they are what tells wool and cotton from plastic. They take their colour from the same pattern as the cloth."""
    d = getattr(f, "cloths", {}).get(mat.name)
    if f.kind != "person" or d is None:
        return
    felt, wool = NAP.get(d.get("kind"), (0.40, 0.0))                      # cotton has hardly any
    felt, wool = felt * d.get("nap", 1.0), wool * d.get("nap", 1.0) if d.get("trim") and trim is not None else 0.0
    hue = d["_cloth"][1]
    lum = float(np.array(core.hex_lin(hue) if isinstance(hue, str) else hue, float)[:3] @ v3(0.3, 0.6, 0.1))                     # on white cloth fibres can only be greyer than the cloth: there they are short
    felt *= 1 - 0.68 * float(smoothstep(0.40, 0.80, np.array(lum)))
    u, T, uv = f.u, fur.triangulate(Q), None
    edge = smoothstep(-0.004 * u, 0.006 * u, trim) if wool else np.zeros(len(V))
    P3 = V[T]
    area = 0.5 * np.linalg.norm(np.cross(P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]), axis=1)
    for name, on, gap, long, r, lift, most in (("nap", 1 - edge, 0.0088, 0.0135 * felt, 0.00064, 0.62, 80000), ("wool", edge, 0.0093, 0.050 * wool, 0.0025, 0.42, 30000)):
        n = int(min((area * on[T].mean(1)).sum() / (gap * u) ** 2, most))
        if long <= 0 or n < 50:
            continue
        rng = np.random.default_rng(sum(map(ord, f.name + tag + name)))
        tri, bary, P0, N0 = fur.scatter(V, T, n, on.astype(F32), rng)
        at = lambda A: np.einsum("nij,ni->nj", np.asarray(A, F32).reshape(len(V), -1)[T[tri]], bary)
        flow = np.stack([rng.normal(size=n) * 0.8, rng.normal(size=n) * 0.8, np.full(n, -0.8)], 1)
        ln = long * u * rng.uniform(0.5, 1.15, n)
        S = fur.grow(P0, N0, ln.astype(F32), flow.astype(F32), rng, segs=3 if name == "nap" else 5, lift=lift, droop=0.05, wave=0.2, wave_scale=16 / u, frizz=0.30, clumps=((9, 0.45, 1.2),) if name == "wool" else (), strays=0.05)
        if name == "wool":                                               # little locks
            t = np.linspace(0, 1, S.shape[1])[None]
            a = 6.0 * t + (7 * noise3(P0, 26 / u, 3))[:, None]
            side = unit(np.cross(N0, flow))
            S = (S + (0.011 * u * t)[..., None] * (np.sin(a)[..., None] * side[:, None] + np.cos(a)[..., None] * np.cross(side, N0)[:, None])).astype(F32)
        c = fur.curves_object(f"{f.name}_{tag}_{name}", S, f.coll, materials.cloth(*d["_cloth"], nap=name), r * u, 0.45)
        c.visible_shadow = False                                         # their shadows would only be specks
        for k in ("cloth", "cloth2"):
            core.set_attr(c.data, k, at(q.get(k, np.zeros((len(V), 3)))), "FLOAT_VECTOR", "CURVE")
        core.set_attr(c.data, "rest", P0, "FLOAT_VECTOR", "CURVE")
        for k, A in (("girth", q["girth"]), ("girth2", q.get("girth2", q["girth"])), ("seam", q.get("seam", np.full(len(V), -1.0))), ("trim", np.full(len(V), -1.0) if trim is None else trim), ("fold", np.clip(h, -1, 1))):
            core.set_attr(c.data, k, at(A)[:, 0], "FLOAT", "CURVE")
        uv = fur.atlas_uv(o, Q) if uv is None else uv
        fur.bind(c, o, uv, tri, bary)


def garment(f, tag, shape, voxel, mat, weights, trim=None, sleeve=None, legs=False, wrinkle=0.0055, project=3):
    """Mesh a garment, lay it in folds and give it its cloth coordinates."""
    u = f.u
    if f.kind == "person":
        voxel = voxel * 0.76
    V, Q = polygonize(shape, voxel, project)
    N = fur.vertex_normals(V, fur.triangulate(Q))
    V, h = crease(f, V, N, sleeve, legs, wrinkle) if wrinkle else (V, np.zeros(len(V)))
    if tag == "top":
        f.drape = (sleeve, legs, wrinkle)                                 # whatever lies on the shirt creases with it (patch)
    o = f.solid(tag, V, Q, mat, weights(V))
    q, t = cloth_space(f, V, sleeve, legs), trim(V) if trim else None
    set_cloth(o, q, t)
    core.set_attr(o.data, "fold", np.clip(h, -1, 1))
    nap(f, o, tag, V, Q, mat, q, t, h)
    return o


def fabric(f, tag, d, default="#c84b31"):
    a = (f"{f.name}_{tag}", d.get("colour", default), d.get("colour2"), d.get("pattern", "plain"), d.get("period", 0.26) * f.u, d.get("share", 0.5),
         d.get("trim"), d.get("rough", 0.78), d.get("sheen", 0.30), d.get("weave", 1.0), f.u)
    m = materials.cloth(*a)
    f.cloths = getattr(f, "cloths", {}) | {m.name: dict(d, _cloth=a)}
    return m


# ---------------------------------------------------------------- the outfit

SKIRT = 8                                                                # columns of a skirt: 0 in front, then towards the left


def skirt_bones(f, outfit):
    """A ring of two-part bones under everything that hangs around the legs; moves.py swings them ahead of the knees."""
    long = [level(f, q["skirt"]) for q in (outfit["bottom"],) if q and "skirt" in q] + [level(f, q["hem"]) for q in (outfit["top"],) if q and q["hem"] > 1.3]
    if not long:
        return []
    zk, ze = float(f.knee[2]), min(min(long), float(f.knee[2]) - 0.15 * f.u)
    r, z0, B = 0.75 * f.sw, float(f.hip[2]), []
    for j in range(SKIRT):
        a = 2 * np.pi * j / SKIRT
        q = np.array([np.sin(a) * r, -np.cos(a) * r, 0])
        B += [(f"sk{j}1", q + [0, 0, z0], q + [0, 0, zk], "hips"), (f"sk{j}2", q + [0, 0, zk], q + [0, 0, ze], f"sk{j}1")]
    return B


def plan(f):
    """Work out what is worn before the bare skin is made (skin under cloth is drawn a little thinner)."""
    s = f.spec
    top = s.get("top", dict(kind="tshirt", colour="#e8402f"))
    bottom = s.get("bottom", dict(kind="trousers", colour="#2b4a8f"))
    if bottom and bottom.get("kind") == "saree" and "top" not in s:
        top = dict(kind="blouse", colour=bottom.get("blouse", bottom.get("trim", "#8a1f2d")))
    top = None if not top else TOPS[top.get("kind", "tshirt")] | top
    bottom = None if not bottom else BOTTOMS[bottom.get("kind", "trousers")] | bottom
    if f.kind == "person" and bottom and "length" in bottom and (s.get("shoes") or {}).get("kind") == "boots":
        bottom["boots"] = True
    s["_sleeve"] = top["sleeve"] if top else 0.0
    if bottom:
        s["_trouser"] = level(f, bottom.get("skirt", bottom.get("length", 3)))
    elif top and top["hem"] > 1.3:
        s["_trouser"] = level(f, top["hem"])
    return dict(top=top, bottom=bottom, shoes=s.get("shoes", dict(kind="sneakers", colour="#f4f4f0")), wear=s.get("wear", []))


def dress(f, o):
    if o["bottom"]:
        (skirt if "skirt" in o["bottom"] else trousers)(f, o["bottom"], bool(o["top"]))
    f.outfit_top, f.outfit_bottom = o["top"], o["bottom"]
    if o["top"]:
        shirt(f, o["top"])
    if o["bottom"] and o["bottom"].get("kind") == "saree":
        anchal(f, o["bottom"])
    if o["shoes"]:
        shoes(f, o["shoes"])


def shirt(f, d):
    u, t = f.u, 0.034 * f.u * d["loose"]
    trunk = f.trunk()
    zh = level(f, d["hem"])
    rx, y0, y1 = girth(trunk, f.waist, u)
    hx, h0, h1 = girth(trunk, f.crotch + 0.22 * u, u)
    cx, c0, c1 = girth(trunk, f.neck - 0.30 * (f.neck - f.crotch), u)
    s = trunk.grow(t)
    if f.kind == "person" and getattr(f, "outside", None) is not None:
        behind_, lo_, hi_ = f.outside, np.array([-0.40 * u, -0.02 * u, f.neck - 0.34 * u]), np.array([0.40 * u, 0.60 * u, f.neck + (0.09 if d["collar"] == "band" else -0.006) * u])
        s = s.join(Shape(lambda P: np.maximum(behind_(P) - 0.021 * u, np.maximum((lo_ - P).max(1), (P - hi_).max(1))), lo_, hi_), 0.012 * u)
    folds, amp = d.get("folds", 7), 0.030 if not d.get("folds") else 0.085
    if d["hem"] > 0.5:                                                    # cloth falls straight from the chest instead of clinging
        fl = d.get("flare", 1.03)
        fitted = d.get("waist") or f.female
        zc = f.neck - 0.30 * (f.neck - f.crotch)
        wide, back = max(rx, hx), max(y1 - y0, h1 - h0) / 2
        cy, ch = (y0 + y1) / 2, (h0 + h1) / 2
        top = (zc, cx * 0.90, (c1 - c0) / 2 * 0.90, (c0 + c1) / 2)
        mid = (f.waist, (rx * 0.98 if fitted else max(rx, cx * 0.97)) + 0.6 * t, (y1 - y0) / 2 * (0.98 if fitted else 1.02) + 0.6 * t, cy)
        levels = [top, mid]
        if fl < 1.5 and zh < f.crotch + 0.1 * u:
            levels.append((f.crotch + 0.20 * u, wide * (1 + 0.3 * (fl - 1)) + t, back * 1.02 + t, ch))
        levels.append((zh - 0.02 * u, wide * fl + t, back * (fl + 0.03) + t, ch * 0.8))
        s = s.join(flare(levels, folds, amp), 0.04 * u)
        if getattr(f, "under", None) is not None:                        # always outside whatever is worn below
            s = s.join(cut_plane(f.under.grow(0.016 * u), (0, 0, f.waist + 0.10 * u), (0, 0, 1)), 0.05 * u)
    sl = d["sleeve"]
    ends = []
    if sl > 0:
        r = f.ra * 1.05 + t * 0.9
        r2 = f.ra * (0.92 if not d.get("cuffs") else 1.02) + t * 1.15
        arm = round_cone(f.shoulder - v3(0.03 * u, 0, -0.01 * u), f.elbow, r * 1.03, r2)
        if sl > 1:
            arm = arm.join(round_cone(f.elbow, f.wrist, r2, f.ra * 0.74 + t * (1.2 if not d.get("cuffs") else 1.5)), 0.03 * u)
        p = f.shoulder + (f.elbow - f.shoulder) * sl if sl <= 1 else f.elbow + (f.wrist - f.elbow) * (sl - 1)
        n = f.up_dir if sl <= 1 else f.fo_dir
        arm = cut_plane(arm, p, n, 0.014 * u)
        if d.get("cuffs"):
            arm = arm.join(slab(round_cone(f.elbow, f.wrist, r2, f.ra * 0.74 + t * 0.9), p - n * 0.045 * u, n, 0.045 * u), 0.012 * u)
        else:
            arm = arm.join(slab(arm.grow(0.010 * u), p - n * 0.020 * u, n, 0.020 * u), 0.006 * u)
        inner = round_cone(f.shoulder, f.elbow, f.ra * 1.02, f.ra * 0.86).join(round_cone(f.elbow, f.wrist, f.ra * 0.86, f.ra * 0.70)).grow(min(0.35 * t, 0.03 * f.ra + 0.9 * t - 0.021 * u))
        arm = hollow(arm, inner, p, n, 0.10 * u)
        s = s.join(both(arm), 0.045 * u)
        ends.append((p, n))
    low = d["collar"] == "low"
    edge = neckline(s, (0, 0.02 * u, f.neck), f.neck_r * (1.16 if not low else 1.34), u, 0.10 if not low else 0.30 if f.kind == "person" else 0.55)
    hole = round_cone((0, 0.02 * u, f.neck - 0.10 * u), (0, 0.0, f.neck + 0.6 * u), f.neck_r * 1.10, f.neck_r * 1.5)
    if f.kind == "person" and not low:
        nape = (0.060 if d["collar"] == "band" else 0.016) * u               # higher behind, up to where a standing collar begins
        cone, deep = hole, lambda y: f.neck - 0.030 * u + nape * smoothstep(0.0, 0.11 * u, y) - 0.30 * u * smoothstep(0.075 * u, -0.055 * u, y)
        hole = Shape(lambda P: np.maximum(cone(P), (deep(P[:, 1]) - P[:, 2]) * 0.55), cone.lo, cone.hi)
    if low:
        hole = round_cone((0, -0.02 * u, f.neck - 0.10 * u), (0, -0.10 * u, f.neck + 0.6 * u), f.neck_r * 1.42, f.neck_r * 1.9)
        if f.kind == "person":
            a, b, y0 = f.neck_r * 1.72, f.neck_r * 1.55, -0.015 * u
            floor = lambda y: f.neck - 0.035 * u - 0.415 * u * smoothstep(0.075 * u, -0.055 * u, y)      # deep in front, a level edge behind
            hole = Shape(lambda P: np.maximum((np.hypot(P[:, 0] / a, (P[:, 1] - y0) / b) - 1) * b, (floor(P[:, 1]) - P[:, 2]) * 0.45), (-a, y0 - b, f.neck - 0.45 * u), (a, y0 + b, f.neck + 0.8 * u))
    whole = s
    s = s.cut(hole, 0.012 * u)
    s = cut_plane(s, (0, 0, zh), (0, 0, -1), 0.014 * u)
    if d["hem"] > 0.5:
        s = s.join(slab(s.grow(0.007 * u), (0, 0, zh + 0.022 * u), (0, 0, 1), 0.022 * u), 0.006 * u)
        inside = flare(shrink([(q[0] - (0.1 * u if i == len(levels) - 1 else 0), *q[1:]) for i, q in enumerate(levels)], 0.93), folds, amp)
        s = hollow(s, inside, (0, 0, zh), (0, 0, -1), max(0.10 * u, 0.85 * (f.crotch - zh)))
    if d.get("slit"):                                                    # side slits of a kurta
        top = f.crotch - 0.12 * u
        s = s.cut(both(Shape(lambda P: np.maximum(np.maximum(np.abs(P[:, 1]) - 0.012 * u - 0.10 * np.clip(top - P[:, 2], 0, None), P[:, 2] - top), 0.05 * u - P[:, 0]), (0.05 * u, -0.2 * u, zh - 0.05), (2 * u, 0.2 * u, top))), 0.004 * u)
    collar = loop(edge, 0.021 * u)
    if f.kind == "person":
        half, thick = (0.026 if d["collar"] != "low" else 0.020) * u, 0.011 * u
        collar = Shape(lambda P: smax(smax(whole(P) - thick, -whole(P) - 0.9 * thick, 0.012 * u), np.abs(hole(P) - 0.35 * half) - half, 0.016 * u), whole.lo - 0.03 * u, whole.hi + 0.03 * u)
    if d["collar"] != "hood":
        s = s.join(collar, 0.006 * u)
    if d["collar"] == "band":
        s = s.join(slab(round_cone((0, 0.03 * u, f.neck - 0.1 * u), (0, 0.02 * u, f.neck + 0.2 * u), f.neck_r * 1.24, f.neck_r * 1.18), (0, 0.02 * u, f.neck + 0.035 * u), (0, -0.26, 1), 0.050 * u).cut(round_cone((0, 0.03 * u, f.neck - 0.2 * u), (0, 0.02 * u, f.neck + 0.4 * u), f.neck_r * 1.12, f.neck_r * 1.08), 0.006 * u), 0.010 * u)
    if d["collar"] == "hood":
        s = s.join(ellipsoid((0, 0.20 * u, f.neck + 0.00 * u), v3(0.30, 0.17, 0.12) * u, (-24, 0, 0)), 0.06 * u).join(ring((0, 0.03 * u, f.neck + 0.015 * u), (0, -0.40, 1), f.neck_r * 1.45, 0.048 * u), 0.03 * u)
    mat = fabric(f, "top", d)
    f.top_shape = s
    placket = d.get("buttons") and d["collar"] != "hood"

    def trim(V):
        """How far inside a border a point lies (above 0 = border colour)."""
        k = np.full(len(V), -1.0)
        A = V.astype(float).copy()
        A[:, 0] = np.abs(A[:, 0])
        for p, n in ends:
            w = (0.085 if d.get("cuffs") else 0.042) * u
            k = np.maximum(k, np.minimum((A - p) @ n + w, cloth_space(f, V, (p, n))["seam"]))
        if d["hem"] > 0.5:
            k = np.maximum(k, zh + d.get("border", 0.045) * u - V[:, 2])
        if d["collar"] != "hood":
            if f.kind == "person":                                       # measured along the cloth only, so folds do not fray its edge
                k = np.maximum(k, half + 0.003 * u - np.abs(hole(V.astype(F32)) - 0.35 * half))
            else:
                k = np.maximum(k, 0.012 * u - collar(V.astype(F32)))
        if d["collar"] == "band":
            k = np.maximum(k, np.minimum(f.neck_r * 1.30 - np.hypot(V[:, 0], V[:, 1] - 0.02 * u), V[:, 2] - f.neck + 0.02 * u))
            if placket:
                k = np.maximum(k, np.minimum(np.minimum(0.030 * u - np.abs(V[:, 0]), -V[:, 1]), V[:, 2] - f.waist - 0.05 * u))
        return k
    W = lambda V: trunk_weights(f, V, sl or None, zh if d["hem"] > 1.3 else None)
    garment(f, "top", s, 0.0165 * u, mat, W, trim, sleeve=ends[0] if ends else None, wrinkle=0.0055 * d.get("crease", 1.0))
    if d["collar"] == "shirt":
        flaps(f, d, mat)
    if d.get("open"):                                                    # an open jacket: the shirt underneath shows in front
        w = d["open"] * u
        hole = lambda P: np.maximum(np.abs(P[:, 0]) - w * (0.75 + 0.35 * np.clip((P[:, 2] - zh) / (f.neck - zh), 0, 1)), np.maximum(P[:, 1], np.maximum(zh + 0.01 * u - P[:, 2], P[:, 2] - f.neck + 0.02 * u)))
        patch(f, "inner", s, hole, d.get("inner", "#f4f4f0"), 0.015, W)
        rim = lambda P: np.maximum(np.abs(np.abs(P[:, 0]) - w * (0.75 + 0.35 * np.clip((P[:, 2] - zh) / (f.neck - zh), 0, 1))) - 0.0075 * u, np.maximum(P[:, 1], np.maximum(zh + 0.004 * u - P[:, 2], P[:, 2] - f.neck + 0.01 * u)))
        patch(f, "zip", s, rim, d.get("zip", "#c9ced6"), 0.022, W, voxel=0.0060)
    if placket:
        n = int(d["buttons"])
        zs = np.linspace(f.neck - 0.13 * u, (zh if n > 3 else f.waist) + 0.12 * u, n)
        m = materials.plain("Buttons", hex_or(d.get("button_colour", "#f3ead6")), 0.35)
        VV, QQ, c = [], [], 0
        for z in zs:
            y = girth(s, z, u)[1]
            V, Q = polygonize(ellipsoid((0, y - 0.002 * u, z), v3(0.020, 0.009, 0.020) * u), 0.0055 * u)
            VV.append(V)
            QQ.append(Q + c)
            c += len(V)
        f.solid("buttons", np.concatenate(VV), np.concatenate(QQ), m, trunk_weights(f, np.concatenate(VV)))


def patch(f, tag, shape, region, colour, lift=0.012, weights=None, glow=0.0, voxel=0.0105):
    """A second layer on a garment (or on the body) wherever `region` is below zero: stripes, emblems, shirt fronts."""
    u = f.u
    g = shape.grow(lift * u)

    def fn(P):
        a, b = np.maximum(g(P), -shape.grow(-0.02 * u)(P)), region(P) * 0.8
        k = 0.010 * u
        h = np.maximum(k - np.abs(a - b), 0) / k
        return np.maximum(a, b) + h * h * k * 0.25                        # a rounded edge: no saw teeth
    s = Shape(fn, g.lo, g.hi)
    V, Q = polygonize(s, voxel * u)
    if len(V) == 0:
        return None
    if getattr(f, "drape", None) and f.drape[2]:
        from .sdf import gradient
        V, _ = crease(f, V, gradient(shape, V, 2e-3), *f.drape)
    from .creatures import glow_material
    m = glow_material("Panel", glow) if glow else materials.painted("ZipMetal", 0.32, 0.0, 0.0, metal=0.85) if tag == "zip" else materials.painted("PanelCloth", 0.80, 0.0, 0.10, 330)
    return f.solid(tag, V, Q, m, weights(V) if weights else trunk_weights(f, V), colour=np.array(hex_or(colour), F32))


def hex_or(c):
    return core.hex_lin(c) if isinstance(c, str) else c


def flaps(f, d, mat):
    """The two points of a shirt collar."""
    u, R = f.u, f.neck_r
    s = rounded_box((R * 0.62, -R * 0.98, f.neck + 0.000 * u), v3(0.078, 0.010, 0.040) * u, 0.008 * u, (-38, 16, 34))
    s = s.join(slab(round_cone((0, 0.02 * u, f.neck - 0.1 * u), (0, 0.02 * u, f.neck + 0.3 * u), R * 1.33, R * 1.20), (0, 0.02 * u, f.neck + 0.025 * u), (0, -0.30, 1), 0.042 * u).cut(round_cone((0, 0.02 * u, f.neck - 0.2 * u), (0, 0.02 * u, f.neck + 0.4 * u), R * 1.20, R * 1.10), 0.004 * u), 0.012 * u)
    s = s.cut(rounded_box((0, -R * 1.5, f.neck), v3(0.022, 0.12, 0.14) * u, 0.01 * u), 0.004 * u)
    W = lambda V: {"spine": np.ones(len(V))}
    garment(f, "collar", both(s), 0.0085 * u, mat, W, lambda V: np.ones(len(V)), wrinkle=0)


def trousers(f, d, tucked):
    u, t = f.u, 0.026 * f.u * d["loose"]
    zh = level(f, d["length"])
    if d.get("boots"):
        d, zh = d | dict(cuffs=False, gather=False), max(zh, 0.34 * u)
    s = cut_plane(f.trunk().grow(0.020 * u + 0.3 * t), (0, 0, f.waist + (0.02 if tucked else 0.10) * u), (0, 0, 1))
    leg = f.leg_shape(grow=t)
    bag = d.get("gather")
    if bag:                                                               # wide legs, gathered at the ankle
        leg = leg.join(ellipsoid((f.knee + f.foot) / 2 + v3(0.1 * f.rl, 0, 0.02 * u), v3(1.35, 1.35, 2.2) * f.rl), 0.08 * u)
    leg = cut_plane(leg, (0, 0, zh), (0, 0, -1), 0.014 * u)
    edge = leg.grow(0.010 * u) if not d.get("cuffs") else leg.grow(0.016 * u)
    leg = leg.join(slab(edge, (0, 0, zh + (0.025 if not d.get("cuffs") else 0.045) * u), (0, 0, 1), (0.025 if not d.get("cuffs") else 0.045) * u), 0.006 * u)
    leg = hollow(leg, f.leg_shape(grow=0.4 * t), (0, 0, zh), (0, 0, -1), 0.09 * u)
    s = s.join(both(leg), 0.030 * u)

    def W(V):
        A = V.astype(float).copy()
        A[:, 0] = np.abs(A[:, 0])
        w = f.leg_weights(A)
        side = smoothstep(-0.045 * u, 0.045 * u, V[:, 0])
        out = {"hips": w["hips"]}
        for n in ("leg", "shin"):
            out[n + ".L"], out[n + ".R"] = w[n + ".*"] * side, w[n + ".*"] * (1 - side)
        return out
    f.under = s
    garment(f, "bottom", s, 0.0175 * u, fabric(f, "bottom", d, "#2b4a8f"), W, lambda V: zh + (0.052 if not d.get("cuffs") else 0.092) * u - V[:, 2], legs=True, wrinkle=0.0055 * d.get("crease", 1.0))


def skirt(f, d, tucked):
    u, t = f.u, 0.030 * f.u
    zh, trunk = level(f, d["skirt"]), f.trunk()
    rx, y0, y1 = girth(trunk, f.waist, u)
    hx, h0, h1 = girth(trunk, f.crotch + 0.20 * u, u)
    ry, cy, hy, ch = (y1 - y0) / 2, (y0 + y1) / 2, (h1 - h0) / 2, (h0 + h1) / 2
    n, amp = d["folds"], 0.075 if d["folds"] > 6 else 0.045
    fl = d["flare"]
    levels = [(f.waist + 0.06 * u, rx * 0.95, ry * 0.95, cy), (f.crotch + 0.18 * u, hx * (1 + 0.12 * (fl - 1)) + t, hy * (1 + 0.12 * (fl - 1)) + t, ch), (zh - 0.02 * u, hx * fl + t, hy * (fl + 0.05) + t, ch)]
    s = cut_plane(trunk.grow(t), (0, 0, f.waist + 0.05 * u), (0, 0, 1)).join(flare(levels, n, amp), 0.04 * u)
    s = cut_plane(s, (0, 0, zh), (0, 0, -1))
    s = s.join(slab(s.grow(0.008 * u), (0, 0, zh + 0.025 * u), (0, 0, 1), 0.025 * u), 0.006 * u)
    s = s.join(ring((0, cy, f.waist + 0.03 * u), (0, 0, 1), rx + t, 0.020 * u, (ry + t) / (rx + t)), 0.012 * u)
    inside = shrink(levels, 0.93)
    inside[-1] = (inside[-1][0] - 0.1 * u, *inside[-1][1:])
    s = hollow(s, flare(inside, n, amp), (0, 0, zh), (0, 0, -1), 0.9 * (f.crotch - zh))
    f.under = s
    border = d.get("border", 0.16 if d.get("kind") == "saree" else 0.05) * u
    garment(f, "bottom", s, 0.0175 * u, fabric(f, "bottom", d, "#d24a7a"), lambda V: trunk_weights(f, V, None, zh), lambda V: zh + border - V[:, 2])


def spline(P, n):
    """n points on a smooth curve through P (Catmull-Rom)."""
    P = np.asarray(P, float)
    P = np.concatenate([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
    s = np.linspace(0, len(P) - 3 - 1e-9, n)
    i, t = s.astype(int), (s % 1)[:, None]
    a, b, c, d = P[i], P[i + 1], P[i + 2], P[i + 3]
    return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)


def limit_side(shape, f):
    """The shirt without its sleeves below the shoulder."""
    p, n = f.shoulder + f.up_dir * 0.10 * f.u, f.up_dir
    g = shape.fn
    return Shape(lambda P: smax(g(P), np.where(P[:, 0] > 0, (P - p) @ n, (P * [-1, 1, 1] - p) @ n), 0.02 * f.u), shape.lo, shape.hi)


def anchal(f, d):
    """The free end of a saree: from the right hip across the chest, over the left shoulder and down the back."""
    u, sw = f.u, f.sw
    top = cut_plane(round_cone(f.shoulder, f.elbow, f.ra * 1.35, f.ra * 1.2), f.shoulder + f.up_dir * 0.12 * u, f.up_dir)
    hug = f.trunk().join(top, 0.05 * u).grow(0.045 * u)
    if getattr(f, "top_shape", None) is not None:
        hug = hug.join(limit_side(f.top_shape.grow(0.016 * u), f), 0.05 * u)
    zt, zw = f.neck, f.waist
    path = [(-0.98 * sw, 0.10 * u, zw - 0.10 * u), (-0.55 * sw, -0.75 * sw, zw + 0.04 * u), (0.02 * sw, -0.9 * sw, zw + 0.45 * (zt - zw)), (0.42 * sw, -0.7 * sw, zt - 0.17 * u),
            (0.60 * sw, -0.05 * u, zt + 0.08 * u), (0.56 * sw, 0.52 * sw, zt - 0.15 * u), (0.46 * sw, 0.74 * sw, zw + 0.10 * u), (0.40 * sw, 0.86 * sw, f.crotch + 0.10 * u), (0.37 * sw, 0.96 * sw, f.knee[2] + 0.12 * u)]
    V, Q, C_, s, w, wide = ribbon(f, hug, path, np.interp(np.linspace(0, 1, 110), [0, 0.18, 0.36, 0.52, 0.66, 1], [0.50, 0.80, 0.86, 0.50, 0.62, 0.80]) * sw, 0.80)
    n, m = len(s), len(w)
    o = f.solid("anchal", V, Q, fabric(f, "bottom", d), trunk_weights(f, V, None, level(f, d["skirt"])))
    a = np.tile(np.tile(w, n) * np.repeat(wide, m) * 0.5 / sw, 2)
    ln = np.linalg.norm(np.diff(C_, axis=0), axis=1).sum()
    set_cloth(o, dict(cloth=np.stack([np.sin(a), -np.cos(a), np.tile(np.repeat(s * ln, m), 2)], -1), girth=np.full(len(V), sw)),
              np.tile(np.maximum((np.abs(np.tile(w, n)) - 0.84) * 0.4 * sw, (np.repeat(s, m) - 0.93) * ln), 2))


def ribbon(f, hug, path, wide, lie=1.0, m=34, pleats=0.011, thick=0.0045, even=False):
    """A length of cloth laid along a path on the solid `hug`; after the share `lie` of its way it hangs free. even: its middle line is drawn smooth again,
    for short ends that would crumple in the folds of a shirt."""
    from .sdf import gradient
    u, n = f.u, len(wide)
    C_ = spline(path, n)
    s = np.linspace(0, 1, n)
    for _ in range(6):                                                    # lay the middle line on the body
        q = C_.astype(F32)
        dist = hug(q)
        on = np.where(s <= lie, 1.0, 0.0)
        C_ = C_ - gradient(hug, q, 2e-3) * np.where(dist < 0, dist, dist * on)[:, None]
        if not even:
            continue
        for _ in range(10):
            C_[1:-1] = 0.5 * C_[1:-1] + 0.25 * (C_[:-2] + C_[2:])
        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C_, axis=0), axis=1))])
        C_ = np.stack([np.interp(np.linspace(0, way[-1], n), way, C_[:, k]) for k in range(3)], -1)
    T = unit(np.gradient(C_, axis=0))
    N = unit(gradient(hug, C_.astype(F32), 2e-3) * [1, 1, 1])
    S = unit(np.cross(T, N))
    w = np.linspace(-1, 1, m)
    G = C_[:, None] + S[:, None] * (w[None, :, None] * wide[:, None, None] * 0.5)
    flat = G.reshape(-1, 3).astype(F32)
    on = np.repeat(np.where(s <= lie, 1.0, 0.0), m)
    for step in range(12):
        dist = hug(flat)
        flat = flat - gradient(hug, flat, 2e-3) * np.where(dist < 0, dist, dist * on)[:, None]
        if step < 11:
            G = flat.reshape(n, m, 3)
            G[1:-1] = 0.5 * G[1:-1] + 0.25 * (G[:-2] + G[2:])
            G[:, 1:-1] = 0.5 * G[:, 1:-1] + 0.25 * (G[:, :-2] + G[:, 2:])
            flat = G.reshape(-1, 3)
    G = flat.reshape(n, m, 3)
    nn = np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1)).reshape(-1, 3)
    nn = unit(nn * np.sign(np.einsum("ij,ij->i", nn, gradient(hug, flat, 2e-3)))[:, None])
    H = nn.reshape(n, m, 3)
    for _ in range(4):
        H[1:-1] = 0.5 * H[1:-1] + 0.25 * (H[:-2] + H[2:])
        H[:, 1:-1] = 0.5 * H[:, 1:-1] + 0.25 * (H[:, :-2] + H[:, 2:])
    nn = unit(H.reshape(-1, 3))
    pleat = np.cos(np.tile(w, n) * 9.5 + 0.8) * pleats * u * np.repeat(np.interp(s, [0, 0.2, 0.5, 1], [0.5, 0.8, 1.6, 1.3]), m)
    flat = flat + nn * (pleat + 0.012 * u)[:, None]
    th = thick * u
    V = np.concatenate([flat + nn * th, flat - nn * th]).astype(F32)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    q = np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1], -1).reshape(-1, 4)
    k = n * m
    rim = np.concatenate([np.arange(m), np.arange(1, n) * m + m - 1, (n - 1) * m + np.arange(m - 2, -1, -1), np.arange(n - 2, 0, -1) * m])
    r2 = np.roll(rim, -1)
    Q = np.concatenate([q, q[:, ::-1] + k, np.stack([rim, r2, r2 + k, rim + k], -1)]).astype(np.int32)
    return V, Q, C_, s, w, wide


def shoes(f, d):
    u = f.u
    fx, a = f.foot_x, f.foot
    kind = d.get("kind", "sneakers")
    c = lambda h: np.array(core.hex_lin(h), F32)
    main, sole, extra = c(d.get("colour", "#f4f4f0")), c(d.get("sole", "#f6f3ea")), c(d.get("colour2", "#ffffff"))
    turn = lambda P: P
    foot = ellipsoid((fx + 0.012 * u, -0.115 * u, 0.075 * u), v3(0.112, 0.235, 0.085) * u, (0, 0, 5))
    foot = foot.join(ellipsoid((fx, 0.055 * u, 0.080 * u), v3(0.086, 0.100, 0.090) * u), 0.05 * u)
    ank = f.rl * 0.60
    if kind in ("bare", "sandals"):
        s = foot.grow(-0.012 * u).join(round_cone(a, (fx, 0.03 * u, 0.09 * u), ank * 0.92, ank * 0.95), 0.06 * u)
        for i, x in enumerate((-0.058, -0.022, 0.012, 0.043, 0.070)):
            s = s.join(ellipsoid((fx + (x + 0.012) * u, (-0.325 + 0.018 * i + 0.012 * (i == 0)) * u, 0.034 * u), v3(0.026 if i == 0 else 0.019, 0.045, 0.027) * u), 0.012 * u)
        s = cut_plane(s, (0, 0, 0.020 * u if kind == "sandals" else 0), (0, 0, -1))
        for side in "LR":
            f.mesh("foot", s, 0.0125 * u, f.skin_mat, bone="foot.*", colour=f.skin, side=side)
        if kind == "sandals":
            so = cut_plane(cut_plane(ellipsoid((fx + 0.010 * u, -0.110 * u, 0.0), v3(0.120, 0.262, 0.30) * u, (0, 0, 5)).join(ellipsoid((fx, 0.075 * u, 0.0), v3(0.092, 0.110, 0.30) * u), 0.04 * u), (0, 0, 0.034 * u), (0, 0, 1)), (0, 0, 0.0), (0, 0, -1))
            strap = foot.grow(0.008 * u).cut(foot.grow(-0.02 * u))
            st = slab(strap, (fx, -0.16 * u, 0.05 * u), (0, 1, 0.25), 0.032 * u).join(slab(round_cone(a, (fx, 0.03 * u, 0.09 * u), ank * 1.04, ank * 1.06), (fx, 0.05 * u, 0.135 * u), (0, -0.35, 1), 0.018 * u))
            s = cut_plane(so.join(st, 0.004 * u), (0, 0, 0), (0, 0, -1))
            for side in "LR":
                f.mesh("sandal", s, 0.0095 * u, materials.painted("ShoeLeather", 0.45, 0.15), bone="foot.*", colour=main, side=side)
        return
    hi = dict(boots=0.42, sneakers=0.185, shoes=0.165).get(kind, 0.185) * u
    r_top = ank * 1.22
    if kind == "boots" and f.kind == "person":                            # wide enough for the leg that goes in
        t = 0.026 * u * ((getattr(f, "outfit_bottom", None) or {}).get("loose", 0.4))
        q = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        P = np.stack([fx + 0 * q, 0.035 * u + 0 * q, hi + 0 * q], -1).astype(F32)
        D, leg = np.stack([np.cos(q), np.sin(q), 0 * q], -1).astype(F32), f.leg_shape(grow=t)
        r = np.zeros(24, F32)
        for _ in range(40):
            r -= leg(P + D * r[:, None]) * 0.9
        r_top = max(r_top, float(r.max()) + 0.020 * u)
    s = foot.join(round_cone((fx, 0.035 * u, hi), (fx, 0.035 * u, 0.08 * u), r_top, ank * 1.15), 0.055 * u)
    s = cut_plane(s, (0, 0.0, hi), (0, -0.25, 1))
    s = s.join(ring((fx, 0.035 * u, hi - 0.008 * u), (0, -0.25, 1), r_top - ank * 0.06, 0.016 * u), 0.008 * u)
    base = Shape(lambda P: np.maximum(foot.grow(0.014 * u)(np.concatenate([P[:, :2], np.maximum(P[:, 2:], 0.06 * u)], 1)), np.maximum(P[:, 2] - 0.044 * u, -P[:, 2])) - 0.0, foot.lo - 0.03 * u, foot.hi + 0.03 * u)
    s = cut_plane(s.join(base, 0.006 * u), (0, 0, 0), (0, 0, -1))
    if kind == "sneakers":
        for i in range(3):
            y = (-0.115 + 0.052 * i) * u
            z = -girth_z(foot, fx, y)
            s = s.join(capsule((fx - 0.042 * u, y, z + 0.002 * u), (fx + 0.050 * u, y, z + 0.000 * u), 0.0115 * u), 0.004 * u)

    def paint(V):
        k = smoothstep(0.050 * u, 0.046 * u, V[:, 2])[:, None]
        col = main * (1 - k) + sole * k
        if kind == "sneakers":
            lace = np.zeros(len(V))
            for i in range(3):
                y = (-0.115 + 0.052 * i) * u
                lace = np.maximum(lace, (np.abs(V[:, 1] - y) < 0.0125 * u) * (np.abs(V[:, 0] - fx - 0.004 * u) < 0.062 * u) * (V[:, 2] > -girth_z(foot, fx, y) - 0.004 * u))
            cap = smoothstep(-0.255 * u, -0.262 * u, V[:, 1]) * (V[:, 2] > 0.05 * u) * bool("colour2" in d)
            col = col * (1 - np.maximum(lace, cap)[:, None]) + extra * np.maximum(lace, cap)[:, None]
        return col
    for side in "LR":
        f.mesh("shoe", s, 0.0095 * u if f.kind == "person" else 0.0105 * u, materials.painted("ShoeLeather", 0.45, 0.15) if f.kind != "person" else materials.painted("ShoeCloth", 0.60, 0.04, 0.22, 240), bone="foot.*", colour=paint, side=side)


def girth_z(shape, x, y):
    """Minus the height of the top of a shape at (x, y)."""
    P = np.array([[x, y, 1.0]], F32)
    for _ in range(60):
        d = float(shape(P)[0])
        P[0, 2] -= d
        if d < 1e-4:
            break
    return -float(P[0, 2])


# ---------------------------------------------------------------- extras

def extras(f):
    for w in f.spec.get("wear", []):
        w = dict(kind=w) if isinstance(w, str) else dict(w)
        fn = WEAR.get(w["kind"])
        if fn is None:
            raise SystemExit(f"Unknown thing to wear: {w['kind']}. There is: {', '.join(sorted(WEAR))}")
        fn(f, w)


def glasses(f, w):
    u, e = f.u, f.eye
    m = materials.painted("Frames", 0.25, 0.4)
    c = np.array(core.hex_lin(w.get("colour", "#1a1a1e")), F32)
    R, n = f.eye_r * 1.30, unit(v3(0.16, -1, 0))
    x0, z0 = e[0] * 1.03, e[2] - 0.01 * u
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    px, pz = x0 + R * np.cos(a) * -n[1], z0 + R * np.sin(a)
    y = e[1] - f.eye_r * 1.18
    if hasattr(f, "fronts"):                                              # clear of brows, cheeks and nose
        need = f.fronts(px, pz, f.outside) - 0.020 * u - (px - x0) * n[0]
        y = float(np.clip(min(y, need.min()), e[1] - 1.75 * f.eye_r, None))
    o = v3(x0, y, z0)
    s = both(ring(o, n, R, 0.0125 * u))
    s = s.join(capsule((-x0 + R * 0.95, y + 0.010 * u, z0 + 0.03 * u), (x0 - R * 0.95, y + 0.010 * u, z0 + 0.03 * u), 0.011 * u))
    s = s.join(both(capsule(o + v3(R * 0.98, 0.16 * R, 0.03 * u), (f.side(0.03 * u, z0) + 0.012 * u if hasattr(f, "side") else 0.45 * u, 0.05 * u, z0 + 0.03 * u), 0.010 * u)))
    f.mesh("glasses", s, 0.0075 * u, m, bone="head", colour=c)
    rr, aa = np.meshgrid(np.linspace(0, 1, 9)[1:], np.linspace(0, 2 * np.pi, 48, endpoint=False), indexing="ij")
    side = unit(np.cross(v3(0, 0, 1), n))
    P = o + (np.cos(aa) * rr)[..., None] * R * side + (np.sin(aa) * rr)[..., None] * R * v3(0, 0, 1) + (0.10 * R * (1 - rr ** 2))[..., None] * n
    V = np.concatenate([P.reshape(-1, 3), (o + 0.10 * R * n)[None]]).astype(F32)
    i, j = np.meshgrid(np.arange(7), np.arange(48), indexing="ij")
    Q = np.stack([i * 48 + j, i * 48 + (j + 1) % 48, (i + 1) * 48 + (j + 1) % 48, (i + 1) * 48 + j], -1).reshape(-1, 4)
    k = np.arange(24) * 2
    Q = np.concatenate([Q, np.stack([np.full(24, len(V) - 1), k, k + 1, (k + 2) % 48], -1)]).astype(np.int32)
    V, Q = np.concatenate([V, V * [-1, 1, 1]]).astype(F32), np.concatenate([Q, Q[:, ::-1] + len(V)]).astype(np.int32)
    o = f.solid("lenses", V, Q, materials.glass("Lens", clear=0.022), bone="head")
    o.visible_shadow = False


def bindi(f, w):
    u = f.u
    z = f.eye_z + 0.16 * u
    f.mesh("bindi", ellipsoid((0, f.front(0, z, f.outside), z), v3(0.020, 0.007, 0.020) * u), 0.004 * u, materials.plain("Bindi", core.hex_lin(w.get("colour", "#b3122a")), 0.4), bone="head")


def bangles(f, w):
    u = f.u
    d, W = f.fo_dir, f.wrist
    s = ring(W - d * 0.050 * u, d, f.ra * 0.74, 0.0095 * u).join(ring(W - d * 0.085 * u, d, f.ra * 0.77, 0.0095 * u))
    for side in "LR":
        f.mesh("bangles", s, 0.0060 * u, materials.metal("Gold", w.get("colour", "#e0ab3d")), bone="fore.*", side=side)


def head_cover(f, th, z0, tilt=0.0, k=0.02):
    """A cap over the skull: everything above a plane through height z0 (in head units from the centre)."""
    u, hc = f.u, f.hc
    top = f.head.grow(th * u + f.spec.get("_hair", 0.05) * u)
    return cut_plane(top, hc + v3(0, 0, z0 * u), (0, tilt, -1))


def topi(f, w):
    """Prayer cap."""
    u, hc = f.u, f.hc
    s = head_cover(f, 0.015, 0.24, 0.12)
    s = s.join(slab(s.grow(0.012 * u), hc + v3(0, 0, 0.29 * u), (0, 0.12, -1), 0.05 * u), 0.006 * u)
    c = np.array(core.hex_lin(w.get("colour", "#f7f4ea")), F32)
    f.mesh("topi", s, 0.013 * u, materials.painted("CapCloth", 0.8, 0, 0.4, 260), bone="head", colour=c)


def cap(f, w):
    """Baseball cap; turn=180 wears it backwards."""
    u, hc = f.u, f.hc
    s = head_cover(f, 0.020, 0.20, 0.05)
    y = f.front(0, hc[2] + 0.22 * u, f.head)
    b = ellipsoid((0, y - 0.10 * u, hc[2] + 0.215 * u), v3(0.30, 0.26, 0.022) * u, (-9, 0, 0))
    s = s.join(b, 0.03 * u).join(ellipsoid((0, 0.03 * u, hc[2] + 0.56 * u), v3(0.03, 0.03, 0.018) * u), 0.01 * u)
    c, c2 = (np.array(core.hex_lin(w.get(k, d)), F32) for k, d in (("colour", "#d8342b"), ("colour2", "#f6f0e2")))

    def paint(V):
        brim = smoothstep(0.02 * u, -0.02 * u, b(V.astype(F32)) - 0.012 * u)[:, None]
        return c * (1 - brim) + c2 * brim
    if w.get("turn"):
        g = s.fn
        s = Shape(lambda P: g(P * np.array([-1, -1, 1], F32) + np.array([0, 2 * 0.03 * u, 0], F32)), s.lo * [1, 1, 1] - [0.1, 0.1, 0], s.hi + [0.1, 0.6 * u, 0])
    f.mesh("cap", s, 0.013 * u, materials.painted("CapCloth", 0.8, 0, 0.4, 260), bone="head", colour=paint)


def strawhat(f, w):
    u, hc = f.u, f.hc
    s = head_cover(f, 0.05, 0.22, 0.10)
    brim = Shape(lambda P: np.maximum(np.hypot(P[:, 0], P[:, 1] - 0.02 * u) - 0.78 * u, np.abs(P[:, 2] - hc[2] - 0.235 * u + 0.10 * np.hypot(P[:, 0], P[:, 1]) ** 2 / u) - 0.012 * u), (-0.8 * u, -0.8 * u, hc[2] + 0.05 * u), (0.8 * u, 0.85 * u, hc[2] + 0.3 * u))
    s = s.join(brim, 0.03 * u)
    c, band = np.array(core.hex_lin(w.get("colour", "#d9b06a")), F32), np.array(core.hex_lin(w.get("colour2", "#b3312a")), F32)

    def paint(V):
        k = (np.abs(V[:, 2] - hc[2] - 0.30 * u) < 0.035 * u) * (np.hypot(V[:, 0], V[:, 1]) < 0.60 * u)
        return np.where(k[:, None], band, c * (1 + 0.14 * noise3(V * [1, 1, 5], 60 / u * 0.36, 2))[:, None])
    f.mesh("strawhat", s, 0.014 * u, materials.painted("Straw", 0.85, 0, 0.6, 160), bone="head", colour=paint)


def beanie(f, w):
    u, hc = f.u, f.hc
    s = head_cover(f, 0.035, 0.13, 0.05)
    s = s.join(slab(s.grow(0.022 * u), hc + v3(0, 0, 0.20 * u), (0, 0.05, -1), 0.075 * u), 0.012 * u)
    pom = ellipsoid((0, 0.04 * u, hc[2] + 0.64 * u), v3(0.095, 0.095, 0.09) * u)
    rib = lambda P: np.cos(np.arctan2(P[:, 0], -P[:, 1]) * 46)
    s = s.bump(rib, 0.006 * u).join(pom.bump(lambda P: noise3(P, 40 / u * 0.36, 1), 0.02 * u), 0.01 * u)
    c, c2 = (np.array(core.hex_lin(w.get(k, d)), F32) for k, d in (("colour", "#2f7fb8"), ("colour2", "#f3efe4")))
    f.mesh("beanie", s, 0.0125 * u, materials.painted("Wool", 0.9, 0, 0.5, 240), bone="head", colour=lambda V: np.where((V[:, 2] > hc[2] + 0.555 * u)[:, None] | (V[:, 2] < hc[2] + 0.275 * u)[:, None], c2, c))


def nightcap_line(f, w):
    """The way of its long end: up out of the head, over, and down on one side (side=1 his left, -1 his right). up=0.1 puts the whole cap higher, for a long forehead."""
    k, h = w.get("side", 1), w.get("up", 0.0)
    return f.hc + np.array([(0, 0.04, 0.40 + h), (0.07 * k, 0.07, 0.78 + h), (0.33 * k, 0.09, 0.90 + h), (0.58 * k, 0.08, 0.66 + h), (0.66 * k, 0.05, 0.36 + h)]) * f.u


def nightcap(f, w):
    """A sleeping cap: a turned-up brim, stripes, and a long end with a bobble that falls over to one side and swings."""
    from .sdf import tube
    u, hc, up = f.u, f.hc, w.get("up", 0.0)
    P = nightcap_line(f, w)
    n = 72
    way = spline(P, n).astype(F32)
    far = 0.40 + up + np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]) / u

    thick = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, 5), [0.36, 0.25, 0.165, 0.110, 0.062]) * u

    def near(V):                                                          # the place on that way a point belongs to: measured against the thickness there, and softened, so that nothing swirls in the inner bend
        d = np.linalg.norm(np.asarray(V, F32)[:, None] - way[None], axis=2) / thick
        k = np.exp(-(d - d.min(1, keepdims=True)) / 0.10)
        return (k * np.arange(n)).sum(1) / k.sum(1)
    head = head_cover(f, 0.030, 0.17 + up, 0.05)
    loose = lambda V: smoothstep(0.03 * u, 0.13 * u, head(np.asarray(V, F32)))                                       # 0 where it sits on the head
    s = head.join(tube(list(way), thick, 0.02 * u), 0.10 * u)
    s = s.bump(lambda V: noise3(V * np.array([1, 1, 2.4], F32), 3.4 / u, 5), 0.020 * u)                               # soft folds
    c, c2 = (np.array(core.hex_lin(w.get(k, d)), F32) for k, d in (("colour", "#3f6fc4"), ("colour2", "#f4efe2")))
    m = knitted("KnittedWool")

    def hang(V):
        a = near(V) / (n - 1) * 4 * loose(V)
        k = [smoothstep(i + 0.6, i + 1.4, a) for i in range(3)] + [np.zeros(len(V))]
        return {"head": 1 - k[0], "nightcap1": k[0] - k[1], "nightcap2": k[1] - k[2], "nightcap3": k[2]}

    def along(V):                                                         # how far up the cap a point lies, counted in stripes
        i = near(V)
        q = smoothstep(0.02 * n, 0.20 * n, i)                             # level rings on the head, then round the long end
        return (np.interp(i, np.arange(n), far) * q + (V[:, 2] - hc[2]) / u * (1 - q)) / w.get("period", 0.30)

    def two(o):
        core.set_attr(o.data, "other", core.rgba(np.tile(c2, (len(o.data.vertices), 1)).astype(F32)), "FLOAT_COLOR")
    two(f.mesh("nightcap", s, 0.0130 * u, m, hang, colour=c, attrs=dict(count=along)))
    plain = lambda V: np.zeros(len(V), F32)
    brim = slab(head.grow(0.034 * u), hc + v3(0, 0, (0.235 + up) * u), (0, 0.05, -1), 0.070 * u).bump(lambda V: np.cos(np.arctan2(V[:, 0], -V[:, 1]) * 52), 0.005 * u)
    two(f.mesh("nightcap_brim", brim, 0.0120 * u, m, bone="head", colour=c2, attrs=dict(count=plain)))
    ball = ellipsoid(P[4] - v3(0, 0, 0.085 * u), v3(0.115, 0.115, 0.110) * u).bump(lambda V: noise3(V, 15 / u, 1), 0.030 * u)
    two(f.mesh("nightcap_ball", ball, 0.0115 * u, m, bone="nightcap3", colour=c2, attrs=dict(count=plain)))


def knitted(name):
    """Wool in two colours. Attributes: "skin" and "other" the colours, "count" goes up by one from stripe to stripe (the shader draws the border: a sharp line, not the saw teeth of the mesh)."""
    m, g = core.material(name)
    if g is None:
        return m
    p, h = g.attr("rest"), g.attr("count", "Fac")
    h = g.math("ADD", h, g.math("MULTIPLY", g.math("SUBTRACT", g.noise(26, 2, 0.5, p), 0.5), 0.05))
    k = g.range(g.math("ABSOLUTE", g.math("SUBTRACT", g.math("FRACT", h), 0.5)), 0.235, 0.265, smooth=True)
    fine, soft = g.noise(150, 3, 0.7, p), g.noise(9, 3, 0.6, p)
    c = g.mix(k, g.attr("other"), g.attr("skin"))
    c = g.vmath("SCALE", c, scale=g.range(g.math("ADD", g.math("MULTIPLY", fine, 0.6), g.math("MULTIPLY", soft, 0.4)), 0.32, 0.68, 0.74, 1.10))
    row = g.node("ShaderNodeTexWave", {"Vector": p, "Scale": 26.0, "Distortion": 1.6, "Detail": 2.0, "Detail Scale": 2.0}, bands_direction="Z").outputs[0]
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": 0.92, "Specular IOR Level": 0.15, "Sheen Weight": 0.35, "Sheen Roughness": 0.45, "Subsurface Weight": 0.06, "Subsurface Scale": 0.02,
                                            "Normal": g.bump(g.math("ADD", g.math("MULTIPLY", row, 0.7), fine), 0.55, 0.0045)})
    g.out(b)
    return m


def crown(f, w):
    u, hc = f.u, f.hc
    R = 0.33 * u
    z = hc[2] + 0.50 * u

    def fn(P):
        r, a = np.hypot(P[:, 0], P[:, 1] - 0.03 * u), np.arctan2(P[:, 0], -P[:, 1])
        tip = 0.10 * u + 0.12 * u * np.abs(((a / (2 * np.pi) * 7) % 1) - 0.5) * 2
        return np.maximum(np.abs(r - R - 0.10 * (P[:, 2] - z)) - 0.014 * u, np.maximum(z - P[:, 2], P[:, 2] - z - tip)) * 0.8
    f.mesh("crown", Shape(fn, (-0.45 * u, -0.42 * u, z), (0.45 * u, 0.48 * u, z + 0.24 * u)), 0.010 * u, materials.metal("Gold", w.get("colour", "#e0ab3d")), bone="head")


def scarf(f, w):
    """A wrap around the neck with one hanging end (gamcha: the red and white checked cloth of the countryside)."""
    u = f.u
    d = dict(colour="#b5262b", colour2="#f1e6cf", pattern="gamcha", period=0.17) | w if w["kind"] == "gamcha" else dict(colour="#e2a72e", pattern="stripes", colour2="#b5452b", period=0.3) | w
    s = ring((0, 0.005 * u, f.neck + 0.005 * u), (0, -0.42, 1), f.neck_r * 1.42, 0.058 * u).join(ring((0, 0.005 * u, f.neck + 0.050 * u), (0.12, -0.36, 1), f.neck_r * 1.30, 0.046 * u), 0.012 * u)
    y0, y1 = (girth(f.trunk(), z, u)[1] - 0.060 * u for z in (f.neck - 0.18 * u, f.waist + 0.1 * u))
    x = 0.12 * u
    knot = v3(x, girth(f.trunk(), f.neck - 0.1 * u, u)[1] - 0.05 * u, f.neck - 0.045 * u)
    s = s.join(ellipsoid(knot, v3(0.068, 0.052, 0.060) * u), 0.02 * u)
    if f.kind == "person":
        hug = f.trunk().grow(0.030 * u)
        if getattr(f, "top_shape", None) is not None:
            hug = hug.join(limit_side(f.top_shape.grow(0.010 * u), f), 0.03 * u)
        for i, (dx, zb) in enumerate(((-0.02, f.waist + 0.02 * u), (0.10, f.waist + 0.17 * u))):
            end = v3(x + dx * u, 0, zb)
            path = [knot + v3(0, 0.02 * u, 0.0), knot + v3(dx * 0.4 * u, -0.012 * u, -0.10 * u)] + [knot * (1 - t) + v3(end[0], knot[1], zb) * t for t in (0.45, 0.75, 1.0)]
            V, Q, C_, sv, w_, wide = ribbon(f, hug if i == 0 else hug.grow(0.016 * u), path, np.interp(np.linspace(0, 1, 60), [0, 0.15, 1], [0.05, 0.10, 0.135]) * u, 1.0, 18, 0.006, even=True)
            o = f.solid(f"scarf_tail{i + 1}", V, Q, fabric(f, "scarf", d), trunk_weights(f, V))
            n, m = len(sv), len(w_)
            a_ = np.tile(np.tile(w_, n) * np.repeat(wide, m) * 0.5 / (0.95 * f.sw), 2)
            ln = np.linalg.norm(np.diff(C_, axis=0), axis=1).sum()
            set_cloth(o, dict(cloth=np.stack([np.sin(a_), -np.cos(a_), np.tile(np.repeat(sv * ln, m), 2)], -1), girth=np.full(len(V), 0.95 * f.sw)))
    else:
      for dx, zb in ((0.02, f.waist + 0.02 * u), (0.12, f.waist + 0.16 * u)):
        a, b = knot + v3(dx * 0.3 * u, 0, -0.04 * u), v3(x + dx * u, y1 - 0.01 * u, zb)
        s = s.join(rounded_box((a + b) / 2, v3(0.062 * u, 0.012 * u, np.linalg.norm(b - a) / 2), 0.010 * u, (np.degrees(np.arctan2(b[1] - a[1], a[2] - b[2])), np.degrees(np.arctan2(a[0] - b[0], a[2] - b[2])), 0)), 0.014 * u)
    garment(f, "scarf", s, 0.0125 * u, fabric(f, "scarf", d), lambda V: {"spine": np.ones(len(V))}, None, wrinkle=0.004)


def bag(f, w):
    """School bag on the back, straps over the shoulders."""
    u = f.u
    c = np.array(core.hex_lin(w.get("colour", "#2f8f6b")), F32)
    _, _, yb = girth(f.trunk(), (f.waist + f.neck) / 2, u)
    zc = (f.waist + f.neck) / 2 - 0.02 * u
    s = rounded_box((0, yb + 0.17 * u, zc), v3(0.27, 0.13, 0.32) * u, 0.10 * u).join(rounded_box((0, yb + 0.30 * u, zc - 0.10 * u), v3(0.19, 0.06, 0.15) * u, 0.05 * u), 0.02 * u)
    path = [v3(0.55 * f.sw, yb + 0.06 * u, zc - 0.24 * u), v3(0.80 * f.sw, 0.0, zc - 0.16 * u), v3(0.62 * f.sw, girth(f.trunk(), f.neck - 0.25 * u, u)[1] - 0.05 * u, f.neck - 0.24 * u), v3(0.55 * f.sw, -0.06 * u, f.neck + 0.055 * u), v3(0.50 * f.sw, yb + 0.05 * u, f.neck - 0.10 * u)]
    from .figure import join
    if f.kind == "person":
        hug = f.trunk().grow(0.030 * u)
        if getattr(f, "top_shape", None) is not None:
            hug = hug.join(limit_side(f.top_shape.grow(0.008 * u), f), 0.02 * u)
        V, Q, *_ = ribbon(f, hug, path, np.full(70, 0.085 * u), 1.0, 12, 0.0, 0.009)
        for m_ in (1, -1):
            f.solid("strap." + ("L" if m_ > 0 else "R"), (V * [m_, 1, 1]).astype(F32), Q if m_ > 0 else Q[:, ::-1].copy(), materials.painted("BagCloth", 0.8, 0, 0.4, 200), trunk_weights(f, V * [m_, 1, 1]), colour=c * 0.8)
    else:
        s = s.join(both(join([round_cone(a, b, 0.030 * u, 0.030 * u) for a, b in zip(path[:-1], path[1:])], 0.02 * u)), 0.01 * u)
    f.mesh("bag", s, 0.014 * u, materials.painted("BagCloth", 0.7, 0, 0.4, 200), bone="spine", colour=c)


def bow(f, w):
    """A ribbon bow on the hair."""
    u, hc = f.u, f.hc
    p = hc + v3(w.get("side", 1) * 0.25, -0.12, 0.42) * u * (1 + 0.5 * f.spec.get("_hair", 0.05))
    loop = ellipsoid((0.088 * u, 0, 0.004 * u), v3(0.088, 0.036, 0.064) * u, (0, -14, 0))
    for z0, z1 in ((0.004, 0.030), (-0.004, -0.012)):                     # folds that run out of the knot
        loop = loop.cut(round_cone(v3(0.020, -0.034, z0) * u, v3(0.125, -0.040, z1 + 0.012) * u, 0.010 * u, 0.005 * u), 0.012 * u)
    tail = ellipsoid((0.050 * u, 0.012 * u, -0.080 * u), v3(0.026, 0.012, 0.070) * u, (0, 26, 0))
    s = both(loop.join(tail, 0.012 * u)).join(ellipsoid((0, -0.006 * u, 0), v3(0.027, 0.036, 0.031) * u), 0.008 * u)
    g = s.fn
    from .sdf import euler
    R = euler(-20, w.get("side", 1) * 24, 0)
    s = Shape(lambda P: g((P - p.astype(F32)) @ R), p - 0.2 * u, p + 0.2 * u)
    f.mesh("bow", s, 0.0070 * u, materials.painted("RibbonCloth", 0.62, 0, 0.35, 220), bone="head", colour=np.array(core.hex_lin(w.get("colour", "#e4315a")), F32))


def moustache(f, w):
    """Under the nose. On people the ends turn up (curl=1), so that it smiles along; curl=0 lets it hang."""
    u = f.u
    x, y, z = f.mouth["c"]
    z = z + 0.062 * u
    if f.kind == "person":
        curl = w.get("curl", 1.0)
        at = lambda x_, dz: v3(x_ * u, f.front(x_ * u, z + dz * u, f.outside) - 0.005 * u, z + dz * u)
        a, b, c = at(0.010, 0.0), at(0.085, -0.016), at(0.148, -0.034 + 0.052 * curl)
        s = both(round_cone(a, b, 0.026 * u, 0.021 * u).join(round_cone(b, c, 0.021 * u, 0.008 * u), 0.012 * u))
        up = lambda P: np.interp(np.abs(P[:, 0]) / u, [0.0, 0.05, 0.10, 0.15], [-0.60, -0.40, -0.30 + 0.50 * curl, -0.45 + 1.35 * curl])
        tuft(f, "moustache", s, w, lambda P: np.stack([np.sign(P[:, 0]), np.zeros(len(P)), up(P)], -1), 5200, 0.066)
        return
    s = both(round_cone((0.012 * u, f.front(0.01, z, f.outside) - 0.006 * u, z), (0.13 * u, f.front(0.13 * u, z - 0.03 * u, f.outside) - 0.002 * u, z - 0.030 * u), 0.026 * u, 0.012 * u))
    tuft(f, "moustache", s, w, lambda P: np.stack([np.sign(P[:, 0]), np.zeros(len(P)), np.full(len(P), -0.55)], -1), 5200, 0.075)


def beard(f, w):
    """Along the jaw and the chin."""
    u, hc = f.u, f.hc
    s = f.head.grow(0.030 * u)
    s = cut_plane(cut_plane(s, hc + v3(0, 0, -0.10 * u), (0, -0.55, 1)), hc + v3(0, 0.07 * u, 0), (0, 1, 0))
    mx, my, mz = f.mouth["c"]
    s = s.cut(ellipsoid((0, my, mz + 0.02 * u), (0.20 * u, 0.3 * u, 0.115 * u)), 0.03 * u)
    tuft(f, "beard", s, w, lambda P: np.stack([P[:, 0] * 0.6 / u, np.full(len(P), -0.25), np.full(len(P), -1.0)], -1), 16000, w.get("length", 0.14))


def tuft(f, tag, shape, w, flow, n, length):
    """Hair on a small solid that hangs on the head."""
    c = np.array(core.hex_lin(w.get("colour", (f.spec.get("hair") or {}).get("colour", "#17100c"))), F32)
    V, Q = polygonize(shape, 0.012 * f.u)
    fine = f.kind == "person"
    o = f.solid(tag, V, Q, f.skin_mat, bone="head", colour=c * 0.5)
    n = int(n * 2.3) if fine else n
    tri, bary, P0, N0 = fur.scatter(V, fur.triangulate(Q), n, np.ones(len(V)), f.rng)
    if fine:                                                              # groomed: fine hairs in soft locks that lie the way they grow
        from .hairdo import tones
        ln = (length * f.u * f.rng.uniform(0.55, 1.08, n)).astype(F32)
        P = fur.grow(P0, N0, ln, np.asarray(flow(P0), F32), f.rng, segs=7, lift=0.14, droop=0.10, wave=0.10, wave_scale=4 / f.u, frizz=0.025, clumps=((110, 0.50, 1.7), (18, 0.35, 1.4)), strays=0.02)
        h = fur.curves_object(f"{f.name}_{tag}_fur", P, f.coll, f.hair_mat, 0.0015 * f.u, 0.25, *tones(f, P0, c, c * 1.3))
        h.parent = o
        return
    P = fur.grow(P0, N0, (length * f.u * f.rng.uniform(0.6, 1.1, n)).astype(F32), np.asarray(flow(P0), F32), f.rng, segs=5, lift=0.22, droop=0.12, wave=0.14, wave_scale=5 / f.u, frizz=0.07, clumps=((26, 0.5, 1.2),))
    h = fur.curves_object(f"{f.name}_{tag}_fur", P, f.coll, f.hair_mat, 0.0030 * f.u, 0.15, c, c * 1.25)
    h.parent = o


def wear_bones(f):
    """Bones for what hangs from the shoulders."""
    B = []
    for w in f.spec.get("wear", []):
        w = dict(kind=w) if isinstance(w, str) else w
        if w["kind"] == "cape":
            P = cape_line(f, w)
            n = [f"cape{i + 1}" for i in range(len(P) - 1)]
            f.dangly.append(n)
            B += [(n[i], P[i], P[i + 1], "spine" if i == 0 else n[i - 1]) for i in range(len(n))]
        if w["kind"] == "nightcap":
            P = nightcap_line(f, w)
            n = [f"nightcap{i + 1}" for i in range(3)]
            f.dangly.append(n)
            B += [(n[i], P[i + 1], P[i + 2], "head" if i == 0 else n[i - 1]) for i in range(3)]
    return B


def _back(f):
    """Half depth of the trunk, from its measures (the body is not built yet when the bones are made)."""
    return 0.62 * f.sw if f.kind != "thing" else girth(f.trunk(), f.neck - 0.1 * f.u, f.u)[2]


def cape_line(f, w):
    zb = level(f, w.get("length", 2.3))
    y, u = _back(f), f.u
    return np.array([(0, y + 0.03 * u, f.neck - 0.06 * u), (0, y + 0.15 * u, f.neck - 0.33 * (f.neck - zb)), (0, y + 0.23 * u, f.neck - 0.67 * (f.neck - zb)), (0, y + 0.30 * u, zb)])


def cape(f, w):
    """A hero's cape from the shoulders down the back."""
    u, sw = f.u, f.sw
    P = cape_line(f, w)
    n, m = 40, 46
    t = np.linspace(0, 1, n)
    C_ = np.stack([np.interp(t, np.linspace(0, 1, len(P)), P[:, i]) for i in range(3)], -1)
    x = np.linspace(-1, 1, m)
    half = np.interp(t, [0, 0.12, 1], [0.92, 1.05, 1.55]) * sw * w.get("width", 1.0)
    fold = 0.055 * u * t[:, None] ** 0.8 * np.cos(x[None] * 11 + 0.5)
    X = np.sin(x[None] * 1.15) / np.sin(1.15) * half[:, None]
    Y = C_[:, 1:2] - (1 - np.cos(x[None] * 1.15)) * np.interp(t, [0, 0.3, 1], [1.05, 0.7, 0.45])[:, None] * sw + fold
    Z = np.repeat(C_[:, 2:3], m, 1) + (0.055 * u * (1 - t[:, None]) ** 6) * (1 - np.abs(x[None])) * 0 - 0.02 * u * t[:, None] * np.cos(x[None] * 7)
    G = np.stack([X, Y, Z], -1).reshape(-1, 3)
    e = 0.006 * u
    V = np.concatenate([G + [0, e, 0], G - [0, e, 0]]).astype(F32)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    q = np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1], -1).reshape(-1, 4)
    k = n * m
    rim = np.concatenate([np.arange(m), np.arange(1, n) * m + m - 1, (n - 1) * m + np.arange(m - 2, -1, -1), np.arange(n - 2, 0, -1) * m])
    r2 = np.roll(rim, -1)
    Q = np.concatenate([q[:, ::-1], q + k, np.stack([rim, rim + k, r2 + k, r2], -1)]).astype(np.int32)
    s = np.tile(np.repeat(t, m), 2) * (len(P) - 1)
    W = {f"cape{b + 1}": (smoothstep(b - 0.4, b + 0.4, s) if b else np.ones(len(s))) - (smoothstep(b + 0.6, b + 1.4, s) if b < len(P) - 2 else 0) for b in range(len(P) - 1)}
    c, c2 = np.array(core.hex_lin(w.get("colour", "#c8242c")), F32), np.array(core.hex_lin(w.get("inside", w.get("colour", "#8a1420"))), F32)
    f.solid("cape", V, Q, materials.painted("CapeCloth", 0.72, 0.0, 0.10, 330), W, colour=np.concatenate([np.tile(c, (k, 1)), np.tile(c2 * 0.8, (k, 1))]))
    if f.kind == "person":
        from .sdf import gradient, tube
        hug = f.trunk().grow(0.034 * u)
        if getattr(f, "top_shape", None) is not None:
            hug = hug.join(limit_side(f.top_shape.grow(0.004 * u), f), 0.03 * u)

        def lay(path, n, out):
            half = spline([np.asarray(p, float) for p in path], n)
            q = np.concatenate([half, (half * [-1, 1, 1])[::-1][1:]])
            for _ in range(5):
                q = q - gradient(hug, q.astype(F32), 2e-3) * (hug(q.astype(F32)) - out * u)[:, None]
            q[1:-1] = 0.5 * q[1:-1] + 0.25 * (q[:-2] + q[2:])
            return q
        yb = _back(f)
        roll = lay([(0.60 * sw, -0.30 * u, f.neck - 0.11 * u), (0.66 * sw, -0.10 * u, f.neck + 0.02 * u), (0.60 * sw, 0.10 * u, f.neck + 0.01 * u), (0.36 * sw, yb, f.neck - 0.05 * u), (0, yb + 0.02 * u, f.neck - 0.07 * u)], 18, 0.012)
        V, Q = polygonize(tube(list(roll), 0.036 * u * (0.62 + 0.38 * np.sin(np.linspace(0, np.pi, len(roll))) ** 0.5)), 0.011 * u)
        f.solid("cape_roll", V, Q, materials.painted("CapeCloth", 0.72, 0.0, 0.10, 330), trunk_weights(f, V), colour=c)
        chain = lay([roll[0], (0.36 * sw, -0.34 * u, f.neck - 0.155 * u), (0, -0.36 * u, f.neck - 0.185 * u)], 12, 0.010)
        s = both(ellipsoid(roll[0] + [0, -0.012 * u, 0], v3(0.050, 0.034, 0.050) * u)).join(tube(list(chain), np.full(len(chain), 0.0125 * u)), 0.006 * u)
        f.mesh("clasp", s, 0.0070 * u, materials.metal("Gold", w.get("clasp", "#e0ab3d")), bone="spine")
        return
    s = both(sphere_((0.62 * sw, -0.16 * u, f.neck - 0.02 * u), 0.045 * u)).join(ring((0, 0.01 * u, f.neck - 0.005 * u), (0, -0.30, 1), f.neck_r * 1.42, 0.030 * u), 0.01 * u)
    f.mesh("clasp", s, 0.010 * u, materials.metal("Gold", w.get("clasp", "#e0ab3d")), bone="spine")


def sphere_(c, r):
    return ellipsoid(c, (r, r, r))


def eye_mask(f, w):
    """A mask around the eyes."""
    u, e, R = f.u, f.eye, f.eye_r
    out = Shape(lambda P: f.outside(P) - (0.021 + 0.026 * smoothstep(e[2] - 0.15 * R, e[2] - 1.0 * R, P[:, 2])) * u, f.outside.lo - 0.05 * u, f.outside.hi + 0.05 * u)
    reg = lambda P: np.minimum(np.sqrt(((np.abs(P[:, 0]) - e[0] * 1.10) / 1.45) ** 2 + (P[:, 2] - e[2] + 0.006 * u - 0.10 * np.abs(P[:, 0])) ** 2) - R * 1.25, np.maximum(np.abs(P[:, 0]) - e[0], np.abs(P[:, 2] - e[2]) - 0.35 * R))
    band = Shape(lambda P: np.maximum(reg(P) * 0.7, P[:, 1] - 0.12 * u), out.lo, out.hi)
    s = Shape(lambda P: np.maximum(out(P), -f.outside.grow(-0.015 * u)(P)), out.lo, out.hi)
    s = s.cut(Shape(lambda P: -band(P), out.lo - 1, out.hi + 1), 0.018 * u)
    s = s.cut(f.opening().grow(0.016 * u), 0.012 * u) if hasattr(f, "opening") else s.cut(both(ellipsoid(e, np.array(f.eye_stretch) * R * 1.13)), 0.010 * u)
    f.mesh("mask", s, 0.0065 * u, materials.painted("MaskCloth", 0.45, 0.2), bone="head", colour=np.array(core.hex_lin(w.get("colour", "#1f2a44")), F32))


def goggles(f, w):
    """Aviator goggles, pushed up on the forehead (down=True: over the eyes)."""
    u, hc = f.u, f.hc
    z = f.eye_z + (0.0 if w.get("down") else 0.41 * u)                    # high enough to leave the brows free: they show the mood
    R = 0.120 * u if not w.get("down") else f.eye_r * 1.25
    x = 0.135 * u if not w.get("down") else f.eye[0]
    hd = f.head.grow((0.03 + f.spec.get("_hair", 0.05)) * u)
    y = f.front(x, z, hd)
    y2 = f.front(x, z + 0.05 * u, hd)
    tilt = np.arctan2(y2 - y, 0.05 * u) if not w.get("down") else 0.0
    n = (0.30, -1, float(np.tan(np.clip(tilt, 0, 1.0))))
    c = (x, y - 0.02 * u, z)
    m = materials.painted("Frames", 0.25, 0.4)
    s = both(ring(c, n, R, 0.026 * u)).join(capsule((-x + R * 0.9, y - 0.03 * u, z), (x - R * 0.9, y - 0.03 * u, z), 0.020 * u), 0.01 * u)
    f.mesh("goggles", s, 0.0095 * u, m, bone="head", colour=np.array(core.hex_lin(w.get("colour", "#2b2e36")), F32))
    st = Shape(lambda P: np.maximum(np.maximum(hd.grow(0.012 * u)(P), -hd.grow(-0.012 * u)(P)), np.maximum(np.abs(P[:, 2] - z + 0.18 * (P[:, 1] - y)) - 0.034 * u, y + 0.07 * u - P[:, 1])), hd.lo - 0.05, hd.hi + 0.05)
    f.mesh("strap", st, 0.012 * u, materials.painted("Strap", 0.7), bone="head", colour=np.array(core.hex_lin(w.get("strap", "#6b4a2c")), F32))
    pane = both(ellipsoid(c, (R, 0.022 * u, R), (float(-np.degrees(np.clip(tilt, 0, 1.0))), 0, 16)))
    if hasattr(f, "presses"):
        f.presses.append(pane.grow(0.034 * u))
    V, Q = polygonize(pane, 0.011 * u)
    f.solid("goggle_glass", V, Q, materials.painted("GoggleGlass", 0.04, 1.0), bone="head", colour=np.array(core.hex_lin(w.get("glass", "#58c8e8")), F32))


def headphones(f, w):
    u, hc = f.u, f.hc
    hair = f.spec.get("_hair", 0.05)
    big = hair > 0.12                                                     # a big head of hair: the band sinks into it, the cups are larger
    th = (0.05 + hair * (0.92 if big else 1.0)) * u
    hd = f.head.grow(th)
    r = girth(hd, hc[2] - 0.02 * u, u)[0]
    over = 0.050 if big else 0.025                                        # the band shows above the curls
    band = Shape(lambda P: np.maximum(np.maximum(hd.grow(over * u)(P), -hd.grow(-0.012 * u)(P)), np.maximum(np.abs(P[:, 1] - 0.03 * u) - 0.036 * u, hc[2] - 0.02 * u - P[:, 2])), hd.lo - 0.05, hd.hi + 0.05)
    c, c2 = (np.array(core.hex_lin(w.get(k, d)), F32) for k, d in (("colour", "#e6352b"), ("colour2", "#22242b")))
    m = materials.painted("Frames", 0.25, 0.4)
    f.mesh("band", band, 0.0115 * u, m, bone="head", colour=c)
    cx, k = r + (-0.040 if big else 0.015) * u, 1.32 if big else 1.0
    cup = both(ellipsoid((cx, 0.03 * u, hc[2] - 0.07 * u), v3(0.055, 0.115, 0.125) * u * k))
    f.mesh("cups", cup, 0.010 * u, m, bone="head", colour=lambda V: np.where((np.abs(V[:, 0]) > cx + 0.020 * k * u)[:, None], c, c2))


def helmet(f, w):
    """A clear space helmet with a neck ring."""
    u, hc = f.u, f.hc
    R = max(0.70 * u, 0.5 * (f.H + 0.10 * u - f.neck) * 1.05)
    c = v3(0, 0.02 * u, max(hc[2] + 0.02 * u, f.neck + 0.80 * R))
    s = keep_low(sphere_(c, R), (0, 0, f.neck + 0.03 * u), (0, 0, -1))
    V, Q = polygonize(s, 0.030 * u)
    o = f.solid("dome", V, Q, materials.glass("Visor", clear=0.033), bone="head")
    o.visible_shadow = False
    if hasattr(f, "presses"):                                           # hair stays inside
        f.presses.append(Shape(lambda P: 0.955 * R - np.linalg.norm(P - c, axis=1), c - 3 * R, c + 3 * R))
    r = float(np.sqrt(max(R * R - (c[2] - f.neck - 0.03 * u) ** 2, (0.25 * u) ** 2)))
    f.mesh("collar_ring", ring((0, 0.02 * u, f.neck + 0.03 * u), (0, 0, 1), r, 0.045 * u), 0.012 * u, materials.metal("Steel", w.get("colour", "#d3dae2"), 0.25), bone="head")
    f.top = max(getattr(f, "top", 0), c[2] + R)


def keep_low(s, p, n):
    return cut_plane(s, p, n)


def gadget(f, w):
    """A clever device on the left wrist."""
    u, d, W = f.u, f.fo_dir, f.wrist
    c = W - d * 0.085 * u
    r = f.ra * 0.95
    s = ring(c, d, r * 0.80, 0.030 * u).join(slab(round_cone(c - d * 0.2 * u, c + d * 0.2 * u, r * 1.05, r * 1.0), c, d, 0.045 * u), 0.01 * u)
    f.mesh("gadget", s, 0.0075 * u, materials.painted("Frames", 0.25, 0.4), bone="fore.*", colour=np.array(core.hex_lin(w.get("colour", "#23262e")), F32), side="L")
    out = unit(v3(0.75, -0.55, 0.0) - d * (v3(0.75, -0.55, 0.0) @ d))
    from .creatures import glow_material
    q = c + out * r * 1.02
    R = np.stack([unit(np.cross(d, out)), d, out], 1).astype(F32)
    f.mesh("dial_rim", ellipsoid(q, v3(0.064, 0.064, 0.030) * u, R), 0.006 * u, materials.metal("Steel", "#c9d1da", 0.25), bone="fore.*", side="L")
    f.mesh("dial", ellipsoid(q + out * 0.012 * u, v3(0.046, 0.046, 0.026) * u, R), 0.005 * u, glow_material("Dial", 2.0), bone="fore.*", colour=np.array(core.hex_lin(w.get("glow", "#35e0ff")), F32), side="L")


def jetpack(f, w):
    u = f.u
    y = girth(f.trunk(), (f.waist + f.neck) / 2, u)[2]
    z0, z1 = f.waist - 0.02 * u, f.neck - 0.08 * u
    s = both(round_cone((0.15 * u, y + 0.13 * u, z0 + 0.05 * u), (0.15 * u, y + 0.13 * u, z1), 0.105 * u, 0.105 * u).join(round_cone((0.15 * u, y + 0.13 * u, z1), (0.15 * u, y + 0.13 * u, z1 + 0.14 * u), 0.095 * u, 0.02 * u), 0.02 * u)).join(rounded_box((0, y + 0.07 * u, (z0 + z1) / 2), v3(0.12, 0.07, 0.16) * u, 0.03 * u), 0.02 * u)
    c, c2 = (np.array(core.hex_lin(w.get(k, d)), F32) for k, d in (("colour", "#e8ecf1"), ("colour2", "#e0402c")))
    f.mesh("jetpack", s, 0.0125 * u, materials.painted("PackPaint", 0.25, 0.6), bone="spine", colour=lambda V: np.where(((V[:, 2] > z1 + 0.01 * u) | (np.abs(V[:, 2] - (z0 + z1) / 2) < 0.03 * u))[:, None], c2, c))
    f.mesh("nozzles", both(round_cone((0.15 * u, y + 0.13 * u, z0 + 0.0 * u), (0.15 * u, y + 0.13 * u, z0 - 0.10 * u), 0.050 * u, 0.080 * u)), 0.011 * u, materials.metal("Steel", "#6d757f", 0.35), bone="spine")


def belt(f, w):
    u, t = f.u, f.trunk()
    z = f.waist - 0.06 * u
    s = t.grow(w.get("lift", 0.045) * u)
    if getattr(f, "top_shape", None) is not None:                         # around the shirt, however wide it is
        s = s.join(f.top_shape.grow(0.020 * u), 0.03 * u).cut(both(round_cone(f.shoulder, f.elbow, 1.9 * f.ra, 1.9 * f.ra).join(round_cone(f.elbow, f.wrist, 1.9 * f.ra, 1.9 * f.ra))), 0.02 * u)
    f.mesh("belt", Shape(lambda P: np.maximum(np.maximum(s(P), -t.grow(0.0)(P)), np.abs(P[:, 2] - z) - 0.036 * u), s.lo, s.hi), 0.0115 * u, materials.painted("ShoeLeather", 0.45, 0.15), lambda V: trunk_weights(f, V), colour=np.array(core.hex_lin(w.get("colour", "#e9c23a")), F32))
    y = girth(s, z, u)[1]
    f.mesh("buckle", rounded_box((0, y - 0.005 * u, z), v3(0.062, 0.018, 0.048) * u, 0.012 * u), 0.008 * u, materials.metal("Gold", w.get("buckle", "#f0d060")), lambda V: trunk_weights(f, V))


def pads(f, w):
    """Shoulder armour."""
    u = f.u
    s = both(cut_plane(ellipsoid(f.shoulder + v3(0.040, 0, 0.045) * u, v3(0.176, 0.172, 0.128) * u, (0, 24, 0)).cut(ellipsoid(f.shoulder + v3(0.0, 0, -0.02) * u, v3(0.150, 0.147, 0.116) * u, (0, 24, 0)), 0.01 * u), f.shoulder - v3(0, 0, 0.020 * u), (0.35, 0, -1), 0.012 * u))
    f.mesh("pads", s, 0.0105 * u, materials.painted("Armour", 0.22, 0.7), bone="spine", colour=np.array(core.hex_lin(w.get("colour", "#e9c23a")), F32))


def emblem(f, w):
    """A sign on the chest: shape = circle, star, bolt, diamond."""
    u = f.u
    d = f.outfit_top if getattr(f, "outfit_top", None) else None
    t = f.trunk().grow((0.034 * (d["loose"] if d else 0) + 0.010) * u)
    z, r = f.neck - 0.36 * (f.neck - f.waist), w.get("size", 0.115) * u
    kind = w.get("shape", "star")

    def reg(P):
        x, y = P[:, 0] / r, (P[:, 2] - z) / r
        if kind == "circle":
            q = np.hypot(x, y) - 1
        elif kind == "diamond":
            q = np.abs(x) * 1.25 + np.abs(y) - 1
        elif kind == "bolt":
            a = np.maximum(np.abs(x + 0.55 * y - 0.30) - 0.30, np.maximum(-0.10 - y, y - 1.1))
            b = np.maximum(np.abs(x + 0.55 * y + 0.30) - 0.30, np.maximum(-1.1 - y, y - 0.10))
            q = np.minimum(a, b)
        else:
            a = np.arctan2(x, y)
            k = np.abs(((a / (2 * np.pi) * 5 + 0.5) % 1) - 0.5) * 2
            q = np.hypot(x, y) - (1 - 0.55 * k)
        return np.maximum(q * r * 0.8, P[:, 1])
    patch(f, "emblem", t, reg, w.get("colour", "#ffd23a"), 0.016, None, w.get("glow", 0.0), 0.0062)


WEAR = dict(glasses=glasses, bindi=bindi, bangles=bangles, topi=topi, cap=cap, strawhat=strawhat, beanie=beanie, nightcap=nightcap, crown=crown, scarf=scarf, gamcha=scarf, bag=bag, bow=bow, moustache=moustache, beard=beard,
            cape=cape, mask=eye_mask, goggles=goggles, headphones=headphones, helmet=helmet, gadget=gadget, jetpack=jetpack, belt=belt, pads=pads, emblem=emblem)
