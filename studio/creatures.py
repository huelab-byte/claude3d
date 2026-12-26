"""Bugs, aliens and monsters: all original, made for slapstick without words, space stories and action.

    from studio.figure import creature
    creature("zippy", kind="caterpillar", colour="#7ac43a")
    creature("gorr",  kind="golem", glow_colour="#ff8a1c")

Bugs:    caterpillar grub snail beetle ladybug bee ant fly        (caterpillar, grub and snail crawl, the others walk on two legs)
Aliens:  cyclops visitor golem ember squid slime spike
They share the skeleton, the face and the acting of everybody else. Every colour and measure of a kind can be overridden.
"""
import numpy as np

from . import core, face, fur, materials
from .figure import C, both, join, keep_below, limit, v3
from .sdf import Shape, capsule, ellipsoid, euler, fbm, gradient, noise3, polygonize, ridged, round_cone, rounded_box, smoothstep, sphere, unit
from .things import Thing, blend, deep, edge, grad
from .wardrobe import girth, ring, spline

F32 = np.float32


def bent(pts, radii, k=0.02):
    """A smooth tube through points."""
    pts = [np.asarray(p, float) for p in pts]
    return join([round_cone(a, b, r, q) for a, b, r, q in zip(pts[:-1], pts[1:], radii[:-1], radii[1:])], k)


def curved(pts, radii, n=14, k=0.006):
    """The same without corners: a spline through the points."""
    t = np.linspace(0, 1, n)
    return bent(spline(np.array([np.asarray(p, float) for p in pts]), n), np.interp(t, np.linspace(0, 1, len(radii)), radii), k)


def ragged(P, much=0.02, scale=9, seed=1):
    """Noise to add to a distance, so that no border between two colours is drawn with a ruler."""
    return much * fbm(P, scale, 3, seed=seed)


def turned(shape, about, R):
    """The same shape, turned about a point by the matrix R."""
    h, R = np.asarray(about, F32), np.asarray(R, F32)
    c, e = (shape.lo + shape.hi) / 2, (shape.hi - shape.lo) / 2
    c, e = R @ (c - h) + h, np.abs(R) @ e
    return Shape(lambda P: shape((P - h) @ R + h), c - e, c + e)


def rings(step, at, width=0.009, lean=0.0):
    """Grooves round a body, one every `step`, for Shape.bump(): the folds and plates of a belly."""
    return lambda P: -np.exp(-((((P[:, 2] + lean * P[:, 1] - at + step / 2) % step) - step / 2) / width) ** 2)


def soft_brow(rise=1.0, fat=1.0):
    """A brow that is a fold of the skin itself: round at the nose, running out to a point at the temple. For brows=dict(style="ridge", shape=...)."""
    def make(L, H):
        t = np.linspace(-1, 1, 7)
        return curved(np.stack([L * t, 0.12 * L * t ** 2, H * rise * (1.0 - 1.5 * (t + 0.05) ** 2)], -1), H * fat * np.array([0.62, 1.02, 1.12, 1.02, 0.80, 0.52, 0.20]), 22, H * 0.5)
    return make


def flat_cone(x, z, a, ra, b, rb):
    """Distance in the picture plane to a drop between two circles: borders of faces and bellies."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(((x - a[0]) * d[0] + (z - a[1]) * d[1]) / (d @ d), 0, 1)
    return np.hypot(x - a[0] - t * d[0], z - a[1] - t * d[1]) - (ra + (rb - ra) * t)


def tube(P, r, sides=5):
    """A thin round thread along points: a vein, a wire."""
    P = np.asarray(P, float)
    r = np.broadcast_to(np.asarray(r, float), (len(P),))
    T = np.gradient(P, axis=0)
    T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    a = np.cross(T, np.where(np.abs(T[:, 1:2]) > 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    b = np.cross(T, a)
    w = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    V = (P[:, None] + (a[:, None] * np.cos(w)[None, :, None] + b[:, None] * np.sin(w)[None, :, None]) * r[:, None, None]).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(P) - 1), np.arange(sides), indexing="ij")
    k = (j + 1) % sides
    return V.astype(F32), np.stack([i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j], -1).reshape(-1, 4).astype(np.int32)


def merged(parts):
    """Several (V, Q) as one."""
    n = np.cumsum([0] + [len(v) for v, _ in parts])
    return np.concatenate([v for v, _ in parts]), np.concatenate([q + a for (_, q), a in zip(parts, n)])


def wing(size, hind=False, seed=1):
    """An insect's wing in the plane x (length), z (width): (skin, veins), each as (V, Q)."""
    rng = np.random.default_rng(seed + hind)
    fat = 1.15 if hind else 1.0
    front = lambda u: 0.014 + 0.115 * np.sin(np.pi * u ** 0.62) ** 0.75
    back = lambda u: -0.014 - 0.300 * fat * np.sin(np.pi * u ** 1.30) ** 0.70
    at = lambda u, s: np.stack([u, 0.045 * np.sin(np.pi * s) * (front(u) - back(u)) - 0.05 * u ** 2 + 0.0035 * np.sin(s * 24) * np.sin(np.pi * u), front(u) + (back(u) - front(u)) * s], -1) * size
    n, m = 58, 20
    U, S = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m), indexing="ij")
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    skin = at(U.ravel(), S.ravel()).astype(F32), np.stack([i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j], -1).reshape(-1, 4).astype(np.int32)
    lines = [(lambda u, a=a, b=b: a + b * u ** 2.3) for a, b in ((0.0, 0.0), (0.10, 0.02), (0.24, 0.16), (0.42, 0.44), (0.60, 0.72), (0.78, 0.90))]
    thick = size * 0.0076
    V = []
    for a, f in enumerate(lines):
        u = np.linspace(0, 0.985, 60)
        u = u[f(u) < 0.985]
        V.append(tube(at(u, f(u)), thick * (1.25 if a == 0 else 0.90) * (1 - 0.62 * u)))
    for a in range(1, len(lines) - 1):                                    # little bars between the long veins
        for u0 in np.linspace(0.34, 0.80, 4 if a < 3 else 3) + rng.uniform(-0.05, 0.05, 4 if a < 3 else 3):
            t = np.linspace(0, 1, 7)
            u = u0 + 0.035 * (t - 0.5)
            s = lines[a](u) * (1 - t) + lines[a + 1](u) * t
            if s.max() < 0.97:
                V.append(tube(at(u, s), thick * 0.42, 4))
    rim = np.linspace(0.02, 0.985, 60)
    V.append(tube(at(rim, np.full(60, 0.998)), thick * 0.35, 4))
    return skin, merged(V)


class Plates:
    """Breaks a smooth shape into plates of rock or crust. Each plate is flatter than the body under it and stands a little proud, its edges are chipped, and deep cracks run between them.

    n plates, `flat` 0..1, cracks `gap` wide and `depth` deep; calm(P) 0..1 says where the surface stays whole (a face has to move)."""

    def __init__(self, shape, n, seed=1, flat=0.7, gap=0.010, depth=0.045, most=0.030, chips=0.010, warp=0.018, rough=0.004, calm=None):
        self.base, self.flat, self.gap, self.depth, self.most, self.chips, self.warp, self.rough, self.calm = shape, flat, gap, depth, most, chips, warp, rough, calm
        V, _ = polygonize(shape, float(np.max(shape.hi - shape.lo)) / 48, 1)
        rng = np.random.default_rng(seed)
        uneven, d, pick = rng.uniform(0.7, 1.3, len(V)), np.full(len(V), 9.0), [int(rng.integers(len(V)))]
        for _ in range(n - 1):                                            # always the place that is farthest from all others
            d = np.minimum(d, np.linalg.norm(V - V[pick[-1]], axis=1))
            pick.append(int((d * uneven).argmax()))
        self.P = V[pick].astype(F32)
        self.N = gradient(shape, self.P, 6e-3).astype(F32)
        self.tone = rng.uniform(-1, 1, n)

    def at(self, P):
        """(number of the plate, distance to the next crack in crack widths) for points near the surface."""
        P = np.asarray(P, F32)
        plate, away = np.empty(len(P), int), np.empty(len(P), F32)
        for a in range(0, len(P), 50_000):
            q = P[a:a + 50_000]
            w = q + self.warp * np.stack([noise3(q, 7.5, 21 + i) + 0.45 * noise3(q, 19, 31 + i) for i in range(3)], -1).astype(F32)
            D = (w ** 2).sum(1)[:, None] + (self.P ** 2).sum(1)[None] - 2 * w @ self.P.T
            i, r = D.argmin(1), np.arange(len(q))
            d1 = D[r, i].copy()
            D[r, i] = 99
            j = D.argmin(1)
            gap = self.gap * (0.95 + 0.55 * noise3(q, 6, 41))
            plate[a:a + len(q)] = i
            away[a:a + len(q)] = (D[r, j] - d1) / np.maximum(2 * np.linalg.norm(self.P[i] - self.P[j], axis=1), 1e-4) / gap
        return plate, away

    def shape(self):
        def fn(P):
            d = self.base(P)
            near = np.nonzero(np.abs(d) < 0.16)[0]
            q, d0 = P[near], d[near]
            i, away = self.at(q)
            m = 1 - self.calm(q) if self.calm else np.ones(len(q), F32)
            own = ((q - self.P[i]) * self.N[i]).sum(1)                    # the plate's own flat face
            e = d0 + np.clip((own - d0) * self.flat, -self.most, 0.4 * self.most) * m
            e = e + self.depth * smoothstep(1.7, 0.0, away) * m
            e = e + self.chips * (0.35 + 0.9 * smoothstep(-0.1, 0.5, noise3(q, 26, 5))) * smoothstep(5.0, 1.0, away) * m
            d = d.copy()
            d[near] = e + self.rough * (fbm(q, 17, 3, seed=9) + 0.5 * noise3(q, 60, 3)) * (0.35 + 0.65 * m)
            return d * 0.8
        return Shape(fn, self.base.lo - 0.02, self.base.hi + 0.02)


def relax(V, Q, k, rounds=5):
    """Smooths a mesh where k is 1 (steep walls of cracks come out of the mesher with teeth)."""
    E = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
    n = np.maximum(np.bincount(E.ravel(), minlength=len(V)), 1)[:, None]
    for _ in range(rounds):
        S = np.stack([np.bincount(E[:, 0], V[E[:, 1], i], len(V)) + np.bincount(E[:, 1], V[E[:, 0], i], len(V)) for i in range(3)], -1)
        V = V + (S / n - V) * (0.75 * k)[:, None]
    return V.astype(F32)


class Creature(Thing):
    def __init__(self, name, kind, **spec):
        self.family = kind
        super().__init__(name, kind, **(KINDS[kind](spec) | spec))

    def measure(self):
        super().measure()
        k = self.k
        self.ra, self.rl = k.get("arm_r", 0.036), k.get("leg_r", 0.042)
        a, b = k.get("arm_len", (0.16, 0.15))
        self.shoulder = self.shoulder + v3(k.get("arm_in", -0.01), 0, 0)
        self.elbow = self.shoulder + self.up_dir * a
        self.wrist = self.elbow + self.fo_dir * b
        self.ankle = 0.075 * k.get("foot", 1.0)
        self.foot = v3(self.foot_x, 0.008, self.ankle)

    def info(self):
        i = super().info()
        if "girth" in self.k:                                             # wider than his elbows say
            i["width"] = self.k["girth"]
        return i

    # ------------------------------------------------------------ extra bones
    def bones(self):
        B, k, z = super().bones(), self.k, self.leg_len
        up = np.array([0, 0, z])
        for s, m in (("L", v3(1, 1, 1)), ("R", v3(-1, 1, 1))):
            if "feelers" in k:
                P = [np.array(p) + up for p in k["feelers"]["path"]]
                B.append((f"ear.{s}", P[0] * m, P[-1] * m, "head"))
            for i, w in enumerate(k.get("wings", {}).get("at", [])):
                B.append((f"flap{i}.{s}", (np.array(w) + up) * m, (np.array(w) + up + [0.2, 0.06, 0.05]) * m, "spine"))
        for i, (y, r) in enumerate(k.get("chain", [])):
            B.append((f"seg{i + 1}", (0, y, r), (0, y + 0.12, r), "root"))
        for j, P in enumerate(k.get("tentacles", [])):
            names = [f"t{j}{chr(97 + i)}" for i in range(len(P) - 1)]
            for i, n in enumerate(names):
                B.append((n, np.array(P[i]) + up, np.array(P[i + 1]) + up, "hips" if i == 0 else names[i - 1]))
            self.dangly.append(names)
        return B

    def crust(self, solid):
        """The last word about the form of the body: here it breaks into plates, if it has any."""
        if "plates" in self.k:
            q, up = dict(self.k["plates"]), np.array([0, 0, self.leg_len], F32)
            calm = q.pop("calm", None)
            self.plates = Plates(solid, **q, calm=None if calm is None else lambda P: calm(P - up).astype(F32))
            return self.plates.shape()
        return solid

    def own_head(self, V):
        """Which points belong to a head that is a rock of its own: those nearer to k["head"] than to the rest of the body, k["trunk"]."""
        if V is getattr(self, "V_rest", None):
            return self.piece == 0
        P = (V - [0, 0, self.leg_len]).astype(F32)
        return self.k["head"](P) < self.k["trunk"](P)

    def pieces(self, whole):
        if "trunk" not in self.k:
            return [whole]
        up, hd, tr = np.array([0, 0, self.leg_len], F32), self.k["head"], self.k["trunk"]                     # two closed stones: nothing between head and chest is torn or pulled long when the head moves
        return [Shape(lambda P, s=s: np.maximum(whole(P), s * (hd(P - up) - tr(P - up)) + 0.007), whole.lo, whole.hi) for s in (1, -1)]

    def polish(self, V, Q):
        """The mesh of the body before anything hangs on it."""
        if hasattr(self, "plates"):
            _, away = self.plates.at(V)
            up = np.array([0, 0, self.leg_len], F32)
            calm = self.k["plates"].get("calm")
            V = relax(V, Q, smoothstep(2.6, 1.6, away) * (1 - calm(V - up) if calm else 1))
        return V

    def body_weights(self, V, bend=False):
        if hasattr(self, "plates") and not bend:                          # a plate does not bend: it goes where its middle goes
            i, _ = self.plates.at(V)
            W = {b: w[i] for b, w in self.body_weights(self.plates.P, bend=True).items()}
            if "trunk" in self.k:                                         # at the neck a point goes with the rock it is cut from, whichever plate is nearest
                own, lost = self.own_head(V), W["head"] > 0.5
                W = {b: np.where(own | lost, 0.0, w) for b, w in W.items()}
                W["head"], W["spine"] = np.where(own, 1.0, W["head"]), np.where(lost & ~own, 1.0, W["spine"])
            return W
        W = super().body_weights(V)
        if "head" in self.k:                                              # a head that is a body of its own: it moves as a whole
            hd = smoothstep(0.024, 0.008, self.k["head"]((V - [0, 0, self.leg_len]).astype(F32)))
            W = {b: w / np.maximum(1 - W["head"], 1e-6) * (1 - hd) for b, w in W.items() if b != "head"} | {"head": hd}
            W["spine"] = np.where(W["hips"] + W["spine"] + hd < 0.5, 1.0, W["spine"])
        ch = self.k.get("chain")
        if ch:
            y0, r0 = ch[0]
            ys = np.array([c[0] for c in ch])
            t = smoothstep(0.10 * y0, 0.75 * y0, V[:, 1]) * smoothstep(self.waist + 1.3 * r0, self.waist + 0.3 * r0, V[:, 2] - 0.4 * np.clip(V[:, 1] - y0 * 0.5, 0, None))
            x = np.interp(V[:, 1], ys, np.arange(len(ys)))
            for b in list(W):
                W[b] = W[b] * (1 - t)
            for i in range(len(ys)):
                w = np.clip(1 - np.abs(x - i), 0, 1) * t
                W[f"seg{i + 1}"] = w * w * (3 - 2 * w)
            s = sum(W.values())
            W = {b: w / np.maximum(s, 1e-6) for b, w in W.items()}
        return W

    # ------------------------------------------------------------ parts
    def brows(self, *a, **k):
        super().brows(*a, **k)
        for o in self.coll.all_objects:                                   # light that wanders as far as in the body would wash the colour out of lids and brows
            if o.type == "MESH" and ("_lid" in o.name or "_brow." in o.name):
                core.set_attr(o.data, "thin", np.ones(len(o.data.vertices), F32))

    def velvet(self):
        """The short coat of the whole body: k["fuzz"] = dict(n, length, tip, thin=fn(P) -> 0..1, long=fn(P) -> factor), and single stiff hairs: k["bristle"] = dict(n, length, colour, where=fn(P))."""
        z, b = self.k.get("fuzz"), self.k.get("bristle")
        V, P = self.V, self.V_rest.astype(float) - [0, 0, self.leg_len]
        bare = (1 - self.lining) * smoothstep(0.55, 0.05, self.lips) * smoothstep(0.004, 0.016, self.sockets()(self.V_rest))
        if b:
            self.fuzz("bristle", self.body_obj, V, self.Q, b["n"], b["length"], C(b.get("colour", "#1a1214")), bare * b["where"](P), flow=b.get("flow"), lift=b.get("lift", 0.72), r=b.get("r", 0.0011), segs=5, clumps=(), wave=0.05, frizz=0.03, tip=b.get("tip", 1.3))
        if not z:
            return
        self.fuzz("body", self.body_obj, V, self.Q, z["n"], z["length"] * (z["long"](P) if "long" in z else np.ones(len(V))), self.tint * z.get("tone", 1.1),
                  bare * (z["thin"](P) if "thin" in z else 1.0), flow=z.get("flow"), lift=z.get("lift", 0.55), tip=z.get("tip", 1.7), r=z.get("r"), segs=z.get("segs", 3), droop=z.get("droop", 0.05),
                  clumps=z.get("clumps", ((22, 0.30, 1.3), (6, 0.25, 1.5))), wave=z.get("wave", 0.16), frizz=z.get("frizz", 0.10))

    def limbs(self):
        """Arms and legs in the creature's own skin: tapered, with real hands and round feet. joints=True makes them of plates, as insects have them."""
        k, z = self.k, self.k.get("fuzz") or {}
        base = C(k.get("colour", k.get("lid", "#7ac43a")))
        ca, cl = C(k["arm_colour"]) if "arm_colour" in k else base, C(k["leg_colour"]) if "leg_colour" in k else C(k["arm_colour"]) if "arm_colour" in k else base
        hand, foot = C(k["glove"]) if "glove" in k else ca, C(k["shoe"]) if "shoe" in k else cl
        S, E, W, r = self.shoulder, self.elbow, self.wrist, self.ra
        joints = k.get("joints")
        if joints:
            s = self.plated(S - self.up_dir * 0.02, E, r).join(self.plated(E, W, r * k.get("forearm", 0.95)), 0.004)
        else:
            s = round_cone(S - self.up_dir * 0.03, E, r * 1.12, r).join(round_cone(E, W, r, r * k.get("forearm", 0.9)), 0.02)
        if "arm_more" in k:
            s = k["arm_more"](self, s)
        s = s.join(self.hand_shape(), 0.35 * r)

        def tone(P, c, end, far):
            q = blend(np.tile(c, (len(P), 1)), end, smoothstep(-0.026, 0.012, far + ragged(P, 0.022, 26)))
            if joints:                                                    # thin places are darker
                for j, w in ((E, 0.020), (W, 0.014)) if far is d else ((self.knee, 0.020), (self.foot, 0.014)):
                    q = q * (1 - 0.55 * np.exp(-(np.linalg.norm(P - j, axis=1) / w / 1.5) ** 2))[:, None]
            return k["limb_paint"](P, q) if "limb_paint" in k else q
        vox = k.get("limb_voxel", 0.0056 if self.hs < 0.18 else 0.0078)
        V, Q = polygonize(s, vox)
        d = (V - W) @ self.fo_dir
        col, wts, form = tone(V.astype(float), ca, hand, d), self.arm_weights(V), self.form(s, V, Q)
        more = k.get("limb_attrs", lambda f, V, N: {})                     # what else the material wants to know, from the points and which way they look
        at = lambda f, V, Q: {n: (lambda P, x=x: x) for n, x in (f | {n: np.asarray(x, F32) for n, x in more(self, V, fur.vertex_normals(V, fur.triangulate(Q))).items()}).items()}
        short = np.where(d > -0.01, 0.55, 0.9)                            # shorter hair on the hands
        area = self.k.get("limb_fuzz", 0.10)
        form = at(form, V, Q)
        for side in "LR":
            o = self.solid("arm", V, Q, self.skin_mat, wts, colour=col, side=side, attrs=form)
            if z and area:
                self.fuzz("arm", o, V, Q, z["n"] * area, z["length"] * short, col * z.get("tone", 1.1), flow=self.fo_dir, side=side, lift=z.get("lift", 0.5), tip=z.get("tip", 1.7), r=z.get("r"))
            if k.get("bristles"):
                self.fuzz("armhair", o, V, Q, k["bristles"], 0.030, C(k.get("bristle_colour", "#1a1214")), np.clip(1 - 0.9 * (d > -0.02), 0, 1), flow=self.fo_dir, side=side, lift=0.62, r=0.0011, segs=4, clumps=(), wave=0.05)
        if k.get("legless") or k.get("chain"):
            return
        x, a, q = self.foot_x, self.ankle, k.get("foot", 1.0)
        if joints:
            leg = self.plated(self.hip, self.knee, self.rl).join(self.plated(self.knee, v3(x, 0.004, a), self.rl * 0.95), 0.004)
        else:
            leg = round_cone(self.hip, (x, 0.004, a), self.rl * 1.1, self.rl * 0.92)
        ft = ellipsoid((x + 0.004, -0.040 * q, 0.036 * q), v3(0.056, 0.092, 0.042) * q, (0, 0, 5))
        if k.get("toes", 3):
            for i in range(3):
                ft = ft.join(ellipsoid((x + (i - 1) * 0.038 * q + 0.008, (-0.115 + 0.014 * abs(i - 1)) * q, 0.026 * q), v3(0.026, 0.036, 0.026) * q), 0.012 * q)
        s = keep_below(leg.join(ft, 0.03), (0, 0, 0), (0, 0, -1), 0.012 * q)
        V, Q = polygonize(s, vox * 1.2)
        w = self.leg_weights(V)
        f = smoothstep(a + 0.022, a - 0.022, V[:, 2])
        w = {b: v * (1 - f) for b, v in w.items()} | {"foot.*": f}
        col, form = tone(V.astype(float), cl, foot, a - V[:, 2]), self.form(s, V, Q)
        form = at(form, V, Q)
        for side in "LR":
            o = self.solid("leg", V, Q, self.skin_mat, w, colour=col, side=side, attrs=form)
            if z and area:
                self.fuzz("leg", o, V, Q, z["n"] * area * 0.9, z["length"] * 0.8, col * z.get("tone", 1.1), (V[:, 2] > 0.015) * 1.0, side=side, lift=z.get("lift", 0.5), tip=z.get("tip", 1.7), r=z.get("r"))
            if k.get("bristles"):
                self.fuzz("leghair", o, V, Q, k["bristles"], 0.028, C(k.get("bristle_colour", "#1a1214")), (V[:, 2] > a) * 1.0, side=side, lift=0.62, r=0.0011, segs=4, clumps=(), wave=0.05)

    def plated(self, a, b, r):
        """One piece of an insect's leg: thin at the joints, strong in the middle."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        return round_cone(a, a + (b - a) * 0.42, r * 0.66, r * 1.12).join(round_cone(a + (b - a) * 0.42, b, r * 1.12, r * 0.60), 0.01)

    def feelers(self):
        q = self.k["feelers"]
        up = np.array([0, 0, self.leg_len])
        P = [np.array(p) + up for p in q["path"]]
        r = q.get("r", 0.014)
        s = curved(P, (r * 1.25, r, r * 0.72))
        if q.get("rings"):                                                # little rings, as real feelers have them
            X = spline(np.array(P), 200)
            t = lambda V: np.linspace(0, 1, 200)[np.linalg.norm(V[:, None] - X[None, ::4], axis=2).argmin(1) * 4]
            s = s.bump(lambda V: np.abs(np.sin(t(V) * np.pi * q["rings"])), r * 0.22)
        if q.get("ball"):
            s = s.join(ellipsoid(P[-1], v3(1.0, 1.0, 1.15) * q["ball"]), 0.012)
        c, c2 = C(q.get("colour", "#2a1c18")), C(q.get("tip", q.get("colour", "#2a1c18")))
        V, Q = polygonize(s, 0.0052)
        kk = smoothstep(q.get("ball", 0.03) * 1.55, q.get("ball", 0.03) * 1.05, np.linalg.norm(V - P[-1], axis=1)) if q.get("ball") else np.zeros(len(V))
        form = {n: (lambda P, x=x: x) for n, x in self.form(s, V, Q).items()}
        if q.get("glow"):                                                 # a lamp of its own, a hair bigger than the end of the feeler
            self.shaded("lamp", ellipsoid(P[-1], v3(1.0, 1.0, 1.15) * q["ball"] * 1.03), 0.0052, lantern(strength=q["glow"]), bone="ear.*", colour=c2)
        for side in "LR":
            o = self.solid("feeler", V, Q, self.skin_mat, bone="ear.*", colour=blend(np.tile(c, (len(V), 1)), c2, kk), side=side, attrs=form)
            if q.get("fuzz"):
                self.fuzz("feeler", o, V, Q, q["fuzz"], self.k["fuzz"]["length"] * (0.9 if not q.get("glow") else 0.45), blend(np.tile(c, (len(V), 1)), c2, kk) * 1.1, density=np.clip(1 - 3 * kk, 0, 1) if q.get("glow") else None, flow=P[-1] - P[0], side=side, bound=False, lift=0.55)

    def wings(self):
        """Clear wings with real veins, on bones of their own (moves.py lets them buzz)."""
        q, up = self.k["wings"], np.array([0, 0, self.leg_len])
        for i, (w, size, a) in enumerate(zip(q["at"], q["size"], q["turn"])):
            self.wing(i, size, np.array(w) + up, euler(*a), f"flap{i}.*", q.get("colour", "#4a3220"), hind=i > 0)

    def wing(self, i, size, p, R, bone, colour="#4a3220", hind=False):
        skin, veins = wing(size, hind)
        for tag, (V, Q), m, c in (("wing", skin, film(), None), ("veins", veins, materials.painted("WingVein", 0.45, 0.2), C(colour))):
            V = (V @ np.asarray(R).T + p).astype(F32)
            for side in "LR":
                o = self.solid(f"{tag}{i}", V, Q, m, bone=bone, side=side, colour=c)
                o.visible_shadow = False


def glow_material(name, strength=1.5, rough=0.3):
    """Colours of the "skin" attribute that shine by themselves."""
    m, g = core.material(f"{name}Glow{strength:g}")
    if g is None:
        return m
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": g.attr("skin"), "Roughness": rough, "Emission Color": g.attr("skin"), "Emission Strength": strength})
    g.out(b)
    return m


# ---------------------------------------------------------------- surfaces. All of them hang on the attribute "rest" (the place on the resting body), so patterns move with the skin.
#   "skin" the painted colour     "deep" 1 = down in a fold     "edge" 1 = on a sharp outer edge     "shine" where it glows

def _varied(g, p, c, patch=7.0, much=0.13, shift=(1.07, 1.0, 0.86)):
    """A painted colour that is never quite the same twice: soft patches, small mottling, warmer here and cooler there."""
    big, mid = g.noise(patch, 3, 0.55, p), g.noise(patch * 4.3, 3, 0.6, p)
    c = g.vmath("SCALE", c, scale=g.math("MULTIPLY", g.range(big, 0.3, 0.7, 1 - much, 1 + much), g.range(mid, 0.3, 0.7, 1 - 0.6 * much, 1 + 0.6 * much)))
    return g.mix(g.range(g.noise(patch * 0.6, 2, 0.5, g.vmath("ADD", p, (3.1, 1.7, 5.3))), 0.35, 0.65), c, g.vmath("MULTIPLY", c, shift)), big, mid


def _sum(g, *parts):
    """Weighted sum of sockets: (socket, weight), ..."""
    out = None
    for v, w in parts:
        q = g.math("MULTIPLY", v, w)
        out = q if out is None else g.math("ADD", out, q)
    return out


def _through(c):
    """How far light of each colour runs through a skin of this colour."""
    c = np.asarray(c, float)
    return tuple(float(x) for x in np.clip((c / max(c.max(), 1e-6)) ** 0.8, 0.12, 1) * [1.0, 0.8, 0.8])


def soft_skin(name, k):
    """Living skin, matt and a little uneven: goose bumps, fine grain, folds darker and warmer, light that glows through thin parts.
    wet: 0..1, the skin of a snail, a grub, a squid: low round bumps of uneven size and a film of water that breaks the light into many small glints.
    The attribute "calm" makes it smooth (1: round a mouth), "coarse" makes the bumps bigger (1: on a back).
    freckles: dict(scale, share, size, colour (a factor), much); veins: the same with scale, colour, much, where the attribute "veins" is 1."""
    m, g = core.material(f"{name}_skin")
    if g is None:
        return m
    p, d, wet = g.attr("rest"), g.attr("deep", "Fac"), k.get("wet", 0.0)
    c, big, mid = _varied(g, p, g.attr("skin"), k.get("patch", 7), k.get("mottle", 0.13))
    c = g.mix(g.range(d, 0.20, 1.0, 0.0, 0.85), c, g.vmath("MULTIPLY", c, k.get("fold", (0.50, 0.34, 0.32))))
    if k.get("veins"):
        q = dict(scale=6.0, colour=(0.5, 0.6, 0.8), much=0.5) | k["veins"]
        bow = g.vmath("ADD", p, g.vmath("SCALE", g.noise(11, 2, 0.5, p, color=True), scale=0.05))
        vein = lambda s, w: g.range(g.math("ABSOLUTE", g.math("SUBTRACT", g.noise(s, 2, 0.45, bow), 0.5)), 0.0, w, 1.0, 0.0, smooth=True)
        net = g.math("MULTIPLY", g.math("MAXIMUM", vein(q["scale"], 0.020), g.math("MULTIPLY", vein(q["scale"] * 2.3, 0.026), 0.55)), g.math("MULTIPLY", g.attr("veins", "Fac"), g.range(big, 0.36, 0.60, 0.25, 1.0)))
        c = g.mix(g.math("MULTIPLY", net, q["much"]), c, g.vmath("MULTIPLY", c, q["colour"]))
    if k.get("freckles"):
        q = dict(scale=60, share=0.35, size=0.40, colour=(0.6, 0.4, 0.4), much=0.6) | k["freckles"]
        v = g.node("ShaderNodeTexVoronoi", {"Scale": q["scale"], "Vector": g.vmath("ADD", p, g.vmath("SCALE", g.noise(35, 2, 0.5, p, color=True), scale=0.012))})
        own = g.sep(v.outputs["Color"])
        dot = g.math("MULTIPLY", g.range(g.math("SUBTRACT", g.math("MULTIPLY", g.range(own[1], 0, 1, 0.40, 1.0), q["size"]), v.outputs[0]), 0.0, 0.13, smooth=True), g.math("LESS_THAN", own[0], q["share"]))
        c = g.mix(g.math("MULTIPLY", g.math("MULTIPLY", dot, q["much"]), g.math("SUBTRACT", 1.0, g.math("MULTIPLY", g.attr("calm", "Fac"), 0.70))), c, g.vmath("MULTIPLY", c, q["colour"]))
    grain = g.noise(k.get("grain", 200), 3, 0.65, p)
    if wet:
        w = g.vmath("ADD", p, g.vmath("SCALE", g.noise(24, 2, 0.5, p, color=True), scale=0.016))

        def drops(q):                                                     # round, each of its own height and width
            v = g.node("ShaderNodeTexVoronoi", {"Scale": q, "Vector": w})
            own = g.sep(v.outputs["Color"])[0]
            return g.math("MULTIPLY", g.range(g.math("DIVIDE", v.outputs[0], g.range(own, 0, 1, 0.38, 0.70)), 0.0, 1.0, 1.0, 0.0, smooth=True), g.range(own, 0, 1, 0.30, 1.0))
        q = k.get("pores", 105)
        dots = g.math("MULTIPLY", g.mixf(g.attr("coarse", "Fac"), g.math("MULTIPLY", drops(q), 0.55), drops(q * 0.52)), g.math("SUBTRACT", 1.0, g.math("MULTIPLY", g.attr("calm", "Fac"), 0.92)))
        c = g.mix(g.range(dots, 0.15, 0.9, 0.0, 0.30), c, g.vmath("ADD", g.vmath("SCALE", c, scale=1.10), (0.025, 0.012, 0.004)))
        h = _sum(g, (dots, 1.0), (grain, 0.10), (mid, 0.55))
    else:
        dots = g.range(g.node("ShaderNodeTexVoronoi", {"Scale": k.get("pores", 80), "Vector": p}).outputs[0], 0.0, 0.60, 1.0, 0.0, smooth=True)
        h = _sum(g, (dots, 0.55), (grain, 0.45), (mid, 0.5))
    r = k.get("rough", 0.56)
    n = g.bump(h, k.get("bump", 0.30), 0.0035)
    b = g.node("ShaderNodeBsdfPrincipled", {
        "Base Color": c, "Roughness": g.math("ADD", g.range(mid, 0.3, 0.7, r - 0.08, r + 0.10), g.math("MULTIPLY", d, 0.12), clamp=True), "Specular IOR Level": k.get("spec", 0.38),
        "Subsurface Weight": g.math("MULTIPLY", g.range(g.attr("thin", "Fac"), 0.0, 1.0, 1.0, 0.18), k.get("sss", 0.42)), "Subsurface Scale": k.get("sss_far", 0.035), "Subsurface Radius": _through(C(k.get("lid", k.get("colour", "#e0a080")))),
        "Coat Weight": k.get("coat", 0.0), "Coat Roughness": 0.30, "Sheen Weight": k.get("sheen", 0.25), "Sheen Roughness": 0.45, "Sheen Tint": g.vmath("SCALE", c, scale=1.6), "Normal": n})
    if wet:
        film_ = g.noise(6.5, 3, 0.6, g.vmath("ADD", p, (7.7, 0.4, 2.2)))
        g.set(b, "Coat Weight", g.range(film_, 0.34, 0.62, 0.35 * wet, 0.95 * wet, smooth=True))
        g.set(b, "Coat Roughness", g.range(mid, 0.32, 0.68, 0.10, 0.30))
        g.set(b, "Coat Normal", g.bump(_sum(g, (dots, 0.85), (mid, 0.9), (grain, 0.08)), min(1.0, k.get("bump", 0.30) * 0.9), 0.0035))
    if k.get("glow_colour"):
        g.set(b, "Emission Color", tuple(core.hex_lin(k["glow_colour"])) + (1.0,))
        g.set(b, "Emission Strength", g.math("MULTIPLY", g.attr("shine", "Fac"), k.get("glow", 3.0)))
    g.out(b)
    return m


def inner_light(name, strength=1.0, low=0.15, high=0.80, most=0.9, rough=None):
    """Things inside jelly: a soft ball of light without an edge (colour from "skin"). rough given: a bubble instead, bright only at its rim."""
    m, g = core.material(name)
    if g is None:
        return m
    side, c = g.node("ShaderNodeLayerWeight", {"Blend": 0.5}).outputs["Facing"], g.attr("skin")
    if rough is None:
        n = g.noise(7, 3, 0.6, g.attr("rest"))
        s, a = g.node("ShaderNodeEmission", {"Color": c, "Strength": g.math("MULTIPLY", g.range(n, 0.3, 0.7, 0.75, 1.25), strength)}), g.range(side, low, high, most, 0.0, smooth=True)
    else:
        s = g.node("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": rough, "Specular IOR Level": 0.8, "Emission Color": c, "Emission Strength": strength})
        a = g.range(side, low, high, 0.10, most, smooth=True)
    g.out(g.mixs(a, g.node("ShaderNodeBsdfTransparent"), s))
    return m


def jelly(name, k, solid=False):
    """Slime to look into: a clear, wet skin over a glowing heart. It bends no light, so both engines draw it alike.
    The attribute "clear" says where it is clear (1); it stays milky (0) round the eyes and the mouth, where nobody should look behind the scenes. solid: the same for lids and brows."""
    m, g = core.material(f"{name}_{'lids' if solid else 'skin'}")
    if g is None:
        return m
    p, d = g.attr("rest"), g.attr("deep", "Fac")
    c, big, mid = _varied(g, p, g.attr("skin"), 3.6, 0.12, (1.12, 1.0, 0.62))
    c = g.mix(g.range(d, 0.2, 1.0, 0.0, 0.7), c, g.vmath("MULTIPLY", c, (0.30, 0.50, 0.22)))
    # tiny bubbles just under the skin, and what sticks to somebody who slides across the floor
    v = g.node("ShaderNodeTexVoronoi", {"Scale": 62, "Vector": g.vmath("ADD", p, g.vmath("SCALE", g.noise(18, 2, 0.5, p, color=True), scale=0.02))})
    own = g.sep(v.outputs["Color"])
    t = g.math("DIVIDE", v.outputs[0], g.range(own[1], 0, 1, 0.10, 0.36))
    fizz = g.math("MULTIPLY", g.math("MULTIPLY", g.range(g.math("ABSOLUTE", g.math("SUBTRACT", t, 0.80)), 0.0, 0.34, 1.0, 0.0, smooth=True), g.math("LESS_THAN", own[0], 0.34)), g.range(big, 0.36, 0.60, 0.25, 0.85))
    c = g.mix(g.math("MULTIPLY", fizz, 0.60), c, (0.80, 1.0, 0.48))
    v = g.node("ShaderNodeTexVoronoi", {"Scale": 105, "Vector": g.vmath("ADD", p, g.vmath("SCALE", g.noise(70, 2, 0.6, p, color=True), scale=0.012))})
    dirt = g.math("MULTIPLY", g.math("MULTIPLY", g.range(v.outputs[0], 0.36, 0.26), g.math("LESS_THAN", g.sep(v.outputs["Color"])[0], 0.30)), g.math("MULTIPLY", g.range(g.sep(p)[2], 0.060, 0.012, smooth=True), g.range(mid, 0.42, 0.56)))
    c = g.mix(dirt, c, (0.070, 0.045, 0.020))
    side = g.node("ShaderNodeLayerWeight", {"Blend": 0.38}).outputs["Facing"]
    fine, run = g.noise(95, 3, 0.6, p), g.noise(1.0, 3, 0.6, g.vmath("MULTIPLY", p, (30, 30, 5.5)))
    n = g.bump(_sum(g, (big, 1.5), (mid, 0.7), (run, 0.55), (fizz, 0.10), (dirt, 0.25), (fine, 0.10)), 0.40, 0.010)
    dry = g.range(g.attr("inner", "Fac"), 0.0, 0.7, 1.0, 0.12)                                       # no sky in the rim of his mouth
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": g.math("ADD", g.range(mid, 0.3, 0.7, 0.18, 0.36), g.math("MULTIPLY", dirt, 0.5), clamp=True), "Specular IOR Level": g.math("MULTIPLY", 0.5, dry), "Normal": n, "Coat Weight": g.math("MULTIPLY", g.range(big, 0.34, 0.60, 0.45, 1.0, smooth=True), dry), "Coat Roughness": g.range(fine, 0.35, 0.65, 0.03, 0.12), "Coat Normal": n,
                                            "Emission Color": g.vmath("MULTIPLY", c, (1.15, 1.05, 0.55)), "Emission Strength": g.range(side, 0.0, 1.0, 0.34 if solid else 0.10, 0.62, smooth=True)})
    if solid:
        g.out(b)
        return m
    a = g.math("ADD", g.range(side, 0.02, 0.80, 0.30, 0.94, smooth=True), g.math("MULTIPLY", g.math("SUBTRACT", big, 0.5), 0.40), clamp=True)
    a = g.math("MAXIMUM", g.math("MAXIMUM", g.math("SUBTRACT", 1.0, g.attr("clear", "Fac")), a), g.math("MAXIMUM", dirt, g.math("MULTIPLY", fizz, 0.85)))
    g.out(g.mixs(a, g.node("ShaderNodeBsdfTransparent", {0: tuple(C(k.get("through", "#c4f29a")))}), b))
    m.surface_render_method = "BLENDED"
    m.use_transparency_overlap = False
    return m


def chitin(name, k, tag="skin", **own):
    """The armour of an insect: a broad satin shine broken by grain, pits and fine scratches, dirt in the seams, worn edges. Where "soft" is 1 it is matt like skin.
    shift: the colour it turns to at a flat angle. lines: growth lines per unit of the attribute "grow", as shells and horns have them."""
    k = k | own
    m, g = core.material(f"{name}_{tag}")
    if g is None:
        return m
    p, d, e, soft = g.attr("rest"), g.attr("deep", "Fac"), g.attr("edge", "Fac"), g.attr("soft", "Fac")
    hard = g.math("SUBTRACT", 1.0, soft)
    c, big, mid = _varied(g, p, g.attr("skin"), k.get("patch", 8), k.get("mottle", 0.15), (1.12, 1.0, 0.84))
    if "shift" in k:
        tilt = g.math("ADD", g.node("ShaderNodeLayerWeight", {"Blend": 0.5}).outputs["Facing"], g.math("MULTIPLY", g.math("SUBTRACT", big, 0.5), 0.6))
        light = g.math("MULTIPLY", g.node("ShaderNodeRGBToBW", {0: c}).outputs[0], k.get("shift_light", 2.2))
        c = g.mix(g.math("MULTIPLY", g.range(tilt, 0.15, 0.75, 0.0, k.get("shift_much", 0.8), smooth=True), hard), c, g.vmath("SCALE", tuple(C(k["shift"])), scale=light))
    bent_ = g.vmath("ADD", p, g.vmath("SCALE", g.noise(5, 2, 0.5, p, color=True), scale=0.06))
    s1, s2 = g.noise(1.0, 2, 0.5, g.vmath("MULTIPLY", bent_, (430, 430, 24))), g.noise(1.0, 2, 0.5, g.vmath("MULTIPLY", bent_, (30, 350, 350)))
    scratch = g.math("MULTIPLY", g.math("MULTIPLY", g.math("MAXIMUM", g.range(s1, 0.64, 0.70), g.range(s2, 0.66, 0.72)), g.range(mid, 0.42, 0.62)), hard)
    cell = g.node("ShaderNodeTexVoronoi", {"Scale": k.get("pits", 190), "Vector": p})
    pits = g.math("MULTIPLY", g.math("MULTIPLY", g.range(cell.outputs[0], 0.05, 0.45, 1.0, 0.0, smooth=True), g.math("GREATER_THAN", g.sep(cell.outputs["Color"])[0], k.get("pit_share", 0.45))), g.range(soft, 0, 1, 1.0, 0.22))
    grain = g.noise(k.get("grain", 170), 4, 0.7, p)
    if "lines" in k:                                                      # a year is never like the last one
        at = g.math("ADD", g.math("MULTIPLY", g.attr("grow", "Fac"), k["lines"]), g.math("MULTIPLY", g.noise(9, 3, 0.6, p), 2.2))
        years = g.noise(1.0, 5, 0.72, g.comb(at, 0.0, 0.0))
        c = g.mix(g.range(years, 0.40, 0.56, 0.55, 0.0, smooth=True), c, g.vmath("MULTIPLY", c, k.get("line_colour", (0.52, 0.42, 0.40))))
        c = g.mix(g.range(years, 0.56, 0.70, 0.0, 0.35, smooth=True), c, g.vmath("ADD", g.vmath("SCALE", c, scale=1.25), (0.05, 0.045, 0.035)))
    c = g.mix(g.range(d, 0.15, 0.95, 0.0, 0.85), c, g.vmath("MULTIPLY", c, (0.34, 0.24, 0.22)))
    c = g.mix(g.math("MULTIPLY", pits, 0.35), c, g.vmath("SCALE", c, scale=0.55))
    c = g.mix(g.math("MULTIPLY", scratch, 0.35), c, g.vmath("ADD", g.vmath("SCALE", c, scale=1.5), (0.045, 0.04, 0.035)))
    c = g.mix(g.math("MULTIPLY", g.range(e, 0.45, 0.95, smooth=True), g.range(mid, 0.4, 0.62, 0.0, 0.55)), c, g.vmath("ADD", g.vmath("SCALE", c, scale=1.45), (0.05, 0.035, 0.02)))
    r = g.math("ADD", g.range(g.math("ADD", g.math("MULTIPLY", mid, 0.6), g.math("MULTIPLY", grain, 0.4)), 0.32, 0.68, k.get("rough", 0.34) - 0.07, k.get("rough", 0.34) + 0.13), _sum(g, (scratch, 0.20), (d, 0.25), (soft, 0.22)), clamp=True)
    h = _sum(g, (pits, -0.45), (grain, 0.35), (scratch, -0.35), (mid, 0.9))
    if "lines" in k:
        h = _sum(g, (h, 1.0), (years, k.get("line_deep", 2.2)))
    n = g.bump(h, k.get("bump", 0.35), 0.0030)
    b = g.node("ShaderNodeBsdfPrincipled", {
        "Base Color": c, "Roughness": r, "Specular IOR Level": k.get("spec", 0.5), "Normal": n, "Metallic": g.math("MULTIPLY", hard, k.get("metal", 0.0)),
        "Subsurface Weight": g.math("MULTIPLY", soft, 0.35), "Subsurface Scale": 0.025, "Subsurface Radius": (1.0, 0.7, 0.5),
        "Coat Weight": g.math("MULTIPLY", hard, k.get("coat", 0.35)), "Coat Roughness": g.range(grain, 0.3, 0.7, 0.20, 0.36), "Coat Normal": g.bump(_sum(g, (mid, 0.7), (pits, -0.25)), 0.22, 0.004)})
    g.out(b)
    return m


def horns(f, tag, many, bone=None, weights=None, colour="#f4e6c0", base="#6a4a30", ring=0.030, voxel=0.0070, side=None, **own):
    """Horns, spikes, claws: many = [(points, radii), ...] above the ground. They have rings of growth, a dark root and a worn tip. They are stiff: with weights(P) each goes where its root goes."""
    paths = [spline(np.array([np.asarray(p, float) for p in P]), 28) for P, _ in many]
    far = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]) for X in paths]

    def along(V):
        """(length from the root, share of the whole length) of the nearest horn"""
        D = np.stack([np.linalg.norm(V[:, None] - X[None], axis=2).min(1) for X in paths], 1)
        i = D.argmin(1)
        s, t = np.zeros(len(V)), np.zeros(len(V))
        for j, X in enumerate(paths):
            q = i == j
            if q.any():
                s[q] = far[j][np.linalg.norm(V[q][:, None] - X[None], axis=2).argmin(1)]
                a = np.linalg.norm(V[q][:, None] - X[None], axis=2)
                k = np.clip(a.argmin(1), 1, len(X) - 2)                   # between two points of the path, so that rings are round and not steps
                T = unit(X[k + 1] - X[k - 1])
                s[q] = far[j][k] + ((V[q] - X[k]) * T).sum(1)
                t[q] = s[q] / far[j][-1]
        return s, t
    shape = join([curved(P, r, 14) for P, r in many])
    shape = shape.bump(lambda V: np.cos(along(V.astype(float))[0] * 2 * np.pi / ring) * smoothstep(0.80, 0.35, along(V.astype(float))[1]) + 0.5 * noise3(V, 38, 4), ring * 0.060)
    V, Q = polygonize(shape, voxel)
    s, t = along(V.astype(float))
    col = blend(np.tile(C(colour), (len(V), 1)), C(base), 0.85 * smoothstep(0.34, 0.02, t + ragged(V, 0.12, 24)))
    col = blend(col, C(base) * 1.25, 0.55 * smoothstep(0.80, 1.0, t))
    at = {n: (lambda P, x=x: x) for n, x in (f.form(shape, V, Q) | dict(grow=s.astype(F32))).items()}
    m = chitin(f.name, f.k, "horn", **(dict(rough=0.42, coat=0.10, lines=110, line_deep=1.5, pits=120, mottle=0.10, bump=0.40) | own))
    if weights:
        near = np.stack([np.linalg.norm(V[:, None] - X[None], axis=2).min(1) for X in paths], 1).argmin(1)
        weights = {b: w[near] for b, w in weights(np.array([X[0] for X in paths], F32)).items()}
    return [f.solid(tag, V, Q, m, weights, bone, col, x, at) for x in (side or [None])], V, Q


def scales(name, k):
    """The hide of a reptile: big keeled scales where "armour" is 1, small pebbles elsewhere, wrinkled leather where "soft" is 1. Every scale has a tone of its own."""
    m, g = core.material(f"{name}_skin")
    if g is None:
        return m
    p, d, e, soft, arm = g.attr("rest"), g.attr("deep", "Fac"), g.attr("edge", "Fac"), g.attr("soft", "Fac"), g.attr("armour", "Fac")
    hard = g.math("SUBTRACT", 1.0, soft)
    c, big, mid = _varied(g, p, g.attr("skin"), k.get("patch", 6), k.get("mottle", 0.14), (1.10, 1.0, 0.84))
    w = g.vmath("ADD", p, g.vmath("SCALE", g.noise(11, 2, 0.5, p, color=True), scale=0.030))

    def layer(q, gap):
        v = g.node("ShaderNodeTexVoronoi", {"Scale": q, "Vector": w})
        rim = g.range(g.node("ShaderNodeTexVoronoi", {"Scale": q, "Vector": w}, feature="DISTANCE_TO_EDGE").outputs[0], 0.0, gap, smooth=True)
        return rim, g.range(v.outputs[0], 0.0, 0.75, 1.0, 0.0), g.sep(v.outputs["Color"])[1]
    r1, dome1, t1 = layer(k.get("scale", 25), 0.13)
    r2, dome2, t2 = layer(k.get("scale", 25) * 2.7, 0.16)
    rim, tone = g.mixf(arm, r2, r1), g.mixf(arm, t2, t1)
    grain = g.noise(210, 4, 0.7, p)
    leather = g.math("MULTIPLY", g.range(g.noise(1.0, 4, 0.6, g.vmath("MULTIPLY", w, (18, 18, 62))), 0.30, 0.62, smooth=True), soft)
    c = g.mix(hard, c, g.vmath("SCALE", c, scale=g.range(tone, 0, 1, 0.80, 1.22)))
    c = g.mix(g.math("MULTIPLY", g.range(rim, 0.0, 0.8, 0.80, 0.0), g.range(soft, 0, 1, 1.0, 0.15)), c, g.vmath("MULTIPLY", c, (0.30, 0.34, 0.36)))
    c = g.mix(g.math("MULTIPLY", g.math("MULTIPLY", dome1, arm), g.range(mid, 0.4, 0.62, 0.0, 0.42)), c, g.vmath("ADD", g.vmath("SCALE", c, scale=1.35), (0.030, 0.030, 0.015)))       # worn on top
    c = g.mix(g.range(d, 0.18, 1.0, 0.0, 0.85), c, g.vmath("MULTIPLY", c, (0.36, 0.30, 0.28)))
    h = _sum(g, (g.math("MULTIPLY", rim, g.range(soft, 0, 1, 1.0, 0.10)), g.mixf(arm, 0.42, 1.0)), (g.math("MULTIPLY", g.math("MULTIPLY", dome1, arm), hard), 0.75), (grain, 0.16), (mid, 0.35), (leather, 0.55))
    r = g.math("ADD", g.range(mid, 0.3, 0.7, k.get("rough", 0.46) - 0.06, k.get("rough", 0.46) + 0.10), _sum(g, (g.math("SUBTRACT", 1.0, rim), 0.22), (d, 0.15), (soft, 0.12)), clamp=True)
    b = g.node("ShaderNodeBsdfPrincipled", {
        "Base Color": c, "Roughness": r, "Specular IOR Level": k.get("spec", 0.45), "Normal": g.bump(h, k.get("bump", 0.75), 0.0060),
        "Subsurface Weight": g.math("ADD", 0.10, g.math("MULTIPLY", soft, 0.30)), "Subsurface Scale": 0.025, "Subsurface Radius": _through(C(k.get("lid", "#3f8f7a"))), "Coat Weight": g.math("MULTIPLY", hard, k.get("coat", 0.12)), "Coat Roughness": 0.30})
    g.out(b)
    return m


def film():
    """The skin of a wing: almost nothing, with a breath of colour that changes with the angle."""
    m, g = core.material("WingFilm")
    if g is None:
        return m
    p, side = g.attr("rest"), g.node("ShaderNodeLayerWeight", {"Blend": 0.35}).outputs["Facing"]
    n = g.noise(8, 3, 0.6, p)
    hue = g.ramp(g.math("FRACT", g.math("ADD", g.math("MULTIPLY", side, 1.3), n)), [(0.0, (0.95, 0.78, 0.50)), (0.28, (0.95, 0.60, 0.70)), (0.55, (0.50, 0.72, 0.98)), (0.80, (0.52, 0.93, 0.84)), (1.0, (0.95, 0.78, 0.50))])
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": hue, "Roughness": 0.18, "Specular IOR Level": 0.9, "Normal": g.bump(g.noise(45, 3, 0.6, p), 0.25, 0.004)})
    a = _sum(g, (side, 0.40), (n, 0.16), (g.math("ADD", side, 1.0), 0.07))
    g.out(g.mixs(g.math("MINIMUM", a, 0.75), g.node("ShaderNodeBsdfTransparent"), b))
    m.surface_render_method = "BLENDED"
    return m


def fuzz_material(name="Fuzz", rough=0.62, through=0.34):
    """Short hair that looks the same in both engines; colours at the root and at the tip come from the strands."""
    m, g = core.material(name)
    if g is None:
        return m
    info = g.node("ShaderNodeHairInfo")
    along = info.outputs["Intercept"]
    c = g.vmath("SCALE", g.mix(g.range(along, 0.15, 1.0, smooth=True), g.attr("fur"), g.attr("tip")),
                scale=g.math("MULTIPLY", g.range(along, 0.0, 0.6, 0.80, 1.0, smooth=True), g.range(info.outputs["Random"], 0, 1, 0.84, 1.14)))
    c = g.vmath("MINIMUM", c, (0.94, 0.94, 0.94))
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": rough, "Specular IOR Level": 0.30})
    g.out(g.mixs(through, b, g.node("ShaderNodeBsdfTranslucent", {"Color": c})))
    return m


def _flicker():
    """Geometry nodes that keep flames alive in every scene, whoever moves them: they lick and sway, the more the nearer to the tip ("burn"), and tell the material the time ("clock")."""
    import bpy
    t = bpy.data.node_groups.get("Flicker")
    if t:
        return t
    t = bpy.data.node_groups.new("Flicker", "GeometryNodeTree")
    for way in ("INPUT", "OUTPUT"):
        t.interface.new_socket("Geometry", in_out=way, socket_type="NodeSocketGeometry")
    g = core.Graph(t)
    i, sec = g.node("NodeGroupInput"), g.node("GeometryNodeInputSceneTime").outputs["Seconds"]
    burn = g.node("GeometryNodeInputNamedAttribute", {"Name": "burn"}, data_type="FLOAT").outputs[0]
    p = g.vmath("ADD", g.node("GeometryNodeInputPosition").outputs[0], g.comb(0.0, 0.0, g.math("MULTIPLY", sec, -0.75)))
    half = lambda s: g.vmath("SUBTRACT", g.noise(s, 2, 0.5, p, color=True), (0.5, 0.5, 0.5))
    push = g.vmath("ADD", g.vmath("SCALE", half(5.0), scale=0.34), g.vmath("SCALE", half(13.0), scale=0.13))
    o = g.node("GeometryNodeSetPosition", {"Geometry": i.outputs[0], "Offset": g.vmath("SCALE", push, scale=g.math("POWER", burn, 1.6))})
    o = g.node("GeometryNodeStoreNamedAttribute", {"Geometry": o.outputs[0], "Name": "clock", "Value": sec}, data_type="FLOAT", domain="POINT")
    g.node("NodeGroupOutput", {0: o.outputs[0]})
    return t


def fire(name="Flames", root="#ffd76a", middle="#ff8a1c", tip="#d92a08", strength=1.35):
    """Flames: a soft light without an outline, torn by noise that climbs. "burn" 0 at the root .. 1 at the tip, "root" 0 where they grow out of the skin, "clock" the time in seconds (see _flicker)."""
    m, g = core.material(name)
    if g is None:
        return m
    p, b, sec = g.attr("rest"), g.attr("burn", "Fac"), g.attr("clock", "Fac")
    q = g.vmath("ADD", p, g.comb(0.0, 0.0, g.math("MULTIPLY", sec, -0.62)))
    n = g.noise(1.0, 4, 0.60, g.vmath("MULTIPLY", q, (17, 17, 6.5)))
    side = g.node("ShaderNodeLayerWeight", {"Blend": 0.36}).outputs["Facing"]
    h = g.math("ADD", b, g.math("MULTIPLY", g.math("SUBTRACT", n, 0.5), 0.95))
    a = g.math("MULTIPLY", g.math("MULTIPLY", g.range(side, 0.16, 0.92, 0.97, 0.0, smooth=True), g.range(h, 0.62, 1.06, 1.0, 0.0, smooth=True)), g.range(g.attr("root", "Fac"), 0.0, 1.0, smooth=True))
    c = g.ramp(g.math("ADD", g.math("MULTIPLY", h, 0.80), g.math("MULTIPLY", side, 0.42)), [(0.02, tuple(C(root))), (0.42, tuple(C(middle))), (0.80, tuple(C(tip))), (1.0, tuple(C(tip) * 0.55))])
    g.out(g.mixs(a, g.node("ShaderNodeBsdfTransparent"), g.node("ShaderNodeEmission", {"Color": c, "Strength": g.range(h, 0.0, 1.0, strength, strength * 0.80)})))
    m.surface_render_method = "BLENDED"
    m.use_transparency_overlap = True
    return m


def coal(name, k):
    """An ember that walks: flakes of charcoal and ash over a glowing inside. The attribute "crust" says how much of it has burnt out: 1 a closed crust with fire in its cracks, 0 the naked glow (a face, hands) with hair cracks and a dust of ash, which "calm" keeps away from the mouth and the eyes."""
    m, g = core.material(f"{name}_skin")
    if g is None:
        return m
    p, d, cr, skin = g.attr("rest"), g.attr("deep", "Fac"), g.attr("crust", "Fac"), g.attr("skin")
    mul = lambda a, b: g.math("MULTIPLY", a, b)
    big, mid, fine = g.noise(4.4, 3, 0.55, p), g.noise(21, 5, 0.64, p), g.noise(140, 4, 0.7, p)
    w = g.vmath("ADD", p, g.vmath("SCALE", g.noise(9, 4, 0.62, p, color=True), scale=0.060))
    cells = lambda q, **o: g.node("ShaderNodeTexVoronoi", {"Scale": q, "Vector": w}, **o)
    own = g.sep(cells(16.0).outputs["Color"])                             # every flake has its own luck
    gap = g.math("MINIMUM", cells(16.0, feature="DISTANCE_TO_EDGE").outputs[0], g.math("ADD", cells(39.0, feature="DISTANCE_TO_EDGE").outputs[0], 0.045))
    t = g.math("ADD", cr, g.math("ADD", mul(g.math("SUBTRACT", own[0], 0.5), 0.62), mul(g.math("SUBTRACT", mid, 0.5), 0.55)))
    flake = g.range(t, 0.47, 0.54, smooth=True)
    crack = g.range(g.math("ADD", gap, mul(g.math("SUBTRACT", mid, 0.5), 0.05)), 0.020, 0.075, 1.0, 0.0, smooth=True)
    black = mul(flake, g.math("SUBTRACT", 1.0, crack))
    heat = mul(mul(g.range(big, 0.36, 0.62, 0.12, 1.0, smooth=True), g.range(mid, 0.30, 0.65, 0.65, 1.1)), g.range(crack, 0.2, 1.0, 0.30, 1.0))        # some cracks have gone cold, all are hottest in the middle
    hot = C(k.get("glow_colour", "#ffb02c"))
    fire_ = g.ramp(heat, [(0.0, (0.42, 0.012, 0.0)), (0.50, tuple(hot * [1.0, 0.36, 0.20])), (1.0, tuple(hot * [1.0, 0.78, 0.60]))])
    side = g.node("ShaderNodeLayerWeight", {"Blend": 0.40}).outputs["Facing"]
    glow = g.mix(g.range(side, 0.15, 0.95, smooth=True), g.vmath("SCALE", skin, scale=g.range(mid, 0.3, 0.7, 0.86, 1.14)), g.vmath("MULTIPLY", skin, (0.80, 0.34, 0.20)))           # cooler and redder towards the outline
    v = g.node("ShaderNodeTexVoronoi", {"Scale": 60, "Vector": g.vmath("ADD", p, g.vmath("SCALE", g.noise(30, 2, 0.5, p, color=True), scale=0.014))})
    luck = g.sep(v.outputs["Color"])
    soot = mul(mul(g.range(g.math("SUBTRACT", g.math("MULTIPLY", luck[1], 0.42), v.outputs[0]), 0.0, 0.14, smooth=True), g.math("LESS_THAN", luck[0], 0.34)), g.range(big, 0.38, 0.60, 0.25, 1.0))
    busy = g.math("SUBTRACT", 1.0, g.attr("calm", "Fac"))
    veil = g.range(g.noise(1.0, 5, 0.66, g.vmath("MULTIPLY", w, (9, 9, 16))), 0.44, 0.66, 0.0, 0.50, smooth=True)                                        # where the glow is cooling: a thin dull skin, and grains of soot
    glow = g.mix(veil, glow, g.vmath("MULTIPLY", glow, (0.86, 0.54, 0.36)))
    hair = mul(mul(g.range(cells(24.0, feature="DISTANCE_TO_EDGE").outputs[0], 0.0, 0.070, 1.0, 0.0, smooth=True), g.range(big, 0.40, 0.60, 0.10, 1.0, smooth=True)), busy)      # fine cracks, hotter than the rest
    glow = g.mix(mul(hair, 0.60), glow, g.vmath("ADD", g.vmath("SCALE", glow, scale=1.25), (0.10, 0.16, 0.02)))
    powder = mul(mul(g.range(g.sep(g.node("ShaderNodeNewGeometry").outputs["Normal"])[2], -0.35, 0.85, smooth=True), g.range(g.math("ADD", mul(mid, 0.55), mul(fine, 0.45)), 0.46, 0.66, 0.0, 0.60)), g.range(busy, 0.0, 1.0, 0.25, 1.0))           # ash that has settled on him
    glow = g.mix(powder, glow, g.vmath("ADD", g.vmath("SCALE", glow, scale=0.55), (0.150, 0.120, 0.095)))
    glow = g.mix(mul(soot, 0.62), glow, g.vmath("MULTIPLY", glow, (0.42, 0.20, 0.14)))
    up = g.sep(g.node("ShaderNodeNewGeometry").outputs["Normal"])[2]
    ash = mul(g.range(up, 0.0, 0.95, 0.12, 1.0, smooth=True), g.range(g.math("ADD", mul(mid, 0.62), mul(fine, 0.38)), 0.43, 0.62, 0.0, 0.85))
    burnt = g.mix(ash, g.vmath("SCALE", (0.034, 0.028, 0.026), scale=g.range(own[1], 0, 1, 0.55, 1.7)), (0.34, 0.31, 0.285))
    burnt = g.mix(g.range(d, 0.2, 1.0, 0.0, 0.7), burnt, (0.012, 0.009, 0.008))
    rim = mul(black, g.range(t, 0.54, 0.70, 0.55, 0.0, smooth=True))      # the edge of a flake is still glowing
    e = g.math("ADD", g.math("ADD", mul(g.math("SUBTRACT", 1.0, flake), k.get("glow", 0.55)), mul(mul(flake, crack), mul(heat, 2.1))), mul(rim, 0.45))
    b = g.node("ShaderNodeBsdfPrincipled", {
        "Base Color": g.mix(black, glow, burnt), "Roughness": g.mixf(black, g.math("ADD", g.range(mid, 0.3, 0.7, 0.58, 0.76), mul(powder, 0.3), clamp=True), 0.93), "Specular IOR Level": g.mixf(black, 0.28, 0.22), "Emission Color": g.mix(flake, glow, fire_), "Emission Strength": e,
        "Subsurface Weight": mul(g.math("SUBTRACT", 1.0, flake), 0.35), "Subsurface Scale": 0.03, "Subsurface Radius": (1.0, 0.35, 0.10),
        "Normal": g.bump(_sum(g, (black, 1.0), (mul(black, own[2]), 0.45), (mid, 0.40), (mul(black, fine), 0.32), (mul(g.math("SUBTRACT", 1.0, black), fine), 0.20), (mul(g.math("SUBTRACT", 1.0, black), soot), -0.10), (mul(g.math("SUBTRACT", 1.0, black), hair), -0.30)), 0.62, 0.0075)})
    g.out(b)
    return m


def hide(name, rough=0.56, grain=230, worn=0.5):
    """Leather and rubber for boots, belts and gloves: fine grain, creases, paler where it rubs, dust in the corners."""
    m, g = core.material(name)
    if g is None:
        return m
    p, d, e = g.attr("rest"), g.attr("deep", "Fac"), g.attr("edge", "Fac")
    c, big, mid = _varied(g, p, g.attr("skin"), 8, 0.12, (1.04, 1.0, 0.93))
    w = g.vmath("ADD", p, g.vmath("SCALE", g.noise(60, 2, 0.5, p, color=True), scale=0.006))
    cell = g.range(g.node("ShaderNodeTexVoronoi", {"Scale": grain, "Vector": w}, feature="DISTANCE_TO_EDGE").outputs[0], 0.0, 0.10, smooth=True)
    crease = g.range(g.math("ABSOLUTE", g.math("SUBTRACT", g.noise(15, 3, 0.55, p), 0.5)), 0.0, 0.022, smooth=True)
    c = g.mix(g.math("MULTIPLY", g.range(e, 0.20, 0.90, smooth=True), g.range(mid, 0.35, 0.62, 0.15, worn)), c, g.vmath("ADD", g.vmath("SCALE", c, scale=1.25), (0.10, 0.09, 0.075)))
    c = g.mix(g.range(d, 0.15, 0.95, 0.0, 0.62), c, g.vmath("MULTIPLY", c, (0.42, 0.37, 0.33)))
    c = g.mix(g.math("MULTIPLY", g.math("SUBTRACT", 1.0, crease), 0.22), c, g.vmath("SCALE", c, scale=0.6))
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": g.range(mid, 0.3, 0.7, rough - 0.10, rough + 0.12), "Specular IOR Level": 0.38,
                                            "Normal": g.bump(_sum(g, (cell, 0.40), (crease, 0.55), (mid, 0.6), (big, 0.8)), 0.34, 0.0032)})
    g.out(b)
    return m


def lantern(name="Lantern", strength=1.0):
    """The lamp at the end of a feeler: a light behind a thin, speckled skin, bright in the middle and deep in colour at the rim."""
    m, g = core.material(f"{name}{strength:g}")
    if g is None:
        return m
    p, c, side = g.attr("rest"), g.attr("skin"), g.node("ShaderNodeLayerWeight", {"Blend": 0.42}).outputs["Facing"]
    n = g.noise(75, 3, 0.62, p)
    e = g.mix(g.range(side, 0.0, 0.85, smooth=True), g.vmath("ADD", c, (0.10, 0.10, 0.05)), g.vmath("MULTIPLY", c, (0.80, 0.55, 0.42)))
    g.out(g.node("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": 0.38, "Specular IOR Level": 0.35, "Normal": g.bump(n, 0.45, 0.003), "Emission Color": e,
                                              "Emission Strength": g.math("MULTIPLY", g.math("MULTIPLY", g.range(side, 0.0, 1.0, 1.0, 0.30), g.range(n, 0.32, 0.68, 0.72, 1.12)), strength)}))
    return m


# ---------------------------------------------------------------- bugs

def _crawler(n, r, gap, shrink=0.35, first=0.17):
    """Centres (y, radius) of the segments that trail behind."""
    return [(first + gap * i, r * (1 - shrink * ((i + 1) / n) ** 2)) for i in range(n)]


def caterpillar(s, n=5, plump=1.0):
    """A soft, velvety caterpillar: folds between the segments, a dark line along the back, rows of little warts with a few long hairs."""
    c, c2, belly, feet_c = s.get("colour", "#86c63f"), s.get("colour2", "#f2c12e"), s.get("belly", "#eef2b4"), s.get("shoe", "#e0662c")
    r = 0.155 * plump
    ch = _crawler(n, r, 0.185)
    e = ellipsoid((0, 0.0, 0.160), v3(0.192, 0.182, 0.158) * plump).join(ellipsoid((0, -0.012, 0.352), v3(0.158, 0.148, 0.122) * plump), 0.012)
    head = ellipsoid((0, -0.02, 0.690), (0.250, 0.238, 0.232)).join(both(ellipsoid((0.105, -0.085, 0.600), (0.150, 0.150, 0.125))), 0.09).join(ellipsoid((0, -0.075, 0.560), (0.150, 0.150, 0.095)), 0.07)
    e = e.join(ellipsoid((0, -0.012, 0.462), v3(0.118, 0.112, 0.050) * plump), 0.014).join(head, 0.016)
    for i, (y, q) in enumerate(ch):
        e = e.join(ellipsoid((0, y + 0.02, q * 0.98), (q * 1.06, q * 0.80, q)), 0.014)
    feet = join([both(ellipsoid((q * 0.62, y + 0.02, 0.032), (0.046, 0.050, 0.036))) for y, q in ch] + [both(ellipsoid((0.105, -0.055, 0.032), (0.056, 0.068, 0.036)))])
    e = e.join(feet, 0.014)
    warts = []                                                            # (point on the skin, radius), left side only
    for y, q in ch:
        for a in (28, 72):
            warts.append((v3(np.sin(np.radians(a)) * q * 1.06, y + 0.02, q * 0.98 + np.cos(np.radians(a)) * q), 0.0165 * (0.6 + 0.4 * q / r)))
    for z, w, b in ((0.352, 0.158, 0.148), (0.165, 0.192, 0.182)):
        for a in (102, 146):
            warts.append((v3(np.sin(np.radians(a)) * w * plump, -np.cos(np.radians(a)) * b * plump, z), 0.0165))
    e = e.join(both(join([ellipsoid(p, (q, q, q)) for p, q in warts])), 0.012)
    W, Wr = np.array([p for p, _ in warts]), np.array([q for _, q in warts])
    dark = C(c) * [0.20, 0.42, 0.50]

    def paint(P):
        A = np.abs(P) * [1, 0, 0] + P * [0, 1, 1]
        x, y, z = A[:, 0], P[:, 1], P[:, 2]
        out = np.tile(C(c), (len(P), 1))
        up = np.where(y > 0.09, smoothstep(0.075, 0.0, x + ragged(P, 0.05, 11)) * smoothstep(0.10, 0.2, z), 0)      # the line along the back
        nape = smoothstep(0.09, 0.0, x + ragged(P, 0.05, 11)) * smoothstep(0.02, 0.12, y) * (z > 0.2)
        crown = 0.55 * smoothstep(0.76, 0.94, z + ragged(P, 0.05, 8)) + 0.30 * smoothstep(0.02, 0.20, y) * (z > 0.45)
        out = blend(out, dark, np.clip(np.maximum(0.62 * np.maximum(up, nape), 0.45 * crown), 0, 1))
        out = blend(out, C(belly) * [0.92, 1.0, 0.70], 0.55 * smoothstep(0.71, 0.58, z) * smoothstep(0.02, -0.14, y) * (z > 0.47))       # a paler chin
        b = smoothstep(0.150, 0.080, np.hypot(x, (z - 0.25) * 0.40) + ragged(P, 0.045, 12, 4)) * smoothstep(-0.01, -0.05, y) * smoothstep(0.52, 0.46, z)
        low = smoothstep(0.075, 0.02, z) * (y > 0.05)
        out = blend(out, C(belly), np.maximum(b, 0.8 * low))
        d = (np.linalg.norm(A[:, None] - W[None], axis=2) / Wr[None]).min(1)
        out = blend(out, dark, 0.45 * smoothstep(2.6, 1.7, d))
        out = blend(out, C(c2), smoothstep(1.75, 1.35, d))
        f = smoothstep(0.066, 0.040, z + ragged(P, 0.014, 30)) * (feet(P.astype(F32)) < 0.012)
        return blend(out, C(feet_c), f)

    def setae(f):
        """A few long hairs on every wart."""
        P0, N0 = [], []
        for p, q in warts:
            n_ = unit(p - v3(0, p[1] if p[1] > 0.12 else 0, 0.16 if p[1] > 0.12 else p[2]))
            for i in range(7):
                N0.append(unit(n_ + f.rng.normal(0, 0.36, 3)))
                P0.append(p + N0[-1] * q * 0.8)
        P0, N0 = np.array(P0, F32), np.array(N0, F32)
        near = fur.nearest(f.V, P0)
        for side, k in (("L", 1), ("R", -1)):
            S = fur.grow(P0 * [k, 1, 1], N0 * [k, 1, 1], f.rng.uniform(0.022, 0.052, len(P0)).astype(F32), N0 * [k, 1, 1] + [0, 0.15, 0], f.rng, segs=5, lift=0.9, droop=0.10, wave=0.05, frizz=0.03, clumps=(), strays=0)
            h = fur.curves_object(f"{f.name}_setae.{side}", S, f.coll, f.fuzz_mat, 0.0008, 0.2, C("#8a8a3a"), C("#efe2a0"))
            tri = f.corner_of(near if k > 0 else fur.nearest(f.V, P0 * [k, 1, 1]))
            fur.bind(h, f.body_obj, f.atlas(f.body_obj), tri, np.tile(np.array([1, 0, 0], F32), (len(tri), 1)))
            f.hairs.append(h)
    face_soft = lambda P: 1 - 0.55 * np.exp(-(((P[:, 0]) / 0.17) ** 2 + ((P[:, 2] - 0.60) / 0.12) ** 2)) * (P[:, 1] < 0)
    return dict(shape=e, paint=paint, chain=ch, leg=0.0, face=0.50, face_at=0.672 / 0.922, eye_size=0.175, eye_gap=0.200, eye_height=0.035, mouth_height=-0.225, mouth_width=0.150, arm_at=0.385 / 0.922, arm_r=0.034, arm_len=(0.125, 0.115), hand=0.120,
                lid=c, arm_colour=c, glove=feet_c, rough=0.60, gait="crawl", voxel=0.0092, eyes=s.get("eyes", "#9a5a1e"), fuzz=dict(n=115000, length=0.0098, tip=1.28, tone=1.0, thin=lambda P: 0.45 + 0.55 * face_soft(P), long=lambda P: face_soft(P) * (1 + 0.35 * smoothstep(0.05, 0.2, P[:, 1])), r=0.00052),
                brows=dict(size=0.9, thick=0.85, length=0.85), brow_colour="#2f4a12", extra=[setae],
                feelers=dict(path=[(0.085, -0.02, 0.885), (0.105, -0.03, 0.965), (0.145, -0.045, 1.030), (0.205, -0.075, 1.060)], ball=0.030, r=0.0125, colour="#4a5a1e", tip=feet_c, fuzz=1500))


def grub(s):
    """A plump little larva with a big mouth, the born victim of every accident: baby fat in folds, pale warts on his back and a short, dense velvet all over."""
    c, c2, tip = s.get("colour", "#36b5b0"), s.get("colour2", "#bff0e2"), s.get("tip", "#ffd84a")
    ch = _crawler(3, 0.215, 0.205, 0.55, 0.20)
    trunk = ellipsoid((0, 0.0, 0.235), (0.255, 0.240, 0.235)).bump(rings(0.098, 0.128, 0.0105, -0.18), 0.0125)
    head = ellipsoid((0, -0.020, 0.515), (0.268, 0.245, 0.250)).join(both(ellipsoid((0.112, -0.110, 0.430), (0.152, 0.140, 0.112))), 0.10)
    e = trunk.join(head, 0.020)
    for i, (y, q) in enumerate(ch):
        e = e.join(ellipsoid((0, y + 0.012, q * 0.98), (q * 1.12, q * 0.80, q)), 0.016)
        e = e.join(ellipsoid((0, y - 0.075, q * 0.95), (q * 0.98, q * 0.42, q * 0.93)), 0.012)          # the small roll between two big ones
    spots = [(v3(np.sin(np.radians(a)) * q * 1.10, y + 0.012, q * 0.98 + np.cos(np.radians(a)) * q), r * q / 0.2) for y, q in ch for a, r in ((34, 0.040), (74, 0.030))]
    spots += [(v3(np.sin(np.radians(a)) * 0.255, -np.cos(np.radians(a)) * 0.24, z), r) for z, a, r in ((0.300, 104, 0.034), (0.165, 112, 0.028), (0.250, 146, 0.030))]
    W, Wr = np.array([p for p, _ in spots]), np.array([r for _, r in spots])
    e = e.join(both(join([ellipsoid(p * [1, 1, 1], (r * 0.62,) * 3) for p, r in spots])), 0.022)
    dark = C(c) * [0.30, 0.50, 0.62]

    def paint(P):
        A = np.abs(P) * [1, 0, 0] + P * [0, 1, 1]
        x, y, z = A[:, 0], P[:, 1], P[:, 2]
        back = np.maximum(smoothstep(0.00, 0.20, y + ragged(P, 0.10, 6)) * smoothstep(0.10, 0.26, z), 0.75 * smoothstep(0.62, 0.77, z + ragged(P, 0.08, 6, 3)))
        out = blend(np.tile(C(c), (len(P), 1)), dark, 0.52 * back)
        out = blend(out, C(c2) * [0.80, 1.0, 0.98], 0.42 * smoothstep(0.50, 0.36, z) * smoothstep(0.02, -0.12, y) * (z > 0.30))                           # paler round the mouth
        b = smoothstep(0.185, 0.095, np.hypot(x, (z - 0.170) * 0.78) + ragged(P, 0.060, 10, 4)) * smoothstep(-0.02, -0.08, y) * smoothstep(0.355, 0.315, z)
        out = blend(out, C(c2), 0.95 * np.maximum(b, 0.85 * smoothstep(0.070, 0.015, z + ragged(P, 0.02, 14))))
        d = (np.linalg.norm(A[:, None] - W[None], axis=2) / Wr[None]).min(1) + ragged(P, 0.22, 26, 7)
        out = blend(out, dark, 0.50 * smoothstep(1.55, 1.15, d))
        return blend(out, C(c2) * [1.0, 1.0, 0.86], 0.95 * smoothstep(1.06, 0.80, d))
    calm = lambda P: np.maximum(np.exp(-((P[:, 0] / 0.20) ** 2 + ((P[:, 2] - 0.445) / 0.115) ** 2)), 0.75 * smoothstep(0.20, 0.10, np.hypot(P[:, 0], (P[:, 2] - 0.170) * 0.78)) * smoothstep(0.36, 0.31, P[:, 2])) * (P[:, 1] < 0)       # shorter and thinner round the mouth and on the belly
    return dict(shape=e, paint=paint, lid=c, chain=ch, leg=0.0, face=0.54, face_at=0.69, eye_size=0.180, eye_gap=0.190, eye_height=0.05, mouth_height=-0.235, mouth_width=0.175, arm_at=0.37, arm_r=0.037, arm_len=(0.105, 0.095), hand=0.120, gait="crawl",
                rough=0.56, spec=0.36, sss=0.55, sss_far=0.045, pores=62, bump=0.34, mottle=0.13, fold=(0.32, 0.46, 0.52), blush=0.55, voxel=0.0090, eyes=s.get("eyes", "#8a4a1c"), brow_colour="#0f4a4e", brows=dict(size=0.92, thick=0.80, length=0.80),
                fuzz=dict(n=112000, length=0.0078, tip=1.32, tone=1.05, r=0.00046, lift=0.62, thin=lambda P: 1 - 0.78 * calm(P), long=lambda P: (1 - 0.50 * calm(P)) * (1 + 0.30 * smoothstep(0.62, 0.76, P[:, 2])), flow=v3(0, 0.45, -0.7)),
                feelers=dict(path=[(0.035, 0.02, 0.750), (0.048, 0.0, 0.840), (0.105, -0.05, 0.900)], r=0.0155, colour=c, tip=tip, ball=0.031, fuzz=1700))


def snail(s):
    """A garden snail: wet, cobbled skin with wrinkles, eyes on stalks, a frilled foot, and a shell that has grown turn by turn."""
    c, c2, c3 = s.get("colour", "#e8b98a"), s.get("colour2", "#a8487a"), s.get("colour3", "#f0b458")
    ch = _crawler(4, 0.115, 0.175, 0.60, 0.15)
    e = ellipsoid((0, 0.0, 0.125), (0.160, 0.165, 0.125)).join(curved([(0, 0.30, 0.080), (0, 0.45, 0.066), (0, 0.60, 0.044), (0, 0.735, 0.020)], (0.105, 0.092, 0.064, 0.018), 12, 0.01), 0.07).join(curved([(0, 0.06, 0.10), (0, 0.20, 0.09), (0, 0.32, 0.078)], (0.135, 0.120, 0.104), 8, 0.01), 0.06)
    neck = curved([(0, 0.0, 0.12), (0, -0.035, 0.24), (0, -0.055, 0.36), (0, -0.060, 0.50)], (0.138, 0.124, 0.120, 0.135), 12, 0.02)
    head = ellipsoid((0, -0.065, 0.590), (0.203, 0.178, 0.160)).join(both(ellipsoid((0.094, -0.130, 0.535), (0.122, 0.118, 0.092))), 0.08)
    e = e.join(neck, 0.05).join(head, 0.045)
    stalk = both(curved([(0.078, -0.055, 0.700), (0.104, -0.070, 0.800), (0.126, -0.082, 0.920)], (0.044, 0.034, 0.044), 10, 0.01))
    e = e.join(stalk, 0.035).join(both(sphere((0.130, -0.080, 0.985), 0.080)), 0.022)
    Y, X = np.array([-0.195, -0.178, -0.130, -0.05, 0.05, 0.16, 0.32, 0.48, 0.62, 0.72, 0.775]), np.array([0.0, 0.062, 0.135, 0.183, 0.186, 0.164, 0.142, 0.116, 0.078, 0.036, 0.0])

    def hem(P):
        """The frilled edge of the foot, flat on the ground."""
        x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
        wave = np.sin(y * 2 * np.pi / 0.074 + 1.6 * noise3(P * [0, 1, 0] + np.sign(P[:, :1]) * [0.4, 0, 0], 7, 5))
        w = np.interp(y, Y, X) + 0.0050 * wave
        a, b = np.maximum((x - w) * 0.80, np.maximum(Y[0] - y, y - Y[-1])), np.abs(z - 0.020 - 0.0045 * wave * smoothstep(w - 0.05, w, x)) - 0.006
        return (np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - 0.013).astype(F32)
    e = e.join(Shape(hem, (-0.22, -0.23, -0.01), (0.22, 0.81, 0.06)), 0.020)

    def wrinkles(P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        n = noise3(P, 9, 6)
        a = rings(0.047, 0.205, 0.0075, -0.35)(P + np.stack([0 * n, 0 * n, 0.012 * n], -1)) * smoothstep(0.150, 0.200, z) * smoothstep(0.450, 0.400, z)
        b = rings(0.0235, 0.735, 0.0046, 0.10)(P) * smoothstep(0.715, 0.745, z) * smoothstep(0.905, 0.885, z) * 0.62
        q = (y * 0.85 + z * 0.75 + 0.020 * n) / 0.052
        d = -np.exp(-(((q % 1) - 0.5) / 0.15) ** 2) * smoothstep(0.045, 0.075, z) * smoothstep(0.200, 0.140, z) * smoothstep(-0.06, 0.06, y) * 0.75
        return a + b + d
    e = e.bump(wrinkles, 0.0062)

    # the shell: a tube wound up in a spiral, every turn a little smaller than the last
    cy, cz, R0, open_, most = 0.345, 0.425, 0.190, np.radians(204), 2.75 * 2 * np.pi

    def coil(P):
        """(distance to the shell, turn, angle round the tube, depth of the seam between two turns)"""
        P = np.asarray(P, float)
        x, y, z = P[:, 0], P[:, 1] - cy, P[:, 2] - cz
        a0 = (open_ - np.arctan2(z, y)) % (2 * np.pi)
        D, A, B = [], [], []
        for i in range(-1, 4):
            a = np.clip(a0 + 2 * np.pi * i, 0, most)
            R, sx = R0 * np.exp(-0.135 * a), 1.22 * np.exp(0.145 * a)
            py, pz = y - np.cos(open_ - a) * R, z - np.sin(open_ - a) * R
            out = py * np.cos(open_ - a) + pz * np.sin(open_ - a)
            D.append(np.sqrt((x / sx) ** 2 + py ** 2 + pz ** 2) - 0.742 * R)
            A.append(a)
            B.append(np.arctan2(np.abs(x) / sx, out))
        D, A, B = np.stack(D, 1), np.stack(A, 1), np.stack(B, 1)
        i, r = D.argmin(1), np.arange(len(P))
        d = D[r, i].copy()
        D[r, i] = 9
        return d, A[r, i], B[r, i], np.exp(-((D.min(1) - d) / 0.012) ** 2)

    mouth, r0, down = v3(0, cy + np.cos(open_) * R0, cz + np.sin(open_) * R0), 0.742 * R0, v3(0, -np.sin(open_), np.cos(open_))
    e = e.join(ellipsoid(mouth + down * 0.034, (r0 * 1.14, r0 * 0.96, 0.058), np.stack([v3(1, 0, 0), v3(0, np.cos(open_), np.sin(open_)), down], 1).astype(F32)), 0.045)        # the soft collar the shell sits on

    def shell(f):
        up = np.array([0, 0, f.leg_len])

        def fn(P):
            d, a, b, seam = coil(P - up)
            rib = np.cos(a * 30 + 2.2 * noise3(np.stack([a, 0 * a, 0 * a], -1), 2.2, 3)) * (0.6 + 0.6 * noise3(np.stack([a, 0 * a, 0 * a], -1), 3.1, 8))
            size = np.exp(-0.135 * a)
            d = np.maximum(d, np.where(a < 1.0, (P - up - mouth) @ down, -9.0))                                  # open at the end
            return ((d - 0.0026 * rib * size * (1 - seam) + 0.012 * seam * size - 0.0022 * fbm(P, 16, 3, seed=4)) * 0.85).astype(F32)
        q = Shape(fn, v3(-0.21, cy - 0.36, cz - 0.36) + up, v3(0.21, cy + 0.36, cz + 0.36) + up)
        w = np.linspace(0, 2 * np.pi, 33)
        lip = [mouth + up + down * 0.002 + v3(0, np.cos(open_), np.sin(open_)) * np.cos(t) * r0 * 0.99 + v3(np.sin(t) * r0 * 1.22 * 0.99, 0, 0) for t in w]
        lip = bent(lip, [0.0115] * len(lip), 0.004)
        V, Q = polygonize(q.join(lip, 0.020), 0.0086)
        P = V.astype(float) - up
        _, a, b, seam = coil(P)
        near_lip = smoothstep(0.018, 0.010, lip(V))
        flame = noise3(np.stack([a * 2.6, 0 * a, 0 * a], -1), 1.0, 12) + 0.7 * noise3(np.stack([a * 6.5, b, 0 * a], -1), 1.0, 13)
        gold = smoothstep(0.34, 0.20, np.abs(b - 1.05) + 0.16 * flame) + smoothstep(0.17, 0.08, np.abs(b - 0.22) + 0.05 * flame)
        col = blend(np.tile(C(c2), (len(V), 1)), C(c2) * [0.42, 0.34, 0.55], 0.65 * smoothstep(-0.1, 0.7, flame) + 0.35 * smoothstep(1.6, 2.4, b))
        col = blend(col, C(c3), 0.92 * np.clip(gold, 0, 1))
        old = smoothstep(4.0, 15.0, a + 3 * fbm(P, 9, 3, seed=2))         # the first turns are the oldest: pale and worn
        col = blend(col, C("#e9c9b0"), 0.55 * old)
        col = blend(col, C("#f4dcc0"), 0.90 * near_lip)
        col = col * (1 - 0.45 * seam)[:, None]
        at = f.form(q, V, Q) | dict(grow=(a * 1.0).astype(F32))
        f.solid("shell", V, Q, chitin(f.name, f.k, "shell", rough=0.36, coat=0.30, lines=14, line_deep=1.7, pits=95, pit_share=0.72, mottle=0.16, bump=0.42), bone="seg1", colour=col, attrs={n: (lambda P, x=x: x) for n, x in at.items()})

    def paint(P):
        x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
        out = np.tile(C(c), (len(P), 1))
        dark = C(c) * [0.50, 0.34, 0.30]
        back = np.maximum(smoothstep(-0.03, 0.10, y + ragged(P, 0.08, 7)) * smoothstep(0.10, 0.17, z), 0.70 * smoothstep(0.660, 0.760, z + ragged(P, 0.06, 7, 3)))
        out = blend(out, dark, 0.50 * back)
        out = blend(out, dark * 0.8, 0.50 * smoothstep(0.030, 0.008, np.abs(x - 0.085 + ragged(P, 0.03, 9, 6))) * smoothstep(-0.02, 0.03, y) * smoothstep(0.30, 0.42, z) * (z < 0.80))        # a line from each eye down the neck
        spot = smoothstep(0.30, 0.48, noise3(P, 30, 2)) + 0.8 * smoothstep(0.34, 0.50, noise3(P, 17, 9))
        out = blend(out, dark, 0.42 * np.clip(spot, 0, 1) * (1 - 0.85 * np.exp(-((x / 0.15) ** 2 + ((z - 0.565) / 0.09) ** 2)) * (y < 0)))
        out = blend(out, C("#fbe3c4"), 0.60 * smoothstep(0.19, 0.08, np.hypot(x, (z - 0.550) * 1.35) + ragged(P, 0.03, 9)) * smoothstep(-0.05, -0.12, y))
        out = blend(out, C("#fbe3c4"), 0.55 * smoothstep(0.125, 0.050, x + ragged(P, 0.05, 8, 5)) * smoothstep(-0.02, -0.09, y) * smoothstep(0.050, 0.090, z) * smoothstep(0.50, 0.42, z))       # and a paler front
        out = blend(out, C("#e58a62"), 0.55 * smoothstep(0.058, 0.026, z + ragged(P, 0.012, 20)))
        return blend(out, C("#e08562"), 0.42 * smoothstep(0.76, 0.90, z + ragged(P, 0.05, 9, 7)))
    calm = lambda P: np.exp(-(((P[:, 0]) / 0.150) ** 2 + ((P[:, 2] - 0.545) / 0.085) ** 2)) * (P[:, 1] < 0)
    coarse = lambda P: np.maximum(smoothstep(-0.02, 0.09, P[:, 1]) * smoothstep(0.08, 0.14, P[:, 2]), smoothstep(0.70, 0.76, P[:, 2]) * smoothstep(0.92, 0.88, P[:, 2]))
    return dict(shape=e, paint=paint, lid=c, chain=ch, leg=0.0, face=0.40, face_at=0.58 / 1.06, eye_size=0.210, eye_gap=0.325, eye_height=1.02, eye_depth=0.80, mouth_height=0.0, mouth_width=0.225, crook=0.55, lids=0.72, arm_at=0.365, arm_r=0.025, arm_len=(0.088, 0.080), hand=0.098, gait="glide", extra=[shell],
                hood=1.20, hood_soft=0.50, brow_colour="#c07850", brows=dict(style="ridge", height=0.170, size=1.05, thick=0.62, fat=1.30, out=0.002), eyes=s.get("eyes", "#6a7a2a"), blush=0.55, attrs=dict(calm=calm, coarse=coarse),
                wet=0.75, rough=0.48, bump=0.55, grain=190, sheen=0.10, sss=0.68, sss_far=0.050, mottle=0.12, fold=(0.60, 0.38, 0.32), surface=soft_skin, voxel=0.0088)


def _bug(s, c, head_c, mask_c, mask, marks=None, groove=None, case=None, limb="#2a1c20", collar="#231a20", patch=None, open_=9):
    """What beetle and ladybug share: a ringed belly, a hard head with a softer face, a collar plate, and wing cases that stand a little open over folded wings.
    mask(x, z): distance to the border of the light face. marks(V, col): paints on the wing cases. groove: relief on them."""
    head, limb = s.get("head_colour", head_c), s.get("limb_colour", limb)
    trunk = ellipsoid((0, 0.020, 0.262), (0.230, 0.212, 0.262)).bump(rings(0.076, 0.105, 0.0075), 0.0080)
    neck = ellipsoid((0, 0.036, 0.452), (0.226, 0.202, 0.074))
    hd = ellipsoid((0, -0.040, 0.648), (0.248, 0.226, 0.200)).join(both(ellipsoid((0.100, -0.100, 0.575), (0.142, 0.132, 0.106))), 0.09).join(ellipsoid((0, -0.100, 0.545), (0.140, 0.130, 0.085)), 0.06)
    e = trunk.join(neck, 0.008).join(hd, 0.012)
    light = lambda P: smoothstep(0.013, -0.013, mask(np.abs(P[:, 0]), P[:, 2]) + ragged(P, 0.014, 16)) * smoothstep(0.03, -0.02, P[:, 1])

    def parts(P):
        D = np.stack([q(P.astype(F32)) for q in (trunk, neck, hd)], 1)
        a = smoothstep(0.004, -0.004, D[:, 1] - np.minimum(D[:, 0], D[:, 2]))
        b = smoothstep(0.004, -0.004, D[:, 2] - np.minimum(D[:, 0], D[:, 1]))
        return a, b

    def paint(P):
        n, h = parts(P)
        z = P[:, 2]
        out = np.tile(C(s.get("belly", "#ecd6a2")), (len(P), 1)) * (1 - 0.30 * smoothstep(0.30, 0.02, z) + 0.10 * noise3(P, 9, 3))[:, None]
        out = blend(out, C("#8a5a34"), 0.35 * smoothstep(0.10, 0.22, np.abs(P[:, 0])) * smoothstep(0.4, 0.1, z))
        out = blend(out, C(collar), n)
        if patch:                                                         # two light patches at the shoulders
            out = blend(out, C(patch), n * smoothstep(0.012, -0.012, np.hypot((np.abs(P[:, 0]) - 0.150) / 1.0, (P[:, 1] + 0.05) / 1.6) - 0.052 + ragged(P, 0.016, 20)))
        top = blend(np.tile(C(head), (len(P), 1)), C(head) * 0.55, 0.7 * smoothstep(0.70, 0.84, z + ragged(P, 0.05, 6)))
        face_ = blend(np.tile(C(mask_c), (len(P), 1)), C("#f0806a"), 0.42 * np.exp(-((np.abs(P[:, 0]) - 0.132) ** 2 + (z - 0.578) ** 2) / 0.034 ** 2))
        return blend(out, blend(top, face_, light(P)), h)

    def cases(f):
        up, hinge = v3(0, 0, f.leg_len), v3(0.035, 0.150, 0.530)
        shell = ellipsoid((0, 0.078, 0.285), (0.288, 0.252, 0.302)).cut(ellipsoid((0, 0.040, 0.280), (0.252, 0.236, 0.274)), 0.010)
        shell = keep_below(keep_below(keep_below(shell, (0, 0.050, 0), (0, -1, 0), 0.026), (0.004, 0, 0), (-1, 0, 0), 0.016), (0, 0, 0.014), (0, 0, -1), 0.026)
        if groove:
            shell = shell.bump(groove, 0.0048)
        R = euler(7, -open_, 0)
        q = turned(shell, hinge, R)
        V, Q = polygonize(Shape(lambda P: q(P - up.astype(F32)), q.lo + up, q.hi + up), 0.0076)
        L = (V - up - hinge) @ R + hinge                                  # where it was before it opened
        col = np.tile(C(c), (len(V), 1)) * (1 - 0.22 * smoothstep(0.30, 0.02, L[:, 2]))[:, None]
        if marks:
            col = marks(L, col)
        at = {n: (lambda P, x=x: x) for n, x in f.form(Shape(lambda P: q(P - up.astype(F32)), q.lo + up, q.hi + up), V, Q).items()}
        m = chitin(f.name, f.k, "case", **(case or {}))
        for side in "LR":
            f.solid("case", V, Q, m, bone="spine", side=side, colour=col, attrs=at)
        f.wing(9, 0.40, v3(0.045, 0.200, 0.500) + up, euler(0, 74, 72), "spine", "#5a3a24")
    return dict(shape=e, paint=paint, surface=chitin, attrs=dict(soft=lambda P: np.maximum(0.90 * light(P) * parts(P)[1], 0.60 * (1 - parts(P)[0]) * (1 - parts(P)[1]))), lid=mask_c, leg=0.15, face=0.46, face_at=0.635 / 0.848, eye_size=0.185, eye_gap=0.205, eye_height=0.03, mouth_height=-0.240, mouth_width=0.140,
                arm_at=0.46 / 0.848, arm_r=0.027, leg_r=0.031, arm_len=(0.150, 0.140), hand=0.125, joints=True, bristles=260, arm_colour=limb, glove=limb, shoe=limb, rough=0.36, blush=0.0, voxel=0.0084, extra=[cases],
                feelers=dict(path=[(0.075, -0.03, 0.815), (0.115, -0.05, 0.925), (0.200, -0.10, 0.965)], r=0.0125, ball=0.026, rings=9, colour=limb, tip=limb))


def ladybug(s):
    """Red cases with soft black spots, and a light, heart-shaped face in a dark head."""
    spots = [(0.125, 0.455, 0.047), (0.185, 0.300, 0.052), (0.082, 0.315, 0.040), (0.130, 0.150, 0.047), (0.012, 0.505, 0.050)]

    def marks(L, col):
        for i, (x, z, r) in enumerate(spots):
            q = np.hypot(np.abs(L[:, 0]) - x, L[:, 2] - z) + ragged(L, 0.010, 22, i)
            col = blend(col, C(s.get("spot", "#1c1518")), smoothstep(r + 0.007, r - 0.007, q))
        return col
    heart = lambda x, z: flat_cone(x, z, (0.092, 0.668), 0.122, (0.0, 0.530), 0.092)
    return _bug(s, s.get("colour", "#cf1d18"), "#251c24", "#f3cfa8", heart, marks, patch="#f3dfb0", case=dict(rough=0.30, coat=0.45)) | dict(brow_colour="#2a1a1e", brows=dict(size=0.88, thick=0.55, arch=1.5, length=0.72), eyes=s.get("eyes", "#6a3a1c"))


def beetle(s):
    """The king of the garden, if you ask him: violet armour that turns blue and green with the light, and a great forked horn."""
    c, c2 = s.get("colour", "#4a2fb4"), s.get("horn_colour", "#e0a030")
    lines = lambda P: np.minimum(np.cos(P[:, 0] / np.sqrt(np.clip(1 - ((P[:, 2] - 0.285) / 0.33) ** 2, 0.08, 1)) * 2 * np.pi / 0.052), 0.2) * smoothstep(0.02, 0.10, P[:, 2])
    egg_ = lambda x, z: flat_cone(x, z, (0.070, 0.662), 0.138, (0.0, 0.535), 0.115)
    d = _bug(s, c, s.get("head_colour", "#4a35a4"), "#a48be0", egg_, groove=lines, case=dict(shift="#18a890", rough=0.28, coat=0.5, metal=0.35), collar="#33227c", limb="#231634")

    def horn(f):
        up = v3(0, 0, f.leg_len)
        P = [v3(0, -0.150, 0.790), v3(0, -0.255, 0.900), v3(0, -0.285, 1.030), v3(0, -0.225, 1.140)]
        h = curved([p + up for p in P], (0.064, 0.050, 0.037, 0.030), 16)
        fork = lambda q, r: both(curved([P[-1] + v3(*x) + up for x in q], r, 12))
        h = h.join(fork(((0, 0, -0.004), (0.036, -0.006, 0.030), (0.066, -0.002, 0.070), (0.076, 0.010, 0.118), (0.068, 0.022, 0.152)), (0.028, 0.0215, 0.0165, 0.0115, 0.0035)), 0.012)
        h = h.join(fork(((0.052, -0.004, 0.046), (0.090, -0.016, 0.060), (0.122, -0.022, 0.092)), (0.0150, 0.0112, 0.0032)), 0.008)
        t = lambda V: V[:, 2] - f.leg_len
        h = h.bump(lambda V: np.cos((t(V) - 0.45 * V[:, 1]) * 2 * np.pi / 0.030) * smoothstep(1.06, 0.86, t(V)), 0.0026)
        o, V, Q = f.shaded("horn", h, 0.0062, chitin(f.name, f.k, "horn", rough=0.36, pits=60), side=None, bone="head", colour=lambda V: blend(np.tile(C("#5a3410"), (len(V), 1)), blend(np.tile(C(c2), (len(V), 1)), C("#4a240c"), 0.92 * smoothstep(1.165, 1.265, t(V) + 0.55 * np.abs(V[:, 0]) + ragged(V, 0.016, 30))), smoothstep(0.80, 1.02, t(V) + ragged(V, 0.04, 20))))
        f.top = 1.296 + f.leg_len
    d["extra"] = d["extra"] + [horn]
    return d | dict(arm_r=0.036, leg_r=0.038, hand=0.145, build="strong", eye_height=-0.01, brow_colour="#2a1a5c", brows=dict(size=1.05, thick=1.15), eyes=s.get("eyes", "#c8761a"))


def ant(s):
    """Small, hard and never tired: rust-red armour in three parts with fine golden hairs."""
    c = s.get("colour", "#9c3a1e")
    abdomen = ellipsoid((0, 0.055, 0.200), (0.168, 0.196, 0.200)).bump(rings(0.082, 0.140, 0.0065, 0.35), 0.0075)
    chest = ellipsoid((0, 0.012, 0.430), (0.098, 0.092, 0.074))
    head = ellipsoid((0, -0.020, 0.690), (0.226, 0.206, 0.186)).join(both(ellipsoid((0.092, -0.085, 0.612), (0.132, 0.122, 0.100))), 0.09).join(ellipsoid((0, -0.090, 0.580), (0.125, 0.120, 0.080)), 0.06)
    e = abdomen.join(ellipsoid((0, 0.03, 0.372), (0.048, 0.048, 0.030)), 0.014).join(chest, 0.012).join(head, 0.014)

    def paint(P):
        z = P[:, 2]
        out = blend(np.tile(C(c), (len(P), 1)), C(c) * [0.42, 0.34, 0.40], np.maximum(0.80 * smoothstep(0.30, 0.06, z + ragged(P, 0.05, 9)), 0.55 * smoothstep(0.76, 0.88, z + ragged(P, 0.05, 7))))
        out = blend(out, C("#d9793c"), 0.60 * smoothstep(0.17, 0.09, np.hypot(P[:, 0], (z - 0.615) * 1.15) + ragged(P, 0.03, 9)) * smoothstep(0.0, -0.08, P[:, 1]))
        return blend(out, C(c) * 0.35, 0.7 * np.exp(-((z - 0.500) / 0.018) ** 2) * (np.hypot(P[:, 0], P[:, 1]) < 0.12))
    soft = lambda P: 0.55 * smoothstep(0.20, 0.10, np.hypot(P[:, 0], P[:, 2] - 0.62)) * (P[:, 1] < 0)
    return dict(shape=e, paint=paint, surface=chitin, attrs=dict(soft=soft), lid=c, leg=0.20, face=0.44, face_at=0.672 / 0.876, eye_size=0.188, eye_gap=0.200, eye_height=0.04, mouth_height=-0.225, mouth_width=0.135, arm_at=0.50, arm_r=0.021, leg_r=0.025, arm_len=(0.170, 0.160),
                hand=0.115, foot=0.85, rough=0.47, coat=0.12, spec=0.42, pit_share=0.62, bump=0.30, blush=0.25, joints=True, bristles=110, bristle_colour="#cf8248", limb_voxel=0.0072, voxel=0.0104, eyes=s.get("eyes", "#5a2c12"), brow_colour="#8a3a1a", brows=dict(size=0.90, thick=0.62, length=0.85),
                bristle=dict(n=760, length=0.023, colour="#d68a4e", r=0.0007, where=lambda P: 1.0 - smoothstep(0.07, 0.0, P[:, 1]) * (P[:, 2] > 0.5)),
                feelers=dict(path=[(0.075, -0.05, 0.845), (0.130, -0.08, 0.970), (0.165, -0.10, 0.990), (0.265, -0.15, 0.950)], r=0.0125, rings=7, colour="#6a2412", tip="#3a140c"))


def bee(s):
    """A bumblebee: velvet face, a big soft collar, dark bands in the fur, clear wings and two balls of pollen."""
    c, dark = s.get("colour", "#f0a816"), s.get("colour2", "#2a1a14")
    head = ellipsoid((0, -0.030, 0.632), (0.240, 0.220, 0.196)).join(both(ellipsoid((0.098, -0.095, 0.560), (0.138, 0.128, 0.104))), 0.09).join(ellipsoid((0, -0.095, 0.530), (0.135, 0.130, 0.082)), 0.06)
    e = ellipsoid((0, 0.060, 0.240), (0.206, 0.210, 0.240)).join(ellipsoid((0, 0.015, 0.430), (0.165, 0.155, 0.080)), 0.03).join(head, 0.018).join(round_cone((0, 0.13, 0.08), (0, 0.195, -0.02), 0.050, 0.007), 0.03)
    lean = lambda P: P[:, 2] - 0.35 * (P[:, 1] - 0.06) + ragged(P, 0.022, 14)

    def paint(P):
        z, y = P[:, 2], P[:, 1]
        k = np.maximum(smoothstep(0.036, 0.022, np.abs(lean(P) - 0.285)), np.maximum(smoothstep(0.036, 0.022, np.abs(lean(P) - 0.165)), smoothstep(0.055, 0.035, lean(P) - 0.03))) * (z < 0.40)
        out = blend(np.tile(C(c), (len(P), 1)), C("#ffd98a"), 0.55 * smoothstep(0.66, 0.50, z) * (y < 0.02) * (z > 0.36))
        out = blend(out, C(c) * [0.80, 0.52, 0.35], 0.55 * smoothstep(0.70, 0.83, z + ragged(P, 0.06, 7)))
        out = blend(out, C("#ffdc98"), 0.90 * np.exp(-((z - 0.448) / 0.040) ** 2))
        return blend(out, C(dark), k)
    collar = lambda P: np.exp(-((P[:, 2] - 0.455) / 0.050) ** 2)
    near_face = lambda P: smoothstep(0.22, 0.12, np.hypot(P[:, 0], P[:, 2] - 0.62)) * (P[:, 1] < -0.05) * (P[:, 2] > 0.49)
    long = lambda P: (1.15 + 1.9 * collar(P) + 0.8 * (P[:, 2] < 0.40) + 0.9 * smoothstep(0.76, 0.83, P[:, 2])) * (1 - 0.62 * near_face(P))

    def pollen(f):
        for i, (q, r) in enumerate(((v3(0.030, 0.012, -0.004), 0.034),)):
            b = ellipsoid(f.knee + q, v3(r * 0.95, r * 0.95, r * 1.15)).bump(lambda P: noise3(P, 70, 4) + 0.5 * noise3(P, 150, 6), 0.0035)
            f.shaded("pollen", b, 0.0052, soft_skin("Pollen", dict(colour="#f7b21c", rough=0.8, bump=0.5)), weights=lambda V: f.leg_weights(V), colour=C("#f2a01c"))
    return dict(shape=e, paint=paint, lid=c, leg=0.14, face=0.46, face_at=0.622 / 0.828, eye_size=0.190, eye_gap=0.200, eye_height=0.04, mouth_height=-0.235, mouth_width=0.140, arm_at=0.47, arm_r=0.023, leg_r=0.028, arm_len=(0.135, 0.125), hand=0.118, arm_colour=dark, foot=0.85, rough=0.62,
                gait="hover", joints=True, bristles=420, limb_fuzz=0, voxel=0.0090, eyes=s.get("eyes", "#6a3812"), brow_colour="#3a2010", brows=dict(style="feather", size=0.95, thick=0.9, length=0.9), extra=[pollen],
                fuzz=dict(n=112000, length=0.0125, tip=1.22, tone=1.0, r=0.00058, long=long, lift=0.62, segs=4, thin=lambda P: 1 - 0.85 * near_face(P), clumps=((26, 0.42, 1.3), (6, 0.25, 1.5))),
                wings=dict(at=[(0.055, 0.15, 0.46), (0.055, 0.17, 0.38)], size=[0.50, 0.36], turn=[(0, -28, 24), (0, 6, 34)]), feelers=dict(path=[(0.07, -0.05, 0.80), (0.10, -0.08, 0.905), (0.17, -0.14, 0.95)], r=0.0115, ball=0.024, rings=8, colour=dark, tip=dark))


def fly(s):
    """Nosy, bristly and in need of a bath: metal-green armour, huge red eyes and a snout that has to touch everything."""
    c = s.get("colour", "#2f6a4c")
    head = ellipsoid((0, -0.030, 0.620), (0.232, 0.212, 0.190)).join(ellipsoid((0, -0.100, 0.525), (0.140, 0.130, 0.085)), 0.08)
    e = ellipsoid((0, 0.070, 0.225), (0.196, 0.215, 0.225)).bump(rings(0.080, 0.150, 0.0065, -0.30), 0.0080).join(ellipsoid((0, 0.020, 0.425), (0.165, 0.165, 0.090)), 0.016).join(head, 0.014)

    def paint(P):
        z = P[:, 2]
        out = np.tile(C(c), (len(P), 1)) * (0.85 + 0.35 * smoothstep(0.05, 0.40, z))[:, None]
        out = blend(out, C("#1d2f33"), 0.65 * smoothstep(0.52, 0.40, z) * smoothstep(0.34, 0.40, z) + 0.5 * smoothstep(0.72, 0.82, z))
        out = blend(out, C("#9aa884"), 0.75 * smoothstep(0.19, 0.10, np.hypot(P[:, 0], (z - 0.545) * 1.2) + ragged(P, 0.03, 9)) * smoothstep(0.0, -0.08, P[:, 1]) * (z > 0.44))
        dirt = smoothstep(0.18, 0.42, fbm(P, 7, 4, seed=5) + 0.25 * smoothstep(0.25, 0.0, z))
        return blend(out, C("#5a4630"), 0.62 * dirt)
    soft = lambda P: np.maximum(0.65 * smoothstep(0.19, 0.10, np.hypot(P[:, 0], P[:, 2] - 0.55)) * (P[:, 1] < 0), 0.7 * smoothstep(0.18, 0.42, fbm(P, 7, 4, seed=5)))

    def snout(f):
        z = f.leg_len
        P = [v3(0, -0.215, 0.592 + z), v3(0, -0.285, 0.584 + z), v3(0, -0.330, 0.545 + z)]
        q = curved(P, (0.038, 0.027, 0.026), 10).bump(lambda V: np.cos((V[:, 1] + 0.5 * V[:, 2]) * 2 * np.pi / 0.017), 0.0016)
        q = q.join(ellipsoid(P[-1] + v3(0, -0.004, -0.014), (0.046, 0.040, 0.024), (24, 0, 0)), 0.010).cut(ellipsoid(P[-1] + v3(0, -0.016, -0.038), (0.026, 0.020, 0.012), (24, 0, 0)), 0.010)
        o, V, Q = f.shaded("snout", q, 0.0052, f.skin_mat, side=None, bone="head", colour=lambda V: blend(np.tile(C("#3a4a3c"), (len(V), 1)), C("#b0625a"), smoothstep(-0.305, -0.335, V[:, 1])), attrs=dict(soft=lambda V: np.full(len(V), 0.8, F32)))
    return dict(shape=e, paint=paint, surface=chitin, attrs=dict(soft=soft), shift="#2a5aa8", shift_light=1.7, metal=0.38, rough=0.40, coat=0.16, lid="#6f7f62", leg=0.14, face=0.46, face_at=0.610 / 0.810, eye_size=0.238, eye_gap=0.232, eye_height=0.085, mouth_height=-0.235, mouth_width=0.150, arm_at=0.47, arm_r=0.022, leg_r=0.026,
                arm_len=(0.135, 0.125), hand=0.118, arm_colour="#1f2a2a", foot=0.85, blush=0.0, eyes=s.get("eyes", "#a01c14"), eyes_inner="#ff7a3a", iris=0.74, gait="hover", joints=True, bristles=520, voxel=0.0090, brow_colour="#141a18", brows=dict(size=0.85, thick=0.9, length=1.2),
                bristle=dict(n=950, length=0.042, r=0.0011, where=lambda P: np.maximum(smoothstep(0.02, 0.08, P[:, 1]), smoothstep(0.70, 0.78, P[:, 2])) * 1.0 + 0.10), extra=[snout],
                wings=dict(at=[(0.055, 0.15, 0.46), (0.055, 0.17, 0.38)], size=[0.50, 0.34], turn=[(0, -28, 24), (0, 6, 34)], colour="#2a2420"), feelers=dict(path=[(0.055, -0.10, 0.795), (0.070, -0.14, 0.850), (0.110, -0.19, 0.880)], r=0.0110, ball=0.018, colour="#1f2a2a", tip="#1f2a2a"))


# ---------------------------------------------------------------- aliens and monsters

def _spots(P, c, c2, scale=9, seed=3, lo=0.10, hi=0.20):
    k = smoothstep(lo, hi, fbm(P, scale, 2, seed=seed))[:, None] * smoothstep(-0.06, 0.05, P[:, 1])[:, None]
    return C(c) * (1 - k) + C(c2) * k


def cyclops(s):
    """One big eye, a warm heart and two left feet: a plush giant with spots, bare paws and lamps on his feelers."""
    c, c2, pale = C(s.get("colour", "#8a5fd6")), C(s.get("colour2", "#5a37a8")), C(s.get("belly", "#d9c8ff"))
    e = ellipsoid((0, 0, 0.30), (0.300, 0.255, 0.300)).join(ellipsoid((0, -0.01, 0.62), (0.265, 0.235, 0.265)), 0.12)
    belly = lambda P: smoothstep(0.185, 0.130, np.hypot(P[:, 0], (P[:, 2] - 0.215) * 0.86) + ragged(P, 0.030, 11)) * smoothstep(0.0, -0.05, P[:, 1])
    muzzle = lambda P: np.exp(-((P[:, 0] / 0.17) ** 2 + ((P[:, 2] - 0.474) / 0.075) ** 2)) * smoothstep(0.0, -0.08, P[:, 1])
    spots = [((0.160, 0.120, 0.790), 0.050), ((-0.110, 0.150, 0.785), 0.040), ((0.02, 0.215, 0.700), 0.046), ((-0.235, 0.02, 0.700), 0.036), ((0.225, 0.110, 0.655), 0.045), ((0.255, 0.05, 0.400), 0.050), ((-0.265, 0.02, 0.350), 0.042), ((-0.225, 0.13, 0.480), 0.045),
             ((0.02, 0.250, 0.420), 0.060), ((0.165, 0.200, 0.250), 0.045), ((-0.130, 0.215, 0.255), 0.052), ((0.280, 0.04, 0.215), 0.034), ((-0.02, 0.235, 0.560), 0.034)]
    near = lambda P: np.min([np.linalg.norm(P - np.array(q), axis=1) / r for q, r in spots], 0)

    def paint(P):
        out = blend(np.tile(c, (len(P), 1)), c * [0.78, 0.72, 0.90], 0.6 * smoothstep(0.0, 0.18, P[:, 1] + ragged(P, 0.10, 6)))
        out = blend(out, c2 * 0.82, 0.92 * smoothstep(1.12, 0.88, near(P) + ragged(P, 0.25, 16)))
        out = blend(out, blend(np.tile(c, (len(P), 1)), pale, 0.55), 0.75 * muzzle(P))
        return blend(out, pale, belly(P))

    def flow(P):
        """How his coat lies: away from the eye, down the sides, up into a tuft on the crown."""
        q = P - np.array([0, -0.22, 0.66])
        q = q / np.maximum(np.linalg.norm(q, axis=1), 1e-6)[:, None]
        hd = smoothstep(0.42, 0.56, P[:, 2])[:, None]
        return hd * (q * [1.0, 0.55, 1.0] + [0, 0.10, -0.30]) + (1 - hd) * np.array([0, 0.05, -1.0]) + np.stack([0.25 * P[:, 0], 0 * P[:, 0], 0 * P[:, 0]], -1)
    eye_near = lambda P: smoothstep(0.235, 0.165, np.linalg.norm((P - [0, -0.18, 0.648]) * [1, 0.55, 1], axis=1))
    long = lambda P: (1.0 + 0.55 * smoothstep(0.80, 0.885, P[:, 2]) + 0.25 * smoothstep(0.02, 0.18, P[:, 1])) * (1 - 0.52 * eye_near(P)) * (1 - 0.58 * muzzle(P)) * (1 - 0.30 * belly(P))

    def paws(f):
        """Blunt pale nails."""
        n = f.palm
        for tag, p, j, t, _ in f.finger_shapes():
            d, q = unit(t - j), t + unit(t - j) * f.hs * 0.050 - n * f.hs * 0.055
            horns(f, f"nail_{tag}{round(float(p[1]) * 1000)}", [([q - d * 0.008, q + d * 0.007, q + d * 0.017 + n * 0.004], (0.0115, 0.0098, 0.0050))], f"{tag}2.*", colour="#efe3f7", base="#6a4a8a", ring=0.02, voxel=0.0042, side="LR", lines=150)
        x, q = f.foot_x, f.k["foot"]
        toes = [([(x + (i - 1) * 0.038 * q + 0.008, (-0.136 + 0.014 * abs(i - 1)) * q, 0.036 * q), (x + (i - 1) * 0.039 * q + 0.008, (-0.150 + 0.014 * abs(i - 1)) * q, 0.028 * q), (x + (i - 1) * 0.040 * q + 0.008, (-0.156 + 0.014 * abs(i - 1)) * q, 0.016 * q)], (0.0160, 0.0140, 0.0070)) for i in range(3)]
        horns(f, "toenails", toes, "foot.*", colour="#efe3f7", base="#6a4a8a", ring=0.02, voxel=0.0050, side="LR", lines=150)
    return dict(shape=e, paint=paint, lid=s.get("colour", "#8a5fd6"), one_eye=True, eye_size=0.255, eye_gap=0.0, eye_height=0.03, face=0.56, face_at=0.70, mouth_height=-0.302, mouth_width=0.21, lid_short=0.88, leg=0.15, turn=(0.225, 0.405), leg_r=0.062, arm_r=0.046, arm_len=(0.19, 0.18), hand=0.170, finger=0.128, foot=1.35, arm_at=0.50, eyes=s.get("eyes", "#cf7f10"), eyes_inner="#ffc84c",
                rough=0.62, sss=0.30, fold=(0.55, 0.42, 0.60), blush=0.35, glove=s.get("colour2", "#5a37a8"), shoe=s.get("colour2", "#5a37a8"), extra=[paws], brow_colour="#2e1a66", brows=dict(size=1.45, thick=1.5, height=0.225, length=1.25, hairs=1700),
                fuzz=dict(n=94000, length=0.0235, tip=1.45, tone=1.16, r=0.00080, lift=0.46, segs=4, droop=0.10, long=long, flow=flow, thin=lambda P: 1 - 0.45 * eye_near(P) - 0.35 * muzzle(P), clumps=((30, 0.50, 1.3), (8, 0.30, 1.5)), frizz=0.13),
                feelers=dict(path=[(0.13, 0.0, 0.84), (0.17, 0.0, 0.94), (0.20, -0.03, 1.02)], r=0.020, ball=0.044, colour=s.get("colour", "#8a5fd6"), tip="#ffc93a", glow=0.85, fuzz=2600))


def visitor(s):
    """Small body, large mind: the classic guest from the stars, thin-skinned and curious, in a neat suit that his mother sewed."""
    c, suit, pale = s.get("colour", "#7fd6a0"), s.get("colour2", "#2e4fa8"), s.get("glove", "#e9eef5")
    torso = ellipsoid((0, 0.0, 0.215), (0.165, 0.130, 0.215)).join(round_cone((0, 0, 0.36), (0, 0, 0.50), 0.060, 0.062), 0.03)
    brain = ellipsoid((0, 0.0, 0.795), (0.310, 0.270, 0.255)).join(both(ellipsoid((0.095, 0.055, 0.880), (0.200, 0.200, 0.165))), 0.045)             # two halves of a big brain show through
    e = torso.join(brain.join(ellipsoid((0, -0.05, 0.60), (0.180, 0.165, 0.130)), 0.14), 0.03)
    e = e.bump(lambda P: (-np.exp(-((P[:, 2] - 0.497 + 0.25 * P[:, 1]) / 0.0065) ** 2) - np.exp(-((P[:, 2] - 0.468 + 0.15 * P[:, 1]) / 0.0060) ** 2)) * smoothstep(0.100, 0.080, np.hypot(P[:, 0], P[:, 1])), 0.0045)
    crown = lambda P: np.maximum(smoothstep(0.84, 1.00, P[:, 2]), smoothstep(-0.02, 0.16, P[:, 1]) * smoothstep(0.56, 0.72, P[:, 2]))

    def paint(P):
        x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
        out = blend(np.tile(C(c), (len(P), 1)), C("#4aa585"), 0.62 * smoothstep(0.15, 0.85, crown(P) + ragged(P, 0.30, 6)))
        out = blend(out, C("#d2f5d2"), 0.60 * np.exp(-((x / 0.15) ** 2 + ((z - 0.610) / 0.085) ** 2)) * (y < 0))
        out = blend(out, C("#5fb0a0"), 0.40 * smoothstep(0.545, 0.500, z))                   # in the shade of the chin
        return blend(out, C(suit) * 0.35, smoothstep(0.415, 0.400, z))

    def dress(f):
        up, z0, x = np.array([0, 0, f.leg_len], F32), f.leg_len, f.foot_x
        wool = materials.cloth(f"{f.name}_suit", suit, None, "plain", rough=0.74, sheen=0.45, weave=1.4, u=0.30)
        skin_, gold = hide("PaleHide"), materials.metal("SuitGold", "#e2a93a", 0.30)
        at = lambda q, *u: Shape(lambda P: q(P - up), q.lo + up, q.hi + up)
        pipe = C(pale)
        # jacket and trousers in one
        body = at(torso).grow(0.0125)
        legs = both(round_cone(f.hip + v3(-0.006, 0, 0.030), v3(x, 0.004, f.ankle + 0.022), f.rl * 1.34, f.rl * 1.02))
        whole = keep_below(keep_below(body.join(legs, 0.030), (0, 0, z0 + 0.418), (0, 0, 1), 0.006), (0, 0, f.ankle + 0.006), (0, 0, -1), 0.006)
        zb = z0 + 0.142

        def creases(P):
            """Cloth gathers at the belt, under the arms, at the knees and over the boots."""
            q, z = P * [1, 1, 4.2], P[:, 2]
            n = noise3(q, 7.5, 21) + 0.5 * noise3(q, 15, 22)
            m = np.exp(-((z - zb) / 0.050) ** 2) + 0.8 * np.exp(-(((z - z0 - 0.315) / 0.055) ** 2 + ((np.abs(P[:, 0]) - 0.125) / 0.055) ** 2)) + 0.9 * np.exp(-((z - f.knee[2]) / 0.040) ** 2) + np.exp(-((z - f.ankle - 0.030) / 0.022) ** 2) + 0.22
            return n * np.clip(m, 0, 1.1)
        lines = [lambda P: np.abs(P[:, 1] - 0.004) + 9 * (P[:, 2] < f.hip[2] - 0.02), lambda P: np.abs(P[:, 2] - (z0 + 0.338) - 0.25 * np.abs(P[:, 0])) + 9 * (P[:, 2] < z0 + 0.2), lambda P: np.abs(P[:, 0]) + 9 * (P[:, 2] < zb)]
        seam = lambda P: np.min([q(P) for q in lines], 0)
        whole = whole.bump(lambda P: creases(P) - 0.55 * np.exp(-(seam(P) / 0.0042) ** 2), 0.0062)
        V, Q = polygonize(whole, 0.0072)
        P = V.astype(float)
        m = np.where(P[:, 0] < 0, -1, 1)
        lw, bw = f.leg_weights(P * np.stack([m, 1 + 0 * m, 1 + 0 * m], -1)), f.body_weights(V)
        th = (1 - lw["hips"]) * smoothstep(-0.004, 0.036, np.abs(P[:, 0]))
        W = {b: w * (1 - th) for b, w in bw.items()}
        for side, on in (("L", m > 0), ("R", m < 0)):
            for b in ("leg", "shin"):
                W[f"{b}.{side}"] = lw[f"{b}.*"] / np.maximum(1 - lw["hips"], 1e-6) * th * on
        cl = dict(girth=lambda V: np.full(len(V), 0.14, F32), seam=lambda V: -np.minimum(seam(V.astype(float)), 1).astype(F32), fold=lambda V: np.clip(0.9 * creases(V.astype(float)), -0.9, 0.7).astype(F32))
        core.set_attr(f.solid("suit", V, Q, wool, W, colour=C(suit), attrs=cl).data, "cloth", V, "FLOAT_VECTOR")
        # sleeves
        S, E, H, r, u_, d = f.shoulder, f.elbow, f.wrist, f.ra, f.up_dir, f.fo_dir
        arm = round_cone(S - u_ * 0.032, E, r * 1.38, r * 1.20).join(round_cone(E, H, r * 1.20, r * 1.10), 0.02)
        arm = keep_below(arm, H - d * 0.012, d, 0.005)

        def tucks(P):
            t = (P - E) @ unit(u_ + d)
            return (noise3(P * [3.0, 3.0, 3.2], 8, 5) + 0.5 * np.cos(t * 2 * np.pi / 0.019)) * np.exp(-(t / 0.034) ** 2) + 0.35 * noise3(P * [2, 2, 3.4], 8, 9) + 0.7 * np.exp(-(((P - H) @ d + 0.030) / 0.020) ** 2) * noise3(P * [1, 1, 4], 11, 3)
        arm = arm.bump(tucks, 0.0052)
        V, Q = polygonize(arm, 0.0062)
        a = unit(np.cross(u_, v3(0, 0, 1)))
        b = np.cross(u_, a)
        cl = dict(girth=lambda V: np.full(len(V), 0.036, F32), seam=lambda V: np.full(len(V), -1.0, F32), fold=lambda V: np.clip(0.9 * tucks(V.astype(float)), -0.9, 0.7).astype(F32))
        for side in "LR":
            o = f.solid("sleeve", V, Q, wool, f.arm_weights(V, fingers=False), colour=C(suit), side=side, attrs=cl)
            core.set_attr(o.data, "cloth", np.stack([(V - E) @ a, (V - E) @ b, (V - E) @ u_], -1), "FLOAT_VECTOR")
        # gloves and boots
        glove = f.hand_shape().join(keep_below(round_cone(H - d * 0.046, H + d * 0.012, r * 1.46, r * 1.05), H - d * 0.044, -d, 0.005).cut(round_cone(H - d * 0.060, H - d * 0.030, r * 1.30, r * 1.12), 0.003), 0.012)
        glove = glove.join(ring(H - d * 0.040, d, r * 1.40, 0.0062), 0.003)
        V, Q = polygonize(glove, 0.0058)
        w = f.arm_weights(V)
        w["hand.*"] = w["hand.*"] + w.pop("arm.*") + w.pop("fore.*")
        form = f.form(glove, V, Q)
        for side in "LR":
            f.solid("glove", V, Q, skin_, w, colour=pipe, side=side, attrs={n: (lambda P, x=x: x) for n, x in form.items()})
        boot = ellipsoid((x + 0.004, -0.044, 0.046), (0.060, 0.104, 0.050), (0, 0, 5)).join(round_cone((x, 0.010, 0.046), (x, 0.006, 0.112), 0.056, 0.0545), 0.03)
        boot = keep_below(boot, (0, 0, 0.122), (0, 0, 1), 0.005).cut(round_cone((x, 0.006, 0.106), (x, 0.006, 0.15), 0.0465, 0.052), 0.004).join(ring((x, 0.006, 0.118), (0, 0, 1), 0.0555, 0.0068), 0.003)
        boot = keep_below(boot, (0, 0, 0), (0, 0, -1), 0.006).bump(lambda P: -np.exp(-((P[:, 2] - 0.021) / 0.0032) ** 2) - 0.7 * np.exp(-((P[:, 1] + 0.082 - 0.5 * (P[:, 2] - 0.05)) / 0.0036) ** 2) * (P[:, 2] > 0.03), 0.0042)
        sole = lambda V: smoothstep(0.0235, 0.0195, V[:, 2])
        f.shaded("boot", boot, 0.0062, skin_, bone="foot.*", colour=lambda V: blend(np.tile(pipe, (len(V), 1)), C("#3c4658"), sole(V)))
        # collar, belt with buckle, badge
        zc = z0 + 0.414
        rx, y0, y1 = girth(body, zc, 1.0)
        f.shaded("collar", ring((0, (y0 + y1) / 2, zc), (0, 0.10, 1), (rx + (y1 - y0) / 2) / 2 + 0.004, 0.0165), 0.0060, skin_, side=None, weights=lambda V: f.body_weights(V), colour=pipe)
        belt = keep_below(keep_below(body.grow(0.0085), (0, 0, zb + 0.0185), (0, 0, 1), 0.006), (0, 0, zb - 0.0185), (0, 0, -1), 0.006)
        f.shaded("belt", limit(belt, (-1, -1, zb - 0.02), (1, 1, zb + 0.02)), 0.0060, skin_, side=None, weights=lambda V: f.body_weights(V), colour=pipe * [0.80, 0.80, 0.86])
        y = f.front(0, zb, body)
        q = rounded_box((0, y - 0.0100, zb), (0.031, 0.0075, 0.0245), 0.007).cut(rounded_box((0, y - 0.0180, zb), (0.019, 0.0060, 0.0125), 0.004), 0.002).join(capsule((-0.017, y - 0.0145, zb), (0.012, y - 0.0145, zb), 0.0032), 0.001)
        f.shaded("buckle", q, 0.0034, gold, side=None, weights=lambda V: f.body_weights(V), colour=C("#e2a93a"))
        zs = z0 + 0.268
        y = f.front(0, zs, body)
        tilt = unit(v3(0.0, -1.0, 0.18))
        badge = ellipsoid((0, y - 0.002, zs), (0.041, 0.0080, 0.041)).join(ring((0, y - 0.0065, zs), tilt, 0.041, 0.0048), 0.002)
        badge = badge.join(ellipsoid((0, y - 0.0085, zs), (0.0185, 0.0110, 0.0185)), 0.001).join(ring((0, y - 0.0125, zs), unit(v3(0.35, -0.52, 1.0)), 0.0285, 0.0032, 0.55), 0.001)              # a planet with a ring
        f.shaded("badge", badge, 0.0032, gold, side=None, weights=lambda V: f.body_weights(V), colour=C("#e2a93a"))
    return dict(shape=e, paint=paint, surface=soft_skin, lid=c, leg=0.20, face=0.60, face_at=0.70, eye_size=0.205, eye_gap=0.205, eye_shape=(1.0, 0.85, 1.22), eye_height=0.04, mouth_height=-0.255, mouth_width=0.122, grin=0.85, reach=0.105, turn=(0.425, 0.505), arm_at=0.31, arm_r=0.034, leg_r=0.042, arm_len=(0.165, 0.155), hand=0.135,
                own_limbs=True, eyes=s.get("eyes", "#2a1a58"), eyes_inner="#8f6cf0", iris=0.80, wet=0.34, rough=0.56, sss=0.40, sss_far=0.024, pores=118, bump=0.36, mottle=0.13, fold=(0.42, 0.60, 0.55), attrs=dict(veins=crown, calm=lambda P: np.exp(-((P[:, 0] / 0.16) ** 2 + ((P[:, 2] - 0.60) / 0.10) ** 2)) * (P[:, 1] < 0)),
                veins=dict(scale=5.5, colour=(0.42, 0.66, 0.80), much=0.62), freckles=dict(scale=58, share=0.30, size=0.40, colour=(0.45, 0.62, 0.50), much=0.60), blush=0.42, voxel=0.0075, brow_colour="#3f9476", brows=dict(style="ridge", shape=soft_brow(1.0, 1.05), size=0.95, thick=0.80, out=0.004), extra=[dress],
                feelers=dict(path=[(0.10, 0.0, 1.03), (0.13, 0.0, 1.12), (0.18, -0.02, 1.19)], r=0.013, ball=0.034, colour="#58b08c", tip="#7fe9f5", glow=1.1))


def _dir(d, front=(0, -1, 0)):
    """Rotation whose second axis points along d (for boxes and ellipsoids that lie along a limb)."""
    d = unit(np.asarray(d, float))
    a = unit(np.cross(d, np.asarray(front, float)))
    return np.stack([a, d, np.cross(a, d)], 1).astype(F32)


def stone(name, k):
    """Granite: speckled, chalky on worn edges, dark in the cracks, dust and lichen on top, and fire down in some of the cracks ("shine")."""
    m, g = core.material(f"{name}_skin")
    if g is None:
        return m
    p, d, e, sh = g.attr("rest"), g.attr("deep", "Fac"), g.attr("edge", "Fac"), g.attr("shine", "Fac")
    c, big, mid = _varied(g, p, g.attr("skin"), 5, 0.20, (1.10, 1.0, 0.88))
    speck = g.node("ShaderNodeTexVoronoi", {"Scale": 310, "Vector": g.vmath("ADD", p, g.vmath("SCALE", g.noise(160, 2, 0.6, p, color=True), scale=0.006))})
    kind = g.sep(speck.outputs["Color"])[0]
    c = g.mix(g.math("MULTIPLY", g.math("GREATER_THAN", kind, 0.84), 0.34), c, g.vmath("ADD", g.vmath("SCALE", c, scale=1.4), (0.08, 0.075, 0.07)))        # light and dark grains
    c = g.mix(g.math("MULTIPLY", g.math("LESS_THAN", kind, 0.18), 0.42), c, g.vmath("SCALE", c, scale=0.32))
    rough = g.noise(34, 9, 0.68, p)
    c = g.mix(g.range(rough, 0.35, 0.62), g.vmath("SCALE", c, scale=0.72), c)
    c = g.mix(g.math("MULTIPLY", g.range(e, 0.25, 0.85, smooth=True), g.range(mid, 0.35, 0.6, 0.25, 0.75)), c, g.vmath("ADD", g.vmath("SCALE", c, scale=1.35), (0.075, 0.068, 0.060)))
    c = g.mix(g.range(d, 0.15, 0.9, 0.0, 0.88), c, g.vmath("SCALE", c, scale=0.22))
    up = g.sep(g.node("ShaderNodeNewGeometry").outputs["Normal"])[2]
    c = g.mix(g.math("MULTIPLY", g.range(up, 0.35, 0.95, smooth=True), g.range(big, 0.35, 0.65, 0.10, 0.60)), c, C(k.get("dust", "#a39684")))
    hair = g.range(g.node("ShaderNodeTexVoronoi", {"Scale": 13, "Vector": g.vmath("ADD", p, g.vmath("SCALE", g.noise(9, 3, 0.6, p, color=True), scale=0.30))}, feature="DISTANCE_TO_EDGE").outputs[0], 0.0, 0.030)
    h = _sum(g, (rough, 1.0), (g.noise(120, 4, 0.7, p), 0.30), (hair, 0.20))
    fire = g.ramp(sh, [(0.0, (0.55, 0.03, 0.0)), (0.45, tuple(C(k["glow_colour"]) * [1.0, 0.62, 0.35])), (0.85, tuple(C(k["glow_colour"]))), (1.0, (1.0, 0.72, 0.28))])
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": g.range(rough, 0.3, 0.7, 0.92, 0.74), "Specular IOR Level": 0.32, "Normal": g.bump(h, 0.75, 0.007),
                                            "Emission Color": fire, "Emission Strength": g.math("MULTIPLY", g.math("POWER", sh, 1.4), k.get("glow", 5.0))})
    g.out(b)
    return m


def lava(name, k):
    """Glowing rock deep inside: brightest where "shine" is 1, with a dark skin that has cracked here and there."""
    m, g = core.material(name)
    if g is None:
        return m
    p, sh, hot = g.attr("rest"), g.attr("shine", "Fac"), C(k["glow_colour"])
    n = g.noise(26, 6, 0.66, p)
    t = g.math("MULTIPLY", sh, g.range(n, 0.34, 0.60, 0.12, 1.0, smooth=True))
    c = g.ramp(t, [(0.0, (0.02, 0.004, 0.0)), (0.30, (0.50, 0.025, 0.0)), (0.70, tuple(hot * [1.0, 0.62, 0.35])), (1.0, tuple(hot))])
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": (0.03, 0.02, 0.018), "Roughness": 0.9, "Emission Color": c, "Emission Strength": g.range(t, 0.0, 1.0, 0.7, k.get("glow", 3.4))})
    g.out(b)
    return m


def golem(s):
    """A giant of broken rock with a warm heart: huge shoulders and fists, a small head low between them, moss on his back and fire deep in the cracks."""
    c, c2 = s.get("colour", "#77707c"), s.get("colour2", "#94867a")
    box, k_glow = rounded_box, dict(glow_colour=s.get("glow_colour", "#ff8a1c"))
    e = box((0, 0.02, 0.135), (0.225, 0.165, 0.125), 0.09).join(box((0, 0.0, 0.300), (0.270, 0.195, 0.125), 0.10), 0.03).join(box((0, 0.015, 0.520), (0.365, 0.235, 0.175), 0.13), 0.04)
    e = e.join(ellipsoid((0, 0.140, 0.680), (0.300, 0.190, 0.185)), 0.05).join(both(box((0.400, 0.030, 0.660), (0.165, 0.180, 0.150), 0.10, (0, 20, 0))), 0.02)
    skull = box((0, -0.150, 0.822), (0.170, 0.155, 0.118), 0.070).join(box((0, -0.285, 0.884), (0.158, 0.046, 0.030), 0.024, (14, 0, 0)), 0.030)
    jaw = box((0, -0.214, 0.688), (0.198, 0.148, 0.074), 0.052).join(box((0, -0.310, 0.648), (0.100, 0.060, 0.040), 0.034), 0.03)
    cheeks = both(box((0.136, -0.250, 0.752), (0.050, 0.070, 0.028), 0.024, (0, 16, 14)))
    head = skull.join(jaw, 0.030).join(cheeks, 0.024)
    trunk = e.cut(head.grow(0.013), 0.012)
    e = trunk.join(head)
    heart = v3(0, -0.20, 0.47)
    calm = lambda P: smoothstep(1.10, 0.94, np.linalg.norm((P - [0, -0.30, 0.740]) / [0.285, 0.27, 0.225], axis=1)) * smoothstep(0.070, 0.045, head(np.asarray(P, F32)))

    def warm(P):
        """How hot he is inside: near the heart most of all, now and then farther out."""
        q = np.exp(-(np.linalg.norm((P - heart) * [1, 0.8, 1], axis=1) / 0.40) ** 2)
        return np.clip(q * 1.15 + 0.60 * smoothstep(-0.05, 0.45, noise3(P, 4.5, 77)), 0, 1)

    def embers(f, tag, smooth, weights, z, sink, side=None, voxel=0.013, more=None):
        """The fire itself: a smooth glowing body a little smaller than the rock, seen only through the cracks."""
        smooth = smooth.grow(-sink)
        if side is None:
            smooth = smooth.join(round_cone(v3(0, 0.04, 0.58 + z), v3(0, -0.13, 0.80 + z), 0.120, 0.095), 0.02)
        V, Q = polygonize(smooth, voxel, 2)
        q = warm(V.astype(float) - [0, 0, z])
        q = q if more is None else np.maximum(q, more(V))
        if side is None:
            q = q * (1 - 0.62 * np.exp(-((V[:, 2] - z - 0.600) / 0.050) ** 2))                                # under the chin the gap is wide: only a dull glow there
        m = lava("Lava", k_glow)
        for x in (side or [None]):
            f.solid(tag, V, Q, m, weights(V), side=x, attrs=dict(shine=lambda P: q.astype(F32)))

    def rock(P, plate, away, tone, calm_=0.0):
        """Colour of the stone: every plate has its own tone, the hollows are darker, moss and lichen sit where rain would keep them wet."""
        q = blend(np.tile(C(c), (len(P), 1)), C(c2), np.clip(0.45 + 0.5 * tone[plate] + 0.35 * fbm(P, 4, 3, seed=6), 0, 1) * (1 - calm_) + 0.45 * calm_)
        q = q * (1 + 0.16 * tone[plate] * (1 - calm_))[:, None]
        lichen = smoothstep(0.30, 0.42, fbm(P, 13, 3, seed=12)) * smoothstep(-0.05, 0.25, noise3(P, 3.5, 8))
        return blend(q, C("#a9a878"), 0.55 * lichen * (1 - calm_))

    def moss_at(P, N, wet):
        """0..1: thick on what looks up and back, and down in the cracks beside it."""
        return smoothstep(0.02, 0.30, 0.95 * N[:, 2] + 0.35 * N[:, 1] - 0.72 + 0.75 * fbm(P, 5.5, 3, seed=31) + 0.35 * wet)

    def paint_on(f):
        """Colours, fire and moss need to know the plates; they are painted once those are laid."""
        up = np.array([0, 0, f.leg_len])
        o, V = f.body_obj, f.V_rest
        i, away = f.plates.at(V)
        P, quiet = V.astype(float) - up, calm(V - up)
        N = fur.vertex_normals(V, fur.triangulate(f.Q))
        col = rock(P, i, away, f.plates.tone, quiet)
        m = moss_at(P, N, smoothstep(2.5, 0.8, away)) * (1 - smoothstep(0.0, 0.4, quiet)) * (1 - f.lining)
        col = blend(col, C("#4c5f1e") * 0.75, 0.85 * m)
        lips = f.lips[:, None] * 0.35
        col = col * (1 - lips) + col * [0.62, 0.50, 0.48] * lips
        col = blend(col, C("#4a1208"), f.lining)
        f.tint = col
        core.set_attr(o.data, "skin", core.rgba(col), "FLOAT_COLOR")
        core.set_attr(o.data, "shine", np.maximum(0.8 * warm(P) * smoothstep(-0.008, -0.034, f.plates.base(V)) * (1 - quiet), f.lining * (0.04 + 0.42 * smoothstep(0.02, 0.13, V[:, 1] - f.mouth["c"][1]) * (0.35 + 0.65 * smoothstep(0.05, -0.09, V[:, 2] - f.mouth["c"][2])))))
        embers(f, "fire", f.plates.base.cut(ellipsoid(v3(0, -0.34, 0.76) + up, (0.30, 0.24, 0.24)), 0.02), lambda V: f.body_weights(V, bend=True), f.leg_len, 0.032)
        f.fuzz("moss", o, f.V, f.Q, 34000, lambda q: 0.008 + 0.010 * smoothstep(-0.2, 0.6, noise3(q, 9, 4)), lambda q: blend(np.tile(C("#5f7a1f"), (len(q), 1)), C("#a3ad3c"), smoothstep(-0.4, 0.6, noise3(q, 12, 14))),
               smoothstep(0.35, 0.9, m), lift=0.8, r=0.0011, tip=1.35, clumps=((30, 0.45, 1.3), (8, 0.3, 1.5)), frizz=0.22)
        _sprout(f, v3(0.375, 0.02, 0.795) + up, "spine")

    def limbs(f):
        """Boulders for arms and legs, held together by nothing but goodwill."""
        S, E, W, r, u_, f_ = f.shoulder, f.elbow, f.wrist, f.ra, f.up_dir, f.fo_dir
        L1, L2 = np.linalg.norm(E - S), np.linalg.norm(W - E)
        upper = box((S + E) / 2, (r * 1.02, L1 * 0.56, r * 1.02), r * 0.62, _dir(u_))
        fore = box(E + f_ * L2 * 0.62, (r * 1.62, L2 * 0.58, r * 1.42), r * 0.75, _dir(f_)).join(box(E + f_ * L2 * 0.14, (r * 1.10, L2 * 0.24, r * 1.05), r * 0.6, _dir(f_)), 0.05)
        x, z, up = f.foot_x, f.ankle, f.leg_len
        leg = box((x, 0.0, (f.hip[2] + z) / 2 + 0.01), (f.rl * 1.05, f.rl * 1.05, (f.hip[2] - z) / 2 + 0.03), f.rl * 0.6)
        foot = box((x + 0.012, -0.045, 0.062), (0.112, 0.150, 0.062), 0.045, (0, 0, 6)).join(join([box((x + 0.012 + (i - 1) * 0.074, -0.185 + 0.014 * abs(i - 1), 0.042), (0.034, 0.040, 0.042), 0.026) for i in range(3)]), 0.012)
        _stone_hands(f, rock)
        whole = lambda b: lambda P: {b: np.ones(len(P))}
        for tag, j, q in (("elbow", E, r * 1.05), ("knee", f.knee, f.rl * 0.96)):                                                                 # a round stone in the joint: however he bends, no gap opens
            ball = ellipsoid(j, (q, q, q)).bump(lambda P: 0.8 * fbm(P, 13, 4, seed=9) - 0.8 * smoothstep(0.05, 0.4, noise3(P, 27, 5)), 0.0070)
            V, Q = polygonize(ball, 0.0092, 2)
            col, form = rock(V.astype(float), np.zeros(len(V), int), None, np.array([-0.35])), f.form(ball, V, Q)
            for side in "LR":
                f.solid(tag, V, Q, f.skin_mat, whole("arm.*" if tag == "elbow" else "leg.*")(V), colour=col, side=side, attrs={n: (lambda P, x=x: x) for n, x in form.items()})
        # every boulder is a closed body on a bone of its own, so nothing is torn or pulled long between two that move apart
        for tag, body, n, seed, bones in (("arm", upper, 8, 5, whole("arm.*")), ("fore", fore, 14, 6, whole("fore.*")), ("leg", keep_below(leg, f.knee, (0, 0, -1), 0.02), 6, 8, whole("leg.*")),
                                          ("shin", keep_below(leg, f.knee, (0, 0, 1), 0.02), 6, 9, whole("shin.*")), ("foot", keep_below(foot, (0, 0, 0), (0, 0, -1), 0.01), 10, 9, whole("foot.*"))):
            high = tag in ("arm", "fore")
            near = lambda V: np.exp(-(np.linalg.norm(V - (E if high else f.knee), axis=1) / (r * 2.0)) ** 2)
            if high:
                embers(f, tag + "fire", body, bones, up, 0.026, "LR", 0.014, near)
            q = Plates(body, n, seed, flat=0.60, gap=0.0062, depth=0.040, most=0.020, chips=0.007)
            sh = q.shape()
            V, Q = polygonize(sh, 0.0100, 2)
            V = relax(V, Q, smoothstep(2.6, 1.6, q.at(V)[1]))
            i, away = q.at(V)
            P, N = V.astype(float), fur.vertex_normals(V, fur.triangulate(Q))
            col = rock(P, i, away, q.tone)
            wet = moss_at(P, N, smoothstep(2.5, 0.8, away)) * high
            col = blend(col, C("#4c5f1e") * 0.75, 0.8 * wet)
            fire = 0.3 * np.maximum(warm(P - [0, 0, up if high else 0]), near(P)) * smoothstep(-0.006, -0.028, q.base(V)) * (P[:, 2] > z * 0.6)
            at = {n: (lambda P, x=x: x) for n, x in (f.form(sh, V, Q) | dict(shine=fire.astype(F32))).items()}
            for side in "LR":
                o = f.solid(tag, V, Q, f.skin_mat, {b: w[i] for b, w in bones(q.P).items()}, colour=col, side=side, attrs=at)
                if wet.max() > 0.5:
                    f.fuzz(tag + "moss", o, V, Q, 1800, 0.013, C("#7d8f2c"), smoothstep(0.35, 0.9, wet), side=side, lift=0.8, r=0.0011, tip=1.35, clumps=((30, 0.45, 1.3),), frizz=0.22)

    def brow(L, H):
        """A broken slab: thick at the nose, thin at the temple."""
        q = box((-0.42 * L, -H * 0.1, H * 0.05), (L * 0.50, H * 1.55, H * 1.05), H * 0.42, (0, 7, -5)).join(box((0.38 * L, 0.0, -H * 0.10), (L * 0.58, H * 1.25, H * 0.80), H * 0.36, (0, 15, 5)), H * 0.12)
        return q.bump(lambda P: 0.8 * fbm(P, 26, 4, seed=2) - 0.9 * smoothstep(0.0, 0.4, noise3(P, 45, 5)), H * 0.42)
    return dict(shape=e, head=head, trunk=trunk, drop=0.45, colour=c, surface=stone, plates=dict(n=54, seed=11, flat=0.75, gap=0.0068, depth=0.048, calm=calm), extra=[paint_on, limbs], limbs=True, own_limbs=True, leg=0.165, face=0.42, face_at=0.785 / 0.94, eye_size=0.132, eye_gap=0.190, eye_height=0.075, eye_depth=0.98,
                hood=1.22, hood_soft=0.45, splay=5, project=2, mouth_height=-0.250, mouth_width=0.215, arm_at=0.655 / 0.94, arm_in=-0.075, arm_r=0.092, leg_r=0.098, arm_len=(0.180, 0.205), hand=0.285, finger=0.168, foot=1.55, leg_gap=0.70, glow_colour=s.get("glow_colour", "#ff8a1c"), glow=1.6, girth=1.55,
                eyes=s.get("eyes", "#e8801a"), eyes_inner="#ffcf78", brow_colour="#6b626c", brows=dict(style="ridge", shape=brow, size=1.45, thick=2.0, height=0.108, out=0.044), blush=0.0, voxel=0.0100, fine=1.9, relief=0.020)


def _stone_hands(f, rock):
    """Fists of loose boulders: the back of the hand and two stones for every finger. Each hangs on its own bone and does not bend."""
    d, n, a, W, hs = f.fo_dir, f.palm, f.across, f.wrist, f.hs
    R = np.stack([a, d, n], 1).astype(F32)
    parts = [("hand", rounded_box(W + d * hs * 0.26, v3(0.300, 0.300, 0.215) * hs, 0.13 * hs, R)), ("hand", rounded_box(W + d * hs * 0.02 - n * hs * 0.05, v3(0.235, 0.17, 0.20) * hs, 0.12 * hs, R))]
    for tag, p, j, t, _ in f.finger_shapes():
        q = hs * f.k["finger"] * (1.12 if tag == "th" else 1.0)
        for i, (x, y) in enumerate(((p, j), (j, t))):
            e = unit(y - x)
            parts.append((f"{tag}{i + 1}", rounded_box((x + y) / 2 + e * q * 0.10, (q * 1.02, np.linalg.norm(y - x) * 0.5 + q * 0.42, q * 0.94), q * 0.58, np.stack([unit(np.cross(e, n)), e, np.cross(unit(np.cross(e, n)), e)], 1).astype(F32))))
    M, own, n = [], [], 0
    for i, (_, p) in enumerate(parts):                                    # every stone is a closed body, so nothing is pulled long when the fist opens
        chip = p.bump(lambda P: 0.7 * fbm(P, 11, 4, seed=3 + i) - 0.8 * smoothstep(0.05, 0.4, noise3(P, 24, 5)) + 0.25 * noise3(P, 60, 6), 0.0075)
        V, Q = polygonize(chip, 0.0082, 2)
        M.append((V, Q + n, f.form(chip, V, Q)))
        own += [i] * len(V)
        n += len(V)
    V, Q, own = np.concatenate([m[0] for m in M]), np.concatenate([m[1] for m in M]), np.array(own)
    form = {k: np.concatenate([m[2][k] for m in M]) for k in M[0][2]}
    wts = {}
    for i, (b, _) in enumerate(parts):
        wts[b + ".*"] = wts.get(b + ".*", 0) + (own == i) * 1.0
    col = rock(V.astype(float), own, None, np.random.default_rng(6).uniform(-1, 1, len(parts)))
    for side in "LR":
        f.solid("hand", V, Q, f.skin_mat, wts, colour=col, side=side, attrs={n_: (lambda P, x=x: x) for n_, x in form.items()})


def _sprout(f, p, bone, size=1.0):
    """A small plant that has found a home in a crack: three leaves and a yellow flower."""
    stem, leaf = [], []
    for a, ln, tilt in ((20, 0.075, 0.75), (150, 0.060, 0.9), (265, 0.066, 0.8)):
        d = unit(v3(np.cos(np.radians(a)) * tilt, np.sin(np.radians(a)) * tilt, 1.0))
        q = p + d * ln * 0.55 * size
        stem.append(round_cone(p - v3(0, 0, 0.02), q, 0.0034, 0.0024))
        leaf.append(ellipsoid(q + d * 0.030 * size, v3(0.0155, 0.034, 0.0035) * size, _dir(d + v3(0, 0, -0.35), v3(0, 0, 1))))
    top = p + v3(0.012, -0.022, 0.115) * size
    stem.append(curved([p - v3(0, 0, 0.02), p + v3(-0.006, -0.004, 0.06) * size, top], (0.0036, 0.0026), 8))
    m = materials.painted("LeafSkin", 0.45, 0.1, 0.2, 40, sss=0.2)
    f.mesh("sprout", join(stem, 0.003), 0.0030, m, bone=bone, colour=C("#6d8f2e"))
    V, Q = polygonize(join(leaf), 0.0040)
    f.solid("leaves", V, Q, m, bone=bone, colour=blend(np.tile(C("#5f9430"), (len(V), 1)), C("#a8c84a"), smoothstep(-0.5, 0.6, noise3(V, 60, 2))))
    n = unit(v3(0.1, -0.62, 0.75))
    R = _dir(n, v3(1, 0, 0))
    petals = join([ellipsoid(top + (R[:, 0] * np.cos(a) + R[:, 2] * np.sin(a)) * 0.0165 * size, v3(0.0105, 0.0030, 0.0135) * size, np.stack([-R[:, 0] * np.sin(a) + R[:, 2] * np.cos(a), n, R[:, 0] * np.cos(a) + R[:, 2] * np.sin(a)], 1).astype(F32)) for a in np.linspace(0, 2 * np.pi, 6)[:-1]])
    f.mesh("petals", petals, 0.0026, m, bone=bone, colour=C("#fff3d2"))
    f.mesh("pistil", ellipsoid(top + n * 0.003, v3(0.0085, 0.0070, 0.0085) * size, R), 0.0024, m, bone=bone, colour=C("#f0a51c"))


def ember(s):
    """Made of fire: quick temper, warm heart. A crust of charcoal that keeps breaking open, a glowing face and hair that never stops burning."""
    c, hot = s.get("colour", "#d8401c"), s.get("glow_colour", "#ffb02c")
    e = ellipsoid((0, 0, 0.225), (0.180, 0.145, 0.225)).join(sphere((0, -0.01, 0.625), 0.245), 0.06)
    e = e.bump(lambda P: fbm(P, 15, 3, seed=4) * smoothstep(0.52, 0.36, P[:, 2] - 0.8 * P[:, 1]), 0.0105)
    tone = grad((0.0, "#a02414"), (0.35, c), (0.60, s.get("colour2", "#f58a1f")), (0.86, "#ffc84a"))
    heart = lambda P: np.exp(-((P[:, 0] / 0.115) ** 2 + ((P[:, 2] - 0.262) / 0.105) ** 2)) * smoothstep(0.02, -0.04, P[:, 1])

    def paint(P):
        out = tone(P + np.array([0, 0, 0.05]) * fbm(P, 9, 2)[:, None])
        out = blend(out, C(c) * 1.1, 0.8 * smoothstep(0.52, 0.42, P[:, 2]))
        return blend(blend(out, C("#ff8a1e"), smoothstep(0.10, 0.55, heart(P))), C("#ffd05a"), smoothstep(0.50, 0.95, heart(P)))

    def crust(P):
        """Closed on the back and the legs, broken over the heart; the face and the throat glow."""
        x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
        body = smoothstep(0.435, 0.325, z + ragged(P, 0.05, 7)) * (1 - 0.62 * np.exp(-((x / 0.085) ** 2 + ((z - 0.265) / 0.080) ** 2)) * (y < 0))
        head = 0.95 * smoothstep(0.03, 0.17, y + 0.35 * (x - 0.20) + ragged(P, 0.05, 8)) * smoothstep(0.88, 0.76, z)
        return np.clip(np.maximum(body, head), 0, 1)

    def flames(f):
        """Two layers of hair: a bright root that hides the crown, and long soft tongues that lick upwards."""
        z, rng, hair, root = f.leg_len, np.random.default_rng(4), [], []
        for i in range(26):
            q, a = np.sqrt((i + 0.5) / 26), i * 2.39996
            p = v3(np.sin(a) * 0.150 * q, 0.035 - np.cos(a) * 0.135 * q, 0.0)
            p[2] = 0.625 + z + np.sqrt(max(0.245 ** 2 - p[0] ** 2 - (p[1] + 0.01) ** 2, 0.0))
            p = v3(0, -0.01, 0.625 + z) + (p - v3(0, -0.01, 0.625 + z)) * (0.885 - 0.05 * q ** 3)                 # rooted well under the skin
            h = (0.335 - 0.160 * q ** 1.3) * rng.uniform(0.82, 1.18) * (0.62 if p[1] < -0.06 else 1.0)
            out, w = v3(p[0], p[1] - 0.03, 0) / 0.17, rng.uniform(-0.05, 0.05)
            P = [p, p + v3(out[0] * 0.026, out[1] * 0.020 + 0.015, h * 0.36), p + v3(out[0] * 0.020 + w * 0.8, out[1] * 0.016 + 0.045, h * 0.70), p + v3(-out[0] * 0.022 - w * 0.3, 0.050 - out[1] * 0.010, h)]
            r = 0.050 - 0.018 * q ** 2
            hair.append((np.array(P), (r * 0.95, r * 1.08, r * 0.62, 0.004)))
            root.append((np.array([p - v3(0, 0, 0.01), p + (P[1] - p) * 0.75, p + (P[2] - p) * 0.72]), (r * 0.95, r * 0.70, 0.006)))
        for tag, many, vox in (("flamesroot", root, 0.0090), ("flames", hair, 0.0092)):
            V, Q = polygonize(join([curved(P, r, 11, 0.012) for P, r in many], 0.014), vox)
            t, d = np.zeros(len(V)), np.full(len(V), 9.0)
            for P, r in many:                                             # how far along its tongue every point is
                X = spline(P, 14)
                q = np.linalg.norm(V[:, None] - X[None], axis=2) / np.interp(np.linspace(0, 1, 14), np.linspace(0, 1, len(r)), np.maximum(r, 0.02))
                j = q.argmin(1)
                t, d = np.where(q.min(1) < d, j / 13, t), np.minimum(d, q.min(1))
            col = blend(np.tile(C("#ffc23a"), (len(V), 1)), C("#ff7a14"), smoothstep(0.25, 1.0, t))
            skin_ = np.linalg.norm(V - [0, -0.01, 0.625 + z], axis=1) - 0.245
            o = f.solid(tag, V, Q, fire(), {"head": np.ones(len(V))}, colour=col, attrs=dict(burn=lambda P: (t * (0.55 if tag == "flamesroot" else 1.0)).astype(F32), root=lambda P: smoothstep(0.002, 0.042, skin_).astype(F32)))
            o.visible_shadow = False
            o.modifiers.new("Flicker", "NODES").node_group = _flicker()
        f.top = 1.15 + z
        for side in "LR":                                                 # brows of charcoal, lids without cracks
            for tag, n, x in (("brow", "crust", 0.86), ("lidU", "calm", 1.0), ("lidD", "calm", 1.0)):
                b = f.coll.all_objects[f"{f.name}_{tag}.{side}"]
                core.set_attr(b.data, n, np.full(len(b.data.vertices), x, F32))

    def burning(f, V, N):
        """Arms and legs are burnt out, hands and feet glow."""
        arm = V[:, 2].mean() > f.hip[2]
        q = smoothstep(-0.010, 0.045, (V - f.wrist) @ f.fo_dir) if arm else smoothstep(f.ankle + 0.010, f.ankle - 0.040, V[:, 2])
        return dict(crust=1.0 - 0.92 * q)
    return dict(shape=e, paint=paint, surface=coal, attrs=dict(crust=crust, calm=lambda P: np.exp(-((P[:, 0] / 0.170) ** 2 + ((P[:, 2] - 0.600) / 0.120) ** 2)) * (P[:, 1] < 0)), limb_attrs=burning, lid="#ee6a1a", leg=0.20, turn=(0.360, 0.490), lash="#5a1004", face=0.48, face_at=0.72, eye_size=0.180, eye_gap=0.195, mouth_width=0.165, arm_at=0.43, arm_r=0.036, leg_r=0.042, arm_len=(0.170, 0.160), hand=0.140,
                arm_colour="#b8341a", glove="#ff9a24", shoe="#ff9a24", leg_colour="#b8341a", glow_colour=hot, glow=0.52, eyes=s.get("eyes", "#7a1c08"), brow_colour="#3a0d06", brows=dict(style="ridge", shape=soft_brow(1.1, 1.20), size=1.10, thick=1.0, out=0.006), blush=0.0, lip_tint=0.75, toes=0, voxel=0.0085, extra=[flames])


def squid(s):
    """Floats, and has an arm for everything: moist freckled skin that is paler in the face, and two rows of suckers down every arm."""
    c, c2, deep_ = s.get("colour", "#e8628a"), s.get("colour2", "#ffd0dc"), C("#a8285a")
    e = ellipsoid((0, 0, 0.700), (0.300, 0.275, 0.290)).join(ellipsoid((0, 0, 0.470), (0.215, 0.195, 0.105)), 0.10)
    e = e.bump(lambda P: -np.exp(-((P[:, 2] - 0.452 + 0.10 * P[:, 1]) / 0.0070) ** 2) - 0.8 * np.exp(-((P[:, 2] - 0.424 + 0.05 * P[:, 1]) / 0.0060) ** 2), 0.0060)
    T, D = [], []
    for j in range(7):
        a = (j + 0.5) / 7 * 2 * np.pi
        d = np.array([np.sin(a), -np.cos(a), 0])
        D.append(d)
        T.append([d * 0.12 + [0, 0, 0.42], d * 0.19 + [0, 0, 0.29], d * 0.205 + [0, 0, 0.16], d * 0.255 + [0, 0, 0.04]])
    spots = [((0.12, 0.02, 0.965), 0.040), ((-0.09, -0.03, 0.975), 0.028), ((-0.02, 0.10, 0.955), 0.046), ((-0.20, 0.04, 0.890), 0.038), ((0.235, 0.05, 0.850), 0.030), ((0.17, 0.18, 0.830), 0.044), ((-0.14, 0.20, 0.800), 0.048), ((0.03, 0.26, 0.760), 0.040), ((-0.285, 0.04, 0.740), 0.030),
             ((0.285, 0.08, 0.690), 0.036), ((-0.24, 0.16, 0.640), 0.038), ((0.12, 0.25, 0.620), 0.034), ((-0.05, 0.27, 0.600), 0.030), ((0.24, 0.13, 0.550), 0.030)]

    def rosy(P, out):
        """Freckles as big as coins: a dark ring round a paler middle, as they swim in the skin of a squid."""
        r = np.min([np.linalg.norm(P - np.array(q), axis=1) / w for q, w in spots], 0) + ragged(P, 0.16, 18)
        out = blend(out, deep_, 0.62 * smoothstep(1.10, 0.92, r))
        return blend(out, C(c) * [0.98, 0.72, 0.80], 0.75 * smoothstep(0.80, 0.50, r))

    def paint(P):
        x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
        out = blend(np.tile(C(c), (len(P), 1)), deep_, 0.42 * smoothstep(0.80, 0.98, z + 0.5 * y + ragged(P, 0.09, 6)) + 0.30 * smoothstep(0.02, 0.22, y + ragged(P, 0.08, 6, 4)))
        out = blend(out, C(c2), 0.66 * np.exp(-((x / 0.17) ** 2 + ((z - 0.600) / 0.115) ** 2)) * (y < 0))
        out = blend(out, C(c2), 0.55 * smoothstep(0.47, 0.40, z))
        return rosy(P, out)

    def tent(f):
        up = np.array([0, 0, f.leg_len])
        cup = ring((0, 0, 0), (0, 0, 1), 1.0, 0.36).join(ellipsoid((0, 0, -0.22), (0.95, 0.95, 0.26)), 0.10)
        CV, CQ = polygonize(cup, 0.29)
        dry = soft_skin(f"{f.name}_cup", f.k | dict(wet=0.12, rough=0.62, freckles=None, bump=0.2, mottle=0.05, sss=0.08))
        cc = blend(np.tile(C("#ffc4c6"), (len(CV), 1)), C("#b83c68"), smoothstep(0.78, 0.34, np.hypot(CV[:, 0], CV[:, 1])))
        for j, (P, d) in enumerate(zip(T, D)):
            P = [np.asarray(p) + up for p in P] + [d * r + [0, 0, z] + up for r, z in ((0.312, 0.034), (0.352, 0.074), (0.338, 0.118), (0.298, 0.122))]
            rr = np.array([0.077, 0.063, 0.049, 0.035, 0.026, 0.019, 0.013, 0.008])
            V, Q = polygonize(curved(P, rr, 40, 0.004), 0.0082)
            zs = [p[2] for p in P]

            def weights(V):
                b1, b2 = smoothstep(zs[1] + 0.045, zs[1] - 0.045, V[:, 2]), smoothstep(zs[2] + 0.045, zs[2] - 0.045, V[:, 2])
                return {f"t{j}a": 1 - b1, f"t{j}b": b1 - b2, f"t{j}c": b2}
            X = spline(np.array(P), 240)
            r = np.interp(np.linspace(0, 1, 240), np.linspace(0, 1, 8), rr)
            G = np.gradient(X, axis=0)
            G /= np.linalg.norm(G, axis=1)[:, None]
            N = (G[:, 2])[:, None] * d - (G @ d)[:, None] * np.array([0, 0, 1.0])             # the side of the suckers: inside, below, and outside where the tip curls up
            B = np.cross(G, N)
            i = np.linalg.norm(V[:, None] - X[None, ::4], axis=2).argmin(1) * 4
            under = np.einsum("ni,ni->n", (V - X[i]) / r[i][:, None], N[i])
            col = blend(np.tile(C(c), (len(V), 1)), deep_, 0.35 * smoothstep(0.05, 0.25, fbm(V.astype(float), 13, 2, seed=j)) * smoothstep(0.2, -0.4, under))
            col = blend(col, C(c2), np.clip(0.85 * smoothstep(0.10, 0.62, under) + 0.45 * smoothstep(0.16, 0.03, V[:, 2] - up[2]), 0, 0.92))
            f.solid(f"tentacle{j}", V, Q, f.skin_mat, weights(V), colour=col, attrs=dict(coarse=lambda P: smoothstep(0.2, -0.5, under).astype(F32)))
            many, q = [], 34
            while q < 236:
                w = r[q] * 0.27
                for s_ in (1, -1):
                    n = unit(N[q] * np.cos(0.50) + B[q] * s_ * np.sin(0.50))
                    a = unit(np.cross(n, G[q]))
                    many.append(((CV * w) @ np.stack([a, np.cross(n, a), n], 0) + X[q] + n * r[q] * 0.99, CQ))
                L = np.cumsum(np.linalg.norm(np.diff(X[q:], axis=0), axis=1))
                q += 1 + int(np.searchsorted(L, w * 3.0))
            SV, SQ = merged(many)
            f.solid(f"suckers{j}", SV.astype(F32), SQ, dry, weights(SV), colour=np.tile(cc, (len(many), 1)), attrs=dict(calm=lambda P: np.ones(len(P), F32)))
    face_ = lambda P: np.exp(-((P[:, 0] / 0.19) ** 2 + ((P[:, 2] - 0.60) / 0.12) ** 2)) * (P[:, 1] < 0)
    return dict(shape=e, paint=paint, surface=soft_skin, lid=c, leg=0.0, legless=True, face=0.56, face_at=0.675, eye_size=0.185, eye_gap=0.200, mouth_width=0.140, arm_at=0.25, arm_r=0.030, arm_len=(0.19, 0.18), hand=0.120, finger=0.125, tentacles=T, gait="float", eyes=s.get("eyes", "#3a2a8a"), eyes_inner="#9a86f2", extra=[tent],
                wet=0.80, rough=0.46, sss=0.40, sss_far=0.024, turn=(0.400, 0.560), pores=98, bump=0.50, mottle=0.12, fold=(0.55, 0.30, 0.42), attrs=dict(calm=face_, coarse=lambda P: smoothstep(-0.04, 0.12, P[:, 1] + 0.6 * (P[:, 2] - 0.80))), blush=0.50, voxel=0.0086, crook=0.0,
                freckles=dict(scale=46, share=0.42, size=0.42, colour=(0.62, 0.26, 0.42), much=0.70), brow_colour="#a8305f", brows=dict(style="ridge", shape=soft_brow(1.1, 1.10), size=0.98, thick=0.88, height=0.138, out=0.004))


def slime(s):
    """A jumping drop of slime: clear jelly that runs down his sides, with light in the middle, bubbles, and everything he has swallowed today."""
    c, c2 = s.get("colour", "#7be04a"), s.get("colour2", "#e6ff7a")
    e = ellipsoid((0, 0, 0.255), (0.325, 0.305, 0.255)).join(ellipsoid((0, 0, 0.400), (0.228, 0.216, 0.230)), 0.16)
    e = e.join(curved([(0.0, 0.010, 0.570), (0.012, 0.018, 0.640), (0.040, 0.024, 0.694), (0.082, 0.022, 0.708), (0.108, 0.014, 0.690)], (0.095, 0.058, 0.036, 0.022, 0.012), 14, 0.01), 0.07)
    rng = np.random.default_rng(12)

    def skin_at(a, z):
        """The point of the skin at a height, in the direction a (degrees, 0 = front, 90 = his left)."""
        r, d = np.linspace(0.02, 0.5, 240), v3(np.sin(np.radians(a)), -np.cos(np.radians(a)), 0)
        P = d * r[:, None] + v3(0, 0, z)
        return P[np.nonzero(e(P.astype(F32)) < 0)[0].max()]
    runs = []
    for a, z0, z1, r in ((70, 0.52, 0.235, 0.021), (98, 0.55, 0.350, 0.016), (124, 0.54, 0.170, 0.023), (160, 0.56, 0.300, 0.019), (-64, 0.51, 0.320, 0.017), (-86, 0.55, 0.160, 0.022), (-120, 0.54, 0.300, 0.017), (-152, 0.56, 0.210, 0.022)):
        P = [skin_at(a + 3 * np.sin(i * 0.9 + a), z) for i, z in enumerate(np.linspace(z0, z1, 5))]
        runs += [curved(P, (r * 0.35, r * 0.62, r * 0.78), 18, 0.006), ellipsoid(P[-1] - v3(0, 0, r * 0.2), (r * 1.25, r * 1.25, r * 1.75))]
    e = e.join(join(runs, 0.012), 0.022)
    lobes = [(a + rng.uniform(-8, 8), rng.uniform(0.275, 0.350), rng.uniform(0.060, 0.110)) for a in np.arange(0, 360, 24)]
    puddle = ellipsoid((0, 0, 0.012), (0.330, 0.310, 0.040)).join(join([ellipsoid((np.sin(np.radians(a)) * r, -np.cos(np.radians(a)) * r * 0.94, 0.016), (q, q, 0.034)) for a, r, q in lobes], 0.05), 0.05)
    e = limit(keep_below(e.join(puddle, 0.085), (0, 0, 0), (0, 0, -1), 0.02), (-9, -9, 0), (9, 9, 0.722))

    def paint(P):
        z = P[:, 2]
        out = blend(np.tile(C(c) * 0.72, (len(P), 1)), C(c), smoothstep(0.02, 0.35, z + ragged(P, 0.10, 5)))
        return blend(out, C(c2), 0.45 * smoothstep(0.46, 0.70, z + ragged(P, 0.08, 6, 3)))

    def inside(f):
        V, o = f.V_rest.astype(float), f.body_obj
        r = np.minimum(*[np.linalg.norm((V - f.eye * v3(k, 1, 1)) / (f.eye_stretch * f.eye_r), axis=1) for k in (1, -1)])
        m = f.mouth
        q = np.hypot(V[:, 0] / (m["w"] * 1.45), (V[:, 2] - m["c"][2]) / 0.092) + 9 * smoothstep(-0.02, 0.05, V[:, 1])
        core.set_attr(o.data, "clear", (smoothstep(1.55, 2.50, r) * smoothstep(0.95, 1.85, q) * (1 - f.lining)).astype(F32))
        core.set_attr(o.data, "skin", core.rgba(blend(f.tint, C("#123a0a"), f.lining)), "FLOAT_COLOR")
        core.set_attr(o.data, "inner", f.lining.astype(F32))
        # a throat of his own: without it one would look right into the glowing heart
        throat = ellipsoid(v3(0, m["c"][1] + 0.052, m["c"][2] - 0.004), (m["w"] * 1.16, 0.078, 0.060))
        V, Q = polygonize(throat, 0.0085)
        q = V[Q].mean(1)[:, 1] > m["c"][1] + 0.016
        used = np.unique(Q[q])
        new = np.full(len(V), -1)
        new[used] = np.arange(len(used))
        V, Q = V[used], new[Q[q]]
        far = smoothstep(0.02, 0.10, V[:, 1] - m["c"][1])
        t = f.solid("throat", V, Q, materials.wet("Throat", core.hex_lin("#1d5212"), 0.40, bump=0.05, coat=0.3), {"head": np.ones(len(V))})
        face.add_shapes(t, {n: V + (x - V) * (1 - 0.25 * far)[:, None] for n, x in f.shapes(V).items()})
        V = f.V_rest.astype(float)
        o.visible_shadow = False                                          # clear things throw a light shadow: that of the heart alone
        W = lambda V: f.body_weights(V)
        heart = f.S.grow(-0.052).cut(ellipsoid(v3(0, m["c"][1] + 0.060, m["c"][2] - 0.022), (m["w"] * 1.36, 0.108, 0.094)), 0.02)
        V, Q = polygonize(heart, 0.0125, 1)
        z = V[:, 2]
        glow = blend(blend(np.tile(C("#3fae1e"), (len(V), 1)), C("#c8f53a"), smoothstep(0.50, 0.10, z + ragged(V, 0.14, 4))), C("#fff9a0"), 0.65 * np.exp(-((V[:, 0] / 0.20) ** 2 + ((z - 0.14) / 0.11) ** 2)))
        f.solid("heart", V, Q, inner_light("SlimeHeart", 0.85), W, colour=glow)
        ball = polygonize(sphere((0, 0, 0), 1.0), 0.16, 2)
        many, skin = [], f.S
        while len(many) < 46:
            p = v3(rng.uniform(-0.31, 0.31), rng.uniform(-0.30, 0.30), rng.uniform(0.05, 0.64))
            d, b = float(skin(p[None].astype(F32))[0]), rng.choice([0.006, 0.009, 0.012, 0.017, 0.024], p=[0.30, 0.28, 0.22, 0.13, 0.07])
            if -0.070 < d < -b - 0.006 and np.linalg.norm((p - f.eye * v3(np.sign(p[0]), 1, 1))) > 1.7 * f.eye_r + b:
                many.append((ball[0] * b * v3(1, 1, 1.06) + p, ball[1]))
        V, Q = merged(many)
        f.solid("bubbles", V.astype(F32), Q, inner_light("SlimeBubble", 0.35, 0.25, 0.92, 0.85, 0.05), W, colour=C("#f2ffd0"))
        # what he has swallowed: a button, a leaf, a bone
        up = lambda n, a=(1, 0, 0): _dir(unit(v3(*n)), a)
        R = up((-0.55, -0.80, 0.25), (0, 0, 1))
        p = v3(-0.165, -0.150, 0.130)
        disc = ellipsoid(p, (0.040, 0.0085, 0.040), R).cut(ellipsoid(p + R[:, 1] * 0.0095, (0.029, 0.0055, 0.029), R), 0.002)
        for a in range(4):
            t = np.radians(45 + 90 * a)
            disc = disc.cut(capsule(p + (R[:, 0] * np.cos(t) + R[:, 2] * np.sin(t)) * 0.0115 - R[:, 1] * 0.03, p + (R[:, 0] * np.cos(t) + R[:, 2] * np.sin(t)) * 0.0115 + R[:, 1] * 0.03, 0.0046), 0.001)
        f.mesh("button", disc, 0.0036, materials.painted("SlimeButton", 0.35, 0.3), W, colour=C("#e2483a"))
        p, d = v3(0.234, -0.130, 0.165), unit(v3(0.35, 0.10, 0.93))
        leaf = ellipsoid(p, (0.030, 0.056, 0.0045), _dir(d, (0.75, -0.65, 0.0))).join(round_cone(p - d * 0.05, p - d * 0.092, 0.0045, 0.0030), 0.004)
        f.mesh("leaf", leaf, 0.0036, materials.painted("SlimeLeaf", 0.5, 0.1), W, colour=lambda V: blend(np.tile(C("#2f7a24"), (len(V), 1)), C("#c07a2a"), smoothstep(0.0, 0.5, noise3(V, 38, 3))))
        a, b = v3(0.075, 0.185, 0.120), v3(-0.070, 0.200, 0.190)
        d, n = unit(b - a), v3(0, 0, 1)
        bone = round_cone(a, b, 0.0105, 0.0105).join(join([sphere(q + n * k * 0.012 + d * s * 0.004, 0.0155) for q, s in ((a, -1), (b, 1)) for k in (1, -1)]), 0.006)
        f.mesh("bone", bone, 0.0044, materials.painted("SlimeBone", 0.6, 0.1), W, colour=C("#fff6dc"))
    return dict(shape=e, colour=c, paint=paint, surface=jelly, lid_surface=lambda n, k: jelly(n, k, True), lid=c, limbs=False, turn=(0.030, 0.225), face=0.44, face_at=0.378 / float(e.hi[2]), eye_size=0.185, eye_gap=0.195, eye_height=0.05, mouth_height=-0.240, mouth_width=0.180, gait="hop", blush=0.22, extra=[inside],
                hood=1.20, eyes=s.get("eyes", "#6a3aa8"), brow_colour="#4aa822", brows=dict(style="ridge", shape=soft_brow(1.1, 1.25), size=1.08, thick=0.95, out=0.006), voxel=0.0090, relief=0.020)


def spike(s):
    """Broad, armoured, short-tempered: the henchman. A horned lizard on two legs with scales on his back, plates on his belly and a heavy brow, and a softer heart than he would like."""
    c, c2, c3 = s.get("colour", "#3f8f7a"), s.get("colour2", "#f0d9a0"), s.get("colour3", "#2b6456")
    ivory = s.get("horn_colour", "#f4e6c0")
    body = ellipsoid((0, 0.01, 0.340), (0.310, 0.245, 0.320)).join(ellipsoid((0, 0.05, 0.500), (0.262, 0.205, 0.150)), 0.08)
    head = ellipsoid((0, -0.09, 0.705), (0.250, 0.235, 0.210)).join(ellipsoid((0, -0.215, 0.620), (0.178, 0.125, 0.108)), 0.08).join(both(ellipsoid((0.130, -0.160, 0.610), (0.120, 0.120, 0.100))), 0.08)
    e = body.join(head, 0.040)
    crest = [([(0, 0.035, 0.860), (0, 0.055, 0.985), (0, 0.115, 1.095)], (0.056, 0.038, 0.008)), ([(0, 0.100, 0.755), (0, 0.235, 0.835), (0, 0.345, 0.945)], (0.058, 0.038, 0.008))]
    spine = [([(0, 0.215, 0.560), (0, 0.310, 0.600), (0, 0.415, 0.675)], (0.058, 0.040, 0.008)), ([(0, 0.225, 0.365), (0, 0.310, 0.372), (0, 0.405, 0.415)], (0.054, 0.037, 0.008))]
    side = [([(0.130, -0.030, 0.825), (0.214, 0.000, 0.920), (0.272, 0.030, 1.030)], (0.050, 0.035, 0.007)), ([(0.245, 0.005, 0.510), (0.335, 0.010, 0.575), (0.398, 0.022, 0.668)], (0.052, 0.036, 0.007))]
    collars = [round_cone(P[0], np.asarray(P[0]) + (np.asarray(P[1]) - P[0]) * 0.34, r[0] * 1.34, r[0] * 1.02) for P, r in crest + spine + side]                 # the skin climbs a little way up each horn
    e = e.join(join(collars[:4]).join(both(join(collars[4:]))), 0.035)
    # keeled plates in rows down the back
    rows = []
    for a in (24, 47, 70):
        for z in np.arange(0.17 + 0.035 * (a == 47), 0.60, 0.083):
            q = np.sqrt(max(1 - ((z - 0.340) / 0.320) ** 2, 0.05)) if z < 0.45 else np.sqrt(max(1 - ((z - 0.500) / 0.150) ** 2, 0.05)) * 0.86
            rows.append((v3(np.sin(np.radians(a)) * 0.300 * q, 0.02 + np.cos(np.radians(a)) * 0.232 * q, z), np.radians(a), 0.036 - 0.004 * (a == 70)))
    for x, y, z in ((0.075, 0.120, 0.850), (0.120, 0.100, 0.800), (0.070, 0.045, 0.905)):
        rows.append((v3(x, y, z), np.arctan2(x, y), 0.030))
    keel = lambda p, a, r: ellipsoid(p, (r * 0.86, r * 0.46, r * 1.10), np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]], F32))
    e = e.join(both(join([keel(*q) for q in rows])), 0.010)
    belly = lambda P, k=0.0: smoothstep(0.205 + k, 0.180 + k, np.hypot(P[:, 0], (P[:, 2] - 0.285) * 0.80) + ragged(P, 0.012, 12)) * smoothstep(0.02, -0.05, P[:, 1]) * smoothstep(0.515, 0.490, P[:, 2])

    def plates(P):
        """Broad plates across the belly, each a little over the next."""
        t = ((0.500 - P[:, 2] + 0.55 * P[:, 0] ** 2) / 0.068) % 1
        return (t - smoothstep(0.86, 1.0, t) - 0.45) * belly(P)
    e = e.bump(plates, 0.0125)

    def paint(P):
        x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
        out = np.tile(C(c), (len(P), 1))
        back = np.maximum(smoothstep(0.02, 0.16, y + ragged(P, 0.10, 6)), 0.75 * smoothstep(0.78, 0.90, z + ragged(P, 0.07, 6, 3)))
        out = blend(out, C(c3) * 0.72, 0.72 * back)
        out = blend(out, C(c3) * 0.80, 0.62 * smoothstep(0.10, 0.22, fbm(P, 8, 2, seed=8)) * smoothstep(-0.16, -0.02, y))
        out = blend(out, C("#b9c98a"), 0.45 * smoothstep(0.17, 0.08, np.hypot(x, (z - 0.610) * 1.5) + ragged(P, 0.03, 9)) * smoothstep(-0.12, -0.20, y))              # a paler snout
        b = belly(P)
        t = ((0.500 - z + 0.55 * x ** 2) / 0.068) % 1
        shade = blend(np.tile(C(c2), (len(P), 1)), C("#c58a4e"), 0.55 * smoothstep(0.10, 0.20, x) + 0.35 * smoothstep(0.45, 0.10, t))
        return blend(out, shade, b)
    armour = lambda P: np.clip(np.maximum(smoothstep(-0.05, 0.05, P[:, 1]), smoothstep(0.80, 0.86, P[:, 2])), 0, 1) * (1 - belly(P, 0.02))

    def horn_parts(f):
        up = v3(0, 0, f.leg_len)
        lift = lambda L, m=(1, 1, 1): [([(v3(*p) + up) * m for p in P], r) for P, r in L]
        f.top = float(horns(f, "spikesA", lift(crest), "head", colour=ivory)[1][:, 2].max())
        horns(f, "spikesB", lift(spine), weights=f.body_weights, colour=ivory)
        horns(f, "spikesC", lift(side[:1]), "head", colour=ivory, side="LR")
        horns(f, "spikesD", lift(side[1:]), weights=f.body_weights, colour=ivory, side="LR")
        # tusks from the lower jaw: they go where the lip goes
        root = v3(0.092, 0, f.mouth["c"][2] - 0.034)
        root[1] = f.front(root[0], root[2], f.skin_shape) + 0.029          # the thick end stays inside
        obs, V, Q = horns(f, "tusks", [([root, root + v3(0.005, -0.040, 0.024), root + v3(0.013, -0.045, 0.076)], (0.0215, 0.0180, 0.0045))], "head", colour=ivory, ring=0.014, voxel=0.0042, side="LR", lines=170)
        from . import face
        for o, m in zip(obs, (1, -1)):
            p = (root * [m, 1, 1])[None].astype(F32)
            face.add_shapes(o, {n: V * [m, 1, 1] + (v - p) for n, v in f.shapes(p).items()})
        # blunt nails
        n = f.palm
        tips = [(tag, t + unit(t - j) * f.hs * 0.045 - n * f.hs * 0.055, unit(t - j)) for tag, p, j, t, _ in f.finger_shapes()]
        for tag, p, d in tips:
            horns(f, f"nail_{tag}{round(float(p[1]) * 1000)}", [([p - d * 0.010, p + d * 0.008, p + d * 0.024 + n * 0.006], (0.0125, 0.0105, 0.0040))], f"{tag}2.*", colour=ivory, ring=0.02, voxel=0.0042, side="LR", lines=170)
        x, q = f.foot_x, f.k["foot"]
        toes = [([(x + (i - 1) * 0.038 * q + 0.008, (-0.135 + 0.014 * abs(i - 1)) * q, 0.036 * q), (x + (i - 1) * 0.040 * q + 0.008, (-0.152 + 0.014 * abs(i - 1)) * q, 0.028 * q), (x + (i - 1) * 0.041 * q + 0.008, (-0.161 + 0.014 * abs(i - 1)) * q, 0.014 * q)], (0.0175, 0.0150, 0.0055)) for i in range(3)]
        horns(f, "toenails", toes, "foot.*", colour=ivory, ring=0.02, voxel=0.0050, side="LR", lines=170)

    def brow(L, H):
        """Three horny scales, big at the nose and small at the temple."""
        ridge = join([round_cone((x * L, 0, z * H), (w * L, 0, y * H), p * H, q * H) for x, z, p, w, y, q in ((-0.88, -0.30, 0.52, -0.45, 0.02, 0.72), (-0.45, 0.02, 0.72, 0.15, 0.12, 0.62), (0.15, 0.12, 0.62, 0.92, -0.40, 0.22))], H * 0.2)
        tiles = [ellipsoid((x * L, -0.30 * H, z * H), (a * L, 0.62 * H, h * H), (0, r, 0)) for x, z, a, h, r in ((-0.62, 0.02, 0.36, 0.66, -14), (-0.08, 0.26, 0.36, 0.60, 2), (0.44, 0.04, 0.34, 0.46, 24))]
        return ridge.join(join(tiles, H * 0.05), H * 0.10)
    return dict(shape=e, paint=paint, surface=scales, attrs=dict(soft=lambda P: 0.92 * belly(P), armour=armour), lid=c, leg=0.17, face=0.50, face_at=0.75, eye_size=0.150, eye_gap=0.205, eye_height=0.075, mouth_height=-0.185, mouth_width=0.225, arm_at=0.52, arm_r=0.062, leg_r=0.070, forearm=1.15, arm_len=(0.200, 0.180),
                hand=0.200, finger=0.128, foot=1.45, eyes=s.get("eyes", "#d8a01c"), brow_colour="#1f5a48", brows=dict(style="ridge", shape=brow, size=1.24, thick=2.10, out=0.020, height=0.112), blush=0.15, voxel=0.0092, rough=0.46, extra=[horn_parts],
                limb_attrs=lambda f, V, N: dict(armour=smoothstep(0.0, 0.55, N @ unit(v3(0.55, 0.60, 0.45))) * (V[:, 2] > 0.30)))


BUGS = dict(caterpillar=caterpillar, grub=grub, snail=snail, beetle=beetle, ladybug=ladybug, bee=bee, ant=ant, fly=fly)
ALIENS = dict(cyclops=cyclops, visitor=visitor, golem=golem, ember=ember, squid=squid, slime=slime, spike=spike)
KINDS = BUGS | ALIENS


def build(name, kind, spec):
    from . import wardrobe
    if kind not in KINDS:
        raise SystemExit(f"Unknown creature: {kind}. There is: {', '.join(KINDS)}")
    f = Creature(name, kind, **spec)
    k = f.k
    f.outfit = dict(top=None, bottom=None, shoes=None)
    mat = f.skin_mat = k.get("surface", soft_skin)(name, k)
    f.fuzz_mat = fuzz_material()
    f.hair_mat = f.fur_mat = f.fuzz_mat
    f.rig(wardrobe.wear_bones(f))
    o = f.body(mat, voxel=k.get("voxel", 0.0078))
    for n, fn in ((k.get("attrs") or {}) | ({"shine": k["shine"]} if "shine" in k else {})).items():      # what the material wants to know about each place
        core.set_attr(o.data, n, np.asarray(fn(f.V_rest.astype(float) - [0, 0, f.leg_len]), F32) * (1 - f.lining))
    z = k.get("fuzz") or {}
    lid = k["lid_surface"](name, k) if "lid_surface" in k else mat
    f.eyes(lid, None, int(z.get("lids", 1500)) if z else 0, f.fuzz_mat, z.get("length", 0.01) * 0.6, iris_r=k.get("iris", 0.66))
    f.brows(f.hair_mat, lid, C(k["brow_colour"]) if "brow_colour" in k else f.lid * 0.30)
    f.velvet()
    if k.get("one_eye"):                                                  # the second eye sits inside the head, too small to see
        for n in ("socket", "brow"):
            q = f.coll.objects.get(f"{name}_{n}.R")
            if q:
                q.scale = (1e-4,) * 3
                q.location = (0, 0, f.eye_z)
    if k.get("limbs", True) and not k.get("own_limbs"):
        f.limbs()
    if "feelers" in k:
        f.feelers()
    if "wings" in k:
        f.wings()
    for e in k.get("extra", []):
        e(f)
    f.spec["_hair"] = 0.0
    wardrobe.extras(f)
    f.wind()
    return f
