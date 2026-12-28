"""Hands and heads: no hand gets into a head, and a gesture that belongs to the face gets there however short the arms and however big the head are.

    actor.skull                  the outside of a head at rest (Skull), measured when it is needed for the first time
    actor.paws                   how thick and how wide the two hands are (Paw), measured too
    off(performer)               the last word about the arms, once the head and all gestures are fixed (Performer.compose calls it)

Gestures give directions for upper arm and forearm (Performer.arm). That suits everybody who is built like a child. A caterpillar with short arms and a huge
head would have its hands inside the cheeks then, and through an open mouth one would even see them there.
"""
import numpy as np

from .anim import rot_xyz

SPOTS = ("eyes", "brow", "mouth", "chin", "jaw", "cheek", "temple", "ear", "crown")
STRETCH = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)                                  # arms of rubber: that much longer they may get to reach the face


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def mesh_of(me):
    """Corners and triangles of a mesh as arrays."""
    V = np.empty(3 * len(me.vertices), np.float32)
    me.vertices.foreach_get("co", V)
    me.calc_loop_triangles()
    T = np.empty(3 * len(me.loop_triangles), np.int32)
    me.loop_triangles.foreach_get("vertices", T)
    return V.reshape(-1, 3).astype(float), T.reshape(-1, 3)


def weight_of(o, mine):
    """How much every corner of a mesh hangs on the bones whose names mine(name) accepts."""
    idx = {g.index for g in o.vertex_groups if mine(g.name)}
    return np.array([sum(x.weight for x in v.groups if x.group in idx) for v in o.data.vertices]) if idx else None


class Skull:
    """The outside of a head at rest, for hands that must stay out of it: how deep a point lies inside, and the shortest way out.
    Only what one can see from outside counts: skin, eyeballs, hair that is a solid mass, a hat or a helmet. The mouth is shut; thin things like whiskers are left out."""
    SKIP = ("brow", "teeth", "tongue", "uvula", "nostril", "cleft", "whisker", "lens", "throat", "fire")

    def __init__(self, actor, rings=44, spokes=88, cells=30):
        from mathutils import Vector                                      # here, not above: stories are planned without Blender
        from mathutils.bvhtree import BVHTree
        from mathutils.kdtree import KDTree
        o = actor.obj["body"]
        w = weight_of(o, lambda n: n == "head")
        V, T = mesh_of(o.data)
        T = T[w[T].min(1) > 0.5]
        lo, hi = np.quantile(V[np.unique(T)], (0.02, 0.98), axis=0)
        self.c = c = (lo + hi) / 2 * [0, 1, 1]
        for k, p in actor.obj.items():
            if p is o or p.type != "MESH" or k.startswith(self.SKIP):
                continue
            P, Q, M = None, None, np.eye(4)
            if p.parent_type == "BONE":
                if p.parent_bone == "head":
                    P, Q = mesh_of(p.data)
                    M = np.array(p.matrix_basis)
            else:                                                         # long hair, a nightcap: what of it stays with the head
                w = weight_of(p, lambda n: n == "head")
                if w is not None and (w > 0.5).any():
                    P, Q = mesh_of(p.data)
                    Q = Q[w[Q].min(1) > 0.5]
            if P is not None:
                T = np.concatenate([T, Q + len(V)])
                V = np.concatenate([V, P @ M[:3, :3].T + M[:3, 3]])
        far = 3 * float(np.linalg.norm(hi - lo))
        bvh = BVHTree.FromPolygons(V.tolist(), T.tolist())
        th, ph = np.pi * (np.arange(rings) + 0.5) / rings, 2 * np.pi * np.arange(spokes) / spokes
        D = np.stack([np.outer(np.sin(th), np.cos(ph)), np.outer(np.sin(th), np.sin(ph)), np.outer(np.cos(th), np.ones(spokes))], -1)
        R = np.full((rings, spokes), np.nan)
        for i in range(rings):
            for j in range(spokes):
                hit = bvh.ray_cast(Vector(c + D[i, j] * far), Vector(-D[i, j]))[3]
                if hit is not None and hit < far:
                    R[i, j] = far - hit
        self.ball = 0.0                                                   # half as wide as an eyeball is
        for s in "LR":                                                    # the eyeballs with their lids
            e = actor.obj.get(f"socket.{s}")
            if e is not None:
                q = np.array(e.scale) * 1.08
                self.ball = float(q[0])
                p, d = (c - np.array(e.location)) / q, D / q
                A, B, C = (d * d).sum(-1), (d * p).sum(-1), (p * p).sum() - 1
                x = B * B - A * C
                out = np.where(x > 0, (np.sqrt(np.maximum(x, 0)) - B) / A, -1.0)
                R = np.where(out > np.nan_to_num(R, nan=0.0), out, R)
        near = lambda R: np.stack([np.roll(np.pad(R, ((1, 1), (0, 0)), "edge"), j, 1)[1 + i:rings + 1 + i] for i in (-1, 0, 1) for j in (-1, 0, 1)])
        while np.isnan(R).any():                                          # where the neck comes in there is no skin: as at the edge
            q = near(R)
            k = (~np.isnan(q)).sum(0)
            R = np.where(np.isnan(R) & (k > 0), np.nansum(q, 0) / np.maximum(k, 1), R)
        R = near(near(near(R).min(0)).max(0)).mean(0)                     # without the thin things, and soft
        S = c + D * R[..., None]
        a = np.gradient(np.concatenate([S[:1], S, S[-1:]]), axis=0)[1:-1]
        b = (np.roll(S, -1, 1) - np.roll(S, 1, 1)) / 2
        N = np.cross(a, b).reshape(-1, 3)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        S, D = S.reshape(-1, 3), D.reshape(-1, 3)
        N *= np.where((N * D).sum(1) < 0, -1.0, 1.0)[:, None]
        kd = KDTree(len(S))
        for i, p in enumerate(S.tolist()):
            kd.insert(p, i)
        kd.balance()
        size = float((S.max(0) - S.min(0)).max())
        self.lo, self.step = S.min(0) - 0.30 * size, (S.max(0) - S.min(0) + 0.60 * size) / (cells - 1)
        X = self.lo + np.stack(np.meshgrid(*[np.arange(cells)] * 3, indexing="ij"), -1) * self.step
        P = X.reshape(-1, 3)
        i = np.fromiter((kd.find(q)[1] for q in P.tolist()), int, len(P))
        v = P - S[i]
        up = (v * N[i]).sum(1)
        side = np.sqrt(np.maximum((v * v).sum(1) - up * up, 0))
        d = np.where(up < 0, -1.0, 1.0) * np.hypot(up, np.maximum(side - 0.03 * size, 0))
        d = d.reshape(cells, cells, cells)
        for ax in range(3):
            q = np.pad(d, [(1, 1) if k == ax else (0, 0) for k in range(3)], "edge")
            d = 0.5 * d + 0.25 * (np.take(q, range(cells), ax) + np.take(q, range(2, cells + 2), ax))
        self.map = np.stack([d, *np.gradient(d, *self.step)], -1)
        self.high, self.low, self.reach = float(S[:, 2].max() - c[2]), float(S[:, 2].min()), size

    def meet(self, p, d):
        """Where the way out of the head from p in the direction d comes through the skin, and the way straight out of the skin there."""
        p, d = np.asarray(p, float), np.asarray(d, float)
        for k in np.linspace(0, 1, 11):                                   # the chin of a drop or a pot is no longer part of the head: as near to it as the head goes
            P = p + k * (self.c - p) + np.linspace(0, 1.2, 240)[:, None] * self.reach * d
            e, n = self.inside(P)
            if (e > 0).any():
                break
        i = int(np.nonzero(e > 0)[0].max(initial=0))
        return P[i], n[i]

    def inside(self, P):
        """Points (F,3) of the head at rest -> how deep each lies under the skin (negative: that far outside) and the way out (F,3)."""
        x = (P - self.lo) / self.step
        n = self.map.shape[0]
        q = np.clip(x, 0, n - 1.001)
        a = q.astype(int)
        u = q - a
        v = 0.0
        for i in range(8):
            b = np.array([i & 1, i >> 1 & 1, i >> 2 & 1])
            w = np.where(b, u, 1 - u).prod(1)
            v = v + self.map[tuple((a + b).T)] * w[:, None]
        away = np.linalg.norm((x - q) * self.step, axis=1)                # outside the map
        return -v[:, 0] - away, v[:, 1:] / np.maximum(np.linalg.norm(v[:, 1:], axis=1, keepdims=True), 1e-9)


class Paw:
    """The shape of a hand at rest, in lengths of a hand: half as thick and half as wide at the wrist, the palm, the knuckles and the finger tips; the axis it is wide along; half as thick the forearm."""

    def __init__(self, actor, s):
        rest, hs = actor.rig.rest, actor.info.get("hand", 0.16 * actor.info["height"])
        e, h, d = rest[f"fore.{s}"][:3, 3], rest[f"hand.{s}"][:3, 3], rest[f"hand.{s}"][:3, 1]
        fo, P, A = unit(h - e), [], []
        for o in actor.obj.values():
            if o.type == "MESH":
                for out, mine in ((P, lambda n: n[-2:] == "." + s and (n[:4] == "hand" or n[:2] in ("th", "ix", "fg"))), (A, lambda n: n == "fore." + s)):
                    w = weight_of(o, mine)
                    if w is not None and (w > 0.7).sum() > 8:
                        out.append(mesh_of(o.data)[0][w > 0.7])
        self.size, self.arm = np.array([[0.20, 0.30], [0.19, 0.41], [0.21, 0.41], [0.20, 0.33]]), 0.19
        self.across, self.inner = unit(np.cross(d, (0, 0, 1) if abs(d[2]) < 0.8 else (0, 1, 0))), None
        if f"ix1.{s}" in rest:
            d1, d2 = (unit(rest[f"ix{i}.{s}"][:3, 1]) for i in (1, 2))
            self.across = unit(np.cross(d1, d2))
            self.inner = unit(np.cross(self.across, d1))                  # the side of the palm; flippers and wings have none
        if P:
            P = np.concatenate(P) - h
            x = P @ d / hs
            P = P - np.outer(P @ d, d)
            if self.inner is None:
                self.across = np.linalg.eigh(np.cov(P.T))[1][:, 2]
            n = np.cross(d, self.across)
            for i, (lo, hi) in enumerate(((-0.1, 0.2), (0.2, 0.45), (0.45, 0.75), (0.75, 1.6))):
                q = (x > lo) & (x < hi)
                if q.sum() > 8:
                    self.size[i] = [np.ptp(np.quantile(P[q] @ v, (0.03, 0.97))) / 2 / hs for v in (n, self.across)]
        if A:
            A = np.concatenate(A) - e
            self.arm = float(np.clip(np.median(np.linalg.norm(A - np.outer(A @ fo, fo), axis=1)) / hs, 0.10, 0.45))


def _spot(p, name, k):
    """A spot on the head at rest and the way out of the skin there. k: 1 on the character's left, -1 on the right."""
    sk, (ex, _, ez), chin = p.actor.skull, p.info["eyes"], p.info.get("chin", 0.0)
    mz, top = p.info["mouth"][2] if p.info.get("mouth") else (chin * 2 + ez) / 3, sk.c[2] + sk.high
    way = dict(temple=(0.62, -0.62, 0.42), ear=(1.0, 0.0, 0.12), crown=(0.74, -0.08, 0.66)).get(name)
    if way:
        return sk.meet(sk.c, unit(np.array(way) * [k, 1, 1]))
    hs, low = p.info.get("hand", 0.16 * p.H), 0.65 * mz + 0.35 * ez
    if name == "cheek":                                                   # so far aside that the hand hides neither eye nor mouth
        for a in np.radians(np.arange(25, 81, 5)):
            spot, n = sk.meet((0, sk.c[1], low), (k * np.sin(a), -np.cos(a), 0))
            if abs(spot[0]) > ex + sk.ball + 0.35 * hs:
                break
        return spot, n
    ex = max(ex, 0.50 * hs)                                               # one big eye in the middle: both hands side by side
    x, z = dict(eyes=(1.0, ez), brow=(0.55, ez + 0.30 * (top - ez)), mouth=(0.30, mz), chin=(0.30, 0.55 * mz + 0.45 * chin), jaw=(1.25, low))[name]
    return sk.meet((k * x * ex, sk.c[1], z), (0, -1, 0))


class _Arm:
    """One arm in the space of the chest, for some pictures of the scene (rows). E elbow, K knuckles; everything is (rows, 3)."""

    def __init__(self, p, s, rows, R, longer):
        self.p, self.s, self.k, self.R = p, s, 1 if s == "L" else -1, R[rows]
        self.m = np.array([self.k, -1, 1])
        self.neck, self.hs = p.rest["head"][:3, 3], p.info.get("hand", 0.16 * p.H)
        S, e, h = (p.rest[f"{b}.{s}"][:3, 3] for b in ("arm", "fore", "hand"))
        self.up, self.fo = unit(e - S), unit(h - e)
        self.S = S + np.stack([0 * rows, 0 * rows, p.g("shrug")[rows] * p.H], -1)
        l1, l2, hs = np.linalg.norm(e - S) * (1 + longer), np.linalg.norm(h - e) * (1 + longer), self.hs
        self.l1, self.L = l1[:, None], (l2 + 0.55 * hs)[:, None]
        curl = np.clip(p.hand[s][rows][:, :2].mean(1), 0, 1)
        self.paw = q = p.actor.paws[s]
        T, B = 0.85 * q.size[:, 0], 0.80 * q.size[:, 1]                   # a little less: skin gives way
        #             where between elbow (0) and knuckles (1), half as thick, half as wide
        self.parts = [((l2 + (0.95 - 0.40 * curl) * hs)[:, None] / self.L, T[3], B[3]), ((l2 + 0.60 * hs)[:, None] / self.L, T[2] * (1 + 0.5 * curl), B[2]), ((l2 + 0.32 * hs)[:, None] / self.L, T[1], B[1]),
                      ((l2 + 0.05 * hs)[:, None] / self.L, T[0], B[0]), (0.55 * l2[:, None] / self.L, q.arm, q.arm), (0 * l2[:, None], q.arm, q.arm)]
        self.palm = (l2 + 0.33 * hs)[:, None] / self.L
        self.across = None

    def pose(self, U, W):
        E = self.S + self.l1 * unit(U * self.m)
        return E, E + self.L * unit(W * self.m)

    def ways(self, E, K):
        return unit(E - self.S) * self.m, unit(K - E) * self.m

    def tie(self, E, K):
        """Upper arm and forearm keep their length."""
        E = self.S + self.l1 * unit(K + self.L * unit(E - K) - self.S)
        return E, E + self.L * unit(K - E)

    def inside(self, P):
        d, out = self.p.actor.skull.inside(np.einsum("fji,fj->fi", self.R, P - self.neck) + self.neck)
        return d, np.einsum("fij,fj->fi", self.R, out)

    def clear(self, E, K, n):
        """Push every part of the arm that is in the head out to the skin, and let the rest give way. Every picture for itself: nothing depends on the length of the scene."""
        live = np.ones(len(E), bool)
        for _ in range(n):
            worst = np.zeros(len(E))
            for f, thick, wide in self.parts:
                d, out = self.inside(E + (K - E) * f)
                flat = (self.across * out).sum(1) if self.across is not None else 0.0
                d = np.maximum(d + self.hs * np.sqrt(thick ** 2 + (wide ** 2 - thick ** 2) * flat ** 2), 0) * live
                worst = np.maximum(worst, d)
                go = d > 0
                if go.any():
                    d = d[:, None] * out / ((1 - f) ** 2 + f ** 2)
                    E1, K1 = self.tie(E + d * (1 - f), K + d * f)
                    E, K = np.where(go[:, None], E1, E), np.where(go[:, None], K1, K)
            live &= worst > 0.01 * self.hs
            if not live.any():
                break
        return E, K

    def turned(self, U, W):
        """The turn of the hand as Performer._pose makes it, but without its twist."""
        from .moves import aim
        A = aim(self.up, U * self.m)
        return A @ aim(self.fo, np.einsum("fji,fj->fi", A, W * self.m))

    def twist(self, U, W, to):
        """How far (degrees, as Performer.arm wants it) the hand has to be turned for the palm to look into the directions `to`."""
        n = self.paw.inner
        if n is None:
            return None
        v = np.einsum("fji,fj->fi", self.turned(U, W), to)
        v, n = v - (v @ self.fo)[:, None] * self.fo, n - (n @ self.fo) * self.fo
        return -self.k * np.clip(np.degrees(np.unwrap(np.arctan2(np.cross(n, v) @ self.fo, v @ n))), -130, 130)


def _touch(p, q, R):
    """Lay one hand or both on their spot, if the directions of the gesture lead into the head or end too far from the spot."""
    rows = np.nonzero(q["w"] > 0)[0]
    first = np.nonzero(q["w"][rows] > 0.8)[0][:24]                        # the first second decides: that stays the same whatever comes later in the story
    if not len(first):
        return
    miss = lambda a, E, K: float(np.linalg.norm(E + (K - E) * a.palm - goal[a.s], axis=1)[first].mean()) / a.hs
    goal, out, deep, far = {}, {}, -9.0, 0.0
    for s in q["side"]:
        arm = _Arm(p, s, rows, R, 0 * rows)
        spot, n = _spot(p, q["spot"], arm.k)
        out[s] = n = np.einsum("fij,j->fi", arm.R, n)
        dx = np.broadcast_to(np.asarray(q["dx"], float), (p.F,))[rows]
        goal[s] = np.einsum("fij,j->fi", arm.R, spot - arm.neck) + arm.neck + (n * (arm.paw.size[1, 0] + q["off"]) + np.stack([arm.k * dx, 0 * dx, 0 * dx], -1)) * arm.hs
        if not q["must"] and float(arm.l1[0, 0] + arm.L[0, 0]) < 0.24 * p.H:
            return                                                        # the stumps of a snail stay what they are, unless they bring something to eat
        E, K = arm.pose(p.U[s][rows], p.W[s][rows])
        deep, far = max(deep, float(arm.inside(E + (K - E) * arm.palm)[0][first].max()) / arm.hs), max(far, miss(arm, E, K))
    if deep < 0.25 and far < q["near"]:
        return                                                            # these arms are long enough: it is right as it is
    best = None
    for longer in STRETCH:
        got = {}
        for s in q["side"]:
            a = _Arm(p, s, rows, R, longer + 0.0 * rows)
            E = a.S + a.l1 * unit(np.array([0.55, 0.75, -0.25]) * a.m)
            K = E + a.L * unit(goal[s] + 0.9 * a.hs * out[s] - E)         # begins in front of the face, not under the chin
            for _ in range(24):
                E, K = a.clear(*a.tie(E, K + 0.45 * (goal[s] - E - (K - E) * a.palm)), 1)
            got[s] = (a, *a.clear(E, K, 6))
        m = max(miss(*x) for x in got.values())
        if best is None or m < best[0] - 0.08:
            best = (m, longer, got)
        if m < 0.30:
            break
    if deep < 0.25 and best[0] > 0.6 * far:
        return                                                            # they do not get there at all
    w = np.clip(q["w"][rows], 0, 1)
    mix = lambda A, B: A * (1 - w)[:, None] + B * w[:, None]
    for s, (a, E, K) in best[2].items():
        U, W = a.ways(E, K)
        p.U[s][rows], p.W[s][rows] = unit(mix(p.U[s][rows], U)), unit(mix(p.W[s][rows], W))
        p.long[s][rows] = np.maximum(p.long[s][rows], best[1] * w)
        x = a.twist(U, W, -out[s] if q["palm"] == "in" else out[s]) if q["palm"] else None
        if x is not None:
            p.palm[s][rows] = p.palm[s][rows] * (1 - w) + x * w


def off(p):
    """Hands and forearms of a Performer stay out of its head. Poses that do not touch it remain as they were acted."""
    if "hand.L" not in p.rest or "head" not in p.rest or "body" not in p.actor.obj or not p.info.get("eyes"):
        return
    from .moves import about
    R = rot_xyz(np.stack([p.g("hp"), p.g("hr"), p.g("hy")], -1))          # the head over the chest; the arms hang on the chest too
    neck = p.rest["head"][2, 3]
    low = min(neck - 0.2 * (p.H - neck), p.actor.skull.low - 0.05 * p.H)  # a drop or a pot is head nearly down to the feet
    for q in p.touches:
        _touch(p, q, R)
    for s in "LR":
        arm = _Arm(p, s, np.arange(p.F), R, p.long[s])
        rows = np.nonzero(arm.pose(p.U[s], p.W[s])[1][:, 2] + 0.5 * arm.hs > low)[0]
        if not len(rows):
            continue                                                      # never comes near
        arm = _Arm(p, s, rows, R, p.long[s][rows])
        U, W = p.U[s][rows], p.W[s][rows]
        arm.across = np.einsum("fij,fj->fi", arm.turned(U, W), np.einsum("fij,j->fi", about(arm.fo, -arm.k * p.palm[s][rows]), arm.paw.across))
        E0, K0 = arm.pose(U, W)
        E, K = arm.clear(E0, K0, 14)
        go = np.abs(E - E0).max(1) + np.abs(K - K0).max(1) > 1e-6
        U, W = arm.ways(E, K)
        p.U[s][rows[go]], p.W[s][rows[go]] = U[go], W[go]
