"""Things to hold and things to stand around, all made on the spot. Small to a palm tree, sword to a spaceship.

    from studio import props
    o = props.make("apple", coll)                         # one mesh; the origin sits where a hand grips it
    s = props.make("sign", coll, text="PIZZA", colour="#ff5533")
    props.stand(o, x, y, z)                               # put it on the ground at height z
    o["low"], o["half"], o["tall"], o["two"]              # origin to lowest point, half width in the palm, height, needs both hands

Sizes fit a character about one unit high; pass size=1.5 for grown-ups. +Z is up, the front looks to -Y.
Class Kit is the workbench: clean rounded parts, each with its colour and its kind of surface, joined into one mesh.
"""
import bpy
import numpy as np

from . import core, materials
from .core import hex_lin, material
from .sdf import Shape, capsule, crumbs, ellipsoid, euler, fbm, noise3, polygonize, round_cone, rounded_box, smoothstep, sphere, unit
from .surfaces import stuff

F32 = np.float32


# ---------------------------------------------------------------- surfaces

def C(c):
    """Colour from '#rrggbb' or a linear tuple."""
    return np.array(hex_lin(c) if isinstance(c, str) else c, F32)


# ---------------------------------------------------------------- the workbench

def _normals(V, faces):
    N = np.zeros((len(V), 3))
    for f in faces:
        n = np.cross(V[f[:, 2]] - V[f[:, 0]], V[f[:, -1]] - V[f[:, 1]]) if f.shape[1] >= 4 else np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
        for i in range(f.shape[1]):
            np.add.at(N, f[:, i], n)
    return N / (np.linalg.norm(N, axis=1)[:, None] + 1e-12)


def rot(R):
    return np.asarray(R, float) if isinstance(R, np.ndarray) else euler(*R).astype(float)


def between(a, b):
    """Rotation that turns +Z into the direction from a to b."""
    z = np.asarray(b, float) - np.asarray(a, float)
    z = z / (np.linalg.norm(z) + 1e-12)
    x = np.cross([0, 1.0, 0], z) if abs(z[1]) < 0.9 else np.cross([1.0, 0, 0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def fade(c0, c1, lo, hi, axis=2, power=1.0):
    """Colour that runs from c0 to c1 along an axis."""
    a, b = C(c0), C(c1)
    return lambda V: a + (b - a) * (np.clip((V[:, axis] - lo) / (hi - lo), 0, 1) ** power)[:, None]


class Kit:
    """Collects parts (points, faces, normals, colour, surface) and joins them into one mesh."""

    def __init__(self):
        self.parts = []

    def put(self, V, faces, col, mat="matte", N=None, at=None, R=None, scale=None, glow=None, bend=None, phase=None, flat=False, own=None):
        V = np.asarray(V, float)
        if glow is None:
            glow = V[:, 0] / (np.abs(V[:, 0]).max() + 1e-9) if mat == "leaf" and len(V) >= 20 else 3.0
        faces = [np.asarray(f) for f in (faces if isinstance(faces, list) else [faces]) if len(f)]
        colour = np.asarray(col(V) if callable(col) else np.broadcast_to(C(col) if isinstance(col, (str, tuple)) or np.ndim(col) == 1 else col, (len(V), 3)), float)
        if flat:
            idx, nf, c0 = [], [], 0
            NN = []
            for f in faces:
                n = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
                n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
                idx.append(f.ravel())
                NN.append(np.repeat(n, f.shape[1], 0))
                nf.append(np.arange(f.size).reshape(f.shape) + c0)
                c0 += f.size
            idx = np.concatenate(idx)
            V, colour, N, faces = V[idx], colour[idx], np.concatenate(NN), nf
        if N is None:
            N = _normals(V, faces)
        s = np.broadcast_to(np.asarray(1.0 if scale is None else scale, float), (3,))
        if scale is not None:
            V, N = V * s, N / s
            N = N / (np.linalg.norm(N, axis=1)[:, None] + 1e-12)
        if R is not None:
            M = rot(R)
            V, N = V @ M.T, N @ M.T
        if at is not None:
            V = V + np.asarray(at, float)
        n = len(V)
        self.parts.append(dict(V=V, faces=faces, N=N, col=colour, mat=mat, glow=np.broadcast_to(np.asarray(glow, float), (n,)), bend=np.broadcast_to(np.asarray(0.0 if bend is None else bend, float), (n,)),
                               phase=np.broadcast_to(np.asarray(0.0 if phase is None else phase, float), (n,)), sway=bend is not None,
                               own=np.full(n, (0.137 + 0.61803 * len(self.parts)) % 1.0 if own is None else own)))
        return self

    # ---- parts
    def ball(self, c, r, col, mat="matte", R=None, nu=22, nv=14, **kw):
        V, f = core.uv_sphere(1.0, nu, nv, axis="z")
        return self.put(V, f, col if not callable(col) else col(V * np.broadcast_to(np.asarray(r, float), (3,))), mat, N=V.astype(float), scale=np.broadcast_to(np.asarray(r, float), (3,)), R=R, at=c, **kw)

    def box(self, c, half, col, mat="matte", r=0.02, R=None, segs=2, **kw):
        half = np.asarray(half, float)
        r = min(r, half.min() * 0.98)
        a = np.tan(np.linspace(0, np.pi / 4, segs + 1))[1:]
        V, N, Q, c0 = [], [], [], 0
        for ax in range(3):
            u, v = (ax + 1) % 3, (ax + 2) % 3
            L = [np.concatenate([-(half[i] - r) - a[::-1] * r, [-(half[i] - r), half[i] - r], half[i] - r + a * r]) for i in (u, v)]
            A, B = np.meshgrid(*L, indexing="ij")
            m, n = A.shape
            i, j = np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing="ij")
            q = np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1], -1).reshape(-1, 4)
            for s in (1, -1):
                P = np.empty((m * n, 3))
                P[:, ax], P[:, u], P[:, v] = s * half[ax], A.ravel(), B.ravel()
                core_ = np.clip(P, -(half - r), half - r)
                d = P - core_
                d /= np.linalg.norm(d, axis=1)[:, None] + 1e-12
                V.append(core_ + r * d)
                N.append(d)
                Q.append((q if s > 0 else q[:, ::-1]) + c0)
                c0 += m * n
        return self.put(np.concatenate(V), [np.concatenate(Q)], col, mat, N=np.concatenate(N), at=c, R=R, **kw)

    def block(self, c, half, col, mat="matte", R=None, **kw):
        """A plain box of six faces, for things far away."""
        s = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float) * np.asarray(half, float)
        return self.put(s, [np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])], col, mat, at=c, R=R, flat=True, **kw)

    def lathe(self, prof, col, mat="matte", at=None, R=None, sides=28, crease=42, scale=None, **kw):
        """Turn a profile [(radius, height), ...] around Z. Listed from the bottom up, the outside of the shape is outside."""
        P = np.asarray(prof, float)
        d = np.diff(P, axis=0)
        keep = np.linalg.norm(d, axis=1) > 1e-9
        a, b, d = P[:-1][keep], P[1:][keep], d[keep]
        n = np.stack([d[:, 1], -d[:, 0]], 1) / np.linalg.norm(d, axis=1)[:, None]
        k = np.cos(np.radians(crease))
        near = np.concatenate([[False], (n[:-1] * n[1:]).sum(1) > k, [False]])
        th = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        cs, sn = np.sin(th), -np.cos(th)
        V, N, Q = [], [], []
        for i in range(len(a)):
            na = n[i] + n[i - 1] if near[i] else n[i]
            nb = n[i] + n[i + 1] if near[i + 1] else n[i]
            for p, m in ((a[i], na), (b[i], nb)):
                m = m / (np.linalg.norm(m) + 1e-12)
                V.append(np.stack([p[0] * cs, p[0] * sn, np.full(sides, p[1])], 1))
                N.append(np.stack([m[0] * cs, m[0] * sn, np.full(sides, m[1])], 1))
            j = np.arange(sides)
            c0 = i * 2 * sides
            Q.append(np.stack([c0 + j, c0 + (j + 1) % sides, c0 + sides + (j + 1) % sides, c0 + sides + j], -1))
        return self.put(np.concatenate(V), [np.concatenate(Q)], col, mat, N=np.concatenate(N), at=at, R=R, scale=scale, **kw)

    def cyl(self, a, b, ra, rb, col, mat="matte", r=0.01, sides=22, **kw):
        """Round bar or cone from a to b with softened rims."""
        L = float(np.linalg.norm(np.asarray(b, float) - np.asarray(a, float)))
        e0, e1 = min(r, ra * 0.9, L * 0.45), min(r, rb * 0.9, L * 0.45)
        prof = [(0, 0), (ra - e0, 0), (ra - e0 * 0.3, e0 * 0.3), (ra, e0), (rb, L - e1), (rb - e1 * 0.3, L - e1 * 0.3), (rb - e1, L), (0, L)]
        return self.lathe(prof, col, mat, at=a, R=between(a, b), sides=sides, **kw)

    def ring(self, c, axis, R_, r, col, mat="matte", sides=36, tube=12, **kw):
        th = np.linspace(-np.pi, np.pi, tube + 1)
        prof = np.stack([R_ + r * np.cos(th), r * np.sin(th)], 1)
        return self.lathe(prof, col, mat, at=c, R=between((0, 0, 0), axis), sides=sides, **kw)

    def tube(self, pts, radii, col, mat="matte", sides=10, **kw):
        V, f = core.sweep(pts, np.broadcast_to(np.asarray(radii, float), (len(pts),)), sides)
        return self.put(V, f, col, mat, **kw)

    def sdf(self, shape, voxel, col, mat="soft", clean=False, **kw):
        V, Q = polygonize(shape, voxel, 2)
        if clean:
            V, Q = crumbs(V, Q)
        return self.put(V, [Q], col, mat, **kw)

    def slab(self, outline, t0, t1, col, mat="matte", bevel=0.01, plane="xz", crease=40, back=None, **kw):
        """A cut-out plate: outline (n,2) counter-clockwise, thickness from t0 to t1. plane xz faces -Y, plane xy lies flat."""
        O = np.asarray(outline, float)
        if (O[:, 0] * np.roll(O[:, 1], -1) - np.roll(O[:, 0], -1) * O[:, 1]).sum() < 0:                                      # clockwise would turn it inside out: black
            O = O[::-1]
        n = len(O)
        e = np.roll(O, -1, 0) - O
        en = np.stack([e[:, 1], -e[:, 0]], 1) / (np.linalg.norm(e, axis=1)[:, None] + 1e-12)
        prev = np.roll(en, 1, 0)
        vn = en + prev
        vn /= np.linalg.norm(vn, axis=1)[:, None] + 1e-12
        cosh = np.maximum((vn * en).sum(1), 0.35)
        ins = O - vn * (bevel / cosh)[:, None]
        ins = untangle(ins, e)
        soft = (en * prev).sum(1) > np.cos(np.radians(crease))
        V, N, Q, c0 = [], [], [], 0
        rings = [(ins, t0, -1.0), (O, t0 + bevel, 0.0), (O, t1 - bevel, 0.0), (ins, t1, 1.0)]
        i = np.arange(n)
        for (A, za, ka), (B, zb, kb) in zip(rings[:-1], rings[1:]):
            for P, z, k in ((A, za, ka), (B, zb, kb)):
                for end in (0, 1):
                    q = P if end == 0 else np.roll(P, -1, 0)
                    m = np.where((soft if end == 0 else np.roll(soft, -1))[:, None], vn if end == 0 else np.roll(vn, -1, 0), en)
                    nn = np.concatenate([m * (1 - abs(k)) + m * abs(k) * 0.72, np.full((n, 1), k * 0.70)], 1)
                    V.append(np.concatenate([q, np.full((n, 1), z)], 1))
                    N.append(nn / np.linalg.norm(nn, axis=1)[:, None])
            Q.append(np.stack([c0 + i, c0 + n + i, c0 + 3 * n + i, c0 + 2 * n + i], -1))
            c0 += 4 * n
        for A, z, k in ((ins, t0, -1), (ins, t1, 1)):
            V.append(np.concatenate([A, np.full((n, 1), z)], 1))
            N.append(np.tile([0, 0, float(k)], (n, 1)))
            f = i[np.linalg.norm(ins - np.roll(ins, 1, 0), axis=1) > 1e-3 * np.ptp(O)]                                    # points on top of each other confuse the filling of a hollow outline
            Q.append((c0 + (f if k > 0 else f[::-1]))[None])
            c0 += n
        V, N = np.concatenate(V), np.concatenate(N)
        quads, caps = np.concatenate(Q[:3]), Q[3:]
        if plane == "xz":                                                # local z becomes -y: the t1 side looks at the viewer
            M = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
            V, N = V @ M.T, N @ M.T
        colour = col
        if back is not None:
            colour = np.tile(C(col), (len(V), 1))
            colour[3 * 4 * n:3 * 4 * n + n] = C(back)
        return self.put(V, [quads, *caps], colour, mat, N=N, **kw)

    def stamp(self, other, T, M=None, tint=None, phase=None, bend=None):
        """Copies of another kit at many places. T (n,3), M (n,3,3) rotation times scale, tint (n,3) multiplies the colour."""
        T = np.atleast_2d(np.asarray(T, float))
        n = len(T)
        M = np.tile(np.eye(3), (n, 1, 1)) if M is None else np.asarray(M, float)
        for p in other.parts:
            k = len(p["V"])
            V = np.einsum("nij,kj->nki", M, p["V"]) + T[:, None]
            s2 = (M ** 2).sum(1)                                         # squared scale of every axis
            N = np.einsum("nij,kj->nki", M / s2[:, None, :], p["N"])
            N /= np.linalg.norm(N, axis=2)[..., None] + 1e-12
            col = np.broadcast_to(p["col"][None], (n, k, 3)) * (1.0 if tint is None else np.asarray(tint, float)[:, None])
            f = [(q[None] + (np.arange(n) * k)[:, None, None]).reshape(-1, q.shape[1]) for q in p["faces"]]
            ph = np.broadcast_to(p["phase"][None], (n, k)) + (0.0 if phase is None else np.asarray(phase, float)[:, None])
            size = np.sqrt(s2.mean(1))[:, None]
            bd = np.broadcast_to(p["bend"][None], (n, k)) * (size if bend is None else np.asarray(bend, float)[:, None])
            self.parts.append(dict(V=V.reshape(-1, 3), faces=f, N=N.reshape(-1, 3), col=col.reshape(-1, 3), mat=p["mat"], glow=np.tile(p["glow"], n), bend=bd.ravel(), phase=ph.ravel(), sway=p["sway"],
                                   own=((p["own"][None] + 0.61803 * np.arange(n)[:, None]) % 1.0).ravel()))
        return self

    def join(self, other, at=(0, 0, 0), R=None, scale=1.0, tint=None):
        M = (np.eye(3) if R is None else rot(R)) * scale
        return self.stamp(other, [at], M[None], None if tint is None else [tint])

    def boards(self, group):
        """The last part was made in one piece but is made of boards: group(V) says which board a face belongs to (V: middle of the face)."""
        p = self.parts[-1]
        idx = [f.ravel() for f in p["faces"]]
        who = np.concatenate([np.repeat(np.asarray(group(p["V"][f].mean(1))).astype(int), f.shape[1]) for f in p["faces"]])
        c0, faces = 0, []
        for f in p["faces"]:
            faces.append(np.arange(f.size).reshape(f.shape) + c0)
            c0 += f.size
        idx = np.concatenate(idx)
        for q in ("V", "N", "col", "glow", "bend", "phase"):
            p[q] = p[q][idx]
        p["faces"], p["own"] = faces, (p["own"][0] + 0.61803 * who) % 1.0
        return self

    # ---- the finished mesh
    def mesh(self, name):
        off, V, faces, N, mats, slot, col, glow, bend, phase = 0, [], [], [], [], [], [], [], [], []
        for p in self.parts:
            if p["mat"] not in mats:
                mats.append(p["mat"])
            for f in p["faces"]:
                faces.append(f + off)
                slot.append(np.full(len(f), mats.index(p["mat"]), np.int32))
            off += len(p["V"])
            V.append(p["V"]), N.append(p["N"]), col.append(p["col"]), glow.append(p["glow"]), bend.append(p["bend"]), phase.append(p["phase"])
        me = bpy.data.meshes.new(name)
        V, N = np.concatenate(V).astype(F32), np.concatenate(N).astype(F32)
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", V.ravel())
        loops = np.concatenate([f.ravel() for f in faces]).astype(np.int32)
        sizes = np.concatenate([np.full(len(f), f.shape[1], np.int32) for f in faces])
        me.loops.add(len(loops))
        me.loops.foreach_set("vertex_index", loops)
        me.polygons.add(len(sizes))
        me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
        me.update(calc_edges=True)
        me.shade_smooth()
        me.polygons.foreach_set("material_index", np.concatenate(slot))
        core.set_attr(me, "skin", core.rgba(np.clip(np.concatenate(col), 0, 4)), "FLOAT_COLOR")
        core.set_attr(me, "glow", np.concatenate(glow))
        core.set_attr(me, "own", np.concatenate([p["own"] for p in self.parts]))
        if any(p["sway"] for p in self.parts):
            core.set_attr(me, "bend", np.concatenate(bend))
            core.set_attr(me, "phase", np.concatenate(phase))
        me.normals_split_custom_set_from_vertices(N)
        for m in mats:
            me.materials.append(stuff(m))
        return me

    def build(self, name, coll):
        return core.add(bpy.data.objects.new(name, self.mesh(name)), coll)


def circle(n, R=1.0, start=0.0):
    a = np.radians(start) + np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([np.cos(a), np.sin(a)], 1) * R


def star(n, R, r, start=90):
    a = np.radians(start) + np.arange(2 * n) * np.pi / n
    q = np.where(np.arange(2 * n) % 2 == 0, R, r)
    return np.stack([np.cos(a), np.sin(a)], 1) * q[:, None]


def untangle(P, e):
    """In a sharp tip an outline that was moved inwards crosses itself: there it ends where its two sides meet. e: the edges of the outline before."""
    P, n = P.copy(), len(P)
    for _ in range(n):
        d = np.roll(P, -1, 0) - P
        bad = (d * e).sum(1) < 0
        if not bad.any() or bad.all():
            break
        i = next(k for k in range(n) if bad[k] and not bad[k - 1])
        j = i
        while bad[(j + 1) % n]:
            j += 1
        a, u, b, v = P[i], e[i - 1], P[(j + 1) % n], e[(j + 1) % n]
        w = u[0] * v[1] - u[1] * v[0]
        q = a + u * ((b[0] - a[0]) * v[1] - (b[1] - a[1]) * v[0]) / w if abs(w) > 1e-12 else (a + b) / 2
        for k in range(i, j + 2):
            P[k % n] = q
    return P


def rounded(O, r, seg=4):
    """Round the corners of an outline."""
    O, out = np.asarray(O, float), []
    n = len(O)
    for i in range(n):
        p, a, b = O[i], O[i - 1], O[(i + 1) % n]
        u, v = a - p, b - p
        k = min(r, 0.49 * np.linalg.norm(u), 0.49 * np.linalg.norm(v))
        u, v = p + u / np.linalg.norm(u) * k, p + v / np.linalg.norm(v) * k
        t = np.linspace(0, 1, seg + 1)[:, None]
        out.append((1 - t) ** 2 * u + 2 * t * (1 - t) * p + t ** 2 * v)
    return np.concatenate(out)


def rect(w, h, r=0.0):
    O = np.array([[-w, -h], [w, -h], [w, h], [-w, h]], float)
    return rounded(O, r, 5) if r else O


def curve(P, n):
    """Smooth line with n points through P."""
    P = np.asarray(P, float)
    P = np.concatenate([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
    s = np.linspace(0, len(P) - 3 - 1e-9, n)
    i, t = s.astype(int), (s % 1)[:, None]
    a, b, c, d = P[i], P[i + 1], P[i + 2], P[i + 3]
    return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)


def blade(length, width, droop=0.5, n=12, fold=0.25, tip=1.6, base=0.35, root=0.0):
    """A leaf or blade of grass growing along +Z and bowing to -Y. Returns V, Q, s (0 at the root, 1 at the tip). root: the first part of it that runs together at the stalk, for leaves."""
    s = np.linspace(0, 1, n)
    a = droop * s ** 1.3 * 1.5
    ds = length / (n - 1)
    y = -np.concatenate([[0], np.cumsum(np.sin(a[1:]) * ds)])
    z = np.concatenate([[0], np.cumsum(np.cos(a[1:]) * ds)])
    w = width * (base + (1 - base) * np.sin(np.pi * np.clip(s * 0.62 + 0.10, 0, 1))) * (1 - s ** (tip * 2.2)) ** 0.9 * (np.clip(s / root, 0, 1) ** 0.6 if root else 1.0)
    nrm = np.stack([0 * s, -np.cos(a), -np.sin(a)], 1)
    V = np.concatenate([np.stack([k * w, y, z], 1) + nrm * (abs(k) * w * fold)[:, None] for k in (-1, -0.5, 0, 0.5, 1)])
    i, j = np.meshgrid(np.arange(4), np.arange(n - 1), indexing="ij")
    Q = np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1], -1).reshape(-1, 4)
    return V, Q, np.tile(s, 5)


# ---------------------------------------------------------------- the catalogue

PROPS, ABOUT = {}, {}


def prop(name, about, colour="#e8503a", two=0, half=None):
    def reg(fn):
        PROPS[name], ABOUT[name] = (fn, colour, two, half), about
        return fn
    return reg


def make(name, coll, size=1.0, colour=None, tag=None, **spec):
    """One prop as a single object. Copies with the same spec share their mesh."""
    if name not in PROPS:
        raise SystemExit(f"Unknown prop '{name}'. There is: {', '.join(PROPS)}")
    fn, c0, two, half = PROPS[name]
    key = f"prop_{name}_{colour or ''}_{'_'.join(f'{a}={b}' for a, b in sorted(spec.items()))}"[:60]
    me = bpy.data.meshes.get(key)
    if me is None:
        k = Kit()
        fn(k, colour or c0, **spec)
        me = k.mesh(key)
        V = np.empty(len(me.vertices) * 3, F32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        near = V[np.abs(V[:, 2]) < 0.05]
        me["low"], me["tall"], me["two"] = float(-V[:, 2].min()), float(np.ptp(V[:, 2])), two
        me["half"] = float(half if half is not None else (np.abs(near[:, 0]).max() if len(near) else 0.03))
        me["wide"], me["deep"] = float(np.ptp(V[:, 0])), float(np.ptp(V[:, 1]))
    o = core.add(bpy.data.objects.new(tag or f"{name}", me), coll)
    for q in ("low", "half", "tall", "wide", "deep"):
        o[q] = me[q] * size
    o["two"], o["prop"] = me["two"], name
    o.scale = (size,) * 3
    return o


def stand(o, x, y, z=0.0, turn=0.0):
    """Put a prop on the ground."""
    o.location = (x, y, z + o["low"])
    o.rotation_euler = (0, 0, np.radians(turn))
    return o


def dark(c, k=0.7):
    return tuple(C(c) * k)


def light(c, k=0.35):
    return tuple(C(c) * (1 - k) + k)


RUBBER, STEEL, GOLD, WOOD, DARKWOOD, LEAF, CREAM, INK = "#23252b", "#b9c2cc", "#f0b93a", "#b57a43", "#7a4a28", "#4fa336", "#fff3d6", "#2b2a33"


# ---- food
@prop("apple", "red apple with a stalk and a leaf", "#e0302a")
def _(k, c, **s):
    k.sdf(ellipsoid((0, 0, 0), (0.088, 0.088, 0.080)).cut(ellipsoid((0, 0, 0.098), (0.030, 0.030, 0.040)), 0.05).cut(ellipsoid((0, 0, -0.092), (0.026, 0.026, 0.022)), 0.03), 0.008, fade(c, light(c, 0.12), -0.08, 0.09), "apple")
    k.tube(curve([(0, 0, 0.045), (0.004, 0, 0.080), (0.016, 0, 0.108)], 6), [0.006, 0.005, 0.005, 0.005, 0.006, 0.007], DARKWOOD, "wood", 8)
    V, Q, t = blade(0.085, 0.030, 0.55, 13, 0.25, 1.1, 0.25, 0.25)
    k.put(V, Q, LEAF, "leaf", at=(0.008, 0, 0.088), R=(0, 62, -30))


@prop("banana", "a banana", "#ffd02e", half=0.03)
def _(k, c, **s):
    P = curve([(-0.13, 0, 0.055), (-0.07, 0, -0.005), (0, 0, -0.025), (0.07, 0, -0.005), (0.125, 0, 0.055), (0.145, 0, 0.085)], 15)
    r = np.interp(np.linspace(0, 1, 15), [0, 0.08, 0.3, 0.7, 0.88, 0.95, 1], [0.010, 0.022, 0.033, 0.032, 0.018, 0.009, 0.010])
    k.tube(P, r, lambda V: np.where((np.abs(V[:, 0] - 0.005) > 0.118)[:, None], C("#6b4a1e"), C(c)), "peel", 7)


@prop("acorn", "an acorn with its cap", "#c98436")
def _(k, c, **s):
    k.lathe([(0, -0.085), (0.008, -0.080), (0.026, -0.068), (0.042, -0.050), (0.052, -0.025), (0.056, 0.0), (0.056, 0.012)], c, "nut", crease=60)
    k.lathe([(0.050, 0.002), (0.062, 0.002), (0.069, 0.010), (0.069, 0.024), (0.062, 0.040), (0.048, 0.054), (0.028, 0.064), (0, 0.069)], "#8a5c32", "husk")
    k.cyl((0, 0, 0.062), (0.006, 0, 0.098), 0.009, 0.006, DARKWOOD, "wood", 0.003, 10)


@prop("berry", "a bunch of berries", "#6a3fd0")
def _(k, c, **s):
    r = np.random.default_rng(3)
    for i in range(9):
        a = i * 2.4
        q = np.array([np.cos(a), np.sin(a), 0]) * (0.034 if i < 6 else 0.016) + [0, 0, -0.03 + 0.030 * (i // 3)]
        k.ball(q, 0.026 + 0.004 * r.random(), tuple(C(c) * r.uniform(0.8, 1.2)), "grape", nu=14, nv=9)
    k.cyl((0, 0, 0.03), (0.01, 0, 0.085), 0.006, 0.005, LEAF, "soft", 0.002, 8)
    V, Q, t = blade(0.07, 0.026, 0.6, 12, 0.25, 1.1, 0.25, 0.25)
    for a in (20, 200):
        k.put(V, Q, LEAF, "leaf", at=(0, 0, 0.045), R=(0, 70, a))


@prop("cheese", "a wedge of cheese with holes", "#ffc22e", half=0.05)
def _(k, c, **s):
    w = Shape(lambda P: np.maximum(np.maximum(np.abs(P[:, 2]) - 0.05, P[:, 1] * 0.94 + np.abs(P[:, 0]) * 0.0 - 0.09), np.abs(P[:, 0]) * 0.93 - (P[:, 1] + 0.13) * 0.40), (-0.11, -0.14, -0.06), (0.11, 0.10, 0.06)).grow(0.008)
    for x, y, z, r in ((0.05, -0.02, 0.055, 0.024), (-0.02, 0.05, 0.058, 0.030), (0.045, -0.045, -0.01, 0.022), (-0.045, 0.0, 0.012, 0.028), (0.0, -0.09, 0.05, 0.014), (0.075, 0.05, 0.0, 0.024), (0.02, 0.10, 0.0, 0.03)):
        w = w.cut(sphere((x, y, z), r), 0.006)
    k.sdf(w, 0.007, c, "soft")


def k_cookie(k, r, seed=0, col="#dfa055", thick=0.21, chips=14, at=(0, 0, 0), R=None, fine=44):
    """A chocolate chip cookie of radius r that lies flat: uneven rim, a crust that tore while it baked, chips pressed into it."""
    g = np.random.default_rng(seed + 900)
    T, ph = thick * r, g.uniform(0, 6.28, 4)
    e = T * 0.92
    edge = lambda a: 1 + 0.030 * np.sin(2 * a + ph[0]) + 0.026 * np.sin(3 * a + ph[1]) + 0.018 * np.sin(5 * a + ph[2]) + 0.012 * np.sin(9 * a + ph[3])

    def fn(P):
        q = np.hypot(P[:, 0], P[:, 1]) / edge(np.arctan2(P[:, 1], P[:, 0]))
        a, b = q - (r - e), np.abs(P[:, 2] + 0.42 * T * (q / r) ** 2) - (T - e)
        return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - e
    V, Q = polygonize(Shape(fn, (-1.12 * r, -1.12 * r, -1.7 * T), (1.12 * r, 1.12 * r, 1.3 * T)), r / fine, 2)
    V = V.astype(float)
    N = _normals(V, [Q])
    top, x = smoothstep(0.10, 0.60, N[:, 2]), V[:, :2] / r
    a = np.arange(chips) * 2.39996 + g.uniform(0, 6)
    q = 0.86 * np.sqrt((np.arange(chips) + 0.35) / chips)
    X = np.stack([q * np.cos(a), q * np.sin(a)], 1) + g.uniform(-0.05, 0.05, (chips, 2))
    rc = g.uniform(0.075, 0.125, chips)
    P0 = g.uniform(-1.1, 1.1, (52, 2))
    w = x + 0.05 * np.stack([noise3(V, 7 / r, seed + 1), noise3(V, 7 / r, seed + 2)], 1)
    d = np.sort(np.linalg.norm(w[:, None] - P0[None], axis=2), axis=1)
    crack = smoothstep(0.075, 0.0, d[:, 1] - d[:, 0]) * top * smoothstep(-0.25, 0.25, noise3(V, 2.2 / r, seed + 3))
    h = 0.034 * noise3(V, 5 / r, seed + 4) + 0.014 * noise3(V, 14 / r, seed + 5) + 0.008 * noise3(V, 34 / r, seed + 6) - 0.050 * crack
    D = np.linalg.norm(x[:, None] - X[None], axis=2)
    h = h + top * (0.034 * np.exp(-((D - rc * 1.05) / (0.45 * rc)) ** 2)).sum(1)
    V = V + N * (h * r)[:, None]
    q = np.hypot(x[:, 0], x[:, 1])
    c = C(col) * (1 - 0.30 * smoothstep(0.66, 1.04, q) - 0.18 * smoothstep(0.2, -0.6, N[:, 2]))[:, None] * np.array([1.0, 0.94, 0.86]) ** (2.2 * smoothstep(0.55, 1.0, q))[:, None]
    c = c * (1 + 0.16 * noise3(V, 8 / r, seed + 7) + 0.10 * noise3(V, 28 / r, seed + 8))[:, None]
    c = c + (C("#f3d49c") - c) * (0.62 * crack)[:, None]
    M = np.eye(3) if R is None else rot(R)
    k.put(V, [Q], c, "crumb", R=M, at=at, glow=1 / r)
    up = np.nonzero(N[:, 2] > 0.5)[0]
    for i in range(chips):
        j = up[np.argmin(((x[up] - X[i]) ** 2).sum(1))]
        B, f = core.uv_sphere(1.0, 16, 11, axis="z")
        B = B * (1 + 0.13 * noise3(B, 1.7, seed * 31 + i) + 0.05 * noise3(B, 4.0, seed * 31 + i + 500))[:, None]
        B = B * np.array([1.0, g.uniform(0.75, 1.0), 0.72]) * rc[i] * r
        t = between((0, 0, 0), N[j]) @ euler(0, 0, g.uniform(0, 360)) @ euler(g.uniform(-14, 14), g.uniform(-14, 14), 0)
        k.put(B @ t.T + V[j] - N[j] * 0.12 * rc[i] * r, f, "#3a1c0f", "choc", R=M, at=at, glow=1 / (rc[i] * r) * 0.25)


def k_strawberry(k, r, seed=0, col="#e0202c", at=(0, 0, 0), R=None, fine=20, seeds=74):
    """A strawberry of half width r: the tip looks down, seeds sit in small hollows, a crown of leaves on top."""
    g = np.random.default_rng(seed + 40)
    V, Q = polygonize(ellipsoid((0, 0, 0.15 * r), (r, r, 0.94 * r)).join(sphere((0, 0, -0.64 * r), 0.39 * r), 0.75 * r), r / fine, 2)
    V = V.astype(float)
    N = _normals(V, [Q])
    i = np.arange(seeds) + 0.5
    z, a = 1 - 2 * i / seeds, i * 2.39996
    D = np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)
    U = unit(V - [0, 0, -0.10 * r])
    at_ = np.array([np.argmax(U @ q) for q in D])
    S, SN = V[at_], N[at_]
    dist = np.linalg.norm(V[:, None] - S[None], axis=2).min(1) / r
    V = V + N * (r * (0.022 * noise3(V, 2.4 / r, seed) - 0.055 * np.exp(-(dist / 0.075) ** 2)))[:, None]
    c = C(col) + (C("#ffb08a") - C(col)) * (0.55 * smoothstep(0.62, 1.12, V[:, 2] / r + 0.10 * noise3(V, 4 / r, seed + 1)))[:, None]
    M = np.eye(3) if R is None else rot(R)
    k.put(V, [Q], c * (1 + 0.10 * noise3(V, 3 / r, seed + 2) - 0.22 * np.exp(-(dist / 0.07) ** 2))[:, None], "berry", R=M, at=at)
    for p, n in zip(S, SN):
        t = between((0, 0, 0), n)
        t = t @ euler(0, 0, 0)
        B, f = core.uv_sphere(1.0, 8, 6, axis="z")
        k.put((B * np.array([0.030, 0.045, 0.020]) * r) @ t.T + p - n * 0.022 * r, f, "#f2cf73", "soft", R=M, at=at)
    for j in range(9):
        B, f, t = blade(r * g.uniform(0.62, 0.86), 0.17 * r, g.uniform(0.3, 0.9), 9, 0.30, 1.1, 0.55)
        L = euler(0, 0, 40 * j + g.uniform(-9, 9)) @ euler(g.uniform(66, 86), 0, 0)
        k.put(B @ L.T + [0, 0, 1.04 * r], f[:, ::-1], C("#3f8f2c") + (C("#8fcf4e") - C("#3f8f2c")) * t[:, None], "leaf", R=M, at=at)
    k.tube(curve([(0, 0, 1.0 * r), (0.03 * r, 0, 1.25 * r), (0.12 * r, 0.04 * r, 1.5 * r)], 7), np.linspace(0.075, 0.055, 7) * r, "#6fae3d", "soft", 9, R=M, at=at)


@prop("cookie", "a chocolate chip cookie", "#dfa055", half=0.09)
def _(k, c, **s):
    k_cookie(k, 0.108, 2, c, 0.25, 13, R=(90, 0, 0))                     # the good side looks at the audience


@prop("donut", "a donut with icing and sprinkles", "#ff7fb2", half=0.09)
def _(k, c, **s):
    r = np.random.default_rng(4)
    k.ring((0, 0, 0), (0, 1, 0), 0.066, 0.038, "#dba05a", "bread")
    ic = Shape(lambda P: np.maximum(np.sqrt((np.hypot(P[:, 0], P[:, 2]) - 0.066) ** 2 + P[:, 1] ** 2) - 0.043, P[:, 1] + 0.002 + 0.010 * np.sin(np.arctan2(P[:, 0], P[:, 2]) * 7)), (-0.115, -0.05, -0.115), (0.115, 0.02, 0.115))
    k.sdf(ic, 0.0065, c, "icing")
    for i in range(34):
        a, b = r.uniform(0, 6.28), r.uniform(-1.0, 1.0)
        q = 0.066 + 0.044 * np.sin(b)
        p = np.array([q * np.cos(a), -0.044 * np.cos(b), q * np.sin(a)])
        d = np.array([np.cos(r.uniform(0, 6)), 0, np.sin(r.uniform(0, 6))]) * 0.009
        k.cyl(p - d, p + d, 0.0035, 0.0035, r.choice(["#ffe14d", "#54c7ff", "#ffffff", "#7ee06b", "#8a5cff"]), "gloss", 0.002, 7)


@prop("pizza", "a slice of pizza", "#ffcf4a", half=0.07)
def _(k, c, **s):
    k.slab(rounded([(0, -0.15), (0.085, 0.075), (-0.085, 0.075)], 0.012), -0.010, 0.006, "#dba45c", "bread", 0.006)
    k.slab(rounded([(0, -0.14), (0.077, 0.070), (-0.077, 0.070)], 0.016), 0.002, 0.016, c, "melt", 0.006)
    k.tube(curve([(-0.094, 0, 0.078), (0, -0.004, 0.100), (0.094, 0, 0.078)], 9), 0.020, "#d0914c", "bread", 10)
    for x, z in ((-0.028, 0.035), (0.034, 0.030), (0.002, -0.045)):
        k.cyl((x, -0.012, z), (x, -0.022, z), 0.022, 0.021, "#b8281f", "salami", 0.004, 16)
    for x, z in ((0.0, 0.045), (0.02, -0.01), (-0.018, -0.02)):
        k.ball((x, -0.017, z), (0.008, 0.004, 0.005), "#3a7f2c", "soft", nu=8, nv=6, R=(0, 30, 0))


@prop("burger", "a big burger", "#e09a45", half=0.09)
def _(k, c, **s):
    k.lathe([(0, -0.075), (0.085, -0.075), (0.097, -0.062), (0.095, -0.042), (0, -0.040)], c, "bread")
    k.lathe([(0, -0.042), (0.096, -0.042), (0.103, -0.030), (0.098, -0.014), (0, -0.012)], "#5a2d18", "meat")
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    k.slab(np.stack([np.cos(a), np.sin(a)], 1) * (0.106 + 0.008 * np.sin(a * 8))[:, None], -0.012, -0.004, "#6cb83e", "leaf", 0.003, "xy")
    k.slab(rounded(rect(0.095, 0.095), 0.01), -0.016, -0.008, "#ffb52a", "melt", 0.003, "xy", R=(0, 0, 20))
    k.cyl((0, 0, -0.004), (0, 0, 0.012), 0.092, 0.090, "#d23424", "salami", 0.006, 28)
    k.lathe([(0.0, 0.010), (0.092, 0.010), (0.101, 0.022), (0.092, 0.056), (0.060, 0.084), (0.022, 0.096), (0, 0.097)], c, "bread")
    r = np.random.default_rng(1)
    for i in range(22):
        a, q = i * 2.4, 0.075 * np.sqrt((i + 0.5) / 22)
        z = 0.010 + 0.087 * np.sqrt(max(0, 1 - (q / 0.105) ** 2))
        k.ball((q * np.cos(a), q * np.sin(a), z), (0.006, 0.004, 0.0025), CREAM, "soft", nu=8, nv=5, R=(np.degrees(np.sin(a) * -q * 6), np.degrees(np.cos(a) * q * 6), r.uniform(0, 180)))


@prop("icecream", "ice cream in a cone", "#ff9ac4", half=0.035)
def _(k, c, scoops=2, **s):
    k.lathe([(0, -0.10), (0.008, -0.098), (0.050, 0.045), (0.054, 0.052), (0, 0.050)], "#dda45c", "waffle", sides=40)
    for i, q in enumerate([c, "#fff1cf", "#8fe0c0"][:scoops]):
        z = 0.080 + 0.066 * i
        k.sdf(sphere((0, 0, z), 0.056 - 0.006 * i).join(ellipsoid((0, 0, z - 0.034), (0.060 - 0.006 * i, 0.060 - 0.006 * i, 0.017)), 0.012).bump(lambda P: noise3(P, 34, 2), 0.004), 0.008, q, "cream")
    k.ball((0, 0, 0.082 + 0.066 * scoops), 0.018, "#d01c30", "berry", nu=14, nv=9)


@prop("lollipop", "a swirl lollipop", "#ff4f7e", half=0.012)
def _(k, c, **s):
    k.cyl((0, 0, -0.12), (0, 0, 0.10), 0.0075, 0.0075, "#fffaf0", "paper", 0.003, 10)
    k.lathe([(0, -0.016), (0.055, -0.016), (0.074, -0.006), (0.074, 0.006), (0.055, 0.016), (0, 0.016)], lambda V: np.where((np.sin(np.arctan2(V[:, 1], V[:, 0]) * 3 + np.hypot(V[:, 0], V[:, 1]) * 90) > 0)[:, None], C(c), C("#fff6ee")), "gloss", at=(0, 0, 0.165), R=(90, 0, 0), sides=90)


@prop("candy", "a wrapped sweet", "#3fb8ff", half=0.03)
def _(k, c, **s):
    k.ball((0, 0, 0), (0.046, 0.036, 0.036), lambda V: np.where((np.sin(V[:, 0] * 150) > 0)[:, None], C(c), C("#ffffff")), "foil", nu=26, nv=26)
    for d in (1, -1):
        k.lathe([(0.008, 0.0), (0.012, 0.010), (0.036, 0.042), (0.034, 0.044), (0.008, 0.012), (0, 0.010)], c, "foil", at=(d * 0.040, 0, 0), R=(0, 90 * d, 0), sides=14)


@prop("cake", "a birthday cake with candles", "#ff8fb5", two=1)
def _(k, c, candles=3, **s):
    k.cyl((0, 0, -0.10), (0, 0, -0.088), 0.21, 0.21, "#eef3f7", "ceramic", 0.005, 40)
    for r, z0, z1, q in ((0.17, -0.09, 0.02, "#fff0d4"), (0.115, 0.018, 0.11, c)):
        k.cyl((0, 0, z0), (0, 0, z1), r, r, q, "icing", 0.02, 40)
        a = np.linspace(0, 2 * np.pi, 13)[:-1]
        for b in a:
            k.ball((r * np.cos(b) * 0.99, r * np.sin(b) * 0.99, z1 - 0.012), (0.025, 0.025, 0.030), c if q != c else "#ffffff", "cream", nu=10, nv=8)
    for i in range(candles):
        a = 2 * np.pi * i / max(candles, 1)
        p = np.array([0.055 * np.cos(a), 0.055 * np.sin(a), 0.105]) if candles > 1 else np.array([0, 0, 0.105])
        k.cyl(p, p + [0, 0, 0.075], 0.008, 0.008, ["#54c7ff", "#ffd84d", "#7ee06b"][i % 3], "soft", 0.002, 10)
        k.lathe([(0, 0), (0.009, 0.010), (0.006, 0.024), (0, 0.036)], "#ffb340", "glow", at=p + [0, 0, 0.080], sides=10, glow=9)


# ---- toys, treasure, tools
@prop("ball", "a colourful beach ball", "#ff4a3d", half=0.12)
def _(k, c, **s):
    w = [C(c), C("#ffffff"), C("#ffcf33"), C("#ffffff"), C("#2f9bff"), C("#ffffff")]
    k.ball((0, 0, 0), 0.13, lambda V: np.array(w)[(((np.arctan2(V[:, 0], -V[:, 1]) + np.pi) / (2 * np.pi) * 6).astype(int)) % 6] * 1.0, "gloss", nu=72, nv=24, R=(24, 18, 0))
    for z in (1, -1):
        k.ball(euler(24, 18, 0) @ np.array([0, 0, 0.125 * z]), 0.018, "#ffffff", "gloss", nu=12, nv=8)


@prop("football", "a football (soccer ball)", "#f6f6f2", half=0.12)
def _(k, c, **s):
    g = (1 + 5 ** 0.5) / 2
    I = unit(np.array([(0, a, b * g) for a in (1, -1) for b in (1, -1)] + [(a, b * g, 0) for a in (1, -1) for b in (1, -1)] + [(b * g, 0, a) for a in (1, -1) for b in (1, -1)], float))

    def paint(V):
        d = np.sort(unit(V) @ I.T, axis=1)[:, ::-1]
        pent = np.clip((d[:, 0] - 0.934) / 0.012, 0, 1)[:, None]          # soft over one or two points of the mesh, or the edge looks chewed
        seam = np.clip((0.014 - np.abs(d[:, 1] - d[:, 2])) / 0.010, 0, 1)[:, None] * (1 - pent)
        q = C(c) * (1 - seam) + C("#8f9398") * seam
        return q * (1 - pent) + C("#23252b") * pent
    k.ball((0, 0, 0), 0.13, paint, "leather", nu=200, nv=110, R=(20, 12, 0))


@prop("gift", "a present with a ribbon", "#7a4dff", two=1)
def _(k, c, ribbon="#ffd23f", **s):
    k.box((0, 0, 0), (0.13, 0.13, 0.11), c, "wrap", 0.010)
    k.box((0, 0, 0.10), (0.142, 0.142, 0.028), light(c, 0.12), "wrap", 0.010)
    k.box((0, 0, 0.0), (0.024, 0.133, 0.113), ribbon, "ribbon", 0.003)
    k.box((0, 0, 0.0), (0.133, 0.024, 0.113), ribbon, "ribbon", 0.003)
    k.box((0, 0, 0.10), (0.025, 0.145, 0.031), ribbon, "ribbon", 0.003)
    k.box((0, 0, 0.10), (0.145, 0.025, 0.031), ribbon, "ribbon", 0.003)
    for d in (1, -1):
        k.sdf(ellipsoid((0.055 * d, 0, 0.165), (0.055, 0.024, 0.032), (0, -24 * d, 0)).cut(ellipsoid((0.062 * d, 0, 0.167), (0.032, 0.05, 0.015), (0, -24 * d, 0)), 0.006), 0.006, ribbon, "ribbon")
    k.ball((0, 0, 0.148), (0.020, 0.020, 0.018), ribbon, "ribbon", nu=12, nv=8)


@prop("box", "a cardboard box", "#c99a63", two=1)
def _(k, c, open=0, **s):
    k.box((0, 0, 0), (0.15, 0.13, 0.12), c, "cardboard", 0.006)
    if open:
        k.box((0, 0, 0.115), (0.143, 0.123, 0.008), dark(c, 0.45), "cardboard", 0.002)
        for d in (1, -1):
            k.box((0.205 * d, 0, 0.155), (0.070, 0.128, 0.004), light(c, 0.05), "cardboard", 0.003, R=(0, -38 * d, 0))
    else:
        k.box((0, 0, 0.1185), (0.151, 0.022, 0.003), "#e8d5ae", "plastic", 0.002)
        k.box((0.1495, 0, 0.08), (0.0025, 0.022, 0.04), "#e8d5ae", "plastic", 0.002)
        k.box((-0.1495, 0, 0.08), (0.0025, 0.022, 0.04), "#e8d5ae", "plastic", 0.002)


@prop("gem", "a sparkling jewel", "#25d0ff", half=0.05)
def _(k, c, **s):
    n = 8
    a, b = circle(n, 1.0), circle(n, 1.0, 22.5)
    R = lambda q, r, z: np.concatenate([q * r, np.full((n, 1), z)], 1)
    V = np.concatenate([R(b, 0.040, 0.045), R(a, 0.066, 0.026), R(b, 0.068, 0.012), [[0, 0, -0.075]]])
    i, j = np.arange(n), (np.arange(n) + 1) % n
    F = np.concatenate([np.stack([n + i, n + j, i], 1), np.stack([n + j, j, i], 1), np.stack([2 * n + i, n + j, n + i], 1), np.stack([2 * n + i, 2 * n + j, n + j], 1), np.stack([np.full(n, 3 * n), 2 * n + j, 2 * n + i], 1)])
    r = np.random.default_rng(1)
    k.put(V, [F, i[None]], c, "gem", flat=True)
    p = k.parts[-1]
    p["col"] = p["col"] * np.repeat(r.uniform(0.6, 1.5, len(p["V"]) // 3 + 3), 3)[:len(p["V"]), None]


@prop("coin", "a gold coin with a star", GOLD, half=0.07)
def _(k, c, **s):
    k.lathe([(0, -0.010), (0.060, -0.010), (0.064, -0.014), (0.074, -0.014), (0.077, -0.010), (0.077, 0.010), (0.074, 0.014), (0.064, 0.014), (0.060, 0.010), (0, 0.010)], c, "metal", R=(90, 0, 0), sides=48)
    for y in (1, -1):
        k.slab(star(5, 0.040, 0.018), 0.008, 0.015, light(c, 0.2), "metal", 0.003, R=(0, 0, 0 if y > 0 else 180))


@prop("key", "an old gold key", GOLD, half=0.02)
def _(k, c, **s):
    k.ring((0, 0, 0.065), (0, 1, 0), 0.036, 0.011, c, "metal")
    k.cyl((0, 0, 0.030), (0, 0, -0.11), 0.011, 0.011, c, "metal", 0.004, 14)
    for z, w in ((-0.098, 0.040), (-0.068, 0.030)):
        k.box((w / 2 + 0.006, 0, z), (w / 2, 0.007, 0.009), c, "metal", 0.003)


@prop("book", "a thick book", "#3565d8", half=0.02)
def _(k, c, **s):
    k.box((0, 0, 0), (0.085, 0.020, 0.115), "#fbf3df", "pages", 0.003)
    for y in (1, -1):
        k.box((-0.002, 0.024 * y, 0), (0.094, 0.0055, 0.122), c, "cloth", 0.004)
    k.box((-0.092, 0, 0), (0.007, 0.029, 0.122), dark(c, 0.8), "cloth", 0.006)
    k.slab(star(5, 0.034, 0.015), 0.027, 0.032, GOLD, "metal", 0.002, at=(0.004, 0, 0.02))


@prop("phone", "a smartphone with a lit screen", INK, half=0.035)
def _(k, c, screen="#7fd4ff", **s):
    k.slab(rect(0.040, 0.078, 0.012), -0.006, 0.006, c, "gloss", 0.003)
    k.slab(rect(0.035, 0.070, 0.008), 0.0055, 0.0068, fade(light(screen, 0.4), screen, -0.07, 0.07), "glow", 0.0005, glow=1.6)


@prop("tablet", "a tablet with a lit screen", "#e8ebf0", two=1)
def _(k, c, screen="#7fd4ff", **s):
    k.slab(rect(0.125, 0.090, 0.014), -0.007, 0.007, c, "gloss", 0.003)
    k.slab(rect(0.112, 0.077, 0.006), 0.0065, 0.0078, fade(light(screen, 0.5), screen, -0.08, 0.08), "glow", 0.0005, glow=1.6)


def flame(k, at, high, wide, foot="#ff9a1c", tip="#ff4a0c", lean=(0.0, 0.0)):
    """A tongue of fire that grows out of a point: a drop with its belly low down. What makes it burn is the surface "flame"."""
    v = np.linspace(0, 1, 19)
    r = wide * np.sin(np.pi * v ** 0.56) ** 0.85 * (1 - 0.12 * v)
    r[[0, -1]] = 0
    n = len(k.parts)
    k.lathe(np.stack([r, high * v], 1), fade(foot, tip, 0.05 * high, 0.85 * high), "flame", sides=24, crease=180, own=float(high))
    q = k.parts[n]
    q["glow"] = np.clip(q["V"][:, 2] / high, 0, 1)
    q["V"] = q["V"] + np.outer(q["glow"] ** 1.6, [*lean, 0.0]) + np.asarray(at, float)


@prop("torch", "a burning torch", DARKWOOD, half=0.02)
def _(k, c, **s):
    k.cyl((0, 0, -0.16), (0, 0, 0.13), 0.016, 0.024, c, "wood", 0.006, 14)
    k.ball((0, 0, 0.155), (0.040, 0.040, 0.044), "#caa070", "cloth")
    for x, y, h, w in ((0, 0, 0.235, 0.060), (0.018, 0.010, 0.170, 0.042), (-0.020, -0.008, 0.150, 0.040)):
        flame(k, (x, y, 0.135), h, w, lean=(x, y))


@prop("lantern", "a storm lantern", "#d8382c", half=0.015)
def _(k, c, **s):
    k.ring((0, 0, -0.045), (0, 1, 0), 0.045, 0.005, STEEL, "metal")
    k.lathe([(0.012, -0.075), (0.050, -0.095), (0.055, -0.105), (0, -0.105)][::-1], c, "paint", sides=26)
    k.cyl((0, 0, -0.215), (0, 0, -0.245), 0.052, 0.060, c, "paint", 0.006, 26)
    k.cyl((0, 0, -0.215), (0, 0, -0.103), 0.044, 0.044, (0.98, 0.96, 0.88), "glass", 0.004, 26)
    k.lathe([(0, -0.205), (0.018, -0.190), (0.013, -0.160), (0, -0.130)], "#ffc04a", "glow", glow=12, sides=14)
    for a in range(4):
        q = np.array([np.cos(a * np.pi / 2 + 0.78), np.sin(a * np.pi / 2 + 0.78)]) * 0.048
        k.cyl((*q, -0.215), (*q, -0.103), 0.004, 0.004, c, "paint", 0.001, 8)


@prop("sword", "a hero's sword", "#dfe8f2", half=0.02)
def _(k, c, glow=None, **s):
    k.cyl((0, 0, -0.075), (0, 0, 0.06), 0.016, 0.016, "#7b3f26", "leather", 0.004, 14)
    k.ball((0, 0, -0.088), 0.024, GOLD, "metal", nu=14, nv=9)
    k.box((0, 0, 0.068), (0.088, 0.018, 0.014), GOLD, "metal", 0.010)
    k.ball((0, -0.014, 0.068), (0.016, 0.012, 0.016), "#e02a3a", "gloss", nu=12, nv=8)
    O = np.array([(-0.030, 0.078), (0.030, 0.078), (0.027, 0.44), (0, 0.52), (-0.027, 0.44)])
    k.slab(O, -0.008, 0.008, glow or c, "glow" if glow else "metal", 0.007, glow=4)
    if not glow:
        k.slab(np.array([(-0.006, 0.085), (0.006, 0.085), (0.004, 0.42), (-0.004, 0.42)]), -0.0095, 0.0095, dark(c, 0.55), "metal", 0.001)


@prop("blaster", "a chunky space blaster", "#3a7bff", half=0.022)
def _(k, c, glow="#5dffb0", **s):
    k.box((0, 0.012, -0.012), (0.018, 0.026, 0.055), INK, "plastic", 0.012, R=(-14, 0, 0))
    k.box((0, -0.045, 0.062), (0.030, 0.095, 0.034), c, "paint", 0.018)
    k.box((0, 0.045, 0.082), (0.022, 0.050, 0.022), "#f2f4f8", "paint", 0.012)
    k.cyl((0, -0.13, 0.062), (0, -0.205, 0.062), 0.028, 0.020, "#e9edf3", "paint", 0.006, 20)
    k.ring((0, -0.158, 0.062), (0, 1, 0), 0.030, 0.007, glow, "glow", glow=4)
    k.ring((0, -0.180, 0.062), (0, 1, 0), 0.027, 0.006, glow, "glow", glow=4)
    k.ball((0, -0.206, 0.062), (0.015, 0.012, 0.015), glow, "glow", nu=14, nv=9, glow=6)
    k.cyl((0, -0.030, 0.090), (0, -0.030, 0.128), 0.020, 0.018, glow, "glass", 0.006, 16)
    k.cyl((0, -0.030, 0.094), (0, -0.030, 0.120), 0.011, 0.011, glow, "glow", 0.004, 12, glow=4)
    k.ring((0, -0.030, 0.014), (1, 0, 0), 0.020, 0.005, INK, "plastic", 20, 8)


@prop("shield", "a knight's shield with a jewel", "#1f8f9c", half=0.02)
def _(k, c, **s):
    O = rounded([(0, -0.27), (0.13, -0.13), (0.185, 0.06), (0.175, 0.185), (0.09, 0.165), (0, 0.205), (-0.09, 0.165), (-0.175, 0.185), (-0.185, 0.06), (-0.13, -0.13)], 0.05)
    k.slab(O, 0.0, 0.030, STEEL, "metal", 0.012)
    k.slab(O * 0.86, 0.022, 0.044, c, "paint", 0.012)
    k.slab(rounded([(0, 0.045), (0.128, 0.115), (0.128, 0.055), (0, -0.030), (-0.128, 0.055), (-0.128, 0.115)], 0.012), 0.040, 0.054, GOLD, "metal", 0.006)
    k.ball((0, -0.050, 0.02), (0.036, 0.022, 0.036), "#ff5a3c", "gloss", nu=20, nv=12)
    k.ring((0, -0.046, 0.02), (0, 1, 0), 0.037, 0.008, GOLD, "metal", 28, 8)
    k.ring((0, 0.020, 0), (1, 0, 0), 0.034, 0.008, DARKWOOD, "leather", 18, 8)


@prop("bomb", "a round cartoon bomb with a burning fuse", "#2a2c36", half=0.09)
def _(k, c, **s):
    k.ball((0, 0, 0), 0.105, c, "paint", nu=36, nv=22)
    k.cyl((0, 0, 0.092), (0, 0, 0.128), 0.036, 0.034, "#454955", "metal", 0.006, 20)
    P = curve([(0, 0, 0.12), (0.006, 0, 0.165), (0.034, 0, 0.195), (0.064, 0, 0.190)], 9)
    k.tube(P, 0.009, "#d9c39a", "cloth", 8)
    k.ball(P[-1], 0.020, "#ffcf3f", "glow", nu=12, nv=8, glow=12)
    for i in range(7):
        a = i * 0.9
        k.cyl(P[-1], P[-1] + np.array([np.cos(a), 0.3 * np.sin(a * 2), np.sin(a)]) * 0.042, 0.005, 0.001, "#ffe680", "glow", 0.001, 6, glow=10)


@prop("dynamite", "a bundle of dynamite", "#e0352b", half=0.05)
def _(k, c, **s):
    for x, y in ((-0.030, 0.014), (0.030, 0.014), (0, -0.036)):
        k.cyl((x, y, -0.095), (x, y, 0.095), 0.029, 0.029, c, "paper", 0.006, 18)
        k.cyl((x, y, 0.093), (x, y, 0.098), 0.022, 0.022, "#f2e2bd", "paper", 0.002, 16)
        k.tube(curve([(x, y, 0.095), (x * 0.6, y * 0.6, 0.13), (0.01, 0, 0.165)], 6), 0.0045, "#e6d7b4", "cloth", 7)
    k.ring((0, 0, 0), (0, 0, 1), 0.062, 0.010, INK, "gloss", 30, 8, scale=(1.05, 1.0, 2.2))
    k.ball((0.01, 0, 0.172), 0.016, "#ffcf3f", "glow", nu=10, nv=7, glow=12)


@prop("balloon", "a balloon on a string", "#ff3f5e", half=0.01)
def _(k, c, **s):
    k.sdf(ellipsoid((0, 0, 0.62), (0.125, 0.125, 0.150)).join(round_cone((0, 0, 0.54), (0, 0, 0.462), 0.075, 0.012), 0.06), 0.013, c, "gloss")
    k.lathe([(0.004, 0.462), (0.020, 0.446), (0, 0.448)][::-1], dark(c, 0.8), "gloss", sides=12)
    k.tube(curve([(0, 0, 0.45), (0.018, 0, 0.32), (-0.014, 0, 0.18), (0.006, 0, 0.05), (0, 0, -0.03)], 14), 0.0035, "#f4f1ea", "matte", 6)


@prop("flower", "a flower on a stalk", "#ff5d8f", half=0.01)
def _(k, c, petals=8, **s):
    k.tube(curve([(0, 0, -0.10), (0.006, 0, 0.02), (0, 0, 0.13)], 7), 0.0065, LEAF, "soft", 8)
    for i in range(petals):
        a = 360 * i / petals
        k.ball(euler(0, a, 0) @ np.array([0, 0, 0.044]) + [0, -0.004, 0.135], (0.021, 0.008, 0.032), fade(light(c, 0.35), c, -0.03, 0.03), "petal", R=(12, a, 0), nu=12, nv=9)
    k.ball((0, -0.010, 0.135), (0.024, 0.014, 0.024), "#ffc933", "soft", nu=16, nv=10)
    V, Q, t = blade(0.075, 0.022, 0.6, 12, 0.25, 1.1, 0.25, 0.25)
    for d in (1, -1):
        k.put(V, Q, LEAF, "leaf", at=(0, 0, -0.02 + 0.02 * d), R=(0, 50 * d, 0))


@prop("leaf", "one big leaf", "#58b13c", half=0.02)
def _(k, c, **s):
    V, Q, t = blade(0.36, 0.105, 0.42, 26, 0.22, 1.0, 0.20, 0.30)
    col = C(c) * (0.85 + 0.35 * (np.abs(np.repeat([-1, -0.5, 0, 0.5, 1], 26)) < 0.1))[:, None]
    k.put(V, Q, col, "leaf", at=(0, 0, 0.03))
    k.tube(curve([(0, 0, -0.07), (0.004, 0, -0.02), (0, 0, 0.04)], 6), 0.006, dark(c, 0.8), "soft", 7)


@prop("stick", "a wooden stick", DARKWOOD, half=0.015)
def _(k, c, **s):
    k.tube(curve([(-0.01, 0, -0.26), (0.008, 0, -0.10), (-0.006, 0.004, 0.08), (0.012, 0, 0.30)], 14), np.linspace(0.018, 0.010, 14), c, "bark", 9)
    k.tube(curve([(0.0, 0, 0.12), (0.045, 0, 0.19), (0.062, 0, 0.25)], 5), np.linspace(0.010, 0.005, 5), c, "bark", 7)


def boulder_shape(r, seed=0, rough=0.16, flat=0.75):
    q = np.random.default_rng(seed)
    i = np.arange(18) + 0.5
    z, a_ = 1 - 2 * i / 18, i * 2.39996 + q.uniform(0, 6)
    N = unit(np.stack([np.cos(a_) * np.sqrt(1 - z * z), np.sin(a_) * np.sqrt(1 - z * z), z], 1) + q.normal(size=(18, 3)) * 0.20)
    D = q.uniform(0.74, 1.0, 18) * r

    def fn(P):
        d = P / np.array([1, 1, flat], F32)
        a = np.sort(d @ N.T.astype(F32) - D.astype(F32), axis=1)
        k = 0.18 * r
        x, y = a[:, -1], a[:, -2]
        h = np.maximum(k - np.abs(x - y), 0) / k
        return (np.maximum(x, y) + h * h * k * 0.25) * 0.8 - rough * r * 0.35 * noise3(P, 1.6 / r, seed)
    return Shape(fn, (-1.25 * r,) * 3, (1.25 * r,) * 3)


@prop("rock", "a stone to throw", "#8d949e", half=0.05)
def _(k, c, seed=0, **s):
    k.sdf(boulder_shape(0.075, seed), 0.009, c, "stone")


@prop("snowball", "a snowball", "#f2f7ff", half=0.06)
def _(k, c, **s):
    rng = np.random.default_rng(12)
    ball = sphere((0, 0, 0), 0.079)
    for _ in range(9):                                                    # flat places where the hands pressed it
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        ball = ball.cut(sphere(d * 0.187, 0.115), 0.010)
    k.sdf(ball.bump(lambda P: 0.62 * fbm(P, 34, 3, seed=1) + 0.38 * fbm(P, 130, 3, 0.6, seed=2), 0.0068), 0.0026, c, "packed", clean=True)
    V, f = core.uv_sphere(1.0, 9, 6, axis="z")
    for _ in range(70):                                                   # crumbs that stick to it
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        r = rng.uniform(0.0016, 0.0052)
        W = V * r * (1 + 0.30 * noise3(V * 1.0 + rng.uniform(0, 50, 3), 1.7, 3))[:, None]
        k.put(W, f, c, "packed", at=d * (0.0755 + 0.2 * r))


@prop("hammer", "a mallet", "#c5ced8", half=0.016)
def _(k, c, **s):
    k.cyl((0, 0, -0.10), (0, 0, 0.24), 0.016, 0.014, WOOD, "wood", 0.006, 14)
    k.cyl((0, -0.085, 0.235), (0, 0.085, 0.235), 0.046, 0.046, c, "metal", 0.010, 24)
    k.cyl((0, -0.045, 0.235), (0, 0.045, 0.235), 0.050, 0.050, "#d8382c", "paint", 0.006, 24)


@prop("wrench", "a spanner", "#c5ced8", half=0.016)
def _(k, c, **s):
    k.slab(rounded([(-0.016, -0.10), (0.016, -0.10), (0.013, 0.14), (-0.013, 0.14)], 0.008), -0.009, 0.009, c, "metal", 0.004)
    k.slab(rounded([(-0.046, 0.150), (-0.020, 0.115), (0.020, 0.115), (0.046, 0.150), (0.043, 0.205), (0.020, 0.212), (0.018, 0.168), (-0.018, 0.168), (-0.020, 0.212), (-0.043, 0.205)], 0.010), -0.013, 0.013, c, "metal", 0.005)
    k.ring((0, 0, -0.115), (0, 1, 0), 0.024, 0.011, c, "metal", 24, 10)


@prop("jar", "a glass jar with a lid", "#ffb52e", half=0.06, two=0)
def _(k, c, **s):
    k.lathe([(0, -0.10), (0.060, -0.10), (0.070, -0.088), (0.070, 0.040), (0.054, 0.062), (0.054, 0.076), (0, 0.076)], (0.90, 0.97, 0.98), "glass", sides=32)
    k.lathe([(0, -0.092), (0.056, -0.092), (0.063, -0.084), (0.063, 0.010), (0, 0.012)], c, "soft", sides=32)
    k.cyl((0, 0, 0.070), (0, 0, 0.100), 0.061, 0.060, "#d8382c", "paint", 0.006, 32)
    k.slab(rect(0.040, 0.026, 0.006), 0, 0.002, CREAM, "paper", 0.0005, at=(0, -0.0705, -0.03))


@prop("bottle", "a bottle", "#3fae6a", half=0.035)
def _(k, c, **s):
    k.lathe([(0, -0.11), (0.034, -0.11), (0.040, -0.102), (0.040, 0.020), (0.030, 0.052), (0.015, 0.080), (0.014, 0.125), (0.018, 0.128), (0.018, 0.138), (0, 0.138)], light(c, 0.25), "glass", sides=26)
    k.lathe([(0.0408, -0.070), (0.0412, -0.068), (0.0412, 0.0), (0.0408, 0.002)], CREAM, "paper", sides=26)
    k.cyl((0, 0, 0.136), (0, 0, 0.152), 0.017, 0.016, GOLD, "metal", 0.003, 14)


def k_mug(k, r, h, c, band=None, line="#c9543a", fill="#5e3218", at=(0, 0, 0), sides=72, seed=0, turn=0.0):
    """A mug from the potter's wheel, r wide (half) and h high, standing on z = 0: a foot of bare clay, glaze that ends in a wavy line above it, brown where it ran thin at the lip.
    band: a painted stripe with lines and dots."""
    g = np.random.default_rng(seed + 60)
    size = 0.16 / r                                                      # the pattern of the glaze belongs to the size of the thing
    at = np.asarray(at, float)
    w = h / 100
    k.lathe([(0, 0.0), (0.74 * r, 0.0), (0.80 * r, 0.8 * w), (0.90 * r, 4 * w), (0.955 * r, 9 * w), (0.968 * r, 15 * w)], "#c99a6c", "clay", at=at, sides=sides, glow=size)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    p0 = g.uniform(0, 6.28, 4)
    low = (8.5 + 1.1 * np.sin(2 * a + p0[0]) + 0.8 * np.sin(5 * a + p0[1]) + 0.5 * np.sin(9 * a + p0[2])) * w                    # where the glaze stopped
    lev = np.linspace(13, 97, 34)                                        # rows of the surface; a painted line gets two close rows at each edge, so that it stays crisp
    if band:
        lev = np.unique(np.concatenate([lev, [e + d for e in (31, 34, 36.5, 62.5, 65, 68) for d in (-0.14, 0.14)]]))
    wob = noise3(np.stack([np.sin(a) * 2, np.cos(a) * 2, 0 * a], 1), 1.0, seed)[:, None]
    first = np.linspace(0, 1, 7)[:-1]
    Z = np.concatenate([low[:, None] + (13 * w - low[:, None]) * first[None], (lev[None] + 0.9 * wob * np.clip(np.minimum((lev - 13) / 12, (97 - lev) / 12), 0, 1)[None]) * w], 1)
    top = 97 * w
    q = np.interp(Z / w, [6, 12, 22, 60, 97], [0.955, 0.985, 1.0, 1.012, 1.0]) * r + 0.012 * r * np.exp(-((Z - low[:, None]) / (1.4 * w)) ** 2)
    b = np.linspace(0, np.pi, 9)[1:]                                     # over the lip and down inside
    lip = 0.043 * r
    q = np.concatenate([q, np.tile(r - lip + lip * np.cos(b), (sides, 1)), np.tile([0.905 * r, 0.90 * r, 0.895 * r], (sides, 1))], 1)
    Z = np.concatenate([Z, np.tile(top + lip * 1.15 * np.sin(b), (sides, 1)), np.tile([92 * w, 86 * w, 80 * w], (sides, 1))], 1)
    m = q.shape[1]
    V = np.stack([q * np.sin(a)[:, None], -q * np.cos(a)[:, None], Z], -1)
    col = np.tile(C(c), (sides, m, 1)).astype(float)
    if band:
        for lo, hi, paint in ((31, 68, band), (34, 36.5, line), (62.5, 65, line)):
            col[:, 6 + np.flatnonzero((lev > lo) & (lev < hi))] = C(paint)
    thin = np.exp(-((Z / w - 99.5) / 2.6) ** 2) * 0.85
    col += (C("#8a5a34") - col) * thin[..., None]
    col *= (1 - 0.35 * np.exp(-((Z - low[:, None]) / (1.6 * w)) ** 2))[..., None]                                              # a thick edge at the bottom
    i, j = np.meshgrid(np.arange(sides), np.arange(m - 1), indexing="ij")
    Q = np.stack([i * m + j, ((i + 1) % sides) * m + j, ((i + 1) % sides) * m + j + 1, i * m + j + 1], -1).reshape(-1, 4)
    k.put(V.reshape(-1, 3), [Q], col.reshape(-1, 3), "ceramic", at=at, glow=size)
    if band:
        for i in range(17):
            t = 2 * np.pi * i / 17
            n = np.array([np.sin(t), -np.cos(t), 0])
            s = 0.105 * r * g.uniform(0.88, 1.1)
            k.ball(at + n * 1.004 * r + [0, 0, (49.5 + 5.5 * (-1) ** i) * w], (s, s, 0.022 * r), [line, "#e8a92e", c][i % 3], "ceramic", R=between((0, 0, 0), n), nu=22, nv=9, glow=size)
    k.lathe([(0, 82 * w), (0.90 * r, 82 * w), (0.915 * r, 83.2 * w)], fill, "gloss", at=at, sides=sides, glow=size)
    P = curve([(0.95, 0, 84), (1.34, 0, 87), (1.72, 0, 76), (1.78, 0, 52), (1.58, 0, 31), (1.20, 0, 20), (0.94, 0, 21)], 30) * [r, r, w]
    M = euler(0, 0, turn)
    V, f = core.sweep(P, np.interp(np.linspace(0, 1, 30), [0, 0.08, 0.5, 0.9, 1], [0.165, 0.118, 0.105, 0.118, 0.17]) * r, 16)
    V = V.astype(float)
    V[:, 1] *= 1.35                                                      # a pulled handle is wider than thick
    k.put(V @ M.T, f, c, "ceramic", at=at, glow=size)


@prop("cup", "a mug of cocoa", "#ff6b4a", half=0.05)
def _(k, c, **s):
    k_mug(k, 0.054, 0.118, c, fill="#6b3a1e", at=(0, 0, -0.060))


@prop("bucket", "a tin bucket", "#b7c3cf", half=0.02)
def _(k, c, fill=None, **s):
    k.lathe([(0, -0.27), (0.080, -0.27), (0.112, -0.095), (0.118, -0.090), (0.112, -0.086), (0.104, -0.094), (0.076, -0.255), (0, -0.255)], c, "metal", sides=36)
    a = np.linspace(0, np.pi, 17)
    k.tube(np.stack([0.112 * np.cos(a), 0 * a, -0.10 + 0.10 * np.sin(a)], 1), 0.005, dark(c, 0.8), "metal", 8)
    k.cyl((-0.035, 0, 0), (0.035, 0, 0), 0.012, 0.012, WOOD, "wood", 0.004, 12)
    if fill:
        k.cyl((0, 0, -0.13), (0, 0, -0.115), 0.098, 0.101, fill, "gloss", 0.003, 32)


@prop("fish", "a fish", "#3fa9e0", half=0.03)
def _(k, c, **s):
    k.sdf(ellipsoid((0, 0, 0), (0.115, 0.028, 0.050)), 0.008, fade("#eaf6ff", c, -0.04, 0.02), "fishskin")
    k.slab(rounded([(0.095, 0.0), (0.165, 0.052), (0.150, 0.0), (0.165, -0.052)], 0.008), -0.005, 0.005, c, "gloss", 0.003)
    k.slab(rounded([(-0.03, 0.044), (0.055, 0.036), (0.040, 0.076), (0.0, 0.080)], 0.012), -0.004, 0.004, dark(c, 0.8), "gloss", 0.002)
    for d in (1, -1):
        k.ball((-0.078, 0.021 * d, 0.012), (0.012, 0.006, 0.012), "#ffffff", "gloss", nu=12, nv=8)
        k.ball((-0.080, 0.026 * d, 0.012), (0.006, 0.003, 0.006), "#111111", "gloss", nu=8, nv=6)


@prop("bone", "a bone", "#f7efdc", half=0.03)
def _(k, c, **s):
    q = capsule((-0.09, 0, 0), (0.09, 0, 0), 0.019)
    for x in (1, -1):
        for z in (1, -1):
            q = q.join(sphere((0.102 * x, 0, 0.022 * z), 0.027), 0.02)
    k.sdf(q, 0.008, c, "soft")


@prop("map", "a treasure map", "#ecd2a0", two=1)
def _(k, c, **s):
    n, m = 22, 14
    X, Z = np.meshgrid(np.linspace(-0.16, 0.16, n), np.linspace(-0.11, 0.11, m), indexing="ij")
    Y = 0.012 * np.sin(X * 38) * (1 + 3 * Z)
    r = np.random.default_rng(5)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    Q = np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1], -1).reshape(-1, 4)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    k.put(V, [Q], C(c) * (0.9 + 0.12 * noise3(V, 22, 3))[:, None], "paper")
    path = curve([(-0.12, -0.05), (-0.06, 0.02), (0.0, -0.03), (0.05, 0.03), (0.10, 0.045)], 60)
    for a in range(0, 56, 7):
        p = path[a:a + 4]
        k.tube(np.stack([p[:, 0], 0.012 * np.sin(p[:, 0] * 38) * (1 + 3 * p[:, 1]) - 0.003, p[:, 1]], 1), 0.0035, "#7a3b1e", "matte", 6)
    for d in (1, -1):
        s_ = np.linspace(-1, 1, 12)
        x_, z_ = 0.115 + 0.018 * s_, 0.055 + 0.018 * d * s_
        k.tube(np.stack([x_, 0.012 * np.sin(x_ * 38) * (1 + 3 * z_) - 0.003, z_], 1), 0.0040, "#d02a22", "matte", 6)


@prop("scroll", "a rolled paper scroll", "#f0dcb0", half=0.03)
def _(k, c, **s):
    k.cyl((-0.10, 0, 0), (0.10, 0, 0), 0.027, 0.027, c, "paper", 0.004, 22)
    k.ring((0, 0, 0), (1, 0, 0), 0.028, 0.006, "#c9242e", "ribbon", 24, 8)
    k.ball((0, -0.032, 0), (0.014, 0.007, 0.014), "#c9242e", "gloss", nu=12, nv=8)


@prop("potion", "a bubbling magic potion", "#4dff8a", half=0.04)
def _(k, c, **s):
    a = np.linspace(-np.pi / 2, 1.12, 20)
    ball = lambda r: [(max(r * np.cos(x), 0.0), -0.018 + 0.90 * r * np.sin(x)) for x in a]
    k.lathe([(0, -0.075), (0.028, -0.075)] + ball(0.066)[6:] + [(0.019, 0.044), (0.017, 0.050), (0.017, 0.074), (0.022, 0.078), (0.021, 0.086), (0, 0.086)], (0.90, 0.97, 0.98), "glass", sides=48)
    k.lathe([(0, -0.068), (0.026, -0.068)] + [x for x in ball(0.060)[6:] if x[1] < -0.012] + [(0.0597, -0.011), (0, -0.010)], c, "glow", sides=48, glow=1.3)
    k.cyl((0, 0, 0.076), (0, 0, 0.112), 0.016, 0.020, WOOD, "wood", 0.004, 14)
    for x, z in ((0.012, -0.004), (-0.018, 0.004), (0.002, 0.018)):
        k.ball((x, 0, z), 0.007, light(c, 0.5), "glow", nu=8, nv=6, glow=2)


@prop("wand", "a magic wand with a star", "#2b2a33", half=0.01)
def _(k, c, glow="#ffe066", **s):
    k.cyl((0, 0, -0.10), (0, 0, 0.20), 0.009, 0.007, c, "gloss", 0.003, 12)
    k.cyl((0, 0, 0.17), (0, 0, 0.205), 0.0105, 0.0095, "#ffffff", "gloss", 0.003, 12)
    k.slab(star(5, 0.058, 0.026), -0.010, 0.010, glow, "glow", 0.007, at=(0, 0, 0.245), glow=3.5)


@prop("mic", "a microphone", INK, half=0.016)
def _(k, c, **s):
    k.cyl((0, 0, -0.10), (0, 0, 0.075), 0.014, 0.020, c, "plastic", 0.005, 18)
    k.ball((0, 0, 0.105), (0.036, 0.036, 0.040), lambda V: C("#c3cad2") * (0.55 + 0.55 * (np.abs(np.sin(V[:, 2] * 240)) > 0.4))[:, None], "metal", nu=28, nv=30)
    k.ring((0, 0, 0.082), (0, 0, 1), 0.030, 0.005, GOLD, "metal", 26, 8)


@prop("camera", "a camera", INK, two=1, half=0.08)
def _(k, c, **s):
    k.box((0, 0, 0), (0.082, 0.030, 0.052), c, "plastic", 0.012)
    k.box((0, 0, 0.054), (0.028, 0.026, 0.014), STEEL, "metal", 0.006)
    k.cyl((0, -0.028, -0.004), (0, -0.072, -0.004), 0.040, 0.037, "#3a3d47", "plastic", 0.006, 28)
    k.ball((0, -0.064, -0.004), (0.029, 0.014, 0.029), "#2a4f8f", "gloss", nu=20, nv=12)
    k.cyl((0.055, 0, 0.050), (0.055, 0, 0.062), 0.012, 0.012, "#d8382c", "gloss", 0.003, 14)


@prop("guitar", "a guitar", "#e08a2e", two=1, half=0.02)
def _(k, c, **s):
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    r = 0.115 + 0.022 * np.cos(2 * a) - 0.020 * np.sin(a)
    O = np.stack([r * np.cos(a) * 0.98, r * np.sin(a) * 1.25 - 0.17], 1)
    O[:, 0] *= 1 - 0.22 * np.exp(-((O[:, 1] + 0.14) / 0.04) ** 2)
    k.slab(O, -0.035, 0.035, fade("#ffc565", c, 0.2, -0.35, 2), "polish", 0.010)
    k.cyl((0, -0.034, -0.12), (0, -0.0365, -0.12), 0.034, 0.034, "#2c1509", "matte", 0.001, 26)
    k.box((0, -0.034, 0.09), (0.017, 0.012, 0.21), DARKWOOD, "wood", 0.005)
    k.box((0, -0.030, 0.33), (0.026, 0.010, 0.045), DARKWOOD, "wood", 0.008, R=(-8, 0, 0))
    k.box((0, -0.042, -0.225), (0.042, 0.007, 0.009), INK, "gloss", 0.003)
    for i in range(4):
        x = (i - 1.5) * 0.0075
        k.cyl((x, -0.049, -0.225), (x, -0.047, 0.31), 0.0012, 0.0012, "#eef2f6", "metal", 0.0003, 5)
        k.ball(((1 if i % 2 else -1) * 0.032, -0.03, 0.315 + 0.025 * (i // 2)), 0.007, STEEL, "metal", nu=8, nv=6)


@prop("skateboard", "a skateboard", "#35c4ff", half=0.09)
def _(k, c, **s):
    n = 40
    t = np.linspace(-1, 1, n)
    y = t * 0.30
    z = 0.05 * smoothstep(0.62, 1.0, np.abs(t))
    w = 0.082 * np.sqrt(np.clip(1 - np.clip((np.abs(t) - 0.75) / 0.25, 0, 1) ** 2, 0.02, 1))
    V = np.concatenate([np.stack([s_ * w, y, z + dz], 1) for s_, dz in ((-1, 0.008), (1, 0.008), (1, -0.008), (-1, -0.008))])
    i = np.arange(n - 1)
    q = lambda a, b: np.stack([a * n + i, b * n + i, b * n + i + 1, a * n + i + 1], 1)
    col = np.concatenate([np.tile(C(INK), (2 * n, 1)), np.tile(C(c), (2 * n, 1))])
    k.put(V, [np.concatenate([q(0, 1), q(1, 2), q(2, 3), q(3, 0)])], col, "gloss", flat=True)
    for yy in (0.17, -0.17):
        k.box((0, yy, -0.022), (0.022, 0.020, 0.014), STEEL, "metal", 0.005)
        k.cyl((-0.075, yy, -0.036), (0.075, yy, -0.036), 0.007, 0.007, STEEL, "metal", 0.002, 10)
        for d in (1, -1):
            k.cyl((0.055 * d, yy, -0.036), (0.085 * d, yy, -0.036), 0.027, 0.027, "#ffd23f", "plastic", 0.008, 20)


@prop("umbrella", "an open umbrella", "#ff5a4d", half=0.012)
def _(k, c, **s):
    k.cyl((0, 0, -0.10), (0, 0, 0.62), 0.007, 0.007, STEEL, "metal", 0.002, 10)
    k.tube(curve([(0, 0, -0.06), (0, 0, -0.13), (0.024, 0, -0.155), (0.048, 0, -0.13)], 11), 0.013, DARKWOOD, "wood", 10)
    n, m = 64, 12
    a, q = np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0, 1, m)
    sc = 1 - 0.09 * np.abs(np.sin(a * 4))[:, None] * q[None] ** 2
    R_ = 0.40 * np.sin(q * 1.28)[None] / np.sin(1.28) * sc
    Z = 0.62 - 0.20 * (1 - np.cos(q * 1.35))[None] / (1 - np.cos(1.35)) + 0.028 * np.abs(np.sin(a * 4))[:, None] * q[None] ** 3
    V = np.stack([R_ * np.cos(a)[:, None], R_ * np.sin(a)[:, None], Z], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(m - 1), indexing="ij")
    Q = np.stack([i * m + j, i * m + j + 1, ((i + 1) % n) * m + j + 1, ((i + 1) % n) * m + j], -1).reshape(-1, 4)[:, ::-1]
    col = np.where(((np.arange(n) // 8) % 2)[:, None, None] == 0, C(c), C("#fff4e2")) * np.ones((n, m, 1))
    k.put(V, [Q[:, ::-1]], col.reshape(-1, 3), "cloth")
    k.cyl((0, 0, 0.61), (0, 0, 0.67), 0.010, 0.003, STEEL, "metal", 0.002, 10)


@prop("watch", "a gadget for the wrist with a glowing six-sided dial (lies around the wrist)", "#1d6f7a", half=0.045)
def _(k, c, glow="#ffb03a", **s):
    k.ring((0, 0, 0), (0, 0, 1), 0.050, 0.012, c, "plastic", 32, 10, scale=(1, 1, 1.7))
    k.slab(circle(6, 0.043), 0.0, 0.026, "#e8ecf2", "paint", 0.007, at=(0, -0.050, 0))
    k.slab(circle(6, 0.029), 0.024, 0.031, glow, "glow", 0.003, at=(0, -0.050, 0), glow=3.5)
    for d in (1, -1):
        k.box((0.050 * d, -0.055, 0), (0.008, 0.009, 0.012), INK, "gloss", 0.004)


# ---------------------------------------------------------------- plants (also used by places.py)

def leaves(k, c, r, n, size, low, high, seed=0, mat="leaf", core_="#1f4a22", lift=0.35):
    """A ball of foliage: folded, pointed leaves on an ellipsoid, shaded partly like one soft shape and partly each for itself."""
    g = np.random.default_rng(seed)
    n, size = int(n * 1.7), size * 0.82
    c, r = np.asarray(c, float), np.broadcast_to(np.asarray(r, float), (3,))
    d = unit(g.normal(size=(n, 3)))
    d[:, 2] = np.where(d[:, 2] < -0.55, -d[:, 2] * 0.6, d[:, 2])
    d = unit(d)
    deep = g.uniform(0, 1, n) ** 2                                       # some sit further inside, in the shade
    p = c + d * r * (1.05 + 0.17 * noise3(d, 2.3, seed) - 0.24 * deep)[:, None]
    nn = unit(d / r)
    out = unit(nn + g.normal(size=(n, 3)) * 0.55)
    along = unit(np.cross(out, g.normal(size=(n, 3))) + nn * lift + [0, 0, -0.15])
    side = unit(np.cross(along, out))
    s = size * g.uniform(0.7, 1.35, n)[:, None]
    up = np.cross(side, along)
    up *= np.sign((up * nn).sum(1))[:, None]
    side = np.cross(along, up)
    at = lambda a, w, h: p + (along * a + side * w + up * h) * s
    V = np.stack([at(-0.52, 0, -0.03), at(-0.20, 0.27, 0.09), at(-0.18, 0, 0), at(-0.20, -0.27, 0.09), at(0.20, 0.23, 0.05), at(0.20, 0, -0.03), at(0.20, -0.23, 0.05), at(0.66, 0, -0.13)], 1).reshape(-1, 3)
    i = np.arange(n)[:, None] * 8
    F = [np.concatenate([i + f for f in ([0, 1, 2], [0, 2, 3], [4, 7, 5], [5, 7, 6])]), np.concatenate([i + f for f in ([1, 4, 5, 2], [2, 5, 6, 3])])]
    t = np.clip(0.5 + 0.5 * d[:, 2] + 0.18 * noise3(p, 1.2 / max(r), seed + 3) + g.uniform(-0.12, 0.12, n) - 0.30 * deep, 0, 1)[:, None]
    col = (C(low) + (C(high) - C(low)) * t) * (g.uniform(0.86, 1.12, n)[:, None] + g.uniform(-0.05, 0.05, (n, 1)) * [1.0, 0, -1.0])
    N = np.repeat(unit(nn * 0.70 + up * 0.55), 8, 0) - np.tile([0, 1, 0, -1, 1, 0, -1, 0], n)[:, None] * np.repeat(side, 8, 0) * 0.28
    k.put(V, F, np.repeat(col, 8, 0), mat, N=unit(N), glow=np.tile([0, 1.0, 0, -1.0, 1.0, 0, -1.0, 0], n), bend=np.full(len(V), 0.25), phase=np.repeat(g.uniform(0, 6.28, n), 8))
    k.ball(c, r * 0.80, core_, "matte", nu=16, nv=10)


def k_tree(k, height=4.0, seed=0, low="#2f7a34", high="#8fce4a", trunk="#7a5230", leaf=0.16, dense=1.0, core_=None):
    """A round, friendly tree."""
    core_ = dark(low, 0.62) if core_ is None else core_
    g = np.random.default_rng(seed)
    h = height
    top = np.array([g.uniform(-0.05, 0.05) * h, g.uniform(-0.05, 0.05) * h, 0.60 * h])
    P = curve([(0, 0, -0.05 * h), (g.uniform(-0.02, 0.02) * h, 0, 0.18 * h), top * [0.6, 0.6, 0.62], top], 14)
    k.tube(P, np.interp(np.linspace(0, 1, 14), [0, 0.10, 0.3, 1], [0.085, 0.052, 0.042, 0.024]) * h, trunk, "bark", 14)
    for a in np.linspace(0, 6.28, 6)[:-1] + g.uniform(0, 1):
        k.tube(curve([(0, 0, 0.07 * h), (0.055 * h * np.cos(a), 0.055 * h * np.sin(a), 0.022 * h), (0.12 * h * np.cos(a), 0.12 * h * np.sin(a), -0.02 * h)], 6), np.linspace(0.030, 0.008, 6) * h, trunk, "bark", 8)
    blobs = [(top + [0, 0, 0.12 * h], 0.235 * h)]
    for i in range(6):
        a = i * 1.047 + g.uniform(-0.2, 0.2)
        q = top + np.array([np.cos(a) * 0.205, np.sin(a) * 0.205, g.uniform(-0.06, 0.05)]) * h
        blobs.append((q, g.uniform(0.145, 0.185) * h))
        k.tube(curve([top * [0.8, 0.8, 0.80], (top * [0.8, 0.8, 0.8] + q) / 2 + [0, 0, -0.01 * h], q], 5), np.linspace(0.022, 0.010, 5) * h, trunk, "bark", 7)
    for i in range(3):
        a = i * 2.1 + 0.5
        blobs.append((top + np.array([np.cos(a) * 0.105, np.sin(a) * 0.105, 0.225]) * h, g.uniform(0.12, 0.15) * h))
    for i, (c, r) in enumerate(blobs):
        leaves(k, c, (r, r, r * 0.86), int(520 * dense), leaf * (h / 4) ** 0.5, low, high, seed * 31 + i, core_=core_)


def k_bush(k, r=0.5, seed=0, low="#2c7031", high="#86c846", leaf=0.10, flowers=None, core_="#23542a"):
    g = np.random.default_rng(seed)
    for i in range(5):
        a = i * 1.257 + g.uniform(-0.3, 0.3)
        q = np.array([np.cos(a) * 0.55, np.sin(a) * 0.45, 0.42 + 0.22 * g.random()]) * r if i else np.array([0, 0, 0.62]) * r
        leaves(k, q, np.array([0.60, 0.55, 0.52]) * r, 300, leaf, low, high, seed * 7 + i, core_=core_)
    if flowers:
        d = unit(g.normal(size=(26, 3)) * [1, 1, 0.6] + [0, 0, 0.45])
        for q in d:
            k.ball(q * r * [1.05, 0.98, 0.72] + [0, 0, 0.45 * r], 0.040, flowers, "soft", nu=10, nv=7)


def k_pine(k, height=4.0, seed=0, low="#123f35", high="#3f8f5a", snow=0.0, trunk="#5b3d28", tiers=11):
    """A fir with drooping branches, bare or loaded with snow (snow 0..1)."""
    g = np.random.default_rng(seed)
    h = height
    k.tube(np.array([[0, 0, -0.04 * h], [0, 0, 0.10 * h], [0, 0, 0.5 * h], [0, 0, 0.94 * h]]), np.array([0.050, 0.036, 0.024, 0.006]) * h, trunk, "bark", 10)
    k.lathe([(0.17 * h, 0.17 * h), (0.10 * h, 0.45 * h), (0.02 * h, 0.90 * h)], dark(low, 0.55), "matte", sides=14)
    for i in range(tiers):
        u = i / (tiers - 1)
        z, R_ = (0.15 + 0.77 * u) * h, (0.29 * (1 - u) ** 0.85 + 0.045) * h
        n = int(round(13 - 5 * u))
        for j in range(n):
            a = 360 * (j + 0.5 * (i % 2)) / n + g.uniform(-9, 9)
            L = R_ * g.uniform(0.86, 1.12)
            V, Q, t = blade(L, L * 0.36, 0.42 + 0.10 * (1 - u), 7, 0.34, 1.2, 0.55)
            tilt = 62 + 14 * (1 - u) + g.uniform(-5, 5)
            M = euler(0, 0, a) @ euler(tilt, 0, 0)
            col = C(low) + (C(high) - C(low)) * (t[:, None] ** 1.2)
            k.put(V, Q[:, ::-1], col * g.uniform(0.85, 1.12), "leaf", at=(0, 0, z + 0.02 * h * g.uniform(-1, 1)), R=M, bend=t * 0.25, phase=np.full(len(V), g.uniform(0, 6.28)))
            if snow and g.random() < 0.5 + 0.5 * snow:
                V2, Q2, t2 = blade(L * 0.92, L * 0.31 * (0.6 + 0.4 * snow), 0.42 + 0.10 * (1 - u), 7, 0.10, 1.2, 0.60)
                k.put(V2, Q2[:, ::-1], "#eef5ff", "snow", at=(0, 0, z + 0.030 * h * (1 - 0.4 * u)), R=M, bend=t2 * 0.25, phase=np.full(len(V2), 0.0))
    if snow:
        k.ball((0, 0, 0.935 * h), (0.022 * h, 0.022 * h, 0.030 * h), "#eef5ff", "snow", nu=12, nv=8)


def _needles():
    """Hair that is lost in the haze like everything else far away."""
    m, g = material("FirNeedles")
    if g is None:
        return m
    i = g.node("ShaderNodeHairInfo")
    col = g.mix(g.range(i.outputs["Intercept"], 0.35, 1.0, smooth=True), g.attr("fur"), g.attr("tip"))
    k = g.math("MULTIPLY", g.range(i.outputs["Intercept"], 0.0, 0.55, 0.55, 1.0, smooth=True), g.range(i.outputs["Random"], 0, 1, 0.78, 1.22))
    b = g.node("ShaderNodeBsdfHairPrincipled", {"Color": g.vmath("MINIMUM", g.vmath("SCALE", col, scale=k), (0.93, 0.93, 0.93)), "Roughness": 0.45, "Radial Roughness": 0.6, "Random Roughness": 0.2},
               model="CHIANG", parametrization="COLOR")
    g.out(materials._air(g, b.outputs[0]))
    return m


def fir(name, coll, seed=0, snow=1.0, n=26000, low="#1c4636", inside="#10291f", tiers=8, fine=1.0):
    """A fir one unit high like the ones in Gublu's valley: cushions of snow on drooping branches, real needles below them.
    Returns [body, needles, trunk]; plant_fir() puts copies of it into the world that share everything."""
    from . import fur
    r = np.random.default_rng(seed)
    s = None
    for i in range(tiers):
        t = i / (tiers - 1)
        z, rad, th = 0.16 + 0.76 * t, 0.255 * (1 - t) ** 0.85 + 0.030, 0.105 * (1 - 0.45 * t)

        def fn(P, z=z, rad=rad, th=th, ph=r.random() * 6.28, lob=int(r.integers(6, 9))):
            q, a = np.hypot(P[:, 0], P[:, 1]), np.arctan2(P[:, 1], P[:, 0])
            ragged = rad * (0.86 + 0.14 * np.cos(a * lob + ph) + 0.06 * np.cos(a * (2 * lob + 3) - ph))
            return np.maximum(np.maximum(P[:, 2] - z - th * (1 - 1.9 * q / rad), (z - th * 0.75 - 0.55 * th * q / rad) - P[:, 2]) * 0.55, (q - ragged) * 0.8)
        sk = Shape(fn, (-rad * 1.1, -rad * 1.1, z - th * 2), (rad * 1.1, rad * 1.1, z + th * 1.2))
        s = sk if s is None else s.join(sk, 0.04)
    V, Q = polygonize(s, 0.0105 / fine, project=1)
    V = (V + 0.018 * np.stack([noise3(V, 9, k) for k in (1, 2, 3)], -1)).astype(F32)
    T = fur.triangulate(Q)
    N = fur.vertex_normals(V, T)
    white = (smoothstep(0.30, 0.62, N[:, 2] + 0.35 * noise3(V, 7, 9) - 0.5 * (1 - snow)) * min(1.0, snow * 2)).astype(F32)
    k = Kit()
    k.put(V + N * (white * 0.012)[:, None], [Q], C(inside) + (C("#eaf1fb") - C(inside)) * white[:, None], "fir")
    body = k.build(name, coll)
    _, _, P0, N0 = fur.scatter(V, T, n, (1 - 0.93 * white).astype(F32), r)
    out = np.stack([P0[:, 0], P0[:, 1], np.full(n, -0.066)], -1).astype(F32)
    P = fur.grow(P0, N0, (0.038 * r.uniform(0.6, 1.2, n)).astype(F32), out, r, segs=3, lift=0.35, droop=0.25, wave=0.25, wave_scale=9, frizz=0.2, clumps=((14, 0.35, 1.2),))
    c = C(low) * r.uniform(0.7, 1.4, (n, 1)).astype(F32)
    hair = fur.curves_object(name + "_needles", P, coll, _needles(), 0.0016 * (26000 / n) ** 0.5, 0.3, c, c * 1.8)
    k = Kit()
    k.tube([(0, 0, -0.06), (0, 0, 0.5), (0, 0, 0.95)], [0.035, 0.022, 0.006], "#5b3d28", "bark", 12)
    return [body, hair, k.build(name + "_trunk", coll)]


def plant_fir(parts, name, coll, x, y, z, size, turn=0.0, tilt=(0.0, 0.0)):
    """A copy of a fir that shares its mesh and its needles: costs next to nothing."""
    out = []
    for o in parts:
        c = o.copy()
        c.name = f"{name}_{len(out)}"
        c.location, c.scale, c.rotation_euler = (x, y, z), (size,) * 3, (np.radians(tilt[0]), np.radians(tilt[1]), np.radians(turn))
        out.append(core.add(c, coll))
    return out


def k_palm(k, height=4.0, seed=0, low="#2a7d3c", high="#a5d651", trunk="#a8794a", fronds=10, nuts=True):
    g = np.random.default_rng(seed)
    h = height
    P = curve([(0, 0, -0.03 * h), (0.02 * h, 0, 0.25 * h), (0.09 * h, 0, 0.6 * h), (0.19 * h, 0, 0.9 * h)], 26)
    r = np.linspace(0.042, 0.026, 26) * h * (1 + 0.10 * (np.arange(26) % 2))
    k.tube(P, r, lambda V: C(trunk) * (0.8 + 0.25 * (np.sin(V[:, 2] * 34 / h * 2.6) > 0))[:, None], "bark", 12)
    T = P[-1]
    for i in range(fronds):
        a = 360 * i / fronds + g.uniform(-10, 10)
        up = g.uniform(0.35, 0.75) if i % 2 else g.uniform(-0.05, 0.35)
        L = 0.42 * h * g.uniform(0.9, 1.1)
        s = np.linspace(0, 1, 12)
        q = np.stack([0 * s, -L * s * (0.95 - 0.18 * s), L * (up * s - (0.55 + 0.30 * up) * s ** 2)], 1)
        M = euler(0, 0, a)
        k.tube(T + q @ M.T, np.linspace(0.010, 0.003, 12) * h, dark(low, 0.9), "matte", 6)
        tang = unit(np.gradient(q, axis=0))
        for j in range(1, 24):
            u = j / 23.5
            p = np.array([np.interp(u, s, q[:, m]) for m in range(3)])
            d = np.array([np.interp(u, s, tang[:, m]) for m in range(3)])
            ln = L * 0.34 * np.sin(np.pi * min(1, 0.16 + 0.84 * u)) ** 0.7 + 0.02 * h
            for sd in (1, -1):
                w = unit(np.array([sd * 1.0, 0, -0.42]) + d * 0.75)
                b = np.cross(w, [0, 0, 1.0])
                b = unit(np.cross([0, 0, 1.0], w)) * 0.016 * h
                V = np.stack([p - b * 0.5, p + b * 0.5, p + w * ln * 0.55 + b * 0.55, p + w * ln, p + w * ln * 0.55 - b * 0.55])
                col = C(low) + (C(high) - C(low)) * (0.25 + 0.6 * u + 0.1 * g.random())
                nn = unit(np.cross(V[1] - V[0], V[2] - V[0]))
                f = np.array([[0, 1, 2], [0, 2, 4], [4, 2, 3]])
                if nn[2] < 0:
                    f, nn = f[:, ::-1], -nn
                k.put(V @ M.T + T, [f], np.tile(col, (5, 1)), "leaf", N=np.tile(M @ unit(nn + [0, 0, 0.6]), (5, 1)), bend=np.array([0.1, 0.1, 0.3, 0.45, 0.3]) * u, phase=np.full(5, i * 1.3))
    if nuts:
        for a in (0.3, 2.2, 4.3):
            k.ball(T + np.array([np.cos(a), np.sin(a), -0.9]) * 0.045 * h, 0.030 * h, "#6e4a2a", "matte", nu=14, nv=9)


def k_mushroom(k, h=0.6, c="#e8402f", spots="#fff6e8", stem="#f6ead2", seed=0, cap=0.42):
    g = np.random.default_rng(seed)
    k.lathe([(0, 0), (0.17 * h, 0), (0.15 * h, 0.06 * h), (0.105 * h, 0.30 * h), (0.10 * h, 0.62 * h), (0.14 * h, 0.70 * h)], fade(dark(stem, 0.8), stem, 0, 0.5 * h), "stalk", sides=22)
    R_ = cap * h
    k.lathe([(0.10 * h, 0.67 * h), (0.6 * R_, 0.61 * h), (0.93 * R_, 0.575 * h)], fade("#d9b98f", "#fff1d6", 0.57 * h, 0.68 * h), "stalk", sides=34)
    k.lathe([(0.93 * R_, 0.575 * h), (1.0 * R_, 0.60 * h), (0.97 * R_, 0.68 * h), (0.78 * R_, 0.83 * h), (0.46 * R_, 0.95 * h), (0.16 * R_, 0.995 * h), (0, 1.0 * h)], fade(dark(c, 0.72), c, 0.58 * h, 0.85 * h), "cap", sides=34, crease=60)
    if spots:
        for i in range(11):
            a, u = i * 2.4 + g.uniform(-0.2, 0.2), np.sqrt((i + 0.3) / 11) * 0.93
            q, z = np.interp(u, [0, 0.16, 0.46, 0.78, 0.97], [0, 0.16, 0.46, 0.78, 0.97]) * R_, np.interp(u, [0, 0.16, 0.46, 0.78, 0.97], [1.0, 0.995, 0.95, 0.83, 0.68]) * h
            n = unit(np.array([np.cos(a) * u * 0.9, np.sin(a) * u * 0.9, np.sqrt(max(0.05, 1 - (u * 0.9) ** 2))]))
            s = g.uniform(0.045, 0.085) * h * (1.1 - 0.4 * u)
            k.ball((q * np.cos(a), q * np.sin(a), z), (s, s, s * 0.30), spots, "wart", R=between((0, 0, 0), n), nu=14, nv=8)


@prop("tree", "a round leafy tree", "#8fce4a")
def _(k, c, height=3.4, seed=0, **s):
    k_tree(k, height, seed, low=dark(c, 0.33), high=c)


@prop("pine", "a fir tree (snow=0..1)", "#3f8f5a")
def _(k, c, height=3.4, seed=0, snow=0.0, **s):
    k_pine(k, height, seed, low=dark(c, 0.30), high=c, snow=snow)


@prop("palm", "a palm tree", "#a5d651")
def _(k, c, height=3.6, seed=0, **s):
    k_palm(k, height, seed, low=dark(c, 0.35), high=c)


@prop("bush", "a bush (flowers='#ff77aa')", "#86c846")
def _(k, c, radius=0.5, seed=0, flowers=None, **s):
    k_bush(k, radius, seed, low=dark(c, 0.33), high=c, flowers=flowers)


@prop("mushroom", "a toadstool as big as a character", "#e8402f")
def _(k, c, height=0.9, seed=0, **s):
    k_mushroom(k, height, c, seed=seed)


@prop("boulder", "a big rock to hide behind", "#8a93a0")
def _(k, c, radius=0.6, seed=1, **s):
    k.sdf(boulder_shape(radius, seed, flat=0.8), radius * 0.075, c, "stone", at=(0, 0, radius * 0.55))


@prop("log", "a fallen tree trunk to sit on", "#7a5636")
def _(k, c, length=1.8, **s):
    r = 0.20
    k.lathe([(0, -length / 2), (r * 0.9, -length / 2), (r, -length / 2 + 0.03), (r * 0.96, 0), (r * 1.02, length / 2 - 0.03), (r * 0.92, length / 2), (0, length / 2)], c, "log", at=(0, 0, r * 0.94), R=(0, 90, 0), sides=26)
    for d in (1, -1):
        k.cyl((d * length / 2, 0, r * 0.94), (d * (length / 2 + 0.006), 0, r * 0.94), r * 0.86, r * 0.86, "#e0b880", "stump", 0.003, 30)
    k.cyl((0.35, -0.05, 0.32), (0.44, -0.10, 0.50), 0.045, 0.036, c, "bark", 0.008, 12)
    k.sdf(ellipsoid((-0.35, 0.03, 2 * r * 0.94 - 0.01), (0.34, 0.15, 0.05)).bump(lambda P: noise3(P, 12, 2), 0.02), 0.02, fade("#4f8a2e", "#8cc447", 0.3, 0.42), "cloth")


@prop("crate", "a wooden crate", "#c08a4e")
def _(k, c, **s):
    h = 0.27
    k.box((0, 0, h), (h - 0.02, h - 0.02, h - 0.02), dark(c, 0.62), "wood", 0.006)
    for y in (1, -1):
        for z in (0.035, h, 2 * h - 0.035):
            k.box((0, y * (h - 0.012), z), (h, 0.014, 0.036 if z != h else 0.05), c, "plank", 0.007)
            k.box((y * (h - 0.012), 0, z), (0.014, h, 0.036 if z != h else 0.05), c, "joist", 0.007)
        for x in (1, -1):
            k.box((x * (h - 0.035), y * (h - 0.002), h), (0.036, 0.014, h), light(c, 0.08), "wood", 0.007)
            k.box((x * (h - 0.002), y * (h - 0.035), h), (0.014, 0.036, h), light(c, 0.08), "wood", 0.007)
    for x in np.linspace(-1, 1, 5):
        k.box((x * (h - 0.055), 0, 2 * h - 0.012), (0.050, h - 0.01, 0.014), light(c, 0.05), "joist", 0.006)


@prop("barrel", "a wooden barrel", "#b5763d")
def _(k, c, **s):
    k.lathe([(0, 0.02), (0.20, 0.02), (0.215, 0.0), (0.225, 0.0), (0.262, 0.17), (0.272, 0.31), (0.262, 0.45), (0.225, 0.62), (0.215, 0.62), (0.205, 0.60), (0, 0.60)], c, "wood", sides=80, crease=30)
    k.boards(lambda M: np.floor((np.arctan2(M[:, 0], -M[:, 1]) + np.pi) / (2 * np.pi) * 16 + 1e-6))
    for z, r in ((0.07, 0.243), (0.20, 0.270), (0.42, 0.270), (0.55, 0.243)):
        k.lathe([(r - 0.01, z - 0.024), (r + 0.004, z - 0.022), (r + 0.007, z), (r + 0.004, z + 0.022), (r - 0.01, z + 0.024)], "#6d7682", "metal", sides=48)


@prop("chest", "a treasure chest (open=0..1)", "#a8622c")
def _(k, c, open=0.0, **s):
    w, d, h = 0.36, 0.23, 0.26
    k.box((0, 0, h / 2), (w, d, h / 2), c, "plank", 0.012)
    k.box((0, 0, h - 0.002), (w - 0.03, d - 0.03, 0.006), "#2a1408", "matte", 0.002)
    for x in (-0.22, 0.22):
        k.box((x, 0, h / 2), (0.034, d + 0.008, h / 2 + 0.003), GOLD, "metal", 0.006)
    L = Kit()
    a = np.linspace(0, np.pi, 17)
    O = np.concatenate([np.stack([d * np.cos(a), 0.17 * np.sin(a) + 0.02], 1), [[-d, 0], [d, 0]]])
    turn = np.array([[0, 0, 1.0], [1.0, 0, 0], [0, 1.0, 0]])
    L.slab(O, -w, w, c, "plank", 0.012, "xy", R=turn)
    for x in (-0.22, 0.22):
        L.slab(O * 1.035, x - 0.034, x + 0.034, GOLD, "metal", 0.006, "xy", R=turn)
    L.box((0, -d - 0.012, 0.0), (0.052, 0.014, 0.060), GOLD, "metal", 0.010)
    L.cyl((0, -d - 0.028, -0.01), (0, -d - 0.024, -0.01), 0.014, 0.014, INK, "matte", 0.002, 14)
    M = euler(-105 * open, 0, 0)
    k.join(L, at=np.array([0, d, h]) + M @ np.array([0, -d, 0]), R=M)
    if open > 0.2:
        r = np.random.default_rng(3)
        k.sdf(ellipsoid((0, 0.0, h - 0.05), (w - 0.04, d - 0.04, 0.12)).bump(lambda P: noise3(P, 26, 2), 0.02), 0.02, GOLD, "metal")
        for i in range(26):
            p = np.array([r.uniform(-1, 1) * (w - 0.09), r.uniform(-1, 1) * (d - 0.09), 0])
            p[2] = h - 0.05 + 0.12 * np.sqrt(max(0.05, 1 - (p[0] / (w - 0.04)) ** 2 - (p[1] / (d - 0.04)) ** 2)) + 0.008
            k.cyl(p, p + unit(r.normal(size=3) * 0.5 + [0, 0, 1]) * 0.010, 0.036, 0.036, GOLD, "metal", 0.003, 16)
        for q, x in (("#ff3355", -0.15), ("#28c7ff", 0.10), ("#3dff8a", 0.0)):
            k.ball((x, -0.05, h + 0.085), 0.030, q, "crystal", nu=8, nv=5, glow=0.4)


@prop("table", "a table", WOOD)
def _(k, c, w=0.6, d=0.36, h=0.55, **s):
    k.box((0, 0, h - 0.025), (w, d, 0.026), c, "plank", 0.018)
    for x in (1, -1):
        for y in (1, -1):
            k.cyl((x * (w - 0.08), y * (d - 0.07), h - 0.04), (x * (w - 0.05), y * (d - 0.045), 0), 0.034, 0.022, dark(c, 0.85), "wood", 0.006, 14)


@prop("chair", "a chair (seat 0.36 high)", "#e0563a")
def _(k, c, **s):
    k.box((0, 0, 0.34), (0.19, 0.18, 0.022), c, "paint", 0.018)
    k.slab(rounded([(-0.18, 0), (0.18, 0), (0.20, 0.34), (-0.20, 0.34)], 0.07), -0.016, 0.016, c, "paint", 0.010, at=(0, 0.18, 0.44), R=(-9, 0, 0))
    for x in (1, -1):
        k.cyl((x * 0.15, 0.165, 0.33), (x * 0.15, 0.20, 0.50), 0.016, 0.016, STEEL, "metal", 0.003, 10)
        for y in (1, -1):
            k.cyl((x * 0.15, y * 0.14, 0.33), (x * 0.18, y * 0.17, 0), 0.016, 0.013, STEEL, "metal", 0.003, 10)


@prop("bench", "a park bench (seat 0.36 high)", "#c0783c")
def _(k, c, w=0.75, **s):
    for i in range(4):
        k.box((0, -0.15 + 0.095 * i, 0.345), (w, 0.040, 0.016), c, "plank", 0.008)
    for i in range(3):
        k.box((0, 0.205 + 0.028 * i, 0.46 + 0.10 * i), (w, 0.014, 0.040), c, "plank", 0.008, R=(-14, 0, 0))
    for x in (1, -1):
        X = x * (w - 0.10)
        k.tube(curve([(X, -0.17, 0), (X, -0.16, 0.20), (X, -0.13, 0.325), (X, 0.10, 0.325), (X, 0.20, 0.36), (X, 0.285, 0.74)], 22), 0.020, "#2f3b45", "paint", 10)
        k.tube(curve([(X, 0.22, 0), (X, 0.16, 0.18), (X, 0.12, 0.325)], 8), 0.020, "#2f3b45", "paint", 10)


@prop("bed", "a cosy bed (0.36 high)", "#4a8fe0")
def _(k, c, w=0.48, d=0.95, **s):
    k.box((0, 0, 0.15), (w, d, 0.09), WOOD, "joist", 0.020)
    k.box((0, d, 0.36), (w + 0.03, 0.035, 0.36), WOOD, "plank", 0.030)
    k.box((0, -d, 0.22), (w + 0.03, 0.035, 0.22), WOOD, "plank", 0.030)
    k.box((0, 0, 0.27), (w - 0.02, d - 0.05, 0.085), "#fdf8ec", "cloth", 0.050)
    k.sdf(rounded_box((0, -0.22, 0.30), (w + 0.015, d - 0.27, 0.095), 0.07).bump(lambda P: noise3(P, 5, 3), 0.018), 0.026, lambda V: np.where((np.abs(((V[:, 0] + V[:, 1]) * 5) % 1 - 0.5) < 0.12)[:, None], light(c, 0.55), C(c)), "cloth")
    k.sdf(rounded_box((0, d - 0.24, 0.41), (w * 0.72, 0.15, 0.065), 0.06, (8, 0, 0)), 0.018, "#ffffff", "cloth")


@prop("sofa", "a sofa (seat 0.34 high)", "#ff7a59")
def _(k, c, w=0.80, **s):
    k.box((0, 0.02, 0.17), (w, 0.32, 0.10), dark(c, 0.8), "cloth", 0.04)
    for x in (-1, 1):
        k.box((x * w * 0.46, -0.03, 0.29), (w * 0.45, 0.28, 0.070), c, "cloth", 0.06)
        k.box((x * w * 0.46, 0.27, 0.50), (w * 0.45, 0.09, 0.20), c, "cloth", 0.08, R=(-10, 0, 0))
        k.box((x * (w + 0.05), 0.02, 0.28), (0.09, 0.34, 0.22), dark(c, 0.9), "cloth", 0.08)
        for y in (-0.22, 0.26):
            k.cyl((x * (w - 0.06), y, 0.08), (x * (w - 0.04), y, 0), 0.026, 0.018, DARKWOOD, "wood", 0.004, 12)
    k.box((-w * 0.6, 0.10, 0.47), (0.15, 0.06, 0.15), "#ffd23f", "cloth", 0.055, R=(-16, 10, 0))


@prop("lamp_post", "a street lamp (on=True lights its bulb)", "#2f3f4d")
def _(k, c, h=3.2, on=True, **s):
    k.lathe([(0, 0), (0.13, 0), (0.14, 0.04), (0.10, 0.10), (0.075, 0.30), (0.052, 0.36), (0.040, 0.42), (0.032, h * 0.98), (0, h)], c, "paint", sides=20)
    k.tube(curve([(0, 0, h - 0.05), (0, -0.06, h + 0.14), (0, -0.26, h + 0.20), (0, -0.46, h + 0.12)], 13), 0.028, c, "paint", 10)
    k.lathe([(0.17, 0.0), (0.165, 0.02), (0.10, 0.10), (0.045, 0.15), (0.03, 0.20), (0, 0.20)], c, "paint", at=(0, -0.46, h - 0.06), sides=26)
    k.ball((0, -0.46, h - 0.065), (0.115, 0.115, 0.075), "#ffe2a0", "glow", nu=20, nv=12, glow=9 if on else 0.5)


@prop("sign", "a sign on a post (text='PIZZA')", "#ffb52e")
def _(k, c, text="HELLO", w=None, h=0.95, ink="#fff7e6", **s):
    w = w or max(0.30, 0.085 * len(text) + 0.12)
    k.cyl((0, 0.03, 0), (0, 0.03, h + 0.16), 0.030, 0.026, WOOD, "wood", 0.006, 14)
    g = np.random.default_rng(len(text) * 7 + ord(text[0]) if text else 1)
    for i, z in enumerate((0.104, 0.0, -0.104)):                         # three painted boards, none of them quite straight
        a, b = w + g.uniform(-0.012, 0.022), w + g.uniform(-0.012, 0.022)
        e = lambda x: np.stack([x + g.uniform(-0.006, 0.006, 4), np.linspace(-0.050, 0.050, 4)], 1)
        O = np.concatenate([e(b), e(-a)[::-1]])
        k.slab(O, 0.0, 0.040, tuple(C(c) * g.uniform(0.50, 0.66)), "plank", 0.005, at=(0, 0.002 * i, h + z), R=(0, g.uniform(-0.7, 0.7), 0))
        for sd in (-1, 1):
            k.ball((sd * (w - 0.035), -0.041, h + z), (0.0085, 0.005, 0.0085), "#8f969e", "metal", nu=10, nv=7)
    letters(k, text, 0.21, ink, "paint", at=(0, -0.044, h), fit=(w * 1.80, 0.22), bold=0.034)


def letters(k, text, size, col, mat="paint", at=(0, 0, 0), R=None, depth=0.010, fit=None, glow=3.0, bold=0.022):
    """Raised lettering that looks to -Y, centred on `at` (Latin letters)."""
    cu = bpy.data.curves.new("txt", "FONT")
    cu.body, cu.size, cu.extrude, cu.align_x, cu.align_y, cu.offset = text, size, depth, "CENTER", "CENTER", size * bold
    cu.resolution_u = 3
    o = bpy.data.objects.new("txt", cu)
    bpy.context.scene.collection.objects.link(o)
    me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    V = np.empty(len(me.vertices) * 3, F32)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3).astype(float)
    me.calc_loop_triangles()
    T = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", T)
    bpy.data.objects.remove(o), bpy.data.curves.remove(cu), bpy.data.meshes.remove(me)
    if not len(V):
        return
    V[:, :2] -= (V[:, :2].min(0) + V[:, :2].max(0)) / 2
    if fit:
        V[:, :2] *= min(1.0, fit[0] / np.ptp(V[:, 0]), fit[1] / np.ptp(V[:, 1]))
    V = V @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float).T
    k.put(V, [T.reshape(-1, 3)], col, mat, at=at, R=R, flat=True, glow=glow)


@prop("hydrant", "a fire hydrant", "#e5362b")
def _(k, c, **s):
    k.lathe([(0, 0), (0.15, 0), (0.155, 0.035), (0.115, 0.05), (0.105, 0.36), (0.135, 0.37), (0.135, 0.41), (0.115, 0.42), (0.095, 0.49), (0.045, 0.54), (0.03, 0.55), (0.03, 0.58), (0, 0.59)], c, "paint", sides=30)
    for d in (1, -1):
        k.cyl((0, 0, 0.27), (d * 0.165, 0, 0.27), 0.052, 0.052, c, "paint", 0.008, 18)
        k.cyl((d * 0.155, 0, 0.27), (d * 0.190, 0, 0.27), 0.062, 0.058, "#f2c230", "paint", 0.008, 8)
    k.cyl((0, 0, 0.24), (0, -0.155, 0.24), 0.066, 0.066, c, "paint", 0.008, 20)
    k.cyl((0, -0.145, 0.24), (0, -0.180, 0.24), 0.076, 0.072, "#f2c230", "paint", 0.008, 8)


@prop("trash_can", "a dented metal bin with a lid", "#8e9aa6")
def _(k, c, **s):
    f = lambda V: C(c) * (0.86 + 0.16 * np.sin(np.arctan2(V[:, 0], V[:, 1]) * 22))[:, None]
    k.lathe([(0, 0), (0.17, 0), (0.18, 0.02), (0.205, 0.50), (0.215, 0.51), (0.215, 0.53), (0, 0.53)], f, "metal", sides=88)
    for z in (0.17, 0.34):
        k.ring((0, 0, z), (0, 0, 1), 0.186 + 0.05 * z, 0.009, c, "metal", 40, 8)
    k.lathe([(0.225, 0.525), (0.228, 0.545), (0.16, 0.60), (0.05, 0.625), (0, 0.63)], c, "metal", sides=40, R=(5, 3, 0))
    k.ring((0, 0, 0.645), (0, 1, 0), 0.042, 0.010, c, "metal", 20, 8)


@prop("cactus", "a tall cactus", "#4f9d4a")
def _(k, c, h=1.6, flower="#ff5f9e", **s):
    def rib(P0, r, n=11):
        V, f = core.sweep(P0, r, n * 4)
        m = np.tile(np.cos(np.linspace(0, 2 * np.pi * n, n * 4, endpoint=False)), len(P0))
        ctr = np.repeat(P0, n * 4, 0)
        W = V.astype(float)
        W[:len(ctr)] = ctr + (W[:len(ctr)] - ctr) * (1 + 0.10 * m)[:, None]
        col = np.tile(C(c), (len(V), 1))
        col[:len(ctr)] *= (0.80 + 0.32 * (0.5 + 0.5 * m))[:, None]
        k.put(W, f, col, "soft")
        q = np.random.default_rng(n)                                     # thorns: small stars on the ribs
        m_ = len(P0)
        row, r_i = np.meshgrid(np.linspace(1.0, m_ - 2.0, int(1.1 * m_)), np.arange(n), indexing="ij")
        row, r_i = row.ravel() + q.uniform(-0.2, 0.2, row.size), r_i.ravel()
        at = lambda x, side: (lambda i_, w_: W[i_ * n * 4 + side] * (1 - w_) + W[(i_ + 1) * n * 4 + side] * w_)(np.floor(x).astype(int), (x - np.floor(x))[:, None])
        A, mid = at(row, r_i * 4), np.stack([np.interp(row, np.arange(m_), P0[:, a]) for a in range(3)], 1)
        A, mid = np.repeat(A, 4, 0), np.repeat(mid, 4, 0)
        D = unit(unit(A - mid) + q.normal(0, 0.45, A.shape))
        S_ = unit(np.cross(D, q.normal(size=D.shape))) * 0.0022
        L_ = 0.040 * h / 1.6 * q.uniform(0.6, 1.2, len(A))[:, None]
        i_ = np.arange(len(A))[:, None] * 3
        k.put(np.stack([A - S_, A + S_, A + D * L_], 1).reshape(-1, 3), [i_ + [0, 1, 2]], "#efe3c0", "soft")
    t = np.linspace(0, 1, 18)
    dome = lambda R_: R_ * np.sqrt(np.clip(1 - np.clip((t - 0.86) / 0.14, 0, 1) ** 2, 0.004, 1)) * (0.88 + 0.12 * np.clip(t * 5, 0, 1))
    rib(np.stack([0 * t, 0 * t, t * h], 1), dome(0.17 * h / 1.6))
    for d, z, up in ((1, 0.42, 0.46), (-1, 0.58, 0.34)):
        P = curve([(0.05 * d, 0, z * h), (0.26 * d * h / 1.6, 0, z * h + 0.01), (0.36 * d * h / 1.6, 0, z * h + 0.12), (0.37 * d * h / 1.6, 0, z * h + up * h * 0.8)], 18)
        rib(P, dome(0.105 * h / 1.6), 9)
    for i in range(7):
        a = i * 0.9
        k.ball((0.035 * np.cos(a), 0.035 * np.sin(a), h + 0.012), (0.034, 0.018, 0.022), flower, "petal", R=(0, 0, np.degrees(a)), nu=10, nv=7)


def k_crystal(k, c="#4be0ff", h=0.9, n=6, seed=0, glow=0.6, spread=0.45):
    """A cluster of six-sided crystals."""
    g = np.random.default_rng(seed)
    for i in range(n):
        a, lean = g.uniform(0, 6.28), 0.0 if i == 0 else g.uniform(12, 42)
        L, r = h * (1.0 if i == 0 else g.uniform(0.35, 0.75)), h * (0.15 if i == 0 else g.uniform(0.07, 0.12))
        O = circle(6, 1.0)
        V = np.concatenate([np.concatenate([O * q, np.full((6, 1), z)], 1) for q, z in ((r * 0.75, -0.12 * L), (r, 0.62 * L), (r * 0.12, L))])
        j = np.arange(6)
        F = np.concatenate([np.stack([b + j, b + (j + 1) % 6, b + 6 + (j + 1) % 6, b + 6 + j], 1) for b in (0, 6)])
        k.put(V, [F, (12 + j)[None]], fade(dark(c, 0.55), light(c, 0.25), -0.1 * L, L), "crystal", at=(np.cos(a) * h * 0.12 * (i > 0), np.sin(a) * h * 0.12 * (i > 0), 0), R=euler(0, 0, np.degrees(a)) @ euler(0, lean * spread / 0.45, g.uniform(0, 60)), flat=True, glow=glow)


@prop("crystal", "a cluster of glowing crystals", "#4be0ff")
def _(k, c, h=0.9, seed=0, **s):
    k_crystal(k, c, h, seed=seed)


@prop("portal_gate", "a tall ring with a swirling gateway (radius=0.9)", "#35e0ff")
def _(k, c, radius=0.9, **s):
    R_ = radius
    z = R_ * 1.06
    k.ring((0, 0, z), (0, 1, 0), R_, 0.085 * R_, "#4a5162", "paint", 64, 14)
    k.ring((0, 0, z), (0, 1, 0), R_ * 0.905, 0.028 * R_, c, "glow", 64, 8, glow=6)
    for i in range(8):
        a = np.pi / 8 + i * np.pi / 4
        k.box((R_ * np.cos(a), 0, z + R_ * np.sin(a)), (0.13 * R_, 0.13 * R_, 0.085 * R_), "#7b859a", "paint", 0.02, R=(0, 90 - np.degrees(a), 0))
        k.box((R_ * np.cos(a), -0.128 * R_, z + R_ * np.sin(a)), (0.055 * R_, 0.012, 0.030 * R_), "#ffb53a", "glow", 0.004, R=(0, 90 - np.degrees(a), 0), glow=4)
    n, m = 90, 16
    a, q = np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0.0, 1, m)
    A, Q_ = np.meshgrid(a, q, indexing="ij")
    V = np.stack([Q_ * R_ * 0.9 * np.cos(A), 0.10 * R_ * (1 - Q_), z + Q_ * R_ * 0.9 * np.sin(A)], -1).reshape(-1, 3)
    w = (0.5 + 0.5 * np.sin(A * 3 + 9 * Q_ ** 0.6)) ** 1.5
    col = (C(dark(c, 0.10))[None, None] * (1 - w[..., None]) + C(c)[None, None] * w[..., None]) * (0.35 + 0.8 * Q_[..., None] ** 1.5) + C(light(c, 0.7)) * (np.exp(-(Q_ / 0.16) ** 2))[..., None]
    i, j = np.meshgrid(np.arange(n), np.arange(m - 1), indexing="ij")
    F = np.stack([i * m + j, i * m + j + 1, ((i + 1) % n) * m + j + 1, ((i + 1) % n) * m + j], -1).reshape(-1, 4)
    k.put(V, [F], col.reshape(-1, 3), "glow", glow=2.2)
    k.box((0, 0, 0.045 * R_), (0.62 * R_, 0.30 * R_, 0.05 * R_), "#5b6478", "paint", 0.03)


@prop("ufo", "a flying saucer", "#c9d2e0")
def _(k, c, radius=1.2, glow="#63ffb4", **s):
    r = radius
    z = 0.42 * r
    k.lathe([(0, -0.20 * r), (0.30 * r, -0.19 * r), (0.62 * r, -0.12 * r), (0.95 * r, -0.03 * r), (1.0 * r, 0.0), (0.95 * r, 0.035 * r), (0.60 * r, 0.12 * r), (0.40 * r, 0.17 * r), (0.36 * r, 0.19 * r), (0, 0.19 * r)], c, "paint", at=(0, 0, z), sides=64, crease=30)
    k.lathe([(0.39 * r, 0.16 * r), (0.40 * r, 0.20 * r), (0.375 * r, 0.215 * r)], "#ff8a3c", "paint", at=(0, 0, z), sides=48)
    k.lathe([(0.37 * r, 0.19 * r), (0.34 * r, 0.34 * r), (0.22 * r, 0.47 * r), (0.08 * r, 0.53 * r), (0, 0.535 * r)], (0.75, 0.95, 1.0), "glass", at=(0, 0, z), sides=40)
    for i in range(12):
        a = i * np.pi / 6
        k.ball((0.80 * r * np.cos(a), 0.80 * r * np.sin(a), z - 0.055 * r), (0.055 * r, 0.055 * r, 0.035 * r), glow if i % 2 else "#ffd23f", "glow", nu=12, nv=8, glow=5)
    k.lathe([(0, -0.235 * r), (0.20 * r, -0.23 * r), (0.24 * r, -0.19 * r)], glow, "glow", at=(0, 0, z), sides=30, glow=4)
    for a in (0.5, 2.6, 4.7):
        k.cyl((0.45 * r * np.cos(a), 0.45 * r * np.sin(a), z - 0.13 * r), (0.62 * r * np.cos(a), 0.62 * r * np.sin(a), 0.03 * r), 0.030 * r, 0.024 * r, "#7c8696", "metal", 0.01, 12)
        k.ball((0.62 * r * np.cos(a), 0.62 * r * np.sin(a), 0.03 * r), (0.085 * r, 0.085 * r, 0.032 * r), "#7c8696", "metal", nu=16, nv=8)


@prop("rocket_ship", "a storybook rocket", "#f3f4f7")
def _(k, c, h=3.0, trim="#ff4a3d", **s):
    p = lambda *q: [(a * h, b * h) for a, b in q]
    k.lathe(p((0, 0.10), (0.085, 0.10), (0.115, 0.20), (0.150, 0.38), (0.150, 0.52), (0.122, 0.70)), c, "paint", sides=44)
    k.lathe(p((0.122, 0.70), (0.085, 0.83), (0.045, 0.93), (0.014, 0.985), (0, 1.0)), trim, "paint", sides=44)
    k.lathe(p((0.150, 0.415), (0.155, 0.42), (0.155, 0.45), (0.150, 0.455)), trim, "paint", sides=44)
    k.lathe(p((0.0, 0.045), (0.080, 0.04), (0.066, 0.10), (0.05, 0.105)), "#6b7484", "metal", sides=30)
    k.lathe(p((0, 0.036), (0.066, 0.036), (0.066, 0.042)), "#ffb03a", "glow", sides=30, glow=4)
    k.ring((0, -0.142 * h, 0.60 * h), (0, 1, 0.10), 0.058 * h, 0.013 * h, trim, "paint", 32, 10)
    k.ball((0, -0.132 * h, 0.60 * h), (0.054 * h, 0.020 * h, 0.054 * h), "#4fb8ff", "gloss", nu=22, nv=12)
    O = rounded(np.array([(0.10, 0.34), (0.095, 0.12), (0.255, 0.0), (0.265, 0.10), (0.215, 0.24)])[::-1] * h * [1, 1], 0.02 * h)
    for a in range(4):
        k.slab(O[::-1] if (np.cross(O[1] - O[0], O[2] - O[1]) < 0) else O, -0.016 * h, 0.016 * h, trim, "paint", 0.010 * h, R=(0, 0, 45 + 90 * a))


def k_car(k, c="#ff5a3c", kind="car", lights=False, L=1.55, W=0.72):
    """A small rounded car, front to -Y."""
    body = rounded_box((0, 0, 0.42), (W, L, 0.24), 0.17).join(rounded_box((0, 0.10 if kind == "car" else 0.05, 0.82), (W * 0.86, L * (0.52 if kind == "car" else 0.88), 0.34 if kind == "car" else 0.55), 0.20), 0.18)
    for y in (0.62 * L, -0.62 * L):
        for d in (1, -1):
            body = body.cut(Shape(lambda P, y=y, d=d: np.maximum(np.hypot(P[:, 1] - y, P[:, 2] - 0.27) - 0.315, W * 0.55 - d * P[:, 0]), (-2, y - 0.4, -0.1), (2, y + 0.4, 0.7)), 0.03)
    k.sdf(body, 0.042, c, "paint")
    top, len_ = (1.16, 0.52) if kind == "car" else (1.37, 0.88)
    yc = 0.10 if kind == "car" else 0.05
    zc = 0.92 if kind == "car" else 1.02
    glassy = "#1f2b3a"
    k.box((0, yc, zc), (W * 0.872, L * len_ * 0.80, 0.150 if kind == "car" else 0.22), glassy, "pane", 0.06)
    k.box((0, yc, zc), (W * 0.70, L * len_ * 1.012, 0.150 if kind == "car" else 0.22), glassy, "pane", 0.06)
    for y in ((yc + 0.02,) if kind == "car" else (yc - 0.45, yc + 0.05, yc + 0.55)):
        k.box((0, y, zc), (W * 0.885, 0.045, 0.17 if kind == "car" else 0.24), c, "paint", 0.02)
    for y in (0.62 * L, -0.62 * L):
        for d in (1, -1):
            k.lathe([(0, -0.09), (0.17, -0.09), (0.25, -0.075), (0.27, -0.04), (0.27, 0.04), (0.25, 0.075), (0.18, 0.09), (0.16, 0.075), (0, 0.075)], RUBBER, "rubber", at=(d * (W - 0.075), y, 0.27), R=(0, 90 * d, 0), sides=30)
            k.lathe([(0.0, 0.10), (0.05, 0.10), (0.155, 0.080), (0.16, 0.070)][::-1], "#dfe5ec", "metal", at=(d * (W - 0.075), y, 0.27), R=(0, 90 * d, 0), sides=26)
    for d in (1, -1):
        k.ball((d * W * 0.66, -L * 0.985, 0.47), (0.105, 0.045, 0.095), "#fff4cf", "glow" if lights else "gloss", nu=18, nv=11, glow=7)
        k.box((d * W * 0.70, L * 0.985, 0.50), (0.10, 0.030, 0.055), "#ff2a2a", "glow" if lights else "gloss", 0.02, glow=3)
        k.box((d * (W + 0.035), -L * 0.32, 0.78), (0.05, 0.035, 0.045), c, "paint", 0.02)
    k.box((0, -L * 0.99, 0.29), (W * 0.86, 0.05, 0.055), "#dfe5ec", "metal", 0.03)
    k.box((0, L * 0.99, 0.29), (W * 0.86, 0.05, 0.055), "#dfe5ec", "metal", 0.03)
    k.box((0, -L * 1.0, 0.44), (0.20, 0.022, 0.045), INK, "gloss", 0.012)


@prop("car", "a little car (kind='van', lights=True)", "#ff5a3c")
def _(k, c, kind="car", lights=False, **s):
    k_car(k, c, kind, lights)


@prop("house", "a cottage with a door and windows (lit=True: light in the windows)", "#ffe3b0")
def _(k, c, roof="#d8503a", door="#3f7fb8", lit=False, **s):
    w, d, h = 1.35, 1.1, 1.65
    k.box((0, 0, h / 2), (w, d, h / 2), c, "matte", 0.03)
    k.box((0, 0, 0.09), (w + 0.05, d + 0.05, 0.10), "#9aa1a8", "stone", 0.03)
    for y in (1, -1):
        k.slab(np.array([(-w, 0), (w, 0), (0, 1.05)]), -0.05, 0.05, c, "matte", 0.004, at=(0, y * (d - 0.05), h - 0.01))
    ang = np.degrees(np.arctan2(1.05, w))
    for sd in (1, -1):
        for i in range(7):
            u = (i + 0.5) / 7
            k.box((sd * (w + 0.20) * (1 - u), 0, h - 0.13 + 1.28 * u), (0.155, d + 0.18, 0.045), tuple(C(roof) * (0.86 + 0.18 * (i % 2))), "clay", 0.03, R=(0, sd * ang + sd * 4, 0))
    k.box((0, 0, h + 1.11), (0.09, d + 0.20, 0.07), dark(roof, 0.8), "clay", 0.04)
    k.box((0.62, 0.35, h + 0.85), (0.15, 0.15, 0.42), "#b5614a", "brick", 0.02, glow=2.4)
    k.slab(rounded([(-0.27, 0), (0.27, 0), (0.27, 0.80), (0.12, 0.98), (-0.12, 0.98), (-0.27, 0.80)], 0.05), 0, 0.05, "#fff7e6", "paint", 0.012, at=(-0.35, -d, 0.18))
    k.slab(rounded([(-0.21, 0), (0.21, 0), (0.21, 0.78), (0.09, 0.92), (-0.09, 0.92), (-0.21, 0.78)], 0.05), 0.03, 0.07, door, "paint", 0.012, at=(-0.35, -d, 0.18))
    k.ball((-0.20, -d - 0.085, 0.58), 0.030, GOLD, "metal", nu=12, nv=8)
    k.box((-0.35, -d - 0.20, 0.07), (0.36, 0.20, 0.08), "#9aa1a8", "stone", 0.03)
    for x, z, r in ((0.62, 0.92, 0.30), (0.0, h + 0.42, 0.20)):
        k.box((x, -d - 0.015, z), (r + 0.055, 0.035, r + 0.055), "#fff7e6", "paint", 0.02)
        k.box((x, -d - 0.035, z), (r, 0.030, r), "#ffd27a" if lit else "#5b9fd0", "glow" if lit else "pane", 0.01, glow=2.4)
        k.box((x, -d - 0.062, z), (r, 0.010, 0.018), "#fff7e6", "paint", 0.004)
        k.box((x, -d - 0.062, z), (0.018, 0.010, r), "#fff7e6", "paint", 0.004)
    k.box((0.62, -d - 0.12, 0.52), (0.36, 0.09, 0.07), WOOD, "plank", 0.02)
    for i in range(6):
        k.ball((0.36 + 0.105 * i, -d - 0.12, 0.64 + 0.02 * (i % 2)), 0.055, ["#ff5d8f", "#ffd23f", "#ffffff"][i % 3], "petal", nu=10, nv=7)


@prop("tent", "a camping tent", "#ff8a3c")
def _(k, c, **s):
    w, d, h = 0.85, 1.0, 1.05
    n = 16
    u = np.linspace(-1, 1, n)
    prof = np.stack([w * np.sign(u) * np.abs(u) ** 0.8, h * (1 - np.abs(u) ** 1.35)], 1)
    ys = np.linspace(-d, d, 9)
    V = np.concatenate([np.stack([prof[:, 0] * (1 - 0.05 * np.cos(y / d * 1.57) ** 2), np.full(n, y), prof[:, 1] * (1 - 0.06 * np.cos(y / d * 1.57) ** 2)], 1) for y in ys])
    i, j = np.meshgrid(np.arange(8), np.arange(n - 1), indexing="ij")
    Q = np.stack([i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j], -1).reshape(-1, 4)
    k.put(V, [Q], lambda V: np.where((V[:, 2] < 0.16)[:, None], C(dark(c, 0.6)), C(c)), "cloth")
    k.slab(prof[::-1], -0.01, 0.01, dark(c, 0.8), "cloth", 0.002, at=(0, d - 0.02, 0))
    k.slab(prof[::-1] * [0.80, 0.90], -0.01, 0.01, "#2a1a12", "matte", 0.002, at=(0, -d + 0.35, 0))
    for sd in (1, -1):
        V2 = np.array([(0, -d, h * 0.985), (sd * w * 0.98, -d, 0.0), (sd * w * 0.62, -d - 0.02, 0.0), (sd * w * 0.40, -d - 0.05, h * 0.42)])
        k.put(V2, [np.array([[0, 1, 2, 3]] if sd < 0 else [[0, 3, 2, 1]])], light(c, 0.35), "cloth")
        k.cyl((0, sd * d, h), (0, sd * (d + 0.55), 0.0), 0.006, 0.006, CREAM, "cloth", 0.001, 6)
    k.cyl((0, -d, 0), (0, -d, h + 0.08), 0.018, 0.018, WOOD, "wood", 0.004, 10)


@prop("campfire", "a campfire with stones", "#ff8a2a")
def _(k, c, lit=True, **s):
    g = np.random.default_rng(2)
    for i in range(9):
        a = i * 0.698
        k.sdf(boulder_shape(0.085, i), 0.016, tuple(C("#8a919b") * g.uniform(0.7, 1.1)), "stone", at=(0.30 * np.cos(a), 0.30 * np.sin(a), 0.04))
    for a in (10, 70, 130):
        q = np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0]) * 0.23
        k.cyl(q + [0, 0, 0.03], -q * 0.45 + [0, 0, 0.15], 0.040, 0.034, DARKWOOD, "bark", 0.008, 12)
    if lit:
        flame(k, (0, 0, 0.03), 0.80, 0.160)
        for a, h, w in ((0.4, 0.47, 0.105), (1.9, 0.40, 0.095), (3.3, 0.53, 0.110), (4.8, 0.43, 0.100)):
            flame(k, (0.10 * np.cos(a), 0.10 * np.sin(a), 0.09 - 0.10 * h), h, w, lean=(0.05 * np.cos(a + 0.8), 0.05 * np.sin(a + 0.8)))


@prop("trap", "a box trap held up by a stick", "#c08a4e")
def _(k, c, **s):
    M = euler(-26, 0, 0)
    L = Kit()
    for sd in (1, -1):
        for z in (0.03, 0.15, 0.27):
            L.box((sd * 0.36, 0, z), (0.018, 0.36, 0.042), c, "joist", 0.008)
            L.box((0, sd * 0.36, z), (0.36, 0.018, 0.042), c, "plank", 0.008)
    for x in np.linspace(-0.32, 0.32, 6):
        L.box((x, 0, 0.33), (0.052, 0.38, 0.018), light(c, 0.06), "joist", 0.008)
    k.join(L, at=np.array([0, 0.36, 0]) + M @ np.array([0, -0.36, 0.0]), R=M)
    k.cyl((0, -0.33, 0), (0, -0.30, 0.34), 0.018, 0.016, DARKWOOD, "wood", 0.004, 10)
    k.tube(curve([(0, -0.33, 0.05), (0.15, -0.6, 0.012), (0.4, -0.8, 0.012), (0.7, -0.85, 0.012)], 16), 0.008, "#e9dcb8", "cloth", 7)


@prop("cage", "a cage", "#8f99a6")
def _(k, c, r=0.55, h=1.15, **s):
    k.cyl((0, 0, 0), (0, 0, 0.07), r + 0.03, r + 0.03, dark(c, 0.7), "metal", 0.015, 40)
    for i in range(16):
        a = i * np.pi / 8
        k.tube(curve([(r * np.cos(a), r * np.sin(a), 0.05), (r * np.cos(a), r * np.sin(a), h * 0.7), (r * 0.72 * np.cos(a), r * 0.72 * np.sin(a), h * 0.92), (0, 0, h)], 14), 0.013, c, "metal", 8)
    for z in (0.35, h * 0.7):
        k.ring((0, 0, z), (0, 0, 1), r, 0.015, c, "metal", 44, 8)
    k.ring((0, 0, h + 0.055), (0, 1, 0), 0.050, 0.013, c, "metal", 20, 8)


@prop("button_pad", "a big red button that should not be pressed (pressed=True)", "#ff2f2f")
def _(k, c, pressed=False, **s):
    k.lathe([(0, 0), (0.24, 0), (0.25, 0.02), (0.20, 0.42), (0, 0.42)], "#5a6374", "paint", sides=36)
    k.lathe([(0.205, 0.40), (0.215, 0.41), (0.215, 0.455), (0.20, 0.465), (0, 0.465)], lambda V: np.where((np.sin(np.arctan2(V[:, 0], V[:, 1]) * 12) > 0)[:, None], C("#ffd021"), C(INK)), "paint", sides=96)
    z = 0.455 if pressed else 0.50
    k.lathe([(0.15, z - 0.05), (0.15, z), (0.135, z + 0.035), (0.08, z + 0.062), (0, z + 0.070)], c, "gloss", sides=36)


@prop("ice_block", "a clear block of ice", "#bfe8ff")
def _(k, c, w=0.55, h=0.62, seed=0, **s):
    k.sdf(rounded_box((0, 0, h / 2), (w * 0.62, w * 0.55, h / 2), 0.07).bump(lambda P: noise3(P, 4.5, seed), 0.022), 0.024, c, "ice")


@prop("fence", "a piece of white picket fence (one unit wide)", "#fbf6ea")
def _(k, c, h=0.62, **s):
    for i in range(6):
        x = -0.4167 + i / 6
        k.slab(np.array([(-0.055, 0), (0.055, 0), (0.055, h - 0.07), (0, h), (-0.055, h - 0.07)]), -0.012, 0.012, c, "wood", 0.006, at=(x, -0.02, 0))
    for z in (0.16, 0.44):
        k.box((0, 0.008, z), (0.5, 0.014, 0.030), dark(c, 0.92), "plank", 0.005)
