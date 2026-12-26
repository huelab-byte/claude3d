"""SDF modelling: describe a character as smooth blends of simple shapes, get a clean mesh.

    body = ellipsoid((0, 0, .4), (.3, .3, .4)).join(sphere((0, 0, .7), .25), k=.1)
    V, Q = polygonize(body, voxel=.01)          # vertices, quads

Everything works on numpy arrays of points shaped (N, 3), so the same functions are
reused later to keep fur outside the skin and to paint regions.
"""
import numpy as np

F = np.float32


def _a(v):
    return np.asarray(v, dtype=F)


def norm(v):
    return np.sqrt(np.einsum("...i,...i->...", v, v))


def unit(v, eps=1e-9):
    return v / (norm(v)[..., None] + eps)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def euler(rx=0.0, ry=0.0, rz=0.0):
    """Rotation matrix from degrees, applied X then Y then Z."""
    rx, ry, rz = np.radians([rx, ry, rz])
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    X = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return (Z @ Y @ X).astype(F)


class Shape:
    """A signed distance function plus its bounding box."""

    def __init__(self, fn, lo, hi):
        self.fn, self.lo, self.hi = fn, _a(lo), _a(hi)

    def __call__(self, P):
        return self.fn(P)

    def join(self, other, k=0.0):
        f, g = self.fn, other.fn
        lo, hi = other.lo, other.hi

        def fn(P):
            a = f(P)
            far = np.maximum(np.maximum(lo - P, P - hi), 0.0)            # nothing of the other shape is nearer than its box
            i = np.nonzero(np.einsum("ij,ij->i", far, far) < np.square(np.maximum(a + k, 0.0)) + 1e-12)[0]
            if len(i) == 0:
                return a
            b = g(P[i])
            c = a[i]
            m = np.minimum(c, b)
            if k > 0:
                h = np.maximum(k - np.abs(c - b), 0.0) / k
                m = m - h * h * k * 0.25
            a = a.copy()
            a[i] = m
            return a
        return Shape(fn, np.minimum(self.lo, other.lo) - k * 0.25, np.maximum(self.hi, other.hi) + k * 0.25)

    def cut(self, other, k=0.0):
        f, g = self.fn, other.fn
        lo, hi = other.lo, other.hi

        def fn(P):
            a = f(P)
            far = np.maximum(np.maximum(lo - P, P - hi), 0.0)
            i = np.nonzero(np.einsum("ij,ij->i", far, far) < np.square(np.maximum(k - a, 0.0)) + 1e-12)[0]
            if len(i) == 0:
                return a
            c, b = a[i], -g(P[i])
            m = np.maximum(c, b)
            if k > 0:
                h = np.maximum(k - np.abs(c - b), 0.0) / k
                m = m + h * h * k * 0.25
            a = a.copy()
            a[i] = m
            return a
        return Shape(fn, self.lo, self.hi)

    def grow(self, r):
        f = self.fn
        return Shape(lambda P: f(P) - r, self.lo - r, self.hi + r)

    def bump(self, fn3, amount):
        """Add a displacement field (fn3 returns roughly -1..1)."""
        f = self.fn
        return Shape(lambda P: f(P) - fn3(P) * amount, self.lo - amount, self.hi + amount)


def sphere(c, r):
    c = _a(c)
    return Shape(lambda P: norm(P - c) - r, c - r, c + r)


def ellipsoid(c, r, rot=None):
    c, r = _a(c), _a(r)
    R = None if rot is None else (rot if isinstance(rot, np.ndarray) else euler(*rot))

    def fn(P):
        q = P - c
        if R is not None:
            q = q @ R  # inverse rotation of row vectors
        k0 = norm(q / r)
        k1 = norm(q / (r * r))
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)

    ext = r if R is None else np.sqrt((R * R) @ (r * r))
    return Shape(fn, c - ext, c + ext)


def round_cone(a, b, r1, r2):
    """Capsule whose radius goes from r1 at a to r2 at b."""
    a, b = _a(a), _a(b)
    ba = b - a
    l2 = float(ba @ ba)

    def fn(P):
        pa = P - a
        h = np.clip((pa @ ba) / l2, 0.0, 1.0)
        return norm(pa - h[:, None] * ba) - (r1 + (r2 - r1) * h)

    m = max(r1, r2)
    return Shape(fn, np.minimum(a, b) - m, np.maximum(a, b) + m)


def capsule(a, b, r):
    return round_cone(a, b, r, r)


def rounded_box(c, half, r=0.0, rot=None):
    c, half = _a(c), _a(half)
    R = None if rot is None else (rot if isinstance(rot, np.ndarray) else euler(*rot))

    def fn(P):
        q = P - c
        if R is not None:
            q = q @ R
        d = np.abs(q) - (half - r)
        return norm(np.maximum(d, 0.0)) + np.minimum(d.max(axis=-1), 0.0) - r

    ext = half if R is None else np.abs(R) @ half
    return Shape(fn, c - ext, c + ext)


def tube(points, radii, k=0.0):
    """Union of round cones along a polyline."""
    s = round_cone(points[0], points[1], radii[0], radii[1])
    for i in range(1, len(points) - 1):
        s = s.join(round_cone(points[i], points[i + 1], radii[i], radii[i + 1]), k)
    return s


def gradient(shape, P, eps=1e-3):
    g = np.empty_like(P)
    for i in range(3):
        d = np.zeros(3, F)
        d[i] = eps
        g[:, i] = shape(P + d) - shape(P - d)
    return unit(g)


def _eval_chunks(shape, P, n=400_000):
    out = np.empty(len(P), F)
    for i in range(0, len(P), n):
        out[i:i + n] = shape(P[i:i + n])
    return out


def polygonize(shape, voxel, project=3, focus=None):
    """Mesh the zero surface. Returns (V float32 [N,3], Q int32 [M,4]) with outward normals.

    Only blocks near the surface are evaluated finely, so big characters stay fast.
    focus=(centre, half sizes, times): a box in which the mesh is so many times finer (a face on a body, all in one piece).
    """
    import openvdb
    if focus is not None:
        return _graded(shape, voxel, project, *focus)

    B = 8
    pad = voxel * 4
    lo = shape.lo - pad
    nb = np.ceil((shape.hi + pad - lo) / (voxel * B)).astype(int) + 1
    size = voxel * B
    ii = np.stack(np.meshgrid(*[np.arange(n) for n in nb], indexing="ij"), -1).reshape(-1, 3)
    centre = lo + (ii + 0.5) * size
    dc = _eval_chunks(shape, centre.astype(F))
    near = np.abs(dc) < size * 0.5 * np.sqrt(3) * 1.9
    bg = voxel * 3
    arr = np.empty(tuple(nb * B), F)
    sign = np.where(dc < 0, -bg, bg).reshape(tuple(nb))
    arr[...] = np.repeat(np.repeat(np.repeat(sign, B, 0), B, 1), B, 2)
    off = np.stack(np.meshgrid(*[np.arange(B)] * 3, indexing="ij"), -1).reshape(-1, 3)
    blocks = ii[near]
    for s in range(0, len(blocks), 700):
        b = blocks[s:s + 700]
        idx = (b[:, None, :] * B + off[None]).reshape(-1, 3)
        d = shape((lo + idx * voxel).astype(F))
        arr[idx[:, 0], idx[:, 1], idx[:, 2]] = np.clip(d, -bg, bg)

    grid = openvdb.FloatGrid(bg)
    grid.copyFromArray(arr)
    V, Q = grid.convertToQuads(0.0)
    V = (np.asarray(V, F) * voxel + lo).astype(F)
    Q = np.asarray(Q, np.int32)
    for _ in range(project):  # settle the vertices exactly on the smooth surface
        V -= gradient(shape, V, voxel * 0.25) * np.clip(shape(V), -voxel, voxel)[:, None]
    n = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]])
    mid = V[Q].mean(1)
    if (np.einsum("ij,ij->i", n, gradient(shape, mid, voxel * 0.25)) < 0).mean() > 0.5:
        Q = Q[:, ::-1].copy()
    return V, Q


def _graded(shape, voxel, project, centre, half, times, more=(), soft=0.9):
    """polygonize on a grid whose lines stand closer together inside a box. The lines run through the whole body, so there is no seam anywhere.
    more: further places with closer lines, (axis, centre, half, times) each."""
    lo, hi = shape.lo - voxel * 4, shape.hi + voxel * 4
    X, G, D = [], [], []
    for i in range(3):
        x = np.linspace(lo[i], hi[i], 6000)
        d = 1 + (times - 1) * (1 - smoothstep(half[i], half[i] * (1 + soft), np.abs(x - centre[i])))
        for axis, c, h, n in more:
            if axis == i:
                d = np.maximum(d, 1 + (n - 1) * (1 - smoothstep(h, h * (1 + soft), np.abs(x - c))))
        g = np.concatenate([[0.0], np.cumsum((d[1:] + d[:-1]) * 0.5 * np.diff(x))])
        X.append(x), G.append(g), D.append(d)
    world = lambda P: np.stack([np.interp(P[:, i], G[i], X[i]) for i in range(3)], -1).astype(F)

    def fn(P):
        d = shape(world(P))
        return d * np.min([np.interp(P[:, i], G[i], D[i]) for i in range(3)], 0).astype(F)     # about the distance on the grid
    V, Q = polygonize(Shape(fn, [0, 0, 0], [g[-1] for g in G]), voxel, project=0)
    V, e = world(V), voxel * 0.25 / times
    for _ in range(project):
        V -= gradient(shape, V, e) * np.clip(shape(V), -voxel, voxel)[:, None]
    n = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]])
    if (np.einsum("ij,ij->i", n, gradient(shape, V[Q].mean(1), e)) < 0).mean() > 0.5:
        Q = Q[:, ::-1].copy()
    return V, Q


def crumbs(V, Q, share=0.015):
    """Remove loose specks: pieces with less than `share` of all vertices."""
    n = len(V)
    lab = np.arange(n)
    a, b = Q[:, [0, 1, 2, 3]].ravel(), Q[:, [1, 2, 3, 0]].ravel()
    while True:
        m = np.minimum(lab[a], lab[b])
        new = lab.copy()
        np.minimum.at(new, a, m)
        np.minimum.at(new, b, m)
        new = new[new]
        if (new == lab).all():
            break
        lab = new
    while (lab[lab] != lab).any():
        lab = lab[lab]
    size = np.bincount(lab, minlength=n)[lab]
    keep = size >= share * n
    if keep.all():
        return V, Q
    new = np.cumsum(keep) - 1
    return V[keep], new[Q[keep[Q[:, 0]]]].astype(np.int32)


# ---------------------------------------------------------------- noise fields

def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.uint32) * 374761393 + iy.astype(np.uint32) * 668265263
         + iz.astype(np.uint32) * 2147483647 + np.uint32(seed) * 1274126177)
    h = (h ^ (h >> 13)) * np.uint32(1274126177)
    return ((h ^ (h >> 16)) & 0xFFFFFF).astype(F) / 8388607.5 - 1.0


def noise3(P, scale=1.0, seed=0):
    """Smooth value noise in -1..1 (P may be (N,2) or (N,3))."""
    P = np.asarray(P, np.float64) * scale
    if P.shape[-1] == 2:
        P = np.concatenate([P, np.zeros(P.shape[:-1] + (1,))], -1)
    i = np.floor(P).astype(np.int64)
    f = (P - i).astype(F)
    u = f * f * f * (f * (f * 6 - 15) + 10)
    x, y, z = i[..., 0], i[..., 1], i[..., 2]
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    with np.errstate(over="ignore"):
        c = [[[_hash(x + a, y + b, z + d, seed) for d in (0, 1)] for b in (0, 1)] for a in (0, 1)]
    l = lambda a, b, t: a + (b - a) * t
    return l(l(l(c[0][0][0], c[1][0][0], ux), l(c[0][1][0], c[1][1][0], ux), uy),
             l(l(c[0][0][1], c[1][0][1], ux), l(c[0][1][1], c[1][1][1], ux), uy), uz)


def fbm(P, scale=1.0, octaves=4, gain=0.5, lac=2.03, seed=0):
    total, amp, out = 0.0, 1.0, 0.0
    for o in range(octaves):
        out = out + amp * noise3(P, scale, seed + o * 17)
        total += amp
        amp *= gain
        scale *= lac
    return out / total


def ridged(P, scale=1.0, octaves=5, gain=0.5, lac=2.07, seed=0):
    total, amp, out, prev = 0.0, 1.0, 0.0, 1.0
    for o in range(octaves):
        n = 1.0 - np.abs(noise3(P, scale, seed + o * 23))
        n = n * n
        out = out + amp * n * prev
        prev = n
        total += amp
        amp *= gain
        scale *= lac
    return out / total
