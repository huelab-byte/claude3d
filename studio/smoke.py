"""Pictures of dust and smoke for the cards in effects.py: four puffs, from their birth to the last rags. And of the clouds in the sky.

    .venv/Scripts/python.exe studio/smoke.py            everything again (about twelve minutes, needed only after a change in this file)
    .venv/Scripts/python.exe studio/smoke.py b --size 96      a quick look at one puff
    .venv/Scripts/python.exe studio/smoke.py clouds           only the clouds

Every puff is a small real simulation of swirling air: a heap of dust bursts open, rolls, is torn into rags and thins out. Of each of its 36
moments two pictures are kept in studio/textures: how much light it gets from the right, left, top, bottom, front and back, and how thick it is.
With these six any sun can light the finished puff while a film is drawn, without a single ray, the same in EEVEE and in Cycles.

    smoke_x_1.png    red right, green left, blue top, alpha bottom
    smoke_x_2.png    red front, green back, blue how much it covers, alpha how deep its hot heart lies
    clouds_1.png     eight clouds: red right, green left, blue top, alpha how much they cover
    clouds_2.png     red front, green back, blue the light of the sky
"""
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

F32 = np.float32
HERE = pathlib.Path(__file__).resolve().parent / "textures"
FRAMES, COLS, CELL = 36, 6, 320                                           # 6 x 6 moments of 320 points
WORK = 4

#          big/mid/fine  how strong the air whirls in large, middle and small curls      grow  how hard it bursts     g1, g2  how lumpy
KINDS = {
    "a": dict(seed=1, big=0.18, mid=0.42, g2=1.3),                                       # a round heap with many lumps
    "b": dict(seed=5, big=0.20, mid=0.62, force=1.9, cut=0.30, loss=1.9),                # torn into rags early
    "c": dict(seed=7, big=0.30, mid=0.45, rise=1.1, g1=0.45),                            # big slow rolls
    "d": dict(seed=9, big=0.32, mid=0.52, flat=0.55, loss=2.0, cut=0.32, spread=0.32),   # low and wide, thin
}
BASE = dict(big=0.2, mid=0.42, fine=0.10, grow=8.6, g1=0.28, g2=1.2, force=1.3, conf=1.6, rise=0.5, loss=1.7, cut=0.24, sig=24.0, visc=9e-6, lump=0.03, soft=0.016, spread=0.25, r0=0.10, r1=0.17, flat=1.0, blur=1.4)


class Air:
    """A box of air -1..1 (x right, y away from the viewer, z up) with dust d in it. What leaves on one side comes in on the other."""

    def __init__(self, n, seed):
        import scipy.fft as sf
        self.sf, self.n, self.rng, self.pool = sf, n, np.random.default_rng(seed), ThreadPoolExecutor(WORK)
        a = (np.arange(n, dtype=F32) + 0.5) / n * 2 - 1
        self.X = np.stack(np.meshgrid(a, a, a, indexing="ij")).astype(F32)
        self.I = np.stack(np.meshgrid(*[np.arange(n, dtype=F32)] * 3, indexing="ij")).astype(F32)
        k, kz = sf.fftfreq(n, 1 / n).astype(F32), sf.rfftfreq(n, 1 / n).astype(F32)
        self.K = np.stack(np.meshgrid(k, k, kz, indexing="ij")).astype(F32)
        self.k2 = (self.K ** 2).sum(0)
        self.k2[0, 0, 0] = 1
        self.u, self.d = np.zeros((3, n, n, n), F32), np.zeros((n, n, n), F32)

    def noise(self, k0, k1, m=1, slope=-1.0):
        """m smooth random fields with k0 to k1 waves across the box. The same curls whatever the size of the grid."""
        n, k = self.n, np.sqrt(self.k2)
        r = np.random.default_rng(self.rng.integers(1 << 30))
        q = int(np.ceil(k1)) + 1                                          # the waves are drawn on a small grid of their own, so that a finer box gives the same puff
        f = np.zeros((m, n, n, n // 2 + 1), np.complex64)
        g = r.standard_normal((m, 2 * q + 1, 2 * q + 1, q + 1)) + 1j * r.standard_normal((m, 2 * q + 1, 2 * q + 1, q + 1))
        i = np.arange(-q, q + 1)
        f[np.ix_(range(m), i % n, i % n, range(q + 1))] = g
        f *= ((k >= k0) & (k <= k1)) * k ** slope
        s = self.sf.irfftn(f, s=(n, n, n), axes=(1, 2, 3), workers=WORK).astype(F32)
        return s / s.std()

    def settle(self, growth=None, thick=0.0):
        """Air cannot be pressed together: take out what flows into itself. growth: where it swells."""
        n, sf = self.n, self.sf
        f = sf.rfftn(self.u, axes=(1, 2, 3), workers=WORK)
        q = (self.K * f).sum(0)
        if growth is not None:
            q = q - sf.rfftn(growth, workers=WORK) / (1j * np.pi)
        f -= self.K * (q / self.k2)
        f[:, 0, 0, 0] = 0                                                 # the puff stays in the middle of its box
        self.u = sf.irfftn(f * np.exp(-thick * self.k2), s=(n, n, n), axes=(1, 2, 3), workers=WORK).astype(F32)

    def curl(self, e, dt):
        """Keeps the small curls alive."""
        g = lambda c, ax: (np.roll(c, -1, ax) - np.roll(c, 1, ax)) * (self.n / 4)
        x, y, z = self.u
        w = np.stack([g(z, 1) - g(y, 2), g(x, 2) - g(z, 0), g(y, 0) - g(x, 1)])
        m = np.sqrt((w ** 2).sum(0)) + 1e-5
        G = np.stack([g(m, 0), g(m, 1), g(m, 2)])
        G /= np.sqrt((G ** 2).sum(0)) + 1e-5
        self.u += (e * dt * 2 / self.n) * np.cross(G, w, axis=0)

    def flow(self, dt, crisp=1.0):
        from scipy.ndimage import map_coordinates, maximum_filter, minimum_filter
        get = lambda q, C, o=1: map_coordinates(q, C, order=o, mode="grid-wrap", output=F32)
        h, P = dt * self.n / 2, self.I - dt * self.n / 4 * self.u
        P = self.I - h * np.stack(list(self.pool.map(lambda c: get(c, P), self.u)))
        new = [self.pool.submit(get, c, P) for c in (*self.u, self.d)]
        hi = self.pool.submit(lambda: get(maximum_filter(self.d, 3, mode="wrap"), P, 0))
        lo = self.pool.submit(lambda: get(minimum_filter(self.d, 3, mode="wrap"), P, 0))
        new, Q = [j.result() for j in new], 2 * self.I - P
        back = [j.result() for j in [self.pool.submit(get, c, Q) for c in new]]
        for i, old in enumerate((*self.u, self.d)):                       # give back what the averaging washed out
            new[i] = new[i] + (0.6 if i < 3 else crisp) * 0.5 * (old - back[i])
        self.u, self.d = np.stack(new[:3]), np.clip(new[3], lo.result(), hi.result())


def six(d, sigma, step):
    """What the viewer sees of the dust d: (how much it covers, light from right left top bottom front back, depth of the heart)."""
    from scipy.ndimage import gaussian_filter
    tau = d * sigma * step
    see = np.exp(-(np.cumsum(tau, 1) - tau)) * (1 - np.exp(-tau))         # how much of each spot reaches the eye
    soft = lambda t: 0.62 * np.exp(-0.95 * t) + 0.27 * np.exp(-0.26 * t) + 0.11 * np.exp(-0.07 * t)      # light that is passed on from grain to grain gets further
    x, y, z = np.cumsum(tau, 0), np.cumsum(tau, 1), np.cumsum(tau, 2)
    way = [x[-1:] - x, x - tau, z[:, :, -1:] - z, z - tau, y - tau, y[:, -1:] - y]
    s = see.sum(1)
    near = gaussian_filter(s, 4.0) + 1e-6
    L = []
    for t in way:
        q = (see * soft(t)).sum(1)
        L.append((q + 0.03 * gaussian_filter(q, 4.0) / near) / (s + 0.03))
    deep = 1 - np.exp(-0.9 * np.minimum(np.minimum(way[0], way[1]), np.minimum(way[2], way[3]) + 0.4 * way[4]).max(1))
    return np.transpose(np.stack([1 - np.exp(-tau.sum(1)), *L, deep], -1), (1, 0, 2))[::-1]


def puff(kind, n):
    """The 36 moments of a puff, (36, n, n, 8)."""
    from scipy.ndimage import gaussian_filter
    c = BASE | KINDS[kind]
    s = Air(n, c["seed"])
    r, (x, y, z) = s.rng, s.X
    R, rho = np.sqrt(x * x + y * y + z * z), np.sqrt(x * x + y * y)
    P = r.normal(size=(26, 3))
    P *= r.uniform(0.6, 1.0, (26, 1)) * c["spread"] / np.linalg.norm(P, axis=1)[:, None]
    f = np.full(R.shape, 9.0, F32)
    for p in np.concatenate([[[0, 0, 0]], P]):                            # a heap of balls
        p = p * [1, 1, c["flat"]]
        f = np.minimum(f, np.sqrt((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) - r.uniform(c["r0"], c["r1"]))
    n1, n2, n3 = s.noise(2, 5)[0], s.noise(5, 13)[0], s.noise(8, 24, slope=-0.8)[0]
    s.d = (np.clip(1 + 0.35 * n3, 0, 3) / (1 + np.exp(np.clip((f + c["lump"] * n2) / c["soft"], -30, 30)))).astype(F32)
    s.u = c["big"] * s.noise(2, 4, 3) + c["mid"] * s.noise(5, 12, 3) + c["fine"] * s.noise(12, 28, 3)
    s.u += np.stack([0 * x, 0 * x, 0.5 * np.exp(-(rho / 0.30) ** 2) - 0.10]) * np.exp(-(R / 0.6) ** 2)      # up in the middle, down at the sides
    s.u = s.u.astype(F32)
    s.settle()
    w0, w1 = s.noise(3, 9, 3), s.noise(6, 18, 3)
    early, sub = 5, 3
    steps, dt, out = early + (FRAMES - 1) * sub + 1, 1 / (54 * FRAMES / 24), []
    for i in range(steps):
        v = max(i - early, 0) / (steps - early)
        if i >= early and (i - early) % sub == 0:
            q = 0.28 * s.d + 0.72 * gaussian_filter(s.d, (0.5 + c["blur"] * v) * n / 96, mode="wrap")
            out.append(six(q, c["sig"], 2 / n))
        burst = c["grow"] * np.exp(-8 * i / steps) * np.minimum(s.d, 1.2) * (1 + c["g1"] * n1 + c["g2"] * n2)
        s.u[2] += c["rise"] * dt * s.d
        k = np.cos(5 * v)
        s.u += dt * c["force"] * np.minimum(2 * s.d, 1) * (w0 * k + w1 * (1.5 - abs(k)))
        s.curl(c["conf"] * (1 - 0.8 * v), dt)
        s.u *= 1 - 1.6 * dt
        s.settle(burst.astype(F32), c["visc"])
        s.flow(dt, 1 - 0.6 * v)
        s.d = np.maximum(s.d * (1 - dt * c["loss"] * (0.35 + v)) - dt * c["cut"] * v, 0) * smooth_edge(R)
    return np.stack(out)


def smooth_edge(R):
    """Nothing may touch the edge of the picture."""
    k = np.clip((0.97 - R) / 0.14, 0, 1)
    return (0.7 + 0.3 * k * k * (3 - 2 * k)).astype(F32) * (k > 0)


def save(kind, n):
    import cv2
    A = puff(kind, n)
    g = np.random.default_rng(0)
    H = CELL * COLS
    out = np.zeros((H, H, 8), F32)
    yy, xx = np.meshgrid(*[(np.arange(CELL) + 0.5) / CELL * 2 - 1] * 2, indexing="ij")
    edge = np.clip((1 - np.maximum(abs(xx), abs(yy))) / 0.05, 0, 1)[..., None]
    for i, q in enumerate(A):
        q = cv2.resize(q.astype(F32), (CELL, CELL), interpolation=cv2.INTER_CUBIC) if CELL >= n else cv2.resize(q.astype(F32), (CELL, CELL), interpolation=cv2.INTER_AREA)
        q[..., :1] *= edge
        out[i // COLS * CELL:(i // COLS + 1) * CELL, i % COLS * CELL:(i % COLS + 1) * CELL] = q
    q8 = lambda a: np.clip(a * 255 + g.uniform(0.0, 1.0, a.shape), 0, 255).astype(np.uint8)      # a little chance instead of steps
    HERE.mkdir(exist_ok=True)
    a, R, L, T, B, F, K, D = np.moveaxis(out, -1, 0)
    cover = np.where(a > 0.002, q8(a), 0).astype(np.uint8)
    cv2.imwrite(str(HERE / f"smoke_{kind}_1.png"), np.stack([q8(T), q8(L), q8(R), q8(B)], -1))
    cv2.imwrite(str(HERE / f"smoke_{kind}_2.png"), np.stack([cover, q8(K), q8(F), q8(D)], -1))
    return A


# ---------------------------------------------------------------- clouds

SKY_COLS, SKY_ROWS, SKY_CELL = 2, 4, (768, 384)                           # eight clouds, each 2 wide and 1 high, its belly at BELLY from the lower edge
BELLY = 0.13
#         how far the middle is from its ends, how high it towers, how many big balls, a number of its own
SKY = ((0.78, 1.00, 5, 1), (0.66, 0.92, 5, 2), (0.80, 0.62, 4, 3), (0.58, 1.18, 6, 4), (0.74, 0.80, 6, 5), (0.82, 0.44, 3, 6), (0.62, 0.70, 4, 7), (0.50, 0.50, 3, 8))


def field(shape, step, k0, k1, g, slope=-1.0):
    """A smooth random field with k0 to k1 waves in one unit."""
    import scipy.fft as sf
    nx, ny, nz = shape
    k = np.sqrt(sf.fftfreq(nx, step)[:, None, None] ** 2 + sf.fftfreq(ny, step)[None, :, None] ** 2 + sf.rfftfreq(nz, step)[None, None, :] ** 2).astype(F32)
    f = sf.rfftn(g.standard_normal(shape, dtype=F32), workers=WORK)
    f *= np.where((k >= k0) & (k <= k1), np.maximum(k, 1e-3) ** slope, 0)
    s = sf.irfftn(f, s=shape, workers=WORK).astype(F32)
    return s / s.std()


def heap(g, wide, tall, many):
    """Balls on balls on balls: a cumulus that lies on z = 0."""
    P, R, lean = [], [], g.uniform(-0.35, 0.35)
    high = lambda x: max(1 - ((x / wide - lean) / (1 + abs(lean))) ** 2, 0.0)
    m = int(round(wide * 10))
    for i in range(m):
        x = wide * (2 * (i + 0.5) / m - 1) + g.normal(0, 0.03)
        r = g.uniform(0.085, 0.125) + 0.09 * high(x) * min(tall, 1.0)
        P.append((x, g.uniform(-0.05, 0.05), 0.45 * r)); R.append(r)
    for i in range(many):
        x = wide * float(np.clip(lean + g.normal(0, 0.34), -0.75, 0.75))
        P.append((x, g.uniform(-0.07, 0.07), g.uniform(0.14, 0.44) * high(x) * tall + 0.05)); R.append(g.uniform(0.10, 0.18) * (0.6 + 0.5 * high(x)))
    P, R = np.array(P), np.array(R)
    out = [(P, R)]
    for n, lo, hi in ((18, 0.34, 0.60), (9, 0.34, 0.58)):
        d = g.normal(size=(len(P), n, 3))
        d[..., 2] += 0.45
        d /= np.linalg.norm(d, axis=2)[..., None]
        q = R[:, None] * g.uniform(lo, hi, (len(P), n))
        P = (P[:, None] + d * (R[:, None] * g.uniform(0.70, 0.98, q.shape))[..., None]).reshape(-1, 3)
        R = q.ravel()
        out.append((P, R))
    P, R = np.concatenate([x[0] for x in out]), np.concatenate([x[1] for x in out])
    k = min(1.0, 0.90 / (abs(P[:, 0]) + R).max(), (1 - BELLY - 0.06) / (P[:, 2] + R).max())      # it has to fit into its picture
    return P * k, R * k


def cloud(n, wide, tall, many, seed):
    """One cloud: how thick it is in a box of n x 3n/8 x n/2 points, and how far these are apart."""
    from scipy.ndimage import distance_transform_edt, zoom
    g, step = np.random.default_rng(seed), 2 / n
    shape = (n, 3 * n // 8, n // 2)
    X = [(np.arange(k) + 0.5) * step - o for k, o in zip(shape, (1.0, 0.375, BELLY))]
    f = np.full(shape, 9.0, F32)
    for p, r in zip(*heap(g, wide, tall, many)):                          # how far outside the nearest ball: exactly close to it ...
        s = tuple(slice(*np.searchsorted(x, (q - r - 0.04, q + r + 0.04))) for x, q in zip(X, p))
        d = np.sqrt(sum(((x[i] - q) ** 2).reshape([-1 if j == k else 1 for j in range(3)]) for k, (x, i, q) in enumerate(zip(X, s, p)))) - r
        f[s] = np.minimum(f[s], d)
    f = np.minimum(f, zoom(distance_transform_edt(f[::2, ::2, ::2] > 0).astype(F32) * 2 * step, 2, order=1))      # ... and roughly further out
    a, b, c = field(shape, step, 2, 7, g), field(shape, step, 7, 44, g, -1.2), field(shape, step, 0.8, 3, g)
    f += 0.026 * a + 0.013 * b                                             # no ball stays round
    x, z = X[0][:, None, None], X[2][None, None, :]
    torn = np.clip(0.5 + 0.8 * c, 0, 1)                                    # where the wind tears at it
    core = 1 / (1 + np.exp(np.clip((f + 0.016 * torn * np.clip(b, -1, 2)) / (0.009 + 0.012 * torn), -30, 30)))
    rags = 0.085 * np.clip(1 - np.maximum(f, 0) / (0.06 + 0.12 * torn), 0, 1) ** 1.4 * np.clip(0.05 + 0.75 * a + 0.75 * b, 0, 2.2) * (0.25 + 0.95 * torn)      # thin veils around it
    d = np.maximum(core * np.clip(1 + 0.25 * b, 0.3, 2), rags)
    d *= np.clip((z + 0.022 * a + 0.010 * b + 0.02) / 0.11, 0, 1) ** 2     # a flat belly that ends in haze
    d *= np.clip((0.985 - abs(x)) / 0.05, 0, 1) * np.clip((1 - BELLY - 0.01 - z) / 0.04, 0, 1)
    return d.astype(F32), step


def clouds(n):
    import cv2
    w, h = SKY_CELL
    out = np.zeros((SKY_ROWS * h, SKY_COLS * w, 7), F32)
    for i, c in enumerate(SKY):
        A = six(*(lambda d, step: (d, 46.0, step))(*cloud(n, *c)))
        A = cv2.resize(A.astype(F32), (w, h), interpolation=cv2.INTER_AREA if n >= w else cv2.INTER_CUBIC)
        cover, R, L, T, B, F, K, _ = np.moveaxis(A, -1, 0)
        z = np.linspace(1 - BELLY, -BELLY, h)[:, None]
        low = np.clip((z + 0.02) / (0.14 + 0.24 * c[1]), 0, 1)
        low = 0.45 + 0.55 * low * low * (3 - 2 * low)                      # the belly lies in the shade of the whole heap
        sky = (0.55 * T + 0.25 * F + 0.10 * (R + L)) * low
        q = np.stack([R * low, L * low, T * low, cover, F * low, K * low, sky], -1)
        r, k = divmod(i, SKY_COLS)
        out[r * h:(r + 1) * h, k * w:(k + 1) * w] = q
        print("cloud", i, A.shape, "covers up to", cover.max().round(3), flush=True)
    g = np.random.default_rng(0)
    q8 = lambda a: np.clip(a * 255 + g.uniform(0.0, 1.0, a.shape), 0, 255).astype(np.uint8)
    R, L, T, a, F, K, S = np.moveaxis(out, -1, 0)
    HERE.mkdir(exist_ok=True)
    cv2.imwrite(str(HERE / "clouds_1.png"), np.stack([q8(T), q8(L), q8(R), np.where(a > 0.003, q8(a), 0).astype(np.uint8)], -1))
    cv2.imwrite(str(HERE / "clouds_2.png"), np.stack([q8(S), q8(K), q8(F)], -1))
    return out


if __name__ == "__main__":
    if sys.platform == "win32":                                           # the machine stays usable meanwhile
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    names = [a for a in sys.argv[1:] if a in KINDS or a == "clouds"] or [*KINDS, "clouds"]
    size = int(sys.argv[sys.argv.index("--size") + 1]) if "--size" in sys.argv else 144
    if "clouds" in names:
        names.remove("clouds")
        t0 = time.time()
        clouds(int(size * 32 / 9))
        print(f"clouds {time.time() - t0:.0f} s", flush=True)
    for k in names:
        t0 = time.time()
        A = save(k, size)
        print(k, A.shape, f"{time.time() - t0:.0f} s, cover over its life:", (A[..., 0].reshape(len(A), -1) ** 2).sum(1).__truediv__(np.maximum(A[..., 0].reshape(len(A), -1).sum(1), 1e-3)).round(2)[::5], flush=True)
        if "--keep" in sys.argv:
            np.save(sys.argv[sys.argv.index("--keep") + 1] + f"_{k}.npy", A[..., :7].astype(np.float16))
