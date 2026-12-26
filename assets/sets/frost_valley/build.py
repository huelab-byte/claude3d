"""Frost Valley: snowy clearing between glacier cliffs, low golden sun, pines, far mountains.

The stage is the area around the origin (about 6 units each way, almost flat). There is a small
mound at (0, 0) for a prop. The sun sits behind the stage (+Y), so characters get a warm rim.
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import bpy  # noqa: E402
from studio import core, fur, fx, library, materials, render  # noqa: E402
from studio.core import hex_lin  # noqa: E402
from studio.sdf import Shape, euler, fbm, noise3, polygonize, ridged, smoothstep  # noqa: E402

NAME = "frost_valley"
rng = np.random.default_rng(5)
SUN = (15.0, 24.0)  # elevation, azimuth


def height(P):
    """Snow height at (N,2) points."""
    x, y = P[:, 0], P[:, 1]
    r = np.hypot(x, y * 0.9)
    h = 0.9 * fbm(P, 0.055, 4, seed=3) + 0.30 * fbm(P, 0.23, 3, seed=8)
    stage = 1 - smoothstep(4.0, 11.0, r)
    h = h * (1 - 0.93 * stage)
    h = h + 0.035 * fbm(P, 0.9, 3, seed=12) + 0.010 * fbm(P, 4.5, 3, seed=15)
    h = h + 0.26 * np.exp(-((x / 0.46) ** 2 + (y / 0.42) ** 2))                               # the berry's mound
    h = h + 0.42 * np.exp(-(((x + 3.4) / 2.2) ** 2 + ((y + 6.6) / 0.8) ** 2))                # soft foreground drifts
    h = h + 0.30 * np.exp(-(((x - 4.2) / 2.0) ** 2 + ((y + 7.2) / 0.9) ** 2))
    h = h + 2.2 * smoothstep(13, 34, np.abs(x)) + 1.2 * smoothstep(16, 60, y)                 # valley sides
    return h.astype(np.float32)


def terrain(coll):
    n, b, ext = 760, 5.0, 170.0
    u = np.linspace(-1, 1, n)
    g = ext / np.sinh(b) * np.sinh(b * u)  # fine in the middle, coarse far away
    X, Y = np.meshgrid(g, g, indexing="ij")
    P = np.stack([X, Y], -1).reshape(-1, 2)
    V = np.concatenate([P, height(P)[:, None]], 1)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    q = lambda a, c: (a * n + c).ravel()
    Q = np.stack([q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)], -1)
    return core.mesh_object(NAME + "_ground", V, Q, coll, [materials.snow("Snow", sss=0.25)])


# ---------------------------------------------------------------- ice

def shard(c, half, h, rot, seed, taper=0.35, facets=7):
    """Convex, faceted block: an irregular prism with a sloping broken top."""
    r = np.random.default_rng(seed)
    ang = np.sort(r.random(facets) * 6.283 + np.linspace(0, 0.5, facets))
    ang = np.linspace(0, 6.283, facets, endpoint=False) + r.uniform(-0.3, 0.3, facets)
    N = [np.array([np.cos(a), np.sin(a), taper * r.uniform(0.3, 1.3)]) for a in ang]
    D = [half * r.uniform(0.8, 1.15) for _ in ang]
    for _ in range(3):
        a = r.random() * 6.283
        N.append(np.array([np.cos(a) * 0.55, np.sin(a) * 0.55, 1.0]))
        D.append(h * r.uniform(0.82, 1.0))
    N = np.array(N)
    ln = np.linalg.norm(N, axis=1)
    N, D = (N / ln[:, None]).astype(np.float32), (np.array(D) / ln).astype(np.float32)
    R, c = euler(*rot), np.asarray(c, np.float32)

    def fn(P):
        q = (P - c) @ R
        return np.maximum((q @ N.T - D).max(1), -q[:, 2] - h * 0.5)
    e = np.array([half * 1.9, half * 1.9, h * 1.15])
    ext = np.abs(R) @ e
    return Shape(fn, c - ext, c + ext)


def ice_object(name, coll, shards, voxel, k, rough=0.05, scale=0.8, mat=None):
    s = shards[0]
    for x in shards[1:]:
        s = s.join(x, k)
    V, Q = polygonize(s, voxel, project=2)
    N = fur.vertex_normals(V, fur.triangulate(Q))
    V = V + N * (rough * (fbm(V * [1, 1, 0.45], scale, 4, seed=2) + 0.35 * fbm(V, scale * 4, 3, seed=6)))[:, None]
    return core.mesh_object(name, V, Q, coll, [mat or materials.ice()])


def cliff(name, coll, x0, x1, y0, y1, hmax, n, seed, voxel=0.26):
    r = np.random.default_rng(seed)
    S = []
    for i in range(n):
        t = i / (n - 1)
        for row in range(3):
            x = x0 + (x1 - x0) * t + r.uniform(-1.2, 1.2)
            y = y0 + (y1 - y0) * t + row * 3.2 + r.uniform(-1.0, 1.0)
            h = hmax * (0.45 + 0.27 * row) * r.uniform(0.75, 1.1) * (1 - 0.35 * t)
            S.append(shard((x, y, 0.0), r.uniform(1.5, 2.7), h, (r.uniform(-6, 6), r.uniform(-7, 7), r.uniform(0, 360)), seed * 100 + i * 7 + row,
                           taper=r.uniform(0.08, 0.22)))
    return ice_object(name, coll, S, voxel, 0.30, 0.34, 0.38, materials.ice("GlacierIce", veins=0.22, layer=0.30, bump=0.8))


# ---------------------------------------------------------------- pines

def pine(name, coll, h, seed):
    """Snow-laden conifer: drooping skirts covered with needle strands."""
    r = np.random.default_rng(seed)
    tiers = 8
    s = None
    for i in range(tiers):
        t = i / (tiers - 1)
        z = h * (0.16 + 0.76 * t)
        rad = h * (0.255 * (1 - t) ** 0.85 + 0.030)
        th = h * 0.105 * (1 - 0.45 * t)

        def fn(P, z=z, rad=rad, th=th, ph=r.random() * 6.28, lob=int(r.integers(6, 9))):
            q = np.hypot(P[:, 0], P[:, 1])
            a = np.arctan2(P[:, 1], P[:, 0])
            ragged = rad * (0.86 + 0.14 * np.cos(a * lob + ph) + 0.06 * np.cos(a * (2 * lob + 3) - ph))
            top = z + th * (1 - 1.9 * q / rad)
            return np.maximum(np.maximum(P[:, 2] - top, (z - th * 0.75 - 0.55 * th * q / rad) - P[:, 2]) * 0.55, (q - ragged) * 0.8)
        sk = Shape(fn, (-rad * 1.1, -rad * 1.1, z - th * 2), (rad * 1.1, rad * 1.1, z + th * 1.2))
        s = sk if s is None else s.join(sk, 0.04)
    V, Q = polygonize(s, h * 0.0105, project=1)
    V = (V + 0.018 * h * np.stack([noise3(V, 9 / h, k) for k in (1, 2, 3)], -1)).astype(np.float32)
    N = fur.vertex_normals(V, fur.triangulate(Q))
    snowy = smoothstep(0.30, 0.62, N[:, 2] + 0.35 * noise3(V, 7 / h, 9))
    core_obj = core.mesh_object(name, V + N * (snowy * 0.012 * h)[:, None], Q, coll, [pine_material()])
    core.set_attr(core_obj.data, "snowy", snowy)
    n = 26000
    tri, bary, P0, N0 = fur.scatter(V, fur.triangulate(Q), n, (1 - 0.93 * snowy).astype(np.float32), r)
    out = np.stack([P0[:, 0], P0[:, 1], np.full(n, -0.22 * h * 0.3)], -1)
    P = fur.grow(P0, N0, (h * 0.038 * r.uniform(0.6, 1.2, n)).astype(np.float32), out.astype(np.float32), r, segs=3, lift=0.35, droop=0.25,
                 wave=0.25, wave_scale=9 / h, frizz=0.2, clumps=((14, 0.35, 1.2),))
    c = np.array(hex_lin("#1c4636"), np.float32) * r.uniform(0.7, 1.4, (n, 1)).astype(np.float32)
    hair = fur.curves_object(name + "_needles", P, coll, materials.fur("Needles", 0.45, 0.6), h * 0.0016, 0.3, c, c * 1.8)
    hair.parent = core_obj
    V, F = core.sweep([(0, 0, -0.3), (0, 0, h * 0.5), (0, 0, h * 0.95)], [h * 0.035, h * 0.022, h * 0.006], 12)
    t = core.mesh_object(name + "_trunk", V, F, coll, [materials.bark("PineBark")])
    t.parent = core_obj
    return core_obj


def pine_material():
    m, g = core.material("Pine")
    if g is None:
        return m
    k = g.attr("snowy", "Fac")
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": g.mix(k, hex_lin("#10291f"), (0.88, 0.92, 0.97)), "Roughness": 0.75,
                                            "Normal": g.bump(g.noise(12, 4, 0.7, pos), 0.4, 0.03)})
    g.out(materials._air(g, b))
    return m


def place(src, coll, name, x, y, scale, yaw, tilt=(0, 0)):
    """Linked duplicate of an object and its children: shares geometry, costs no memory."""
    z = float(height(np.array([[x, y]], np.float32))[0])
    o = src.copy()
    o.name = name
    o.location, o.scale = (x, y, z - 0.05 * scale), (scale,) * 3
    o.rotation_euler = (np.radians(tilt[0]), np.radians(tilt[1]), np.radians(yaw))
    core.add(o, coll)
    for ch in src.children:
        c = ch.copy()
        c.parent = o
        core.add(c, coll)
    return o


def mountains(coll):
    nx, ny = 620, 190
    x, y = np.linspace(-360, 360, nx), np.linspace(105, 330, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    P = np.stack([X, Y], -1).reshape(-1, 2).astype(np.float32)
    side = np.abs(P[:, 0] - 55)
    env = (0.50 + 0.50 * smoothstep(25, 170, side)) * smoothstep(105, 190, P[:, 1]) * (0.62 + 0.38 * smoothstep(150, 280, P[:, 1]))
    warp = np.stack([fbm(P, 0.010, 3, seed=31), fbm(P, 0.010, 3, seed=32)], -1) * 14
    peaks = 0.62 * ridged(P + warp, 0.0085, 6, seed=40) + 0.38 * (0.5 + 0.5 * fbm(P, 0.006, 3, seed=41))
    h = np.clip(peaks - 0.10, 0, None) * 205 * env + 3.0 * fbm(P, 0.06, 4, seed=44) * env - 4
    V = np.concatenate([P, h[:, None]], 1)
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
    q = lambda a, c: (a * ny + c).ravel()
    return core.mesh_object(NAME + "_mountains", V, np.stack([q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)], -1), coll, [materials.mountain()])


def rock(name, coll, x, y, r, seed):
    s = shard((x, y, float(height(np.array([[x, y]], np.float32))[0]) - r * 0.2), r, r * 1.1, (8, -6, seed * 40), seed, 0.5, 8)
    return ice_object(name, coll, [s], r * 0.05, 0, r * 0.10, 1.6 / r, materials.rock())


# ---------------------------------------------------------------- sky

def sky():
    w = bpy.data.worlds.new("WO_" + NAME)
    w.use_nodes = True
    g = core.Graph(w.node_tree)
    d = g.coord("Generated")
    z = g.sep(d)[2]
    sd = render.sun_dir(*SUN)
    c = g.vmath("DOT_PRODUCT", d, sd)
    grad = g.ramp(g.range(z, -0.05, 1.0), [(0.0, hex_lin("#b9d3ec")), (0.10, hex_lin("#9cc4ea")), (0.30, hex_lin("#5b9bdc")), (0.75, hex_lin("#2f6fbf"))])
    glow = g.math("POWER", g.range(c, 0.25, 1.0), 3.4)
    low = g.range(z, 0.50, 0.0, smooth=True)
    warm = g.mix(g.math("MULTIPLY", glow, low), grad, hex_lin("#ffbe86"))
    band = g.math("MULTIPLY", g.range(z, 0.16, 0.0, smooth=True), g.range(c, -0.2, 0.8))
    warm = g.mix(g.math("MULTIPLY", band, 0.65), warm, hex_lin("#ffb98c"))
    # wispy clouds projected on a flat layer
    s = g.sep(d)
    k = g.math("DIVIDE", 1.0, g.math("ADD", g.math("MAXIMUM", s[2], 0.0), 0.10))
    p = g.comb(g.math("MULTIPLY", s[0], k), g.math("MULTIPLY", s[1], g.math("MULTIPLY", k, 0.55)), 0)
    n = g.noise(0.85, 6, 0.58, p, dist=0.55)
    cl = g.math("MULTIPLY", g.range(n, 0.50, 0.74, smooth=True), g.range(z, 0.015, 0.12))
    lit = g.mix(g.range(c, 0.0, 1.0), hex_lin("#f3eef2"), hex_lin("#ffe0bd"))
    col = g.mix(g.math("MULTIPLY", cl, 0.62), warm, lit)
    halo = g.math("MULTIPLY", g.math("POWER", g.range(c, 0.965, 1.0), 3.0), 1.1)
    col = g.mix(g.math("MINIMUM", halo, 1.0), col, (1.9, 1.25, 0.70), "ADD")
    lp = g.node("ShaderNodeLightPath").outputs["Is Camera Ray"]
    see = g.node("ShaderNodeBackground", {"Color": col, "Strength": 1.0})
    # what lights the scene is a little bluer and calmer than what the camera sees
    amb = g.node("ShaderNodeBackground", {"Color": g.mix(0.35, col, (0.30, 0.52, 0.95)), "Strength": 0.85})
    g.node("ShaderNodeOutputWorld", {0: g.mixs(lp, amb, see)})
    return w


def build():
    core.reset()
    coll = core.collection("SE_" + NAME)
    ground = terrain(coll)
    materials.set_atmosphere(render.sun_dir(*SUN), start=16, distance=420, maximum=0.72, strength=0.95,
                             cool=hex_lin("#8fb6df"), warm=hex_lin("#f6bd93"))
    cliff(NAME + "_cliff_left", coll, -9.5, -34, 15, 30, 12.0, 9, 3)
    cliff(NAME + "_cliff_right", coll, 13.5, 40, 21, 34, 10.0, 9, 8)
    clusters = ((-4.6, 3.6, 1.0, 11), (5.2, 4.6, 1.35, 12), (-7.8, 0.5, 1.5, 13), (7.6, -0.6, 1.1, 14), (3.0, 9.5, 1.5, 15), (-3.6, 10.5, 1.8, 16))
    for i, (x, y, s, sd) in enumerate(clusters):
        r = np.random.default_rng(sd)
        z = float(height(np.array([[x, y]], np.float32))[0])
        S = [shard((x + r.uniform(-.55, .55) * s, y + r.uniform(-.4, .4) * s, z - 0.1), 0.24 * s * r.uniform(.7, 1.2), s * r.uniform(0.7, 1.75),
                   (r.uniform(-22, 22), r.uniform(-24, 24), r.uniform(0, 360)), sd * 10 + j, 0.16, 6) for j in range(6)]
        ice_object(f"{NAME}_shards.{i}", coll, S, 0.030 * s, 0.03, 0.020 * s, 2.2 / s)
    for i, (x, y, r) in enumerate(((-5.2, 7.0, 0.8), (6.6, 7.6, 1.2), (-6.2, -3.2, 0.6), (4.9, -3.6, 0.42), (-1.2, 14.5, 1.3))):
        rock(f"{NAME}_rock.{i}", coll, x, y, r, i + 3)
    src = [pine(f"{NAME}_pine.{i}", coll, 5.0, 60 + i) for i in range(2)]
    spots = [(-6.8, 9.5, 1.0), (-9.6, 7.4, 1.25), (-8.3, 12.6, 1.45), (-5.4, 14.8, 1.1), (9.2, 10.2, 1.2), (11.6, 7.6, 1.45), (7.4, 13.8, 0.9),
             (12.8, 12.8, 1.6), (-12.8, 10.6, 1.6), (15.2, 9.2, 1.3), (-11.4, 4.4, 1.15), (12.5, 2.2, 1.1), (-14.6, 6.0, 1.4), (5.0, 18.5, 1.0), (-13.0, -1.5, 1.2), (14.0, -3.0, 1.2)]
    for i, (x, y, s) in enumerate(spots):
        place(src[i % 2], coll, f"{NAME}_pineat.{i}", x, y, s * rng.uniform(0.9, 1.1), rng.uniform(0, 360), rng.uniform(-3, 3, 2))
    for s in src:
        for o in [s, *s.children]:
            bpy.data.objects.remove(o)
    mountains(coll)
    bpy.context.scene.world = sky()
    s = render.sun(NAME + "_sun", coll, *SUN, 5.2, (1.0, 0.70, 0.42), 1.2)
    fx.snowfall(NAME + "_snowfall", coll, (0, 0, 3.6), (18, 18, 8), 5200, radius=(0.0030, 0.0080))
    return coll, ground


def look(out, only=None, w=960, h=540, samples=32):
    coll = core.collection("preview")
    cams = {"wide": ((-2.6, -9.6, 1.05), (0.5, 3.0, 1.75), 27), "low": ((0.4, -4.4, 0.55), (0, 2, 1.6), 24),
            "side": ((-7.0, -1.2, 1.0), (3, 0.6, 1.1), 35), "stage": ((1.6, -3.4, 1.0), (0, 0, 0.5), 50)}
    sc = bpy.context.scene
    for k, v in cams.items():
        if only and k not in only:
            continue
        cam = render.camera("cam_" + k, coll, *v)
        render.setup(sc, w, h, samples, blur=False, noise=0.05)
        sc.camera = cam
        sc.render.image_settings.file_format = "PNG"
        sc.render.filepath = str(pathlib.Path(out) / f"set_{k}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    args = core.argv()
    build()
    out = args[args.index("--out") + 1] if "--out" in args else HERE
    only = args[args.index("--view") + 1].split(",") if "--view" in args else None
    if "--look" in args:
        look(out, only)
    else:
        library.save("sets", NAME, bpy.data.collections["SE_" + NAME], label="বরফের উপত্যকা (Frost Valley)",
                     bn="বরফের উপত্যকা: সূর্যাস্তের আলো, পাইন গাছ, বরফের ফলা আর ঝিরঝিরে তুষার।",
                     about="Glacier clearing at golden hour with pines, ice shards and falling snow.",
                     world="WO_" + NAME, ground=NAME + "_ground", sun=NAME + "_sun", sun_angles=list(SUN),
                     tags=["snow", "outdoor", "golden hour"])
