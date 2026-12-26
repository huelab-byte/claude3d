"""Places to play in, built in a few seconds: a giant garden for tiny bugs, a street, an alien planet, a spaceship ...

    from studio import places
    P = places.build("city", light="night", scene=sc)      # P.coll holds everything, P.light tells where the light comes from
    z = P.ground(x, y)                                      # height of the floor (numpy arrays welcome)
    P.animate(frames, t)                                    # once for every shot: grass, clouds, water, lamps (t = scene seconds)

The camera stands at -Y and looks to +Y. P.stage is the free floor for acting, P.view the angles a camera may take, P.reach how far it may
step back. Everything is about one unit = one small character; "garden" and "kitchen" are giant worlds for bugs of that size.
"""
import bpy
import numpy as np

from . import core, light as lights, materials, render
from .anim import bake, bake_hide, bake_object, drift, rot_xyz
from .core import Graph, hex_lin, material
from .props import (C, CREAM, DARKWOOD, F32, GOLD, INK, Kit, LEAF, RUBBER, STEEL, WOOD, between, blade, boulder_shape, circle, curve, dark, fade, fir, k_bush, k_car, k_cookie, k_crystal, k_mushroom, k_palm,
                    k_mug, k_strawberry, k_tree, leaves, letters, plant_fir, rect, rounded, star, PROPS, light as pale)
from .sdf import Shape, capsule, ellipsoid, euler, fbm, noise3, polygonize, ridged, round_cone, rounded_box, smoothstep, sphere, unit

PLACES, ABOUT, DEFAULT = {}, {}, {}


def place(name, about, light):
    def reg(fn):
        PLACES[name], ABOUT[name], DEFAULT[name] = fn, about, light
        return fn
    return reg


# ---------------------------------------------------------------- the place itself

class Place:
    def __init__(self, name, light, seed, scene, sky):
        self.name, self.seed, self.scene = name, seed, scene or bpy.context.scene
        self.rng = np.random.default_rng(seed + 11)
        self.coll = core.collection("SET_" + name, self.scene.collection)
        self.mood, self.sky = light, dict(sky or {})
        self.lit = light in ("night", "neon", "dusk", "storm", "space", "cave")
        self.stage = dict(x=(-4.0, 4.0), y=(-2.4, 2.6))
        self.spots = {"centre": (0.0, 0.0, 0.0), "left": (-2.4, 0.0, 20.0), "right": (2.4, 0.0, -20.0), "back": (0.0, 2.2, 0.0)}
        self.seats = {}
        self.view, self.reach = (-55, 55), 14.0
        self.surface, self.sound = "grass", "meadow"
        self.look = dict(exposure=0.0)
        self.kits, self.sways, self.movers, self.lamps = {}, [], [], []
        self.H = lambda x, y: np.zeros(np.broadcast(x, y).shape)

    def ground(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        z = np.asarray(self.H(*np.broadcast_arrays(x, y)), float)
        return z if z.shape else float(z)

    def kit(self, tag="set"):
        return self.kits.setdefault(tag, Kit())

    def setup_light(self, azimuth=None, **kw):
        self.light = lights.setup(self.mood, self.scene, self.coll, azimuth=azimuth, sky=self.sky, **kw)
        self.look["exposure"] = self.light["exposure"]
        return self.light

    def lamp(self, loc, power, colour="#ffd9a0", radius=0.25, tag="lamp", target=None, angle=100, flicker=0.0):
        """A real light. target makes it a spotlight."""
        l = bpy.data.lights.new(f"{self.name}_{tag}", "SPOT" if target is not None else "POINT")
        l.energy, l.color, l.shadow_soft_size = power, hex_lin(colour) if isinstance(colour, str) else colour, radius
        o = core.add(bpy.data.objects.new(l.name, l), self.coll)
        o.location = loc
        if target is not None:
            from mathutils import Vector
            l.spot_size, l.spot_blend = np.radians(angle), 0.7
            o.rotation_mode = "QUATERNION"
            o.rotation_quaternion = (Vector(loc) - Vector(target)).to_track_quat("Z", "Y")
        if flicker:
            seed = len(self.lamps)
            self.movers.append(lambda fr, t: bake(l, "energy", fr, power * (1 + flicker * drift(t, 3.0, seed))))
        self.lamps.append(o)
        return o

    def area(self, loc, target, size, power, colour="#ffffff", size_y=None):
        o = render.area(f"{self.name}_area_{len(self.lamps)}", self.coll, loc, target, size, power, hex_lin(colour) if isinstance(colour, str) else colour, size_y)
        self.lamps.append(o)
        return o

    def key(self, power, colour="#cfe0ff", loc=(-3.6, -5.6, 5.6), size=3.0):
        """A soft light on the stage from the front, for dark places: faces need less extra light then."""
        self.light["fill"] = round(self.light["fill"] * 0.55, 2)
        return self.area(loc, (0.3, 0.2, 0.6), size, power, colour)

    def finish(self):
        for tag, k in self.kits.items():
            if not k.parts:
                continue
            o = k.build(f"SET_{self.name}_{tag}", self.coll)
            if "bend" in o.data.attributes:
                m = o.modifiers.new("Sway", "NODES")
                m.node_group = sway_group()
                self.sways.append((o, core.node_input(m, "Time")[2]))
                core.set_input(m, "Amount", getattr(self, "wind", 1.0))
            if tag in getattr(self, "unshaded", ()):
                o.visible_shadow = False
            if tag.startswith("blink"):                                       # little lamps that go on and off, each group in its own beat
                n = int(tag[5:])
                self.movers.append(lambda fr, t, o=o, w=(0.9, 1.45, 2.1, 1.6)[n % 4], n=n: bake_hide(o, fr, np.mod(t / w + 0.37 * n, 1.0) > 0.58))
        return self

    def animate(self, frames, t):
        """Bake everything that moves for one shot. frames: picture numbers, t: scene seconds."""
        frames, t = np.asarray(frames), np.asarray(t, float)
        for o, path in self.sways:
            bake(o, path, frames, t)
        lights.animate(self.light["world"], frames, t)
        for fn in self.movers:
            fn(frames, t)


def build(name, light=None, seed=0, scene=None, sky=None, **options):
    if name not in PLACES:
        raise SystemExit(f"Unknown place '{name}'. There is: {', '.join(PLACES)}")
    _extra_stuff()
    p = Place(name, light or DEFAULT[name], seed, scene, sky)
    PLACES[name](p, **options)
    if not hasattr(p, "light"):
        p.setup_light()
    p.finish()
    # Shadows of many lamps are what makes a picture slow (five seconds in the laboratory): only the two strongest on the stage cast them.
    near = lambda o: o.data.energy / max(1.0, float(np.sum((np.array(o.location) - [0, 0, 0.6]) ** 2)))
    for i, o in enumerate(sorted(p.lamps, key=near, reverse=True)):
        o.data.use_shadow = i < 2
    lights.refresh()
    from . import effects                                                 # dust has to know where it is
    effects.SURFACE.update(place=name, name=p.surface)
    air(p)
    for m in ("W_beam", "W_mist", "W_cloud"):                             # beams, mist and clouds are never quite still
        m = bpy.data.materials.get(m)
        if m:
            p.movers.append(lambda fr, t, m=m: bake(m.node_tree, 'nodes["time"].outputs[0].default_value', fr, t))
    core.log(f"place {name}, {p.mood}: {sum(len(o.data.vertices) for o in p.coll.all_objects if o.type == 'MESH')} points")
    return p


def sway_group():
    """Moves every point by its painted 'bend', in slow waves that run through the plants."""
    t = bpy.data.node_groups.get("Sway")
    if t:
        return t
    t = bpy.data.node_groups.new("Sway", "GeometryNodeTree")
    t.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    t.interface.new_socket("Time", in_out="INPUT", socket_type="NodeSocketFloat")
    t.interface.new_socket("Amount", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 1.0
    t.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    G = Graph(t)
    i = G.node("NodeGroupInput")
    a = lambda n: G.node("GeometryNodeInputNamedAttribute", {"Name": n}, data_type="FLOAT").outputs[0]
    b, ph, tm = G.math("MULTIPLY", a("bend"), i.outputs["Amount"]), a("phase"), i.outputs["Time"]
    w = lambda f, k, amp: G.math("MULTIPLY", G.math("SINE", G.math("ADD", G.math("MULTIPLY", tm, f), G.math("MULTIPLY", ph, k))), amp)
    x = G.math("MULTIPLY", G.math("ADD", w(1.5, 1.0, 0.11), w(3.7, 2.3, 0.035)), b)
    y = G.math("MULTIPLY", G.math("ADD", w(1.1, 1.4, 0.06), w(4.3, 1.9, 0.025)), b)
    s = G.node("GeometryNodeSetPosition", {"Geometry": i.outputs[0], "Offset": G.comb(x, y, 0.0)})
    G.node("NodeGroupOutput", {0: s.outputs[0]})
    return t


# ---------------------------------------------------------------- building blocks

def floor(name, rough=0.85, bump=0.5, scale=3.0, dist=0.03, vary=0.35, spec=0.25, spots=None, wet=0.0, clods=None, grains=None, cracks=None):
    """Ground whose colours are painted on the mesh, with grain at two sizes. spots=(colour, share, scale).
    clods=(size, strength): lumps with dark gaps between them. grains=(size, strength): single grains that differ in tone, only near the camera. cracks=(size, width)."""
    m, g = material("G_" + name)
    if g is None:
        return m
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    near = g.range(g.node("ShaderNodeCameraData").outputs["View Distance"], 5.0, 30.0, 1.0, 0.0)
    a, b = g.noise(scale * 0.33, 5, 0.6, pos), g.noise(scale * 4, 5, 0.68, pos)
    c = g.attr("skin")
    k = g.math("ADD", g.math("MULTIPLY", a, 0.6), g.math("MULTIPLY", b, 0.4))
    col = g.mix(g.range(k, 0.38, 0.62), g.mix(1.0, c, (1 - vary,) * 3, "MULTIPLY"), g.mix(1.0, c, (1 + vary * 0.4,) * 3, "MULTIPLY"))
    h = g.math("ADD", g.math("MULTIPLY", a, 0.8), b)
    if clods:
        size, much = clods
        for q, w in ((size, 1.0), (size * 0.36, 0.55)):
            bent = g.vmath("ADD", pos, g.vmath("SCALE", g.vmath("SUBTRACT", g.noise(0.9 / q, 3, 0.65, pos, color=True), (0.5, 0.5, 0.5)), scale=1.5 * q))
            v = g.node("ShaderNodeTexVoronoi", {"Scale": 1 / q, "Vector": bent})
            some = g.range(g.noise(0.35 / q, 3, 0.6, pos), 0.38, 0.60, 0.25, 1.0)
            gap = g.math("MULTIPLY", g.range(v.outputs["Distance"], 0.36, 0.74, smooth=True), some)
            col = g.mix(g.math("MULTIPLY", gap, 0.62 * much * w), col, g.mix(1.0, col, (0.40, 0.34, 0.30), "MULTIPLY"))
            col = g.vmath("SCALE", col, scale=g.range(g.sep(v.outputs["Color"])[0], 0, 1, 1 - 0.16 * much * w, 1 + 0.16 * much * w))
            h = g.math("SUBTRACT", h, g.math("MULTIPLY", g.math("MULTIPLY", v.outputs["Distance"], some), 1.5 * much * w))
    if grains:
        size, much = grains
        v = g.node("ShaderNodeTexVoronoi", {"Scale": 1 / size, "Vector": pos})
        r = g.sep(v.outputs["Color"])
        f = g.math("MULTIPLY", near, much)
        col = g.vmath("SCALE", col, scale=g.math("ADD", 1.0, g.math("MULTIPLY", g.math("SUBTRACT", g.math("POWER", r[0], 1.6), 0.38), f)))
        col = g.mix(g.math("MULTIPLY", g.math("GREATER_THAN", r[1], 0.972), g.math("MULTIPLY", f, 0.42)), col, (0.50, 0.46, 0.40))
        h = g.math("SUBTRACT", h, g.math("MULTIPLY", g.math("MULTIPLY", v.outputs["Distance"], near), 0.40 * much))
    if cracks:
        size, wide = cracks
        bent = g.vmath("ADD", pos, g.vmath("SCALE", g.vmath("SUBTRACT", g.noise(1.4 / size, 5, 0.72, pos, color=True), (0.5, 0.5, 0.5)), scale=0.9 * size))
        e = g.node("ShaderNodeTexVoronoi", {"Scale": 1 / size, "Vector": bent}, feature="DISTANCE_TO_EDGE").outputs["Distance"]
        e = g.math("MULTIPLY", g.range(e, 0.0, wide, 1.0, 0.0, smooth=True), g.range(g.noise(0.45 / size, 2, 0.5, pos), 0.50, 0.58))
        col = g.mix(g.math("MULTIPLY", e, 0.80), col, g.mix(1.0, col, (0.25, 0.25, 0.26), "MULTIPLY"))
        h = g.math("SUBTRACT", h, g.math("MULTIPLY", e, 0.8))
    if spots:
        v = g.noise(spots[2], 4, 0.6, pos)
        col = g.mix(g.range(v, 1 - spots[1], 1 - spots[1] + 0.06, smooth=True), col, C(spots[0]).tolist())
    r = g.mixf(g.range(a, 0.46, 0.56, smooth=True), rough, rough * (1 - wet)) if wet else rough
    n = g.bump(h, bump, dist)
    g.out(materials._air(g, g.node("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": r, "Specular IOR Level": spec, "Normal": n}).outputs[0]))
    return m


def terrain(p, H, col, mat, ext=90.0, n=300, b=3.6, centre=(0, 0)):
    """The visible ground: fine around the stage, coarse far away. col(x, y, z, slope) -> (N,3)."""
    p.H = H
    u = np.linspace(-1, 1, n)
    g = ext / np.sinh(b) * np.sinh(b * u)
    X, Y = np.meshgrid(g + centre[0], g + centre[1], indexing="ij")
    Z = np.asarray(H(X, Y), float)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    Q = np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1], -1).reshape(-1, 4)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    gx, gy = np.gradient(Z, axis=0) / np.gradient(X, axis=0), np.gradient(Z, axis=1) / np.gradient(Y, axis=1)
    c = np.broadcast_to(np.asarray(col(X.ravel(), Y.ravel(), Z.ravel(), np.hypot(gx, gy).ravel()) if callable(col) else C(col), float), (len(V), 3))
    o = core.mesh_object(f"SET_{p.name}_ground", V, Q, p.coll, [mat])
    core.set_attr(o.data, "skin", core.rgba(np.clip(c, 0, 4)), "FLOAT_COLOR")
    p.ground_obj = o
    return o


def outside(p, x, y, m=0.0):
    """How far a point lies outside the stage (0 on it)."""
    (x0, x1), (y0, y1) = p.stage["x"], p.stage["y"]
    dx, dy = np.maximum(np.maximum(x0 - x, x - x1), 0), np.maximum(np.maximum(y0 - y, y - y1), 0)
    return np.hypot(dx, dy) - m


def calm(p, h, x, y, a=0.5, b=5.0, rest=0.06):
    """Flatten the ground on the stage."""
    k = smoothstep(a, b, outside(p, x, y))
    return h * (rest + (1 - rest) * k)


def aisle(x, y, w=3.6, k=0.34):
    """True where a camera in front of the stage looks through."""
    return (y < -1.5) & (np.abs(x) < w + k * np.abs(y + 2))


def sight(p, x, y, m=4.0):
    """True where a camera may stand or look through: nothing high should grow there."""
    a = np.degrees(np.arctan2(x, -np.asarray(y, float)))
    return (a > p.view[0] - m) & (a < p.view[1] + m)


def spread(p, n, xr, yr, gap=0.5, keep=None, seed=0):
    """Random places on the ground that keep their distance from each other and from the stage and the camera's view."""
    g = np.random.default_rng(p.seed * 97 + seed)
    P = np.stack([g.uniform(*xr, n * 6), g.uniform(*yr, n * 6)], 1)
    ok = outside(p, P[:, 0], P[:, 1]) > 0.35
    ok &= ~aisle(P[:, 0], P[:, 1])
    if keep is not None:
        ok &= keep(P[:, 0], P[:, 1])
    P = P[ok]
    out = []
    cell = {}
    for q in P:
        c = (int(q[0] // gap), int(q[1] // gap))
        if any(np.hypot(*(q - r)) < gap for a in (-1, 0, 1) for b in (-1, 0, 1) for r in cell.get((c[0] + a, c[1] + b), ())):
            continue
        cell.setdefault(c, []).append(q)
        out.append(q)
        if len(out) >= n:
            break
    return np.array(out).reshape(-1, 2)


def upright(n, g, size, tilt=8.0):
    """Random turns with a little lean. size: (n,) or (n,3)."""
    a, b, c = np.radians(g.uniform(0, 360, n)), np.radians(g.normal(0, tilt, n)), np.radians(g.normal(0, tilt, n))
    Z = np.zeros(n)
    o = np.ones(n)
    Rz = np.stack([np.cos(a), -np.sin(a), Z, np.sin(a), np.cos(a), Z, Z, Z, o], 1).reshape(n, 3, 3)
    Rx = np.stack([o, Z, Z, Z, np.cos(b), -np.sin(b), Z, np.sin(b), np.cos(b)], 1).reshape(n, 3, 3)
    Ry = np.stack([np.cos(c), Z, np.sin(c), Z, o, Z, -np.sin(c), Z, np.cos(c)], 1).reshape(n, 3, 3)
    s = np.asarray(size, float)
    s = np.repeat(s[:, None], 3, 1) if s.ndim == 1 else s
    return Rx @ Ry @ Rz * s[:, None, :]


def grass_kinds(low, high, width=0.085, droops=(0.25, 0.5, 0.8, 1.1), n=9):
    """A few blades of grass one unit long, ready to be stamped."""
    out = []
    for i, d in enumerate(droops):
        k = Kit()
        V, Q, s = blade(1.0, width, d, n, 0.35, 1.5, 0.55)
        rib = np.repeat([0.86, 1.0, 1.24, 1.0, 0.86], n)[:, None]
        k.put(V, Q, (C(low) + (C(high) - C(low)) * (s[:, None] ** 0.8)) * rib, "leaf", bend=s ** 1.8)
        out.append(k)
    return out


def plant(p, k, kinds, P, size, seed=0, tilt=9.0, tint=0.18, sink=0.03, wide=None):
    """Stamp plants at the points P (n,2)."""
    if not len(P):
        return
    g = np.random.default_rng(p.seed * 131 + seed)
    n = len(P)
    s = np.broadcast_to(np.asarray(size(g, n) if callable(size) else size, float), (n,)).copy()
    T = np.concatenate([P, (p.ground(P[:, 0], P[:, 1]) - sink * s)[:, None]], 1)
    S = np.stack([s if wide is None else wide * s ** 0.6, s if wide is None else wide * s ** 0.6, s], 1) if wide is not None else s
    M = upright(n, g, S if wide is None else np.stack([S[:, 0], s, s], 1), tilt)
    w = g.integers(0, len(kinds), n)
    ph = P[:, 0] * 0.35 + P[:, 1] * 0.22 + g.uniform(0, 1.2, n)
    tn = 1 + g.uniform(-tint, tint, (n, 1)) * np.array([[1.0, 0.8, 0.9]])
    for i, kd in enumerate(kinds):
        q = w == i
        if q.any():
            k.stamp(kd, T[q], M[q], tn[q], ph[q], bend=s[q])


def stones(p, k, P, size, seed=0, cols=("#8d949e", "#a49d92", "#6f7884"), mat="stone", flat=0.7, sink=0.25):
    g = np.random.default_rng(p.seed * 77 + seed)
    kinds = []
    for i in range(5):
        q = Kit()
        q.sdf(boulder_shape(1.0, seed * 10 + i, 0.12, flat), 0.11, "#ffffff", mat)
        kinds.append(q)
    n = len(P)
    if not n:
        return
    s = np.asarray(size(g, n) if callable(size) else np.full(n, size), float)
    T = np.concatenate([P, (p.ground(P[:, 0], P[:, 1]) + (flat * 0.9 - sink) * s)[:, None]], 1)
    M = upright(n, g, s * np.ones(n), 6)
    c = np.array([C(q) for q in cols])[g.integers(0, len(cols), n)] * g.uniform(0.8, 1.15, (n, 1))
    w = g.integers(0, 5, n)
    for i in range(5):
        if (w == i).any():
            k.stamp(kinds[i], T[w == i], M[w == i], c[w == i])


def puffs(p, n=9, seed=0, dist=(70, 120), high=(16, 42), size=(9, 17), colour="#ffffff", arc=75):
    """Heaps of cloud far behind the scene, lit by the sun of the place and coloured by its light (cloud_tint and cloud_shade in light.py). They drift slowly."""
    from .smoke import BELLY, SKY, SKY_COLS, SKY_ROWS
    g = np.random.default_rng(p.seed * 5 + seed)
    look = lights.PRESETS[p.mood] | (p.sky or {})
    tint, shade = (C(look.get(k, c)) * C(colour) for k, c in (("cloud_tint", "#ffffff"), ("cloud_shade", "#a2bfe2")))
    sun, far = C(look["tint"]), 0.35 * C(look["horizon"]) + 0.65 * C(look["mid"])
    dull = 0.6 * min(look["soft"] / 25, 1.0)                              # under a closed sky there is hardly a light and a dark side
    tint, shade = 1.55 * tint * (0.80 + 0.20 * sun / sun.max()), 0.82 * shade      # the sun colours the tops a little
    tint, shade = tint * (1 - dull) + dull * (0.4 * tint + 0.6 * shade), shade * (1 - dull) + dull * (0.4 * tint + 0.6 * shade)
    kinds = g.permutation(len(SKY))
    out, x0 = [], []
    for i in range(n):
        a = np.radians(-arc + 2 * arc * (i + 0.5) / n + g.uniform(-5, 5))
        d, s, k, flip = g.uniform(*dist), g.uniform(*size), int(kinds[i % len(SKY)]), i // len(SKY) % 2 ^ int(g.integers(2))
        name = f"cloud_{k}_{flip}"
        me = bpy.data.meshes.get(name)
        if me is None:
            r, q = divmod(k, SKY_COLS)
            u, v = np.array([q, q + 1, q + 1, q]) / SKY_COLS, 1 - (r + np.array([1, 1, 0, 0])) / SKY_ROWS
            me = core.make_mesh(name, np.array([(-1, 0, -BELLY), (1, 0, -BELLY), (1, 0, 1 - BELLY), (-1, 0, 1 - BELLY)], float), [np.array([[0, 1, 2, 3]])], smooth=False)
            core.set_attr(me, "card", np.stack([u[[1, 0, 3, 2]] if flip else u, v, np.full(4, -1.0 if flip else 1.0)], 1), "FLOAT_VECTOR")
            me.materials.append(materials.cloud())
        o = core.add(bpy.data.objects.new(f"SET_cloud_{i}", me), p.coll)
        z, wide = g.uniform(*high), g.uniform(0.95, 1.15)
        x0.append((np.sin(a) * d, np.cos(a) * d, z, g.uniform(0.22, 0.42)))
        o.location, o.scale = x0[-1][:3], (1.35 * s * wide, s, 1.35 * s)
        o.rotation_mode = "YXZ"                                           # it looks to the stage. A wide lens tips level things at the edge of the picture: half of that is taken back
        o.rotation_euler = (np.arctan2(z, d), 0.5 * np.arctan(z / d * np.sin(a)), -a)
        low = float(np.clip(1.15 - 3.6 * z / d, 0, 1)) * 0.40             # the lower it stands, the more air is in front of it
        for key, c in (("fx_col", tint), ("fx_low", shade)):
            o[key] = [float(q) for q in (1 - low) * c + low * far * 1.02]
        o["fx_seed"] = 3.7 * i
        o.visible_shadow = o.visible_diffuse = False
        out.append(o)

    def go(fr, t):
        for o, q in zip(out, x0):
            bake(o, "location", fr, np.stack([q[0] + q[3] * t, np.full(len(t), q[1]), np.full(len(t), q[2])], 1))
    p.movers.append(go)
    return out


def carve(Z, dx, dy, low=0.7, high=2.2, rounds=60):
    """Rock does not stand steeper than this, what is too steep slides down: flat at the foot, steep near the top. Sharp ridges and gullies are left. low, high: rise per metre."""
    import math
    top = Z.max()
    for _ in range(rounds):
        old = Z
        for a, b in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)):
            d = math.hypot(a * dx, b * dy)
            for s in (1, -1):
                E = np.pad(Z, 2, mode="edge")
                N = E[2 + s * a:E.shape[0] - 2 + s * a, 2 + s * b:E.shape[1] - 2 + s * b]
                Z = np.minimum(Z, N + d * (low + (high - low) * np.clip(N / top, 0, 1)))
        if np.abs(Z - old).max() < 0.01 * dx:
            break
    return Z


def alps(k, y, base, amp, freq, col, snow, seed=0, width=170, depth=18, n=900, m=90):
    """A chain of real mountains far away: rocky peaks, ridges and gullies, snow on everything that is not too steep."""
    x, v = np.linspace(-width, width, n), np.linspace(0, 1, m)
    X, W = np.meshgrid(x, v, indexing="ij")
    Y = y + depth * (W - 0.5) * 2
    P, high = np.stack([X, Y], -1), base + amp
    Z = (base + amp * (0.5 + 0.5 * fbm(np.stack([X, 0 * X], -1), freq, 3, seed=seed))) * np.sin(np.pi * np.clip(W, 0.02, 0.98)) ** 0.75
    q = P + np.stack([noise3(P, freq * 3, seed + 31), noise3(P, freq * 3, seed + 32)], -1) * 0.11 / freq
    dx, dy = x[1] - x[0], 2 * depth / (m - 1)
    Z = carve(Z * (0.25 + 1.35 * ridged(q, freq * 1.7, 5, 0.55, seed=seed + 5)), dx, dy)
    Z = carve(Z + 0.07 * high * (ridged(P * [1, 0.8], freq * 6, 5, 0.6, seed=seed + 11) - 0.45) * smoothstep(0, 0.35, Z / high), dx, dy, 1.0, 3.2, 8)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    Q = np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1], -1).reshape(-1, 4)
    gx, gy = np.gradient(Z, axis=0) / dx, np.gradient(Z, axis=1) / dy
    flat = 1 / np.sqrt(1 + gx ** 2 + gy ** 2)
    V = np.stack([X, Y, Z - 0.6], -1).reshape(-1, 3)
    s = smoothstep(0.50, 0.68, flat.ravel() + 0.10 * noise3(V * [1, 1, 0.4], 0.35, seed + 4) + 0.10 * np.clip(Z.ravel() / Z.max() - 0.5, -0.5, 0.5))[:, None]
    rock = C(col) * (0.85 + 0.25 * noise3(V, 0.12, seed + 2))[:, None]
    k.put(V, [Q], rock * (1 - s) + C(snow) * s, "mountain")


def ridge(k, y, base, amp, freq, col, seed=0, width=160, depth=14, mat="matte", n=220, m=10, rough=0.0, snow=None):
    """A long hill or a mountain chain across the picture. snow=(colour, height above which it lies)."""
    x = np.linspace(-width, width, n)
    v = np.linspace(0, 1, m)
    X, W = np.meshgrid(x, v, indexing="ij")
    Y = y + depth * (W - 0.5) * 2
    P = np.stack([X, Y], -1)
    top = base + amp * (0.5 + 0.5 * fbm(np.stack([X, 0 * X], -1), freq, 3, seed=seed))
    Z = top * np.sin(np.pi * np.clip(W, 0.02, 0.98)) ** 0.75
    if rough:
        Z = Z * (1 - rough) + rough * Z * 1.9 * ridged(P, freq * 2.2, 5, seed=seed + 5)
    V = np.stack([X, Y, Z - 0.6], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    Q = np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1], -1).reshape(-1, 4)
    c = np.tile(C(col), (len(V), 1)) * (0.80 + 0.35 * np.clip(Z.ravel() / (base + amp), 0, 1) + 0.12 * noise3(V[:, :2], freq * 5, seed + 2))[:, None]
    if snow:
        e = snow[1] + 0.16 * (base + amp) * noise3(V[:, [0, 2]], freq * 9, seed + 9)
        gx, gy = np.gradient(Z, axis=0) / (x[1] - x[0]), np.gradient(Z, axis=1) / (2 * depth / (m - 1))
        flat = (1 / np.sqrt(1 + gx ** 2 + gy ** 2)).ravel()
        k_ = smoothstep(-0.05, 0.05, V[:, 2] / (base + amp) - e / (base + amp)) * smoothstep(0.42, 0.56, flat + 0.14 * noise3(V * np.array([1, 1, 0.4]), freq * 14, seed + 4))
        c = c * (1 - k_[:, None]) + C(snow[0]) * k_[:, None]
    k.put(V, [Q], c, mat)


def turf(p, ok, low="#3f8a2c", high="#a8d852", size=(0.05, 0.16), n=9000, xr=(-13, 13), yr=(-6.5, 14), seed=0):
    """A lawn: tufts of short thin blades, most of them where the camera is. ok(x, y): where it grows."""
    g = np.random.default_rng(p.seed * 13 + seed + 5)
    kinds = []
    s = np.linspace(0, 1, 4)
    for i in range(6):
        q = Kit()
        for j in range(8):
            a, lean, h = g.uniform(0, 2 * np.pi), g.uniform(0.10, 0.75), g.uniform(0.55, 1.0)
            d, w = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0]) * 0.050 * g.uniform(0.7, 1.2)
            mid = np.append(g.normal(0, 0.85, 2), 0) + d * (lean * h * s ** 1.8)[:, None] + np.array([0, 0, 1.0]) * (h * (s - 0.22 * lean * s ** 2))[:, None]
            wide = (np.array([0.8, 1.0, 0.75, 0.08]))[:, None] * w
            i_ = np.arange(3)
            q.put(np.concatenate([mid - wide, mid + wide]), [np.stack([i_, i_ + 4, i_ + 5, i_ + 1], 1)], np.tile((C(low) * 0.62 + (C(high) - C(low) * 0.62) * s[:, None] ** 0.9) * g.uniform(0.82, 1.15), (2, 1)), "leaf", bend=np.tile(s ** 1.8, 2), glow=0.5)
        kinds.append(q)
    m = n * 2 // 3
    P = np.concatenate([np.stack([g.uniform(-8.5, 8.5, m), g.uniform(yr[0], 5.5, m)], 1), np.stack([g.uniform(*xr, n - m), g.uniform(*yr, n - m)], 1)])
    P = P[ok(P[:, 0], P[:, 1]) & (p.ground(P[:, 0], P[:, 1]) > -0.25)]
    plant(p, p.kit("turf"), kinds, P, lambda q, k: q.uniform(*size, k), seed + 11, 6, tint=0.24)


def straws(k, P, D, size=(0.2, 0.45), wide=0.011, cols=("#e8c668", "#d2a24e", "#f2dc95", "#b98a44"), seed=0, loose=0.16):
    """Loose straw: thin stalks from the points P along D, a little crooked."""
    g = np.random.default_rng(seed + 900)
    n = len(P)
    D = unit(D + g.normal(0, loose, (n, 3)))
    S = unit(np.cross(D, g.normal(size=(n, 3)))) * (wide * g.uniform(0.6, 1.3, n))[:, None]
    L = g.uniform(*size, n)[:, None]
    B = unit(np.cross(D, S)) * g.normal(0, 0.05, n)[:, None] * L
    mid, end = P + D * L * 0.5 + B, P + D * L + B * 0.4 - [0, 0, 0.0] * L
    V = np.stack([P - S, P + S, mid - S, mid + S, end - S * 0.6, end + S * 0.6], 1).reshape(-1, 3)
    i = np.arange(n)[:, None] * 6
    c = np.array([C(q) for q in cols])[g.integers(0, len(cols), n)] * g.uniform(0.75, 1.15, (n, 1))
    k.put(V, [np.concatenate([i + [0, 1, 3, 2], i + [2, 3, 5, 4]])], np.repeat(c, 6, 0), "soft")


def flower_kinds(cols, petals=11, stalk=1.0, head=0.15, centre="#ffc72e", leaf=True):
    out = []
    for i, c in enumerate(cols):
        k = Kit()
        P = curve([(0, 0, 0), (0.03, 0.01, 0.45 * stalk), (0.0, -0.02, 0.96 * stalk)], 9)
        s = np.linspace(0, 1, 9)
        V, f = core.sweep(P, np.linspace(0.014, 0.010, 9), 7)
        b = np.concatenate([np.repeat(s, 7), [0, 1]]) ** 1.8
        k.put(V, f, LEAF, "soft", bend=b)
        R = euler(38, 0, 0)
        top = P[-1]
        for j in range(petals):
            M = R @ euler(0, 0, 360 * j / petals)
            V, Q, t = blade(head, head * 0.24, 0.25, 6, 0.25, 1.1, 0.45)
            V = V @ euler(78, 0, 0).T
            k.put(V @ M.T + top, Q, C(dark(c, 0.8)) + (C(c) - C(dark(c, 0.8))) * t[:, None], "soft", bend=np.ones(len(V)))
        k.ball(top + R @ np.array([0, 0, 0.012]), (head * 0.32, head * 0.32, head * 0.20), centre, "soft", R=R, nu=14, nv=9, bend=1.0)
        if leaf:
            V, Q, t = blade(0.34 * stalk, 0.05 * stalk, 0.7, 8, 0.3)
            for a in (20, 200):
                k.put(V, Q, C("#2f7a30") + (C("#7cc048") - C("#2f7a30")) * t[:, None], "leaf", R=euler(18, 0, a), at=(0, 0, 0.02), bend=t ** 2 * 0.35)
        out.append(k)
    return out


def fern_kind(low="#2a6b32", high="#8fd04c", fronds=9):
    k = Kit()
    for i in range(fronds):
        a, L = 360 * i / fronds + (i % 3) * 7, 0.8 + 0.2 * (i % 2)
        s = np.linspace(0, 1, 10)
        q = np.stack([0 * s, -L * 0.75 * s, L * (0.85 * s - 0.72 * s ** 2.2)], 1)
        M = euler(0, 0, a)
        V, f = core.sweep(q @ M.T, np.linspace(0.010, 0.003, 10), 5)
        k.put(V, f, dark(low, 0.8), "matte", bend=np.concatenate([np.repeat(s, 5), [0, 1]]) * 0.4)
        for j in range(1, 13):
            u = j / 12.5
            p0 = np.array([np.interp(u, s, q[:, m]) for m in range(3)])
            ln = 0.24 * L * np.sin(np.pi * min(1, 0.18 + 0.82 * u)) ** 0.8 + 0.012
            for sd in (1, -1):
                d = unit(np.array([sd, -0.45, -0.10 - 0.25 * u]))
                w = np.array([0.0, -1.0, 0.1]) * 0.030
                V = np.stack([p0 - w * 0.5, p0 + w * 0.5, p0 + d * ln * 0.6 + w * 0.5, p0 + d * ln, p0 + d * ln * 0.6 - w * 0.5])
                F_ = np.array([[0, 1, 2], [0, 2, 4], [4, 2, 3]])
                if np.cross(V[1] - V[0], V[2] - V[0])[2] < 0:
                    F_ = F_[:, ::-1]
                k.put(V @ M.T, [F_], np.tile(C(low) + (C(high) - C(low)) * (0.2 + 0.7 * u), (5, 1)), "leaf", bend=np.full(5, 0.4 * u), N=np.tile(M @ unit(np.array([sd * 0.3, 0, 1.0])), (5, 1)))
    return k


def water(p, z, x, y, colour="#1f8fc4", deep="#0c4a86", name="Water", foam=None, scale=1.0, rough=0.06, spec=0.5):
    """A sheet of water whose ripples move."""
    m, g = material("W_" + name)
    if g is not None:
        pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
        tm = g.node("ShaderNodeValue", name="time", label="time").outputs[0]
        q = g.vmath("ADD", pos, g.comb(g.math("MULTIPLY", tm, 0.25), g.math("MULTIPLY", tm, -0.35), g.math("MULTIPLY", tm, 0.3)))
        q2 = g.vmath("ADD", pos, g.comb(g.math("MULTIPLY", tm, -0.18), g.math("MULTIPLY", tm, -0.22), g.math("MULTIPLY", tm, -0.2)))
        a, b = g.noise(0.9 * scale, 3, 0.5, q), g.noise(2.6 * scale, 3, 0.5, q2)
        h = g.math("ADD", a, g.math("MULTIPLY", b, 0.45))
        fr = g.node("ShaderNodeLayerWeight", {"Blend": 0.25}).outputs["Facing"]
        col = g.mix(fr, C(deep).tolist(), C(colour).tolist())
        if foam is not None:
            sy = g.sep(pos)[1]
            edge = g.math("ADD", sy, g.math("ADD", g.math("MULTIPLY", g.math("SINE", g.math("MULTIPLY", tm, 0.9)), 0.35), g.math("MULTIPLY", a, 1.6)))
            f = g.range(edge, foam + 1.7, foam + 0.9, smooth=True)
            lines = g.math("MULTIPLY", g.range(g.math("SINE", g.math("ADD", g.math("MULTIPLY", edge, 1.35), g.math("MULTIPLY", tm, 0.9))), 0.93, 0.985, smooth=True), g.range(sy, foam + 16, foam + 2, smooth=True))
            col = g.mix(g.math("MAXIMUM", f, g.math("MULTIPLY", lines, 0.8)), col, (0.95, 0.98, 1.0))
        n = g.bump(h, 0.35, 0.12)
        g.out(materials._air(g, g.node("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": rough, "Specular IOR Level": spec, "Normal": n}).outputs[0]))
    V = np.array([[x[0], y[0], z], [x[1], y[0], z], [x[1], y[1], z], [x[0], y[1], z]], float)
    o = core.mesh_object(f"SET_{p.name}_{name}", V, np.array([[0, 1, 2, 3]]), p.coll, [m])
    p.movers.append(lambda fr, t: bake(m.node_tree, 'nodes["time"].outputs[0].default_value', fr, t))
    return o


def facade(lit=0.0):
    """Far houses: walls with rows of windows drawn by the shader, some of them lit."""
    m, g = material("W_facade")
    if g is None:
        return m
    geo = g.node("ShaderNodeNewGeometry")
    x, y, z = g.sep(geo.outputs["Position"])
    nx, ny, nz = g.sep(geo.outputs["Normal"])
    u = g.mixf(g.math("GREATER_THAN", g.math("ABSOLUTE", nx), 0.5), x, y)
    side = g.math("LESS_THAN", g.math("ABSOLUTE", nz), 0.5)
    U, W = g.math("MULTIPLY", u, 0.95), g.math("MULTIPLY", z, 0.72)
    fu, fw = g.math("FRACT", U), g.math("FRACT", W)
    box = lambda f, a, b: g.math("MULTIPLY", g.math("GREATER_THAN", f, a), g.math("LESS_THAN", f, b))
    win = g.math("MULTIPLY", g.math("MULTIPLY", box(fu, 0.24, 0.76), box(fw, 0.28, 0.80)), side)
    wn = g.node("ShaderNodeTexWhiteNoise", {"Vector": g.comb(g.math("FLOOR", U), g.math("FLOOR", W), g.math("FLOOR", g.math("ADD", g.math("MULTIPLY", nx, 3.0), g.math("MULTIPLY", ny, 7.0))))}, noise_dimensions="3D")
    r = g.sep(wn.outputs["Color"])
    on = g.math("LESS_THAN", r[0], g.attr("glow", "Fac"))
    c = g.attr("skin")
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": g.mix(win, c, (0.07, 0.13, 0.22)), "Roughness": g.mixf(win, 0.8, 0.12)})
    lamp = g.mix(r[1], (1.0, 0.62, 0.22), (1.0, 0.86, 0.55))
    lamp = g.mix(g.math("GREATER_THAN", r[2], 0.88), lamp, (0.35, 0.75, 1.0))
    e = g.node("ShaderNodeEmission", {"Color": lamp, "Strength": g.math("ADD", 0.7, g.math("MULTIPLY", r[2], 1.1))})
    g.out(materials._air(g, g.mixs(g.math("MULTIPLY", win, on), b, e)))
    return m


def towers(p, k, spots, lit=0.0, seed=0, cols=("#7d8aa3", "#a08a86", "#6d7f92", "#b39a7e", "#8a7a9a", "#5f7488"), z0=0.0):
    """Far city blocks. spots: (x, y, half width, half depth, height)."""
    g = np.random.default_rng(seed)
    for x, y, w, d, h in spots:
        c = cols[g.integers(len(cols))]
        k.block((x, y, z0 + h / 2), (w, d, h / 2), c, "facade", glow=lit * g.uniform(0.6, 1.3))
        if g.random() < 0.6:
            q = g.uniform(0.45, 0.75)
            k.block((x, y, z0 + h + 0.8), (w * q, d * q, 0.8 + g.random()), c, "facade", glow=lit)
        k.block((x, y, z0 + h + 0.12), (w * 1.03, d * 1.03, 0.14), dark(c, 0.75), "matte")
        if g.random() < 0.35:
            k.cyl((x, y, z0 + h), (x, y, z0 + h + g.uniform(2, 5)), 0.10, 0.04, "#59636f", "metal", 0.01, 8)


def shaft(p, a, b, r0, r1, colour="#ffe9b0", power=0.10):
    """A soft beam of light in the air from a on the ground up to b: a card that looks to the camera, with threads of light in it and dust drifting through (materials.beam)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L, n = float(np.linalg.norm(b - a)), 1 + sum(o.name.startswith(f"SET_{p.name}_shaft") for o in p.coll.objects)
    me = core.make_mesh(f"SET_{p.name}_shaft_{n}", np.array([(0, 0, 0), (0, 0, 0), (0, 0, L), (0, 0, L)], float), [np.array([[0, 1, 2, 3]])], smooth=False)
    core.set_attr(me, "card", np.array([(-1, 0, 0), (1, 0, 0), (1, 1, 0), (-1, 1, 0)], float), "FLOAT_VECTOR")
    core.set_attr(me, "half", np.array([r0, r0, r1, r1], float))
    me.materials.append(materials.beam())
    o = core.add(bpy.data.objects.new(me.name, me), p.coll)
    from mathutils import Matrix
    o.matrix_world = Matrix.LocRotScale(tuple(a), Matrix(between(a, b).tolist()), None)
    o.modifiers.new("Beam", "NODES").node_group = _beam_group()
    o["fx_col"] = [float(x) for x in C(colour) * power]
    o["fx_beam"] = [float(a[2]), float(max(r0, r1)), 1.7 * n]
    o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
    return o


def _beam_group():
    """Turns a beam about its own axis until it looks to the camera."""
    t = bpy.data.node_groups.get("SET_beam")
    if t:
        return t
    t = bpy.data.node_groups.new("SET_beam", "GeometryNodeTree")
    t.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    t.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    G = Graph(t)
    i = G.node("NodeGroupInput")
    a = lambda n, k="FLOAT": G.node("GeometryNodeInputNamedAttribute", {"Name": n}, data_type=k).outputs[0]
    cam = G.node("GeometryNodeObjectInfo", {"Object": G.node("GeometryNodeInputActiveCamera").outputs[0]}, transform_space="RELATIVE").outputs["Location"]
    pos = G.node("GeometryNodeInputPosition").outputs[0]
    mid = G.node("GeometryNodeAttributeStatistic", {"Geometry": i.outputs[0], "Attribute": pos}, data_type="FLOAT_VECTOR").outputs["Mean"]
    d = G.vmath("NORMALIZE", G.vmath("SUBTRACT", cam, mid))
    side = G.vmath("CROSS_PRODUCT", (0.0, 0.0, 1.0), d)
    p = G.vmath("ADD", pos, G.vmath("SCALE", G.vmath("NORMALIZE", side), scale=G.math("MULTIPLY", G.sep(a("card", "FLOAT_VECTOR"))[0], a("half"))))
    q = G.node("GeometryNodeSetPosition", {"Geometry": i.outputs[0], "Position": p}).outputs[0]
    q = G.node("GeometryNodeStoreNamedAttribute", {"Geometry": q, "Name": "thin", "Value": G.range(G.vmath("LENGTH", side), 0.12, 0.6, smooth=True)}, data_type="FLOAT", domain="POINT").outputs[0]
    G.node("NodeGroupOutput", {0: q})                                     # who looks along a beam sees nothing of it
    return t


def gaps(p, n=5, x=(-7.0, 7.0), y=(0.6, 10.6), step=0.45):
    """Where the sun finds its way between the leaves down to the ground: [(point, how wide)]. Nothing in the open, nothing in the deep shade."""
    from .effects import meets
    d = p.light["dir"]
    P = np.array([(a, b) for b in np.arange(y[0], y[1], step) for a in np.arange(x[0], x[1], step)])
    lit = np.array([meets((a, b, p.ground(a, b) + 0.08), d, 70.0) is None for a, b in P])
    if d[2] < 0.05 or not 0.02 < lit.mean() < 0.80:
        return []
    r = np.sqrt(((P[lit][:, None] - P[~lit][None]) ** 2).sum(-1)).min(1)                 # from every spot of sun to the next shade
    out = []
    for i in np.argsort(-np.minimum(r, 1.0) + 0.05 * np.abs(P[lit][:, 0]), kind="stable"):
        q = P[lit][i]
        if all(np.hypot(*(q - o[0][:2])) > 2.2 for o in out):
            out.append((np.array([*q, p.ground(*q)]), float(np.clip(r[i], 0.35, 0.95))))
        if len(out) == n:
            break
    return out


def motes(p, n, middle, box, size=(0.0026, 0.0150), wind=(0.025, 0.012, -0.012), swirl=0.26, glow=1.0, colour="#ffe8c2", seed=0, near=1.1):
    """Specks of dust that float in a box of air, slowly, each on a way of its own, and catch the light now and then."""
    q = np.random.default_rng(900 + seed)
    me = bpy.data.meshes.new(f"SET_{p.name}_motes_{seed}")
    me.vertices.add(n)
    for k, v, ty in (("u", q.random((n, 3)), "FLOAT_VECTOR"), ("ph", q.uniform(0, 6.283, (n, 3)), "FLOAT_VECTOR"), ("sp", q.uniform(0.7, 1.35, n), "FLOAT"), ("tw", q.uniform(0.5, 1.7, n), "FLOAT"),
                     ("size", size[0] + (size[1] - size[0]) * q.random(n) ** 3.2, "FLOAT")):
        core.set_attr(me, k, v, ty)
    o = core.add(bpy.data.objects.new(me.name, me), p.coll)
    o.location = [float(x) for x in middle]
    m = o.modifiers.new("Motes", "NODES")
    m.node_group = _mote_group()
    for k, v in (("Box", box), ("Wind", wind), ("Swirl", swirl), ("Glow", glow), ("Near", near)):
        core.set_input(m, k, v)
    o["fx_col"] = [float(x) for x in C(colour)]
    o.visible_shadow = o.visible_diffuse = o.visible_glossy = o.visible_transmission = False
    path = core.node_input(m, "Time")[2]
    p.movers.append(lambda fr, t: bake(o, path, fr, t))
    return o


def _mote_group():
    t = bpy.data.node_groups.get("SET_motes")
    if t:
        return t
    t = bpy.data.node_groups.new("SET_motes", "GeometryNodeTree")
    for n, ty, d in (("Geometry", "Geometry", None), ("Time", "Float", 0.0), ("Box", "Vector", (12, 10, 5)), ("Wind", "Vector", (0, 0, 0)), ("Swirl", "Float", 0.25), ("Glow", "Float", 1.0), ("Near", "Float", 1.1)):
        k = t.interface.new_socket(n, in_out="INPUT", socket_type="NodeSocket" + ty)
        if d is not None:
            k.default_value = d
    t.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    G = Graph(t)
    i = G.node("NodeGroupInput")
    a = lambda n, k="FLOAT": G.node("GeometryNodeInputNamedAttribute", {"Name": n}, data_type=k).outputs[0]
    I, tm, ph, sp = i.outputs, i.outputs["Time"], a("ph", "FLOAT_VECTOR"), a("sp")
    f = G.vmath("FRACTION", G.vmath("ADD", G.vmath("ADD", a("u", "FLOAT_VECTOR"), G.vmath("DIVIDE", G.vmath("SCALE", I["Wind"], scale=G.math("MULTIPLY", tm, sp)), I["Box"])), (500.0, 500.0, 500.0)))
    w = G.vmath("ADD", G.vmath("SCALE", (0.42, 0.31, 0.24), scale=G.math("MULTIPLY", tm, sp)), ph)
    turn = G.vmath("ADD", G.vmath("SINE", w), G.vmath("SCALE", G.vmath("SINE", G.vmath("ADD", G.vmath("SCALE", w, scale=2.7), G.vmath("SCALE", ph, scale=1.9))), scale=0.32))
    p = G.vmath("ADD", G.vmath("MULTIPLY", G.vmath("SUBTRACT", f, (0.5, 0.5, 0.5)), I["Box"]), G.vmath("MULTIPLY", G.vmath("SCALE", turn, scale=I["Swirl"]), (1.0, 1.0, 0.6)))
    e = G.sep(G.vmath("ABSOLUTE", G.vmath("SUBTRACT", f, (0.5, 0.5, 0.5))))
    edge = G.range(G.math("MAXIMUM", G.math("MAXIMUM", e[0], e[1]), e[2]), 0.495, 0.42, smooth=True)
    cam = G.node("GeometryNodeObjectInfo", {"Object": G.node("GeometryNodeInputActiveCamera").outputs[0]}, transform_space="RELATIVE").outputs
    far = G.vmath("LENGTH", G.vmath("SUBTRACT", p, cam["Location"]))
    r = G.math("MAXIMUM", a("size"), G.math("MULTIPLY", far, 0.00105))    # never smaller than a point of the picture, or it would flicker: fainter instead
    wink = G.math("POWER", G.math("ADD", 0.5, G.math("MULTIPLY", 0.5, G.math("SINE", G.math("ADD", G.math("MULTIPLY", tm, a("tw")), G.math("MULTIPLY", G.sep(ph)[2], 3.0))))), 5.0)
    k = G.math("MULTIPLY", G.math("MULTIPLY", G.math("ADD", 0.13, G.math("MULTIPLY", wink, 1.15)), G.math("DIVIDE", a("size"), r)), G.math("MULTIPLY", G.math("MULTIPLY", edge, I["Glow"]), G.range(far, G.math("MULTIPLY", I["Near"], 0.5), I["Near"], smooth=True)))
    pts = G.node("GeometryNodeMeshToPoints", {"Mesh": I["Geometry"], "Position": p}).outputs[0]
    pts = G.node("GeometryNodeStoreNamedAttribute", {"Geometry": pts, "Name": "glow", "Value": k}, data_type="FLOAT", domain="POINT").outputs[0]
    grid = G.node("GeometryNodeMeshGrid", {"Size X": 2.0, "Size Y": 2.0, "Vertices X": 2, "Vertices Y": 2}).outputs[0]
    grid = G.node("GeometryNodeStoreNamedAttribute", {"Geometry": grid, "Name": "card", "Value": G.node("GeometryNodeInputPosition").outputs[0]}, data_type="FLOAT_VECTOR", domain="POINT").outputs[0]
    ins = G.node("GeometryNodeInstanceOnPoints", {"Points": pts, "Instance": grid, "Rotation": cam["Rotation"], "Scale": r}).outputs[0]
    G.node("NodeGroupOutput", {0: G.node("GeometryNodeSetMaterial", {"Geometry": G.node("GeometryNodeRealizeInstances", {0: ins}).outputs[0], "Material": materials.mote()}).outputs[0]})
    return t


def mist(p, y, high, thick, x=(-16.0, 16.0), colour=None, grain=(0.22, 0.9), wind=0.10, seed=0, rags=0.0):
    """A bank of mist that lies on the ground across the picture at the depth y (or snow that blows along it): the far things stand in the haze, and it lifts with the height."""
    if colour is None:
        k = float(smoothstep(0.35, 1.0, p.light["dir"][1]))
        colour = np.array(lights.HAZE["cool"]) * (1 - k) + np.array(lights.HAZE["warm"]) * k
    X = np.linspace(x[0], x[1], 41)
    z = p.ground(X, np.full(41, float(y))) - 0.05
    V = np.concatenate([np.stack([X, np.full(41, float(y)), z], 1), np.stack([X, np.full(41, float(y)), z + high], 1)])
    n = np.arange(40)
    me = core.make_mesh(f"SET_{p.name}_mist_{seed}", V, [np.stack([n, n + 1, n + 42, n + 41], 1)], smooth=False)
    c = np.linspace(-1, 1, 41)
    core.set_attr(me, "card", np.stack([np.tile(c, 2), np.repeat([0.0, 1.0], 41), np.zeros(82)], 1), "FLOAT_VECTOR")
    me.materials.append(materials.mist())
    o = core.add(bpy.data.objects.new(me.name, me), p.coll)
    o["fx_col"], o["fx_mist"], o["fx_wind"] = [float(q) for q in C(colour)], [float(thick), *[float(q) for q in grain], float(seed)], float(wind)
    o["fx_rags"] = float(rags)
    o.visible_shadow = o.visible_diffuse = o.visible_glossy = False
    return o


# How much is in the air at which light: specks of dust, beams of sun, mist
AIR = dict(morning=(1.0, 1.0, 1.0), noon=(0.5, 0.6, 0.35), golden=(1.3, 1.2, 1.0), dusk=(0.6, 0.0, 1.0), night=(0.5, 0.0, 1.0), overcast=(0.2, 0.0, 1.2), storm=(0.0, 0.0, 1.0), dream=(1.3, 1.0, 1.0), neon=(0.35, 0.0, 0.8),
           space=(0.0, 0.0, 0.0), cave=(0.9, 0.0, 1.0), indoor=(1.2, 1.0, 0.0))
OPEN = {"meadow": 0.7, "park": 0.7, "village": 0.7, "beach": 0.35, "desert": 0.6, "city": 0.35, "rooftop": 0.35, "planet": 0.8, "garden": 1.0, "forest": 1.0, "snow": 0.5, "cave": 1.0}      # rooms are listed in air()


def air(p):
    """Fills a finished place with air: specks of dust in the light, beams where the sun gets through leaves or a window, mist among far things, snow that blows along the ground."""
    dust, sun, fog = AIR.get(p.mood, (0.5, 0.0, 0.5))
    d, power = p.light["dir"], 0.030 * p.light["strength"]
    tint = p.light["colour"]
    if p.name in ("kitchen", "room", "lab", "ship"):
        wide, deep, tall = {"kitchen": (18, 13, 6.5), "room": (9.6, 6.2, 3.8), "lab": (11, 8, 4.0), "ship": (9, 7, 3.6)}[p.name]
        n = dust * {"lab": 0.6, "ship": 0.5}.get(p.name, 1.0) or (0.5 if p.name in ("lab", "ship") else 0.0)
        if n:
            motes(p, int(420 * n), (0, deep / 2 - 3.0, tall / 2 + 0.1), (wide, deep, tall))
        if sun and p.name == "kitchen":                                   # the window it comes through is behind the camera
            for i, (x, y, r) in enumerate(((-1.9, 1.7, 0.62), (0.1, 2.5, 0.62), (2.1, 3.3, 0.62))):
                a = np.array([x, y, p.ground(x, y)])
                shaft(p, a, a + d * 13.0, r, r * 0.92, tint, power * 0.62 * sun)
                motes(p, int(70 * dust), a + d * 3.4, (2.6, 1.6, 3.6), glow=1.6, seed=1 + i)
        if sun and p.name == "room" and d[1] > 0.1:                       # the four panes of the window
            for i, (x, z) in enumerate(((-0.45, 1.72), (0.75, 1.72), (-0.45, 2.62), (0.75, 2.62))):
                b = np.array([x, 3.85, z])
                a = b - d * (z / d[2])
                shaft(p, a, b + d * 0.6, 0.46, 0.46, tint, power * 1.6 * sun)
            motes(p, int(150 * dust), (0.9, 1.7, 1.0), (3.4, 3.6, 2.0), glow=1.5, seed=1)
        return
    n = dust * OPEN.get(p.name, 0.0)
    if n:
        motes(p, int(430 * n), (0, 2.2, 2.4), (20, 15, 5.0), glow=0.8 if p.name in ("beach", "city", "rooftop", "desert") else 1.0)
    if sun and p.name in ("forest", "garden", "park", "cave"):
        for q, r in gaps(p, 6 if p.name == "forest" else 4):
            shaft(p, q, q + d * 11.0, r * 1.15, r * 0.85, tint, power * sun)
    rows = {"forest": ((5.2, 1.3, 0.22), (8.5, 2.0, 0.32), (13.0, 3.2, 0.42)), "garden": ((7.0, 1.4, 0.20), (11.0, 2.4, 0.32)), "meadow": ((11.0, 1.3, 0.22), (19.0, 2.4, 0.34)), "park": ((9.0, 1.3, 0.20), (15.0, 2.2, 0.32)),
            "village": ((10.0, 1.4, 0.22), (17.0, 2.4, 0.32)), "cave": ((3.6, 1.0, 0.25), (6.5, 1.6, 0.32)), "planet": ((8.0, 1.4, 0.24), (14.0, 2.4, 0.32)), "snow": ((10.0, 1.8, 0.35), (18.0, 3.2, 0.45))}.get(p.name, ())
    for i, (y, high, k) in enumerate(rows if fog else ()):
        mist(p, y, high, min(0.6, k * fog), x=(-14.0 - y, 14.0 + y), seed=i)
    if p.name == "snow":                                                  # snow as fine as flour that the wind drives along the ground, and glitter in the air above it
        n = materials.daylight().nodes
        L = [np.array([q.default_value for q in n[k].inputs]) for k in ("sun", "top", "side")]
        blue, eye = np.array([0.70, 0.90, 1.18]), np.array([0.21, 0.72, 0.07])
        lying = L[0] * max(d[2], 0.0) + L[1]                              # the snow on the ground in this light. In the air it has more of the sky and less of the sun, or it would look like dust
        white = blue * (0.45 * L[0] * max(d[2], 0.0) + L[1] + 0.35 * L[2])
        white *= 2.5 * float(lying @ eye) / max(float(white @ eye), 1e-6)      # thin as it is, it has to be white against a dark tree
        for i, (y, high, k) in enumerate(((-1.7, 0.20, 0.17), (-0.5, 0.22, 0.18), (0.8, 0.25, 0.20), (2.3, 0.29, 0.21), (4.2, 0.35, 0.23), (6.8, 0.42, 0.24))):
            mist(p, y, high, k * (2.0 if p.mood == "storm" else 1.0), x=(-13.0, 13.0), colour=white, grain=(0.7, 8.0), wind=1.15 + 0.13 * i, seed=10 + i, rags=1.0)
        motes(p, 330, (0, 1.6, 0.75), (18, 11, 1.5), size=(0.0030, 0.0075), wind=(0.95, 0.05, -0.05), swirl=0.10, glow=1.3, colour="#ffffff", seed=5)


def moon(p, loc, r, col="#ffd9c0", col2="#c98aa8", ring=None, seed=0, glow=0.35, bands=0.0):
    """A moon or a planet hanging in the sky (its own soft light, no haze)."""
    k = Kit()

    def paint(V):
        n = fbm(V / r, 1.7, 5, seed=seed)
        if bands:
            n = np.sin(V[:, 2] / r * bands + n * 2.2) * 0.8 + 0.3 * n
        cr = np.zeros(len(V))
        g = np.random.default_rng(seed)
        if not bands:
            for q in unit(g.normal(size=(26, 3))):
                d = np.linalg.norm(V / r - q, axis=1) / g.uniform(0.10, 0.34)
                cr = np.maximum(cr, smoothstep(1.0, 0.85, d) * 0.55 - 0.9 * np.exp(-((d - 1.0) / 0.12) ** 2) * 0.35)
        q = np.clip(0.5 + 0.9 * n + cr * 0.6, 0, 1)[:, None]
        return C(col2) * q + C(col) * (1 - q)
    k.ball((0, 0, 0), r, paint, "planet", nu=140, nv=90, R=(18, 14, 0), glow=glow)
    if ring:
        a = np.linspace(1.35, 2.1, 9)
        for i in range(8):
            if i in (3,):
                continue
            c = C(ring) * (0.7 + 0.5 * np.sin(i * 2.4) ** 2)
            k.lathe([(a[i] * r, 0), (a[i + 1] * r, 0)], c, "planet", sides=90, R=(18, 14, 0), glow=glow)
            k.lathe([(a[i + 1] * r, -0.001), (a[i] * r, -0.001)], c, "planet", sides=90, R=(18, 14, 0), glow=glow)
    o = k.build(f"SET_{p.name}_moon", p.coll)
    o.location = loc
    o.visible_shadow = False
    return o


def _extra_stuff():
    """Surfaces only places need: planets, far houses."""
    m, g = material("W_planet")
    if g is not None:
        c = g.attr("skin")
        b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": 0.9, "Specular IOR Level": 0.1, "Emission Color": c, "Emission Strength": g.math("MULTIPLY", g.attr("glow", "Fac"), 1.0)})
        g.out(b)
    m, g = material("W_backdrop")
    if g is not None:
        g.out(g.node("ShaderNodeBsdfPrincipled", {"Base Color": g.attr("skin"), "Roughness": 0.95, "Specular IOR Level": 0.05}).outputs[0])
    facade()


# ================================================================ the places

@place("garden", "a garden seen by bugs: grass like trees, daisies, clover, toadstools, dew", "morning")
def _garden(p, pot=True, **o):
    g = p.rng
    p.sound, p.wind, p.view = "garden", 0.55, (-60, 60)

    def H(x, y):
        q = np.stack([x, y], -1)
        h = calm(p, 1.1 * fbm(q, 0.11, 3, seed=2) + 0.35 * fbm(q, 0.5, 3, seed=5), x, y, 0.3, 5.0, 0.05)
        return h + 0.028 * noise3(q, 2.3, 7) + 1.6 * smoothstep(12, 34, np.hypot(x, y - 4))
    p.setup_light()

    def soil(x, y, z, s):
        n = fbm(np.stack([x, y], -1), 0.55, 4, seed=9)
        k = smoothstep(-0.10, 0.22, n + 0.25 * smoothstep(1.0, 6.0, outside(p, x, y)))[:, None]
        return C("#8a6238") * (1 - k) + C("#5f9132") * k
    terrain(p, H, soil, floor("soil", 0.93, 0.85, 3.2, 0.055, 0.30, 0.18, clods=(0.24, 1.0), grains=(0.020, 0.55)))
    k = p.kit("grass")
    kinds = grass_kinds("#2c6b22", "#a4d84a", 0.060, (0.22, 0.42, 0.7, 1.0), 13)
    back = spread(p, 430, (-17, 17), (3.0, 17), 0.50, lambda x, y: noise3(np.stack([x, y], -1), 0.4, 3) > -0.45, 1)
    plant(p, k, kinds, back, lambda r, n: r.uniform(2.6, 6.6, n), 1, 10, wide=1.9)
    side = spread(p, 120, (-13, 13), (-9, 3.4), 0.62, lambda x, y: (np.abs(x) > 5.0) & ~sight(p, x, y), 2)
    plant(p, k, kinds, side, lambda r, n: r.uniform(1.6, 5.4, n), 2, 12, wide=1.8)
    low = spread(p, 420, (-9, 9), (-4, 9), 0.24, lambda x, y: (outside(p, x, y) < 3.4) & (noise3(np.stack([x, y], -1), 0.7, 5) > -0.1), 3)
    plant(p, k, grass_kinds("#3a7d2a", "#b6e35a", 0.10), low, lambda r, n: r.uniform(0.25, 1.0, n), 3, 14, wide=0.9)
    f = p.kit("flowers")
    daisy = flower_kinds(["#ffffff", "#ffffff", "#ffd7ea"], 15, 1.0, 0.21)
    for x, y, h in ((-4.9, 3.9, 4.1), (-3.4, 5.6, 5.4), (3.7, 4.6, 4.6), (5.6, 3.6, 3.4), (1.3, 7.2, 5.8), (-7.6, 5.4, 5.0), (8.2, 6.4, 5.8), (-1.1, 8.8, 6.6), (-6.4, -1.4, 2.7), (6.6, -0.8, 3.0)):
        plant(p, f, daisy, np.array([[x, y]]), h, int(abs(x * 10)), 5)
    bells = flower_kinds(["#ff5b7f", "#7d6bff", "#ffb02e"], 6, 1.0, 0.17, "#fff2a8")
    plant(p, f, bells, spread(p, 22, (-11, 11), (3.2, 10), 1.1, None, 4), lambda r, n: r.uniform(1.6, 3.6, n), 5, 7)
    cl = Kit()                                                            # clover
    V, fc = core.sweep(curve([(0, 0, 0), (0.05, 0, 0.5), (0, 0, 1.0)], 7), np.full(7, 0.018), 7)
    cl.put(V, fc, "#4f8f3a", "soft", bend=np.concatenate([np.repeat(np.linspace(0, 1, 7), 7), [0, 1]]) ** 1.6)
    for a in range(3):
        O = np.concatenate([[(0, 0)], np.stack([0.30 * np.sin(np.linspace(-0.95, 0.95, 15)) * (1 + 0.10 * np.cos(np.linspace(-0.95, 0.95, 15) * 3.3)), 0.34 * np.cos(np.linspace(-0.95, 0.95, 15) * 1.0) * (1 - 0.16 * np.exp(-(np.linspace(-0.95, 0.95, 15) / 0.14) ** 2))], 1)])[::-1]
        M = euler(-14, 0, 120 * a + 20)
        cl.slab(O, -0.006, 0.006, lambda V: C("#357a2e") + (C("#8fce5a") - C("#357a2e")) * (np.exp(-((np.hypot(V[:, 0], V[:, 1]) - 0.17) / 0.045) ** 2) * 0.8 + 0.25)[:, None], "leaf", 0.004, "xy", at=(0, 0, 1.0), R=M, bend=1.0)
    cp = spread(p, 70, (-10, 10), (-5, 8), 0.55, lambda x, y: (outside(p, x, y) < 5.0) & (np.abs(x) > 3.2), 6)
    open_ = sight(p, cp[:, 0], cp[:, 1])
    plant(p, f, [cl], cp[~open_], lambda r, n: r.uniform(0.7, 1.7, n), 6, 8)
    plant(p, f, [cl], cp[open_][::2], lambda r, n: r.uniform(0.22, 0.42, n), 6, 8)
    m = p.kit("things")
    for x, y, h, c, s_ in ((-5.6, 1.7, 2.2, "#e8402f", 1), (-6.5, 0.9, 1.3, "#e8402f", 2), (5.3, 2.7, 1.7, "#f08a24", 3), (4.7, 3.4, 0.95, "#f08a24", 4), (7.6, 1.2, 2.6, "#e8402f", 5)):
        q = Kit()
        k_mushroom(q, h, c, seed=s_)
        m.join(q, (x, y, p.ground(x, y) - 0.05), (3 * np.sin(s_ * 3), 3 * np.cos(s_ * 5), 40 * s_))
    peb = spread(p, 46, (-10, 10), (-5.5, 8), 0.55, lambda x, y: outside(p, x, y) < 5.5, 7)
    stones(p, m, peb, lambda r, n: 0.10 + 0.55 * r.random(n) ** 2.6, 7, ("#a8a29a", "#8f979f", "#c4b49a", "#7c848e"))
    grit = np.stack([g.uniform(-5, 5, 90), g.uniform(-4, 4, 90)], 1)
    stones(p, m, grit, lambda r, n: r.uniform(0.02, 0.055, n), 8, ("#b9ad98", "#8d8478", "#6e5a42"))
    for x, y, a, c, s_ in ((-2.9, 3.35, 35, "#d9782a", 2.3), (3.2, -2.9, 200, "#c9a03a", 1.5)):  # fallen leaves
        q = Kit()
        V, Q, t = blade(1.0, 0.31, 0.35, 26, 0.18, 1.2, 0.30, 0.26)
        V[:, 1] += 0.030 * noise3(V, 5.0, s_) * (0.3 + t)                 # dry leaves curl
        rib = (np.abs(np.repeat([-1, -0.5, 0, 0.5, 1], 26)) < 0.1)[:, None]
        q.put(V @ euler(82, 0, 0).T, Q, np.where(rib, pale(c, 0.3), C(c) * (0.75 + 0.4 * t[:, None])), "dryleaf")
        m.join(q, (x, y, p.ground(x, y) + 0.10), (0, 6, a), s_)
    if pot:                                                              # a flower pot, tall as a house
        x, y, r = 9.6, 11.0, 3.4
        m.lathe([(0, 0), (r * 0.70, 0), (r * 0.74, 0.1), (r * 0.98, r * 1.45), (r * 1.10, r * 1.46), (r * 1.13, r * 1.52), (r * 1.13, r * 1.78), (r * 1.08, r * 1.84), (r * 0.98, r * 1.82), (r * 0.96, r * 1.60), (0, r * 1.60)], "#c96a3c", "clay", at=(x, y, p.ground(x, y) - 0.4), sides=72, glow=0.16)
        plant(p, f, flower_kinds(["#ff4f6d", "#ff8fb0"], 9, 1.0, 0.24), np.array([[x - 1.2, y - 0.6], [x + 0.6, y - 1.0], [x + 1.6, y + 0.4], [x - 0.3, y + 0.6]]), 0.01, 9)
        for i, (dx, dy) in enumerate(((-1.4, -0.8), (0.5, -1.3), (1.7, -0.2), (-0.2, 0.4))):
            q = flower_kinds([["#ff4f6d", "#ff8fb0", "#ffd23f", "#ff4f6d"][i]], 9, 1.0, 0.24)[0]
            f.stamp(q, [(x + dx, y + dy, r * 1.55)], (upright(1, g, np.array([3.4 + 0.6 * i % 1.3]), 9)), None, np.array([i * 1.0]), np.array([3.0]))
    d = p.kit("dew")                                                      # drops of dew on the ground plants
    for q in cp[:40]:
        s_ = g.uniform(0.022, 0.055)
        d.ball((q[0] + g.uniform(-0.2, 0.2), q[1] + g.uniform(-0.2, 0.2), p.ground(*q) + s_ * 0.9), s_, (0.93, 0.98, 1.0), "glass", nu=14, nv=9)
    far = p.kit("far")
    for i in range(16):                                                   # soft bushes far behind
        a = np.radians(-80 + 160 * i / 15)
        r = g.uniform(24, 34)
        far.ball((np.sin(a) * r, np.cos(a) * r + 2, g.uniform(1, 4)), np.array([6.5, 4, 6.5]) * g.uniform(0.7, 1.3), tuple(C(["#4f9a3a", "#6fb045", "#3c8238"][i % 3])), "matte", nu=22, nv=12)
    p.spots |= {"mushroom": (-4.4, 1.4, 40.0), "grass": (3.6, 2.4, -20.0)}
    p.seats = {"stone": (2.6, 1.9, p.ground(2.6, 1.9) + 0.36, -15.0)}
    m.sdf(boulder_shape(0.52, 77, 0.06, 0.62), 0.045, "#b3aca2", "stone", at=(2.6, 1.9, p.ground(2.6, 1.9) + 0.08))
    p.view = (-60, 60)
    puffs(p, 6, 8, (100, 140), (38, 72), (14, 24))


WALLS = ("#d8694a", "#f0c98a", "#5fa3a8", "#e8e0d0", "#8a6fae", "#e79a52", "#6f8fc4", "#c8b48e")


def house_front(p, k, x, y, w, h, side, lit, seed, shop=None):
    """A town house whose front looks along `side` (0 = to -Y, 1 = to +X, -1 = to -X). w: width of the front."""
    g = np.random.default_rng(seed)
    c = WALLS[seed % len(WALLS)]
    q = Kit()                                                             # built facing -Y with the front at y = 0
    q.block((0, 3.0, h / 2 + 1.5), (w / 2, 3.0, h / 2 - 1.5), c, "brick", glow=1.0)
    q.block((0, 3.6, 1.5), (w / 2, 2.4, 1.5), dark(c, 0.8), "matte", glow=1.0)
    trim = pale(c, 0.55)
    n = max(2, int(w / 1.35))
    fl = int((h - 3.2) / 1.9)
    for f in range(fl):
        z = 3.2 + 0.95 + f * 1.9
        for i in range(n):
            X = -w / 2 + w * (i + 0.5) / n
            on = lit and g.random() < 0.62
            q.block((X, -0.02, z), (0.40, 0.05, 0.60), trim, "matte")
            warm = ["#ffc46a", "#ffdf9a", "#ff9f5a"][g.integers(3)]
            much = g.uniform(1.6, 3.0)
            q.block((X, -0.045, z), (0.33, 0.05, 0.53), fade(dark(warm, 0.45), warm, -0.5, 0.35) if on else "#4a6684", "glow" if on else "pane", glow=much if on else 1.0)
            v = (seed * 7 + f * 5 + i * 3) % 11                            # curtains and blinds behind the panes
            if v < 5 and not on:
                for sd in (1, -1):
                    q.block((X + sd * 0.25, -0.0465, z), (0.075, 0.05, 0.52), dark(["#e8e0d0", "#c9a88a", "#9db4c4"][v % 3], 0.42), "cloth", glow=1.5)
            elif v == 5 and not on:
                q.block((X, -0.0465, z + 0.25), (0.32, 0.05, 0.27), dark("#e6dcc4", 0.45), "cloth", glow=1.5)
            q.block((X, -0.075, z), (0.33, 0.03, 0.022), trim, "matte")
            q.block((X, -0.075, z), (0.020, 0.03, 0.53), trim, "matte")
            q.box((X, -0.10, z - 0.64), (0.47, 0.12, 0.05), trim, "matte", 0.02, segs=1)
            if g.random() < 0.22:
                q.box((X, -0.26, z - 0.50), (0.40, 0.14, 0.10), "#a65b34", "clay", 0.02, segs=1)
                for j in range(5):
                    q.ball((X - 0.32 + 0.16 * j, -0.26, z - 0.36), 0.10, ["#ff5d8f", "#ffd23f", "#58a63f"][(j + seed) % 3], "matte", nu=8, nv=6)
        q.block((0, -0.03, 3.2 + f * 1.9), (w / 2, 0.06, 0.05), trim, "matte")
    q.box((0, 0.0, h + 0.05), (w / 2 + 0.10, 0.22, 0.16), trim, "matte", 0.05, segs=1)
    s = shop or [("PIZZA", "#e8402f"), ("BOOKS", "#2f7fb8"), ("TOYS", "#ff9f1c"), ("CAFE", "#7a4a2a"), ("ARCADE", "#7a3bd0"), ("DONUTS", "#ff6fa8"), ("COMICS", "#1f9d8a"), ("MUSIC", "#c4314b")][seed % 8]
    wood, x0, x1 = dark(c, 0.50), -w * 0.41, w * 0.15                      # a shop window one can look into: x0 to x1, 0.5 to 2.2 high
    for u0, u1, z0, z1 in ((-w / 2, x0, 0, 3.0), (x1, w / 2, 0, 3.0), (x0, x1, 0, 0.50), (x0, x1, 2.20, 3.0)):
        q.block(((u0 + u1) / 2, 0.05, (z0 + z1) / 2), ((u1 - u0) / 2, 0.10, (z1 - z0) / 2), wood, "matte", glow=1.0)
    mid, half = (x0 + x1) / 2, (x1 - x0) / 2
    back = C(pale(s[1], 0.62))
    back = back * 0.5 + C("#ffc987") * 0.5 if lit else back                # in the evening warm lamps burn in the shops
    q.block((mid, 1.17, 1.35), (half + 0.1, 0.02, 0.9), fade(dark(back, 0.62), back, -0.8, 0.8), "glow", glow=2.0 if lit else 0.55)
    q.block((mid, 0.60, 0.47), (half, 0.56, 0.03), "#b08050", "plank", glow=1.0)
    for sd, X in ((1, x0 - 0.01), (-1, x1 + 0.01)):
        q.block((X, 0.60, 1.35), (0.02, 0.56, 0.9), fade(dark(back, 0.40), dark(back, 0.80), -0.8, 0.8) if lit else dark(back, 0.75), "glow" if lit else "matte", glow=1.6 if lit else 1.0)
    shelf = (0.50, 1.22)
    q.block((mid, 0.95, 1.20), (half * 0.96, 0.20, 0.02), "#b08050", "plank", glow=1.0)
    for n_, z in enumerate(shelf):                                       # goods
        X = x0 + 0.16
        while X < x1 - 0.12:
            v, tone = g.integers(4), ["#e8584d", "#f2c04a", "#58b89a", "#5b8cdf", "#f4ece0", "#b56a3a"][g.integers(6)]
            hh, Y = g.uniform(0.14, 0.34), 0.93 if n_ else g.uniform(0.35, 0.80)
            if v == 0:
                q.ball((X, Y, z + 0.12), 0.12, tone, "gloss", nu=14, nv=9)
            elif v == 1:
                q.box((X, Y, z + hh / 2), (0.10, 0.08, hh / 2), tone, "carton", 0.012, segs=1)
            elif v == 2:
                q.lathe([(0, 0), (0.075, 0), (0.085, 0.02), (0.085, hh * 0.7), (0.05, hh * 0.85), (0.05, hh), (0, hh)], tone, "ceramic", at=(X, Y, z), sides=14)
            else:
                q.box((X, Y, z + hh * 0.6), (0.035, 0.11, hh * 0.6), tone, "cloth", 0.008, segs=1)
            X += g.uniform(0.20, 0.34)
    q.block((mid, -0.02, 1.35), (half, 0.004, 0.85), (0.93, 0.97, 0.96), "glass")
    for X in (x0, mid, x1):
        q.block((X, -0.07, 1.35), (0.04, 0.06, 0.88), trim, "matte")
    for z in (0.47, 2.22):
        q.block((mid, -0.08, z), (half + 0.05, 0.08, 0.06), trim, "matte")
    q.box((w * 0.32, -0.10, 1.06), (0.44, 0.06, 1.05), s[1], "paint", 0.04, segs=1)
    q.block((w * 0.32, -0.17, 1.45), (0.30, 0.02, 0.45), "#ffe2a8" if lit else "#4a6684", "glow" if lit else "pane", glow=1.6 if lit else 1.0)
    q.ball((w * 0.32 - 0.32, -0.21, 1.02), 0.05, GOLD, "metal", nu=10, nv=7)
    m = int(w / 0.42)                                                    # striped awning
    for i in range(m):
        X = -w / 2 + 0.15 + (w - 0.3) * (i + 0.5) / m
        q.box((X, -0.55, 2.52), ((w - 0.3) / m / 2, 0.52, 0.025), s[1] if i % 2 else "#fff6e6", "cloth", 0.01, R=(24, 0, 0), segs=1)
        q.cyl((X, -1.035, 2.26), (X, -1.035, 2.20), (w - 0.3) / m / 2, (w - 0.3) / m / 2, s[1] if i % 2 else "#fff6e6", "cloth", 0.005, 10)
    q.box((0, -0.12, 2.98), (min(w * 0.42, 0.24 * len(s[0]) + 0.3), 0.09, 0.27), dark(s[1], 0.8), "paint", 0.06, segs=1)
    letters(q, s[0], 0.46, "#fff3d0", "glow" if lit else "paint", at=(0, -0.23, 2.98), depth=0.02, fit=(w * 0.74, 0.36), glow=3.4)
    R = {0: 0, 1: 90, -1: -90}[side]
    k.join(q, (x, y, 0.14), (0, 0, R))


@place("city", "a street between shops and tall houses, by day or with lit windows at night", "morning")
def _city(p, cars=True, **o):
    g = p.rng
    p.surface, p.sound = "street", "city" if not p.lit else "night"
    p.stage = dict(x=(-4.0, 4.0), y=(-2.4, 3.0))
    if p.mood == "golden":
        p.sky = dict(el=20, fill=0.5) | p.sky
    p.setup_light(azimuth={"golden": 162, "morning": -156, "noon": 160, "dusk": -20}.get(p.mood), fog=2.4)

    def H(x, y):
        return 0.14 * smoothstep(4.86, 4.90, np.abs(x))
    m = floor("asphalt", 0.82 if not p.lit else 0.50, 0.55, 1.6, 0.012, 0.24, 0.35, wet=0.72 if p.lit else 0.0, grains=(0.020, 0.75), cracks=(1.7, 0.012))
    m.name = "W_asphalt"
    p.H = H
    k = p.kit("street")
    k.block((0, 30, -0.5), (4.88, 62, 0.5), "#585a60", "asphalt")
    for sd in (1, -1):
        for i in range(62):
            k.box((sd * 5.02, -31 + 2 * i, 0.02), (0.14, 0.992, 0.12), tuple(C("#b4b6b6") * g.uniform(0.88, 1.06)), "concrete", 0.03, segs=1, glow=1.6)
        n = 46
        for i in range(n):
            y = -12 + i * 1.6
            for j in range(2):
                k.block((sd * (5.60 + 0.92 * j), y, 0.07), (0.445, 0.785, 0.07), tuple(C("#a6a7a4") * g.uniform(0.84, 1.06)), "concrete", glow=1.6)
        for y in np.arange(-10, 60, 1.7):
            if (y < -3 or y > 4.2) and sd > 0:
                k.block((0, y, 0.004), (0.055, 0.42, 0.004), "#e6dcb4", "worn", glow=1.6)
    for i in range(9):                                                   # crossing behind the stage
        k.block((-4.0 + i * 1.0, 4.3, 0.005), (0.28, 0.72, 0.005), "#dedcd4", "worn", glow=1.6)
    k.cyl((-1.9, 1.4, 0.0), (-1.9, 1.4, 0.006), 0.42, 0.42, lambda V: C("#343944") * (0.8 + 0.35 * (np.abs(np.sin(V[:, 0] * 26) * np.sin(V[:, 1] * 26)) > 0.35))[:, None], "metal", 0.002, 40)
    b = p.kit("houses")
    for sd in (1, -1):
        y = -4.4
        i = 0
        while y < 40:
            w = [4.4, 5.2, 3.8, 5.8, 4.8][(i + (sd > 0) * 2) % 5]
            h = [9.0, 12.8, 7.1, 10.9, 14.7, 9.0][(i * 2 + (sd > 0)) % 6]
            house_front(p, b, sd * 7.4, y + w / 2, w, h, -sd, p.lit, i * 2 + (sd > 0) + p.seed)
            y += w + 0.06
            i += 1
    t = p.kit("things")
    for sd, ys in ((1, (3.6, 13.0, 23.0)), (-1, (-1.2, 8.4, 18.0))):
        for y in ys:
            q = Kit()
            PROPS["lamp_post"][0](q, "#2f3f4d", h=3.9, on=p.lit)
            t.join(q, (sd * 5.35, y, 0.14), (0, 0, -90 * sd))
            if p.lit and y < 14:
                p.lamp((sd * 4.85, y, 3.7), 230, "#ffc57a", 0.18)
    for sd, y, s_ in ((-1, 5.2, 0), (1, 8.6, 1), (-1, 14.0, 2), (1, 18.6, 3)):
        q = Kit()
        k_tree(q, 4.6, s_, "#2f7a34", "#93cf4a", leaf=0.20, dense=0.75)
        t.join(q, (sd * 5.75, y, 0.10))
        t.box((sd * 5.75, y, 0.17), (0.42, 0.42, 0.05), "#5a4030", "earth", 0.03, segs=1, glow=1.4)
    for name, x, y, a in (("hydrant", 5.45, 1.5, 90), ("trash_can", -5.55, 2.9, 0), ("trash_can", 5.7, 6.6, 20), ("bench", -6.1, 0.9, 90)):
        q = Kit()
        PROPS[name][0](q, PROPS[name][1])
        t.join(q, (x, y, 0.14), (0, 0, a), 1.25 if name != "hydrant" else 1.15)
    q = Kit()
    q.box((0, 0, 0.62), (0.24, 0.22, 0.42), "#2f66c4", "paint", 0.10)
    q.cyl((0, 0, 0), (0, 0, 0.24), 0.05, 0.05, "#2b3440", "paint")
    q.box((0, -0.225, 0.80), (0.15, 0.01, 0.022), INK, "matte", 0.004)
    t.join(q, (5.5, -1.3, 0.14), (0, 0, -90))
    if cars:
        for x, y, c, kd, tn in ((3.75, 8.2, "#ffc531", "car", 0), (-3.75, 11.0, "#38a3d8", "van", 180), (3.75, 14.6, "#e9e4da", "car", 0), (-3.75, 17.5, "#e2483a", "car", 180), (3.75, 21.5, "#58b368", "van", 0)):
            q = Kit()
            k_car(q, c, kd, lights=p.lit)
            t.join(q, (x, y, 0), (0, 0, tn))
    for x, y in ((5.3, 4.6), (-5.3, 4.4)):                               # traffic lights
        t.cyl((x, y, 0.14), (x, y, 3.4), 0.06, 0.05, "#2f3a46", "paint", 0.01, 12)
        t.box((x, y - 0.12, 3.05), (0.14, 0.11, 0.38), "#23303c", "paint", 0.05)
        for i, c in enumerate(("#ff3b30", "#ffc02e", "#34e36b")):
            t.ball((x, y - 0.225, 3.30 - 0.25 * i), (0.085, 0.03, 0.085), c, "glow" if i == (0 if x > 0 else 2) else "gloss", nu=14, nv=8, glow=5)
    if p.lit:
        p.key(640, "#c2d2ff")
    far = p.kit("far")
    sp = []
    for i in range(26):
        sp.append((g.uniform(-34, 34), g.uniform(48, 78), g.uniform(2.4, 4.8), 3.0, g.uniform(14, 44) * (1.25 - abs(i - 13) / 26)))
    sp = [(x, y, w, d, h * (0.30 + 0.70 * smoothstep(3, 20, abs(x)))) for x, y, w, d, h in sp]
    towers(p, far, sp, 0.50 if p.lit else 0.0, 3)
    k.block((0, 95, -0.55), (90, 50, 0.5), "#6b7078", "matte")
    for sd in (1, -1):
        k.block((sd * 30, 30, -0.45), (22.6, 62, 0.5), "#9a9c9c", "matte")
    if not p.lit:
        puffs(p, 7, 1, (90, 130), (30, 60), (12, 20))
    p.spots |= {"door": (5.6, -0.6, -90.0), "crossing": (0, 3.0, 0.0), "sidewalk_left": (-5.8, 1.6, 60.0), "sidewalk_right": (5.8, 0.4, -60.0)}
    p.seats = {"bench": (-6.02, 0.9, 0.14 + 0.45, 90.0)}
    p.view = (-42, 42)


@place("planet", "an alien world: twisted rocks, glowing plants, crystals, two moons", "alien")
def _planet(p, ground="#b0568f", **o):
    g = p.rng
    if p.mood == "alien":
        p.mood = "dream"
        p.sky = dict(el=26, az=-136, sun=5.0, tint="#ffd2a4", zenith="#1c1250", mid="#5a3aa8", horizon="#ff9a8a", below="#5a2c66", clouds=0.35, stars=0.9, cloud_tint="#ff9fb8", cloud_shade="#5a3a9a", air=1.0, fill=0.6,
                     fog=("#8a5ac0", "#ff9f94", 9, 62, 0.84)) | p.sky
    p.surface, p.sound, p.view = "sand", "space", (-60, 60)
    p.setup_light()
    craters = [(-7.5, 7.0, 2.4), (9.5, 9.0, 3.2), (3.5, 14, 3.0), (-15, 15, 4.5), (-9, -4, 1.6), (9, -3, 1.4)]

    def H(x, y):
        q = np.stack([x, y], -1)
        h = calm(p, 1.3 * fbm(q, 0.085, 3, seed=4) + 0.4 * fbm(q, 0.33, 3, seed=8), x, y, 0.4, 6.0, 0.05)
        h = h + 0.045 * np.sin(x * 2.6 + y * 0.9 + 2.5 * noise3(q, 0.35, 2)) * (0.35 + 0.65 * smoothstep(0, 5, outside(p, x, y))) + 2.6 * smoothstep(20, 60, np.hypot(x, y))
        for cx, cy, r in craters:
            d = np.hypot(x - cx, y - cy) / r
            h = h - 0.30 * r * np.clip(1 - d ** 2, 0, None) + 0.17 * r * np.exp(-((d - 1.05) / 0.22) ** 2)
        return h

    def col(x, y, z, s):
        n = fbm(np.stack([x, y], -1), 0.22, 4, seed=6)
        k = np.clip(0.5 + 1.3 * n + 0.2 * z, 0, 1)[:, None]
        return C(dark(ground, 0.55)) * (1 - k) + C(pale(ground, 0.12)) * k
    terrain(p, H, col, floor("alien", 0.85, 0.5, 2.2, 0.05, 0.30))
    r = p.kit("rocks")

    def spire(h, w, seed, c):
        q = np.random.default_rng(seed)
        P = curve([(0, 0, -0.6), (q.uniform(-0.2, 0.2) * w, 0, 0.3 * h), (q.uniform(-0.6, 0.6) * w, q.uniform(-0.3, 0.3) * w, 0.7 * h), (q.uniform(-1.1, 1.1) * w, 0, h)], 15)
        rr = w * np.interp(np.linspace(0, 1, 15), [0, 0.2, 0.5, 0.8, 1], [1.15, 0.80, 0.52, 0.42, 0.16])
        s = None
        for a, b, ra, rb in zip(P[:-1], P[1:], rr[:-1], rr[1:]):
            z = round_cone(a, b, ra, rb)
            s = z if s is None else s.join(z, 0.12 * w)
        return s.bump(lambda V: np.sin(V[:, 2] * 7.5 / w ** 0.5 + 1.4 * noise3(V, 0.8 / w, seed)) * 0.6 + 0.6 * noise3(V, 1.7 / w, seed + 1), 0.055 * w), c
    for x, y, h, w, c, s_ in ((-6.4, 4.6, 5.6, 1.2, "#7a4fb0", 1), (-8.8, 8.4, 9.5, 2.0, "#6a43a0", 2), (6.9, 5.4, 4.2, 1.0, "#8a56b8", 3), (11.5, 11.0, 11.0, 2.4, "#6a43a0", 4), (1.8, 13.5, 7.2, 1.6, "#7a4fb0", 5), (-15, 18, 15, 3.2, "#5c3c96", 6), (17, 22, 17, 3.6, "#5c3c96", 7), (-6.9, -1.6, 2.2, 0.7, "#8a56b8", 8), (7.2, -0.6, 2.8, 0.75, "#8a56b8", 9)):
        sh, c = spire(h, w, s_, c)
        band = lambda V, c=c, w=w: C(c) * (0.78 + 0.34 * (0.5 + 0.5 * np.sin(V[:, 2] * 7.5 / w ** 0.5)) + 0.25 * np.clip(V[:, 2] / 9, 0, 1))[:, None] + C("#ff8a7a") * (0.10 * np.clip(V[:, 2] / 6, 0, 1))[:, None]
        r.sdf(sh, 0.11 * w ** 0.7, band, "stone", at=(x, y, p.ground(x, y)))
    arch = None                                                           # a stone arch behind the stage
    A = np.linspace(0.05, np.pi - 0.05, 15)
    PA = np.stack([3.3 * np.cos(A), 0.5 * np.sin(2 * A), 3.4 * np.sin(A)], 1)
    for i in range(14):
        z = round_cone(PA[i], PA[i + 1], 0.85 - 0.38 * np.sin(A[i]), 0.85 - 0.38 * np.sin(A[i + 1]))
        arch = z if arch is None else arch.join(z, 0.15)
    r.sdf(arch.bump(lambda V: noise3(V, 1.3, 3), 0.12), 0.10, fade("#5c3c96", "#a868c0", 0, 4), "stone", at=(-1.5, 8.2, p.ground(-1.5, 8.2) - 0.2), R=(0, 0, 14))
    stones(p, r, spread(p, 60, (-14, 14), (-6, 15), 0.7, None, 3), lambda q, n: 0.10 + 0.5 * q.random(n) ** 2.4, 3, ("#8a56b8", "#a8609c", "#6a4a9c"))
    k = p.kit("plants")

    def bulb(c, h, seed):                                                # a bowed stalk with a glowing lantern
        q = Kit()
        s = np.linspace(0, 1, 13)
        P = curve([(0, 0, 0), (0.04 * h, 0, 0.5 * h), (0.20 * h, 0, 0.93 * h), (0.40 * h, 0, 0.92 * h), (0.47 * h, 0, 0.76 * h)], 13)
        V, f = core.sweep(P, np.linspace(0.040, 0.014, 13) * h ** 0.7, 8)
        q.put(V, f, fade("#2f3f8a", "#54c0b0", 0, h), "soft", bend=np.concatenate([np.repeat(s, 8), [0, 1]]) ** 1.5)
        q.lathe([(0.105 * h * np.sin(a_) * (1 + 0.12 * np.cos(a_)), -0.055 * h - 0.11 * h * np.cos(a_)) for a_ in np.linspace(0, np.pi, 11)], fade(c, pale(c, 0.35), -0.16 * h, 0.04 * h), "glow", at=P[-1], sides=22, crease=80, glow=2.4, bend=1.0)
        q.ball(P[-1] + [0, 0, 0.045 * h], (0.075 * h, 0.075 * h, 0.03 * h), "#2f3f8a", "soft", nu=12, nv=7, bend=1.0)
        return q
    kinds = [bulb("#4dffd2", 1.0, 1), bulb("#ffd94d", 1.0, 2), bulb("#ff6fd0", 1.0, 3)]
    P_ = np.array([(-4.9, 2.6), (-5.6, 3.4), (4.8, 3.2), (5.8, 1.6), (-5.4, 0.2), (3.0, 4.6), (-2.6, 5.0), (5.4, -1.8), (-6.2, -2.4), (0.6, 5.8), (8.0, 3.4), (-9.0, 2.6)])
    plant(p, k, kinds, P_, lambda q, n: q.uniform(1.0, 2.6, n), 2, 6)
    fan = Kit()                                                           # curled fans
    for a in (-40, -14, 12, 38):
        V, Q, t = blade(1.0, 0.17, -0.25 if a > 0 else 0.25, 12, 0.3, 1.0, 0.25)
        fan.put(V, Q, C("#1f7f86") + (C("#7dffcf") - C("#1f7f86")) * t[:, None] ** 1.5, "leaf", R=(0, a, 0), bend=t ** 1.6)
    plant(p, k, [fan], spread(p, 110, (-13, 13), (-6, 14), 0.55, lambda x, y: noise3(np.stack([x, y], -1), 0.5, 4) > 0.0, 5), lambda q, n: q.uniform(0.35, 1.25, n), 5, 8)
    c = p.kit("crystals")
    for x, y, h, q, s_ in ((-3.7, 3.6, 1.3, "#45e0ff", 1), (4.4, 4.2, 1.7, "#b06bff", 2), (6.2, -3.0, 0.9, "#45e0ff", 3), (-6.6, 6.2, 2.4, "#45e0ff", 4), (8.4, 8.0, 3.0, "#b06bff", 5)):
        z = Kit()
        k_crystal(z, q, h, 7, s_, 0.9)
        c.join(z, (x, y, p.ground(x, y) - 0.04))
    moon(p, (-26, 92, 40), 15.0, "#ffd6b8", "#c07aa8", None, 2, 0.30)
    moon(p, (34, 84, 27), 5.6, "#a8f0ff", "#5a8ad8", "#ffd9a0", 5, 0.30, bands=9)
    for i in range(3):
        ridge(p.kit("far"), 34 + 16 * i, 4 + 5 * i, 8 + 4 * i, 0.035, ["#7a3f9a", "#6a3f9f", "#5c3f9f"][i], 3 + i, 130, 10, rough=0.55)
    for x, y, h, q in ((-3.7, 3.3, 0.8, "#4dffd2"), (4.6, 3.6, 0.9, "#c58bff")):
        p.lamp((x, y, h), 45, q, 0.4)
    p.spots |= {"arch": (-1.5, 5.2, 0.0), "crystal": (3.4, 2.6, -20.0)}


@place("forest", "deep woods: mossy giants, ferns, a fallen log, beams of sunlight", "morning")
def _forest(p, **o):
    g = p.rng
    p.sound, p.surface = "forest", "grass"
    if p.mood == "morning":
        p.sky = dict(fog=("#86c49a", "#eef4b4", 8, 46, 0.88), air=0.80, el=44, az=-142, sun=5.8, zenith="#8fd0b8", mid="#c4e8b4", horizon="#f0f4c4", clouds=0.0) | p.sky
    p.setup_light()

    def H(x, y):
        q = np.stack([x, y], -1)
        h = calm(p, 1.2 * fbm(q, 0.10, 3, seed=1) + 0.30 * fbm(q, 0.45, 3, seed=3), x, y, 0.3, 5.0, 0.06)
        return h + 0.03 * noise3(q, 2.0, 4) + 1.4 * smoothstep(9, 30, np.abs(x)) + 1.0 * smoothstep(12, 40, y)

    def col(x, y, z, s):
        q = np.stack([x, y], -1)
        path = np.exp(-((x - 0.8 * np.sin(y * 0.35)) / 1.7) ** 2) * 0.75
        k = np.clip(0.55 + 1.1 * fbm(q, 0.5, 4, seed=5) - path, 0, 1)[:, None]
        return C("#8a6a40") * (1 - k) + C("#4d8432") * k
    terrain(p, H, col, floor("forest", 0.92, 0.8, 2.8, 0.055, 0.34, 0.18, clods=(0.15, 0.85), grains=(0.022, 0.6), spots=("#8a5a2c", 0.16, 5.4)))
    k = p.kit("trunks")

    def trunk(r, h, seed, c="#6e5038"):
        q, t = np.random.default_rng(seed), Kit()
        P = curve([(0, 0, -0.5), (q.uniform(-0.2, 0.2), 0, h * 0.3), (q.uniform(-0.5, 0.5), q.uniform(-0.3, 0.3), h)], 14)
        z = np.linspace(0, 1, 14)
        V, f = core.sweep(P, r * (0.74 + 0.46 * np.exp(-z * 9)), 30)
        ctr = np.repeat(P, 30, 0)
        a = np.tile(np.linspace(0, 2 * np.pi, 30, endpoint=False), 14)
        n = len(ctr)
        W = V.astype(float)
        amp = 0.05 + 0.34 * np.exp(-np.repeat(z, 30) * 11)
        W[:n] = ctr + (W[:n] - ctr) * (1 + amp * np.cos(a * 5 + seed) + 0.03 * np.cos(a * 13))[:, None]
        moss = smoothstep(-0.10, 0.35, noise3(W, 0.8, seed) + 0.55 * np.exp(-np.clip(W[:, 2], 0, None) / 1.4) - 0.25)[:, None]
        t.put(W, f, C(c) * (1 - moss) + C("#6b9a35") * moss, "bark")
        for j in range(3):
            b, zz = q.uniform(0, 6.28), h * q.uniform(0.38, 0.8)
            p0 = np.array([np.interp(zz / h, z, P[:, i]) for i in range(3)])
            d = np.array([np.cos(b), np.sin(b), 0.45])
            t.tube(curve([p0, p0 + d * r * 2.2, p0 + d * r * 4.5 + [0, 0, 0.5]], 7), np.linspace(0.24, 0.07, 7) * r, c, "bark", 8)
        return t
    kinds = [trunk(1.0, 13, i, ["#6e5038", "#7a5a40", "#5f4634"][i % 3]) for i in range(4)]
    near = np.array([(-5.6, 3.6), (5.9, 4.4), (-7.6, 0.2), (7.8, 1.0), (2.4, 7.2), (-2.6, 8.6)])
    far = spread(p, 85, (-30, 30), (7, 40), 2.0, lambda x, y: ~((np.abs(x - 0.6) < 1.6) & (y < 22)), 1)
    for P_, lo, hi, s_ in ((near, 0.62, 0.95, 1), (far, 0.35, 0.85, 2)):
        n = len(P_)
        q = np.random.default_rng(s_)
        s = q.uniform(lo, hi, n)
        T = np.concatenate([P_, p.ground(P_[:, 0], P_[:, 1])[:, None]], 1)
        w = q.integers(0, 4, n)
        for i in range(4):
            if (w == i).any():
                k.stamp(kinds[i], T[w == i], upright(int((w == i).sum()), q, np.stack([s, s, 0.9 + 0.2 * s], 1)[w == i], 2.5))
    c = p.kit("canopy")
    ball = [Kit(), Kit()]
    for i, b in enumerate(ball):
        leaves(b, (0, 0, 0), (1.0, 1.0, 0.72), 620, 0.24, "#2c7033", "#a5da55", i, core_="#285f2c")
    cp = np.concatenate([near + [0.0, 0.3], near + [1.6, 0.9], near - [1.5, -0.7], far[:46]])
    n = len(cp)
    T = np.concatenate([cp + g.normal(0, 0.6, (n, 2)), g.uniform(7.2, 11.0, n)[:, None]], 1)
    s = g.uniform(1.6, 2.9, n)
    for i in range(2):
        c.stamp(ball[i], T[i::2], upright(len(T[i::2]), g, s[i::2], 10), 1 + g.uniform(-0.15, 0.15, (len(T[i::2]), 1)) * np.ones((1, 3)), g.uniform(0, 6, len(T[i::2])))
    f = p.kit("plants")
    fern = [fern_kind(), fern_kind("#357a34", "#a8dc58", 8)]
    plant(p, f, fern, spread(p, 60, (-11, 11), (-6, 13), 1.0, lambda x, y: outside(p, x, y) > 0.5, 3), lambda q, n: q.uniform(0.7, 1.7, n), 3, 7)
    tuf = grass_kinds("#2f6e28", "#a5d650", 0.10, (0.3, 0.6, 0.9, 1.2), 7)
    plant(p, f, tuf, spread(p, 900, (-10, 10), (-5, 12), 0.18, lambda x, y: noise3(np.stack([x, y], -1), 0.8, 6) > -0.05, 4), lambda q, n: q.uniform(0.16, 0.55, n), 4, 16, wide=0.55)
    plant(p, f, flower_kinds(["#ffffff", "#c9a4ff", "#ffe26a"], 7, 1.0, 0.16), spread(p, 40, (-8, 8), (-4, 9), 0.6, None, 5), lambda q, n: q.uniform(0.35, 0.7, n), 5, 7)
    t = p.kit("things")
    q = Kit()
    PROPS["log"][0](q, "#7a5636", length=2.0)
    t.join(q, (-3.0, 3.1, p.ground(-3.0, 3.1) - 0.06), (0, 0, 14), 1.55)
    for x, y, h, cc, s_ in ((-4.5, 2.2, 0.50, "#e8402f", 1), (-4.2, 2.5, 0.32, "#e8402f", 2), (4.9, 2.9, 0.62, "#e8402f", 3), (5.3, 2.5, 0.38, "#e8402f", 4), (-1.4, 3.4, 0.26, "#f0b03a", 5)):
        q = Kit()
        k_mushroom(q, h, cc, seed=s_)
        t.join(q, (x, y, p.ground(x, y) - 0.02), (4 * np.sin(s_ * 3), 4 * np.cos(s_), 50 * s_))
    stones(p, t, spread(p, 30, (-9, 9), (-5, 11), 0.9, None, 6), lambda q, n: 0.12 + 0.5 * q.random(n) ** 2, 6, ("#8a8f86", "#7a8278", "#9a958a"))
    for x, y in ((-7.0, 4.6), (7.2, 5.6), (4.4, 6.2), (-4.4, 6.6)):
        q = Kit()
        k_bush(q, 0.9, int(x * 3 + 40), leaf=0.13)
        t.join(q, (x, y, p.ground(x, y) - 0.1))
    p.seats = {"log": (-3.0, 2.95, p.ground(-3.0, 2.95) + 0.52, 14.0)}
    p.spots |= {"path": (0.6, 2.6, 0.0), "log": (-2.4, 1.8, 20.0)}


@place("snow", "a wide snowfield with firs, blue ice and mountains", "morning")
def _snow(p, **o):
    g = p.rng
    p.surface, p.sound = "snow", "wind"
    if p.mood == "morning":
        p.sky = dict(az=-134, el=26, sun=4.4, tint="#ffdcb2", zenith="#2f86e0", mid="#86c8f6", horizon="#eef6ff", below="#c8dcf0", fog=("#b4d6f6", "#ffe9d2", 14, 170, 0.78), clouds=0.50) | p.sky
    p.setup_light()

    def H(x, y):
        q = np.stack([x, y], -1)
        h = calm(p, 1.6 * fbm(q, 0.07, 3, seed=3) + 0.35 * fbm(q, 0.28, 3, seed=8), x, y, 0.5, 7.0, 0.06)
        h = h + 0.030 * fbm(q, 0.9, 3, seed=12)
        for cx, cy, a, b, z in ((-4.8, 4.0, 2.6, 1.1, 0.50), (4.9, 4.9, 3.0, 1.3, 0.65), (-6.6, -2.8, 1.8, 1.0, 0.45), (6.8, -2.2, 2.0, 1.0, 0.45)):
            h = h + z * np.exp(-(((x - cx) / a) ** 2 + ((y - cy) / b) ** 2))
        return h + 3.0 * smoothstep(16, 48, np.abs(x)) + 2.0 * smoothstep(20, 70, y)
    snow = materials.snow("Snow", sss=0.25)
    terrain(p, H, "#ffffff", snow, 150, 380, 4.2)
    lib = bpy.data.collections.new("SET_firs")                            # belongs to no scene: the originals stay out of the picture
    kinds = [fir(f"SET_fir{i}", lib, i, n=26000) for i in range(2)]
    far = [fir(f"SET_fir_far{i}", lib, i + 2, n=5000, fine=0.6) for i in range(3)]
    P_ = np.concatenate([[(-6.0, 5.4), (-8.0, 3.4), (6.2, 6.0), (8.6, 4.4), (-4.2, 8.6), (3.4, 9.4), (-8.6, -1.0), (9.0, 0.4)], spread(p, 90, (-42, 42), (10, 46), 2.2, lambda x, y: np.abs(x) > 2.0 + 0.16 * y, 1)])
    n = len(P_)
    s = np.concatenate([[4.4, 3.2, 4.9, 3.4, 5.2, 4.4, 2.8, 3.4], g.uniform(2.8, 6.2, n - 8)])
    for i, (x, y) in enumerate(P_):
        near = i < 8 or np.hypot(x, y) < 19
        plant_fir((kinds if near else far)[i % (2 if near else 3)], f"SET_tree{i}", p.coll, x, y, p.ground(x, y) - 0.05 * s[i], s[i], g.uniform(0, 360), g.uniform(-2.5, 2.5, 2))
    b = p.kit("ice")
    from_ = [(-5.3, 2.9, 1.5, 0.95, 1), (-4.4, 3.5, 0.9, 0.7, 2), (5.2, 3.3, 1.9, 1.1, 3), (6.3, 2.5, 1.1, 0.8, 4), (1.6, 7.8, 2.8, 1.6, 5), (-9.5, 8.0, 4.4, 2.2, 6), (11.0, 10.0, 5.6, 2.6, 7), (4.4, 2.9, 0.55, 0.5, 8)]
    for x, y, h, w, s_ in from_:
        q = np.random.default_rng(s_)
        a = np.sort(np.linspace(0, 2 * np.pi, 7, endpoint=False) + q.uniform(-0.3, 0.3, 7))
        N = np.stack([np.cos(a), np.sin(a), q.uniform(0.05, 0.34, 7)], 1)
        N = np.concatenate([N, [[q.uniform(-0.5, 0.5), q.uniform(-0.5, 0.5), 1.0], [q.uniform(-0.7, 0.7), 0.3, 1.0]]])
        D = np.concatenate([w * 0.55 * q.uniform(0.8, 1.15, 7), h * q.uniform(0.85, 1.0, 2)])
        L = np.linalg.norm(N, axis=1)
        N, D = (N / L[:, None]).astype(F32), (D / L).astype(F32)

        def fn(P, N=N, D=D, r=0.05 * w):
            d = np.sort(P @ N.T - D, axis=1)
            u, v = d[:, -1], d[:, -2]
            hh = np.maximum(2.2 * r - np.abs(u - v), 0) / (2.2 * r)
            return np.maximum(np.maximum(u, v) + hh * hh * 2.2 * r * 0.25, -P[:, 2] - 0.5)
        col = lambda V, h=h: np.where((V[:, 2] > 0.80 * h + 0.12 * noise3(V, 2.0, 3))[:, None], C("#eef6ff"), C("#7cc8f2") + (C("#c8eeff") - C("#7cc8f2")) * np.clip(V[:, 2:] / h, 0, 1))
        b.sdf(Shape(fn, (-w, -w, -0.5), (w, w, h * 1.3)), 0.055 * w ** 0.6, col, "ice", at=(x, y, p.ground(x, y) - 0.08))
    st = p.kit("things")
    stones(p, st, spread(p, 16, (-10, 10), (-5, 12), 1.2, None, 4), lambda q, n: q.uniform(0.15, 0.5, n), 4, ("#7d8798", "#69748a"))
    m = p.kit("mountains")
    alps(m, 62, 7, 10, 0.030, "#4b5a74", "#f2f7ff", 3)
    alps(m, 125, 20, 34, 0.018, "#465672", "#f4f8ff", 8, 260, 48, m=130)
    puffs(p, 7, 2, (110, 150), (34, 66), (14, 24))
    p.spots |= {"ice": (3.8, 2.2, -20.0), "trees": (-3.8, 2.4, 25.0)}
    p.seats = {"ice": (4.4, 2.8, p.ground(4.4, 2.8) + 0.42, -20.0)}


@place("rooftop", "a flat roof above a glittering city at night", "neon")
def _rooftop(p, **o):
    g = p.rng
    p.surface, p.sound = "stone", "night" if p.lit else "city"
    p.stage = dict(x=(-4.2, 4.2), y=(-2.6, 2.6))
    if p.mood in ("neon", "night"):
        p.sky = dict(moon=True, moon_dir=render.sun_dir(11.5, 3), moon_size=4.0) | p.sky
    p.setup_light(fog=2.2)
    k = p.kit("roof")
    n = 14
    for i in range(n):
        for j in range(9):
            x, y = -13 + i * 2.0, -12.6 + j * 2.0
            k.block((x, y, -0.05), (0.985, 0.985, 0.05), tuple(C("#77808f") * g.uniform(0.84, 1.08)), "concrete", glow=1.4)
    k.block((0, -4, -4.1), (14, 9.0, 4.0), "#4a4f60", "stone")
    k.box((0, 4.35, 0.36), (14, 0.20, 0.42), "#8b91a2", "concrete", 0.04, glow=1.4)
    k.box((0, 4.35, 0.82), (14.05, 0.28, 0.06), "#a4a9b8", "concrete", 0.03, glow=1.4)
    for sd in (1, -1):
        k.box((sd * 13.8, -4, 0.36), (0.20, 8.6, 0.42), "#8b91a2", "concrete", 0.04, glow=1.4)
    t = p.kit("things")
    x, y = -6.6, 2.3                                                     # water tower
    for a in range(4):
        q = np.array([np.cos(a * np.pi / 2 + 0.78), np.sin(a * np.pi / 2 + 0.78)])
        t.cyl((x + q[0] * 1.15, y + q[1] * 1.15, 0), (x + q[0] * 0.95, y + q[1] * 0.95, 2.0), 0.08, 0.08, "#4a5262", "paint", 0.01, 10)
    planks = lambda V: C("#9a6a42") * (0.72 + 0.36 * (np.abs(np.sin(np.arctan2(V[:, 0], V[:, 1]) * 13)) > 0.16))[:, None]
    t.cyl((x, y, 1.98), (x, y, 4.3), 1.32, 1.24, planks, "wood", 0.03, 104)
    for z in (2.3, 3.1, 3.9):
        t.ring((x, y, z), (0, 0, 1), 1.31 - (z - 2) * 0.03, 0.030, "#4a5262", "metal", 60, 8)
    t.lathe([(1.45, 4.25), (0.8, 4.85), (0, 5.25)], "#4a5a70", "paint", at=(x, y, 0), sides=48)
    for x, y, s_ in ((6.1, 2.2, 1.0), (7.9, 2.0, 0.85)):                 # cooling units
        t.box((x, y, 0.62 * s_), (0.80 * s_, 0.62 * s_, 0.60 * s_), "#b4bac6", "paint", 0.05)
        t.ring((x, y - 0.63 * s_, 0.66 * s_), (0, 1, 0), 0.40 * s_, 0.05 * s_, "#5b6474", "paint", 36, 10)
        t.cyl((x, y - 0.60 * s_, 0.66 * s_), (x, y - 0.64 * s_, 0.66 * s_), 0.40 * s_, 0.40 * s_, "#1f2530", "matte", 0.01, 30)
        for a in range(5):
            t.box((x, y - 0.655 * s_, 0.66 * s_), (0.055 * s_, 0.012, 0.35 * s_), "#8a94a4", "metal", 0.01, R=(0, 72 * a, 0), segs=1)
    for x, y, h in ((3.7, 3.55, 1.1), (4.6, 3.6, 0.75), (-3.6, 3.6, 0.9)):   # pipes and cowls
        t.tube(curve([(x, y, 0), (x, y, h * 0.8), (x, y - 0.10, h), (x, y - 0.42, h)], 12), 0.13, "#9aa3b2", "paint", 14)
        t.ring((x, y - 0.42, h), (0, 1, 0), 0.13, 0.03, "#7b8494", "paint", 24, 8)
    t.box((-3.0, 3.3, 0.55), (0.55, 0.45, 0.55), "#a8563c", "brick", 0.03, glow=1.5)
    t.cyl((-3.0, 3.3, 1.08), (-3.0, 3.3, 1.35), 0.20, 0.16, "#b0603c", "clay", 0.02, 18)
    t.cyl((1.9, 3.9, 0.8), (1.9, 3.9, 4.6), 0.035, 0.02, "#59636f", "metal", 0.005, 8)   # aerial
    for z, w in ((4.3, 0.55), (3.9, 0.75), (3.5, 0.95)):
        t.cyl((1.9 - w / 2, 3.9, z), (1.9 + w / 2, 3.9, z), 0.016, 0.016, "#7b8696", "metal", 0.003, 7)
    p.kit("blink3").ball((1.9, 3.9, 4.65), 0.065, "#ff3b30", "glow", nu=12, nv=8, glow=8)
    t.ball((1.9, 3.9, 4.65), 0.058, "#5a1512", "gloss", nu=12, nv=8)
    s = p.kit("sign")                                                    # a big neon sign on the next roof
    s.block((8.8, 13.0, -1.4), (4.2, 2.5, 5.5), "#6a5a78", "facade", glow=0.45 if p.lit else 0.05)
    letters(s, "STAR", 1.9, "#ff4fb0", "glow", at=(8.6, 10.4, 5.4), depth=0.10, glow=4.5 if p.lit else 1.2)
    s.slab(star(5, 0.95, 0.42), -0.1, 0.1, "#ffd23f", "glow", 0.04, at=(12.0, 10.4, 5.5), glow=4 if p.lit else 1.2)
    for x in (6.0, 11.0):
        s.cyl((x, 10.8, 4.0), (x, 10.6, 5.4), 0.06, 0.06, "#59636f", "metal", 0.01, 8)
    f = p.kit("far")
    sp = []
    for i in range(70):
        y = 14 + 66 * (i / 69) ** 1.15
        x = g.uniform(-1, 1) * (12 + 0.75 * y)
        h = g.uniform(8, 17) + 0.34 * y * g.random() + (5 if abs(x) > 14 else 0)
        if abs(x - 0.13 * y) < 9:                                         # a gap for the moon
            h = min(h, 12 + 0.10 * y)
        sp.append((x, y, g.uniform(1.8, 3.6), g.uniform(1.8, 3.0), h))
    towers(p, f, sp, 0.55 if p.lit else 0.05, 5, ("#3f4a70", "#574a78", "#36507a", "#6a5276", "#45567c"), z0=-14)
    f.block((0, 60, -14.5), (130, 70, 0.5), "#2a3350", "matte")
    if p.lit:
        bulbs = curve([(-5.4, 2.6, 3.0), (-2.2, 3.9, 2.35), (1.9, 3.9, 3.3), (5.9, 2.9, 2.7)], 60)   # a string of lamps
        t.tube(bulbs, 0.012, "#1f2530", "matte", 5)
        for i in range(2, 60, 4):
            t.ball(bulbs[i] - [0, 0, 0.075], (0.055, 0.055, 0.070), ["#ffcf6a", "#ff7a6a", "#6ad8ff", "#ffcf6a"][(i // 4) % 4], "glow", nu=12, nv=8, glow=6)
        p.lamp((-2.6, 2.9, 2.2), 70, "#ffc06a", 0.4)
        p.lamp((3.4, 2.9, 2.6), 70, "#ff9ac0", 0.4)
        p.area((8.6, 9.6, 5.4), (0, 0, 0.5), 3.0, 420, "#ff5fb8")
        p.key(640, "#cabfff")
    p.spots |= {"edge": (0.0, 3.3, 180.0), "tank": (-4.6, 1.8, 30.0)}
    p.view = (-50, 50)


@place("ship", "the bridge of a spaceship: consoles, screens, a huge window to the stars", "space")
def _ship(p, alarm=False, **o):
    g = p.rng
    p.surface, p.sound, p.view, p.reach = "metal", "space", (-42, 42), 9.0
    p.stage = dict(x=(-3.8, 3.8), y=(-2.6, 2.6))
    p.sky = dict(sun=0.7, az=-158, el=30, air=0.55) | p.sky
    p.setup_light()
    glow = "#ff4030" if alarm else "#46d8ff"
    k = p.kit("hull")
    k.block((0, -2, -0.06), (8.2, 9, 0.05), "#28324a", "paint")
    for i in range(-4, 5):                                                # floor plates
        for j in range(-6, 5):
            k.box((i * 1.6, j * 1.3, -0.030), (0.785, 0.635, 0.03), tuple(C("#5a6886" if (i + j) % 2 else "#647394") * g.uniform(0.94, 1.05)), "paint", 0.03, segs=1)
    for sd in (1, -1):                                                    # light strips along the floor
        k.box((sd * 4.0, -2, 0.012), (0.045, 8.0, 0.02), glow, "glow", 0.01, segs=1, glow=4)
    W, yb = 5.4, 5.2
    frame = "#dfe5ee"
    k.block((0, yb, 0.42), (6.6, 0.25, 0.55), "#8a97b0", "paint")
    k.box((0, yb - 0.15, 0.98), (6.0, 0.45, 0.06), frame, "paint", 0.05)
    A = np.linspace(0, np.pi, 33)                                         # the great arched window
    arc = np.stack([W * np.cos(A), np.full(33, yb), 1.0 + 3.6 * np.sin(A) ** 0.62], 1)
    k.tube(arc, 0.24, frame, "paint", 14)
    k.tube(arc + [0, -0.20, 0], 0.045, glow, "glow", 8, glow=4)
    for a in (0.24, 0.40, 0.60, 0.76):
        q = np.array([np.interp(a * np.pi, A, arc[:, i]) for i in range(3)])
        k.cyl((q[0] * 0.92, yb, 1.0), q, 0.09, 0.09, frame, "paint", 0.02, 12)
    for sd in (1, -1):                                                    # wall beside the window and ribs of the hull
        k.block((sd * 6.4, yb + 0.1, 3.0), (1.05, 0.2, 3.0), "#6b7896", "paint")
        O = np.array([(5.6, 0), (6.9, 0), (6.9, 6.2), (0, 6.2), (0, 5.5), (3.6, 5.1), (5.1, 3.6)]) * [sd, 1]
        O = O if sd > 0 else O[::-1]
        for y in (4.7, 1.9, -0.9, -3.7, -6.5):
            k.slab(O, -0.24, 0.24, "#c3ccdb", "paint", 0.05, at=(0, y, 0))
            k.box((sd * 5.52, y - 0.0, 1.8), (0.02, 0.09, 1.0), glow, "glow", 0.01, segs=1, glow=3.2)
        k.block((sd * 6.35, -2, 3.0), (0.3, 8, 3.2), "#56648a", "paint")
        k.block((sd * 3.6, -2, 6.1), (3.6, 8, 0.2), "#4a5678", "paint", R=(0, sd * 6, 0))
    q = Kit()                                                             # screens and consoles at the sides
    for sd in (1, -1):
        for i, y in enumerate((3.35, 0.55, -2.25)):
            c, on = Kit(), [Kit(), Kit(), Kit()]
            c.slab(np.array([(-1.05, 0), (1.05, 0), (1.05, 0.62), (0.95, 0.80), (-0.95, 0.80), (-1.05, 0.62)]), 0, 0.62, "#75829e", "paint", 0.04)
            c.box((0, -0.40, 0.86), (0.98, 0.36, 0.05), "#c9d2e0", "paint", 0.04, R=(24, 0, 0))
            for j in range(16):
                cc = ["#ffb03a", "#46d8ff", "#ff5a5a", "#6dff9a"][g.integers(4)]
                w = g.integers(6)
                (on[w] if w < 3 else c).box((-0.80 + 0.105 * j, -0.50 + 0.17 * (j % 3), 0.877 + 0.077 * (j % 3)), (0.031, 0.025, 0.019), cc, "glow", 0.008, R=(24, 0, 0), segs=1, glow=3.2)
                if w < 3:
                    c.box((-0.80 + 0.105 * j, -0.50 + 0.17 * (j % 3), 0.875 + 0.077 * (j % 3)), (0.030, 0.024, 0.018), dark(cc, 0.35), "gloss", 0.008, R=(24, 0, 0), segs=1)
            c.box((0, 0.02, 1.62), (0.92, 0.05, 0.50), "#2a3550", "paint", 0.05)
            sc = Kit()
            fg = ["#46e8c0", "#46b8ff", "#ffb84a"][i]
            c.box((0, -0.035, 1.62), (0.84, 0.012, 0.42), dark(fg, 0.10), "glow", 0.02, segs=1, glow=2.4)
            if i == 0:
                xs = np.linspace(-0.74, 0.74, 60)
                c.tube(np.stack([xs, 0 * xs - 0.052, 1.62 + 0.24 * np.sin(xs * 9) * np.exp(-(xs * 1.4) ** 2)], 1), 0.010, fg, "glow", 6, glow=4)
            elif i == 1:
                for r_ in (0.12, 0.24, 0.35):
                    c.ring((0, -0.050, 1.62), (0, 1, 0), r_, 0.007, fg, "glow", 40, 6, glow=3.5)
                for _ in range(5):
                    c.ball((g.uniform(-0.6, 0.6), -0.052, 1.62 + g.uniform(-0.3, 0.3)), 0.020, "#ffe066", "glow", nu=8, nv=6, glow=4)
            else:
                for j in range(9):
                    h = g.uniform(0.06, 0.34)
                    c.box((-0.66 + 0.165 * j, -0.050, 1.26 + h), (0.055, 0.008, h), fg, "glow", 0.004, segs=1, glow=3)
            q.join(c, (sd * 5.15, y, 0), (0, 0, -90 * sd))
            for w in range(3):
                p.kit(f"blink{w}").join(on[w], (sd * 5.15, y, 0), (0, 0, -90 * sd))
    st = Kit()                                                            # captain's chair
    st.lathe([(0, 0), (0.42, 0), (0.44, 0.04), (0.12, 0.10), (0.10, 0.36), (0, 0.36)], "#c9d2e0", "paint", sides=30)
    st.box((0, 0, 0.42), (0.36, 0.34, 0.08), "#e2563f", "cloth", 0.06)
    st.box((0, 0.36, 0.92), (0.34, 0.09, 0.52), "#e2563f", "cloth", 0.08, R=(-10, 0, 0))
    st.box((0, 0.46, 0.90), (0.40, 0.05, 0.58), "#c9d2e0", "paint", 0.05, R=(-10, 0, 0))
    for sd in (1, -1):
        st.box((sd * 0.44, -0.02, 0.66), (0.075, 0.32, 0.05), "#c9d2e0", "paint", 0.04)
        st.box((sd * 0.44, -0.22, 0.715), (0.035, 0.06, 0.012), glow, "glow", 0.006, segs=1, glow=4)
    q.join(st, (0, 3.6, 0))
    p.kits["consoles"] = q
    moon(p, (-16, 74, 14), 17, "#7fdcff", "#2f6fd0", None, 7, 0.45, bands=7)
    moon(p, (24, 80, 22), 4.4, "#ffd9b0", "#b07a6a", "#ffe2b0", 3, 0.45)
    for x in (-2.6, 2.6):                                                 # ceiling lights
        k.box((x, -0.5, 5.35), (0.26, 3.4, 0.05), "#eaf4ff", "glow", 0.03, segs=1, glow=5)
        p.area((x, -0.6, 5.2), (x * 0.4, 0, 0), 1.0, 230, "#dcecff" if not alarm else "#ffb0a0", 5.0)
    for sd in (1, -1):
        p.area((sd * 4.4, 0.6, 1.7), (0, 0, 0.8), 1.4, 55, glow)
    if alarm:
        l = p.lamp((0, 3.8, 4.6), 600, "#ff2a1a", 0.3)
        p.movers.append(lambda fr, t: bake(l.data, "energy", fr, 600 * (0.5 + 0.5 * np.sin(t * 6.0)) ** 2))
    p.key(330, "#e2efff", (-2.6, -6.2, 4.4), 2.6)
    p.seats = {"chair": (0, 3.52, 0.50, 0.0)}
    p.spots |= {"window": (0.0, 2.6, 180.0), "console_left": (-3.6, 0.5, -90.0), "console_right": (3.6, 0.5, 90.0)}


@place("space", "a rock drifting between stars, a ringed planet and tumbling asteroids", "space")
def _space(p, platform=True, **o):
    g = p.rng
    p.surface, p.sound = "stone", "space"
    p.stage = dict(x=(-3.4, 3.4), y=(-2.2, 2.2))
    p.sky = dict(az=-120, el=34) | p.sky
    p.setup_light()
    if platform:
        def H(x, y):
            q = np.stack([x, y], -1)
            r = np.hypot(x / 5.6, y / 3.9) + 0.10 * noise3(q, 0.35, 3)
            h = 0.30 * calm(p, fbm(q, 0.35, 3, seed=2), x, y, 0.0, 2.0, 0.15) + 0.03 * noise3(q, 1.6, 4)
            for cx, cy, rr in ((-3.9, 1.6, 0.8), (3.9, 1.9, 0.65), (2.6, -2.7, 0.6), (-2.8, 2.7, 0.5)):
                d = np.hypot(x - cx, y - cy) / rr
                h = h - 0.26 * rr * np.clip(1 - d ** 2, 0, None) + 0.14 * rr * np.exp(-((d - 1.05) / 0.22) ** 2)
            return h - 5.0 * np.clip(r - 0.92, 0, None) ** 1.5
        a, r = np.linspace(0, 2 * np.pi, 180, endpoint=False), np.linspace(0, 1, 60)
        A, R_ = np.meshgrid(a, r, indexing="ij")
        X, Y = 7.0 * R_ * np.cos(A), 5.0 * R_ * np.sin(A)
        p.H = H
        Z = H(X, Y)
        i, j = np.meshgrid(np.arange(180), np.arange(59), indexing="ij")
        n = 60
        Q = np.stack([i * n + j, i * n + j + 1, ((i + 1) % 180) * n + j + 1, ((i + 1) % 180) * n + j], -1).reshape(-1, 4)
        V = np.stack([X, Y, Z], -1).reshape(-1, 3)
        k = p.kit("rock")
        k.put(V, [Q], C("#8a86a8") * (0.8 + 0.3 * fbm(V[:, :2], 0.5, 4, seed=5))[:, None], "stone")
        s = ellipsoid((0, 0, -1.6), (6.4, 4.5, 3.0)).bump(lambda P: noise3(P, 0.45, 5) + 0.4 * noise3(P, 1.1, 6), 0.55)
        s = Shape(lambda P, f=s.fn: np.maximum(f(P), P[:, 2] + 0.9), s.lo, s.hi)
        k.sdf(s, 0.24, "#7a7698", "stone")
    ks = []
    for i in range(4):
        q = Kit()
        q.sdf(boulder_shape(1.0, 60 + i, 0.32, 0.8), 0.085, "#ffffff", "stone")
        ks.append(q.mesh(f"asteroid_{i}"))
        c = np.empty(len(ks[-1].vertices) * 4, F32)
        ks[-1].attributes["skin"].data.foreach_get("color", c)
        c = c.reshape(-1, 4)
        c[:, :3] = C(["#8a86a8", "#9a8a94", "#74799c", "#a59a90"][i])
        ks[-1].attributes["skin"].data.foreach_set("color", c.ravel())
    rocks = []
    for i in range(46):
        near = i < 9
        a = np.radians(g.uniform(-75, 75))
        d = g.uniform(8, 17) if near else g.uniform(20, 90)
        s = g.uniform(0.25, 0.9) if near else g.uniform(0.6, 3.4)
        o = core.add(bpy.data.objects.new(f"SET_asteroid_{i}", ks[i % 4]), p.coll)
        rocks.append((o, np.array([np.sin(a) * d, np.cos(a) * d, g.uniform(-3, 7) if near else g.uniform(-22, 34)]), s * g.uniform(0.7, 1.2, 3), g.uniform(-14, 14, 3), g.uniform(0, 360, 3), g.uniform(0, 6)))

    def go(fr, t):
        for o, q, s, w, e, h in rocks:
            bake_object(o, fr, q + np.stack([0.25 * np.sin(t * 0.3 + h), 0 * t, 0.30 * np.sin(t * 0.4 + h * 2)], 1), rot_xyz(e + w * t[:, None]), np.tile(s, (len(t), 1)))
    p.movers.append(go)
    go(np.array([0, 1]), np.array([0.0, 0.0]))
    moon(p, (-34, 118, 26), 26, "#ffcf9a", "#c0663f", "#ffe0b4", 4, 0.10, bands=9)
    moon(p, (52, 120, 34), 7, "#a8e0ff", "#3f6fc4", None, 9, 0.12, bands=5)
    p.spots |= {"edge": (0, 2.2, 180.0)}
    p.view = (-70, 70)


@place("kitchen", "on the kitchen table, seen by bugs: a giant mug, cookies, a spoon, sugar cubes", "indoor")
def _kitchen(p, **o):
    g = p.rng
    p.surface, p.sound, p.view = "wood", "room", (-55, 55)
    p.sky = dict(az=-126, el=36, sun=4.6, air=0.80, fog=("#e8dcc8", "#fff0d4", 16, 110, 0.55)) | p.sky
    p.setup_light()
    k = p.kit("table")
    for i in range(9):
        k.box((-14 + i * 3.5, -1.0, -0.20), (1.735, 13, 0.20), tuple(C("#c08a56") * g.uniform(0.86, 1.08)), "joist", 0.04, segs=2, glow=0.20)
    q = Kit()                                                             # napkin with checks
    n = 40
    X, Y = np.meshgrid(np.linspace(-6, 6, n), np.linspace(-4.4, 4.4, n), indexing="ij")
    V = np.stack([X, Y, 0.035 + 0.05 * np.clip(noise3(np.stack([X, Y], -1), 0.35, 4), 0, 1) * smoothstep(2.0, 5.0, np.hypot(X, Y))], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    F_ = np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1], -1).reshape(-1, 4)
    a, b = np.floor((X + 6) / 0.925).astype(int) % 2, np.floor((Y + 4.4) / 0.925).astype(int) % 2
    tone = np.array([C("#fff8ee"), C("#f08a7c"), C("#dc3a35")])[(a + b)].reshape(-1, 3)
    big = V[F_].reshape(-1, 3)
    mid = V[F_].mean(1)
    a, b = np.floor((mid[:, 0] + 6) / 0.925).astype(int) % 2, np.floor((mid[:, 1] + 4.4) / 0.925).astype(int) % 2
    q.put(big, [np.arange(len(big)).reshape(-1, 4)], np.repeat(np.array([C("#fff8ee"), C("#ee8578"), C("#d93732")])[a + b], 4, 0), "napkin")
    k.join(q, (0.6, 0.4, 0), (0, 0, 9))
    p.H = lambda x, y: np.where((np.abs((x - 0.6) * np.cos(0.157) + (y - 0.4) * np.sin(0.157)) < 6) & (np.abs(-(x - 0.6) * np.sin(0.157) + (y - 0.4) * np.cos(0.157)) < 4.4), 0.036, 0.0)
    t = p.kit("things")
    r = 2.7
    k_mug(t, r, 5.8, "#2b8c9c", "#f6ead2", "#c9543a", at=(-6.3, 6.2, 0), sides=200, seed=3, turn=8)
    t.cyl((5.8, 6.6, 0), (5.8, 6.6, 0.16), 2.9, 3.6, "#eef0ee", "tile", 0.08, 90, glow=0.12)             # plate with cookies
    t.ring((5.8, 6.6, 0.20), (0, 0, 1), 3.5, 0.10, "#4a86b8", "tile", 90, 10, glow=0.12)
    for i, (dx, dy, z, a, b) in enumerate(((0, 0, 0.55, 0, 0), (0.25, -0.15, 1.22, 3, 60), (-0.2, 0.1, 1.90, -3, 140), (0.15, 0.05, 2.56, 2, 200), (-2.5, -2.0, 0.78, 24, 30))):
        k_cookie(t, 1.75, i, thick=0.20, chips=16, at=(5.8 + dx, 6.6 + dy, z), R=(a, a * 0.5, b))
    bowl = ellipsoid((0, 0, 0.20), (0.95, 1.45, 0.42)).cut(ellipsoid((0, 0, 0.48), (0.90, 1.36, 0.50)), 0.05)
    sp = Kit()                                                            # spoon
    sp.sdf(bowl.join(round_cone((0, 1.35, 0.32), (0, 3.2, 0.42), 0.18, 0.15), 0.25).join(round_cone((0, 3.2, 0.42), (0, 7.6, 0.24), 0.15, 0.30), 0.10), 0.075, "#d5dce4", "metal")
    t.join(sp, (5.6, -1.4, -0.02), (0, 0, -64))
    for x, y, z, a in ((-4.8, 1.9, 0.42, 12), (-5.9, 1.4, 0.42, -20), (-5.3, 1.7, 1.24, 32), (-3.9, 3.0, 0.42, 40), (4.3, 2.9, 0.42, 25)):
        t.box((x, y, z), (0.41, 0.41, 0.41), "#fdfbf4", "sugar", 0.05, R=(0, 0, a))
    for x, y, a, s_ in ((-7.4, 0.2, 20, 1.0), (-8.6, 1.5, 120, 0.9), (7.8, 2.4, 60, 1.05)):     # strawberries
        k_strawberry(t, 0.66 * s_, int(a), at=(x, y, 0.62 * s_), R=euler(0, 0, a) @ euler(68, 0, 0))
    for _ in range(46):                                                   # crumbs
        V, F_ = core.uv_sphere(1.0, 14, 9, axis="z")
        r_ = g.uniform(0.030, 0.085)
        t.put(V * (1 + 0.42 * noise3(V + 9.0 * _, 1.7, 5) + 0.22 * noise3(V + 9.0 * _, 4.5, 6))[:, None] * r_ * g.uniform(0.7, 1.2, 3), F_, tuple(C("#dfa055") * g.uniform(0.6, 1.1)), "crumb", at=(g.uniform(-6, 7), g.uniform(-4, 5), 0.035 + 0.45 * r_), glow=1.6)
    m = p.kit("milk")
    x, y = 0.6, 11.0
    m.box((x, y, 4.2), (1.9, 1.9, 4.2), "#f6f8fb", "carton", 0.08, glow=0.28)
    u = np.linspace(-1.88, 1.88, 60)                                      # printed: blue above, a wave of milk below
    wave = 2.05 + 0.34 * np.sin(1.9 * u + 0.6) + 0.13 * np.sin(4.3 * u + 2.0)
    m.slab(np.concatenate([np.stack([u, wave], 1), [(1.88, 5.35), (-1.88, 5.35)]]), 0.0, 0.03, "#2f7fd6", "carton", 0.006, glow=0.28, at=(x, y - 1.90, 0))
    for dx, z, q in ((-1.62, 2.62, 0.13), (-1.36, 2.83, 0.07), (1.30, 2.44, 0.12), (1.08, 2.70, 0.065)):
        m.ball((x + dx, y - 1.93, z), (q, 0.02, q * 1.15), "#ffffff", "carton", glow=0.28)
    letters(m, "MILK", 1.35, "#f7f8f6", "carton", glow=0.28, at=(x, y - 1.96, 3.5), depth=0.02, fit=(3.0, 1.4))
    letters(m, "FRESH", 0.42, "#ffffff", "carton", glow=0.28, at=(x - 0.95, y - 1.96, 4.75), depth=0.02, fit=(1.6, 0.4))
    letters(m, "1 LITRE", 0.30, "#2f6fb8", "carton", glow=0.28, at=(x + 0.9, y - 1.93, 0.75), depth=0.02, fit=(1.4, 0.3))
    for sd in (1, -1):
        m.box((x, y + sd * 0.92, 9.1), (1.88, 0.05, 1.32), "#3f8fe0", "carton", 0.03, glow=0.28, R=(sd * 44, 0, 0))
    m.box((x, y, 10.4), (1.9, 0.10, 0.45), "#f6f8fb", "carton", 0.03, glow=0.28)
    w = p.kit("wall")                                                     # the far wall: tiles, a window, a shelf
    yw = 30
    far = np.random.default_rng(77)                                       # the wall goes on so far to both sides that no camera sees its end; the tiles in the middle keep their colours
    for i in sorted(range(-26, 27), key=lambda i: (abs(i + 0.5) > 12, i)):
        for j in range(8):
            if -8.5 < i * 3.0 < -0.5 and 2 <= j <= 6:
                continue
            w.box((i * 3.0, yw, -8 + j * 3.0), (1.44, 0.2, 1.44), tuple(C("#a9dcd6" if (i + j) % 4 else "#ffd98a") * (g if -11 <= i < 12 else far).uniform(0.90, 1.05)), "tile", 0.08, segs=1, glow=0.16)
    w.block((0, yw + 0.3, 24), (80, 0.2, 10), "#f3e6cd", "matte", glow=0.3)
    for x0, x1, z0, z1 in ((-80, -7.5, -10, 15), (-1.5, 80, -10, 15), (-7.5, -1.5, -10, -3.5), (-7.5, -1.5, 11.5, 15)):          # between the tiles
        w.block(((x0 + x1) / 2, yw + 0.16, (z0 + z1) / 2), ((x1 - x0) / 2, 0.1, (z1 - z0) / 2), "#cfc4b0", "matte", glow=0.3)
    side = p.kit("sides")                                                 # the walls to the left and right are far away and throw no shadow (see finish): they only close the picture
    p.unshaded = ("sides",)
    side.block((0, yw + 0.3, 52), (80, 0.2, 18), "#f3e6cd", "matte", glow=0.3)
    for sd in (1, -1):
        for i in range(27):
            for j in range(8):
                side.box((sd * 80, yw - 1.5 - i * 3.0, -8 + j * 3.0), (0.2, 1.44, 1.44), tuple(C("#a9dcd6" if (i + j) % 4 else "#ffd98a") * far.uniform(0.90, 1.05)), "tile", 0.08, segs=1, glow=0.16)
        side.block((sd * 80.3, yw - 40, 42), (0.2, 41, 28), "#f3e6cd", "matte", glow=0.3)
        side.block((sd * 80.16, yw - 40, 2.5), (0.1, 41, 12.5), "#cfc4b0", "matte", glow=0.3)
    for sd in (1, -1):
        w.box((-4.5 + sd * 4.6, yw - 0.3, 5.5), (0.35, 0.4, 8.2), "#fff8ea", "paint", 0.08)
        n, m_ = 90, 26                                                   # a curtain in folds, gathered by a band
        u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m_), indexing="ij")
        tie = np.exp(-((v - 0.36) / 0.16) ** 2)
        wide = 2.9 * (1 - 0.52 * tie)
        fold = np.sin(2 * np.pi * (3.6 * u + 0.05 * np.sin(5 * v)) + 0.9 * np.sin(3.1 * u + 2 * v)) + 0.25 * np.sin(2 * np.pi * 8.3 * u + 3 * v)
        X = -4.5 + sd * (5.55 - wide * u)
        V = np.stack([X, yw - 0.85 - 0.17 * fold * (1 - 0.45 * tie), -0.4 + 14.6 * v], -1).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(n - 1), np.arange(m_ - 1), indexing="ij")
        F_ = np.stack([i * m_ + j, (i + 1) * m_ + j, (i + 1) * m_ + j + 1, i * m_ + j + 1], -1).reshape(-1, 4)
        w.put(V, [F_ if sd < 0 else F_[:, ::-1]], (C("#f3cd72")[None] * (0.95 + 0.05 * fold.reshape(-1))[:, None]), "cloth", glow=0.35)
    for z in (-2.4, 5.5, 13.4):
        w.box((-4.5, yw - 0.3, z), (4.6, 0.4, 0.32), "#fff8ea", "paint", 0.08)
    w.box((-4.5, yw - 0.3, 5.5), (0.22, 0.3, 8), "#fff8ea", "paint", 0.05)
    w.cyl((-11.0, yw - 0.95, 14.3), (2.0, yw - 0.95, 14.3), 0.16, 0.16, "#8c6a3c", "plank", 0.05, 16, glow=0.3)
    w.box((13, yw - 1.6, 8.0), (8.5, 1.6, 0.32), "#a8683a", "plank", 0.08, glow=0.20)
    for i, (c, h) in enumerate((("#e4572e", 3.4), ("#f2c14e", 2.6), ("#6a994e", 3.8), ("#457b9d", 2.9), ("#d1495b", 3.3), ("#edae49", 2.5))):
        X = 6.3 + i * 2.7
        if i % 2:                                                        # a tin of glazed clay with a wooden lid
            w.lathe([(0, 0), (0.86, 0), (0.98, 0.14), (1.0, 0.4), (0.98, h - 0.35), (0.86, h - 0.1), (0.82, h), (0, h)], c, "ceramic", at=(X, yw - 1.7, 8.32), sides=40, glow=0.18)
            w.cyl((X, yw - 1.7, 8.3 + h), (X, yw - 1.7, 8.62 + h), 0.86, 0.80, "#b98a5a", "wood", 0.06, 30, glow=0.3)
            w.ball((X, yw - 1.7, 8.74 + h), 0.20, "#b98a5a", "wood", nu=14, nv=9, glow=0.3)
        else:                                                            # a glass with something to cook in it
            w.lathe([(0, 0.08), (0.88, 0.08), (0.92, 0.2), (0.92, (h - 0.5) * 0.8), (0, (h - 0.5) * 0.83)], ["#d9b27a", "", "#7a4a2c", "", "#c9803a"][i], "crumb", at=(X, yw - 1.7, 8.32), sides=40, glow=0.30)
            w.lathe([(0, 0), (0.94, 0), (1.0, 0.12), (1.0, h - 0.4), (0.82, h - 0.1), (0.80, h), (0, h)], (0.92, 0.97, 0.96), "glass", at=(X, yw - 1.7, 8.32), sides=40)
            w.cyl((X, yw - 1.7, 8.3 + h), (X, yw - 1.7, 8.7 + h), 0.86, 0.84, "#c8ccd0", "metal", 0.08, 30, glow=0.3)
    p.seats = {"sugar": (4.3, 2.9, 0.84, -10.0)}
    p.spots |= {"mug": (-3.4, 3.0, 20.0), "spoon": (3.4, -0.4, -30.0)}


@place("cave", "a crystal cave with glowing clusters and a still pool", "cave")
def _cave(p, crystal="#46e0ff", crystal2="#c26bff", **o):
    g = p.rng
    p.surface, p.sound, p.view, p.reach = "stone", "cave", (-50, 50), 9.5
    p.setup_light()

    def H(x, y):
        q = np.stack([x, y], -1)
        h = calm(p, 1.3 * fbm(q, 0.16, 4, seed=3), x, y, 0.3, 4.0, 0.06) + 0.04 * noise3(q, 1.3, 4)
        return h + 2.6 * smoothstep(5.0, 10.0, np.abs(x)) - 0.75 * np.exp(-(((x - 3.4) / 2.2) ** 2 + ((y - 5.2) / 1.5) ** 2))
    stone = lambda x, y, z, s: C("#5a6a86") * (0.75 + 0.45 * fbm(np.stack([x, y], -1), 0.4, 4, seed=8))[:, None]
    terrain(p, H, stone, floor("cave", 0.70, 0.8, 1.8, 0.08, 0.36, 0.45, clods=(0.34, 0.35), grains=(0.03, 0.4)), 26, 220, 2.2, (0, 4))
    n, m = 200, 110
    Y, A = np.meshgrid(np.linspace(-15, 27, n), np.radians(np.linspace(-14, 194, m)), indexing="ij")
    R_ = 1 - 0.50 * smoothstep(9, 26, Y)
    D = np.stack([np.cos(A), 0 * A, np.sin(A)], -1)
    P0 = D * np.stack([9.6 * R_, 0 * A, 7.6 * R_], -1)
    P0[..., 1] = Y
    k_ = 1 + 0.26 * fbm(P0, 0.20, 4, seed=5) + 0.10 * ridged(P0, 0.35, 4, seed=6)
    V = np.stack([P0[..., 0] * k_, Y, P0[..., 2] * k_], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    Q = np.stack([i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j], -1).reshape(-1, 4)[:, ::-1]
    w = p.kit("walls")
    w.put(V, [Q], C("#53617f") * (0.70 + 0.50 * fbm(V, 0.35, 4, seed=9))[:, None], "stone")
    for i in range(46):                                                   # stalactites and stalagmites
        up = i % 3 == 0
        y = g.uniform(1.5, 20)
        x = g.uniform(-7, 7) * (1 - 0.02 * y)
        h = g.uniform(0.7, 2.6)
        if up and (outside(p, x, y) < 0.8 or aisle(x, y)):
            continue
        z = p.ground(x, y) - 0.1 if up else 7.7 * (1 - 0.5 * smoothstep(9, 26, y)) * np.sqrt(max(0.05, 1 - (x / 9.8) ** 2)) + 0.4
        s = 1 if up else -1
        zz = np.linspace(0, 1, 12)
        rr = h * 0.22 * (1 - zz) ** 0.8 * (1 + 0.14 * np.sin(zz * 26)) + 0.012
        w.lathe(np.stack([rr[::s], (zz * h * s)[::s]], 1), fade("#4a5876", "#8296b8", 0, 2.4 * s), "stone", at=(x, y, z), sides=14, crease=80)
    c = p.kit("crystals")
    for x, y, h, q, s_ in ((-4.9, 2.9, 1.9, crystal, 1), (-6.2, 0.4, 1.3, crystal, 2), (5.6, 2.8, 1.6, crystal2, 3), (6.4, -0.6, 1.2, crystal, 4), (-1.6, 8.6, 2.5, crystal2, 5), (2.2, 11.5, 2.2, crystal, 6), (-5.8, 9.0, 2.6, crystal, 7), (6.2, 8.6, 2.4, crystal2, 8), (-3.4, 3.7, 0.7, crystal2, 9)):
        z = Kit()
        k_crystal(z, q, h, 8, s_, 0.8)
        c.join(z, (x, y, p.ground(x, y) - 0.06))
    for x, y, h, q, w_ in ((-4.4, 2.4, 1.3, crystal, 150), (5.0, 2.3, 1.2, crystal2, 150), (-1.4, 8.0, 2.0, crystal2, 260), (3.6, 9.6, 1.8, crystal, 260), (-6.0, -0.5, 1.2, crystal, 80)):
        p.lamp((x, y, h), w_, q, 0.5)
    stones(p, w, spread(p, 60, (-7, 7), (-6, 16), 0.6, None, 4), lambda q, n: 0.08 + 0.45 * q.random(n) ** 2.2, 4, ("#66758f", "#54627e", "#7787a4"))
    water(p, -0.42, (0.6, 6.4), (3.2, 7.4), "#2fb0c8", "#06303f", "CavePool", scale=0.6, rough=0.03)
    p.area((0, 25.5, 4.5), (0, 0, 1), 4.0, 900, "#a8e8ff")
    ex = Kit()
    ex.ball((0, 27.2, 3.0), (4.6, 0.6, 3.6), fade("#a8f0ff", "#2f9fd0", -2.0, 5.0), "planet", nu=40, nv=30, glow=0.9)
    p.key(560, "#b4e2ff", (-2.6, -4.4, 5.4), 2.4)
    p.kits["exit"] = ex
    p.spots |= {"pool": (2.8, 2.6, -150.0), "crystals": (-3.6, 1.8, 30.0)}


def strata(k, x, y, r, h, seed, cols, z0=0.0, taper=0.80, layers=10):
    """A table mountain in coloured layers."""
    g = np.random.default_rng(seed)
    n = 46
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    base = 1 + 0.20 * noise3(np.stack([np.cos(a), np.sin(a)], 1), 1.6, seed) + 0.09 * noise3(np.stack([np.cos(a), np.sin(a)], 1), 4.5, seed + 1)
    z = z0
    for i in range(layers):
        u = i / layers
        t = h / layers * g.uniform(0.75, 1.25)
        q = r * (1 + (taper - 1) * u ** 0.6) * g.uniform(0.95, 1.05) * base * (1 + 0.02 * noise3(np.stack([np.cos(a), np.sin(a), np.full(n, i * 3.0)], 1), 6, seed))
        k.slab(np.stack([np.cos(a) * q, np.sin(a) * q], 1), z - 0.02, z + t, tuple(C(cols[i % len(cols)]) * g.uniform(0.92, 1.08)), "stone", min(0.16 * r ** 0.4, t * 0.38), "xy", crease=70, at=(x, y, 0))
        z += t


@place("desert", "a red canyon: table mountains, cacti, a stone arch, a blazing sky", "noon")
def _desert(p, **o):
    g = p.rng
    p.surface, p.sound = "sand", "wind"
    p.sky = dict(az=-142, el=40, below="#d9a06a", horizon="#ffe9c4", fog=("#e8c8b0", "#ffe2b8", 14, 150, 0.72), clouds=0.32) | p.sky
    p.setup_light()

    def H(x, y):
        q = np.stack([x, y], -1)
        h = calm(p, 1.7 * fbm(q, 0.055, 3, seed=6) + 0.3 * fbm(q, 0.25, 2, seed=8), x, y, 0.3, 6.0, 0.05)
        return h + 0.028 * np.sin(x * 1.4 + y * 5.2 + 2.2 * noise3(q, 0.35, 2)) * (0.4 + 0.6 * noise3(q, 0.22, 9))
    terrain(p, H, lambda x, y, z, s: C("#e0a066") * (0.86 + 0.24 * fbm(np.stack([x, y], -1), 0.2, 3, seed=2))[:, None], floor("sand", 0.95, 0.40, 6.0, 0.012, 0.18, 0.15, grains=(0.012, 0.42)), 170, 340, 4.4)
    cols = ("#b8573a", "#d9804e", "#c4633f", "#eba46a", "#a84c36", "#dd8c58", "#f0b57c")
    k = p.kit("rocks")
    for x, y, r, h, s_ in ((-9.5, 9, 2.6, 4.2, 1), (10.5, 11, 3.2, 5.6, 2), (-22, 30, 7, 13, 3), (20, 34, 8, 15, 4), (2, 58, 9, 19, 5), (-44, 62, 14, 22, 6), (46, 70, 16, 25, 7), (-8.4, -2.0, 1.0, 1.1, 8), (8.6, 1.4, 1.2, 1.7, 9), (-14, 78, 7, 26, 10)):
        strata(k, x, y, r, h, s_, cols[s_ % 3:] + cols[:s_ % 3], p.ground(x, y) - 0.5, 0.74)
    A = np.linspace(0.02, np.pi - 0.02, 15)
    PA = np.stack([3.4 * np.cos(A), 0.4 * np.sin(2 * A), 3.9 * np.sin(A)], 1)
    arch = None
    for i in range(14):
        z = round_cone(PA[i], PA[i + 1], 1.15 - 0.55 * np.sin(A[i]), 1.15 - 0.55 * np.sin(A[i + 1]))
        arch = z if arch is None else arch.join(z, 0.2)
    lay = lambda V: np.array([C(c) for c in cols])[(np.floor(V[:, 2] * 1.9 + 0.35 * noise3(V, 0.8, 4)).astype(int)) % 7]
    k.sdf(arch.bump(lambda V: noise3(V, 1.2, 3) + 0.5 * np.sin(V[:, 2] * 12), 0.10), 0.10, lay, "stone", at=(1.0, 11.5, p.ground(1.0, 11.5) - 0.3), R=(0, 0, -12))
    t = p.kit("things")
    for x, y, h, s_ in ((-4.9, 3.5, 2.3, 1), (5.4, 4.3, 3.0, 2), (-7.0, 5.8, 1.7, 3), (7.4, 3.0, 1.4, 4), (3.0, 7.0, 1.9, 5), (-6.8, -0.8, 1.2, 6)):
        q = Kit()
        PROPS["cactus"][0](q, "#4f9d4a", h=h)
        t.join(q, (x, y, p.ground(x, y) - 0.03), (0, 0, 60 * s_))
    for x, y, r_ in ((-3.6, 3.7, 0.34), (4.3, 3.3, 0.42), (6.3, 1.4, 0.30), (-5.9, 1.8, 0.26)):      # round cacti
        a = np.linspace(0, 2 * np.pi, 66, endpoint=False)
        prof = [(r_ * np.sin(b), r_ * 0.85 * (1 - np.cos(b))) for b in np.linspace(0.02, np.pi * 0.97, 12)]
        t.lathe(prof, lambda V: C("#5fae54") * (0.72 + 0.4 * (0.5 + 0.5 * np.cos(np.arctan2(V[:, 0], V[:, 1]) * 11)))[:, None], "soft", at=(x, y, p.ground(x, y) - 0.05), sides=88, crease=80)
        t.ball((x, y, p.ground(x, y) + r_ * 1.66), (0.10, 0.10, 0.06), "#ff5f9e", "soft", nu=12, nv=7)
    stones(p, t, spread(p, 70, (-13, 13), (-6, 15), 0.6, None, 3), lambda q, n: 0.06 + 0.42 * q.random(n) ** 2.6, 3, ("#c4633f", "#dd8c58", "#a84c36", "#e6ae7c"))
    plant(p, p.kit("grass"), grass_kinds("#9a8a3a", "#e2cf74", 0.035, (0.3, 0.7, 1.0), 7), np.repeat(spread(p, 40, (-11, 11), (-5, 12), 0.9, None, 6), 9, 0) + g.normal(0, 0.05, (360, 2))[:9 * len(spread(p, 40, (-11, 11), (-5, 12), 0.9, None, 6))], lambda q, n: q.uniform(0.18, 0.5, n), 6, 24, wide=0.5)
    puffs(p, 5, 3, (120, 150), (40, 70), (12, 20))
    p.spots |= {"arch": (0.8, 6.0, 0.0), "cactus": (-3.6, 2.4, 30.0)}


@place("beach", "white sand, palms, a turquoise sea with rolling foam", "morning")
def _beach(p, **o):
    g = p.rng
    p.surface, p.sound = "sand", "sea"
    p.stage = dict(x=(-4.0, 4.0), y=(-2.6, 2.4))
    p.sky = dict(az=-146, el=42, clouds=0.55, fog=("#a8def4", "#fff0d6", 40, 420, 0.55)) | p.sky
    p.setup_light()

    def H(x, y):
        q = np.stack([x, y], -1)
        h = calm(p, 0.8 * fbm(q, 0.10, 3, seed=6), x, y, 0.3, 5.0, 0.05) * smoothstep(9, 4, y) + 0.022 * noise3(q, 1.2, 4)
        return h - 0.085 * np.clip(y - 2.0, 0, None) ** 1.25 + 0.5 * smoothstep(5, 14, np.abs(x)) * smoothstep(8, 2, y)
    wet = lambda x, y, z, s: C("#f3dcae") * (1 - 0.42 * smoothstep(-0.10, -0.42, z)[:, None]) * (0.95 + 0.10 * noise3(np.stack([x, y], -1), 0.8, 3)[:, None])
    terrain(p, H, wet, floor("beachsand", 0.95, 0.40, 7.0, 0.012, 0.14, 0.15, grains=(0.012, 0.42)), 120, 300, 4.0)
    water(p, -0.42, (-400, 400), (3.0, 700), "#12b5c4", "#0a72b4", "Sea", foam=6.2, scale=0.8, rough=0.12, spec=0.22)
    t = p.kit("things")
    for x, y, h, a, s_ in ((-5.8, 2.6, 5.2, 20, 1), (-7.6, 1.2, 4.2, 200, 2), (6.2, 2.0, 5.6, 170, 3), (8.0, 0.4, 4.4, 10, 4), (-10.5, 3.4, 5.6, 40, 5), (10.8, 2.8, 5.8, 190, 6)):
        q = Kit()
        k_palm(q, h, s_)
        t.join(q, (x, y, p.ground(x, y) - 0.05), (0, 0, a))
    q = Kit()                                                             # parasol, towel, bucket, ball
    PROPS["umbrella"][0](q, "#ff5a4d")
    t.join(q, (4.7, 2.9, p.ground(4.7, 2.9) + 0.25), (8, -10, 0), 3.0)
    t.box((3.9, 3.1, p.ground(3.9, 3.1) + 0.02), (0.52, 1.0, 0.018), "#3fb8d8", "cloth", 0.012, R=(-3, 0, 14))
    for i in range(3):
        t.box((3.9 + 0.17 * (i - 1) * 4 * np.sin(np.radians(-14)), 3.1 + 0.17 * (i - 1) * 4 * np.cos(np.radians(-14)), p.ground(3.9, 3.1) + 0.026), (0.522, 0.09, 0.018), "#fff4dc", "cloth", 0.01, R=(-3, 0, 14))
    for nm, x, y, s_, a in (("bucket", -3.7, 2.9, 1.0, 20), ("ball", 2.9, 2.75, 1.7, 0)):
        q = Kit()
        PROPS[nm][0](q, "#ff8a3c" if nm == "bucket" else PROPS[nm][1])
        t.join(q, (x, y, p.ground(x, y) + (0.27 if nm == "bucket" else 0.21)), (0, 0, a), s_)
    for i in range(16):                                                   # starfish and shells
        x, y = g.uniform(-7, 7), g.uniform(2.9, 6.0) if i % 3 else g.uniform(-3, 2)
        z = p.ground(x, y)
        if i % 4 == 0:
            t.slab(rounded(star(5, 0.17, 0.075), 0.03), -0.01, 0.035, "#ff7a4d", "bread", 0.015, "xy", at=(x, y, z), R=(0, 0, 40 * i))
        else:
            a = np.linspace(-1.1, 1.1, 15)
            O = np.concatenate([[(0, -0.03)], np.stack([0.10 * np.sin(a), 0.12 * np.cos(a)], 1)])[::-1]
            t.slab(O, 0, 0.03, lambda V: C("#ffd9c4") * (0.8 + 0.25 * np.cos(np.arctan2(V[:, 0], V[:, 1] + 0.03) * 22))[:, None], "gloss", 0.012, "xy", at=(x, y, z), R=(0, 8, 50 * i))
    stones(p, t, np.array([(-6.4, 4.4), (-7.4, 5.4), (-5.9, 5.6), (7.4, 4.8), (8.4, 5.8), (-9.2, 5.0)]), np.array([0.62, 0.9, 0.4, 0.7, 1.1, 1.2]), 3, ("#9c8f86", "#87808a"))
    plant(p, p.kit("grass"), grass_kinds("#4d8a3a", "#b7d860", 0.045), np.repeat(np.array([(-5.2, 2.2), (-6.4, 1.4), (5.6, 1.5), (7.0, 1.1), (-8.0, 0.2), (8.6, -0.4)]), 26, 0) + g.normal(0, 0.28, (156, 2)), lambda q, n: q.uniform(0.35, 0.95, n), 6, 20, wide=0.8)
    isl = p.kit("island")
    isl.sdf(ellipsoid((0, 0, 0), (9, 5, 3.2)).bump(lambda P: noise3(P, 0.35, 2), 0.8), 0.6, lambda V: np.where((V[:, 2] > 1.1 + 0.5 * noise3(V, 0.4, 3))[:, None], C("#5fae4a"), C("#e8cf9c")), "matte", at=(-24, 74, -0.8))
    for dx, s_ in ((-2, 7), (1.5, 8), (4, 9)):
        q = Kit()
        k_palm(q, 7.0, s_)
        isl.join(q, (-24 + dx, 74, 1.4), (0, 0, 70 * s_))
    b = Kit()                                                             # a sailing boat
    b.sdf(ellipsoid((0, 0, 0), (2.4, 0.8, 0.8)).cut(rounded_box((0, 0, 1.0), (3, 2, 0.85), 0.05), 0.05), 0.12, "#e8503a", "paint")
    b.cyl((0.1, 0, 0), (0.1, 0, 5.0), 0.07, 0.05, WOOD, "wood", 0.01, 8)
    b.slab(np.array([(0.25, 0.6), (2.0, 0.7), (0.25, 4.8)]), -0.03, 0.03, "#ffffff", "cloth", 0.01)
    b.slab(np.array([(-1.7, 0.7), (-0.05, 0.7), (-0.05, 4.2)]), -0.03, 0.03, "#ffd23f", "cloth", 0.01)
    ob = b.build("SET_boat", p.coll)
    p.movers.append(lambda fr, t: bake_object(ob, fr, np.stack([16 + 0.25 * t, np.full(len(t), 52.0), -0.35 + 0.10 * np.sin(t * 1.2)], 1), rot_xyz(np.stack([0 * t, 3.5 * np.sin(t * 0.9), 0 * t + 12], 1))))
    puffs(p, 9, 4, (150, 220), (16, 60), (18, 34))
    p.spots |= {"water": (0.0, 2.4, 180.0), "towel": (3.2, 1.8, -20.0)}


@place("meadow", "rolling green hills with wild flowers, trees, a fence and a windmill", "morning")
def _meadow(p, **o):
    g = p.rng
    p.setup_light(fog=1.6)

    def H(x, y):
        q = np.stack([x, y], -1)
        h = calm(p, 1.6 * fbm(q, 0.06, 3, seed=2) + 0.25 * fbm(q, 0.30, 3, seed=5), x, y, 0.4, 7.0, 0.06)
        return h + 0.02 * noise3(q, 1.8, 7) + 6.0 * np.exp(-(((x + 20) / 15) ** 2 + ((y - 38) / 12) ** 2)) + 7.5 * np.exp(-(((x - 24) / 17) ** 2 + ((y - 50) / 14) ** 2)) + 9 * np.exp(-(((x + 4) / 26) ** 2 + ((y - 80) / 16) ** 2))
    path = lambda x, y: np.exp(-((x - 2.2 * np.sin(y * 0.16) - 0.4) / (0.95 + 0.03 * np.clip(y, 0, 30))) ** 4) * smoothstep(-14, -4, y) * smoothstep(34, 20, y)

    def col(x, y, z, s):
        q = np.stack([x, y], -1)
        k = np.clip(0.5 + 1.2 * fbm(q, 0.18, 4, seed=5), 0, 1)[:, None]
        c = C("#4f9a34") * (1 - k) + C("#93cc48") * k
        w = path(x, y)[:, None]
        return c * (1 - w) + C("#d2ab74") * w
    terrain(p, H, col, floor("lawn", 0.93, 0.7, 4.2, 0.03, 0.24, 0.15, clods=(0.075, 0.70)), 130, 360, 4.2)
    k = p.kit("grass")
    tuf = grass_kinds("#3f8a2c", "#b3e058", 0.075, (0.25, 0.5, 0.8, 1.1), 6)
    P_ = np.stack([g.uniform(-14, 14, 9000), g.uniform(-7, 17, 9000)], 1)
    P_ = P_[(path(P_[:, 0], P_[:, 1]) < 0.3) & (g.random(9000) < 0.25 + 0.75 * smoothstep(0, 3.5, outside(p, P_[:, 0], P_[:, 1])))]
    plant(p, k, tuf, P_, lambda q, n: q.uniform(0.10, 0.34, n) * (0.7 + 0.6 * smoothstep(0, 5, outside(p, P_[:, 0], P_[:, 1]))), 1, 16, wide=0.42)
    turf(p, lambda x, y: path(x, y) < 0.12, "#3f8a2c", "#b3e058", xr=(-14, 14), yr=(-6.5, 15))
    f = p.kit("flowers")
    kinds = flower_kinds(["#ffffff", "#ff6f8f", "#ffd23f", "#a07bff", "#ff8a3c"], 8, 1.0, 0.15)
    P_ = np.stack([g.uniform(-12, 12, 900), g.uniform(-6, 14, 900)], 1)
    P_ = P_[(path(P_[:, 0], P_[:, 1]) < 0.1) & (outside(p, P_[:, 0], P_[:, 1]) > 0.5) & (noise3(P_, 0.35, 8) > 0.05)]
    plant(p, f, kinds, P_, lambda q, n: q.uniform(0.28, 0.62, n), 2, 10)
    t = p.kit("things")
    tr = []
    for i in range(3):
        q = Kit()
        k_tree(q, 4.2, i, "#2f7a34", "#93cf4a", leaf=0.17, dense=0.8)
        tr.append(q)
    T = np.concatenate([[(-6.4, 5.0), (7.0, 6.4), (-10, 9.5), (11.5, 11)], spread(p, 40, (-50, 50), (18, 70), 4.5, lambda x, y: path(x, y) < 0.05, 5)])
    s = np.concatenate([[1.05, 1.25, 1.1, 1.3], g.uniform(0.9, 1.6, len(T) - 4)])
    Z = p.ground(T[:, 0], T[:, 1])
    for i in range(3):
        t.stamp(tr[i], np.concatenate([T[i::3], Z[i::3, None]], 1), upright(len(T[i::3]), g, s[i::3], 2), 1 + g.uniform(-0.12, 0.12, (len(T[i::3]), 1)) * np.ones((1, 3)), g.uniform(0, 6, len(T[i::3])))
    for i in range(18):                                                   # fence along the back
        x = -11.5 + i * 1.02
        if abs(x - 1.2) < 0.9:
            continue
        q = Kit()
        PROPS["fence"][0](q, "#fbf6ea")
        t.join(q, (x, 4.2 + 0.25 * np.sin(x * 0.5), p.ground(x, 4.2)), (0, 0, -6 * np.cos(x * 0.5)), 1.02)
    for x, y, c, s_ in ((-4.8, 3.3, "#ff77aa", 1), (5.0, 3.5, None, 2), (6.3, 2.2, "#ffffff", 3), (-6.0, 1.6, None, 4)):
        q = Kit()
        k_bush(q, 0.62, s_, flowers=c)
        t.join(q, (x, y, p.ground(x, y) - 0.06))
    m = p.kit("mill")                                                     # windmill on its hill
    x, y = -18.0, 37.0
    z = p.ground(x, y) - 0.4
    m.lathe([(0, 0), (1.9, 0), (1.25, 5.6), (1.35, 5.7), (1.35, 5.9), (0, 5.9)], "#f4e8d2", "matte", at=(x, y, z), sides=36, glow=1.2)
    m.lathe([(1.5, 5.85), (1.1, 6.9), (0.4, 7.6), (0, 7.7)], "#c04c36", "clay", at=(x, y, z), sides=36, glow=1.2)
    m.box((x, y - 1.85, z + 0.95), (0.42, 0.10, 0.95), "#7a4a28", "wood", 0.05)
    wh = Kit()
    for a in range(4):
        R = euler(0, 90 * a, 0)
        wh.box(R @ np.array([0, 0, 1.9]), (0.06, 0.06, 1.9), DARKWOOD, "wood", 0.02, R=R)
        wh.box(R @ np.array([0.34, 0, 2.25]), (0.30, 0.03, 1.45), "#fffaf0", "cloth", 0.02, R=R)
    wh.ball((0, -0.1, 0), 0.22, "#d8503a", "paint")
    o_ = wh.build("SET_millwheel", p.coll)
    p.movers.append(lambda fr, t: bake_object(o_, fr, np.tile([x, y - 1.75, z + 6.3], (len(t), 1)), rot_xyz(np.stack([0 * t, 26 * t, 0 * t], 1))))
    q = Kit()
    PROPS["house"][0](q, "#ffe3b0")
    t.join(q, (15.5, 27.0, p.ground(15.5, 27.0) - 0.2), (0, 0, -24), 1.7)
    puffs(p, 10, 5, (120, 170), (24, 60), (14, 26))
    p.spots |= {"path": (0.4, 2.6, 0.0), "tree": (-4.6, 2.4, 25.0)}


@place("room", "a child's bedroom with a window, a bed, shelves full of toys", "indoor")
def _room(p, wall="#8fd0e8", **o):
    g = p.rng
    p.surface, p.sound, p.view, p.reach = "wood", "room", (-30, 30), 8.5
    p.stage = dict(x=(-2.9, 2.9), y=(-2.4, 1.9))
    night = p.mood in ("night", "dusk", "storm", "neon")
    if p.mood == "indoor":
        p.sky = dict(az=-24, el=30, sun=4.2, air=0.80) | p.sky
    p.setup_light(fog=False)
    k = p.kit("walls")
    for i in range(22):
        k.box((-5.25 + 0.5 * i, -2.6, -0.05), (0.247, 7.2, 0.05), tuple(C("#c08a56") * g.uniform(0.86, 1.08)), "joist", 0.012, segs=1, glow=1.6)
    yb, H_ = 3.9, 4.2
    x0, x1, z0, z1 = -1.05, 1.35, 1.25, 3.05                              # the window
    W = [(-5.4, x0, 0, H_), (x1, 5.4, 0, H_), (x0, x1, 0, z0), (x0, x1, z1, H_)]
    for a, b, c, d in W:
        k.block(((a + b) / 2, yb + 0.10, (c + d) / 2), ((b - a) / 2, 0.10, (d - c) / 2), wall, "matte")
    for i in range(27):                                                   # wallpaper stripes
        x = -5.2 + 0.4 * i
        for a, b in ((0.75, H_),) if not (x0 - 0.1 < x < x1 + 0.1) else ((0.75, z0), (z1, H_)):
            k.block((x, yb - 0.002, (a + b) / 2), (0.10, 0.004, (b - a) / 2), pale(wall, 0.35), "matte")
    for sd in (1, -1):
        k.block((sd * 5.35, -2.4, H_ / 2), (0.10, 6.4, H_ / 2), pale(wall, 0.12), "matte")
        k.box((sd * 5.22, -2.4, 0.36), (0.05, 6.4, 0.38), "#fbf7ee", "paint", 0.02, segs=1)
    k.box((0, yb - 0.04, 0.36), (5.3, 0.05, 0.38), "#fbf7ee", "paint", 0.02, segs=1)
    k.box((0, yb - 0.07, 0.76), (5.3, 0.06, 0.035), "#ffffff", "paint", 0.02, segs=1)
    k.block((0, -2.4, H_ + 0.08), (5.4, 6.4, 0.08), "#f7f1e4", "matte")
    cx, cz, hw, hh = (x0 + x1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, (z1 - z0) / 2
    for a, b, c, d in ((cx, z0, hw + 0.12, 0.07), (cx, z1, hw + 0.12, 0.07), (cx, cz, hw, 0.035)):
        k.box((a, yb - 0.02, b), (c, 0.12, d), "#ffffff", "paint", 0.02)
    for a in (x0, cx, x1):
        k.box((a, yb - 0.02, cz), (0.07 if a != cx else 0.035, 0.12, hh), "#ffffff", "paint", 0.02)
    k.box((cx, yb - 0.17, z0 - 0.02), (hw + 0.25, 0.18, 0.04), "#ffffff", "paint", 0.02)
    for sd in (1, -1):                                                    # curtains
        n, m = 40, 12
        U, V_ = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m), indexing="ij")
        pinch = 1 - 0.45 * np.exp(-((V_ - 0.38) / 0.16) ** 2)
        X = cx + sd * (hw + 0.42 - U * 0.72 * pinch)
        P_ = np.stack([X, yb - 0.24 + 0.05 * np.sin(U * 30), z0 - 0.45 + V_ * (z1 - z0 + 0.75)], -1).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
        k.put(P_, [np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1], -1).reshape(-1, 4)], "#ffb84a", "cloth")
    k.cyl((cx - hw - 0.7, yb - 0.24, z1 + 0.32), (cx + hw + 0.7, yb - 0.24, z1 + 0.32), 0.03, 0.03, DARKWOOD, "plank", 0.01, 10)
    t = p.kit("things")

    def put(name, x, y, z=0.0, turn=0.0, size=1.0, colour=None, low=0.0, **s):
        q = Kit()
        PROPS[name][0](q, colour or PROPS[name][1], **s)
        t.join(q, (x, y, z + low * size), (0, 0, turn), size)
    put("bed", -4.0, 2.35, size=1.25, colour="#ff7a5c")
    put("table", 4.15, 3.2, size=1.15, w=0.85)
    put("chair", 3.8, 2.35, turn=170, size=1.15, colour="#5b8cff")
    t.lathe([(0, 0), (0.14, 0), (0.14, 0.02), (0.025, 0.04), (0.02, 0.40)], "#ff5a4d", "paint", at=(4.75, 3.35, 0.65), sides=22)
    t.lathe([(0.20, 0.32), (0.09, 0.56), (0.08, 0.56)], "#ffd86a", "glow" if night else "paint", at=(4.75, 3.35, 0.65), sides=26, glow=4)
    if night:
        p.lamp((4.7, 3.2, 1.15), 60, "#ffc07a", 0.15)
    for z in (1.35, 2.15, 2.95):                                          # shelves with books and toys
        t.box((3.55, yb - 0.22, z), (1.25, 0.24, 0.035), WOOD, "plank", 0.02, glow=2.0)
        x = 2.42
        while x < 4.7:
            if g.random() < 0.70:
                w, h = g.uniform(0.035, 0.065), g.uniform(0.22, 0.34)
                t.box((x + w, yb - 0.24, z + 0.035 + h), (w * 0.95, 0.15, h), ["#e4572e", "#2f7fb8", "#ffc02e", "#3fa36a", "#8a5cff", "#f7f1e4", "#ff7fae"][g.integers(7)], "cloth", 0.008, segs=1)
                x += 2 * w + 0.006
            else:
                r_ = g.uniform(0.13, 0.19)
                t.ball((x + r_, yb - 0.30, z + 0.035 + r_), r_, ["#ff5a4d", "#46c8ff", "#ffd23f"][g.integers(3)], "gloss", nu=20, nv=12)
                x += 2 * r_ + 0.05
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)                      # rug
    for r_, c, z in ((1.75, "#ff8a5c", 0.012), (1.42, "#fff0d8", 0.018), (1.10, "#54b8c8", 0.024), (0.72, "#ffd23f", 0.030)):
        t.slab(np.stack([np.cos(a) * r_ * 1.25, np.sin(a) * r_], 1), 0, z, c, "cloth", 0.005, "xy", at=(0.1, 0.1, 0))
    p.H = lambda x, y: np.where(((x - 0.1) / 2.19) ** 2 + ((y - 0.1) / 1.75) ** 2 < 1, 0.03 - 0.018 * np.clip(np.hypot((x - 0.1) / 1.25, y - 0.1) / 1.75, 0, 1), 0.0)
    put("ball", -2.5, 2.3, size=1.5, low=0.13)
    put("rocket_ship", 2.55, 2.85, h=1.0)
    for i, (x, y, z, c) in enumerate(((-1.9, 2.9, 0.15, "#ff5a4d"), (-1.52, 2.95, 0.15, "#46b8ff"), (-1.72, 2.92, 0.45, "#ffd23f"))):
        t.box((x, y, z), (0.15, 0.15, 0.15), c, "paint", 0.03, R=(0, 0, 20 * i))
        letters(t, "ABC"[i], 0.22, "#ffffff", "paint", at=(x, y - 0.155, z), depth=0.004) if i != 1 else None
    for x, z, c, s_ in ((-2.9, 2.75, "#ffd23f", 0), (-1.75, 2.35, "#ff7fae", 1)):  # pictures on the wall
        t.box((x, yb - 0.03, z), (0.42, 0.03, 0.54), "#ffffff", "paint", 0.02)
        t.box((x, yb - 0.055, z), (0.36, 0.02, 0.48), c, "paper", 0.01, segs=1)
        if s_:
            t.slab(star(5, 0.24, 0.11), 0, 0.03, "#ffffff", "paint", 0.008, at=(x, yb - 0.07, z))
        else:
            q = Kit()
            PROPS["rocket_ship"][0](q, "#f3f4f7", h=0.62)
            t.join(q, (x, yb - 0.10, z - 0.30), (0, 14, 0), (1.0))
    out = p.kit("outside")                                                # trees behind the window
    for i in range(5):
        q = Kit()
        k_tree(q, 4.5, i, dense=0.5, leaf=0.22)
        out.join(q, (-7 + 3.6 * i, 14 + 2 * (i % 2), -1.2))
    out.block((0, 22, -1.4), (40, 14, 0.2), "#7fbf4a", "matte")
    if not night:
        p.area((cx, yb + 0.5, cz + 0.2), (0, 0, 0.4), 2.2, 260, "#dff1ff", 1.8)
    p.area((0, -1.5, H_ - 0.1), (0, 0.5, 0), 3.2, 90 if not night else 26, "#fff0dc" if not night else "#8fb0ff", 2.4)
    p.light["fill"] = 0.6 if not night else 0.9
    p.seats = {"bed": (-3.55, 1.6, 0.46, 30.0), "chair": (3.8, 2.3, 0.42, 0.0)}
    p.spots |= {"window": (0.2, 1.8, 180.0), "bed": (-2.6, 1.4, 40.0)}


@place("lab", "a secret laboratory: bubbling tanks, screens, pipes", "indoor")
def _lab(p, liquid="#46ff9a", **o):
    g = p.rng
    p.surface, p.sound, p.view, p.reach = "metal", "lab", (-36, 36), 9.0
    p.sky = dict(sun=0.0, air=0.35, zenith="#22344a", mid="#2f4a63", horizon="#4a6a84", below="#22303f", clouds=0.0, fog=("#3a6a7c", "#5a92a0", 9, 60, 0.6)) | p.sky
    p.setup_light()
    k = p.kit("walls")
    for i in range(-5, 6):
        for j in range(-6, 5):
            k.box((i * 1.2, j * 1.2, -0.03), (0.592, 0.592, 0.03), tuple(C("#c4d2da" if (i + j) % 2 else "#a9bcc8") * g.uniform(0.94, 1.03)), "tile", 0.015, segs=1, glow=1.0)
    yb = 5.4
    for i in range(-3, 4):
        for z in (0.95, 2.85, 4.75):
            k.box((i * 1.95, yb, z), (0.955, 0.10, 0.93), tuple(C("#7f97a8") * g.uniform(0.94, 1.05)), "paint", 0.05, segs=1)
    for sd in (1, -1):
        for j in range(6):
            for z in (0.95, 2.85, 4.75):
                k.box((sd * 6.7, yb - 0.98 - 1.95 * j, z), (0.10, 0.955, 0.93), tuple(C("#6f8798") * g.uniform(0.94, 1.05)), "paint", 0.05, segs=1)
    for i in range(34):                                                   # warning stripe along the floor
        k.box((-6.4 + i * 0.39, yb - 0.55, 0.012), (0.13, 0.10, 0.012), "#ffc02e" if i % 2 else INK, "paint", 0.004, R=(0, 0, 0), segs=1)
    t = p.kit("things")
    bub = []
    for x, c, h in ((-4.6, liquid, 3.0), (-2.9, "#46d8ff", 2.6), (4.7, "#c56bff", 3.0)):
        y = 4.1
        t.lathe([(0, 0), (0.80, 0), (0.82, 0.05), (0.74, 0.34), (0.70, 0.38), (0, 0.38)], "#4a5a6a", "paint", at=(x, y, 0), sides=36)
        t.lathe([(0, 0), (0.70, 0), (0.74, 0.05), (0.80, 0.34), (0.76, 0.45), (0.30, 0.55), (0, 0.55)], "#4a5a6a", "paint", at=(x, y, 0.38 + h), sides=36)
        t.lathe([(0.66, 0.38), (0.66, 0.38 + h)], (0.86, 0.97, 0.98), "glass", at=(x, y, 0), sides=40)
        t.lathe([(0.60, 0.38), (0.60, 0.30 + h * 0.88), (0, 0.30 + h * 0.88)], fade(dark(c, 0.35), c, 0.3, h), "glow", at=(x, y, 0), sides=36, glow=1.7)
        t.ring((x, y, 0.40), (0, 0, 1), 0.70, 0.035, c, "glow", 40, 8, glow=4)
        t.tube(curve([(x, y, h + 0.9), (x, y, h + 1.5), (x + 0.5, y + 0.6, h + 1.8), (x + 0.6, yb, h + 1.8)], 14), 0.12, "#93a7b6", "metal", 12)
        p.lamp((x, y - 1.0, 1.9), 70, c, 0.5)
        for i in range(7):
            bub.append((x + g.uniform(-0.4, 0.4), y - 0.55 + g.uniform(0, 0.12), g.uniform(0, 1), g.uniform(0.35, 0.8), h, g.uniform(0.03, 0.08), c))
    bs = []
    for i, (x, y, u, v, h, r_, c) in enumerate(bub):
        q = Kit()
        q.ball((0, 0, 0), r_, pale(c, 0.65), "glow", nu=12, nv=8, glow=2.6)
        bs.append(q.build(f"SET_bubble_{i}", p.coll))

    def go(fr, tt):
        for o_, (x, y, u, v, h, r_, c) in zip(bs, bub):
            f = (u + v * tt / h) % 1.0
            bake_object(o_, fr, np.stack([x + 0.05 * np.sin(tt * 4 + u * 9), np.full(len(tt), y), 0.45 + f * h * 0.80], 1), None, np.clip(np.minimum(f, 1 - f) * 12, 0, 1))
    p.movers.append(go)
    t.box((0.9, yb - 0.25, 2.7), (1.75, 0.12, 1.05), "#2b3846", "paint", 0.08)  # big screen
    t.box((0.9, yb - 0.375, 2.7), (1.62, 0.02, 0.93), "#0b3a4a", "glow", 0.02, segs=1, glow=2.4)
    xs = np.linspace(-1.45, 1.45, 90)
    for a, b, z in (("#46ffc0", 9, 2.95), ("#ffb03a", 14, 2.45)):
        t.tube(np.stack([0.9 + xs, 0 * xs + yb - 0.405, z + 0.16 * np.sin(xs * b) * np.exp(-xs ** 2 * 0.6)], 1), 0.013, a, "glow", 6, glow=4)
    q = Kit()                                                             # desk with instruments
    q.slab(np.array([(-1.5, 0), (1.5, 0), (1.5, 0.66), (1.4, 0.82), (-1.4, 0.82), (-1.5, 0.66)]), 0, 0.7, "#8ea2b2", "paint", 0.04)
    q.box((0, -0.42, 0.87), (1.42, 0.40, 0.05), "#d9e3ea", "paint", 0.04, R=(20, 0, 0))
    for j in range(22):
        at, cc, w = np.array([-1.25 + 0.115 * j, -0.52 + 0.17 * (j % 3), 0.885 + 0.062 * (j % 3)]), ["#ffb03a", "#46d8ff", "#ff5a5a", "#6dff9a"][g.integers(4)], j % 4
        if w < 3:
            p.kit(f"blink{w}").box(at + [0.9, 4.6, 0.002], (0.033, 0.027, 0.019), cc, "glow", 0.008, R=(20, 0, 0), segs=1, glow=3)
        q.box(at, (0.032, 0.026, 0.018), dark(cc, 0.35) if w < 3 else cc, "gloss" if w < 3 else "glow", 0.008, R=(20, 0, 0), segs=1, glow=3)
    t.join(q, (0.9, 4.6, 0))
    for nm, x, y, s_, a, kw in (("table", 4.9, 1.2, 1.25, 90, {}), ("potion", 4.7, 0.8, 2.0, 0, {}), ("jar", 5.0, 1.5, 2.0, 0, {}), ("bottle", 4.75, 1.85, 1.9, 0, {}), ("barrel", -5.5, 1.6, 1.25, 0, {}), ("barrel", -5.6, 0.7, 1.1, 40, {}), ("crate", -5.4, -0.6, 1.25, 12, {})):
        q = Kit()
        PROPS[nm][0](q, {"jar": "#ff7ad0", "bottle": "#ffb03a", "potion": liquid}.get(nm, PROPS[nm][1]), **kw)
        low = {"potion": 0.075, "jar": 0.10, "bottle": 0.11}.get(nm, 0) * s_
        t.join(q, (x, y, low + (0.55 * 1.25 if low else 0)), (0, 0, a), s_)
    for x in (-2.6, 2.6):
        k.box((x, 0.5, 5.55), (0.30, 3.6, 0.05), "#eafcff", "glow", 0.03, segs=1, glow=5)
        p.area((x, 0.2, 5.4), (x * 0.4, 0.4, 0), 1.0, 260, "#e4f6ff", 5.0)
    p.key(420, "#ecf8ff", (-2.8, -5.6, 5.0), 3.0)
    p.light["dir"] = unit(np.array([-0.4, -0.7, 0.7]))
    p.spots |= {"desk": (0.9, 2.6, 180.0), "tanks": (-3.6, 2.4, 160.0)}


@place("park", "a city park: path, benches, trees, a pond and a slide", "morning")
def _park(p, **o):
    g = p.rng
    p.setup_light(fog=1.8)

    def H(x, y):
        q = np.stack([x, y], -1)
        h = calm(p, 0.9 * fbm(q, 0.07, 3, seed=2), x, y, 0.4, 7.0, 0.04)
        return h + 0.015 * noise3(q, 1.8, 7) - 1.1 * np.exp(-((((x + 9.5) / 4.6) ** 2 + ((y - 9.5) / 3.0) ** 2) ** 2))
    way = lambda x, y: smoothstep(1.25, 1.12, np.abs(y - 0.35 - 0.7 * np.sin(x * 0.22)))

    def col(x, y, z, s):
        k = np.clip(0.5 + 1.2 * fbm(np.stack([x, y], -1), 0.16, 4, seed=5), 0, 1)[:, None]
        w = way(x, y)[:, None]
        return (C("#4f9a34") * (1 - k) + C("#8fcb48") * k) * (1 - w) + C("#e0c391") * w
    terrain(p, H, col, floor("parklawn", 0.93, 0.7, 4.4, 0.025, 0.24, 0.15, clods=(0.075, 0.75)), 110, 420, 4.4)
    k = p.kit("grass")
    P_ = np.stack([g.uniform(-13, 13, 5000), g.uniform(-6, 15, 5000)], 1)
    P_ = P_[(way(P_[:, 0], P_[:, 1]) < 0.02) & (p.ground(P_[:, 0], P_[:, 1]) > -0.25)]
    plant(p, k, grass_kinds("#3f8a2c", "#a8d852", 0.075, (0.25, 0.5, 0.8, 1.1), 6), P_, lambda q, n: q.uniform(0.07, 0.20, n), 1, 16, wide=0.36)
    turf(p, lambda x, y: way(x, y) < 0.05)
    water(p, -0.30, (-14.5, -4.6), (6.2, 12.8), "#4fb8c8", "#1c5f7c", "Pond", scale=0.7)
    t = p.kit("things")

    def put(name, x, y, turn=0.0, size=1.0, colour=None, **s):
        q = Kit()
        PROPS[name][0](q, colour or PROPS[name][1], **s)
        t.join(q, (x, y, p.ground(x, y)), (0, 0, turn), size)
    put("bench", -3.3, 2.6, 6, 1.35)
    put("bench", 3.9, 2.8, -8, 1.35)
    put("trash_can", -1.6, 2.75, 0, 1.0, "#5f9a6a")
    put("lamp_post", -5.4, 2.9, 0, 1.0, "#2f4a48", h=3.4, on=p.lit)
    put("lamp_post", 6.2, 3.1, 0, 1.0, "#2f4a48", h=3.4, on=p.lit)
    if p.lit:
        p.lamp((-5.4, 2.4, 3.2), 220, "#ffd08a", 0.2)
        p.lamp((6.2, 2.6, 3.2), 220, "#ffd08a", 0.2)
    tr = []
    for i in range(3):
        q = Kit()
        k_tree(q, 4.6, i, *(("#2f7a34", "#93cf4a"), ("#3a8a3a", "#a8d84a"), ("#c4632a", "#ffb84a"))[i], leaf=0.17, dense=0.85)
        tr.append(q)
    T = np.concatenate([[(-7.4, 4.4), (8.2, 5.2), (1.0, 7.6), (-3.8, 13.5), (5.6, 11.0)], spread(p, 34, (-38, 38), (15, 44), 4.0, None, 5)])
    s = np.concatenate([[1.1, 1.2, 1.15, 1.2, 1.3], g.uniform(1.0, 1.7, len(T) - 5)])
    Z = p.ground(T[:, 0], T[:, 1])
    for i in range(3):
        t.stamp(tr[i], np.concatenate([T[i::3], Z[i::3, None]], 1), upright(len(T[i::3]), g, s[i::3], 2), None, g.uniform(0, 6, len(T[i::3])))
    for x, y, c, s_ in ((-6.6, 1.9, "#ff77aa", 1), (5.4, 4.0, "#ffffff", 2), (7.6, 2.4, "#ffd23f", 3), (-1.9, 4.6, None, 4), (0.4, 4.4, "#ff77aa", 5)):
        q = Kit()
        k_bush(q, 0.66, s_, flowers=c)
        t.join(q, (x, y, p.ground(x, y) - 0.05))
    x, y = 5.2, 7.6                                                       # slide
    z = p.ground(x, y)
    n = 26
    s_ = np.linspace(0, 1, n)
    P0 = np.stack([x - 3.6 * s_, np.full(n, y), z + 2.05 - 1.95 * smoothstep(0.02, 0.92, s_) + 0.10 * s_], 1)
    for dy, h in ((0, 0.0), (0.36, 0.16), (-0.36, 0.16)):
        if dy:
            t.tube(P0 + [0, dy, h * 0.6], 0.075, "#ffcf33", "paint", 10)
        else:
            V = np.concatenate([P0 + [0, d, 0] for d in (-0.36, 0.36)])
            i = np.arange(n - 1)
            t.put(V, [np.stack([i, i + n, i + n + 1, i + 1], 1)[:, ::-1]], "#ffb52e", "gloss")
    t.box((x + 0.42, y, z + 2.02), (0.45, 0.42, 0.05), "#e8503a", "paint", 0.03)
    for dx in (0.05, 0.82):
        for dy in (0.36, -0.36):
            t.cyl((x + dx, y + dy, z), (x + dx, y + dy, z + 2.9), 0.05, 0.05, "#3f7fd8", "paint", 0.01, 12)
    for i in range(6):
        t.cyl((x + 0.84, y - 0.34, z + 0.3 + 0.32 * i), (x + 0.84, y + 0.34, z + 0.3 + 0.32 * i), 0.035, 0.035, "#3f7fd8", "paint", 0.005, 8)
    t.lathe([(0.75, 0), (0.05, 0.75), (0, 0.76)], "#e8503a", "paint", at=(x + 0.43, y, z + 2.85), sides=4, crease=10)
    far = p.kit("far")
    towers(p, far, [(g.uniform(-60, 60), g.uniform(62, 90), g.uniform(3, 5), 3.5, g.uniform(10, 32)) for _ in range(30)], 0.5 if p.lit else 0.0, 7)
    puffs(p, 8, 6, (120, 160), (26, 56), (13, 24))
    p.spots |= {"bench": (-3.2, 1.9, 0.0), "pond": (-3.4, 2.4, 120.0)}
    p.seats = {"bench": (-3.3, 2.5, p.ground(-3.3, 2.5) + 0.49, 6.0), "bench2": (3.9, 2.7, p.ground(3.9, 2.7) + 0.49, -8.0)}
    p.surface = "grass"


@place("studio", "a plain coloured backdrop without corners (colour='#ffcf4a')", "indoor")
def _studio(p, colour="#ffcf4a", glow=True, **o):
    p.surface, p.sound, p.view = "wood", "room", (-60, 60)
    p.sky = dict(sun=2.4, az=-142, el=46, soft=12, air=0.60, zenith=pale(colour, 0.55), mid=pale(colour, 0.55), horizon=pale(colour, 0.55), below=pale(colour, 0.3), clouds=0.0) | p.sky
    p.setup_light(fog=False)
    n, m = 60, 60
    X, A = np.meshgrid(np.linspace(-45, 45, n), np.linspace(0, 1, m), indexing="ij")
    s = A * 60
    y = np.where(s < 28, -20 + s, np.where(s < 40, 8 + 7.64 * np.sin((s - 28) / 7.64), 8 + 7.64))
    z = np.where(s < 28, 0, np.where(s < 40, 7.64 * (1 - np.cos((s - 28) / 7.64)), 7.64 + (s - 40)))
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    p.kit("backdrop").put(np.stack([X, y, z], -1).reshape(-1, 3), [np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1], -1).reshape(-1, 4)], dark(colour, 0.80), "backdrop")
    if glow:
        p.area((0, 3.0, 6.5), (0, 15, 3.5), 6.0, 520, pale(colour, 0.4))
    p.light["fill"] = 0.35


@place("village", "a Bangladeshi village: tin-roofed houses, banana trees, a pond, straw", "morning")
def _village(p, **o):
    g = p.rng
    p.sound = "meadow"
    p.setup_light(fog=1.5)

    def H(x, y):
        q = np.stack([x, y], -1)
        h = calm(p, 0.7 * fbm(q, 0.08, 3, seed=2), x, y, 0.4, 7.0, 0.05)
        return h + 0.014 * noise3(q, 1.8, 7) - 1.2 * np.exp(-((((x - 10.5) / 4.8) ** 2 + ((y - 8.5) / 3.2) ** 2) ** 2))
    yard = lambda x, y: smoothstep(0.55, 0.40, np.hypot(x / 9.0, (y - 0.5) / 6.4) * 0.5 + 0.05 * noise3(np.stack([x, y], -1), 0.5, 3))

    def col(x, y, z, s):
        k = np.clip(0.5 + 1.2 * fbm(np.stack([x, y], -1), 0.16, 4, seed=5), 0, 1)[:, None]
        w = yard(x, y)[:, None]
        return (C("#4c9632") * (1 - k) + C("#8fcb48") * k) * (1 - w) + C("#cfa673") * (0.92 + 0.1 * k) * w
    terrain(p, H, col, floor("yard", 0.93, 0.6, 4.0, 0.025, 0.24, 0.18, clods=(0.10, 0.35), grains=(0.016, 0.55), cracks=(0.9, 0.018)), 110, 360, 4.2)
    water(p, -0.32, (5.2, 15.6), (5.0, 12.2), "#5fae9a", "#235f5a", "VillagePond", scale=0.6)
    t = p.kit("houses")

    def hut(x, y, turn, w, wall, roof, tin):
        q = Kit()
        h, d = 1.75, 1.25
        q.box((0, 0, 0.12), (w + 0.45, d + 0.55, 0.14), "#b0825a", "clay", 0.06, glow=1.6)
        q.box((0, 0, 0.2 + h / 2), (w, d, h / 2), wall, "clay", 0.05, glow=1.2)
        q.box((-w * 0.30, -d - 0.02, 0.92), (0.36, 0.05, 0.72), "#4f8a8f", "wood", 0.02)
        for i in range(2):
            q.box((-w * 0.30 - 0.17 + 0.34 * i, -d - 0.065, 0.92), (0.155, 0.02, 0.66), "#3f7a80", "wood", 0.015, segs=1)
        q.box((w * 0.42, -d - 0.02, 1.12), (0.34, 0.05, 0.32), "#3f7a80", "wood", 0.02)
        for i in range(5):
            q.cyl((w * 0.42 - 0.26 + 0.13 * i, -d - 0.08, 0.82), (w * 0.42 - 0.26 + 0.13 * i, -d - 0.08, 1.42), 0.014, 0.014, INK, "metal", 0.002, 7)
        for sx in (-w - 0.25, 0.1, w + 0.25):
            q.cyl((sx, -d - 0.62, 0.22), (sx, -d - 0.62, 1.72), 0.05, 0.05, "#a8813f", "wood", 0.01, 10)
        n = 46 if tin else 16
        for sd in (1, -1):
            X = np.linspace(-w - 0.45, w + 0.45, n * (6 if tin else 3))
            v = np.linspace(0, 1, 6)
            XX, VV = np.meshgrid(X, v, indexing="ij")
            wave = 0.022 * np.sin(XX * 30) if tin else 0.03 * noise3(np.stack([XX, VV * 3], -1), 3.0, 4)
            Y = sd * (0.02 + VV * (d + (0.85 if sd < 0 else 0.40)))
            Z = 0.2 + h + 1.05 - VV * (1.22 if sd < 0 else 1.12) - (0 if tin else 0.10 * VV ** 2) + wave
            P_ = np.stack([XX, Y, Z], -1).reshape(-1, 3)
            i, j = np.meshgrid(np.arange(len(X) - 1), np.arange(5), indexing="ij")
            F_ = np.stack([i * 6 + j, i * 6 + j + 1, (i + 1) * 6 + j + 1, (i + 1) * 6 + j], -1).reshape(-1, 4)
            c = C(roof) * (0.82 + 0.25 * noise3(P_, 1.4, 5) + (0.0 if tin else 0.16 * np.sin(P_[:, 0] * 46)))[:, None]
            q.put(P_, [F_ if sd < 0 else F_[:, ::-1]], np.clip(c, 0, 1), "paint" if tin else "thatch", glow=1.0)
            if not tin:
                q.put(P_ - [0, 0, 0.12], [F_ if sd > 0 else F_[:, ::-1]], C(roof) * 0.5, "matte")
                r_ = np.random.default_rng(77 + sd)
                m_ = 4200 if sd < 0 else 700
                v_ = np.where(r_.random(m_) < 0.30, r_.uniform(0.93, 1.0, m_), np.floor(r_.uniform(0, 7, m_)) / 7 + r_.normal(0, 0.012, m_)).clip(0, 1)    # in layers, the last one hangs over the edge
                x_ = r_.uniform(-w - 0.45, w + 0.45, m_)
                S_ = np.stack([x_, sd * (0.02 + v_ * (d + (0.85 if sd < 0 else 0.40))), 0.2 + h + 1.05 - v_ * (1.22 if sd < 0 else 1.12) - 0.10 * v_ ** 2 + 0.03 * noise3(np.stack([x_, v_ * 3], -1), 3.0, 4) + 0.012], 1)
                straws(q, S_, np.stack([0 * x_, 0 * x_ + sd * (d + 0.85), -1.22 - 0.2 * v_], 1), (0.14, 0.34), 0.010, seed=sd + 3)
        for s_ in (1, -1):
            q.slab(np.array([(-d, 0), (d, 0), (0, 1.0)]), -0.04, 0.04, dark(wall, 0.92), "matte", 0.004, at=(s_ * (w - 0.05), 0, 0.2 + h - 0.02), R=(0, 0, 90))
        t.join(q, (x, y, p.ground(x, y) - 0.04), (0, 0, turn), 1.18)
    hut(-4.4, 6.0, 12, 1.9, "#e0b98a", "#b9c4cc", True)
    hut(3.2, 7.6, -8, 2.1, "#f0d9b0", "#d2a24e", False)
    hut(-13, 14, 24, 2.0, "#8fc4c0", "#c7705a", True)
    b = p.kit("plants")
    ban = Kit()                                                           # banana plant
    ban.lathe([(0.16, 0), (0.12, 0.9), (0.07, 1.7), (0, 1.75)], fade("#8a9a4a", "#b9cc6a", 0, 1.7), "soft", sides=16)
    for i in range(9):
        L = 1.5 + 0.25 * (i % 3)
        V, Q, s = blade(L, 0.24, 0.55 + 0.12 * (i % 3), 16, 0.35, 1.6, 0.4)
        rib = np.repeat([0.92, 1.0, 1.4, 1.0, 0.92], 16)[:, None] * (0.94 + 0.08 * np.sin(np.tile(np.arange(16), 5) * 3.0))[:, None]
        ban.put(V, Q, (C("#3f9a34") + (C("#9fd84e") - C("#3f9a34")) * s[:, None]) * rib, "leaf", at=(0, 0, 1.45 + 0.03 * i), R=euler(0, 0, 40 * i + 11) @ euler(14 + 5 * (i % 4), 0, 0), bend=s ** 1.6)
    plant(p, b, [ban], np.array([(-7.4, 4.2), (-8.3, 5.0), (-7.2, 6.4), (5.9, 4.4), (6.5, 5.3), (-6.7, 2.7), (0.0, 9.6), (-9.4, 3.3)]), lambda q, n: q.uniform(1.1, 1.7, n), 3, 4)
    th = p.kit("things")
    for x, y, h, a, s_ in ((7.4, 3.4, 6.4, 20, 1), (-9.8, 7.4, 7.0, 200, 2), (1.0, 12.5, 7.4, 80, 3), (13.5, 13.5, 7.0, 150, 4)):
        q = Kit()
        k_palm(q, h, s_)
        th.join(q, (x, y, p.ground(x, y) - 0.05), (0, 0, a))
    for i in range(3):
        q = Kit()
        k_tree(q, 5.2, i + 4, dense=0.9)
        for x, y in ((-16 + 13 * i, 21), (-22 + 20 * i, 30), (-10 + 14 * i, 38)):
            th.join(q, (x, y, p.ground(x, y)), (0, 0, 70 * i))
    th.sdf(round_cone((0, 0, 0.45), (0, 0, 1.75), 1.0, 0.26).bump(lambda P: noise3(P, 5.0, 2), 0.05), 0.07, lambda V: C("#d8ae52") * (0.80 + 0.3 * noise3(V * np.array([3, 3, 14], F32), 1.4, 5))[:, None], "hay", at=(5.0, 3.4, p.ground(5.0, 3.4)), glow=1.0)
    r_ = np.random.default_rng(31)
    a_, u_ = r_.uniform(0, 2 * np.pi, 5200), r_.uniform(-0.45, 1.0, 5200)
    e_ = np.where(u_ > 0, 0.605, 0.605 + u_ * 1.9)                        # how far the side looks up
    c_, q_ = np.array([0, 0, 0.45]) + np.maximum(u_, 0)[:, None] * [0, 0, 1.3], 1.0 - 0.74 * np.maximum(u_, 0) + 0.03
    n_ = np.stack([np.cos(a_) * np.cos(e_), np.sin(a_) * np.cos(e_), np.sin(e_)], 1)
    straws(th, c_ + n_ * q_[:, None] + [5.0, 3.4, float(p.ground(5.0, 3.4))], np.stack([np.cos(a_) * np.sin(e_), np.sin(a_) * np.sin(e_), -np.cos(e_)], 1) + n_ * 0.10, (0.14, 0.40), 0.011, seed=8, loose=0.26)
    th.cyl((5.0, 3.4, 1.8), (5.0, 3.4, 2.5), 0.05, 0.03, "#a8813f", "wood", 0.01, 8)
    for i in range(12):                                                   # bamboo fence
        x = -6.2 + 0.24 * i
        th.cyl((x, 3.5, p.ground(x, 3.5) - 0.05), (x + 0.02 * np.sin(i), 3.5, p.ground(x, 3.5) + 0.78 + 0.05 * np.sin(i * 2)), 0.035, 0.032, "#c9a24e", "wood", 0.006, 8)
    for z in (0.25, 0.60):
        th.cyl((-6.35, 3.46, z), (-3.4, 3.46, z), 0.026, 0.026, "#b08a3e", "wood", 0.006, 8)
    P_ = np.stack([g.uniform(-14, 14, 7000), g.uniform(-7, 16, 7000)], 1)
    P_ = P_[(yard(P_[:, 0], P_[:, 1]) < 0.15) & (p.ground(P_[:, 0], P_[:, 1]) > -0.25)]
    plant(p, p.kit("grass"), grass_kinds("#3f8a2c", "#a8d852", 0.075, (0.25, 0.5, 0.8, 1.1), 6), P_, lambda q, n: q.uniform(0.10, 0.34, n), 1, 16, wide=0.42)
    turf(p, lambda x, y: yard(x, y) < 0.10, xr=(-14, 14), yr=(3.0, 15))
    puffs(p, 8, 7, (120, 160), (24, 56), (13, 24))
    p.spots |= {"door": (-3.4, 3.0, 10.0), "pond": (4.6, 2.4, -140.0)}
