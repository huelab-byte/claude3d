"""Cartoon effects: explosions, dust, sparks, beams, hearts, question marks, rain ...

    from studio import effects
    fx = effects.make("explosion", coll, t0=2.0, at=(1, 2, 0.4), size=1.2)
    fx.bake(frames, t)                 # once for every shot: picture numbers and scene seconds
    fx.sounds                           # [(name in foley.py, seconds after t0, loudness)]
    fx.peak                             # the big moment in seconds (when a bolt hits, when a body changes ...)

`at` and `to` are points or functions of time, t (F,) -> (F,3), so an effect can hang on a hand or a head. Everything is a plain function of
the scene seconds, so any picture can be drawn on its own, in EEVEE and in Cycles alike. Signs and sparks are solid chunky shapes. Dust and
smoke are cards that look to the camera, with puffs on them that smoke.py has worked out beforehand (Fx.fog, billow): soft, lit by the sun
and the lamps of the place, in the colour of its ground. Fine grains fly with them (grains).
size=1 suits a character one unit high. Flat signs (hearts, ? !) look to -Y; turn them with yaw=degrees.
Where `at` belongs is written in SPOT: feet, body, head, above (0.3 over the top of the head), point (anywhere) or ground (weather: the
middle of the floor under it). With at=lambda t: ... shield, stars, sweat, trail, glow, speedlines stay with somebody who moves.
"""
import re

import bpy
import numpy as np
from mathutils import Quaternion

from . import core, library, materials
from .anim import EASE, _bag, bake, bake_hide, bake_object, drift, mat4, rot_xyz
from .core import Graph, hex_lin, material
from .props import C, F32, GOLD, INK, Kit, between, blade, boulder_shape, curve, dark, fade, flame, letters, light as pale, rounded, star
from .sdf import ellipsoid, noise3, round_cone, smoothstep, sphere, unit

EFFECTS, ABOUT = {}, {}
FOREVER = 1e6
SPOT = dict(explosion="point", puff="body", splat="body", dust="feet", trail="body", shockwave="feet", debris="point", hit="point", brawl="feet", smoke="point", steam="head", sparkle="body", magic="feet", transform="feet", beam="point", bolt="point", lightning="feet",
            portal="point", shield="body", ring="body", glow="body", speedlines="body", fire="feet", splash="feet", drip="point", sweat="head", tears="head", slime="point", hearts="above", notes="above", stars="above", anger="above", zzz="above",
            question="above", exclaim="above", idea="above", confetti="feet", snow="ground", rain="ground", leaves="ground", embers="ground", bubbles="ground")


def effect(name, about, seconds, colour=None):
    def reg(fn):
        EFFECTS[name], ABOUT[name] = (fn, seconds, colour), about
        return fn
    return reg


# ---------------------------------------------------------------- small helpers

def env(v, a=0.2, b=0.5):
    """0 -> 1 -> 0 over a life v = 0..1: grows until a, shrinks from b on."""
    v = np.asarray(v, float)
    return np.where((v <= 0) | (v >= 1), 0.0, smoothstep(0, a, v) * (1 - smoothstep(b, 1, v)))


def popin(u, seconds, d=0.26, out=0.18):
    """Jumps up a little too big, stays, and is gone at the end."""
    a = EASE["back"](np.clip(u / d, 0, 1))
    return np.where((u <= 0) | (u >= seconds), 0.0, a * (1 - smoothstep(seconds - out, seconds, u)))


def aim(d):
    """Rotations that turn +Z into the directions d (F,3)."""
    z = unit(np.atleast_2d(np.asarray(d, float)) + 1e-9)
    a = np.where(np.abs(z[:, 2:]) < 0.95, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    x = unit(np.cross(a, z))
    return np.stack([x, np.cross(z, x), z], -1)


def ballistic(p, v, seconds, g=9.0, drag=0.6, floor=None, bounce=0.35):
    """Flight of one piece: a function u -> (F,3) and one for its speed."""
    h = 1 / 120
    n = int(seconds / h) + 2
    P, W = np.empty((n, 3)), np.empty((n, 3))
    p, v = np.array(p, float), np.array(v, float)
    for i in range(n):
        P[i], W[i] = p, v
        v = v + h * (np.array([0, 0, -g]) - drag * v)
        p = p + h * v
        if floor is not None and p[2] < floor and v[2] < 0:
            p[2] = floor
            v = v * np.array([0.6, 0.6, -bounce])
            if abs(v[2]) < 0.35:
                v[:] = 0
    T = np.arange(n) * h
    pick = lambda A: lambda u: np.stack([np.interp(u, T, A[:, i]) for i in range(3)], 1)
    return pick(P), pick(W)


def dome(g, n, low=-0.1):
    """n even directions above a height."""
    i = np.arange(n) + 0.5
    z = 1 - (1 - low) * i / n
    a = i * 2.39996 + g.uniform(0, 6.28)
    r = np.sqrt(np.clip(1 - z * z, 0, 1))
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1) + g.normal(0, 0.10, (n, 3))


def _stuff():
    """Surfaces only effects need: puffs, soft halos, glowing rims."""
    m, g = material("W_puff")
    if g is not None:
        c = g.attr("skin")
        g.out(g.node("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": 1.0, "Specular IOR Level": 0.0, "Emission Color": c, "Emission Strength": g.math("MULTIPLY", g.attr("glow", "Fac"), 0.06)}).outputs[0])
    for name, power, base in (("W_halo", 3.4, 0.0), ("W_rim", 2.6, 0.07)):
        m, g = material(name)
        if g is None:
            continue
        f = g.node("ShaderNodeLayerWeight", {"Blend": 0.5}).outputs["Facing"]
        k = g.math("POWER", g.math("SUBTRACT", 1.0, f) if name == "W_halo" else f, power)
        e = g.node("ShaderNodeEmission", {"Color": g.attr("skin"), "Strength": g.math("MULTIPLY", g.math("ADD", k, base), g.math("MULTIPLY", g.attr("glow", "Fac"), 0.42))})
        g.out(g.node("ShaderNodeAddShader", {0: g.node("ShaderNodeBsdfTransparent"), 1: e}).outputs[0])
        m.surface_render_method = "BLENDED"
    m, g = material("W_ray")                                              # a glow that can fade: the object's alpha tells how much is left
    if g is not None:
        e = g.node("ShaderNodeEmission", {"Color": g.attr("skin"), "Strength": g.math("MULTIPLY", g.attr("glow", "Fac"), 0.42)})
        g.out(g.mixs(g.node("ShaderNodeObjectInfo").outputs["Alpha"], g.node("ShaderNodeBsdfTransparent"), e))
        m.surface_render_method = "BLENDED"
    m, g = material("W_wave")                                             # light that is only added: soft wherever its glow ends
    if g is not None:
        e = g.node("ShaderNodeEmission", {"Color": g.attr("skin"), "Strength": g.math("MULTIPLY", g.math("MULTIPLY", g.attr("glow", "Fac"), 0.30), g.node("ShaderNodeObjectInfo").outputs["Alpha"])})
        g.out(g.node("ShaderNodeAddShader", {0: g.node("ShaderNodeBsdfTransparent"), 1: e}).outputs[0])
        m.surface_render_method = "BLENDED"


def shape(name, make):
    """A mesh by name, built once and shared by all effects."""
    me = bpy.data.meshes.get("FX_" + name)
    if me is None:
        k = Kit()
        make(k)
        me = k.mesh("FX_" + name)
    return me


def tag(c):
    return c if isinstance(c, str) else "%.2f_%.2f_%.2f" % tuple(np.asarray(C(c)))


def ball(c, glow=None, nu=20, nv=12, mat=None):
    mat = mat or ("glow" if glow else "gloss")
    return shape(f"ball_{tag(c)}_{glow}_{nu}_{mat}", lambda k: k.ball((0, 0, 0), 1.0, c, mat, nu=nu, nv=nv, glow=glow or (0 if mat == "puff" else 1.0)))


def spark(c, glow=3.0):
    """A star with six thin points."""
    def make(k):
        V, f = core.uv_sphere(1.0, 32, 17, axis="z")
        V = V.astype(float)
        r = (np.abs(V) ** 0.46).sum(1) ** (-1 / 0.46)
        q = V * r[:, None] * np.array([1.0, 1.0, 1.25])
        k.put(q, f, lambda W: C(c) + (np.ones(3) - C(c)) * np.exp(-(np.linalg.norm(W, axis=1) / 0.22) ** 2)[:, None], "glow", glow=glow)
    return shape(f"spark_{tag(c)}_{glow}", make)


def dart(c, glow=3.0, mat="glow"):
    """A long thin drop that flies along +Z."""
    return shape(f"dart_{tag(c)}_{glow}_{mat}", lambda k: k.lathe([(0, -1.0), (0.028, -0.6), (0.060, 0.1), (0.075, 0.55), (0.055, 0.82), (0, 1.0)], c, mat, sides=10, crease=80, glow=glow))


def drop(c, mat="gloss"):
    """A water drop, point at +Z, radius about 1."""
    a = np.linspace(-np.pi / 2, np.pi * 0.36, 12)
    prof = [(np.cos(b), np.sin(b)) for b in a] + [(0.24, 1.55), (0.07, 1.95), (0, 2.05)]
    return shape(f"drop_{tag(c)}_{mat}", lambda k: k.lathe(prof, lambda V: C(c) * np.clip(0.85 + 0.30 * V[:, 2:], 0.7, 1.3), mat, sides=18, crease=80))


def torus(c, glow=3.0, r=0.06, mat=None, n=72):
    return shape(f"torus_{tag(c)}_{glow}_{r}_{mat}", lambda k: k.ring((0, 0, 0), (0, 0, 1), 1.0, r, c, mat or "ray", n, 10, glow=glow))


def ripple(c, glow=3.0, n=96):
    """A flat ring of light with soft edges, brightest near its rim: a wave that runs through the air."""
    def make(k):
        r = np.array([0.52, 0.66, 0.78, 0.88, 0.95, 1.0, 1.03, 1.06])
        g = np.array([0.0, 0.05, 0.16, 0.42, 0.85, 1.0, 0.45, 0.0])
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        R, A = np.meshgrid(r, a, indexing="ij")
        i, j = np.meshgrid(np.arange(len(r) - 1), np.arange(n), indexing="ij")
        Q = np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n], -1).reshape(-1, 4)
        k.put(np.stack([R * np.cos(A), R * np.sin(A), 0 * R], -1).reshape(-1, 3), Q, c, "wave", glow=np.repeat(g, n) * glow)
    return shape(f"ripple_{tag(c)}_{glow}", make)


def spikes(c, n=11, glow=3.0, seed=0):
    """A comic impact star, flat, looking to -Y: two layers."""
    def make(k):
        r = np.random.default_rng(seed + 3)
        for s, col, y, g in ((1.0, c, 0.0, glow), (0.62, "#fff7c8", -0.05, glow * 1.4)):
            a = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
            q = np.where(np.arange(2 * n) % 2 == 0, r.uniform(0.82, 1.12, 2 * n), r.uniform(0.50, 0.58, 2 * n)) * s
            k.slab(np.stack([np.cos(a) * q, np.sin(a) * q], 1), -0.02, 0.02, col, "glow", 0.004, at=(0, y, 0), glow=g)
    return shape(f"spikes_{tag(c)}_{n}_{glow}_{seed}", make)


def chunk(c, i=0, mat="stone"):
    return shape(f"chunk_{tag(c)}_{i % 4}_{mat}", lambda k: k.sdf(boulder_shape(1.0, 40 + i % 4, 0.05, 0.75), 0.10, c, mat))


# ---------------------------------------------------------------- dust and smoke: what they stand on and what light they get

SURFACE = dict(place="", name=None)                                       # places.build() writes here where we are and what the floor is made of


def meets(p, d, far=80.0):
    """The first thing of the place on the way from p along d: (point, object, face), or None. Characters, props, beams of light and blades of grass do not count."""
    from mathutils import Vector
    sc, dg = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    p, d = Vector([float(x) for x in p]), Vector([float(x) for x in d]).normalized()
    for _ in range(40):
        ok, q, _, face, o, _ = sc.ray_cast(dg, p, d, distance=far)
        if not ok:
            return None
        if o.name.startswith(f"SET_{SURFACE['place']}_") and o.visible_shadow and not _soft(o, face):
            return np.array(q), o, face
        far -= (q - p).length + 4e-4
        p = q + d * 4e-4                                                  # hardly a step: feet stand right on the ground
        if far <= 0:
            return None
    return None


def _soft(o, face):
    """Whether this piece of a place is something that sways: grass, a flower, a reed."""
    A = o.data.attributes.get("bend")
    return bool(A) and face < len(o.data.polygons) and A.domain == "POINT" and A.data[o.data.polygons[face].vertices[-1]].value > 0.02


def ground(p, up=0.6, down=1.2):
    """Height of the ground under a point, or None when it is far below."""
    for x, y in ((0, 0), (0.13, 0.05), (-0.09, 0.12), (0.03, -0.14)):        # beside it, should a body stand right in the way
        h = meets(np.asarray(p, float) + [x, y, up], (0, 0, -1), up + down)
        if h is not None:
            return float(h[0][2])
    return None


# what the dust of a floor looks like: its colour, and how much of the colour of the floor itself is in it
EARTH = dict(grass=("#e6cfa6", 0.35), sand=("#f0dcb6", 0.85), snow=("#f4f8ff", 0.0), street=("#d9d0c3", 0.25), stone=("#d6cdc1", 0.35), wood=("#ecdcc0", 0.15), metal=("#cdd3da", 0.10), carpet=("#ddd0bf", 0.20), leaves=("#cdb089", 0.2), mud=("#b79a74", 0.2))


def earth(p, r=0.5):
    """The colour of the dust that rises from the ground at p."""
    c, k = EARTH.get(SURFACE["name"], ("#dcc6a2", 0.0))
    c = C(c)
    if not k:
        return c
    seen = []
    for i in range(7):
        a, q = i * 2.4, r * (i / 7) ** 0.5
        h = meets(np.asarray(p, float) + [q * np.cos(a), q * np.sin(a), 0.6], (0, 0, -1), 3.0)
        A = h and h[1].data.attributes.get("skin")
        if A:
            j = h[1].data.polygons[h[2]].vertices[0]
            q = np.array(A.data[j].color[:3]) if A.domain == "POINT" else c
            if q[0] >= q[1]:                                              # earth, not the grass on it
                seen.append(q)
    if not seen:
        return c
    m = np.maximum(np.mean(seen, 0), 0.01)
    m = c * (1 - k) + np.clip(m * (c.mean() / m.mean()), 0, 1) * k        # its tint, not how dark it is: dust is always paler than what it comes from
    m = m ** 1.12                                                         # light that wanders from grain to grain takes on more and more of their colour
    m = m / m.max()
    return 0.84 * (m + (1 - m) * max(0.0, 1 - 0.62 / max(1 - m.min(), 0.62)))      # but no candy floss on a pink planet


def shine(p):
    """Light of the lamps at p as a white wall would show it, and the direction most of it comes from. The sun and the sky are told by light.tell()."""
    from mathutils import Vector
    L, way = np.zeros(3), np.zeros(3)
    for o in bpy.data.objects:
        if o.type != "LIGHT" or o.data.type == "SUN" or o.name.startswith("FX_") or o.light_linking.receiver_collection:
            continue
        d = np.array(o.matrix_world.translation) - p
        q = max(float(np.linalg.norm(d)), 0.4)
        e = o.data.energy / (np.pi ** 2 * q * q) * (1.0 if o.data.type == "AREA" else 0.25)
        if o.data.type != "POINT":
            c = float(np.array(o.matrix_world.to_3x3() @ Vector((0, 0, 1))) @ d / q)
            e *= max(c, 0.0) if o.data.type == "AREA" else smoothstep(np.cos(o.data.spot_size / 2), np.cos(o.data.spot_size / 2 * (1 - 0.6 * o.data.spot_blend)), c)
        if e < 0.004 or meets(p, d, q - 0.35):
            continue
        L += e * np.array(o.data.color)
        way += e * d / q
    return L, unit(way + [0, 0, 1e-4])


def _camera(G):
    """Where the camera is, seen from the object itself."""
    return G.node("GeometryNodeObjectInfo", {"Object": G.node("GeometryNodeInputActiveCamera").outputs[0]}, transform_space="RELATIVE").outputs["Location"]


def _card_group(n=0):
    """Turns a card to the camera and brings it a little closer, so that neither the ground nor a body cuts it with a hard edge.
    n: so many holes may open in it, each around a place behind it that the camera is to see (Fx.hole)."""
    name = f"FX_card_{n}" if n else "FX_card"
    t = bpy.data.node_groups.get(name)
    if t:
        return t
    t = bpy.data.node_groups.new(name, "GeometryNodeTree")
    t.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    t.interface.new_socket("Closer", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.6
    if n:
        t.interface.new_socket("Seed", in_out="INPUT", socket_type="NodeSocketFloat")
    for k in range(n):
        t.interface.new_socket(f"Hole {k}", in_out="INPUT", socket_type="NodeSocketObject")
    t.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    G = Graph(t)
    i = G.node("NodeGroupInput")
    cam = _camera(G)
    far, d = G.vmath("LENGTH", cam), G.vmath("NORMALIZE", cam)            # in radii of the card
    x = G.vmath("NORMALIZE", G.vmath("CROSS_PRODUCT", (0.0, 0.0, 1.0), d))
    y = G.vmath("CROSS_PRODUCT", d, x)
    q = G.sep(G.node("GeometryNodeInputPosition").outputs[0])
    p = G.vmath("ADD", G.vmath("ADD", G.vmath("SCALE", x, scale=q[0]), G.vmath("SCALE", y, scale=q[1])), G.vmath("SCALE", d, scale=G.math("MINIMUM", i.outputs["Closer"], G.math("MULTIPLY", far, 0.3))))
    s = G.node("GeometryNodeSetPosition", {"Geometry": i.outputs[0], "Position": p}).outputs[0]
    near = G.range(far, 1.3, 3.2, smooth=True)                            # right in front of the lens it fades
    P = G.node("GeometryNodeInputPosition").outputs[0]                    # where its points are now
    for k in range(n):
        o = G.node("GeometryNodeObjectInfo", {"Object": i.outputs[f"Hole {k}"]}, transform_space="RELATIVE").outputs
        big, wide_open, _ = G.sep(o["Scale"])
        to, v = G.vmath("SUBTRACT", o["Location"], cam), G.vmath("SUBTRACT", P, cam)
        e, deep = G.vmath("NORMALIZE", to), G.vmath("LENGTH", to)
        a = G.vmath("DOT_PRODUCT", v, e)                                  # how far away the point is, and how far beside the line of sight to that place
        w = G.vmath("SCALE", G.vmath("SUBTRACT", v, G.vmath("SCALE", e, scale=a)), scale=G.math("DIVIDE", deep, G.math("MAXIMUM", a, 0.01)))
        u, h = G.vmath("DOT_PRODUCT", w, x), G.vmath("DOT_PRODUCT", w, y)
        h = G.math("MULTIPLY", h, G.range(h, -0.01, 0.01, 1.0, 0.70))     # open to the top: hair, ears and antennae come along
        r = G.math("DIVIDE", G.math("SQRT", G.math("ADD", G.math("MULTIPLY", u, u), G.math("MULTIPLY", h, h))), big)
        torn = G.math("SUBTRACT", G.noise(1.5, 2, 0.55, G.vmath("ADD", P, G.comb(i.outputs["Seed"], G.math("MULTIPLY", i.outputs["Seed"], 1.7), 0.0))), 0.5)
        gap = G.range(G.math("ADD", r, G.math("MULTIPLY", torn, 1.3)), 0.70, 1.30, 1.0, 0.0, smooth=True)
        gap = G.math("MULTIPLY", gap, G.range(G.math("SUBTRACT", a, deep), 0.0, big, 1.0, 0.0, smooth=True))      # what hangs behind that place stays
        near = G.math("MULTIPLY", near, G.math("SUBTRACT", 1.0, G.math("MULTIPLY", gap, G.math("DIVIDE", wide_open, big))))
    s = G.node("GeometryNodeStoreNamedAttribute", {"Geometry": s, "Name": "near", "Value": near}, data_type="FLOAT", domain="POINT").outputs[0]
    G.node("NodeGroupOutput", {0: s})
    return t


def _front_group():
    """Brings a flat sign towards the camera, straight along the line of sight: it looks the same and nothing hides it."""
    t = bpy.data.node_groups.get("FX_front")
    if t:
        return t
    t = bpy.data.node_groups.new("FX_front", "GeometryNodeTree")
    t.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    t.interface.new_socket("Ahead", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 1.0
    t.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    G = Graph(t)
    i, P = G.node("NodeGroupInput"), G.node("GeometryNodeInputPosition").outputs[0]
    world = lambda o: G.node("GeometryNodeObjectInfo", {"Object": o}, transform_space="ORIGINAL").outputs["Location"]
    far = G.vmath("DISTANCE", world(G.node("GeometryNodeInputActiveCamera").outputs[0]), world(G.node("GeometryNodeSelfObject").outputs[0]))
    k = G.math("MINIMUM", G.math("DIVIDE", i.outputs["Ahead"], G.math("MAXIMUM", far, 0.01)), 0.45)
    p = G.vmath("ADD", P, G.vmath("SCALE", G.vmath("SUBTRACT", _camera(G), P), scale=k))
    G.node("NodeGroupOutput", {0: G.node("GeometryNodeSetPosition", {"Geometry": i.outputs[0], "Position": p}).outputs[0]})
    return t


def _card(kind, fine=False):
    name = ("FX_fine_" if fine else "FX_card_") + kind
    me = bpy.data.meshes.get(name)
    if me is None:
        n = 16 if fine else 1                                             # a hole needs points to sit on
        a = np.linspace(-1, 1, n + 1)
        V = np.stack([*np.meshgrid(a, a), np.zeros((n + 1, n + 1))], -1).reshape(-1, 3)
        k = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
        me = core.make_mesh(name, V, [np.stack([k, k + 1, k + n + 2, k + n + 1], 1)], smooth=False)
        core.set_attr(me, "card", V, "FLOAT_VECTOR")
        me.materials.append(materials.smoke(kind))
    return me


# ---------------------------------------------------------------- who fights in the dust

def way(arm, bone, q, frames):
    """(F,3): where the point q of a body at rest goes with this bone, read from the keys that are already written for these pictures."""
    bag, F, chain, b = _bag(arm), len(frames), [], arm.data.bones[bone]

    def read(path, rest):
        c = [bag.fcurves.find(path, index=i) for i in range(len(rest))]
        return np.stack([np.full(F, float(r)) if k is None else np.array([k.evaluate(f) for f in frames]) for k, r in zip(c, rest)], 1)
    while b:
        chain.insert(0, b)
        b = b.parent
    M, last = np.tile(np.eye(4), (F, 1, 1)), np.eye(4)
    for b in chain:
        path, rest = f'pose.bones["{b.name}"].', np.array(b.matrix_local)
        R = np.array([Quaternion(x).normalized().to_matrix() for x in read(path + "rotation_quaternion", (1, 0, 0, 0))])
        M = M @ (np.linalg.inv(last) @ rest)[None] @ mat4(R * read(path + "scale", (1, 1, 1))[:, None, :], read(path + "location", (0, 0, 0)))
        last = rest
    return read("location", arm.location) + (M @ np.linalg.inv(last) @ np.array([*q, 1.0]))[:, :3] * read("scale", arm.scale)


def fighters(p, far, frames):
    """The two who stand nearest to p, not further away than far, the left one first: [(face, radius of the head, fist, foot)], places (F,3), the limbs on the side of the audience.
    They are found by looking, as ground() finds the floor: a story writes the movement of everybody into a shot before its effects. Nobody there: an empty list."""
    seen, i = [], len(frames) // 2
    for o in bpy.data.objects:
        m = re.fullmatch(r"(.+)_rig(\.\d+)?", o.name)
        if o.type != "ARMATURE" or not m or o.animation_data is None or "head" not in o.data.bones:
            continue
        skins = [x for x in o.users_collection[0].all_objects if x.type == "MESH" and x.animation_data] if o.users_collection else []
        gone = [k.evaluate(frames[i]) > 0.5 for k in (_bag(x).fcurves.find("hide_render") for x in skins) if k is not None]
        if gone and all(gone):                                            # not in this picture
            continue
        info = library.find(m.group(1))[1]
        u, e, l = info.get("unit") or 0.45 * info.get("height", 1.0), info.get("eyes"), info.get("mouth")
        if not e or not l:
            continue
        face = way(o, "head", (0.0, 0.5 * e[1], 0.5 * (e[2] + l[2]) + 0.04 * u), frames)
        away = float(np.linalg.norm(face[i, :2] - p[:2]))
        if away < far:
            B, limbs = o.data.bones, []
            for names in (("hand.L", "hand.R", "leg_f.L", "leg_f.R"), ("foot.L", "foot.R", "leg_b.L", "leg_b.R")):
                ends = [way(o, b, B[b].tail_local if b[0] != "f" else 0.5 * (B[b].head_local + B[b].tail_local), frames) for b in names if b in B]
                limbs.append(min(ends, key=lambda x: x[:, 1].mean()) if ends else face)
            seen.append((away, (face, 0.5 * u * float(o.scale[0]), *limbs)))
    two = [x[1] for x in sorted(seen, key=lambda x: x[0])[:2]]
    return sorted(two, key=lambda x: x[0][i, 0]) if len(two) == 2 else []


# ---------------------------------------------------------------- one effect

AIR = {}                                                                  # the dust that hangs in each scene already, see room()


class Fx:
    def __init__(self, kind, coll, t0, at, to, size, colour, seconds, seed, yaw):
        self.kind, self.t0, self.size, self.colour, self.seconds, self.yaw = kind, float(t0), float(size), colour, float(seconds), float(yaw)
        self.life = None                                                  # filled in by make(); weather goes on for ever and then has seconds = None
        self.at, self.to = self._point(at), self._point(to) if to is not None else None
        self.rng, self.dice = np.random.default_rng(seed * 101 + 17), np.random.default_rng(seed * 101 + 18)      # dice: for dust, so that bangs and sounds stay where they are
        n = 1 + sum(c.name.startswith(f"FX_{kind}_") for c in bpy.data.collections)
        self.name = f"FX_{kind}_{n}"
        self.coll = core.collection(self.name, coll)
        self.air = AIR.setdefault(coll.name, [])
        self.parts, self.lights, self.extra, self.cards, self.tail = [], [], [], [], 0.0      # tail: seconds that dust stays in the air after the effect is over
        self.holes, self.two = [], []                                     # gaps in the dust, and who fights in it (filled in by bake)
        self.sounds, self.peak = [(kind, 0.0, 1.0)], self.t0

    @staticmethod
    def _point(p):
        if callable(p):
            return lambda t: np.broadcast_to(np.asarray(p(np.atleast_1d(np.asarray(t, float))), float), (len(np.atleast_1d(t)), 3))
        q = np.asarray(p, float)
        return lambda t: np.tile(q, (len(np.atleast_1d(t)), 1))

    def add(self, mesh, fn, shadow=True):
        """fn(u, t) -> (place (F,3), turn (F,3,3) or None, scale (F,) or (F,3)), u = seconds since the start."""
        o = core.add(bpy.data.objects.new(self.name, mesh), self.coll)
        o.hide_render = o.hide_viewport = True
        o.visible_shadow = shadow and not {"glow", "flame", "ray", "rim", "halo", "wave"} & {m.name[2:] for m in mesh.materials if m}
        self.parts.append((o, fn))
        return o

    def hole(self, fn):
        """A gap in the dust, so that the camera sees who is in there. fn(u, t) -> (place (F,3), radius, how far it is open 0..1). Fog that is made afterwards with gaps=True opens there."""
        self.holes.append((core.empty(self.name + "_hole", self.coll), fn))

    def fog(self, fn, colour, low=None, kind=None, spin=30.0, floor=None, soft=0.16, closer=0.6, glow=0.0, gaps=False):
        """A puff of dust or smoke. fn(u, t) -> (place (F,3), radius of its card, age 0..1, how thick, how hot, how bright): numbers or (F,) each, the last two may be missing.
        The dust fills a third of the card at its birth and three quarters later. floor: height at which it ends softly. gaps: whether the holes open in it."""
        g = self.dice
        kind = kind or "abcd"[int(g.integers(4))]

        def go(u, t):
            x = tuple(fn(u, t))
            p, r, age, thick, hot, bright = x + (0.0, 1.0)[len(x) - 4:]
            r, age, thick, hot, bright = (np.broadcast_to(np.asarray(x, float), (len(t),)) for x in (r, age, thick, hot, bright))
            see = (age >= 0) & (age < 1) & (thick > 0.004)
            return p, None, r * see, np.stack([0.07 + 0.93 * np.clip(age, 0, 1), thick, hot, bright], 1)
        n = len(self.holes) if gaps else 0
        o = self.add(_card(kind, n > 0), go, shadow=False)
        o.visible_diffuse = o.visible_glossy = o.visible_transmission = o.visible_volume_scatter = False
        m = o.modifiers.new("Card", "NODES")
        m.node_group = _card_group(n)
        core.set_input(m, "Closer", float(closer))
        if n:
            core.set_input(m, "Seed", 7.3 * len(self.cards))
        for k in range(n):
            core.set_input(m, f"Hole {k}", self.holes[k][0])
        c = C(colour)
        o["fx_turn"] = [float(g.uniform(0, 2 * np.pi)), float(np.radians(g.uniform(-spin, spin))), float(g.choice([-1.0, 1.0]))]
        o["fx_col"], o["fx_low"] = [float(x) for x in c], [float(x) for x in (C(low) if low is not None else c * ([0.62, 0.72, 0.90] if c[2] > 0.85 * c[0] else [0.66, 0.58, 0.54]))]
        o["fx_floor"] = [-1e4 if floor is None else float(floor), float(soft), 1.0, 1.0]
        o["fx_lamp"], o["fx_from"], o["fx_glow"] = [0.0, 0.0, 0.0], [0.0, -0.6, 0.8], float(glow)
        self.cards.append((o, go))
        return o

    def light_up(self):
        """Find out what sun, sky and lamps give to the dust where it hangs."""
        if not self.cards:
            return
        d = np.array([x.default_value for x in materials.daylight().nodes["dir"].inputs])
        U = np.linspace(0, self.seconds + self.tail if self.seconds < FOREVER else 4.0, 24)
        old, mine = [], []                                                # what is known already, for the next puff nearby
        for o, go in self.cards:
            p, _, r, c = go(U, self.t0 + U)
            i = int(np.argmax(r * np.minimum(c[:, 1], 0.5)))
            p, r = np.broadcast_to(p, (len(U), 3))[i], max(float(r[i]), 0.05)
            q = next((x for x in old if np.linalg.norm(x[0] - p) < 0.5 * r), None)
            if q is None:
                g = np.random.default_rng(3)
                m = p + [0, 0, 0.3 * r]
                sun = np.mean([meets(m + r * np.array(x), d, 200.0) is None for x in ((0, 0, 0), (0.4, 0, 0.1), (-0.4, 0, 0.1), (0, 0.4, 0.1), (0, -0.4, 0.1))]) if d[2] > -0.2 else 0.0
                sky = np.mean([meets(m, unit(g.normal(size=3) * [1, 1, 0.6] + [0, 0, 1.2]), 60.0) is None for _ in range(8)])
                q = (p, np.array([sun, sky]), *shine(m))
                old.append(q)
            mine.append(q)
        share, L, way = (np.array([q[k] for q in mine]) for k in (1, 2, 3))
        share, L = 0.5 * share + 0.5 * share.mean(0), 0.6 * L + 0.4 * L.mean(0)      # no puff stands out from its neighbours
        for (o, _), k, l, w in zip(self.cards, share, L, way):
            o["fx_floor"] = [*list(o["fx_floor"])[:2], float(k[0]), float(k[1])]
            o["fx_lamp"], o["fx_from"] = [float(x) for x in l * 0.95 + o["fx_glow"] * np.array(o["fx_col"])], [float(x) for x in w]

    def lamp(self, colour, fn, radius=0.3):
        """A real light. fn(u, t) -> (place, watts)."""
        l = bpy.data.lights.new(self.name, "POINT")
        l.color, l.shadow_soft_size, l.energy = hex_lin(colour) if isinstance(colour, str) else tuple(colour), radius, 0.0
        o = core.add(bpy.data.objects.new(self.name + "_light", l), self.coll)
        o.hide_render = o.hide_viewport = True
        self.lights.append((o, fn))

    def bake(self, frames, t):
        """Write the movement for the pictures of one shot. Outside its time everything is hidden."""
        frames, t = np.asarray(frames), np.asarray(t, float)
        u = t - self.t0
        on = (u >= 0) & (u <= self.life)
        if self.holes and on.any():
            self.two = fighters(self.at(np.array([self.t0]))[0], 0.9 * self.size, frames)
            for o, fn in self.holes:
                p, r, w = fn(u, t)
                r = np.broadcast_to(np.asarray(r, float), (len(t),))
                bake_object(o, frames, np.broadcast_to(p, (len(t), 3)), None, np.stack([r, r * np.maximum(w, 1e-4), r], 1))      # its second scale tells how far it is open
        for o, fn in self.parts:
            if not on.any():
                bake_hide(o, frames[[0, -1]], [True, True])
                continue
            loc, R, sc, *alpha = fn(u, t)
            sc = np.asarray(sc, float)
            sc = np.where(on if sc.ndim == 1 else on[:, None], sc, 0.0)
            gone = (np.abs(sc) < 1e-4) if sc.ndim == 1 else (np.abs(sc) < 1e-4).any(1)
            bake_hide(o, frames, gone)
            if not gone.all():
                bake_object(o, frames, np.broadcast_to(loc, (len(t), 3)), R, np.where(sc == 0, 1e-5, sc))
                if alpha:
                    a = np.asarray(alpha[0], float)                       # one number: how much is to be seen. Four: what a card of dust has to know
                    bake(o, "color", frames, a if a.ndim == 2 else np.stack([np.ones(len(t))] * 3 + [np.clip(a, 0, 1)], 1))
        for o, fn in self.lights:
            if not on.any():
                bake_hide(o, frames[[0, -1]], [True, True])
                continue
            loc, e = fn(u, t)
            e = np.where(on, e, 0.0)
            bake_hide(o, frames, e <= 1e-3)
            bake(o.data, "energy", frames, e)
            bake_object(o, frames, np.broadcast_to(loc, (len(t), 3)))
        for fn in self.extra:
            fn(frames, t, u, on)

    def face(self, F, roll=0.0):
        """Turns of a flat sign that looks to the camera."""
        return rot_xyz(np.stack([np.zeros(F), np.broadcast_to(roll, (F,)), np.full(F, self.yaw)], 1))


def make(kind, coll, t0, at, to=None, size=1.0, colour=None, seconds=None, seed=0, yaw=0.0, **spec):
    if kind not in EFFECTS:
        raise SystemExit(f"Unknown effect '{kind}'. There is: {', '.join(EFFECTS)}")
    _stuff()
    fn, sec, col = EFFECTS[kind]
    fx = Fx(kind, coll, t0, at, to, size, colour or col, (sec if seconds is None else seconds) or 0.0, seed, yaw)
    if colour is None and kind in ("dust", "trail", "brawl"):             # dust has the colour of the ground it comes from
        p = fx.at(np.array([fx.t0]))[0]
        if ground(p, 0.5, 0.9) is not None:
            fx.colour = earth(p)
    fn(fx, fx.size, fx.colour, fx.rng, **spec)
    fx.life = fx.seconds + fx.tail
    fx.light_up()
    if SPOT[kind] == "ground" and fx.life >= FOREVER:
        fx.seconds = None
    return fx


UP = np.array([0.0, 0.0, 1.0])


def burst(fx, mesh, n, start, life, speed, size, g=9.0, drag=1.0, low=-0.1, at=None, floor=None, spin=300.0, long=None, away=None):
    """Pieces that fly off in all directions. long=(thickness, length) stretches them along their way.
    floor: the height they bounce on, a number or P.ground."""
    rng, at = fx.rng, at or fx.at
    if floor is not None:                                                 # the flight is worked out from the starting point
        p0 = at(np.array([fx.t0 + start]))[0]
        floor = float(floor(p0[0], p0[1]) if callable(floor) else floor) - p0[2] + 0.6 * size
    D = dome(rng, n, low)
    if away is not None:
        D = unit(D * 0.8 + away)
    for i in range(n):
        ls = life * rng.uniform(0.7, 1.0)
        P, W = ballistic((0, 0, 0), D[i] * speed * rng.uniform(0.6, 1.1), ls + 0.05, g, drag, floor)
        s, e, h = size * rng.uniform(0.65, 1.2), rng.uniform(-spin, spin, 3), rng.uniform(0, 360, 3)

        def fn(u, t, P=P, W=W, ls=ls, s=s, e=e, h=h):
            w = u - start
            q = np.clip(w, 0, ls)
            k = np.where((w < 0) | (w > ls), 0, (1 - smoothstep(0.55 * ls, ls, w)))
            base = at(np.full(len(t), fx.t0 + start))
            if long:
                return base + P(q), aim(W(q)), np.stack([k * s * long[0], k * s * long[0], k * s * long[1]], 1)
            return base + P(q), rot_xyz(h + e * w[:, None]), k * s
        fx.add(mesh if not isinstance(mesh, list) else mesh[i % len(mesh)], fn)


def swell(v, a=0.60, b=1.15):
    """Radius of a card over its life v = 0..1: quick at first, then hardly any more. The puff on it grows as well."""
    return a + (b - a) * (1 - np.exp(-4.0 * np.clip(v, 0, 1)))


def thin(v, most=1.0, late=0.5, rest=0.30):
    """How thick dust is over its life: there at once, half see-through before long, thinner and thinner from `late` on."""
    v = np.clip(v, 0, 1)
    return most * smoothstep(0.0, 0.04, v) * (rest + (1 - rest) * (1 - v) ** 3) * (1 - smoothstep(late, 1.0, v))


HAZE = 0.10                                                               # dust from the ground: real dust is a veil, not a wall. The characters stay visible at every moment


def room(fx, p, reach, t, life, k=1.0):
    """How thick new dust may be at p, up to k: less where the dust of another effect still hangs. So clouds that meet stay as thin as one, however many of them a story asks for."""
    had = {}
    for q, r, t0, l, m, who in fx.air:
        v = (t - t0) / l
        if who != fx.name and -0.3 < v < 1:
            x = m * thin(max(v, 0.04), 1.0, 0.25) * (1 - smoothstep(0.6, 1.1, np.linalg.norm(p - q) / (r + reach)))
            had[who] = max(had.get(who, 0.0), float(x))
    k *= max(1 - sum(had.values()), 0.3)
    fx.air.append((np.array(p, float), reach, t, life, k, fx.name))
    return k


def billow(fx, D, start, life, reach, size, colour, rise=0.0, speed=5.0, at=None, stick=True, most=0.8, low=None, floor=None, kind=None, closer=0.6, heat=None, glow=0.0, late=0.5, jitter=0.05, soft=0.16, rest=0.30, through=None):
    """Soft puffs that shoot out along D, slow down, swell, get torn and hang in the air until they are gone.
    size: radius of the card, the puff on it fills three quarters of it. floor: height of the ground they lie on. heat: how much of a puff burns, a function of its age.
    most: how thick; one card of 0.05 takes a fifth of the light, 0.10 a third, 0.15 half, 1.0 is a wall. Dust stays thin enough to see everybody who is in it (HAZE), only a poof may hide somebody for a moment.
    through: how thick all of them together may be where they lie on top of each other, which is at the start."""
    g, at = fx.dice, at or fx.at
    n = len(D)
    for d in np.asarray(D, float):
        ls, s, dl, d = life * g.uniform(0.75, 1.15), size * g.uniform(0.75, 1.25), start + g.uniform(0, jitter), d * g.uniform(0.75, 1.15)

        def fn(u, t, d=d, ls=ls, s=s, dl=dl):
            q, v = np.maximum(u - dl, 0), (u - dl) / ls
            base = at(np.full(len(t), fx.t0 + dl)) if stick else at(t)
            r, out = s * swell(v), reach * (1 - np.exp(-speed * q))
            p = base + d * out[:, None] + UP * (rise * q)[:, None]
            if floor is not None:
                p[:, 2] = np.maximum(p[:, 2], floor + 0.45 * r)
            k = np.minimum(1.0, through * (out + r) / (0.8 * n * r * most)) if through else 1.0
            return p, r, v, k * thin(v, most, late, rest), heat(np.clip(v, 0, 1)) if heat else 0.0
        fx.fog(fn, colour, low, kind, floor=floor, soft=soft * size, closer=closer, glow=glow)
    fx.tail = max(fx.tail, start + jitter + 1.15 * life - fx.seconds)


def _grain_group():
    """Little bits that are thrown, fall and stay where they land. Everything is worked out from the time."""
    t = bpy.data.node_groups.get("FX_grains")
    if t:
        return t
    t = bpy.data.node_groups.new("FX_grains", "GeometryNodeTree")
    for n, ty, d in (("Geometry", "Geometry", None), ("Piece", "Object", None), ("Time", "Float", 0.0), ("Weight", "Float", 9.0), ("Drag", "Float", 1.6)):
        q = t.interface.new_socket(n, in_out="INPUT", socket_type="NodeSocket" + ty)
        if d is not None:
            q.default_value = d
    t.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    G = Graph(t)
    i = G.node("NodeGroupInput").outputs
    a = lambda n, k="FLOAT": G.node("GeometryNodeInputNamedAttribute", {"Name": n}, data_type=k).outputs[0]
    M = lambda op, x, y=0.0, clamp=False: G.math(op, x, y, 0.0, clamp)
    w = M("SUBTRACT", i["Time"], a("born"))
    q = M("MINIMUM", M("MAXIMUM", w, 0.0), a("land"))
    e = M("DIVIDE", M("SUBTRACT", 1.0, M("EXPONENT", M("MULTIPLY", M("MULTIPLY", q, i["Drag"]), -1.0))), i["Drag"])
    fall = M("DIVIDE", M("MULTIPLY", i["Weight"], M("SUBTRACT", q, e)), i["Drag"])
    p = G.vmath("ADD", G.vmath("ADD", G.node("GeometryNodeInputPosition").outputs[0], G.vmath("SCALE", a("fly", "FLOAT_VECTOR"), scale=e)), G.comb(0.0, 0.0, M("MULTIPLY", fall, -1.0)))
    v = M("DIVIDE", w, a("life"))
    r = M("MULTIPLY", a("size"), M("MULTIPLY", M("GREATER_THAN", w, 0.0), G.range(v, 1.0, 0.75, smooth=True)))
    pts = G.node("GeometryNodeMeshToPoints", {"Mesh": i["Geometry"], "Position": p})
    ob = G.node("GeometryNodeObjectInfo", {"Object": i["Piece"]}, transform_space="ORIGINAL")
    rot = G.vmath("SCALE", a("rnd", "FLOAT_VECTOR"), scale=M("ADD", 1.0, M("MULTIPLY", q, 5.0)))
    G.node("NodeGroupOutput", {0: G.node("GeometryNodeInstanceOnPoints", {"Points": pts.outputs[0], "Instance": ob.outputs["Geometry"], "Rotation": rot, "Scale": r}).outputs[0]})
    return t


def grains(fx, P, V, born, life, size, colour, floor=None, g=9.0, drag=1.6, mat="matte"):
    """Fine bits of earth, crumbs or snow that fly ahead of the dust. P, V (n,3): where and how fast they start; born, life (n,) seconds; floor: where they come to rest."""
    d, n = fx.dice, len(P)
    P, V = np.asarray(P, float), np.asarray(V, float)
    T = np.linspace(0, 2.5, 126)
    e = (1 - np.exp(-drag * T)) / drag
    z = P[:, 2:] + V[:, 2:] * e - g * (T - e) / drag
    land = np.full(n, 9.0)
    if floor is not None:
        under = z < floor + 0.4 * size
        land = np.where(under.any(1), T[np.argmax(under, 1)], 9.0)
    me = bpy.data.meshes.new(fx.name + "_grains")
    me.vertices.add(n)
    me.vertices.foreach_set("co", P.astype(F32).ravel())
    core.set_attr(me, "fly", V, "FLOAT_VECTOR")
    core.set_attr(me, "rnd", d.uniform(-3.1, 3.1, (n, 3)), "FLOAT_VECTOR")
    core.set_attr(me, "size", size * d.lognormal(0, 0.45, n))
    for k, x in (("born", born), ("life", life), ("land", land)):
        core.set_attr(me, k, np.broadcast_to(np.asarray(x, float), (n,)))
    o = core.add(bpy.data.objects.new(fx.name + "_grains", me), fx.coll)
    c = np.asarray(C(colour))
    piece = core.add(bpy.data.objects.new(fx.name + "_grain", shape(f"grain_{tag(c)}_{mat}", lambda k: k.sdf(boulder_shape(1.0, 41, 0.05, 0.75), 0.30, c, mat))), fx.coll)
    piece.hide_render = piece.hide_viewport = o.hide_render = o.hide_viewport = True
    m = o.modifiers.new("Grains", "NODES")
    m.node_group = _grain_group()
    for k, v in (("Piece", piece), ("Weight", float(g)), ("Drag", float(drag))):
        core.set_input(m, k, v)
    path = core.node_input(m, "Time")[2]
    end = float(np.max(np.asarray(born) + np.asarray(life)))
    fx.tail = max(fx.tail, end - fx.seconds)

    def go(frames, t, u, on):
        see = on & (u < end)
        bake_hide(o, frames, ~see)
        if see.any():
            bake(o, path, frames, u)
    fx.extra.append(go)
    return o


def spray(fx, n, s, c, floor, speed=5.5, start=0.0, wide=0.12, high=0.30, over=0.03, size=0.011, at=None, life=0.8):
    """Grains thrown up in a ring around a point."""
    d, at = fx.dice, at or fx.at
    p0 = at(np.array([fx.t0 + start]))[0]
    a = d.uniform(0, 2 * np.pi, n)
    V = np.stack([np.cos(a), np.sin(a), d.gamma(2.0, 0.5, n) * high], 1) * (speed * s ** 0.5 * d.uniform(0.25, 1.0, n))[:, None]
    P = p0 + np.stack([np.cos(a), np.sin(a), 0.1 + 0 * a], 1) * (wide * s * d.uniform(0.3, 1.0, n))[:, None]
    grains(fx, P, V, start + d.uniform(0, over, n), life * d.uniform(0.7, 1.2, n), size * s ** 0.5, np.asarray(C(c)) * 0.62, floor, drag=2.4)


def wave(fx, mesh, start, life, r0, r1, thick=1.0, at=None, R=None, lift=0.0, stick=True):
    """A ring that runs outwards and gets thin."""
    at = at or fx.at

    def fn(u, t):
        v = (u - start) / life
        q = np.clip(v, 0, 1)
        r = r0 + (r1 - r0) * (1 - (1 - q) ** 2.4)
        k = np.where((v <= 0) | (v >= 1), 0, 1.0)
        base = at(np.full(len(t), fx.t0 + start)) if stick else at(t)
        return base + UP * lift, None if R is None else np.tile(R, (len(t), 1, 1)), np.stack([r * k, r * k, k * thick * (0.25 + 0.75 * (1 - q)) * r1 * 0.5], 1), (1 - q) ** 1.1 * 1.4
    fx.add(mesh, fn, shadow=False)


# ---------------------------------------------------------------- bangs and clouds

@effect("explosion", "fireball, smoke, sparks, flying bits, a ring on the ground and a flash of light (floor = where the bits bounce)", 1.9, "#ff8a1f")
def _explosion(fx, s, c, g, bits=True, floor=None, light=1.0):
    fx.add(shape("halo_blast", lambda k: k.ball((0, 0, 0), 1.0, "#ffd890", "halo", nu=44, nv=26, glow=5.0)), lambda u, t: (fx.at(t) + UP * 0.45 * s, None, 1.25 * s * env(u / 0.17, 0.2, 0.3)))
    fx.add(spikes("#ffc23a", 13, 3.0, 4), lambda u, t: (fx.at(t) + UP * 0.3 * s, fx.face(len(t), 20), 1.75 * s * env(u / 0.15, 0.25, 0.4)))
    D = dome(g, 15, -0.05)
    low = ground(fx.at(np.array([fx.t0]))[0], 0.5, 1.5 * s)
    dirt = earth(fx.at(np.array([fx.t0]))[0]) if low is not None else C("#a39a94")
    # the fire hides who stands in it for a third of a second, no longer: then it has burnt out, and a veil of smoke rises above the heads
    billow(fx, D, 0.0, 0.85, 0.95 * s, 1.15 * s, "#7a6f6c", 1.5 * s, 7.0, most=1.0, low="#241d20", floor=low, heat=lambda v: 1.0 * (1 - smoothstep(0.10, 0.70, v)), late=0.15, rest=0.0)
    billow(fx, dome(g, 9, 0.0) * 0.35, 0.0, 0.70, 0.9 * s, 1.25 * s, "#7a6f6c", 1.3 * s, 7.0, most=1.0, low="#241d20", floor=low, heat=lambda v: 1.1 * (1 - smoothstep(0.10, 0.80, v)), late=0.15, rest=0.0)
    billow(fx, dome(g, 11, 0.05) * [1, 1, 1.15], 0.12, 2.0, 1.35 * s, 1.15 * s, "#8a817e", 1.15 * s, 3.5, most=1.1 * HAZE, low="#38323a", floor=low, late=0.25, through=0.45)
    if low is not None:                                                   # what the blast sweeps from the ground
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False) + g.uniform(-0.15, 0.15, 16)
        billow(fx, np.stack([np.cos(a), np.sin(a), 0 * a], 1), 0.03, 1.5, 2.3 * s, 0.62 * s, dirt, 0.05 * s, 4.0, most=1.2 * HAZE * room(fx, fx.at(np.array([fx.t0]))[0], 2.4 * s, fx.t0, 1.5), floor=low, late=0.25)
        spray(fx, 90, s, dirt, low, 6.5, 0.0, 0.3, 0.9, size=0.022, life=1.2)
    burst(fx, dart("#ffe066", 5.0), 14, 0.02, 0.75, 7.0 * s, 0.34 * s, 6.0, 1.6, 0.0, long=(0.9, 1.0))
    if bits:
        burst(fx, [chunk("#5a4a48", i) for i in range(4)], 9, 0.02, 1.5, 6.0 * s, 0.095 * s, 11.0, 0.5, 0.15, floor=floor)
    wave(fx, ripple("#ffd9a0", 2.4), 0.03, 0.45, 0.3 * s, 2.7 * s, 1.0, lift=0.05)
    if light:
        fx.lamp("#ffa046", lambda u, t: (fx.at(t) + UP * 0.9 * s, 1100 * light * s * s * np.exp(-u * 5.0) * smoothstep(0, 0.04, u)), 0.6 * s)
    fx.sounds = [("explosion", 0.0, 1.0), ("debris", 0.35, 0.5)] if bits else [("explosion", 0.0, 1.0)]


@effect("puff", "a white poof: something appears or is gone", 0.75, "#ffffff")
def _puff(fx, s, c, g, n=11):
    shade = C(c) * np.array([0.60, 0.68, 0.82])
    billow(fx, dome(g, 5, -0.6), 0.0, 0.55, 0.24 * s, 0.85 * s, c, 0.2 * s, 6.5, most=1.0, low=shade, late=0.10, rest=0.04)      # thick in the middle: somebody may vanish in it
    billow(fx, dome(g, n, -0.5), 0.0, 0.9, 0.68 * s, 0.62 * s, c, 0.22 * s, 7.0, most=0.45, low=shade, late=0.10, rest=0.12)
    billow(fx, dome(g, 7, -0.2), 0.02, 0.8, 1.15 * s, 0.36 * s, c, 0.25 * s, 6.5, most=0.20, low=shade, late=0.20)


@effect("splat", "a snowball, a cake or an egg bursts: powder and crumbs fly off and are gone at once, so that one sees who was hit", 0.55, "#f4f9ff")
def _splat(fx, s, c, g, n=9):
    shade, p = C(c) * np.array([0.60, 0.68, 0.82]), fx.at(np.array([fx.t0]))[0]
    low = ground(p, 0.6, 0.6 + 1.2 * s)
    low = p[2] - 0.5 * s if low is None else low
    billow(fx, dome(g, 5, -0.6), 0.0, 0.30, 0.25 * s, 0.60 * s, c, 0.0, 9.0, most=0.45, low=shade, late=0.08, jitter=0.02, rest=0.10)
    billow(fx, dome(g, n, -0.3), 0.0, 0.50, 0.85 * s, 0.38 * s, c, -0.30 * s, 8.0, most=0.15, low=shade, late=0.05, jitter=0.03)
    spray(fx, 170, s, c, low, speed=6.0, high=0.55, over=0.02, size=0.016, life=1.0)
    fx.sounds = [("puff", 0.0, 1.0)]


@effect("dust", "dust along the ground: a landing, a skid, a fall", 0.9, "#dcc6a2")
def _dust(fx, s, c, g, n=12):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) + g.uniform(-0.2, 0.2, n)
    D = np.stack([np.cos(a), 0.75 * np.sin(a), g.uniform(0.02, 0.16, n)], 1)
    p = fx.at(np.array([fx.t0]))[0]
    low = ground(p, 0.4, 0.4)
    low = p[2] if low is None else low
    k = HAZE * room(fx, p, 1.2 * s, fx.t0, 1.3)
    billow(fx, D, 0.0, 1.3, 1.05 * s, 0.36 * s, c, 0.04 * s, 5.0, most=k, floor=low, late=0.2, through=1.5 * k)
    billow(fx, D[::2] * [0.62, 0.62, 1.0], 0.0, 1.0, 1.0 * s, 0.30 * s, c, 0.05 * s, 4.5, most=0.7 * k, floor=low, late=0.2, through=0.9 * k)
    spray(fx, 130, s, c, low)


@effect("trail", "puffs left behind by something that runs or flies (at = a function of time)", 1.5, "#e9ddc8")
def _trail(fx, s, c, g, step=0.06, life=0.6, rise=0.3, glow=None):
    d, low, n = fx.dice, None, int(max(fx.seconds - life * 0.5, step) / step)
    P, V, B = [], [], []
    for i in range(n):
        dl, q, ls = i * step, 0.17 * s * g.uniform(0.7, 1.25), life * g.uniform(0.7, 1.1)
        p = fx.at(np.array([fx.t0 + dl]))[0] + g.normal(0, 0.05 * s, 3)
        g.uniform(0, 360, 3)
        a, b = fx.at(np.array([fx.t0 + dl - 0.03, fx.t0 + dl + 0.03]))
        way = (b - a) / 0.06                                              # dust is dragged along a little, and grains fly the other way
        z = ground(p, 0.4, 0.4 + 0.2 * s)
        low = z if z is not None else low
        side = np.array([d.normal(0, 0.22), d.normal(0, 0.22), 0.0]) * s
        r, ls = 1.8 * q, 1.6 * ls
        few = 0.35 + 0.65 * min(np.linalg.norm(way) * step / (0.6 * r), 1.0)                 # whoever is still slow leaves many puffs on one spot: together they are to be no thicker than one
        most = HAZE * room(fx, p, 1.2 * r, fx.t0 + dl, ls, 0.45 * few) if z is not None else 0.30 * few

        def fn(u, t, dl=dl, r=r, p=p, ls=ls, way=way, side=side, z=z, most=most):
            w = np.maximum(u - dl, 0)
            v = (u - dl) / ls
            k = r * swell(v, 0.50, 1.35)
            x = p + (way * 0.045 + side) * (1 - np.exp(-3.5 * w))[:, None] + UP * (rise * 0.35 * w)[:, None]
            if z is not None:
                x[:, 2] = np.maximum(x[:, 2], z + 0.42 * k)
            return x, k, v, thin(v, most, 0.25)
        fx.fog(fn, c, floor=z, soft=0.18 * r, glow=0.5 * (glow or 0.0))
        if z is not None and np.linalg.norm(way) > 0.5:
            for _ in range(5):
                P.append([p[0], p[1], z + 0.02 * s])
                V.append(-way * d.uniform(0.05, 0.40) + np.array([d.normal(0, 0.45), d.normal(0, 0.45), d.uniform(0.6, 2.2)]) * s ** 0.5)
                B.append(dl + d.uniform(0, step))
    fx.tail = max(fx.tail, n * step + 2.1 * life - fx.seconds)
    if P:
        grains(fx, P, V, B, d.uniform(0.45, 0.8, len(P)), 0.010 * s ** 0.5, np.asarray(C(c)) * 0.62, low)


@effect("shockwave", "rings that race over the ground, with dust", 0.8, "#fff0c8")
def _shockwave(fx, s, c, g, plane="ground", dust=True):
    R = None if plane == "ground" else rot_xyz([[90, 0, fx.yaw]])[0]
    for i in range(3):
        wave(fx, ripple(c, 3.0 - 0.7 * i), 0.09 * i, 0.55, 0.2 * s, (2.8 - 0.5 * i) * s, 1.0, R=R, lift=0.06 if R is None else 0)
    if dust and R is None:
        a = np.linspace(0, 2 * np.pi, 14, endpoint=False)
        a = np.linspace(0, 2 * np.pi, 26, endpoint=False) + fx.dice.uniform(-0.1, 0.1, 26)
        p = fx.at(np.array([fx.t0]))[0]
        dirt = earth(p)
        k = HAZE * room(fx, p, 2.2 * s, fx.t0, 1.2)
        billow(fx, np.stack([np.cos(a), np.sin(a), 0 * a], 1), 0.04, 1.2, 2.0 * s, 0.50 * s, dirt, 0.05 * s, 5.0, most=k, through=2.0 * k, floor=p[2], late=0.25)
        spray(fx, 60, s, dirt, p[2], 5.0)


@effect("debris", "pieces that fly off, fall down and bounce (mat, colour, floor = a height or P.ground)", 1.8, "#8a7f78")
def _debris(fx, s, c, g, n=16, mat="stone", floor=None, piece=0.12):
    burst(fx, [chunk(c, i, mat) for i in range(4)], n, 0.0, fx.seconds, 5.2 * s, piece * s, 11.0, 0.4, 0.1, floor=floor)


@effect("hit", "a comic impact star with flying dashes: a punch, a bump, a slap", 0.38, "#ffc02e")
def _hit(fx, s, c, g):
    a = g.uniform(0, 360)
    o = fx.add(spikes(c, 11, 2.6, int(g.integers(5))), lambda u, t: (fx.at(t), fx.face(len(t), a + 60 * u), 0.62 * s * env(u / 0.30, 0.22, 0.55)))
    m = o.modifiers.new("Behind", "NODES")                                # it flashes up behind whoever is hit: the face stays free
    m.node_group = _front_group()
    core.set_input(m, "Ahead", -0.55 * s)
    for i in range(9):
        b = np.radians(a + 40 * i + g.uniform(-8, 8))
        d = rot_xyz([[0, 0, fx.yaw]])[0] @ np.array([np.sin(b), -0.06, np.cos(b)])
        fx.add(dart("#fff2b8", 4.0), lambda u, t, d=d: (fx.at(t) + d * (0.45 + 0.75 * (1 - np.exp(-9 * u)))[:, None] * s, np.tile(aim(d), (len(t), 1, 1)), np.stack([s * 0.42 * env(u / 0.36, 0.2, 0.4)] * 2 + [s * 0.24 * env(u / 0.36, 0.2, 0.4)], 1)))
    fx.sounds = [("bonk", 0.0, 1.0)]


@effect("brawl", "a cartoon fight: dust rolls along the ground around the two, bangs and stars fly off (film.brawl lets two characters fight in it)", 2.2, "#ead9ba")
def _brawl(fx, s, c, g, n=18):
    """The dust that two fighters stir up: a low thin veil in front of them, a little more behind, never over a face. One sees the whole fight."""
    T, d = fx.seconds, fx.dice
    low = float(fx.at(np.array([fx.t0]))[0][2])
    for i in (0, 1):
        fx.hole(lambda u, t, i=i: (fx.two[i][0], 1.2 * fx.two[i][1], 1.0 + 0.0 * u) if fx.two else (fx.at(t), 0.2 * s, 0.0 * u))
    for i in range(n):                                                    # small clouds that roll around the two and never rest, most of them behind
        a, w, r = 2 * np.pi * i / n * 3.1 + g.uniform(-0.3, 0.3), g.choice([-1, 1]) * g.uniform(3.0, 6.0), g.uniform(0.35, 0.95)
        back = i % 3 > 0
        h, f, ph, z = g.uniform(0.0, 0.48 if back else 0.10), g.uniform(1.6, 3.0), g.uniform(0, 6.3), g.uniform(0.30, 0.46) * (1.15 if back else 0.80)
        L, sh, most = d.uniform(0.60, 0.90), i / n, (1.6 if back else 0.60) * HAZE

        def fn(u, t, a=a, w=w, r=r, h=h, f=f, ph=ph, z=z, L=L, sh=sh, back=back, most=most):
            x = u / L + sh
            k, v = np.floor(x), np.mod(x, 1.0)                            # every cloud is born again and again somewhere else
            up = 0.25 + 0.75 * smoothstep(0.0, 0.30, u)
            b = a + 2.4 * k + 0.45 * w * u
            q = 0.50 * r + 0.40 * v
            p = np.stack([q * np.cos(b), 0.62 * q * np.sin(b), h + 0.12 * v + 0.03 * np.sin(2 * np.pi * f * u + ph)], 1) * (s * up)[:, None]
            p[:, 1] = np.abs(p[:, 1]) + 0.30 * s if back else -np.abs(p[:, 1])
            rad = s * z * 1.45 * swell(v, 0.55, 1.15) * up
            p[:, 2] = np.maximum(p[:, 2], 0.42 * rad)
            thick = most * (1 - 0.8 * smoothstep(0.15 * s, 0.70 * s, p[:, 2]))      # it lies on the ground and gets lost above
            bright = 0.80 + 0.28 * smoothstep(0.05 * s, 0.60 * s, p[:, 2])
            return fx.at(t) + p, rad, 0.06 + 0.70 * v, thick * (u - v * L < T - 0.25) * thin(v, 1.0, 0.45, 0.6) * smoothstep(0.0, 0.20, v) * smoothstep(-0.03, 0.10, u), 0.0, bright
        fx.fog(fn, c, floor=low, soft=0.10 * s, closer=0.0 if back else 0.6, gaps=True)
    for i in range(14):                                                   # and what they kick out: it slides over the ground and settles
        L, sh, z = d.uniform(0.75, 1.05), i / 14, d.uniform(0.28, 0.48)
        A, H = d.uniform(0, 2 * np.pi, 16), 0.28 * d.uniform(0.05, 0.95, 16) ** 1.4

        def fn(u, t, L=L, sh=sh, z=z, A=A, H=H):
            x = u / L - sh
            k, v = np.floor(x), np.mod(x, 1.0)
            ok = (x > 0) & (u - v * L < T - 0.1)
            b, h = A[k.astype(int) % 16] + 0.5 * v, H[k.astype(int) % 16]
            q = 0.50 + 0.95 * (1 - np.exp(-2.6 * v))
            p = np.stack([q * np.cos(b), 0.62 * q * np.sin(b), h * (1 + 0.45 * v)], 1) * s
            rad = s * z * swell(v, 0.50, 1.25)
            p[:, 2] = np.maximum(p[:, 2], 0.42 * rad)
            return fx.at(t) + p, rad, v, ok * thin(v, 1.1 * HAZE, 0.25) * smoothstep(0.0, 0.10, v), 0.0, 0.85 + 0.25 * smoothstep(0.05 * s, 0.5 * s, p[:, 2])
        fx.fog(fn, c, floor=low, soft=0.10 * s, gaps=True)
    k = int(90 * T)
    a, b = d.uniform(0, 2 * np.pi, k), d.uniform(0, max(T - 0.2, 0.1), k)
    p0 = fx.at(np.array([fx.t0]))[0]
    grains(fx, p0 + np.stack([0.7 * np.cos(a), 0.45 * np.sin(a), d.uniform(0.1, 0.8, k)], 1) * s, np.stack([np.cos(a), 0.7 * np.sin(a), d.uniform(0.2, 1.3, k)], 1) * (2.2 * s ** 0.5 * d.uniform(0.5, 1.2, k))[:, None], b, d.uniform(0.6, 1.0, k), 0.010 * s ** 0.5, np.asarray(C(c)) * 0.62, low)
    for q in np.arange(0, T, 0.4):                                        # who falls or runs in the middle of it adds hardly any dust
        fx.air.append((p0, 1.3 * s, fx.t0 + q, 0.9, 1.0, fx.name))
    fx.tail = max(fx.tail, 1.0)
    fx.sounds = [("dust", 0.0, 0.8)]
    names = ["punch", "bonk", "slap", "thud", "squeak", "pop"]

    def clear(t, q, z, t0):
        """The place for a bang of radius z: as near to q as the two faces allow. Along the line through the two heads, so it holds for every camera."""
        if not fx.two:
            return fx.at(t) + q * s
        i = int(np.argmin(np.abs(t - fx.t0 - t0 - 0.13)))
        l, r = fx.two[0][0][i], fx.two[1][0][i]
        m, e = 0.5 * (l + r), (r - l) * [1, 1, 0]
        half = max(0.5 * np.linalg.norm(e), 1e-3)
        A, Z = (x.ravel() for x in np.meshgrid(np.linspace(-1.0, 1.0, 41) * s, np.linspace(0.16, 1.05, 24) * s))
        cost = np.hypot(A - q[0] * s, 0.7 * (Z - q[2] * s))
        for side, who in ((-1, fx.two[0]), (1, fx.two[1])):
            gap = np.hypot(0.8 * (A - side * half), Z - (who[0][i, 2] - low)) - 1.05 * who[1] - z * s      # 0.8: a camera that does not look straight at them
            cost = cost + 60 * np.maximum(-gap, 0)
        j = int(np.argmin(cost))
        return np.tile([m[0], m[1], low] + e / (2 * half) * A[j] + UP * Z[j], (len(t), 1))
    for k in range(int((T - 0.35) / 0.27)):                               # a bang here, a bang there
        t0, col = 0.12 + 0.27 * k + g.uniform(-0.04, 0.04), ("#ffc02e", "#ff7a2e", "#fff2b8")[k % 3]
        q, z = np.array([g.uniform(-0.85, 0.85), -0.72, g.uniform(0.45, 1.20)]), g.uniform(0.17, 0.27)
        roll = g.uniform(0, 360)
        o = fx.add(spikes(col, 9, 2.4, k % 5), lambda u, t, t0=t0, q=q, z=z, roll=roll: (clear(t, q, z, t0), fx.face(len(t), roll + 80 * (u - t0)), z * s * env((u - t0) / 0.26, 0.25, 0.55)))
        m = o.modifiers.new("Front", "NODES")
        m.node_group = _front_group()
        core.set_input(m, "Ahead", 1.3 * s)
        fx.sounds.append((names[int(g.integers(len(names)))], float(t0), float(g.uniform(0.45, 0.8))))
    st = shape(f"star_{tag('#ffd23f')}", lambda k: k.slab(rounded(star(5, 1.0, 0.50), 0.13), -0.17, 0.17, lambda V: C("#ffd23f") * np.clip(0.95 + 0.25 * V[:, 2:], 0.7, 1.2), "gloss", 0.09))
    for k in range(int(T / 0.4)):
        burst(fx, [st], 3, 0.15 + 0.4 * k, 0.75, 3.6 * s, 0.085 * s, 8.0, 0.8, 0.25, at=lambda t: fx.at(t) + UP * 0.6 * s)


@effect("smoke", "a column of smoke that keeps rising", 4.0, "#a9a3ab")
def _smoke(fx, s, c, g, n=16, wind=0.35, life=1.9):
    for i in range(n):
        ph, q, a = i / n + g.uniform(0, 0.03), g.uniform(0.75, 1.15), g.uniform(0, 6.28)

        def fn(u, t, ph=ph, q=q, a=a):
            x = u / life - ph
            v = np.mod(x, 1.0)
            ok = (x > 0) & (u + (1 - v) * life < fx.seconds + 0.6)
            p = np.stack([0.10 * np.cos(a) + wind * v ** 1.6 + 0.10 * np.sin(5 * v + a), 0.10 * np.sin(a) + 0.08 * np.cos(4 * v + a), 1.9 * v ** 0.9], 1) * s
            return fx.at(t) + p, s * q * (0.26 + 0.78 * v), np.where(ok, 0.10 + 0.85 * v, 1.0), thin(v, 0.34, 0.45) * smoothstep(0.0, 0.16, v)
        fx.fog(fn, c, C(c) * 0.36)
    fx.tail = 0.6


@effect("steam", "two jets of steam, from hot ears or a kettle (dirs = list of directions)", 1.1, "#ffffff")
def _steam(fx, s, c, g, dirs=((1, 0, 0.35), (-1, 0, 0.35)), gap=0.30):
    for d in dirs:
        d = unit(np.array(d, float))
        for i in range(11):
            dl, q, j = i * 0.075, g.uniform(0.8, 1.2), g.normal(0, 0.10, 3)

            def fn(u, t, dl=dl, q=q, d=d, j=j):
                w = np.maximum(u - dl, 0)
                v = (u - dl) / 0.75
                return fx.at(t) + d * gap * s + (d + j) * (1.0 * s * (1 - np.exp(-4 * w)))[:, None] + UP * (0.35 * s * w ** 2)[:, None], s * q * (0.10 + 0.52 * np.clip(v, 0, 1) ** 0.6), np.where(v < 0, -1.0, 0.25 + 0.75 * v), thin(v, 0.75, 0.3) * smoothstep(0.0, 0.18, v)
            fx.fog(fn, c, C(c) * np.array([0.66, 0.74, 0.86]), closer=0.3)
    fx.tail = 0.4


# ---------------------------------------------------------------- light and magic

@effect("sparkle", "little stars that twinkle around something", 1.6, "#ffd84a")
def _sparkle(fx, s, c, g, n=26, spread=(0.75, 0.6, 0.8)):
    m = [spark(c, 3.4), spark("#ffffff", 3.0), spark(pale(c, 0.35), 3.4)]
    for i in range(n):
        p = unit(g.normal(size=3)) * np.array(spread) * g.uniform(0.45, 1.0) * s
        dl, ls, q = g.uniform(0, max(fx.seconds - 0.5, 0.01)), g.uniform(0.34, 0.55), s * g.uniform(0.10, 0.28)
        fx.add(m[i % 3], lambda u, t, p=p, dl=dl, ls=ls, q=q: (fx.at(t) + p, fx.face(len(t), 50 * (u - dl)), q * np.where((u > dl) & (u < dl + ls), np.sin(np.pi * np.clip((u - dl) / ls, 0, 1)) ** 0.8, 0)))


@effect("magic", "sparks that wind upwards around a body", 2.0, "#b06bff")
def _magic(fx, s, c, g, height=1.2, radius=0.62, n=42, c2="#54e8ff", c3="#ffe066"):
    m = [spark(c, 3.0), ball(c2, 2.6, 10, 7), spark(c3, 3.4), ball(c, 2.4, 10, 7)]
    life = 0.95
    for i in range(n):
        dl, a, q, r = g.uniform(0, max(fx.seconds - life, 0.01)), i * 2.4, g.uniform(0.6, 1.2), g.uniform(0.85, 1.15)

        def fn(u, t, dl=dl, a=a, q=q, r=r, big=i % 2 == 0):
            v = (u - dl) / life
            b = a + 7.5 * v
            w = radius * r * (1.05 - 0.45 * v)
            return fx.at(t) + np.stack([np.cos(b) * w, np.sin(b) * w, height * (v * 1.15 - 0.05)], 1) * s, fx.face(len(t), 200 * v), s * q * (0.13 if big else 0.032) * env(v, 0.15, 0.5)
        fx.add(m[i % 4], fn)
    for i in range(2):
        fx.add(torus((c, c2)[i], 2.8, 0.028), lambda u, t, i=i: (fx.at(t) + UP * (0.03 + 0.02 * i), None, s * radius * (1.0 + 0.28 * i + 0.05 * np.sin(u * 7 + i)) * popin(u, fx.seconds)))
    fx.lamp(c, lambda u, t: (fx.at(t) + UP * 0.5 * s + [0, -0.5 * s, 0], 22 * s * s * env(u / fx.seconds, 0.2, 0.7)), 0.4)


@effect("transform", "rings, a pillar and a spiral of light around a body, then the flash in which it changes (height)", 1.8, "#4dff8a")
def _transform(fx, s, c, g, height=1.2, radius=0.7, c2="#d8ffe4"):
    T = fx.seconds
    pk = 0.62 * T
    fx.peak = fx.t0 + pk
    for i in range(7):
        dl = i * pk / 8.5
        fx.add(torus(c, 3.0, 0.045), lambda u, t, dl=dl: (fx.at(t) + UP * (s * height * 1.15 * np.clip((u - dl) / 0.55, 0, 1) ** 0.8)[:, None], None, np.stack([s * radius * (1.25 - 0.35 * np.clip((u - dl) / 0.55, 0, 1)) * env((u - dl) / 0.6, 0.12, 0.7)] * 2 + [s * 0.8 * env((u - dl) / 0.6, 0.12, 0.7)], 1)))
    pil = shape(f"pillar_{tag(c)}", lambda k: k.lathe([(1.0, 0), (1.0, 1.0)], fade(c, pale(c, 0.5), 0, 1), "rim", sides=40, glow=3.4))
    fx.add(pil, lambda u, t: (fx.at(t), None, np.stack([s * radius * 1.05 * env(u / (pk + 0.25), 0.35, 0.80)] * 2 + [s * height * 3.2 * smoothstep(0.1, 0.55 * pk, u) * (u < pk + 0.25)], 1)))
    for i in range(34):
        a, z, q = i * 2.4, g.uniform(0, 1.15) * height, g.uniform(0.6, 1.2)

        def fn(u, t, a=a, z=z, q=q):
            v = np.clip(u / pk, 0, 1)
            b = a + 11 * v ** 2
            r = radius * (2.1 - 1.7 * v ** 1.5)
            return fx.at(t) + np.stack([np.cos(b) * r, np.sin(b) * r, z + 0.12 * np.sin(b * 0.7)], 1) * s, aim(np.stack([-np.sin(b), np.cos(b), 0.15 + 0 * b], 1)), np.stack([s * q * 0.55 * env(u / (pk + 0.05), 0.2, 0.9)] * 2 + [s * q * (0.10 + 0.28 * v) * env(u / (pk + 0.05), 0.2, 0.9)], 1)
        fx.add(dart((c, c2)[i % 2], 3.4), fn)
    fx.add(ball(c2, 7.0, 30, 18), lambda u, t: (fx.at(t) + UP * 0.5 * height * s, None, np.stack([s * 0.95 * radius * env((u - pk + 0.12) / 0.34, 0.33, 0.45)] * 2 + [s * 0.72 * height * env((u - pk + 0.12) / 0.34, 0.33, 0.45)], 1)))
    halo = shape(f"halo_{tag(c)}_5", lambda k: k.ball((0, 0, 0), 1.0, c, "halo", nu=40, nv=24, glow=4.0))
    fx.add(halo, lambda u, t: (fx.at(t) + UP * 0.5 * height * s, None, s * 1.7 * height * env((u - pk + 0.18) / 0.6, 0.3, 0.4)))
    mid = lambda t: fx.at(t) + UP * 0.5 * height * s
    burst(fx, [spark(c, 3.4), spark("#ffffff", 3.4)], 18, pk + 0.03, T - pk - 0.05, 4.2 * s, 0.20 * s, 1.5, 2.6, -0.8, at=mid)
    wave(fx, torus(c, 3.0, 0.05), pk, 0.45, 0.3 * s, 2.3 * s, 1.2, lift=0.05)
    fx.lamp(c, lambda u, t: (fx.at(t) + UP * 0.6 * height * s + [0, -0.4 * s, 0], s * s * (60 * env(u / T, 0.4, 0.7) + 700 * env((u - pk + 0.12) / 0.5, 0.25, 0.35))), 0.5)


def _impact(fx, s, c, at, start, light=250):
    """Where a shot lands."""
    a = fx.rng.uniform(0, 90)
    fx.add(spikes(c, 9, 3.0, 2), lambda u, t: (at(t), fx.face(len(t), a), 0.50 * s * env((u - start) / 0.26, 0.2, 0.45)))
    wave(fx, torus(c, 3.0, 0.05), start, 0.34, 0.1 * s, 0.95 * s, 1.2, at=at, R=rot_xyz([[90, 0, fx.yaw]])[0])
    burst(fx, dart(pale(c, 0.4), 4.0), 11, start, 0.42, 5.0 * s, 0.20 * s, 5.0, 2.5, -0.7, at=at, long=(0.9, 1.0))
    if light:
        fx.lamp(c, lambda u, t: (at(t) + [0, -0.3 * s, 0.2 * s], light * s * s * np.exp(-np.maximum(u - start, 0) * 9) * (u >= start)), 0.3)


@effect("beam", "a ray of energy from at to to", 1.4, "#46e0ff")
def _beam(fx, s, c, g, width=1.0, light=1.0):
    T, w = fx.seconds, 0.10 * s * width
    grow = lambda u: smoothstep(0, 0.12, u)
    fat = lambda u: env(u / T, 0.08, 0.88) * (1 + 0.16 * np.sin(u * 61) + 0.08 * np.sin(u * 97))

    def tube(k_, extra=0.0):
        def fn(u, t):
            a, b = fx.at(t), fx.to(t)
            d = b - a
            L = np.linalg.norm(d, axis=1) * grow(u)
            q = np.stack([w * k_ * fat(u)] * 2 + [L * (fat(u) > 1e-4)], 1)
            return a, aim(d) @ rot_xyz(np.stack([0 * u, 0 * u, 500 * u], 1)), q
        return fn
    col = lambda name, cc, mat, gl: shape(f"ray_{name}_{tag(cc)}", lambda k: k.lathe([(0, 0), (0.7, 0.004), (1.0, 0.02), (1.0, 0.98), (0.7, 0.996), (0, 1.0)], cc, mat, sides=20, glow=gl))
    fx.add(col("core", "#ffffff", "glow", 6.0), tube(0.48))
    fx.add(col("mid", c, "rim", 3.4), tube(1.05))
    fx.add(col("out", c, "halo", 1.5), tube(2.6))
    for i in range(6):                                                    # rings that run along the ray
        def fn(u, t, i=i):
            a, b = fx.at(t), fx.to(t)
            v = np.mod(i / 6 + u * 1.9, 1.0)
            return a + (b - a) * v[:, None], aim(b - a), s * width * 0.20 * (0.8 + 0.4 * v) * fat(u) * (v < grow(u)) * env(v, 0.05, 0.93)
        fx.add(torus(c, 2.8, 0.10), fn)
    fx.add(ball("#ffffff", 5.0), lambda u, t: (fx.at(t), None, 1.7 * w * fat(u)))
    for k in range(int(max(T - 0.35, 0.05) / 0.16)):                      # the place it hits
        st = 0.12 + 0.16 * k
        fx.add(spikes(c, 9, 3.0, k % 3), lambda u, t, st=st, k=k: (fx.to(t), fx.face(len(t), 37 * k), 0.46 * s * width * env((u - st) / 0.22, 0.25, 0.4)))
        burst(fx, dart(pale(c, 0.4), 4.0), 3, st, 0.35, 4.5 * s, 0.17 * s, 5.0, 2.0, -0.7, at=fx.to, long=(0.9, 1.0))
    if light:
        fx.lamp(c, lambda u, t: (fx.to(t) + [0, -0.5 * s, 0.3 * s], 220 * light * s * fat(u) * grow(u)), 0.4)
        fx.lamp(c, lambda u, t: (fx.at(t) + [0, -0.4 * s, 0.1 * s], 60 * light * s * fat(u)), 0.3)
    fx.peak = fx.t0 + 0.12


@effect("bolt", "a shot of energy that flies from at to to and bursts there (speed in units a second)", None, "#7dff4a")
def _bolt(fx, s, c, g, speed=13.0, light=1.0):
    a, b = fx.at(np.array([fx.t0]))[0], fx.to(np.array([fx.t0]))[0]
    tr = float(np.linalg.norm(b - a)) / speed
    if fx.seconds:
        tr = max(fx.seconds - 0.5, 0.04)
    fx.seconds = tr + 0.5
    end = lambda t: fx.to(np.full(len(t), fx.t0 + tr))
    path = lambda u, t: a + (end(t) - a) * np.clip(u / tr, 0, 1)[:, None]
    R = lambda t: aim(end(t) - a)
    m = shape(f"shot_{tag(c)}", lambda k: k.lathe([(0, -1.0), (0.05, -0.55), (0.10, 0.0), (0.105, 0.22), (0.07, 0.36), (0, 0.42)], fade(c, "#ffffff", -0.7, 0.35), "glow", sides=18, crease=80, glow=4.5))
    fx.add(m, lambda u, t: (path(u, t), R(t), np.stack([s * 1.0 * (u <= tr)] * 2 + [s * 0.62 * (u <= tr)], 1)))
    halo = shape(f"halo_{tag(c)}_3", lambda k: k.ball((0, 0, 0), 1.0, c, "halo", nu=28, nv=16, glow=1.9))
    fx.add(halo, lambda u, t: (path(u, t), None, s * 0.34 * (u <= tr)))
    for i in range(6):
        fx.add(ball(c, 2.6, 12, 8), lambda u, t, i=i: (path(u - 0.028 * (i + 1), t), None, s * 0.060 * (1 - i / 7) * ((u > 0.028 * (i + 1)) & (u < tr + 0.02 * i))))
    if light:
        fx.lamp(c, lambda u, t: (path(u, t) + UP * 0.15, 35 * light * s * (u <= tr)), 0.2)
    _impact(fx, s, c, end, tr, 220 * light)
    fx.peak = fx.t0 + tr
    fx.sounds = [("bolt", 0.0, 1.0), ("punch", tr, 0.7)]


@effect("lightning", "a flash of lightning that strikes at (from to, or from the sky)", 0.75, "#cfe6ff")
def _lightning(fx, s, c, g, height=9.0, light=1.0):
    def zig(k, seed):
        r = np.random.default_rng(seed)
        n = 19
        z = np.linspace(0, 1, n)
        side = np.where(np.arange(n) % 2 == 0, 1.0, -1.0) * r.uniform(0.012, 0.046, n) + 0.05 * np.sin(z * 5 + seed)
        P = np.stack([side * np.clip(z * 9, 0, 1), r.normal(0, 0.02, n) * np.clip(z * 9, 0, 1), z + np.r_[0, r.uniform(-0.018, 0.018, n - 2), 0]], 1)
        k.tube(P, np.linspace(0.0028, 0.0085, n), c, "glow", 6, glow=7.0)
        for j in r.choice(np.arange(3, n - 1), 4, replace=False):
            d = np.array([r.uniform(-1, 1), r.uniform(-0.4, 0.4), -0.9])
            Q = np.array([P[j] + d * q * 0.15 + r.normal(0, 0.014, 3) * (q > 0) for q in (0, 0.35, 0.7, 1.0)])
            k.tube(Q, np.linspace(0.0042, 0.0010, 4), c, "glow", 5, glow=6.0)
    W = ((0.0, 0.09), (0.13, 0.20), (0.24, 0.40))
    for i, (a, b) in enumerate(W):
        m = shape(f"zigzag_{tag(c)}_{i}", lambda k, i=i: zig(k, i + 2))

        def fn(u, t, a=a, b=b):
            p = fx.at(t)
            d = fx.to(t) - p if fx.to else np.tile([0.0, 0.0, height], (len(t), 1))
            L = np.linalg.norm(d, axis=1)
            on = (u >= a) & (u <= b)
            return p, aim(d), np.stack([L * on * (0.8 + 0.2 * s)] * 2 + [L * on], 1)
        fx.add(m, fn)
    _impact(fx, 1.3 * s, c, fx.at, 0.0, 0)
    billow(fx, dome(g, 8, 0.1), 0.05, 1.2, 0.5 * s, 0.50 * s, "#8d8a96", 0.45 * s, 5.0, most=0.22, low="#3a3846")
    if light:
        fx.lamp(c, lambda u, t: (fx.at(t) + UP * 2.2 * s + [0, -1.2 * s, 0], 900 * light * s * s * sum(env((u - a) / (b - a + 0.06), 0.1, 0.5) for a, b in W)), 0.6)
    fx.sounds = [("lightning", 0.0, 1.0), ("thunder", 0.30, 0.7)]


@effect("portal", "a whirling gate that opens, turns and closes (at = its centre; yaw)", 4.0, "#8a5cff")
def _portal(fx, s, c, g, c2="#4df0ff", light=1.0):
    B = rot_xyz([[90, 0, fx.yaw]])[0]                                     # the disc lies in xy; its +Z looks to the camera
    op = lambda u: popin(u, fx.seconds, 0.45, 0.32)
    turn = lambda w: lambda u, t: (fx.at(t), B @ rot_xyz(np.stack([0 * u, 0 * u, w * u], 1)), s * op(u))

    def disc(k):
        n, m = 26, 96
        r, a = np.linspace(0, 1, n), np.linspace(0, 2 * np.pi, m, endpoint=False)
        Rr, A = np.meshgrid(r, a, indexing="ij")
        V = np.stack([Rr * np.cos(A), Rr * np.sin(A), -0.30 * (1 - Rr) ** 1.4], -1).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
        Q = np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + (j + 1) % m, i * m + (j + 1) % m], -1).reshape(-1, 4)
        w = 0.5 + 0.5 * np.sin(3 * A + 9.0 * Rr ** 0.7)
        w = (smoothstep(0.35, 0.9, w) * (0.25 + 0.75 * Rr)).reshape(-1, 1)
        k.put(V, Q, C(dark(c, 0.10)) * (1 - w) + (C(c) * (1 - Rr.reshape(-1, 1)) + C(c2) * Rr.reshape(-1, 1)) * w, "glow", glow=2.6)
        for q in range(3):                                                # raised arms in front
            th = np.linspace(0, 4.4, 40)
            rr = 0.96 * np.exp(-th * 0.55)
            P = np.stack([rr * np.cos(th + 2.09 * q), rr * np.sin(th + 2.09 * q), 0.02 - 0.20 * (1 - rr)], 1)
            k.tube(P, 0.050 * rr ** 0.8, pale(c2, 0.2), "glow", 7, glow=3.2)
    fx.add(shape(f"portal_{tag(c)}_{tag(c2)}", disc), turn(-150.0))

    def rim(k, amp, r, cc, gl):
        th = np.linspace(0, 2 * np.pi, 97)
        q = 1.0 + amp * np.sin(9 * th) + amp * 0.6 * np.sin(14 * th + 1)
        k.tube(np.stack([q * np.cos(th), q * np.sin(th), 0.03 * np.sin(5 * th)], 1), r * (1 + 0.35 * np.sin(7 * th)), cc, "glow", 10, glow=gl)
    fx.add(shape(f"rim1_{tag(c)}", lambda k: rim(k, 0.018, 0.070, c, 2.8)), turn(80.0))
    fx.add(shape(f"rim2_{tag(c2)}", lambda k: rim(k, 0.030, 0.034, c2, 3.6)), turn(-210.0))
    for i in range(20):
        a, ph, q = i * 2.4, i / 20, g.uniform(0.6, 1.2)

        def fn(u, t, a=a, ph=ph, q=q):
            v = np.mod(ph + u * 0.75, 1.0)
            b, r = a + 5.5 * v ** 1.5, 1.55 * (1 - v) + 0.15
            return fx.at(t) + (np.stack([np.cos(b) * r, np.sin(b) * r, 0.35 * (1 - v)], 1) * s) @ B.T, None, s * q * 0.055 * env(v, 0.2, 0.7) * op(u)
        fx.add((spark(c2, 3.4), ball(c, 2.8, 10, 7))[i % 2], lambda u, t, fn=fn, k=(2.6, 0.55)[i % 2]: (lambda r: (r[0], r[1], r[2] * k))(fn(u, t)))
    if light:
        fx.lamp(c2, lambda u, t: (fx.at(t) + B @ np.array([0, 0, 0.8 * s]), 130 * light * s * s * op(u) * (1 + 0.15 * np.sin(u * 13))), 0.6)


@effect("shield", "a bubble of energy around somebody (size = its radius)", 2.5, "#4fc8ff")
def _shield(fx, s, c, g, lines=True):
    op = lambda u: popin(u, fx.seconds, 0.32, 0.22)
    fx.add(shape(f"dome_{tag(c)}", lambda k: k.ball((0, 0, 0), 1.0, c, "rim", nu=64, nv=40, glow=2.6)), lambda u, t: (fx.at(t), None, s * op(u) * (1 + 0.012 * np.sin(u * 9))))
    if lines:
        def net(k):
            t = (1 + 5 ** 0.5) / 2
            V = unit(np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float))
            E = [(i, j) for i in range(12) for j in range(i + 1, 12) if np.linalg.norm(V[i] - V[j]) < 1.1]
            Fs = [(i, j, m) for i, j in E for m in range(j + 1, 12) if (i, m) in E and (j, m) in E]
            seg = []                                                      # a football of six and five corners
            for f in Fs:
                p = [V[f[0]] * 2 + V[f[1]], V[f[1]] * 2 + V[f[0]], V[f[1]] * 2 + V[f[2]], V[f[2]] * 2 + V[f[1]], V[f[2]] * 2 + V[f[0]], V[f[0]] * 2 + V[f[2]]]
                p = [x / 3 for x in p]
                seg += [(p[i], p[(i + 1) % 6]) for i in range(6)]
            for a, b in seg:
                q = np.array([unit(a + (b - a) * w) for w in np.linspace(0, 1, 5)])
                k.tube(q * 1.002, 0.0065, pale(c, 0.3), "glow", 5, glow=1.7)
        fx.add(shape(f"net_{tag(c)}", net), lambda u, t: (fx.at(t), rot_xyz(np.stack([12 + 0 * u, 0 * u, 24 * u], 1)), s * op(u)))
    fx.lamp(c, lambda u, t: (fx.at(t) + [0, -0.6 * s, 0.4 * s], 26 * s * s * op(u)), 0.4)


@effect("ring", "one or more glowing rings that open towards the camera: a ping, a power-up", 0.8, "#ffe066")
def _ring(fx, s, c, g, n=2, plane="front"):
    R = rot_xyz([[90, 0, fx.yaw]])[0] if plane == "front" else None
    for i in range(n):
        wave(fx, torus(c, 3.2, 0.05), 0.14 * i, fx.seconds - 0.14 * (n - 1), 0.15 * s, 1.15 * s, 1.0, R=R, stick=False)


@effect("glow", "a soft light around something", 2.0, "#ffd86a")
def _glow(fx, s, c, g, power=1.0, light=0.35):
    k_ = lambda u: env(u / fx.seconds, 0.15, 0.85) * (1 + 0.06 * np.sin(u * 7))
    fx.add(shape(f"halo_{tag(c)}_{0.75 * power}", lambda k: k.ball((0, 0, 0), 1.0, c, "halo", nu=40, nv=24, glow=0.75 * power)), lambda u, t: (fx.at(t), None, s * 1.15 * k_(u)))
    if light:
        fx.lamp(c, lambda u, t: (fx.at(t) + [0, -0.3 * s, 0], 60 * light * s * s * k_(u)), 0.3)


def course(at, t, wide=0.25):
    """Something that runs or flies: where it is at the moments t, which way it goes, how fast compared with its usual speed, how fast it turns (degrees a second): (F,3), (F,3),
    (F,), (F,). The bobbing of its steps is left out: everything between t - wide and t + wide counts, but nothing from before or after a sudden change of place, and the further
    something lies off the way (a hop after the run) the less it counts. Whoever stops keeps the last direction, and nearly level is level."""
    k = np.arange(-12, 13)
    h = k * wide / 12
    P = at((t[:, None] + h).ravel()).reshape(len(t), len(k), 3)
    step = np.linalg.norm(np.diff(P, axis=1), axis=2)
    leap = step > np.maximum(0.25, 4 * np.median(step, axis=1, keepdims=True))
    ok = np.ones(P.shape[:2])
    ok[:, 13:] = 1 - np.maximum.accumulate(leap[:, 12:], axis=1)
    ok[:, :12] = 1 - np.maximum.accumulate(leap[:, 11::-1], axis=1)[:, ::-1]
    w0 = w = ok * (1 + np.cos(np.pi * k / 13))
    for _ in range(6):                                                    # a straight line through the moments around t
        w = w / w.sum(1, keepdims=True)
        mt, mp = (w * h).sum(1), np.einsum("fk,fki->fi", w, P)
        d = h - mt[:, None]
        v = np.einsum("fk,fki->fi", w * d, P) / np.maximum((w * d ** 2).sum(1), 1e-9)[:, None]
        p = mp - v * mt[:, None]
        off = np.linalg.norm(P - p[:, None] - v[:, None] * h[:, None], axis=2)
        mid = np.nanmedian(np.where(ok > 0, off, np.nan), axis=1, keepdims=True)
        w = w0 / (1 + (off / np.maximum(0.04, 1.5 * mid)) ** 2) ** 2
    fast, still = np.linalg.norm(v, axis=1), np.tile([1.0, 0.0, 0.0], (len(t), 1))
    if fast.max() < 0.3:
        return p, still, 0 * fast, 0 * fast
    fast = fast / np.percentile(fast[fast > 0.3], 60)
    go = np.nonzero(fast > 0.45)[0]
    if not len(go):
        return p, still, fast, 0 * fast
    v = v[go[np.maximum(np.searchsorted(go, np.arange(len(t)), side="right") - 1, 0)]]
    d = unit(v)
    spin = np.r_[0, np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1))) / np.diff(t)]
    v[:, 2] *= smoothstep(0.15, 0.45, np.abs(v[:, 2]) / np.maximum(np.linalg.norm(v[:, :2], axis=1), 1e-9))
    return p, unit(v), fast, spin


@effect("speedlines", "lines that streak past something fast (at = a function of time, or to = where it goes)", 1.2, "#ffffff")
def _speedlines(fx, s, c, g, n=22, radius=0.75, length=1.5):
    T = np.arange(fx.t0 - 0.125, fx.t0 + fx.seconds + 0.126, 1 / 48)      # the whole way is looked at once, so that a shot in the middle of it knows the last direction too
    place, turn, fast, spin = course(fx.at, T)
    if fx.to is not None:
        turn = unit(fx.to(T) - place + 1e-9)
    see = np.ones(len(T))
    if fx.to is None and fast.any():                                      # no lines at somebody who has stopped or turns on the spot
        near = lambda x, n, how: how(np.lib.stride_tricks.sliding_window_view(np.pad(x, n, "edge"), 2 * n + 1), axis=1)
        see = near(smoothstep(0.35, 0.65, fast) * (1 - smoothstep(250, 600, near(spin, 4, np.max))), 2, np.mean)
    along = lambda V, t: np.stack([np.interp(t, T, V[:, k]) for k in range(3)], -1)
    for i in range(n):
        a, ph, r, q, sp = i * 2.4, g.random(), radius * g.uniform(0.65, 1.35), g.uniform(0.6, 1.2), g.uniform(2.2, 3.4)

        def fn(u, t, a=a, ph=ph, r=r, q=q, sp=sp):
            d = unit(along(turn, t))
            R = aim(d)
            v = np.mod(ph + u * sp, 1.0)
            p = along(place, t) + s * r * (R[:, :, 0] * np.cos(a) + R[:, :, 1] * np.sin(a)) + d * (s * length * (0.9 - 1.9 * v))[:, None]
            k = env(v, 0.25, 0.6) * env(u / fx.seconds, 0.12, 0.85) * np.interp(t, T, see)
            return p, R, np.stack([s * q * 0.28 * k] * 2 + [s * q * 0.48 * length * k], 1)
        fx.add(dart(c, 2.2), fn)


# ---------------------------------------------------------------- fire and water

@effect("fire", "flames that keep burning", 4.0, "#ff7a1f")
def _fire(fx, s, c, g, n=6, light=1.0):
    hot = C(c)
    foot = "#ff9a1c" if hot[0] > hot[1] > hot[2] else tuple(hot * 0.5 + 0.5 * hot.max())      # a blue or green fire is paler at its foot, not yellow

    def body(k, i):                                                       # a tall flame and two small ones out of the same bed
        q = np.random.default_rng(40 + i)
        a = q.uniform(0, 6.28)
        flame(k, (0.07 * np.cos(a), 0.05 * np.sin(a), 0), q.uniform(1.25, 1.50), q.uniform(0.20, 0.24), foot, tuple(hot))
        for j in (1, 2):
            b = a + 2.1 * j + q.uniform(-0.3, 0.3)
            flame(k, (0.16 * np.cos(b), 0.12 * np.sin(b), 0), q.uniform(0.50, 0.95), q.uniform(0.12, 0.16), foot, tuple(hot), (0.07 * np.cos(b + 0.7), 0.05 * np.sin(b + 0.7)))
    on = lambda u: env(u / fx.seconds, 0.08, 0.88)
    for i in range(3):                                                    # three bodies, one always growing while another sinks
        def fn(u, t, i=i):
            k, w = on(u), u * 2 * np.pi * 1.1 + i * 2.094
            z, r = 0.88 + 0.16 * np.sin(w) + 0.08 * drift(t, 4.0, 11 + i), 0.94 + 0.07 * np.cos(w)
            return fx.at(t), rot_xyz(np.stack([3 * np.sin(u * 3.7 + 2 * i), 4 * np.sin(u * 4.1 + i), 120 * i + 0 * u], 1)), np.stack([s * r * k, s * r * k, s * z * k], 1)
        fx.add(shape(f"fire{i}_{tag(c)}", lambda k, i=i: body(k, i)), fn)
    for i in range(n):                                                    # small ones tear off and go out
        ph, b, L, q = i / n + g.uniform(0, 0.05), i * 2.4, g.uniform(0.45, 0.70), g.uniform(0.7, 1.15)

        def fn(u, t, ph=ph, b=b, L=L, q=q):
            v = np.mod(u / L + ph, 1.0)
            p = np.stack([np.cos(b) * 0.16 * (1 - 0.5 * v) + 0.05 * v * np.sin(u * 7 + b), np.sin(b) * 0.12 * (1 - 0.5 * v), 0.62 + 0.80 * v], 1)
            w = np.clip(v * 5, 0, 1) * (1 - v) ** 0.8 * q * on(u)
            return fx.at(t) + p * s, rot_xyz(np.stack([0 * u, 10 * np.sin(u * 9 + b), 40 * i + 0 * u], 1)), np.stack([s * w * 0.7, s * w * 0.7, s * w * (0.8 + 0.4 * v)], 1)
        fx.add(shape(f"flame{i % 3}_{tag(c)}", lambda k, i=i: flame(k, (0, 0, 0), 0.36 + 0.05 * (i % 3), 0.085, tuple(C(foot) * 0.5 + hot * 0.5), tuple(hot))), fn)
    for i in range(12):                                                   # sparks
        ph, b, L = g.random(), g.uniform(0, 6.28), g.uniform(0.9, 1.5)
        fx.add(ball("#ffb040", 3.4, 8, 6), lambda u, t, ph=ph, b=b, L=L: (lambda v: (fx.at(t) + np.stack([0.22 * np.cos(b) * (1 + v) + 0.14 * np.sin(6 * v + b), 0.18 * np.sin(b) * (1 + v), 0.4 + 1.7 * v], 1) * s, None, s * 0.0095 * env(v, 0.05, 0.6) * on(u)))(np.mod(u / L + ph, 1.0)))
    if light:
        fx.lamp("#ff9a46", lambda u, t: (fx.at(t) + UP * 0.55 * s + [0, -0.15 * s, 0], 85 * light * s * s * env(u / fx.seconds, 0.08, 0.88) * (1 + 0.28 * drift(t, 3.2, 3))), 0.35 * s)


@effect("splash", "water that jumps up in a crown, with drops and rings", 1.1, "#2fb0ee")
def _splash(fx, s, c, g, floor=0.0):
    def crown(k):
        n, m = 72, 9
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        v = np.linspace(0, 1, m)
        A, W = np.meshgrid(a, v, indexing="ij")
        tip = 0.72 + 0.28 * np.abs(np.cos(A * 4.5)) ** 0.6
        r = 0.62 + 0.38 * W ** 1.6
        out, inn = np.stack([r * np.cos(A), r * np.sin(A), W * tip], -1).reshape(-1, 3), np.stack([(r - 0.05 * (1 - W * 0.8)) * np.cos(A), (r - 0.05 * (1 - W * 0.8)) * np.sin(A), W * tip], -1).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(n), np.arange(m - 1), indexing="ij")
        Q = np.stack([i * m + j, ((i + 1) % n) * m + j, ((i + 1) % n) * m + j + 1, i * m + j + 1], -1).reshape(-1, 4)
        top = np.arange(n) * m + m - 1
        rim = np.stack([top, np.roll(top, -1), np.roll(top, -1) + n * m, top + n * m], 1)
        k.put(np.concatenate([out, inn]), [np.concatenate([Q, Q[:, ::-1] + n * m, rim])], fade(c, pale(c, 0.55), 0.15, 1.0), "gloss")
    fx.add(shape(f"crown_{tag(c)}", crown), lambda u, t: (fx.at(t), None, np.stack([s * (0.28 + 0.52 * (1 - np.exp(-6 * u))) * (u < 0.62)] * 2 + [s * 0.85 * np.where(u < 0.62, np.sin(np.pi * np.clip(u / 0.62, 0, 1)) ** 0.8, 0)], 1)))
    m = drop(c)
    for i in range(20):
        a, k_ = i * 2.4, g.uniform(0.5, 1.0)
        P, W = ballistic((0.35 * np.cos(a) * s, 0.35 * np.sin(a) * s, 0), np.array([np.cos(a) * 1.5 * k_, np.sin(a) * 1.5 * k_, g.uniform(2.6, 4.6)]) * s ** 0.5, 1.1, 9.0, 0.2)
        q = s * g.uniform(0.028, 0.062)
        fx.add(m, lambda u, t, P=P, W=W, q=q: (fx.at(np.full(len(t), fx.t0)) + P(u), aim(-W(u)), q * ((u > 0.02) & (P(u)[:, 2] > -0.02)) * smoothstep(0, 0.1, u)))
    for i in range(3):
        wave(fx, torus(pale(c, 0.55), 1.2, 0.05, "gloss"), 0.10 + 0.16 * i, 0.62, 0.3 * s, (1.5 - 0.15 * i) * s, 0.5, lift=0.01)


@effect("drip", "drops that swell, fall and burst on the ground (drop = how far, every = seconds between them)", 3.0, "#2fb0ee")
def _drip(fx, s, c, g, every=0.8, **kw):
    H = kw.get("drop") or (1.2 if fx.to is None else None)
    m, fx.sounds = drop(c), []
    n = max(1, int(fx.seconds / every))
    for i in range(n):
        st = i * every
        h = H or float((fx.at(np.array([fx.t0])) - fx.to(np.array([fx.t0])))[0, 2])
        fall = 0.35 + (2 * h / 11.0) ** 0.5

        def fn(u, t, st=st, h=h, fall=fall):
            w = u - st
            z = np.where(w > 0.35, 0.5 * 11.0 * np.maximum(w - 0.35, 0) ** 2, 0)
            k = np.clip(w / 0.33, 0, 1) * ((w > 0) & (w < fall))
            return fx.at(t) - UP * z[:, None], None, np.stack([0.055 * s * k, 0.055 * s * k, 0.055 * s * k * (1 + 0.5 * np.clip(z, 0, 1))], 1)
        fx.add(m, fn)
        low = lambda t, h=h: fx.at(t) - UP * h
        wave(fx, torus(pale(c, 0.5), 1.2, 0.05, "gloss"), st + fall, 0.40, 0.04 * s, 0.34 * s, 0.6, at=low, lift=0.01)
        fx.sounds.append(("drip", st + fall, 0.8))


@effect("sweat", "drops that jump off a nervous head (at = the face)", 1.3, "#4cc0fa")
def _sweat(fx, s, c, g, side=0.34, n=3):
    m = drop(c)
    for w in range(int(max(1, (fx.seconds - 0.45) / 0.42)) + 1):
        for sd in (1, -1):
            for j in range(n):
                a = np.radians(28 + 30 * j)
                v = np.array([sd * np.cos(a) * 1.5, -0.25, 0.9 + np.sin(a) * 1.3]) * s
                p0 = np.array([sd * side * np.cos(a * 0.8), -0.05, 0.10 + side * np.sin(a * 0.9)]) * s
                P, W = ballistic(p0, v, 0.6, 7.0, 0.6)
                st = 0.42 * w + 0.03 * j
                fx.add(m, lambda u, t, P=P, W=W, st=st: (fx.at(t) + P(np.clip(u - st, 0, 0.6)), aim(-W(np.clip(u - st, 0, 0.6))), 0.056 * s * env((u - st) / 0.5, 0.2, 0.6)))


@effect("tears", "two fountains of tears (at = between the eyes)", 2.4, "#3fb4f6")
def _tears(fx, s, c, g, eyes=0.13, n=15):
    m, L = drop(c), 0.72
    for sd in (1, -1):
        for i in range(n):
            v = np.array([sd * g.uniform(1.0, 1.5), g.uniform(-0.8, -0.35), g.uniform(1.5, 2.1)]) * s
            P, W = ballistic(np.array([sd * eyes, -0.04, 0]) * s, v, L + 0.05, 7.5, 0.4)
            ph, q = i / n, g.uniform(0.6, 1.2)

            def fn(u, t, P=P, W=W, ph=ph, q=q):
                x = u / L - ph
                v = np.mod(x, 1.0)
                ok = (x > 0) & (u + (1 - v) * L < fx.seconds + 0.05)
                return fx.at(t) + P(v * L), aim(-W(v * L)), ok * q * 0.044 * s * env(v, 0.1, 0.65)
            fx.add(m, fn)


@effect("slime", "a blob of goo that flies from at to to and spreads out there", 2.6, "#7ddc3a")
def _slime(fx, s, c, g, n=9):
    tr = 0.0 if fx.to is None else 0.42
    end = fx.at if fx.to is None else fx.to
    a0 = fx.at(np.array([fx.t0]))[0]
    e0 = end(np.array([fx.t0 + tr]))[0]
    goo = lambda name, sh, vox: shape(f"goo_{name}_{tag(c)}", lambda k: k.sdf(sh(), vox, lambda V: C(c) * np.clip(0.75 + 0.6 * V[:, 2:], 0.6, 1.25), "gloss"))
    if tr:
        blob = goo("blob", lambda: sphere((0, 0, 0), 0.8).join(sphere((0.3, 0.1, 0.5), 0.45), 0.3).join(sphere((-0.3, -0.2, -0.6), 0.4), 0.35), 0.12)
        fx.add(blob, lambda u, t: (a0 + (e0 - a0) * np.clip(u / tr, 0, 1)[:, None] + UP * (0.45 * np.sin(np.pi * np.clip(u / tr, 0, 1)))[:, None], rot_xyz(np.stack([400 * u, 160 * u, 0 * u], 1)), np.stack([0.24 * s * (u < tr) * (1 + 0.2 * np.sin(u * 40)), 0.24 * s * (u < tr) * (1 - 0.2 * np.sin(u * 40)), 0.24 * s * (u < tr)], 1)))

    def pool():
        r = np.random.default_rng(4)
        q = ellipsoid((0, 0, 0), (0.62, 0.62, 0.13))
        for i in range(9):
            b, d = i * 0.70 + r.uniform(-0.15, 0.15), r.uniform(0.62, 0.98)
            q = q.join(round_cone((0.4 * np.cos(b), 0.4 * np.sin(b), 0), (d * np.cos(b), d * np.sin(b), 0), 0.12, r.uniform(0.07, 0.14)), 0.12)
        return q.join(ellipsoid((0.05, 0, 0.08), (0.34, 0.30, 0.18)), 0.12)
    fx.add(goo("pool", pool, 0.045), lambda u, t: (np.tile(e0, (len(t), 1)), None, np.stack([s * 0.72 * EASE["back"](np.clip((u - tr) / 0.22, 0, 1)) * (u > tr) * (1 - smoothstep(fx.seconds - 0.3, fx.seconds, u))] * 2 + [s * (0.7 + 0.5 * np.exp(-np.maximum(u - tr, 0) * 4) * np.cos((u - tr) * 22)) * (u > tr) * (1 - smoothstep(fx.seconds - 0.3, fx.seconds, u))], 1)))
    burst(fx, drop(c), 14, tr, 0.6, 3.4 * s, 0.050 * s, 10.0, 0.6, 0.1, at=lambda t: np.tile(e0, (len(t), 1)))
    fx.peak = fx.t0 + tr
    fx.sounds = [("slime", tr, 1.0)]


# ---------------------------------------------------------------- feelings and signs

def heart_mesh(c, glow=None):
    def make(k):
        s = round_cone((0.30, 0, 0.24), (0, 0, -0.62), 0.34, 0.06).join(round_cone((-0.30, 0, 0.24), (0, 0, -0.62), 0.34, 0.06), 0.07)
        k.sdf(s, 0.065, lambda V: C(c) * np.clip(0.85 + 0.35 * V[:, 2:], 0.6, 1.2), "glow" if glow else "gloss", glow=glow or 0)
    return shape(f"heart_{tag(c)}_{glow}", make)


def rising(fx, meshes, s, g, n, life, size, high=1.0, wide=0.35, tilt=16.0, spin=0.0):
    """Signs that float up one after the other."""
    for i in range(n):
        dl = (fx.seconds - life) * i / max(n - 1, 1)
        x, y, q, h = g.uniform(-wide, wide), g.uniform(-0.12, 0.12), g.uniform(0.75, 1.2), g.uniform(0, 6.28)

        def fn(u, t, dl=dl, x=x, y=y, q=q, h=h):
            v = (u - dl) / life
            w = np.clip(v, 0, 1)
            p = np.stack([x * (0.5 + 0.8 * w) + 0.09 * np.sin(5.5 * w + h), y + 0 * w, high * w ** 0.85], 1) * s
            return fx.at(t) + p - UP * 0.35 * s, fx.face(len(t), tilt * np.sin(6 * w + h) + spin * w), s * q * size * EASE["back"](np.clip(v / 0.22, 0, 1)) * ((v > 0) & (v < 1)) * (1 - smoothstep(0.75, 1.0, v))
        fx.add(meshes[i % len(meshes)], fn)


@effect("hearts", "hearts that float up", 2.4, "#ff4a6e")
def _hearts(fx, s, c, g, n=9):
    rising(fx, [heart_mesh(c), heart_mesh(pale(c, 0.25)), heart_mesh(c)], s, g, n, 1.35, 0.17)


def note_mesh(c, two=False):
    def make(k):
        O = np.stack([0.17 * np.cos(np.linspace(0, 2 * np.pi, 22, endpoint=False)), 0.125 * np.sin(np.linspace(0, 2 * np.pi, 22, endpoint=False))], 1)
        for x in ((-0.24, 0.24) if two else (0,)):
            k.slab(O, -0.07, 0.07, c, "gloss", 0.03, at=(x, 0, -0.38), R=(0, -18, 0))
            k.tube(np.array([(x + 0.145, 0, -0.36), (x + 0.145, 0, 0.42 + 0.12 * (x > 0))]), 0.038, c, "gloss", 10)
        if two:
            k.slab(np.array([(-0.13, 0.26), (0.42, 0.40), (0.42, 0.58), (-0.13, 0.44)]), -0.045, 0.045, c, "gloss", 0.02)
        else:
            P = curve([(0.145, 0, 0.42), (0.24, 0, 0.24), (0.38, 0, 0.12), (0.34, 0, -0.08)], 14)
            k.tube(P, np.linspace(0.065, 0.018, 14), c, "gloss", 9)
    return shape(f"note_{tag(c)}_{two}", make)


@effect("notes", "notes that float up: a song, a happy whistle", 2.6, None)
def _notes(fx, s, c, g, n=7):
    cs = [c] * 3 if c else ["#ff5b7f", "#3fa9f5", "#ffb52e"]
    rising(fx, [note_mesh(cs[0]), note_mesh(cs[1], True), note_mesh(cs[2])], s, g, n, 1.5, 0.34, 1.05, 0.45, 20)


@effect("stars", "stars that circle a dizzy head", 2.6, "#ffd23f")
def _stars(fx, s, c, g, n=5, radius=0.40, turns=0.9):
    m = shape(f"star_{tag(c)}", lambda k: k.slab(rounded(star(5, 1.0, 0.50), 0.13), -0.17, 0.17, lambda V: C(c) * np.clip(0.95 + 0.25 * V[:, 2:], 0.7, 1.2), "gloss", 0.09))
    for i in range(n):
        def fn(u, t, i=i):
            a = 2 * np.pi * (i / n + turns * u)
            p = np.stack([radius * np.cos(a), radius * 0.92 * np.sin(a), 0.07 * np.sin(a + 1.2 * u) + 0.03 * np.sin(6 * u + i)], 1) * s
            return fx.at(t) + p - UP * 0.14 * s, rot_xyz(np.stack([0 * u, 25 * np.sin(5 * u + i), 60 * np.cos(a) + fx.yaw], 1)), s * 0.115 * popin(u - 0.05 * i, fx.seconds - 0.05 * i)
        fx.add(m, fn)


@effect("anger", "the red mark of anger that throbs at a head", 1.6, "#e8262b")
def _anger(fx, s, c, g):
    def make(k):
        for sx in (1, -1):
            for sz in (1, -1):
                P = curve([(0.17 * sx, 0, 0.86 * sz), (0.20 * sx, 0, 0.32 * sz), (0.32 * sx, 0, 0.20 * sz), (0.86 * sx, 0, 0.17 * sz)], 18)
                k.tube(P, 0.11 * np.sin(np.pi * np.linspace(0.12, 0.88, 18)) ** 0.5, c, "gloss", 12)
    fx.add(shape(f"anger_{tag(c)}", make), lambda u, t: (fx.at(t) + np.array([0.30, -0.22, -0.24]) * s, fx.face(len(t), 12 + 5 * np.sin(u * 22)), 0.21 * s * popin(u, fx.seconds) * (1 + 0.17 * np.sin(u * 15) ** 2)))


def sign(ch, c, depth=0.10):
    def make(k):
        letters(k, ch, 1.4, dark(c, 0.22), "matte", at=(0, 0.07, 0), depth=depth * 0.9, bold=0.105)
        letters(k, ch, 1.4, c, "gloss", at=(0, -0.05, 0), depth=depth, bold=0.055)
    return shape(f"sign_{ch}_{tag(c)}", make)


@effect("zzz", "Z after Z rising from a sleeper", 4.5, "#a9ccff")
def _zzz(fx, s, c, g, every=0.62, life=1.7, side=1.0):
    m = sign("Z", c)
    for i in range(int(max(fx.seconds - life, 0) / every) + 1):
        def fn(u, t, dl=i * every):
            v = np.clip((u - dl) / life, 0, 1)
            return fx.at(t) + np.stack([side * (0.24 + 0.42 * v + 0.07 * np.sin(7 * v)), 0 * v - 0.1, 0.95 * v - 0.28], 1) * s, fx.face(len(t), 14 * np.sin(6 * v)), s * (0.11 + 0.24 * v) * env(v, 0.10, 0.80)
        fx.add(m, fn)


@effect("question", "a big question mark that pops up over a head", 1.6, "#ffc62e")
def _question(fx, s, c, g):
    fx.add(sign("?", c), lambda u, t: (fx.at(t) + UP * (s * (0.14 + 0.03 * np.sin(u * 5)))[:, None], fx.face(len(t), 10 * np.sin(u * 4.5)), 0.52 * s * popin(u, fx.seconds)))


@effect("exclaim", "a big exclamation mark: somebody notices something", 1.1, "#ff3b30")
def _exclaim(fx, s, c, g):
    fx.add(sign("!", c), lambda u, t: (fx.at(t) + np.stack([0.02 * s * np.sin(u * 60) * np.exp(-u * 5), 0 * u, s * (0.14 + 0.10 * np.exp(-u * 8))], 1), fx.face(len(t), 0.0), np.stack([0.54 * s * popin(u, fx.seconds, 0.2)] * 2 + [0.54 * s * popin(u, fx.seconds, 0.2) * (1 + 0.35 * np.exp(-u * 9) * np.cos(u * 26))], 1)))


@effect("idea", "a bulb that lights up over a head", 1.9, "#ffd21f")
def _idea(fx, s, c, g, light=1.0):
    def make(k):
        a = np.linspace(-0.80, np.pi / 2, 14)
        k.lathe([(0.20, -0.62), (0.22, -0.40)] + [(0.52 * np.cos(b), 0.14 + 0.52 * np.sin(b)) for b in a], fade(dark(c, 0.75), pale(c, 0.35), -0.5, 0.5), "glow", sides=28, crease=80, glow=1.7)
        for z in (-0.92, -0.81, -0.70):
            k.ring((0, 0, z), (0, 0, 1), 0.19, 0.055, "#b9c3cf", "metal", 24, 10)
        k.lathe([(0, -1.10), (0.09, -1.06), (0.17, -0.96), (0.19, -0.62)], "#8f9aa8", "metal", sides=22)
    lit = lambda u: smoothstep(0.16, 0.24, u)
    mid = lambda t: fx.at(t) + UP * 0.12 * s
    fx.add(shape(f"bulb_{tag(c)}", make), lambda u, t: (mid(t) + UP * (0.02 * s * np.sin(u * 5))[:, None], fx.face(len(t), 5 * np.sin(u * 5)), 0.31 * s * popin(u, fx.seconds)))
    for i in range(7):
        b = np.radians(-102 + 34 * i)
        d = rot_xyz([[0, 0, fx.yaw]])[0] @ np.array([np.sin(b), 0, np.cos(b)])
        fx.add(dart("#fff0a0", 4.0), lambda u, t, d=d: (mid(t) + (UP * 0.045 + d * 0.33) * s + d * (0.05 * s * np.sin(u * 8))[:, None], np.tile(aim(d), (len(t), 1, 1)), np.stack([0.55 * s * lit(u) * popin(u, fx.seconds)] * 2 + [0.075 * s * lit(u) * popin(u, fx.seconds)], 1)))
    if light:
        fx.lamp(c, lambda u, t: (mid(t) + [0, -0.35 * s, -0.05 * s], 24 * light * s * s * lit(u) * popin(u, fx.seconds)), 0.2)


@effect("confetti", "coloured paper: shot up from at, or falling from above (mode='rain')", 4.5, None)
def _confetti(fx, s, c, g, n=90, mode="burst", wide=3.0, high=4.5):
    cs = [c] if c else ["#ff4f6d", "#ffd23f", "#3fc1ff", "#58d68d", "#b06bff", "#ff8a3c"]
    ms = []
    for i, q in enumerate(cs):
        ms.append(shape(f"paper_{tag(q)}_{i % 3}", lambda k, q=q, i=i: k.slab([np.array([(-0.5, -0.32), (0.5, -0.32), (0.5, 0.32), (-0.5, 0.32)]), star(5, 0.55, 0.25), np.stack([0.42 * np.cos(np.linspace(0, 6.283, 14, endpoint=False)), 0.42 * np.sin(np.linspace(0, 6.283, 14, endpoint=False))], 1)][i % 3], -0.02, 0.02, q, "matte", 0.006)))
    for i in range(n):
        e, h, q, w = g.uniform(-420, 420, 3), g.uniform(0, 360, 3), s * g.uniform(0.095, 0.15), g.uniform(0, 6.28)
        if mode == "burst":
            d = unit(np.array([g.normal(0, 0.55), g.normal(0, 0.45), 1.0]))
            v0, k_, fall = d * g.uniform(3.4, 7.6) * s ** 0.5, 2.3, g.uniform(0.55, 0.95)
            path = lambda u, v0=v0, k_=k_, fall=fall: v0 * ((1 - np.exp(-k_ * u)) / k_)[:, None] - UP * (fall * np.maximum(u - 0.35 + 0.35 * np.exp(-u * 3), 0))[:, None]
        else:
            p0, fall = np.array([g.uniform(-wide, wide), g.uniform(-wide, wide) * 0.7, high + g.uniform(0, 1.3 * fx.seconds)]), g.uniform(0.9, 1.5)
            path = lambda u, p0=p0, fall=fall: p0 - UP * (fall * u)[:, None]

        def fn(u, t, path=path, e=e, h=h, q=q, w=w):
            u = np.maximum(u, 0)
            p = fx.at(np.full(len(t), fx.t0)) + path(u) + np.stack([0.16 * np.sin(2.6 * u + w), 0.12 * np.cos(2.1 * u + w), 0 * u], 1) * smoothstep(0.2, 1.0, u)[:, None]
            low = fx.at(np.full(len(t), fx.t0))[:, 2] - (0.0 if mode == "burst" else -0.02)
            down = p[:, 2] < low + 0.02 if mode != "burst" else p[:, 2] < low - 3.0
            return p, rot_xyz(h + e * u[:, None]), q * smoothstep(0, 0.08, u) * (1 - smoothstep(fx.seconds - 0.5, fx.seconds, u)) * ~down
        fx.add(ms[i % len(ms)], fn)


# ---------------------------------------------------------------- weather: thousands of pieces that wrap around for ever

def _weather_group():
    t = bpy.data.node_groups.get("FX_weather")
    if t:
        return t
    t = bpy.data.node_groups.new("FX_weather", "GeometryNodeTree")
    new = lambda n, ty, d=None: (lambda s: setattr(s, "default_value", d) if d is not None else None)(t.interface.new_socket(n, in_out="INPUT", socket_type=ty))
    new("Geometry", "NodeSocketGeometry")
    new("Piece", "NodeSocketObject")
    new("Box", "NodeSocketVector", (12, 10, 7))
    new("Way", "NodeSocketVector", (0, 0, -1))
    new("Turn", "NodeSocketVector", (0, 0, 0))
    new("Origin", "NodeSocketVector", (0, 0, 0))
    new("Time", "NodeSocketFloat", 0.0)
    new("Sway", "NodeSocketFloat", 0.1)
    new("Spin", "NodeSocketFloat", 0.0)
    new("Amount", "NodeSocketFloat", 1.0)
    new("Near", "NodeSocketFloat", 1.0)
    t.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    G = Graph(t)
    i = G.node("NodeGroupInput")
    a = lambda n, k="FLOAT": G.node("GeometryNodeInputNamedAttribute", {"Name": n}, data_type=k).outputs[0]
    tm, box, u, sp, ph = i.outputs["Time"], i.outputs["Box"], a("u", "FLOAT_VECTOR"), a("speed"), a("phase")
    move = G.vmath("DIVIDE", G.vmath("SUBTRACT", G.vmath("SCALE", i.outputs["Way"], scale=G.math("MULTIPLY", tm, sp)), i.outputs["Origin"]), box)
    f = G.vmath("FRACTION", G.vmath("ADD", G.vmath("ADD", u, move), (500.0, 500.0, 500.0)))
    p = G.vmath("MULTIPLY", G.vmath("SUBTRACT", f, (0.5, 0.5, 0.5)), box)
    sw = lambda k, o: G.math("MULTIPLY", G.math("SINE", G.math("ADD", G.math("MULTIPLY", tm, G.math("MULTIPLY", sp, k)), G.math("ADD", ph, o))), i.outputs["Sway"])
    p = G.vmath("ADD", p, G.comb(sw(1.9, 0.0), sw(1.4, 1.6), 0.0))
    e = G.sep(G.vmath("ABSOLUTE", G.vmath("SUBTRACT", f, (0.5, 0.5, 0.5))))
    edge = G.math("MAXIMUM", G.math("MAXIMUM", e[0], e[1]), e[2])
    cam = G.node("GeometryNodeObjectInfo", {"Object": G.node("GeometryNodeInputActiveCamera").outputs[0]}, transform_space="RELATIVE")
    far = G.vmath("LENGTH", G.vmath("SUBTRACT", p, cam.outputs["Location"]))
    r = G.math("MULTIPLY", G.math("MULTIPLY", a("size"), G.range(edge, 0.495, 0.45)), G.math("MULTIPLY", i.outputs["Amount"], G.range(far, i.outputs["Near"], G.math("MULTIPLY", i.outputs["Near"], 2.2))))
    pts = G.node("GeometryNodeMeshToPoints", {"Mesh": i.outputs[0], "Position": p})
    ob = G.node("GeometryNodeObjectInfo", {"Object": i.outputs["Piece"]}, transform_space="ORIGINAL")
    rnd = G.vmath("SCALE", a("rnd", "FLOAT_VECTOR"), scale=G.math("ADD", 1.0, G.math("MULTIPLY", tm, i.outputs["Spin"])))
    rot = G.vmath("ADD", i.outputs["Turn"], G.vmath("SCALE", rnd, scale=G.math("GREATER_THAN", i.outputs["Spin"], 0.0001)))
    ins = G.node("GeometryNodeInstanceOnPoints", {"Points": pts.outputs[0], "Instance": ob.outputs["Geometry"], "Rotation": rot, "Scale": r})
    G.node("NodeGroupOutput", {0: ins.outputs[0]})
    return t


def weather(fx, mesh, n, box, way, size, sway=0.1, spin=0.0, turn=(0, 0, 0), near=1.0, vary=0.35):
    g = fx.rng
    me = bpy.data.meshes.new(fx.name)
    me.vertices.add(n)
    core.set_attr(me, "u", g.random((n, 3)), "FLOAT_VECTOR")
    core.set_attr(me, "rnd", g.uniform(-3.1, 3.1, (n, 3)), "FLOAT_VECTOR")
    core.set_attr(me, "speed", g.uniform(1 - vary, 1 + vary, n))
    core.set_attr(me, "phase", g.random(n) * 6.283)
    core.set_attr(me, "size", g.uniform(size[0], size[1], n))
    o = core.add(bpy.data.objects.new(fx.name, me), fx.coll)
    piece = bpy.data.objects.new(fx.name + "_piece", mesh)
    core.add(piece, fx.coll)
    piece.hide_render = piece.hide_viewport = True
    o.hide_render = o.hide_viewport = True
    o.visible_shadow = False
    m = o.modifiers.new("Weather", "NODES")
    m.node_group = _weather_group()
    for k, v in (("Piece", piece), ("Box", box), ("Way", way), ("Turn", tuple(np.radians(turn))), ("Sway", sway), ("Spin", spin), ("Near", near)):
        core.set_input(m, k, v)
    paths = {k: core.node_input(m, k)[2] for k in ("Time", "Origin", "Amount")}

    def go(frames, t, u, on):
        if not on.any():
            bake_hide(o, frames[[0, -1]], [True, True])
            return
        bake_hide(o, frames, ~on)
        p = fx.at(t) + UP * (box[2] / 2 - 0.3)
        bake_object(o, frames, p)
        bake(o, paths["Origin"], frames, p)
        bake(o, paths["Time"], frames, t)
        bake(o, paths["Amount"], frames, np.where(on, smoothstep(-0.01, 0.6, u) * (1 - smoothstep(fx.life - 0.8, fx.life, u)) if fx.life < FOREVER else 1.0, 0.0))
    fx.extra.append(go)
    return o


@effect("snow", "falling snow (at = the middle of the ground; box, wind, amount)", FOREVER, "#ffffff")
def _snow(fx, s, c, g, box=(16, 14, 8), wind=(0.45, -0.1), amount=1.0, fall=0.55):
    weather(fx, shape(f"flake_{tag(c)}", lambda k: k.ball((0, 0, 0), 1.0, c, "puff", nu=8, nv=6, glow=4.0)), int(3600 * amount), box, (*wind, -fall), (0.010 * s, 0.027 * s), 0.12, near=1.2)


@effect("rain", "falling rain, with rings on the ground when floor=P.ground is given (box, wind, amount)", FOREVER, "#cfe6fb")
def _rain(fx, s, c, g, box=(14, 12, 7), wind=(1.2, 0.0), amount=1.0, fall=11.0, floor=None):
    a = float(np.degrees(np.arctan2(wind[0], fall)))
    m = shape(f"rain_{tag(c)}", lambda k: k.lathe([(0, -1.0), (0.030, -0.5), (0.034, 0.3), (0, 1.0)], c, "glow", sides=5, crease=80, glow=1.0))
    weather(fx, m, int(2600 * amount), box, (*wind, -fall), (0.17 * s, 0.30 * s), 0.0, turn=(0, -a, 0), near=1.0, vary=0.15)
    if floor is not None:                                                 # small rings where drops land
        t = shape(f"ripple_{tag(c)}", lambda k: k.ring((0, 0, 0), (0, 0, 1), 1.0, 0.09, c, "glow", 20, 5, glow=0.8))
        for i in range(46):
            x, y, ph, L = g.uniform(-0.45, 0.45) * box[0], g.uniform(-0.45, 0.45) * box[1], g.random(), g.uniform(0.35, 0.55)

            def fn(u, tt, x=x, y=y, ph=ph, L=L):
                v = np.mod(u / L + ph, 1.0)
                k = np.floor(u / L + ph)
                p = fx.at(tt).copy()
                p[:, 0] += x + 1.7 * np.sin(k * 12.9)
                p[:, 1] += y + 1.7 * np.sin(k * 7.7)
                p[:, 2] = floor(p[:, 0], p[:, 1]) + 0.012 if callable(floor) else floor + 0.012
                return p, None, np.stack([0.13 * s * v ** 0.6] * 2 + [0.10 * s * (1 - v)], 1)
            fx.add(t, fn)


@effect("leaves", "leaves that sail through the air (box, wind, amount)", FOREVER, "#e08a2e")
def _leaves(fx, s, c, g, box=(12, 9, 5), wind=(0.9, 0.0), amount=1.0, fall=0.55):
    def make(k, cc=c):
        V, Q, t = blade(1.0, 0.30, 0.5, 9, 0.25)
        k.put(V - [0, 0, 0.5], Q, C(cc) * (0.70 + 0.5 * t[:, None]), "leaf")
    for i, cc in enumerate((c, pale(c, 0.25), dark(c, 0.7))):
        weather(fx, shape(f"leaf_{tag(cc)}", lambda k, cc=cc: make(k, cc)), int(45 * amount), box, (*wind, -fall), (0.16 * s, 0.30 * s), 0.35, 0.45, near=1.5)


@effect("embers", "glowing sparks that rise from a fire (box, amount)", FOREVER, "#ff8a2e")
def _embers(fx, s, c, g, box=(8, 6, 5), wind=(0.25, 0.0), amount=1.0, rise=0.8):
    weather(fx, ball(c, 2.4, 8, 6), int(220 * amount), box, (*wind, rise), (0.008 * s, 0.024 * s), 0.25, near=1.0)


@effect("bubbles", "soap bubbles or bubbles under water that rise (box, amount)", FOREVER, "#bfe9ff")
def _bubbles(fx, s, c, g, box=(5, 4, 4), wind=(0.1, 0.0), amount=1.0, rise=0.55):
    def make(k):
        k.ball((0, 0, 0), 1.0, lambda V: C(c) * (0.7 + 0.5 * np.stack([np.sin(V[:, 2] * 4) ** 2, np.sin(V[:, 2] * 4 + 1.2) ** 2, np.sin(V[:, 2] * 4 + 2.4) ** 2], 1)), "rim", nu=26, nv=16, glow=3.4)
        k.ball((-0.38, -0.72, 0.42), (0.16, 0.05, 0.12), "#ffffff", "glow", nu=8, nv=6, glow=3.0)
    weather(fx, shape(f"bubble_{tag(c)}", make), int(60 * amount), box, (*wind, rise), (0.04 * s, 0.14 * s), 0.22, near=1.0)
