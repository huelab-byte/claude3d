"""Fur grooming in numpy -> Blender hair curves.

Every strand is computed here (direction, bend, clumps, strays, colour), so the groom is
repeatable and needs no manual combing. Strands on a deforming mesh follow it through the
"Deform Curves on Surface" node; a second modifier adds wind.
"""
import bpy
import numpy as np
from mathutils.kdtree import KDTree

from . import core
from .sdf import gradient, noise3, unit


def triangulate(Q):
    return np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]) if Q.shape[1] == 4 else Q


def vertex_normals(V, T):
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    out = np.zeros_like(V)
    for i in range(3):
        np.add.at(out, T[:, i], n)
    return unit(out)


def scatter(V, T, count, density, rng):
    """Random roots on triangles. `density` is per-vertex 0..1. Returns tri index, bary, pos, normal."""
    e1, e2 = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    area = np.linalg.norm(np.cross(e1, e2), axis=1) * 0.5
    w = area * np.clip(density[T].mean(1), 0, None)
    tri = np.sort(rng.choice(len(T), size=count, p=w / w.sum()))
    r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
    bary = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], -1).astype(np.float32)
    N = vertex_normals(V, T)
    pos = np.einsum("nij,ni->nj", V[T[tri]], bary)
    nrm = unit(np.einsum("nij,ni->nj", N[T[tri]], bary))
    return tri, bary, pos.astype(np.float32), nrm.astype(np.float32)


def nearest(points, queries):
    kd = KDTree(len(points))
    for i, p in enumerate(points.tolist()):
        kd.insert(p, i)
    kd.balance()
    find = kd.find
    return np.fromiter((find(q)[1] for q in queries.tolist()), np.int64, len(queries))


def grow(root, nrm, length, flow, rng, segs=6, lift=0.45, droop=0.0, sdf=None, clearance=0.12,
         wave=0.10, wave_scale=9.0, frizz=0.05, clumps=((28, 0.55, 1.4),), strays=0.04, curl=0.0):
    """Return strand points (S, segs+1, 3).

    flow      direction the coat lies in (S,3), projected on the skin internally
    lift      0 = flat on the skin, 1 = straight up
    droop     how much gravity pulls the strand as it goes out
    clumps    list of (strands per clump, strength 0..1, tightening power)
    """
    S = len(root)
    root, nrm = root.astype(np.float32), nrm.astype(np.float32)
    lay = unit(flow - nrm * np.einsum("ij,ij->i", flow, nrm)[:, None] + 1e-5)
    lift = np.broadcast_to(np.asarray(lift, np.float32), (S,))[:, None]
    droop = np.broadcast_to(np.asarray(droop, np.float32), (S,))[:, None]
    jitter = np.stack([noise3(root, wave_scale, s) for s in (11, 12, 13)], -1) * wave
    frizzv = rng.normal(0, 1, (S, 3)).astype(np.float32) * frizz
    d0 = unit(nrm * lift + lay * (1 - lift) + jitter + frizzv)
    step = (length / segs)[:, None]
    down = np.array([0, 0, -1], np.float32)
    P = np.empty((S, segs + 1, 3), np.float32)
    P[:, 0] = p = root
    d = d0
    side = np.cross(d0, nrm)
    phase = rng.random(S) * 6.283
    for k in range(1, segs + 1):
        t = k / segs
        d = unit(d + (lay * 0.55 * (1 - lift) + down * droop) * (1.6 / segs))
        if curl:
            a = phase + t * 9.0
            d = unit(d + (side * np.sin(a)[:, None] + nrm * np.cos(a)[:, None]) * curl * t)
        p = p + d * step
        if sdf is not None:
            dist = sdf(p)
            need = clearance * length * min(1.0, t * 1.5)
            low = np.nonzero(dist < need)[0]
            if len(low):
                g = gradient(sdf, p[low], 2e-3)
                p = p.copy()
                p[low] += g * (need[low] - dist[low])[:, None]
        P[:, k] = p
    return clump(P, length, rng, clumps, strays)


def clump(P, length, rng, clumps=((28, 0.55, 1.4),), strays=0.04, wild=0.35):
    """Gather strands into locks: every strand bends towards the leading strand of its clump, more so at the tip."""
    S, segs, root = len(P), P.shape[1] - 1, P[:, 0].copy()
    t = np.linspace(0, 1, segs + 1, dtype=np.float32)
    loose = rng.random(S) < strays
    for per, strength, power in clumps:
        centres = rng.choice(S, max(1, S // per), replace=False)
        own = centres[nearest(root[centres], root)]
        k = strength * t[None] ** power * (0.75 + 0.5 * rng.random((S, 1)))
        k = np.where(loose[:, None], k * 0.15, np.clip(k, 0, 0.97)).astype(np.float32)
        gap = np.linalg.norm(root[own] - root, axis=1) / np.maximum(length, 1e-6)
        k = k * np.clip(1.7 - 1.5 * gap, 0, 1)[:, None].astype(np.float32)  # no star bursts in sparse, short coats
        # follow the clump's leading strand, scaled to this strand's own length
        lead = P[own] - P[own, :1]
        ratio = np.clip(length / np.maximum(length[own], 1e-6), 0.5, 1.6)[:, None, None]
        target = P[own, :1] + lead * ratio
        P = P + (target - P) * k[..., None]
        P[:, 0] = root
    if strays:
        P[loose] = P[loose, :1] + (P[loose] - P[loose, :1]) * (1 + wild * rng.random((loose.sum(), 1, 1)))
    return P.astype(np.float32)


def comb(root, length, flow, sdf, rng, segs=8, rise=0.03, start=0.0, wave=0.10, wave_scale=9.0, frizz=0.04, drop=0.0, curl=0.0, turns=3.0,
         clumps=((60, 0.55, 1.3), (12, 0.35, 1.5)), strays=0.03, settle=1, push=None, wild=0.35):
    """Long hair combed over a solid: strands follow the field flow(points) and stay close to the surface `sdf`,
    `rise` above it. drop: how freely a strand falls once it leaves the solid."""
    S = len(root)
    p = root.astype(np.float32)
    P = np.empty((S, segs + 1, 3), np.float32)
    P[:, 0] = p
    rise = np.broadcast_to(np.asarray(rise, np.float32), (S,))
    drop = np.broadcast_to(np.asarray(drop, np.float32), (S,))[:, None]
    step = (length / segs)[:, None].astype(np.float32)
    off = rng.normal(0, 1, (S, 3)).astype(np.float32) * frizz
    own = rng.uniform(0.75, 1.25, S).astype(np.float32)
    phase = rng.random(S) * 6.283
    d = unit(flow(p))
    for k in range(1, segs + 1):
        t = k / segs
        w = np.stack([noise3(p, wave_scale, s) for s in (11, 12, 13)], -1) * wave
        d = unit(d * 0.45 + unit(flow(p)) * 0.55 + w + off + np.array([0, 0, -1], np.float32) * drop * t)
        p = p + d * step
        dist = sdf(p)
        g = push(p) if push else gradient(sdf, p, 2e-3)
        want = start + rise * own * np.sin(min(1.0, t * 1.15) * np.pi * 0.62)
        gap = want - dist
        pull = np.where(gap > 0, 1.0, 0.65 * (1 - drop[:, 0]))
        p = p + g * (gap * pull)[:, None]
        for _ in range(settle - 1):                                       # joined shapes measure too short: ask again until the strand is really outside
            gap = want - sdf(p)
            p = p + g * np.maximum(gap, 0)[:, None]
        if curl:
            a = phase + t * turns * 6.283
            side = np.cross(d, g)
            P[:, k] = p + (side * np.sin(a)[:, None] + g * (1 + np.cos(a))[:, None]) * curl * min(1.0, 2 * t)
        else:
            P[:, k] = p
    return clump(P, length, rng, clumps, strays, wild)


def curves_object(name, P, coll, mat, r_root, r_tip=0.12, colour=None, tip=None, shape=0.6):
    """Create a hair-curves object. `r_tip` is relative to the root radius."""
    S, K, _ = P.shape
    cu = bpy.data.hair_curves.new(name)
    cu.add_curves([K] * S)
    cu.attributes["position"].data.foreach_set("vector", P.ravel())
    t = np.linspace(0, 1, K)
    r = r_root * (1 - (1 - r_tip) * t ** (1 / max(shape, 1e-3)))
    core.set_attr(cu, "radius", np.tile(r, S), "FLOAT", "POINT")
    if colour is not None:
        full = lambda c: core.rgba(np.broadcast_to(np.asarray(c, np.float32), (S, 3)))
        core.set_attr(cu, "fur", full(colour), "FLOAT_COLOR", "CURVE")
        core.set_attr(cu, "tip", full(colour if tip is None else tip), "FLOAT_COLOR", "CURVE")
    cu.materials.append(mat)
    return core.add(bpy.data.objects.new(name, cu), coll)


# ---------------------------------------------------------------- following a skinned mesh

def atlas_uv(obj, T_of_polys, name="FurUV"):
    """Give every quad its own cell in UV space, so each UV points at exactly one skin position."""
    me = obj.data
    M = len(me.polygons)
    n = int(np.ceil(np.sqrt(M)))
    c = np.stack([np.arange(M) % n, np.arange(M) // n], -1).astype(np.float64)
    corner = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])
    uv = ((c[:, None] + corner[None]) / n).astype(np.float32)
    layer = me.uv_layers.new(name=name)
    layer.data.foreach_set("uv", uv.reshape(-1, 2).ravel())
    return uv


def bind(hair, surface, uv, tri, bary):
    """Bind strands (rooted on `tri`/`bary` of the quad mesh) to a deforming surface."""
    M = len(uv)
    bary = np.clip(bary, 1e-3, None)                                      # a root on the very edge of a face is lost: Blender finds no face there and the hair stays behind in the air
    bary = bary / bary.sum(1, keepdims=True)
    quad, half = tri % M, tri // M
    pick = np.where(half[:, None] == 0, [[0, 1, 2]], [[0, 2, 3]])
    root_uv = np.einsum("nij,ni->nj", uv[quad[:, None], pick], bary)
    hair.data.surface = surface
    hair.data.surface_uv_map = "FurUV"
    core.set_attr(hair.data, "surface_uv_coordinate", root_uv, "FLOAT2", "CURVE")
    surface.add_rest_position_attribute = True
    m = hair.modifiers.new("Follow skin", "NODES")
    m.node_group = _follow_group()
    hair.parent = surface
    return m


def _follow_group():
    g = bpy.data.node_groups.get("FurFollow")
    if g:
        return g
    g = bpy.data.node_groups.new("FurFollow", "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    G = core.Graph(g)
    i = G.node("NodeGroupInput")
    d = G.node("GeometryNodeDeformCurvesOnSurface", {0: i.outputs[0]})
    G.node("NodeGroupOutput", {0: d.outputs[0]})
    return g


def _wind_group():
    """Bends strand tips. The control object's location is the wind vector (x, y, z),
    its scale.x is the turbulence amount and its scale.y the ripple speed."""
    g = bpy.data.node_groups.get("FurWind")
    if g:
        return g
    g = bpy.data.node_groups.new("FurWind", "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Control", in_out="INPUT", socket_type="NodeSocketObject")
    s = g.interface.new_socket("Amount", in_out="INPUT", socket_type="NodeSocketFloat")
    s.default_value = 1.0
    s = g.interface.new_socket("Ripple", in_out="INPUT", socket_type="NodeSocketFloat")
    s.default_value = 2.0
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    G = core.Graph(g)
    i = G.node("NodeGroupInput")
    info = G.node("GeometryNodeObjectInfo", {"Object": i.outputs["Control"]}, transform_space="ORIGINAL")
    me_ = G.node("GeometryNodeObjectInfo", {"Object": G.node("GeometryNodeSelfObject").outputs[0]}, transform_space="ORIGINAL")
    inv = G.node("FunctionNodeInvertRotation", {0: me_.outputs["Rotation"]})
    wind = G.node("FunctionNodeRotateVector", {0: info.outputs["Location"], 1: inv.outputs[0]}).outputs[0]
    turb = G.node("ShaderNodeSeparateXYZ", {0: info.outputs["Scale"]})
    sec = G.node("GeometryNodeInputSceneTime").outputs["Seconds"]
    par = G.node("GeometryNodeSplineParameter")
    f = G.math("POWER", par.outputs["Factor"], 1.6)
    ln = G.node("GeometryNodeSplineLength").outputs["Length"]
    pos = G.node("GeometryNodeInputPosition").outputs[0]
    drift = G.vmath("SCALE", wind, scale=G.math("MULTIPLY", sec, turb.outputs[1]))
    where = G.vmath("SUBTRACT", pos, drift)
    n = G.noise(i.outputs["Ripple"], 2.0, 0.5, where, color=True)
    n = G.vmath("SUBTRACT", n, (0.5, 0.5, 0.5))
    n = G.vmath("SCALE", n, scale=turb.outputs[0])
    gust = G.math("ADD", 0.65, G.math("MULTIPLY", 0.8, G.noise(0.9, 1.0, 0.5, where)))
    push = G.vmath("ADD", G.vmath("SCALE", wind, scale=gust), n)
    amt = G.math("MULTIPLY", G.math("MULTIPLY", f, ln), i.outputs["Amount"])
    sp = G.node("GeometryNodeSetPosition", {"Geometry": i.outputs[0], "Offset": G.vmath("SCALE", push, scale=amt)})
    G.node("NodeGroupOutput", {0: sp.outputs[0]})
    return g


def wind(hair, control, amount=1.0, ripple=2.0):
    m = hair.modifiers.new("Wind", "NODES")
    m.node_group = _wind_group()
    core.set_input(m, "Control", control)
    core.set_input(m, "Amount", amount)
    core.set_input(m, "Ripple", ripple)
    return m
