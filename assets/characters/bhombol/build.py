"""Bhombol: an enormous woolly mammoth with a tiny voice. About 6 units tall (six Gublus), faces -Y.

Build:   studio build bhombol
Look:    studio build bhombol --look
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import bpy  # noqa: E402
from studio import core, face, fur, library, materials, render  # noqa: E402
from studio.core import hex_lin  # noqa: E402
from studio.sdf import (Shape, capsule, ellipsoid, fbm, noise3, norm, polygonize, round_cone, rounded_box, smoothstep, tube, unit)  # noqa: E402

NAME = "bhombol"
rng = np.random.default_rng(21)
C = lambda h: np.array(hex_lin(h), np.float32)

PLUM, UMBER, DUST, MOP = C("#4b303a"), C("#38222a"), C("#8d6a6c"), C("#c99a6b")
HIDE = C("#7d5d5a")

EYE = np.array([0.560, -1.335, 4.36])
EYE_R, EYE_STRETCH = 0.285, (1.0, 0.98, 1.12)
MOUTH = dict(c=(0.0, -1.58, 3.10), w=0.44, s=2.5)
HINGE = np.array([0.0, -0.45, 3.22])           # the jaw swings about this point
LIP_TOP = 3.27                                 # below this the trunk hangs free of the lips
JOINTS = 16


def spline(P, n):
    """Catmull-Rom through control points, resampled to equal arc length."""
    P = np.asarray(P, float)
    Q = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]])
    out = []
    for i in range(1, len(Q) - 2):
        t = np.linspace(0, 1, 40, endpoint=False)[:, None]
        a, b, c, d = Q[i - 1:i + 3]
        out.append(0.5 * ((2 * b) + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    X = np.concatenate(out + [P[-1:]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, X[:, i]) for i in range(3)], -1)


TRUNK = spline([(0, -1.20, 3.92), (0, -1.86, 3.66), (0, -2.24, 3.02), (0, -2.38, 2.25), (0, -2.50, 1.50), (0, -2.80, 0.92), (0, -3.22, 0.74)], 121)
TRUNK_R = lambda u: 0.53 * (1 - u) ** 0.85 + 0.170


def lips_mask(V, Q, u, q):
    """1 on the lips, chin and everything else that must stay on the face when the trunk lifts."""
    E = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
    free = V[:, 2] < LIP_TOP - 0.03                      # down here the slot keeps trunk and lips apart
    E = E[free[E].all(1)]
    trunk = free & (u > 0.9)
    while True:                                          # so whatever hangs together with the tip is trunk
        n = trunk.sum()
        for a, b in (E.T, E.T[::-1]):
            trunk[b[trunk[a]]] = True
        if trunk.sum() == n:
            break
    axis = TRUNK[np.clip((u * 120).astype(int), 0, 120)]
    above = smoothstep(0.015, 0.055, (q - 1) * TRUNK_R(u)) * smoothstep(0.0, 0.25, V[:, 1] - axis[:, 1]) * smoothstep(LIP_TOP + 0.22, LIP_TOP - 0.02, V[:, 2])
    return np.where(free, ~trunk, above).astype(np.float32)


def trunk_param(P):
    """Nearest position along the trunk (0..1) and distance relative to its radius."""
    u, q = np.empty(len(P), np.float32), np.empty(len(P), np.float32)
    for i in range(0, len(P), 40000):
        d = np.linalg.norm(P[i:i + 40000, None] - TRUNK[None].astype(np.float32), axis=2)
        j = d.argmin(1)
        u[i:i + 40000] = j / 120
        q[i:i + 40000] = d[np.arange(len(d)), j]
    return u, q / TRUNK_R(u)


def trunk_member(u, q):
    """1 on the trunk (its fingertip included), 0 on the rest of the head."""
    return np.maximum(1 - smoothstep(1.25, 1.9, q), (u > 0.90) * (1 - smoothstep(3.0, 4.0, q)))


def head_shape():
    s = ellipsoid((0, -0.50, 4.22), (1.12, 1.02, 1.16)).join(ellipsoid((0, -0.22, 5.16), (0.78, 0.74, 0.66)), 0.55)
    s = s.join(ellipsoid((0, -1.02, 3.56), (0.80, 0.68, 0.56)), 0.40)
    for k in (1, -1):
        s = s.join(ellipsoid((k * 0.62, -1.00, 3.45), (0.40, 0.48, 0.42)), 0.25)
        s = s.join(ellipsoid((k * 0.56, -1.18, 4.80), (0.40, 0.28, 0.17), (0, k * 8, 0)), 0.22)  # brow ridge
    s = s.join(round_cone((0, -0.3, 3.9), (0, 1.3, 3.65), 0.95, 1.15), 0.4)
    idx = np.linspace(0, 120, 31).astype(int)
    s = s.join(tube(TRUNK[idx], TRUNK_R(idx / 120), 0.10), 0.22)
    s = s.join(ellipsoid((0, -1.05, 2.84), (0.50, 0.55, 0.26)), 0.18)
    tip, d = TRUNK[-1], unit(TRUNK[-1] - TRUNK[-7])
    s = s.join(capsule(tip + d * 0.05 + [0, 0, 0.11], tip + d * 0.23 + [0, 0, 0.13], 0.065), 0.07)
    return s


def nostrils():
    tip, d = TRUNK[-1], unit(TRUNK[-1] - TRUNK[-7])
    s = None
    for k in (1, -1):
        c = capsule(tip - d * 0.10 + [k * 0.062, 0, -0.01], tip + d * 0.40 + [k * 0.070, 0, -0.01], 0.047)
        s = c if s is None else s.join(c)
    return s


def mouth_cut():
    return rounded_box((0, -1.15, MOUTH["c"][2]), (MOUTH["w"], 0.52, 0.045), 0.04)


def behind_trunk(P):
    """Distance outside the trunk's skin for points on its back side (large elsewhere)."""
    u, q = trunk_param(P)
    axis = TRUNK[np.clip((u * 120).astype(int), 0, 120)]
    return np.where(P[:, 1] > axis[:, 1], (q - 1) * TRUNK_R(u), 9.0)


def lip_gap():
    """A slot between the hanging trunk and the lips, so the mouth is a real mouth when the trunk lifts."""
    return Shape(lambda P: np.maximum(np.maximum(np.abs(behind_trunk(P) - 0.035) - 0.040, P[:, 2] - LIP_TOP), 2.38 - P[:, 2]).astype(np.float32), (-1.1, -2.4, 2.3), (1.1, -1.2, LIP_TOP))


def jaw_drop(V, mouth, angle):
    """The lower jaw swinging open by `angle` degrees at full strength."""
    ax, y, z = np.abs(V[:, 0]), V[:, 1], V[:, 2]
    w, c = mouth["w"], mouth["c"]
    soft = np.interp(ax, [w * 0.92, w * 1.6], [0.010, 0.225])
    k = smoothstep(0, 1, np.clip(0.5 - (z - c[2]) / (2 * soft), 0, 1)) * smoothstep(-0.38, -0.80, y) * (1 - smoothstep(0.62, 1.05, ax))
    bow = np.sqrt(np.clip(1 - (ax / (w * 1.10)) ** 2, 0, 1))      # lips hang in a curve, not a box
    k = k * (1 - 0.62 * (1 - bow) * smoothstep(-0.40, -0.02, z - c[2]))
    a = np.radians(angle)
    d = V - HINGE
    turned = np.stack([d[:, 0], d[:, 1] * np.cos(a) - d[:, 2] * np.sin(a), d[:, 1] * np.sin(a) + d[:, 2] * np.cos(a)], -1)
    return (turned - d) * k[:, None]


def mouth_shapes(V, tongue=False):
    """The usual expressions, with a hinged jaw in place of the soft one a small face uses."""
    ms = face.mouth_shapes(V, MOUTH)
    c, w = np.array(MOUTH["c"]), MOUTH["w"]
    x, y, z = (V - c).T
    lift = np.exp(-((x / (w * 0.75)) ** 2 + (z / 0.22) ** 2 + (np.clip(y, 0, None) / 0.5) ** 2)) * (z > 0) * (not tongue)
    for name, angle, up in (("open", 19, 0.03), ("wide_open", 38, 0.12), ("ooh", 11, 0.02)):
        D = jaw_drop(V, MOUTH, angle)
        D[:, 2] += lift * up
        if name == "ooh":
            D[:, 0] -= x * 0.35 * np.exp(-(z / 0.3) ** 2 - (y / 0.5) ** 2)
        ms[name] = (V + D).astype(np.float32)
    return ms


def body_shape():
    s = ellipsoid((0, 2.75, 2.95), (1.55, 2.05, 1.50)).join(ellipsoid((0, 1.35, 3.80), (1.28, 1.15, 1.22)), 0.9)
    for k in (1, -1):
        for y, r in ((0.95, 0.52), (4.05, 0.54)):
            s = s.join(round_cone((k * 0.86, y, 2.6), (k * 0.90, y - 0.02, 0.42), r * 1.22, r), 0.35)
            s = s.join(ellipsoid((k * 0.90, y - 0.08, 0.26), (r * 1.12, r * 1.18, 0.30)), 0.15)
    return s


def build():
    core.reset()
    coll = core.collection("CH_" + NAME)
    fur_mat = materials.fur("BhombolFur", 0.38, 0.45, root_dark=0.42, vary=0.28)
    skin_mat = materials.skin("BhombolSkin", 0.62, 0.15, 0.10)

    B = [("root", (0, 0, 0), (0, 1.5, 0), None),
         ("body", (0, 2.6, 2.0), (0, 2.6, 4.2), "root"),
         ("neck", (0, 1.0, 3.7), (0, 1.0, 4.5), "body"),
         ("head", (0, 0.15, 3.8), (0, 0.15, 5.6), "neck"),
         ("tail", (0, 4.75, 3.3), (0, 5.3, 2.3), "body")]
    pts = TRUNK[np.linspace(0, 120, JOINTS + 1).astype(int)]
    for i in range(JOINTS):
        B.append((f"trunk.{i + 1:02d}", pts[i], pts[i + 1], "head" if i == 0 else f"trunk.{i:02d}"))
    for side, k in (("L", 1), ("R", -1)):
        B += [(f"ear.{side}", (k * 1.02, 0.0, 4.55), (k * 1.55, 0.05, 4.05), "head"),
              (f"leg_f.{side}", (k * 0.86, 0.95, 2.6), (k * 0.90, 0.93, 0.1), "body"),
              (f"leg_b.{side}", (k * 0.86, 4.05, 2.6), (k * 0.90, 4.03, 0.1), "body")]
    arm = core.armature(f"{NAME}_rig", B, coll)
    for i in range(JOINTS):
        arm.data.bones[f"trunk.{i + 1:02d}"].inherit_scale = "NONE"

    # ------------------------------------------------------------ head, trunk, jaw
    solid = head_shape()
    V, Q = polygonize(solid.cut(nostrils(), 0.03).cut(lip_gap(), 0.05).cut(mouth_cut(), 0.02), 0.024)
    u, q = trunk_param(V)
    member = trunk_member(u, q) * (1 - lips_mask(V, Q, u, q))
    ring = np.sin(u * 230 + 2.8 * noise3(V, 2.6, 5)) + 0.35 * noise3(V, 9, 6)
    crease = np.clip(ring - 0.15, 0, 1) ** 1.6 * smoothstep(0.30, 0.60, u) * smoothstep(0.995, 0.965, u) * member
    wrinkle = -crease * 0.030
    V = (V + fur.vertex_normals(V, fur.triangulate(Q)) * wrinkle[:, None]).astype(np.float32)
    head = core.mesh_object(f"{NAME}_head", V, Q, coll, [skin_mat])
    uv = fur.atlas_uv(head, Q)
    tw = member * smoothstep(0.01, 0.10, u)
    W = {"head": 1 - tw}
    for i in range(JOINTS):
        c = u * JOINTS - (i + 0.5)
        hat = np.clip(1 - np.abs(c), 0, 1)
        if i == 0:
            hat = np.where(c < 0, 1, hat)
        if i == JOINTS - 1:
            hat = np.where(c > 0, 1, hat)
        W[f"trunk.{i + 1:02d}"] = tw * hat
    core.skin(head, arm, W)
    inside = -mouth_cut()(V)
    lining = smoothstep(-0.016, -0.004, inside) * (V[:, 1] > MOUTH["c"][1] + 0.05)
    rim = smoothstep(-0.085, -0.02, inside) * (1 - member)
    hole = smoothstep(-0.016, -0.002, -nostrils()(V))
    col = np.tile(HIDE * 0.62, (len(V), 1))
    bare = (smoothstep(0.45, 0.95, u) * member)[:, None]
    col = col * (1 - bare) + C("#8f6a66") * bare
    end = (smoothstep(0.955, 0.995, u) * member)[:, None]
    col = col * (1 - end) + C("#b27c78") * end
    col = col * (1 - 0.50 * crease[:, None])
    freckle = smoothstep(0.30, 0.62, noise3(V, 13, 8)) * smoothstep(0.4, 0.8, u) * member
    col = col * (1 - 0.38 * freckle[:, None])
    col = col * (1 - rim[:, None]) + C("#6f4548") * rim[:, None]
    e = np.sqrt((np.abs(V[:, 0]) - EYE[0]) ** 2 + (V[:, 1] - EYE[1]) ** 2 + ((V[:, 2] - EYE[2]) / 1.12) ** 2) / EYE_R
    dark = smoothstep(1.75, 1.20, e)[:, None]  # skin around the eyes is as dark as the coat, so no bare patch shows
    col = col * (1 - dark) + C("#372129") * dark
    col = col * (1 - lining[:, None]) + C("#7a2530") * lining[:, None]
    col = col * (1 - hole[:, None]) + C("#2a1214") * hole[:, None]
    core.set_attr(head.data, "skin", core.rgba(col * (1 + 0.18 * fbm(V, 4.0, 4))[:, None]), "FLOAT_COLOR")
    ms = mouth_shapes(V)
    keep = (1 - member * smoothstep(0.02, 0.10, u))[:, None]  # the trunk itself is moved by bones only
    face.add_shapes(head, {k: (V + (S - V) * keep) for k, S in ms.items()})

    tongue = ellipsoid((0, -1.12, 3.075), (0.29, 0.42, 0.050))
    VG, QG = polygonize(tongue, 0.022)
    o = core.mesh_object(f"{NAME}_tongue", VG, QG, coll, [materials.wet("BhombolTongue", hex_lin("#cf5f6c"), 0.3, scale=0.08, bump_scale=26)])
    off = np.array([0, 0, 0.09])  # treat the whole tongue as part of the jaw
    face.add_shapes(o, {k: v + off for k, v in mouth_shapes(VG - off, tongue=True).items()})
    core.bone_parent(o, arm, "head")
    # hidden inside the chin until the mouth opens wide
    VG, QG = polygonize(round_cone((0, -0.80, 3.18), (0, -0.84, 2.93), 0.050, 0.075), 0.018)
    o = core.mesh_object(f"{NAME}_uvula", VG, QG, coll, [bpy.data.materials["BhombolTongue"]])
    core.bone_parent(o, arm, "head")

    T = fur.triangulate(Q)
    dens = head_density(V, u, member)
    dens[(lining > 0.05) | (hole > 0.05) | (rim > 0.35)] = 0
    n = 125_000
    tri, bary, P0, N0 = fur.scatter(V, T, n, dens, rng)
    u0, q0 = trunk_param(P0)
    m0 = (member[T[tri]] * bary).sum(1)
    ln = (head_length(P0, u0, m0) * rng.uniform(0.65, 1.12, n)).astype(np.float32)
    P = fur.grow(P0, N0, ln, head_flow(P0, u0, m0), rng, segs=7, lift=np.where(m0 * u0 > 0.1, 0.22, 0.42), droop=0.30,
                 sdf=solid, clearance=0.10, wave=0.22, wave_scale=2.4, frizz=0.09,
                 clumps=((150, 0.55, 1.1), (22, 0.5, 1.4)), strays=0.05)
    base, tip = coat(P0, 1.0)
    h = fur.curves_object(f"{NAME}_head_fur", P, coll, fur_mat, 0.0052, 0.12, base, tip)
    fur.bind(h, head, uv, tri, bary)
    hairs = [h]

    # peach fuzz on the bare part of the trunk
    fz = member * smoothstep(0.35, 0.70, u) * smoothstep(0.985, 0.95, u) * (hole < 0.02)
    n = 26_000
    tri, bary, P0, N0 = fur.scatter(V, T, n, fz.astype(np.float32), rng)
    u1, _ = trunk_param(P0)
    ln = ((0.075 - 0.045 * smoothstep(0.5, 0.95, u1)) * rng.uniform(0.5, 1.2, n)).astype(np.float32)
    P = fur.grow(P0, N0, ln, head_flow(P0, u1, np.ones(n)), rng, segs=3, lift=0.45, droop=0.3, wave=0.25, wave_scale=5,
                 frizz=0.22, clumps=(), strays=0.0)
    h = fur.curves_object(f"{NAME}_fuzz", P, coll, fur_mat, 0.0016, 0.1, DUST * 0.9, C("#c9a9a0"))
    fur.bind(h, head, uv, tri, bary)
    hairs.append(h)

    # the mop: a silly pale fringe
    crown = ellipsoid((0, -0.42, 5.62), (0.42, 0.40, 0.16))
    VC, QC = polygonize(crown, 0.05)
    o = core.mesh_object(f"{NAME}_mop", VC, QC, coll, [skin_mat])
    core.set_attr(o.data, "skin", core.rgba(np.tile(MOP * 0.4, (len(VC), 1))), "FLOAT_COLOR")
    core.bone_parent(o, arm, "head")
    n = 9000
    tri, bary, P0, N0 = fur.scatter(VC, fur.triangulate(QC), n, (VC[:, 2] > 5.56).astype(np.float32), rng)
    flow = np.stack([P0[:, 0] * 2.2, -np.abs(P0[:, 1] + 0.05) * 2.0 - 0.55, np.full(n, 0.10)], -1).astype(np.float32)
    P = fur.grow(P0, N0, (1.15 * rng.uniform(0.55, 1.1, n)).astype(np.float32), flow, rng, segs=11, lift=0.62, droop=1.15,
                 sdf=solid, clearance=0.07, wave=0.30, wave_scale=2.2, frizz=0.07, curl=0.10,
                 clumps=((280, 0.72, 0.9), (40, 0.55, 1.2)), strays=0.04)
    mix = rng.random((n, 1)) * 0.6
    h = fur.curves_object(f"{NAME}_mop_fur", P, coll, fur_mat, 0.0062, 0.12, MOP * (1 - mix) + DUST * mix, np.clip(MOP * 1.35, 0, 0.9))
    h.parent = o
    hairs.append(h)

    # ------------------------------------------------------------ body and legs
    solid_b = body_shape()
    V, Q = polygonize(solid_b, 0.075)
    body = core.mesh_object(f"{NAME}_body", V, Q, coll, [skin_mat])
    core.set_attr(body.data, "skin", core.rgba(np.tile(HIDE * 0.45, (len(V), 1))), "FLOAT_COLOR")
    uv = fur.atlas_uv(body, Q)
    W = {"body": np.ones(len(V))}
    for tag, y in (("leg_f", 0.95), ("leg_b", 4.05)):
        for side, k in (("L", 1), ("R", -1)):
            near = (np.abs(V[:, 1] - y) < 1.3) & (V[:, 0] * k > 0)
            w = smoothstep(2.3, 1.3, V[:, 2]) * near
            W[f"{tag}.{side}"] = w
            W["body"] = W["body"] - w
    W["body"] = np.clip(W["body"], 0, 1)
    core.skin(body, arm, W)
    n = 125_000
    dens = np.where(V[:, 2] < 0.12, 0.05, np.where(V[:, 1] < 0.3, 0.5, 1.0)).astype(np.float32)
    tri, bary, P0, N0 = fur.scatter(V, fur.triangulate(Q), n, dens, rng)
    ln = (body_length(P0) * rng.uniform(0.55, 1.12, n)).astype(np.float32)
    flow = np.stack([P0[:, 0] * 0.10, 0.30 * np.ones(n), -np.ones(n)], -1).astype(np.float32)
    P = fur.grow(P0, N0, ln, flow, rng, segs=8, lift=0.32, droop=0.65, sdf=solid_b, clearance=0.09, wave=0.26,
                 wave_scale=1.3, frizz=0.07, clumps=((260, 0.62, 1.0), (30, 0.5, 1.3)), strays=0.04)
    base, tip = coat(P0, 0.9)
    h = fur.curves_object(f"{NAME}_body_fur", P, coll, fur_mat, 0.0085, 0.12, base, tip)
    fur.bind(h, body, uv, tri, bary)
    hairs.append(h)
    nails(coll, arm)

    for side, k in (("L", 1), ("R", -1)):
        hairs += ear(coll, arm, side, k, fur_mat, skin_mat)
        tusk(coll, arm, side, k)

    # tail
    s = round_cone((0, 4.70, 3.35), (0, 5.25, 2.45), 0.13, 0.05)
    VT, QT = polygonize(s, 0.04)
    o = core.mesh_object(f"{NAME}_tail", VT, QT, coll, [skin_mat])
    core.set_attr(o.data, "skin", core.rgba(np.tile(HIDE * 0.5, (len(VT), 1))), "FLOAT_COLOR")
    core.bone_parent(o, arm, "tail")
    n = 5000
    tri, bary, P0, N0 = fur.scatter(VT, fur.triangulate(QT), n, (0.25 + smoothstep(2.9, 2.5, VT[:, 2])).astype(np.float32), rng)
    P = fur.grow(P0, N0, (0.55 * rng.uniform(0.6, 1.1, n)).astype(np.float32), np.tile([0, 0.4, -1.0], (n, 1)).astype(np.float32),
                 rng, segs=6, lift=0.25, droop=0.6, wave=0.2, wave_scale=3, frizz=0.08, clumps=((120, 0.6, 1.0), (20, 0.4, 1.3)))
    base, tip = coat(P0, 0.9)
    h = fur.curves_object(f"{NAME}_tail_fur", P, coll, fur_mat, 0.007, 0.12, base, tip)
    h.parent = o
    hairs.append(h)

    # ------------------------------------------------------------ face
    eye = materials.eye("BhombolEye", "#8a4a12", "#ffc454", 0.58)
    face.build_eyes(NAME, coll, arm, "head", EYE, EYE_R, EYE_STRETCH, (eye, materials.cornea(), skin_mat),
                    PLUM * 1.25, fur_mat, 0.0036, 0.065, rng, cant=6, splay=20, iris_r=0.58, lid_hairs=7000, rim=C("#2a1418"))
    face.build_brows(NAME, coll, arm, "head", (0.56, -1.60, 4.96), (0.27, 0.075, 0.09), UMBER * 0.75, fur_mat, skin_mat,
                     0.0052, rng, hairs=3200, hair_len=0.17, yaw=26)

    w = core.empty(f"{NAME}_wind", coll, (0, 0, 0), 0.6)
    w.scale = (0.30, 1.0, 1.0)
    for x in hairs:
        fur.wind(x, w, 1.0, 0.7)
    return coll, arm


# ---------------------------------------------------------------- coat

def coat(P, k):
    n = 0.5 + 0.5 * fbm(P, 0.9, 3, seed=4)
    base = (UMBER * (1 - n[:, None]) + PLUM * n[:, None]) * k
    top = smoothstep(4.6, 5.6, P[:, 2])[:, None] * 0.35
    base = base * (1 - top) + DUST * 0.6 * top
    low = smoothstep(2.4, 1.0, P[:, 2])[:, None]
    tip = base * 1.5 + DUST * 0.22 + DUST * 0.12 * low
    return base, np.clip(tip, 0, 0.9)


def head_density(V, u, m):
    x, y, z = np.abs(V[:, 0]), V[:, 1], V[:, 2]
    d = np.ones(len(V), np.float32)
    e = np.sqrt((x - EYE[0]) ** 2 + (y - EYE[1]) ** 2 + ((z - EYE[2]) / 1.12) ** 2)
    d[e < EYE_R * 1.03] = 0
    d *= 1 + 0.8 * smoothstep(1.6, 1.1, e / EYE_R)  # short, thick hair right up to the eye
    d *= np.where(y > 0.6, 0.25, 1.0)
    d *= 1 - m * smoothstep(0.40, 0.74, u)
    d *= np.where(y < -0.6, 1.4, 1.0)
    return d


def head_length(P, u, m):
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
    ln = 0.34 + 0.22 * smoothstep(-0.9, 0.2, y)
    ln = ln + 0.34 * np.exp(-(((x - 0.95) / 0.35) ** 2 + ((z - 3.35) / 0.55) ** 2))  # cheek ruff
    beard = np.exp(-((x / 0.5) ** 2 + ((z - 2.75) / 0.22) ** 2 + ((y + 1.1) / 0.5) ** 2))
    ln = ln + 0.40 * beard
    face_ = smoothstep(-0.75, -1.25, y) * (1 - m) * (z > 3.25)
    ln = ln * (1 - face_) + 0.17 * face_
    e = np.sqrt((x - EYE[0]) ** 2 + ((z - EYE[2]) / 1.12) ** 2)
    ln = np.where(y < -0.7, ln * (0.40 + 0.60 * smoothstep(0.26, 0.55, e)), ln)
    t = m * smoothstep(0.02, 0.10, u)
    ln = ln * (1 - t) + (0.16 - 0.115 * smoothstep(0.1, 0.8, u)) * t
    lip = np.exp(-((x / 0.62) ** 4 + ((z - MOUTH["c"][2] - 0.04) / 0.20) ** 2 + ((y - MOUTH["c"][1]) / 0.45) ** 2))
    return ln * (1 - 0.86 * lip * (1 - t))


def head_flow(P, u, m):
    y, z = P[:, 1], P[:, 2]
    away = unit(P - np.array([0, -1.9, 3.95])) * [1.1, 1.0, 0.8] + np.array([0, 0.15, -0.55])
    down = np.stack([P[:, 0] * 0.25, 0.35 * np.ones(len(P)), -np.ones(len(P))], -1)
    f = smoothstep(-0.3, -1.0, y)[:, None]
    fl = away * f + down * (1 - f)
    s = np.sign(P[:, 0])[:, None]
    e = P - np.concatenate([s * EYE[0], np.full_like(s, EYE[1]), np.full_like(s, EYE[2])], 1)
    near = np.exp(-(norm(e) / 0.40) ** 4)[:, None]
    fl = fl * (1 - near) + unit(e) * near
    i = np.clip((u * 120).astype(int), 0, 118)
    along = unit(TRUNK[i + 1] - TRUNK[i])
    t = (m * smoothstep(0.02, 0.10, u))[:, None]
    return (unit(fl) * (1 - t) + along * t).astype(np.float32)


def body_length(P):
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
    ln = 0.52 + 0.55 * np.exp(-((z - 2.0) / 0.65) ** 2) * smoothstep(0.7, 1.2, x + 0.4)
    ln = ln * (1 - smoothstep(1.7, 0.9, z)) + 0.34 * smoothstep(1.7, 0.9, z)
    ln = ln * (0.35 + 0.65 * smoothstep(0.12, 0.6, z))
    return ln


# ---------------------------------------------------------------- parts

def ear(coll, arm, side, k, fur_mat, skin_mat):
    a, ax = np.array([1.02, 0.0, 4.55]), unit(np.array([0.72, 0.10, -0.62]))
    c = a + ax * 0.44
    ang = np.degrees(np.arctan2(-ax[2], ax[0]))
    s = ellipsoid(c, (0.60, 0.085, 0.44), (0, ang, 0)).join(round_cone(a - ax * 0.25, a + ax * 0.10, 0.20, 0.16), 0.16)
    s = s.cut(ellipsoid(c + [0.02, -0.13, 0], (0.44, 0.10, 0.31), (0, ang, 0)), 0.05)
    V, Q = polygonize(s, 0.030)
    if k < 0:
        V, Q = (V * [-1, 1, 1]).astype(np.float32), Q[:, ::-1].copy()
    o = core.mesh_object(f"{NAME}_ear.{side}", V, Q, coll, [skin_mat])
    core.set_attr(o.data, "skin", core.rgba(np.tile(HIDE * 0.7, (len(V), 1))), "FLOAT_COLOR")
    core.bone_parent(o, arm, f"ear.{side}")
    n = 14_000
    m = np.array([k, 1, 1])
    qv = V * m - c
    rad = np.sqrt((qv @ ax / 0.60) ** 2 + (qv @ np.array([-ax[2], 0, ax[0]]) / 0.44) ** 2)
    inn = smoothstep(0.85, 0.6, rad) * (V[:, 1] < 0.05)
    tri, bary, P0, N0 = fur.scatter(V, fur.triangulate(Q), n, (1 - 0.8 * inn).astype(np.float32), rng)
    q0 = P0 * m - c
    flow = ((unit(q0) * 0.7 + np.array([0.35, 0.1, -0.8])) * m).astype(np.float32)
    r0 = np.sqrt((q0 @ ax / 0.60) ** 2 + (q0 @ np.array([-ax[2], 0, ax[0]]) / 0.44) ** 2)
    ln = ((0.16 + 0.24 * smoothstep(0.5, 1.0, r0)) * rng.uniform(0.6, 1.15, n)).astype(np.float32)
    P = fur.grow(P0, N0, ln, flow, rng, segs=6, lift=0.28, droop=0.45, wave=0.2, wave_scale=3, frizz=0.09,
                 clumps=((90, 0.55, 1.1), (18, 0.45, 1.3)))
    base, tip = coat(P0, 1.1)
    h = fur.curves_object(f"{NAME}_ear_fur.{side}", P, coll, fur_mat, 0.0055, 0.12, base, tip)
    h.parent = o
    return [h]


def tusk(coll, arm, side, k):
    P = spline([(0.50, -1.05, 3.42), (0.80, -1.62, 2.86), (1.12, -2.35, 2.36), (1.30, -3.15, 2.22), (1.24, -3.86, 2.52),
                (0.98, -4.28, 3.08)], 70)
    t = np.linspace(0, 1, 70)
    r = 0.185 * (1 - t) ** 0.62 + 0.012
    r[-4:] *= [0.85, 0.65, 0.42, 0.15]
    V, F = core.sweep(P * [k, 1, 1], r, 28)
    o = core.mesh_object(f"{NAME}_tusk.{side}", V, F if k > 0 else [f[:, ::-1].copy() for f in F], coll, [materials.ivory("Tusk", scale=0.15)])
    core.set_attr(o.data, "along", np.concatenate([np.repeat(t, 28), [0, 1]]), "FLOAT")
    core.bone_parent(o, arm, "head")


def nails(coll, arm):
    mat = materials.ivory("Nail", "#b9a48c", streaks=False, scale=0.05)
    for tag, y, r in (("leg_f", 0.95, 0.52), ("leg_b", 4.05, 0.54)):
        for side, k in (("L", 1), ("R", -1)):
            s = None
            for a in (-48, -16, 16, 48):
                d = np.array([np.sin(np.radians(a)), -np.cos(np.radians(a)), 0])
                c = np.array([k * 0.90, y - 0.08, 0.15]) + d * r * np.array([1.10, 1.16, 1])
                e = ellipsoid(c, (0.13, 0.07, 0.14), (0, 0, a))
                s = e if s is None else s.join(e)
            V, Q = polygonize(s, 0.03)
            o = core.mesh_object(f"{NAME}_nails_{tag}.{side}", V, Q, coll, [mat])
            core.bone_parent(o, arm, f"{tag}.{side}")


# ---------------------------------------------------------------- run

def look(out, only=None, size=640, samples=36):
    coll = core.collection("preview")
    render.studio_lights(coll, 6.0)
    cams = {"front": ((0, -17, 2.2), (0, 0, 3.0), 50), "three_quarter": ((9.5, -13.5, 2.6), (0, 0.8, 2.9), 50),
            "side": ((17, 0.8, 2.6), (0, 0.8, 2.9), 48), "face": ((1.6, -9.0, 3.9), (0, -1.0, 4.05), 75),
            "tip": ((1.6, -6.0, 1.3), (0, -3.0, 0.95), 80), "mouth": ((-2.4, -8.0, 2.4), (0, -1.3, 3.4), 80)}
    views = {k: render.camera("cam_" + k, coll, *v) for k, v in cams.items() if not only or k in only}
    from studio.actor import Actor
    a = Actor(bpy.data.collections["CH_" + NAME], dict(name=NAME, height=5.0))
    pose, say = {}, dict(press=0.5)
    if only and "mouth" in only:  # trunk up, mouth wide open
        from studio.motion import Trunk
        t = Trunk(a)
        head = a.rig.fk({}, "head", 1)[0]
        pose, say = t.channels(t.solve((1.2, -3.0, 5.2), (0.2, 0.3, 0.9), head, np.zeros((t.n, 2)), via=(8, (0.7, -3.1, 3.9)))[None]), dict(wide_open=1.2)
    a.bake([1], pose, say)
    bpy.context.scene.frame_set(1)
    render.stills(out, views, size, samples)


if __name__ == "__main__":
    args = core.argv()
    build()
    out = args[args.index("--out") + 1] if "--out" in args else HERE
    only = args[args.index("--view") + 1].split(",") if "--view" in args else None
    if "--look" in args:
        look(out, only)
    else:
        library.save("characters", NAME, bpy.data.collections["CH_" + NAME],
                     label="ভোম্বল (Bhombol)", bn="বিশাল, নরম মনের ম্যামথ; গলাটা ছোট্ট আর শুঁড়ে সহজেই সুড়সুড়ি লাগে।",
                     about="Gigantic, gentle woolly mammoth with a tiny voice and a ticklish trunk.",
                     height=5.0, unit=1.7, top=5.0, eyes=[0.56, -1.335, 4.36], chin=2.668, mouth=[0.0, -1.457, 2.94], waist=2.2, width=2.6, tags=["giant", "furry", "comedy"], rig=f"{NAME}_rig", trunk_joints=JOINTS,
                     mouth_shapes=["open", "wide_open", "smile", "frown", "ooh", "stretch", "puff", "press"],
                     voice=dict(voice_id="FGY2WhTYpPnrIDTdsKH5", pitch=3.0, note="tiny voice, huge body"))
