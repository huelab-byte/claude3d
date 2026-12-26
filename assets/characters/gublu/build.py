"""Gublu: a chubby little snow-critter. About 1 unit tall, faces -Y.

Build:   studio build gublu           (writes gublu.blend + preview)
Look:    studio build gublu --look    (previews only, nothing saved)
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import bpy  # noqa: E402
from studio import core, face, fur, library, materials, render  # noqa: E402
from studio.core import hex_lin  # noqa: E402
from studio.sdf import capsule, ellipsoid, noise3, norm, polygonize, round_cone, smoothstep, unit  # noqa: E402

NAME = "gublu"
rng = np.random.default_rng(7)
C = lambda h: np.array(hex_lin(h), np.float32)

CARAMEL, RUST, CREAM, COCOA = C("#b9450e"), C("#862907"), C("#f6e8d0"), C("#45261a")
PINK = C("#e58e8a")

EYE = np.array([0.112, -0.176, 0.735])
EYE_R, EYE_STRETCH = 0.100, (1.0, 0.98, 1.16)
MOUTH = dict(c=(0.0, -0.292, 0.556), w=0.066, s=0.62)
NOSE = np.array([0.0, -0.338, 0.628])
SHOULDER, ELBOW, WRIST = np.array([0.225, -0.075, 0.455]), np.array([0.345, -0.125, 0.315]), np.array([0.405, -0.225, 0.175])


def body_shape():
    s = ellipsoid((0, 0.02, 0.35), (0.318, 0.300, 0.325)).join(ellipsoid((0, 0.0, 0.70), (0.283, 0.258, 0.252)), 0.17)
    for k in (1, -1):
        s = s.join(ellipsoid((k * 0.120, -0.185, 0.585), (0.108, 0.098, 0.084)), 0.07)
    s = s.join(ellipsoid((0, -0.262, 0.602), (0.074, 0.066, 0.052)), 0.05)
    s = s.join(ellipsoid((0, -0.222, 0.522), (0.074, 0.070, 0.044)), 0.045)
    return s


def mouth_cut():
    x, y, z = MOUTH["c"]
    return ellipsoid((x, y + 0.055, z), (MOUTH["w"], 0.120, 0.0135))


def build():
    core.reset()
    coll = core.collection("CH_" + NAME)
    fur_mat = materials.fur("GubluFur")
    skin_mat = materials.skin("GubluSkin")

    # ------------------------------------------------------------ skeleton
    B = [("root", (0, 0, 0), (0, 0.25, 0), None),
         ("hips", (0, 0, 0.06), (0, 0, 0.36), "root"),
         ("spine", (0, 0, 0.36), (0, 0, 0.56), "hips"),
         ("head", (0, 0, 0.56), (0, 0, 0.92), "spine"),
         ("tuft", (0, -0.03, 0.935), (0, -0.03, 1.10), "head"),
         ("tail", (0, 0.29, 0.22), (0, 0.45, 0.27), "hips")]
    for side, k in (("L", 1), ("R", -1)):
        m = np.array([k, 1, 1])
        B += [(f"ear.{side}", (k * 0.165, 0.02, 0.875), (k * 0.265, 0.02, 1.08), "head"),
              (f"arm.{side}", SHOULDER * m, ELBOW * m, "spine"),
              (f"fore.{side}", ELBOW * m, WRIST * m, f"arm.{side}"),
              (f"hand.{side}", WRIST * m, WRIST * m + np.array([k * 0.025, -0.06, -0.07]), f"fore.{side}"),
              (f"foot.{side}", (k * 0.135, 0.0, 0.05), (k * 0.135, -0.24, 0.05), "root"),
              (f"hand_ik.{side}", WRIST * m, WRIST * m + np.array([k * 0.025, -0.06, -0.07]), "root"),
              (f"elbow_ik.{side}", (k * 0.75, 0.25, 0.15), (k * 0.75, 0.35, 0.15), "root")]
    arm = core.armature(f"{NAME}_rig", B, coll)
    arm.show_in_front = True
    for n in ("root", "hips", "spine", "head", "tuft", "tail"):
        arm.data.bones[n].use_deform = True
    for side in "LR":
        ik = arm.pose.bones[f"fore.{side}"].constraints.new("IK")
        ik.target, ik.subtarget = arm, f"hand_ik.{side}"
        ik.pole_target, ik.pole_subtarget = arm, f"elbow_ik.{side}"
        ik.pole_angle = np.radians(-90)
        ik.chain_count, ik.use_stretch, ik.influence = 2, True, 0.0
        arm.pose.bones[f"arm.{side}"].ik_stretch = arm.pose.bones[f"fore.{side}"].ik_stretch = 0.4
        cr = arm.pose.bones[f"hand.{side}"].constraints.new("COPY_ROTATION")
        cr.target, cr.subtarget, cr.influence = arm, f"hand_ik.{side}", 0.0

    # ------------------------------------------------------------ body mesh
    solid = body_shape()
    V, Q = polygonize(solid.cut(mouth_cut(), 0.006), 0.0085)
    body = core.mesh_object(f"{NAME}_body", V, Q, coll, [skin_mat])
    uv = fur.atlas_uv(body, Q)
    z = V[:, 2]
    hip = 1 - smoothstep(0.22, 0.46, z)
    head = smoothstep(0.47, 0.66, z)
    core.skin(body, arm, {"hips": hip, "spine": np.clip(1 - hip - head, 0, 1), "head": head})
    core.bpy.context.view_layer.objects.active = body

    inside = -mouth_cut()(V)  # > 0 inside the cut; ~0 on the mouth lining
    lining = smoothstep(-0.0045, -0.001, inside) * (V[:, 1] > -0.2885)
    lips = smoothstep(-0.0095, -0.0025, inside)
    sk = np.tile(CARAMEL * 0.45, (len(V), 1))
    white = cream_mask(V)[:, None]
    sk = sk * (1 - white) + CREAM * 0.62 * white
    sk = sk * (1 - lips[:, None]) + C("#6a3a32") * lips[:, None]
    sk = sk * (1 - lining[:, None]) + C("#6d1520") * lining[:, None]
    core.set_attr(body.data, "skin", core.rgba(sk), "FLOAT_COLOR")
    face.add_shapes(body, face.mouth_shapes(V, MOUTH))

    # teeth and tongue live inside the mouth and share its shapes
    teeth = None
    for k in (1, -1):
        t = ellipsoid((k * 0.0165, -0.287, 0.545), (0.0165, 0.0085, 0.027)).cut(
            ellipsoid((k * 0.0165, -0.287, 0.495), (0.05, 0.05, 0.029)), 0.006)
        teeth = t if teeth is None else teeth.join(t)
    VT, QT = polygonize(teeth, 0.0022)
    o = core.mesh_object(f"{NAME}_teeth", VT, QT, coll, [materials.ivory("Teeth", "#fbf4e2", streaks=False, scale=0.01)])
    core.bone_parent(o, arm, "head")
    VG, QG = polygonize(ellipsoid((0, -0.232, 0.5475), (0.043, 0.056, 0.0085)), 0.005)
    o = core.mesh_object(f"{NAME}_tongue", VG, QG, coll, [materials.wet("Tongue", hex_lin("#d8606a"), 0.3, bump_scale=160)])
    sh = face.mouth_shapes(np.concatenate([VG - [0, 0, 0.012]]), MOUTH)
    face.add_shapes(o, {k: v + [0, 0, 0.012] for k, v in sh.items()})
    core.bone_parent(o, arm, "head")

    nose = ellipsoid(NOSE, (0.036, 0.024, 0.025)).join(ellipsoid(NOSE + [0, 0.008, -0.020], (0.014, 0.018, 0.018)), 0.02)
    VN, QN = polygonize(nose, 0.004)
    o = core.mesh_object(f"{NAME}_nose", VN, QN, coll, [materials.wet("GubluNose", hex_lin("#7c2a35"), 0.22, bump_scale=220)])
    core.bone_parent(o, arm, "head")

    # ------------------------------------------------------------ coat
    T = fur.triangulate(Q)
    dens = coat_density(V)
    dens[lining > 0.05] = 0
    n = 150_000
    tri, bary, P0, N0 = fur.scatter(V, T, n, dens, rng)
    ln = coat_length(P0) * rng.uniform(0.72, 1.12, n)
    P = fur.grow(P0, N0, ln.astype(np.float32), coat_flow(P0), rng, segs=6, lift=coat_lift(P0), droop=0.10,
                 sdf=solid, wave=0.16, wave_scale=11, frizz=0.07,
                 clumps=((60, 0.35, 1.2), (14, 0.42, 1.5)), strays=0.05)
    base, tip = coat_colour(P0)
    h = fur.curves_object(f"{NAME}_body_fur", P, coll, fur_mat, 0.00125, 0.15, base, tip)
    fur.bind(h, body, uv, tri, bary)
    hairs = [h]

    # ------------------------------------------------------------ limbs
    for side, k in (("L", 1), ("R", -1)):
        hairs += arms(coll, arm, side, k, fur_mat, skin_mat)
        hairs += feet(coll, arm, side, k, fur_mat, skin_mat)
        hairs += ears(coll, arm, side, k, fur_mat, skin_mat)

    # tail puff
    puff = ellipsoid((0, 0.345, 0.235), (0.066, 0.075, 0.062))
    hairs += tuft(coll, arm, "tail", puff, 9000, 0.105, fur_mat, skin_mat, lambda p: (p - [0, 0.27, 0.22]) + [0, 0.05, 0.02],
                  CREAM, CARAMEL, 0.55, bone="tail", r=0.0013)
    # cowlick on top of the head
    crown = ellipsoid((0, -0.035, 0.925), (0.030, 0.034, 0.018))
    hairs += tuft(coll, arm, "tuft", crown, 1500, 0.165, fur_mat, skin_mat,
                  lambda p: np.stack([p[:, 0] * 4.0, -(p[:, 1] + 0.10) * 1.0, np.full(len(p), 0.5)], -1), RUST, COCOA, 0.80,
                  bone="tuft", r=0.0016, segs=9, droop=0.55, curl=0.35, clumps=((160, 0.75, 1.0), (30, 0.5, 1.3)))

    # ------------------------------------------------------------ face
    eye = materials.eye("GubluEye", "#08627c", "#4fd8cf", 0.60)
    face.build_eyes(NAME, coll, arm, "head", EYE, EYE_R, EYE_STRETCH, (eye, materials.cornea(), skin_mat),
                    CARAMEL, fur_mat, 0.0011, 0.020, rng, cant=5, splay=9, iris_r=0.60, rim=C("#3a1c14"))
    face.build_brows(NAME, coll, arm, "head", (0.112, -0.232, 0.905), (0.052, 0.0125, 0.016), COCOA, fur_mat, skin_mat,
                     0.0013, rng, hairs=2400, hair_len=0.030)

    # wind control shared by all fur
    w = core.empty(f"{NAME}_wind", coll, (0, 0, 0), 0.2)
    w.scale = (0.35, 1.0, 1.0)
    for x in hairs:
        fur.wind(x, w, 1.0, 2.6)
    return coll, arm


# ---------------------------------------------------------------- coat description (functions of position)

def cream_mask(P):
    """Cream belly, muzzle, cheeks and eye patches."""
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
    belly = smoothstep(1.05, 0.80, np.sqrt((x / 0.215) ** 2 + ((z - 0.33) / 0.255) ** 2)) * (y < 0.02)
    muzzle = smoothstep(1.10, 0.86, np.sqrt((x / 0.205) ** 2 + ((z - 0.585) / 0.105) ** 2)) * (y < -0.05)
    wob = 0.10 * noise3(P, 22, 3)
    m = np.maximum(belly, muzzle)
    return np.clip(m + wob * 0.5, 0, 1) * (m > 0.02)


def coat_colour(P):
    m = cream_mask(P)[:, None]
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
    back = smoothstep(-0.05, 0.22, y)[:, None]
    base = CARAMEL * (1 - 0.65 * back) + RUST * 0.65 * back
    stripe = (smoothstep(0.035, 0.018, x + 0.012 * noise3(P, 18, 9)) * smoothstep(0.80, 0.88, z) * smoothstep(-0.10, -0.02, y) * (y < 0.25))[:, None]
    base = base * (1 - 0.75 * stripe) + COCOA * 0.75 * stripe
    base = base * (1 - m) + CREAM * m
    tip = base * (1.16 - 0.10 * back) + 0.03
    return base, np.clip(tip, 0, 0.95)


def coat_length(P):
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
    ln = 0.062 + 0.018 * smoothstep(-0.1, 0.25, y)
    faceward = smoothstep(-0.02, -0.17, y) * smoothstep(0.47, 0.56, z)
    ln = ln * (1 - faceward) + 0.026 * faceward
    cheek = np.exp(-(((x - 0.235) / 0.07) ** 2 + ((z - 0.60) / 0.09) ** 2 + ((y + 0.10) / 0.09) ** 2))
    ln = ln + 0.040 * cheek
    muz = np.exp(-((x / 0.085) ** 2 + ((z - 0.585) / 0.055) ** 2 + ((y + 0.30) / 0.07) ** 2))
    ln = ln * (1 - 0.72 * muz)
    e = np.sqrt(((x - EYE[0]) / 1.0) ** 2 + ((z - EYE[2]) / 1.16) ** 2)
    ln = np.where(y < -0.05, ln * smoothstep(0.085, 0.165, e) * 0.65 + ln * 0.35, ln)
    lip = np.sqrt((x / 1.25) ** 2 + ((z - MOUTH["c"][2]) * 1.6) ** 2)
    ln = np.where(y < -0.2, ln * (0.42 + 0.58 * smoothstep(0.02, 0.07, lip)), ln)
    return ln.astype(np.float32)


def coat_lift(P):
    y, z = P[:, 1], P[:, 2]
    faceward = smoothstep(-0.02, -0.17, y) * smoothstep(0.47, 0.56, z)
    return (0.50 - 0.22 * faceward).astype(np.float32)


def coat_flow(P):
    y, z = P[:, 1], P[:, 2]
    f = (smoothstep(0.10, -0.20, y) * smoothstep(0.46, 0.58, z))[:, None]
    away = unit(P - (NOSE + [0, -0.02, 0.0]))
    down = np.stack([P[:, 0] * 0.5, 0.45 * np.ones(len(P)), -np.ones(len(P))], -1)
    top = smoothstep(0.80, 0.93, z)[:, None]
    down = down * (1 - top) + np.array([0, 1.0, 0.15]) * top
    # part the coat around the eyes
    s = np.sign(P[:, 0])[:, None]
    e = P - np.array([1, 1, 1]) * np.concatenate([s * EYE[0], np.full_like(s, EYE[1]), np.full_like(s, EYE[2])], 1)
    near = np.exp(-(norm(e) / 0.135) ** 4)[:, None] * (y < 0)[:, None]
    fl = away * f + unit(down) * (1 - f)
    return (fl * (1 - near) + unit(e) * near).astype(np.float32)


def coat_density(V):
    d = np.ones(len(V), np.float32)
    x, y, z = np.abs(V[:, 0]), V[:, 1], V[:, 2]
    e = np.sqrt((x - EYE[0]) ** 2 + (V[:, 1] - EYE[1]) ** 2 + ((z - EYE[2]) / 1.16) ** 2)
    d[e < EYE_R * 1.10] = 0
    nose = norm((V - NOSE) / np.array([1.35, 1.0, 1.15]))
    d[nose < 0.030] = 0
    d *= np.where(y < -0.1, 1.35, 1.0)
    d *= np.where(z < 0.05, 0.4, 1.0)
    return d


# ---------------------------------------------------------------- parts

def rigid(coll, arm, bone, tag, side, V, Q, colour, skin_mat):
    o = core.mesh_object(f"{NAME}_{tag}{'.' + side if side else ''}", V, Q, coll, [skin_mat])
    core.set_attr(o.data, "skin", core.rgba(colour), "FLOAT_COLOR")
    core.bone_parent(o, arm, bone)
    return o


def mirror(V, Q, k):
    return (V, Q) if k > 0 else ((V * [-1, 1, 1]).astype(np.float32), Q[:, ::-1].copy())


def tuft(coll, arm, tag, shape, n, length, fur_mat, skin_mat, flow, c0, c1, lift, bone, r, segs=6, droop=0.15, curl=0.0,
         clumps=((60, 0.45, 1.2), (14, 0.4, 1.4))):
    V, Q = polygonize(shape, 0.008)
    o = rigid(coll, arm, bone, tag, "", V, Q, np.tile(c0 * 0.5, (len(V), 1)), skin_mat)
    T = fur.triangulate(Q)
    tri, bary, P0, N0 = fur.scatter(V, T, n, np.ones(len(V)), rng)
    ln = (length * rng.uniform(0.6, 1.1, n)).astype(np.float32)
    P = fur.grow(P0, N0, ln, np.asarray(flow(P0), np.float32), rng, segs=segs, lift=lift, droop=droop, wave=0.22,
                 wave_scale=14, frizz=0.08, clumps=clumps, strays=0.06, curl=curl)
    mix = rng.random((n, 1)) * 0.5
    h = fur.curves_object(f"{NAME}_{tag}_fur", P, coll, fur_mat, r, 0.12, c0 * (1 - mix) + c1 * mix, c1)
    h.parent = o
    return [h]


def arms(coll, arm, side, k, fur_mat, skin_mat):
    d = unit(np.array([0.30, -0.62, -0.72]))
    palm = WRIST + d * 0.045
    s = round_cone(SHOULDER + [-0.03, 0.01, 0.02], ELBOW, 0.066, 0.053).join(round_cone(ELBOW, WRIST, 0.053, 0.040), 0.02)
    s = s.join(ellipsoid(palm, (0.040, 0.044, 0.042)), 0.025)
    across = unit(np.cross(d, [0.2, 0.75, -0.6]))
    for i, a in enumerate((-1, 0, 1)):
        root = palm + d * 0.022 + across * a * 0.024
        s = s.join(capsule(root, root + unit(d + across * a * 0.30) * 0.040, 0.0145), 0.010)
    thumb = palm + np.array([-0.030, -0.012, 0.012])
    s = s.join(capsule(thumb, thumb + unit(np.array([-0.7, -0.6, -0.25])) * 0.034, 0.0135), 0.012)
    V, Q = polygonize(s, 0.0062)
    al = np.clip(((V - ELBOW) @ unit(WRIST - ELBOW)) / np.linalg.norm(WRIST - ELBOW), -1.5, 2.0)
    up = smoothstep(0.18, -0.22, ((V - ELBOW) @ unit((WRIST - ELBOW) + (ELBOW - SHOULDER))) / 0.18)
    hd = smoothstep(0.90, 1.12, al) * (1 - up)
    fo = np.clip(1 - up - hd, 0, 1)
    paw = smoothstep(0.86, 1.05, al)[:, None]
    col = CARAMEL * 0.5 * (1 - paw) + C("#5a3428") * paw
    V, Q = mirror(V, Q, k)
    o = core.mesh_object(f"{NAME}_arm.{side}", V, Q, coll, [skin_mat])
    core.set_attr(o.data, "skin", core.rgba(col), "FLOAT_COLOR")
    uv = fur.atlas_uv(o, Q)
    core.skin(o, arm, {f"arm.{side}": up, f"fore.{side}": fo, f"hand.{side}": hd})
    T = fur.triangulate(Q)
    dens = np.where(al > 1.42, 0.10, 1.0).astype(np.float32)
    n = 17_000
    tri, bary, P0, N0 = fur.scatter(V, T, n, dens, rng)
    m = np.array([k, 1, 1], np.float32)
    a0 = np.clip(((P0 * m - ELBOW) @ unit(WRIST - ELBOW)) / np.linalg.norm(WRIST - ELBOW), -1.5, 2.0)
    ln = ((0.050 - 0.034 * smoothstep(0.2, 1.05, a0) - 0.006 * smoothstep(1.1, 1.5, a0)) * rng.uniform(0.7, 1.1, n)).astype(np.float32)
    flow = np.tile(((WRIST - SHOULDER) * m).astype(np.float32), (n, 1))
    P = fur.grow(P0, N0, ln, flow, rng, segs=5, lift=0.36, droop=0.12, wave=0.15, wave_scale=16, frizz=0.07,
                 clumps=((40, 0.35, 1.2), (12, 0.4, 1.4)), strays=0.04)
    p = smoothstep(0.55, 1.05, a0)[:, None]
    base = CARAMEL * (1 - p) + COCOA * 1.2 * p
    h = fur.curves_object(f"{NAME}_arm_fur.{side}", P, coll, fur_mat, 0.00125, 0.15, base, np.clip(base * 1.15 + 0.02, 0, 0.9))
    fur.bind(h, o, uv, tri, bary)
    return [h]


def feet(coll, arm, side, k, fur_mat, skin_mat):
    s = ellipsoid((0.135, -0.105, 0.050), (0.078, 0.138, 0.050)).join(round_cone((0.130, 0.0, 0.06), (0.120, 0.02, 0.20), 0.060, 0.075), 0.05)
    for i, a in enumerate((-1, 0, 1)):
        s = s.join(ellipsoid((0.135 + a * 0.046, -0.225 + abs(a) * 0.022, 0.040), (0.030, 0.042, 0.034)), 0.014)
    V, Q = polygonize(s, 0.0075)
    sole = smoothstep(0.022, 0.006, V[:, 2])[:, None]
    toe = smoothstep(-0.20, -0.25, V[:, 1])[:, None]
    col = C("#b98a66") * (1 - sole) + PINK * 0.6 * sole
    col = col * (1 - 0.0 * toe)
    dens = (1 - sole[:, 0]) * np.where(V[:, 2] > 0.17, 0.3, 1.0)
    V, Q = mirror(V, Q, k)
    o = rigid(coll, arm, f"foot.{side}", "foot", side, V, Q, col, skin_mat)
    T = fur.triangulate(Q)
    n = 20_000
    tri, bary, P0, N0 = fur.scatter(V, T, n, dens.astype(np.float32), rng)
    ln = ((0.020 + 0.022 * smoothstep(-0.12, 0.04, P0[:, 1])) * rng.uniform(0.7, 1.1, n)).astype(np.float32)
    P = fur.grow(P0, N0, ln, np.tile([0, -1.0, -0.5], (n, 1)).astype(np.float32), rng, segs=4, lift=0.34, wave=0.14,
                 wave_scale=16, frizz=0.08, clumps=((30, 0.4, 1.2), (10, 0.4, 1.4)))
    t = smoothstep(0.02, -0.16, P0[:, 1])[:, None]
    base = CARAMEL * (1 - t) + CREAM * 0.95 * t
    h = fur.curves_object(f"{NAME}_foot_fur.{side}", P, coll, fur_mat, 0.0012, 0.15, base, base)
    h.parent = o
    return [h]


def ears(coll, arm, side, k, fur_mat, skin_mat):
    a = np.array([0.165, 0.02, 0.875])
    ax = unit(np.array([0.46, 0.0, 0.88]))
    c = a + ax * 0.135
    ang = -np.degrees(np.arctan2(ax[0], ax[2]))
    s = ellipsoid(c, (0.108, 0.030, 0.130), (0, -ang, 0)).join(round_cone(a - ax * 0.02, a + ax * 0.05, 0.055, 0.045), 0.05)
    s = s.cut(ellipsoid(c + np.array([0, -0.043, 0.004]), (0.078, 0.036, 0.098), (0, -ang, 0)), 0.018)
    V, Q = polygonize(s, 0.0068)
    q = V - c
    rad = np.sqrt((q @ np.array([ax[2], 0, -ax[0]]) / 0.108) ** 2 + (q @ ax / 0.130) ** 2)
    inner = smoothstep(0.86, 0.66, rad) * (V[:, 1] < 0.018)
    col = CARAMEL * 0.5 * (1 - inner[:, None]) + PINK * 0.72 * inner[:, None]
    tri_in = inner
    V2, Q2 = mirror(V, Q, k)
    o = rigid(coll, arm, f"ear.{side}", "ear", side, V2, Q2, col, skin_mat)
    T = fur.triangulate(Q2)
    n = 15_000
    dens = 1 - 0.80 * tri_in
    tri, bary, P0, N0 = fur.scatter(V2, T, n, dens.astype(np.float32), rng)
    m = np.array([k, 1, 1], np.float32)
    p = P0 * m
    qq = p - c
    r0 = np.sqrt((qq @ np.array([ax[2], 0, -ax[0]]) / 0.108) ** 2 + (qq @ ax / 0.130) ** 2)
    ins = smoothstep(0.86, 0.66, r0) * (p[:, 1] < 0.018)
    ln = ((0.026 + 0.020 * smoothstep(0.55, 1.0, r0) + 0.022 * ins) * rng.uniform(0.65, 1.15, n)).astype(np.float32)
    flow = (unit(qq) * 0.8 + ax * 0.9) * m
    P = fur.grow(P0, N0, ln, flow.astype(np.float32), rng, segs=5, lift=0.30, wave=0.15, wave_scale=16, frizz=0.08,
                 clumps=((36, 0.4, 1.2), (12, 0.4, 1.4)))
    edge = (smoothstep(0.62, 1.0, r0) * smoothstep(0.0, 0.11, qq @ ax))[:, None]
    base = CARAMEL * (1 - edge) + COCOA * edge
    base = base * (1 - ins[:, None]) + CREAM * ins[:, None]
    h = fur.curves_object(f"{NAME}_ear_fur.{side}", P, coll, fur_mat, 0.0012, 0.15, base, np.clip(base * 1.1, 0, 0.95))
    h.parent = o
    return [h]


# ---------------------------------------------------------------- run

MOODS = {
    "neutral": dict(press=0.8, smile=0.35),
    "wonder": dict(lids=1.45, pupil=0.72, brow=1.1, brow_tilt=8, ooh=0.9, open=0.35, look=(0, 6)),
    "joy": dict(lids=0.46, lid_lo=-1.05, brow=0.7, smile=1.2, wide_open=0.75),
    "strain": dict(lids=0.32, lid_lo=-0.35, brow=-0.9, brow_tilt=-20, brow_in=0.5, stretch=1.2, frown=0.5, puff=0.9, press=0.6),
    "fear": dict(lids=1.55, pupil=0.24, brow=0.9, brow_tilt=24, frown=0.9, stretch=0.8, open=0.35, look=(0, 10)),
    "deadpan": dict(lids=0.52, lid_lo=0.55, brow=-0.25, press=1.0, frown=0.25),
}


def moods(out, names=None, size=420, samples=32):
    from studio.actor import Actor
    coll = core.collection("preview")
    render.studio_lights(coll, 1.0)
    a = Actor(bpy.data.collections["CH_" + NAME], dict(name=NAME, height=1.0))
    cam = render.camera("cam", coll, (0.35, -2.3, 0.80), (0, -0.05, 0.68), 78)
    for i, (k, f) in enumerate(MOODS.items()):
        if names and k not in names:
            continue
        droop = {"fear": 38, "strain": 22, "deadpan": 14}.get(k, -4)
        pose = {f"ear.{s}": dict(rot=(0, d * droop, 0)) for s, d in (("L", 1), ("R", -1))}
        a.bake([1], {n: {c: np.array([v], float) for c, v in p.items()} for n, p in pose.items()},
               {c: np.array([v], float) if np.ndim(v) else v for c, v in f.items()})
        bpy.context.scene.frame_set(1)
        render.stills(out, {f"mood_{k}": cam}, size, samples)


def look(out, only=None, size=640, samples=40):
    coll = core.collection("preview")
    render.studio_lights(coll, 1.0)
    cams = {"front": ((0, -4.2, 0.72), (0, 0, 0.54), 62), "three_quarter": ((2.5, -3.3, 0.95), (0, 0, 0.54), 62),
            "side": ((4.2, -0.3, 0.7), (0, 0, 0.54), 62), "face": ((0.45, -2.2, 0.80), (0, -0.1, 0.70), 90),
            "back": ((-2.2, 3.4, 1.1), (0, 0, 0.54), 62)}
    views = {k: render.camera("cam_" + k, coll, *v) for k, v in cams.items() if not only or k in only}
    render.stills(out, views, size, samples)


if __name__ == "__main__":
    args = core.argv()
    build()
    out = args[args.index("--out") + 1] if "--out" in args else HERE
    only = args[args.index("--view") + 1].split(",") if "--view" in args else None
    if "--moods" in args:
        moods(out, only)
    elif "--look" in args:
        look(out, only)
    else:
        library.save("characters", NAME, bpy.data.collections["CH_" + NAME],
                     label="গুবলু (Gublu)", bn="গোলগাল, কৌতূহলী ছোট্ট নায়ক; কেউ ঘাড়ে নিঃশ্বাস না ফেলা পর্যন্ত খুব সাহসী।",
                     about="Chubby, curious little snow-critter; brave until something breathes on him.",
                     height=1.0, unit=0.46, top=1.0, eyes=[0.112, -0.176, 0.735], chin=0.474, mouth=[0.0, -0.26, 0.548], waist=0.36, width=0.62, tags=["hero", "furry", "comedy"],
                     rig=f"{NAME}_rig", mouth_shapes=["open", "wide_open", "smile", "frown", "ooh", "stretch", "puff", "press"],
                     voice=dict(voice_id="cgSgspJ2msm6clMCkdW9", pitch=5.0, note="Jessica, pitched up"))
