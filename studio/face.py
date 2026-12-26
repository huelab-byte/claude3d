"""Shared face parts: eyes, eyelids and brows. Every character uses the same names and controls,
so any film script can drive any character's expression the same way."""
import numpy as np

from . import core, fur
from .sdf import polygonize, round_cone


def lid_mesh(upper=True, nu=56, nv=22, back=128.0, inner=1.035, outer=1.12):
    """Half shell around a unit eyeball, hinged on X, its rounded edge at angle 0 (facing -Y)."""
    u = np.linspace(0.02, np.pi - 0.02, nu)
    v = np.radians(np.linspace(0, back, nv))
    mid, half = (inner + outer) / 2, (outer - inner) / 2
    prof = [(inner, a) for a in v[::-1]]
    prof += [(mid - half * np.cos(a), -half * np.sin(a)) for a in np.linspace(0, np.pi, 8)[1:-1]]
    prof += [(outer, a) for a in v]
    R = np.array([p[0] for p in prof])
    A = np.array([p[1] for p in prof])
    # squeeze the shell shut towards the corners of the eye so it never shows a gap
    U, K = np.meshgrid(u, np.arange(len(prof)), indexing="ij")
    r, a = R[K], A[K]
    V = np.stack([r * np.cos(U), -r * np.sin(U) * np.cos(a), r * np.sin(U) * np.sin(a)], -1)
    n, m = len(u), len(prof)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    q = lambda a, b: (a * m + b).ravel()
    Q = np.stack([q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)], -1)
    V = V.reshape(-1, 3)
    if not upper:
        V = V * [1, 1, -1]
        Q = Q[:, ::-1]
    n_ = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]])
    mid_ = V[Q].mean(1)
    outerq = np.linalg.norm(mid_, axis=1) > mid + half * 0.5
    if (np.einsum("ij,ij->i", n_, mid_)[outerq] < 0).mean() > 0.5:
        Q = Q[:, ::-1]
    return V.astype(np.float32), Q.astype(np.int32)


def build_eyes(name, coll, arm, bone, centre, R, stretch, mats, colour, fur_mat, hair_r, hair_len, rng,
               cant=0.0, splay=0.0, iris_r=0.56, lid_hairs=9000, rim=None, bulge=0.055):
    """Eyes + lids on both sides. `centre` is the left-side (+X) eye centre."""
    parts = {}
    eye_mat, cornea_mat, skin_mat = mats
    for side, s in (("L", 1), ("R", -1)):
        sock = core.empty(f"{name}_socket.{side}", coll, (s * centre[0], centre[1], centre[2]), R)
        sock.rotation_euler = (0, np.radians(-s * cant), np.radians(s * splay))
        sock.scale = np.array(stretch) * R
        core.bpy.context.view_layer.update()
        core.bone_parent(sock, arm, bone)
        V, F = core.uv_sphere(1.0, 72, 40)
        rr = np.sqrt(V[:, 0] ** 2 + V[:, 2] ** 2)
        front = V[:, 1] < 0
        flat = np.sqrt(1 - iris_r ** 2)
        k = front & (rr < iris_r)
        V[k, 1] = -(flat - 0.10 * (1 - (rr[k] / iris_r) ** 2))  # the iris is a shallow bowl
        ball = core.mesh_object(f"{name}_eye.{side}", V, F, coll, [eye_mat])
        ball["pupil"] = 0.46
        ball.parent = sock
        V, F = core.uv_sphere(1.0, 72, 40)
        rr = np.sqrt(V[:, 0] ** 2 + V[:, 2] ** 2)
        bulge = np.where(V[:, 1] < 0, np.clip(1 - (rr / (iris_r * 1.25)) ** 2, 0, 1) ** 1.5 * bulge, 0)
        V = V * (1.012 + bulge)[:, None].astype(np.float32)
        glass = core.mesh_object(f"{name}_cornea.{side}", V, F, coll, [cornea_mat])
        glass.visible_shadow = False
        glass.parent = ball
        for tag, up in (("lidU", True), ("lidD", False)):
            V, Q = lid_mesh(up)
            lid = core.mesh_object(f"{name}_{tag}.{side}", V, Q, coll, [skin_mat])
            c = np.tile(np.asarray(colour, np.float32) * 0.55, (len(V), 1))
            a = np.degrees(np.arctan2(V[:, 2] * (1 if up else -1), -V[:, 1]))
            if rim is not None:
                edge = np.clip(1 - a / 9.0, 0, 1)[:, None]
                c = c * (1 - edge) + np.asarray(rim, np.float32) * edge
            core.set_attr(lid.data, "skin", core.rgba(c), "FLOAT_COLOR")
            lid.parent = sock
            if not lid_hairs:
                continue
            # short coat on the lid so it belongs to the face
            T = fur.triangulate(Q)
            rad = np.linalg.norm(V, axis=1)
            dens = ((rad > 1.09) & (a > 1.5)).astype(np.float32)
            tri, bary, P0, N0 = fur.scatter(V, T, lid_hairs, dens, rng)
            flow = np.stack([P0[:, 0] * 0.5, np.zeros(len(P0)), np.full(len(P0), 1.0 if up else -1.0)], -1)
            P = fur.grow(P0, N0, (hair_len / R) * rng.uniform(0.6, 1.1, len(P0)).astype(np.float32), flow, rng,
                         segs=3, lift=0.25, wave=0.12, wave_scale=2.0, frizz=0.10, clumps=((16, 0.4, 1.4),))
            col = np.tile(np.asarray(colour, np.float32), (len(P0), 1))
            h = fur.curves_object(f"{name}_{tag}_fur.{side}", P, coll, fur_mat, hair_r / R, colour=col)
            h.parent = lid
        parts[side] = sock
    return parts


def build_brows(name, coll, arm, bone, centre, size, colour, fur_mat, skin_mat, hair_r, rng, hairs=2600, hair_len=0.03,
                yaw=22.0):
    """Bushy brows: free-floating tufts, the clearest way to read a mood at a glance."""
    L, H, D = size
    for side, s in (("L", 1), ("R", -1)):
        shape = (round_cone((-L, 0, -H * 0.4), (0, -D * 0.5, H * 0.55), H, H * 1.15)
                 .join(round_cone((0, -D * 0.5, H * 0.55), (L, D * 0.8, -H * 0.5), H * 1.15, H * 0.6), H))
        V, Q = polygonize(shape, H * 0.22)
        V = V * [s, 1, 1]
        Q = Q if s > 0 else Q[:, ::-1]
        o = core.mesh_object(f"{name}_brow.{side}", V, Q.copy(), coll, [skin_mat])
        core.set_attr(o.data, "skin", core.rgba(np.tile(np.asarray(colour, np.float32) * 0.5, (len(V), 1))), "FLOAT_COLOR")
        o.location = (s * centre[0], centre[1], centre[2])
        o.rotation_euler = (0, 0, np.radians(s * yaw))
        core.bpy.context.view_layer.update()
        core.bone_parent(o, arm, bone)
        T = fur.triangulate(Q)
        tri, bary, P0, N0 = fur.scatter(V.astype(np.float32), T, hairs, np.ones(len(V)), rng)
        flow = np.tile([s * 1.0, 0.0, 0.35], (len(P0), 1))
        flow[:, 2] -= np.clip(P0[:, 0] * s / L, -1, 1) * 0.7
        P = fur.grow(P0, N0, hair_len * rng.uniform(0.6, 1.25, len(P0)).astype(np.float32), flow, rng, segs=4,
                     lift=0.28, wave=0.15, wave_scale=1.2 / L, frizz=0.10, clumps=((18, 0.6, 1.2),))
        col = np.tile(np.asarray(colour, np.float32), (len(P0), 1))
        h = fur.curves_object(f"{name}_brow_fur.{side}", P, coll, fur_mat, hair_r, colour=col)
        h.parent = o


def mouth_shapes(V, mouth):
    """Analytic face sculpting. Returns {shape name: displaced vertices}.

    mouth: dict(c=(x,y,z) of the slit centre on the lips, w=half width, s=overall scale); bend = how steeply the face goes back at the corners:
    they slide along the skin, or on a narrow face the inside of the mouth would come out through the cheek
    """
    c, w, s = np.asarray(mouth["c"], float), mouth["w"], mouth["s"]
    d = V - c
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    ax = np.abs(x)
    sg = np.sign(x)
    # lower side of the slit: hard split inside the mouth, soft blend beyond the corners
    soft = np.interp(ax, [w * 0.92, w * 1.6], [s * 0.004, s * 0.09])
    low = np.clip(0.5 - z / (2 * soft), 0, 1)
    low = low * low * (3 - 2 * low)
    end = mouth.get("end")                                                # people: the lips meet in a point at the corner; without it the end stays blunt
    across = np.sqrt(np.clip(1 - (ax / (w * (end or 1.04))) ** 2, 0, 1))
    wide = np.exp(-(ax / (w * 1.5)) ** 2)
    depth = np.exp(-np.clip(y, 0, None) ** 2 / (2 * (s * 0.17) ** 2))
    chin = np.exp(-(np.clip(-z, 0, None) / (s * mouth.get("jaw", 0.17))) ** 2)
    k = mouth.get("soft", 1.0)                                              # people: wider folds, or a smile looks old
    corner = np.exp(-(((ax - w) / (s * 0.075 * k)) ** 2 + (z / (s * 0.085 * k)) ** 2 + (np.clip(np.abs(y) - s * 0.05, 0, None) / (s * 0.10)) ** 2))
    cheek = np.exp(-(((ax - w * 1.75) / (s * 0.10 * k)) ** 2 + ((z - s * 0.06) / (s * 0.09 * k)) ** 2 + (np.clip(y, 0, None) / (s * 0.18)) ** 2))
    near = np.exp(-((x / (w * 1.3)) ** 2 + (z / (s * 0.10)) ** 2 + (y / (s * 0.14)) ** 2))
    upper = 1 - low
    back = mouth.get("bend", 0.0) * corner
    out = {}

    def shape(name, dx=0.0, dy=0.0, dz=0.0):
        D = np.zeros_like(V, dtype=float)
        D[:, 0] += dx
        D[:, 1] += dy
        D[:, 2] += dz
        out[name] = (V + D).astype(np.float32)

    # at the lips the opening is an ellipse; further down the whole chin goes along, or the cheeks would tear at the corners
    lip = np.exp(-(np.clip(-z, 0, None) / (s * 0.060)) ** 2)
    jaw = low * depth * chin * (0.35 * wide * (1 - lip * (1 - across ** 0.7) if end else 1) + 0.65 * (across * lip + np.maximum(across, np.exp(-(ax / (w * 1.25)) ** 4)) * (1 - lip)))
    # the corners sink a little while the mouth opens: an oval, not a letter box
    shape("open", dy=s * 0.05 * jaw, dz=-s * 0.20 * jaw + s * 0.018 * upper * near * across - s * 0.022 * corner)
    shape("wide_open", dx=sg * s * 0.035 * corner, dy=s * (0.08 if "drop" not in mouth else 0.028) * jaw + s * 0.035 * back,
          dz=-s * 0.33 * mouth.get("drop", 1.0) * jaw + s * 0.038 * upper * near * across - s * 0.055 * corner)
    shape("smile", dx=sg * (s * 0.045 * corner + s * 0.018 * cheek), dy=s * 0.012 * corner + s * 0.045 * back - s * 0.022 * cheek,
          dz=s * 0.062 * corner + s * 0.040 * cheek - s * 0.012 * near * (1 - corner))
    shape("frown", dx=sg * s * 0.012 * corner, dz=-s * 0.055 * corner + s * 0.014 * near * (1 - corner))
    shape("ooh", dx=-x * 0.52 * near, dy=-s * 0.045 * near, dz=-s * 0.085 * jaw + s * 0.02 * upper * near * across)
    shape("stretch", dx=sg * s * 0.06 * corner, dy=s * 0.06 * back, dz=-s * 0.02 * corner)
    shape("puff", dx=sg * s * 0.055 * cheek, dy=-s * 0.045 * cheek, dz=-s * 0.01 * cheek)
    shape("press", dz=(s * 0.022 * low - s * 0.010 * upper) * near * across)
    return out


def add_shapes(obj, shapes):
    obj.shape_key_add(name="Basis")
    for k, V in shapes.items():
        sk = obj.shape_key_add(name=k)
        sk.data.foreach_set("co", np.asarray(V, np.float32).ravel())
        sk.value = 0.0
        sk.slider_max = 1.5
        sk.slider_min = -0.5
