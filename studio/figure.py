"""The character workshop: a person, an animal or a talking thing from one short description.

    from studio.figure import person, animal, thing
    person("rafi", age="child", skin="#a86f45", hair=dict(style="short", colour="#17100c"),
           top=dict(kind="tshirt", colour="#e8402f"), bottom=dict(kind="shorts", colour="#2b4a8f"), voice=...)

Everything a character is made of follows from a few measures (`Figure.measure`): the solid body, the bones, the face,
clothes (wardrobe.py), hair (hairdo.py) and coat (coat.py). All of them share one skeleton, so every move in moves.py
and every expression works for all of them.

Units: about one metre. The character faces -Y, "L" is its own left (+X).
"""
import bpy
import numpy as np

from . import core, face, fur, library, materials, render
from .core import hex_lin
from .sdf import crumbs, Shape, capsule, ellipsoid, fbm, gradient, norm, polygonize, round_cone, smoothstep, unit

F32 = np.float32


def C(h):
    """'#rrggbb' or a linear triple -> linear rgb array."""
    return np.array(hex_lin(h) if isinstance(h, str) else h, F32)


def v3(*a):
    return np.array(a, float)


MIRROR = v3(-1, 1, 1)

#            height heads legs  shoulders neck  eye   eye_x  arm    leg    hand
AGES = {
    "baby":  (0.78, 2.55, 0.27, 0.40, 0.03, 0.130, 0.182, 0.108, 0.150, 0.29),
    "child": (1.15, 3.15, 0.36, 0.43, 0.06, 0.126, 0.178, 0.102, 0.142, 0.33),
    "teen":  (1.48, 4.15, 0.43, 0.52, 0.11, 0.108, 0.168, 0.108, 0.160, 0.34),
    "adult": (1.72, 4.90, 0.455, 0.62, 0.15, 0.096, 0.160, 0.120, 0.180, 0.37),
    "old":   (1.60, 4.60, 0.435, 0.57, 0.11, 0.092, 0.160, 0.112, 0.165, 0.37),
}


# ---------------------------------------------------------------- little shape helpers

def keep_below(shape, p, n, k=0.0):
    """Cut a shape with a plane through p; the side the normal n points to is removed. k rounds the edge."""
    p, n = np.asarray(p, F32), unit(np.asarray(n, F32))
    f = shape.fn

    def fn(P):
        a, b = f(P), (P - p) @ n
        if k <= 0:
            return np.maximum(a, b)
        h = np.maximum(k - np.abs(a - b), 0.0) / k
        return np.maximum(a, b) + h * h * k * 0.25
    return Shape(fn, shape.lo, shape.hi)


def limit(shape, lo=None, hi=None):
    """Tell the mesher that nothing exists outside this box (after a cut)."""
    return Shape(shape.fn, shape.lo if lo is None else np.maximum(shape.lo, np.asarray(lo, F32)), shape.hi if hi is None else np.minimum(shape.hi, np.asarray(hi, F32)))


def join(shapes, k=0.0):
    s = shapes[0]
    for x in shapes[1:]:
        s = s.join(x, k)
    return s


def mirrored(shape):
    """The same shape on the other side of the body."""
    f = shape.fn
    m = np.array([-1, 1, 1], F32)
    return Shape(lambda P: f(P * m), np.array([-shape.hi[0], shape.lo[1], shape.lo[2]]), np.array([-shape.lo[0], shape.hi[1], shape.hi[2]]))


def both(shape):
    """A shape on +X plus its mirror image."""
    f = shape.fn
    e = max(abs(shape.lo[0]), abs(shape.hi[0]))
    return Shape(lambda P: f(np.concatenate([np.abs(P[:, :1]), P[:, 1:]], 1)), np.array([-e, shape.lo[1], shape.lo[2]]), np.array([e, shape.hi[1], shape.hi[2]]))


def along(V, a, b):
    """Position of points along the bone a -> b (0 at a, 1 at b)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    return (V - np.asarray(a, float)) @ d / (d @ d)


def flip(V, Q, k):
    return (V, Q) if k > 0 else ((V * [-1, 1, 1]).astype(F32), Q[:, ::-1].copy())


class Figure:
    """Builds one character into a fresh Blender file. Use person(), animal() or thing() instead of calling this directly."""

    def __init__(self, name, kind="person", seed=None, **spec):
        self.name, self.kind, self.spec = name, kind, spec
        self.rng = np.random.default_rng(seed if seed is not None else sum(map(ord, name)))
        core.reset()
        self.coll = core.collection("CH_" + name)
        self.hairs, self.dangly = [], []
        self.measure()

    # ------------------------------------------------------------ measures
    def measure(self):
        s = self.spec
        H, heads, legs, sw, neck, eye, eye_x, arm, leg, hand = AGES[s.get("age", "child")]
        H = s.get("height", H)
        heads = s.get("heads", heads)
        self.H, self.u = H, H / heads
        u = self.u
        fat = dict(slim=-0.10, normal=0.0, chubby=0.22, strong=0.08)[s.get("build", "normal")]
        self.fat, self.female = fat, s.get("sex", "boy") in ("girl", "woman")
        self.grown = s.get("age", "child") in ("adult", "old", "teen")
        self.hc = v3(0, 0, H - 0.5 * u)                                  # centre of the head
        self.neck = H - u * (1 + s.get("neck", neck)) + 0.03 * u         # top of the shoulders
        self.crotch = s.get("legs", legs) * H
        self.sw = s.get("shoulders", sw) * u * (1 + 0.35 * fat) * (0.90 if self.female and self.grown else 1.0)
        self.waist = self.crotch + 0.42 * (self.neck - self.crotch)
        self.ra, self.rl = arm * u * (1 + 0.8 * fat), leg * u * (1 + 0.8 * fat)
        self.eye_r, self.eye_x = s.get("eye_size", eye) * u, s.get("eye_gap", eye_x) * u
        self.eye_z = self.hc[2] + s.get("eye_height", -0.045) * u
        self.mouth_z = self.hc[2] + s.get("mouth_height", -0.275) * u
        self.hs = hand * u                                               # length of a hand
        ln = (self.neck - self.crotch) * s.get("arms", 1.0)
        self.up_dir, self.fo_dir = unit(v3(0.60, 0.02, -0.80)), unit(v3(0.46, -0.24, -0.86))
        self.shoulder = v3(self.sw - 0.70 * self.ra, 0.015 * u, self.neck - 0.95 * self.ra)
        self.elbow = self.shoulder + self.up_dir * ln * 0.50
        self.wrist = self.elbow + self.fo_dir * ln * 0.47
        self.ankle = 0.17 * u
        self.hip = v3(0.50 * self.sw * (1 + 0.3 * fat), 0.0, self.crotch + 0.35 * self.rl)
        self.foot_x = self.hip[0] * 1.05
        self.knee = v3(self.foot_x * 1.02, -0.035 * u, (self.hip[2] + self.ankle) / 2 + 0.01 * u)
        self.foot = v3(self.foot_x, 0.02 * u, self.ankle)

    # ------------------------------------------------------------ skeleton
    def bones(self):
        u, B = self.u, []
        nb = self.neck + 0.02 * u
        B += [("root", (0, 0, 0), (0, 0.25 * self.H, 0), None), ("hips", (0, 0, self.hip[2]), (0, 0, self.waist), "root"),
              ("spine", (0, 0, self.waist), (0, 0.01 * u, nb), "hips"), ("head", (0, 0.03 * u, nb), (0, 0.03 * u, self.H), "spine")]
        for side, k in (("L", 1), ("R", -1)):
            m = v3(k, 1, 1)
            S, E, W, K, A = self.shoulder * m, self.elbow * m, self.wrist * m, self.knee * m, self.foot * m
            f = self.fo_dir * m
            B += [(f"arm.{side}", S, E, "spine"), (f"fore.{side}", E, W, f"arm.{side}"), (f"hand.{side}", W, W + f * self.hs * 0.45, f"fore.{side}"),
                  (f"leg.{side}", self.hip * m, K, "hips"), (f"shin.{side}", K, A, f"leg.{side}"),
                  (f"foot.{side}", A, A + v3(0, -0.34 * u, -0.10 * u), "root"),
                  (f"hand_ik.{side}", W, W + f * self.hs * 0.45, "root"),
                  (f"elbow_ik.{side}", E + v3(k * 0.4 * u, 1.2 * u, -0.2 * u), E + v3(k * 0.4 * u, 1.5 * u, -0.2 * u), "root"),
                  (f"knee_ik.{side}", K + v3(k * 0.10 * u, -2.2 * u, 0), K + v3(k * 0.10 * u, -2.5 * u, 0), "root")]
            for tag, base, d1, d2, ln in self.fingers():
                b, d1, d2 = base * m, d1 * m, d2 * m
                B += [(f"{tag}1.{side}", b, b + d1 * ln * 0.52, f"hand.{side}"), (f"{tag}2.{side}", b + d1 * ln * 0.52, b + d1 * ln * 0.52 + d2 * ln * 0.48, f"{tag}1.{side}")]
        return B

    def rig(self, extra=()):
        self.arm = core.armature(self.name + "_rig", self.bones() + list(extra), self.coll)
        self.arm.show_in_front = True
        P = self.arm.pose.bones
        for side in "LR":
            self.ik(f"fore.{side}", f"hand_ik.{side}", f"elbow_ik.{side}", 0.4, 0.0)
            cr = P[f"hand.{side}"].constraints.new("COPY_ROTATION")
            cr.target, cr.subtarget, cr.influence = self.arm, f"hand_ik.{side}", 0.0
            if f"shin.{side}" in P:
                self.ik(f"shin.{side}", f"foot.{side}", f"knee_ik.{side}", 0.12, 1.0)
        return self.arm

    def ik(self, bone, target, pole, stretch, influence):
        """Two-bone limb that reaches for a control; the pole angle is measured so that the rest pose stays exactly as modelled."""
        P = self.arm.pose.bones
        c = P[bone].constraints.new("IK")
        c.target, c.subtarget, c.pole_target, c.pole_subtarget = self.arm, target, self.arm, pole
        c.chain_count, c.use_stretch, c.influence = 2, True, 1.0
        P[bone].ik_stretch = P[bone].parent.ik_stretch = stretch
        want, best = self.arm.data.bones[bone].head_local, (9, 0)
        for a in range(-180, 180, 15):
            c.pole_angle = np.radians(a)
            bpy.context.view_layer.update()
            best = min(best, ((P[bone].head - want).length, a))
        for a in np.arange(best[1] - 14, best[1] + 15, 2):
            c.pole_angle = np.radians(a)
            bpy.context.view_layer.update()
            best = min(best, ((P[bone].head - want).length, a))
        c.pole_angle = np.radians(best[1])
        c.influence = influence

    # ------------------------------------------------------------ meshes
    def mesh(self, tag, shape, voxel, mat, weights=None, bone=None, colour=None, side=None, attrs=None, project=3):
        """Polygonise a shape, colour it, and hang it on the skeleton (weights: function of the points, or one bone)."""
        V, Q = polygonize(shape, voxel, project)
        return self.solid(tag, V, Q, mat, weights, bone, colour, side, attrs)

    def solid(self, tag, V, Q, mat, weights=None, bone=None, colour=None, side=None, attrs=None):
        k = -1 if side == "R" else 1
        cols = colour(V) if callable(colour) else colour
        W = weights(V) if callable(weights) else weights
        extra = {n: f(V) for n, f in (attrs or {}).items()}
        rest = V.copy()
        V, Q = flip(V, Q, k)
        o = core.mesh_object(f"{self.name}_{tag}{'.' + side if side else ''}", V, Q, self.coll, [mat])
        core.set_attr(o.data, "rest", rest, "FLOAT_VECTOR")
        if cols is not None:
            c = np.asarray(cols, F32)
            core.set_attr(o.data, "skin", core.rgba(np.broadcast_to(c, (len(V), 3)) if c.ndim == 1 else c), "FLOAT_COLOR")
        for n, a in extra.items():
            core.set_attr(o.data, n, a)
        if W is not None:
            m = core.skin(o, self.arm, {(n.replace("*", side) if side else n): w for n, w in W.items()})
            m.use_deform_preserve_volume = True
        elif bone:
            core.bone_parent(o, self.arm, bone.replace("*", side or ""))
        return o

    def front(self, x, z, shape=None):
        """How far forward the skin is at (x, z): the y of the first hit seen from the front."""
        shape = shape or self.head
        P = np.array([[x, -3.0 * self.u + self.hc[1], z]], F32)
        for _ in range(120):
            d = float(shape(P)[0])
            P[0, 1] += d * 0.9
            if d < 1e-5 or P[0, 1] > 2 * self.u:
                break
        return float(P[0, 1])

    # ------------------------------------------------------------ head and body
    def head_shape(self):
        s, u, hc = self.spec, self.u, self.hc
        w = s.get("head_width", 1.0) * (1.0 if not self.grown else 0.93)
        ch = s.get("cheeks", 1.0 if not self.grown else 0.72)
        jaw = s.get("jaw", 1.0)
        h = ellipsoid(hc + v3(0, 0.035, 0.075) * u, v3(0.435 * w, 0.445, 0.425) * u)
        h = h.join(ellipsoid(hc + v3(0, -0.045, -0.165) * u, v3(0.355 * w * jaw, 0.345, 0.325) * u), 0.17 * u)
        h = h.join(both(ellipsoid(hc + v3(0.185 * w, -0.225, -0.175) * u, v3(0.150, 0.130, 0.135) * u * ch)), 0.12 * u)
        h = h.join(ellipsoid(hc + v3(0, -0.285, -0.405) * u, v3(0.115 * jaw, 0.085, 0.072) * u * s.get("chin", 1.0)), 0.09 * u)
        return h

    def body_shape(self):
        """Head with nose and ears, neck and trunk as one smooth solid."""
        s, u, hc = self.spec, self.u, self.hc
        self.head = h = self.head_shape()
        n = dict(w=1.0, l=1.0, h=1.0, z=-0.125, bridge=0.7 if self.grown else 0.35) | s.get("nose", {})
        y = self.front(0, hc[2] + n["z"] * u)
        self.nose = v3(0, y - 0.012 * u * n["l"], hc[2] + n["z"] * u)
        h = h.join(ellipsoid(self.nose, v3(0.056 * n["w"], 0.062 * n["l"], 0.048 * n["h"]) * u), 0.035 * u)
        if n["bridge"]:
            top = v3(0, self.front(0, self.eye_z + 0.02 * u) + 0.012 * u, self.eye_z + 0.02 * u)
            h = h.join(round_cone(top, self.nose, 0.020 * u * n["bridge"], 0.036 * u), 0.05 * u)
        lip = s.get("lips", 0.75 if self.female and self.grown else 0.40)
        w = s.get("mouth_width", 0.125 if not self.grown else 0.145) * u
        ym = self.front(0, self.mouth_z, h)
        self.mouth = dict(c=(0.0, ym + 0.006 * u, self.mouth_z), w=w, s=1.20 * u, drop=0.58, jaw=0.24)     # more than this and the neck shows inside the mouth
        r = self.mouth["s"] / 0.62
        for dz, k in ((0.0125, 0.8), (-0.0135, 1.0)):                    # a soft roll above and below the slit
            pts = [v3(x * w, self.front(x * w, self.mouth_z + dz * r, h) + 0.004 * u, self.mouth_z + dz * r * (1 - 0.55 * x * x)) for x in np.linspace(-0.92, 0.92, 7)]
            h = h.join(join([round_cone(a, b, 0.030 * u * lip * k * (1.15 - 0.6 * abs(i - 2.5) / 2.5), 0.030 * u * lip * k * (1.15 - 0.6 * abs(i - 1.5) / 2.5)) for i, (a, b) in enumerate(zip(pts[:-1], pts[1:]))]), 0.030 * u)
        e = s.get("ears", 1.0)
        if e:
            c = hc + v3(0.425 * s.get("head_width", 1.0) * (0.95 if self.grown else 1.0), 0.045, -0.075) * u
            ear = ellipsoid(c, v3(0.040, 0.088, 0.125) * u * e, (8, 16, 24))
            ear = ear.cut(ellipsoid(c + v3(0.040, -0.022, 0.006) * u, v3(0.034, 0.055, 0.085) * u * e, (8, 16, 24)), 0.02 * u)
            h = h.join(both(ear), 0.030 * u)
        self.skull = h
        nr = u * (0.150 if not self.grown else (0.150 if self.female else 0.185)) * (1 + 0.5 * self.fat)
        self.neck_r = nr
        b = round_cone(hc + v3(0, 0.05, -0.30) * u, v3(0, 0.035 * u, self.neck - 0.10 * u), nr, nr * 1.08)
        return h.join(b, 0.07 * u).join(self.trunk(), 0.08 * u)

    def trunk(self):
        """Chest, belly and hips (mostly under clothes)."""
        sw, u, f = self.sw, self.u, self.fat
        ln = self.neck - self.crotch
        g = self.female and self.grown
        chest, waist, hips = (0.80, 0.62, 0.90) if g else ((0.90, 0.76, 0.76) if self.grown else (0.80, 0.80, 0.80))
        s = ellipsoid((0, 0.005 * u, self.neck - 0.30 * ln), (sw * chest, sw * 0.56 * (1 + 0.5 * f), ln * 0.30))
        s = s.join(ellipsoid((0, -0.02 * u - 0.10 * max(f, 0) * u, self.crotch + 0.42 * ln), (sw * waist * (1 + 0.9 * f), sw * (0.52 if self.grown else 0.62) * (1 + 1.7 * f), ln * 0.30)), 0.10 * u)
        s = s.join(ellipsoid((0, 0.015 * u, self.crotch + 0.14 * ln), (sw * hips * (1 + 0.6 * f), sw * 0.60 * (1 + 0.7 * f), ln * 0.20)), 0.10 * u)
        s = s.join(round_cone((-self.shoulder[0] * 0.92, 0.01 * u, self.shoulder[2] + 0.1 * self.ra), (self.shoulder[0] * 0.92, 0.01 * u, self.shoulder[2] + 0.1 * self.ra), self.ra * 0.95, self.ra * 0.95), 0.07 * u)
        if g:
            s = s.join(both(ellipsoid((sw * 0.34, -sw * 0.40, self.neck - 0.36 * ln), (sw * 0.30, sw * 0.24, sw * 0.27))), 0.07 * u)
        return s

    def place_eyes(self):
        """Centre of the left eye: sunk into the finished head so that about a third of it stands out."""
        s, x, z = self.spec, self.eye_x, self.eye_z
        self.eye_stretch = s.get("eye_shape", (1.0, 0.98, 1.14 if not self.grown else 1.02))
        self.eye = v3(x, self.front(x, z, self.outside) + self.eye_r * s.get("eye_depth", 0.66), z)
        return self.eye

    def sockets(self):
        self.place_eyes()
        return both(ellipsoid(self.eye, np.array(self.eye_stretch) * self.eye_r * 1.035))

    def body_weights(self, V):
        """hips / spine / head weights for anything that covers the trunk or the neck."""
        u = self.u
        hd = 1 - smoothstep(0.0, 0.17 * u, self.head(V.astype(F32)) - 0.012 * u)
        hd = hd * smoothstep(self.neck - 0.10 * u, self.neck + 0.06 * u, V[:, 2])
        hp = 1 - smoothstep(self.waist - 0.10 * u, self.waist + 0.14 * u, V[:, 2])
        return {"hips": hp * (1 - hd), "spine": (1 - hp) * (1 - hd), "head": hd}

    def mouth_cut(self):
        m = self.mouth
        r = m["s"] / 0.62
        x, y, z = m["c"]
        return ellipsoid((x, y + 0.055 * r, z), (m["w"], 0.120 * r, 0.0135 * r))

    def body(self, mat, voxel=None):
        u = self.u
        solid = self.body_shape()
        self.outside = solid
        beak = getattr(self, "no_mouth", False)
        V, Q = polygonize((solid if beak else solid.cut(self.mouth_cut(), 0.012 * u)).cut(self.sockets(), 0.022 * u), voxel or 0.0125 * u)
        V, Q = crumbs(V, Q)
        inside = -self.mouth_cut()(V)
        lining = smoothstep(-0.0045, -0.001, inside)
        if not beak:                                                      # red from just below the skin on, never on the lips themselves
            skin = smoothstep(0.0015, 0.0065, -solid(V.astype(F32)))
            lining = lining * skin
            E = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
            for op in (np.maximum,) * 3 + (np.minimum,) * 3:              # close little gaps in the red
                new = lining.copy()
                op.at(new, E[:, 0], lining[E[:, 1]])
                op.at(new, E[:, 1], lining[E[:, 0]])
                lining = new
            rim = skin.copy()                                             # a face that touches the lips has their colour, or red teeth show on a closed mouth
            np.minimum.at(rim, E[:, 0], skin[E[:, 1]])
            np.minimum.at(rim, E[:, 1], skin[E[:, 0]])
            lining = lining * rim
        lips = smoothstep(-0.0130, -0.0040, inside)
        if beak:
            lining, lips = lining * 0, lips * 0
        self.lining, self.lips, self.V_rest, self.Q = lining, lips, V, Q
        if beak:
            self.V, self.body_obj = V, self.solid("body", V, Q, mat, self.body_weights(V), colour=self.paint(V))
            return self.body_obj
        shapes = self.shapes(V)
        materials.mouth_inside(mat)
        colour, weights = self.paint(V), self.body_weights(V)
        shut = (shapes["press"] - V) * self.spec.get("lips_shut", 1.22)      # modelled a little open, resting closed
        V = (V + shut).astype(F32)
        o = self.solid("body", V, Q, mat, weights, colour=colour)
        face.add_shapes(o, {k: v + shut for k, v in shapes.items()})
        self.V, self.V_rest, self.body_obj = V, V, o
        self.inside_mouth()
        return o

    def shapes(self, V):
        """The mouth shapes. A big smile lifts the cheek up to the eye: the skin may slide over the eyelids but never sink into them."""
        out = face.mouth_shapes(V, self.mouth)
        size = np.array(self.eye_stretch) * self.eye_r
        for k in (1, -1):
            c = self.eye * v3(k, 1, 1)
            r0 = np.linalg.norm((V - c) / size, axis=1)
            near = np.nonzero(r0 < 2.2)[0]
            for name, S in out.items():
                q = (S[near] - c) / size
                r = np.linalg.norm(q, axis=1)
                want = np.minimum(r0[near], 1.165)                        # the lids reach out to 1.12
                q = q * np.maximum(1.0, want / np.maximum(r, 1e-6))[:, None]
                S[near] = (c + q * size).astype(S.dtype)
        return out

    def paint(self, V):
        """Skin colour: warm cheeks, nose and ears, darker lips, red inside of the mouth."""
        s, u, hc = self.spec, self.u, self.hc
        skin = C(s.get("skin", "#a86f45"))
        self.skin = skin
        red = np.clip(skin * v3(1.10, 0.52, 0.50) + v3(0.045, 0.0, 0.0), 0, 1)
        x, y, z = np.abs(V[:, 0]), V[:, 1], V[:, 2]
        spot = lambda c, r: np.exp(-(((x - c[0]) / r) ** 2 + ((y - c[1]) / (1.4 * r)) ** 2 + ((z - c[2]) / r) ** 2))
        k = s.get("blush", 0.55) * spot((0.215 * u, self.front(0.215 * u, hc[2] - 0.16 * u), hc[2] - 0.16 * u), 0.085 * u)
        k = np.maximum(k, 0.35 * spot(self.nose, 0.05 * u))
        k = np.maximum(k, 0.40 * smoothstep(0.42 * u, 0.48 * u, x) * (z > hc[2] - 0.3 * u))
        out = skin * (1 - k[:, None]) + red * k[:, None]
        lip = C(s["lip_colour"]) if "lip_colour" in s else np.clip(skin * v3(0.98, 0.50, 0.50) + v3(0.05, 0.0, 0.005), 0, 1)
        m = self.lips * s.get("lip_tint", 0.8 if self.female and self.grown else 0.55)
        out = out * (1 - m[:, None]) + lip * m[:, None]
        return out * (1 - self.lining[:, None]) + C("#6d1520") * self.lining[:, None]

    def inside_mouth(self):
        m = self.mouth
        r, (x, y, z), w = m["s"] / 0.62, m["c"], m["w"]
        arc = ellipsoid((0, y + 0.052 * r, z + 0.0125 * r), (w * 0.90, 0.050 * r, 0.0135 * r)).cut(ellipsoid((0, y + 0.075 * r, z + 0.0125 * r), (w * 0.78, 0.055 * r, 0.03 * r)), 0.004 * r)
        V, Q = polygonize(arc, 0.0032 * r)
        o = self.solid("teeth", V, Q, materials.ivory("Teeth", "#fbf4e2", streaks=False, scale=0.01), bone="head")
        up = V * [1, 1, 0] + [0, 0, z + 0.0125 * r]                       # the teeth stay behind the upper lip: they go where it goes, all in one piece
        face.add_shapes(o, {k: V + (v - up) * [0, 0.8, 0.45] for k, v in self.shapes(up).items()})
        low = z - 0.017 * r                                               # a round face slopes back below the mouth: the tongue must not come out through the chin
        yt = max(y + 0.062 * r, max(self.front(k * w, low, self.outside) for k in (0.0, 0.3, 0.55)) + 0.064 * r)
        V, Q = polygonize(ellipsoid((0, yt, z - 0.0085 * r), (w * 0.66, 0.056 * r, 0.0085 * r)), 0.0026 * r)
        o = self.solid("tongue", V, Q, materials.wet("Tongue", hex_lin("#d8606a"), 0.42, bump=0.02, bump_scale=160, coat=0.2), bone="head")
        off = np.array([0, 0, 0.012 * r])
        face.add_shapes(o, {k: V + 0.80 * (v + off - V) for k, v in self.shapes(V - off).items()})   # the tongue lies behind the lower lip and does not hang out

    # ------------------------------------------------------------ arms, hands, legs
    def fingers(self):
        """(tag, base, direction of first half, of second half, length) for the left hand, thumb first."""
        d, W, hs = self.fo_dir, self.wrist, self.hs
        n = unit(v3(-1, -0.15, 0.0) - d * (v3(-1, -0.15, 0.0) @ d))      # where the palm looks: towards the body
        a = unit(np.cross(n, d))                                         # across the palm, towards the thumb
        if a[1] > 0:
            a = -a
        self.palm, self.across = n, a
        bend = lambda q: unit(d * np.cos(np.radians(q)) + n * np.sin(np.radians(q)))
        kn = W + d * hs * 0.50
        return [("th", W + d * hs * 0.16 + a * hs * 0.17 + n * hs * 0.03, unit(a * 0.80 + d * 0.62 + n * 0.22), unit(a * 0.42 + d * 0.90 + n * 0.18), hs * 0.40),
                ("ix", kn + a * hs * 0.155, unit(bend(10) + a * 0.10), unit(bend(24) + a * 0.06), hs * 0.50),
                ("fg", kn - a * hs * 0.010, bend(12), bend(30), hs * 0.53)]

    def finger_shapes(self, r=0.088):
        """[(tag, base, joint, tip, shape)] with the little finger sharing the bones of the middle one."""
        out = []
        for tag, b, d1, d2, ln in self.fingers():
            many = [(b, ln)] if tag != "fg" else [(b, ln), (b - self.across * self.hs * 0.165 - self.fo_dir * self.hs * 0.05, ln * 0.84)]
            for p, l in many:
                j, t = p + d1 * l * 0.52, p + d1 * l * 0.52 + d2 * l * 0.48
                q = self.hs * r * (1.12 if tag == "th" else 1.0)
                out.append((tag, p, j, t, round_cone(p - d1 * self.hs * 0.08, j, q * 1.02, q).join(round_cone(j, t, q, q * 0.86), 0.01 * self.hs)))
        return out

    def hand_shape(self):
        d, n, a, W, hs = self.fo_dir, self.palm, self.across, self.wrist, self.hs
        R = np.stack([a, d, n], 1)
        c = W + d * hs * 0.27
        s = ellipsoid(c, v3(0.255, 0.285, 0.135) * hs, R.astype(F32)).join(round_cone(W - d * hs * 0.10, W + d * hs * 0.12, self.ra * 0.62, hs * 0.16), 0.06 * hs)
        for tag, p, j, t, f in self.finger_shapes():
            s = s.join(f, 0.035 * hs)
        return s

    def arm_shape(self):
        S, E, W, r = self.shoulder, self.elbow, self.wrist, self.ra
        s = round_cone(S, E, r, r * 0.80).join(round_cone(E, W, r * 0.80, r * 0.62), 0.02 * self.u)
        return s.join(ellipsoid(E + (W - E) * 0.30, (r * 0.77,) * 3), 0.035 * self.u)

    def arm_weights(self, V, fingers=True):
        """upper arm / forearm / hand / fingers, for skin and sleeves of the left arm ('*' becomes the side)."""
        S, E, W, u = self.shoulder, self.elbow, self.wrist, self.u
        mid = unit((E - S) / np.linalg.norm(E - S) + (W - E) / np.linalg.norm(W - E))
        x = (V - E) @ mid / u
        fo = smoothstep(-0.11, 0.11, x)
        hd = smoothstep(-0.09, 0.05, (V - W) @ self.fo_dir / u) * fo
        out = {"arm.*": 1 - fo, "fore.*": fo - hd, "hand.*": hd.copy()}
        if fingers:
            for tag, w1, w2 in self.finger_weights(V):
                out[f"{tag}1.*"] = out.get(f"{tag}1.*", 0) + (w1 - w2) * hd
                out[f"{tag}2.*"] = out.get(f"{tag}2.*", 0) + w2 * hd
                out["hand.*"] = out["hand.*"] - w1 * hd
        return {k: np.clip(v, 0, 1) for k, v in out.items()}

    def finger_weights(self, V):
        parts = self.finger_shapes()
        D = np.stack([p[4](V.astype(F32)) for p in parts], 1)
        near = D.argmin(1)
        close = np.sort(D, 1)
        for i, (tag, p, j, t, _) in enumerate(parts):
            d = unit(j - p)
            mine = (near == i) * smoothstep(self.hs * 0.05, 0.0, close[:, 0])
            yield tag, mine * smoothstep(-0.03 * self.hs, 0.07 * self.hs, (V - p) @ d), mine * smoothstep(-0.05 * self.hs, 0.05 * self.hs, (V - j) @ unit(unit(t - j) + d))

    def arms(self, mat, colour=None):
        """Bare arms with hands. Under sleeves they are a little thinner, so nothing pokes through when they bend."""
        s = self.arm_shape().join(self.hand_shape(), 0.03 * self.u)
        V, Q = polygonize(s, max(0.0145 * self.u, 0.045 * self.hs))
        W = self.arm_weights(V)
        sleeve = self.spec.get("_sleeve", 0.0)                           # how far the sleeve reaches, 0..2 (elbow = 1)
        if sleeve:
            N = fur.vertex_normals(V, fur.triangulate(Q))
            q = np.where((V - self.elbow) @ self.fo_dir < 0, along(V, self.shoulder, self.elbow), 1 + along(V, self.elbow, self.wrist))
            V = V - N * (0.16 * self.ra * smoothstep(sleeve - 0.06, sleeve - 0.20, q))[:, None]
        skin = self.skin if colour is None else C(colour)
        tip = smoothstep(0.55, 0.95, (V - self.wrist) @ self.fo_dir / self.hs)[:, None] * 0.35
        kn = np.exp(-(((V - self.elbow) @ self.fo_dir / (0.10 * self.u)) ** 2))[:, None] * 0.18
        red = np.clip(skin * v3(1.08, 0.62, 0.58) + v3(0.03, 0, 0), 0, 1)
        k = np.maximum(tip, kn)
        for side in "LR":
            self.solid("arm", V.astype(F32), Q, mat, W, colour=skin * (1 - k) + red * k, side=side)

    def leg_shape(self, grow=0.0, a=0.0):
        T, K, A, r = self.hip, self.knee, self.foot, self.rl
        s = round_cone(T, K, r + grow, r * 0.76 + grow).join(round_cone(K, A + v3(0, 0, 0.02 * self.u), r * 0.74 + grow, r * 0.54 + grow), 0.03 * self.u)
        return s.join(ellipsoid(K + (A - K) * 0.36 + v3(0, 0.16 * r, 0), v3(0.68 * r, 0.68 * r, 1.1 * r) + grow), 0.05 * self.u)

    def leg_weights(self, V, k=1.0):
        """hips / thigh / shin for the left leg."""
        T, K, A, u = self.hip, self.knee, self.foot, self.u
        z = V[:, 2]
        th = 1 - smoothstep(T[2] - 0.10 * u, T[2] + 0.14 * u, z)
        sh = 1 - smoothstep(K[2] - 0.10 * u, K[2] + 0.10 * u, z)
        return {"hips": 1 - th, "leg.*": th - sh, "shin.*": sh}

    def legs(self, mat):
        V, Q = polygonize(keep_below(self.leg_shape(), self.hip + v3(0, 0, 0.05 * self.u), (0, 0, 1)), 0.022 * self.u)
        cut = self.spec.get("_trouser")                                  # height of the hem; above it the leg hides
        if cut is not None:
            N = fur.vertex_normals(V, fur.triangulate(Q))
            V = V - N * (0.20 * self.rl * smoothstep(cut + 0.02 * self.u, cut + 0.12 * self.u, V[:, 2]))[:, None]
        k = np.exp(-(((V[:, 2] - self.knee[2]) / (0.10 * self.u)) ** 2) * 1.0)[:, None] * 0.22 * (V[:, 1:2] < 0)
        red = np.clip(self.skin * v3(1.08, 0.62, 0.58) + v3(0.03, 0, 0), 0, 1)
        for side in "LR":
            self.solid("leg", V.astype(F32), Q, mat, self.leg_weights(V), colour=self.skin * (1 - k) + red * k, side=side)

    # ------------------------------------------------------------ face
    def eyes(self, skin_mat, colour=None, hairs=0, fur_mat=None, hair_len=0.0, cant=4, splay=None, iris_r=0.64):
        s, u, R = self.spec, self.u, self.eye_r
        x, z = self.eye_x, self.eye_z
        stretch = self.eye_stretch
        a, b = self.front(x - 0.5 * R, z, self.outside), self.front(x + 0.5 * R, z, self.outside)
        splay = float(np.degrees(np.arctan2(b - a, R)) * 0.45) if splay is None else splay
        iris = s.get("eyes", "#40220f")
        inner = s.get("eyes_inner")
        c = C(iris)
        em = materials.eye(f"{self.name}_eye", iris, inner or "#" + "".join(f"{int(255 * min(1, v)):02x}" for v in (np.clip(c * 1.9 + 0.008, 0, 1) ** (1 / 2.2))), iris_r)
        lid = np.asarray(self.skin if colour is None else colour, F32)
        rim = np.clip(lid * (0.30 if self.female else 0.42), 0, 1)
        face.build_eyes(self.name, self.coll, self.arm, "head", self.eye, R, stretch, (em, materials.cornea(), skin_mat), lid if hairs else lid / 0.55,
                        fur_mat, 0.0011, hair_len, self.rng, cant=cant, splay=splay, iris_r=iris_r, lid_hairs=hairs, rim=rim)
        if s.get("lashes", self.female):
            self.lashes()
        return self.eye

    def lashes(self):
        """A dark, curved fringe along each upper lid."""
        m = materials.plain("Lashes", (0.012, 0.008, 0.007), 0.45)
        for side, k in (("L", 1), ("R", -1)):
            V, Q, n = [], [], 0
            for i, a in enumerate(np.linspace(12, 140, 13)):              # from the inner to the outer corner
                a = a if k > 0 else 180 - a
                c, sn = np.cos(np.radians(a)), np.sin(np.radians(a))
                out = smoothstep(150, 20, a if k > 0 else 180 - a)       # longer towards the temple
                ln = 0.13 + 0.17 * float(out)
                p0 = v3(c, -sn, 0.02) * 1.105
                d = unit(v3(c * (1.0 + 0.7 * float(out)), -sn, 0.35))
                t = np.linspace(0, 1, 6)[:, None]
                pts = p0 + d * t * ln + v3(0, 0, 1) * (t ** 2) * ln * 0.75
                Vi, Qi = core.sweep(pts, 0.026 * (1 - 0.85 * t[:, 0]), 6)
                V.append(Vi)
                Q.append(Qi[0] + n)
                n += len(Vi)
            o = core.mesh_object(f"{self.name}_lash.{side}", np.concatenate(V), np.concatenate(Q), self.coll, [m])
            o.parent = self.coll.objects[f"{self.name}_lidU.{side}"]

    def brows(self, fur_mat, skin_mat, colour):
        s, u = self.spec, self.u
        b = dict(size=1.0, height=0.135 if not self.grown else 0.125, thick=0.40 if self.female else (0.70 if not self.grown else 0.80)) | s.get("brows", {})
        z = self.eye_z + b["height"] * u + 0.25 * self.eye_r
        x = self.eye_x * 1.04
        y = self.front(x, z, self.outside) - 0.012 * u
        size = v3(0.088 * b["size"], 0.0165 * b["thick"], 0.016) * u
        self.brow = v3(x, y, z)
        a, c = self.front(x - 0.06 * u, z, self.outside), self.front(x + 0.06 * u, z, self.outside)
        yaw = float(np.degrees(np.arctan2(c - a, 0.12 * u)))
        face.build_brows(self.name, self.coll, self.arm, "head", (x, y, z), size, colour, fur_mat, skin_mat, 0.0030 * u, self.rng, hairs=1500, hair_len=(0.016 + 0.018 * b["thick"]) * u, yaw=yaw)

    # ------------------------------------------------------------ finishing touches
    def wind(self):
        w = core.empty(f"{self.name}_wind", self.coll, (0, 0, 0), 0.2)
        w.scale = (0.35, 1.0, 1.0)
        for h in self.hairs:
            fur.wind(h, w, 0.8, 2.6)
        return w

    def info(self):
        """What films need to know about this character: measures for cameras, moves and clothes."""
        top = max((o.bound_box[i][2] + 0 for o in self.coll.all_objects if o.type == "MESH" and o.parent == self.arm and o.parent_type != "BONE" for i in range(8)), default=self.H)
        k = getattr(self, "k", {})
        more = dict(figure=self.kind, hand=round(float(self.hs), 3))
        if self.kind == "person":
            more["relax"] = round(0.27 + 0.22 * max(self.fat, 0) + (0.05 if self.female and self.grown else 0), 2)
        if k.get("wheels"):
            more |= dict(wheels=round(float(k["wheels"][0][2]), 3), limbs=False)
        elif k.get("limbs") is False:
            more["limbs"] = False
        if self.spec.get("bird"):
            more["wings"] = True
        if k.get("lids"):
            more["lids"] = k["lids"]
        if k.get("gait"):
            more["gait"] = k["gait"]
        if k.get("chain"):
            more["chain"] = [round(float(y), 3) for y, _ in k["chain"]]
        if getattr(self, "species", "") in ("dog", "fox"):
            more["wag"] = 24
        return more | dict(body="biped", height=round(self.H, 3), unit=round(self.u, 4), top=round(float(max(top, self.H, getattr(self, "top", 0))), 3),
                    eyes=[round(float(x), 4) for x in getattr(self, "eye", (0, -0.2, self.eye_z))], chin=round(min(self.H - self.u, self.mouth["c"][2] - 0.16 * self.u if getattr(self, "mouth", None) else 99), 3), waist=round(float(self.waist), 3), hip=round(float(self.hip[2]), 3),
                    knee=round(float(self.knee[2]), 3), width=round(2 * float(self.elbow[0]), 3), leg=round(float(self.hip[2] - self.ankle), 3), foot_x=round(float(self.foot_x), 3),
                    rig=f"{self.name}_rig", brow_range=round(0.075 * self.u, 4), brow_lift=round(0.018 * self.u, 4), dangly=self.dangly,
                    mouth=[round(float(x), 3) for x in self.mouth["c"]] if getattr(self, "mouth", None) else None, mouth_shapes=["open", "wide_open", "smile", "frown", "ooh", "stretch", "puff", "press"], look=self.spec.get("look", {}))

    def save(self, preview=True, **meta):
        """Put the character into the library (assets/characters/<name>) with its measures, its voice and a picture."""
        from . import voices
        meta["voice"] = voices.voice(meta.get("voice", "thing"))
        path = library.save("characters", self.name, self.coll, **(self.info() | meta))
        if preview and "--no-preview" not in core.argv():
            from .turntable import look
            look(self, path.with_name("preview.png"), views=("full", "face"), size=(480, 600), samples=16)
        return path


# ---------------------------------------------------------------- the three kinds

META = ("label", "bn", "about", "tags", "voice")


def person(name, **spec):
    """A human character. people.py makes it: a face, hands and proportions of its own for every age. Its head lists the choices."""
    from . import people
    return people.person(name, **spec)


def animal(name, species="bear", **spec):
    """A two-legged cartoon animal (animals.py lists the species)."""
    from . import animals
    return animals.build(name, species, spec)


def creature(name, kind="caterpillar", **spec):
    """A bug, an alien or a monster (creatures.py lists the kinds)."""
    from . import creatures
    return creatures.build(name, kind, spec)


def thing(name, kind="mango", **spec):
    """A fruit, a cup, a car ... with a face, arms and legs (things.py lists the kinds)."""
    from . import things
    return things.build(name, kind, spec)
