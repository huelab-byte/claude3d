"""People: head, face, skin and hands of the human characters (figure.person builds with this).

The look: a drawn-with-care cartoon face. Wide skull, soft cheeks, a small chin, a short nose with wings and nostrils, real lips, ears with folds,
and eyes that lie IN the face: the skin runs over the eyeball and leaves an almond open, the moving lids come out from under it.

Everything is measured in head heights `u` from the centre of the head `hc`. FACES holds the proportions for every age and sex; a build.py may change
single numbers: head_width, cheeks, jaw, chin, eye_size, eye_gap, eye_height, eye_open, mouth_height, mouth_width, lips, nose=dict(w, l, h, z, bridge), ears,
freckles, blush, stubble, wrinkles, brows=dict(size, thick, height, arch, tilt), lashes.
"""
import numpy as np

from . import core, face, fur, materials
from .core import Graph, hex_lin, material
from .figure import C, Figure, both, keep_below, limit, v3
from .wardrobe import spline
from .sdf import Shape, crumbs, ellipsoid, euler, gradient, noise3, polygonize, round_cone, smoothstep, tube, unit

F32 = np.float32

#   skull/mid/chin: half sizes, then y and z of the centre        cheek: size, x, y, z          eye: radius, x, z, opening above and below (in radii)
FACES = {
    "child": dict(heads=2.95, shoulders=0.40, neck=0.05, skull=(0.432, 0.450, 0.405, 0.045, 0.095), mid=(0.342, 0.345, 0.300, -0.055, -0.135), chin=(0.160, 0.178, 0.116, -0.182, -0.350),
                  cheek=(0.138, 0.205, -0.205, -0.170), eye=(0.128, 0.186, -0.045, 0.84, 0.78), nose=dict(z=-0.160, w=0.90, l=1.0, h=0.95, bridge=0.40), mouth=(-0.290, 0.088), lips=0.50, ear=1.0, neck_r=0.128,
                  arm=0.092, leg=0.128, hand=0.315, brow=dict(z=0.150, half=0.094, thick=0.024, arch=0.020)),
    "girl": dict(heads=2.95, shoulders=0.385, neck=0.05, skull=(0.430, 0.448, 0.405, 0.045, 0.095), mid=(0.334, 0.340, 0.298, -0.055, -0.132), chin=(0.140, 0.168, 0.110, -0.184, -0.350),
                 cheek=(0.138, 0.203, -0.205, -0.165), eye=(0.131, 0.188, -0.045, 0.85, 0.77), nose=dict(z=-0.158, w=0.80, l=0.90, h=0.88, bridge=0.32), mouth=(-0.288, 0.082), lips=0.66, ear=0.92, neck_r=0.118,
                 arm=0.084, leg=0.120, hand=0.300, brow=dict(z=0.158, half=0.088, thick=0.016, arch=0.026)),
    "teen_girl": dict(heads=3.85, shoulders=0.47, neck=0.13, skull=(0.405, 0.436, 0.400, 0.045, 0.095), mid=(0.308, 0.330, 0.312, -0.055, -0.135), chin=(0.116, 0.155, 0.110, -0.202, -0.370),
                      cheek=(0.120, 0.195, -0.200, -0.140), eye=(0.114, 0.188, -0.020, 0.78, 0.66), nose=dict(z=-0.150, w=0.84, l=1.05, h=0.88, bridge=0.60), mouth=(-0.290, 0.090), lips=0.78, ear=0.90, neck_r=0.118,
                      arm=0.090, leg=0.140, hand=0.33, brow=dict(z=0.142, half=0.092, thick=0.015, arch=0.028)),
    "teen_boy": dict(heads=3.85, shoulders=0.51, neck=0.12, skull=(0.410, 0.440, 0.400, 0.045, 0.095), mid=(0.322, 0.335, 0.312, -0.055, -0.140), chin=(0.150, 0.165, 0.116, -0.200, -0.368),
                     cheek=(0.115, 0.195, -0.195, -0.150), eye=(0.108, 0.186, -0.020, 0.76, 0.66), nose=dict(z=-0.152, w=1.0, l=1.25, h=1.0, bridge=0.75), mouth=(-0.294, 0.108), lips=0.80, ear=1.0, neck_r=0.140,
                     arm=0.100, leg=0.150, hand=0.35, brow=dict(z=0.132, half=0.096, thick=0.025, arch=0.016)),
    "woman": dict(heads=4.45, shoulders=0.52, neck=0.17, skull=(0.398, 0.432, 0.396, 0.045, 0.098), mid=(0.300, 0.325, 0.318, -0.055, -0.140), chin=(0.108, 0.150, 0.108, -0.212, -0.380),
                  cheek=(0.112, 0.190, -0.198, -0.130), eye=(0.105, 0.180, -0.008, 0.76, 0.62), nose=dict(z=-0.150, w=0.88, l=1.20, h=0.90, bridge=0.75), mouth=(-0.294, 0.094), lips=0.86, ear=0.88, neck_r=0.118,
                  arm=0.094, leg=0.150, hand=0.35, brow=dict(z=0.136, half=0.096, thick=0.014, arch=0.030)),
    "man": dict(heads=4.45, shoulders=0.62, neck=0.13, skull=(0.402, 0.440, 0.396, 0.045, 0.098), mid=(0.330, 0.336, 0.322, -0.055, -0.150), chin=(0.178, 0.172, 0.124, -0.212, -0.378),
                cheek=(0.100, 0.198, -0.190, -0.150), eye=(0.096, 0.176, -0.002, 0.74, 0.62), nose=dict(z=-0.158, w=1.20, l=1.75, h=1.10, bridge=1.05), mouth=(-0.306, 0.122), lips=0.72, ear=1.0, neck_r=0.172,
                arm=0.112, leg=0.168, hand=0.375, brow=dict(z=0.112, half=0.102, thick=0.028, arch=0.012)),
    "old": dict(heads=4.10, shoulders=0.54, neck=0.09, skull=(0.402, 0.440, 0.396, 0.045, 0.098), mid=(0.326, 0.334, 0.322, -0.055, -0.150), chin=(0.150, 0.165, 0.114, -0.212, -0.382),
                cheek=(0.118, 0.198, -0.196, -0.180), eye=(0.094, 0.176, -0.010, 0.66, 0.60), nose=dict(z=-0.168, w=1.30, l=1.80, h=1.20, bridge=1.0), mouth=(-0.312, 0.116), lips=0.62, ear=1.18, neck_r=0.140,
                arm=0.098, leg=0.150, hand=0.37, brow=dict(z=0.112, half=0.100, thick=0.030, arch=0.010)),
}
LID = dict(inner=1.050, outer=1.095)                                      # the moving lids, in eye radii; the skin runs over them


def flush(skin):
    """The colour of skin with blood close below it."""
    k = float(np.clip(1 - (skin @ v3(0.3, 0.6, 0.1)) / 0.42, 0, 1))
    return np.clip(skin * (v3(1.12, 0.60, 0.58) * (1 - k) + v3(1.34, 0.74, 0.72) * k) + v3(0.045, 0.0, 0.004), 0, 1)


class Person(Figure):

    # ------------------------------------------------------------ measures
    def measure(self):
        s = self.spec
        age, girl = s.get("age", "child"), s.get("sex", "boy") in ("girl", "woman")
        key = {"baby": "girl", "child": "girl" if girl else "child", "teen": "teen_girl" if girl else "teen_boy", "adult": "woman" if girl else "man", "old": "old"}[age]
        t = self.t = FACES[key]
        self.presses = []
        self.sort = key
        for k in ("heads", "shoulders", "neck"):
            s.setdefault(k, t[k] * (1.10 if self.female_is_narrow(key) and k == "shoulders" else 1.0))
        super().measure()
        u, fat = self.u, self.fat
        r, x, z, up, lo = t["eye"]
        self.eye_r, self.eye_x, self.eye_z = s.get("eye_size", r) * u, s.get("eye_gap", x) * u, self.hc[2] + s.get("eye_height", z) * u
        self.eye_open = s.get("eye_open", (up, lo))
        self.eye_stretch = s.get("eye_shape", (1.0, 1.0, 1.06 if key in ("child", "girl") else 1.0))
        self.cant = s.get("eye_tilt", 5 if girl else 3)
        self.mouth_z = self.hc[2] + s.get("mouth_height", t["mouth"][0]) * u
        self.ra, self.rl = t["arm"] * u * (1 + 0.8 * fat), t["leg"] * u * (1 + 0.8 * fat)
        self.hs = s.get("hands", t["hand"]) * u
        self.shoulder = v3(self.sw - 0.70 * self.ra, 0.015 * u, self.neck - 1.40 * self.ra)
        ln = (self.neck - self.crotch) * s.get("arms", 1.0)
        self.elbow = self.shoulder + self.up_dir * ln * 0.50
        self.wrist = self.elbow + self.fo_dir * ln * 0.47

    @staticmethod
    def female_is_narrow(key):
        return key in ("teen_girl", "woman")                              # the base class takes 10 % off again

    def fronts(self, x, z, shape=None):
        """front() for many points at once."""
        shape = shape or self.head
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        P = np.stack([x.ravel(), np.full(x.size, -3.0 * self.u + self.hc[1]), z.ravel()], -1).astype(F32)
        for _ in range(90):
            d = shape(P)
            P[:, 1] = np.minimum(P[:, 1] + d * 0.9, 2 * self.u)
            if np.abs(d).max() < 1e-5:
                break
        return P[:, 1].reshape(x.shape).astype(float)

    def trunk(self):
        """Chest, belly and hips, with shoulders that slope down from the neck."""
        sw, u, f, ra = self.sw, self.u, self.fat, self.ra
        ln = self.neck - self.crotch
        g = self.female and self.grown
        chest, waist, hips = (0.80, 0.60, 0.88) if g else ((0.90, 0.76, 0.74) if self.grown else (0.80, 0.80, 0.82))
        s = ellipsoid((0, 0.005 * u, self.neck - 0.32 * ln), (sw * chest, sw * 0.56 * (1 + 0.5 * f), ln * 0.30))
        s = s.join(ellipsoid((0, -0.02 * u - 0.10 * max(f, 0) * u, self.crotch + 0.42 * ln), (sw * waist * (1 + 0.9 * f), sw * (0.52 if self.grown else 0.64) * (1 + 1.7 * f), ln * 0.30)), 0.10 * u)
        s = s.join(ellipsoid((0, 0.015 * u, self.crotch + 0.14 * ln), (sw * hips * (1 + 0.6 * f), sw * 0.60 * (1 + 0.7 * f), ln * 0.20)), 0.10 * u)
        s = s.join(both(round_cone((0.02 * u, 0.02 * u, self.neck - 0.85 * ra), self.shoulder * v3(0.92, 1, 1) + v3(0, 0, 0.02 * ra), 0.95 * ra, 0.92 * ra)), 0.07 * u)
        if self.grown:
            nr = self.t["neck_r"] * u * (1 + 0.5 * f)
            s = s.join(both(round_cone(v3(0.03 * u, 0.045 * u, self.neck + 0.05 * u), self.shoulder + v3(-0.30 * ra, 0.01 * u, 0.42 * ra), nr * 0.62, ra * 0.55)), 0.09 * u)
        if g:
            s = s.join(both(ellipsoid((sw * 0.34, -sw * 0.40, self.neck - 0.38 * ln), (sw * 0.30, sw * 0.24, sw * 0.27))), 0.07 * u)
        return s

    # ------------------------------------------------------------ the head
    def head_shape(self):
        """The bare skull with its flesh: no nose, ears or eyes. Hair, hats and glasses are fitted to it."""
        s, u, hc, t = self.spec, self.u, self.hc, self.t
        w, jaw, chin, ch = s.get("head_width", 1.0), s.get("jaw", 1.0), s.get("chin", 1.0), s.get("cheeks", 1.0) * (1 + 0.5 * max(self.fat, 0))
        a, b, c, y, z = t["skull"]
        h = ellipsoid(hc + v3(0, y, z) * u, v3(a * w, b, c) * u)
        h = h.join(ellipsoid(hc + v3(0, -0.215, 0.150) * u, v3(0.270 * w, 0.215, 0.215) * u), 0.16 * u)            # forehead
        a, b, c, y, z = t["mid"]
        h = h.join(ellipsoid(hc + v3(0, y, z) * u, v3(a * w * jaw, b, c) * u), 0.15 * u)
        a, b, c, y, z = t["chin"]
        h = h.join(ellipsoid(hc + v3(0, y, z - 0.030 * (chin - 1)) * u, v3(a * jaw, b * (0.8 + 0.2 * chin), c * (0.7 + 0.3 * chin)) * u), 0.13 * u)
        r, x, y, z = t["cheek"]
        h = h.join(both(ellipsoid(hc + v3(x * w, y, z) * u, v3(1.05, 0.92, 0.95) * r * ch * u)), 0.12 * u)
        if self.grown and not self.female:                                                                       # brow bone
            h = h.join(both(round_cone(hc + v3(0.06, -0.385, 0.075) * u, hc + v3(0.24 * w, -0.300, 0.070) * u, 0.050 * u, 0.045 * u)), 0.08 * u)
        return h

    def side(self, y, z, shape=None):
        """How far out the head reaches at (y, z)."""
        shape = shape or self.head
        P = np.array([[1.2 * self.u, y, z]], F32)
        for _ in range(100):
            d = float(shape(P)[0])
            P[0, 0] -= d * 0.9
            if d < 1e-5 or P[0, 0] < 0:
                break
        return float(P[0, 0])

    def place_eyes(self):
        """Centre and direction of the left eye, lying in the finished head."""
        s, u, R = self.spec, self.u, self.eye_r
        x, z = self.eye_x, self.eye_z
        a, b = self.front(x - 0.5 * R, z), self.front(x + 0.5 * R, z)
        self.splay = float(np.degrees(np.arctan2(b - a, R)) * 0.55)
        self.eye = v3(x, self.front(x, z) + R * s.get("eye_depth", 0.86), z)
        self.eye_rot = euler(0, -self.cant, self.splay)
        return self.eye

    def eye_space(self, P):
        """Points (left side, x already folded) in the space of the left eye: radius 1, looking along -y."""
        return (P - self.eye.astype(F32)) @ self.eye_rot / (np.array(self.eye_stretch, F32) * self.eye_r)

    def mound(self):
        """The skin over the eyeball."""
        return both(ellipsoid(self.eye, np.array(self.eye_stretch) * self.eye_r * 1.165, self.eye_rot))

    def opening(self):
        """The almond through which one sees the eye: two arcs that meet at the corners."""
        up, lo = self.eye_open
        a, k = 0.985, 0.20
        ru, rl = (a * a + up * up) / (2 * up), (a * a + lo * lo) / (2 * lo)
        size = self.eye_r * min(self.eye_stretch)

        def fn(P):
            q = self.eye_space(np.concatenate([np.abs(P[:, :1]), P[:, 1:]], 1))
            du = np.hypot(q[:, 0], q[:, 2] - (up - ru)) - ru
            dl = np.hypot(q[:, 0], q[:, 2] + (lo - rl)) - rl
            h = np.maximum(k - np.abs(du - dl), 0) / k
            return np.maximum(np.maximum(du, dl) + h * h * k * 0.25, q[:, 1] - 0.05) * size
        (x, y, z), r = self.eye, 1.5 * self.eye_r
        return Shape(fn, (-x - r, y - 4 * r, z - r), (x + r, y + r, z + r))

    def nose_shape(self, h):
        s, u, hc = self.spec, self.u, self.hc
        n = self.t["nose"] | s.get("nose", {})
        w, l, hh = n["w"], n["l"], n["h"]
        z = hc[2] + n["z"] * u
        y = self.front(0, z, h)
        tip = v3(0, y - 0.026 * l * u, z)
        self.nose, self.nose_w = tip, 0.062 * w * u
        out = ellipsoid(tip, v3(0.044 * w, 0.042, 0.038 * hh) * u, (-12, 0, 0))
        out = out.join(both(ellipsoid(v3(0.040 * w * u, y - 0.004 * l * u, z - 0.007 * hh * u), v3(0.025 * w, 0.034, 0.025 * hh) * u, (-14, 0, 14))), 0.020 * u)
        top = v3(0, self.front(0, self.eye_z + 0.060 * u, h) + 0.022 * u, self.eye_z + 0.060 * u)
        out = out.join(round_cone(top, tip + v3(0, 0.016, 0.010) * u, 0.017 * u * (0.6 + 0.4 * n["bridge"]), 0.030 * u * (0.8 + 0.2 * w)), 0.050 * u)
        self.nostrils = both(ellipsoid(tip + v3(0.0225 * w, 0.020, -0.033 * hh) * u, v3(0.0105 * w, 0.0175, 0.0100) * u, (-18, 0, 18)))
        return out

    def ear_shape(self):
        """The left ear: a plate with a rolled rim, an inner fold, a hollow, a flap in front of it and a soft lobe."""
        s, u, hc = self.spec, self.u, self.hc
        e = 0.118 * u * self.t["ear"] * s.get("ears", 1.0)
        z = hc[2] - 0.085 * u
        y = 0.035 * u
        q = np.radians(s.get("ear_out", 27))
        n, b = v3(np.cos(q), -np.sin(q), 0), v3(np.sin(q), np.cos(q), 0)
        t = unit(v3(0, 0.17, 1) - n * (v3(0, 0.17, 1) @ n))
        b = np.cross(t, n)
        o = v3(self.side(y, z) - 0.006 * u, y, z)
        R = np.stack([n, b, t], 1).astype(F32)
        at = lambda bb, tt, nn=0.0: o + (b * bb + t * tt + n * nn) * e
        blob = lambda c, r: ellipsoid(at(*c), v3(*r) * e, R)
        plate = blob((0.24, 0.10, 0.03), (0.095, 0.48, 0.86)).cut(blob((0.24, 0.16, 0.17), (0.14, 0.38, 0.70)), 0.07 * e)
        def fold(path, r, n):
            path = spline(np.array(path, float), n)
            return tube([at(*p) for p in path], np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(r)), r) * e, 0.02 * e)
        ear = plate.join(fold([(-0.20, 0.12, 0.10), (-0.22, 0.50, 0.12), (-0.02, 0.86, 0.12), (0.30, 0.98, 0.13), (0.62, 0.80, 0.15), (0.74, 0.40, 0.17), (0.68, -0.04, 0.17), (0.50, -0.42, 0.15), (0.30, -0.70, 0.12)],
                              [0.10, 0.125, 0.14, 0.15, 0.15, 0.14, 0.125, 0.115, 0.12], 26), 0.09 * e)
        ear = ear.join(fold([(0.32, -0.46, 0.12), (0.44, -0.12, 0.13), (0.42, 0.20, 0.13), (0.28, 0.50, 0.12), (0.14, 0.66, 0.10)], [0.09, 0.085, 0.08, 0.075, 0.05], 14), 0.09 * e)
        ear = ear.join(blob((0.10, -0.80, 0.08), (0.12, 0.25, 0.24)), 0.12 * e)                                  # lobe
        ear = ear.cut(blob((0.10, -0.10, 0.20), (0.20, 0.24, 0.32)), 0.06 * e)                                   # hollow
        ear = ear.join(blob((-0.13, -0.16, 0.12), (0.10, 0.11, 0.15)), 0.07 * e)                                 # flap
        self.ear_at, self.ear_size = o, e
        return ear

    def lip_shape(self, h):
        """Two soft rolls above and below the slit: the upper one with a small dip in the middle."""
        s, u = self.spec, self.u
        full = s.get("lips", self.t["lips"])
        w = self.mouth["w"]
        r = self.mouth["s"] / 0.62
        x = np.linspace(-1.0, 1.0, 13)
        out = []
        for up in (True, False):
            if up:
                size = 0.0185 * full * (1 - np.abs(x) ** 2.4) ** 0.7 * (1 - 0.20 * np.exp(-(x / 0.16) ** 2) + 0.10 * np.exp(-((np.abs(x) - 0.34) / 0.16) ** 2)) + 0.005
                dz, fwd = 0.0135 * r / u, 0.000
            else:
                size = 0.0235 * full * (1 - np.abs(x) ** 2.2) ** 0.8 + 0.005
                dz, fwd = -0.0145 * r / u, 0.004
            pts = []
            for xi, si in zip(x, size):
                z = self.mouth_z + (dz * (1 - 0.60 * xi * xi) + (0.35 if up else -0.35) * si) * u
                pts.append(v3(xi * w * 1.02, self.front(xi * w * 1.02, z, h) + (0.30 * si + fwd) * u, z))
            out.append(tube(pts, size * u, 0.006 * u))
        return out[0].join(out[1])

    def lines(self, h):
        """Folds beside the mouth, on the forehead and at the outer corners of the eyes."""
        k, u = self.spec.get("wrinkles", {"old": 1.0, "man": 0.40}.get(self.sort, 0.0)), self.u
        if not k:
            return []
        on = lambda x, z, out=0.0: v3(x * u, self.front(x * u, self.hc[2] + z * u, h) - out * u, self.hc[2] + z * u)
        zn, zm, w = (self.nose[2] - self.hc[2]) / u, (self.mouth_z - self.hc[2]) / u, self.mouth["w"] / u
        nw = self.nose_w / u
        t = np.linspace(0, 1, 28)
        out = []
        side = np.array([on(nw + 0.034 + (w + 0.064 - nw - 0.034) * a ** 0.75 + 0.012 * np.sin(np.pi * a), zn + 0.012 + (zm + 0.010 - zn - 0.012) * a, 0.004) for a in t])
        for _ in range(12):
            side[1:-1] = 0.5 * side[1:-1] + 0.25 * (side[:-2] + side[2:])
        out.append((both(tube(list(side), 0.0085 * u * k ** 0.5 * np.sin(np.pi * np.clip(0.10 + 0.80 * t, 0, 1)) ** 0.8)), 0.042 * u))
        if k > 0.6:
            for z, half, dip in ((0.146, 0.130, 0.010), (0.180, 0.145, 0.012)):
                x = np.linspace(-half, half, 29)
                out.append((tube([on(a, z + dip * np.cos(a / half * np.pi) * 0.5 + 0.004 * np.sin(a * 40), 0.0035) for a in x], 0.0066 * u * k * (1 - 0.75 * np.abs(x / half) ** 3)), 0.026 * u))
            x0, z0, R = self.eye_x / u, (self.eye_z - self.hc[2]) / u, self.eye_r / u
            for a, ln in ((14, 0.052), (-6, 0.058), (-26, 0.048)):
                q = np.radians(a)
                out.append((both(tube([on(x0 + (1.32 * R + ln * b) * np.cos(q), z0 + (1.32 * R + ln * b) * np.sin(q), 0.0025) for b in np.linspace(0, 1, 5)], 0.0050 * u * k * np.array([0.6, 1, 1, 0.8, 0.3]), 0.008 * u)), 0.022 * u))
        return out

    def body_shape(self):
        s, u, hc = self.spec, self.u, self.hc
        self.head = h = self.head_shape()
        self.place_eyes()
        h = h.join(self.mound(), 0.050 * u)
        self.nose_solid = self.nose_shape(h)
        h = h.join(self.nose_solid, 0.036 * u).cut(self.nostrils, 0.009 * u)
        ym = self.front(0, self.mouth_z, h)
        w = s.get("mouth_width", self.t["mouth"][1]) * u
        self.mouth = dict(c=(0.0, ym + 0.006 * u, self.mouth_z), w=w, s=1.20 * u, drop=0.58, jaw=0.24, end=1.0, soft=1.4)
        self.mouth["bend"] = float(np.clip((self.front(1.2 * w, self.mouth_z, h) - self.front(0.85 * w, self.mouth_z, h)) / (0.35 * w), 0, 1.5))      # how steeply the face goes back at the corners
        h = h.cut(ellipsoid(v3(0, ym - 0.018 * u, self.mouth_z - 0.076 * u), v3(0.075, 0.022, 0.016) * u), 0.045 * u)      # the dent above the chin
        h = h.join(self.lip_shape(h), 0.016 * u)
        for line, r in self.lines(h):
            h = h.cut(line, r)
        if s.get("ears", 1.0):
            h = h.join(both(self.ear_shape()), 0.022 * u)
        self.skull = h
        nr = self.t["neck_r"] * u * (1 + 0.5 * self.fat)
        self.neck_r = nr
        b = round_cone(hc + v3(0, 0.055, -0.28) * u, v3(0, 0.035 * u, self.neck - 0.10 * u), nr, nr * 1.08)
        return h.join(b, 0.07 * u).join(self.trunk(), 0.08 * u)

    def ear_lines(self):
        """Closer grid lines where the ears are."""
        if not self.spec.get("ears", 1.0):
            return ()
        x, y, _ = self.ear_at
        e = self.ear_size
        return [(0, x + 0.30 * e, 0.40 * e, 2.2), (0, -x - 0.30 * e, 0.40 * e, 2.2), (1, y + 0.25 * e, 0.60 * e, 2.2)]

    # ------------------------------------------------------------ skin
    def body(self, mat, voxel=None):
        u, hc = self.u, self.hc
        solid = self.body_shape()
        self.outside = solid
        c = C(self.spec.get("skin", "#a86f45"))
        lum = float(c @ v3(0.3, 0.6, 0.1))
        k = self.spec.get("skin_calm", 0.08 + 0.20 * float(np.clip(1 - lum / 0.42, 0, 1)))
        self.skin = c * (1 - k) + lum * v3(1.10, 0.98, 0.90) * k
        seam = self.neck - 0.26 * u                                       # hidden by everything one can wear
        low = keep_below(solid, (0, 0, seam + 0.030 * u), (0, 0, 1))
        V, Q = polygonize(limit(low, hi=(9, 9, seam + 0.030 * u)), 0.024 * u)
        V, Q = _open(V, Q, V[:, 2] < seam + 0.024 * u)
        self.solid("trunk", V, Q, mat, self.body_weights(V), colour=self.skin)
        top = keep_below(solid, (0, 0, seam), (0, 0, -1))
        V, Q = polygonize(limit(top, lo=(-9, -9, seam)).cut(self.mouth_cut(), 0.012 * u).cut(self.opening(), 0.020 * u), voxel or 0.0170 * u, focus=(hc + v3(0, -0.36, -0.12) * u, v3(0.31, 0.20, 0.25) * u, 3.6, self.ear_lines()))
        V, Q = crumbs(V, Q)
        V, Q = _open(V, Q, V[:, 2] > seam + 0.004 * u)
        inside = -self.mouth_cut()(V)
        lining = smoothstep(-0.0045, -0.001, inside / u * 0.36)
        skin = smoothstep(0.0015, 0.0065, -solid(V.astype(F32)) / u * 0.36)                       # red from just below the skin on, never on the lips themselves
        lining = lining * skin
        E = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
        for op in (np.maximum,) * 3 + (np.minimum,) * 3:                                           # close little gaps in the red
            new = lining.copy()
            op.at(new, E[:, 0], lining[E[:, 1]])
            op.at(new, E[:, 1], lining[E[:, 0]])
            lining = new
        rim = skin.copy()
        np.minimum.at(rim, E[:, 0], skin[E[:, 1]])
        np.minimum.at(rim, E[:, 1], skin[E[:, 0]])
        self.lining = lining * rim
        self.lips = self.lip_mask(V, inside)
        self.V_rest, self.Q = V, Q
        shapes = self.shapes(V)
        materials.mouth_inside(mat)
        colour, weights, zones = self.paint(V), self.body_weights(V), self.zones(V)
        shut = (shapes["press"] - V) * self.spec.get("lips_shut", 1.22)                            # modelled a little open, resting closed
        V = (V + shut).astype(F32)
        o = self.solid("body", V, Q, mat, weights, colour=colour, attrs={k: (lambda P, a=a: a) for k, a in zones.items()})
        face.add_shapes(o, {k: v + shut for k, v in shapes.items()})
        self.V, self.V_rest, self.body_obj = V, V, o
        self.inside_mouth()
        return o

    def lip_mask(self, V, inside):
        """1 on the red of the lips: a clean edge, a bow in the middle above, pointed at the corners."""
        u, w = self.u, self.mouth["w"]
        full = self.spec.get("lips", self.t["lips"])
        x = np.clip(np.abs(V[:, 0]) / (w * 1.0), 0, 1)
        up = (0.030 * full + 0.004) * (1 - x ** 1.7) ** 0.75 * (1 - 0.26 * np.exp(-(x / 0.15) ** 2) + 0.12 * np.exp(-((x - 0.34) / 0.17) ** 2))
        lo = (0.038 * full + 0.004) * (1 - x ** 2.0) ** 0.80
        h = np.where(V[:, 2] > self.mouth_z, up, lo) * u
        return smoothstep(h + 0.0045 * u, h - 0.0045 * u, -inside) * (np.abs(V[:, 0]) < w * 1.02) * (V[:, 1] < self.mouth["c"][1] + 0.12 * u)

    def shapes(self, V):
        out = _mouth(V, self.mouth, self.u, self.outside)
        size = np.array(self.eye_stretch) * self.eye_r
        for k in (1, -1):                                                 # a smile lifts the cheek up to the eye: the skin may slide over the lids but never sink into them
            c = self.eye * v3(k, 1, 1)
            r0 = np.linalg.norm((V - c) / size, axis=1)
            near = np.nonzero(r0 < 2.2)[0]
            for S in out.values():
                q = (S[near] - c) / size
                r = np.linalg.norm(q, axis=1)
                want = np.minimum(r0[near], 1.150)
                S[near] = (c + q * np.maximum(1.0, want / np.maximum(r, 1e-6))[:, None] * size).astype(S.dtype)
        return out

    def spot(self, V, c, r, flat=1.4):
        """A soft round patch on both sides of the face."""
        r = np.broadcast_to(np.asarray(r, float), (2,)) * self.u
        c = np.asarray(c, float)
        return np.exp(-(((np.abs(V[:, 0]) - c[0]) / r[0]) ** 2 + ((V[:, 1] - c[1]) / (flat * r.max())) ** 2 + ((V[:, 2] - c[2]) / r[1]) ** 2))

    def on_face(self, x, z):
        x, z = x * self.u, self.hc[2] + z * self.u
        return v3(x, self.front(x, z, self.outside), z)

    def paint(self, V):
        """Skin is never one colour: red where blood is near (cheeks, nose, ears, chin, lids), golden on the forehead, cooler round the jaw."""
        s, u, hc = self.spec, self.u, self.hc
        skin = self.skin
        lum = float(skin @ v3(0.3, 0.6, 0.1))
        red = flush(skin)
        gold = np.clip(skin * v3(1.10, 1.04, 0.86), 0, 1)
        cool = np.clip(skin * v3(0.86, 0.88, 0.94), 0, 1)
        mix = lambda a, b, k: a * (1 - k[:, None]) + b * k[:, None]
        r, cx, cy, cz = self.t["cheek"]
        out = np.tile(skin, (len(V), 1)).astype(float)
        out = mix(out, gold, 0.55 * self.spot(V, self.on_face(0.10, 0.20), (0.24, 0.13), 2.0))
        out = mix(out, cool, 0.35 * smoothstep(-0.30, -0.46, (V[:, 2] - hc[2]) / u) * (V[:, 2] > hc[2] - 0.62 * u))
        blush = s.get("blush", 0.33 if self.sort in ("child", "girl") else (0.32 if self.female else 0.20)) * float(np.clip(0.50 + 1.4 * lum, 0, 1))
        out = mix(out, red, blush * self.spot(V, self.on_face(cx + 0.030, cz - 0.010), (0.100, 0.072)))
        out = mix(out, red, 0.42 * self.spot(V, self.nose + v3(0, 0, -0.004) * u, (0.052, 0.042)))
        out = mix(out, red, 0.22 * self.spot(V, self.on_face(0.0, self.t["chin"][4] - 0.01), (0.070, 0.050)))
        if s.get("ears", 1.0):
            d = np.linalg.norm(np.concatenate([np.abs(V[:, :1]), V[:, 1:]], 1) - self.ear_at, axis=1) / self.ear_size
            out = mix(out, red, 0.55 * smoothstep(1.25, 0.55, d) * smoothstep(self.ear_at[0] - 0.02 * u, self.ear_at[0] + 0.02 * u, np.abs(V[:, 0])))
        q = np.linalg.norm(self.eye_space(np.concatenate([np.abs(V[:, :1]), V[:, 1:]], 1).astype(F32)), axis=1)
        out = mix(out, red, 0.15 * smoothstep(1.75, 1.20, q) * (V[:, 1] < self.eye[1] + 0.05 * u))                    # thin skin round the eye
        out = mix(out, red * 0.42, 0.85 * smoothstep(1.135, 1.075, q))                                              # the edge that lies on the eyeball
        out = mix(out, skin * 0.16, smoothstep(0.0015 * u, -0.004 * u, self.nostrils(V.astype(F32)) - 0.002 * u))
        lip = C(s["lip_colour"]) if "lip_colour" in s else np.clip(skin * v3(0.98, 0.47, 0.46) + v3(0.045 + 0.05 * lum, 0.0, 0.006), 0, 1)
        out = mix(out, lip, self.lips * s.get("lip_tint", 0.85 if self.female and self.grown else (0.60 if self.female else 0.42)))
        from . import hairdo
        hair = C((s.get("hair") or {}).get("colour", "#17100c"))
        out = mix(out, hair * 0.55 + skin * 0.10, 0.90 * hairdo.scalp(self, V))
        return mix(out, C("#5e141c"), self.lining).astype(F32)

    def zones(self, V):
        """Where the skin shader puts freckles, moisture and stubble."""
        s, u, hc = self.spec, self.u, self.hc
        r, cx, cy, cz = self.t["cheek"]
        fr = np.maximum(self.spot(V, self.on_face(cx - 0.02, cz + 0.05), (0.115, 0.070)), self.spot(V, self.nose, (0.075, 0.060))) * s.get("freckles", 0.0)
        wet = np.maximum(self.lips, 0.45 * self.spot(V, self.nose, (0.040, 0.034)))
        beard = np.zeros(len(V))
        if s.get("stubble", 0.55 if self.sort == "man" else 0.0):
            z = (V[:, 2] - hc[2]) / u
            y = (V[:, 1] - hc[1]) / u
            jaw = smoothstep(-0.20, -0.30, z) * smoothstep(-0.62, -0.50, z)
            side = smoothstep(0.10, -0.02, z) * smoothstep(0.22, 0.30, np.abs(V[:, 0]) / u) * smoothstep(-0.62, -0.50, z)
            beard = np.maximum(jaw, side) * smoothstep(0.10, -0.02, y) * (1 - self.lips) * s.get("stubble", 0.55)
            beard = beard * (1 - self.spot(V, self.on_face(cx - 0.02, cz + 0.02), (0.13, 0.09)))
        return dict(freckle=fr, wet=wet, beard=beard)

    # ------------------------------------------------------------ hands and arms
    def finger_shapes(self, r=0.103):
        """Soft, rather short fingers: a little thicker at the root and at the joint, round at the tip."""
        out = []
        hs = self.hs
        for tag, b, d1, d2, ln in self.fingers():
            ln = ln * (0.96 if tag == "th" else 0.93)
            if tag == "ix":
                b = b + self.across * hs * 0.030
            many = [(b, ln)] if tag != "fg" else [(b, ln), (b - self.across * hs * 0.188 - self.fo_dir * hs * 0.055, ln * 0.84)]
            for i, (p, l) in enumerate(many):
                j, t = p + d1 * l * 0.52, p + d1 * l * 0.52 + d2 * l * 0.42
                q = hs * r * (1.16 if tag == "th" else 1.0 if i == 0 else 0.92) * (0.90 if self.female and self.grown else 1.0)
                s = round_cone(p - d1 * hs * 0.10, j, q * 1.10, q * 0.97).join(round_cone(j, t, q * 0.97, q * 0.88), 0.012 * hs)
                out.append((tag, p, j, t, s))
        return out

    def finger_weights(self, V):
        parts, hs = self.finger_shapes(), self.hs
        D = np.stack([p[4](V.astype(F32)) for p in parts], 1)
        near, close = D.argmin(1), D.min(1)
        for i, (tag, p, j, t, _) in enumerate(parts):
            d = unit(j - p)
            mine = (near == i) * smoothstep(hs * 0.13, hs * 0.045, close)
            yield tag, mine * smoothstep(-0.03 * hs, 0.08 * hs, (V - p) @ d), mine * smoothstep(-0.05 * hs, 0.05 * hs, (V - j) @ unit(unit(t - j) + d))

    def nails(self):
        """(centre, frame, half sizes) of every nail."""
        out = []
        for tag, p, j, t, _ in self.finger_shapes():
            d = unit(t - j)
            back = unit(-self.palm + (self.across if tag == "th" else 0) * 0.9)
            back = unit(back - d * (back @ d))
            q = 0.092 * self.hs
            out.append((t + d * q * 0.20 + back * q * 0.76, np.stack([np.cross(back, d), d, back], 1).astype(F32), v3(0.52, 0.62, 0.20) * q))
        return out

    def hand_shape(self):
        d, n, a, W, hs = self.fo_dir, self.palm, self.across, self.wrist, self.hs
        R = np.stack([a, d, n], 1).astype(F32)
        s = ellipsoid(W + d * hs * 0.29, v3(0.268, 0.280, 0.140) * hs, R)
        s = s.join(ellipsoid(W + d * hs * 0.20 + a * hs * 0.150 + n * hs * 0.055, v3(0.125, 0.190, 0.115) * hs, R), 0.07 * hs)                 # ball of the thumb
        s = s.join(round_cone(W - d * hs * 0.14, W + d * hs * 0.12, self.ra * 0.66, hs * 0.165), 0.09 * hs)
        for tag, p, j, t, f in self.finger_shapes():
            s = s.join(f, (0.060 if tag == "th" else 0.032) * hs)
        return s.cut(ellipsoid(W + d * hs * 0.34 + n * hs * 0.215, v3(0.15, 0.19, 0.10) * hs, R), 0.06 * hs)                                   # hollow of the hand

    def arm_shape(self):
        S, E, W, r = self.shoulder, self.elbow, self.wrist, self.ra
        t = np.linspace(0, 2, 13)                                         # one even sweep, softly bent at the elbow, a little fuller below it
        P = np.stack([np.interp(t, [0, 1, 2], [S[i], E[i], W[i]]) for i in range(3)], -1)
        P[1:-1] = 0.5 * P[1:-1] + 0.25 * (P[:-2] + P[2:])
        P[1:-1] = 0.5 * P[1:-1] + 0.25 * (P[:-2] + P[2:])
        slim = 0.95 if self.female else 1.0
        return tube(list(P), r * np.interp(t, [0, 0.35, 1.0, 1.3, 1.65, 2.0], [1.0, 0.93 * slim, 0.79 * slim, 0.80 * slim, 0.70, 0.62]))

    def arms(self, mat, colour=None):
        """Bare arms with hands. Under sleeves they are a little thinner, so nothing pokes through when they bend."""
        u, hs, W = self.u, self.hs, self.wrist
        s = self.arm_shape().join(self.hand_shape(), 0.03 * u)
        nails = [ellipsoid(c, r, R) for c, R, r in self.nails()]
        for n in nails:
            s = s.join(n, 0.004 * hs)
        c = W + self.fo_dir * hs * 0.45
        V, Q = polygonize(s, 0.0185 * u, focus=(c, v3(0.42, 0.42, 0.55) * hs, 2.4))
        w = self.arm_weights(V)
        sleeve = self.spec.get("_sleeve", 0.0)
        if sleeve:
            N = fur.vertex_normals(V, fur.triangulate(Q))
            q = np.where((V - self.elbow) @ self.fo_dir < 0, _part(V, self.shoulder, self.elbow), 1 + _part(V, self.elbow, W))
            V = V - N * (0.16 * self.ra * smoothstep(sleeve - 0.06, sleeve - 0.20, q))[:, None]
        skin = self.skin if colour is None else C(colour)
        red = flush(skin)
        x = (V - W) @ self.fo_dir / hs
        k = 0.30 * smoothstep(0.45, 0.95, x) + 0.20 * np.exp(-(((V - self.elbow) @ self.fo_dir / (0.10 * u)) ** 2))
        for tag, p, j, t, _ in self.finger_shapes():                       # knuckles
            for at, r in ((p, 0.10), (j, 0.08)):
                k = np.maximum(k, 0.34 * np.exp(-(np.linalg.norm(V - at + self.palm * hs * 0.09, axis=1) / (r * hs)) ** 2))
        col = skin * (1 - k[:, None]) + red * k[:, None]
        out = np.max([smoothstep(0.004 * hs, -0.006 * hs, n(V.astype(F32))) * ((V - c0) @ R[:, 2] > -0.10 * r[2]) for n, (c0, R, r) in zip(nails, self.nails())], 0)[:, None]
        col = col * (1 - out) + np.clip(skin * v3(1.05, 0.88, 0.86) + v3(0.10, 0.055, 0.055), 0, 1) * out
        for side in "LR":
            self.solid("arm", V.astype(F32), Q, mat, w, colour=col, side=side, attrs=dict(wet=lambda P: out[:, 0] * 0.8))

    # ------------------------------------------------------------ teeth and tongue
    def inside_mouth(self):
        """Upper teeth that show in a laugh: they come down a little when the jaw drops, follow the curve of the smile, and gums stand above them. Shut lips hide them."""
        m, u = self.mouth, self.u
        (x0, y, z), w = m["c"], m["w"]
        a, b, t, top = 0.93 * w, 0.105 * u, 0.011 * u, 0.122 * u           # half as wide as the mouth, how far back they run, half as thick, how high the gums reach
        yc = y + 0.007 * u + b

        def fn(P):
            q = np.sqrt((P[:, 0] / a) ** 2 + ((P[:, 1] - yc) / b) ** 2)
            ring = np.abs(q - 1) * min(a, b) * np.interp(np.abs(P[:, 0]) / a, [0, 1], [b / min(a, b), a / min(a, b)]) - t
            d = np.stack([ring, np.abs(P[:, 2] - z - 0.5 * top - 0.002 * u) - 0.5 * top, P[:, 1] - yc], -1) + 0.0055 * u
            return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - 0.0055 * u
        V, Q = polygonize(Shape(fn, v3(-a - t, yc - b - t, z + 0.001 * u), v3(a + t, yc, z + top + 0.003 * u)), 0.0030 * u)
        V = V.astype(float)
        turn = np.arctan2(V[:, 0] / a, (yc - V[:, 1]) / b)                 # along the row: 0 in the middle
        way = np.linspace(-np.pi / 2, np.pi / 2, 181)
        run = np.concatenate([[0], np.cumsum(np.hypot(a * np.diff(np.sin(way)), b * np.diff(np.cos(way))))])
        run -= run[90]
        at = np.interp(turn, way, run) / u
        size = np.array([0.050, 0.041, 0.043, 0.040, 0.044, 0.046]) * (1.0 if self.grown else 1.06)
        edge = np.concatenate([[0], np.cumsum(size)])
        k = np.clip(np.searchsorted(edge, np.abs(at)) - 1, 0, len(size) - 1)
        gap = np.minimum(np.abs(at) - edge[k], np.abs(edge[k + 1] - np.abs(at)))      # how far from the next tooth
        low = smoothstep(0.040 * u, 0.0, V[:, 2] - z)
        gum = 0.050 * u - 0.012 * u * np.exp(-(gap / 0.010) ** 2)          # the gums come down between two teeth
        pink = smoothstep(-0.003 * u, 0.003 * u, V[:, 2] - z - gum)
        groove = np.exp(-(gap / 0.0030) ** 2) * (1 - pink)
        out = np.stack([np.sin(turn) / a, -np.cos(turn) / b, 0 * turn], -1)
        out /= np.linalg.norm(out, axis=1)[:, None]
        front = (V[:, 0] / a) ** 2 + ((V[:, 1] - yc) / b) ** 2 > 1
        V -= out * (0.0032 * u * groove * front + 0.0030 * u * pink * front * -1.0)[:, None]
        V[:, 2] += low * u * (0.0050 * np.exp(-(gap / 0.0055) ** 2) + np.array([0.0, 0.0035, -0.001, 0.003, 0.004, 0.006])[k])
        # behind the skin everywhere, also a little lower than at rest
        skin = np.max([self.fronts(V[:, 0], np.clip(V[:, 2] - d * u, z - 0.05 * u, None), self.outside) for d in (0.0, 0.012)], axis=0)
        arc = yc - (b + t) * np.sqrt(np.clip(1 - (V[:, 0] / (a + t)) ** 2, 0, 1))
        V[:, 1] += np.clip(skin + 0.020 * u - arc, 0, 0.09 * u)
        white = C(self.spec.get("teeth", "#f7f0e0"))[None] * (1 - 0.10 * smoothstep(0.02, 0.17, np.abs(at)))[:, None] * (1 - 0.34 * groove[:, None] * v3(0.8, 1.0, 1.2))
        col = np.clip(white * (1 - pink[:, None]) + C("#b8505a") * pink[:, None], 0, 1)
        mat = materials.painted("PeopleTeeth", rough=0.24, coat=0.5, sss=0.18)
        o = self.solid("teeth", V.astype(F32), Q, mat, bone="head", colour=col.astype(F32))
        up = V * [1, 1, 0] + [0, 0, z + 0.024 * u]
        down = dict(smile=(0.86, 0), open=(0.45, 0.050), wide_open=(0.45, 0.062), stretch=(1.0, 0), frown=(1.0, 0), ooh=(0.45, 0))
        face.add_shapes(o, {n: V + (v - up) * [0, 0.8, down.get(n, (0.45, 0))[0]] - [0, 0, down.get(n, (0, 0))[1] * u] for n, v in self.shapes(up).items()})
        r = m["s"] / 0.62
        lower = z - 0.033 * u                                              # a round face slopes back below the mouth: the tongue must not come out through the chin
        yt = max(y + 0.062 * r, max(self.front(c * w, lower, self.outside) for c in (0.0, 0.3, 0.55)) + 0.064 * r)
        V, Q = polygonize(ellipsoid((0, yt, z - 0.0085 * r), (w * 0.66, 0.056 * r, 0.0085 * r)), 0.0026 * r)
        o = self.solid("tongue", V, Q, materials.wet("Tongue", hex_lin("#d8606a"), 0.42, bump=0.02, bump_scale=160, coat=0.2), bone="head")
        off = np.array([0, 0, 0.012 * r])
        face.add_shapes(o, {n: V + 0.80 * (v + off - V) for n, v in self.shapes(V - off).items()})   # the tongue lies behind the lower lip and does not hang out

    # ------------------------------------------------------------ eyes, lashes, brows
    def eyes(self, skin_mat, iris_r=0.665, **_):
        s, u, R = self.spec, self.u, self.eye_r
        iris = s.get("eyes", "#40220f")
        c = C(iris)
        inner = s.get("eyes_inner") or "#" + "".join(f"{int(255 * min(1, v)):02x}" for v in (np.clip(c * 2.2 + 0.012, 0, 1) ** (1 / 2.2)))
        em = eye_material(f"{self.name}_eye", iris, inner, iris_r)
        lid = np.clip(self.skin * v3(1.0, 0.90, 0.88), 0, 1)
        edge = np.clip(self.skin * v3(0.30, 0.20, 0.18), 0, 1) if not self.female else np.clip(self.skin * v3(0.12, 0.08, 0.08), 0, 1)
        keep = face.lid_mesh
        face.lid_mesh = lambda up=True: keep(up, nu=72, nv=26, inner=LID["inner"], outer=LID["outer"])
        try:
            face.build_eyes(self.name, self.coll, self.arm, "head", self.eye, R, self.eye_stretch, (em, materials.cornea(), skin_mat), lid / 0.55, None, 0.0, 0.0, self.rng,
                            cant=self.cant, splay=self.splay, iris_r=iris_r, lid_hairs=0, rim=edge, bulge=0.030)
        finally:
            face.lid_mesh = keep
        self.lash_line()
        return self.eye

    def lash_line(self):
        """A dark line of lashes on the edge of the upper lid; girls and women get single lashes that sweep outwards."""
        m = materials.plain("Lashes", (0.010, 0.007, 0.006), 0.55)
        many = self.spec.get("lashes", self.female)
        for side, k in (("L", 1), ("R", -1)):
            V, Q, n = [], [], 0

            def add(pts, r, sides=8):
                nonlocal n
                Vi, Qi = core.sweep(pts, r, sides)
                V.append(Vi), Q.append(np.concatenate([Qi[0], np.concatenate([Qi[1], Qi[1][:, 2:]], 1)]) + n)
                n += len(Vi)
            a = np.radians(np.linspace(9, 171, 40))                       # 0: outer corner, 180: at the nose
            out = 1 - np.linspace(0, 1, 40)
            c, sn = np.cos(a) * k, np.sin(a)
            r = (0.012 + (0.026 if many else 0.012) * out) * np.sin(np.linspace(0.12, np.pi - 0.25, 40)) ** 0.6
            add(np.stack([c, -sn, 0 * a + 0.004], -1) * 1.082, r)
            if many:
                for t in np.linspace(0.02, 0.80, 21) ** 1.15:
                    q = np.radians(9 + 162 * t)
                    w = 1 - t
                    p0 = v3(np.cos(q) * k, -np.sin(q), 0.0) * 1.080
                    d = unit(v3(np.cos(q) * k * (1.2 + 0.9 * w), -np.sin(q) * 1.0, 0.10))
                    ln = (0.10 + 0.19 * w ** 1.3) * (1.0 if self.grown else 0.85) * self.rng.uniform(0.85, 1.1)
                    f = np.linspace(0, 1, 8)[:, None]
                    add(p0 + d * f * ln + v3(0.10 * k * w, 0, 1) * f ** 1.9 * ln * 0.62, 0.0135 * (1 - 0.90 * f[:, 0] ** 1.3), 5)
            o = core.mesh_object(f"{self.name}_lash.{side}", np.concatenate(V), np.concatenate(Q).astype(np.int32), self.coll, [m])
            o.parent = self.coll.objects[f"{self.name}_lidU.{side}"]

    def brows(self, fur_mat, skin_mat, colour):
        """Groomed brows: single hairs in the shape of a brow, up at the nose, outwards at the arch, down at the tail. A flat dark patch below closes the gaps."""
        s, u, rng = self.spec, self.u, self.rng
        b = dict(size=1.0, thick=1.0, height=0.0, arch=1.0, tilt=0.0) | s.get("brows", {})
        t = self.t["brow"]
        L, H = t["half"] * b["size"] * u, t["thick"] * b["thick"] * u
        x0, z0 = self.eye_x * 1.03, self.eye_z + (t["z"] + b["height"]) * u
        mid = v3(x0, self.front(x0, z0, self.outside), z0)
        self.brow = mid
        line = lambda k: z0 + (t["arch"] * b["arch"] * u) * (1 - ((k - 0.18) / 1.05) ** 2) - t["arch"] * u * 0.8 + np.sin(np.radians(b["tilt"])) * k * L      # k: -1 at the nose, +1 at the temple
        tall = lambda k: H * np.interp(k, [-1.0, -0.86, -0.4, 0.25, 0.75, 1.0], [0.55, 0.95, 1.05, 0.80, 0.45, 0.14])
        n = int(1150 * b["size"] * (0.65 + 0.35 * b["thick"]))
        k = rng.uniform(-1, 1, n)
        v = np.clip(rng.normal(0, 0.42, n), -1, 1)
        x, z = x0 + k * L, line(k) + v * tall(k)
        y = self.fronts(x, z, self.outside)
        P0 = np.stack([x, y - 0.0005 * u, z], -1).astype(F32)
        N = -unit(np.stack([np.zeros(n), np.ones(n), np.zeros(n)], -1) * 1.0 + np.stack([-(x / (0.45 * u)) * 0.8, 0 * x, -0.25 + 0 * x], -1))
        up = np.interp(k, [-1, -0.7, -0.2, 0.5, 1.0], [1.5, 0.95, 0.42, 0.02, -0.42]) - 0.35 * v
        flow = unit(np.stack([np.interp(k, [-1, -0.6, 0, 1], [0.35, 0.9, 1, 1]), 0.10 * np.ones(n), up], -1))
        ln = (0.030 + 0.014 * min(b["thick"] * t["thick"] / 0.024, 1.4)) * u * np.interp(k, [-1, -0.5, 0.6, 1], [0.85, 1.05, 1.0, 0.7]) * rng.uniform(0.75, 1.15, n)
        S = fur.grow(P0, N.astype(F32), ln.astype(F32), flow.astype(F32), rng, segs=5, lift=0.20, wave=0.05, wave_scale=9 / u, frizz=0.05, clumps=((9, 0.45, 1.3),), strays=0.02)
        col = np.asarray(colour, F32) * rng.uniform(0.75, 1.2, (n, 1)).astype(F32)
        # the patch below
        kk = np.linspace(-0.97, 0.97, 40)
        up_, lo_ = line(kk) + tall(kk) * 0.52, line(kk) - tall(kk) * 0.42
        rows = 7
        g = np.linspace(0, 1, rows)
        X = np.repeat((x0 + kk * L)[:, None], rows, 1)
        Z = lo_[:, None] * (1 - g) + up_[:, None] * g
        Y = self.fronts(X, Z, self.outside)
        edge = np.sin(np.clip(g, 0.0, 1.0) * np.pi)[None] * np.sin((kk + 1) / 2 * np.pi)[:, None]
        PV = np.stack([X, Y + (0.0030 - 0.0060 * edge) * u, Z], -1).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(39), np.arange(rows - 1), indexing="ij")
        q = lambda a, c: (a * rows + c).ravel()
        PQ = np.stack([q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)], -1).astype(np.int32)
        tone = np.clip(self.skin * 0.35 + np.asarray(colour, F32) * 0.65, 0, 1)
        for side, m in (("L", 1), ("R", -1)):
            f = v3(m, 1, 1)
            o = core.mesh_object(f"{self.name}_brow.{side}", (PV - mid) * f, PQ if m > 0 else PQ[:, ::-1].copy(), self.coll, [skin_mat])
            core.set_attr(o.data, "skin", core.rgba(np.tile(tone, (len(PV), 1))), "FLOAT_COLOR")
            o.location = mid * f
            core.bpy.context.view_layer.update()
            core.bone_parent(o, self.arm, "head")
            h = fur.curves_object(f"{self.name}_brow_fur.{side}", ((S - mid) * f).astype(F32), self.coll, fur_mat, 0.0017 * u, r_tip=0.25, colour=col)
            h.parent = o

    PRESS = ("goggles", "goggle_glass", "strap", "topi", "cap", "strawhat", "beanie", "nightcap", "nightcap_brim", "crown", "band", "cups", "helmet")

    def mesh(self, tag, shape, *a, **k):
        if tag in self.PRESS:
            self.presses.append(shape.grow(0.006 * self.u))
        return super().mesh(tag, shape, *a, **k)

    def info(self):
        return super().info() | dict(lid_open=54 if self.sort in ("child", "girl") else 50, lid_low=26, brow_fit=True, brow_lift=round(0.004 * self.u, 4), brow_range=round(0.068 * self.u, 4))


def _part(V, a, b):
    d = b - a
    return np.clip((V - a) @ d / (d @ d), 0, 1)


def _open(V, Q, keep):
    """Drop the lid of a cut solid: only faces whose corners are all kept stay."""
    Q = Q[keep[Q].all(1)]
    used = np.unique(Q)
    new = np.zeros(len(V), np.int64)
    new[used] = np.arange(len(used))
    return V[used], new[Q].astype(np.int32)


# ---------------------------------------------------------------- the mouth

def _mouth(V, mouth, u, solid=None):
    """Mouth shapes for people. The jaw opens as for everybody else (face.py); smile, frown and stretch bend the whole line of the lips, not only its corners."""
    out = face.mouth_shapes(V, mouth)
    c, w = np.asarray(mouth["c"], float), mouth["w"]
    d = V - c
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    ax, sg = np.abs(x) / w, np.sign(x)
    deep = np.exp(-(np.clip(y, 0, None) / (0.17 * u)) ** 2)
    off, more = np.clip(ax - 0.80, 0, None) * w, 1 + 1.5 * smoothstep(0.0, 0.11 * u, -z)
    reach = lambda k, least: off / (np.maximum(k * w, least * u) * more)
    arc, wide, mid = np.minimum(ax, 1.25) ** 2 * np.exp(-reach(0.60, 0.058) ** 2), np.minimum(ax, 1.25) * np.exp(-reach(0.85, 0.086) ** 2), np.exp(-(ax / 0.62) ** 2)
    tall = np.where(z > 0, np.exp(-(z / (0.120 * u)) ** 2), np.exp(-(z / (0.092 * u)) ** 2)) * deep
    cheek = np.exp(-(((np.abs(x) - 0.200 * u) / (0.095 * u)) ** 2 + ((z - 0.125 * u) / (0.085 * u)) ** 2)) * np.exp(-(np.clip(y, 0, None) / (0.22 * u)) ** 2)

    skin = None
    if solid is not None:                                                 # the skin slides along the face, and what lies behind it keeps its depth: the end of the mouth must not come out through the cheek
        d0 = solid(V.astype(F32))
        skin = np.where(d0 < 0, smoothstep(0.110 * u, 0.060 * u, -d0), smoothstep(0.012 * u, 0.004 * u, d0))

    def put(name, dx, dy, dz, slide=False):
        D_ = np.stack([np.broadcast_to(a, x.shape) for a in (dx, dy, dz)], -1)
        S = V + D_
        if slide and skin is not None:
            k = np.nonzero((np.abs(D_).max(1) > 2e-4 * u) & (skin > 0))[0]
            base = solid(V[k].astype(F32))
            for _ in range(3):
                q = S[k].astype(F32)
                S[k] -= gradient(solid, q, 2e-3) * ((solid(q) - base) * skin[k])[:, None]
        out[name] = S.astype(F32)
    put("smile", sg * u * (0.046 * wide * tall + 0.010 * cheek), u * 0.016 * wide * tall, u * (0.076 * arc * tall - 0.012 * mid * tall + 0.030 * cheek), slide=True)
    out["smile"][:, 1] -= (0.024 * u * cheek).astype(F32)                  # and the cheeks grow round
    s = mouth["s"]
    side = np.clip(z / (0.010 * u), -1, 1) * 0.5 + 0.5                    # 0 below the slit, 1 above
    lips = np.exp(-(z / (0.034 * s)) ** 2)
    shut = lips * np.sqrt(np.clip(1 - (ax / 1.04) ** 2, 0, 1)) + (1 - lips) * np.clip(1 - (ax / 1.45) ** 2, 0, 1) ** 2
    near = np.exp(-((x / (w * 1.3)) ** 2 + (z / (s * 0.10)) ** 2 + (y / (s * 0.14)) ** 2))
    put("press", 0.0, 0.0, (s * 0.022 * (1 - side) - s * 0.010 * side) * near * shut)
    put("frown", sg * u * 0.012 * wide * tall, 0.0, u * (-0.066 * arc * tall + 0.016 * mid * tall), slide=True)
    put("stretch", sg * u * 0.058 * wide * tall, u * 0.010 * wide * tall, -u * 0.014 * arc * tall, slide=True)
    return out


# ---------------------------------------------------------------- eyes and skin

def eye_material(name, iris, inner, iris_r=0.665, sclera="#f4eee6"):
    """A living eye: fibres and a dark ring in the iris, light gathering opposite the lamp, a white that is warm at the corners and shaded under the upper lid."""
    m, g = material(name)
    if g is None:
        return m
    p = g.sep(g.coord("Object"))
    r = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", p[0], p[0]), g.math("MULTIPLY", p[2], p[2])))
    ang = g.math("ARCTAN2", p[2], p[0])
    ring = lambda f, s: g.comb(g.math("MULTIPLY", g.math("COSINE", ang), f), g.math("MULTIPLY", g.math("SINE", ang), f), g.math("MULTIPLY", r, s))
    pr = g.math("MULTIPLY", g.attr("pupil", "Fac", "OBJECT"), iris_r)
    t = g.range(r, pr, iris_r)                                               # 0 at the pupil, 1 at the rim
    fibre = g.math("ADD", g.math("MULTIPLY", g.noise(3.0, 4, 0.7, ring(7.0, 1.0)), 0.7), g.math("MULTIPLY", g.noise(2.0, 3, 0.6, ring(2.2, 2.6)), 0.5))
    k = g.math("ADD", g.math("MULTIPLY", t, 0.70), g.math("MULTIPLY", g.math("SUBTRACT", fibre, 0.60), 1.35))
    body = g.mix(g.range(k, 0.0, 0.85), hex_lin(inner), hex_lin(iris))
    glow = g.range(g.math("ADD", g.math("MULTIPLY", p[2], -1.0), g.math("MULTIPLY", p[0], -0.35)), -0.55, 0.50, 0.38, 1.65)      # the lamp stands above: its light lands in the lower half
    body = g.vmath("SCALE", body, scale=glow)
    body = g.mix(g.range(r, iris_r * 0.78, iris_r * 0.985, 0.0, 0.92, smooth=True), body, g.vmath("SCALE", hex_lin(iris), scale=0.10))
    body = g.mix(g.range(r, g.math("ADD", pr, 0.022), g.math("SUBTRACT", pr, 0.006), smooth=True), body, (0.0016, 0.0014, 0.0018))
    white = g.mix(g.range(g.math("ABSOLUTE", p[0]), 0.55, 1.0, 0.0, 0.75, smooth=True), hex_lin(sclera), hex_lin("#dfae9c"))
    white = g.vmath("SCALE", white, scale=g.range(p[2], 0.25, 0.80, 1.0, 0.62, smooth=True))
    on = g.math("MULTIPLY", g.range(r, iris_r + 0.020, iris_r - 0.014, smooth=True), g.math("LESS_THAN", p[1], 0.0))
    g.out(g.node("ShaderNodeBsdfPrincipled", {"Base Color": g.mix(on, white, body), "Roughness": 0.38, "Specular IOR Level": 0.15, "Emission Color": g.mix(on, g.vmath("SCALE", white, scale=0.5), body), "Emission Strength": 0.10}))
    return m


def hair_material(name="PeopleHair", rough=0.45):
    """Hair of people, the same in both engines: dark at the root, a clear shine along the head, a little light through the tips."""
    m, g = material(name)
    if g is None:
        return m
    i = g.node("ShaderNodeHairInfo")
    along = i.outputs["Intercept"]
    col = g.mix(g.range(along, 0.25, 1.0, smooth=True), g.attr("fur"), g.attr("tip"))
    col = g.vmath("SCALE", col, scale=g.math("MULTIPLY", g.range(along, 0.0, 0.50, 0.50, 1.0, smooth=True), g.range(i.outputs["Random"], 0, 1, 0.86, 1.14)))
    shine = g.vmath("ADD", g.vmath("SCALE", col, scale=0.22), (0.021, 0.020, 0.019))
    b = g.node("ShaderNodeAddShader", {0: g.node("ShaderNodeBsdfDiffuse", {"Color": col}), 1: g.node("ShaderNodeBsdfAnisotropic", {"Color": shine, "Roughness": g.range(i.outputs["Random"], 0, 1, rough - 0.05, rough + 0.09)})})
    g.out(g.mixs(0.14, b, g.node("ShaderNodeBsdfTranslucent", {"Color": col})))
    return m


def skin_material(name="HumanSkin", u=0.36):
    """Living skin: colour from the mesh with fine mottling, freckles where 'freckle' says so, stubble under 'beard', pores, an uneven shine
    (matte cheeks, moist lips), blood glowing through thin places and a soft downy edge."""
    m, g = material(name)
    if g is None:
        return m
    k = 0.36 / u
    p = g.vmath("SCALE", g.attr("rest", "Vector"), scale=k)                  # the same grain on every body, big or small, and it stays on the skin when it moves
    big, mid, fine = g.noise(9, 3, 0.6, p), g.noise(46, 3, 0.6, p), g.noise(210, 2, 0.6, p)
    col = g.vmath("SCALE", g.attr("skin"), scale=g.range(big, 0.3, 0.7, 0.94, 1.06))
    col = g.mix(g.range(mid, 0.52, 0.78, 0.0, 0.16), col, g.vmath("MULTIPLY", col, (1.02, 0.72, 0.68)))
    col = g.mix(g.range(mid, 0.46, 0.24, 0.0, 0.10), col, g.vmath("MULTIPLY", col, (1.10, 1.10, 1.04)))
    cell = g.node("ShaderNodeTexVoronoi", {"Scale": 125.0, "Vector": p, "Randomness": 1.0})
    pick = g.sep(cell.outputs["Color"])
    spot = g.math("MULTIPLY", g.range(cell.outputs[0], g.math("ADD", 0.20, g.math("MULTIPLY", pick[1], 0.24)), 0.08, 0.0, 1.0, smooth=True), g.math("GREATER_THAN", g.math("ADD", g.attr("freckle", "Fac"), g.math("MULTIPLY", pick[0], 0.7)), 1.12))
    col = g.mix(g.math("MULTIPLY", spot, 0.62), col, g.vmath("MULTIPLY", col, (0.62, 0.40, 0.30)))
    beard = g.attr("beard", "Fac")
    dots = g.range(g.node("ShaderNodeTexVoronoi", {"Scale": 330.0, "Vector": p}).outputs[0], 0.34, 0.16, smooth=True)
    col = g.mix(g.math("MULTIPLY", beard, g.math("ADD", 0.34, g.math("MULTIPLY", dots, 0.5))), col, g.vmath("ADD", g.vmath("MULTIPLY", col, (0.34, 0.38, 0.44)), (0.004, 0.005, 0.007)))
    wet = g.attr("wet", "Fac")
    rough = g.math("ADD", g.range(big, 0.3, 0.7, 0.55, 0.67), g.math("MULTIPLY", g.math("SUBTRACT", mid, 0.5), 0.22))
    rough = g.mixf(wet, rough, 0.36)
    h = g.math("ADD", g.math("MULTIPLY", fine, 0.45), g.math("ADD", g.math("MULTIPLY", g.node("ShaderNodeTexVoronoi", {"Scale": 170.0, "Vector": p}).outputs[0], 0.55), g.math("MULTIPLY", mid, 0.10)))
    b = g.node("ShaderNodeBsdfPrincipled", {
        "Base Color": col, "Roughness": rough, "Specular IOR Level": 0.29, "Subsurface Weight": 0.55, "Subsurface Scale": 0.050 * u, "Subsurface Radius": (1.0, 0.34, 0.17),
        "Sheen Weight": 0.10, "Sheen Roughness": 0.35, "Sheen Tint": (1.0, 0.86, 0.74), "Normal": g.bump(h, 0.085, 0.0030 * u / 0.36)})
    g.out(b)
    return m


# ---------------------------------------------------------------- putting it together

def person(name, **spec):
    """A human character. See README / CLAUDE.md for the list of choices."""
    from . import hairdo, wardrobe
    f = Person(name, "person", **spec)
    skin = skin_material(f"{name}_skin", f.u)
    hair_mat = hair_material()
    f.skin_mat, f.hair_mat = skin, hair_mat
    outfit = wardrobe.plan(f)
    f.rig(hairdo.bones(f) + wardrobe.skirt_bones(f, outfit) + wardrobe.wear_bones(f))
    f.body(skin)
    f.eyes(skin)
    hair = spec.get("hair") or {}
    hc = C(hair.get("colour", "#17100c"))
    f.brows(hair_mat, skin, C(spec.get("brow_colour", hc)))
    if "--head" in core.argv():                                           # only the face, while one works on it
        f.wind()
        return f
    f.arms(skin)
    f.legs(skin)
    wardrobe.dress(f, outfit)
    f.spec["_hair"] = hairdo.thickness(f)
    wardrobe.extras(f)                                                    # first what is worn on the head: it presses the hair down
    hairdo.style(f)
    f.wind()
    return f
