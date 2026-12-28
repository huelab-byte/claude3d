"""Drive any library character from a film script.

    a = Actor.load("gublu")
    a.bake(frames,
           pose={"root": dict(loc=..., rot=...), "head": dict(rot=(F,3))},
           face=dict(look=(F,2), lids=..., brow=..., smile=..., open=...),
           wind=(F,3))

Conventions (same for every character)
    rot      degrees: (pitch about X, roll about Y, yaw about Z); + pitch leans forward / looks down
    look     (yaw, pitch) degrees; + yaw towards the character's left (+X), + pitch up
    lids     1 = relaxed open, 0 = shut, 1.5 = wide. `lid_lo` below 0 squeezes up into a happy eye
    lid_tilt, brow_tilt   + sad (outer end down), - angry (inner end down)
    brow     -1 low .. +1 high
    Any face channel may be (F,) for both sides or (F,2) for (left, right).
"""
import re
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import library
from .anim import Rig, bake, bake_hide, rot_xyz, to_quat


class Actor:
    def __init__(self, coll, info):
        self.coll, self.info, self.name = coll, info, info["name"]
        self.obj = {re.sub(r"\.\d{3}$", "", o.name.split(self.name + "_", 1)[-1]): o for o in coll.all_objects}  # twins get .001 at the end
        self.arm = self.obj["rig"]
        self.rig = Rig(self.arm)
        self.mouth = [o for o in coll.all_objects if o.type == "MESH" and o.data.shape_keys]
        self._skull = self._paws = None
        self.brow_home = {}
        for s in "LR":
            b = self.obj.get(f"brow.{s}")
            if b:
                self.brow_home[s] = (np.array(b.location), np.array(b.rotation_euler))
        head = info.get("height", 1.0)
        self.brow_range = info.get("brow_range", 0.034 * head)
        self.brow_track = {s: self._forehead(s) for s in self.brow_home}
        self.brow_field = {s: self._field(s) for s in self.brow_home if info.get("brow_fit")}

    @classmethod
    def load(cls, name, scene=None):
        return cls(*library.load(name, scene))

    def _forehead(self, side, n=48):
        """Depth of forehead (or eyeball) under a brow at each height, so raised brows slide over the
        skull instead of floating in front of it. None when a mop of hair covers the forehead."""
        me, h = self.obj["body"].data, self.info.get("height", 1.0)
        home = self.brow_home[side][0]
        bvh = BVHTree.FromPolygons([v.co[:] for v in me.vertices], [p.vertices[:] for p in me.polygons])
        sock = self.obj[f"socket.{side}"]
        c, r = np.array(sock.location), np.array(sock.scale) * 1.13
        z = home[2] + np.linspace(-1.6, 2.0, n) * self.brow_range
        y = np.full(n, np.nan)
        for i in range(n):
            hit = bvh.ray_cast(Vector((home[0], home[1] - h, z[i])), Vector((0, 1, 0)))[0]
            if hit and hit.y - home[1] < 0.16 * h:
                y[i] = hit.y
        if np.isnan(y[n * 2 // 5]):
            return None
        top = np.nonzero(~np.isnan(y))[0].max()
        zc = np.minimum(z, z[top])
        y = np.interp(z, z[~np.isnan(y)], y[~np.isnan(y)])
        q = 1 - ((home[0] - c[0]) / r[0]) ** 2 - ((z - c[2]) / r[2]) ** 2
        lid = np.where(q > 0, c[1] - r[1] * np.sqrt(np.clip(q, 0, None)), 9.0)
        y = np.minimum(y, lid) - self.info.get("brow_lift", 0.022 * h)
        k = np.exp(-0.5 * (np.arange(-6, 7) / 2.6) ** 2)
        pad = np.pad(y, 6, mode="edge")
        return z, np.convolve(pad, k / k.sum(), "valid"), zc

    def _field(self, side, n=44):
        """The face round a brow as a map of depths, and points of the brow itself. A brow that keeps to it (_lay) follows the forehead when it is
        lowered, tilted or knitted. Thin brows on bare skin need that (`brow_fit` in asset.json); bushy ones of animals do without."""
        me, h = self.obj["body"].data, self.info.get("height", 1.0)
        home, r = self.brow_home[side][0], self.brow_range
        P = np.array([v.co[:] for v in self.obj[f"brow.{side}"].data.vertices])[::3] @ rot_xyz(np.degrees(self.brow_home[side][1])[None])[0].T
        half = np.abs(P[:, 0]).max()
        bvh = BVHTree.FromPolygons([v.co[:] for v in me.vertices], [p.vertices[:] for p in me.polygons])
        X, Z = home[0] + np.linspace(-1, 1, n) * (1.15 * half + r), home[2] + np.linspace(-1, 1, n) * (0.5 * half + 1.9 * r)
        D = np.full((n, n), np.nan)
        for i, x in enumerate(X):
            for j, z in enumerate(Z):
                hit = bvh.ray_cast(Vector((x, home[1] - h, z)), Vector((0, 1, 0)))[0]
                if hit and abs(hit.y - home[1]) < 0.30 * h:
                    D[i, j] = hit.y
        for j in range(n):                                                # beyond the edge of the head: as at the edge
            ok = ~np.isnan(D[:, j])
            D[:, j] = np.interp(X, X[ok], D[ok, j]) if ok.any() else np.nan
        ok = ~np.isnan(D[0])
        for i in range(n):
            D[i] = np.interp(Z, Z[ok], D[i, ok])
        sock = self.obj[f"socket.{side}"]                                 # the lids stand out of the face
        c, q = np.array(sock.location), np.array(sock.scale) * 1.12
        k = 1 - ((X[:, None] - c[0]) / q[0]) ** 2 - ((Z[None] - c[2]) / q[2]) ** 2
        D = np.minimum(D, np.where(k > 0, c[1] - q[1] * np.sqrt(np.clip(k, 0, None)), 9.0))
        g = np.exp(-0.5 * (np.arange(-3, 4) / 1.3) ** 2)
        for ax in (0, 1):
            D = np.apply_along_axis(lambda v: np.convolve(np.pad(v, 3, mode="edge"), g / g.sum(), "valid"), ax, D)
        rest = self._depth((X, Z, D), home[0] + P[:, 0], home[2] + P[:, 2]) - (home[1] + P[:, 1])
        return X, Z, D, P, rest

    @staticmethod
    def _depth(field, x, z):
        X, Z, D = field[:3]
        i, j = (np.clip((v - A[0]) / (A[1] - A[0]), 0, len(A) - 1.001) for v, A in ((x, X), (z, Z)))
        a, b = i.astype(int), j.astype(int)
        u, w = i - a, j - b
        return (D[a, b] * (1 - w) + D[a, b + 1] * w) * (1 - u) + (D[a + 1, b] * (1 - w) + D[a + 1, b + 1] * w) * u

    def _lay(self, side, loc, R):
        """Lays a brow on the face where it is now: turned as the skin runs there, and no part of it deeper in the skin than at rest."""
        X, Z, D, P, rest = self.brow_field[side]
        for turn in (True, False):
            V = np.einsum("fij,nj->fni", R @ np.linalg.inv(rot_xyz(np.degrees(self.brow_home[side][1])[None])), P)
            e = self._depth((X, Z, D), loc[:, None, 0] + V[..., 0], loc[:, None, 2] + V[..., 2]) - rest - V[..., 1] - loc[:, None, 1]
            if turn:
                x, z = V[..., 0] - V[..., 0].mean(1, keepdims=True), V[..., 2] - V[..., 2].mean(1, keepdims=True)
                m = e.mean(1)
                xx, zz, xz, xe, ze = ((p * q).sum(1) for p, q in ((x, x), (z, z), (x, z), (x, e), (z, e)))
                det = np.maximum(xx * zz - xz * xz, 1e-6 * xx * xx)
                a, b = np.clip((xe * zz - ze * xz) / det, -0.5, 0.5), np.clip((ze * xx - xe * xz) / det, -0.35, 0.35)
                loc = loc + np.stack([0 * m, m - a * V[..., 0].mean(1) - b * V[..., 2].mean(1), 0 * m], -1)
                R = rot_xyz(np.degrees(np.stack([-b, 0 * a, a], -1))) @ R
            else:
                loc = loc + np.stack([0 * m, np.quantile(e, 0.06, axis=1), 0 * m], -1)
        return loc, R

    # ------------------------------------------------------------ helpers
    @property
    def skull(self):
        """The outside of the head (hands.py), measured when somebody asks for it the first time."""
        if self._skull is None:
            from .hands import Skull
            self._skull = Skull(self)
        return self._skull

    @property
    def paws(self):
        """The shape of both hands (hands.py), measured like the skull."""
        if self._paws is None:
            from .hands import Paw
            self._paws = {s: Paw(self, s) for s in "LR"}
        return self._paws

    @staticmethod
    def _pair(v, F):
        v = np.asarray(v, float)
        if v.ndim == 0:
            return np.full((F, 2), float(v))
        if v.ndim == 1:
            return np.repeat(v[:, None], 2, 1) if len(v) == F else np.tile(v, (F, 1))
        return v

    def world(self, pose, bone, F):
        """World matrices of a bone (assumes the armature object itself stays at the origin)."""
        return self.rig.fk(pose, bone, F)

    def point(self, pose, bone, p, F):
        """Follow a rest-space point `p` as it is carried by `bone`."""
        M = self.world(pose, bone, F) @ np.linalg.inv(self.rig.rest[bone])[None]
        p = np.broadcast_to(np.asarray(p, float), (F, 3))
        return np.einsum("fij,fj->fi", M[:, :3, :3], p) + M[:, :3, 3]

    def aim(self, pose, target, F, limit=(38, 30), bone="head"):
        """Gaze (yaw, pitch) that makes the eyes point at a world target."""
        M = self.world(pose, bone, F) @ np.linalg.inv(self.rig.rest[bone])[None]
        e = np.mean([np.array(self.obj[f"socket.{s}"].matrix_basis.translation) for s in "LR"], 0)
        eye = np.einsum("fij,j->fi", M[:, :3, :3], e) + M[:, :3, 3]
        d = np.broadcast_to(np.asarray(target, float), (F, 3)) - eye
        R = M[:, :3, :3] / np.linalg.norm(M[:, :3, :3], axis=1, keepdims=True)
        d = np.einsum("fji,fj->fi", R, d)
        yaw = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))
        pitch = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
        soft = lambda a, l: l * np.tanh(a / l)
        return np.stack([soft(yaw, limit[0]), soft(pitch, limit[1])], -1)

    def reach(self, side, target, F):
        """hand_ik location channel that puts the wrist at a root-space point."""
        rest = self.rig.rest[f"hand_ik.{side}"][:3, 3]
        return np.broadcast_to(np.asarray(target, float), (F, 3)) - rest

    # ------------------------------------------------------------ baking
    def bake(self, frames, pose=None, face=None, wind=None, flutter=None, ik=None, hidden=False):
        frames = np.asarray(frames)
        F = len(frames)
        self.rig.bake(frames, pose or {})
        bake_hide_all(self.coll, frames, hidden)
        f = dict(face or {})
        look = np.broadcast_to(np.asarray(f.pop("look", (0, 0)), float), (F, 2))
        cross = np.broadcast_to(np.asarray(f.pop("cross", 0.0), float), (F,))
        lids = self._pair(f.pop("lids", 1.0), F)
        lo = self._pair(f.pop("lid_lo"), F) if "lid_lo" in f else np.minimum(lids, 1.6)
        blink = self._pair(f.pop("blink", 0.0), F)
        tilt = self._pair(f.pop("lid_tilt", 0.0), F)
        brow, btilt = self._pair(f.pop("brow", 0.0), F), self._pair(f.pop("brow_tilt", 0.0), F)
        bin_ = self._pair(f.pop("brow_in", 0.0), F)
        pupil = np.broadcast_to(np.asarray(f.pop("pupil", 0.46), float), (F,))
        for i, (s, k) in enumerate((("L", 1), ("R", -1))):
            eye = self.obj[f"eye.{s}"]
            e = np.stack([-look[:, 1], np.zeros(F), look[:, 0] - k * cross], -1)
            self._rot(eye, frames, rot_xyz(e))
            bake(eye, '["pupil"]', frames, pupil)
            # lids: the upper one follows vertical gaze a little, as real lids do (shut ones stay shut)
            gaze = look[:, 1] * np.clip(lids[:, i] / 0.3, 0, 1)
            up = -18 + (self.info.get("lid_open", 70) * lids[:, i] + 0.45 * gaze) * (1 - blink[:, i])
            dn = -18 + (-self.info.get("lid_low", 34) * lo[:, i] + 0.30 * np.minimum(gaze, 0)) * (1 - blink[:, i])
            up = np.maximum(up, dn)
            t = k * tilt[:, i] * (1 - 0.6 * blink[:, i])
            for tag, a in (("lidU", up), ("lidD", dn)):
                w = t if tag == "lidU" else -t * 0.35
                R = rot_xyz(np.stack([np.zeros(F), w, np.zeros(F)], -1)) @ rot_xyz(np.stack([-a, np.zeros(F), np.zeros(F)], -1))
                self._rot(self.obj[f"{tag}.{s}"], frames, R)
            if s in self.brow_home:
                home, eul = self.brow_home[s]
                b = self.obj[f"brow.{s}"]
                loc = home + np.stack([-k * bin_[:, i] * self.brow_range * 0.8,
                                       -0.12 * self.brow_range * np.abs(brow[:, i]),
                                       brow[:, i] * self.brow_range], -1)
                if self.brow_track[s] is not None:
                    z, y, zc = self.brow_track[s]
                    want = loc[:, 2]
                    loc[:, 1] = np.interp(want, z, y)
                    loc[:, 2] = np.interp(want, z, zc)
                R = rot_xyz(np.stack([np.zeros(F), k * btilt[:, i], np.zeros(F)], -1)) @ rot_xyz(np.degrees(np.tile(eul, (F, 1))))
                if s in self.brow_field:
                    loc, R = self._lay(s, loc, R)
                bake(b, "location", frames, loc)
                self._rot(b, frames, R)
        for o in self.mouth:
            keys = o.data.shape_keys
            for kb in keys.key_blocks[1:]:
                v = np.broadcast_to(np.asarray(f.get(kb.name, 0.0), float), (F,))
                bake(keys, f'key_blocks["{kb.name}"].value', frames, v)
        unknown = set(f) - {kb.name for o in self.mouth for kb in o.data.shape_keys.key_blocks}
        if unknown:
            raise KeyError(f"{self.name} has no face control(s): {sorted(unknown)}")
        w = self.obj.get("wind")
        if w:
            if wind is not None:
                bake(w, "location", frames, np.broadcast_to(np.asarray(wind, float), (F, 3)))
            if flutter is not None:
                fl = np.broadcast_to(np.asarray(flutter, float), (F,))
                bake(w, "scale", frames, np.stack([fl, np.ones(F), np.ones(F)], -1))
        if ik is not None:
            ik = self._pair(ik, F)
            for i, s in enumerate("LR"):
                bake(self.arm, f'pose.bones["fore.{s}"].constraints["IK"].influence', frames, ik[:, i])
                bake(self.arm, f'pose.bones["hand.{s}"].constraints["Copy Rotation"].influence', frames, ik[:, i])

    @staticmethod
    def _rot(obj, frames, R):
        obj.rotation_mode = "QUATERNION"
        bake(obj, "rotation_quaternion", frames, to_quat(R))


def open_eyes(coll, name):
    """The look a character has when its own .blend is opened: awake, not asleep."""
    for o in coll.all_objects:
        for tag, a in (("lidU", 52.0), ("lidD", -52.0)):
            if o.name.startswith(f"{name}_{tag}."):
                o.rotation_mode = "QUATERNION"
                o.rotation_quaternion = to_quat(rot_xyz(np.array([[-a, 0.0, 0.0]])))[0]


def bake_hide_all(coll, frames, hidden):
    h = np.asarray(hidden)
    for o in coll.all_objects:
        if o.type in {"MESH", "CURVES", "POINTCLOUD", "CURVE"}:
            bake_hide(o, frames, h)
