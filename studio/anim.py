"""Animation toolkit: pose keys with easing, springs for follow-through, noise, fast baking.

All motion is written as plain functions of time, sampled once per frame and baked to normal
F-curves, so a finished shot can still be opened and adjusted in Blender's own editors.
"""
import numpy as np

try:
    import bpy
except ImportError:                                   # planning a story needs only the arithmetic, not Blender
    bpy = None

FPS = 24


# ---------------------------------------------------------------- easing

def _back(t, s=1.9):
    t = t - 1
    return t * t * ((s + 1) * t + s) + 1


def _elastic(t):
    return np.where(t <= 0, 0.0, np.where(t >= 1, 1.0, 1 - np.power(2.0, -9 * t) * np.cos(t * 6 * np.pi / 1.55)))


def _bounce(t):
    t = np.asarray(t, float)
    return np.where(t < 0.42, (t / 0.42) ** 2,
                    np.where(t < 0.76, 1 - 0.22 * (1 - ((t - 0.59) / 0.17) ** 2),
                             np.where(t < 0.94, 1 - 0.05 * (1 - ((t - 0.85) / 0.09) ** 2), 1.0)))


EASE = {
    "lin": lambda t: t,
    "smooth": lambda t: t * t * (3 - 2 * t),
    "smoother": lambda t: t * t * t * (t * (t * 6 - 15) + 10),
    "in": lambda t: t * t,
    "in3": lambda t: t * t * t,
    "out": lambda t: 1 - (1 - t) ** 2,
    "out3": lambda t: 1 - (1 - t) ** 3,
    "out5": lambda t: 1 - (1 - t) ** 5,
    "back": _back,
    "elastic": _elastic,
    "bounce": _bounce,
    "hold": lambda t: np.where(t >= 1, 1.0, 0.0),
}


def keys(t, *ks, ease="smooth"):
    """Interpolate keys. Each key is (time, value[, ease into this key]). Values: scalar or tuple."""
    t = np.atleast_1d(np.asarray(t, float))
    ks = sorted(ks, key=lambda k: k[0])
    val = lambda k: np.asarray(k[1], float)
    out = np.broadcast_to(val(ks[0]), t.shape + val(ks[0]).shape).copy()
    for a, b in zip(ks[:-1], ks[1:]):
        m = (t >= a[0]) & (t <= b[0])
        if b[0] <= a[0] or not m.any():
            continue
        u = EASE[b[2] if len(b) > 2 else ease]((t[m] - a[0]) / (b[0] - a[0]))
        u = np.asarray(u).reshape((-1,) + (1,) * val(a).ndim)
        out[m] = val(a) + (val(b) - val(a)) * u
    out[t > ks[-1][0]] = val(ks[-1])
    return out


def pulse(t, at, rise, fall):
    """0 -> 1 -> 0 bump."""
    u = np.clip((t - (at - rise)) / rise, 0, 1)
    d = np.clip(1 - (t - at) / fall, 0, 1)
    return np.where(t < at, u * u * (3 - 2 * u), d * d * (3 - 2 * d))


def blink(t, *times, close=0.07, hold=0.03, open=0.11):
    """1 when shut. Give the moments at which the lids meet."""
    out = np.zeros_like(np.asarray(t, float))
    for b in times:
        out = np.maximum(out, keys(t, (b - close, 0), (b, 1, "in"), (b + hold, 1), (b + hold + open, 0, "out")))
    return out


def wobble(t, start, freq=5.0, decay=5.0, amp=1.0, phase=0.0):
    """Damped oscillation starting at `start` (springy settle after a hit)."""
    u = np.maximum(np.asarray(t, float) - start, 0)
    return np.where(t < start, 0.0, amp * np.exp(-decay * u) * np.sin(2 * np.pi * freq * u + phase))


def drift(t, freq=0.5, seed=0):
    """Smooth random signal in about -1..1 for breathing, hand-held camera, idle life."""
    r = np.random.default_rng(seed)
    ph, k = r.random(4) * 6.283, np.array([1.0, 1.73, 2.61, 3.9])
    a = np.array([1.0, 0.6, 0.35, 0.18])
    return (a * np.sin(2 * np.pi * freq * k * np.asarray(t, float)[..., None] + ph)).sum(-1) / a.sum() * 1.3


def spring(target, dt=1.0 / FPS, freq=3.0, damp=0.35, sub=6):
    """Second-order follow of a sampled signal (F,) or (F,D): ears, tails, tufts, jelly bellies."""
    x = np.asarray(target, float)
    w = 2 * np.pi * freq
    y, v = np.array(x[0], float), np.zeros_like(x[0], float)
    out = np.empty_like(x)
    h = dt / sub
    for i in range(len(x)):
        a, b = x[max(i - 1, 0)], x[i]
        for s in range(sub):
            tgt = a + (b - a) * (s + 1) / sub
            v = v + (w * w * (tgt - y) - 2 * damp * w * v) * h
            y = y + v * h
        out[i] = y
    return out


# ---------------------------------------------------------------- rotations (F,3,3)

def rot_xyz(e):
    """Euler degrees (F,3): pitch about X, roll about Y, yaw about Z (yaw applied last)."""
    e = np.radians(np.asarray(e, float))
    c, s = np.cos(e), np.sin(e)
    F = len(e)
    X, Y, Z = (np.tile(np.eye(3), (F, 1, 1)) for _ in range(3))
    X[:, 1, 1], X[:, 1, 2], X[:, 2, 1], X[:, 2, 2] = c[:, 0], -s[:, 0], s[:, 0], c[:, 0]
    Y[:, 0, 0], Y[:, 0, 2], Y[:, 2, 0], Y[:, 2, 2] = c[:, 1], s[:, 1], -s[:, 1], c[:, 1]
    Z[:, 0, 0], Z[:, 0, 1], Z[:, 1, 0], Z[:, 1, 1] = c[:, 2], -s[:, 2], s[:, 2], c[:, 2]
    return Z @ Y @ X


def to_quat(R):
    """(F,3,3) -> (F,4) wxyz with continuous signs."""
    R = np.asarray(R, float)
    R = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-9)
    d = np.stack([R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]], -1)
    k = np.stack([1 + d.sum(-1), 1 + d[:, 0] - d[:, 1] - d[:, 2], 1 - d[:, 0] + d[:, 1] - d[:, 2], 1 - d[:, 0] - d[:, 1] + d[:, 2]], -1)
    i = k.argmax(-1)
    a, b, c = R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]
    p, q, r = R[:, 1, 0] + R[:, 0, 1], R[:, 0, 2] + R[:, 2, 0], R[:, 2, 1] + R[:, 1, 2]
    T = np.stack([np.stack([k[:, 0], a, b, c], -1), np.stack([a, k[:, 1], p, q], -1), np.stack([b, p, k[:, 2], r], -1), np.stack([c, q, r, k[:, 3]], -1)], 1)
    q = T[np.arange(len(R)), i]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    sign = np.where(np.einsum("ij,ij->i", q[1:], q[:-1]) < 0, -1.0, 1.0)
    q[1:] *= np.cumprod(sign)[:, None]
    return q


def mat4(R, p):
    M = np.tile(np.eye(4), (len(R), 1, 1))
    M[:, :3, :3], M[:, :3, 3] = R, p
    return M


# ---------------------------------------------------------------- baking

def _bag(idblock):
    ad = idblock.animation_data or idblock.animation_data_create()
    if ad.action is None:
        act = bpy.data.actions.new(idblock.name + "_act")
        slot = act.slots.new(id_type=idblock.id_type, name=idblock.name)
        ad.action = act
        ad.action_slot = slot
    act, slot = ad.action, ad.action_slot
    layer = act.layers[0] if act.layers else act.layers.new("Layer")
    strip = layer.strips[0] if layer.strips else layer.strips.new(type="KEYFRAME")
    return strip.channelbag(slot, ensure=True)


def bake(idblock, path, frames, values, step=False):
    """Write values (F,) or (F,D) at `frames` to the F-curves of a property (extends existing curves)."""
    v = np.asarray(values, float)
    if v.ndim == 1:
        v = v[:, None]
        scalar = True
    else:
        scalar = False
    bag = _bag(idblock)
    frames = np.asarray(frames, float)
    still = np.ptp(v, axis=0) < 1e-6 if len(v) > 2 else np.zeros(v.shape[1], bool)     # nothing moves: two keys are enough
    all_v, all_f = v, frames
    for i in range(v.shape[1]):
        v, frames = (all_v[[0, -1]], all_f[[0, -1]]) if still[i] else (all_v, all_f)
        idx = 0 if scalar else i
        fc = bag.fcurves.find(path, index=idx) or bag.fcurves.new(path, index=idx)
        kp = fc.keyframe_points
        n0 = len(kp)
        old = np.empty(n0 * 2, np.float32)
        kp.foreach_get("co", old)
        old = old.reshape(-1, 2)
        old = old[(old[:, 0] < frames[0] - 0.5) | (old[:, 0] > frames[-1] + 0.5)]
        co = np.concatenate([old, np.stack([frames, v[:, i]], -1)]).astype(np.float32)
        co = co[np.argsort(co[:, 0], kind="stable")]
        if len(co) > n0:
            kp.add(len(co) - n0)
        while len(kp) > len(co):
            kp.remove(kp[len(kp) - 1], fast=True)
        kp.foreach_set("co", co.ravel())
        kp.foreach_set("interpolation", np.full(len(co), 0 if step else 1, np.int32))
        fc.update()


def bake_object(obj, frames, loc=None, R=None, scale=None):
    if loc is not None:
        bake(obj, "location", frames, loc)
    if R is not None:
        obj.rotation_mode = "QUATERNION"
        bake(obj, "rotation_quaternion", frames, to_quat(R))
    if scale is not None:
        s = np.asarray(scale, float)
        bake(obj, "scale", frames, np.repeat(s[:, None], 3, 1) if s.ndim == 1 else s)


def bake_hide(obj, frames, hidden):
    """Visibility per frame (both render and viewport)."""
    h = np.broadcast_to(np.asarray(hidden, float), (len(frames),))
    bake(obj, "hide_render", frames, h, step=True)
    bake(obj, "hide_viewport", frames, h, step=True)


class Rig:
    """Pose an armature using plain armature-space axes instead of confusing bone-local ones.

    pose = {'head': dict(rot=(F,3) degrees pitch/roll/yaw, loc=(F,3), scale=(F,3))}
    `R` (F,3,3) replaces `rot`; `lscale` replaces `scale` with (across, along, across) the bone itself.
    """

    def __init__(self, arm):
        self.arm = arm
        self.rest = {b.name: np.array(b.matrix_local) for b in arm.data.bones}
        self.parent = {b.name: (b.parent.name if b.parent else None) for b in arm.data.bones}

    def local(self, bone, p, F):
        """Pose channels in bone space: loc (F,3), R (F,3,3), scale (F,3)."""
        B = self.rest[bone][:3, :3]
        loc = np.zeros((F, 3)) if p.get("loc") is None else np.broadcast_to(np.asarray(p["loc"], float), (F, 3))
        if p.get("R") is not None:
            R = np.asarray(p["R"], float)
        else:
            R = rot_xyz(np.broadcast_to(np.asarray(p.get("rot", (0, 0, 0)), float), (F, 3)))
        if p.get("lscale") is not None:
            return loc @ B, B.T[None] @ R @ B[None], np.broadcast_to(np.asarray(p["lscale"], float), (F, 3))
        s = np.broadcast_to(np.asarray(p.get("scale", (1, 1, 1)), float), (F, 3))
        return loc @ B, B.T[None] @ R @ B[None], s @ (B * B)

    def fk(self, pose, bone, F):
        """Armature-space matrices (F,4,4) of a bone under `pose`."""
        chain = []
        b = bone
        while b:
            chain.append(b)
            b = self.parent[b]
        M = np.tile(np.eye(4), (F, 1, 1))
        prev = np.eye(4)
        for b in reversed(chain):
            l, R, s = self.local(b, pose.get(b, {}), F)
            L = mat4(R * s[:, None, :], l)
            M = M @ (np.linalg.inv(prev) @ self.rest[b])[None] @ L
            prev = self.rest[b]
        return M

    def bake(self, frames, pose):
        F = len(frames)
        for b, p in pose.items():
            l, R, s = self.local(b, p, F)
            path = f'pose.bones["{b}"].'
            if p.get("loc") is not None:
                bake(self.arm, path + "location", frames, l)
            if p.get("rot") is not None or p.get("R") is not None:
                bake(self.arm, path + "rotation_quaternion", frames, to_quat(R))
            if p.get("scale") is not None or p.get("lscale") is not None:
                bake(self.arm, path + "scale", frames, s)


def look_at(pos, target, roll=None):
    """Camera rotation matrices (F,3,3) looking from pos to target, Z up, roll in degrees."""
    f = target - pos
    f = f / np.linalg.norm(f, axis=1)[:, None]
    up = np.array([0, 0, 1.0])
    x = np.cross(f, up)
    x /= np.linalg.norm(x, axis=1)[:, None]
    y = np.cross(x, f)
    if roll is not None:
        a = np.radians(np.broadcast_to(roll, (len(f),)))[:, None]
        x, y = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
    return np.stack([x, y, -f], -1)
