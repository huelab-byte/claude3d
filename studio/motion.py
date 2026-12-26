"""Reusable performance helpers: walks, squash, overlapping ears and tails, trunk solving."""
import numpy as np

from .anim import keys, spring


def squash(v):
    """Volume-preserving scale from one number (- squashed, + stretched)."""
    v = np.asarray(v, float)
    w = 1.0 / np.sqrt(np.clip(1.0 + v, 0.3, None))
    return np.stack([w, w, 1.0 + v], -1)


def girth(w):
    """Thickness of a limb or trunk joint (use as `lscale`): fatter or thinner, never longer."""
    w = np.asarray(w, float)
    return np.stack([w, np.ones_like(w), w], -1)


def stack(*cols):
    """Broadcast scalars and (F,) arrays into (F, n) columns."""
    cols = np.broadcast_arrays(*[np.asarray(c, float) for c in cols])
    return np.stack(cols, -1)


def heading(d):
    """Yaw (degrees) that makes a character face along direction d = (x, y)."""
    d = np.asarray(d, float)
    return np.degrees(np.arctan2(d[..., 0], -d[..., 1]))


def waddle(dist, stride=0.60, lift=0.085, bounce=0.05, sway=8.0, amount=1.0):
    """Two-legged waddle driven by distance travelled, so the feet never slide.

    Returns dict of channels: feet (loc offsets), hips loc/rot, arm swing, and the step moments (dist).
    """
    ph = np.asarray(dist, float) / stride
    out = {}
    for s, off in (("L", 0.0), ("R", 0.5)):
        u = np.mod(ph + off, 1.0)
        st = u < 0.5
        y = np.where(st, -stride / 4 + stride * u / 1.0, 0)  # planted: slides back at walking speed
        k = np.clip((u - 0.5) / 0.5, 0, 1)
        e = k * k * (3 - 2 * k)
        y = np.where(st, y, stride / 4 - stride / 2 * e)
        z = np.where(st, 0, np.sin(np.pi * k) * lift)
        out[f"foot.{s}"] = dict(loc=stack(0 * y, y * amount, z * amount),
                                rot=stack(np.where(st, 0, -28 * np.sin(np.pi * k) + 0) * amount, 0, 0))
    out["bob"] = bounce * np.abs(np.sin(2 * np.pi * ph)) * amount
    out["sway"] = sway * np.sin(2 * np.pi * ph + 0.6) * amount
    out["swing"] = np.sin(2 * np.pi * ph) * amount
    return out


def overlap(actor, pose, F, gain=1.0, freq=2.7, damp=0.26, extra=None):
    """Secondary motion for ears, tuft and tail, computed from how the head and hips really move."""
    extra = extra or {}

    def lag(bone, tip, fr, dm):
        M = actor.rig.fk(pose, bone, F) @ np.linalg.inv(actor.rig.rest[bone])[None]
        p = np.einsum("fij,j->fi", M[:, :3, :3], np.asarray(tip, float)) + M[:, :3, 3]
        d = spring(p, freq=fr, damp=dm) - p
        R = M[:, :3, :3] / np.linalg.norm(M[:, :3, :3], axis=1, keepdims=True)
        return np.einsum("fji,fj->fi", R, d)

    soft = lambda a, m: m * np.tanh(a / m)
    h = actor.info.get("height", 1.0)
    out = {}
    for s, k in (("L", 1), ("R", -1)):
        b = f"ear.{s}"
        if b in actor.rig.rest:
            tip = actor.rig.rest[b][:3, 3] + np.array([k * 0.1 * h, 0, 0.2 * h])
            d = lag("head", tip, freq, damp) / (0.26 * h) * 57.3 * gain
            base = np.broadcast_to(np.asarray(extra.get(b, (0, 0, 0)), float), (F, 3))
            out[b] = dict(rot=base + stack(soft(-d[:, 1], 45), soft(d[:, 0] - k * 0.8 * d[:, 2], 45), 0))
    if "tuft" in actor.rig.rest:
        d = lag("head", actor.rig.rest["tuft"][:3, 3] + [0, 0, 0.12], 3.3, 0.2) / 0.15 * 57.3 * gain
        base = np.broadcast_to(np.asarray(extra.get("tuft", (0, 0, 0)), float), (F, 3))
        out["tuft"] = dict(rot=base + stack(soft(-d[:, 1], 60), soft(d[:, 0], 60), 0),
                           scale=squash(np.clip(d[:, 2] / 57.3 * 0.35, -0.3, 0.4)))
    if "tail" in actor.rig.rest:
        d = lag("hips" if "hips" in actor.rig.rest else "body", actor.rig.rest["tail"][:3, 3], 3.0, 0.22) / (0.16 * h) * 57.3 * gain
        base = np.broadcast_to(np.asarray(extra.get("tail", (0, 0, 0)), float), (F, 3))
        out["tail"] = dict(rot=base + stack(soft(d[:, 2], 40), 0, soft(-d[:, 0], 40)))
    return out


def aim_rotation(rest_dir, new_dir):
    """Smallest rotation (3,3) turning one direction into another."""
    a, b = np.asarray(rest_dir, float), np.asarray(new_dir, float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / max(1 + c, 1e-6)


class Trunk:
    """Joint-angle control of a tentacle-like chain (`trunk.01` ...).

    solve()  one shape whose tip touches a point
    pose()   blend solved shapes over time, with drag and a lazy ripple
    pin()    then nail the tip to an exact moving path, so contact never slides or misses
    """

    def __init__(self, actor):
        self.names = sorted(n for n in actor.rig.rest if n.startswith("trunk."))
        self.n = len(self.names)
        b = [actor.arm.data.bones[n] for n in self.names]
        self.base = np.array(b[0].head_local)
        self.seg = np.array([np.array(x.tail_local) - np.array(x.head_local) for x in b])
        self.rest_inv = np.linalg.inv(actor.rig.rest["head"])
        self.actor = actor

    def joints(self, a, head):
        """a: (..., n, 2) pitch, roll degrees; head: (..., 4, 4). Returns joints (..., n+1, 3), tip direction."""
        a = np.asarray(a, float)
        G = np.asarray(head) @ self.rest_inv
        R = np.broadcast_to(G[..., :3, :3], a.shape[:-2] + (3, 3))
        p = np.broadcast_to(G[..., :3, :3] @ self.base + G[..., :3, 3], a.shape[:-2] + (3,))
        P = [p]
        r = np.radians(a)
        c, s = np.cos(r), np.sin(r)
        for i in range(self.n):
            cx, sx, cy, sy = c[..., i, 0], s[..., i, 0], c[..., i, 1], s[..., i, 1]
            z = np.zeros_like(cx)
            E = np.stack([cy, sy * sx, sy * cx, z, cx, -sx, -sy, cy * sx, cy * cx], -1).reshape(cx.shape + (3, 3))
            R = R @ E
            p = p + R @ self.seg[i]
            P.append(p)
        return np.stack(P, -2), R @ (self.seg[-1] / np.linalg.norm(self.seg[-1]))

    def fk(self, a, head):
        return self.joints(a, head)

    def _fit(self, a, ref, head, tip, direction, w_tip, w_dir, via, w_via, stiff, bend, steps):
        """Damped Gauss-Newton on every frame at once. a, ref: (F,n,2)."""
        F, n = len(a), self.n
        head = np.broadcast_to(head, (F, 4, 4))
        dn = None if direction is None else direction / np.linalg.norm(direction, axis=-1, keepdims=True)

        def res(x, h, k):
            P, d = self.joints(x, h)
            sh = x.shape[:-2]
            r = [(P[..., -1, :] - k(tip)) * 12 * k(w_tip)[..., None]]
            if dn is not None:
                r.append((d - k(dn)) * 3 * k(w_dir)[..., None])
            if via is not None:
                r.append((P[..., via[0], :] - k(via[1])) * 3 * k(w_via)[..., None])
            r.append((np.diff(x, axis=-2) * stiff).reshape(sh + (-1,)))
            r.append(((x - k(ref)) * bend).reshape(sh + (-1,)))
            return np.concatenate(r, -1)

        one, many = (lambda v: v), (lambda v: v[:, None])
        eye = np.eye(2 * n).reshape(2 * n, n, 2) * 0.05
        lam = np.full(F, 1e-2)
        r = res(a, head, one)
        for _ in range(steps):
            J = (res(a[:, None] + eye[None], head[:, None], many) - r[:, None]) / 0.05     # (F, 2n, m)
            A = J @ np.swapaxes(J, 1, 2) + lam[:, None, None] * np.eye(2 * n)
            step = np.linalg.solve(A, -(J @ r[..., None]))[..., 0].reshape(F, n, 2)
            b = a + np.clip(step, -14, 14)
            r2 = res(b, head, one)
            ok = (r2 ** 2).sum(-1) < (r ** 2).sum(-1)
            a, r = np.where(ok[:, None, None], b, a), np.where(ok[:, None], r2, r)
            lam = np.where(ok, lam * 0.5, lam * 4)
            if np.abs(step).max() < 0.02:
                break
        return a

    def solve(self, tip, direction=None, head=None, start=None, via=None, stiff=0.03, bend=0.006, steps=60):
        """Angles (n,2) that bring the tip to a world point (optionally pointing along `direction`,
        optionally passing near `via` = (joint index, point))."""
        a = np.zeros((1, self.n, 2)) if start is None else np.array(start, float)[None]
        one = np.ones(1)
        v = None if via is None else (via[0], np.asarray(via[1], float)[None])
        return self._fit(a, a.copy(), np.asarray(head)[None], np.asarray(tip, float)[None],
                         None if direction is None else np.asarray(direction, float)[None], one, one, v, one, stiff, bend, steps)[0]

    def curve(self, t, *ks, lag=0.0, wave=0.0, speed=0.6, ease="smooth"):
        """Interpolate solved shapes: keys (time, angles (n,2)[, ease]). `lag` seconds delays the tip
        behind the base; `wave` degrees adds a lazy ripple. Returns (F,n,2)."""
        t = np.asarray(t, float)
        A = np.empty((len(t), self.n, 2))
        for i in range(self.n):
            tt = t - lag * i / (self.n - 1)
            A[:, i] = keys(tt, *[(k[0], np.asarray(k[1])[i], *k[2:]) for k in ks], ease=ease)
        if np.any(np.asarray(wave) != 0):
            w = np.broadcast_to(np.asarray(wave, float), t.shape)
            i = np.arange(self.n)
            A[..., 0] += w[:, None] * np.sin(2 * np.pi * speed * t[:, None] - i[None] * 0.42) * (i / self.n)[None] ** 0.7
            A[..., 1] += w[:, None] * 0.8 * np.sin(2 * np.pi * speed * 0.7 * t[:, None] - i[None] * 0.36 + 1.3) * (i / self.n)[None] ** 0.7
        return A

    def pin(self, A, head, tip, weight=1.0, direction=None, via=None, via_weight=1.0, stiff=0.03, bend=0.02, steps=30):
        """Bend the shapes A (F,n,2) so the tip follows `tip` (F,3) exactly where weight = 1."""
        F = len(A)
        w = np.broadcast_to(np.asarray(weight, float), (F,))
        P, d = self.joints(A, head)
        mix = lambda new, old: old + (np.broadcast_to(np.asarray(new, float), (F, 3)) - old) * w[:, None]
        v = None if via is None else (via[0], mix(via[1], P[:, via[0]]))
        return self._fit(A.copy(), A, head, mix(tip, P[:, -1]), None if direction is None else mix(direction, d), np.ones(F), np.ones(F),
                         v, np.broadcast_to(np.asarray(via_weight, float), (F,)), stiff, bend, steps)

    def channels(self, A):
        """Shapes (F,n,2) -> pose channels for Actor.bake."""
        return {n: dict(rot=np.concatenate([A[:, i], np.zeros((len(A), 1))], -1)) for i, n in enumerate(self.names)}

    def pose(self, t, *ks, **kw):
        return self.channels(self.curve(t, *ks, **kw))
