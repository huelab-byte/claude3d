"""Ready-made moves. Each one returns pose channels, so moves can be added on top of each other with `blend`.

    pose = blend(stand((0, 0), 0, s), breathe(s), wave(s, "L", 0.4, 1.9), hop(s, 0.1))
    s.act(gublu, pose=finish(gublu, pose, s), face=...)

`s` is the shot; s.t is time in seconds, one value per frame.
"""
import numpy as np

from .anim import keys, pulse, wobble
from .motion import Trunk, aim_rotation, heading, overlap, squash, stack, waddle


def blend(*poses):
    """Add moves together: positions and angles add up, scales multiply."""
    out = {}
    for p in poses:
        for bone, ch in p.items():
            o = out.setdefault(bone, {})
            for k, v in ch.items():
                if k in ("R",):
                    o[k] = v
                elif k in ("scale", "lscale"):
                    o[k] = np.asarray(o[k]) * v if k in o else v
                else:
                    o[k] = np.asarray(o[k]) + v if k in o else v
    return out


def stand(xy, yaw, s, lift=0.0):
    """Stand on the snow at (x, y). yaw 0 faces the audience, 90 looks screen-right."""
    F = s.F
    xy = np.broadcast_to(np.asarray(xy, float), (F, 2))
    z = s.film.ground(xy[:, 0], xy[:, 1])
    return {"root": dict(loc=stack(xy[:, 0], xy[:, 1], z + lift), rot=stack(0, 0, np.broadcast_to(np.asarray(yaw, float), (F,))))}


def walk(points, t0, t1, s, stride=0.64, energy=1.0):
    """Waddle along a line of (x, y) points between two moments, feet never sliding. Stops with a little wobble."""
    P = np.asarray(points, float)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    dist = keys(s.t, (t0, 0.0), (t1, d[-1], "lin")) if t1 - t0 < 0.6 else keys(s.t, (t0, 0.0), (t0 + 0.25, d[-1] * 0.14 * min(1, 0.8 / (t1 - t0)), "in"), (t1 - 0.25, d[-1] * 0.93, "lin"), (t1, d[-1], "out"))
    at = lambda q: np.stack([np.interp(q, d, P[:, i]) for i in (0, 1)], -1)
    xy, e = at(dist), 0.02
    yaw = heading(at(np.minimum(dist + e, d[-1])) - at(np.maximum(np.minimum(dist + e, d[-1]) - 2 * e, 0)))
    go = keys(s.t, (t0 - 0.05, 0), (t0 + 0.12, 1), (t1 - 0.12, 1), (t1 + 0.10, 0)) * energy
    w = waddle(dist, stride, 0.095, 0.060, 9.5, go)
    stop = wobble(s.t, t1, 3.2, 5.5)
    p = stand(xy, yaw, s)
    p["hips"] = dict(loc=stack(0, 0, w["bob"]), rot=stack(7 * go + 10 * stop, w["sway"], 0), scale=squash(0.08 * np.gradient(w["bob"], s.t) - 0.04 * stop))
    p["spine"] = dict(rot=stack(3 * stop, -0.45 * w["sway"], 6 * w["swing"]))
    p["head"] = dict(rot=stack(-6 * stop, -0.65 * w["sway"], 0))
    for side, k in (("L", 1), ("R", -1)):
        p[f"foot.{side}"] = w[f"foot.{side}"]
        p[f"arm.{side}"] = dict(rot=stack(k * 20 * w["swing"], -k * (30 + 8 * np.abs(w["swing"])) * np.clip(go, 0, 1), 0))
    half = stride / 2
    p["_steps"] = {"moments": np.interp(np.arange(half * 0.5, d[-1], half), dist, s.t)}  # when a foot lands (for sound cues)
    return p


def breathe(s, amount=1.0, rate=0.5):
    b = np.sin(2 * np.pi * rate * s.t)
    return {"hips": dict(scale=squash(0.012 * amount * b), rot=stack(0, 1.2 * amount * np.sin(s.t * 1.3), 0)), "head": dict(rot=stack(-1.0 * amount * b, 1.5 * amount * np.sin(s.t * 1.1 + 1), 0))}


def wave(s, side="L", t0=0.3, t1=1.8, speed=3.0):
    """Hello! One arm up, waving."""
    k = 1 if side == "L" else -1
    up = keys(s.t, (t0, 0), (t0 + 0.22, 1, "back"), (t1 - 0.2, 1), (t1, 0))
    w = np.sin(2 * np.pi * speed * (s.t - t0)) * up
    return {f"arm.{side}": dict(rot=stack(-14 * up, -k * (118 * up + 20 * w), 0)), "head": dict(rot=stack(0, k * 5 * up, 0)), "spine": dict(rot=stack(0, k * (4 * up + 2.5 * w), 0))}


def hop(s, at, height=0.14, sec=0.36):
    """A little jump that starts at `at`, with squash before and after."""
    u = np.clip((s.t - at) / sec, 0, 1)
    ready, land = pulse(s.t, at - 0.02, 0.10, 0.05), wobble(s.t, at + sec, 4.5, 6.5)
    air = 4 * u * (1 - u)
    p = {"root": dict(loc=stack(0, 0, height * air)), "hips": dict(scale=squash(-0.12 * ready + 0.10 * air * (1 - 2 * np.abs(u - 0.5)) - 0.13 * land))}
    for side, k in (("L", 1), ("R", -1)):
        p[f"foot.{side}"] = dict(loc=stack(0, 0, 0.04 * air), rot=stack(-22 * air, 0, 0))
        p[f"arm.{side}"] = dict(rot=stack(0, -k * 34 * air, 0))
    return p


def nod(s, *times, angle=9.0):
    return {"head": dict(rot=stack(sum(angle * pulse(s.t, a, 0.10, 0.18) for a in times), 0, 0))}


def turn_head(s, *ks):
    """ks: (time, yaw, pitch). Yaw + = character's left, pitch + = looks down."""
    a = keys(s.t, *[(k[0], np.array(k[1:3], float)) for k in ks])
    return {"head": dict(rot=stack(a[:, 1], 0, a[:, 0]))}


def laugh(s, t0, t1, speed=5.5):
    k = keys(s.t, (t0, 0), (t0 + 0.12, 1), (t1 - 0.2, 1), (t1, 0))
    j = np.abs(np.sin(np.pi * speed * (s.t - t0))) * k
    return {"hips": dict(loc=stack(0, 0, 0.018 * j), scale=squash(-0.03 * k + 0.045 * j)), "head": dict(rot=stack(-10 * k + 3 * j, 0, 0)), "arm.L": dict(rot=stack(-16 * k, -10 * j, 0)), "arm.R": dict(rot=stack(-16 * k, 10 * j, 0))}


def laughing_face(s, t0, t1):
    """Face channels that go with `laugh` (closed happy eyes, open grin)."""
    k = keys(s.t, (t0, 0), (t0 + 0.12, 1), (t1 - 0.15, 1), (t1, 0))
    return dict(lids=1 - 0.38 * k, lid_lo=1 - 2.42 * k, smile=1.1 * k, wide_open=0.65 * k * (0.7 + 0.3 * np.abs(np.sin(np.pi * 5.5 * s.t))), brow=0.5 * k)


def hold(actor, pose, centre, s, r=0.138, wide=0.95, back=0.075, low=-0.02):
    """Both hands on a round thing whose centre is given in world space. Pass ik=1 to s.act."""
    F = s.F
    M = actor.rig.fk(pose, "root", F) @ np.linalg.inv(actor.rig.rest["root"])[None]
    c = np.einsum("fji,fj->fi", M[:, :3, :3], np.broadcast_to(np.asarray(centre, float), (F, 3)) - M[:, :3, 3])
    for side, k in (("L", 1), ("R", -1)):
        rest = np.array([k * 0.025, -0.06, -0.07])
        pose[f"hand_ik.{side}"] = dict(loc=actor.reach(side, c + np.array([k * r * wide, back, low]), F), R=np.broadcast_to(aim_rotation(rest, (-k * 0.62, -0.78, 0.12)), (F, 3, 3)))
    return pose


def finish(actor, pose, s, gain=1.0):
    """Last step for small characters: ears, tail and tuft trail behind the body."""
    pose = {k: v for k, v in pose.items() if not k.startswith("_")}
    pose.update(overlap(actor, pose, s.F, gain))
    return pose


def giant(s, xy, yaw=0.0, pitch=8.0, look=0.0):
    """A standing, breathing giant (Bhombol). pitch + bows the head, look + turns it to its left."""
    F = s.F
    g = s.film.ground(xy[0], xy[1] + 2.5)
    b = 0.035 * np.sin(s.t * 2.1)
    return {"root": dict(loc=stack(xy[0], xy[1], np.full(F, g)), rot=stack(0, 0, np.full(F, float(yaw)))), "body": dict(loc=stack(0, 0, b), rot=stack(b * 12, 0, 0)),
            "neck": dict(rot=stack(np.asarray(pitch) * 0.35, 0, np.asarray(look) * 0.4)), "head": dict(rot=stack(np.asarray(pitch) * 0.65, 0, np.asarray(look) * 0.6))}


def trunk_wave(actor, pose, s, t0=0.4, t1=2.2, side=1, speed=2.0):
    """Hello with a trunk: it swings up beside the face and waves. The mouth stays in view, so use it when he talks.
    side 1 = his left. Turn him a little away from that side (yaw +12) and the face is never covered."""
    trunk = Trunk(actor)
    H = actor.rig.fk(pose, "head", s.F)
    M = actor.rig.fk(pose, "root", s.F) @ np.linalg.inv(actor.rig.rest["root"])[None]
    i = int(np.argmin(np.abs(s.t - min(t0 + 0.45, s.sec))))
    at = lambda *v: M[i][:3, :3] @ np.array(v, float) + M[i][:3, 3]
    way = lambda *v: M[i][:3, :3] @ np.array(v, float)
    rest = np.zeros((trunk.n, 2))
    half = trunk.solve(at(1.35 * side, -3.05, 2.85), way(-0.2 * side, -0.75, 0.6), H[i], rest, via=(8, at(0.9 * side, -2.45, 2.3)))
    up = trunk.solve(at(1.45 * side, -2.75, 5.0), way(0.2 * side, 0.3, 0.93), H[i], half, via=(8, at(1.0 * side, -3.15, 3.55)))
    k = keys(s.t, (t0, 0), (t0 + 0.45, 1), (t1 - 0.35, 1), (t1, 0))
    A = trunk.curve(s.t, (0, rest), (t0, rest), (t0 + 0.20, half * 0.8), (t0 + 0.50, up, "out"), (t1 - 0.45, up), (t1 - 0.2, half * 0.8), (t1 + 0.15, rest), lag=0.05, wave=1.0 + 3.0 * k, speed=speed)
    return {**pose, **trunk.channels(A)}
