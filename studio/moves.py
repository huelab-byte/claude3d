"""Acting. A Performer plays one character through a whole scene: feet, body, arms, fingers, gaze, face, ears and hair.

    p = Performer(actor, t, ground)                 t = every frame of the scene in seconds
    p.feel(0.0, "happy")
    p.travel([(-1.5, 0), (0, 0)], 0.2, 2.0, "walk")
    p.act("wave", 2.1, 1.6)
    p.look(2.0, target)                              a point, a function of time, or another Performer
    p.speak(2.3, line)                               line = speech.line(...)
    p.compose()                                      then p.bake(frames, first)

All of it works on every two-legged character of the library (children, grown-ups, animals, a mango with legs, Gublu), on cars, on things
without limbs, and in a simple way on four-legged ones. ACTIONS lists what can be asked for, with the usual length in seconds.
Directions of arms are (out, forward, up); angles are degrees.
"""
import numpy as np

from . import hands
from .anim import EASE, drift, keys, pulse, rot_xyz, spring, wobble
from .moods import mood
from .motion import squash, stack

#            seconds
ACTIONS = dict(
    wave=1.7, point=1.4, shrug=1.3, clap=1.6, cheer=1.9, think=2.0, facepalm=1.6, hips=1.8, explain=1.8, beckon=1.4, salaam=1.6, namaste=1.6, dance=3.0, jump=0.9, hop=0.6, spin=0.9, fall=1.2, faint=1.6, nod=0.8, shake=1.0,
    bow=1.4, shiver=1.4, cry=2.2, laugh=1.8, sneeze=1.3, stomp=1.2, fly=2.5, swim=2.5, push=1.6, pull=1.6, pick=1.2, throw=1.0, give=1.1, take=1.1, eat=1.8, drink=1.8, look_around=2.2, hug=1.6, whisper=1.6, scratch=1.5,
    reach=1.3, fight=1.6, kick=0.9, punch=0.8, knock=1.2, count=2.2, startle=0.9, celebrate=2.0, thumbs_up=1.3, stop=1.3, cover_eyes=1.6, cover_mouth=1.4, listen=1.5, peek=1.6, sing=2.4, stretch=2.0, yawn=2.0, dizzy=2.0,
    tiptoe=1.4, flex=1.6, bounce=1.0, lean=1.2, sigh=1.4, gasp=1.0, pray=2.0, write=2.0, read=2.0, call=2.0, sweep=2.2, dig=2.0, climb=2.0, balance=2.0, sneak_look=1.6, tremble=1.4, wag=1.5, honk=0.8, wheelie=1.4, roar=1.6)
ALIAS = dict(hello="wave", bye="wave", yes="nod", no="shake", hurray="cheer", talk="explain", surprise="startle", scared="shiver", applause="clap", idea="count", greet="salaam", thumbsup="thumbs_up", halt="stop", search="look_around", turn_around="spin")
STYLES = ("walk", "run", "sneak", "march", "skip", "tired", "sad", "strut", "waddle")
HANDS = dict(relaxed=(0.22, 0.34, 0.15), open=(-0.06, -0.04, -0.10), fist=(1.0, 1.0, 0.9), point=(-0.05, 1.0, 0.85), hold=(0.55, 0.60, 0.45), pinch=(0.60, 0.75, 0.60), thumb=(1.0, 1.0, -0.35), flat=(0.02, 0.05, 0.10))


def speed(info, style="walk"):
    """How fast a character covers ground (units a second)."""
    H = info.get("height", 1.0)
    leg = info.get("leg") or 0.16 * H
    if info.get("wheels"):
        return {"run": 4.2, "sneak": 1.0}.get(style, 2.4)
    if info.get("body") == "quad":
        return {"run": 3.0}.get(style, 1.5)
    if info.get("gait") in ("crawl", "glide", "hop"):
        return H * {"run": 1.9, "sneak": 0.45, "tired": 0.45, "sad": 0.45}.get(style, 0.95) * (0.7 if info["gait"] == "glide" else 1.0)
    if info.get("gait") in ("hover", "float"):
        return {"run": 3.4, "sneak": 0.8}.get(style, 1.6)
    v = 1.35 * np.sqrt(max(leg, 0.12))
    if style == "run":                                                    # short legs run fast: they patter
        return max(2.15 * v, 1.5 * min(H, 1.2))
    return v * {"sneak": 0.55, "march": 1.1, "skip": 1.5, "tired": 0.6, "sad": 0.62, "strut": 0.9}.get(style, 1.0)


def travel_time(info, dist, style="walk"):
    return max(0.45, dist / speed(info, style) + 0.25)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def aim(a, b):
    """Smallest rotations (F,3,3) that turn direction a into b."""
    b = unit(b)
    a = np.broadcast_to(unit(a), b.shape)
    v, c = np.cross(a, b), np.maximum(np.einsum("ij,ij->i", a, b), -0.985)
    K = np.zeros((len(b), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -v[:, 2], v[:, 1], v[:, 2], -v[:, 0], -v[:, 1], v[:, 0]
    R = np.eye(3) + K + K @ K / (1 + c)[:, None, None]
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt


def about(axis, deg):
    """Rotations (F,3,3) about one axis."""
    a = np.radians(np.atleast_1d(np.asarray(deg, float)))
    x, y, z = unit(axis)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * (K @ K)


def wrap(a):
    return (np.asarray(a, float) + 180) % 360 - 180


def ss(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


class Performer:
    def __init__(self, actor, t, ground=None, seed=0, size=1.0):
        self.actor, self.t, self.F, self.size, self.seed = actor, np.asarray(t, float), len(t), size, seed
        self.info, self.rest, self.name = actor.info, actor.rig.rest, actor.name
        self.ground = ground or (lambda x, y: np.zeros(np.broadcast(x, y).shape))
        i = self.info
        self.H = i.get("height", 1.0)
        self.gait = i.get("gait")
        self.kind = ("quad" if "leg_f.L" in self.rest else "crawl" if "seg1" in self.rest else "hop" if self.gait == "hop" else "float" if self.gait == "float" else "wheels" if i.get("wheels") else "float" if i.get("limbs") is False else "biped" if "shin.L" in self.rest else "critter")
        self.leg = i.get("leg") or 0.12 * self.H
        self.u = i.get("unit") or 0.45 * self.H
        z = np.zeros(self.F)
        self.xy, self.yaw, self.c = np.zeros((self.F, 2)), z.copy(), {}
        self.U, self.W = {}, {}
        self.palm, self.hand = {s: z.copy() for s in "LR"}, {s: np.tile(HANDS["relaxed"], (self.F, 1)).astype(float) for s in "LR"}
        self.free = {s: z.copy() for s in "LR"}                          # how busy an arm is with something that matters
        self.moods, self.gaze, self.steps, self.lines, self.marks = [], [], [], [], []
        self.face, self.blinks, self.shut = {}, [], []
        self.touches, self.long = [], {s: z.copy() for s in "LR"}         # gestures that belong to a spot on the head; how much longer than at rest an arm is for them
        self.seated = z.copy()
        self.wheel = z.copy()
        self.phase, self.going = z.copy(), z.copy()                       # crawling: where the wave is, how much it moves
        self._low = None                                                  # see _bed
        self.since = -9.0                                                 # the last change of place: no turn or start of a walk reaches back over it
        self.settled = False                                              # True once every way and action is laid out: from then on the eyes are where they are

    # ------------------------------------------------------------ small helpers
    def add(self, name, v):
        self.c[name] = self.c.get(name, 0.0) + np.broadcast_to(np.asarray(v, float), (self.F,))

    def g(self, name):
        return np.broadcast_to(self.c.get(name, 0.0), (self.F,))

    def env(self, t0, t1, a=0.24, b=0.30, over=True):
        """0 -> 1 -> 0, arriving with a touch of overshoot."""
        a, b = min(a, (t1 - t0) * 0.45), min(b, (t1 - t0) * 0.45)
        return np.clip(keys(self.t, (t0, 0), (t0 + a, 1, "back" if over else "smooth"), (t1 - b, 1), (t1, 0)), -0.1, 1.15)

    def at(self, t):
        return int(np.clip(np.searchsorted(self.t, t), 0, self.F - 1))

    def arm(self, side, w, up, fore, palm=0.0, hand=None, busy=True):
        """Blend an arm towards a pose. Directions are (out, forward, up)."""
        for s in side:
            w1 = np.broadcast_to(np.asarray(w, float), (self.F,))
            for D, v in ((self.U, up), (self.W, fore)):
                D[s] = unit(D[s] * (1 - w1)[:, None] + unit(np.broadcast_to(np.asarray(v, float), (self.F, 3))) * w1[:, None])
            self.palm[s] = self.palm[s] * (1 - w1) + np.asarray(palm, float) * w1
            if hand is not None:
                c = np.clip(w1, 0, 1)[:, None]
                self.hand[s] = self.hand[s] * (1 - c) + np.asarray(HANDS[hand] if isinstance(hand, str) else hand, float) * c
            if busy:
                self.free[s] = np.maximum(self.free[s], np.clip(w1, 0, 1))

    def mouth(self, **kw):
        for k, v in kw.items():
            self.face[k] = self.face.get(k, 0.0) + np.broadcast_to(np.asarray(v, float), (self.F,))

    def mark(self, name, t, **kw):
        """A moment that wants a sound."""
        self.marks.append(dict(name=name, t=float(t), **kw))

    def _bed(self, usual=0.15):
        """How far the feet are above the ground when somebody lies on the back. A crawler is measured: his head has to touch the ground, and a snail lies on the side."""
        if self.kind != "crawl":
            return (0.29 if self.kind in ("hop", "float") else usual) * self.H
        if self._low is None:
            me = self.actor.obj["body"].data
            V = np.empty(3 * len(me.vertices))
            me.vertices.foreach_get("co", V)
            x, y, z = V.reshape(-1, 3).T
            c, s = np.cos(np.radians(84)), np.sin(np.radians(84))
            low = c * z - s * np.abs(x) if self.gait == "glide" else (c * z - s * y)[z > 2.2 * self.rest["seg1"][2, 3]]
            self._low = 0.01 * self.H - float(low.min())
        return self._low

    def _side(self, yaw):
        """The side of a crawler that is nearer to the audience: -1 his left, +1 his right."""
        y = float(np.sin(np.radians(yaw)))
        return float(np.sign(y)) if abs(y) > 0.12 else 1.0 if self.seed % 2 else -1.0

    def _over(self):
        """_side at every moment while a crawler is on his back: the tail comes round there. It stays the same until he is up again."""
        down, out = self.g("tilt") < -0.5, np.ones(self.F)
        for a in np.nonzero(down & ~np.r_[False, down[:-1]])[0]:
            b = a + int(np.argmin(np.r_[down[a:], False]))
            out[a:b + 24] = self._side(self.yaw[min(a + 6, b - 1)])
        return out

    # ------------------------------------------------------------ feelings
    def feel(self, t, name, much=1.0):
        self.moods.append((float(t), name, much))

    def _feel(self):
        t = self.t
        ks = sorted(self.moods or [(0.0, "neutral", 1.0)], key=lambda m: m[0])
        if ks[0][0] > t[0]:
            ks.insert(0, (t[0], "neutral", 1.0))
        base = dict(smile=0, frown=0, open=0, wide_open=0, ooh=0, stretch=0, puff=0, press=0, lids=1, lid_lo=1, lid_tilt=0, brow=0, brow_tilt=0, brow_in=0, pupil=0.46)
        F2 = lambda v: np.broadcast_to(np.asarray(v, float), (2,))
        out = {k: np.tile(F2(v), (self.F, 1)) for k, v in base.items()} | {"look": np.zeros((self.F, 2))}
        body = {k: np.zeros(self.F) for k in ("chest", "head", "drop")} | {"energy": np.full(self.F, 0.8)}
        self.mood_name = np.full(self.F, "neutral", object)
        for i, (t0, name, much) in enumerate(ks):
            n, m = mood(name)
            w = ss(t0 - 0.10, t0 + 0.24, t) if i else np.ones(self.F)
            tgt = base | {"look": (0, 0)} | {"neutral": {}}.get(n, {}) | m["face"]
            for k in out:
                v = F2(base.get(k, 0)) + (F2(tgt[k]) - F2(base.get(k, 0))) * much
                out[k] = out[k] * (1 - w)[:, None] + v * w[:, None]
            for k, d in (("chest", 0), ("head", 0), ("drop", 0), ("energy", 0.8)):
                body[k] = body[k] * (1 - w) + (d + (m.get(k, d) - d) * much) * w
            self.mood_name[t >= t0] = n
            if i:                                                         # a change of heart shows: a blink and a small jolt of the head
                self.blinks.append(t0 - 0.02)
                self.add("hp", -3.0 * m["energy"] * pulse(t, t0 + 0.08, 0.12, 0.35))
        self.mood_face, self.body = out, body
        self.energy = body["energy"]

    # ------------------------------------------------------------ moving about
    def put(self, t, xy, yaw=None):
        """Stand here from this moment on (a cut, not a walk)."""
        m = self.t >= t - 1e-6
        self.xy[m] = xy
        self.since = t
        if yaw is not None:
            self.yaw[m] = yaw

    def turn(self, t, yaw, sec=0.45, step=True):
        """Turn the whole body to a direction (0 = the audience, + = screen right). Little steps come by themselves."""
        t = max(t, self.since)
        y0 = self.yaw[self.at(t)]
        d = wrap(yaw - y0)
        sec = max(0.25, sec * (0.6 + abs(float(np.max(np.abs(d)))) / 120))
        w = ss(t, t + sec, self.t)
        self.yaw = np.where(self.t >= t, y0 + d * w, self.yaw)
        big = float(np.max(np.abs(d)))
        if step and big > 14 and self.kind in ("biped", "critter") and self.gait != "hover":
            n = 2 if big < 100 else 4
            for i in range(n):
                a, b = t + sec * i / n, t + sec * (i + 1) / n
                self.add("fz" + "LR"[(i + (d.mean() if np.ndim(d) else d) < 0) % 2], 0.05 * self.H * pulse(self.t, (a + b) / 2, (b - a) / 2, (b - a) / 2))
                self.steps.append((b, "turn"))
            self.add("lift", 0.012 * self.H * np.abs(np.sin(np.pi * n * np.clip((self.t - t) / sec, 0, 1))))
        return t + sec

    def travel(self, pts, t0, t1, style="walk", face=None):
        """Go along points between two moments; the feet never slide. face: direction to stand in afterwards."""
        t = self.t
        start = self.xy[self.at(t0)]
        P = np.vstack([start[None], np.asarray(pts, float).reshape(-1, 2)])
        if len(P) > 2:                                                    # round the corners
            for _ in range(3):
                Q = np.vstack([P[:-1] * 0.75 + P[1:] * 0.25, P[:-1] * 0.25 + P[1:] * 0.75])
                k = len(P) - 1
                Q = np.stack([Q[:k], Q[k:]], 1).reshape(-1, 2)
                P = np.vstack([P[:1], Q, P[-1:]])
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        L = d[-1]
        if L < 1e-3:
            return t1
        T = t1 - t0
        r = min(0.30 / T, 0.35) if style != "run" else min(0.22 / T, 0.3)
        u = np.clip((t - t0) / T, 0, 1)
        s = np.where(u < r, u * u / (2 * r * (1 - r)), np.where(u < 1 - r, (u - r / 2) / (1 - r), 1 - (1 - u) ** 2 / (2 * r * (1 - r))))
        dist = L * s
        at = lambda q: np.stack([np.interp(q, d, P[:, i]) for i in (0, 1)], -1)
        e = 0.02 * L
        tan = at(np.minimum(dist + e, L)) - at(np.maximum(np.minimum(dist + e, L) - 2 * e, 0))
        H = np.degrees(np.arctan2(tan[:, 0], -tan[:, 1]))
        a = max(t0 - 0.16, self.since)
        y0 = self.yaw[self.at(max(t0 - 0.05, a))]
        w = ss(a, t0 + 0.22, t)
        self.yaw = np.where(t >= a - 1e-6, y0 + wrap(H - y0) * w, self.yaw)
        self.xy = np.where((t >= t0)[:, None], at(dist), self.xy)
        go = keys(t, (t0 - 0.04, 0), (t0 + 0.14, 1), (t1 - 0.16, 1), (t1 + 0.06, 0))
        self._gait(dist / self.size, go, style, t0, t1, L / self.size)
        if face is not None:
            self.turn(t1 - 0.12, face, 0.4)
        return t1

    def fling(self, to, t0, t1, height=1.2, turns=1):
        """Thrown through the air, backwards and head over heels. Lands on the back at 0.8 of the time, slides a little, stays down for a moment and gets up by itself."""
        t, T, H, z = self.t, t1 - t0, self.H, self.size
        p, q, c = self.xy[self.at(t0)].copy(), np.asarray(to, float), t0 + 0.8 * T
        d = q - p
        f = -d / max(float(np.hypot(*d)), 1e-6)                           # the face stays where the blow came from
        yaw = float(np.degrees(np.arctan2(f[0], -f[1])))
        self.turn(t0 - 0.05, yaw, 0.15, step=False)
        if self.gait == "glide":                                          # a snail goes over sideways, see _pose
            f = self._side(yaw) * np.array([-f[1], f[0]])
        u = np.clip((t - t0) / (c - t0), 0, 1)
        down = keys(t, (c, 1), (t1 + 0.6, 1), (t1 + 1.3, 0, "smooth"))
        tilt = np.where(t < c, -(84 + 360 * turns) * u, -84 * down)
        a, mid, low = np.radians(tilt), 0.5 * H, self._bed()
        go = keys(t, (t0, 0), (c, 0.86, "lin"), (t1, 1, "out"))[:, None]
        belly = p + (q - f * np.sin(np.radians(84)) * mid * z - p) * go   # it turns about the belly, not about the feet
        air = (t >= t0) & (t < t1)
        self.xy = np.where(air[:, None], belly - f * (np.sin(a) * mid * z)[:, None], np.where((t >= t1)[:, None], q, self.xy))
        over = mid + (low + mid * np.cos(np.radians(84)) - mid) * u + 4 * height * u * (1 - u) - mid * np.cos(a)
        self.add("lift", np.where(t < c, np.where(t >= t0, over, 0), low * down + 0.09 * height * pulse(t, c + 0.09 * T, 0.09 * T, 0.09 * T)))
        self.add("tilt", tilt)
        w = keys(t, (t0 - 0.02, 0), (t0 + 0.09, 1), (c, 1), (c + 0.25, 0.3), (t1 + 0.6, 0.2), (t1 + 1.0, 0))
        k = np.sin(2 * np.pi * 3.2 * (t - t0)) * np.clip((c + 0.1 - t) / 0.2, 0, 1)
        self.add("bend", 15 * w)
        self.add("hp", 9 * w)
        for s, m in (("L", 1), ("R", -1)):                                # arms and legs come behind
            self.arm(s, w, np.stack([0.60 + 0 * k, 0.70 + 0 * k, 0.40 + 0.45 * m * k], -1), np.stack([0.45 + 0 * k, 0.75 + 0 * k, 0.40 + 0.60 * m * k], -1), 0, "open")
            self.add("fy" + s, -0.34 * self.leg * w)
            self.add("fz" + s, (0.26 + 0.20 * m * k) * self.leg * w)
        self.mark("whoosh", t0, length=c - t0)
        self.mark("thud", c)
        return t1

    def _gait(self, dist, go, style, t0, t1, L):
        t, H = self.t, self.H
        if self.kind == "wheels":
            r = self.info["wheels"]
            self.wheel = self.wheel + np.degrees(dist / r)
            v = np.gradient(dist, t)
            a = np.gradient(v, t)
            self.add("bend", np.clip(-1.3 * spring(a, freq=2.2, damp=0.3), -7, 7))
            self.add("lift", 0.006 * np.abs(np.sin(dist * 9)) * go + 0.004 * np.sin(t * 47) * go)
            self.mark("engine", t0, length=t1 - t0)
            return
        if self.kind == "float" or self.gait == "hover":
            self.add("tilt", (13 if style != "run" else 24) * go)
            self.add("hp", (-9 if style != "run" else -17) * go)
            self.add("lift", 0.05 * H * np.sin(2 * np.pi * 1.2 * (t - t0)) * go)
            for s in "LR":
                self.add("fy" + s, 0.10 * H * go)
            self.mark("buzz" if self.gait == "hover" else "whoosh", t0, length=t1 - t0)
            return
        if self.kind == "crawl":                                          # a wave runs through the body and carries it along
            lam = 0.50 * H
            ph = dist / lam
            self.phase = self.phase + ph
            self.going = np.maximum(self.going, np.clip(go, 0, 1))
            k = 1.0 if self.gait == "crawl" else 0.35
            self.add("bob", -0.030 * H * k * (0.5 + 0.5 * np.cos(2 * np.pi * ph)) * go)
            self.add("sq", 0.045 * k * np.sin(2 * np.pi * ph) * go)
            self.add("bend", (9 + 7 * k * np.sin(2 * np.pi * ph)) * go * (1.5 if style == "run" else 1))
            self.add("hp", (-6 - 6 * k * np.sin(2 * np.pi * (ph - 0.12))) * go * (1.4 if style == "run" else 1))
            for s, q in (("L", 1), ("R", -1)):
                f = q * np.sin(2 * np.pi * ph)
                self.arm(s, go * 0.85 * (1 - 0.8 * self.free[s]), stack(0.55, 0.45 + 0.35 * f, -0.60), stack(0.25, 0.80, -0.10 + 0.3 * f), busy=False)
            self.steps += [(float(np.interp(q, dist, t)), "crawl") for q in np.arange(lam * 0.4, L, lam)]
            return
        if self.kind == "hop":                                            # no legs: spring along
            hop = 0.42 * H * (1.5 if style == "run" else 1)
            n = max(1, int(round(L / hop)))
            T = (t1 - t0) / n
            for i in range(n):
                self._leap(t0 + i * T, t0 + (i + 1) * T, 0.20 if style != "run" else 0.28)
            return
        if self.kind == "quad":
            st = 0.42 * H
            for s, off in (("leg_f.L", 0), ("leg_b.R", 0.12), ("leg_f.R", 0.5), ("leg_b.L", 0.62)):
                self.add(s, 15 * np.sin(2 * np.pi * (dist / st + off)) * go)
            self.add("lift", 0.012 * H * np.abs(np.sin(2 * np.pi * dist / st)) * go)
            self.add("hp", 3 * np.sin(4 * np.pi * dist / st) * go)
            n = int(L / (st / 2))
            self.steps += [(float(np.interp((k + 0.5) * st / 2, dist, t)), "heavy") for k in range(n)]
            return
        if self.kind == "critter" or style == "waddle":
            from .motion import waddle
            st = 0.60 * H if style != "run" else 0.80 * H
            w = waddle(dist, st, 0.095 * H, 0.055 * H, 9.0, go * (1.2 if style == "run" else 1))
            for s in "LR":
                self.add("fy" + s, w[f"foot.{s}"]["loc"][:, 1])
                self.add("fz" + s, w[f"foot.{s}"]["loc"][:, 2])
                self.add("fp" + s, w[f"foot.{s}"]["rot"][:, 0])
            self.add("bob", w["bob"])
            self.add("roll", w["sway"])
            self.add("cr", -0.45 * w["sway"])
            self.add("hr", -0.65 * w["sway"])
            self.add("bend", (7 if style != "run" else 14) * go)
            sw = w["swing"]
            for s, k in (("L", 1), ("R", -1)):
                self.arm(s, go * 0.9 * (1 - 0.8 * self.free[s]), stack(0.85, 0.15 + 0.45 * k * -sw, -0.35 + 0.2 * np.abs(sw)), stack(0.75, 0.35 + 0.35 * k * -sw, 0.1), busy=False)
            self.steps += [(float(np.interp(q, dist, t)), "step") for q in np.arange(st * 0.25, L, st / 2)]
            return
        leg = self.leg
        S = dict(walk=dict(st=1.60, stance=0.60, lift=0.13, bob=0.035, sway=3.5, lean=3, arm=30, elbow=20, twist=7, low=0.03),
                 run=dict(st=2.55, stance=0.36, lift=0.34, bob=0.10, sway=3.0, lean=13, arm=48, elbow=95, twist=11, low=0.07),
                 sneak=dict(st=1.15, stance=0.66, lift=0.34, bob=0.05, sway=5.0, lean=20, arm=8, elbow=60, twist=5, low=0.17),
                 march=dict(st=1.45, stance=0.55, lift=0.50, bob=0.05, sway=2.0, lean=-5, arm=58, elbow=12, twist=8, low=0.01),
                 skip=dict(st=1.90, stance=0.48, lift=0.42, bob=0.16, sway=6.0, lean=2, arm=52, elbow=45, twist=10, low=0.03),
                 tired=dict(st=1.15, stance=0.66, lift=0.07, bob=0.03, sway=7.0, lean=16, arm=12, elbow=6, twist=5, low=0.08),
                 sad=dict(st=1.10, stance=0.66, lift=0.06, bob=0.02, sway=3.0, lean=9, arm=9, elbow=5, twist=3, low=0.04),
                 strut=dict(st=1.55, stance=0.60, lift=0.20, bob=0.05, sway=8.0, lean=-7, arm=36, elbow=40, twist=13, low=0.0))[style]
        stride = S["st"] * leg * (1 if leg > 0.3 * H else 1 + 0.35 * (0.3 - leg / H) / 0.3)
        A = stride * S["stance"] / 2
        ph = dist / stride + 0.12
        toe = 0.24 * self.u
        for s, off in (("L", 0.0), ("R", 0.5)):
            p = np.mod(ph + off, 1.0)
            st = S["stance"]
            on = p < st
            k = np.clip((p - st) / (1 - st), 0, 1)
            e = k * k * (3 - 2 * k)
            y = np.where(on, -A + 2 * A * p / st, A - 2 * A * e)
            up = np.where(on, 0, np.sin(np.pi * np.clip(k, 0, 1)) ** 1.2 * S["lift"] * leg)
            heel = np.where(on, 34 * ss(0.62, 1.0, p / st) - 14 * ss(0.14, 0.0, p / st), 34 * (1 - ss(0, 0.45, k)) - 14 * ss(0.62, 1.0, k))
            self.add("fy" + s, y * go)
            self.add("fz" + s, (up + toe * np.sin(np.radians(np.clip(heel, 0, None))) * 0.8) * go)
            self.add("fp" + s, heel * go)
        mid = S["stance"] / 2
        bob = -S["bob"] * leg * np.cos(4 * np.pi * (ph - 0.04)) if style not in ("run", "skip") else S["bob"] * leg * np.cos(4 * np.pi * (ph - mid) + np.pi)
        self.add("bob", (bob - S["low"] * leg - min(A * A / (2 * leg), 0.10 * leg)) * go)
        self.add("roll", S["sway"] * np.cos(2 * np.pi * (ph - mid)) * go * 0.7)
        self.add("cr", -S["sway"] * np.cos(2 * np.pi * (ph - mid)) * go * 0.8)
        self.add("sx", 0.05 * leg * np.cos(2 * np.pi * (ph - mid)) * go)
        self.add("twist", -S["twist"] * np.cos(2 * np.pi * ph) * go)
        self.add("cy", 1.7 * S["twist"] * np.cos(2 * np.pi * ph) * go)
        self.add("hy", -0.7 * S["twist"] * np.cos(2 * np.pi * ph) * go)
        self.add("bend", S["lean"] * go)
        self.add("hp", (-0.65 * S["lean"] + 2.0 * np.cos(4 * np.pi * (ph - 0.10))) * go)
        stop = wobble(t, t1 - 0.05, 2.6, 6.0)
        self.add("bend", (6 if style == "run" else 2.5) * stop)
        self.add("hp", -(4 if style == "run" else 2) * stop)
        for s, off in (("L", 1.0), ("R", -1.0)):
            f = np.radians(-S["arm"] * np.cos(2 * np.pi * ph) * off + (6 if style != "run" else -4))
            q = f + np.radians(S["elbow"] * (0.75 + 0.25 * np.sin(f)))
            out = 0.30 if style != "sneak" else 0.35
            o2 = self._relaxed()
            w = go * (1 - 0.85 * self.free[s])
            if style == "sneak":
                self.arm(s, w, stack(0.40, 0.55 + 0.1 * np.sin(f * 4), -0.75), stack(0.05, 0.75, 0.62 + 0.3 * np.sin(4 * f)), 0, "relaxed", busy=False)
            else:
                self.arm(s, w, stack(max(out, o2), np.sin(f), -np.cos(f)), stack(0.10 if style != "run" else -0.05, np.sin(q), -np.cos(q)), 0, "fist" if style in ("run", "march") else "relaxed", busy=False)
        half = stride / 2
        self.steps += [(float(np.interp(q, dist, t)), style) for q in np.arange(half * (1 - 0.24) % half, L - 0.02 * leg, half)]

    def _relaxed(self):
        """How far the arms stay away from the body when they hang."""
        return self.info.get("relax", {"person": 0.30, "animal": 0.55, "thing": 0.55}.get(self.info.get("figure"), 0.62 if self.kind == "critter" else 0.4))

    # ------------------------------------------------------------ sitting, lying
    def sit(self, t0, t1, seat=None, sec=0.55):
        """Sit down at t0 (on the ground, or on something `seat` high) and stay until t1."""
        w = keys(self.t, (t0, 0), (t0 + sec, 1, "smooth"), (max(t1 - sec, t0 + sec), 1), (max(t1, t0 + 2 * sec), 0)) if t1 is not None else ss(t0, t0 + sec, self.t)
        hz = self.rest["hips"][2, 3] if "hips" in self.rest else 0
        low = (0.10 * self.H if self.kind == "biped" else 0.03 * self.H) if seat is None else seat / self.size + 0.05 * self.H
        self.add("bob", -(hz - low) * w if self.kind == "biped" else -0.03 * self.H * w)
        fwd = self.leg * (0.92 if seat is None else 0.52)
        if self.gait == "hover":
            self.add("lift", -0.16 * self.H * w)
        for s, k in (("L", 1), ("R", -1)):
            self.add("fy" + s, -fwd * w)
            self.add("fx" + s, k * 0.10 * self.leg * w)
            self.add("fp" + s, (-46 if seat is None else 0) * w)
            self.arm(s, 0.85 * w, (0.42, 0.22, -0.88), (0.02, 0.62, -0.72), 0, "relaxed", busy=False)
        self.add("bend", 26 * pulse(self.t, t0 + sec * 0.5, sec * 0.5, sec * 0.5))
        self.add("sq", -0.10 * wobble(self.t, t0 + sec, 3.5, 7))
        self.seated = np.maximum(self.seated, w)
        self.mark("sit", t0 + sec)
        return t0 + sec

    def lie(self, t0, t1, sec=0.8):
        """Lie down on the back."""
        w = keys(self.t, (t0, 0), (t0 + sec, 1, "smooth"), (max(t1 - sec, t0 + sec), 1), (max(t1, t0 + 2 * sec), 0)) if t1 is not None else ss(t0, t0 + sec, self.t)
        self.add("tilt", -86 * w)
        self.add("lift", self._bed(0.17) * w)
        for s in "LR":
            self.arm(s, 0.9 * w, (0.55, 0.05, -0.83), (0.35, 0.2, -0.9), 0, "relaxed", busy=False)
        self.seated = np.maximum(self.seated, w)
        return t0 + sec

    # ------------------------------------------------------------ talking and looking
    def speak(self, t, line, power=1.0):
        """line: the answer of speech.line. Lips, and with them small nods, brows and hands on the strong syllables."""
        self.lines.append((float(t), line, power))

    def _speak(self):
        t = self.t
        self.talking = np.zeros(self.F)
        for t0, d, power in self.lines:
            x = (t - t0) * 96
            c = {k: np.interp(x, np.arange(len(d[k])), d[k], left=0, right=0) for k in ("open", "ooh", "wide", "press", "loud")}
            amount = power * (2.2 if self.kind == "quad" else 1.0)
            self.mouth(open=0.95 * amount * c["open"], ooh=0.85 * amount * c["ooh"], stretch=0.45 * amount * c["wide"], press=0.7 * amount * c["press"])
            on = ss(t0 - 0.12, t0 + 0.10, t) * (1 - ss(t0 + d["seconds"] - 0.05, t0 + d["seconds"] + 0.30, t))
            self.talking = np.maximum(self.talking, on)
            L = np.convolve(np.asarray(d["loud"]), np.hanning(17) / 8, "same")
            peaks, last = [], -1
            for i in range(4, len(L) - 4):
                if L[i] == L[i - 4:i + 5].max() and L[i] > 0.45 and i / 96 - last > 0.42:
                    last = i / 96
                    peaks.append((last, L[i]))
            rng = np.random.default_rng(int(t0 * 100) + self.seed)
            e = np.interp(t0, t, self.energy)
            beat = {s: np.zeros(self.F) for s in "LR"}
            side = rng.integers(0, 2)
            for i, (a, v) in enumerate(peaks):
                b = t0 + a
                self.add("hp", rng.uniform(2.5, 5.5) * e * v * pulse(t, b, 0.12, 0.26))
                self.add("hr", rng.uniform(-4, 4) * e * pulse(t, b, 0.20, 0.45))
                self.add("hy", rng.uniform(-5, 5) * e * pulse(t, b, 0.22, 0.5))
                self.mouth(brow=0.28 * v * pulse(t, b, 0.10, 0.30) * (i % 2 == 0))
                beat["LR"[(side + i // 2) % 2]] += pulse(t, b, 0.13, 0.28) * v
                self.add("bend", 1.2 * e * pulse(t, b, 0.14, 0.3))
            for s in "LR":                                                # hands talk along unless they have work to do
                if self.kind in ("biped", "critter"):
                    w = on * np.clip(0.30 + 0.38 * e, 0, 0.9) * (1 - self.free[s]) * (1 if len(peaks) > 1 else 0.4)
                    k = beat[s] * 0.55
                    self.arm(s, w, stack(self._relaxed() + 0.10, 0.32, -0.85), stack(0.28 + 0.25 * k, 0.80, 0.12 + 0.75 * k), 55, "relaxed", busy=False)

    def look(self, t, target, head=1.0):
        """From this moment look at a point (x, y, z), a function t -> points, another Performer, or None (straight ahead)."""
        self.gaze.append((float(t), target, head))

    def _target(self, g):
        if g is None:
            return None
        if isinstance(g, Performer):
            return g.eyes()
        if callable(g):
            return np.asarray(g(self.t), float)
        return np.broadcast_to(np.asarray(g, float), (self.F, 3))

    # ------------------------------------------------------------ putting it together
    def begin(self):
        """Resting pose, breath and the mood's posture: everything else is laid over this."""
        t, H = self.t, self.H
        self._feel()
        b, e = self.body, self.energy
        o = self._relaxed()
        d = b["drop"]
        lim, rdy = np.clip(d, 0, 1), np.clip(-d, 0, 1)
        for s in "LR":
            k = 1 if s == "L" else -1
            sway = drift(t, 0.22, self.seed * 7 + (3 if s == "L" else 5))
            self.U[s] = unit(stack(o - 0.10 * lim + 0.16 * rdy + 0.02 * sway, 0.02 + 0.10 * rdy, -0.94 + 0.10 * rdy))
            self.W[s] = unit(stack(o * 0.72 - 0.08 * lim - 0.12 * rdy, 0.26 - 0.14 * lim + 0.60 * rdy + 0.04 * sway, -0.93 + 0.62 * rdy))
        rate = 0.32 + 0.16 * e
        ph = 2 * np.pi * np.cumsum(rate) * (t[1] - t[0]) + self.seed
        br = np.sin(ph)
        self.add("breath", br * (0.6 + 0.5 * e))
        self.add("cp", b["chest"] * 0.7)
        self.add("bend", b["chest"] * 0.3)
        self.add("hp", b["head"] - 0.8 * br)
        q = self.seed * 13
        amp = 0.6 + 0.6 * e
        self.add("sx", 0.014 * H * drift(t, 0.13, q + 1) * amp * (self.kind in ("biped", "critter")))
        self.add("roll", 1.3 * drift(t, 0.13, q + 1) * amp)
        self.add("cr", -1.0 * drift(t, 0.13, q + 1) * amp)
        self.add("hr", 2.0 * drift(t, 0.17, q + 2) * amp)
        self.add("hy", 2.4 * drift(t, 0.15, q + 3) * amp)
        if self.gait == "hover":
            self.add("lift", 0.16 * H + 0.045 * H * drift(t, 0.45, q + 4) + 0.02 * H * np.sin(2 * np.pi * 0.9 * t + self.seed))
            for s in "LR":
                self.add("fp" + s, 26)
                self.add("fz" + s, -0.015 * H)
        if self.kind == "float":
            self.add("lift", 0.035 * H * np.sin(2 * np.pi * 0.4 * t + self.seed) + 0.03 * H)
            self.add("bank", 3 * np.sin(2 * np.pi * 0.23 * t + self.seed))

    def act(self, name, t0, sec=None, target=None, side=None, power=1.0):
        """Play an action of the list ACTIONS. Returns the moment it ends."""
        n = ALIAS.get(str(name), str(name))
        if n not in ACTIONS:
            raise ValueError(f"Unknown action '{name}'. There is: {', '.join(sorted(ACTIONS))}")
        sec = sec or ACTIONS[n]
        if side is None:
            side = "L"
            if target is not None:
                q = np.asarray(target(self.t)[self.at(t0)] if callable(target) else (target.xy[self.at(t0)] if isinstance(target, Performer) else target), float)[:2] - self.xy[self.at(t0)]
                side = "L" if wrap(np.degrees(np.arctan2(q[0], -q[1])) - self.yaw[self.at(t0)]) >= 0 else "R"
        if self.kind == "quad":
            return self._quad(n, t0, sec)
        getattr(self, "_" + n)(t0, t0 + sec, side, target, power)
        return t0 + sec

    def eyes(self):
        """World position between the eyes at every frame (before gaze is added)."""
        if self.settled and getattr(self, "_eyes", None) is not None:
            return self._eyes
        e = np.array(self.info.get("eyes", (0, -0.2 * self.H, 0.75 * self.H)), float) * [0, 1, 1]
        self._eyes = self.follow("head" if "head" in self.rest else "root", e)
        return self._eyes

    def follow(self, bone, p, pose=None):
        """World position of a rest-space point carried by a bone."""
        return self.actor.point(pose or self._pose(), bone, p, self.F) * self.size

    def matrix(self, bone):
        """World matrices of a bone in the finished pose (scale of the character left out)."""
        M = self.actor.rig.fk(self.pose, bone, self.F) @ np.linalg.inv(self.rest[bone])[None]
        M = M.copy()
        M[:, :3, 3] *= self.size
        return M

    def grip(self, side="L"):
        """Where a held thing sits: positions (F,3) and rotations (F,3,3) of the palm, or the middle of both hands for side='B'."""
        if side == "B":
            a, b = self.grip("L"), self.grip("R")
            M = self.matrix("spine")[:, :3, :3]
            return (a[0] + b[0]) / 2, M / np.linalg.norm(M, axis=1, keepdims=True)
        h = self.rest[f"hand.{side}"]
        d = unit(h[:3, 1])
        k = 1 if side == "L" else -1
        hs = self.info.get("hand", 0.16 * self.H)
        p = h[:3, 3] + d * hs * 0.55 + np.array([-k * 0.18, -0.05, 0]) * hs
        M = self.matrix(f"hand.{side}")
        R = M[:, :3, :3] / np.linalg.norm(M[:, :3, :3], axis=1, keepdims=True)
        return np.einsum("fij,j->fi", M[:, :3, :3], p) * self.size + M[:, :3, 3], R @ about((0, 1, 0), 0) @ self._upright(d)

    @staticmethod
    def _upright(d):
        """Turns a thing so that its own Z stands across the fingers when the arm hangs at rest."""
        return aim((0, 0, -1), np.asarray(d)[None])[0]

    def _pose(self):
        """Body channels without gaze, ears and hair."""
        F, H, g = self.F, self.H, self.g
        z = self.ground(self.xy[:, 0], self.xy[:, 1]) / self.size + g("lift")
        tilt, bank = g("tilt"), g("bank")
        if self.gait == "glide":                                          # with a house on the back nobody falls on the back
            tilt, bank = np.maximum(tilt, 0), bank + self._over() * np.minimum(tilt, 0)
        pose = {"root": dict(loc=stack(self.xy[:, 0] / self.size, self.xy[:, 1] / self.size, z), rot=stack(tilt, bank, self.yaw))}
        if self.kind == "quad":
            pose["body"] = dict(loc=stack(0, 0, g("bob")), rot=stack(g("bend"), g("roll"), 0))
            pose["neck"] = dict(rot=stack(0.35 * g("hp"), 0.4 * g("hr"), 0.4 * g("hy")))
            pose["head"] = dict(rot=stack(0.65 * g("hp"), 0.6 * g("hr"), 0.6 * g("hy")))
            for s in ("leg_f.L", "leg_f.R", "leg_b.L", "leg_b.R"):
                pose[s] = dict(rot=stack(g(s), 0, 0))
            return pose
        br = g("breath")
        pose["hips"] = dict(loc=stack(g("sx"), g("sy"), g("bob")), rot=stack(g("bend"), g("roll"), g("twist")), scale=squash(g("sq") + 0.008 * br))
        pose["spine"] = dict(rot=stack(g("cp"), g("cr"), g("cy")), scale=stack(1 + 0.012 * br, 1 + 0.022 * br, 1 + 0.004 * br))
        pose["head"] = dict(rot=stack(g("hp"), g("hr"), g("hy")))
        if self.kind == "wheels":
            for b in self.rest:
                if b.startswith("wheel."):
                    pose[b] = dict(rot=stack(self.wheel, 0, 0))
            return pose
        for s, k in (("L", 1), ("R", -1)):
            m = np.array([k, -1, 1])
            up, fo, ha = (unit(self.rest[f"{b}.{s}"][:3, 1]) for b in ("arm", "fore", "hand"))
            RA = aim(up, self.U[s] * m)
            RF = aim(fo, np.einsum("fji,fj->fi", RA, self.W[s] * m))
            tw = -k * self.palm[s]
            curl = 0.15 if self.info.get("wings") and self.info.get("figure") == "animal" else 1.0     # flippers and wings have no fingers to bend
            pose[f"arm.{s}"] = dict(R=RA, loc=stack(0, 0, g("shrug") * H))
            e, h = (np.linalg.norm(self.rest[f"{b}.{s}"][:3, 3] - self.rest[f"{a}.{s}"][:3, 3]) for a, b in (("arm", "fore"), ("fore", "hand")))
            pose[f"fore.{s}"] = dict(R=RF @ about(fo, 0.35 * tw), loc=(self.long[s] * e)[:, None] * up)
            pose[f"hand.{s}"] = dict(R=about(ha, 0.65 * tw) @ about(np.cross(ha, (0, 0, 1)), curl * g("wrist" + s)), loc=(self.long[s] * h)[:, None] * fo)
            if f"ix1.{s}" in self.rest:
                d1, d2 = unit(self.rest[f"ix1.{s}"][:3, 1]), unit(self.rest[f"ix2.{s}"][:3, 1])
                hinge = unit(np.cross(d1, d2))
                palm = np.cross(hinge, d1)
                for tag, j, (a1, a2) in (("ix", 0, (78, 92)), ("fg", 1, (80, 96)), ("th", 2, (46, 58))):
                    ax = hinge if tag != "th" else unit(np.cross(unit(self.rest[f"th1.{s}"][:3, 1]), unit(palm + 0.7 * d1)))
                    pose[f"{tag}1.{s}"] = dict(R=about(ax, curl * a1 * self.hand[s][:, j]))
                    pose[f"{tag}2.{s}"] = dict(R=about(ax, curl * a2 * self.hand[s][:, j]))
            pose[f"foot.{s}"] = dict(loc=stack(g("fx" + s), g("fy" + s), g("fz" + s)), rot=stack(g("fp" + s), 0, g("ft" + s)))
        return pose

    def compose(self):
        """Gaze, blinks, ears, hair, face: call once after everything has been asked for."""
        t, F = self.t, self.F
        self._speak()
        pose = self._pose()
        self._gaze(pose)
        hands.off(self)
        pose = self._pose()
        # eyes
        look = np.zeros((F, 2))
        gz = self._gz
        for i, (t0, tgt, head) in enumerate(gz):
            w = ss(t0 - 0.06, t0 + 0.09, t) if i else np.ones(F)
            v = np.zeros((F, 2)) if tgt is None else self.actor.aim(pose, tgt / self.size, F)
            look = look * (1 - w)[:, None] + v * w[:, None]
        saccade = np.zeros((F, 2))
        rng = np.random.default_rng(self.seed + 11)
        x = t[0]
        while x < t[-1]:                                                  # living eyes never stand still
            n = rng.uniform(0.5, 1.6)
            saccade[(t >= x) & (t < x + n)] = rng.normal(0, 1.1, 2)
            x += n
        look = look + saccade + self.mood_face["look"]
        # blinks
        b, rng = [x for x in self.blinks], np.random.default_rng(self.seed + 12)      # dice of their own: the length of the scene changes nothing
        x = t[0] + rng.uniform(0.6, 2.2)
        while x < t[-1]:
            b.append(x)
            x += rng.uniform(1.8, 4.6)
        from .anim import blink as shut_
        wide = np.interp(sorted(b), t, self.mood_face["lids"].mean(1)) if b else []
        bl = shut_(t, *[a for a, w in zip(sorted(b), wide) if w < 1.38])
        for a, z in self.shut:                                            # eyes kept closed for a while
            bl = np.maximum(bl, ss(a - 0.07, a, t) * (1 - ss(z, z + 0.12, t)))
        f = {k: v.copy() for k, v in self.mood_face.items() if k != "look"}
        quiet = 1 - 0.55 * np.clip(self.talking, 0, 1)
        out = {}
        for k in ("smile", "frown", "open", "wide_open", "ooh", "stretch", "puff", "press"):
            v = f.pop(k).mean(1)
            out[k] = np.clip(v * (quiet if k in ("smile", "frown", "stretch", "press", "wide_open", "open", "ooh") else 1) + self.face.get(k, 0.0), -0.2, 1.5)
        if self.info.get("mouth_shapes"):
            out = {k: v for k, v in out.items() if k in self.info["mouth_shapes"]}
        for k in ("lids", "lid_lo", "lid_tilt", "brow", "brow_tilt", "brow_in"):
            out[k] = f[k] + np.asarray(self.face.get(k, np.zeros(F)))[:, None]
        out["lids"] = np.clip(out["lids"] * self.info.get("lids", 1.0), 0, 1.7)      # some look a little sleepy by nature
        out["pupil"] = np.clip(f["pupil"].mean(1) + self.face.get("pupil", 0.0), 0.2, 0.8)
        out["blink"], out["look"] = bl, look
        self.look_, self.out = look, out
        self.pose = pose
        self._skirt(pose)
        self._chain(pose)
        self._flaps(pose)
        self._loose(pose)
        self._eyes = None

    FRONT = 90.0

    def head_turn(self, y, chest, head=1.0):
        """How far the head follows a gaze (degrees), given what is missing from the chest to the target. As on a stage nobody turns the face
        away from the audience, unless the body stands that way already."""
        y = 62 * np.tanh(0.68 * np.asarray(y, float) / 62) * head
        c = wrap(chest)
        lim = np.maximum(self.FRONT, np.abs(c))
        return np.clip(c + y, -lim, lim) - c

    def _gaze(self, pose):
        """Turn the head towards what the eyes look at: eyes first, then the head, a blink on big turns."""
        t, F = self.t, self.F
        ks = sorted(self.gaze, key=lambda g: g[0])
        if not ks or ks[0][0] > t[0]:
            ks.insert(0, (t[0], None, 1.0))
        eye = self.actor.point(pose, "head", np.array(self.info.get("eyes", (0, -0.2 * self.H, 0.75 * self.H)), float) * [0, 1, 1], F) * self.size
        chest = self.yaw + self.g("twist") + self.g("cy")
        hy, hp = np.zeros(F), np.zeros(F)
        self._gz = []
        for i, (t0, tgt, head) in enumerate(ks):
            q = self._target(tgt)
            self._gz.append((t0, q, head))
            if q is None:
                y, p = np.zeros(F), np.zeros(F)
            else:
                d = q - eye
                y = wrap(np.degrees(np.arctan2(d[:, 0], -d[:, 1])) - chest)
                p = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
                y = self.head_turn(y, chest, head)
                p = 26 * np.tanh(0.55 * p / 26) * head
            w = ss(t0, t0 + 0.34, t) if i else np.ones(F)
            if i:
                j = self.at(t0 + 0.2)
                if abs(y[j] - hy[self.at(t0 - 0.05)]) > 22:
                    self.blinks.append(t0 + 0.05)
                    self.add("hp", 3.5 * pulse(t, t0 + 0.14, 0.14, 0.18))       # the head dips a little on the way
            hy, hp = hy * (1 - w) + y * w, hp * (1 - w) + p * w
        k = 1 - 0.8 * np.clip(np.abs(self.g("tilt")) / 60, 0, 1)
        self.add("hy", hy * k * 0.88)
        self.add("cy", hy * k * 0.12)
        self.add("hp", -hp * k)

    def touch(self, side, w, spot, palm=None, dx=0.0, off=0.0, near=1.8, must=False):
        """This gesture belongs to a spot on the head (hands.SPOTS). The directions given to arm() lead there for somebody built like a child. Where they end inside the head (short arms,
        big head) or farther than `near` from the spot, hands.py lays the hand on it. palm: "in" on the skin, "out" its back on it, None as arm() says; dx: aside, off: that far in front
        of the skin; near, dx and off in hands. must: even the stumps of a snail get there."""
        self.touches.append(dict(side=side, w=np.broadcast_to(np.asarray(w, float), (self.F,)), spot=spot, palm=palm, dx=dx, off=off, near=near, must=must))

    def _loose(self, pose):
        """Ears, tails, hair and bags trail behind the body, hang down and swing."""
        from .motion import overlap
        F, t = self.F, self.t
        moods = self.mood_name
        low = np.isin(moods.astype(str), ["sad", "cry", "afraid", "shy", "worried", "sleepy", "sleep", "bored"]).astype(float)
        glad = np.isin(moods.astype(str), ["happy", "joy", "excited", "love"]).astype(float)
        sm = np.hanning(15) / np.hanning(15).sum()
        low, glad = np.convolve(np.pad(low, 7, "edge"), sm, "valid"), np.convolve(np.pad(glad, 7, "edge"), sm, "valid")
        extra = {}
        hangs = {b for c in self.info.get("dangly", []) for b in c}
        for s, k in (("L", 1), ("R", -1)):
            tw = pulse(t % (3.7 + 0.6 * k), 1.5, 0.06, 0.12) * 9
            extra[f"ear.{s}"] = stack(0, k * (24 * low - 5 * glad + tw), 0)
        wag = (self.info.get("wag", 0) * glad + self.g("wag")) * np.sin(2 * np.pi * 2.6 * t)
        extra["tail"] = stack(-8 * glad + 14 * low, 0, wag)
        o = overlap(self.actor, pose, F, 1.0, extra=extra)
        for b in list(o):
            if b in hangs and b != "tail":
                o.pop(b)
        pose.update(o)
        for chain in self.info.get("dangly", []):
            chain = [b for b in chain if b in self.rest]
            if not chain:
                continue
            par = self.actor.rig.parent[chain[0]]
            bones = self.actor.arm.data.bones
            a, z = np.array(bones[chain[0]].head_local), np.array(bones[chain[-1]].tail_local)
            Ln = max(np.linalg.norm(z - a), 1e-3)
            c = (z - a) / Ln
            M = self.actor.rig.fk(pose, par, F) @ np.linalg.inv(self.rest[par])[None]
            R = M[:, :3, :3] / np.linalg.norm(M[:, :3, :3], axis=1, keepdims=True)
            tip = np.einsum("fij,j->fi", M[:, :3, :3], z) + M[:, :3, 3]
            hang = max(0.0, -c[2])
            cw = np.einsum("fij,j->fi", R, c)
            sag = (np.array([0, 0, -1.0]) - cw * -cw[:, 2:3]) * hang * 0.8 * Ln
            sag = sag - sag[0] * 0 if hang > 0.3 else sag * 0
            rest_sag = (np.array([0, 0, -1.0]) - c * -c[2]) * hang * 0.8 * Ln if hang > 0.3 else 0
            goal = tip + sag
            lag = spring(goal, freq=2.1 / max(Ln / 0.3, 0.6) ** 0.5, damp=0.30) - tip
            d = np.einsum("fji,fj->fi", R, lag) - rest_sag
            w = np.degrees(np.cross(np.broadcast_to(c, (F, 3)), d / Ln))
            w = 58 * np.tanh(w / 58)
            n = len(chain)
            for i, b in enumerate(chain):
                q = w * (0.55 + 0.9 * i / max(n - 1, 1)) / n * 1.15
                if b.startswith("tail"):
                    q = q + stack(0, 0, wag * 0.7 * np.cos(i * 0.6)) + stack(-6 * glad + 9 * low, 0, 5 * np.sin(2 * np.pi * 0.4 * t - i * 0.8))
                if b.startswith("nose"):
                    q = q + stack(4 * np.sin(2 * np.pi * 0.35 * t - i * 0.7), 3 * np.sin(2 * np.pi * 0.27 * t - i * 0.7), 0) + stack(self.g("nose") * (0.5 + 0.3 * i), 0, 0)
                pose[b] = dict(rot=q)

    def _chain(self, pose):
        """The tail end of a crawler follows the front like a rope, humps up as it moves and catches up late in a jump."""
        ys = self.info.get("chain")
        if self.kind != "crawl" or not ys:
            return
        F, t, H = self.F, self.t, self.H
        n = len(ys)
        A = self.xy / self.size
        a = np.radians(self.yaw)
        back = np.stack([-np.sin(a), np.cos(a)], -1)
        gap = np.diff([0.0] + list(ys))
        P, D = np.zeros((F, n, 2)), np.zeros((F, n, 2))
        cl = np.cos(np.radians(np.r_[40, np.full(n - 1, 34)]))
        lively = self.energy
        for f in range(F):
            fresh = f == 0 or np.linalg.norm(A[f] - A[f - 1]) > 0.3 * H
            p, d0 = A[f], back[f]
            for i in range(n):
                if fresh:
                    d = d0
                else:
                    d = P[f - 1, i] - p
                    d = d / max(np.hypot(*d), 1e-6)
                    d = d * 0.985 + d0 * 0.015                            # straightens slowly when left alone
                    d = d / np.hypot(*d)
                    c = d @ d0
                    if c < cl[i]:                                         # joints only bend so far
                        s = np.sign(d0[0] * d[1] - d0[1] * d[0]) or 1.0
                        q = np.arccos(cl[i]) * s
                        d = np.array([d0[0] * np.cos(q) - d0[1] * np.sin(q), d0[0] * np.sin(q) + d0[1] * np.cos(q)])
                p = p + d * gap[i]
                P[f, i], D[f, i] = p, d
                d0 = d
        glad = np.isin(self.mood_name.astype(str), ["happy", "joy", "excited", "love"]).astype(float)
        sm = np.hanning(15) / np.hanning(15).sum()
        glad = np.convolve(np.pad(glad, 7, "edge"), sm, "valid")
        z0 = self.ground(self.xy[:, 0], self.xy[:, 1])
        lift = self.g("lift") + self.g("bob") * 0.3
        k = 1.0 if self.gait == "crawl" else 0.30
        Z = np.zeros((F, n))
        for i in range(n):
            late = np.interp(t - 0.045 * (i + 1), t, lift) - lift
            Z[:, i] = (self.ground(P[:, i, 0] * self.size, P[:, i, 1] * self.size) - z0) / self.size + late
            Z[:, i] += 0.13 * H * k * self.going * np.clip(np.sin(2 * np.pi * self.phase - 1.35 * (i + 1)), 0, None) ** 1.4 * (1 - 0.35 * (i == n - 1))
            Z[:, i] += 0.004 * H * np.sin(2 * np.pi * 0.35 * t - i * 0.8)
        beat = 2 * np.pi * np.cumsum((0.35 + 1.5 * glad) * np.gradient(t))
        tilt = self.g("tilt")
        lying = ss(0, 84, -tilt) if (tilt < -0.5).any() else None
        if lying is not None:                                             # where the tail begins when the front tips over
            side, a0 = self._over(), np.radians(np.clip(tilt, -84, 0))
            high = [self.rest[f"seg{i + 1}"][2, 3] for i in range(n)]
            tip, T, last = stack(0, -np.sin(a0) * high[0]), rot_xyz(stack(np.clip(tilt, -84, 0), 0, 0)).transpose(0, 2, 1), np.zeros((F, 2))
        for i in range(n):
            w = (i + 1) / n
            sway = (2.5 * lively + 9 * glad) * w ** 2 * np.sin(beat - i * 0.9) * (1 - 0.7 * self.going)
            r = P[:, i] - A
            x, y = r[:, 0] * np.cos(-a) - r[:, 1] * np.sin(-a), r[:, 0] * np.sin(-a) + r[:, 1] * np.cos(-a)
            x = x + np.radians(sway) * ys[i] * 0.8
            yaw = np.degrees(np.arctan2(D[:, i, 1], D[:, i, 0]) - np.arctan2(back[:, 1], back[:, 0]))
            hi, lo = Z[:, min(i + 1, n - 1)], Z[:, i - 1] if i else np.zeros(F)
            slope = np.degrees(np.arctan2(hi - lo, gap[i] * (2 if i < n - 1 else 1)))
            pose[f"seg{i + 1}"] = dict(loc=stack(x, y - ys[i], Z[:, i]), rot=stack(slope * 0.8, 0, wrap(yaw) + sway))
            if lying is None:
                continue
            if self.gait == "glide":                                      # on the side: whatever was bent would stick out of the ground or into it
                pose[f"seg{i + 1}"] = {k: v * (1 - lying)[:, None] for k, v in pose[f"seg{i + 1}"].items()}
                continue
            # On the back: the front comes down where the tail was, so the tail sweeps round past the audience, rolls over on the way and lies there in a curve, feet up.
            # It never goes through the ground. w = 0 is exactly the tail of somebody who stands, so nothing jumps when he falls or gets up.
            w = np.clip(spring(lying, freq=3.4 - 1.1 * i / n, damp=0.52), 0, 1.15)
            q = np.clip(w, 0, 1)
            on, last = stack(x, y) - last, stack(x, y)
            h = np.degrees(np.arctan2(-on[:, 0], on[:, 1])) * (1 - q) + side * (140 - 18 * i) * w
            tip = tip + (np.linalg.norm(on, axis=1) * (1 - q) + gap[i] * q)[:, None] * stack(-np.sin(np.radians(h)), np.cos(np.radians(h)))
            there = A + stack(tip[:, 0] * np.cos(a) - tip[:, 1] * np.sin(a), tip[:, 0] * np.sin(a) + tip[:, 1] * np.cos(a))
            floor = (self.ground(there[:, 0] * self.size, there[:, 1] * self.size) - z0) / self.size - self._bed() * np.clip(-tilt / 84, 0, 1)
            up = high[i] + Z[:, i] * (1 - q) + floor * q + 0.10 * H * (i + 1) / n * 4 * q * (1 - q)
            rest = np.array([0, ys[i], high[i]])
            pose[f"seg{i + 1}"] = dict(loc=np.einsum("fij,fj->fi", T, np.column_stack([tip, up])) - rest,
                                       R=T @ rot_xyz(stack(slope * 0.8 * (1 - q), -side * 180 * w, (wrap(yaw) + sway) * (1 - q) + side * (140 - 18 * i) * w)))

    def _flaps(self, pose):
        """Wings on bones of their own: a blur in the air, folded back on the ground."""
        t = self.t
        air = np.clip(self.g("lift") / (0.12 * self.H), 0, 1)
        fast = 7.3 if self.gait == "hover" else 2.6
        for i in range(4):
            if f"flap{i}.L" not in self.rest:
                break
            q = np.sin(2 * np.pi * fast * t + 0.7 * i + 0.4 * np.sin(2 * np.pi * 1.1 * t))
            idle = 4 * np.sin(2 * np.pi * 0.5 * t)
            for s, k in (("L", 1), ("R", -1)):
                pose[f"flap{i}.{s}"] = dict(rot=stack(0, -k * ((46 if self.gait == "hover" else 38) * q * air + idle * (1 - air)), k * 38 * (1 - air)))

    def _skirt(self, pose):
        """Swing the columns of a skirt ahead of the knees, so that legs never come through the cloth."""
        n = sum(1 for b in self.rest if b.startswith("sk") and b.endswith("1") and b[2:-1].isdigit())
        if not n or self.kind != "biped":
            return
        F, rig = self.F, self.actor.rig
        G = {b: rig.fk(pose, b, F) @ np.linalg.inv(self.rest[b])[None] for b in ("root", "hips")}
        inv = np.linalg.inv(G["hips"])
        ap = lambda M, p: np.einsum("fij,fj->fi", M[:, :3, :3], np.broadcast_to(p, (F, 3))) + M[:, :3, 3]
        L1, L2 = self.rest["sk01"][2, 3] - self.rest["sk02"][2, 3], self.rest["sk02"][2, 3] - self.info.get("knee", 0) * 0
        knees, feet = [], []
        for s in "LR":
            H, K, A = (self.rest[f"{b}.{s}"][:3, 3] for b in ("leg", "shin", "foot"))
            l1, l2 = np.linalg.norm(K - H), np.linalg.norm(A - K)
            h, a = ap(G["hips"], H), ap(G["root"], A + pose[f"foot.{s}"]["loc"])
            f = np.einsum("fij,j->fi", G["root"][:, :3, :3], np.array([0, -1.0, 0]))
            D = np.maximum(np.linalg.norm(a - h, axis=1), 1e-3)
            d = (a - h) / D[:, None]
            x = np.clip((l1 ** 2 - l2 ** 2 + D ** 2) / (2 * D), -l1, l1)
            y = np.sqrt(np.clip(l1 ** 2 - x ** 2, 0, None))
            k = h + d * x[:, None] + unit(f - np.einsum("fi,fi->f", f, d)[:, None] * d) * y[:, None]
            k, a = ap(inv, k), ap(inv, a)
            knees.append(k - H)
            feet.append(a - k)
        L2 = max(self.rest["sk02"][2, 3] - self.rest["foot.L"][2, 3], 0.05)
        up = G["hips"][:, 2, 3]
        for j in range(n):
            ph = 2 * np.pi * j / n
            nn, c = np.array([np.sin(ph), -np.cos(ph), 0.0]), np.array([0, 0, -1.0])
            near = [0.5 + 0.5 * np.clip(np.sin(ph) * k * 1.6 + 0.6, 0, 1) for k in (1, -1)]
            swing = lambda v: np.degrees(np.arctan2(v @ nn, np.maximum(-v[:, 2], -0.35 * np.abs(v @ nn)) + 1e-6))
            out = lambda A: np.max([np.maximum(q, 0) * w + np.minimum(q, 0) * 0.35 for q, w in zip(A, near)], 0)
            a1 = out([swing(q) + 5 * ss(4, 25, swing(q)) + 13 * ss(50, 85, swing(q)) for q in knees])
            a2 = out([swing(q) for q in feet])
            a1, a2 = np.maximum(a1, spring(a1, freq=2.6, damp=0.45)), np.maximum(a2, spring(a2, freq=2.2, damp=0.40))
            a1 = np.clip(a1, -30, 112)
            a2 = np.maximum(a2, np.minimum(a1, 24) * 0.5)
            hz = self.rest["sk01"][2, 3] + up - 0.0
            floor = np.degrees(np.arccos(np.clip((hz - 0.02 * self.H) / (L1 + L2), 0.05, 1.0)))      # sitting: the cloth lies on the ground
            if np.cos(ph) < 0.3:
                a1, a2 = np.maximum(a1, floor * 0.9), np.maximum(a2, floor)
            axis = np.cross(c, nn)
            pose[f"sk{j}1"], pose[f"sk{j}2"] = dict(R=about(axis, a1)), dict(R=about(axis, a2 - a1))

    # ------------------------------------------------------------ the finished performance
    def bake(self, frames, first):
        """Write frames[...] of the film from scene frame number `first` onwards (or exactly these numbers, if it is a list)."""
        sl = slice(first, first + len(frames)) if np.ndim(first) == 0 else np.asarray(first)
        cut = lambda v: v[sl] if isinstance(v, np.ndarray) and v.ndim and len(v) == self.F else v
        self.actor.bake(frames, pose={b: {k: cut(v) for k, v in ch.items()} for b, ch in self.pose.items()}, face={k: cut(v) for k, v in self.out.items()}, wind=(0.12, -0.04, 0), flutter=0.25)

    # ============================================================ actions: (start, end, side "L"/"R", target, power)
    def _toward(self, side, target, rise=0.0):
        """Direction (out, forward, up) from a shoulder to a target, in the chest's own frame."""
        k = 1 if side == "L" else -1
        if target is None:
            return np.tile((0.55, 0.75, 0.12 + rise), (self.F, 1))
        q = self._target(target)
        sh = np.array([0, 0, self.rest[f"arm.{side}"][2, 3]]) * self.size
        base = np.stack([self.xy[:, 0], self.xy[:, 1], self.ground(self.xy[:, 0], self.xy[:, 1])], -1) + sh
        d = q - base
        a = np.radians(-(self.yaw + self.g("twist") + self.g("cy")))
        x, y = d[:, 0] * np.cos(a) - d[:, 1] * np.sin(a), d[:, 0] * np.sin(a) + d[:, 1] * np.cos(a)
        v = unit(np.stack([x * k, -y, d[:, 2] + rise * np.linalg.norm(d, axis=1)], -1))
        v[:, 0] = np.maximum(v[:, 0], -0.35)
        v[:, 1] = np.maximum(v[:, 1], -0.25)
        return unit(v)

    def _wave(self, a, b, s, tg, p):
        w = self.env(a, b)
        q = np.sin(2 * np.pi * 2.7 * (self.t - a))
        self.arm(s, w, (0.86, 0.12, 0.42), stack(0.20 + 0.42 * q, 0.16, 0.95), 80, "open")
        k = 1 if s == "L" else -1
        self.add("cr", -k * (3 + 1.5 * q) * w)
        self.add("hr", k * 6 * w)

    def _point(self, a, b, s, tg, p):
        w = self.env(a, b, 0.20, 0.32)
        d = self._toward(s, tg)
        self.arm(s, w, unit(d + [0.10, 0, -0.12]), d, 0, "point")
        self.add("bend", 4 * w)
        self.add("cy", (6 if s == "R" else -6) * w)

    def _shrug(self, a, b, s, tg, p):
        w = self.env(a, b)
        self.arm("LR", w, (0.48, 0.12, -0.86), (0.74, 0.50, 0.40), 90, "open")
        self.add("shrug", 0.045 * w)
        self.add("hr", 9 * w)
        self.mouth(brow=0.5 * w, press=0.25 * w)

    def _clap(self, a, b, s, tg, p):
        w = self.env(a, b)
        q = 0.5 + 0.5 * np.cos(2 * np.pi * 3.4 * (self.t - a - 0.24))
        self.arm("LR", w, stack(0.34 + 0.12 * (1 - q), 0.60, -0.55), stack(-0.62 + 0.55 * (1 - q), 0.80, 0.42), 0, "flat")
        self.add("lift", 0.012 * self.H * np.abs(np.sin(2 * np.pi * 1.7 * (self.t - a))) * w)
        for i in range(int((b - a - 0.5) * 3.4)):
            self.mark("clap", a + 0.24 + i / 3.4)

    def _cheer(self, a, b, s, tg, p):
        w = self.env(a, b, 0.20)
        q = np.sin(2 * np.pi * 2.6 * (self.t - a))
        self.arm("LR", w, stack(0.52, 0.10, 0.82), stack(0.26 + 0.12 * q, 0.14, 0.95), 60, "fist")
        self.add("cp", -7 * w)
        self.add("hp", -8 * w)
        n = max(1, int((b - a) / 0.75))
        for i in range(n):
            self._hop(a + 0.12 + i * 0.7, a + 0.62 + i * 0.7, s, tg, 0.8 * p)

    def _celebrate(self, a, b, s, tg, p):
        self._cheer(a, b, s, tg, p)
        self._spin(a + (b - a) * 0.45, a + (b - a) * 0.9, s, tg, p)

    def _think(self, a, b, s, tg, p):
        w = self.env(a, b, 0.35, 0.4, False)
        o = "R" if s == "L" else "L"
        self.arm(s, w, (0.22, 0.62, -0.62), (-0.42, 0.42, 0.86), 20, (0.35, 0.8, 0.5))
        self.touch(s, w, "chin")
        self.arm(o, w, (0.36, 0.42, -0.82), (-0.86, 0.48, 0.06), 0, "relaxed")
        self.add("hr", (7 if s == "L" else -7) * w)
        self.add("hp", -3 * w)

    def _facepalm(self, a, b, s, tg, p):
        w = self.env(a, b, 0.22, 0.35)
        self.arm(s, w, (0.34, 0.72, 0.02), (-0.58, 0.16, 0.84), -40, "open")
        self.touch(s, w, "brow", "in", near=1.3)
        self.add("hp", 15 * w)
        self.add("hy", (-6 if s == "L" else 6) * w + 3 * np.sin(2 * np.pi * 1.6 * (self.t - a)) * w)
        self.shut.append((a + 0.15, b - 0.35))

    def _hips(self, a, b, s, tg, p):
        w = self.env(a, b, 0.25, 0.3)
        self.arm("LR", w, (0.80, -0.22, -0.56), (-0.70, 0.36, -0.56), 0, "fist")
        self.add("cp", -5 * w)

    def _explain(self, a, b, s, tg, p):
        w = self.env(a, b)
        for i, x in enumerate("LR"):
            q = np.sin(2 * np.pi * 0.95 * (self.t - a) + i * 2.0)
            self.arm(x, w, stack(0.42, 0.34, -0.84), stack(0.48 + 0.18 * q, 0.76, 0.24 + 0.32 * q), 75, "open")
        self.add("hr", 4 * np.sin(2 * np.pi * 0.7 * (self.t - a)) * w)

    def _beckon(self, a, b, s, tg, p):
        w = self.env(a, b)
        q = 0.5 + 0.5 * np.sin(2 * np.pi * 2.1 * (self.t - a))
        self.arm(s, w, (0.48, 0.52, -0.66), stack(0.10, 0.62 - 0.35 * q, 0.58 + 0.42 * q), 80, "open")
        self.hand[s] = self.hand[s] + (np.array([0.75, 0.85, 0.2]) * (q * np.clip(w, 0, 1))[:, None])
        self.add("bend", 5 * w)

    def _salaam(self, a, b, s, tg, p):
        w = self.env(a, b, 0.28, 0.35)
        self.arm("R", w, (0.52, 0.62, 0.02), (-0.52, 0.06, 0.92), 30, "flat")
        self.touch("R", w, "temple")
        self.add("bend", 9 * w)
        self.add("hp", 6 * w)

    def _namaste(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.35)
        self.arm("LR", w, (0.42, 0.46, -0.74), (-0.60, 0.46, 0.66), 0, "flat")
        self.add("bend", 9 * w)
        self.add("hp", 8 * w)

    def _pray(self, a, b, s, tg, p):
        w = self.env(a, b, 0.35, 0.4, False)
        self.arm("LR", w, (0.36, 0.52, -0.72), (-0.30, 0.60, 0.72), 95, "open")
        self.add("hp", -9 * w)

    def _dance(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.35)
        t = self.t - a
        f = 2.0                                                           # beats a second
        q, h = np.sin(np.pi * f * t), np.abs(np.sin(np.pi * f * t))
        side = np.sign(np.sin(np.pi * f * t / 2 + 1e-6))
        sm = np.convolve(np.pad(side, 4, "edge"), np.ones(9) / 9, "valid")
        for x, k in (("L", 1), ("R", -1)):
            up = 0.5 + 0.5 * k * sm
            self.arm(x, w, stack(0.72, 0.18, -0.35 + 1.0 * up), stack(0.25 + 0.3 * q * k, 0.35, 0.15 + 0.85 * up), 60, "open")
            self.add("fz" + x, 0.09 * self.H * np.clip(q * k, 0, 1) * w)
        self.add("bob", -0.030 * self.H * h * w)
        self.add("sx", 0.055 * self.H * sm * w)
        self.add("roll", 7 * sm * w)
        self.add("cr", -9 * sm * w)
        self.add("hr", 8 * q * w)
        self.add("twist", 12 * q * w)
        self.add("sq", 0.035 * (h - 0.5) * w)
        for i in range(int((b - a) * f)):
            self.steps.append((a + (i + 1) / f, "dance"))

    def _hop(self, a, b, s, tg, p):
        self._leap(a, b, 0.13 * p)

    def _jump(self, a, b, s, tg, p):
        self._leap(a, b, 0.34 * p, arms=True)

    def _leap(self, a, b, height, arms=False):
        t, T = self.t, b - a
        g0, g1 = a + 0.30 * T, a + 0.78 * T
        u = np.clip((t - g0) / (g1 - g0), 0, 1)
        air = 4 * u * (1 - u)
        ready, land = pulse(t, a + 0.20 * T, 0.20 * T, 0.12 * T), wobble(t, g1, 3.8, 7.5)
        self.add("lift", height * self.H * air)
        deep = min(0.42 * self.leg, 0.12 * self.H) * min(1, height / 0.2 + 0.3)
        self.add("bob", -deep * ready - deep * 0.8 * np.clip(land, 0, 1))
        self.add("sq", -0.09 * ready + 0.09 * air * (1 - 2 * np.abs(u - 0.5)) - 0.10 * land)
        self.add("bend", 12 * ready + 6 * land)
        for x in "LR":
            self.add("fz" + x, 0.22 * min(self.leg, 0.4 * self.H) * air * (1 if x == "L" else 0.7))
            self.add("fp" + x, 26 * air)
            if arms:
                self.arm(x, pulse(t, a + 0.2 * T, 0.2 * T, 0.15 * T), (0.35, -0.45, -0.8), (0.3, -0.3, -0.9), busy=False)
                self.arm(x, np.clip(air * 1.4, 0, 1), (0.70, 0.12, 0.55), (0.40, 0.15, 0.90), 50, "open", busy=False)
        self.mark("jump", g0)
        self.mark("land", g1)

    def _bounce(self, a, b, s, tg, p):
        n = max(1, round((b - a) / 0.42))
        for i in range(n):
            self._leap(a + i * (b - a) / n, a + (i + 1) * (b - a) / n, 0.09 * p)

    def _spin(self, a, b, s, tg, p):
        w = ss(a, b, self.t)
        self.yaw = self.yaw + 360 * w * (1 if s == "L" else -1)
        e = self.env(a, b, 0.2, 0.25)
        self.arm("LR", e * 0.9, (0.92, 0.05, -0.10), (0.92, 0.10, 0.10), 0, "open", busy=False)
        self.add("lift", 0.05 * self.H * e)
        self.mark("whoosh", a + (b - a) * 0.3)

    def _fall(self, a, b, s, tg, p):
        t, T = self.t, b - a
        k = keys(t, (a, 0), (a + 0.10 * T, -0.06), (a + 0.40 * T, 1, "in"), (a + 0.52 * T, 0.93), (a + 0.64 * T, 1), (b + 0.6, 1), (b + 1.3, 0, "smooth"))
        self.add("tilt", -84 * k)
        self.add("lift", self._bed() * k + 0.05 * self.H * pulse(t, a + 0.2 * T, 0.2 * T, 0.2 * T))
        fly = self.env(a, a + 0.6 * T, 0.12, 0.3)
        self.arm("LR", fly, (0.75, 0.35, 0.55), (0.5, 0.4, 0.8), 0, "open")
        for x in "LR":
            self.add("fz" + x, 0.30 * self.leg * pulse(t, a + 0.35 * T, 0.2 * T, 0.4 * T))
            self.add("fy" + x, -0.25 * self.leg * pulse(t, a + 0.35 * T, 0.2 * T, 0.4 * T))
        self.mark("slip", a)
        self.mark("thud", a + 0.40 * T)

    def _faint(self, a, b, s, tg, p):
        w = self.env(a, a + 0.6 * (b - a), 0.2, 0.2)
        self.arm(s, w, (0.40, 0.66, 0.15), (-0.55, 0.05, 0.86), -30, "relaxed")
        self.touch(s, w, "brow", "out", near=1.3)
        self._fall(a + 0.40 * (b - a), b, s, tg, p)
        self.shut.append((a + 0.35 * (b - a), b + 0.6))

    def _nod(self, a, b, s, tg, p):
        for i in range(max(2, round((b - a) / 0.36))):
            self.add("hp", (12 if i == 0 else 8) * p * pulse(self.t, a + 0.13 + 0.34 * i, 0.13, 0.19))

    def _shake(self, a, b, s, tg, p):
        w = self.env(a, b, 0.12, 0.2)
        self.add("hy", 21 * p * np.sin(2 * np.pi * 2.4 * (self.t - a)) * w)
        self.add("hr", 3 * np.sin(2 * np.pi * 2.4 * (self.t - a) + 1) * w)

    def _bow(self, a, b, s, tg, p):
        w = self.env(a, b, 0.4, 0.4, False)
        self.add("bend", 32 * w)
        self.add("cp", 18 * w)
        self.add("hp", 8 * w)
        self.arm("R", w, (0.10, 0.50, -0.80), (-0.85, 0.35, -0.10), 0, "flat")
        self.arm("L", w, (0.55, -0.35, -0.70), (0.30, -0.45, -0.80), 0, "open")

    def _shiver(self, a, b, s, tg, p):
        w = self.env(a, b, 0.2, 0.3)
        q = np.sin(2 * np.pi * 11 * self.t)
        self.arm("LR", w, (0.36, 0.42, -0.82), stack(-0.52 + 0.03 * q, 0.56, 0.62), 0, "fist")
        self.add("shrug", 0.030 * w)
        self.add("sx", 0.005 * self.H * q * w)
        self.add("hy", 1.8 * q * w)
        self.add("cp", 6 * w)
        self.add("bob", -0.03 * self.H * w)

    _tremble = _shiver

    def _cry(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.35)
        q = np.abs(np.sin(2 * np.pi * 1.5 * (self.t - a)))
        rub = np.sin(2 * np.pi * 2.2 * (self.t - a))
        self.arm("LR", w, (0.44, 0.66, -0.20), stack(-0.50 + 0.08 * rub, 0.16, 0.86), -30, "fist")
        self.touch("LR", w, "eyes", "in", 0.16 * rub, near=0.7)
        self.add("hp", (8 - 5 * q) * w)
        self.add("cp", (6 - 7 * q) * w)
        self.add("shrug", 0.022 * q * w)
        self.mouth(open=0.35 * q * w)

    def _laugh(self, a, b, s, tg, p):
        w = self.env(a, b, 0.16, 0.35)
        j = np.abs(np.sin(np.pi * 5.2 * (self.t - a)))
        self.add("cp", (-8 + 5 * j) * w)
        self.add("hp", (-11 + 4 * j) * w)
        self.add("bob", (-0.012 + 0.016 * j) * self.H * w)
        self.add("sq", (-0.02 + 0.035 * j) * w)
        self.arm(s, w, (0.42, 0.40, -0.82), (-0.72, 0.62, -0.10), 0, "relaxed")
        self.mouth(wide_open=(0.45 + 0.35 * j) * w, smile=0.35 * w, lid_lo=-1.2 * w, lids=-0.25 * w, brow=0.25 * w)

    def _sneeze(self, a, b, s, tg, p):
        t, T = self.t, b - a
        back, go = keys(t, (a, 0), (a + 0.55 * T, 1), (a + 0.62 * T, 0, "in"), (b, 0)), pulse(t, a + 0.66 * T, 0.05 * T, 0.32 * T)
        self.add("cp", -14 * back + 20 * go)
        self.add("hp", -20 * back + 22 * go)
        self.add("bend", 12 * go)
        self.add("lift", 0.04 * self.H * pulse(t, a + 0.68 * T, 0.06, 0.15))
        self.mouth(open=0.8 * back, puff=0.6 * go, lids=-0.7 * back)
        self.shut.append((a + 0.58 * T, a + 0.85 * T))
        w = self.env(a + 0.50 * T, b, 0.15 * T, 0.25)                     # the hand comes when the mouth shuts, not into the open mouth
        self.arm(s, w, (0.32, 0.72, -0.30), (-0.60, 0.20, 0.78), 0, "fist")
        self.touch(s, w, "mouth", "in", off=0.15)
        self.mark("sneeze", a + 0.62 * T)

    def _stomp(self, a, b, s, tg, p):
        n = max(2, round((b - a) / 0.42))
        for i in range(n):
            x = "LR"[i % 2]
            c = a + (i + 0.62) * (b - a) / n
            self.add("fz" + x, 0.32 * min(self.leg, 0.35 * self.H) * pulse(self.t, c - 0.10, 0.18, 0.09))
            self.add("sq", -0.05 * pulse(self.t, c, 0.03, 0.14))
            self.mark("stomp", c)
        w = self.env(a, b)
        self.arm("LR", w, (0.50, -0.15, -0.85), (0.35, 0.10, -0.90), 0, "fist")
        self.add("cp", 6 * w)

    def _fly(self, a, b, s, tg, p):
        w = self.env(a, b, 0.4, 0.4, False)
        flap = self.info.get("wings") or self.kind == "critter"
        q = np.sin(2 * np.pi * (3.6 if flap else 0.8) * (self.t - a))
        self.add("lift", (0.75 + 0.05 * np.sin(2 * np.pi * 0.9 * (self.t - a))) * self.H * w)
        self.add("tilt", (24 if flap else 62) * w)
        self.add("hp", (-16 if flap else -42) * w)
        if flap:
            self.arm("LR", w, stack(0.95, 0.0, 0.15 + 0.62 * q), stack(0.90, 0.0, 0.10 + 0.85 * np.sin(2 * np.pi * 3.6 * (self.t - a) - 0.7)), 0, "open")
        else:
            self.arm("L", w, (0.30, 0.10, 0.95), (0.12, 0.10, 0.98), 0, "fist")
            self.arm("R", w, (0.55, 0.05, -0.80), (0.35, 0.05, -0.90), 0, "fist")
        for x, k in (("L", 1), ("R", -1)):
            self.add("fz" + x, (0.12 * self.leg + 0.05 * self.leg * np.sin(2 * np.pi * 1.5 * (self.t - a) + k)) * w)
            self.add("fp" + x, 40 * w)
        self.mark("whoosh", a + 0.1)

    def _swim(self, a, b, s, tg, p):
        w = self.env(a, b, 0.4, 0.4, False)
        self.add("tilt", 66 * w)
        self.add("lift", 0.35 * self.H * w)
        self.add("hp", -45 * w)
        for x, k in (("L", 0), ("R", np.pi)):
            q = 2 * np.pi * 0.9 * (self.t - a) + k
            self.arm(x, w, stack(0.30, np.sin(q), np.cos(q)), stack(0.15, np.sin(q - 0.4), np.cos(q - 0.4)), 0, "flat")
            self.add("fz" + x, 0.16 * self.leg * np.sin(3 * q) * w)

    def _push(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.3)
        q = 0.5 + 0.5 * np.sin(2 * np.pi * 1.3 * (self.t - a))
        self.arm("LR", w, stack(0.30, 0.86, -0.16), stack(-0.02, 0.97 + 0.02 * q, 0.18), 80, "open")
        self.add("bend", (15 + 4 * q) * w)
        self.add("fyR", 0.32 * self.leg * w)
        self.add("bob", -0.10 * self.leg * w)

    def _pull(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.3)
        q = 0.5 + 0.5 * np.sin(2 * np.pi * 1.1 * (self.t - a))
        self.arm("LR", w, stack(0.28, 0.78 - 0.4 * q, -0.40), stack(-0.10, 0.95, 0.10), 0, "fist")
        self.add("bend", (-10 - 7 * q) * w)
        self.add("fyL", -0.30 * self.leg * w)
        self.add("bob", -0.12 * self.leg * w)

    def _pick(self, a, b, s, tg, p):
        w = self.env(a, b, 0.45 * (b - a), 0.45 * (b - a), False)
        self.add("bend", 40 * w)
        self.add("cp", 24 * w)
        self.add("hp", -6 * w)
        self.add("bob", -0.40 * self.leg * w)
        self.arm(s, w, (0.12, 0.80, -0.60), (0.02, 0.62, -0.80), 0, (0.2, 0.25, 0.2))
        self.hand[s] = self.hand[s] + np.array([0.5, 0.5, 0.4]) * ss(a + 0.45 * (b - a), a + 0.55 * (b - a), self.t)[:, None] * np.clip(w, 0, 1)[:, None]
        self.mark("pick", a + 0.5 * (b - a))

    def _throw(self, a, b, s, tg, p):
        t, T = self.t, b - a
        back, go = keys(t, (a, 0), (a + 0.36 * T, 1), (a + 0.50 * T, 0, "in"), (b, 0)), keys(t, (a + 0.36 * T, 0), (a + 0.52 * T, 1, "in"), (a + 0.70 * T, 1), (b, 0))
        self.arm(s, back, (0.72, -0.40, 0.42), (0.15, -0.35, 0.92), 0, "hold")
        self.arm(s, go, (0.22, 0.92, 0.12), (0.05, 0.98, -0.10), 0, "open")
        k = 1 if s == "L" else -1
        self.add("cy", k * (22 * back - 20 * go))
        self.add("cp", -8 * back + 12 * go)
        self.mark("whoosh", a + 0.46 * T)

    def _give(self, a, b, s, tg, p):
        w = self.env(a, b, 0.35, 0.35, False)
        d = self._toward(s, tg, -0.1)
        self.arm(s, w, unit(d * [1, 1, 0.4] + [0, 0, -0.45]), unit(d * [1, 1, 0.5] + [0, 0, 0.10]), 80, "hold")
        self.add("bend", 9 * w)

    def _take(self, a, b, s, tg, p):
        self._give(a, b, s, tg, p)

    def _eat(self, a, b, s, tg, p):
        if tg is not None:                                                # swallow something whole: mouth wide open, gulp, full cheeks
            T = b - a
            self.mouth(wide_open=1.15 * pulse(self.t, a + 0.52 * T, 0.30 * T, 0.18 * T), open=0.35 * pulse(self.t, a + 0.52 * T, 0.30 * T, 0.18 * T), puff=1.1 * self.env(a + 0.70 * T, b + 0.25, 0.10, 0.25),
                       press=0.4 * self.env(a + 0.74 * T, b, 0.08, 0.2))
            self.add("bend", 14 * pulse(self.t, a + 0.45 * T, 0.35 * T, 0.2 * T))
            self.add("hp", -10 * self.env(a + 0.1 * T, a + 0.7 * T, 0.2, 0.15) + 9 * pulse(self.t, a + 0.80 * T, 0.12, 0.2))
            self.add("sq", 0.10 * wobble(self.t, a + 0.74 * T, 4.0, 6))
            self.mark("gulp", a + 0.74 * T)
            return
        w = self.env(a, b, 0.3, 0.3)
        n = max(2, round((b - a) / 0.6))
        q = 0.5 - 0.5 * np.cos(2 * np.pi * n * np.clip((self.t - a) / (b - a), 0, 1))
        self.arm(s, w, stack(0.30, 0.62, -0.52 + 0.1 * q), stack(-0.46, 0.55 - 0.30 * q, 0.40 + 0.40 * q), 20, "hold")
        self.touch(s, w * q, "mouth", "in", off=0.35, must=True)
        ch = np.abs(np.sin(2 * np.pi * 2.6 * (self.t - a))) * w
        self.mouth(open=0.45 * ch, puff=0.55 * w, press=0.2 * w)
        for i in range(n):
            self.mark("bite", a + (i + 0.5) * (b - a) / n)

    def _drink(self, a, b, s, tg, p):
        w = self.env(a, b, 0.35, 0.35, False)
        self.arm(s, w, (0.42, 0.66, -0.18), (-0.52, 0.32, 0.72), 10, "hold")
        self.touch(s, w, "mouth", "in", off=0.35, must=True)
        self.add("hp", -16 * w)
        self.mouth(ooh=0.4 * w)
        self.mark("gulp", a + 0.5)

    def _look_around(self, a, b, s, tg, p):
        q = keys(self.t, (a, 0), (a + 0.18 * (b - a), 1), (a + 0.42 * (b - a), 1), (a + 0.60 * (b - a), -1), (a + 0.84 * (b - a), -1), (b, 0))
        self.add("hy", 40 * q)
        self.add("cy", 12 * q)
        self.add("hp", -3 * np.abs(q))
        self.blinks += [a + 0.10 * (b - a), a + 0.52 * (b - a)]
        self.mouth(lids=0.15 * np.abs(q))

    def _sneak_look(self, a, b, s, tg, p):
        self._look_around(a, b, s, tg, p)
        w = self.env(a, b)
        self.arm(s, w, (0.46, 0.60, 0.10), (-0.55, 0.12, 0.82), 0, "flat")
        self.touch(s, w, "temple")

    def _hug(self, a, b, s, tg, p):
        w = self.env(a, b, 0.35, 0.35)
        self.arm("LR", w, (0.42, 0.80, -0.30), (-0.68, 0.72, 0.10), 0, "open")
        self.add("bend", 8 * w)
        self.add("hr", 9 * w)
        self.shut.append((a + 0.4, b - 0.4))

    def _whisper(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.3)
        self.arm(s, w, (0.40, 0.66, -0.12), (-0.42, 0.42, 0.80), 70, "flat")
        self.touch(s, w, "jaw")
        self.add("bend", 9 * w)
        self.add("hy", (8 if s == "L" else -8) * w)

    def _scratch(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.3)
        q = np.sin(2 * np.pi * 4.2 * self.t)
        self.arm(s, w, (0.82, 0.20, 0.42), stack(-0.58, -0.02, 0.80 + 0.10 * q), 0, (0.4, 0.4, 0.3))
        self.touch(s, w, "crown", "in", 0.10 * q)
        self.add("hr", (9 if s == "L" else -9) * w)

    def _reach(self, a, b, s, tg, p):
        w = self.env(a, b, 0.35, 0.35)
        d = self._toward(s, tg, 0.1) if tg is not None else np.tile((0.25, 0.35, 0.90), (self.F, 1))
        self.arm(s, w, d, d, 0, "open")
        self.add("lift", 0.0)
        self._tip(w)

    def _tip(self, w):
        toe = 0.24 * self.u
        for x in "LR":
            self.add("fp" + x, 26 * w)
            self.add("fz" + x, toe * 0.36 * w)
        self.add("bob", toe * 0.36 * w)

    def _tiptoe(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.3)
        self._tip(w)
        self.add("cp", -4 * w)
        self.add("hp", -7 * w)

    def _fight(self, a, b, s, tg, p):
        """Fists in turns, a shove and a head that flies back, a hop with the face to the audience. The two take turns: whoever stands on the left is on top first, 0.46 seconds after the start,
        and then every 0.84."""
        i, w = self.at(a), self.env(a, b, 0.2, 0.3)
        o = 0.0 if tg is None or self.xy[i, 0] <= (tg.xy if isinstance(tg, Performer) else self._target(tg))[i, 0] else np.pi
        q = 2 * np.pi * (self.t - a) / 0.84 + o
        fist, push = np.sin(2 * q), np.sin(q - 1.87)                       # two blows and one shove a turn
        up = np.clip(push, 0, 1) ** 1.6
        for x, k in (("L", 1), ("R", -1)):
            hit = np.clip(fist * k, 0, 1) ** 1.5
            self.arm(x, w, stack(0.40 - 0.22 * hit, 0.55 + 0.42 * hit, -0.62 + 0.72 * hit), stack(-0.22 + 0.20 * hit, 0.52 + 0.48 * hit, 0.80 - 0.68 * hit), 0, "fist")
            self.add("fz" + x, 0.30 * min(self.leg, 0.3 * self.H) * hit * w)
        self.add("cy", -13 * fist * w)
        self.add("sy", -0.035 * self.H * push * w)
        self.add("lift", 0.13 * self.H * up * w)
        self.add("sq", (0.07 * up - 0.06 * np.clip(-push, 0, 1)) * w)
        self.add("bob", -0.10 * self.leg * w)
        self.add("bend", (6 + 8 * push) * w)
        self.add("hp", (3 - 15 * np.clip(-push, 0, 1) ** 2) * w)            # the head flies back when the other one shoves
        self.add("hr", 10 * np.sin(q * 1.5 + 0.7) * w)
        self.add("hy", (7 * np.sin(q * 2 + 1.1) + np.clip(-wrap(self.yaw), -46, 46) * np.clip(1.25 * up, 0, 1)) * w)      # up there the face is for the audience

    def _lunge(self, tg, at, bone, ahead, k, hop=False):
        """Come forward with a big step, just as far as fist or foot are short of the other one at the moment `at`, but never head into head.
        ahead: from the bone to the knuckles or the toes; k: when, 0 to 1; hop: both feet leave together."""
        if tg is None or self.kind == "quad" or bone not in self.rest:
            return
        j, me = self.at(at), self.xy[self.at(at)]
        to, room = self._target(tg)[j, :2], 9.0
        if isinstance(tg, Performer):
            o = tg.xy[j]
            d = np.linalg.norm(o - me)
            room = (d - self._front() - tg._front()) / self.size - 0.04 * self.H
            to = o + (me - o) / max(d, 1e-6) * (0.16 * tg.H * tg.size if hop else tg._front())       # a foot meets the body, a fist the face
        n = (to - me) / max(np.linalg.norm(to - me), 1e-6)
        tip = self.follow(bone, self.rest[bone][:3, 3] + np.asarray(ahead, float))[j, :2]
        x = float(np.clip(min((to - tip) @ n / self.size, room), 0, 0.30 * self.H)) * k
        self.add("sy", -x)
        if self.kind == "biped":
            for q in "LR":
                self.add("fy" + q, -x if hop or q != bone[-1] else -np.maximum(x - 0.7 * self.leg, 0))
                self.add("fz" + q, 0.10 * self.leg * np.sin(np.pi * np.clip(k, 0, 1)) * (hop or q != bone[-1]))

    def _front(self):
        """How far the face is in front of the middle of the body."""
        q = [self.info.get(k, (0, 0, 0))[1] for k in ("eyes", "mouth")]
        return max(-q[0], -q[1], 0.45 * self.info.get("unit", 0.4 * self.H)) * self.size

    def _punch(self, a, b, s, tg, p):
        t, T = self.t, b - a
        o = "R" if s == "L" else "L"
        self.arm(o, self.env(a, b), (0.40, 0.55, -0.62), (-0.22, 0.52, 0.80), 0, "fist")
        self.arm(s, self.env(a, b), (0.45, 0.10, -0.85), (-0.05, 0.80, 0.55), 0, "fist")
        go = pulse(t, a + 0.42 * T, 0.12 * T, 0.30 * T)
        self.arm(s, go, (0.12, 0.98, 0.10), (0.0, 1.0, 0.05), 0, "fist")
        self.add("cy", (-24 if s == "L" else 24) * go)
        if f"hand.{s}" in self.rest:
            self._lunge(tg, a + 0.42 * T, f"hand.{s}", unit(self.rest[f"hand.{s}"][:3, 1]) * 0.7 * self.info.get("hand", 0.12 * self.H), pulse(t, a + 0.42 * T, 0.20 * T, 0.50 * T))
        self.mark("whoosh", a + 0.36 * T)

    def _kick(self, a, b, s, tg, p):
        t, T = self.t, b - a
        k = keys(t, (a, 0), (a + 0.30 * T, -0.8), (a + 0.48 * T, 1, "in"), (a + 0.62 * T, 1), (b, 0))
        self.add("fy" + s, -0.72 * self.leg * k)
        self.add("fz" + s, 0.42 * self.leg * np.abs(k))
        self.add("fp" + s, -18 * np.clip(k, 0, 1))
        self.add("bend", -9 * k)
        self.arm("LR", self.env(a, b), (0.80, 0.05, -0.35), (0.65, 0.35, -0.10), 0, "fist")
        self._lunge(tg, a + 0.48 * T, f"foot.{s}", (0, -0.09 * self.H, 0), pulse(t, a + 0.48 * T, 0.24 * T, 0.48 * T), hop=True)
        self.mark("kick", a + 0.46 * T)

    def _knock(self, a, b, s, tg, p):
        w = self.env(a, b, 0.25, 0.3)
        q = np.clip(np.sin(2 * np.pi * 3.0 * (self.t - a - 0.2)), 0, 1)
        self.arm(s, w, (0.30, 0.76, -0.18), stack(-0.05, 0.66 + 0.3 * q, 0.62 - 0.2 * q), 0, "fist")
        for i in range(3):
            self.mark("knock", a + 0.28 + i / 3.0)

    def _count(self, a, b, s, tg, p):
        w = self.env(a, b, 0.22, 0.3)
        self.arm(s, w, (0.46, 0.52, -0.62), (0.10, 0.42, 0.90), 80, "point")
        self.add("lift", 0.0)
        self.mouth(brow=0.45 * w, lids=0.12 * w)

    def _startle(self, a, b, s, tg, p):
        t = self.t
        w = self.env(a, b, 0.10, 0.4)
        self.arm("LR", w, (0.62, 0.52, 0.10), (0.35, 0.40, 0.85), 80, "open")
        self.add("lift", 0.09 * self.H * p * pulse(t, a + 0.14, 0.10, 0.12))
        self.add("cp", -10 * w)
        self.add("hp", -7 * w)
        self.mouth(lids=0.30 * w, brow=0.5 * w, ooh=0.25 * w, open=0.35 * w, pupil=-0.10 * w)
        self.mark("gasp", a)

    def _gasp(self, a, b, s, tg, p):
        w = self.env(a, b, 0.10, 0.4)
        self.arm("LR", w, (0.40, 0.66, -0.30), (-0.46, 0.34, 0.82), 0, "open")
        self.touch("LR", w, "cheek", "in", near=0.9)
        self.add("cp", -7 * w)
        self.mouth(open=0.55 * w, lids=0.25 * w, brow=0.5 * w)
        self.mark("gasp", a)

    def _thumbs_up(self, a, b, s, tg, p):
        w = self.env(a, b)
        self.arm(s, w, (0.42, 0.56, -0.62), (0.08, 0.90, 0.36), 0, "thumb")
        self.add("hr", (6 if s == "L" else -6) * w)

    def _stop(self, a, b, s, tg, p):
        w = self.env(a, b, 0.16, 0.3)
        self.arm(s, w, (0.30, 0.92, 0.10), (0.10, 0.86, 0.45), 80, "flat")
        self.add("cp", -4 * w)

    def _cover_eyes(self, a, b, s, tg, p):
        w = self.env(a, b, 0.2, 0.35)
        self.arm("LR", w, (0.44, 0.70, -0.08), (-0.52, 0.14, 0.86), -60, "flat")
        self.touch("LR", w, "eyes", "in", near=0.6)
        self.add("hp", 10 * w)
        self.add("bob", -0.05 * self.H * w)
        self.shut.append((a + 0.12, b - 0.25))

    def _cover_mouth(self, a, b, s, tg, p):
        w = self.env(a, b, 0.2, 0.35)
        self.arm("LR", w, (0.36, 0.70, -0.42), (-0.50, 0.42, 0.72), -40, "flat")
        self.touch("LR", w, "mouth", "in", 0.12, near=0.9)
        self.add("shrug", 0.02 * w)

    def _listen(self, a, b, s, tg, p):
        w = self.env(a, b, 0.25, 0.3)
        self.arm(s, w, (0.86, 0.22, 0.20), (-0.36, 0.10, 0.90), 80, "flat")
        self.touch(s, w, "ear")
        k = 1 if s == "L" else -1
        self.add("hr", k * 10 * w)
        self.add("hy", -k * 14 * w)
        self.add("bend", 6 * w)

    def _peek(self, a, b, s, tg, p):
        w = self.env(a, b, 0.35, 0.35)
        k = 1 if s == "L" else -1
        self.add("sx", k * 0.10 * self.H * w)
        self.add("roll", k * 12 * w)
        self.add("cr", k * 10 * w)
        self.add("hr", -k * 6 * w)
        self.mouth(lids=0.25 * w, brow=0.35 * w)

    def _sing(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.35)
        q = np.sin(2 * np.pi * 0.8 * (self.t - a))
        self.arm(s, w, (0.26, 0.62, -0.62), (-0.38, 0.40, 0.80), 0, "fist")
        self.touch(s, w, "chin", off=0.45)
        self.arm("R" if s == "L" else "L", w, stack(0.70, 0.30, -0.25 + 0.3 * q), stack(0.72, 0.42, 0.25 + 0.4 * q), 80, "open")
        self.add("roll", 5 * q * w)
        self.add("cr", -5 * q * w)
        self.add("hp", -8 * w)

    def _stretch(self, a, b, s, tg, p):
        w = self.env(a, b, 0.6, 0.45, False)
        self.arm("LR", w, (0.45, -0.05, 0.90), (0.18, -0.10, 0.97), 0, "fist")
        self.add("cp", -13 * w)
        self.add("hp", -10 * w)
        self._tip(w * 0.8)

    def _yawn(self, a, b, s, tg, p):
        w = self.env(a, b, 0.6, 0.5, False)
        self.arm(s, w, (0.40, 0.68, -0.25), (-0.46, 0.34, 0.80), 0, "flat")
        self.touch(s, w, "mouth", "in", off=0.10)
        self.add("hp", -11 * w)
        self.mouth(wide_open=0.9 * w, lids=-0.7 * w, brow=0.3 * w)
        self.mark("yawn", a + 0.2)

    def _dizzy(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.4)
        q = 2 * np.pi * 0.95 * (self.t - a)
        self.add("roll", 7 * np.sin(q) * w)
        self.add("bend", 6 * np.cos(q) * w)
        self.add("hr", 12 * np.sin(q - 0.6) * w)
        self.add("hp", 8 * np.cos(q - 0.6) * w)
        self.arm("LR", w * 0.8, stack(0.78, 0.10, -0.40 + 0.2 * np.sin(q)), stack(0.70, 0.25, -0.10 + 0.3 * np.sin(q)), 0, "open")

    def _flex(self, a, b, s, tg, p):
        w = self.env(a, b, 0.25, 0.3)
        q = np.sin(2 * np.pi * 3 * self.t)
        self.arm("LR", w, (0.94, 0.12, 0.12), stack(-0.30 + 0.05 * q, 0.10, 0.94), 0, "fist")
        self.add("cp", -8 * w)

    def _lean(self, a, b, s, tg, p):
        w = self.env(a, b, 0.35, 0.35)
        self.add("bend", 15 * w)
        self.add("hp", -10 * w)

    def _sigh(self, a, b, s, tg, p):
        t, T = self.t, b - a
        up, dn = pulse(t, a + 0.32 * T, 0.3 * T, 0.2 * T), pulse(t, a + 0.62 * T, 0.2 * T, 0.38 * T)
        self.add("shrug", 0.03 * up - 0.012 * dn)
        self.add("cp", -7 * up + 9 * dn)
        self.add("hp", -5 * up + 11 * dn)
        self.mouth(ooh=0.35 * dn, puff=0.35 * dn)
        self.mark("sigh", a + 0.45 * T)

    def _write(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.3)
        q = self.t - a
        self.arm("R", w, (0.24, 0.62, -0.66), stack(-0.22 + 0.10 * np.sin(q * 9), 0.90, 0.10 + 0.05 * np.sin(q * 13)), 0, "pinch")
        self.arm("L", w, (0.36, 0.55, -0.72), (-0.45, 0.88, 0.05), 40, "flat")
        self.add("hp", 17 * w)

    def _read(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.3)
        self.arm("LR", w, (0.34, 0.50, -0.76), (-0.30, 0.76, 0.52), 60, "hold")
        self.add("hp", 13 * w)
        self.add("hy", 6 * np.sin(2 * np.pi * 0.5 * (self.t - a)) * w)

    def _call(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.3)
        self.arm(s, w, (0.66, 0.42, -0.30), (-0.46, 0.05, 0.88), 0, "hold")
        self.touch(s, w, "ear", "in", off=0.10, near=1.0)
        self.add("hr", (6 if s == "L" else -6) * w)

    def _sweep(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.3)
        q = np.sin(2 * np.pi * 0.9 * (self.t - a))
        self.arm("L", w, stack(0.30 + 0.2 * q, 0.55, -0.70), stack(-0.20 + 0.45 * q, 0.55, -0.75), 0, "fist")
        self.arm("R", w, stack(0.30 - 0.2 * q, 0.60, -0.45), stack(-0.45 - 0.35 * q, 0.70, -0.20), 0, "fist")
        self.add("bend", 14 * w)
        self.add("cy", 14 * q * w)

    def _dig(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.3)
        q = 0.5 + 0.5 * np.sin(2 * np.pi * 1.2 * (self.t - a))
        self.arm("LR", w, stack(0.24, 0.72, -0.60 + 0.3 * q), stack(-0.20, 0.72, -0.62 + 0.7 * q), 0, "fist")
        self.add("bend", (30 - 14 * q) * w)
        self.add("bob", -0.16 * self.leg * w)

    def _climb(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.3)
        for x, k in (("L", 0), ("R", np.pi)):
            q = np.sin(2 * np.pi * 1.1 * (self.t - a) + k)
            self.arm(x, w, stack(0.30, 0.55, 0.45 + 0.45 * q), stack(0.05, 0.60, 0.70 + 0.2 * q), 0, "fist")
            self.add("fz" + x, 0.26 * self.leg * (0.5 - 0.5 * q) * w)
        self.add("hp", -14 * w)

    def _balance(self, a, b, s, tg, p):
        w = self.env(a, b, 0.3, 0.3)
        q = np.sin(2 * np.pi * 1.3 * (self.t - a)) + 0.5 * np.sin(2 * np.pi * 2.3 * (self.t - a))
        self.arm("L", w, stack(0.95, 0.0, 0.10 + 0.3 * q), stack(0.95, 0.05, 0.12 + 0.4 * q), 0, "open")
        self.arm("R", w, stack(0.95, 0.0, 0.10 - 0.3 * q), stack(0.95, 0.05, 0.12 - 0.4 * q), 0, "open")
        self.add("roll", 7 * q * w)
        self.add("cr", -4 * q * w)

    def _wag(self, a, b, s, tg, p):
        self.add("wag", 26 * self.env(a, b))

    def _roar(self, a, b, s, tg, p):
        t, T = self.t, b - a
        back, go = keys(t, (a, 0), (a + 0.28 * T, 1), (a + 0.40 * T, 0, "in"), (b, 0)), keys(t, (a + 0.28 * T, 0), (a + 0.42 * T, 1, "back"), (b - 0.2 * T, 1), (b, 0))
        self.add("cp", -9 * back + 7 * go)
        self.add("hp", -10 * back - 6 * go + 1.5 * np.sin(2 * np.pi * 9 * t) * go)
        self.arm("LR", go, (0.78, 0.40, 0.25), (0.35, 0.55, 0.75), 80, (0.4, 0.45, 0.35))
        self.mouth(wide_open=1.15 * go, brow=-0.5 * go, brow_tilt=-14 * go)
        self.mark("roar", a + 0.34 * T)

    def _honk(self, a, b, s, tg, p):
        self.add("sq", 0.07 * wobble(self.t, a, 5, 6))
        self.mark("honk", a)

    def _wheelie(self, a, b, s, tg, p):
        w = self.env(a, b, 0.35, 0.3)
        self.add("tilt", -20 * w)
        self.add("lift", 0.10 * self.H * w)
        self.mark("engine", a, length=b - a)

    # ------------------------------------------------------------ four legs and a trunk
    def _quad(self, n, a, sec):
        b, t = a + sec, self.t
        w = self.env(a, b)
        if n in ("nod", "shake", "look_around", "laugh", "sneeze", "sigh", "bow", "roar", "yawn", "gasp"):
            q = {"bow": lambda: self.add("hp", 22 * w), "laugh": lambda: (self.add("hp", (-8 + 4 * np.abs(np.sin(np.pi * 4 * (t - a)))) * w), self.mouth(wide_open=0.6 * w, smile=0.4 * w, lid_lo=-1.0 * w))}
            (q.get(n) or (lambda: getattr(self, "_" + n)(a, b, "L", None, 0.6)))()
        elif n in ("jump", "hop", "bounce", "cheer", "stomp", "celebrate", "dance"):
            k = max(1, round(sec / 0.9))
            for i in range(k):
                x = a + i * sec / k
                self.add("lift", 0.05 * self.H * pulse(t, x + 0.35 * sec / k, 0.25 * sec / k, 0.25 * sec / k))
                self.mark("thud", x + 0.6 * sec / k)
        else:
            self.trunk = getattr(self, "trunk", []) + [(a, b)]
        return b


def smooth(v, n=5):
    k = np.hanning(n + 2)[1:-1]
    return np.convolve(np.pad(v, n // 2, "edge"), k / k.sum(), "valid")
