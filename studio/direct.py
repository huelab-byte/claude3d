"""The director: turns the plan of a story into places, acting, cameras and light. Runs inside Blender, one scene at a time.

    blender -b --factory-startup --python films/x/film.py -- --scene garden              builds work/garden.blend (+ garden.part.json: shots, sounds)
        --board [--big]            also draws one small picture of every shot into work/board/
        --peek "s02@0.5,1.2;s04"   draws those moments into work/peek/ (seconds inside the shot) and saves nothing
        --play s03 [--step 3]      every third picture of a shot, to check a movement
        --shots s02,s03            build only these (for peeking)
"""
import hashlib
import json
import math
import pathlib
import sys
import zlib

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from studio import core, moves, render  # noqa: E402
from studio.actor import Actor, bake_hide_all  # noqa: E402
from studio.anim import bake, bake_hide, bake_object, drift, look_at, rot_xyz  # noqa: E402
from studio.cutting import TOUCH  # noqa: E402
from studio.story import SIZES, Prop, Role, Where  # noqa: E402

ROOT = core.ROOT
unit = moves.unit
ss = moves.ss
#            lens  fill  which points  elevation  f-stop
KIND = {
    "wide":    (30, 0.46, "all", 9, 9.0),
    "high":    (32, 0.56, "all", 30, 9.0),
    "top":     (35, 0.62, "all", 68, 9.0),
    "full":    (42, 0.76, "all", 5, 6.0),
    "low":     (28, 0.82, "all", -7, 6.0),
    "follow":  (40, 0.66, "all", 5, 5.0),
    "behind":  (35, 0.62, "all", 12, 6.0),
    "two":     (48, 0.84, "upper", 3, 8.0),
    "medium":  (58, 0.88, "upper", 2, 4.8),
    "over":    (48, 0.80, "head", 5, 4.5),
    "pov":     (40, 0.80, "upper", 0, 6.0),
    "close":   (80, 0.76, "head", 2, 6.3),
    "extreme": (100, 1.22, "head", 1, 8.0),
    "insert":  (70, 0.55, "all", 16, 5.0),
}
BANG = dict(explosion=0.034, shockwave=0.022, debris=0.016, lightning=0.012, bolt=0.008, splash=0.006)
MACRO = {"garden", "kitchen", "meadow"}
#            how far an effect reaches: to the sides, up, down (times its size), and for how long it is worth seeing
EXTENT = dict(brawl=(1.25, 1.35, 0.0, 2.2), explosion=(1.35, 1.7, 0.5, 1.0), shockwave=(1.7, 0.5, 0.0, 0.6), debris=(1.0, 1.4, 0.0, 0.9), transform=(0.75, 1.5, 0.0, 1.8), portal=(1.0, 1.05, 1.05, 3.5), lightning=(0.6, 2.8, 0.0, 0.5), splash=(0.9, 1.3, 0.0, 0.9),
              fire=(0.6, 1.2, 0.0, 4.0), smoke=(0.6, 1.9, 0.0, 3.0), confetti=(1.2, 1.9, 0.0, 3.0), beam=(0.3, 0.4, 0.3, 1.4), bolt=(0.3, 0.4, 0.3, 1.0), slime=(0.4, 0.4, 0.3, 1.5), shield=(1.0, 1.0, 1.0, 2.5), stars=(0.5, 0.3, 0.2, 2.0),
              tears=(0.4, 0.3, 0.3, 2.0), hearts=(0.5, 0.9, 0.0, 2.0), notes=(0.5, 0.9, 0.0, 2.0), question=(0.3, 0.5, 0.0, 1.5), exclaim=(0.2, 0.5, 0.0, 1.0), idea=(0.3, 0.6, 0.0, 1.6), zzz=(0.3, 0.8, 0.0, 3.0))


STAYS = {"stars", "sweat", "anger", "zzz", "question", "exclaim", "idea", "hearts", "notes", "tears", "glow", "shield", "steam", "sparkle", "magic", "trail", "speedlines", "embers"}


def yaw_to(a, b):
    """Direction from a to b in degrees: 0 = towards the audience, + = screen right."""
    d = np.asarray(b, float)[..., :2] - np.asarray(a, float)[..., :2]
    return np.degrees(np.arctan2(d[..., 0], -d[..., 1]))


def clamp(v, a, b):
    return max(a, min(b, v))


def gauss(v, sec, fps):
    """Smooth along time without pulling the ends."""
    s = sec * fps
    n = int(3 * s)
    if n < 1 or len(v) < 3:
        return v
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / s) ** 2)
    k /= k.sum()
    v = np.asarray(v, float)
    q = v[:, None] if v.ndim == 1 else v
    head, tail = 2 * q[:1] - q[1:n + 1][::-1], 2 * q[-1:] - q[-n - 1:-1][::-1]
    while len(head) < n:
        head = np.concatenate([head[:1].repeat(n - len(head), 0), head])
    while len(tail) < n:
        tail = np.concatenate([tail, tail[-1:].repeat(n - len(tail), 0)])
    p = np.concatenate([head, q, tail])
    o = np.stack([np.convolve(p[:, i], k, "valid") for i in range(q.shape[1])], -1)
    return o[:, 0] if v.ndim == 1 else o


def saved_prop(name, coll, size, tag):
    """A model from assets/props as a thing of the story: an empty at its foot that carries all its parts."""
    from studio import library
    c, info = library.load(name)
    bpy.context.scene.collection.children.unlink(c)
    coll.children.link(c)
    bpy.context.view_layer.update()
    P = np.array([tuple(x.matrix_world @ Vector(q)) for x in c.all_objects if x.type in ("MESH", "CURVE", "CURVES") for q in x.bound_box])
    lo, hi = P.min(0), P.max(0)
    o = core.add(bpy.data.objects.new(tag, None), coll)
    o.empty_display_size = 0.1
    for x in c.all_objects:
        if x.parent is None:
            x.parent = o
    o.scale = (size,) * 3
    o["low"], o["tall"], o["wide"], o["deep"] = float(-lo[2]) * size, float(hi[2] - lo[2]) * size, float(hi[0] - lo[0]) * size, float(hi[1] - lo[1]) * size
    o["centre"] = o["tall"] / 2 - o["low"]                                # hands take it at the middle, not at its foot
    o["half"], o["two"], o["prop"] = 0.35 * min(o["wide"], o["deep"]), int(max(o["wide"], o["tall"]) > 0.5), name
    return o, c


class Track:
    """Where the parts of a character are at every moment of the scene (world space)."""

    def __init__(self, role, p, grow, facing, span=None):
        i, z = p.info, p.size
        self.p, self.k = p, grow
        self.facing = facing
        H, u = i.get("height", 1.0), i.get("unit") or 0.45 * i.get("height", 1.0)
        self.H, self.u = H * z * grow, u * z * grow
        ey = np.array(i.get("eyes", (0, -0.2 * H, 0.75 * H)), float) * [0, 1, 1]
        top = i.get("top", H)
        half, crown, out, ex, er = span or (0.52 * u, top, 0.0, 0.0, 0.0)
        pose = getattr(p, "pose", None) or p._pose()
        head = "head" if "head" in p.rest else "root"
        g = p.ground(p.xy[:, 0], p.xy[:, 1])
        self.base = np.stack([p.xy[:, 0], p.xy[:, 1], g], -1)
        f = lambda b, q: self.base + (p.follow(b, np.asarray(q, float), pose) - self.base) * grow[:, None]
        chin = i.get("chin", H - u)
        self.eye = f(head, ey)
        self.top = f(head, (0, ey[1] * 0.2, top + 0.6 * (crown - top)))
        self.chin = f(head, (0, ey[1] * 0.8, chin))
        self.ears = [f(head, (k * half, 0, (top + chin) / 2)) for k in (1, -1)]
        nose = min(1.1 * ey[1], (i.get("mouth") or (0, 0, 0))[1])
        self.ears += [f(head, (0, y, (top + chin) / 2)) for y in (nose, 0.85 * half)]     # a head that looks to the side is as wide as it is deep
        self.ears += [f(head, (k * (ex + a * er), ey[1] - b * er, ey[2])) for k in (1, -1) for a, b in ((1, 0), (0.71, 0.71), (0, 1)) if er]     # and big eyes stand out of it
        self.lids = [f(head, (k * out, ey[1], ey[2])) for k in (1, -1)] if out > 0.8 * half else []    # eyes that stick out as far as the head does
        self.mouth = f(head, i.get("mouth") or (0, ey[1] * 1.1, ey[2] - 0.45 * (ey[2] - chin)))
        w = i.get("waist", 0.5 * H)
        mid = "spine" if "spine" in p.rest else "body" if "body" in p.rest else "root"
        self.chest = f(mid, (0, 0, w + 0.55 * (chin - w)))
        self.waist = f(mid, (0, 0, max(w * 0.86, 0.12 * H)))
        self.sides = [f(mid, (k * 0.42 * i.get("width", 0.5 * H), 0, w)) for k in (1, -1)]
        self.foot = self.base + np.stack([0 * g, 0 * g, self.top[:, 2] * 0], -1)
        low = p.g("lift") * z * grow
        self.foot[:, 2] += np.maximum(low, 0)
        self.hands = [f(f"hand.{s}", p.rest[f"hand.{s}"][:3, 3]) for s in "LR"] if "hand.L" in p.rest else []
        self.more = [f(b, p.rest[b][:3, 3] + [0, 0, 0.1 * H]) for b in p.rest if b.startswith("seg")]
        if "leg_b.L" in p.rest:
            self.more += [f("body", (k * 0.18 * H, q * H, 0.75 * H)) for k in (1, -1) for q in (-0.25, 0.75)]
        self.above = f(head, (0, ey[1] * 0.2, crown)) + [0, 0, 1.0] * (0.30 * self.u)[:, None]
        self.r = max(0.36 * i.get("width", 0.5 * H), 0.47 * u) * z * grow

    def points(self, part):
        """(F, K, 3) points that have to be in the picture."""
        head = [self.top, self.chin, *self.ears, *self.lids]
        if part == "head":
            return np.stack(head, 1)
        if part == "upper":
            return np.stack(head + [self.chest, self.waist, *self.sides], 1)
        return np.stack(head + [self.chest, self.waist, *self.sides, self.foot, *self.hands, *self.more], 1)


class Stage:
    """One scene while it is being built."""

    def __init__(self, film, sc):
        self.film, self.sc, self.fps = film, sc, film.fps
        self.N = round(sc.length * film.fps)
        self.t = np.arange(-2, self.N + 3) / film.fps
        self.F = len(self.t)
        self.w, self.h = SIZES[film.size]
        self.tall = self.h > self.w
        self.cues = []

    def at(self, t):
        """Index of a moment in the scene arrays."""
        return int(np.clip(np.searchsorted(self.t, t - 1e-6), 0, self.F - 1))

    # ------------------------------------------------------------ loading
    def build(self):
        from studio import places
        self.scene = core.reset() or bpy.context.scene
        self.scene.render.fps = self.fps
        self.coll = core.collection("FILM_" + self.film.name)
        self.place = places.build(self.sc.place, light=self.sc.light, seed=self.film.seed, scene=self.scene, **self.sc.options)
        write_map(self.place, self.sc)
        self.scene.view_settings.exposure = self.place.look.get("exposure", 0.0)
        self._cast()
        self._perform()
        for p in self.P.values():
            p.settled, p._eyes = True, None
        self._gazes()
        T = {r: Track(r, p, self.grow[r], self._facing(p), self.span[r]) for r, p in self.P.items()}
        self.T = T
        self._things()
        self._cameras()
        self._camera_gaze()
        for p in self.P.values():
            p.compose()
        self.T = {r: Track(r, p, self.grow[r], T[r].facing, self.span[r]) for r, p in self.P.items()}
        self._reframe()
        self._things(final=True)
        self._effects()
        self._bake()
        for fn in self.sc.custom:
            fn(self, self.sc)
        from studio import light
        light.refresh()
        self._sounds()

    def _cast(self):
        names = []
        for e in self.sc.events:
            for r in (e.get("who"), e.get("to")):
                r = r.role if isinstance(r, Where) else r
                if isinstance(r, Role) and all(r is not x for x in names):
                    names.append(r)
        self.P, self.grow, self.vis, self.groups, self.span = {}, {}, {}, {}, {}
        for i, r in enumerate(names):
            a = Actor.load(r.asset, self.scene)
            self.span[r] = head_span(a)
            a.arm.scale = (r.size,) * 3
            self.groups[r] = a.coll
            self.P[r] = moves.Performer(a, self.t, self.place.ground, seed=self.film.seed + 7 * i + zlib.crc32(r.tag.encode()) % 50, size=r.size)
            self.grow[r], self.vis[r] = np.ones(self.F), np.zeros(self.F, bool)
        for c in self.groups.values():                                    # out of the way while the cameras look for a free view
            c.hide_viewport = True

    # ------------------------------------------------------------ acting
    def _where(self, x, z=None):
        """(F,3) positions of anything a script can name."""
        if isinstance(x, Role):
            return self.T[x].chest if hasattr(self, "T") else self.P[x].eyes()
        if isinstance(x, Where) and not hasattr(self, "T"):                # before the tracks exist: near enough for the eyes
            p = self.P[x.role]
            eye, foot = p.eyes(), np.stack([p.xy[:, 0], p.xy[:, 1], self.place.ground(p.xy[:, 0], p.xy[:, 1])], -1)
            return dict(head=eye, mouth=eye, above=eye + [0, 0, 0.4 * p.H], feet=foot).get(x.part, (eye + foot) / 2)
        if isinstance(x, Where):
            k = self.T[x.role]
            if x.part.startswith("hand"):
                return self.P[x.role].grip("L" if x.part.endswith("l") else "R")[0] if hasattr(self.P[x.role], "pose") else k.chest
            return dict(head=k.eye, above=k.above, mouth=k.mouth, body=k.chest, feet=k.base)[x.part]
        if isinstance(x, Prop):
            return self.things[x]["pos"] if hasattr(self, "things") and x in self.things else self._rest(x)
        if isinstance(x, str):
            q = self.place.spots.get(x)
            if q is None:
                q = dict(left=(-4, 0), right=(4, 0), back=(0, 5), front=(0, -5), up=(0, -1, 5), down=(0, -1.2, 0), camera=(0, -8, 1.2)).get(x, (0, -6, 1))
            x = q[:2] if len(q) == 3 and x in self.place.spots else q
        x = np.asarray(x, float)
        if len(x) == 2:
            x = np.array([x[0], x[1], float(self.place.ground(x[0], x[1])) + (0.5 if z is None else z)])
        return np.broadcast_to(x, (self.F, 3))

    def _rest(self, prop):
        """A thing before anybody touched it."""
        for s in prop.states:
            if s["state"] == "rest" and s.get("at") is not None:
                return self._where(s["at"], 0.1)
        return self._where((0, 0), 0.4)

    def _near(self, r, t):
        """The closest other character in the picture at a moment."""
        i = self.at(t)
        o = [x for x in self.P if x is not r and self.vis[x][i] and np.linalg.norm(self.P[x].xy[i] - self.P[r].xy[i]) > 0.15]
        return min(o, key=lambda x: np.linalg.norm(self.P[x].xy[i] - self.P[r].xy[i])) if o else None

    def _face(self, r, f, t, soft=55):
        """The direction to stand in: a number, a word, somebody to face (never with the back to the audience), or by itself."""
        i = self.at(t)
        p = self.P[r]
        if isinstance(f, (int, float)):
            return float(f)
        if isinstance(f, str) and f in ("left", "right", "back", "front", "camera", "audience"):
            return dict(left=-75.0, right=75.0, back=180.0).get(f, 0.0)
        if f is None:
            f = self._near(r, t)
            soft = min(soft, 42)
            if f is None:
                return 8.0 if self.P[r].xy[i][0] < 0 else -8.0
        q = self.P[f].xy[i] if isinstance(f, Role) else self._where(f)[i]
        d = float(moves.wrap(yaw_to(p.xy[i], q)))
        return clamp(d, -soft, soft) if abs(d) < 150 else soft * (1 if d > 0 else -1) * 0.8

    def _cut(self, t):
        """The moment of the cut when it is less than a picture away: whoever changes places there does it unseen."""
        c = min((float(self.t[s["f0"] + 2]) for s in self.sc.shots), key=lambda c: abs(c - t), default=t)
        return c if abs(c - t) < 1.01 / self.fps else t

    def _hold(self, r, s):
        """Picture numbers of a shot with the two before and behind it that only serve the motion blur. Whoever jumps to another place at the cut stays where the shot has them."""
        i, a, z = np.arange(s["f0"], s["f1"] + 4), s["f0"] + 2, s["f1"] + 1
        b = self.T[r].base
        far = lambda j, k: k > j and np.abs(np.diff(b[j:k + 1], axis=0)).max() > 0.4
        return np.clip(i, a if far(i[0], a) else i[0], z if far(z, i[-1]) else i[-1])

    def _perform(self):
        sc, P = self.sc, self.P
        E = sorted(enumerate(sc.events), key=lambda x: (x[1]["t0"], x[0]))
        E = [e for _, e in E]
        early = lambda t: -1.0 if t <= 0.36 else t
        for e in E:
            if e["kind"] == "feel":
                P[e["who"]].feel(early(e["t0"]), e["mood"], e.get("much", 1.0))
        for p in P.values():
            p.begin()
        self._holds(E)
        for e in E:                                                       # first of all everybody gets a place (facing somebody needs to know where they are)
            if e["kind"] == "place" and e["t0"] <= 0.36:
                P[e["who"]].put(-1.0, e["at"])
                self.vis[e["who"]][:] = True
        flying = {r: 0.0 for r in P}
        for n, e in enumerate(E):
            k, r, a, b = e["kind"], e.get("who"), e["t0"], e["t1"]
            p = P.get(r)
            if k in ("place", "hide", "show"):
                a = self._cut(a)
            if k == "place":
                t = early(a)
                p.put(t, e["at"])
                self.vis[r][self.at(t):] = True
                p.put(t, e["at"], self._face(r, e.get("face"), max(t, 0), 55 if e.get("face") is not None else 38))
            elif k == "travel":
                flying[r] = self._travel(r, p, e, a, b, flying[r])
            elif k == "turn":
                p.turn(a, self._face(r, e["to"], a, 80), 0.45)
            elif k == "act":
                tg = e.get("to")
                if tg is not None:
                    d = self._face(r, tg, a, 62)
                    if abs(float(moves.wrap(d - p.yaw[self.at(a)]))) > 40 and p.seated[self.at(a)] < 0.5:
                        p.turn(max(a - 0.22, 0), d, 0.35)
                p.act(e["name"], a, e["sec"], self._goal(tg), e.get("side"), e.get("power", 1.0))
            elif k == "say":
                p.speak(a, e["line"], e.get("power", 1.0))
                to = e.get("to") if isinstance(e.get("to"), Role) else None
                still = lambda q, t: p_still(self.P[q], self.at(t))
                if to is not None and still(r, a):
                    d = self._face(r, to, a, 58)
                    if abs(float(moves.wrap(d - p.yaw[self.at(a)]))) > 38:
                        p.turn(max(a - 0.25, 0), d, 0.45)
                for q in P:
                    if q is not r and self.vis[q][self.at(a)] and still(q, a) and (to is None or q is to) and not e.get("sound"):
                        d = self._face(q, r, a, 55)
                        if abs(float(moves.wrap(d - P[q].yaw[self.at(a)]))) > 62:
                            P[q].turn(a + 0.12, d, 0.5)
            elif k == "sit":
                z = e.get("on")
                g = float(self.place.ground(*p.xy[self.at(a)]))
                if e.get("yaw") is not None:
                    p.turn(max(a - 0.2, 0), e["yaw"], 0.3)
                p.sit(a, e.get("until"), None if z is None else max(0.05, z - g if e.get("yaw") is not None else z))
            elif k == "lie":
                p.lie(a, e.get("until"))
            elif k == "hide":
                self.vis[r][self.at(a if a > 0.36 else -1):] = False
            elif k == "show":
                self.vis[r][self.at(a if a > 0.36 else -1):] = True
            elif k == "grow":
                k0 = self.grow[r][self.at(a)]
                self.grow[r] = np.where(self.t >= a, k0 + (e["size"] / r.size - k0) * moves.keys(self.t, (a, 0), (max(b, a + 0.1), 1, "back")), self.grow[r])

    def _travel(self, r, p, e, a, b, high):
        """Walking, running, flying; people who come in are already on their way, people who leave keep going."""
        pts = [np.array(q, float) for q in e["pts"]]
        v = moves.speed(p.info, e["style"]) * p.size
        p0 = p.xy[self.at(a)].copy()
        if e.get("entering"):
            ext = v * min(max(a, 0) + 0.15, 3.0)
            d = p0 - pts[0]
            p0 = p0 + d / max(np.linalg.norm(d), 1e-6) * ext
            a = a - ext / v
            p.put(a, p0)
            self.vis[r][self.at(a):] = True
        if e.get("leaving") or e.get("gone"):
            ext = v * min(self.t[-1] - b + 0.1, 3.0)
            d = pts[-1] - (pts[-2] if len(pts) > 1 else p0)
            if ext > 0.05:
                pts.append(pts[-1] + d / max(np.linalg.norm(d), 1e-6) * ext)
                b += ext / v
        h = e.get("height") or 0.0
        if e.get("thrown") is not None:
            p.fling(pts[-1], a, b, h, e["thrown"])
            if e.get("face") is not None:
                p.turn(b + 1.0, self._face(r, e["face"], b, 55), 0.42)
            return 0.0
        p.travel(pts, a, b, e["style"])
        if h or high:
            T = b - a
            up, dn = min(0.6, 0.35 * T), min(0.6, 0.35 * T)
            end = h if e.get("land") is False else 0.0
            p.add("lift", moves.keys(self.t, (a, high), (a + up, max(h, high)), (b - dn, max(h, high)), (b, end, "smooth")) - 0.0 if not high else
                  np.where(self.t >= a, moves.keys(self.t, (a, high), (a + up, max(h, high)), (b - dn, max(h, high)), (b, end)) - high, 0))
            if p.kind in ("biped", "critter") and p.gait != "hover":
                w = ss(a, a + 0.3, self.t) * (1 - ss(b - 0.3, b, self.t))
                p.add("bend", 32 * w)
                p.add("hp", -26 * w)
                for s in "LR":
                    p.arm(s, w, (0.42, 0.90, 0.30) if s == "R" else (0.55, -0.55, -0.55), (0.12, 0.98, 0.25) if s == "R" else (0.40, -0.75, -0.60), 0, "fist")
                    p.add("fy" + s, 0.30 * p.leg * w)
                    p.add("fz" + s, 0.22 * p.leg * w)
                    p.add("fp" + s, 55 * w)
            p.steps = [x for x in p.steps if not (a - 0.1 <= x[0] <= b)]
            p.mark("whoosh", a, length=T)
            high = end
        if e.get("gone"):
            self.vis[r][self.at(b):] = False
        elif not e.get("leaving"):
            f = e.get("face")
            d = self._face(r, f, b, 55)
            if abs(float(moves.wrap(d - p.yaw[self.at(b)]))) > 6:
                p.turn(b - 0.12, d, 0.42)
        return high

    def _goal(self, x):
        """What an action or a gaze aims at, in the form Performer understands."""
        if x is None:
            return None
        if isinstance(x, Role):
            return self.P[x]
        if isinstance(x, (Prop, Where)):
            return lambda t, x=x: np.asarray(self._where(x))
        return np.array(self._where(x)[0])

    def _holds(self, E):
        """Arms that carry something stay in front of the body until it is given away."""
        open_ = {}
        spans = []
        for e in E:
            if e["kind"] == "hold":
                open_[id(e["prop"])] = e
            elif e["kind"] == "release" and id(e["prop"]) in open_:
                h = open_.pop(id(e["prop"]))
                spans.append((h["who"], h["t0"], e["t1"], h["hand"]))
            elif e["kind"] == "act" and e["name"] == "eat":
                for k, h in list(open_.items()):
                    if h["who"] is e["who"]:
                        spans.append((h["who"], h["t0"], e["t1"], h["hand"]))
                        open_.pop(k)
        spans += [(h["who"], h["t0"], self.t[-1] + 9, h["hand"]) for h in open_.values()]
        for r, a, b, hand in spans:
            p = self.P[r]
            a = -1.0 if a <= 0.36 else a
            w = (np.ones(self.F) if a < 0 else ss(a - 0.05, a + 0.25, self.t)) * (1 - ss(b - 0.05, b + 0.25, self.t))
            if hand == "B":
                p.arm("LR", 0.96 * w, (0.34, 0.42, -0.84), (-0.24, 0.93, 0.10), 40, (0.15, 0.2, 0.1))
            else:
                p.arm(hand, 0.94 * w, (0.34, 0.12, -0.93), (0.12, 0.93, 0.22), 60, "hold")

    # ------------------------------------------------------------ looking
    def _gazes(self):
        """Who looks at what: explicit wishes first, otherwise at whoever speaks or moves."""
        E = sorted(self.sc.events, key=lambda e: e["t0"])
        rng = np.random.default_rng(self.film.seed + 5)
        self.cam_gaze = []
        lock = {r: -9.0 for r in self.P}
        aim = {}
        felt = {r: [(e["t0"], e["mood"]) for e in E if e["kind"] == "feel" and e["who"] is r] for r in self.P}
        asleep = lambda r, t: next((m for a, m in reversed(felt[r]) if a <= max(t, 0.36) + 0.05), None) == "sleep"

        def see(r, t, x, head=1.0, wish=False):
            if asleep(r, t) and not wish:                                 # who sleeps does not look around
                if aim.get(r, 0) is not None:
                    aim[r] = None
                    self.P[r].look(t, None, head)
                return
            aim[r] = x.role if isinstance(x, Where) else x
            if isinstance(x, str) and x in ("camera", "audience"):
                self.cam_gaze.append((r, t))
                self.P[r].look(t, "camera", head)
            else:
                self.P[r].look(t, self._goal(x), head)
        talk = [(e["t0"], e["t1"]) for e in E if e["kind"] == "say"]
        quiet = lambda t: not any(a - 0.2 <= t <= b for a, b in talk)
        for r in self.P:
            o = self._near(r, 0.0)
            see(r, -1.0, o if o is not None else (float(self.P[r].xy[2][0]) * 0.6, -7.0, 0.9 * r.height))
        for e in E:
            k, r, a = e["kind"], e.get("who"), e["t0"]
            i = self.at(a)
            if k == "look":
                see(r, a, e["to"] if e["to"] is not None else self._near(r, a), wish=True)
                lock[r] = a + 5.0
            elif k == "feel" and e["mood"] == "sleep" and lock[r] < a + 4.9:
                see(r, a, None)
            elif k == "say":
                to = e.get("to") or self._near(r, a)
                if lock[r] < a or e.get("to") is not None:
                    see(r, a - 0.12, to if to is not None else "camera", 0.9)
                    lock[r] = -9
                for q in self.P:
                    if q is not r and self.vis[q][i] and lock[q] < a:
                        see(q, a + rng.uniform(0.08, 0.35), r)
            elif k == "act" and e.get("to") is not None:
                see(r, a - 0.08, e["to"])
                if e["name"] in ("point", "reach", "throw", "stop") and lock[r] < a:
                    back = e["t1"] - 0.15
                    if e["t1"] < self.t[-1] - 0.3:
                        see(r, back, self._near(r, back) if not isinstance(e["to"], Role) else e["to"])
                    for q in self.P:
                        if q is not r and self.vis[q][i] and lock[q] < a and e["name"] in ("point", "throw"):
                            see(q, a + rng.uniform(0.25, 0.45), e["to"])
            elif k in ("place", "show") and a > 0.36 and aim.get(r) is not self._near(r, a + 0.05):
                see(r, a - 0.02, self._near(r, a + 0.05) or "camera")
            elif k == "hide" or k == "travel" and e.get("gone"):          # nobody keeps staring at somebody who is not there any more
                b = e["t1"] if k == "travel" else a
                for q in self.P:
                    if q is not r and aim.get(q) is r and self.vis[q][self.at(b + 0.1)]:
                        see(q, b + rng.uniform(0.15, 0.5), self._near(q, b + 0.1) or "camera")
            if k == "travel":
                f = e.get("face")
                see(r, a - 0.05, f if isinstance(f, (Role, Prop)) else None)
                if not (e.get("leaving") or e.get("gone")):
                    o = f if isinstance(f, (Role, Prop)) else self._near(r, e["t1"])
                    if o is not None:
                        see(r, e["t1"] - 0.1, o)
                if quiet(a):
                    for q in self.P:
                        if q is not r and self.vis[q][i] and lock[q] < a:
                            see(q, a + rng.uniform(0.15, 0.5), r)
            elif k == "effect" and e["name"] in ("explosion", "sparkle", "magic", "portal", "lightning", "beam", "splash", "fire", "transform", "bolt", "shockwave"):
                for q in self.P:
                    x = self._where(e["at"])[i]
                    if self.vis[q][i] and lock[q] < a and np.linalg.norm(x[:2] - self.P[q].xy[i]) > 0.5:
                        see(q, a + rng.uniform(0.06, 0.2), e["at"])
            elif k == "act" and e["name"] in ("jump", "fall", "dance", "sneeze", "roar", "cheer", "stomp", "laugh", "cry", "faint") and quiet(a):
                for q in self.P:
                    if q is not r and self.vis[q][i] and lock[q] < a:
                        see(q, a + rng.uniform(0.1, 0.35), r)

    def _facing(self, p):
        """Direction of the face as it will be once the head follows the gaze (degrees)."""
        y0 = p.yaw + p.g("twist") + p.g("cy")
        out = np.zeros(self.F)
        ks = sorted(p.gaze, key=lambda g: g[0])
        for i, (t0, g, head) in enumerate(ks):
            if g is None:
                y = np.zeros(self.F)
            else:
                q = self._where("camera") if isinstance(g, str) else p._target(g)
                y = moves.wrap(yaw_to(p.eyes(), q) - y0)
                y = p.head_turn(y, y0, head)
            w = ss(t0, t0 + 0.34, self.t) if i else np.ones(self.F)
            out = out * (1 - w) + y * w
        return y0 + out

    def _camera_gaze(self):
        """Looking at the audience means looking into the lens of the shot that is on."""
        cam = np.zeros((self.F, 3))
        for s in self.shots:
            cam[s["f0"] + 2:s["f1"] + 2] = s["pos"][2:-2]
        cam[:2], cam[self.shots[-1]["f1"] + 2:] = cam[2], cam[self.shots[-1]["f1"] + 1]
        for p in self.P.values():
            p.gaze = [(t, cam if isinstance(g, str) else g, h) for t, g, h in p.gaze]
            p._target = lambda g, p=p, f=p._target: g if isinstance(g, np.ndarray) and g.ndim == 2 else f(g)

    # ------------------------------------------------------------ things
    def _things(self, final=False):
        """Path of every prop: standing, carried, flying."""
        from studio import props
        if not hasattr(self, "things"):
            self.things = {}
            for p in self.sc.props:
                if p.kind in props.PROPS:
                    o, c = props.make(p.kind, self.coll, p.size, p.colour, p.tag, **p.spec), None
                else:
                    o, c = saved_prop(p.kind, self.coll, p.size, p.tag)
                self.things[p] = dict(obj=o, coll=c)
                (c or o).hide_viewport = True
        for p, q in self.things.items():
            self._path(p, q)

    def _path(self, prop, q):
        o, F, t = q["obj"], self.F, self.t
        low, half = float(o.get("low", 0.0)), float(o.get("half", 0.05))
        pos, R = np.zeros((F, 3)), np.tile(rot_xyz(np.array([[0, 0, float(prop.face)]])), (F, 1, 1))
        vis, size = np.zeros(F, bool), np.ones(F)
        S = sorted(prop.states, key=lambda s: s["t"])
        for n, s in enumerate(S):
            i = 0 if s["t"] <= 0.36 else self.at(s["t"])
            m = slice(i, F)
            was, wasR, seen = pos[max(i - 1, 0)].copy(), R[max(i - 1, 0)].copy(), vis[max(i - 1, 0)] and i > 0
            if s["state"] == "hidden":
                vis[m] = False
            elif s["state"] == "rest":
                vis[m] = True
                x = np.array(self._where(s["at"], low)[i])
                pos[m] = x
            elif s["state"] == "held":
                vis[m] = True
                P = self.P[s["who"]]
                if not hasattr(P, "pose"):
                    P.pose = P._pose()
                    g, G = P.grip(s["hand"])
                    del P.pose
                else:
                    g, G = P.grip(s["hand"])
                k = self.grow[s["who"]]
                base = np.stack([P.xy[:, 0], P.xy[:, 1], self.place.ground(P.xy[:, 0], P.xy[:, 1])], -1)
                g = base + (g - base) * k[:, None]
                a = np.radians(P.yaw)
                fwd = np.stack([np.sin(a), -np.cos(a), 0 * a], -1)
                big = max(half - 0.035, 0)
                g = g + fwd * (big * (0.95 if s["hand"] != "B" else 0.55)) + np.array([0, 0, 1.0]) * (big * (0.25 if s["hand"] != "B" else -0.35) - float(o.get("centre", 0.0)))
                stick = o.get("tall", 0.1) > 3.2 * half and s["hand"] != "B" and not o.get("two", 0)
                H = G if stick else rot_xyz(np.stack([P.g("bend") * 0.6 + P.g("cp") * 0.5, 0 * a, P.yaw + float(prop.face)], -1))
                w = (ss(t[i], t[i] + 0.16, t) if seen else np.ones(F))[m]
                pos[m] = was * (1 - w)[:, None] + g[m] * w[:, None]
                R[m] = H[m]
            elif s["state"] == "fly":
                vis[m] = True
                T = max(s["sec"], 0.05)
                tg = s["at"]
                end = np.array(self._where(tg, low)[self.at(s["t"] + T)])
                u = np.clip((t[m] - s["t"]) / T, 0, 1)
                d = was if seen or i == 0 else end
                x = d + (end - d) * u[:, None]
                x[:, 2] += 4 * s.get("height", 0.0) * u * (1 - u) + (0 if s.get("height") else (d[2] - end[2]) * (u - u * u))
                if isinstance(tg, (Role, Where)):                         # it hits somebody and drops to the floor
                    v = np.clip((t[m] - s["t"] - T) / 0.42, 0, 1)
                    side = np.array([0.35 * (1 if end[0] >= d[0] else -1) * -1, -0.45, 0])
                    f = np.array([end[0] + side[0], end[1] + side[1], 0])
                    f[2] = float(self.place.ground(f[0], f[1])) + low
                    x = x + (f - end) * np.stack([v, v, v * v], -1)
                    u = u + v
                pos[m] = x
                if s.get("shrink"):
                    size[m] = 1 - s["shrink"] * ss(0.25, 1.0, u)
                spin = s.get("spin", 0.0)
                if spin:
                    a = spin * np.minimum(t[m] - s["t"], T + 0.42)
                    R[m] = rot_xyz(np.stack([a * 0.3, a, 0 * a], -1)) @ wasR
                else:
                    R[m] = wasR
        q |= dict(pos=pos, R=R, vis=vis, size=size, half=half, tall=float(o.get("tall", 0.2)), wide=float(o.get("wide", 0.2)))

    def _effects(self):
        self.fx = []
        if not self.sc.effects:
            return
        from studio import effects
        for n, e in enumerate(self.sc.effects):
            i = self.at(e["t0"])
            at = np.array(self._where(e["at"], 0.0)[i])
            to = np.array(self._where(e["to"], 0.4)[i]) if e.get("to") is not None else None
            goes = at
            if e["name"] in STAYS and isinstance(e["at"], (Role, Where, Prop)):   # stars, sweat and hearts stay with the one they belong to
                W = np.asarray(self._where(e["at"], 0.0))
                goes = lambda t, W=W: np.stack([np.interp(np.atleast_1d(t), self.t, W[:, k]) for k in range(3)], -1)
            kw = dict(e["spec"])
            for k, v in (("colour", e["colour"]), ("seconds", e["sec"])):
                if v is not None:
                    kw[k] = v
            if e["name"] in ("explosion", "debris", "rain"):
                kw.setdefault("floor", self.place.ground)
            x = effects.make(e["name"], self.coll, e["t0"], goes, to, size=e["size"], seed=self.film.seed + n, **kw)
            self.fx.append((e, x, at))

    # ------------------------------------------------------------ cameras
    def _cameras(self):
        bpy.context.view_layer.update()
        self.dg = bpy.context.evaluated_depsgraph_get()
        self.shots = self.sc.shots
        prev = None
        for s in self.shots:
            self._frame(s, prev)
            prev = s
            core.log(f"shot {s['name']}: {s['kind']} on {', '.join(getattr(x, 'tag', '?') for x in s['who']) or 'the place'}, camera {s['az']:.0f} deg, {s['dist']:.1f} away, lens {np.mean(s['lens_']):.0f}, {s['clear'] * 100:.0f}% free")

    def _seen(self, r, sl, share=0.25):
        return self.vis[r][sl].mean() > share

    def _frame(self, s, prev):
        """Find a camera for a shot: the wished size and side first, then the nearest one from which nothing is in the way."""
        sl = slice(s["f0"], s["f1"] + 4)
        t = self.t[sl]
        core_ = slice(s["f0"] + 2, s["f1"] + 2)
        kind = s["kind"]
        cast = [r for r in self.P if self._seen(r, core_)]
        on = [x.role if isinstance(x, Where) else x for x in s["on"]]
        who = [x for x in on if isinstance(x, Role) and x in self.P and self._seen(x, core_, 0.05)]
        items = [x for x in on if isinstance(x, Prop) and self.things[x]["vis"][core_].mean() > 0.1]
        point = next((np.asarray(self._where(x)[self.at(self.t[core_][0])]) for x in on if isinstance(x, (tuple, list, str))), None)
        if not who and not items and point is None:
            who = cast
            if kind in ("medium", "close", "over", "extreme", "insert") and len(who) != 1:
                kind = "full"
        if kind == "insert" and not items and point is None:
            kind = "close" if who else "wide"
        if kind in ("wide", "high", "top") and who:
            who = who + [r for r in cast if all(r is not w for w in who)]
            used = [x for e in self.sc.events for x in (e.get("to"), e.get("at"), e.get("prop"), e.get("face")) if isinstance(x, Prop)]
            items += [x for x in self.things if any(x is u for u in used) and all(x is not y for y in items) and self.things[x]["vis"][core_].mean() > 0.5]   # what the story is about shows as well
        to = s["to"].role if isinstance(s["to"], Where) else s["to"]
        if kind == "over":
            to = to if isinstance(to, Role) and to in cast and who and to is not who[0] else next((r for r in cast if who and r is not who[0]), None)
            i = self.at((t[0] + t[-1]) / 2)
            if to is None or not 0.5 < np.linalg.norm(self.P[to].xy[i] - self.P[who[0]].xy[i]) / max(to.height, who[0].height) < 3.6:
                kind = "medium"
        lens, fill, part, el, stop = KIND[kind]
        self.flat = False
        lens = s["lens"] or lens * (0.86 if self.tall else 1.0)
        A = self._points(who, items, point, part, sl, s)
        size = max([float(np.mean(self.T[r].H[core_])) for r in who] + [self.things[x]["tall"] * 1.6 for x in items] + [0.25])
        face, swing = self._look_dir(who, core_) if who else (0.0, 0.0)
        az = self._side(s, kind, who, face, swing if len(who) == 1 else 0.0, prev)
        if self.tall and kind == "wide":
            el = 4
        if len(who) == 1 and s["height"] is None:                         # somebody on their back is looked at from above
            down = float(np.mean(np.abs(self.P[who[0]].g("tilt")[core_]) > 45))
            self.flat = down > 0.4 and kind in ("close", "extreme", "medium", "full")
            el += 34 * down if self.flat else 0
        lo, hi = self.place.view
        if s["angle"] is None and kind != "behind":
            az = clamp(az, lo, hi)
        others = [r for r in cast if all(r is not w for w in who)]
        best = None
        free = s["angle"] is None and s["height"] is None
        tries = [(0, 0, 1.0)] + ([(d, e, k) for k in (1.0, 0.82, 0.66) for e in (0, 7, 15) for d in (0, -10, 10, -20, 20, -32, 32, -46, 46) if (d, e, k) != (0, 0, 1.0)] if free else [])
        for d, e, k in tries:
            a = az + d
            if free and not lo - 1 <= a <= hi + 1 and kind != "behind":
                continue
            c = self._place(s, kind, A, a, el + e, lens, fill, k, size, who, to, face, sl)
            v = self._free(c, A, who, others, sl)
            score = 3 * v - abs(d) / 45 - e / 28 - (1 - k) * 1.4 - self._crowd(c, who, others, sl, kind)
            if best is None or score > best[0]:
                best = (score, v, c, a)
            if best[1] > 0.93 and best[0] > 2.75 - (abs(d) / 45):
                break
        _, v, c, a = best
        pos, tgt, f = self._move(s, kind, c, a, t, size)
        s |= dict(pos=pos, target=tgt, lens_=f, az=a, dist=float(np.linalg.norm(pos - tgt, axis=1).mean()), clear=v, who=who or items, solved=kind, stop=stop * (0.62 if self.place.name in MACRO and kind != "wide" else 1.0), size=size, others=others)
        s["zoomed"] = s["move"] == "zoom"
        s["focus"] = self._focus(s, who, items, point, sl)
        s["blocked"] = [r for r in others if self._in_way(r, pos, s["focus"], sl)] if kind in ("close", "medium", "extreme", "insert") else []

    def _points(self, who, items, point, part, sl, s):
        """(F,K,3) everything the picture has to hold."""
        L = []
        for r in who:
            P = self.T[r].points(part)[self._hold(r, s)].copy()
            v = self.vis[r][sl]
            for e in self.sc.events:                                      # somebody coming in or going out may do so through the edge of the picture
                if e["kind"] == "travel" and e["who"] is r and (e.get("entering") or e.get("gone") or e.get("leaving")) and s["kind"] not in ("follow",):
                    T = e["t1"] - e["t0"]
                    v = v & ((self.t[sl] > e["t1"] - 0.25 * T) | (self.t[sl] < e["t0"] - 9)) if e.get("entering") else v & (self.t[sl] < e["t0"] + 0.3 * T)
            if not v.any():
                continue                                                  # still on the way: the picture does not wait for them
            i = np.nonzero(v)[0]
            j = np.clip(np.searchsorted(i, np.arange(len(v))), 0, len(i) - 1)
            L.append(P[i[j]])                                             # hidden moments repeat the nearest visible one
            for e in self.sc.events:                                      # what the hands are busy with belongs into the picture
                if e["kind"] == "act" and e["who"] is r and isinstance(e.get("to"), Prop) and e["to"] in self.things and part == "all":
                    m = np.nonzero((self.t[sl] >= e["t0"] - 0.3) & (self.t[sl] <= e["t1"]))[0]
                    if len(m):
                        c = self.things[e["to"]]["pos"][sl][m[np.clip(np.searchsorted(m, np.arange(len(v))), 0, len(m) - 1)]]
                        h = 0.5 * max(self.things[e["to"]]["tall"], self.things[e["to"]]["wide"])
                        L.append(np.stack([c + [h, 0, h], c - [h, 0, h]], 1))
        for x in items:
            q = self.things[x]
            h, w = max(q["tall"], 0.12), max(q["wide"], 0.12) / 2
            c = q["pos"][sl]
            L.append(np.stack([c + [0, 0, 0.6 * h], c - [0, 0, 0.4 * h], c + [w, 0, 0], c - [w, 0, 0]], 1))
        if point is not None:
            L.append(np.broadcast_to(np.stack([point + [0, 0, 0.3], point - [0, 0, 0.3], point + [0.3, 0, 0], point - [0.3, 0, 0]]), (sl.stop - sl.start, 4, 3)))
        if s["kind"] in ("wide", "full", "low", "two", "high", "follow") and part != "head":
            t0, t1 = self.t[sl][2], self.t[sl][-3]
            for e in self.sc.effects:                                     # the explosion belongs into the picture as well
                q = EXTENT.get(e["name"])
                own = e.get("fight") or [x for x in [e["at"].role if isinstance(e["at"], Where) else e["at"]] if isinstance(x, Role)]
                if own and not any(o is w for o in own for w in who):     # what happens around somebody else needs no room here
                    continue
                if q and e["t0"] < t1 - 0.2 and e["t0"] + (e["sec"] or q[3]) > t0 + 0.2:
                    i, z = self.at(max(e["t0"], t0) if e["name"] in STAYS else e["t0"]), e["size"]
                    for k, x in enumerate((e["at"], e.get("to"))):
                        if x is not None:
                            p = np.array(self._where(x, 0.0)[i])
                            w = q[0] * z * (0.6 if self.tall else 1.0)
                            L.append(np.broadcast_to(np.stack([p + [w, 0, 0.3 * q[1] * z], p + [-w, 0, 0.3 * q[1] * z], p + [0, 0, q[1] * z], p - [0, 0, q[2] * z]]), (sl.stop - sl.start, 4, 3)))
        if not L:                                                         # an empty stage: show the place
            g = float(self.place.ground(0.0, 0.5))
            L.append(np.broadcast_to(np.array([[-1.5, 0.5, g], [1.5, 0.5, g], [0, 0.5, g + 1.5], [0, 0.5, g]]), (sl.stop - sl.start, 4, 3)))
        return np.concatenate(L, 1)

    def _look_dir(self, who, sl):
        """(middle direction of the faces, how far it swings) during a shot."""
        a = np.concatenate([np.radians(self.T[r].facing[sl]) for r in who])
        m = float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())))
        d = moves.wrap(np.degrees(a) - m)
        lo, hi = np.percentile(d, 12), np.percentile(d, 88)
        return m + float(lo + hi) / 2, float(hi - lo)

    def _side(self, s, kind, who, face, swing, prev):
        """The angle of the camera around the subject (0 = from the audience)."""
        if s["angle"] is not None:
            return float(s["angle"])
        flip = 1 if s["seed"] % 2 else -1
        if kind == "behind":
            return face + 180 + 22 * flip
        if kind in ("wide", "high", "top"):
            a = (30 if self.tall and len(who) > 1 else 13) * flip + 0.15 * clamp(face, -60, 60)
        elif len(who) > 1 or not who:
            a = (38 if self.tall else 12) * flip + 0.2 * clamp(face, -60, 60)
        elif kind in ("full", "low", "follow") and abs(face) > 50:
            a = 0.52 * clamp(face, -110, 110)
        elif abs(face) > 30:
            a = face - 30 * (1 if face > 0 else -1)
        else:
            a = face + 19 * flip * clamp(1.4 - swing / 60, 0, 1)
        if prev is not None and [id(x) for x in prev.get("who", [])] == [id(x) for x in who] and abs(a - prev["az"]) < 24 and prev["solved"] == kind:
            a = prev["az"] + 30 * (-1 if prev["az"] > 0 else 1)           # the same subject again: come from somewhere else, or it looks like a mistake
        return a

    def _place(self, s, kind, A, az, el, lens, fill, near, size, who, to, face, sl):
        """Camera centre and distance so that all points fill the wished share of the picture."""
        W, H = self.w / max(self.w, self.h), self.h / max(self.w, self.h)
        k = 36.0 / lens
        n = len(A)
        cen = A.mean(1)
        travel = np.ptp(cen[:, :2], axis=0)
        body = np.ptp(A.mean(0), axis=0).max()
        path = float(np.hypot(*travel))
        follow = kind == "follow" or path > (0.30 if kind in ("close", "extreme", "medium", "over", "insert") else 1.25) * max(body, 0.3 * size)
        if follow:
            m = gauss(cen, 0.30 if kind != "follow" else 0.22, self.fps)
            zspan = np.ptp(cen[:, 2])
            m[:, 2] = np.median(cen[:, 2]) + (m[:, 2] - np.median(cen[:, 2])) * (1.0 if zspan > 0.8 * size else 0.35)
        else:
            q = A[::2].reshape(-1, 3)
            m = np.broadcast_to((np.percentile(q, 3, 0) + np.percentile(q, 97, 0)) / 2, (n, 3)).copy()
        a, e = math.radians(az), math.radians(el)
        back = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
        right = np.array([math.cos(a), math.sin(a), 0.0])
        up = np.cross(right, -back)
        up = up / np.linalg.norm(up) * (1 if up[2] >= 0 else -1)
        rel = (A - m[:, None])[::2]
        x, y, z = rel @ right, rel @ up, rel @ back
        if kind == "over":
            return self._over(s, who, to, lens, sl, az)
        d = 4 * size
        ox = oy = 0.0
        wf = min(0.90, fill * (1.12 if not self.tall else 1.9 if kind in ("wide", "high", "top") else 1.25))
        for _ in range(6):                                                # perspective: what is nearer looks bigger, so approach the answer step by step
            q = np.maximum(d - z, 0.15 * d)
            u, v = (x - ox) / (q * k * W), (y - oy) / (q * k * H)
            a0, a1 = (np.percentile(u, 2), np.percentile(u, 98)) if not follow else (u.min(), u.max())
            b0, b1 = (np.percentile(v, 2), np.percentile(v, 98)) if not follow else (v.min(), v.max())
            ox += (a0 + a1) / 2 * d * k * W
            oy += (b0 + b1) / 2 * d * k * H
            d *= max((a1 - a0) / wf, (b1 - b0) / fill, 0.05)
            d = max(d, 0.25 * size)
        if kind in ("wide", "high", "top"):
            d = max(d, 2.3 * size / (k * H) if not self.tall else 3.0 * size / (k * H))
        d = min(d * near, self.place.reach)
        fw, fh = d * k * W, d * k * H
        tight = len(who) == 1 and kind in ("close", "medium", "extreme")
        if tight:                                                         # in a narrow picture the whole face stays inside, also when the camera has come nearer
            go = clamp((n - 5) / self.fps / 3.0, 0.45, 1.3)
            room = 0.5 * {"push": 1 - 0.075 * go, "pull": 1 - 0.07 * go, "zoom": 0.8}.get(s["move"], 1.0) - 0.035
            flat = x * d / np.maximum(d - z, 0.15 * d)
            left, rite = float(np.percentile(flat, 0.5)), float(np.percentile(flat, 99.5))
            grow = max((rite - left) / (2 * room) / fw, 1.0)
            d, fw, fh = d * grow, fw * grow, fh * grow
        if len(who) == 1 and kind in ("close", "medium", "extreme", "full", "low", "follow"):
            r = who[0]
            h = self._hold(r, s)
            ys = ((self.T[r].eye[h] - m) @ up)[self.vis[r][sl]] if self.vis[r][sl].any() else np.zeros(1)
            ye = float(np.median(ys))
            if np.ptp(ys) > 0.35 * float(np.mean(self.T[r].u[sl])):       # jumping, falling: the whole way has to fit
                ye = float(np.percentile(ys, 4) + np.percentile(ys, 97)) / 2
            want = dict(close=0.07, extreme=0.05, medium=0.17).get(kind)
            if want is not None and not self.flat:
                want += 0.03 if self.tall else 0.0
                oy = ye - want * fh
                if kind != "extreme" and self.vis[r][sl].any():           # eyes on stalks, long faces: the mouth belongs to the picture too
                    see, un = self.vis[r][sl], float(np.mean(self.T[r].u[sl]))
                    lo = float(np.percentile(((self.T[r].mouth[h] - m) @ up)[see], 6)) - 0.30 * un
                    if self.T[r].lids:
                        hi = float(np.percentile(((self.T[r].top[h] - m) @ up)[see], 94))
                        grow = max((hi - lo) / 0.92 / fh, 1.0)
                        d, fw, fh = d * grow, fw * grow, fh * grow
                        oy = max(ye - want * fh, hi - 0.48 * fh)
                    oy = min(oy, lo + 0.45 * fh)
            rel_face = math.sin(math.radians(face - az))
            ox += {"close": 0.075, "extreme": 0.05, "medium": 0.10, "follow": 0.14}.get(kind, 0.05) * fw * rel_face * (0.55 if self.tall else 1.0)
            if tight:
                mid, slack = (left + rite) / 2, max(room * fw - (rite - left) / 2, 0.0)
                ox = clamp(ox, mid - slack, mid + slack)
        if self.tall and (len(who) != 1 or kind in ("wide", "high", "top", "full", "low", "follow")):
            v = np.percentile(y, 2) if len(y) else 0                      # feet on a line a quarter up; above them there is room for the place
            share = (np.percentile(y, 98) - v) / fh
            foot = 0.27 if self.film.captions != "none" else 0.22
            if share < 1 - 1.3 * foot:
                oy = v + (0.5 - foot) * fh
            else:
                oy -= 0.03 * fh
        tgt = m + right * ox + up * oy
        pos = tgt + back * d
        if s["height"] is not None:
            pos[:, 2] = self.place.ground(pos[:, 0], pos[:, 1]) + s["height"]
        floor = self.place.ground(pos[:, 0], pos[:, 1]) + max(0.10, 0.12 * min(size, 1.5))
        pos[:, 2] = np.maximum(pos[:, 2], floor)
        return dict(pos=pos, tgt=tgt, back=back, right=right, up=up, d=d, fw=fw, fh=fh, lens=lens, follow=follow)

    def _over(self, s, who, to, lens, sl, az):
        """Over the shoulder of the one who listens."""
        A, B = self.T[to], self.T[who[0]]
        a, b = gauss(A.eye[self._hold(to, s)], 0.4, self.fps), gauss(B.eye[self._hold(who[0], s)], 0.4, self.fps)
        v = b - a
        v[:, 2] = 0
        v = unit(v.mean(0))
        side = np.array([v[1], -v[0], 0.0])
        if side[1] > 0:                                                   # stay on the audience's side of the two
            side = -side
        u = float(A.u[sl].mean())
        pos = a.mean(0) - v * 3.0 * u + side * 0.95 * u + [0, 0, 0.40 * u]
        tgt = b.mean(0) * 1.0
        d = float(np.linalg.norm(tgt - pos))
        W, H = self.w / max(self.w, self.h), self.h / max(self.w, self.h)
        need = 2.9 * float(B.u[sl].mean())
        lens = clamp(36.0 * d * H / need, 28, 100)
        k = 36.0 / lens
        back = unit(pos - tgt)
        right = unit(np.cross([0, 0, 1.0], back))
        up = np.cross(back, right)
        sgn = -1 if (a.mean(0) - pos) @ right > 0 else 1                  # the shoulder takes one side of the picture, the face the other
        tgt = tgt + right * (-0.14 * sgn * d * k * W) + up * (-0.10 * d * k * H)
        n = sl.stop - sl.start
        pos[2] = max(pos[2], float(self.place.ground(pos[0], pos[1])) + 0.12)
        return dict(pos=np.tile(pos, (n, 1)), tgt=np.tile(tgt, (n, 1)), back=back, right=right, up=up, d=d, fw=d * k * W, fh=d * k * H, lens=lens, follow=False)

    def _ray(self, a, b, short=0.96):
        """Is the straight line from a to b free of scenery?"""
        d = b - a
        L = float(np.linalg.norm(d))
        hit, loc, *_ = self.scene.ray_cast(self.dg, Vector(a), Vector(d / L), distance=L * short)
        return not hit

    def _free(self, c, A, who, others, sl):
        """Share of the subject that can be seen from this camera (scenery by rays, other characters as upright rolls)."""
        n = len(A)
        ok = tot = 0
        for i in {1, n // 2, n - 2}:
            p = c["pos"][i]
            if len(who) >= 1:
                Q = []
                for r in who:
                    k = self.T[r]
                    j = sl.start + i
                    if self.vis[r][j]:
                        half = c["right"] * 0.28 * float(np.linalg.norm(k.ears[0][j] - k.ears[1][j]))      # a leaf across half a face counts too
                        Q += [(k.eye[j], r, 2), (k.eye[j] + half, r, 1), (k.eye[j] - half, r, 1), (k.top[j] * 0.9 + k.chin[j] * 0.1, r, 1), (k.chin[j], r, 1), (k.chest[j], r, 1)]
            else:
                Q = [(q, None, 1) for q in A[i][:4]]
            for q, r, w in Q:
                d = unit(p - q)
                free = self._ray(p, q + d * (0.12 * float(self.T[r].u[sl.start + i]) if r else 0.05))
                if free:
                    for x in others + [y for y in who if y is not r]:
                        if self.vis[x][sl.start + i] and self._roll(x, sl.start + i, p, q):
                            free = False
                            break
                if free and r:
                    for x in self.things.values():                        # something big in the hands or in the way
                        rad = 0.42 * min(x["tall"], x["wide"])
                        if rad > 0.13 * self.T[r].H[sl.start + i] and x["vis"][sl.start + i]:
                            o = x["pos"][sl.start + i] + [0, 0, 0.2 * x["tall"]] - p
                            along = float(o @ -d)
                            if 0.1 < along < np.linalg.norm(q - p) - 0.02 and np.linalg.norm(o + d * along) < rad:
                                free = False
                                break
                ok += w * free
                tot += w
            for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 0)):   # nothing right in front of the lens
                q = p - c["back"] * 0.42 + c["right"] * sx * 0.42 * 0.45 * c["fw"] / c["d"] + c["up"] * sy * 0.42 * 0.45 * c["fh"] / c["d"]
                ok += 0.5 * self._ray(p, q, 1.0)
                tot += 0.5
        return ok / max(tot, 1)

    def _crowd(self, c, who, others, sl, kind):
        """How much others stand in the foreground, large and in front of what the shot is about (0 = not at all)."""
        if not who or kind in ("wide", "high", "top", "over", "behind"):
            return 0.0
        bad = 0.0
        for i in (2, (sl.stop - sl.start) // 2, sl.stop - sl.start - 3):
            j = sl.start + i
            p = c["pos"][i]
            main = min(float((p - self.T[r].chest[j]) @ c["back"]) for r in who)
            for x in others:
                if not self.vis[x][j]:
                    continue
                d = p - self.T[x].chest[j]
                z = float(d @ c["back"])
                if z < 0.1 or z > 0.92 * main:
                    continue
                k = 1 / (z * 36.0 / c["lens"])                            # size of one unit at that distance, as a share of the longer side
                u = abs(float(d @ c["right"])) * k * max(self.w, self.h) / self.w
                w = float(self.T[x].r[j]) * k * max(self.w, self.h) / self.w
                if u - w < 0.46:
                    bad = max(bad, min(1.6, 0.35 + 2.2 * w) * (1.0 if u < 0.36 else 0.6))
        return bad

    def _roll(self, r, j, p, q):
        """Does the line p-q pass through character r?"""
        k = self.T[r]
        a, b = k.base[j], k.top[j]
        R = float(k.r[j])
        d, e = q - p, b - a
        w = p - a
        A, B, C, D, E = d @ d, d @ e, e @ e, d @ w, e @ w
        den = A * C - B * B
        s = clamp((B * E - C * D) / den, 0, 1) if den > 1e-9 else 0.0
        u = clamp((B * s + E) / C, 0.05, 0.92)
        s = clamp((B * u - D) / A, 0.02, 0.95)
        return np.linalg.norm(p + d * s - a - e * u) < R

    def _in_way(self, r, pos, focus, sl):
        n = len(pos)
        return np.mean([self._roll(r, sl.start + i, pos[i], focus[i]) or np.linalg.norm(pos[i] - self.T[r].chest[sl.start + i]) < 0.45 * self.T[r].H[sl.start + i] for i in range(1, n - 1, max(1, n // 8))]) > 0.2

    def _focus(self, s, who, items, point, sl):
        if who and s["solved"] in ("close", "medium", "extreme", "over", "two", "follow", "low", "full", "pov"):
            r = who[0]
            return gauss(self.T[r].eye[self._hold(r, s)], 0.12, self.fps)
        if items:
            return self.things[items[0]]["pos"][sl]
        if who:
            return np.mean([self.T[r].eye[self._hold(r, s)] for r in who], 0)
        return s["target"]

    def _move(self, s, kind, c, az, t, size):
        """Lay the camera move over the framing."""
        n = len(t)
        u = np.clip((t - t[2]) / max(t[-3] - t[2], 1e-3), -0.05, 1.05)
        e = u + 0.35 * (u * u * (3 - 2 * u) - u)
        pos, tgt, d = c["pos"].copy(), c["tgt"].copy(), c["d"]
        sec = t[-3] - t[2]
        k = clamp(sec / 3.0, 0.45, 1.3)
        lens = np.full(n, float(c["lens"]))
        m, sg = s["move"], 1 if s["seed"] % 3 else -1
        back = pos - tgt
        if m == "push":
            pos = tgt + back * (1 + 0.075 * k - 0.15 * k * e)[:, None]
        elif m == "pull":
            pos = tgt + back * (1 - 0.07 * k + 0.20 * k * e)[:, None]
        elif m in ("orbit", "crane"):
            q = (0.5 - e) * (11 * k * sg if m == "orbit" else 0)
            R = rot_xyz(np.stack([0 * q, 0 * q, q], -1))
            back = np.einsum("fij,fj->fi", R, back)
            if m == "crane":
                back = back + np.array([0, 0, 1.0]) * (0.24 * k * d * (1 - e))[:, None]
            pos = tgt + back
        elif m == "pan":
            tgt = tgt + c["right"] * (0.22 * c["fw"] * sg * (1 - ss(0.0, 0.75, u)))[:, None]
        elif m == "track" and not c["follow"]:
            o = c["right"] * (0.16 * c["fw"] * k * sg * (e - 0.5))[:, None]
            pos, tgt = pos + o, tgt + o * 0.9
        elif m == "zoom":
            lens = lens * (1 + 0.55 * ss(0.30, 0.55, u))
        pos[:, 2] = np.maximum(pos[:, 2], self.place.ground(pos[:, 0], pos[:, 1]) + max(0.09, 0.1 * min(size, 1.5)))
        # a hand holds the camera: hardly noticeable, but alive; loud things shake it
        seed = s["seed"] % 997
        hand = (0.0030 if kind not in ("wide", "high", "top", "insert") else 0.0014) * (5.0 if m == "shake" else 1.0)
        h = np.stack([drift(t, 0.42, seed + 3 * i) for i in range(6)], -1) * hand
        for at, power in self._bangs(pos, d, t):
            env = power * np.where(t < at, 0, np.exp(-(t - at) / 0.35 * 2.2))
            for i in range(3):
                h[:, i] += env * np.sin(2 * np.pi * 13 * (t - at) * (1 + 0.13 * i) + i * 1.7) * (1.0 if i == 2 else 0.6)
                h[:, 3 + i] += env * np.sin(2 * np.pi * 11.7 * (t - at) + i * 2.1) * 0.7
        pos = pos + h[:, :3] * min(size, 2)
        tgt = tgt + h[:, 3:] * np.linalg.norm(tgt - pos, axis=1)[:, None]
        return pos, tgt, lens

    def _reframe(self):
        """Heads turn to what they look at only after the cameras are placed. Where a big face sticks out at the side of a close picture now, move the camera a little."""
        w = self.w / max(self.w, self.h)
        for s in self.shots:
            who = [x for x in s["who"] if isinstance(x, Role)]
            if s["solved"] not in ("close", "medium", "extreme") or len(who) != 1 or s["zoomed"]:
                continue
            sl = slice(s["f0"], s["f1"] + 4)
            see = self.vis[who[0]][sl].copy()
            see[:2] = see[-2:] = False
            if not see.any():
                continue
            H, pos, tgt, f = self.T[who[0]].points("head")[sl], s["pos"], s["target"], s["lens_"]
            for _ in range(3):
                ahead = unit(tgt - pos)
                right = unit(np.cross(ahead, [0.0, 0.0, 1.0]))
                rel = H - pos[:, None]
                u = np.einsum("fkj,fj->fk", rel, right) / np.maximum(np.einsum("fkj,fj->fk", rel, ahead), 1e-3) * (f / 36 / w)[:, None]
                a, b = float(np.percentile(u[see].min(1), 4)), float(np.percentile(u[see].max(1), 96))
                if a > -0.468 and b < 0.468:
                    break
                grow = min(max((b - a) / 0.93, 1.0), 1.35)
                a, b = a / grow, b / grow
                off = (a + b) / 2 if b - a > 0.92 else max(b - 0.465, 0.0) + min(a + 0.465, 0.0)
                d = np.linalg.norm(tgt - pos, axis=1).mean() * grow
                go = right * (off * d * 36 * w / float(f.mean()))
                pos, tgt = tgt - (tgt - pos) * grow + go, tgt + go
            s["pos"], s["target"] = pos, tgt

    def _bangs(self, pos, d, t):
        """Moments that shake the camera: explosions, heavy steps, falls."""
        L = []
        for e in self.sc.effects:
            if e["name"] in BANG and t[0] - 1 < e["t0"] < t[-1]:
                L.append((e["t0"], BANG[e["name"]] * clamp(e["size"], 0.3, 2.5)))
        for r, p in self.P.items():
            for m in p.marks:
                if m["name"] in ("stomp", "thud", "land") and t[0] - 0.6 < m["t"] < t[-1]:
                    j = self.at(m["t"])
                    far = np.linalg.norm(pos[len(pos) // 2] - self.T[r].base[j])
                    L.append((m["t"], clamp(0.0075 * float(self.T[r].H[j]) ** 1.3 * 3.0 / max(far, 1.0), 0, 0.03)))
        return L

    # ------------------------------------------------------------ writing it into the file
    def _bake(self):
        only = self.film.only
        for c in self.groups.values():
            c.hide_viewport = False
        for q in self.things.values():
            (q["coll"] or q["obj"]).hide_viewport = False
        for s in self.shots:
            if only and s["name"] not in only:
                continue
            f = np.arange(s["base"] - 2, s["base"] + s["frames"] + 2)
            sl = slice(s["f0"], s["f1"] + 4)
            code = hashlib.sha1(json.dumps([self.w, self.h, STAMP(), round(float(self.t[sl][2]), 3), self.sc.place, self.sc.light, self.sc.options], default=str).encode())
            for r, p in self.P.items():
                v = self.vis[r][sl]
                if not v[2:-2].any() or r in s["blocked"] or s["kind"] == "pov" and s["on"] and s["on"][0] is r and s["to"] is not None:
                    bake_hide_all(self.groups[r], f[[0]], True)
                    continue
                if s["solved"] in ("close", "extreme", "insert", "medium") and r in s["others"] and (not self._inside(r, s, sl) or s["solved"] in ("close", "extreme") and self._slice(r, s, sl)):
                    bake_hide_all(self.groups[r], f[[0]], True)
                    continue
                h = self._hold(r, s)
                own, p.out["look"] = p.out["look"], self._seen_eyes(p, s, h)
                p.bake(f, h)
                if not v.all():
                    bake_hide_all(self.groups[r], f, ~v)
                k = self.grow[r][h]
                if np.ptp(self.grow[r]) > 1e-4:
                    bake(p.actor.arm, "scale", f, np.repeat((k * r.size)[:, None], 3, 1))
                    bake(p.actor.arm, "location", f, self.T[r].base[h] * (1 - k)[:, None])
                for d in (*p.pose.values(), p.out):
                    for x in d.values():
                        x = np.asarray(x)
                        code.update((x[h] if x.ndim and len(x) == self.F else x).astype(np.float32).round(3).tobytes())
                p.out["look"] = own
                code.update(f"{r.asset}{(ROOT / 'assets' / 'characters' / r.asset / (r.asset + '.blend')).stat().st_mtime}{r.size}".encode())
            for x, q in self.things.items():
                v = q["vis"][sl]
                o = q["obj"]
                bake_hide_all(q["coll"], f, ~v) if q["coll"] else bake_hide(o, f, ~v)
                if v.any():
                    bake_object(o, f, q["pos"][sl], q["R"][sl], q["size"][sl] * x.size if np.ptp(q["size"]) > 0 else None)
                    code.update(np.concatenate([q["pos"][sl], q["R"][sl].reshape(-1, 9)], 1).astype(np.float32).round(3).tobytes() + repr((x.kind, x.size, x.colour, x.spec)).encode())
            for e, x, at in self.fx:
                x.bake(f, self.t[sl])
                if e["t0"] < self.t[sl][-1] and e["t0"] + 6 > self.t[sl][0]:
                    code.update(repr((e["name"], round(e["t0"] - self.t[sl][2], 3), at.round(3).tolist(), e["size"], e["colour"], e["sec"], e["spec"])).encode())   # noqa
            self.place.animate(f, self.t[sl])
            code.update(np.concatenate([s["pos"], s["target"], s["lens_"][:, None]], 1).astype(np.float32).round(3).tobytes())
            self._camera(s, f)
            self._lights(s, f, sl)
            s["print"] = code.hexdigest()[:16]
        a = self.shots[0]["base"]
        self.scene.frame_start, self.scene.frame_end = a, self.shots[-1]["base"] + self.shots[-1]["frames"] - 1
        self.scene.frame_set(a)

    def _seen_eyes(self, p, s, h, far=54.0):
        """An old trick of animators: who looks away from the camera keeps the pupils a little on this side, or one would see two white balls. In profile they may look straight ahead."""
        cam = np.zeros((self.F, 3))
        cam[h] = s["pos"]
        c = p.actor.aim(p.pose, cam / p.size, self.F, (1e6, 1e6))[h, 0]          # how far beside his nose the camera stands
        look = p.out["look"].copy()
        lim = np.maximum(far, np.abs(c))
        w = 1 - ss(100, 130, np.abs(c))                           # from behind nobody sees it
        look[h, 0] += w * (np.clip(look[h, 0], c - lim, c + lim) - look[h, 0])
        return look

    def _screen(self, r, s, sl, part):
        """Where points of a character are in the picture: shares of its width and height from the middle (0.5 is the edge), and how far away."""
        P = self.T[r].points(part)[sl][::3]
        f = unit((s["target"] - s["pos"])[::3])
        x = unit(np.cross(f, [0, 0, 1.0]))
        y = np.cross(x, f)
        d = P - s["pos"][::3][:, None]
        z = np.einsum("fki,fi->fk", d, f)
        k = 36.0 / float(np.mean(s["lens_"]))
        W, H = self.w / max(self.w, self.h) * k, self.h / max(self.w, self.h) * k
        z = np.maximum(z, 1e-3)
        return np.einsum("fki,fi->fk", d, x) / z / W, np.einsum("fki,fi->fk", d, y) / z / H, z

    def _inside(self, r, s, sl):
        """Is any part of a character in the picture (with a margin)?"""
        u, v, z = self._screen(r, s, sl, "all")
        return bool(((np.abs(u) < 0.68) & (np.abs(v) < 0.68) & (z > 0.05)).any())

    def _slice(self, r, s, sl):
        """Is only a slice of somebody's head in the picture, at its left or right edge? In a close-up that looks like a mistake."""
        a, b = self.t[sl][0], self.t[sl][-1]
        if any(e["kind"] == "act" and e["name"] in TOUCH and r in (e.get("who"), e.get("to")) and e["t0"] < b and e["t1"] > a for e in self.sc.events):
            return False
        u, v, z = self._screen(r, s, sl, "head")
        there = (np.abs(u).min(1) < 0.5) & (np.abs(v.mean(1)) < 0.55) & (z.min(1) > 0.05)
        return bool((there & (np.abs(u.mean(1)) > 0.44)).mean() > 0.5)

    def _camera(self, s, f):
        cam = bpy.data.cameras.new("cam_" + s["name"])
        cam.clip_start, cam.clip_end = 0.02, 2000
        o = core.add(bpy.data.objects.new("cam_" + s["name"], cam), self.coll)
        bake_object(o, f, loc=s["pos"], R=look_at(s["pos"], s["target"]))
        bake(cam, "lens", f, s["lens_"])
        cam.dof.use_dof = True
        cam.dof.aperture_fstop = s["stop"]
        fwd = unit(s["target"] - s["pos"])
        bake(cam, "dof.focus_distance", f, np.maximum(np.einsum("ij,ij->i", s["focus"] - s["pos"], fwd), 0.1))
        cam.dof.aperture_blades = 7
        m = self.scene.timeline_markers.new(s["name"], frame=s["base"])
        m.camera = o
        s["cam"] = o

    def _lights(self, s, f, sl):
        """A soft light for the faces from the camera's side and one from behind for the outline. They touch only characters and props."""
        if not s["who"]:
            return
        L = self.place.light
        need = float(L.get("fill", 0.5))
        c = s["focus"].mean(0)
        H = max(s["size"], 0.4)
        v = s["pos"].mean(0) - c
        v[2] = 0
        v = unit(v)
        side = np.array([-v[1], v[0], 0.0])                               # to the right as the camera sees it
        sun = np.asarray(L["dir"], float)
        q = 1 if sun @ side > 0 else -1
        col = np.asarray(L.get("colour", (1, 1, 1)), float)[:3]
        soft = 0.82 * np.array([1.0, 0.96, 0.91]) + 0.18 * col / max(col.max(), 1e-3)      # nearly white: a red evening sun would make faces blotchy
        d = 2.3 * H
        for tag, off, E, colour, size in (("fill", v * 0.82 - side * q * 0.62 + [0, 0, 0.45], 0.40 + 1.55 * need + 1.6 * max(need - 0.55, 0), soft, 1.5 * H), ("rim", -v * 0.80 - side * q * 0.60 + [0, 0, 0.62], 0.7 + 1.9 * need, col / max(col.max(), 1e-3), 0.9 * H)):
            p = c + unit(off) * d
            p[2] = max(p[2], float(self.place.ground(p[0], p[1])) + 0.25 * H)
            o = render.area(f"{tag}_{s['name']}", self.coll, p, c, size, math.pi * d * d * E, tuple(colour))
            o.data.use_shadow = tag == "fill"
            o.visible_camera = False
            o.light_linking.receiver_collection = self._linked()
            for fr, h in ((0, 1), (f[0], 0), (f[-1] + 1, 1)):
                bake_hide(o, np.array([fr]), np.array([h]))

    def _linked(self):
        c = bpy.data.collections.get("LINK_cast")
        if c is None:
            c = bpy.data.collections.new("LINK_cast")
            for g in self.groups.values():
                c.children.link(g)
            for q in self.things.values():
                c.objects.link(q["obj"])
        return c

    # ------------------------------------------------------------ sounds and notes
    def _shot_at(self, t):
        f = t * self.fps
        return next((s for s in self.shots if s["f0"] <= f < s["f1"]), self.shots[-1])

    def cue(self, name, t, **kw):
        if -0.05 <= t <= self.sc.length:
            self.cues.append(dict(name=name, t=round(self.sc.start + max(t, 0), 4), shot=self._shot_at(t)["name"], gain=kw.pop("gain", 0.0), **kw))

    def _sounds(self):
        for r, p in self.P.items():
            H = float(np.median(self.T[r].H))
            away = lambda t: -7.0 if (r in self._shot_at(t).get("blocked", []) or r in self._shot_at(t).get("others", [])) else 0.0
            for m in p.marks:
                if self.vis[r][self.at(m["t"])]:
                    self.cue(m["name"], m["t"], who=r.tag, weight=round(H, 2), gain=away(m["t"]), **{k: v for k, v in m.items() if k not in ("name", "t")}, surface=self.place.surface)
            for t, style in p.steps:
                if self.vis[r][self.at(t)]:
                    self.cue("step", t, who=r.tag, weight=round(H, 2), style=style, surface=self.place.surface, gain=away(t))
        for e in self.sc.events:
            if e["kind"] == "say":
                k = self._shot_at(e["t0"])
                self.cue("line", e["t0"], who=e["who"].tag, text=e["spoken"], file=e["line"].get("wav"), room=dict(close=0.07, extreme=0.05, medium=0.10, over=0.10, two=0.13).get(k["solved"], 0.18), gain=e.get("gain", 0.0))
            elif e["kind"] == "narrate":
                self.cue("line", e["t0"], who="narrator", text=e["spoken"], file=e["line"].get("wav"), room=0.0, gain=e.get("gain", 0.0) + 1.0)
        for e, x, at in self.fx:
            for name, off, loud in getattr(x, "sounds", None) or [("fx_" + e["name"], 0.0, 1.0)]:
                self.cue(name, e["t0"] + off, gain=round(20 * math.log10(max(loud, 0.02)), 1), size=e["size"], seconds=getattr(x, "seconds", None) or e["sec"] or round(min(self.sc.length - e["t0"], 60.0), 2))
        for x in self.sc.sounds:
            if x["name"] != "music":
                self.cue(x["name"], x["t"], **{k: v for k, v in x.items() if k not in ("name", "t") and v is not None})
        for x in self.sc.texts:
            if x["kind"] in ("title", "card"):
                self.cue("title", x["t0"] + 0.1)
        if self.sc.transition and self.sc.start > 0:
            self.cue("transition", 0.0, style=self.sc.transition["kind"])

    def faces(self, s):
        """Where the face is in the middle of the shot (shares of the picture), for choosing the cover, and at its end, for the circle that closes there."""
        if not s["who"] or not isinstance(s["who"][0], Role):
            return []
        r, out = s["who"][0], []
        for q in (0.35, 0.65, 0.97):
            i = int(q * s["frames"]) + 2
            p, g = s["pos"][i], s["target"][i]
            f = unit(g - p)
            x = unit(np.cross(f, [0, 0, 1.0]))
            y = np.cross(x, f)
            d = self.T[r].eye[s["f0"] + i] - p
            k = 36.0 / float(s["lens_"][i])
            W, H = self.w / max(self.w, self.h) * k, self.h / max(self.w, self.h) * k
            z = max(float(d @ f), 1e-3)
            out.append([i - 2, round(0.5 + float(d @ x) / z / W, 3), round(0.5 - float(d @ y) / z / H, 3), round(float(self.T[r].u[s["f0"] + i]) / z / H, 3)])
        return out

    def rows(self):
        out = []
        for s in self.shots:
            r = dict(name=s["name"], start=s["base"], frames=s["frames"], time=round(self.sc.start + s["f0"] / self.fps, 4), camera="cam_" + s["name"], scene=self.sc.name, blend=f"{self.sc.name}.blend", kind=s["solved"], move=s["move"],
                     who=[x.tag for x in s["who"]], print=s.get("print"), faces=self.faces(s), clear=round(float(s["clear"]), 2))
            if s.get("transition"):
                r["transition"] = s["transition"]
            out.append(r)
        return out


def head_span(a):
    """Half the width of the head, the height of its highest hair, how far the eyes reach out, where the left one is and its radius: measured on the real mesh (hats and big hair count)."""
    i = a.info
    H = i.get("height", 1.0)
    u = i.get("unit") or 0.45 * H
    top, chin = i.get("top", H), i.get("chin", H - u)
    P = []
    for o in a.coll.all_objects:
        if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers):
            v = np.empty(len(o.data.vertices) * 3, np.float32)
            o.data.vertices.foreach_get("co", v)
            P.append(v.reshape(-1, 3))
        elif o.type == "CURVES" and len(o.data.points):
            v = np.empty(len(o.data.points) * 3, np.float32)
            o.data.points.foreach_get("position", v)
            P.append(v.reshape(-1, 3)[::3])
    if not P:
        return 0.52 * u, top, 0.0, 0.0, 0.0
    P = np.concatenate(P)
    x = np.abs(P[(P[:, 2] > chin + 0.15 * u) & (P[:, 2] < top + 0.3 * u) & (np.abs(P[:, 0]) < 1.1 * u), 0])
    z = P[(np.abs(P[:, 0]) < 0.6 * u) & (P[:, 2] > chin), 2]
    half = float(np.percentile(x, 99)) if len(x) > 50 else 0.52 * u
    crown = float(np.percentile(z, 99.7)) if len(z) > 50 else top
    half, crown, out, ex, er = clamp(half, 0.42 * u, 0.85 * u), clamp(crown, top, top + 0.7 * u), 0.0, 0.0, 0.0
    bpy.context.view_layer.update()                                       # (a character that was just loaded does not know yet where its parts are)
    o = a.obj.get("eye.L")
    if o is not None:                                                     # how far the eyes reach out to the side (think of a snail)
        M = a.arm.matrix_world.inverted() @ o.matrix_world
        ex, er = abs(M.translation.x), 1.08 * M.to_scale().x
        out = ex + er
        if er > 0.5 * u:                                                  # (an old character whose eye object is not one unit big)
            ex = er = 0.0
    return half, crown, out, ex, er


def p_still(p, i):
    """Standing around (not walking, sitting or lying)?"""
    a, b = max(i - 3, 0), min(i + 3, p.F - 1)
    return float(np.linalg.norm(p.xy[b] - p.xy[a])) < 0.02 and p.seated[i] < 0.5


_stamp = None


def STAMP():
    """Changes when the code that decides how things look changes."""
    global _stamp
    if _stamp is None:
        h = hashlib.sha1()
        for n in ("places", "props", "surfaces", "effects", "light", "materials", "render", "smoke"):
            f = ROOT / "studio" / f"{n}.py"
            h.update(f.read_bytes() if f.exists() else b"")
        for f in sorted((ROOT / "studio" / "textures").glob("*.png")):    # the puffs and clouds that smoke.py has made
            h.update(f"{f.name} {f.stat().st_size}".encode())
        _stamp = h.hexdigest()[:10]
    return _stamp


def write_map(place, sc=None, path=None):
    """Remember what a place offers, for planning without Blender."""
    from studio.story import place_file
    f = pathlib.Path(path) if path else place_file(sc.place, sc.options)
    if f.exists():
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    num = lambda v: [round(float(x), 3) for x in v]
    f.write_text(json.dumps(dict(spots={k: num(v) for k, v in place.spots.items()}, seats={k: num(v) for k, v in place.seats.items()}, stage={k: num(v) for k, v in place.stage.items()}, view=num(place.view), reach=float(place.reach),
                                 surface=place.surface, sound=place.sound, light=place.mood)), encoding="utf-8")


def picture(sc, cam, frame, path):
    sc.camera = cam
    sc.frame_set(frame)
    sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def main(film):
    a = core.argv()
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    names = [s["name"] for s in film.shots]
    full = lambda x: next((n for n in names if n.startswith(x)), None) or sys.exit(f"No shot called '{x}'. There is: {', '.join(names)}")
    jobs = []
    if "--peek" in a:
        for part in opt("--peek").split(";"):
            n, _, times = part.partition("@")
            s = next(x for x in film.shots if x["name"] == full(n))
            jobs += [(s, float(x)) for x in times.split(",")] if times else [(s, s["frames"] / film.fps / 2)]
    if "--play" in a:
        for x in opt("--play").split(","):
            s = next(q for q in film.shots if q["name"] == full(x))
            jobs += [(s, i / film.fps) for i in range(0, s["frames"], int(opt("--step", 3)))]
    film.only = {j[0]["name"] for j in jobs} or ({full(x) for x in opt("--shots").split(",")} if "--shots" in a else None)
    want = opt("--scene").split(",") if "--scene" in a else [s.name for s in film.scenes]
    if jobs:
        want = list(dict.fromkeys(j[0]["scene"].name for j in jobs))
    film.work.mkdir(parents=True, exist_ok=True)
    for sc in film.scenes:
        if sc.name not in want:
            continue
        mark = film.scene_print(sc)
        st = Stage(film, sc)
        st.build()
        board = [(s, s["frames"] / film.fps * q) for s in sc.shots for q in ((0.25, 0.75) if "--big" in a else (0.5,))] if "--board" in a else []
        if board or jobs:
            long = int(opt("--long", 640))
            w, h = (long, round(long * st.h / st.w)) if not st.tall else (round(long * st.w / st.h), long)
            render.setup(st.scene, w, h, int(opt("--samples", 12)), blur=False, quality=opt("--quality", "fast"), noise=0.06)
            out = pathlib.Path(opt("--out", film.work / ("peek" if jobs else "board")))
            out.mkdir(parents=True, exist_ok=True)
            if jobs and "--out" not in a and sc.name == want[0]:          # pictures of the last look would mix with these
                for f in out.glob("*.png"):
                    f.unlink()
            if board and "--out" not in a:
                for f in out.glob(f"s*_{sc.name}_*.png"):
                    f.unlink()
            for s, t in (jobs or board):
                if s["scene"] is sc:
                    picture(st.scene, s["cam"], s["base"] + min(round(t * film.fps), s["frames"] - 1), out / f"{s['name']}_{t:.2f}.png")
        if jobs:
            continue
        bpy.context.preferences.filepaths.save_version = 0
        path = film.work / f"{sc.name}.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
        (film.work / f"{sc.name}.part.json").write_text(json.dumps(dict(scene_print=mark, shots=st.rows(), cues=st.cues, surface=st.place.surface, sound=st.place.sound), ensure_ascii=False, indent=1), encoding="utf-8")
        core.log(f"scene {sc.name} saved ({path.stat().st_size / 1e6:.0f} MB, {len(sc.shots)} shots)")


if __name__ == "__main__" and "--map" in core.argv():
    from studio import places as _places
    _a = core.argv()
    _n, _f, _o = _a[_a.index("--map") + 1:_a.index("--map") + 4]
    from studio.direct import write_map as _w
    _w(_places.build(_n, scene=core.reset() or bpy.context.scene, **json.loads(_o)), path=_f)
