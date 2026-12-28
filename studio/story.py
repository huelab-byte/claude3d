"""Write a film as a story. Timing, acting, cameras, light and sound follow by themselves.

    from studio.story import Story
    film = Story("my_film", __file__, title="...", size="tall", pace="lively")            # size: wide tall square portrait cinema
    ziggy, plop = film.cast("ziggy"), film.cast("plop")
    with film.scene("garden", light="morning", music="playful"):
        berry = film.prop("berry", at=(0.6, 0))
        ziggy.place(-0.8, 0); plop.enter("right", to=(1.3, 0.1))
        ziggy.say("Look! A berry!", "excited", to=plop, do="point", at=berry)
        with film.together():                                  # these two happen at the same time
            ziggy.run(to=berry); plop.run(to=berry)
        film.shot("close", plop); plop.feel("sly"); film.wait(0.8)
    film.run()

Calls happen one after another; every call starts when the one before has ended. `wait=False` lets the story go on at once, `after=0.5` starts half a
second later. Cameras are chosen automatically; film.shot(...) takes over until the next shot(), film.auto() or the end of the scene.

Characters  place(x, y, face) enter(side, to) exit(side) walk(to) run(to) sneak(to) fly(to, height) turn(to) look(at) feel(mood) say(text, mood, to, do, en) voice("giggle")
            do(action, at) sit(seat) stand() lie() sleep() hold(prop) drop(prop) give(prop, to) throw(prop, at) pick(prop) eat(prop) becomes(other) hide() show() grow(size)
Film        cast prop scene shot auto narrate wait title label card effect sfx music transition together track
Places on a character: ziggy.head .above .mouth .body .feet .hand_l .hand_r      Directions: "left" "right" "back" "front" "camera", a spot of the place ("door"), a point, a character, a prop

Moods (moods.py), actions (moves.ACTIONS), places (places.PLACES), props (props.PROPS), effects (effects.EFFECTS), wordless voices (foley.VOICE_SOUNDS): `studio help words` prints them all.
In the project's own Python this file only plans (voices, times, checks); inside Blender direct.py turns the plan into pictures.
"""
import contextlib
import json
import os
import math
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio import moods, moves, speech, voices  # noqa: E402

try:
    import bpy
except ImportError:
    bpy = None

FPS = 24
SIZES = {"wide": (1920, 1080), "tall": (1080, 1920), "square": (1080, 1080), "portrait": (1080, 1350), "cinema": (1920, 804)}
PACE = {"calm": dict(min=2.4, mean=4.5, max=8.0, gap=0.50), "normal": dict(min=1.6, mean=3.2, max=5.5, gap=0.30), "lively": dict(min=1.1, mean=2.2, max=4.0, gap=0.20), "quick": dict(min=0.75, mean=1.5, max=2.8, gap=0.12)}
SHOTS = ("wide", "full", "medium", "close", "extreme", "two", "over", "low", "high", "top", "behind", "pov", "insert", "follow")
MOVES = ("still", "push", "pull", "orbit", "pan", "track", "crane", "shake", "zoom")
STAGE = dict(x=(-4, 4), y=(-2, 3))


CLOSE = dict(hug=-0.04, whisper=0.03, push=0.16, punch=0.24, kick=0.26, fight=0.22, take=0.30, pull=0.26, give=0.30)   # free space between two who touch, as a share of their height


BLOW = dict(punch=0.42, kick=0.48)       # share of the action at which fist or foot arrive: what the story tells next happens at that moment
SPLAT = dict(snowball="#f4f9ff", cake="#ffd9e4", berry="#6a3fd0", pizza="#f2b53a", icecream="#fff1dc", potion="#8f5bff", donut="#ff9fc4", balloon="#ff5a6a")   # what bursts when it is thrown, and in which colour


class StoryError(SystemExit):
    pass


def words(kind):
    """Names that a kind of thing knows, read from the text of the module that owns them (so that planning needs no Blender)."""
    import re
    f = ROOT / "studio" / {"place": "places.py", "prop": "props.py", "effect": "effects.py"}[kind]
    t = f.read_text(encoding="utf-8") if f.exists() else ""
    saved = [p.parent.name for p in ROOT.glob("assets/props/*/asset.json")] if kind == "prop" else []
    return sorted(set(re.findall(rf'^@{kind}\(\s*"(\w+)"', t, re.M)) | set(saved))


def voice_sounds():
    """foley.VOICE_SOUNDS, read from the text (the sound modules need libraries that Blender does not have)."""
    import ast
    t = ast.parse((ROOT / "studio" / "foley.py").read_text(encoding="utf-8"))
    v = next(n.value for n in t.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "VOICE_SOUNDS")
    if isinstance(v, ast.Call):
        return {k.arg: ast.literal_eval(k.value) for k in v.keywords}
    return ast.literal_eval(v)


LIGHT = dict(day="noon", daylight="noon", sunny="noon", afternoon="noon", sunrise="morning", dawn="morning", sunset="golden", evening="dusk", twilight="dusk", dark="night", moonlight="night", cloudy="overcast", rain="storm", magic="dream", inside="indoor")


def table(module, name):
    """The keys of a dictionary written in the source of a module (read without importing it)."""
    import ast
    t = ast.parse((ROOT / "studio" / f"{module}.py").read_text(encoding="utf-8"))
    v = next((n.value for n in t.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == name), None)
    return [k.value for k in v.keys] if isinstance(v, ast.Dict) else [k.arg for k in v.keywords] if isinstance(v, ast.Call) else []


def spot(kind):
    """Where on a body an effect belongs (effects.SPOT)."""
    import ast
    global _SPOT
    if _SPOT is None:
        t = ast.parse((ROOT / "studio" / "effects.py").read_text(encoding="utf-8"))
        v = next((n.value for n in t.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SPOT"), None)
        _SPOT = {k.arg: ast.literal_eval(k.value) for k in v.keywords} if isinstance(v, ast.Call) else ast.literal_eval(v) if v else {}
    return _SPOT.get(kind, "body")


_SPOT = None


def known(kind, name):
    w = table("light", "PRESETS") if kind == "light" else table("foley", "MOODS") if kind == "music" else words(kind)
    if w and name not in w:
        import difflib
        near = difflib.get_close_matches(name, w, 3)
        raise StoryError(f"There is no {kind} called '{name}'." + (f" Did you mean {' or '.join(near)}?" if near else "") + f"\nThere is: {', '.join(sorted(w))}")
    return name


def place_file(name, options=None):
    import hashlib
    code = (ROOT / "studio" / "places.py").read_bytes()
    key = hashlib.sha1(code + json.dumps([name, options or {}], sort_keys=True, default=str).encode()).hexdigest()[:12]
    return ROOT / "cache" / "places" / f"{name}_{key}.json"


def place_map(name, options=None):
    """dict(spots, seats, stage, view, reach, surface, sound, light) of a place, from cache/places/. Missing or outdated: Blender builds the place once (seconds)."""
    f = place_file(name, options)
    if not f.exists():
        if bpy is not None:
            return dict(spots={}, seats={}, stage=STAGE, view=(-55, 55), reach=14.0, surface="grass", sound="meadow")
        import subprocess
        print(f"Looking at the place '{name}' for the first time ...", flush=True)
        r = subprocess.run([str(ROOT / "tools" / "blender" / "blender.exe"), "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(ROOT / "studio" / "direct.py"), "--", "--map", name, str(f), json.dumps(options or {})],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode or not f.exists():
            raise StoryError(f"The place '{name}' could not be built:\n" + "\n".join((r.stdout + r.stderr).splitlines()[-12:]))
    return json.loads(f.read_text(encoding="utf-8"))


class Where:
    """A place on a character that moves with it."""

    def __init__(self, role, part):
        self.role, self.part = role, part

    def __repr__(self):
        return f"{self.role.tag}.{self.part}"


class Prop:
    def __init__(self, film, tag, kind, at, size, colour, spec):
        self.film, self.tag, self.kind, self.size, self.colour, self.spec = film, tag, kind, size, colour, spec
        self.home, self.states, self.scene = at, [], film.now

    @property
    def xy(self):
        """Where it is standing right now, as far as the plan knows."""
        for s in reversed(self.states):
            if s["state"] == "held":
                return s["who"].xy
            if s.get("at") is not None:
                return self.film._xy(s["at"])
        return self.film._xy(self.home) if self.home is not None else (0.0, 0.0)

    def move(self, to, sec=0.8, height=0.0, after=0.0, wait=True, spin=0.0):
        """Slide or fly to a point by itself (height: how high the arc is)."""
        t0 = self.film._start(after)
        self.states.append(dict(t=t0, state="fly", at=to, sec=sec, height=height, spin=spin))
        self.film._event("prop", t0, t0 + sec, prop=self, wait=wait)
        return self

    def hide(self):
        self.states.append(dict(t=self.film.t, state="hidden"))

    def show(self, at=None):
        self.states.append(dict(t=self.film.t, state="rest", at=at if at is not None else self.home))


class Role:
    """A character in this film."""

    def __init__(self, film, asset, tag, size, voice, info):
        self.film, self.asset, self.tag, self.size, self.info = film, asset, tag, size, info
        self.voice_ = voices.voice(voice) if voice else info.get("voice") or voices.voice("thing")
        self.height = info.get("height", 1.0) * size
        self.pos, self.home, self.on, self.held, self.partner, self.mood = None, None, True, None, None, "neutral"
        self.busy = (None, 0.0)                                           # scene and moment until which the own blow still swings out
        self.head, self.above, self.mouth, self.body, self.feet, self.hand_l, self.hand_r = (Where(self, p) for p in ("head", "above", "mouth", "body", "feet", "hand_l", "hand_r"))

    # ------------------------------------------------------------ small helpers
    @property
    def xy(self):
        if self.pos is None:
            self._settle()
        return self.pos

    def _settle(self):
        """Nobody said where this one stands: pick a free place."""
        sc, taken = self.film.now, [r.pos for r in self.film.roles if r.pos is not None and r is not self]
        for x in (0.0, 0.75, -0.75, 1.6, -1.6, 2.5, -2.5, 3.3, -3.3):
            if all(abs(x - p[0]) > 0.6 * max(1, self.height) for p in taken):
                break
        self.pos = (x, 0.0)
        sc.events.insert(0, dict(kind="place", who=self, t0=0.0, t1=0.0, at=self.pos, face=None))

    def _start(self, after):
        """Now, or when the own blow has swung out."""
        t, (sc, end) = self.film._start(after), self.busy
        return max(t, end) if sc is self.film.now else t

    def _go(self, kind, t0, t1, wait=True, **kw):
        self.xy
        self.film._event(kind, t0, t1, who=self, wait=wait, **kw)
        return self

    # ------------------------------------------------------------ standing and going
    def place(self, x=0.0, y=0.0, face=None):
        """Be here from now on. face: degrees (0 = audience, + = screen right), "left"/"right"/"back", or somebody to face."""
        if isinstance(x, str):
            x, y = self.film._xy(x)
        self.pos, self.on = (float(x), float(y)), True
        self.film._event("place", self.film.t, self.film.t, who=self, at=self.pos, face=face)
        return self

    def enter(self, side="left", to=None, style="walk", face=None, distance=None, after=0.0, wait=True):
        """Come into the picture from "left", "right", "back" or "front" and stop at `to`."""
        to = self.film._xy(to) if to is not None else {"left": (-0.8, 0.0), "right": (0.8, 0.0)}.get(side, (0.0, 0.0))
        d = distance or min((3.0 if style != "run" else 4.2) * max(0.8, min(1.6, self.height)), 1.5 * moves.speed(self.info, style) * self.size)
        a = {"left": (-d, 0.15 * d), "right": (d, 0.15 * d), "back": (0.2 * d, d), "front": (0.4, -0.8 * d)}
        if side not in a:
            p = self.film._xy(side)
        else:
            p = (to[0] + a[side][0], to[1] + a[side][1])
        t0 = self.film._start(after)
        self.pos, self.on = p, True
        self.film._event("place", t0, t0, who=self, at=p, face=None, wait=False)
        return self.walk(to, style, face, after=after, wait=wait, entering=True)

    def exit(self, side="right", style="walk", after=0.0, wait=True, distance=None):
        d = distance or min((3.2 if style != "run" else 4.6) * max(0.8, min(1.6, self.height)), 1.6 * moves.speed(self.info, style) * self.size)
        x, y = self.xy
        p = {"left": (x - d, y + 0.1 * d), "right": (x + d, y + 0.1 * d), "back": (x + 0.2 * d, y + d), "front": (x + 0.5, y - d)}.get(side) or self.film._xy(side)
        self.walk(p, style, after=after, wait=wait, leaving=True)
        self.film.now.events[-1]["gone"] = True
        self.on = False
        return self

    def walk(self, to, style="walk", face=None, gap=None, by=None, sec=None, height=0.0, after=0.0, wait=True, **kw):
        """Go to a point, a spot, a prop or a character (stops in front of it). style: walk run sneak march skip tired sad strut waddle."""
        if style not in moves.STYLES:
            raise StoryError(f"{self.tag}: unknown way of walking '{style}'. There is: {', '.join(moves.STYLES)}")
        x0, y0 = self.xy
        x, y = self.film._xy(to, self)
        if gap is None:
            gap = 0.30 * (self.height + to.height) + 0.35 if isinstance(to, Role) else 0.44 * self.height + 0.08 * to.size if isinstance(to, Prop) else 0.0
        d = math.hypot(x - x0, y - y0)
        if gap and d > gap:
            x, y = x + (x0 - x) * gap / d, y + (y0 - y) * gap / d
        elif gap:
            x, y = x0, y0
        if not kw.get("leaving"):
            x, y = self._free(x, y, x0, y0, to)
        pts = [self.film._xy(p) for p in (by or [])] + [(x, y)]
        d = sum(math.dist(a, b) for a, b in zip([(x0, y0)] + pts[:-1], pts))
        t0 = self._start(after)
        T = sec or moves.travel_time(self.info, d / self.size, style)
        self.pos = (x, y)
        if d < 0.02:
            return self
        return self._go("travel", t0, t0 + T, wait, pts=pts, style=style, face=face if face is not None else (to if isinstance(to, (Role, Prop)) else None), height=height, **kw)

    def _free(self, x, y, x0, y0, to):
        """Keep an arm's length from everybody who already stands there."""
        for r in self.film.roles:
            if r is self or r is to or r.pos is None or not r.on:
                continue
            need = 0.27 * (self.height + r.height) + 0.10
            dx, dy = x - r.pos[0], y - r.pos[1]
            d = math.hypot(dx, dy)
            if d < need:
                if d < 0.05:
                    dx, dy, d = (1.0 if x0 >= r.pos[0] else -1.0), 0.0, 1.0
                x, y = r.pos[0] + dx / d * need, r.pos[1] + dy / d * need
        return x, y

    def run(self, to, **kw):
        return self.walk(to, "run", **kw)

    def sneak(self, to, **kw):
        return self.walk(to, "sneak", **kw)

    def fly(self, to, height=1.2, sec=None, **kw):
        """Through the air to a point; stays up when `land=False`."""
        x, y = self.film._xy(to, self)
        d = math.dist(self.xy, (x, y))
        return self.walk((x, y), "run", height=height, sec=sec or max(1.2, d / 2.8), **kw)

    def fling(self, to, height=1.2, sec=None, turns=1, after=0.0, wait=True):
        """Thrown through the air to a point, backwards and head over heels (after a blow, an explosion, a huge sneeze). Lands on the back with a thud and gets up by itself
        when nothing else is told. turns=0: without turning over."""
        x, y = self.film._xy(to, self)
        T = sec or min(max(0.6 + 0.10 * math.dist(self.xy, (x, y)) + 0.14 * height, 0.8), 1.8)
        self.film.effect("dust", at=(x, y), size=0.7 * self.height, after=after + 0.8 * T)
        return self.walk((x, y), "run", height=height, sec=T, after=after, wait=wait, thrown=turns)

    def turn(self, to, after=0.0, wait=True):
        t0 = self.film._start(after)
        return self._go("turn", t0, t0 + 0.45, wait, to=to)

    def look(self, at, after=0.0):
        """Follow something with eyes and head: a character, a prop, a point (x, y, z), "camera", "up", "down", or None to stop."""
        t0 = self.film._start(after)
        return self._go("look", t0, t0, True, to=at)

    # ------------------------------------------------------------ feeling and doing
    def feel(self, mood, much=1.0, after=0.0):
        n, _ = moods.mood(mood)
        self.mood = n
        t0 = self.film._start(after)
        return self._go("feel", t0, t0, True, mood=n, much=much)

    @property
    def girth(self):
        """Half of how much room the body takes."""
        H = self.info.get("height", 1.0)
        return max(self.info.get("width") or 0.5 * H, 0.95 * (self.info.get("unit") or 0.45 * H)) / 2 * self.size

    def _reach(self, other, action):
        return self.girth + other.girth + CLOSE[action] * (self.height + other.height) / 2

    def _near(self, x, reach, style=None):
        """Walk up to somebody or something first when it is out of reach."""
        if x is None or isinstance(x, (str, Where)) or not self.on:
            return
        q = self.film._xy(x, self)
        d = math.dist(self.xy, q)
        if d > reach + 0.12:
            self.walk(x, style or ("run" if d > 3.2 else "walk"), gap=reach)

    def do(self, action, at=None, sec=None, side=None, power=1.0, after=0.0, wait=True, times=1):
        """Play an action of moves.ACTIONS, towards something if `at` is given. For a hug, a push and the like the two come together first.
        After a punch or a kick at somebody the story goes on at the very moment of the blow, so the victim can fly off then."""
        n = moves.ALIAS.get(action, action)
        if n not in moves.ACTIONS:
            import difflib
            near = difflib.get_close_matches(str(action), moves.ACTIONS, 3)
            raise StoryError(f"{self.tag}: unknown action '{action}'." + (f" Did you mean {' or '.join(near)}?" if near else "") + f"\nThere is: {', '.join(sorted(moves.ACTIONS))}")
        if isinstance(at, Role) and n in CLOSE:
            self._near(at, self._reach(at, n))
        T = sec or moves.ACTIONS[n]
        t0 = self._start(after)
        blow = BLOW.get(n) if at is not None else None
        for i in range(times):
            self._go("act", t0 + i * T, t0 + (i + 1) * T, wait and blow is None, name=n, to=at, side=side, power=power, sec=T)
        if blow is not None:
            self.busy = (self.film.now, t0 + times * T)
            self.film._advance(t0 + (times - 1 + blow) * T, wait)
        return self

    def say(self, text, mood=None, to=None, do=None, at=None, en=None, take=0, gain=0.0, power=1.0, after=0.0, wait=True, do_after=0.0, sub=None):
        """Speak with moving lips. mood changes the feeling, do= plays an action along with the words (at= is what the action points to)."""
        if mood:
            self.feel(mood, after=after)
        if to is not None:
            self.partner = to
        t0 = self.film._start(after)
        n = self.mood
        spoken = text if text.lstrip().startswith("[") else (moods.VOICE.get(n, "") + " " + text).strip()
        d = self.film._line(self, spoken, take)
        clean = sub if sub is not None else _untag(text)
        self._go("say", t0, t0 + d["seconds"], False, line=d, text=clean, en=en, to=to, mood=n, gain=gain, power=power, spoken=spoken)
        if do:
            self.do(do, at=at if at is not None else to if do in ("point", "beckon", "give") else None, after=after + do_after, wait=False)
        end = t0 + d["seconds"] + self.film.pace["gap"]
        self.film._advance(end, wait)
        return self

    def voice(self, sound, mood=None, to=None, do=None, at=None, take=0, gain=0.0, after=0.0, wait=True):
        """A sound without words: giggle gasp scream wow uh_oh hmm yay cry grunt effort phew snore blah ... (foley.VOICE_SOUNDS)."""
        S = voice_sounds()
        if sound not in S:
            raise StoryError(f"{self.tag}: unknown voice sound '{sound}'. There is: {', '.join(S)}")
        if mood:
            self.feel(mood, after=after)
        t0 = self.film._start(after)
        d = self.film._line(self, S[sound][0], take)
        self._go("say", t0, t0 + d["seconds"], False, line=d, text="", en=None, to=to, mood=self.mood, gain=gain, power=1.0, spoken=S[sound][0], sound=sound)
        if do:
            self.do(do, at=at if at is not None else to if do in ("point", "beckon", "give") else None, after=after, wait=False)
        self.film._advance(t0 + d["seconds"] + 0.4 * self.film.pace["gap"], wait)
        return self

    def sit(self, on=None, sec=None, after=0.0):
        """Sit down: on the ground, on a seat of the place ("bench": walks there first) or on a height in units. Stays until stand() or for `sec` seconds."""
        yaw = None
        if isinstance(on, str):
            seats = self.film.map()["seats"]
            if on not in seats:
                raise StoryError(f"The place '{self.film._scene().place}' has no seat called '{on}'. There is: {', '.join(seats) or 'none, but sit() works on the ground everywhere'}")
            x, y, on, yaw = seats[on]
            if math.dist(self.xy, (x, y)) > 0.05:
                self.walk((x, y), face=yaw, after=after)
        t0 = self.film._start(after)
        return self._go("sit", t0, t0 + 0.6, True, on=on, yaw=yaw, until=t0 + sec if sec else None)

    def lie(self, sec=None, after=0.0):
        t0 = self.film._start(after)
        return self._go("lie", t0, t0 + 0.8, True, until=t0 + sec if sec else None)

    def stand(self, after=0.0):
        """Get up again (from a seat with a small step forward, so that nobody stands inside the bench)."""
        t0 = self.film._start(after)
        seat = None
        for e in reversed(self.film.now.events):
            if e.get("who") is self and e["kind"] in ("sit", "lie") and e.get("until") is None:
                e["until"] = t0 + 0.6
                seat = e.get("yaw")
                break
        self.film._advance(t0 + (0.6 if seat is None else 0.35), True)
        if seat is not None:
            (x, y), a, k = self.xy, math.radians(seat), 0.5 * self.height
            self.walk((x + k * math.sin(a), y - k * math.cos(a)), face=None)
        return self

    def sleep(self, sec=None):
        """Fall asleep: whoever has legs lies down, crawlers and those who hover doze where they are."""
        if not self.info.get("gait"):
            self.lie(sec)
        return self.feel("sleep")

    # ------------------------------------------------------------ things
    def hold(self, prop, hand="R", after=0.0):
        """Have it in the hand from now on ("L", "R", or "B" for both)."""
        t0 = self.film._start(after)
        prop.states.append(dict(t=t0, state="held", who=self, hand=hand))
        self.held = prop
        return self._go("hold", t0, t0, True, prop=prop, hand=hand)

    def pick(self, prop, hand="R", after=0.0):
        """Go there, bend down and take it."""
        self._near(prop, 0.40 * self.height + 0.08 * prop.size)
        t0 = self.film._start(after)
        prop.states.append(dict(t=t0 + 0.55 * moves.ACTIONS["pick"], state="held", who=self, hand=hand))
        self.held = prop
        self._go("act", t0, t0 + moves.ACTIONS["pick"], True, name="pick", to=prop, side=hand if hand != "B" else None, power=1.0, sec=moves.ACTIONS["pick"])
        return self._go("hold", t0 + 0.9 * moves.ACTIONS["pick"], t0 + moves.ACTIONS["pick"], True, prop=prop, hand=hand)

    def drop(self, prop=None, after=0.0):
        prop = prop or self.held
        t0 = self.film._start(after)
        x, y = self.xy
        prop.states.append(dict(t=t0, state="fly", at=(x + 0.25, y - 0.35), sec=0.45, height=0.0, spin=90))
        self.held = None
        self.film._sound("thud", t0 + 0.45, weight=0.4)
        return self._go("release", t0, t0 + 0.3, True, prop=prop)

    def throw(self, prop=None, at=None, sec=None, height=0.8, after=0.0, wait=True, splat=None):
        """Throw what is held at a point, a character or a prop. Snowballs, cakes, eggs and the like burst where they hit (splat=False: they do not)."""
        prop = prop or self.held
        t0 = self.film._start(after)
        T = moves.ACTIONS["throw"]
        d = math.dist(self.xy, self.film._xy(at, self)) if at is not None else 3.0
        sec = sec or max(0.35, d / 5.5)
        p = at if at is not None else (self.xy[0] + 3.0, self.xy[1])
        prop.states.append(dict(t=t0 + 0.52 * T, state="fly", at=p, sec=sec, height=height, spin=420))
        self.held = None
        self._go("act", t0, t0 + T, False, name="throw", to=at, side="R", power=1.0, sec=T)
        self._go("release", t0 + 0.52 * T, t0 + 0.6 * T, False, prop=prop)
        if SPLAT.get(prop.kind) if splat is None else splat:
            prop.states.append(dict(t=t0 + 0.52 * T + sec, state="hidden"))
            c, z = (prop.colour if isinstance(prop.colour, str) else None) or SPLAT.get(prop.kind) or "#ffffff", 0.45 + 0.17 * prop.size
            p = p.body if isinstance(p, Role) else p
            self.film.effect("splat", at=p, size=1.4 * z, colour=c, after=after + 0.52 * T + sec, wait=False)
            self.film.effect("debris", at=p, size=0.8 * z, colour=c, after=after + 0.52 * T + sec, wait=False)
        self.film._advance(t0 + 0.52 * T + sec, wait)
        return self

    def give(self, prop, to, after=0.0):
        """Hand it over (walks up to the other one first)."""
        self._near(to, self._reach(to, "give"))
        t0 = self.film._start(after)
        T = moves.ACTIONS["give"]
        self._go("act", t0, t0 + T, False, name="give", to=to, side="R", power=1.0, sec=T)
        to._go("act", t0 + 0.15, t0 + 0.15 + T, False, name="take", to=self, side="R", power=1.0, sec=T)
        prop.states.append(dict(t=t0 + 0.55 * T, state="held", who=to, hand="R"))
        self._go("release", t0 + 0.55 * T, t0 + 0.6 * T, False, prop=prop)
        to._go("hold", t0 + T, t0 + T + 0.1, False, prop=prop, hand="R")
        self.held, to.held = None, prop
        self.film._advance(t0 + T + 0.2, True)
        return self

    def eat(self, prop=None, after=0.0, wait=True):
        """Eat what is held; something that lies around is walked up to and swallowed whole."""
        prop = prop or self.held
        T = moves.ACTIONS["eat"]
        if prop is not None and prop is not self.held:
            self._near(prop, 0.5 * self.height + 0.1 * prop.size)
            t0 = self.film._start(after)
            prop.states.append(dict(t=t0 + 0.30 * T, state="fly", at=self.mouth, sec=0.42 * T, height=0.25 * self.height, spin=200, shrink=0.9))
            prop.states.append(dict(t=t0 + 0.72 * T, state="hidden"))
            return self._go("act", t0, t0 + T, wait, name="eat", to=prop, side="R", power=1.4, sec=T)
        t0 = self.film._start(after)
        self._go("act", t0, t0 + T, wait, name="eat", to=None, side="R", power=1.0, sec=T)
        if prop:
            prop.states.append(dict(t=t0 + 0.85 * T, state="hidden"))
            self.held = None
        return self

    # ------------------------------------------------------------ changes
    def hide(self, after=0.0):
        t0 = self.film._start(after)
        self.on = False
        return self._go("hide", t0, t0, True)

    def show(self, after=0.0):
        t0 = self.film._start(after)
        self.on = True
        return self._go("show", t0, t0, True)

    def grow(self, size, sec=0.6, after=0.0, wait=True):
        """Change size on the way (0.5 = half as big as normal)."""
        t0 = self.film._start(after)
        self.height = self.info.get("height", 1.0) * size
        return self._go("grow", t0, t0 + sec, wait, size=size)

    def becomes(self, other, colour=None, sec=1.6, after=0.0):
        """Transform into another character: a whirl of light, and `other` stands in the same place."""
        t0 = self.film._start(after)
        x, y = self.xy
        T = t0 + 0.62 * sec                                               # the brightest moment of the flash (effects.py)
        self.film.effect("transform", at=self.feet, size=0.42 * (self.height + other.height), colour=colour, sec=sec, after=after, wait=False)
        self._go("hide", T, T, False)
        self.on = False
        other.pos, other.on = (x, y), True
        self.film._event("place", 0.0, 0.0, who=other, at=(x, y), face=None, wait=False, early=True)
        self.film._event("hide", 0.0, 0.0, who=other, wait=False, early=True)
        self.film._event("place", T, T, who=other, at=(x, y), face=None, wait=False)
        self.film._event("show", T, T, who=other, wait=False)
        self.film._advance(t0 + sec, True)
        return other


def _untag(text):
    """Subtitles do not show [stage directions]."""
    import re
    return re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", " ", text)).strip()


class Scene:
    def __init__(self, film, place, light, music, name, ambience, options):
        self.film, self.place, self.light, self.music, self.name, self.ambience, self.options = film, place, light, music, name, ambience, options
        self.events, self.spans, self.props = [], [], []
        self.stack = [dict(kind="seq", t=0.35, end=0.35)]
        self.sounds, self.texts, self.effects, self.custom = [], [], [], []
        self.transition, self.length, self.lead, self.tail = None, 0.0, 0.0, 0.45

    @property
    def t(self):
        return self.stack[-1]["t"]


class Story:
    def __init__(self, name, file=None, title=None, size="wide", pace="normal", like=None, quality="fast", captions="none", lang="bn", voices=True, seed=0, tail=0.6, music=None, fps=FPS, **look):
        self.name, self.dir = name, pathlib.Path(file).resolve().parent if file else ROOT / "films" / name
        a = sys.argv
        opt = lambda k, d: a[a.index(k) + 1] if k in a else d
        self.title_, self.main = title or name.replace("_", " ").title(), size
        self.size = opt("--size", size)
        if self.size not in SIZES:
            raise StoryError(f"Unknown size '{self.size}'. There is: {', '.join(SIZES)}")
        self.work = self.dir / ("work" if self.size == size else f"work_{self.size}")
        self.quality, self.captions, self.lang, self.seed, self.tail, self.fps, self.look, self.default_music = quality, captions, lang, seed, tail, fps, look, music
        self.speaking = voices and "--mute" not in a
        self.blueprint = None
        self.pace = dict(PACE[pace]) if isinstance(pace, str) else PACE["normal"] | pace
        if like:
            f = ROOT / "samples" / like / "study.json"
            if not f.exists():
                raise StoryError(f"No studied sample called '{like}'. First: .\\studio study the_video.mp4 {like}")
            self.blueprint = json.loads(f.read_text(encoding="utf-8")).get("blueprint", {})
            p = self.blueprint.get("pace", {})
            if p.get("mean"):
                m = float(p["mean"])
                self.pace = dict(min=max(0.6, float(p.get("min", 0.5 * m)), 0.45 * m), mean=m, max=min(float(p.get("max", 2.2 * m)), 2.6 * m), gap=min(0.45, 0.09 * m))
        self.roles, self.scenes, self.now, self.sample = [], [], None, like
        self.lines, self.guess, self.letters, self.finish_, self.only = {}, 0, 0, {}, None
        self.cover_ = None

    # ------------------------------------------------------------ people and things
    def cast(self, asset, size=1.0, voice=None, name=None):
        """Bring in a character of the library. Cast the same one twice for twins or a crowd. size: 0.5 = half as big."""
        f = ROOT / "assets" / "characters" / asset / "asset.json"
        if not f.exists():
            import difflib
            have = sorted(p.parent.name for p in (ROOT / "assets" / "characters").glob("*/asset.json"))
            near = difflib.get_close_matches(asset, have, 3)
            raise StoryError(f"There is no character called '{asset}'." + (f" Did you mean {' or '.join(near)}?" if near else "") + f"\nThere is: {', '.join(have)}\nNew ones: see README (assets/characters/<name>/build.py, then .\\studio build <name>)")
        n = sum(r.asset == asset for r in self.roles)
        r = Role(self, asset, name or (asset if not n else f"{asset}{n + 1}"), size, voice, json.loads(f.read_text(encoding="utf-8")))
        self.roles.append(r)
        return r

    def crowd(self, asset, n, size=1.0):
        return [self.cast(asset, size) for _ in range(n)]

    def prop(self, kind, at=None, size=1.0, colour=None, face=0, **spec):
        """A thing standing at a point, or nowhere yet (at=None) until somebody holds it."""
        known("prop", kind)
        sc = self._scene()
        p = Prop(self, f"{kind}{len(sc.props) + 1}", kind, at, size, colour, dict(spec))
        p.face = face
        p.states.append(dict(t=-1.0, state="rest" if at is not None else "hidden", at=at))
        sc.props.append(p)
        return p

    # ------------------------------------------------------------ scenes and time
    @contextlib.contextmanager
    def scene(self, place, light=None, music=None, name=None, ambience=None, transition=None, **options):
        known("place", place)
        if light is not None:
            light = known("light", LIGHT.get(light, light))
        if music:
            known("music", music)
        sc = Scene(self, place, light, music if music is not None else self.default_music, name or place, ambience, options)
        used, n = {s.name for s in self.scenes}, 2
        while sc.name in used:
            sc.name, n = f"{name or place}{n}", n + 1
        if transition:
            sc.transition = dict(kind=transition, seconds=0.6) if isinstance(transition, str) else transition
        self.scenes.append(sc)
        self.now = sc
        for r in self.roles:
            r.pos, r.on, r.held, r.partner, r.mood = None, True, None, None, "neutral"
        yield sc
        top = sc.stack[0]
        sc.length = round(max(top["t"], top["end"]) + sc.tail, 4)
        self.now = None

    def _scene(self):
        if self.now is None:
            raise StoryError("This has to stand inside `with film.scene(...):`")
        return self.now

    @property
    def t(self):
        return self._scene().t

    def _start(self, after=0.0):
        return round(self.t + after, 4)

    def _advance(self, t, wait):
        s = self._scene().stack
        top = s[-1]
        top["end"] = max(top["end"], t)
        if wait and top["kind"] == "seq":
            top["t"] = max(top["t"], t)

    def _event(self, kind, t0, t1, wait=True, early=False, **kw):
        e = dict(kind=kind, t0=t0, t1=t1, **kw)
        self._scene().events.append(e)
        if not early:
            self._advance(t1, wait)
        return e

    def _sound(self, name, t, **kw):
        self._scene().sounds.append(dict(name=name, t=round(t, 4), **kw))

    @contextlib.contextmanager
    def together(self):
        """Everything inside starts at the same moment; the story goes on when the longest is done."""
        s = self._scene().stack
        t = s[-1]["t"]
        s.append(dict(kind="par", t=t, end=t))
        yield
        self._advance(s.pop()["end"], True)

    @contextlib.contextmanager
    def track(self, after=0.0):
        """Inside together(): a row of calls that follow each other."""
        s = self._scene().stack
        t = s[-1]["t"] + after
        s.append(dict(kind="seq", t=t, end=t))
        yield
        self._advance(max(s[-1]["t"], s.pop()["end"]), True)

    def wait(self, sec=0.5):
        self._advance(self.t + sec, True)

    def ending(self, kind="iris", sec=None):
        """The very end, called last, after the final line or joke: "iris" (a circle closes around the last face, waits a moment, snaps shut), "fade",
        or "cut" to black, which is what happens without this. It adds the time it needs."""
        times = {"iris": 1.4, "fade": 0.7, "cut": 0.0}
        if kind not in times:
            raise StoryError(f"Unknown ending: '{kind}'. There is: {', '.join(times)}")
        sec = times[kind] if sec is None else sec
        self.wait(sec)
        self.finish_["ending"] = dict(kind=kind, sec=round(sec + 0.2, 3))

    # ------------------------------------------------------------ cameras
    def shot(self, kind="medium", on=None, to=None, move=None, side=None, angle=None, height=None, lens=None, sec=None):
        """Take over the camera from here on (until the next shot(), auto() or the end of the scene; sec: only this long).
        kind   wide full medium close extreme two over low high top behind pov insert follow
        on     whom or what (or a list); to: whom they look at (over, pov)      move   still push pull orbit pan track crane shake zoom
        angle  degrees around the subject (0 = from the audience, + = camera moved to the right)      height  camera height in units      lens  24 to 100"""
        if kind not in SHOTS:
            raise StoryError(f"Unknown shot '{kind}'. There is: {', '.join(SHOTS)}")
        if move and move not in MOVES:
            raise StoryError(f"Unknown camera move '{move}'. There is: {', '.join(MOVES)}")
        sc, t = self._scene(), self.t
        self._close_span(t)
        on = [on] if on is not None and not isinstance(on, (list, tuple)) else list(on or [])
        sc.spans.append(dict(t0=t, t1=t + sec if sec else None, kind=kind, on=on, to=to, move=move, angle=angle if angle is not None else {"left": -40, "right": 40, "front": 0}.get(side), height=height, lens=lens))

    def _close_span(self, t):
        sc = self.now
        if sc.spans and (sc.spans[-1]["t1"] is None or sc.spans[-1]["t1"] > t):
            sc.spans[-1]["t1"] = t
            if t - sc.spans[-1]["t0"] < 0.2:
                sc.spans.pop()

    def auto(self):
        self._scene()
        self._close_span(self.t)

    # ------------------------------------------------------------ words, sounds, effects
    def _line(self, role, text, take):
        """Seconds and lip shapes of a line. While planning, voices that do not exist yet are guessed first and made all at once at the end."""
        asset, voice = (role.asset, role.voice_) if role else ("narrator", self._narrator)
        q = speech.request(asset, text, take, 0.0, voice)
        d = speech.known(q)
        if d is None and self.speaking and bpy is None and not getattr(self, "_listing", False):
            d = speech.line(asset, text, take, 0.0, voice)
        if d is None:
            self.lines[speech._name(q)] = (asset, text, take, voice)
            self.guess, self.letters = self.guess + 1, self.letters + len(text)
            d = speech.guess(text)
        return d

    @property
    def _narrator(self):
        return voices.voice(getattr(self, "narrator", "narrator"))

    def narrate(self, text, en=None, mood=None, take=0, gain=0.0, after=0.0, wait=True):
        """The voice of the story-teller (film.narrator = "narrator_woman" changes it)."""
        t0 = self._start(after)
        spoken = text if text.lstrip().startswith("[") else ((f"[{mood}] " if mood else "") + text)
        d = self._line(None, spoken, take)
        self._event("narrate", t0, t0 + d["seconds"], wait=False, line=d, text=_untag(text), en=en, gain=gain, spoken=spoken)
        self._advance(t0 + d["seconds"] + self.pace["gap"], wait)

    def title(self, text=None, sub=None, sec=2.4, style="bold", after=0.0, wait=False):
        """Big lettering over the picture (the film goes on behind it unless wait=True)."""
        t0 = self._start(after)
        self._scene().texts.append(dict(kind="title", text=text or self.title_, sub=sub, t0=t0, t1=t0 + sec, style=style))
        self._advance(t0 + sec, wait)

    def label(self, text, sec=1.8, after=0.0, wait=False, pos=None):
        """A small note: "Meanwhile...", a place, a time."""
        t0 = self._start(after)
        self._scene().texts.append(dict(kind="label", text=text, t0=t0, t1=t0 + sec, pos=pos))
        self._advance(t0 + sec, wait)

    def cover(self, text=None, pos=None, after=0.0):
        """The picture of this very moment becomes the cover (without it a good face is looked for). text: other words than the title, "none" for no words;
        pos: where they stand: top bottom (tall) left right (wide)."""
        if pos not in (None, "top", "bottom", "left", "right"):
            raise StoryError(f"Unknown place for the words on the cover: '{pos}'. There is: top, bottom, left, right")
        self.cover_ = dict(scene=self._scene(), t=self.t + after, text=text, pos=pos)

    def card(self, text, sub=None, sec=2.5, after=0.0, wait=True, style="bold"):
        """The end card over the last picture."""
        t0 = self._start(after)
        self._scene().texts.append(dict(kind="card", text=text, sub=sub, t0=t0, t1=t0 + sec + 1.0, style=style))
        self._advance(t0 + sec, wait)

    def effect(self, kind, at=None, to=None, size=1.0, colour=None, sec=None, after=0.0, wait=False, **spec):
        """explosion puff sparkle magic beam bolt lightning shockwave fire smoke splash confetti hearts stars portal ... at a point or on a character."""
        known("effect", kind)
        if isinstance(at, Role):                                          # the right place on a body: stars over the head, dust at the feet
            at = getattr(at, dict(point="body", ground="feet").get(spot(kind), spot(kind)))
        if at is None and spot(kind) == "ground":                         # weather fills the air
            at = (0.0, 1.0, 3.2)
        t0, base = self._start(after), self._scene().stack[0]
        inside = len(self._scene().stack) > 1 and not wait
        if inside:                                                        # it plays on by itself: the scene waits for its end, together() does not
            base["end"] = max(base["end"], t0 + (sec or 1.0))
        e = self._event("effect", t0, t0 + (sec or 1.0), wait=wait, early=inside, name=kind, at=at if at is not None else (0, 0, 0.5), to=to, size=size, colour=colour, sec=sec, spec=spec)
        self._scene().effects.append(e)
        return e

    def brawl(self, a, b, sec=2.2, size=None):
        """A cartoon fight: fists in turns, shoves and hops, a little dust round the feet, bangs and stars. Both stay visible all the time. From far apart they rush at each other first."""
        (x, y), (p, q), gap = a.xy, b.xy, a._reach(b, "fight")
        d = math.dist(a.xy, b.xy)
        if d > 1.5 * gap:
            u, v = (p - x) / d * gap / 2, (q - y) / d * gap / 2
            with self.together():
                a.run(((x + p) / 2 - u, (y + q) / 2 - v), face=b)
                b.run(((x + p) / 2 + u, (y + q) / 2 + v), face=a)
            (x, y), (p, q) = a.xy, b.xy
        with self.together():
            a.do("fight", at=b, sec=sec)
            b.do("fight", at=a, sec=sec)
            a.voice("blah_angry")
            b.voice("blah_angry", after=0.45)
            self.effect("brawl", at=(0.5 * (x + p), 0.5 * (y + q) - 0.12), size=size or 0.62 * (a.height + b.height), sec=sec)["fight"] = [a, b]
        return self

    def sfx(self, text, sec=None, gain=0.0, after=0.0, wait=False):
        """Any sound by description ("an old door creaks open") or a comedy accent by name (boing, bonk, slide_whistle_up ...)."""
        t0 = self._start(after)
        self._sound("sfx", t0, text=text, seconds=sec, gain=gain)
        self._advance(t0 + (sec or 0.0), wait)

    def music(self, mood, gain=0.0):
        """Change the music from here on (None = silence)."""
        if mood:
            known("music", mood)
        self._scene().sounds.append(dict(name="music", t=self.t, text=mood, gain=gain))

    def transition(self, kind="fade", sec=0.6):
        """How this scene begins: cut fade dissolve flash wipe circle."""
        self._scene().transition = dict(kind=kind, seconds=sec)

    def custom(self, fn):
        """fn(director, scene) runs inside Blender after the scene is built, for anything this language has no word for."""
        self._scene().custom.append(fn)

    # ------------------------------------------------------------ places
    def _xy(self, p, who=None):
        """Any way of saying "there" -> (x, y) as far as the plan knows."""
        if isinstance(p, (Role, Prop)):
            return p.xy
        if isinstance(p, Where):
            return p.role.xy
        if isinstance(p, str):
            if p in ("left", "right", "back", "front"):
                x, y = who.xy if who else (0.0, 0.0)
                return {"left": (x - 1.5, y), "right": (x + 1.5, y), "back": (x, y + 1.5), "front": (x, y - 1.2)}[p]
            s = self.spots().get(p)
            if s is None:
                raise StoryError(f"The place '{self._scene().place}' has no spot called '{p}'. There is: left, right, back, front, {', '.join(self.spots())}")
            return float(s[0]), float(s[1])
        return float(p[0]), float(p[1])

    def map(self):
        """What the current place offers: spots, seats, the size of the stage (looked up once in Blender, then remembered)."""
        sc = self._scene()
        if not hasattr(sc, "map_"):
            sc.map_ = place_map(sc.place, sc.options)
        return sc.map_

    def spots(self):
        return self.map()["spots"]

    # ------------------------------------------------------------ the plan
    def plan(self):
        """Cut every scene into shots and put everything on one clock."""
        from studio import cutting
        if not self.scenes:
            raise StoryError("The story has no scene yet")
        t, n, frame = 0.0, 0, 1001
        rows = []
        for sc in self.scenes:
            frames = max(8, round(sc.length * self.fps))
            sc.length, sc.start = frames / self.fps, t
            sc.shots = cutting.cut(self, sc)
            for i, s in enumerate(sc.shots):
                n += 1
                s["name"] = f"s{n:02d}_{sc.name}"
                s["base"], s["frames"] = frame, s["f1"] - s["f0"]
                frame += (s["frames"] // 1000 + 1) * 1000
                if i == 0 and sc.transition and t > 0:
                    s["transition"] = sc.transition
                rows.append(s)
            t += sc.length
        self.length, self.shots = t, rows
        return rows

    def summary(self):
        w, h = SIZES[self.size]
        try:                                                              # measured when the last films were drawn
            per = json.loads((ROOT / "cache" / "speed.json").read_text())[f"{self.quality} {w * h // 100000}"]
        except (FileNotFoundError, KeyError, ValueError):
            per = dict(fast=2.0, good=7.0, best=25.0)[self.quality] * max(0.25, w * h / 2073600)
        n = sum(s["frames"] for s in self.shots)
        out = [f"{self.title_}  ({self.name})   {self.length:.1f} s, {len(self.scenes)} scene(s), {len(self.shots)} shots, {w}x{h}" + (f", in the rhythm of '{self.sample}'" if self.sample else "")]
        for s in self.shots:
            who = ", ".join(x if isinstance(x, str) else getattr(x, "tag", "a point") for x in s["on"]) or "all"
            said = " | ".join(f"{e['who'].tag if 'who' in e else 'narrator'}: {e['text'] or e.get('sound', '')}" for e in s["scene"].events if e["kind"] in ("say", "narrate") and s["f0"] <= e["t0"] * self.fps < s["f1"])
            out.append(f"  {s['name']:<16}{s['scene'].start + s['f0'] / self.fps:7.1f} s  {s['frames'] / self.fps:4.1f} s  {s['kind']:<8}{s['move']:<7}{who:<18} {said[:70]}")
        out.append(f"Pictures: {n}; drawing takes about {n * per / 60:.0f} minutes ({self.quality})" + (f"\n{self.guess} voice(s) not made yet, their length is guessed (about {self.letters} credits; laughs, gasps and the shouting in a brawl are voices too)" if self.guess else ""))
        return "\n".join(out)

    def notes(self):
        """text.json and scenes.json for captions and sound (shots.json and cues.json are written by the director, who knows what really happens)."""
        self.work.mkdir(parents=True, exist_ok=True)
        T, S = [], []
        for sc in self.scenes:
            for e in sc.events:
                if e["kind"] in ("say", "narrate") and e["text"]:
                    a = sc.start + e["t0"]
                    T.append(dict(kind="say", text=e["text"], t0=round(a, 3), t1=round(a + e["line"]["seconds"], 3), who=e["who"].tag if "who" in e else "narrator", en=e.get("en"),
                                  words=[[w, round(a + x, 3), round(a + y, 3)] for w, x, y in e["line"].get("words", []) if not w.startswith("[")]))
            T += [dict(x, t0=round(sc.start + x["t0"], 3), t1=round(min(sc.start + x["t1"], self.length + self.tail), 3)) for x in sc.texts]
            change = sorted([dict(t=0.0, text=sc.music, gain=0.0)] + [x for x in sc.sounds if x["name"] == "music"], key=lambda x: x["t"])
            for i, m in enumerate(change):
                b = change[i + 1]["t"] if i + 1 < len(change) else sc.length
                if b - m["t"] > 0.05:
                    S.append(dict(name=sc.name, t0=round(sc.start + m["t"], 3), t1=round(sc.start + b, 3), ambience=sc.ambience or getattr(sc, "sound", None), music=m["text"], music_gain=m.get("gain", 0.0), surface=getattr(sc, "surface", None)))
        (self.work / "text.json").write_text(json.dumps(sorted(T, key=lambda x: x["t0"]), ensure_ascii=False, indent=1), encoding="utf-8")
        (self.work / "scenes.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")

    def stale(self):
        """Scenes whose .blend does not match the story any more (or was never built)."""
        import hashlib
        out = []
        for sc in self.scenes:
            f = self.work / f"{sc.name}.part.json"
            now = self.scene_print(sc)
            try:
                old = json.loads(f.read_text(encoding="utf-8")).get("scene_print") if (self.work / f"{sc.name}.blend").exists() else None
            except (FileNotFoundError, ValueError):
                old = None
            if old != now:
                out.append(sc.name)
        return out

    def scene_print(self, sc):
        """A fingerprint of everything that goes into the .blend of a scene: the plan, the code, the characters."""
        import hashlib
        plain = lambda v: getattr(v, "tag", None) or (repr(v) if isinstance(v, Where) else [plain(x) for x in v] if isinstance(v, (list, tuple)) else {k: plain(x) for k, x in v.items()} if isinstance(v, dict) else
                                                      v if isinstance(v, (int, float, str, bool, type(None))) else getattr(v, "__name__", type(v).__name__))
        h = hashlib.sha1()
        ev = [{k: plain(v) for k, v in e.items() if k != "line"} | ({"line": e["line"]["seconds"], "voice": e["line"].get("wav")} if "line" in e else {}) for e in sc.events]
        shots = [{k: plain(v) for k, v in s.items() if k not in ("scene", "e", "cam", "pos", "target", "lens_", "focus", "who", "others", "blocked", "print")} for s in sc.shots]
        props = [[p.tag, p.kind, plain(p.home), p.size, p.colour, plain(p.spec), [plain(s) for s in p.states]] for p in sc.props]
        custom = [__import__("inspect").getsource(f) for f in sc.custom]
        text = json.dumps([ev, shots, props, custom, sc.place, sc.light, plain(sc.options), sc.length, sc.start, self.size, self.seed, plain(sc.sounds), plain(sc.texts)], sort_keys=True, default=str)
        if os.environ.get("STORY_DEBUG"):
            pathlib.Path(os.environ["STORY_DEBUG"]).write_text(text, encoding="utf-8")
        h.update(text.encode())
        for r in sorted({e["who"].asset for e in sc.events if isinstance(e.get("who"), Role)}):
            h.update(f"{r}{(ROOT / 'assets' / 'characters' / r / (r + '.blend')).stat().st_mtime}".encode())
        for f in ("direct", "moves", "hands", "moods", "actor", "anim", "motion", "places", "props", "surfaces", "effects", "light", "materials", "render"):
            p = ROOT / "studio" / f"{f}.py"
            h.update(p.read_bytes() if p.exists() else b"")
        return h.hexdigest()[:16]

    def merge(self):
        """Put the notes of all scenes together: shots.json for drawing and finishing, cues.json for the sound."""
        rows, cues = [], []
        for sc in self.scenes:
            d = json.loads((self.work / f"{sc.name}.part.json").read_text(encoding="utf-8"))
            rows += d["shots"]
            cues += d["cues"]
            sc.surface, sc.sound = d["surface"], d["sound"]
        self.notes()
        w, h = SIZES[self.size]
        info = dict(film=self.name if self.size == self.main else f"{self.name}_{self.size}", title=self.title_, fps=self.fps, seconds=round(self.length, 4), tail=self.tail, size=[w, h], quality=self.quality,
                    finish=dict(captions=self.captions, caption_lang=self.lang) | self.finish_, look=self.look, shots=rows)
        if self.cover_:
            info["cover"] = dict(at=round(self.cover_["scene"].start + self.cover_["t"], 4), text=self.cover_["text"], pos=self.cover_["pos"])
        (self.work / "shots.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        (self.work / "cues.json").write_text(json.dumps(sorted(cues, key=lambda c: c["t"]), ensure_ascii=False, indent=1), encoding="utf-8")

    def run(self):
        """What every story ends with. In the project's Python: plan and check. In Blender: build the scenes."""
        if self.scenes and self.tail == 0 and self.scenes[-1].tail > 0.1:  # ends on the last action, for a Reel that starts again at once
            self.scenes[-1].length = round(self.scenes[-1].length - self.scenes[-1].tail + 0.1, 4)
            self.scenes[-1].tail = 0.1
        if bpy is None:
            missing = list(self.lines.values())
            if missing and self.speaking:
                raise StoryError("internal: lines were not spoken")
            self.plan()
            self.notes()
            if "--merge" in sys.argv:
                self.merge()
            elif "--stale" in sys.argv:
                print("STALE " + ",".join(self.stale()))
            elif "--scenes" in sys.argv:
                print(json.dumps([s.name for s in self.scenes]))
            else:
                print(self.summary())
            return self
        self.plan()
        from studio import direct
        direct.main(self)
        return self


def speak_first(path):
    """Run a story twice: once to list its lines, then speak the missing ones side by side (much quicker than one after another)."""
    import runpy
    listing = {}
    init, run = Story.__init__, Story.run

    def quiet(self, *a, **k):
        init(self, *a, **k)
        self._listing = True

    def collect(self):
        listing.update(self.lines if self.speaking else {})
        return self
    Story.__init__, Story.run = quiet, collect
    try:
        runpy.run_path(str(path), run_name="__main__")
    finally:
        Story.__init__, Story.run = init, run
    if not listing:
        return 0, 0
    letters = sum(len(v[1]) for v in listing.values())
    print(f"Speaking {len(listing)} new line(s), {letters} letters ...", flush=True)
    with ThreadPoolExecutor(4) as ex:
        bad = [r for r in ex.map(_speak, listing.values()) if r]
    if bad:
        raise StoryError("Some lines could not be spoken:\n" + "\n".join(bad) + "\nWithout voices: add --mute (lips and subtitles still work)")
    return len(listing), letters


def _speak(q):
    try:
        speech.line(q[0], q[1], q[2], 0.0, q[3])
    except (Exception, SystemExit) as e:
        return f"  {q[0]}: {q[1][:50]}: {str(e).strip().splitlines()[-1][:200] if str(e).strip() else type(e).__name__}"


if __name__ == "__main__":                                                # python studio/story.py films/x/film.py [--mute] [--size tall]
    import runpy
    from studio import story as me                                        # the same classes the film itself imports
    path = pathlib.Path(sys.argv[1]).resolve()
    if "--mute" not in sys.argv:
        me.speak_first(path)
    runpy.run_path(str(path), run_name="__main__")
