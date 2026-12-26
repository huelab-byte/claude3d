"""Put sounds on the picture and mix them.

    python studio/mix.py films/my_film [--work work_tall] [--no-credits] [--check]

runs films/my_film/sound.py if the film has one, otherwise mixes everything by itself (Mix.auto), and writes work/sound.wav.
--no-credits uses only sounds and music that are already in cache/ (our own band plays the rest), --check draws the mix.

film.py leaves a list of cues in work/cues.json ("step at 0.49 s, a little left") and the story layer also a list of scenes in
work/scenes.json (where it plays, which music). A film's sound.py may take over, or add to what auto() does:

    def sound(m):
        m.auto()                                      # voices, steps, effects, places, music
        gublu = m.voice("gublu")                      # the character's own voice, stored with the character
        m.on("step", [effect("footstep in snow", .6, take=i) for i in range(4)], gain=-9)
        m.on("yay", gublu("[overjoyed] ইয়ে!"), length=.5)
        m.music(music("playful pizzicato strings", 10), 0.0, 2.2, gain=-7)
        m.music("playful", 2.2, 30.0)                 # a mood, or any description of music

Every sound is levelled first, so `gain` always means the same thing: 0 is a clear foreground sound, -12 sits
behind it, -24 is barely there. Nothing is added up before save(): sounds are remembered with their place and mixed in
short stretches, so a film of an hour needs hardly more memory than one of a minute.
"""
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys

import numpy as np
import soundfile
from scipy.signal import butter, lfilter, oaconvolve, sosfilt

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio import eleven, foley, synth  # noqa: E402
from studio.synth import SR, band  # noqa: E402

db = lambda x: 10 ** (np.asarray(x, float) / 20)


# ---------------------------------------------------------------- shaping one sound

def as_stereo(a):
    a = np.asarray(a, np.float32)
    return synth.stereo(a) if a.ndim == 1 else a


def envelope(a, sec=0.02):
    k = max(1, int(sec * SR))
    m = (np.asarray(a, float) ** 2).mean(1)
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(len(m))
    lo, hi = np.maximum(i - k // 2, 0), np.minimum(i + k // 2 + 1, len(m))
    return np.sqrt((c[hi] - c[lo]) / (hi - lo))


def level(a, target=-18.0):
    """Same loudness for everything: the strongest tenth of a second, heard the way ears weigh it."""
    ear = band(a, lo=110, order=1)
    e = envelope(ear, 0.10).max()
    return a * (db(target) / max(e, 1e-6))


def trim(a, floor=-34.0, lead=0.004):
    """Drop silence at both ends so a sound starts exactly when it is asked to."""
    e = envelope(a, 0.006)
    on = np.nonzero(e > e.max() * db(floor))[0]
    return a[max(0, on[0] - int(lead * SR)):on[-1] + int(0.03 * SR)]


def cut(a, t0=0.0, t1=None, fade=0.03, fade_in=0.003):
    """Keep t0..t1 seconds."""
    a = np.array(a[int(t0 * SR):None if t1 is None else int(t1 * SR)], np.float32)
    n, k = min(len(a), max(1, int(fade * SR))), min(len(a), max(1, int(fade_in * SR)))
    a[-n:] *= np.cos(np.linspace(0, np.pi / 2, n))[:, None] ** 2
    a[:k] *= np.linspace(0, 1, k)[:, None]
    return a


def pitch(a, st, st_end=None):
    """Tape-style pitch in semitones (higher = also quicker, like all small cartoon animals). st_end glides."""
    if not st and not st_end:
        return a
    n = len(a)
    st_end = st if st_end is None else st_end
    rate = 2 ** (np.linspace(st, st_end, 2048) / 12)
    steps = np.cumsum(np.interp(np.arange(int(n / rate.min()) + 2), np.linspace(0, n / rate.mean(), 2048), rate))
    x = np.concatenate([[0.0], steps])
    x = x[x < n - 3]
    i = x.astype(int)
    f = (x - i)[:, None]
    p = np.vstack([a[:1], a, a[-1:], a[-1:], a[-1:]]).astype(float)
    y0, y1, y2, y3 = p[i], p[i + 1], p[i + 2], p[i + 3]  # cubic interpolation
    return (y1 + 0.5 * f * (y2 - y0 + f * (2 * y0 - 5 * y1 + 4 * y2 - y3 + f * (3 * (y1 - y2) + y3 - y0)))).astype(np.float32)


def tune(a, scale="F G A A# C D E", reach=2.5):
    """Nudge a hummed or sung line up or down until its notes sit in the key of the music under it."""
    m = a.mean(1)
    notes, weight = [], []
    for i in range(0, len(m) - 2400, 960):
        w = m[i:i + 2400] * np.hanning(2400)
        r = np.fft.irfft(np.abs(np.fft.rfft(w, 8192)) ** 2)[:1200]
        k = int(np.argmax(r[40:600])) + 40
        if r[k] > 0.5 * r[0] > 0:
            notes.append(12 * np.log2(SR / k / 440) + 69)
            weight.append(np.sqrt(r[0]))
    if not notes:
        return a
    notes, weight = np.array(notes), np.array(weight)
    ok = np.array([synth.NOTE[x] for x in scale.split()])
    def fit(s):
        d = np.abs((notes[:, None] + s - ok[None] + 6) % 12 - 6).min(1)
        return (weight * np.exp(-(d / 0.3) ** 2)).sum() / weight.sum() - 0.03 * abs(s)
    return pitch(a, max(np.arange(-reach, reach + 0.01, 0.1), key=fit))


# ---------------------------------------------------------------- the mixing desk

class Voice:
    """A character's voice. Who speaks and how high is stored in the character's asset.json."""

    def __init__(self, name, info):
        self.name, self.id, self.st = name, info["voice_id"], float(info.get("pitch", 0))

    def __call__(self, text, take=0, part=None, shift=0.0, glide=None, **kw):
        a = eleven.say(self.id, text, take, **kw)
        if part:
            a = cut(a, *part, fade=0.02)
        return level(pitch(trim(a), self.st + shift, None if glide is None else self.st + glide))


BUSES = ("music", "fx", "foot", "voice", "air")
BLOCK = 20 * SR


class Clip:
    """One sound on the timeline: which bus, where, how loud, how it comes and goes. A loop starts again when it is over."""
    __slots__ = ("bus", "i", "a", "s", "n", "g", "fade", "room", "loop", "echo", "curve", "tag")

    def __init__(self, bus, i, a, n=None, s=0, g=(1.0, 1.0), fade=(0, 0), room=0.0, loop=False, echo=None, curve=None, tag=""):
        self.bus, self.i, self.a, self.s, self.fade, self.room, self.loop, self.echo, self.curve, self.tag = bus, int(i), a, int(s), fade, room, loop, echo, curve, tag
        self.n = int(n if n is not None else len(a) - s)
        if not loop:
            self.n = min(self.n, len(a) - self.s)
        self.g = np.asarray(g, np.float32)

    def part(self, i0, i1):
        """(where in the block, samples) for the stretch i0..i1 of the film, or None."""
        j0, j1 = max(i0, self.i), min(i1, self.i + self.n)
        if j1 <= j0:
            return None
        k0, k1 = j0 - self.i, j1 - self.i
        if self.loop:
            x = np.take(self.a, np.arange(self.s + k0, self.s + k1) % len(self.a), axis=0) * self.g
        else:
            x = self.a[self.s + k0:self.s + k1] * self.g
        for n, u in ((self.fade[0], np.arange(k0, k1)), (self.fade[1], self.n - 1 - np.arange(k0, k1))):
            if n and u.min() < n:
                x = x * np.sin(np.clip(u / n, 0, 1) * np.pi / 2)[:, None].astype(np.float32)
        if self.curve is not None:                                        # loudness that changes along the way: (samples, gain) points
            x = x * np.interp(np.arange(j0, j1), *self.curve)[:, None].astype(np.float32)
        return j0 - i0, x


class Mix:
    def __init__(self, folder, work="work"):
        self.dir = pathlib.Path(folder).resolve()
        self.work = self.dir / work
        read = lambda f, d=None: json.loads((self.work / f).read_text(encoding="utf-8")) if d is None or (self.work / f).exists() else d
        self.shots = read("shots.json")
        self.cues = read("cues.json")
        self.scenes = read("scenes.json", [])
        for s in self.scenes:                                             # nothing said about air and ground: the place knows (the director wrote it down)
            p = read(f"{s.get('name')}.part.json", {})
            s["ambience"], s["surface"] = s.get("ambience") or p.get("sound"), s.get("surface") or p.get("surface")
        self.picture = self.shots["seconds"]
        self.seconds = self.picture + self.shots.get("tail", 0.0)  # the last note rings on over black
        self.n = int(round(self.seconds * SR))
        self.clips, self.log, self.used, self.notes = [], [], set(), []
        self.echoes = {None: (synth.valley(), 0.55)}
        self.loudness, self.ceiling, self.modern = -14.5, -1.2, False
        self.shelf, self.spoken = {}, []
        self.silences = []                                                # stretches without music
        self.final = None
        for c in self.cues:  # spoken lines (Shot.speak) bring their own sound file
            if "file" in c:
                self.used.add(c["name"])
                if c["file"] and (ROOT / c["file"]).exists():
                    self.line(c)
                else:
                    self.notes.append(f"{c['t']:.2f} s: {c.get('who') or 'a voice'} is silent, this voice is not made yet ({str(c.get('text', ''))[:60]})")

    def line(self, c):
        k = len(self.clips)
        self.put(self.read(c["file"]), c["t"], c.get("gain", 0), c.get("pan", 0), bus="voice", room=c.get("room", 0.12), raw=True, tag=str(c.get("text", ""))[:24])
        if len(self.clips) > k:
            self.spoken.append((c, self.clips[-1]))

    def read(self, file):
        """A sound file of the project; one that is used again is kept only once."""
        if file not in self.shelf:
            self.shelf[file] = eleven.decode(ROOT / file)
        return self.shelf[file]

    # ------------------------------------------------------------ finding moments
    def times(self, cue):
        return [c["t"] for c in self.cues if c["name"] == cue]

    def time(self, cue, k=0):
        return self.times(cue)[k]

    def shot(self, name):
        return next(s["time"] for s in self.shots["shots"] if s["name"].startswith(name))

    def voice(self, asset):
        info = json.loads(next(ROOT.glob(f"assets/*/{asset}/asset.json")).read_text(encoding="utf-8"))
        return Voice(asset, info["voice"])

    # ------------------------------------------------------------ placing sounds
    def put(self, a, t, gain=0.0, pan=0.0, bus="fx", room=0.18, length=None, fade=0.03, fade_in=0.003, sync="start", lo=None, hi=None, raw=False, tag="", echo=None):
        """Place a sound. sync="peak": its loudest moment lands on t, otherwise its beginning does."""
        a = as_stereo(a)
        if not raw:
            a = level(trim(a))
        if lo or hi:
            a = band(a, lo, hi).astype(np.float32)
        if length:
            a = cut(a, 0, length, fade, fade_in)
        elif fade_in > 0.004:
            a = cut(a, 0, None, 0.01, fade_in)
        if sync == "peak":
            t -= int(np.argmax(envelope(a, 0.02))) / SR
        i, s = int(round(t * SR)), 0
        if i < 0:
            i, s = 0, -i
        p = np.clip(pan, -1, 1)
        g = float(db(gain)) * np.array([np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)]) * 1.414
        if i < self.n + 4 * SR and s < len(a):
            self.clips.append(Clip(bus, i, np.asarray(a, np.float32), min(len(a) - s, self.n + 4 * SR - i), s, g, room=room, echo=echo, tag=tag))
        self.log.append((t, i / SR + (len(a) - s) / SR, bus, tag))
        return i / SR + (len(a) - s) / SR

    def on(self, cue, sounds, gain=0.0, delay=0.0, **kw):
        """Play a sound at every moment film.py marked with this name. A list is used in turn."""
        sounds = sounds if isinstance(sounds, list) else [sounds]
        self.used.add(cue)
        hits = [c for c in self.cues if c["name"] == cue]
        if not hits:
            print(f"[mix] no cue called '{cue}' in this film")
        for i, c in enumerate(hits):
            self.put(sounds[i % len(sounds)], c["t"] + delay, gain + c.get("gain", 0), kw.pop("pan", c.get("pan", 0)) if len(hits) == 1 else c.get("pan", 0), tag=kw.pop("tag", cue) if len(hits) == 1 else cue, **kw)

    def say(self, cue, a, gain=0.0, **kw):
        self.on(cue, a, gain, bus="voice", raw=True, **kw)

    def music(self, a, t0, t1, gain=None, start=0.0, fade=(0.02, 0.12), room=0.10, tag="music", ending=None, curve=None):
        """Play music from t0 to t1 (seconds of film). `a` is a mood ("playful", see foley.MOODS), a description in your own words,
        or a finished piece (then `start` says how many seconds into it we begin)."""
        if isinstance(a, str):
            return self._song(a, t0, t1, -8.0 if gain is None else gain, fade, room, ending, curve)
        a = level(as_stereo(a), -20)
        a = cut(a, start, start + t1 - t0, fade[1], fade[0])
        self.put(a, t0, -7.0 if gain is None else gain, bus="music", room=room, raw=True, tag=tag)

    def _song(self, name, t0, t1, gain, fade, room, ending, curve):
        need = t1 - t0
        last = t1 >= self.picture - 0.05 if ending is None else ending
        prompt, sec = foley.wish(name, need)
        piece = self.shelf.get(prompt)
        try:
            if piece is None:
                piece = eleven.music(prompt, sec)
                on = np.nonzero(envelope(piece, 0.02) > 10 ** (-45 / 20) * np.abs(piece).max())[0]     # some pieces keep us waiting before the first note
                piece = self.shelf[prompt] = even(piece[max(0, (on[0] if len(on) else 0) - 240):])
        except (eleven.Unavailable, SystemExit) as e:
            self.notes.append(f"music '{name[:40]}': our own band plays ({e})")
        except Exception as e:  # noqa: BLE001  whatever happens, the film gets its music
            self.notes.append(f"music '{name[:40]}': our own band plays ({str(e)[:90]})")
        g = np.array([1, 1], np.float32) * float(db(gain))
        tag = "music " + name[:20]
        common = dict(g=g, room=room, tag=tag, curve=curve)
        N, F = int(need * SR), (int(fade[0] * SR), int(fade[1] * SR))
        ring = max(0.5, t1 - self.picture + 0.35)                         # the last chord falls just before the picture ends
        i = int(t0 * SR)
        if piece is None:                                                 # home-made: exactly as long as it has to be
            if need <= 100:
                a = even(foley.score(name, need, last, ring=ring))
                self.clips.append(Clip("music", i, a, min(N, len(a)), fade=F, **common))
            else:                                                         # an endless middle, then an end
                for k, q in ((name + "/middle", (64.0, False)), (name + "/end", (32.0, True))):
                    if k not in self.shelf:
                        self.shelf[k] = even(foley.score(name, *q, ring=ring))
                body, end = self.shelf[name + "/middle"], self.shelf[name + "/end"]
                x = int(0.06 * SR)
                m = N - len(end) if last else N
                self.clips.append(Clip("music", i, body, m + x, loop=True, fade=(F[0], x if last else F[1]), **common))
                if last:
                    self.clips.append(Clip("music", i + m, end, fade=(x, F[1]), **common))
        else:
            for dst, src, n, a, b in fit(piece, N, max(0.0, t1 - self.picture) if last else None):
                self.clips.append(Clip("music", i + dst, piece, n, src, fade=(a or F[0], b or F[1]), **common))
        self.log.append((t0, t1, "music", tag))

    def bed(self, name, t0, t1, gain=None, fade=(0.8, 0.8), seed=0):
        """The air of a place (foley.PLACES) from t0 to t1."""
        p = foley.place(name)
        if not p:
            return
        a = foley.ambience(p, seed=seed)
        g = foley.AIR_GAIN.get(p, -28) if gain is None else gain
        i = int(t0 * SR)
        self.clips.append(Clip("air", i, a, int((t1 - t0) * SR), int(t0 * SR) % len(a), float(db(g)) * np.ones(2), (int(fade[0] * SR), int(fade[1] * SR)), loop=True, tag=p))
        self.log.append((t0, t1, "air", p))

    def wind(self, gain=-27.0, seed=40):
        """A soft bed of moving air under the whole film."""
        sec = min(self.seconds + 3, 120.0)
        t = synth.T(sec)
        out = np.zeros((len(t), 2))
        rng = np.random.default_rng(seed)
        for i, (lo, hi, g) in enumerate(((140, 380, 1.0), (350, 800, 0.6), (900, 1700, 0.22), (2500, 6000, 0.05))):
            for c in range(2):
                k = np.interp(t, np.arange(0, sec + 2, 0.9), rng.uniform(0.35, 1.0, len(np.arange(0, sec + 2, 0.9))))
                out[:, c] += band(synth.noise(sec, seed + 10 * i + c), lo, hi) * k * g
        a = cut(level(as_stereo(out)), 0, sec, 1.0, 0.6)
        at = 0.0
        while at < self.seconds:                                          # long films: the same air again, the seams overlap
            self.put(a, at, gain, bus="air", room=0, raw=True, tag="wind")
            at += sec - 0.8

    # ------------------------------------------------------------ a film without a sound.py
    def auto(self, music=True, places=True):
        """Give every cue a sound, every scene its place and its music. run() calls it for films without a sound.py; a sound.py
        may set its own sounds first (m.on, m.say ...) and then call this: cues that have a sound already are left alone.
        music=False, places=False: only voices and effects, and sound.py brings its own music or air."""
        mine = set(self.used)
        self.modern, self.loudness, self.ceiling = True, -14.0, -1.0
        scenes = self.scenes or [dict(name="film", t0=0.0, t1=self.picture, ambience=None, music="playful")]
        self.scenes = scenes
        at = lambda t: next((s for s in scenes if s["t0"] - 1e-6 <= t < s["t1"]), scenes[-1])
        for s in scenes:
            p = foley.place(s.get("ambience")) or "room"
            s["_place"] = p
            self.echoes.setdefault(p, (lambda e: (e[0], 0.55 * e[1]))(foley.echo(p)))
        for c, k in self.spoken:
            k.echo = at(c["t"])["_place"]                                 # voices ring in the room where they are spoken
            if c.get("who") == "narrator":                                # the narrator stands next to you, not in the room
                k.room, k.a = 0.0, close(k.a)
                k.g = k.g * float(db(1.0))
        talk = [(c["t"], c["t"] + k.n / SR, c.get("who")) for c, k in self.spoken]
        if places:
            self._places(scenes)
        self._effects(at, talk, mine)
        if music:
            self._music(scenes, talk)

    def _places(self, scenes):
        run = []
        for s in scenes:                                                  # neighbouring scenes in one place share their air
            p = foley.place(s.get("ambience"))
            if run and run[-1][0] == p and abs(run[-1][2] - s["t0"]) < 0.05:
                run[-1][2] = s["t1"]
            else:
                run.append([p, s["t0"], s["t1"]])
        for p, a, b in run:
            if p:
                b = self.seconds if b >= self.picture - 0.05 else b
                x = 0.15
                self.bed(p, max(0, a - x), min(self.seconds, b + x), fade=(0.30 if a < 0.1 else 2 * x, 0.35 if b >= self.seconds - 0.05 else 2 * x))

    def _effects(self, at, talk, mine=()):
        steps, count, crowd, titles = {}, {}, {}, []
        for c in sorted((c for c in self.cues if "file" not in c and c["name"] not in mine), key=lambda c: c["t"]):
            name, w, s = c["name"], float(c.get("weight") or c.get("size") or 1.0), at(c["t"])
            who = c.get("who")
            mouth = name in ("gasp", "yawn", "sigh", "sneeze", "roar", "gulp") and any(a - 0.15 <= c["t"] <= b and x == who for a, b, x in talk)
            self.used.add(name)
            if mouth:                                                     # the voice already does it
                continue
            seed = count.get((name, who), 0) + 3 * (sum(map(ord, str(who))) % 5)
            count[name, who] = count.get((name, who), 0) + 1
            left = max(0.3, s["t1"] - c["t"] + 0.3)                       # what goes on "for ever" goes on until the scene ends
            kw = {k: min(float(c[k]), left) if c.get(k) else None for k in ("seconds", "length")}
            goes_on = max(kw["seconds"] or 0, kw["length"] or 0)
            base = name[3:] if name.startswith("fx_") else name
            if (base, s["_place"]) in (("rain", "rain"), ("snow", "wind")):                 # the air of the place says it already
                continue
            if base == "transition" and c.get("style") in ("cut", "fade", "dissolve", "none"):  # soft changes make no sound
                continue
            if base == "transition" and c.get("style") == "flash":
                base = "flash"
            if base == "title":                                           # word after word drops in: one big sound, then small ones
                titles.append(c["t"])
                if len(titles) > 1 and c["t"] - titles[-2] < 1.0:
                    self.put(synth.ice_word(len(titles) - 1), c["t"], -9 + float(c.get("gain") or 0), echo=s["_place"], room=0.3, tag="title")
                    continue
            if name == "sfx":
                a, base = self._asked(c)
                if a is None:
                    continue
            else:
                if name.startswith("fx_"):
                    kw["size"] = w
                if base in ("step", "land", "stomp"):
                    kw["surface"] = foley.surface(c.get("surface") or s.get("surface") or foley.place(s.get("ambience")))
                if base == "step":
                    kw["style"] = c.get("style", "walk")
                goes_on = goes_on if goes_on > 12 and foley.SFX_LIKE.get(base, base) in foley.STEADY else 0
                try:
                    a = (foley.steady if goes_on else foley.sound)(base, w, seed, **kw)
                except KeyError:
                    self.used.discard(name)
                    continue
            try:
                g, bus, room = foley.loudness_of(base, w, c.get("style") if base == "step" else None)
            except KeyError:
                g, bus, room = -6.0, "fx", 0.2
            if base == "step":                                            # many feet together are not many times as loud
                steps[who] = c["t"]
                g -= 3.0 * max(0, sum(1 for t in steps.values() if c["t"] - t < 0.6) - 1) ** 0.7
            k = (base, round(c["t"] / 0.05))
            crowd[k] = crowd.get(k, 0) + 1
            if crowd[k] > 4:
                continue
            if goes_on and name != "sfx":                                 # rain, fire, a long drive: a loop that comes and goes softly
                self.clips.append(Clip(bus, int(c["t"] * SR), level(a), int(goes_on * SR), 0, float(db(g + float(c.get("gain") or 0))) * np.ones(2), (int(0.5 * SR), int(0.8 * SR)), room=room, loop=True, echo=s["_place"], tag=base))
                self.log.append((c["t"], c["t"] + goes_on, bus, base))
                continue
            pan = c.get("pan")
            if pan is None and base == "step" and who:
                pan = ((sum(map(ord, str(who))) % 7) - 3) * 0.05
            sync = "peak" if base in ("transition", "title") else "start"
            self.put(a, c["t"], g + float(c.get("gain") or 0), pan or 0.0, bus=bus, room=room, sync=sync, tag=c.get("text", base)[:24] if name == "sfx" else base, echo=s["_place"])
            if base == "record_scratch":                                  # the oldest joke there is: the music stops
                self.silences.append((c["t"] - 0.02, c["t"] + float(c.get("silence", 1.6))))

    def _asked(self, c):
        """A sound described in words: one word from the shelf, or anything ElevenLabs can make of it."""
        text, sec = str(c.get("text") or c.get("sound") or "").strip(), c.get("seconds")
        word = text.lower().strip(" .!").replace(" ", "_").replace("-", "_")
        word = foley.SFX_LIKE.get(word, word)
        if word in foley.FOLEY:
            return foley.sound(word, float(c.get("weight") or 1.0), 1, seconds=sec), word
        try:
            return level(trim(eleven.effect(text, float(sec or ASKED), 0.55))), text
        except (eleven.Unavailable, SystemExit) as e:
            self.notes.append(f"sound '{text[:40]}' replaced ({e})")
        except Exception as e:  # noqa: BLE001
            self.notes.append(f"sound '{text[:40]}' replaced ({str(e)[:80]})")
        near = next((foley.SFX_LIKE.get(x, x) for x in re.findall(r"[a-z]+", text.lower()) if foley.SFX_LIKE.get(x, x) in foley.FOLEY), "whoosh")
        return foley.sound(near, 1.0, 1, seconds=sec), near

    def _music(self, scenes, talk):
        """One stretch of music for neighbouring scenes that share it. Where the music changes, the new piece starts with its
        first beat on the cut and the old one melts away under it in 0.8 seconds."""
        runs = []
        for s in scenes:
            m = s.get("music")
            m = None if not m or str(m).lower() in ("none", "silence", "-") else str(m)
            key = foley.mood(m) or m
            said = sum(max(0, min(b, s["t1"]) - max(a, s["t0"])) for a, b, _ in talk) / max(0.1, s["t1"] - s["t0"])
            g = float(s.get("music_gain") or 0) + (2.5 if said < 0.08 else 0.0)                                             # nobody talks: the music tells the story
            if runs and runs[-1]["key"] == key and abs(runs[-1]["t1"] - s["t0"]) < 0.05:
                runs[-1]["t1"] = s["t1"]
                runs[-1]["gains"] += [(s["t0"], g), (s["t1"], g)]
            else:
                runs.append(dict(key=key, name=m, t0=s["t0"], t1=s["t1"], gains=[(s["t0"], g), (s["t1"], g)]))
        for i, r in enumerate(runs):
            if not r["name"]:
                continue
            before, after = i > 0 and runs[i - 1]["name"], i + 1 < len(runs) and runs[i + 1]["name"]
            last = r["t1"] >= self.picture - 0.05
            t0 = max(0.0, r["t0"] - (0.02 if before else 0.0))
            t1 = self.seconds if last else r["t1"] + (0.5 if after else 0.25)
            x, y = [], []
            for k, (t, g) in enumerate(r["gains"]):
                x.append((t + (0.3 if k % 2 == 0 and k else -0.3 if k % 2 and k < len(r["gains"]) - 1 else 0)) * SR)
                y.append(float(db(g)))
            self.music(r["name"], t0, t1, -2.5, fade=(0.02, 0.12 if last else 0.8 if after else 0.6), curve=(np.array(x), np.array(y)))

    # ------------------------------------------------------------ the final mix
    def track(self, buses, i0=0, i1=None):
        """What is on one bus (or several) between two samples of the film."""
        i1 = self.n if i1 is None else i1
        out = np.zeros((i1 - i0, 2), np.float32)
        for c in self.clips:
            if c.bus in buses:
                p = c.part(i0, i1)
                if p:
                    out[p[0]:p[0] + len(p[1])] += p[1]
        return out

    @property
    def bus(self):
        return {k: self.track((k,), 0, self.n + 4 * SR) for k in BUSES}

    def _duck(self):
        """How far the music (and the air) step back, 100 values a second."""
        k, pad, N = 480, 2400, self.n + 4 * SR
        w, v = [], []
        sos = butter(2, 150, "high", fs=SR, output="sos")
        for i in range(0, N, BLOCK):
            j = min(N, i + BLOCK)
            a, b = max(0, i - pad - 4800), min(N, j + pad)
            voice, fx = self.track(("voice",), a, b), self.track(("fx", "foot"), a, b)
            if self.modern:
                for x, out in ((voice, v), (0.8 * fx, w)):
                    e = envelope(sosfilt(sos, x, axis=0), 0.05)[i - a:j - a]
                    out.append(np.maximum.reduceat(e, np.arange(0, len(e), k)))
            else:
                e = envelope(sosfilt(sos, voice + 0.8 * fx, axis=0), 0.05)[i - a:j - a]
                want = 1 - 0.55 * np.clip((20 * np.log10(e + 1e-9) + 32) / 14, 0, 1)                                       # music steps back while something is said or done
                w.append(np.minimum.reduceat(want, np.arange(0, len(want), k)))
        w = np.concatenate(w)
        if not self.modern:
            duck, g = np.empty(len(w)), 1.0
            for i, x in enumerate(w):  # quick down, slow up
                g += (x - g) * (0.45 if x < g else 0.05)
                duck[i] = g
            return duck, np.ones(len(w)), np.ones(len(w)), np.ones(len(w))
        from scipy.ndimage import maximum_filter1d
        v = np.concatenate(v)
        say = np.clip((20 * np.log10(v + 1e-9) + 40) / 12, 0, 1)
        say = np.maximum(maximum_filter1d(say, 13), maximum_filter1d(say, 45, origin=20))       # begins 60 ms before a word and waits between words
        hit = np.clip((20 * np.log10(w + 1e-9) + 26) / 12, 0, 1)
        hit = maximum_filter1d(hit, 5)
        out = []
        for want, up in ((db(-8.5 * say) * db(-4.5 * hit * (1 - 0.6 * say)), 0.06), (db(-4.0 * say), 0.05), (db(-4.5 * say), 0.08), (db(-3.5 * say), 0.10)):   # music, air, feet, effects
            g, d = 1.0, np.empty(len(want))
            for i, x in enumerate(want):
                g += (x - g) * (0.30 if x < g else up)
                d[i] = g
            out.append(d)
        for t0, t1 in self.silences:
            a, b = max(0, int(t0 * 100)), int(t1 * 100)
            out[0][a:b] = 0.0
            n = min(40, max(0, len(out[0]) - b))
            out[0][b:b + n] *= np.linspace(0, 1, n)
        return out

    def _make_room(self):
        """A line that would drown gets room: the effects around it step back, by 9 dB at most; what is still weak is spoken a little louder."""
        moved = 0
        for t0, t1, _, s, _ in self.lines():
            if s < 4:
                i, j = int(t0 * SR), int(t1 * SR)
                for c in self.clips:
                    if c.bus == "fx" and min(j, c.i + c.n) - max(i, c.i) > 0.12 * SR:
                        c.g = c.g * np.float32(db(-min(9.0, 4.5 - s)))
                        moved += 1
        if moved:
            self._lines = None
            self.ducks = self._duck()
        for t0, t1, _, s, _ in self.lines():
            if s < 6:
                i, j = int(t0 * SR), int(t1 * SR)
                for c in self.clips:
                    if c.bus == "voice" and abs(c.i - i) < 0.05 * SR and c.n <= (j - i) + 0.1 * SR:
                        c.g = c.g * np.float32(db(min(4.5, 6.5 - s)))
                        self._lines = None
        if self._lines is None:
            self.ducks = self._duck()

    def _premaster(self):
        """Everything together, before the last loudness step. Done in stretches of twenty seconds."""
        self.ducks = self._duck()
        if self.modern:
            self._make_room()
        music, air, feet, fx = self.ducks
        N, k = self.n, 480
        grid = np.arange(len(music)) * k
        y = np.empty((N, 2), np.float32)
        hp = butter(2, 28, "high", fs=SR, output="sos")
        zi = np.zeros((hp.shape[0], 2, 2))
        halls = [e for e in {c.echo for c in self.clips if c.room} | {None} if e in self.echoes]
        tails = {e: np.zeros((len(self.echoes[e][0]), 2), np.float32) for e in halls}
        for i in range(0, N, BLOCK):
            j = min(N, i + BLOCK)
            x = np.arange(i, j)
            out = np.zeros((j - i, 2), np.float32)
            send = {}
            for c in self.clips:
                p = c.part(i, j)
                if p is None:
                    continue
                q, a = p
                if c.room and c.echo in self.echoes:
                    if c.echo not in send:
                        send[c.echo] = np.zeros((j - i, 2), np.float32)
                    send[c.echo][q:q + len(a)] += a * c.room
                g = {"music": music, "air": air, "foot": feet, "fx": fx}.get(c.bus)
                if g is not None and (self.modern or c.bus == "music"):
                    a = a * np.interp(x[q:q + len(a)], grid, g)[:, None].astype(np.float32)
                out[q:q + len(a)] += a
            for e in halls:
                ir, amount = self.echoes[e]
                t = tails[e]
                if e in send:
                    wet = np.stack([oaconvolve(send[e][:, c], ir[:, c]) for c in range(2)], -1).astype(np.float32)
                else:
                    wet = np.zeros((j - i + len(ir) - 1, 2), np.float32)
                m = min(len(t), len(wet))
                wet[:m] += t[:m]
                out += wet[:j - i] * amount
                rest = wet[j - i:]
                tails[e] = np.zeros_like(t)
                tails[e][:len(rest)] = rest[:len(t)]
                if m < len(t):
                    tails[e][:len(t) - m] += t[m:]
            z, zi = sosfilt(hp, out, axis=0, zi=zi)
            y[i:j] = z
        f = int(0.012 * SR)
        y[-f:] *= np.linspace(1, 0, f)[:, None]
        return y

    def save(self, loudness=None, ceiling=None, path=None):
        loudness, ceiling = self.loudness if loudness is None else loudness, self.ceiling if ceiling is None else ceiling
        self.unknown = sorted({c["name"] for c in self.cues} - self.used)
        for name in self.unknown:
            print(f"[mix] cue without a sound: {name}")
        y = self._premaster()
        out = pathlib.Path(path or self.work / "sound.wav")
        out.parent.mkdir(parents=True, exist_ok=True)
        gain, done, z = 0.0, 0.0, None
        if self.modern:
            if np.abs(y).max() > 1e-6:
                gain = float(np.clip(loudness - lufs(y), -20, 16))                                       # (a film of hardly any sound stays quiet)
            for _ in range(4):
                z = None                                                  # (give the last try back before the next one is made)
                y *= np.float32(db(gain - done))
                done = gain
                z = limit(y, ceiling, true=True)
                off = loudness - lufs(z)
                if abs(off) < 0.15 or not np.isfinite(off) or (gain >= 16 and off > 0):
                    break
                gain = min(16.0, gain + float(np.clip(off, -6, 4)))
            tmp = out.with_suffix(".part.wav")
            soundfile.write(tmp, z, SR, subtype="PCM_24")
            os.replace(tmp, out)
            L, peak = measure(out)
        else:
            for _ in range(4):
                z = limit(y * db(gain), ceiling)
                soundfile.write(out, z.astype(np.float32), SR, subtype="PCM_24")
                L, peak = measure(out)
                if abs(L - loudness) < 0.25:
                    break
                gain += loudness - L
        self.out, self.final = z, dict(loudness=L, peak=peak, gain=gain)
        print(f"[mix] {out}  {self.seconds:.2f} s, {L:.1f} LUFS, peak {peak:.1f} dB, {len(self.log)} sounds")
        return out

    # ------------------------------------------------------------ is everything heard?
    def lines(self):
        """[(t0, t1, words, dB over everything else, dB over the music)] for each spoken line, in the band where speech is understood."""
        if getattr(self, "_lines", None) is not None:
            return self._lines
        rows, speech = [], sorted((t0, t1, tag) for t0, t1, bus, tag in self.log if bus == "voice" and t1 > 0 and t0 < self.seconds)
        ear = butter(2, [300, 5000], "band", fs=SR, output="sos")
        amount = lambda x: float((sosfilt(ear, x, axis=0) ** 2).mean())
        for t0, t1, tag in speech:
            i, j = max(0, int(t0 * SR)), min(int(t1 * SR), self.n)
            if j - i < 480:
                continue
            g = [np.interp(np.arange(i, j), np.arange(len(d)) * 480, d)[:, None].astype(np.float32) for d in self.ducks]
            music = self.track(("music",), i, j) * g[0]
            air, feet, fx = (self.track((b,), i, j) * q for b, q in (("air", g[1]), ("foot", g[2]), ("fx", g[3])))
            v, m, o = amount(self.track(("voice",), i, j)), amount(music), amount(fx + music + air + feet)
            rows.append((t0, t1, tag, 10 * np.log10(v / max(o, 1e-12) + 1e-12), 10 * np.log10(v / max(m, 1e-12) + 1e-12)))
        self._lines = rows
        return rows

    def summary(self):
        """What a sound engineer would want to know, in a few lines."""
        f, rows = self.final or {}, self.lines()
        print(f"[mix] loudness {f.get('loudness', 0):.1f} LUFS, true peak {f.get('peak', 0):.1f} dBTP, {len(self.clips)} sounds, limiter at most {limit.most:.1f} dB")
        if rows:
            r, m = np.array([x[3] for x in rows]), np.array([x[4] for x in rows])
            music = f"{np.median(m):+.0f} dB over the music (weakest {m.min():+.0f})" if np.median(m) < 60 else "no music under them"
            print(f"[mix] {len(rows)} voice(s): {np.median(r):+.0f} dB over everything else (weakest {r.min():+.0f}), {music}")
            for x in sorted(rows, key=lambda x: x[3])[:8]:
                if x[3] < 3:
                    print(f"[mix]   {x[0]:7.2f} s  '{x[2]}'  {x[3]:+.1f} dB   <- hard to hear")
        for n in dict.fromkeys(self.notes):
            print(f"[mix] {n}")
        return dict(f, lines=len(rows), weakest=min((x[3] for x in rows), default=None), unknown=getattr(self, "unknown", []), notes=self.notes)


def estimate(cues=(), scenes=()):
    """What a mix would still have to buy from ElevenLabs: dict(credits, music=[...], effects=[...]). Costs nothing to ask."""
    songs, sounds = {}, {}
    for s in scenes:
        m = s.get("music")
        if m and str(m).lower() not in ("none", "silence", "-"):
            q = foley.wish(str(m), s["t1"] - s["t0"])
            if not eleven.has_music(*q):
                songs[q[0]] = (str(m), q[1])
    for c in cues:
        t = str(c.get("text") or "").strip()
        word = t.lower().strip(" .!").replace(" ", "_").replace("-", "_")
        if c.get("name") == "sfx" and t and foley.SFX_LIKE.get(word, word) not in foley.FOLEY and not eleven.has_effect(t, float(c.get("seconds") or ASKED), 0.55):
            sounds[t] = float(c.get("seconds") or ASKED)
    return dict(credits=int(round(sum(sec for _, sec in songs.values()) * PRICE["music"] + sum(max(0.5, x) for x in sounds.values()) * PRICE["effect"])), music=[n for n, _ in songs.values()], effects=list(sounds))


PRICE = dict(music=12.7, effect=9.0)                                      # credits a second, as measured in December 2026
ASKED = 3.0                                                               # seconds of a described sound when nobody says how long


# ---------------------------------------------------------------- music that is as long as the scene

def even(a, target=-24.0):
    """A piece of music at a steady reference loudness."""
    a = as_stereo(a)
    L = lufs(a)
    return (a * float(db(target - (L if np.isfinite(L) else target)))).astype(np.float32)


def close(a):
    """The narrator: a little warmer and nearer, quiet words a little louder."""
    a = as_stereo(a)
    a = a + 0.30 * band(a, hi=190, order=1).astype(np.float32) + 0.16 * band(a, 2600, 6500, 1).astype(np.float32)
    e = envelope(a, 0.05)
    top = e.max() + 1e-9
    g = np.clip(e / top, 0.03, 1) ** -0.28
    k = 480
    g = np.interp(np.arange(len(a)), np.arange(0, len(a), k), np.minimum.reduceat(g, np.arange(0, len(a), k)))
    a = a * g[:, None].astype(np.float32)
    return level(a)


HOP = 960  # 20 ms: how finely music is compared with itself


_looks = {}


def _look(a):
    """What music looks like every 20 ms: 24 bands of tone and 24 of attack."""
    k = (id(a), len(a), float(a[len(a) // 2, 0]))
    if k not in _looks:
        if len(_looks) > 24:
            _looks.clear()
        _looks[k] = _looked(a)
    return _looks[k]


def _looked(a):
    m = np.asarray(a, np.float32).mean(1)
    n = 2048
    m = np.concatenate([np.zeros(n // 2, np.float32), m, np.zeros(n, np.float32)])
    i = np.arange(0, len(m) - n, HOP)
    w = np.hanning(n).astype(np.float32)
    f = np.fft.rfftfreq(n, 1 / SR)
    edges = np.geomspace(55, 12000, 25)
    B = np.stack([(f >= lo) & (f < max(hi, lo + 24)) for lo, hi in zip(edges[:-1], edges[1:])]).astype(np.float32)
    P = np.concatenate([np.abs(np.fft.rfft(m[i[k:k + 512, None] + np.arange(n)] * w, axis=1)) ** 2 @ B.T for k in range(0, len(i), 512)])
    P = np.log10(P + 3e-5 * np.percentile(P, 95) + 1e-9)                                # what is far below the music does not count
    flux = np.maximum(np.diff(P, axis=0, prepend=P[:1]), 0)
    z = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-6)
    onset = flux.mean(1)
    return np.concatenate([z(P) * 0.8, z(flux)], 1).astype(np.float32), onset


def _match(F, lag, lo, hi, back=25, ahead=75):
    """How alike F[i] and F[i+lag] are around every i in lo..hi (0.5 s before to 1.5 s after)."""
    a, b = max(0, lo - back), min(len(F) - lag, hi + ahead)
    if b - a < back + ahead + 2:
        return None
    s = np.concatenate([[0], np.cumsum(np.einsum("ij,ij->i", F[a:b], F[a + lag:b + lag]))])
    i = np.arange(max(lo, a + back), min(hi, b - ahead))
    return i, (s[i + ahead - a] - s[i - back - a]) / (back + ahead) / F.shape[1]


def _fine(x, p, q, w=1600, reach=720):
    """Shift q by up to 15 ms so that the waves of both places run together."""
    a = x[max(0, p - w):p + w].mean(1)
    if len(a) < 2 * w or q - w - reach < 0 or q + w + reach > len(x):
        return q
    b = x[q - w - reach:q + w + reach].mean(1)
    c = oaconvolve(b, a[::-1], mode="valid")
    e = np.sqrt(np.convolve(b ** 2, np.ones(len(a)), mode="valid")) + 1e-6
    return q + int(np.argmax(c / e)) - reach


def fit(x, N, tail=None):
    """Make a piece N samples long: [(where, from, length, fade in, fade out)]. It jumps back where it sounds alike, so nobody hears it.
    tail (seconds of black after the picture) is given for the last music of a film: then its own last chord falls on the end of the picture."""
    F, onset = _look(x)
    T_ = len(F)
    big = np.percentile(onset, 97)
    first = int(np.argmax(onset > 0.3 * big))
    lead = max(0, first * HOP - 480) if first < 100 else 0
    hits = np.nonzero(onset[:max(1, T_ - 25)] > 0.42 * big)[0]                           # (where a file is cut off looks like an attack, too)
    end = int(hits[-1]) if len(hits) else T_ - 1                                        # the last chord
    ring = (len(x) - end * HOP) / SR
    X = int(0.05 * SR)                                                                  # length of a seam
    total = len(x) - lead
    usable = end - 60
    # the best place to jump back
    loop = None
    if N > total - (0 if tail is not None else int(1.0 * SR)) and usable > 500:
        for L in range(int(0.42 * usable), usable - 60, 1):
            r = _match(F, L, 60, usable - L)
            if r is not None and len(r[0]):
                k = int(np.argmax(r[1]))
                v = r[1][k] + 0.10 * L / usable
                if loop is None or v > loop[0]:
                    loop = (v, int(r[0][k]), L)
        if loop:
            a = _fine(x, (loop[1] + loop[2]) * HOP, loop[1] * HOP)
            loop = (a, (loop[1] + loop[2]) * HOP)                                       # from the second place back to the first
    way, pos, dst = [], lead, 0
    while dst < N:                                                                      # the way through the piece without an ending
        stop = loop[1] if loop and pos < loop[1] else len(x)
        n = min(stop - pos, N - dst)
        way.append([dst, pos, n])
        dst, pos = dst + n, pos + n
        if dst < N:
            pos = loop[0] if loop else lead
    if tail is not None and ring < 6 and N > 3 * SR:                                     # and now the ending
        h0 = N - int((tail + 0.75) * SR)                                                # its last chord may fall anywhere in the last 0.7 s of the picture
        best = None
        for h in range(h0, N - int((tail + 0.05) * SR) + 1, HOP):
            for d, p, n in way:
                lo, hi = max(d, h - 14 * SR, 2 * SR), min(d + n, h - int(0.9 * SR))
                if hi - lo < HOP:
                    continue
                gap = (end * HOP - h) - (p - d)                                         # from here to the place we must be at
                g = int(round(gap / HOP))
                if abs(g) < 3:
                    best = (9, None, None, None)
                    break
                i0, i1 = (p + lo - d) // HOP, (p + hi - d) // HOP
                r = _match(F, g, i0, i1) if g > 0 else _match(F, -g, i0 + g, i1 + g)
                if r is None or not len(r[0]):
                    continue
                k = int(np.argmax(r[1]))
                at = (int(r[0][k]) if g > 0 else int(r[0][k]) - g) * HOP                # position in the piece where we leave
                if best is None or r[1][k] > best[0]:
                    best = (float(r[1][k]), d + at - p, at, at + g * HOP)
            if best and best[0] == 9:
                break
        if best and best[1] is not None:
            j, p, q = best[1], best[2], _fine(x, best[2], best[3])
            way = [[d, s, min(n, j - d)] for d, s, n in way if d < j] + [[j, q, min(len(x) - q, N - j)]]
    out = []
    for k, (d, s, n) in enumerate(way):
        a = X if k and s >= X // 2 and d >= X // 2 else 0
        b = X if k < len(way) - 1 and s + n + X // 2 <= len(x) else 0
        out.append((d - (X // 2 if a else 0), s - (X // 2 if a else 0), n + (X // 2 if a else 0) + (X // 2 if b else 0), a, b))
    return out


def report(m, png=None):
    """A picture of the mix (shots, cues, loudness per bus) and how clearly each spoken line stands out."""
    from PIL import Image, ImageDraw, ImageFont
    W, row = 2000, 92
    names = ("voice", "fx", "music")
    im = Image.new("RGB", (W, 60 + row * 4), (18, 20, 26))
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 12) if pathlib.Path("C:/Windows/Fonts/arial.ttf").exists() else None
    x = lambda t: int(t / m.seconds * (W - 1))
    for s in m.shots["shots"]:
        d.line([(x(s["time"]), 0), (x(s["time"]), im.height)], fill=(90, 90, 110))
        d.text((x(s["time"]) + 3, 1), s["name"], fill=(200, 200, 220), font=font)
    for i, c in enumerate(m.cues):
        d.text((x(c["t"]) + 1, 16 + 13 * (i % 3)), c["name"], fill=(255, 190, 90), font=font)
        d.line([(x(c["t"]), 56), (x(c["t"]), im.height)], fill=(70, 55, 35))
    pts = np.linspace(0, m.n - 1, W).astype(int)
    rows = np.zeros((4, W))
    for i in range(0, m.n, BLOCK):
        j = min(m.n, i + BLOCK)
        k = (pts >= i) & (pts < j)
        if not k.any():
            continue
        g = np.interp(np.arange(i, j), np.arange(len(m.ducks[0])) * 480, m.ducks[0])[:, None]
        for r, a in enumerate((m.track(("voice",), i, j), m.track(("fx", "foot"), i, j), m.track(("music",), i, j) * g, m.out[i:j])):
            rows[r, k] = envelope(a, 0.012)[pts[k] - i]
    for r, col in enumerate(((120, 220, 160), (110, 180, 255), (230, 140, 220), (240, 240, 240))):
        y0 = 60 + row * (r + 1) - 4
        for i, v in enumerate(np.clip((20 * np.log10(rows[r] + 1e-6) + 48) / 48, 0, 1) * (row - 10)):
            if v > 0:
                d.line([(i, y0), (i, y0 - int(v))], fill=col)
        d.text((4, y0 - row + 8), (*names, "MIX")[r], fill=col, font=font)
    out = pathlib.Path(png or m.work / "sound.png")
    im.save(out)
    for t0, t1, tag, s, _ in m.lines()[:200]:
        print(f"[mix]   {tag:10s} {t0:6.2f}-{t1:5.2f}  {s:+5.1f} dB over everything else" + ("   <- hard to hear" if s < 0 else ""))
    print(f"[mix] {out}")


_HALF = np.array([-0.0042, 0.0143, -0.0369, 0.0862, -0.1965, 0.6312, 0.6312, -0.1965, 0.0862, -0.0369, 0.0143, -0.0042])  # finds what lies halfway between two samples


def limit(x, ceiling=-1.2, look=0.004, release=0.09, true=False):
    """Catches peaks a moment before they happen, so nothing ever distorts. true: also the peaks between the samples."""
    c = float(db(ceiling - (0.30 if true else 0)))
    k = int(look * SR)
    n = -(-len(x) // k)
    step = 2500 * k
    block = []
    for i in range(0, len(x), step):                                      # in stretches, so long films need no more memory
        p = x[i:i + step]
        top = np.abs(p).max(1)
        if true:
            q = x[max(0, i - 6):i + step + 6]
            for ch in range(2):
                y = np.abs(np.convolve(q[:, ch], _HALF, mode="same"))[i - max(0, i - 6):][:len(p)]
                top = np.maximum(top, y)
        block.append(np.minimum.reduceat(np.minimum(1.0, c / np.maximum(top, 1e-9)), np.arange(0, len(p), k)))
    block = np.concatenate(block)
    ahead = np.minimum(block, np.minimum(np.append(block[1:], 1.0), np.insert(block[:-1], 0, 1.0)))
    g, a = np.empty(n), 1.0
    r = 1 - np.exp(-look / release)
    for i, v in enumerate(ahead):
        a = v if v < a else a + (v - a) * r
        g[i] = a
    limit.most = float(20 * np.log10(g.min() + 1e-9))
    out = np.empty(x.shape, x.dtype)
    for i in range(0, len(x), step):
        s = np.interp(np.arange(i, min(len(x), i + step)), (np.arange(n) + 0.5) * k, g)
        out[i:i + step] = np.clip(x[i:i + step] * s[:, None], -c, c)
    return out


_K = np.array([[1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],  # the ear's own filter (ITU-R BS.1770)
               [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621]])


def lufs(x):
    """Loudness of a whole piece, the way television and Facebook measure it."""
    k = SR // 10
    p, zi = [], np.zeros((2, 2, 2))
    x = np.asarray(x, np.float32)
    if len(x) < 4 * k:
        x = np.vstack([x, np.zeros((4 * k - len(x), 2), np.float32)])
    for i in range(0, len(x) // k * k, 300 * k):
        y, zi = sosfilt(_K, x[i:min(i + 300 * k, len(x) // k * k)], axis=0, zi=zi)
        p.append((y ** 2).reshape(-1, k, 2).mean(1).sum(1))
    p = np.concatenate(p)
    b = (p[:-3] + p[1:-2] + p[2:-1] + p[3:]) / 4
    b = b[b > 10 ** ((-70 + 0.691) / 10)]
    if not len(b):
        return -np.inf
    b = b[b > b.mean() * 0.1]
    return float(-0.691 + 10 * np.log10(b.mean()))


def measure(path):
    t = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
    t = t[t.rindex("Summary:"):]
    return float(re.search(r"I:\s*(-?[\d.]+|-?inf|nan) LUFS", t).group(1)), float(re.search(r"Peak:\s*(-?[\d.]+|-?inf|nan) dBFS", t).group(1))


def run(folder, work="work", credits=True):
    """Mix a film: its own sound.py if there is one, else everything by itself."""
    spend = eleven.SPEND
    eleven.SPEND = spend and credits
    try:
        m = Mix(folder, work)
        f = m.dir / "sound.py"
        if f.exists():
            spec = importlib.util.spec_from_file_location("film_sound", f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.sound(m)
        else:
            m.auto()
        m.save()
        if m.modern:
            m.summary()
    finally:
        eleven.SPEND = spend
    return m


if __name__ == "__main__":
    import argparse
    A = argparse.ArgumentParser(description="Mix the sound of a film.")
    A.add_argument("film", help="its folder, for example films/my_film")
    A.add_argument("--work", default="work", help="the folder inside it with cues.json, shots.json and scenes.json")
    A.add_argument("--no-credits", action="store_true", help="use only what is in cache/, our own band plays the rest")
    A.add_argument("--check", action="store_true", help="draw the mix and list how clearly every line is heard")
    a = A.parse_args()
    if not (pathlib.Path(a.film) / a.work / "shots.json").exists():
        sys.exit(f"[mix] {a.film}/{a.work} has no shots.json yet: studio preview {pathlib.Path(a.film).name} makes it")
    mixed = run(a.film, a.work, not a.no_credits)
    if a.check:
        report(mixed)
