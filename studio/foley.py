"""The sound of everything: steps, hits, cartoon accents, effects, places and moods of music.

    FOLEY["boing"](weight=1.0, seed=0)          one sound, made from numbers (samples or samples x 2, 48 kHz)
    sound("explosion", weight=2, seed=3)        the same, but a real recording where the library has one
    step(weight=1, seed=0, surface="snow", style="walk")
    ambience("forest")                          an endless stereo bed (repeat it as often as you like)
    score("playful", 42.0)                      music without the internet; MOODS also holds the wish for ElevenLabs
    VOICE_SOUNDS["giggle"]                      (text for ElevenLabs, usual seconds) for films without words

weight is how tall somebody is (0.3 a bug, 1 a child, 5 a mammoth): big things sound lower, longer and louder.
seed changes the details, so ten steps in a row are ten different steps. mix.py decides how loud everything is:
LEVEL[name] = (gain in dB, bus, room), 0 dB being a clear sound in the foreground.
"""
import sys

import numpy as np

from . import eleven
from . import synth as sy
from .synth import SR, T, band, bell, grains, hit, hz, line, loop_curve, loop_noise, mix, modes, noise, osc, ramp, stereo, tail, throat, warm, wrap

FOLEY, LEVEL = {}, {}
TAU = sy.TAU


def K(w):
    """Pitch by size: a small thing sounds higher."""
    return float(np.clip(w, 0.15, 8)) ** -0.33


def L(w):
    """Length by size: a big thing rings longer."""
    return float(np.clip(w, 0.15, 8)) ** 0.28


def named(name, gain=-6.0, bus="fx", room=0.18):
    def reg(fn):
        FOLEY[name], LEVEL[name] = fn, (gain, bus, room)
        return fn
    return reg


def _rng(seed):
    return np.random.default_rng(1000 + int(seed))


def _wob(seed, amount=0.06):
    """A small difference in pitch from one time to the next."""
    return float(2 ** (_rng(seed).uniform(-1, 1) * amount))


# ================================================================ steps

SURFACES = ("grass", "snow", "street", "metal", "wood", "sand", "stone", "water", "carpet", "leaves", "mud", "ice")
SURFACE_LIKE = dict(road="street", asphalt="street", concrete="street", pavement="street", city="street", rock="stone", cave="stone", gravel="stone", tile="stone", floor="wood", room="wood", home="wood", house="wood", lab="metal", ship="metal", spaceship="metal",
                    beach="sand", desert="sand", garden="grass", meadow="grass", forest="leaves", jungle="leaves", soil="mud", dirt="mud", space="stone", planet="sand", puddle="water", sea="water", rug="carpet", bed="carpet", crystal="ice", glass="ice")
STYLE = dict(walk=(0, 1.0, 1.0), run=(3, 0.8, 1.08), sneak=(-6, 0.9, 1.05), march=(3, 1.0, 0.95), skip=(1, 0.85, 1.1), tired=(-1, 1.35, 0.94), sad=(-3, 1.25, 0.94), strut=(1, 0.95, 1.0), waddle=(-1, 0.95, 1.06), limp=(0, 1.1, 0.97), crawl=(-5, 1.3, 1.1), hop=(2, 0.9, 1.0),
             turn=(-6, 0.9, 1.05), step=(0, 1.0, 1.0), heavy=(2, 1.1, 0.92), dance=(1, 0.9, 1.04), shuffle=(-3, 1.3, 1.0), stumble=(1, 1.15, 0.97))


def surface(name):
    name = (name or "grass").lower()
    return name if name in SURFACES else SURFACE_LIKE.get(name, "grass")


def _step(w, seed, surf):
    r, k, lg = _rng(seed), K(w) * _wob(seed, 0.09), L(w)
    sec = 0.30 * lg
    t = T(sec)
    foot = lambda f, d: np.sin(osc(f * k * (1 + 0.7 * np.exp(-t * 45)))) * hit(t, 0.002, d / lg)
    air = lambda lo, hi, d, a=0.002: band(noise(sec, seed), lo * k ** 0.5, min(hi * k ** 0.5, 18000)) * hit(t, a, d / lg)
    crowd = lambda u: np.exp(-((u - 0.22) / 0.20) ** 2) + 0.35 * np.exp(-((u - 0.55) / 0.14) ** 2)
    if surf == "grass":
        return 0.75 * foot(92, 30) + air(1800, 8500, 26, 0.012) * 0.16 + grains(sec, 16, 2200, 9000, (150, 500), seed, crowd) * 0.30
    if surf == "leaves":
        return 0.6 * foot(88, 30) + grains(sec, 46, 1500, 8000, (180, 700), seed, crowd) * 0.75 + air(900, 5000, 20, 0.02) * 0.10
    if surf == "snow":
        return 0.45 * foot(80, 26) + grains(sec, 90, 700, 6500, (250, 900), seed, crowd) * 0.8 + air(500, 3000, 18, 0.03) * 0.10
    if surf == "sand":
        return 0.5 * foot(78, 26) + air(500, 4200, 15, 0.03) * 0.35 + grains(sec, 60, 1200, 7000, (300, 900), seed, crowd) * 0.35
    if surf == "mud":
        return 0.7 * foot(85, 24) + _fit(sy.gloop(150 * k * _wob(seed), 0.13), len(t), 0.03) * 0.8 + air(300, 2200, 20, 0.01) * 0.3
    if surf == "water":
        return 0.35 * foot(95, 30) + air(700, 7500, 13, 0.006) * 0.42 + sum(_fit(sy.gloop(f * k, d), len(t), a) * 0.42 for f, d, a in ((330 * r.uniform(0.8, 1.2), 0.07, 0.03), (560 * r.uniform(0.8, 1.2), 0.05, 0.10), (820 * r.uniform(0.8, 1.2), 0.04, 0.16)))
    if surf == "metal":
        ring = modes(np.array([212, 487, 893, 1490, 2310]) * k * _wob(seed, 0.05), (16, 15, 20, 26, 34), (0.8, 0.55, 0.40, 0.20, 0.10), sec, 0.0008, seed)
        return 0.6 * foot(105, 30) + 0.42 * ring + air(1500, 6000, 90) * 0.35
    if surf == "wood":
        ring = modes(np.array([128, 236, 402, 655, 1080]) * k * _wob(seed, 0.07), (26, 30, 38, 52, 80), (1.0, 0.7, 0.45, 0.28, 0.16), sec, 0.0008, seed)
        return 0.65 * ring + 0.4 * foot(98, 30) + air(1200, 5000, 120) * 0.35
    if surf == "stone":
        return 0.5 * foot(125, 40) + modes(np.array([640, 1430, 2380]) * k * _wob(seed, 0.08), (75, 95, 120), (0.45, 0.30, 0.18), sec, 0.0006, seed) + air(900, 7000, 70) * 0.40 + grains(sec, 6, 1500, 8000, (300, 900), seed, crowd) * 0.25
    if surf == "ice":
        return 0.45 * foot(120, 36) + modes(np.array([1180, 2650, 4100]) * k, (45, 60, 80), (0.40, 0.25, 0.12), sec, 0.0006, seed) + grains(sec, 14, 2500, 10000, (300, 900), seed, crowd) * 0.35
    if surf == "carpet":
        return 0.9 * foot(82, 28) + air(150, 1300, 30, 0.006) * 0.35
    heel = modes(np.array([190, 365, 720]) * k * _wob(seed, 0.07), (48, 60, 85), (0.9, 0.5, 0.25), sec, 0.0008, seed)       # street
    return 0.6 * heel + 0.35 * foot(110, 36) + air(700, 4800, 55) * 0.42 + _fit(band(noise(0.09, seed + 7), 1500, 6000) * np.sin(np.pi * T(0.09) / 0.09) ** 2, len(t), 0.06) * 0.10


def _fit(a, n, at=0.0):
    """A sound inside a silence of n samples, beginning `at` seconds in."""
    out = np.zeros(n)
    i = int(at * SR)
    k = max(0, min(len(a), n - i))
    out[i:i + k] = a[:k]
    return out


@named("step", -13, "foot", 0.10)
def step(weight=1.0, seed=0, surface=None, style="walk", **kw):
    surf = globals()["surface"](surface)
    gain, length, tone = STYLE.get(style, STYLE["walk"])
    w = float(weight)
    a = _step(w, seed, surf)
    if style in ("tired", "sad", "limp"):                                  # feet that hardly leave the ground
        n = int(0.20 * SR)
        a = mix((0, 1.0, stereo(a)), (0.02, 0.22, stereo(band(noise(0.20, seed + 5), 600, 3800) * np.sin(np.pi * np.arange(n) / n) ** 1.5))).mean(1)
    if style == "sneak":
        a = band(a, hi=2600) + 0.0
    if w > 2.2:                                                           # a giant: the ground answers
        b = sy.thump(1.0, 7 + 10 * (int(seed) % 5))[:int(SR * 0.85)]
        a = np.concatenate([a, np.zeros(max(0, len(b) - len(a)))])
        a[:len(b)] += b * min(1.0, (w - 2.0) / 2.0) * 1.5
    return a


# ================================================================ what bodies do

@named("clap", -9, room=0.25)
def clap(w=1, s=0, **k):
    t, c, r = T(0.16), K(w) * _wob(s, 0.10), _rng(s)
    e = sum(np.where(t > d, np.exp(-(t - d) * 260), 0) * g for d, g in ((0, 0.5), (0.006, 0.7), (0.011 + r.uniform(0, .004), 1.0))) + np.where(t > 0.012, np.exp(-(t - 0.012) * 34), 0) * 0.35
    return (band(noise(0.16, s), 800 * c, 3600 * c) + 0.5 * band(noise(0.16, s + 1), 1800 * c, 7000)) * e


@named("jump", -11)
def jump(w=1, s=0, **k):
    sec = 0.26 * L(w)
    t, c = T(sec), K(w) * _wob(s)
    spring = np.sin(osc(line(t, (0, 210 * c), (sec, 560 * c)))) * hit(t, 0.012, 9) * tail(t, sec, 0.05)
    return 0.55 * spring + 0.8 * sy.whoosh(sec, 420 * c, 2300 * c, 0.45, 0.7, s + 6)[:len(t)]


@named("land", -7)
def land(w=1, s=0, surface=None, **k):
    sec = 0.36 * L(w)
    t, c = T(sec), K(w) * _wob(s)
    body = np.sin(osc(62 * c * (1 + 1.1 * np.exp(-t * 34)))) * hit(t, 0.002, 13 / L(w))
    puff = band(noise(sec, s), 260 * c, 2600) * hit(t, 0.004, 20 / L(w))
    a = warm(1.1 * body, 1.4) + 0.34 * puff + 0.5 * _fit(_step(w, s, globals()["surface"](surface)), len(t))
    return a if w < 2.2 else mix(stereo(a), stereo(sy.thump(1.0, 17 + s % 3) * 0.9)).mean(1)


@named("whoosh", -12)
def whoosh(w=1, s=0, seconds=None, length=None, **k):
    if (length or 0) > 1.2:                                               # somebody flies: the air rushes for as long as that takes
        sec = float(min(length, 40))
        t = T(sec)
        gust = 0.72 + 0.28 * loop_curve(sec, -1, 1, 0.45, s)
        a = [band(noise(sec, s + q), 330 * K(w), 1500 * K(w)) * gust + 0.45 * band(noise(sec, s + q + 2), 1500 * K(w), 4200) * gust ** 3 for q in (0, 1)]
        return np.stack(a, -1) * line(t, (0, 0), (min(0.5, sec / 3), 1), (sec - min(0.6, sec / 3), 0.8), (sec, 0))[:, None]
    sec = float(np.clip(length or seconds or 0.34 * L(w), 0.18, 1.6))
    return stereo(sy.whoosh(sec, 320 * K(w), 2500 * K(w) * _wob(s, .2), 0.52, 0.7, s + 6), _rng(s).uniform(-0.25, 0.25), 0.4)


@named("buzz", -15)
def buzz(w=0.4, s=0, seconds=None, length=None, **k):
    sec = float(np.clip(length or seconds or 0.9, 0.2, 40))
    t, c = T(sec), K(w) * _wob(s, 0.06)
    f = 128 * c * (1 + 0.07 * loop_curve(sec, -1, 1, 0.35, s) + 0.015 * np.sin(TAU * 11 * t))
    ph = osc(f)
    wing = sum(np.sin(q * ph + 0.6 * q) / q ** 1.15 for q in range(1, 15)) * (0.70 + 0.30 * np.sin(ph / 2)) * (0.75 + 0.25 * loop_curve(sec, -1, 1, 0.25, s + 1))
    y = band(wing, 150, 2600) + 0.12 * band(noise(sec, s), 900, 3200) * (0.5 + 0.5 * np.sin(ph))
    return stereo(y * line(t, (0, 0), (min(0.12, sec / 4), 1), (sec - min(0.16, sec / 4), 0.9), (sec, 0)))


@named("slip", -6)
def slip(w=1, s=0, **k):
    c = K(w) * _wob(s)
    return mix((0, 0.9, sy.whistle(620 * c, 2300 * c, 0.24, 0, 0, 0.8)), (0.0, 0.35, squeak(w * 0.8, s)), (0.10, 0.5, sy.whistle(2300 * c, 980 * c, 0.30, 11, 0.03)))


@named("thud", -3, room=0.22)
def thud(w=1, s=0, **k):
    sec = 0.55 * L(w)
    t, c = T(sec), K(w) * _wob(s)
    one = lambda f, d: np.sin(osc(f * c * (1 + 0.9 * np.exp(-t * 28)))) * hit(t, 0.002, d / L(w))
    a = warm(1.2 * one(54, 9) + 0.5 * one(120, 20), 1.6) + 0.30 * band(noise(sec, s), 180, 1700) * hit(t, 0.002, 24)
    return a + 0.55 * _fit(warm(one(74, 15), 1.4) + 0.3 * band(noise(sec, s + 1), 250, 2400) * hit(t, 0.002, 30), len(t), 0.075 * L(w))


@named("sneeze", -4)
def sneeze(w=1, s=0, **k):
    c, z = K(w), 1 / K(w)
    ah = throat([(0, 230 * c), (0.22, 340 * c)], 0.24, [(0, "a")], 0.5, 0, z, s) * line(T(0.24), (0, 0.2), (0.22, 0.8))
    t = T(0.5)
    choo = band(noise(0.5, s), 1100 * c ** .5, 8500) * hit(t, 0.004, 13) * 0.55 + throat([(0, 420 * c), (0.18, 210 * c)], 0.5, [(0, "u")], 0.6, 0.2, z, s + 1) * hit(t, 0.005, 9)
    return mix((0, 0.5, ah), (0.27, 1.0, choo))


@named("stomp", -4, room=0.22)
def stomp(w=1, s=0, surface=None, **k):
    return mix((0, 0.8, sy.thump(min(1.0, 0.45 + 0.2 * w), 7 + s % 7)[:int(SR * 0.45 * L(w))] * tail(T(0.45 * L(w)), 0.45 * L(w), 0.1)[:int(SR * 0.45 * L(w))]), (0, 0.8, _step(w, s, globals()["surface"](surface))))


@named("pick", -13)
def pick(w=1, s=0, **k):
    c = K(w) * _wob(s)
    return mix((0, 0.5, grains(0.10, 8, 2500, 9000, (200, 600), s)), (0.05, 0.9, sy.play("marimba", 84 + round(12 * np.log2(c)), 0.2) * 0.8), (0.11, 0.7, sy.play("marimba", 89 + round(12 * np.log2(c)), 0.2) * 0.8))


@named("bite", -7)
def bite(w=1, s=0, **k):
    c, r = K(w) * _wob(s), _rng(s)
    jaw = modes((330 * c, 620 * c, 1350 * c), (70, 80, 120), (0.9, 0.5, 0.25), 0.2)
    return mix((0, 0.9, grains(0.16, int(r.integers(12, 20)), 900 * c, 7500, (250, 900), s, lambda u: np.exp(-u * 3.2))), (0.0, 0.5, jaw), (0.055, 0.45, grains(0.12, 9, 1300 * c, 9000, (300, 900), s + 1)))


@named("gulp", -5)
def gulp(w=1, s=0, **k):
    c = K(w) * _wob(s)
    t = T(0.13)
    down = np.sin(osc(line(t, (0, 420 * c), (0.13, 150 * c)))) * np.sin(np.pi * t / 0.13) ** 0.6
    return mix((0, 0.9, down * 0.8), (0.11, 1.0, sy.gloop(190 * c, 0.15)), (0.0, 0.25, band(noise(0.2, s), 300, 1400) * hit(T(0.2), 0.02, 18)))


@named("kick", -3)
def kick(w=1, s=0, **k):
    t, c = T(0.28), K(w) * _wob(s)
    return warm(1.3 * np.sin(osc(62 * c + 120 * c * np.exp(-t * 45))) * hit(t, 0.001, 17), 1.6) + band(noise(0.28, s), 900, 5200) * hit(t, 0.0006, 85) * 0.75


@named("knock", -6, room=0.2)
def knock(w=1, s=0, **k):
    c = K(w) ** 0.6 * _wob(s)
    return modes((176 * c, 338 * c, 525 * c, 811 * c, 1290 * c), (34, 40, 52, 70, 100), (1, 0.8, 0.5, 0.3, 0.2), 0.25, 0.0008, s) + band(noise(0.25, s), 1200, 5000) * hit(T(0.25), 0.0006, 170) * 0.5


@named("gasp", -8)
def gasp(w=1, s=0, **k):
    c, sec = K(w), 0.38
    t = T(sec)
    e = line(t, (0, 0), (0.05, 0.55), (0.27, 1.0), (0.32, 0.12), (sec, 0))
    air = sum(band(noise(sec, s), f * 0.85, f * 1.2) * g * line(t, (0, a), (sec, b)) for f, g, a, b in ((900 * c, 1.0, 1, 0.5), (1700 * c, 0.8, 0.6, 1), (3000 * c, 0.5, 0.3, 1)))
    return (air + 0.5 * throat([(0, 330 * c), (sec, 520 * c)], sec, [(0, "a")], 0.8, 0, 1 / c, s)) * e


@named("yawn", -7)
def yawn(w=1, s=0, **k):
    c, sec = K(w), 1.5
    y = throat([(0, 230 * c), (0.5, 330 * c), (1.1, 260 * c), (sec, 150 * c)], sec, [(0, "o"), (0.45, "a"), (0.95, "a"), (sec, "u")], 0.35, 0, 1 / c, s)
    return y * line(T(sec), (0, 0.1), (0.35, 0.9), (0.9, 1), (sec, 0))


@named("sigh", -9)
def sigh(w=1, s=0, **k):
    c, sec = K(w), 0.95
    t = T(sec)
    air = band(noise(sec, s), 420 * c, 2600 * c) * line(t, (0, 0), (0.08, 1), (0.35, 0.6), (sec, 0))
    return 0.5 * air + 0.7 * throat([(0, 310 * c), (0.2, 270 * c), (sec, 170 * c)], sec, [(0, "a"), (sec, "o")], 0.9, 0, 1 / c, s) * line(t, (0, 0), (0.1, 1), (sec, 0))


@named("roar", 0, room=0.35)
def roar(w=2, s=0, **k):
    w = max(w, 0.6)
    c, sec = K(w), 1.35 * L(w) ** 0.7
    y = throat([(0, 120 * c), (0.25, 210 * c), (0.7 * sec, 175 * c), (sec, 85 * c)], sec, [(0, "o"), (0.3, "a"), (0.75 * sec, "ae"), (sec, "o")], 0.5, 0.95, 1.25 / c, s, 0.02)
    y = y / (y.std() + 1e-9) * 0.35
    return warm(y, 2.0) * line(T(sec), (0, 0), (0.12, 0.8), (0.3, 1), (0.75 * sec, 0.85), (sec, 0))


@named("engine", -13)
def engine(w=1.5, s=0, seconds=None, length=None, **k):
    sec = float(np.clip(length or seconds or 2.0, 0.6, 30))
    t, c = T(sec), K(max(w, 0.8))
    f = 46 * c * line(t, (0, 0.6), (min(0.5, sec / 3), 1.35), (sec - min(0.5, sec / 3), 1.25), (sec, 0.7)) * (1 + 0.03 * np.sin(TAU * 0.7 * t))
    ph = osc(f)
    y = sum(np.sin(q * ph + q) / q ** 0.8 for q in range(1, 22)) * (0.75 + 0.25 * np.sin(ph / 2))
    y = band(y, 60, 900) + 0.35 * band(noise(sec, s), 300, 2200) * (0.6 + 0.4 * np.sin(ph))
    return y * line(t, (0, 0), (0.12, 1), (sec - 0.25, 1), (sec, 0))


@named("honk", -5, room=0.25)
def honk(w=1.5, s=0, **k):
    c = K(max(w, 0.8))
    def beep(sec):
        t = T(sec)
        y = sum(sum(np.sin(TAU * f * c * q * t) / q for q in range(1, 14, 2) if f * c * q < 7000) for f in (392, 494))
        return band(y, 250, 3200) * ramp(t, 0.012) * tail(t, sec, 0.03) * 0.4
    return mix((0, 1, beep(0.12)), (0.17, 1, beep(0.30)))


@named("sit", -13)
def sit(w=1, s=0, **k):
    t, c = T(0.32), K(w) * _wob(s)
    return 0.9 * np.sin(osc(78 * c * (1 + 0.6 * np.exp(-t * 30)))) * hit(t, 0.004, 17) + 0.4 * band(noise(0.32, s), 180, 1500) * hit(t, 0.012, 16)


# ================================================================ cartoon accents

@named("boing", -6)
def boing(w=1, s=0, **k):
    return sy.boing(0.75 * L(w), 150 * K(w) * _wob(s), 10.5 * _wob(s + 1, 0.15))


@named("pop", -5)
def pop(w=1, s=0, **k):
    return sy.pop(1 / (K(w) * _wob(s, 0.12)))


@named("squeak", -9)
def squeak(w=1, s=0, **k):
    c, sec = K(w) * _wob(s, 0.12), 0.17
    t = T(sec)
    ph = osc(line(t, (0, 1050 * c), (0.06, 1750 * c), (sec, 1300 * c)) * (1 + 0.02 * np.sin(TAU * 60 * t)))
    return band(np.sin(ph) + 0.4 * np.sin(2 * ph) + 0.2 * np.sin(3 * ph), 700, 7000) * ramp(t, 0.012) * tail(t, sec, 0.04) * 0.5


@named("slide_whistle_up", -7)
def slide_up(w=1, s=0, seconds=None, **k):
    c = K(w) * _wob(s)
    return sy.whistle(420 * c, 1650 * c, float(np.clip(seconds or 0.55, 0.2, 2)), 7, 0.012, 1.2)


@named("slide_whistle_down", -7)
def slide_down(w=1, s=0, seconds=None, **k):
    c = K(w) * _wob(s)
    return sy.whistle(1650 * c, 380 * c, float(np.clip(seconds or 0.65, 0.2, 2)), 7, 0.014, 0.9)


@named("honk_nose", -6)
def honk_nose(w=1, s=0, **k):
    def one(sec, f):
        t = T(sec)
        ph = osc(line(t, (0, f * 1.05), (0.04, f), (sec, f * 0.93)))
        y = sum(np.sin(q * ph) * np.exp(-((q * f - 950) / 700) ** 2) for q in range(1, 20)) + 0.3 * np.sin(ph)
        return y * ramp(t, 0.008) * tail(t, sec, 0.02) * 0.5
    c = K(w) * _wob(s)
    return mix((0, 0.9, one(0.10, 315 * c)), (0.14, 1.0, one(0.17, 262 * c)))


@named("splat", -4)
def splat(w=1, s=0, **k):
    t, c = T(0.45), K(w) * _wob(s)
    wet = band(noise(0.45, s), 250, 3800) * hit(t, 0.002, 19) + band(noise(0.45, s + 1), 900, 7000) * hit(t, 0.001, 48) * 0.6
    drops = [(0.05 + 0.055 * i, 0.5 * 0.8 ** i, sy.gloop(_rng(s + i).uniform(180, 520) * c, 0.08)) for i in range(5)]
    return mix((0, 0.8, wet), (0, 0.9, np.sin(osc(75 * c * (1 + 1.2 * np.exp(-t * 40)))) * hit(t, 0.002, 18)), *drops)


@named("tick", -12)
def tick(w=1, s=0, **k):
    return sy.tick(1900 * K(w) * _wob(s, 0.12))


@named("ding", -8, room=0.3)
def ding(w=1, s=0, **k):
    return bell(hz("C7") * K(w) * _wob(s, 0.02), 1.2)


@named("record_scratch", -3, room=0.05)
def record_scratch(w=1, s=0, **k):
    sec = 0.62
    t = T(sec)
    speed = line(t, (0, 1), (0.05, 3.2), (0.13, 0.1), (0.15, -2.6), (0.27, -0.2), (0.30, 2.8), (0.40, 0.4), (sec, 0))
    n = int(SR * 1.5)
    groove = band(noise(1.5, 4 + s), 300, 5200) * (0.6 + 0.4 * np.sin(TAU * 31 * np.arange(n) / SR)) + 0.6 * np.sign(np.sin(TAU * 233 * np.arange(n) / SR)) * 0.5
    x = np.cumsum(speed) + n / 3
    y = np.interp(x % (n - 1), np.arange(n), groove) * np.clip(np.abs(speed), 0, 1.4)
    return band(y, 350, 6500) * tail(t, sec, 0.12) * 0.6


@named("drum_roll", -5)
def drum_roll(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 1.5, 0.5, 6))
    return mix((0, 1, sy.drumroll(sec, 13 + s)), (sec, 0.9, sy.drum("crash", s) * 0.8), (sec, 1.0, sy.drum("kick")))


@named("rimshot", -4)
def rimshot(w=1, s=0, **k):
    return mix((0, 0.95, sy.drum("snare", s)), (0, 0.5, sy.drum("tom")), (0.17, 1.0, sy.drum("tom", s)), (0.36, 0.7, sy.drum("crash", s)), (0.36, 0.8, sy.drum("kick")), (0.36, 0.5, sy.drum("snare", s + 1)))


@named("trombone_fail", -3, room=0.25)
def trombone_fail(w=1, s=0, **k):
    def note(m, sec, bend=0.0, vib=0.0):
        t = T(sec)
        f = sy.midi(m) * 2 ** ((bend * np.clip(t / sec, 0, 1) ** 2 - 0.25 * np.exp(-t * 30)) / 12) * (1 + vib * np.sin(TAU * 5.5 * t) * ramp(t, 0.2))
        ph = osc(f)
        wah = 0.35 + 0.65 * np.sin(np.pi * np.clip(t / min(sec, 0.45), 0, 1)) ** 0.8
        y = sum(np.sin(q * ph) / q ** (0.4 + 1.3 * (1 - wah)) for q in range(1, 18) if q * sy.midi(m) < 6000)
        return band(warm(y * 0.4, 1.4), 120, 2600) * ramp(t, 0.03) * tail(t, sec, 0.06) * 0.6
    return mix((0, 1, note(58, 0.34)), (0.38, 1, note(57, 0.34)), (0.76, 1, note(56, 0.34)), (1.14, 1.1, note(55, 1.15, -1.2, 0.022)))


@named("bonk", -2, room=0.22)
def bonk(w=1, s=0, **k):
    t, c = T(0.34), K(w) * _wob(s, 0.1)
    drop = 1 + 0.35 * np.exp(-t * 60)
    y = np.sin(osc(415 * c * drop)) * hit(t, 0.0008, 20) + 0.55 * np.sin(osc(980 * c * drop)) * hit(t, 0.0006, 38) + 0.2 * np.sin(osc(1870 * c * drop)) * hit(t, 0.0005, 65)
    return warm(y, 1.2) + band(noise(0.34, s), 900, 4500) * hit(t, 0.0005, 160) * 0.5


@named("stretch", -8)
def stretch(w=1, s=0, seconds=None, **k):
    sec, c = float(np.clip(seconds or 0.7, 0.3, 3)), K(w)
    return mix((0, 0.8, sy.creak(sec, 70 * c, 210 * c, (520, 1150, 2300), 11 + s)), (0, 0.35, sy.whistle(260 * c, 620 * c, sec, 13, 0.03, 1.4)))


@named("zip", -9)
def zip_(w=1, s=0, **k):
    sec, c = 0.20, K(w) * _wob(s)
    t = T(sec)
    return band(np.sign(np.sin(osc(line(t, (0, 90 * c), (sec, 420 * c))))) * 0.3 + noise(sec, s) * 0.25, 1200, 9000) * line(t, (0, 0.2), (sec * 0.8, 1), (sec, 0)) + 0.4 * sy.whoosh(sec, 700, 4200, 0.7, 0.6, s)[:len(t)]


@named("twinkle", -12, room=0.35)
def twinkle(w=1, s=0, **k):
    n = [("C7", "G7", "E7"), ("E7", "B7", "G7"), ("D7", "A7", "F#7")][s % 3]
    return mix(*[(0.07 * i, 0.6, stereo(bell(hz(x), 0.9), (-0.4, 0.4, 0)[i])) for i, x in enumerate(n)])


@named("suspense_hit", 0, room=0.4)
def suspense_hit(w=1, s=0, **k):
    return sy.impact()


# ================================================================ effects

@named("explosion", 0, room=0.4)
def explosion(w=1, s=0, size=None, **k):
    z = float(np.clip(size or w, 0.3, 4))
    sec = 1.9 * z ** 0.3
    t = T(sec)
    boom = np.sin(osc((30 + 95 * np.exp(-t * 13)) * z ** -0.25)) * hit(t, 0.002, 2.8)
    x = noise(sec, s)
    blast = sum(band(x, lo, hi) * hit(t, 0.002, d) * g for lo, hi, d, g in ((40, 240, 3.0, 1.3), (200, 900, 4.6, 0.8), (800, 3000, 8.0, 0.45), (2800, 9000, 15, 0.28)))
    bits = grains(sec, 34, 500, 5000, (60, 300), s, lambda u: np.exp(-((u - 0.35) / 0.25) ** 2)) * 0.45
    return mix(stereo(warm(0.75 * boom + 0.9 * blast, 2.0) * tail(t, sec, 0.4)), stereo(bits, 0, 0.8))


@named("puff", -8)
def puff(w=1, s=0, size=None, **k):
    z = float(size or w)
    sec, c = 0.42 * L(z), K(z) * _wob(s)
    t = T(sec)
    return band(noise(sec, s), 230 * c, 2300 * c) * hit(t, 0.006, 12 / L(z)) + 0.5 * np.sin(osc(105 * c * (1 + np.exp(-t * 40)))) * hit(t, 0.003, 22) + 0.15 * band(noise(sec, s + 1), 2500, 8000) * hit(t, 0.01, 18)


@named("dust", -16)
def dust(w=1, s=0, size=None, **k):
    t = T(0.30)
    return band(noise(0.30, s), 500 * K(size or w), 4200) * np.sin(np.pi * np.clip(t / 0.30, 0, 1)) ** 0.6 * np.exp(-t * 9)


@named("trail", -17)
def trail(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 0.8, 0.3, 12))
    t = T(sec)
    x = band(noise(sec, s), 500, 1900) + 0.6 * band(noise(sec, s + 1), 1900, 6000)
    return stereo(x * (0.7 + 0.3 * np.sin(TAU * 6.3 * t + 2 * np.sin(TAU * 0.9 * t))) * np.sin(np.pi * np.clip(t / sec, 0, 1)) ** 0.6, 0, 0.5)


@named("sparkle", -12, room=0.35)
def sparkle(w=1, s=0, **k):
    return sy.sparkle(1.1, [("E6", "G6", "B6", "D7", "E7", "G7", "B7"), ("C6", "E6", "G6", "B6", "D7", "E7", "G7"), ("F6", "A6", "C7", "E7", "G7", "A7")][s % 3], 2 + s)


@named("magic", -8, room=0.4)
def magic(w=1, s=0, **k):
    up = ("C6", "D6", "E6", "G6", "A6", "C7", "D7", "E7", "G7")
    return mix(*[(0.062 * i, 0.42 + 0.03 * i, stereo(bell(hz(n), 1.1), np.sin(i * 1.3) * 0.6)) for i, n in enumerate(up)], (0, 0.4, stereo(sy.whoosh(0.85, 700, 6000, 0.75, 0.8, 6 + s), 0, 0.6)), (0.05, 0.3, sy.sparkle(1.2, ("G7", "C8", "E8"), s)))


@named("transform", 0, room=0.4)
def transform(w=1, s=0, seconds=None, **k):
    """Something builds up and becomes something else; the flash comes at 60 % of its time."""
    sec = float(np.clip(seconds or 1.8, 0.8, 5))
    top = 0.60 * sec
    t = T(top)
    u = t / top
    f = 110 * 2 ** (3 * u ** 1.4)
    trem = 0.55 + 0.45 * np.sin(osc(5 + 19 * u ** 1.5))
    rise = sum(band(sum(np.sin(q * osc(f * m)) / q for q in range(1, 12)), 120, 5000) for m in (1, 1.006, 1.5)) * trem * u ** 1.2 * 0.16
    rise = rise + sy.whoosh(top, 250, 6500, 0.98, 0.8, 8 + s)[:len(t)] * 0.8
    c = [stereo(bell(hz(n), 1.4), p) for n, p in (("C6", -0.4), ("E6", 0.3), ("G6", -0.2), ("C7", 0.4))]
    d = T(1.1)
    boom = np.sin(osc(38 + 110 * np.exp(-d * 14))) * hit(d, 0.002, 4.5) + band(noise(1.1, s), 400, 7000) * hit(d, 0.001, 9) * 0.35
    return mix((0, 0.9, stereo(rise * tail(t, top, 0.01), 0, 0.5)), (top, 0.9, warm(boom, 1.5) * tail(d, 1.1, 0.2)), *[(top + 0.02, 0.30, x) for x in c], (top + 0.05, 0.35, sy.sparkle(1.0, ("E7", "G7", "C8"), s)))


@named("beam", -5, room=0.25)
def beam(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 1.0, 0.3, 12))
    t = T(sec)
    f = 175 * K(w) * (1 + 1.6 * np.exp(-t * 16)) * (1 + 0.012 * np.sin(TAU * 11 * t))
    y = sum(np.sin(q * osc(f * m)) / q ** 0.9 for q in range(1, 16) for m in (1, 1.009))
    y = band(y, 150, 4500) * (0.75 + 0.25 * np.sin(TAU * 38 * t)) * 0.18 + band(noise(sec, s), 2500, 9000) * (0.05 + 0.10 * np.exp(-t * 9))
    return stereo(warm(y, 1.6) * ramp(t, 0.008) * tail(t, sec, 0.12), 0, 0.35)


@named("bolt", -5, room=0.25)
def bolt(w=1, s=0, **k):
    sec = 0.32
    t, c = T(sec), K(w) * _wob(s, 0.12)
    ph = osc((170 + 2500 * np.exp(-t * 17)) * c)
    return band(np.sin(ph) + 0.45 * np.sin(2 * ph + 0.5) + 0.3 * np.sign(np.sin(ph)), 140, 7000) * hit(t, 0.0015, 11) * tail(t, sec, 0.05) + band(noise(sec, s), 1800, 9000) * hit(t, 0.001, 60) * 0.35


@named("lightning", 0, room=0.4)
def lightning(w=1, s=0, **k):
    sec = 1.5
    t = T(sec)
    zap = grains(0.5, 60, 1500, 12000, (150, 900), s, lambda u: np.exp(-u * 4)) * 0.9
    crack = band(noise(sec, s), 900, 9000) * hit(t, 0.0008, 24) + band(noise(sec, s + 1), 60, 500) * line(t, (0, 0), (0.03, 1), (0.25, 0.7), (0.4, 0.9), (sec, 0)) ** 1.5 * 1.0
    return mix((0, 0.8, stereo(zap, 0, 0.7)), (0.015, 1.0, stereo(warm(crack * 0.8, 1.6), 0, 0.3)))


@named("shockwave", 0, room=0.4)
def shockwave(w=1, s=0, **k):
    sec = 1.1
    t = T(sec)
    x = noise(sec, s)
    sweep = sum(band(x, c * 0.7, c * 1.4) * np.exp(-((np.log(5000) - (np.log(5000) - np.log(150)) * (t / sec) ** 0.6 - np.log(c)) / 0.6) ** 2) for c in np.geomspace(150, 5000, 8))
    return stereo(warm(1.2 * np.sin(osc(34 + 90 * np.exp(-t * 8))) * hit(t, 0.004, 3.4), 1.5) + 0.75 * sweep * hit(t, 0.01, 3.0) * tail(t, sec, 0.2), 0, 0.4)


@named("fire", -15)
def fire(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 1.5, 0.4, 12))
    t = T(sec)
    flutter = band(noise(sec, s), 60, 520) * (0.6 + 2.2 * np.abs(band(noise(sec, s + 1), hi=7)) * 18)
    return stereo(0.55 * flutter + grains(sec, int(16 * sec), 1500, 9000, (200, 1200), s) * 0.55 + band(noise(sec, s + 2), 900, 4000) * 0.05, 0, 0.5) * (ramp(t, 0.15) * tail(t, sec, 0.3))[:, None]


@named("smoke", -22)
def smoke(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 1.2, 0.4, 12))
    t = T(sec)
    return stereo(band(noise(sec, s), 700, 5000) * np.sin(np.pi * np.clip(t / sec, 0, 1)) ** 0.8, 0, 0.5)


@named("splash", -4, room=0.25)
def splash(w=1, s=0, size=None, **k):
    z = float(size or w)
    sec, c, r = 0.95 * L(z), K(z), _rng(s)
    t = T(sec)
    x = noise(sec, s)
    body = band(x, 280 * c, 1600 * c) * hit(t, 0.004, 9) + 0.55 * band(x, 1500, 8500) * line(t, (0, 0), (0.05, 0.8), (0.14, 1), (0.35, 0.35), (sec, 0)) ** 1.4
    drops = [(0.10 + r.uniform(0, 0.6) * L(z), r.uniform(0.12, 0.4), stereo(sy.gloop(r.uniform(350, 1300) * c, r.uniform(0.04, 0.09)), r.uniform(-0.6, 0.6))) for _ in range(12)]
    return mix((0, 0.9, stereo(body, 0, 0.4)), (0, 0.6, np.sin(osc(90 * c * (1 + np.exp(-t * 30)))) * hit(t, 0.003, 16)), *drops)


@named("drip", -14, room=0.35)
def drip(w=1, s=0, **k):
    return sy.gloop(820 * K(w) * _wob(s, 0.2), 0.09)


@named("confetti", -6, room=0.25)
def confetti(w=1, s=0, **k):
    return mix((0, 1.0, sy.pop(0.9)), (0.02, 0.5, stereo(grains(0.9, 80, 2500, 11000, (300, 900), s, lambda u: np.exp(-u * 2.5)), 0, 0.8)), (0.05, 0.5, sy.sparkle(0.9, ("C7", "E7", "G7"), s)))


@named("hearts", -9, room=0.35)
def hearts(w=1, s=0, **k):
    return mix((0, 0.7, stereo(bell(hz("E6"), 1.0, 0.4), -0.2)), (0.13, 0.8, stereo(bell(hz("G#6"), 1.2, 0.4), 0.2)), (0.26, 0.6, stereo(bell(hz("B6"), 1.2, 0.4), 0)), (0, 0.5, sy.play("pad", 64, 0.6)), (0, 0.4, sy.play("pad", 68, 0.6)))


@named("notes", -11, room=0.3)
def notes(w=1, s=0, **k):
    n = [("G5", "C6", "E6"), ("A5", "C6", "F6"), ("G5", "B5", "D6")][s % 3]
    return mix(*[(0.15 * i, 0.7, stereo(sy.play("celesta", 69 + 12 * np.log2(hz(x) / 440), 0.3), (-0.3, 0.1, 0.4)[i])) for i, x in enumerate(n)])


@named("stars", -9, room=0.3)
def stars(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 1.2, 0.6, 4))
    n = int(sec / 0.11)
    birds = [(0.11 * i, 0.5, stereo(bell(hz(("E7", "G7", "D7", "F#7")[i % 4]), 0.5, 0.5), np.sin(i * 0.9) * 0.7)) for i in range(n)]
    return mix(*birds, (0, 0.35, sy.whistle(900, 1050, sec, 7, 0.10)))


@named("sweat", -13)
def sweat(w=1, s=0, **k):
    return mix((0, 0.9, sy.gloop(900 * _wob(s, 0.2), 0.07)), (0.10, 0.5, sy.gloop(1350 * _wob(s, 0.2), 0.05)))


@named("tears", -14, room=0.3)
def tears(w=1, s=0, **k):
    return mix((0, 0.8, sy.gloop(620 * _wob(s, 0.1), 0.09)), (0.24, 0.6, sy.gloop(540 * _wob(s, 0.1), 0.09)))


@named("anger", -8)
def anger(w=1, s=0, **k):
    c = K(w)
    steam = band(noise(0.45, s), 2500, 9000) * line(T(0.45), (0, 0), (0.05, 1), (0.45, 0)) ** 1.5
    return mix((0, 0.8, sy.brass([98 * c, 104 * c, 147 * c], 0.45, 1300, 0.01)), (0.06, 0.18, stereo(steam, 0, 0.6)))


@named("zzz", -14, room=0.15)
def zzz(w=1, s=0, **k):
    c, sec = K(w), 1.7
    t = T(sec)
    snore = throat([(0, 95 * c), (0.8, 120 * c)], 0.85, [(0, "o"), (0.8, "u")], 0.8, 0.8, 1.1 / c, s) * np.sin(np.pi * T(0.85) / 0.85) ** 1.2
    return mix((0, 0.8, snore), (0.95, 0.28, sy.whistle(1150 * c, 700 * c, 0.65, 5, 0.02) * np.sin(np.pi * np.clip(T(0.65) / 0.65, 0, 1))), (0.95, 0.12, band(noise(0.65, s), 900, 3500) * np.sin(np.pi * T(0.65) / 0.65)))


@named("question", -8, room=0.2)
def question(w=1, s=0, **k):
    t = T(0.34)
    up = np.sin(osc(line(t, (0, 520), (0.12, 560), (0.34, 930)))) * ramp(t, 0.02) * tail(t, 0.34, 0.08) * 0.5
    return mix((0, 0.5, sy.play("marimba", 76, 0.2)), (0.10, 0.8, up), (0.0, 0.3, sy.play("pizz", 64, 0.2)))


@named("exclaim", -5, room=0.25)
def exclaim(w=1, s=0, **k):
    return mix((0, 0.8, sy.brass([hz("A4"), hz("E5"), hz("A5")], 0.30, 3200, 0.006)), (0, 0.6, bell(hz("A6"), 0.8)), (0, 0.5, sy.drum("wood")))


@named("idea", -7, room=0.35)
def idea(w=1, s=0, **k):
    return mix(*[(0.045 * i, 0.55, stereo(bell(hz(n), 1.5), (-0.3, 0.3, -0.1, 0.1)[i])) for i, n in enumerate(("C6", "E6", "G6", "C7"))], (0.14, 0.3, sy.sparkle(0.9, ("G7", "C8"), s)))


@named("snow", -30, "air", 0.0)
def snow(w=1, s=0, seconds=None, **k):
    return _weather("wind", seconds, s)


@named("rain", -20, "air", 0.0)
def rain(w=1, s=0, seconds=None, **k):
    return _weather("rain", seconds, s)


@named("leaves", -22, "air", 0.05)
def leaves(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 2.0, 0.5, 20))
    t = T(sec)
    gust = np.abs(band(noise(sec, s + 1), hi=1.2)) * 90
    return stereo((grains(sec, int(70 * sec), 2200, 9500, (250, 900), s) + 0.12 * band(noise(sec, s), 1500, 7000)) * (0.5 + np.clip(gust, 0, 1.2)), 0, 0.7) * (ramp(t, 0.3) * tail(t, sec, 0.5))[:, None]


@named("embers", -21)
def embers(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 1.5, 0.4, 12))
    return stereo(np.tanh(grains(sec, int(9 * sec) + 3, 1200, 6500, (200, 900), s) * 2), 0, 0.6)


@named("bubbles", -14, room=0.25)
def bubbles(w=1, s=0, seconds=None, **k):
    sec, r = float(np.clip(seconds or 1.2, 0.4, 12)), _rng(s)
    return mix(*[(r.uniform(0, max(0.05, sec - 0.12)), r.uniform(0.25, 0.8), stereo(sy.gloop(r.uniform(280, 950) * K(w), r.uniform(0.05, 0.11)), r.uniform(-0.7, 0.7))) for _ in range(int(9 * sec) + 2)])


@named("portal", -7, room=0.4)
def portal(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 2.0, 0.8, 15))
    t = T(sec)
    y = sum(np.sin(osc(f * (1 + 0.05 * np.sin(TAU * r * t + p)))) for f, r, p in ((82, 0.9, 0), (123, 1.3, 1), (165, 0.7, 2), (247, 1.7, 3), (330, 1.1, 4))) * 0.14
    x = band(noise(sec, s), 300, 1500) * (0.5 + 0.5 * np.sin(TAU * 2.1 * t)) + band(noise(sec, s + 1), 1500, 6000) * (0.5 + 0.5 * np.sin(TAU * 2.1 * t + 2)) * 0.5
    a = 0.4
    o = np.stack([x * (0.5 + 0.5 * np.sin(TAU * 0.9 * t)), x * (0.5 - 0.5 * np.sin(TAU * 0.9 * t))], -1) * a
    return ((stereo(y) + o) * (np.minimum(1, t / min(0.6, sec / 3)) ** 1.5 * tail(t, sec, min(0.5, sec / 3)))[:, None]).astype(np.float32)


@named("shield", -9, room=0.3)
def shield(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 1.5, 0.5, 15))
    t = T(sec)
    f = 215 * (1 - 0.45 * np.exp(-t * 9))
    y = sum(np.sin(osc(f * m)) * g for m, g in ((1, 0.5), (1.5, 0.35), (2.01, 0.28), (3.02, 0.14), (4.98, 0.06))) * (0.8 + 0.2 * np.sin(TAU * 7 * t))
    return stereo(y * 0.5 * (0.35 + 0.65 * np.exp(-t * 3)) * ramp(t, 0.03) * tail(t, sec, 0.25) + band(noise(sec, s), 2500, 9000) * np.exp(-t * 7) * 0.12, 0, 0.5)


@named("speedlines", -12)
def speedlines(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 0.7, 0.3, 4))
    return stereo(sy.whoosh(sec, 500, 3800, 0.35, 0.9, 6 + s), 0, 0.6)


@named("slime", -7)
def slime(w=1, s=0, **k):
    c, r = K(w), _rng(s)
    t = T(0.5)
    return mix((0, 0.55, band(noise(0.5, s), 180, 1500) * line(t, (0, 0), (0.06, 1), (0.2, 0.4), (0.3, 0.7), (0.5, 0))), *[(0.05 + 0.07 * i, 0.7 * 0.88 ** i, sy.gloop(r.uniform(120, 340) * c, 0.12)) for i in range(5)])


@named("ring", -10, room=0.35)
def ring(w=1, s=0, **k):
    return mix((0, 0.6, stereo(modes((880, 1325, 1772, 2660), (3.5, 4, 5, 8), (0.5, 0.35, 0.25, 0.12), 1.0, 0.03), 0, 0.5)), (0, 0.6, stereo(sy.whoosh(0.5, 900, 5000, 0.4, 0.8, s), 0, 0.6)))


@named("glow", -15, room=0.4)
def glow(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 1.6, 0.6, 12))
    t = T(sec)
    y = sum(np.sin(osc(np.full(len(t), hz(n) * m))) for n in ("C5", "G5", "E6") for m in (1, 1.0012)) * 0.12 * (0.85 + 0.15 * np.sin(TAU * 3.3 * t))
    return stereo(y * np.sin(np.pi * np.clip(t / sec, 0, 1)) ** 0.7, 0, 0.6)


@named("debris", -8, room=0.2)
def debris(w=1, s=0, **k):
    r, c = _rng(s), K(w)
    rocks = [(0.9 * r.random() ** 1.3, r.uniform(0.2, 0.9), stereo(modes(np.array([r.uniform(180, 520), r.uniform(700, 1500), r.uniform(1800, 3200)]) * c, (55, 80, 110), (0.8, 0.4, 0.2), 0.12), r.uniform(-0.6, 0.6))) for _ in range(18)]
    return mix(*rocks, (0, 0.5, stereo(grains(1.1, 90, 700, 6000, (200, 900), s, lambda u: np.exp(-u * 2.6)), 0, 0.7)))


# ================================================================ titles, cuts and a small shelf of everyday sounds

@named("title", -6, room=0.35)
def title(w=1, s=0, **k):
    return mix((0, 0.5, stereo(sy.whoosh(0.35, 300, 3500, 0.85, 0.7, s), 0, 0.4)), (0.28, 0.8, sy.thump(0.7)[:SR // 2] * tail(T(0.5), 0.5, 0.2)), *[(0.28 + 0.03 * i, 0.38, stereo(bell(hz(n), 1.6), p)) for i, (n, p) in enumerate((("C5", 0), ("G5", -0.4), ("C6", 0.4), ("E6", 0)))])


@named("transition", -12)
def transition(w=1, s=0, seconds=None, **k):
    return stereo(sy.whoosh(float(np.clip(seconds or 0.55, 0.25, 1.5)), 260, 3600, 0.5, 0.8, 6 + s), 0, 0.6)


@named("door", -6, room=0.25)
def door(w=1, s=0, **k):
    return mix((0, 0.6, sy.creak(0.6, 45, 95, (380, 900, 1900), 11 + s)), (0.68, 1.0, knock(3.5, s)), (0.70, 0.6, modes((1900, 2700, 3600), (60, 80, 100), None, 0.12)))


@named("doorbell", -8, room=0.3)
def doorbell(w=1, s=0, **k):
    return mix((0, 0.9, bell(hz("E6"), 1.4, 0.6)), (0.42, 0.9, bell(hz("C6"), 1.8, 0.6)))


@named("phone", -9)
def phone(w=1, s=0, **k):
    t = T(0.42)
    r = (np.sin(TAU * 1320 * t) + np.sin(TAU * 1056 * t)) * (0.5 + 0.5 * np.sign(np.sin(TAU * 22 * t))) * ramp(t, 0.005) * tail(t, 0.42, 0.02) * 0.25
    return mix((0, 1, r), (0.5, 1, r))


@named("alarm", -9, room=0.25)
def alarm(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 1.6, 0.5, 10))
    t = T(sec)
    return band(np.sign(np.sin(osc(np.where((t * 2.6) % 1 < 0.5, 780.0, 620.0)))), 300, 3200) * 0.3 * ramp(t, 0.01) * tail(t, sec, 0.05)


@named("siren", -10, room=0.35)
def siren(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 3.0, 1, 15))
    t = T(sec)
    ph = osc(720 + 330 * np.sin(TAU * 0.45 * t - 1.2))
    return band(np.sin(ph) + 0.3 * np.sin(2 * ph) + 0.15 * np.sin(3 * ph), 300, 3500) * 0.4 * ramp(t, 0.15) * tail(t, sec, 0.4)


@named("camera", -8)
def camera(w=1, s=0, **k):
    c = lambda g: band(noise(0.04, s), 1500, 9000) * hit(T(0.04), 0.0005, 150) * g + modes((2100, 3300), (200, 240), (0.5, 0.3), 0.04)
    return mix((0, 0.9, c(1)), (0.075, 1.0, c(0.8)))


@named("crowd", -10, room=0.3)
def crowd(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 2.5, 0.8, 10))
    r, t = _rng(s), T(sec)
    out = np.zeros((len(t), 2), np.float32)
    for i in range(9):
        f = r.uniform(180, 480)
        v = throat([(0, f), (sec * 0.3, f * r.uniform(1.1, 1.5)), (sec, f * r.uniform(0.8, 1.1))], sec, [(0, "ae"), (sec * 0.5, "a"), (sec, "e")], 0.4, 0.1, r.uniform(0.8, 1.1), s + i, 0.03)
        out += stereo(v / (v.std() + 1e-9), r.uniform(-0.8, 0.8)) * 0.08
    claps = grains(sec, int(60 * sec), 900, 4500, (150, 400), s)
    return (out + stereo(claps, 0, 0.8) * 0.35) * (ramp(t, 0.2) * tail(t, sec, 0.6))[:, None]


@named("applause", -11, room=0.3)
def applause(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 2.5, 0.8, 12))
    t = T(sec)
    return stereo(grains(sec, int(190 * sec), 800, 4800, (120, 350), s), 0, 0.9) * (ramp(t, 0.25) * tail(t, sec, 0.8))[:, None]


@named("clock", -13)
def clock(w=1, s=0, seconds=None, **k):
    n = int(np.clip((seconds or 2.0) * 2, 2, 60))
    return mix(*[(0.5 * i, 0.9, sy.tick((2100, 1700)[i % 2], 0.06)) for i in range(n)])


@named("heartbeat", -5, room=0.1)
def heartbeat(w=1, s=0, seconds=None, **k):
    t = T(0.25)
    b = lambda f: np.sin(osc(f * (1 + 0.6 * np.exp(-t * 40)))) * hit(t, 0.006, 20)
    n = int(np.clip((seconds or 1.6) / 0.8, 1, 30))
    return mix(*[x for i in range(n) for x in ((0.8 * i, 1.0, b(58)), (0.8 * i + 0.20, 0.7, b(50)))])


@named("beep", -11)
def beep(w=1, s=0, **k):
    t = T(0.13)
    return np.sin(TAU * (880, 1175, 988)[s % 3] * t) * ramp(t, 0.005) * tail(t, 0.13, 0.02) * 0.5


@named("error", -8)
def error(w=1, s=0, **k):
    t = T(0.2)
    b = lambda f: band(np.sign(np.sin(TAU * f * t)), 100, 1800) * ramp(t, 0.005) * tail(t, 0.2, 0.02) * 0.35
    return mix((0, 1, b(196)), (0.22, 1, b(147)))


@named("success", -8, room=0.3)
def success(w=1, s=0, **k):
    return mix(*[(0.10 * i, 0.7, sy.play("marimba", m, 0.3)) for i, m in enumerate((72, 76, 79))], (0.32, 0.8, sy.play("bell", 84, 0.5)))


@named("coin", -9, room=0.25)
def coin(w=1, s=0, **k):
    return mix((0, 0.5, bell(hz("B6"), 0.2)), (0.07, 0.8, bell(hz("E7"), 0.9)))


@named("power_up", -7, room=0.25)
def power_up(w=1, s=0, **k):
    return mix(*[(0.055 * i, 0.6, sy.play("lead", m, 0.09)) for i, m in enumerate((60, 64, 67, 72, 76, 79, 84))], (0.36, 0.4, sy.sparkle(0.8, ("C7", "E7", "G7"), s)))


@named("laser", -5, room=0.25)
def laser(w=1, s=0, **k):
    return bolt(w, s)


@named("teleport", -6, room=0.35)
def teleport(w=1, s=0, **k):
    t = T(0.6)
    y = np.sin(osc(line(t, (0, 300), (0.35, 2600), (0.6, 4200)) * (1 + 0.2 * np.sin(TAU * 31 * t)))) * np.sin(np.pi * t / 0.6) ** 0.7 * 0.4
    return mix((0, 0.8, stereo(y, 0, 0.6)), (0.35, 0.4, sy.sparkle(0.7, ("G7", "B7", "D8"), s)))


@named("punch", 0, room=0.2)
def punch(w=1, s=0, **k):
    t, c = T(0.30), K(w) * _wob(s)
    return warm(1.4 * np.sin(osc(70 * c + 150 * c * np.exp(-t * 60))) * hit(t, 0.001, 18), 1.9) + band(noise(0.30, s), 600, 4200) * hit(t, 0.0005, 48) * 0.9


@named("slap", -3, room=0.22)
def slap(w=1, s=0, **k):
    t = T(0.16)
    return band(noise(0.16, s), 900 * K(w), 6500) * hit(t, 0.0005, 60) + 0.4 * np.sin(osc(240 * K(w) * (1 + np.exp(-t * 80)))) * hit(t, 0.0006, 55)


@named("glass", -5, room=0.3)
def glass(w=1, s=0, **k):
    r = _rng(s)
    bits = [(r.random() ** 2 * 0.7, r.uniform(0.15, 0.6), stereo(modes(np.array([r.uniform(2200, 4200), r.uniform(4500, 7500)]), (22, 35), (0.6, 0.4), 0.25), r.uniform(-0.7, 0.7))) for _ in range(20)]
    return mix((0, 0.8, band(noise(0.3, s), 2500, 12000) * hit(T(0.3), 0.0005, 30)), *bits)


@named("crack", -4, room=0.25)
def crack(w=1, s=0, **k):
    return mix((0, 1.0, grains(0.22, 14, 700, 8000, (150, 700), s, lambda u: np.exp(-u * 4))), (0, 0.6, modes((420, 930, 1800), (45, 60, 90), None, 0.2)))


@named("rumble", -8, room=0.3)
def rumble(w=1, s=0, seconds=None, **k):
    sec = float(np.clip(seconds or 1.8, 0.5, 12))
    t = T(sec)
    return stereo(warm(band(noise(sec, s), 28, 150) * (0.7 + np.abs(band(noise(sec, s + 1), hi=6)) * 14), 1.4) * ramp(t, 0.3) * tail(t, sec, 0.6), 0, 0.3)


@named("thunder", -2, room=0.4)
def thunder(w=1, s=0, **k):
    sec = 3.0
    t = T(sec)
    e = line(t, (0, 0), (0.04, 1), (0.3, 0.45), (0.55, 0.8), (1.1, 0.4), (1.5, 0.55), (sec, 0)) ** 1.4
    return stereo(warm(band(noise(sec, s), 30, 420) * e * 2.2, 1.5) + band(noise(sec, s + 1), 500, 4000) * hit(t, 0.003, 9) * 0.25, 0, 0.5)


@named("typing", -14)
def typing(w=1, s=0, seconds=None, **k):
    sec, r = float(np.clip(seconds or 1.5, 0.4, 10)), _rng(s)
    return mix(*[(i * 0.115 + r.uniform(0, 0.05), r.uniform(0.4, 1), modes((r.uniform(1500, 2100), r.uniform(2800, 3900), 420), (150, 190, 110), (0.5, 0.3, 0.6), 0.05)) for i in range(max(2, int(sec / 0.115)))])


@named("bird", -14, room=0.3)
def bird(w=1, s=0, **k):
    return _chirp(s)


@named("snap", -8)
def snap(w=1, s=0, **k):
    return modes((1450, 2350, 3900), (90, 110, 150), (0.8, 0.6, 0.3), 0.08, 0.0005, s) + band(noise(0.08, s), 1500, 8000) * hit(T(0.08), 0.0005, 140) * 0.6


@named("growl", -3, room=0.25)
def growl(w=1.5, s=0, **k):
    c, sec = K(w), 1.0 * L(w)
    y = throat([(0, 82 * c), (0.4 * sec, 105 * c), (sec, 74 * c)], sec, [(0, "m"), (0.4 * sec, "o"), (sec, "m")], 0.5, 1.0, 1.2 / c, s)
    return warm(y / (y.std() + 1e-9) * 0.35, 1.8) * line(T(sec), (0, 0), (0.15, 0.9), (0.7 * sec, 1), (sec, 0))


@named("snort", -6)
def snort(w=1, s=0, **k):
    c, t = K(w), T(0.34)
    return band(noise(0.34, s), 350 * c, 3200 * c) * line(t, (0, 0), (0.02, 1), (0.10, 0.6), (0.34, 0)) * (1 + 0.6 * np.sin(TAU * 42 * c * t))


@named("sniff", -8)
def sniff(w=1, s=0, **k):
    c = K(w)
    one = lambda d, q: sum(band(noise(d, s + q), f * c * 0.8, f * c * 1.25) * g for f, g in ((1300, 1.0), (2600, 0.7), (4300, 0.35))) * line(T(d), (0, 0), (0.7 * d, 1), (d, 0)) ** 1.3
    return mix((0, 0.8, one(0.15, 0)), (0.21, 1.0, one(0.17, 1)))


@named("slurp", -6)
def slurp(w=1, s=0, **k):
    c, sec = K(w), 0.55
    t = T(sec)
    wet = sum(band(noise(sec, s), f * c * 0.85, f * c * 1.2) * line(t, (0, a), (sec, b)) for f, a, b in ((520, 1, 0), (1100, 0.5, 0.7), (2300, 0, 1))) * (0.55 + 0.45 * np.sin(osc(line(t, (0, 22), (sec, 46)))))
    return mix((0, 0.8, wet * ramp(t, 0.05) * tail(t, sec, 0.03)), (0.52, 0.9, sy.pop(0.7 / c)))


@named("plop", -5)
def plop(w=1, s=0, **k):
    c = K(w) * _wob(s, 0.1)
    return mix((0, 1.0, sy.gloop(150 * c, 0.15)), (0.0, 0.4, band(noise(0.2, s), 400, 3000) * hit(T(0.2), 0.003, 32)), (0.12, 0.4, sy.gloop(420 * c, 0.06)))


@named("creak", -8)
def creak(w=1, s=0, seconds=None, **k):
    c = K(w)
    return sy.creak(float(np.clip(seconds or 0.55, 0.2, 3)), 52 * c, 120 * c, seed=11 + s)


@named("skid", -7)
def skid(w=1, s=0, **k):
    c, sec = K(w) * _wob(s), 0.42
    t = T(sec)
    tyre = np.sin(osc(line(t, (0, 980 * c), (sec, 760 * c)) * (1 + 0.03 * band(noise(sec, s), hi=90) * 8)))
    return (0.35 * band(tyre + 0.5 * np.sign(tyre), 600, 5000) + 0.6 * band(noise(sec, s + 1), 700, 5200)) * line(t, (0, 0), (0.03, 1), (0.25, 0.7), (sec, 0))


@named("steam", -11)
def steam(w=1, s=0, seconds=None, **k):
    c, sec = K(w) * _wob(s, 0.08), float(np.clip(seconds or 0.9, 0.3, 3))
    t = T(sec)
    e = line(t, (0, 0), (0.05, 1), (0.6 * sec, 0.7), (sec, 0))
    kettle = np.sin(osc(line(t, (0, 900 * c), (0.18, 1320 * c), (sec, 1210 * c)) * (1 + 0.012 * np.sin(TAU * 26 * t))))
    return stereo((0.8 * band(noise(sec, s), 1100 * c, 5200) + 0.30 * kettle) * e, 0, 0.3)


@named("flash", -10)
def flash(w=1, s=0, **k):
    t = T(0.7)
    shine = sum(np.sin(TAU * f * t + q) * g for q, (f, g) in enumerate(((1568, 1.0), (2093, 0.8), (3136, 0.5), (4186, 0.25)))) * hit(t, 0.004, 7)
    return stereo(0.35 * shine + 0.8 * band(noise(0.7, s), 700, 5200) * hit(t, 0.003, 16) + 0.5 * np.sin(osc(line(t, (0, 190), (0.7, 70)))) * hit(t, 0.003, 12), 0, 0.4)


FOLEY["wind_gust"], LEVEL["wind_gust"] = whoosh, (-12, "fx", 0.2)
SFX_LIKE = dict(door_bell="doorbell", bee="buzz", fly="buzz", mosquito="buzz", wings="buzz", flying="whoosh", blink="tick", fall="slide_whistle_down", falling="slide_whistle_down", ting="ding", thump="stomp", shiver="twinkle", brake="skid", drink="slurp", sip="slurp", bell="ding", explode="explosion", boom="explosion", bang="explosion", zap="bolt", pew="bolt", fart="honk_nose", spring="boing", bounce="boing", crash="glass", smash="glass", hit="punch", slide="slide_whistle_down", horn="honk", cheer="crowd", cheering="crowd", clapping="applause", heart="heartbeat",
                ringtone="phone", telephone="phone", shutter="camera", keyboard="typing", earthquake="rumble", swoosh="whoosh", swish="whoosh", fail="trombone_fail", win="success", correct="success", wrong="error", buzzer="error", water="splash", scratch="record_scratch", drumroll="drum_roll", chirp="bird", shine="twinkle", surprise="exclaim", electric="lightning", electricity="lightning", teleporting="teleport")


# ================================================================ real recordings, shared by all films

#           what ElevenLabs is asked for, seconds, how strictly, how many different takes, usual weight it was "recorded" at
RECORDED = {
    "explosion": ("cartoon explosion, one big punchy boom with debris falling, starts instantly", 2.2, 0.6, 1, 1.0),
    "transform": ("superhero energy transformation, power charging up quickly then a bright magical burst", 1.8, 0.6, 1, 1.0),
    "portal": ("magic portal swirling open, deep whirling energy, science fiction", 2.0, 0.6, 1, 1.0),
    "splash": ("one splash into water, medium size, starts instantly, close up", 1.0, 0.6, 1, 1.0),
    "roar": ("huge friendly cartoon monster roar, single, starts instantly, close up", 1.6, 0.6, 1, 3.0),
    "engine": ("small cartoon car engine running steadily, putt putt, seamless", 2.5, 0.6, 1, 1.5),
    "honk": ("small cute car horn, two short beeps, beep beep", 0.8, 0.6, 1, 1.5),
    "lightning": ("lightning strike, electric crackle and one sharp thunder clap, starts instantly", 1.6, 0.6, 1, 1.0),
    "door": ("old wooden door creaks open", 1.2, 0.6, 1, 1.0),
    "crowd": ("crowd of children cheering happily, yay, clapping", 2.5, 0.5, 1, 1.0),
    "bite": ("one single crunchy cartoon bite into a crisp apple, close up, starts instantly", 0.5, 0.7, 1, 1.0),
    "splat": ("one wet cream pie splat in the face, cartoon, starts instantly", 0.7, 0.7, 1, 1.0),
    "fire": ("small campfire crackling, close up, seamless", 2.5, 0.6, 1, 1.0),
    "step_grass": ("one single footstep on grass, close up, dry, isolated", 0.5, 0.7, 2, 1.0),
    "step_leaves": ("one single footstep on dry forest leaves, close up, dry, isolated", 0.5, 0.7, 2, 1.0),
    "step_wood": ("one single soft footstep on a wooden floor, close up, dry, isolated", 0.5, 0.7, 2, 1.0),
    "step_street": ("one single sneaker footstep on asphalt, close up, dry, isolated", 0.5, 0.7, 2, 1.0),
    "step_metal": ("one single footstep on a metal grating floor, close up, dry, isolated", 0.5, 0.7, 2, 1.0),
    "step_sand": ("one single footstep in dry sand, close up, dry, isolated", 0.5, 0.7, 2, 1.0),
    "step_water": ("one single footstep splashing in a shallow puddle, close up, dry, isolated", 0.5, 0.7, 2, 1.0),
    "step_snow": ("one single soft footstep crunching into fresh powder snow, close up, dry, isolated", 0.6, 0.7, 4, 1.0),       # from the first film
}
#           how much recording, how much made sound under it, and which part of the recording is kept: hiss off, weight and variety on
BLEND = {"step_grass": (0.50, 0.75, 250, 7500), "step_leaves": (0.65, 0.60, 250, 8000), "step_wood": (0.45, 0.85, 110, None), "step_street": (0.45, 0.80, 140, None), "step_metal": (0.45, 0.80, 160, None),
         "step_sand": (0.75, 0.50, 120, 8000), "step_water": (0.70, 0.55, None, 9000), "engine": (0.50, 0.75, None, 5000), "fire": (0.45, 0.70, 200, 7500), "splat": (0.60, 0.80, None, None), "explosion": (0.80, 0.55, None, None), "splash": (0.85, 0.40, None, None), "roar": (0.90, 0.35, None, None), "portal": (0.80, 0.45, None, None)}
_records = {}


def recorded(name, take=0):
    """A recording from the shared shelf (cache/sounds), trimmed and at an even level. None without key, credits or internet."""
    if name not in RECORDED:
        return None
    text, sec, strict, takes, w = RECORDED[name]
    k = (name, take % takes)
    if k not in _records:
        from .mix import level, trim
        try:
            _records[k] = level(trim(eleven.effect(text, sec, strict, take % takes)))
        except (eleven.Unavailable, SystemExit):
            _records[k] = None
        except Exception as e:  # noqa: BLE001  a broken file or an odd answer never stops a film
            print(f"[foley] {name}: {e}", file=sys.stderr)
            _records[k] = None
    return _records[k]


def _tape(a, k):
    """Play at k times the speed: higher and shorter, or lower and longer."""
    if abs(k - 1) < 0.004:
        return a
    x = np.arange(0, len(a) - 1, k)
    i = x.astype(int)
    f = (x - i)[:, None]
    return (a[i] * (1 - f) + a[i + 1] * f).astype(np.float32)


DEEP = {"explosion", "land", "thud", "stomp", "kick", "punch", "suspense_hit", "shockwave", "heartbeat", "rumble", "thunder", "transform"}


def for_phones(a, amount=0.9):
    """Most people watch on a phone, whose speaker plays nothing below 200 Hz. The deep part lends its overtones to the middle, so a blow is still felt."""
    low = band(a, hi=170)
    m = np.abs(low).max() + 1e-9
    over = band(np.tanh(low / m * 5) + 0.35 * np.abs(low / m), 180, 1100) * m
    return (a + amount * over).astype(np.float32)


_made = {}
VARIANTS = 6


def sound(name, weight=1.0, seed=0, real=True, **kw):
    """The sound called `name`: a recording where the shelf has one, else made from numbers. Remembered, so a long film stays quick."""
    name = SFX_LIKE.get(name, name)
    if name not in FOLEY:
        raise KeyError(name)
    w = round(float(np.clip(weight or 1.0, 0.15, 8)) * 4) / 4 or 0.25
    s = int(seed) % (24 if name == "step" else VARIANTS)
    k = (name, w, s, real, tuple(sorted((a, str(b)) for a, b in kw.items() if b is not None)))
    if k in _made:
        return _made[k]
    a = None
    if real:
        shelf = f"step_{surface(kw.get('surface'))}" if name == "step" else name
        a = recorded(shelf, s)
        if a is not None:
            ref = RECORDED[shelf][4]
            a = _tape(a, float(np.clip(K(w) / K(ref), 0.45, 2.2)) * _wob(s * 7 + 1, 0.10 if name == "step" else 0.05))
            sec = kw.get("length") or kw.get("seconds")
            if sec and name in ("engine", "fire", "portal", "crowd") and (name != "crowd" or sec > len(a) / SR):
                a = lasting(a, float(sec))
            if name == "transform":                                       # the recording glitters, ours builds up to the flash at 60 % of the time
                from .mix import level
                q = float(np.clip(sec or 1.8, 0.8, 5))
                b = np.asarray(FOLEY[name](w, s, seconds=q), np.float32)
                a = level(lasting(a, q + 0.4)) if q + 0.4 > len(a) / SR else level(a)
                e = len(a) / SR
                a = mix((0, 0.55, (a * line(T(e)[:len(a)], (0, 0.1), (0.6 * q, 1), (0.6 * q + 0.15, 1), (e, 0))[:len(a), None]).astype(np.float32)), (0, 0.9, level(b if b.ndim == 2 else stereo(b))))
            if name == "step":
                if w > 2.2:
                    a = mix(a * 0.8, stereo(sy.thump(1.0, 7 + 10 * (s % 5))[:int(SR * 0.85)]) * min(1.0, (w - 2.0) / 2.0) * 0.6)
                if kw.get("style") == "sneak":
                    a = band(a, hi=3200).astype(np.float32)
                if kw.get("style") in ("tired", "sad", "limp"):
                    a = _tape(a, 0.82)
            if shelf in BLEND:
                from .mix import level, trim
                r, q, lo, hi = BLEND[shelf]
                b = np.asarray(FOLEY[name](w, s, **kw), np.float32)
                b = level(trim(stereo(b) if b.ndim == 1 else b))
                a = level(band(a, lo, hi)) if lo or hi else level(a)
                a = mix((0, r, a.astype(np.float32)), (0, q, b))
    if a is None:
        a = FOLEY[name](w, s, **kw)
    a = np.array(a, np.float32)
    a = stereo(a) if a.ndim == 1 else a
    if name in DEEP or (name == "step" and w > 2.2):
        a = for_phones(a)
    k0, k1 = min(len(a), 24), min(len(a), 240)                             # no clicks at the ends
    a[:k0] *= np.linspace(0, 1, k0, dtype=np.float32)[:, None]
    a[-k1:] *= np.linspace(1, 0, k1, dtype=np.float32)[:, None]
    if len(_made) > 900:
        _made.clear()
    _made[k] = a
    return a


STEADY = {"trail", "beam", "fire", "smoke", "snow", "rain", "leaves", "embers", "bubbles", "portal", "shield", "speedlines", "glow", "buzz", "whoosh", "engine", "crowd", "applause", "siren", "alarm", "typing"}
_loops = {}


def steady(name, weight=1.0, seed=0, **kw):
    """A sound that goes on for as long as you like (rain, fire, an engine): its middle as a loop without a seam."""
    name = SFX_LIKE.get(name, name)
    k = (name, round(weight * 4), seed % 2)
    if k not in _loops:
        a = sound(name, weight, seed % 2, **(kw | dict(seconds=14.0, length=14.0)))
        e = min(int(1.2 * SR), len(a) // 5)                               # without its beginning and its end
        a = a[e:-e]
        x = min(int(0.5 * SR), len(a) // 4)
        up = np.sin(np.linspace(0, np.pi / 2, x, dtype=np.float32))[:, None]
        b = a[x:].copy()
        b[-x:] = b[-x:] * up[::-1] + a[:x] * up
        _loops[k] = b
    return _loops[k]


def lasting(a, sec, fade=0.25):
    """Make a steady sound last: it is laid over itself with soft seams."""
    n, x = int(sec * SR), int(min(0.35, len(a) / SR / 3) * SR)
    if n > len(a):
        up = np.sin(np.linspace(0, np.pi / 2, x))[:, None]
        out, i = np.zeros((n + len(a), 2), np.float32), 0
        while i < n:
            b = a.copy()
            if i:
                b[:x] *= up
            b[-x:] *= up[::-1]
            out[i:i + len(b)] += b
            i += len(a) - x
        a = out
    a = a[:n].copy()
    k = min(n // 2, int(fade * SR))
    a[-k:] *= np.cos(np.linspace(0, np.pi / 2, k))[:, None]
    a[:k // 4] *= np.linspace(0, 1, k // 4)[:, None]
    return a


def loudness_of(name, weight=1.0, style=None):
    """(gain, bus, room) for a sound of this size."""
    g, bus, room = LEVEL[SFX_LIKE.get(name, name)]
    g = g + float(np.clip(2.4 * np.log2(max(weight or 1.0, 0.15)), -4, 5))
    if style:
        g += STYLE.get(style, (0,))[0]
    return g, bus, room


# ================================================================ places

def _chirp(seed):
    """A bird says something short."""
    r = _rng(seed)
    base, n, out, at = r.uniform(2600, 4700), int(r.integers(2, 6)), [], 0.0
    kind = int(r.integers(0, 3))
    for i in range(n):
        d = r.uniform(0.045, 0.11)
        t = T(d)
        f0, f1 = base * r.uniform(0.9, 1.15), base * (r.uniform(1.1, 1.5) if kind != 1 else r.uniform(0.7, 0.9))
        f = f0 + (f1 - f0) * (t / d) ** (1.5 if kind else 0.7)
        out.append((at, r.uniform(0.6, 1), np.sin(osc(f * (1 + (0.03 * np.sin(TAU * 45 * t) if kind == 2 else 0)))) * np.sin(np.pi * t / d) ** 0.8))
        at += d + r.uniform(0.02, 0.09)
    return mix(*out).mean(1)


def _cricket(seed, f=4300):
    r = _rng(seed)
    p = T(0.013)
    pulse = np.sin(TAU * f * r.uniform(0.96, 1.05) * p) * np.sin(np.pi * p / 0.013)
    return mix(*[(0.029 * i, 1.0, pulse) for i in range(3)]).mean(1)


PLACES = {  # beds: (Hz, dB) curve, slow swell (low, high, step), gain; then what happens now and then
    "meadow": dict(beds=[([(60, -30), (160, 0), (420, -4), (1200, -20), (6000, -34), (16000, -60)], (0.35, 1.0, 2.2), 1.0), ([(1500, -40), (3500, 0), (8000, -6), (16000, -30)], (0.1, 0.8, 1.6), 0.10)], birds=5),
    "forest": dict(beds=[([(60, -30), (250, 0), (900, -3), (3000, -10), (8000, -24), (16000, -50)], (0.4, 1.0, 2.6), 1.0)], birds=9, far=0.6),
    "jungle": dict(beds=[([(60, -30), (250, -2), (900, 0), (3000, -10), (9000, -26)], (0.5, 1.0, 2.6), 0.8), ([(3000, -50), (5200, 0), (5900, 0), (8000, -50)], (0.3, 0.9, 2.0), 0.16)], birds=11, crickets=1),
    "city": dict(beds=[([(30, -12), (60, 0), (180, -4), (600, -14), (2000, -26), (8000, -48)], (0.7, 1.0, 3.0), 1.0), ([(200, -30), (400, 0), (1100, -4), (3000, -26)], (0.0, 1.0, 2.3), 0.35)], horns=2),
    "wind": dict(beds=[([(60, -30), (140, 0), (380, 0), (900, -9), (1700, -16), (6000, -30), (14000, -60)], (0.35, 1.0, 1.4), 1.0), ([(500, -40), (750, 0), (900, 0), (1300, -40)], (0.0, 1.0, 1.7), 0.18)]),
    "cave": dict(beds=[([(30, -8), (70, 0), (160, -6), (400, -22), (2000, -44)], (0.7, 1.0, 4.0), 1.0), ([(400, -30), (800, 0), (1600, -8), (4000, -40)], (0.2, 0.7, 3.0), 0.08)], drips=6),
    "space": dict(beds=[([(25, -6), (45, 0), (110, -8), (260, -26), (2000, -60)], (0.7, 1.0, 5.0), 1.0), ([(2000, -50), (5000, 0), (9000, -8), (16000, -40)], (0.1, 0.8, 4.0), 0.03)], hum=(55, 82.4, 110.3)),
    "room": dict(beds=[([(40, -6), (110, 0), (300, -10), (900, -24), (4000, -46)], (0.85, 1.0, 4.0), 1.0)]),
    "garden": dict(beds=[([(60, -30), (170, 0), (450, -6), (1300, -20), (7000, -34)], (0.35, 0.9, 2.2), 0.9), ([(1500, -40), (3500, 0), (8000, -6), (16000, -30)], (0.1, 0.8, 1.6), 0.12)], birds=5, bees=2),
    "rain": dict(beds=[([(60, -24), (300, -12), (1200, -3), (4000, 0), (9000, -4), (16000, -16)], (0.8, 1.0, 2.5), 1.0), ([(40, -4), (120, 0), (400, -20)], (0.5, 1.0, 3.0), 0.5)], drops=90),
    "sea": dict(beds=[([(40, -10), (120, 0), (400, -4), (1500, -10), (6000, -20), (14000, -40)], (0.12, 1.0, 4.2), 1.0), ([(800, -20), (2500, 0), (7000, -4), (14000, -24)], (0.02, 0.9, 4.2), 0.35)], gulls=2),
    "lab": dict(beds=[([(60, -14), (120, 0), (400, -8), (1500, -20), (6000, -36)], (0.9, 1.0, 4.0), 1.0)], hum=(100, 200, 300), beeps=4),
    "night": dict(beds=[([(60, -30), (150, 0), (400, -8), (1200, -26), (6000, -44)], (0.3, 0.9, 2.6), 0.8)], crickets=4, owl=1),
    "underwater": dict(beds=[([(30, -10), (80, 0), (250, -5), (600, -20), (1500, -50)], (0.6, 1.0, 2.4), 1.0)], bubbles=6),
}
PLACE_LIKE = dict(village="meadow", field="meadow", farm="meadow", grass="garden", backyard="garden", park="garden", macro="garden", bugs="garden", snow="wind", mountain="wind", ice="wind", desert="wind", canyon="wind", arctic="wind", sky="wind", street="city", town="city", rooftop="city", road="city",
                  home="room", house="room", kitchen="room", bedroom="room", school="room", studio="room", classroom="room", sewer="cave", drain="cave", tunnel="cave", ice_cave="cave", spaceship="lab", ship="lab", factory="lab", robot="lab", planet="space", moon="space", alien="space",
                  beach="sea", ocean="sea", island="sea", river="rain", waterfall="rain", storm="rain", rainforest="jungle", woods="forest", pine_forest="forest", campfire="night", evening="night")
AIR_GAIN = dict(meadow=-25, forest=-25, jungle=-24, city=-24, wind=-24, cave=-25, space=-25, room=-33, garden=-25, rain=-20, sea=-21, lab=-28, night=-25, underwater=-23)
#             seconds, how quickly it dies, dark above, how much: the room that voices and effects ring in
ROOMS = dict(room=(0.45, 11, 4200, 0.75), lab=(0.8, 7, 7000, 0.8), cave=(2.4, 2.3, 3800, 1.2), space=(2.6, 2.0, 6000, 0.8), city=(1.0, 5.5, 5000, 0.8), forest=(1.0, 6.0, 4500, 0.7), jungle=(1.0, 6.0, 4500, 0.7), meadow=(0.7, 9, 5000, 0.5), garden=(0.6, 9, 5000, 0.5),
             wind=(1.9, 4.2, 5200, 1.0), rain=(0.7, 8, 4500, 0.6), sea=(0.7, 9, 5000, 0.45), night=(1.2, 5.5, 4500, 0.7), underwater=(1.6, 4, 1500, 1.2))
_beds = {}


def place(name):
    if not name:
        return None
    name = str(name).lower().strip()
    return name if name in PLACES else PLACE_LIKE.get(name) or next((PLACE_LIKE.get(p, p) for p in name.replace("-", "_").split("_") if p in PLACES or p in PLACE_LIKE), None)


def ambience(name, sec=26.0, seed=0):
    """An endless stereo bed (samples, 2) for a place; play it round and round."""
    name = place(name) or "room"
    if (name, seed) in _beds:
        return _beds[name, seed]
    p, r = PLACES[name], _rng(seed + sum(map(ord, name)))
    n = int(sec * SR)
    out = np.zeros((n, 2), np.float32)
    for i, (curve, (lo, hi, st), g) in enumerate(p["beds"]):
        mid = loop_noise(sec, curve, seed + 50 * i)
        for c in range(2):                                               # partly the same in both ears, partly not
            x = 0.55 * mid + 0.83 * loop_noise(sec, curve, seed + 50 * i + 7 + c)
            out[:, c] += x * loop_curve(sec, lo, hi, st, seed + 9 * i + (c if name != "sea" else 0)) * g
    for i, f in enumerate(p.get("hum", ())):
        f = round(f * sec) / sec
        x = np.sin(TAU * f * np.arange(n) / SR) * loop_curve(sec, 0.6, 1.0, 5, seed + 70 + i) * 0.35 / (i + 1)
        out += np.stack([x, np.roll(x, 180)], -1)
    air = sy.valley(1.2, 33, 4500) * p.get("far", 0.35)
    def add(a, t, g, pan):
        a = sy.reverb(np.vstack([stereo(a, pan), np.zeros((SR, 2), np.float32)]), air)[:len(a) + SR] * 0.10 + np.vstack([stereo(a, pan), np.zeros((SR, 2), np.float32)])
        wrap(out, a, t, g)
    spots = lambda k: (np.arange(k) + r.uniform(0.1, 0.9, k)) / max(k, 1) * sec
    for t in spots(p.get("birds", 0)):
        add(_chirp(int(r.integers(1e6))), t, r.uniform(0.10, 0.34), r.uniform(-0.9, 0.9))
    for q in range(p.get("crickets", 0)):
        f, gap, g, pan = r.uniform(3700, 4900), r.uniform(0.34, 0.62), r.uniform(0.06, 0.16), r.uniform(-0.9, 0.9)
        k = max(1, int(round(sec / gap)))
        c = _cricket(seed + q, f)
        for i in range(k):
            if (i // 14 + q) % 4 != 3:
                wrap(out, c, i * sec / k, g * r.uniform(0.7, 1), pan)
    for t in spots(p.get("drips", 0)):
        add(sy.gloop(r.uniform(650, 1500), r.uniform(0.05, 0.09)), t, r.uniform(0.3, 0.7), r.uniform(-0.8, 0.8))
    for t in spots(p.get("bubbles", 0)):
        add(bubbles(1.5, int(r.integers(1e6)), 0.6).mean(1), t, r.uniform(0.3, 0.6), r.uniform(-0.7, 0.7))
    for t in spots(p.get("horns", 0)):
        add(band(honk(3, int(r.integers(99))).mean(1), 250, 1100), t, r.uniform(0.15, 0.28), r.uniform(-0.8, 0.8))
    for t in spots(p.get("beeps", 0)):
        add(beep(1, int(r.integers(99))), t, r.uniform(0.06, 0.12), r.uniform(-0.8, 0.8))
    for t in spots(p.get("bees", 0)):
        d = T(2.2)
        add(band(np.sign(np.sin(osc(205 + 14 * np.sin(TAU * 1.1 * d + r.random() * 6)))), 180, 1600) * np.sin(np.pi * d / 2.2) ** 2 * 0.3, t, r.uniform(0.12, 0.22), r.uniform(-0.8, 0.8))
    for t in spots(p.get("gulls", 0)):
        d = T(0.5)
        add(band(np.sin(osc(line(d, (0, 1150), (0.12, 1700), (0.5, 1050)))) + 0.5 * np.sin(2 * osc(line(d, (0, 1150), (0.12, 1700), (0.5, 1050)))), 700, 5000) * np.sin(np.pi * d / 0.5) ** 0.7, t, r.uniform(0.12, 0.22), r.uniform(-0.9, 0.9))
    for t in spots(p.get("owl", 0)):
        d = T(0.32)
        o = np.sin(osc(line(d, (0, 390), (0.1, 420), (0.32, 370)))) * np.sin(np.pi * d / 0.32)
        add(mix((0, 0.7, o), (0.5, 1.0, o)).mean(1), t, 0.30, r.uniform(-0.8, 0.8))
    for _ in range(int(p.get("drops", 0) * sec)):
        k = int(r.uniform(0.002, 0.007) * SR)
        wrap(out, np.random.default_rng(int(r.integers(1e9))).standard_normal(k) * np.hanning(k), r.uniform(0, sec), r.uniform(0.2, 1.1), r.uniform(-1, 1))
    from .mix import lufs
    _beds[name, seed] = out * np.float32(10 ** ((-18 - lufs(out)) / 20))                  # as loud as everything else before its gain
    return _beds[name, seed]


def _weather(name, seconds, s):
    sec = float(np.clip(seconds or 3.0, 0.8, 120))
    bed = ambience(name)
    i = (np.arange(int(sec * SR)) + int(_rng(s).integers(len(bed)))) % len(bed)
    t = T(sec)[:len(i)]
    return bed[i] * (ramp(t, min(0.6, sec / 4)) * tail(t, sec, min(0.8, sec / 3)))[:, None].astype(np.float32)


def echo(name):
    """How a place answers: impulse response and strength for the mixer."""
    sec, die, dark, g = ROOMS.get(place(name) or "meadow", ROOMS["meadow"])
    if (place(name) or "") == "wind":
        return sy.valley(), g
    t = T(sec)
    rng = np.random.default_rng(int(sec * 100))
    ir = np.stack([band(rng.standard_normal(len(t)), 160, dark) for _ in range(2)], -1) * (np.exp(-t * die) * ramp(t, 0.004) * tail(t, sec, sec * 0.2))[:, None]
    for d, a, p in ((0.011, 0.9, 0), (0.017, 0.8, 1), (0.029, 0.6, 0), (0.037, 0.5, 1)):                                   # the nearest walls
        ir[int(d * SR * (1 + sec / 3)), p] += a * 4
    return (ir / np.sqrt((ir ** 2).sum(0).mean())).astype(np.float32), g


# ================================================================ music

BAND = "Instrumental. The music starts immediately on the first beat, keeps a steady tempo and one clear mood all the way, and ends with a short clear final chord. Original composition for an animated cartoon."
MOODS = {  # the wish for ElevenLabs, and the arrangement our own little band plays without it
    "happy": ("Cheerful sunny cartoon score, ukulele, glockenspiel, hand claps, whistling melody, 120 BPM, C major.", dict(bpm=120, root=60, scale="major", prog=(0, 4, 5, 3), lead="marimba", second="flute", comp="off", chords="pizz", drums="light")),
    "playful": ("Playful mischievous cartoon score, tiptoe pizzicato strings, bassoon and clarinet jokes, xylophone, light percussion, 126 BPM, C major.", dict(bpm=126, root=60, scale="major", prog=(0, 0, 3, 4, 0, 5, 1, 4), lead="clarinet", second="marimba", comp="tip", chords="pizz", drums="wood", rhythm=("x.x.x.x.", "xx.xx...", "x..xx.x.", "x.x.x...")), ),
    "funny": ("Silly slapstick comedy cartoon music, tuba oom-pah, kazoo, xylophone, slide whistle flavour, bouncy, 132 BPM, F major.", dict(bpm=132, root=53, scale="mixo", prog=(0, 0, 4, 0, 3, 3, 4, 0), lead="clarinet", comp="off", chords="pizz", drums="wood", swing=0.06, rhythm=("x.xxx.x.", "x.x.xx..", "xx.x.xx.", "x...x..."))),
    "adventure": ("Bold orchestral adventure theme for an animated feature film, French horns, driving strings, bright percussion, 128 BPM, D major.", dict(air=1.8, bpm=128, root=50, scale="mixo", prog=(0, 0, 6, 3, 0, 4, 3, 4), lead="brass", second="strings", comp="ost", chords="spicc", low="eighth", drums="epic", high=12, hum="strings", rhythm=("x...x.xx", "x...x...", "x.x.x.x.", "x......."))),
    "action": ("High energy cartoon superhero action music, driving drums, electric guitar riffs, synth bass and brass hits, 150 BPM, E minor.", dict(air=1.9, bpm=150, root=52, scale="minor", prog=(0, 0, 5, 6, 0, 0, 3, 4), lead="lead", second="brass", comp="ost", chords="spicc", low="eighth", bass="synbass", drums="drive", rhythm=("x..x..x.", "x.xx.x..", "x..x.xxx", "x...x..."))),
    "chase": ("Frantic comic chase music for a cartoon, fast strings, xylophone runs, snare rolls, 168 BPM, A minor.", dict(air=1.5, bpm=168, root=57, scale="harmonic", prog=(0, 0, 4, 0, 3, 0, 4, 4), lead="marimba", second="spicc", comp="off", chords="spicc", low="eighth", drums="march", rhythm=("xxxxxxxx", "x.xxx.xx", "xxxxx.x.", "x.x.xxxx"))),
    "tense": ("Tense suspense underscore for an animated film, ticking percussion, low pulsing strings, 96 BPM, D minor.", dict(bpm=96, root=50, scale="phrygian", prog=(0, 0, 1, 0), lead="celesta", comp="long", chords="strings", low="eighth", drums="clock", density=0.45, rhythm=("x...x...", "x.......", "x.....x.", "x......."))),
    "spooky": ("Spooky but funny haunted cartoon music, theremin, creaky pizzicato, celesta, 104 BPM, C minor.", dict(bpm=104, root=48, scale="harmonic", prog=(0, 5, 0, 4), lead="theremin", second="celesta", comp="tip", chords="pizz", drums="clock", high=24, rhythm=("x...x...", "x..x....", "x.x.x...", "x......."))),
    "sad": ("Sad gentle emotional piano and solo cello for an animated film, slow, 66 BPM, A minor.", dict(air=1.3, bpm=66, root=57, scale="minor", prog=(0, 5, 2, 6), lead="flute", comp="arp", chords="harp", low="long", drums="none", hum="strings", density=0.8, rhythm=("x...x...", "x..xx...", "x...x.x.", "x......."))),
    "tender": ("Warm tender heartfelt music for an animated film, soft piano, harp, strings, 76 BPM, F major.", dict(air=1.4, bpm=76, root=53, scale="major", prog=(0, 4, 5, 3), lead="flute", comp="arp", chords="harp", low="long", drums="none", hum="pad", rhythm=("x...x.x.", "x..xx...", "x.x.x...", "x......."))),
    "epic": ("Epic heroic orchestral trailer music for an animated film, big drums, choir, brass, 110 BPM, D minor.", dict(air=1.8, bpm=110, root=50, scale="minor", prog=(0, 5, 2, 6), lead="brass", second="strings", comp="stab", chords="brass", low="eighth", drums="epic", hum="strings", rhythm=("x...x...", "x..x..x.", "x...x.x.", "x......."))),
    "mystery": ("Curious mysterious music for an animated film, celesta, soft strings, bass clarinet, 88 BPM, E minor.", dict(air=1.6, bpm=88, root=52, scale="dorian", prog=(0, 3, 0, 1), lead="celesta", comp="arp", chords="harp", low="long", drums="none", hum="pad", density=0.7, rhythm=("x..x..x.", "x...x...", "x.x..x..", "x......."))),
    "calm": ("Calm peaceful nature music for an animated film, soft flute, harp, warm pads, 72 BPM, G major.", dict(air=1.3, bpm=72, root=55, scale="lydian", prog=(0, 1, 0, 4), lead="flute", comp="arp", chords="harp", low="long", drums="none", hum="pad", density=0.7, rhythm=("x...x...", "x..x....", "x...x.x.", "x......."))),
    "party": ("Fun upbeat dance party music for a kids cartoon, four on the floor beat, claps, bright synths, funky bass, 124 BPM, G major.", dict(bpm=124, root=55, scale="mixo", prog=(0, 0, 3, 6), lead="lead", second="marimba", comp="stab", chords="marimba", low="eighth", bass="synbass", drums="party", rhythm=("x.x.xx.x", "xx.x.x..", "x.xx.xx.", "x.x.x..."))),
    "villain": ("Comic villain theme for a cartoon, sneaky low brass, tuba, harpsichord, staccato strings, 108 BPM, C minor.", dict(air=1.3, bpm=108, root=48, scale="harmonic", prog=(0, 0, 5, 4), lead="brass", second="clarinet", comp="tip", chords="pizz", low="oompah", drums="march", rhythm=("x..xx...", "x.x.x...", "x..x..x.", "x...x..."))),
    "space": ("Wondrous science fiction space music for an animated film, shimmering synth arpeggios, deep pads, 92 BPM, B minor.", dict(air=1.6, bpm=92, root=47, scale="dorian", prog=(0, 5, 3, 0), lead="theremin", second="celesta", comp="arp", chords="celesta", low="long", bass="synbass", drums="heart", hum="pad", high=24, density=0.6, rhythm=("x...x...", "x.......", "x..x....", "x......."))),
    "lullaby": ("Soft lullaby music box with warm strings, 68 BPM, C major.", dict(bpm=68, root=60, scale="major", prog=(0, 3, 0, 4), lead="celesta", comp="arp", chords="harp", low="long", drums="none", hum="pad", rhythm=("x..xx...", "x...x...", "x..xx.x.", "x......."))),
    "victory": ("Triumphant victory fanfare and celebration for a cartoon, brass, timpani, bells, 132 BPM, B flat major.", dict(air=1.35, bpm=132, root=58, scale="major", prog=(0, 3, 4, 0), lead="brass", second="bell", comp="stab", chords="brass", low="oompah", drums="march", high=0, rhythm=("x.xxx...", "x...x...", "x.x.x.xx", "x......."))),
}
MOOD_LIKE = dict(cheerful="happy", joyful="happy", sunny="happy", upbeat="happy", comedy="funny", silly="funny", slapstick="funny", goofy="funny", comic="funny", mischief="playful", sneaky="playful", cute="playful", sneak="playful", fight="action", battle="action", hero="action", superhero="action", exciting="adventure", journey="adventure",
                 suspense="tense", danger="tense", scary="spooky", horror="spooky", haunted="spooky", emotional="sad", crying="sad", romantic="tender", love="tender", warm="tender", heroic="epic", trailer="epic", mysterious="mystery", curious="mystery", wonder="mystery", magical="mystery", magic="mystery", peaceful="calm", relaxed="calm", nature="calm",
                 dance="party", disco="party", evil="villain", scifi="space", alien="space", sleep="lullaby", sleepy="lullaby", win="victory", triumph="victory", celebration="victory")
SONG = 60.0                                                              # seconds of a library piece


def mood(name):
    """The mood a word stands for, or None when it is a description of its own."""
    n = str(name or "").lower().strip()
    return n if n in MOODS else MOOD_LIKE.get(n)


def wish(name, seconds):
    """(prompt, seconds) for ElevenLabs. A mood is always the same library piece; a description gets a piece as long as it needs, in round steps."""
    m = mood(name)
    if m:
        return f"{MOODS[m][0]} {BAND}", SONG
    return f"{name.strip().rstrip('.')}. {BAND}", next(s for s in (10, 20, 30, 45, 60, 90) if s >= min(seconds, 90))


def score(name, seconds, ending=True, seed=1, ring=None):
    """Our own band plays a mood (or whatever mood a description seems to ask for). ring: seconds between the last chord and the end."""
    m = mood(name)
    if m is None:
        words = [w.strip(".,;:!").lower() for w in str(name).split()]
        m = next((mood(w) for w in words if mood(w)), "playful")
    k = (m, round(seconds, 2), ending, seed, ring)
    if k not in _scores:
        if len(_scores) > 8:
            _scores.clear()
        _scores[k] = sy.compose(seconds, ending=ending, seed=seed + sum(map(ord, m)), ring=ring, **MOODS[m][1])
    return _scores[k]


_scores = {}


# ================================================================ voices without words

VOICE_SOUNDS = {  # name: (what the voice is asked to say, usual seconds). Spoken like any other line, so the lips move too.
    "giggle": ("[giggles] Hehehehe!", 1.2), "laugh": ("[laughs hard] Ahahahaha!", 1.8), "evil_laugh": ("[evil laugh] Mwahahahaha!", 2.2), "chuckle": ("[chuckles] Heh heh heh.", 1.0), "snicker": ("[snickering, trying not to laugh] Pff… hihihi!", 1.3),
    "gasp": ("[gasps] Haah!", 0.7), "scream": ("[screaming in panic] Aaaaaaah!", 1.5), "wow": ("[amazed] Wooooow!", 1.1), "uh_oh": ("[nervous] Uh-oh…", 0.9), "hmm": ("[thinking] Hmmmm…", 1.1), "huh": ("[confused] Huh?", 0.5), "ooh": ("[curious] Ooooh!", 0.9), "aha": ("[has an idea] Aha!", 0.6),
    "yay": ("[overjoyed] Yaaaay!", 1.1), "yahoo": ("[shouting with joy] Yahoooo!", 1.3), "cry": ("[crying loudly] Waaaah! Waaaah!", 2.2), "sob": ("[sobbing quietly] Hic… hu hu hu…", 1.8), "whimper": ("[whimpering, scared] Mmm-mm-mm…", 1.3), "grunt": ("[grunts] Hmph!", 0.5), "effort": ("[straining, pulling hard] Nnnnngggh!", 1.4),
    "pain": ("[in pain] Ow! Ow ow ow!", 1.2), "ouch": ("[in pain] Ouch!", 0.6), "phew": ("[relieved exhale] Phewww…", 1.0), "sigh": ("[long tired sigh] Haaaah…", 1.3), "yawn": ("[yawning] Aaaaah-haaah…", 1.8), "snore": ("[snoring] Hhhhrrrr… shooo… Hhhhrrrr… shooo…", 3.0), "sneeze": ("[about to sneeze] Ah… aah… [sneezes loudly] CHOO!", 1.8),
    "cough": ("[coughs] Ahem, ahem!", 0.9), "burp": ("[burps] Buuurp!", 0.8), "slurp": ("[slurping noisily] Sssllluuurp!", 1.0), "munch": ("[munching with a full mouth] Nom nom nom nom!", 1.4), "yum": ("[delighted, tasting food] Mmmmm!", 1.0), "yuck": ("[disgusted] Eeeew! Bleh!", 1.1), "gulp": ("[gulps nervously] Gulp.", 0.6), "shiver": ("[teeth chattering, freezing] Brrrrr-r-r-r!", 1.3),
    "blah": ("[chattering happily in a made-up language] Bala-bala bibbo, nana poka-poka, didi mu!", 2.4), "blah_ask": ("[asking a question in a made-up language] Bibbo nana poka?", 1.2), "blah_angry": ("[scolding angrily in a made-up language] Baka-taka-ta! Mubba dubba GRAH!", 2.0), "whisper": ("[whispering in a made-up language] Psst… biboo, nana, shhh.", 1.6),
    "growl": ("[growling angrily] Grrrrrrr!", 1.2), "roar": ("[roaring] RAAAAAH!", 1.4), "squeak": ("[tiny high squeak] Eek!", 0.4), "sing": ("[singing sweetly] La la la la laaa!", 1.8), "hum": ("[humming happily] Hm hm hmmm, hm hm hmmm.", 2.0), "whistle": ("[whistles a happy tune]", 2.0), "shh": ("[whispering] Shhhhh!", 0.7), "hey": ("[calling out] Hey!", 0.5),
    "bye": ("[cheerful] Bye-bye!", 0.8), "no": ("[shocked] Nooooo!", 1.2), "yes": ("[triumphant] Yes!", 0.6), "battle_cry": ("[heroic battle cry] Hiiiyaaaah!", 1.2), "charge": ("[straining, gathering power] Hnnnnnnngh… HAAAAH!", 2.0),
}


def voice_sound(name, voice=None, pitch=0.0):
    """(text, usual seconds) to be spoken by speech.line(). voice and pitch are only passed through for the caller: (text, seconds, voice, pitch)."""
    if name not in VOICE_SOUNDS:
        raise KeyError(f"No voice sound '{name}'. There is: {', '.join(VOICE_SOUNDS)}")
    text, sec = VOICE_SOUNDS[name]
    return (text, sec) if voice is None else (text, sec, voice, pitch)
