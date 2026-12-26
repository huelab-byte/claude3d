"""Cartoon sounds made from nothing but numbers. Every function returns float audio (samples, 2) at 48 kHz.

Use these for the crisp, exactly timed sounds (pop, boing, ting, slide whistle, giant steps) and ElevenLabs
for the organic ones (snow, breath, creatures).
"""
import numpy as np
from scipy.signal import butter, oaconvolve, sosfilt

SR = 48000
TAU = 2 * np.pi


# ---------------------------------------------------------------- building blocks

def T(sec):
    return np.arange(int(sec * SR)) / SR


def band(x, lo=None, hi=None, order=2):
    if lo and hi:
        s = butter(order, [lo, hi], "band", fs=SR, output="sos")
    elif lo:
        s = butter(order, lo, "high", fs=SR, output="sos")
    else:
        s = butter(order, hi, "low", fs=SR, output="sos")
    return sosfilt(s, x, axis=0)


def noise(sec, seed=0):
    return np.random.default_rng(seed).standard_normal(int(sec * SR))


def osc(freq):
    """Phase of an oscillator whose pitch may change over time."""
    return TAU * np.cumsum(freq) / SR


def ramp(t, a):
    """Fade-in over `a` seconds (no clicks)."""
    return np.clip(t / max(a, 1e-5), 0, 1)


def tail(t, sec, d=0.02):
    return np.clip((sec - t) / d, 0, 1)


def stereo(x, pan=0.0, width=0.0, seed=0):
    """Mono -> stereo. `width` adds a very short decorrelated echo on one side."""
    a = (np.clip(pan, -1, 1) + 1) * np.pi / 4
    L, R = x * np.cos(a) * 1.414, x * np.sin(a) * 1.414
    if width:
        k = int(0.011 * SR)
        d = np.concatenate([np.zeros(k), x])[:len(x)] * width
        L, R = L + d, R - d
    return np.stack([L, R], -1).astype(np.float32)


def mix(*parts):
    """Layer sounds: each is an array or (start seconds, gain, array)."""
    parts = [p if isinstance(p, tuple) else (0.0, 1.0, p) for p in parts]
    n = max(int(s * SR) + len(a) for s, _, a in parts)
    out = np.zeros((n, 2), np.float32)
    for s, g, a in parts:
        a = stereo(a) if a.ndim == 1 else a
        i = int(s * SR)
        out[i:i + len(a)] += g * a
    return out


def warm(x, drive=1.5):
    return np.tanh(x * drive) / np.tanh(drive)


# ---------------------------------------------------------------- pitched bits

NOTE = {n: i for i, n in enumerate(("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"))}


def hz(name):
    """'A4' -> 440.0"""
    return 440.0 * 2 ** ((NOTE[name[:-1]] - 9) / 12 + int(name[-1]) - 4)


def bell(f, sec=1.6, bright=1.0):
    """Glockenspiel."""
    t = T(sec)
    y = sum(a * np.sin(TAU * f * r * t + r) * np.exp(-t * d) for r, a, d in ((1, 1.0, 3.2), (2.756, 0.45 * bright, 6.5), (5.404, 0.22 * bright, 12), (8.93, 0.08 * bright, 22)))
    return y * ramp(t, 0.0008) * tail(t, sec, 0.05) * 0.5


def pluck(f, sec=0.6, soft=0.5, seed=1):
    """Pizzicato string (Karplus-Strong with a wooden body)."""
    n, p = int(sec * SR), int(round(SR / f))
    rng = np.random.default_rng(seed)
    burst = band(rng.uniform(-1, 1, p), hi=min(9000, f * 14))
    k = 0.5 + 0.0 * soft
    y = np.zeros(n + p)
    y[:p] = burst
    g = 0.985 ** (f / 220) * (0.993 - 0.012 * soft)
    for i in range(p, n + p, p):  # one period at a time
        a = y[i - p:i]
        b = np.concatenate([[y[i - p - 1] if i > p else 0.0], a[:-1]])
        m = min(p, n + p - i)
        y[i:i + m] = (g * ((1 - k) * a + k * b))[:m]
    t = T(sec)
    body = band(y[:n], 90, 420) * 0.9 + y[:n]
    return body * ramp(t, 0.001) * tail(t, sec, 0.08) * 0.8


def brass(freqs, sec, bright=1800.0, attack=0.03):
    """A blunt low-brass chord."""
    t = T(sec)
    y = 0
    for i, f in enumerate(freqs):
        for c in (-4, 0, 5):
            ph = osc(np.full(len(t), f * 2 ** (c / 1200)))
            y = y + sum(np.sin(k * ph + i) / k for k in range(1, 16) if k * f < 9000)
    y = band(y, hi=bright, order=2) * ramp(t, attack) * np.exp(-t * 1.6) * tail(t, sec, 0.15)
    return warm(y / (3 * len(freqs)), 1.6)


# ---------------------------------------------------------------- cartoon toolbox

def boing(sec=0.75, f=150, wob=10.5):
    t = T(sec)
    w = np.exp(-3.2 * t) * np.sin(TAU * (wob * t - 2.0 * t ** 2))
    ph = osc(f * (1 + 0.34 * w))
    centre = 900 + 1000 * w + 250
    y = sum(np.sin(k * ph) * np.exp(-((k * f - centre) / 520) ** 2) for k in range(1, 22)) + 0.5 * np.sin(ph)
    return y * ramp(t, 0.003) * np.exp(-3.6 * t) * tail(t, sec) * 0.35


def pop(size=1.0):
    """A cork leaving a bottle."""
    t = T(0.22)
    ph = osc(260 / size + 900 / size * (1 - np.exp(-t * 42)))
    body = np.sin(ph) * np.exp(-t * 34) * ramp(t, 0.0015)
    air = band(noise(0.22, 3), 700, 5200) * np.exp(-t * 95) * 0.55
    room = band(noise(0.22, 4), 300 / size, 620 / size, 2) * np.exp(-t * 26) * 0.8
    return warm(1.15 * body + air + room, 1.4)


def gloop(f=260, sec=0.13):
    """One wet bubble."""
    t = T(sec)
    return np.sin(osc(f * (1 + 1.9 * (t / sec) ** 1.6))) * np.sin(np.pi * np.clip(t / sec, 0, 1)) ** 0.7 * np.exp(-t * 6) * 0.8


def whistle(f0, f1, sec, vib=6.0, depth=0.012, curve=1.0):
    """Slide whistle."""
    t = T(sec)
    u = (t / sec) ** curve
    f = f0 * (f1 / f0) ** u * (1 + depth * np.sin(TAU * vib * t))
    ph = osc(f)
    y = np.sin(ph) + 0.16 * np.sin(2 * ph) + 0.05 * np.sin(3 * ph)
    y = y + 0.05 * band(noise(sec, 5), 1500, 7000)
    return y * ramp(t, 0.02) * tail(t, sec, 0.03) * 0.45


def tick(f=1900, sec=0.09):
    """Tiny wooden tick: a cartoon blink."""
    t = T(sec)
    return (np.sin(TAU * f * t) * np.exp(-t * 75) + 0.5 * np.sin(TAU * f * 2.42 * t) * np.exp(-t * 130)) * ramp(t, 0.0006) * 0.7


def sparkle(sec=1.1, notes=("E6", "G6", "B6", "D7", "E7", "G7", "B7"), seed=2):
    rng = np.random.default_rng(seed)
    parts = [(0.055 * i ** 0.92, 0.34 * (0.85 ** i), stereo(bell(hz(n), 1.0), rng.uniform(-0.7, 0.7))) for i, n in enumerate(notes)]
    t = T(sec)
    air = band(noise(sec, seed), 8500, 15000) * np.sin(np.pi * np.clip(t / sec, 0, 1)) ** 2 * (0.6 + 0.4 * np.sin(TAU * 17 * t)) * 0.05
    return mix(*parts, stereo(air, 0, 0.8))


def whoosh(sec, f0=300, f1=2600, peak=0.6, q=0.7, seed=6):
    """Air rushing past, its colour sliding from f0 to f1."""
    t = T(sec)
    u = t / sec
    x = noise(sec, seed)
    out, k = np.zeros(len(t)), np.log(f0) + (np.log(f1) - np.log(f0)) * u
    for c in np.linspace(np.log(min(f0, f1)), np.log(max(f0, f1)), 9):
        out += band(x, np.exp(c) * 0.75, np.exp(c) * 1.35) * np.exp(-((k - c) / q) ** 2)
    e = np.where(u < peak, (u / peak) ** 2, ((1 - u) / (1 - peak)) ** 1.4)
    return out * e * 0.6


def thump(size=1.0, seed=7):
    """A footstep you feel in your stomach."""
    sec = 1.1
    t = T(sec)
    sub = np.sin(osc(34 + 52 * np.exp(-t * 16))) * np.exp(-t * 4.6)
    knock = np.sin(osc(95 + 80 * np.exp(-t * 40))) * np.exp(-t * 17) * 0.6
    snow = band(noise(sec, seed), 500, 5200) * np.exp(-t * 20) * (0.6 + 0.4 * np.abs(band(noise(sec, seed + 1), hi=160)) * 6) * 0.10
    rumble = band(noise(sec, seed + 2), 28, 120) * np.exp(-t * 3.4) * 1.1
    y = warm((sub * 1.2 + knock + rumble * 0.6) * ramp(t, 0.002), 1.8) + snow
    return y * tail(t, sec, 0.2) * size


def impact(chord=("D1", "A1", "D2", "D#2", "A2"), sec=1.9):
    """The big scary reveal: drum, brass and a sub drop."""
    t = T(sec)
    boom = np.sin(osc(30 + 70 * np.exp(-t * 9))) * np.exp(-t * 2.6)
    skin = band(noise(sec, 9), 60, 900) * np.exp(-t * 13) * 0.8
    air = band(noise(sec, 10), 1500, 9000) * np.exp(-t * 7) * 0.12
    b = brass([hz(n) for n in chord], sec, 1500, 0.012)
    return mix(stereo(warm(1.2 * boom + skin, 1.6) * tail(t, sec, 0.3)), stereo(air, 0, 0.9), stereo(b * 0.75, 0, 0.5))


def creak(sec, f0=55, f1=130, tones=(420, 980, 2100), seed=11):
    """Something bending that would rather not: stick-slip pulses through a woody body."""
    t = T(sec)
    rng = np.random.default_rng(seed)
    f = f0 * (f1 / f0) ** ((t / sec) ** 1.3) * (1 + 0.10 * band(noise(sec, seed), hi=9) * 25)
    ph = osc(np.clip(f, 20, 600)) / TAU
    hits = np.nonzero(np.diff(np.floor(ph)) > 0)[0]
    x = np.zeros(len(t))
    x[hits] = rng.uniform(0.55, 1.0, len(hits))
    y = sum(band(x, c * 0.93, c * 1.07) * g for c, g in zip(tones, (9, 8, 6)))
    return y * np.sin(np.pi * np.clip(t / sec, 0, 1)) ** 0.35 * tail(t, sec, 0.03) * 1.1


def drumroll(sec, seed=13):
    """Snare and timpani, from a whisper to a roar, stopping dead."""
    n = int(sec * SR)
    out = np.zeros(n + SR)
    rng = np.random.default_rng(seed)
    t = T(0.12)
    beat = 0.0
    while beat < sec - 0.02:
        u = beat / sec
        k = (0.10 + 0.90 * u ** 1.8) * rng.uniform(0.85, 1.0)
        hit = band(rng.standard_normal(len(t)), 900, 8500) * np.exp(-t * 55) * 0.55 + np.sin(TAU * rng.uniform(182, 194) * t) * np.exp(-t * 48) * 0.6
        i = int(beat * SR)
        out[i:i + len(t)] += k * hit
        beat += rng.uniform(0.031, 0.037)
    t = T(sec)
    timp = np.sin(osc(np.full(n, 98.0)) + 0.3 * np.sin(TAU * 196 * t)) * (0.7 + 0.3 * np.sin(TAU * 15 * t)) * (t / sec) ** 2
    return (out[:n] + 0.9 * timp) * tail(t, sec, 0.008) * 0.6


def ice_word(i=0, root=("C5", "E5", "G5", "C6")):
    """A heavy letter block of ice landing."""
    t = T(0.5)
    thud = np.sin(osc(60 + 90 * np.exp(-t * 30))) * np.exp(-t * 11)
    chip = band(noise(0.5, 20 + i), 2500, 11000) * np.exp(-t * 38) * 0.35
    return mix((0, 0.9, warm(thud, 1.5)), (0, 0.6, stereo(chip, 0, 0.6)), (0.004, 0.42, stereo(bell(hz(root[i % len(root)]), 1.2), (-0.35, 0.35)[i % 2])))


def tremble(sec, f0=110.0, f1=220.0, voices=7, rate=13, rise=2.0, seed=12):
    """Tremolo strings creeping upwards."""
    t = T(sec)
    rng = np.random.default_rng(seed)
    out = np.zeros((len(t), 2))
    for i in range(voices):
        det = 2 ** (rng.normal(0, 7) / 1200)
        ph = osc(f0 * (f1 / f0) ** ((t / sec) ** 1.15) * det * (1 + 0.003 * np.sin(TAU * rng.uniform(4.5, 6) * t + i)))
        y = sum(np.sin(k * ph + rng.random() * 6) / k for k in range(1, 18) if k * max(f0, f1) < 11000)
        y *= 0.62 + 0.38 * np.sin(TAU * rate * rng.uniform(0.94, 1.06) * t + rng.random() * 6)
        out += stereo(y, rng.uniform(-0.8, 0.8))
    out = band(out, 120, 4200) * (((t / sec) ** rise) * ramp(t, 0.05) * tail(t, sec, 0.03))[:, None]
    return (out / voices * 0.8).astype(np.float32)


def valley(sec=1.9, seed=30, dark=5200):
    """Impulse response of a snowy valley: a soft early slap from the cliffs and a gentle tail."""
    t = T(sec)
    rng = np.random.default_rng(seed)
    ir = np.stack([band(rng.standard_normal(len(t)), 180, dark) for _ in range(2)], -1) * np.exp(-t * 4.2)[:, None] * ramp(t, 0.03)[:, None] * 0.6
    for d, g, p in ((0.041, 0.7, 0), (0.083, 0.5, 1), (0.127, 0.42, 0), (0.21, 0.30, 1)):
        ir[int(d * SR), p] += g * 9
        ir[int(d * SR * 1.06), 1 - p] += g * 5
    return (ir / np.sqrt((ir ** 2).sum(0).mean())).astype(np.float32)


def reverb(x, ir):
    return np.stack([oaconvolve(x[:, c], ir[:, c]) for c in range(2)], -1).astype(np.float32)



# ---------------------------------------------------------------- struck bodies, breath and voices without words

def hit(t, attack=0.0015, decay=20.0):
    """The shape of anything that is struck: quick on, dying away."""
    return ramp(t, attack) * np.exp(-t * decay)


def modes(freqs, decays, gains=None, sec=0.4, attack=0.0008, seed=0):
    """A struck object: a handful of tones that ring for different times (wood, metal, glass, stone)."""
    t = T(sec)
    ph = np.random.default_rng(seed).uniform(0, TAU, len(freqs))
    gains = np.ones(len(freqs)) if gains is None else gains
    y = sum(g * np.sin(TAU * f * t + p) * np.exp(-t * d) for f, d, g, p in zip(freqs, decays, gains, ph))
    return y * ramp(t, attack) * tail(t, sec, 0.02)


def grains(sec, n, lo, hi, decay=(120, 500), seed=0, shape=None):
    """Crunch, crackle, rubble: n tiny bursts of filtered noise. shape(u) says where in time they crowd (0..1 -> weight)."""
    rng = np.random.default_rng(seed)
    N = int(sec * SR)
    u = np.linspace(0, 1, 512)
    w = np.ones(512) if shape is None else np.maximum(shape(u), 1e-6)
    at = np.interp(rng.random(n), np.cumsum(w) / w.sum(), u) * (sec - 0.01)
    x = np.zeros(N + SR // 10)
    for a, g, d in zip(at, rng.uniform(0.25, 1, n) ** 1.6, rng.uniform(*decay, n)):
        k = int(min(0.06, 5 / d) * SR)
        i = int(a * SR)
        x[i:i + k] += rng.standard_normal(k) * np.exp(-np.arange(k) / SR * d) * g
    return band(x, lo, hi)[:N] * tail(T(sec), sec, 0.01)


VOWEL = dict(a=(800, 1200, 2600), ae=(660, 1700, 2500), e=(480, 1900, 2600), i=(300, 2300, 3000), o=(460, 850, 2500), u=(330, 800, 2300), m=(260, 1100, 2200))


def line(t, *points):
    """A curve through (time, value) points."""
    return np.interp(t, *zip(*points))


def throat(f0, sec, vowels, breath=0.15, rough=0.0, size=1.0, seed=0, vib=0.012):
    """A creature's voice without words. f0 and the vowels are lists of (seconds, value); size > 1 is a bigger body; rough adds a growl."""
    t = T(sec)
    f = line(t, *f0) * (1 + vib * np.sin(TAU * 5.6 * t) * ramp(t, 0.25))
    f = f * (1 + 0.012 * rough * band(noise(sec, seed + 3), hi=30) * 12)
    ph = osc(f)
    top = max(v for _, v in f0)
    y = sum(np.sin(k * ph + 0.3 * k) / k ** 0.9 for k in range(1, 48) if k * top < 9000)
    if rough:
        y = y * (1 + rough * 0.8 * np.sin(ph / 2 + 1)) * (1 + rough * 0.7 * np.sin(TAU * 27 * t + 2 * np.sin(TAU * 3.1 * t)))
    y = y + (breath * 5 + rough * 2) * noise(sec, seed)
    names, out = sorted({v for _, v in vowels}), 0
    for v in names:
        w = line(t, *[(a, float(b == v)) for a, b in vowels])
        F = [x / size for x in VOWEL[v]]
        out = out + w * sum(g * band(y, c * 0.88, c * 1.14, 1) for c, g in zip(F, (1.0, 0.65, 0.30)))
    return out * ramp(t, 0.02) * tail(t, sec, 0.05)


# ---------------------------------------------------------------- endless beds

def loop_noise(sec, curve, seed=0):
    """Noise that repeats without a seam. curve = (Hz, dB) points."""
    n = int(sec * SR)
    f = np.fft.rfftfreq(n, 1 / SR)
    F, D = zip(*curve)
    m = 10 ** (np.interp(np.log(np.maximum(f, 1)), np.log(F), D) / 20)
    m[0] = 0
    rng = np.random.default_rng(seed)
    x = np.fft.irfft(m * np.exp(1j * rng.uniform(0, TAU, len(f))) * rng.rayleigh(1, len(f)), n)
    return (x / x.std()).astype(np.float32)


def loop_curve(sec, lo, hi, step=1.5, seed=0):
    """A slowly wandering value between lo and hi that ends where it began."""
    k = max(2, int(round(sec / step)))
    v = np.random.default_rng(seed).uniform(0, 1, k)
    x = np.arange(int(sec * SR)) / SR / sec * k
    i = x.astype(int) % k
    u = x % 1
    u = u * u * (3 - 2 * u)
    return (lo + (hi - lo) * (v[i] * (1 - u) + v[(i + 1) % k] * u)).astype(np.float32)


def wrap(bed, a, t, gain=1.0, pan=0.0):
    """Lay a sound on an endless bed; what runs over the end comes in again at the beginning."""
    a = stereo(a, pan) if np.ndim(a) == 1 else a
    i = (int(t * SR) + np.arange(len(a))) % len(bed)
    np.add.at(bed, i, (a * gain).astype(bed.dtype))
    return bed


# ---------------------------------------------------------------- a small band: music without the internet

SCALE = dict(major=(0, 2, 4, 5, 7, 9, 11), minor=(0, 2, 3, 5, 7, 8, 10), harmonic=(0, 2, 3, 5, 7, 8, 11), dorian=(0, 2, 3, 5, 7, 9, 10),
             phrygian=(0, 1, 3, 5, 7, 8, 10), lydian=(0, 2, 4, 6, 7, 9, 11), mixo=(0, 2, 4, 5, 7, 9, 10))
midi = lambda m: 440.0 * 2 ** ((m - 69) / 12)


def _saw(f, t, det=(-6, 0, 7), top=7000, seed=0):
    rng = np.random.default_rng(seed)
    y = 0
    for c in det:
        g = f * 2 ** (c / 1200)
        p = rng.uniform(0, TAU)
        y = y + sum(np.sin(TAU * g * k * t + p * k) / k for k in range(1, max(2, min(28, int(top / g)))))
    return y / len(det)


def play(inst, m, sec, seed=0):
    """One note (MIDI number) of an instrument."""
    f = midi(m)
    if inst == "pizz":
        return pluck(f, max(0.35, min(sec + 0.25, 0.9)), 0.5, seed + 1)
    if inst == "marimba":
        return modes((f, 3.93 * f, 9.2 * f), (6.5, 17, 40), (1, 0.28, 0.07), 0.8, 0.0015) * 0.55
    if inst in ("bell", "celesta"):
        return bell(f, 1.5 if inst == "bell" else 1.0, 1.0 if inst == "bell" else 0.45)
    if inst == "harp":
        t = T(1.3)
        return sum(np.sin(TAU * f * k * t) * np.exp(-t * (2.4 + 1.5 * k)) / k ** 1.5 for k in range(1, 9) if k * f < 10000) * ramp(t, 0.002) * tail(t, 1.3, 0.1) * 0.5
    sec2 = sec + (0.12 if inst not in ("strings", "pad") else 0.35)
    t = T(sec2)
    end = np.clip((sec2 - t) / (sec2 - sec + 0.02), 0, 1) ** 1.5
    if inst == "flute":
        ph = osc(f * (1 + 0.006 * np.sin(TAU * 5.2 * t) * ramp(t, 0.35)))
        return (np.sin(ph) + 0.22 * np.sin(2 * ph) + 0.07 * np.sin(3 * ph) + 0.03 * band(noise(sec2, seed), 1500, 6000)) * ramp(t, 0.045) * end * 0.42
    if inst == "clarinet":
        ph = osc(f * (1 + 0.004 * np.sin(TAU * 4.8 * t) * ramp(t, 0.3)))
        return sum(np.sin(k * ph) / k ** 1.25 for k in (1, 3, 5, 7, 9) if k * f < 9000) * ramp(t, 0.03) * end * 0.38
    if inst == "strings":
        return band(_saw(f, t, (-9, -3, 4, 10), 6000, seed), 90, 2600) * ramp(t, 0.10) * end * (1 + 0.05 * np.sin(TAU * 5.4 * t)) * 0.42
    if inst == "spicc":                                                  # short bowed notes for action
        return band(_saw(f, t, (-7, 0, 8), 7000, seed), 100, 3400) * hit(t, 0.008, 9) * end * 0.65
    if inst == "pad":
        return band(_saw(f, t, (-11, -4, 5, 12), 3000, seed), 80, 900) * np.sin(np.clip(t / 0.5, 0, 1) * np.pi / 2) * end * 0.5
    if inst == "brass":
        y = _saw(f, t, (-5, 0, 6), 6500, seed)
        return warm(band(y, hi=900) * 0.6 + band(y, 300, 3000) * np.exp(-t * 3) * 0.8, 1.3) * ramp(t, 0.02) * end * 0.55
    if inst == "bass":
        return warm(np.sin(TAU * f * t) + 0.75 * np.sin(2 * TAU * f * t) * np.exp(-t * 4) + 0.32 * np.sin(3 * TAU * f * t) * np.exp(-t * 7) + 0.14 * np.sin(4 * TAU * f * t) * np.exp(-t * 9), 1.3) * hit(t, 0.006, 2.2) * end * 0.75
    if inst == "synbass":
        y = _saw(f, t, (0, 6), 3000, seed)
        return warm(band(y, hi=280) + band(y, 200, 1100) * np.exp(-t * 11) * 0.8, 1.6) * ramp(t, 0.004) * end * 0.7
    if inst == "lead":
        ph = osc(f * (1 + 0.006 * np.sin(TAU * 5.5 * t) * ramp(t, 0.2)))
        return band(sum(np.sin(k * ph) / k for k in range(1, 24, 2) if k * f < 8000) + 0.5 * np.sin(2 * ph), 150, 4200) * ramp(t, 0.01) * end * np.exp(-t * 1.2) * 0.34
    if inst == "theremin":
        ph = osc(f * (1 + 0.016 * np.sin(TAU * 5.8 * t) * ramp(t, 0.15)))
        return (np.sin(ph) + 0.12 * np.sin(2 * ph)) * ramp(t, 0.09) * end * 0.36
    raise KeyError(inst)


def drum(kind, seed=0):
    if kind == "kick":
        t = T(0.32)
        return np.sin(osc(46 + 95 * np.exp(-t * 38))) * hit(t, 0.002, 11) * 0.95
    if kind == "snare":
        t = T(0.24)
        return (band(noise(0.24, seed), 1400, 8500) * np.exp(-t * 24) * 0.5 + np.sin(TAU * 188 * t) * np.exp(-t * 28) * 0.5) * ramp(t, 0.001)
    if kind == "brush":
        t = T(0.16)
        return band(noise(0.16, seed), 2200, 8000) * np.sin(np.pi * np.clip(t / 0.16, 0, 1)) ** 0.7 * np.exp(-t * 13) * 0.5
    if kind == "hat":
        t = T(0.07)
        return band(noise(0.07, seed), 7000, 15000) * hit(t, 0.0008, 70) * 0.55
    if kind == "shaker":
        t = T(0.09)
        return band(noise(0.09, seed), 5000, 12000) * np.sin(np.pi * t / 0.09) ** 1.5 * 0.35
    if kind == "rim":
        return modes((1650, 2480, 820), (90, 130, 70), (0.6, 0.35, 0.5), 0.09)
    if kind == "wood":
        return modes((880, 2310), (48, 90), (0.8, 0.3), 0.14)
    if kind == "tom":
        t = T(0.42)
        return (np.sin(osc(88 + 62 * np.exp(-t * 22))) * np.exp(-t * 9) + band(noise(0.42, seed), 200, 1800) * np.exp(-t * 45) * 0.3) * ramp(t, 0.002) * 0.9
    if kind == "taiko":
        t = T(0.9)
        return (np.sin(osc(52 + 48 * np.exp(-t * 20))) * np.exp(-t * 5.5) + 0.5 * np.sin(osc(118 + 40 * np.exp(-t * 30))) * np.exp(-t * 11) + band(noise(0.9, seed), 250, 2600) * np.exp(-t * 38) * 0.35) * ramp(t, 0.002)
    if kind == "crash":
        t = T(1.6)
        return band(noise(1.6, seed), 3500, 14000) * hit(t, 0.002, 2.6) * tail(t, 1.6, 0.2) * 0.4
    if kind == "clap":
        t = T(0.2)
        e = sum(np.where(t > d, np.exp(-(t - d) * 160), 0) for d in (0, 0.009, 0.018)) + np.where(t > 0.026, np.exp(-(t - 0.026) * 26), 0) * 0.8
        return band(noise(0.2, seed), 900, 4200) * e * 0.4
    if kind == "tick":
        return tick(2300, 0.05)
    raise KeyError(kind)


DRUMS = {  # sixteen steps a bar; capital letters are louder
    "none": {}, "light": dict(shaker="x.x.X.x.x.x.X.x.", kick="X.......x.......", rim="....X.......X..."), "pop": dict(kick="X.....x.X.......", snare="....X.......X...", hat="x.x.x.x.x.x.x.x."),
    "party": dict(kick="X...X...X...X...", clap="....X.......X...", hat="..X...X...X...X.", shaker="xxxxxxxxxxxxxxxx"), "drive": dict(kick="X..X..X.X..X..X.", snare="....X.......X..x", hat="xxxxxxxxxxxxxxxx", tom="..............XX"),
    "epic": dict(taiko="X..x..X...X.x.x.", tom="......x.......xx"), "swing": dict(brush="....X..x....X..x", hat="X..xX..xX..xX..x", kick="X.......x......."), "march": dict(snare="X.xxX.x.X.xxX.xx", kick="X.......X......."),
    "clock": dict(tick="X...x...X...x..."), "heart": dict(taiko="X.x............."), "wood": dict(wood="X..x..x.X..x..x.", shaker="..x...x...x...x."),
}


def compose(sec, bpm=120, root=60, scale="major", prog=(0, 4, 5, 3), lead="marimba", second=None, comp="off", chords="pizz", low="oompah", bass="bass", drums="light", rhythm=("x.x.x.xx", "x..x.x..", "xx.x.x.x", "x...x..."),
            high=12, density=1.0, swing=0.0, ending=True, seed=1, hum=None, gains=None, ring=None, air=1.0):
    """A whole little piece, `sec` seconds long. The tempo gives way a little so that the last chord falls exactly `ring` seconds before the end."""
    G = dict(lead=0.54, second=0.32, chords=0.38, bass=0.40, drums=0.46, hum=0.25) | (gains or {})
    rng = np.random.default_rng(seed)
    beat = 60 / bpm
    ring = 0.0 if not ending else min(1.6 if ring is None else ring, 0.25 * sec)
    bars = max(1, int(round((sec - ring) / (4 * beat))))
    beat = (sec - ring) / (4 * bars)
    out = np.zeros((int((sec + 2.5) * SR), 2), np.float32)
    S, memo = SCALE[scale], {}

    def add(kind, a, t, g, pan):
        i = int(t * SR)
        a = a[:max(0, len(out) - i)]
        w = np.array([np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)]) * 1.414 * g
        out[i:i + len(a)] += (a[:, None] * w).astype(np.float32)

    def note(inst, m, t, d, g, pan=0.0):
        k = (inst, int(m), round(d, 2))
        if k not in memo:
            memo[k] = play(inst, int(m), round(d, 2), int(m)).astype(np.float32)
        add(inst, memo[k], t, g * float(rng.uniform(0.88, 1.0)), pan)

    deg = lambda d: S[d % 7] + 12 * (d // 7)                              # scale step -> semitones
    chord = lambda c: [root + deg(c), root + deg(c + 2), root + deg(c + 4)]
    at = lambda b, s: (b * 4 + s / 4 + (swing if s % 4 == 2 else 0)) * beat     # bar and sixteenth -> seconds
    shapes = [[int(x) for x in rng.choice([-3, -2, -1, -1, 0, 1, 1, 2, 3], 16)] for _ in range(4)]   # the tune: a few shapes that keep coming back
    form = (0, 1, 0, 2, 0, 1, 3, 2)
    step = 0
    for b in range(bars):
        c = prog[b % len(prog)]
        last = b == bars - 1
        full = b >= 2 or bars < 5                                          # the drums come in after two bars
        notes = chord(c)
        # chords
        if comp == "off":
            for s in (2, 6, 10, 14):
                for i, m in enumerate(notes):
                    note(chords, m, at(b, s), 0.12, G["chords"], (-0.35, 0.0, 0.35)[i])
        elif comp == "tip":
            for s, i in zip((0, 4, 6, 8, 12, 14), (0, 1, 2, 0, 2, 1)):
                note(chords, notes[i] - (12 if i == 0 else 0), at(b, s), 0.10, G["chords"] * 1.3, (-0.3, 0.1, 0.4)[i])
        elif comp == "arp":
            for k in range(8):
                i = (0, 1, 2, 3, 2, 1, 2, 1)[k]
                note(chords, (notes + [notes[0] + 12])[i], at(b, 2 * k), 0.3, G["chords"], 0.5 * np.sin(k))
        elif comp == "long":
            for i, m in enumerate(notes):
                note(chords, m, at(b, 0), 4 * beat * 0.98, G["chords"], (-0.5, 0.0, 0.5)[i])
        elif comp == "ost":                                              # restless quavers for action
            for k in range(8):
                note(chords, notes[0] - 12 + (0, 0, 7, 0, 12, 0, 7, 0)[k], at(b, 2 * k), 0.12, G["chords"] * (1.25 if k % 4 == 0 else 0.85), -0.3)
                if k % 2 == 0:
                    note(chords, notes[1 + (k // 2) % 2], at(b, 2 * k), 0.12, G["chords"] * 0.6, 0.35)
        elif comp == "stab":
            for s in (0, 6, 12):
                for i, m in enumerate(notes):
                    note(chords, m, at(b, s), 0.16, G["chords"], (-0.3, 0, 0.3)[i])
        # bass
        r = root + deg(c) - 24
        r += 12 if r < 33 else 0
        if low == "oompah":
            note(bass, r, at(b, 0), 0.22, G["bass"])
            note(bass, r + (7 if b % 2 == 0 else -5), at(b, 8), 0.22, G["bass"] * 0.85)
        elif low == "eighth":
            for k in range(8):
                note(bass, r + (12 if k in (3, 6) else 0), at(b, 2 * k), 0.14, G["bass"] * (1 if k % 2 == 0 else 0.75))
        elif low == "long":
            note(bass, r, at(b, 0), 3.6 * beat, G["bass"] * 0.8)
        elif low == "walk":
            for k, d in enumerate((0, 2, 4, 5)):
                note(bass, r + deg(c + d) - deg(c), at(b, 4 * k), 0.26, G["bass"] * 0.9)
        # drums
        for kind, pat in DRUMS[drums].items():
            for s, x in enumerate(pat):
                if x != "." and (full or kind in ("shaker", "tick", "hat")):
                    k = ("drum", kind, s % 3)
                    if k not in memo:
                        memo[k] = drum(kind, s % 3).astype(np.float32)
                    add(kind, memo[k], at(b, s), G["drums"] * (1.0 if x.isupper() else 0.55) * float(rng.uniform(0.85, 1)), dict(hat=0.25, shaker=-0.3, tom=0.2, tick=0.1).get(kind, 0.0))
        # the tune
        f = form[b % 8]
        pat = rhythm[f % len(rhythm)]
        on = [i for i, x in enumerate(pat) if x == "x"]
        rest = b % 16 in (14, 15) and bars > 12                            # it breathes now and then
        for j, i in enumerate(on):
            strong = i % 4 == 0
            move = shapes[f][j]
            d = int(np.clip(step + move, -3, 8))
            rub = any((deg(d) - deg(c + q)) % 12 in (1, 11) for q in (0, 2, 4))
            if strong or j == len(on) - 1 or rub:                          # rests on a note of the chord, and a new one if the shape moves
                tones = [q for q in (c % 7 + x + 7 * o for x in (0, 2, 4) for o in (-1, 0, 1)) if -3 <= q <= 9]
                d = min(tones, key=lambda q: (abs(q - d), q))
                if d == step and move:
                    d = min((q for q in tones if (q - step) * move > 0), key=lambda q: abs(q - step), default=min((q for q in tones if q != step), key=lambda q: abs(q - step)))
            step = d
            nxt = on[j + 1] if j + 1 < len(on) else 8
            if not rest and rng.random() < density:
                note(lead, root + high + deg(d), at(b, 2 * i), (nxt - i) * beat / 2 * 0.86, G["lead"] * (1.0 if strong else 0.82), 0.08)
                if second and b % 8 >= 4 and strong:
                    note(second, root + high + deg(d - 2), at(b, 2 * i), (nxt - i) * beat / 2 * 0.86, G["second"], -0.35)
        if hum and b % 2 == 0:
            for i, m in enumerate(notes):
                note(hum, m, at(b, 0), 8 * beat * 0.96, G["hum"], (-0.6, 0.1, 0.6)[i])
        if last and ending:
            e = at(b + 1, 0)
            home = chord(prog[0] if prog[0] == 0 else 0)
            for i, m in enumerate(home):
                note(chords, m, e, 0.9, G["chords"] * 1.4, (-0.35, 0, 0.35)[i])
                note(lead, m + high, e, 0.8, G["lead"] * 0.7, 0.1)
            note(bass, root - 24 + (12 if root - 24 < 33 else 0), e, 1.0, G["bass"] * 1.1)
            if drums not in ("none", "clock"):
                add("kick", drum("kick").astype(np.float32), e, G["drums"], 0)
    if air != 1.0:                                                        # brighter: strings and brass need some air
        out += (air - 1.0) * band(out, 1300, None).astype(np.float32)
    n = int(sec * SR)
    if not ending:                                                        # an endless piece: what rings over the end belongs to its beginning
        out[:len(out) - n] += out[n:]
    y = out[:n]
    if ending:
        k = min(n, int(0.35 * SR))
        y[-k:] *= np.cos(np.linspace(0, np.pi / 2, k))[:, None] ** 2
    ir = valley(0.9, 31, 6500) * np.exp(-T(0.9) * 3)[:, None]
    wet = reverb(y, ir / np.sqrt((ir ** 2).sum(0).mean()))
    return (y + 0.16 * wet[:n]).astype(np.float32)
