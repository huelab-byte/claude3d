"""Spoken lines whose lips match, for any character.

In a film script (see Shot.speak in film.py):

    lips = s.speak(gublu, "হ্যালো বন্ধুরা!", at=0.4)
    s.act(gublu, pose=..., face=dict(smile=.6, **lips))

ElevenLabs returns the exact moment of every letter; each letter becomes a mouth shape. The voice comes from the
character's asset.json, so a character always sounds the same. Results are kept in cache/speech/, and the sound
mixer plays the line at the right moment by itself.

Blender has its own Python without internet tools, so it asks the project's Python to do the talking:
    .venv/Scripts/python.exe studio/speech.py '{"asset": "gublu", "text": "হ্যালো!", "take": 0, "shift": 0}'
"""
import hashlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "speech"
RATE = 96  # mouth samples per second

#          open  ooh  wide  press
LETTERS = {
    **dict.fromkeys("আাaA", (1.00, 0.00, 0.10, 0)), **dict.fromkeys("অoO", (0.60, 0.55, 0.00, 0)), **dict.fromkeys("ওোঔৌ", (0.42, 0.90, 0.00, 0)),
    **dict.fromkeys("উুঊূuUwW", (0.22, 1.00, 0.00, 0)), **dict.fromkeys("ইিঈীiIyY", (0.25, 0.00, 0.80, 0)), **dict.fromkeys("এেঐৈeE", (0.50, 0.00, 0.60, 0)),
    **dict.fromkeys("মপবভফmMpPbBfFvV", (0.00, 0.10, 0.00, 1)),
}
OTHER = (0.26, 0.05, 0.20, 0)


def _name(q):
    return hashlib.sha1(json.dumps(q, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:14]


def request(asset, text, take=0, shift=0.0, voice=None, stability=None):
    """What identifies a spoken line. voice: dict(voice_id, pitch); without it the character's own is used."""
    if voice is None:
        voice = json.loads(next(ROOT.glob(f"assets/*/{asset}/asset.json")).read_text(encoding="utf-8"))["voice"]
    q = dict(asset=asset, text=text, take=take, shift=shift, voice=voice["voice_id"], pitch=voice.get("pitch", 0))
    if stability is not None:
        q["stability"] = stability
    return q


def known(q):
    """The finished line if it was spoken before, else None (never costs anything)."""
    f = CACHE / f"{_name(q)}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def guess(text):
    """A stand-in for a line that has no voice (yet): a likely length and lips that move with the letters."""
    import re
    import numpy as np
    clean = re.sub(r"\[[^\]]*\]", " ", text).strip() or "aaa"
    t, spans, words, w = 0.12, [], [], None
    for c in clean:
        d = 0.0 if "\u09cd" == c else 0.055 if not c.isspace() else 0.06
        d += 0.22 if c in ",;:" else 0.34 if c in ".!?।" else 0
        if c.isspace():
            w = None
        else:
            if w is None:
                w = [c, t, t + d]
                words.append(w)
            else:
                w[0], w[2] = w[0] + c, t + d
            if c.isalpha() or c in LETTERS:
                spans.append((t, t + d, LETTERS.get(c, OTHER)))
        t += d
    n = int((t + 0.15) * RATE)
    M = np.zeros((n, 5))
    for a, b, s in spans:
        i, j = int(a * RATE), max(int(b * RATE), int(a * RATE) + 1)
        M[i:j, :4], M[i:j, 4] = s, 0.75
    k = np.hanning(9) / np.hanning(9).sum()
    M = np.stack([np.convolve(M[:, i], k, "same") for i in range(5)], 1).round(3)
    return dict(seconds=round(n / RATE, 3), wav=None, open=M[:, 0].tolist(), ooh=M[:, 1].tolist(), wide=M[:, 2].tolist(), press=M[:, 3].tolist(), loud=M[:, 4].tolist(), words=words, guessed=True)


def line(asset, text, take=0, shift=0.0, voice=None, stability=None):
    """dict(seconds, wav, open, ooh, wide, press, loud, words): mouth curves sampled at RATE per second."""
    q = request(asset, text, take, shift, voice, stability)
    f = CACHE / f"{_name(q)}.json"
    if not f.exists():
        py = ROOT / ".venv" / "Scripts" / "python.exe"
        r = subprocess.run([str(py), str(pathlib.Path(__file__)), json.dumps(q)], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode or not f.exists():
            raise RuntimeError(f"Could not make the line '{text}':\n{r.stderr[-1500:]}")
    return json.loads(f.read_text(encoding="utf-8"))


def _make(q):
    import base64
    import tempfile

    import numpy as np
    import soundfile
    sys.path.insert(0, str(ROOT))
    from scipy.ndimage import gaussian_filter1d
    from studio import eleven, mix

    CACHE.mkdir(parents=True, exist_ok=True)
    body = dict(text=q["text"], model_id="eleven_v3", seed=1000 + q["take"], voice_settings=dict(stability=q.get("stability", 0.0), similarity_boost=0.75))
    raw = CACHE / f"raw_{_name(dict(body=body, voice=q['voice']))}.json"
    if not raw.exists():
        r = eleven._post(f"text-to-speech/{q['voice']}/with-timestamps", body, {"output_format": "mp3_44100_128"})
        raw.write_text(r.text, encoding="utf-8")
    r = json.loads(raw.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as d:
        mp3 = pathlib.Path(d) / "a.mp3"
        mp3.write_bytes(base64.b64decode(r["audio_base64"]))
        a = eleven.decode(mp3)
    e = mix.envelope(a, 0.006)
    on = np.nonzero(e > e.max() * mix.db(-34))[0]
    t0 = max(0, on[0] - int(0.004 * mix.SR)) / mix.SR
    st = q["pitch"] + q["shift"]
    k = 2 ** (st / 12)
    a = mix.level(mix.pitch(mix.trim(a), st))
    sec = len(a) / mix.SR
    n = int(sec * RATE) + 12
    grid = np.arange(n) / RATE
    M = np.zeros((n, 4))
    al = r["alignment"]
    tag = False
    words, w = [], None                                                   # [word, start, end] for subtitles
    for c, s, z in zip(al["characters"], al["character_start_times_seconds"], al["character_end_times_seconds"]):
        tag = (tag or c == "[") and c != "]"
        if not tag and c != "]":
            if c.isspace():
                w = None
            elif w is None:
                w = [c, max(0.0, (s - t0) / k), (z - t0) / k]
                words.append(w)
            else:
                w[0], w[2] = w[0] + c, (z - t0) / k
        if tag or not (c.isalpha() or c in LETTERS) or c == "]":
            continue  # stage directions, spaces and punctuation leave the mouth at rest
        s, z = (s - t0) / k, (z - t0) / k
        z = max(z, s + 0.035)
        M[(grid >= s) & (grid < z)] = LETTERS.get(c, OTHER)
    env = np.interp(grid, np.arange(len(a)) / mix.SR, mix.envelope(a, 0.03))
    loud = np.clip(env / (np.percentile(env[env > env.max() * 0.05], 85) + 1e-9), 0, 1.25) ** 0.6
    M = gaussian_filter1d(M, 0.026 * RATE, axis=0)
    M[:, :3] *= gaussian_filter1d(loud, 0.018 * RATE)[:, None]
    wav = CACHE / f"{_name(q)}.wav"
    soundfile.write(wav, a, mix.SR, subtype="PCM_16")
    r3 = lambda x: [round(float(v), 3) for v in x]
    (CACHE / f"{_name(q)}.json").write_text(json.dumps(dict(q, seconds=round(sec, 3), wav=str(wav.relative_to(ROOT)).replace("\\", "/"), open=r3(M[:, 0]), ooh=r3(M[:, 1]),
                                                              wide=r3(M[:, 2]), press=r3(M[:, 3]), loud=r3(loud), words=[[a, round(b, 3), round(min(c, sec), 3)] for a, b, c in words]), ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    _make(json.loads(sys.argv[1]))
