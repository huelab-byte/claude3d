"""ElevenLabs: voices, sound effects and music, with every result kept on disk.

    say("cgSgspJ2msm6clMCkdW9", "[giggles] হি হি!", take=2)   -> audio array (samples, 2) at 48 kHz
    effect("heavy footstep in snow", 1.2)
    music("playful pizzicato strings, 120 bpm", 10)
    hear(audio)                                                -> what a listener would write down

The same request never costs credits twice: answers live in cache/sounds/ under a name made from the request.
The key is read from .env.local or .env in the project folder and is never printed or stored anywhere else.
"""
import hashlib
import io
import json
import pathlib
import re
import random
import subprocess
import sys
import time

import numpy as np
import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "sounds"
API = "https://api.elevenlabs.io/v1/"
SR = 48000
for _s in (sys.stdout, sys.stderr):  # so Bangla text can be printed on any console
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
SPEND = True   # False: use only what is already in cache/ (mix.py --no-credits)
DOWN = ""      # why ElevenLabs cannot be reached right now; set after the first failure so nobody waits twice


class Unavailable(RuntimeError):
    """No internet, no credits or not allowed to spend any. Whoever asked falls back to a home-made sound."""


KEY_NAMES = ("ELEVENLABS_API_KEY", "ELEVENLAB_API_KEY", "ELEVEN_API_KEY", "ELEVENLAB_API_KYE", "ELEVENLABS_API_KYE")
ENTER = "in Claude type /set-api-key, or run: .\\studio key"              # key.ps1: a window takes the key, nobody else sees it


def key():
    for name in (".env.local", ".env"):
        f = ROOT / name
        if f.is_file():
            env = dict(re.findall(r"^\s*(?:export\s+)?([A-Za-z0-9_]+)\s*=\s*[\"']?([^\"'\r\n#]+)", f.read_text(encoding="utf-8-sig"), re.M))
            for k in KEY_NAMES:
                if env.get(k, "").strip():
                    return env[k].strip()
    raise SystemExit(f"No ElevenLabs key yet ({ENTER})")


def refused(r):
    """Why ElevenLabs turns the key or the account down, in plain words. "" = something else is the matter."""
    t = r.text.lower()
    if "quota" in t or "insufficient_credits" in t:
        return "the ElevenLabs credits are used up"
    if "missing_permissions" in t or "insufficient_permissions" in t:
        what = re.search(r"permission (\w+_\w+)", t)
        return f"the ElevenLabs key has no permission for this{' (' + what.group(1) + ')' if what else ''}: allow it at elevenlabs.io, API Keys"
    if "unusual_activity" in t:
        return "ElevenLabs has stopped the free account here (a VPN can be the reason)"
    if "invalid_api_key" in t or r.status_code == 401:
        return f"ElevenLabs does not accept the key ({ENTER})"
    return ""


def decode(path):
    """Any audio file -> float32 (samples, 2) at 48 kHz."""
    if str(path).lower().endswith(".wav"):                                # our own files need no translation
        import soundfile
        try:
            a, sr = soundfile.read(str(path), dtype="float32", always_2d=True)
            if sr == SR and a.shape[1] == 2:
                return a
        except RuntimeError:
            pass
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()


def _post(path, body, params=None, tries=4):
    global DOWN
    if not SPEND:
        raise Unavailable("not in cache/ and credits may not be used")
    if DOWN:
        raise Unavailable(DOWN)
    head = {"xi-api-key": key()}
    busy = 0
    for i in range(tries + 12):
        try:
            r = requests.post(API + path, headers=head, json=body, params=params, timeout=(12, 240))
        except requests.RequestException as e:                           # no internet, or the line broke
            if i < min(tries, 3) - 1:
                time.sleep(2 * (i + 1))
                continue
            DOWN = f"ElevenLabs cannot be reached ({type(e).__name__})"
            raise Unavailable(DOWN) from None
        if r.status_code == 200:
            return r
        if r.status_code == 429 and busy < 12 and "quota" not in r.text:  # others are asking at the same moment (another film, another program): wait for a free place
            busy += 1
            time.sleep(1.5 + 0.7 * busy + random.random() * 2)
            continue
        if r.status_code in (429, 500, 502, 503) and i - busy < tries - 1:
            time.sleep(3 * (i - busy + 1))
            continue
        why = refused(r)
        if why:
            if "permission" not in why:                                    # that one may be missing for music only: go on asking for the rest
                DOWN = why
            raise Unavailable(why)
        raise RuntimeError(f"ElevenLabs {path}: {r.status_code} {r.text[:400]}")


def _cached(kind, path, body, params, note):
    tag = hashlib.sha1(json.dumps([path, body, params], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:14]
    f = CACHE / kind / f"{tag}.mp3"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        data = _post(path, {k: v for k, v in body.items() if k != "take"}, params).content
        tmp = f.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(f)
        f.with_suffix(".json").write_text(json.dumps(dict(note=note, request=body), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[eleven] new {kind}: {note[:70]}", flush=True)
    return f


def cached(kind, path, body, params):
    """Is the answer to this request already on disk?"""
    tag = hashlib.sha1(json.dumps([path, body, params], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:14]
    return (CACHE / kind / f"{tag}.mp3").exists()


def say(voice, text, take=0, model="eleven_v3", stability=0.0, similarity=0.75, style=0.0):
    """A performed line. Stage directions go in square brackets: [giggles], [gasps], [whispering] ..."""
    body = dict(text=text, model_id=model, seed=1000 + take, voice_settings=dict(stability=stability, similarity_boost=similarity, style=style, use_speaker_boost=True))
    return decode(_cached("voice", f"text-to-speech/{voice}", body, {"output_format": "mp3_44100_128"}, text))


def _effect(text, seconds=None, influence=0.5, take=0, loop=False):
    body = dict(text=text, prompt_influence=influence, take=take)
    if seconds:
        body["duration_seconds"] = max(0.5, float(seconds))
    if loop:
        body["loop"] = True
    return body


def has_effect(*a, **kw):
    return cached("effect", "sound-generation", _effect(*a, **kw), {"output_format": "mp3_44100_128"})


def effect(text, seconds=None, influence=0.5, take=0, loop=False):
    body = _effect(text, seconds, influence, take, loop)
    return decode(_cached("effect", "sound-generation", body, {"output_format": "mp3_44100_128"}, text))


def _music(prompt, seconds, take=0):
    return dict(prompt=prompt, music_length_ms=int(max(3.0, seconds) * 1000), force_instrumental=True, take=take)


def has_music(prompt, seconds, take=0):
    return cached("music", "music", _music(prompt, seconds, take), {"output_format": "mp3_44100_128"})


def music(prompt, seconds, take=0):
    body = _music(prompt, seconds, take)
    return decode(_cached("music", "music", body, {"output_format": "mp3_44100_128"}, prompt))


def hear(audio, language=None):
    """Speech to text: a check that a line can be understood."""
    import soundfile
    b = io.BytesIO()
    soundfile.write(b, audio, SR, format="WAV", subtype="PCM_16")
    data = dict(model_id="scribe_v1", tag_audio_events="true")
    if language:
        data["language_code"] = language
    r = requests.post(API + "speech-to-text", headers={"xi-api-key": key()}, data=data, files={"file": ("a.wav", b.getvalue(), "audio/wav")}, timeout=120)
    return r.json().get("text", "") if r.status_code == 200 else f"({r.status_code})"


def credits():
    """(used, allowed) this month. Asking is free."""
    j = requests.get(API + "user/subscription", headers={"xi-api-key": key()}, timeout=30).json()
    return j["character_count"], j["character_limit"]
