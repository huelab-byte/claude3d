"""Look a finished film over, or the whole studio.

    python studio/check.py films/my_film        length, size, sound, loudness, black and frozen moments, subtitles, lines without a voice
    python studio/check.py --doctor             is everything installed and ready?
"""
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
bad = []


def say(ok, what, note=""):
    print(f"  {'OK  ' if ok else 'LOOK'}  {what:<26} {note}", flush=True)
    if not ok:
        bad.append(what)


def run(*cmd, **kw):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)
    return p.stdout, p.stderr, p.returncode


def film(d):
    d = pathlib.Path(d)
    found = 0
    for work in sorted(d.glob("work*")):
        if not (work / "shots.json").exists():
            continue
        info = json.loads((work / "shots.json").read_text(encoding="utf-8"))
        v = d / f"{d.name}{work.name.removeprefix('work')}.mp4"
        if not v.exists():
            continue
        found += 1
        print(f"\n{v.relative_to(ROOT)}  ({v.stat().st_size / 1e6:.1f} MB)")
        q = json.loads(run("ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", v)[0])
        pic = next(s for s in q["streams"] if s["codec_type"] == "video")
        snd = next((s for s in q["streams"] if s["codec_type"] == "audio"), None)
        want = sum(s["frames"] for s in info["shots"]) / info["fps"] + info.get("tail", 0)
        T = float(q["format"]["duration"])
        say(abs(T - want) < 0.35, "length", f"{T:.2f} s (planned {want:.2f} s)")
        w, h = info.get("size") or (1920, 1080)
        say((pic["width"], pic["height"]) == (w, h), "picture", f"{pic['width']}x{pic['height']}, {pic['codec_name']}, {pic['pix_fmt']}, {eval_rate(pic['r_frame_rate']):.0f} pictures a second")
        new = max(f.stat().st_mtime for f in [*work.glob("*.json"), d / "film.py"]) <= v.stat().st_mtime + 1
        say(new, "newest version", "" if new else "the story was changed after this video was made: studio make " + d.name)
        err = run("ffmpeg", "-hide_banner", "-i", v, "-vf", "blackdetect=d=0.25:pix_th=0.06,freezedetect=n=-62dB:d=1.2", *(["-af", "ebur128=peak=true"] if snd else []), "-f", "null", "-")[1]
        black = [(float(a), float(b)) for a, b in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", err)]
        inside = [x for x in black if x[0] > 0.3 and x[1] < T - info.get("tail", 0) - 0.4]
        say(not inside, "no black gaps", ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in inside))
        froze = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", err)]
        froze = [x for x in froze if x < T - info.get("tail", 0) - 1.4]
        say(not froze, "nothing stands still", ", ".join(f"from {x:.1f} s" for x in froze))
        if snd:
            I = re.findall(r"I:\s+(-?[\d.]+) LUFS", err)
            P = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", err)
            I, P = float(I[-1]) if I else -99, float(P[-1]) if P else 9
            say(-17.5 < I < -11.5 and P < 0, "loudness", f"{I:.1f} LUFS, peak {P:.1f} dB (platforms want about -14)")
        else:
            say(False, "sound", "the video has no sound")
        cues = work / "cues.json"
        if cues.exists():
            C = json.loads(cues.read_text(encoding="utf-8"))
            mute = [c for c in C if c["name"] == "line" and not c.get("file")]
            say(not mute, "voices", f"{sum(c['name'] == 'line' for c in C)} line(s)" + (f", {len(mute)} without a voice" if mute else ""))
        text = work / "text.json"
        if text.exists():
            X = [x for x in json.loads(text.read_text(encoding="utf-8")) if x["kind"] == "say"]
            late = [x for x in X if x["t1"] > T + 0.1]
            fast = [x for x in X if len(x["text"]) / max(x["t1"] - x["t0"], 0.2) > 26]
            say(not late and not fast, "subtitles", f"{len(X)} line(s)" + (f", {len(fast)} very quick to read: '{fast[0]['text'][:40]}'" if fast else ""))
    if not found:
        sys.exit("No finished video yet: studio make " + d.name)


def eval_rate(r):
    a, b = r.split("/")
    return int(a) / max(int(b), 1)


def doctor():
    print("The studio")
    b = ROOT / "tools" / "blender" / "blender.exe"
    out = run(b, "--version")[0].splitlines() if b.exists() else []
    say(bool(out), "Blender", out[0] if out else "missing: run setup.ps1")
    code = "import bpy;p=bpy.context.preferences.addons['cycles'].preferences;p.compute_device_type='OPTIX';p.get_devices();print('GPU',[d.name for d in p.devices if d.type=='OPTIX'])"
    g = re.search(r"GPU \[(.*)\]", run(b, "-b", "--factory-startup", "--python-expr", code)[0]) if out else None
    say(bool(g and g.group(1)), "graphics card", g.group(1) if g else "none found: drawing will be very slow")
    for t in ("ffmpeg", "ffprobe"):
        say(bool(shutil.which(t)), t, shutil.which(t) or "missing: run setup.ps1")
    lack = []
    for m in ("numpy", "scipy", "cv2", "PIL", "soundfile", "requests", "fontTools", "uharfbuzz", "freetype", "imageio"):
        try:
            __import__(m)
        except ImportError:
            lack.append(m)
    say(not lack, "Python libraries", f"Python {sys.version.split()[0]}" if not lack else "missing: " + ", ".join(lack) + " (run setup.ps1)")
    free = shutil.disk_usage(ROOT).free / 1e9
    say(free > 5, "room on the disk", f"{free:.0f} GB free")
    try:
        sys.path.insert(0, str(ROOT))
        from studio import eleven
        c = credits(eleven)
        say(True, "ElevenLabs", c)
    except (Exception, SystemExit) as e:
        say(False, "ElevenLabs", f"{str(e)[:130] or type(e).__name__}. Without it films stay without new voices")
    n = len(list(ROOT.glob("assets/characters/*/*.blend")))
    say(True, "characters", f"{n} modelled, {len(list(ROOT.glob('assets/characters/*/build.py')))} known (the others are modelled when a film needs them)")
    say((ROOT / ".claude" / "skills" / "video" / "SKILL.md").exists(), "/video command", "for Claude")
    say(bool(shutil.which("claude")), "claude command", shutil.which("claude") or "only needed for: studio video \"idea\"")


def credits(eleven):
    import requests
    try:
        r = requests.get(eleven.API + "user/subscription", headers={"xi-api-key": eleven.key()}, timeout=15)
    except requests.RequestException:
        raise RuntimeError("no connection to elevenlabs.io") from None
    why = eleven.refused(r)
    if "permission" in why:                                                # a key that may not look at the account speaks all the same
        return "the key works (it may not show the credits)"
    if why or r.status_code != 200:
        raise RuntimeError(why or f"elevenlabs.io answered {r.status_code}, try again later")
    j = r.json()
    return f"{j['character_limit'] - j['character_count']:,} of {j['character_limit']:,} credits left"


if __name__ == "__main__":
    os.chdir(ROOT)
    doctor() if "--doctor" in sys.argv else film(pathlib.Path(sys.argv[1]).resolve())
    print(f"\n{'Everything is fine.' if not bad else str(len(bad)) + ' thing(s) to look at: ' + ', '.join(bad)}")
    sys.exit(1 if bad else 0)
