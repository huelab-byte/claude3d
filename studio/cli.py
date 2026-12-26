"""One command for everything:   studio <command> [name] [options]

  A new video
    studio video "idea" [--like sample.mp4]     Claude writes the story, shows the storyboard and makes the video (in Claude: /video idea)
    studio new my_film                  an empty story to write yourself  -> films/my_film/film.py
    studio plan my_film                 speak the lines, list the shots, say how long drawing will take
    studio board my_film                storyboard: one picture of every shot in seconds   -> films/my_film/board.png
    studio preview my_film              small quick video with sound                       -> films/my_film/preview.mp4
    studio make my_film                 the finished video, subtitles and cover            -> films/my_film/my_film.mp4
                                        draws only what is new or has changed; stop it any time, the same command carries on
    studio check my_film                look the finished video over: length, picture, sound, black or frozen moments

  A sample to learn from
    studio study sample.mp4 [name]      cuts, rhythm, camera, light, music, structure      -> samples/<name>/study.md

  Characters, places, things
    studio list                         what the library has, and the films
    studio words [places|props|effects|actions|moods|sounds|music|voices]     every word a story understands
    studio build name                   rebuild a character after changing its build.py      studio build all    every one of them
    studio picture name|all             a portrait of it                 studio poses name [stand,walk,wave,mood:sad]   how it moves
    studio import model.glb name        a 3D model from elsewhere becomes a thing for stories
    studio pick set piece name          keep one piece of an old set     studio open name    open it in Blender

  Single steps and care
    studio sound my_film    studio finish my_film    studio thumb my_film "Text on the cover"
    studio clean my_film                remove the drawn pictures of a finished film (asks nothing, keeps the video)
    studio key                          a small window takes the ElevenLabs key and saves it (in Claude: /set-api-key)
    studio doctor                       is everything installed?         studio test     does everything still work?

Options:  --size wide|tall|square|portrait|cinema  (several: wide,tall)   --quality fast|good|best   --shots s01,s02
          --mute (no voices, costs nothing)   --again (draw everything anew)   --yes (do not ask before a long drawing)
          --workers 1   --captions clean|pop|none   --no-credits (sound without buying anything new)
"""
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
BLENDER = ROOT / "tools" / "blender" / "blender.exe"
PY = sys.executable
sys.path.insert(0, str(ROOT / "studio"))
os.environ["PYTHONUTF8"] = "1"                                            # a folder with a Bangla name can be printed by everything that is started here
os.environ["PATH"] = str(ROOT / "tools" / "ffmpeg" / "bin") + os.pathsep + os.environ.get("PATH", "")   # setup.ps1 puts ffmpeg there; without it the one of Windows
import turns  # noqa: E402
from farm import PINK  # noqa: E402

FLAGS = {"keep", "look", "mute", "again", "yes", "no-credits", "big", "loose", "no-voice", "no-preview"}
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


# ------------------------------------------------------------------ tools
def tail_of(out, n=25):
    k = [x for x in out.splitlines() if x.strip() and not x.startswith(("Blender ", "Info:", "Fra:"))]
    return "\n".join(k[-n:])


FULL = ("Malloc returns null", "EXCEPTION_ACCESS_VIOLATION", "ut of memory", "OUT_OF_DEVICE_MEMORY", "OUT_OF_HOST_MEMORY", "Failed to allocate", "Unable to allocate", "MemoryError", "bad allocation")


def blender(script, *args, quiet=False, log=None):
    """Run a script in Blender. When the graphics card is full because something else is being drawn, Blender crashes or paints things pink: then once
    more, and if that does not help, when the other one is done."""
    cmd = [str(BLENDER), "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script), "--", *map(str, args)]
    once = lambda: subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    full = lambda p: any(w in p.stdout for w in FULL) if p.returncode else PINK in p.stdout
    turns.patience(low=5)
    p = once()
    if full(p):
        print("Blender stopped, most likely because another program needs the graphics card or the memory. Trying again ...", flush=True)
        time.sleep(3)
        turns.patience(low=8)
        p = once()
        if full(p):
            with turns.queue(ROOT / "cache" / "drawing.busy"):
                p = once()
    if log:
        pathlib.Path(log).write_text(p.stdout, encoding="utf-8")
    if not quiet:
        for line in p.stdout.splitlines():
            if line.startswith("[studio]"):
                print(line, flush=True)
    if p.returncode:
        raise SystemExit("Blender stopped with an error:\n" + tail_of(p.stdout))
    return p.stdout


def python(script, *args, quiet=False):
    p = subprocess.run([PY, str(ROOT / "studio" / script), *map(str, args)], **(dict(stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace") if quiet else {}))
    if p.returncode:
        if quiet:
            print(p.stdout)
        sys.exit(p.returncode)
    return p.stdout


def film_dir(name):
    d = ROOT / "films" / name
    if not (d / "film.py").exists():
        sys.exit(f"No film called '{name}'. You have: {', '.join(p.parent.name for p in sorted(ROOT.glob('films/*/film.py'))) or 'none yet'}")
    return d


def asset_dir(name):
    d = next((p for p in ROOT.glob(f"assets/*/{name}") if p.is_dir()), None)
    return d or sys.exit(f"No character, prop or set called '{name}'. Try: studio list")


def modelled(names):
    """A copy from GitHub comes without the finished models (more than a gigabyte): whoever is needed is modelled now, once, half a minute to a minute each."""
    lack = [n for n in dict.fromkeys(names) if (d := ROOT / "assets" / "characters" / n) and (d / "build.py").exists() and not (d / f"{n}.blend").exists()]
    for i, n in enumerate(lack):
        print(f"Modelling {n} for the first time ({i + 1} of {len(lack)}) ...", flush=True)
        blender(ROOT / "assets" / "characters" / n / "build.py", "--no-preview")


def cast_of(d):
    """Every name in quotes in the story files; modelled() picks the characters out of them."""
    files = [d / "film.py", *(f for f in d.glob("*/*.py") if not f.parent.name.startswith("work"))]
    return [n for f in files for n in re.findall(r"""["'](\w+)["']""", f.read_text(encoding="utf-8"))]


def is_story(d):
    return "studio.story" in (d / "film.py").read_text(encoding="utf-8")


def nice(sec):
    return f"{sec:.0f} s" if sec < 90 else f"{sec / 60:.0f} min" if sec < 5400 else f"{sec / 3600:.1f} h"


# ------------------------------------------------------------------ a story, step by step
def main_size(d):
    m = re.search(r"""size\s*=\s*["'](\w+)["']""", (d / "film.py").read_text(encoding="utf-8"))
    return m.group(1) if m else "wide"


def sizes(d, o):
    return [x if x != main_size(d) else None for x in o["size"].split(",")] if "size" in o else [None]


def args_of(o, size):
    return [*(["--size", size] if size else []), *(["--mute"] if o.get("mute") else [])]


def work_of(d, size):
    return d / (f"work_{size}" if size else "work")


def prepare(d, o, size=None, board=False, show=True):
    """Speak what is new, plan the shots, build the scenes that changed, put the notes together. Returns the work folder."""
    a, work = args_of(o, size), work_of(d, size)
    modelled(cast_of(d))
    python("story.py", d / "film.py", *a, quiet=not show)
    if board or o.get("again"):
        scenes = [s for s in dict.fromkeys(json.loads(python("story.py", d / "film.py", *a, "--scenes", quiet=True).splitlines()[-1]))]
    else:
        scenes = [s for s in python("story.py", d / "film.py", *a, "--stale", quiet=True).splitlines()[-1].removeprefix("STALE ").split(",") if s]
    if scenes:
        t0 = time.time()
        print(f"Building {len(scenes)} scene(s) ...", flush=True)

        def one(sc):
            blender(d / "film.py", "--scene", sc, *a, *(["--board"] if board else []), *(["--big"] if o.get("big") else []), quiet=True, log=work / f"build_{sc}.log")
        with ThreadPoolExecutor(int(o.get("builders") or turns.hands())) as ex:
            for _ in ex.map(one, scenes):
                pass
        print(f"Scenes ready in {nice(time.time() - t0)}", flush=True)
    python("story.py", d / "film.py", *a, "--merge", quiet=True)
    in_the_way(json.loads((work / "shots.json").read_text(encoding="utf-8")))
    return work


def cmd_plan(name, o):
    d = film_dir(name)
    if not is_story(d):
        sys.exit("This film was written shot by shot, without a story file. Use: studio preview, studio make")
    for size in sizes(d, o):
        python("story.py", d / "film.py", *args_of(o, size))


def write_words(work, info, pics, ending=False):
    """Titles, labels, cards and subtitles on the small pictures too, the way the finished video will have them. pics: [(file, second of the film)]
    ending: also the way the film closes."""
    f = work / "text.json"
    items = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
    fx = info.get("finish") or {}
    mode = fx.get("captions") or "none"
    last = sum(s["frames"] for s in info["shots"]) / info["fps"] - (fx.get("ending") or {}).get("sec", 0) if ending else 1e9
    todo = [(p, t) for p, t in pics if t > last or any(i["t0"] - 0.1 <= t < i["t1"] + 1.0 and (i["kind"] != "say" or mode != "none") for i in items)]
    if not todo:
        return
    import cv2
    import numpy as np
    import finish
    pen = None
    for p, t in todo:
        pic = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        pen = pen or finish.Finish(work.parent, pic.shape[1::-1], work.name)
        if t > last:
            pic = pen.close(pic, t)
        cv2.imencode(".png", pen.words.draw(pic, t), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(str(p))


def in_the_way(info):
    """Shots in which the view of somebody is blocked."""
    bad = [f"{s['name']} ({', '.join(s['who']) or 'the scene'}: {s['clear']:.0%} free)" for s in info["shots"] if s.get("clear", 1) < 0.8]
    if bad:
        print("Something stands in the way in: " + "; ".join(bad) + ". Look at these; other places for people and things or another angle= help.")


def starts(info):
    """{shot: second of the film at which it begins}"""
    out, n = {}, 0
    for s in info["shots"]:
        out[s["name"]], n = n / info["fps"], n + s["frames"]
    return out


def cmd_board(name, o):
    d = film_dir(name)
    if not is_story(d):
        sys.exit("A storyboard needs a film written with studio.story")
    for size in sizes(d, o):
        work = prepare(d, o, size, board=True)
        info = json.loads((work / "shots.json").read_text(encoding="utf-8"))
        pics = [f for s in info["shots"] for f in sorted((work / "board").glob(f"{s['name']}_*.png"))]
        begin = starts(info)
        write_words(work, info, [(f, begin[f.stem.rsplit("_", 1)[0]] + float(f.stem.rsplit("_", 1)[1])) for f in pics])
        tall = info["size"][1] > info["size"][0]
        n, across = (24, 8) if tall else (24, 4)
        out = []
        for k in range(0, len(pics), n):
            f = d / f"board{'_' + size if size else ''}{'' if len(pics) <= n else '_' + str(k // n + 1)}.png"
            python("sheet.py", f, across, 250 if tall else 480, *pics[k:k + n], quiet=True)
            out.append(f)
        print("Storyboard: " + ", ".join(str(f.relative_to(ROOT)) for f in out))


def cmd_preview(name, o):
    d = film_dir(name)
    if not is_story(d):
        return old_preview(d, o)
    for size in sizes(d, o):
        work = prepare(d, o, size)
        python("mix.py", d, "--work", work.name, *(["--no-credits"] if o.get("no-credits") else []))
        info = json.loads((work / "shots.json").read_text(encoding="utf-8"))
        w, h = info["size"]
        k = 640 / max(w, h)
        small(d, work, info, f"{round(w * k / 2) * 2}x{round(h * k / 2) * 2}", d / f"preview{'_' + size if size else ''}.mp4")


def small(d, work, info, size, target):
    """Every second picture, small, with sound."""
    out = work / "preview"
    shutil.rmtree(out, ignore_errors=True)
    python("farm.py", d, "--work", work.name, "--quality", "fast", "--samples", 8, "--step", 2, "--size", size, "--out", out)
    begin = starts(info)
    pics = [(out / s["name"] / f"{i:04d}.png", begin[s["name"]] + i / info["fps"]) for s in info["shots"] for i in range(0, s["frames"], 2)]
    write_words(work, info, pics, ending=True)
    for k, (f, _) in enumerate(pics):
        f.rename(out / f"all_{k:05d}.png")
    wav = work / "sound.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(info["fps"] / 2), "-i", str(out / "all_%05d.png"), *(["-i", str(wav), "-c:a", "aac", "-shortest"] if wav.exists() else []),
                    "-vf", f"fps={info['fps']},format=yuv420p", "-c:v", "libx264", "-crf", "20", str(target)], check=True)
    shutil.rmtree(out)
    print(f"{target.relative_to(ROOT)} is ready")


def draw(d, work, o):
    """Draw what is missing (asks first when that takes longer than an hour)."""
    a = [d, "--work", work.name, "--workers", o.get("workers", 1), *(["--quality", o["quality"]] if "quality" in o else []), *(["--shots", o["shots"]] if "shots" in o else []), *(["--loose"] if o.get("loose") else [])]
    if o.get("again"):
        a.append("--again")
    if not o.get("yes"):
        sec = float(python("farm.py", *a, "--ask", quiet=True).splitlines()[-1])
        if sec > 3600:
            print(f"\nDrawing takes about {nice(sec)}. It can be stopped any time and carries on later with the same command.")
            if not sys.stdin.isatty():
                sys.exit("Not started: longer than an hour. Add --yes to start it, or --quality fast to make it quicker.")
            if input("Start now? [y/n] ").strip().lower() not in ("y", "yes", "j", "হ্যাঁ", "হ্যা"):
                sys.exit("Not started")
    python("farm.py", *a)


def cmd_make(name, o):
    d, t0 = film_dir(name), time.time()
    if not is_story(d):
        return old_film(d, o)
    for size in sizes(d, o):
        work = prepare(d, o, size)
        python("mix.py", d, "--work", work.name, *(["--no-credits"] if o.get("no-credits") else []))
        draw(d, work, o)
        if "shots" in o:
            info = json.loads((work / "shots.json").read_text(encoding="utf-8"))
            import pictures
            lack = [s["name"] for s in info["shots"] if pictures.have(work, s["name"], s["frames"])]
            if lack:
                print(f"Drawn. The video comes when the other {len(lack)} shot(s) are drawn too: studio make {name}")
                continue
        python("finish.py", d, "--work", work.name, *(["--captions", o["captions"]] if "captions" in o else []))
        python("finish.py", d, "--work", work.name, "--thumb", d / f"{d.name}{'_' + size if size else ''}_cover.png", *(["--text", o["text"]] if "text" in o else []), quiet=True)
    print(f"Done in {nice(time.time() - t0)}")
    for f in sorted(d.glob(f"{d.name}*.mp4")):
        print(f"  {f.relative_to(ROOT)}")


cmd_film = cmd_make


def cmd_sound(name, o):
    d = film_dir(name)
    for size in sizes(d, o) if is_story(d) else [None]:
        python("mix.py", d, "--work", work_of(d, size).name, "--check", *(["--no-credits"] if o.get("no-credits") else []))


def cmd_finish(name, o):
    d = film_dir(name)
    for size in sizes(d, o) if is_story(d) else [None]:
        python("finish.py", d, "--work", work_of(d, size).name, *(["--captions", o["captions"]] if "captions" in o else []))


def cmd_thumb(name, o):
    d = film_dir(name)
    text = " ".join(o.get("more", [])) or o.get("text", "")
    python("finish.py", d, "--thumb", d / f"{name}_cover.png", *(["--text", text] if text else []), *(["--frame", o["frame"]] if "frame" in o else []), *(["--pos", o["pos"]] if "pos" in o else []))


def cmd_check(name, o):
    python("check.py", film_dir(name))


def cmd_clean(name, o):
    d = film_dir(name)
    if not any(d.glob(f"{name}*.mp4")) and "yes" not in o:
        sys.exit(f"'{name}' has no finished video yet, its drawn pictures would be lost. If you want that: studio clean {name} --yes")
    n = 0
    for work in d.glob("work*"):
        for p in (work / "frames", work / "clips", work / "preview", work / "peek", work / "board"):
            if p.exists():
                n += sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
                shutil.rmtree(p)
        for f in work.glob("*.blend1"):
            f.unlink()
    print(f"{n / 1e6:.0f} MB removed. The story, the sound and the finished video are still there; studio make {name} would draw the pictures again.")


# ------------------------------------------------------------------ films written shot by shot (the older way)
def old_film(d, o):
    t0 = time.time()
    modelled(cast_of(d))
    blender(d / "film.py")
    frames = d / "work" / "frames"
    pics = [f for f in frames.rglob("*.png")] if frames.exists() else []
    changed = pics and min(f.stat().st_mtime for f in pics) < (d / "film.py").stat().st_mtime
    if o.get("again") or "shots" in o or changed and not o.get("keep"):
        for p in frames.glob("*"):
            if p.is_dir() and any(p.name.startswith(s) for s in o.get("shots", "").split(",")):
                shutil.rmtree(p)
    draw(d, d / "work", dict(quality="good") | {k: v for k, v in o.items() if k != "again"} | dict(loose=True))
    if (d / "sound.py").exists():
        python("mix.py", d)
    python("finish.py", d)
    print(f"Done in {nice(time.time() - t0)}")


def old_preview(d, o):
    modelled(cast_of(d))
    blender(d / "film.py")
    if (d / "sound.py").exists():
        python("mix.py", d)
    small(d, d / "work", json.loads((d / "work" / "shots.json").read_text(encoding="utf-8")), "640x360", d / "preview.mp4")


# ------------------------------------------------------------------ library
def cmd_list(_, __):
    for kind, title in (("characters", "চরিত্র / Characters"), ("props", "জিনিস / Props"), ("sets", "সেট / Sets")):
        print(f"\n{title}")
        for f in sorted(ROOT.glob(f"assets/{kind}/*/asset.json")):
            j = json.loads(f.read_text(encoding="utf-8"))
            print(f"  {j['name']:18s} {j.get('height', 0) or 0:4.1f}   {j.get('about') or j.get('bn') or ''}"[:150])
    print("\nভিডিও / Films")
    for f in sorted(ROOT.glob("films/*/film.py")):
        if not f.parent.name.startswith("_"):
            v = f.parent / f"{f.parent.name}.mp4"
            print(f"  {f.parent.name:32s} {'finished video: ' + str(v.relative_to(ROOT)) if v.exists() else 'not drawn yet'}")
    s = sorted(p.parent.name for p in ROOT.glob("samples/*/study.json"))
    print("\nস্যাম্পল / Samples\n  " + (", ".join(s) or "none yet (studio study video.mp4 name)"))


def cmd_words(kind, o):
    python("lexicon.py", *([kind] if kind else []))


def cmd_new(name, _):
    if not name.isidentifier() or not name.isascii():
        sys.exit("Use a simple name: English letters, numbers and _ (for example: lost_in_the_snow)")
    d = ROOT / "films" / name
    if d.exists():
        sys.exit(f"films/{name} already exists")
    d.mkdir(parents=True)
    (d / "film.py").write_text((ROOT / "studio" / "template" / "story.py").read_text(encoding="utf-8").replace("__NAME__", name), encoding="utf-8")
    print(f"films/{name}/film.py is the story. Now try:  .\\studio board {name}")


def cmd_video(idea, o):
    """Hand the idea to Claude Code in this folder."""
    exe = shutil.which("claude")
    if not exe:
        sys.exit("The command 'claude' is not installed. Open this folder in Claude and type:  /video your idea")
    text = " ".join([idea, *o.get("more", [])]) + (f' --like "{pathlib.Path(o["like"]).resolve()}"' if "like" in o else "") + (f" --size {o['size']}" if "size" in o else "")
    sys.exit(subprocess.run([exe, f"/video {text}"], cwd=ROOT).returncode)


def cmd_study(path, o):
    f = pathlib.Path(path)
    name = (o.get("more") or [re.sub(r"\W+", "_", f.stem, flags=re.ASCII).strip("_").lower() or "sample"])[0]
    python("study.py", f, name, *(["--no-voice"] if o.get("no-voice") else []))


def build_all(o):
    """Every character of figure.py again, as many at a time as the free memory allows (after a change in the modelling code)."""
    t0, names, bad = time.time(), [p.parent.name for p in sorted(ROOT.glob("assets/characters/*/build.py")) if "from studio.figure import" in p.read_text(encoding="utf-8")], []

    def one(n):
        try:
            blender(asset_dir(n) / "build.py", "--no-preview")
        except SystemExit as e:
            bad.append(f"{n}: {str(e)[-300:]}")
    with ThreadPoolExecutor(int(o.get("builders") or turns.hands(6, 5))) as ex:
        for _ in ex.map(one, names):
            pass
    print(f"{len(names) - len(bad)} of {len(names)} characters built in {nice(time.time() - t0)}")
    cmd_picture("all", o)
    if bad:
        sys.exit("Not built:\n" + "\n".join(bad))


def cmd_build(name, o):
    if name == "all":
        return build_all(o)
    d = asset_dir(name)
    if o.get("look"):                                                     # pictures only, the saved asset stays as it is
        return blender(d / "build.py", "--look", "--out", d / "look")
    blender(d / "build.py", "--no-preview")
    cmd_picture(name, o)


def cmd_picture(name, o):
    if name == "all":                                                     # everybody in one go, about ten seconds each, and then the sheet with all of them
        names = [p.parent.name for p in sorted(ROOT.glob("assets/characters/*/asset.json")) if '"figure"' in p.read_text(encoding="utf-8") and (p.parent / f"{p.parent.name}.blend").exists()]
        blender(ROOT / "studio" / "portrait.py", *(x for n in names for x in (n, ROOT / "assets" / "characters" / n / "preview.png")))
        return python("castsheet.py", quiet=True)
    modelled([name])
    blender(ROOT / "studio" / "portrait.py", name, asset_dir(name) / "preview.png")


def cmd_poses(name, o):
    d = asset_dir(name)
    modelled([name])
    what = (o.get("more") or ["stand,walk,run,wave,jump,sit,mood:happy,mood:sad,mood:angry,mood:afraid"])[0]
    blender(ROOT / "studio" / "poses.py", name, d / "poses.png", what)
    pics = sorted(d.glob("poses__*.png"))
    python("sheet.py", d / "poses.png", 5, 384, *pics, quiet=True)
    for f in pics:
        f.unlink()
    print(f"{(d / 'poses.png').relative_to(ROOT)} is ready")


def cmd_import(path, o):
    name = (o.get("more") or [re.sub(r"\W+", "_", pathlib.Path(path).stem, flags=re.ASCII).lower()])[0]
    blender(ROOT / "studio" / "importer.py", pathlib.Path(path).resolve(), name, *([f"--height={o['height']}"] if "height" in o else []))
    cmd_picture(name, o)


def cmd_pick(name, o):
    asset_dir(name)
    blender(ROOT / "studio" / "pick.py", name, *o.get("more", []))


def cmd_open(name, o):
    d = ROOT / "films" / name
    f = next(iter(sorted((d / "work").glob("*.blend"))), None) if d.exists() else asset_dir(name) / f"{name}.blend"
    if not d.exists():
        modelled([name])
    if f is None:
        sys.exit("Nothing built yet: studio board " + name)
    subprocess.Popen([str(BLENDER), str(f)])


def cmd_doctor(_, o):
    python("check.py", "--doctor")


def cmd_key(text, o):
    """A window of its own (key.ps1) takes the key and writes it into .env.local. Neither this program nor Claude gets to see it."""
    if text or o:
        sys.exit("Please never write a key into a command, it can be read there. Delete that one at elevenlabs.io, make a new one,\n"
                 "type only   studio key   and put it into the window.")
    seen = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESHOWWINDOW, wShowWindow=1)       # started by a hidden program it would be hidden too
    shell = pathlib.Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    print("A small window is open on the screen, it asks for the key.", flush=True)
    sys.exit(subprocess.run([str(shell), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "studio" / "key.ps1")], stdin=subprocess.DEVNULL, startupinfo=seen, creationflags=subprocess.CREATE_NO_WINDOW).returncode)


def cmd_test(what, o):
    python("selftest.py", *([what] if what else []), *o.get("more", []))


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("help", "-h", "--help") or f"cmd_{a[0]}" not in globals():
        if a and a[0] not in ("help", "-h", "--help"):
            print(f"Unknown command '{a[0]}'\n")
        return print(__doc__)
    o, name, i = {}, None, 1
    while i < len(a):
        if a[i].startswith("--"):
            k = a[i][2:]
            if k in FLAGS:
                o[k] = True
            elif i + 1 < len(a):
                o[k] = a[i + 1]
                i += 1
            else:
                sys.exit(f"--{k} needs a value")
        elif name:
            o.setdefault("more", []).append(a[i])
        else:
            name = a[i]
        i += 1
    if a[0] not in ("list", "words", "doctor", "test", "key") and not name:
        sys.exit(f"Which one? For example: studio {a[0]} my_film")
    if a[0] in ("plan", "board", "preview", "make", "film", "sound", "finish", "thumb", "clean"):
        with turns.only(film_dir(name) / ".busy", f"The film '{name}'"):
            return globals()[f"cmd_{a[0]}"](name, o)
    globals()[f"cmd_{a[0]}"](name, o)


if __name__ == "__main__":
    main()
