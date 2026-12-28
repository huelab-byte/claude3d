"""Does everything still work?   studio test          all groups, two or three minutes, costs nothing
                              studio test plan     one group: code words library plan guides draw video sound study

Works on the small stories films/_test* (silent, small pictures) and never touches a real film.
"""
import json
import pathlib
import py_compile
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PY, BLENDER = sys.executable, ROOT / "tools" / "blender" / "blender.exe"
STORIES = sorted(p.parent for p in ROOT.glob("films/_test*/film.py"))
bad = []


def say(ok, what, note=""):
    print(f"  {'OK  ' if ok else 'BAD '} {what:<34} {note}", flush=True)
    if not ok:
        bad.append(what)
    return ok


def run(*cmd):
    p = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    return p.returncode, p.stdout


def last(out, n=3):
    return " | ".join(x.strip() for x in out.splitlines() if x.strip())[-90 * n:]


# ------------------------------------------------------------ groups
def code():
    """Every file can be read by Python."""
    wrong = []
    for f in [*ROOT.glob("studio/**/*.py"), *ROOT.glob("assets/*/*/build.py"), *ROOT.glob("films/*/*.py")]:
        if f.parent.name == "_guide":                                     # comes and goes while the group "guides" is at work
            continue
        try:
            py_compile.compile(str(f), cfile=str(ROOT / "cache" / "check.pyc"), doraise=True)
        except py_compile.PyCompileError as e:
            wrong.append(f"{f.relative_to(ROOT)}: {str(e)[:120]}")
    (ROOT / "cache" / "check.pyc").unlink(missing_ok=True)
    say(not wrong, "all Python files", "; ".join(wrong))


def words():
    """All lists of words can be read, and a wrong word is answered with a suggestion."""
    from studio import lexicon, story
    W = lexicon.everything()
    say(all(len(v) > 3 for v in W.values()), "vocabulary", ", ".join(f"{len(v)} {k}" for k, v in W.items()))
    twice = set(W["props"]) & set(W["characters"])
    say(not twice, "names are unique", ", ".join(twice))
    try:
        story.known("prop", "berrry")
        say(False, "wrong word is noticed")
    except story.StoryError as e:
        say("berry" in str(e), "wrong word is noticed", str(e).splitlines()[0])


def library():
    """Every saved character has its file, its measures and a voice, and can be made again."""
    lack, later = [], 0
    for f in sorted(ROOT.glob("assets/characters/*/build.py")):
        a = f.parent / "asset.json"
        if not a.exists():
            lack.append(f"{f.parent.name}: never built")
            continue
        j = json.loads(a.read_text(encoding="utf-8"))
        if not (f.parent / j["file"]).exists():
            later += 1                                                    # a fresh copy: a film that needs it models it first
        lack += [f"{j['name']}: no {k}" for k in ("height", "eyes", "chin", "top", "unit", "width", "voice") if j.get(k) is None]
    say(not lack, "saved characters", "; ".join(lack) or f"{len(list(ROOT.glob('assets/characters/*/asset.json')))} complete" + (f", {later} of them are modelled when a film needs them" if later else ""))
    c, out = run(BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python-expr", RECIPES)
    wrong, ok = re.findall(r"^BROKEN (.*)$", out, re.M), re.search(r"^RECIPES (\d+)", out, re.M)
    say(c == 0 and ok and not wrong, "recipes of the characters", "; ".join(wrong) or (f"{ok[1]} get their measures and bones" if ok else last(out)))


# A change for one family (bugs, people, things ...) must not stop the others: every build.py up to its skeleton, a few seconds for all.
RECIPES = """
import pathlib, runpy, sys
sys.path.insert(0, ".")
from studio import figure

class Enough(Exception):
    pass

rig = figure.Figure.rig
def stop(self, *a, **k):
    rig(self, *a, **k)
    raise Enough
figure.Figure.rig = stop
n = 0
for f in sorted(pathlib.Path("assets/characters").glob("*/build.py")):
    if "studio.figure import" not in f.read_text(encoding="utf-8"):
        continue                                    # Gublu and Bhombol have a way of their own
    try:
        runpy.run_path(str(f), run_name="__main__")
        print("BROKEN", f.parent.name, "has no bones")
    except Enough:
        n += 1
    except BaseException as e:
        print("BROKEN", f.parent.name, type(e).__name__, str(e)[:120])
print("RECIPES", n)
"""


def plan():
    """The stories turn into shots without Blender."""
    def one(d):
        t0 = time.time()
        c, out = run(PY, "studio/story.py", d / "film.py", "--mute")
        shots = len(re.findall(r"^\s+s\d\d", out, re.M)) if c == 0 else 0
        return d.name, c == 0 and shots > 3, f"{shots} shots in {time.time() - t0:.1f} s" if c == 0 else last(out)
    with ThreadPoolExecutor(4) as ex:
        for n, ok, note in ex.map(one, STORIES):
            say(ok, f"plan {n}", note)
    c, out = run(PY, "-c", """
import sys
sys.argv = ["x", "--mute"]
sys.path.insert(0, ".")
from studio.moves import ACTIONS
from studio.story import BLOW, Story
f = Story("x", "films/_test/film.py")
a, b = f.cast("max"), f.cast("zorp")
with f.scene("park"):
    a.place(0, 0); b.place(0.5, 0)
    for n in BLOW:
        t = f.t; a.do(n, at=b); d = f.t - t; a.do("cheer"); e = f.now.events[-1]["t0"] - t
        assert abs(d - BLOW[n] * ACTIONS[n]) < 0.002 and abs(e - ACTIONS[n]) < 0.002, (n, d, e)
print("fine")
""")
    say(c == 0 and out.strip().endswith("fine"), "a blow lands before the story goes on", "" if c == 0 else last(out))


def draw():
    """Every place, character and effect of the test stories is built and drawn small."""
    from PIL import Image, ImageStat
    for d in STORIES:
        t0 = time.time()
        c, out = run(PY, "studio/cli.py", "board", d.name, "--mute")
        if c:
            say(False, f"storyboard {d.name}", last(out, 6))
            continue
        info = json.loads((d / "work" / "shots.json").read_text(encoding="utf-8"))
        pics = sorted((d / "work" / "board").glob("*.png"))
        flat = []
        for p in pics:
            s = ImageStat.Stat(Image.open(p).convert("RGB"))
            if max(s.stddev) < 9 or sum(s.mean) / 3 < 8:
                flat.append(p.stem)
        say(len(pics) == len(info["shots"]) and not flat, f"storyboard {d.name}", f"{len(pics)} pictures in {time.time() - t0:.0f} s" + (f", empty: {', '.join(flat)}" if flat else ""))
        c, out = run(PY, "studio/story.py", d / "film.py", "--mute", "--stale")
        say(c == 0 and out.splitlines()[-1].strip() == "STALE", f"nothing to rebuild {d.name}", last(out, 1) if out.splitlines()[-1].strip() != "STALE" else "")


def video():
    """One short story all the way to a finished small video, twice (the second time nothing may be drawn again)."""
    d = ROOT / "films" / "_test"
    work = d / "work"
    if not (work / "shots.json").exists() or not any(work.glob("*.blend")):
        run(PY, "studio/cli.py", "board", "_test", "--mute")
    shutil.rmtree(work / "frames", ignore_errors=True)
    c, out = run(PY, "studio/farm.py", d, "--size", "320x180", "--samples", 4)
    say(c == 0, "drawing", last(out, 1))
    c, out = run(PY, "studio/farm.py", d, "--size", "320x180", "--samples", 4)
    say(c == 0 and "already" in out, "nothing is drawn twice", last(out, 1))
    c, out = run(PY, "studio/mix.py", d, "--no-credits")
    say(c == 0 and (work / "sound.wav").exists(), "sound", last(out, 1))
    c, out = run(PY, "studio/finish.py", d, "--size", "320x180", "--captions", "pop")
    v = d / "_test.mp4"
    say(c == 0 and v.exists(), "finished video", last(out, 1))
    q = run("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", v)[1]
    info = json.loads((work / "shots.json").read_text(encoding="utf-8"))
    want = sum(s["frames"] for s in info["shots"]) / info["fps"] + info.get("tail", 0)
    say(abs(float(q) - want) < 0.35, "length", f"{float(q):.2f} s, planned {want:.2f} s")


def sound():
    """Every mark an actor or an effect can leave has a sound."""
    from studio import mix
    c = [dict(name="music", t=0, text="playful", scene="a")]
    try:
        r = mix.estimate(c, [dict(name="a", t0=0, t1=5, ambience=None, music="playful")])
        say(isinstance(r, dict), "cost estimate", str(r)[:80])
    except Exception as e:                                                # noqa: BLE001
        say(False, "cost estimate", f"{type(e).__name__}: {e}")


def study():
    """The finished test video is taken apart again: its cuts are known."""
    v = ROOT / "films" / "_test" / "_test.mp4"
    if not v.exists():
        video()
    info = json.loads((ROOT / "films" / "_test" / "work" / "shots.json").read_text(encoding="utf-8"))
    c, out = run(PY, "studio/study.py", v, "zz_selftest", "--no-voice")
    f = ROOT / "samples" / "zz_selftest" / "study.json"
    if c or not f.exists():
        return say(False, "study", last(out, 4))
    n = len(json.loads(f.read_text(encoding="utf-8")).get("shots", []))
    say(abs(n - len(info["shots"])) <= 1, "study finds the cuts", f"{n} found, {len(info['shots'])} in the film")
    shutil.rmtree(f.parent)


def guides():
    """The stories shown in the guides work, and a change in a story spares the shots before it."""
    head = (ROOT / "studio" / "template" / "story.py").read_text(encoding="utf-8").replace("__NAME__", "_guide").split("# size:")[0]
    d = ROOT / "films" / "_guide"
    shutil.rmtree(d, ignore_errors=True)
    (d / "acts").mkdir(parents=True)                                      # a long story in several files
    (d / "acts" / "one.py").write_text("def act(film, who):\n    with film.scene('garden'):\n        who.place(0, 0)\n        who.do('wave').do('jump').do('dance')\n", encoding="utf-8", newline="\n")
    (d / "film.py").write_text(head + "from acts import one  # noqa: E402\n\nfilm = Story('_guide', __file__)\none.act(film, film.cast('ziggy'))\nfilm.run()\n", encoding="utf-8", newline="\n")
    c, out = run(PY, "studio/story.py", d / "film.py", "--mute")
    say(c == 0 and " s01_" in out, "a story in several files", "" if c == 0 else last(out, 3))
    shots = lambda: json.loads((d / "work" / "shots.json").read_text(encoding="utf-8"))["shots"]
    for f in ("README.md", "docs/writing-films.md", ".claude/skills/video/SKILL.md"):
        if f.startswith("docs/") and not (ROOT / f).exists():
            continue                                                      # only the copy on GitHub has it
        m = re.search(r"```python\n(film = Story.*?)```", (ROOT / f).read_text(encoding="utf-8"), re.S)
        if not m:
            say(False, f, "no example found")
            continue
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        (d / "film.py").write_text(head + m.group(1), encoding="utf-8", newline="\n")
        c, out = run(PY, "studio/cli.py", "board", "_guide", "--mute")
        say(c == 0, f"example of {pathlib.Path(f).name}", last(out, 4 if c else 1))
    if (d / "work" / "shots.json").exists():
        old = shots()
        s = (d / "film.py").read_text(encoding="utf-8")
        (d / "film.py").write_text(s.replace("film.run()", "    ziggy.feel('sad').do('sigh')\nfilm.run()"), encoding="utf-8", newline="\n")
        c, out = run(PY, "studio/cli.py", "board", "_guide", "--mute")
        new = shots() if c == 0 else []
        same = 0
        while same < min(len(old), len(new)) and old[same]["print"] == new[same]["print"]:
            same += 1
        say(same >= len(old) - 2, "a change at the end", f"{same} of {len(old)} shots stay as they were" if c == 0 else last(out, 4))
    shutil.rmtree(d, ignore_errors=True)


GROUPS = dict(code=code, words=words, library=library, plan=plan, guides=guides, draw=draw, video=video, sound=sound, study=study)
SAME = {"video": "draw"}                                                  # both work in films/_test*


def tidy():
    """The scenes of the test stories are 2 GB together and built again by every test: none stays on the disk."""
    for f in ROOT.glob("films/_test*/work/*.blend"):
        try:
            f.unlink()
        except OSError:                                                   # open in Blender: it goes after the next test
            pass


def main():
    from studio import turns
    want = sys.argv[1:] or list(GROUPS)
    t0 = time.time()
    for g in want:
        if g not in GROUPS:
            sys.exit(f"Groups: {', '.join(GROUPS)}")
        print(f"\n{g}: {GROUPS[g].__doc__.splitlines()[0]}", flush=True)
        try:                                                              # the same group in another window works in the same folders: one after the other
            with turns.queue(ROOT / "cache" / f"test_{SAME.get(g, g)}.busy", "test of this kind is running"):
                GROUPS[g]()
        except Exception as e:                                            # noqa: BLE001
            say(False, g, f"{type(e).__name__}: {e}")
    if {"draw", "video"} & set(want):                                         # only who built scenes: another test may be at work with them
        tidy()
    print(f"\n{'Everything works.' if not bad else str(len(bad)) + ' thing(s) do not work: ' + ', '.join(bad)}   ({time.time() - t0:.0f} s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
