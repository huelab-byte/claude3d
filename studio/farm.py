"""Draw a whole film (runs in the project's own Python).

    python studio/farm.py films/my_film [--work work] [--shots s01,s02] [--quality fast|good|best] [--workers 1] [--loose] [anything shoot.py understands]

Only what is missing or has changed is drawn: every shot carries a fingerprint of everything that can be seen in it. Stop it any time (Ctrl+C, or
switch the PC off); start it again and it carries on. The PC does not fall asleep meanwhile. If Blender crashes it is started again. A finished
shot is packed into a small clip (--loose leaves the PNG files alone). One Blender keeps a mid-range card (RTX 3060) busy; a stronger one may
gain from --workers 2.
"""
import ctypes
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
BLENDER = ROOT / "tools" / "blender" / "blender.exe"
SPEED = ROOT / "cache" / "speed.json"
sys.path.insert(0, str(ROOT / "studio"))
import pictures  # noqa: E402
import turns  # noqa: E402

GUESS = dict(fast=1.3, good=7.0, best=25.0)


def awake(on=True):
    """Ask Windows not to sleep while we work (the screen may go dark)."""
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))


def seconds_each(quality, size):
    """How long a picture took lately (measured), or a first guess."""
    try:
        return json.loads(SPEED.read_text())[f"{quality} {size[0] * size[1] // 100000}"]
    except (FileNotFoundError, KeyError, ValueError):
        return GUESS[quality] * max(0.25, size[0] * size[1] / 2073600)


def remember(quality, size, sec):
    try:
        d = json.loads(SPEED.read_text())
    except (FileNotFoundError, ValueError):
        d = {}
    k = f"{quality} {size[0] * size[1] // 100000}"
    d[k] = round(0.5 * d.get(k, sec) + 0.5 * sec, 3)
    SPEED.parent.mkdir(exist_ok=True)
    SPEED.write_text(json.dumps(d))


def nice(sec):
    return f"{sec:.0f} s" if sec < 90 else f"{sec / 60:.0f} min" if sec < 5400 else f"{sec / 3600:.1f} h"


PARTS = ("", ".mkv", ".pack.json", ".print")


def reuse(work, want):
    """Shots that only moved (a new shot before them changed their number) keep their pictures: they are found by fingerprint and renamed."""
    d = work / "frames"
    notes = {f.stem: f.read_text().strip() for f in d.glob("*.print")}
    free = {p: n for n, p in notes.items() if want.get(n) != p}
    moves = [(free.pop(p), n) for n, p in want.items() if notes.get(n) != p and p in free]
    for a, _ in moves:
        for x in PARTS:
            if (d / f"{a}{x}").exists():
                (d / f"{a}{x}").rename(d / f"moving_{a}{x}")
    for a, b in moves:
        pictures.drop(work, b)
        for x in PARTS:
            if (d / f"moving_{a}{x}").exists():
                t = d / f"{b}{x}"
                if t.is_dir():
                    t.rmdir() if not any(t.iterdir()) else shutil.rmtree(t)
                (d / f"moving_{a}{x}").replace(t)
    if moves:
        print(f"[farm] {len(moves)} shot(s) only moved, their pictures are used again")


def missing(work, info, shots, quality, size, extra=""):
    """[(shot, [numbers])] that have to be drawn. Pictures of a shot that looks different now are dropped first."""
    out = []
    (work / "frames").mkdir(parents=True, exist_ok=True)
    reuse(work, {s["name"]: f"{s['print']} {quality} {size[0]}x{size[1]}{extra}" for s in info["shots"] if s.get("print")})
    for s in shots:
        note = work / "frames" / f"{s['name']}.print"
        now = f"{s['print']} {quality} {size[0]}x{size[1]}{extra}" if s.get("print") else None
        was = note.read_text().strip() if note.exists() else None
        lack = pictures.have(work, s["name"], s["frames"])
        if now and was != now:                                            # it looks different now, or nobody knows how these were drawn
            pictures.drop(work, s["name"])
            lack = list(range(s["frames"]))
            note.write_text(now)
        if lack:
            out.append((s, lack))
    return out


PINK = "fatal error C9999: out of memory"                                 # no room to compile a material: everything made of it is drawn pink


def pink(work, n=1):
    """Did one of the Blenders at work run out of graphics memory? It does not stop then, it goes on with wrong pictures."""
    logs = [work / f"render_{i + 1}.log" for i in range(n)]
    return any(PINK in f.read_text(encoding="utf-8", errors="replace") for f in logs if f.exists())


def main():
    a = sys.argv[1:]
    film = pathlib.Path(a.pop(0)).resolve()

    def take(k, d=None, flag=False):
        if k not in a:
            return d
        i = a.index(k)
        v = True if flag else a[i + 1]
        del a[i:i + (1 if flag else 2)]
        return v
    n, work, loose = int(take("--workers", 1)), film / take("--work", "work"), take("--loose", False, True)
    ask, again = take("--ask", False, True), take("--again", False, True)
    pick = take("--shots")
    if not (work / "shots.json").exists():
        sys.exit(f"[farm] {work} has no scenes yet: studio board {film.name}")
    info = json.loads((work / "shots.json").read_text(encoding="utf-8"))
    quality = a[a.index("--quality") + 1] if "--quality" in a else info.get("quality") or "good"
    size = tuple(map(int, a[a.index("--size") + 1].split("x"))) if "--size" in a else tuple(info.get("size") or (1920, 1080))
    shots = [s for s in info["shots"] if pick is None or any(s["name"].startswith(x) for x in pick.split(","))]
    if "--out" in a or "--step" in a or "--stills" in a:                  # something special: hand it straight to Blender
        for b in dict.fromkeys(s.get("blend", f"{film.name}.blend") for s in shots):
            for turn in range(4):
                run(work / b, [*a, *(["--force"] if turn else []), *(["--shots", ",".join(s["name"] for s in shots if s.get("blend", f"{film.name}.blend") == b)] if "--stills" not in a else [])], work / "render_1.log").wait()
                if not pink(work):
                    break
                print("[farm] the graphics card had no memory left (something else is using it), drawing again", flush=True)
                time.sleep(20)
        return
    for left in (*(work / "frames").rglob("*.busy"), *(work / "frames").rglob("part_*.png"), *(work / "frames").rglob("*_part.png")):  # from a render that was stopped half-way
        left.unlink()
    extra = "".join(f" {k}" + (f"={a[a.index(k) + 1]}" if k in ("--samples", "--noise") else "") for k in ("--samples", "--noise", "--no-blur", "--blur") if k in a)
    if ask:                                                               # only tell how many seconds it would take
        notes = {f.read_text().strip() for f in (work / "frames").glob("*.print")} if not again else set()
        k = sum(s["frames"] if again or s.get("print") and f"{s['print']} {quality} {size[0]}x{size[1]}{extra}" not in notes else len(pictures.have(work, s["name"], s["frames"])) for s in shots)
        return print(round(k * seconds_each(quality, size)))
    if again:
        for s in shots:
            pictures.drop(work, s["name"])
    todo = missing(work, info, shots, quality, size, extra)
    want = sum(len(m) for _, m in todo)
    total = sum(s["frames"] for s in shots)
    if not want:
        print(f"[farm] all {total} pictures are there already")
        return
    each = seconds_each(quality, size)
    free = shutil.disk_usage(work).free / 1e9
    print(f"[farm] {want} of {total} pictures to draw ({quality}, {size[0]}x{size[1]}), about {nice(want * each)}", flush=True)
    if free < 3:
        sys.exit(f"[farm] only {free:.1f} GB free on this disk. Make room first (studio clean <film> removes pictures of finished films).")
    with turns.queue(ROOT / "cache" / "drawing.busy"):                    # several films can be started one after the other: they wait for their turn
        work_through(todo, want, total, film, work, info, a, n, loose, quality, size)
    dark = sum(f.read_text(encoding="utf-8", errors="replace").count("Shadow buffer full") for f in (work / f"render_{i + 1}.log" for i in range(n)) if f.exists())
    if dark:                                                              # the shadows that found no room are missing: patches of light come and go on the ground
        print(f"[farm] {dark} times there was no room for all the shadows: look whether light flickers on the ground (shadow_pool_size in shoot.py)", flush=True)


def work_through(todo, want, total, film, work, info, a, n, loose, quality, size):
    awake()
    t0, drawn, packed, fails, dry = time.time(), 0, set(), 0, 0
    packer = ThreadPoolExecutor(1)
    jobs = []

    def pack():
        for s, _ in todo:
            if s["name"] not in packed and len(pictures.loose(work, s["name"])) == s["frames"]:
                packed.add(s["name"])
                if not loose:
                    jobs.append(packer.submit(pictures.pack, work, s["name"], s["frames"], info["fps"]))
    left = lambda: sum(len([i for i in m if i not in pictures.loose(work, s["name"])]) for s, m in todo if s["name"] not in packed)
    try:
        for b in dict.fromkeys(s.get("blend", f"{film.name}.blend") for s, _ in todo):
            mine = [(s, m) for s, m in todo if s.get("blend", f"{film.name}.blend") == b]
            here = lambda: sum(len([i for i in m if i not in pictures.loose(work, s["name"])]) for s, m in mine if s["name"] not in packed)
            while here():
                before = here()
                t1 = time.time()
                crew = []
                for i in range(n):
                    turns.patience(low=5)
                    crew.append(run(work / b, [*a, "--shots", ",".join(s["name"] for s, _ in mine)], work / f"render_{i + 1}.log"))
                    time.sleep(1.0 if n > 1 else 0)
                told, first = time.time(), None
                while any(c.poll() is None for c in crew):
                    time.sleep(1)
                    if pink(work, n):
                        break
                    pack()
                    k = left()
                    if first is None and k < want - drawn:
                        first = (time.time(), k)
                    if time.time() - told > 20 and first and first[1] > k:
                        told = time.time()
                        pace = (told - first[0]) / (first[1] - k)
                        print(f"[farm] {total - k} of {total} pictures, about {nice(k * pace)} left", flush=True)
                if pink(work, n):                                         # what was drawn since may be pink: away with it, and once more
                    for c in crew:
                        c.terminate()
                        c.wait()
                    for s, _ in mine:
                        for f in (work / "frames" / s["name"]).glob("[0-9]*.png") if s["name"] not in packed else ():
                            if f.stat().st_mtime >= t1:
                                f.unlink()
                    dry += 1
                    if dry > 20:
                        sys.exit("[farm] The graphics card stays full. Close what is using it, then start the same command again.")
                    print("[farm] the graphics card had no memory left (something else is using it), waiting and drawing again", flush=True)
                    for x in (work / "frames").rglob("*.busy"):
                        x.unlink()
                    time.sleep(30)
                    continue
                pack()
                bad = any(c.returncode for c in crew)
                if here() and (bad or here() == before):
                    fails = 0 if here() < before else fails + 1
                    log = (work / "render_1.log").read_text(encoding="utf-8", errors="replace").splitlines()
                    if fails > 2 or here() == before and fails > 1:
                        sys.exit("[farm] Blender keeps stopping. The end of its report:\n" + "\n".join(log[-20:]))
                    print(f"[farm] Blender stopped early ({here()} pictures of this scene left), starting it again", flush=True)
                    for x in (work / "frames").rglob("*.busy"):
                        x.unlink()
            drawn = want - left()
            sec = time.time() - t1
            if before > 40:
                remember(quality, size, sec / before)
        for j in jobs:
            j.result()
    except KeyboardInterrupt:
        for c in crew:
            c.terminate()
        print("\n[farm] stopped; the same command carries on from here")
        raise SystemExit(130)
    finally:
        awake(False)
    print(f"[farm] {want} pictures in {nice(time.time() - t0)}", flush=True)


def run(blend, args, log):
    if not blend.exists():
        sys.exit(f"[farm] {blend} is missing: build the film first")
    f = open(log, "w", encoding="utf-8")
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0  # the PC stays usable
    return subprocess.Popen([str(BLENDER), "-b", str(blend), "--python-exit-code", "1", "--python", str(ROOT / "studio" / "shoot.py"), "--", *map(str, args)], stdout=f, stderr=subprocess.STDOUT, creationflags=flags)


if __name__ == "__main__":
    main()
