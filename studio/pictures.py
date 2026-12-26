"""The drawn pictures of a film: loose PNG files while a shot is being drawn, one small clip once it is finished.

    frames/<shot>/0000.png ...     as the renderer writes them (about 3 to 4 MB each in full HD)
    frames/<shot>.mkv              the same pictures packed, about a tenth of the size, no difference to the eye

    have(work, shot, n)            numbers that are still missing ([] = complete)
    read(work, shot, i)            one picture (BGR, 8 bit), whichever form it has
    stream(work, shot, n)          all pictures in order, read ahead
    pack(work, shot, n, fps)       PNG files -> clip; the PNG files go only after the clip was read back and compared
    stamp(work, shot, n)           changes when a picture changes (finish.py keeps what it made from unchanged pictures)
    drop(work, shot)               forget a shot's pictures (to draw it again)

    python studio/pictures.py films/my_film [--work work] [--shots s01,s02]      packs every finished shot of a film
"""
import json
import os
import pathlib
import re
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

GOP = 12
QUALITY = ["-c:v", "libx264", "-preset", "medium", "-crf", "7", "-pix_fmt", "yuv444p10le", "-g", str(GOP), "-bf", "2"]
TO_YUV = "format=gbrp,zscale=matrix=709:range=full,format=yuv444p10le"
TO_RGB = "settb=1/24000,setpts=N*1000,zscale=matrixin=709:rangein=full:matrix=gbr:range=full,format=gbrp,format=bgr24"


def folder(work, shot):
    return pathlib.Path(work) / "frames" / shot


def clip(work, shot):
    return pathlib.Path(work) / "frames" / f"{shot}.mkv"


def loose(work, shot):
    """Numbers of the PNG files that are there."""
    try:
        return {int(e.name[:-4]) for e in os.scandir(folder(work, shot)) if re.fullmatch(r"\d+\.png", e.name) and e.stat().st_size > 0}
    except FileNotFoundError:
        return set()


def facts(work, shot):
    """dict(frames, size) of a packed shot, or None."""
    f = clip(work, shot)
    note = f.with_suffix(".pack.json")
    if not f.exists():
        return None
    if note.exists():
        q = json.loads(note.read_text())
        if q["bytes"] == f.stat().st_size:
            return q
    r = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v", "-show_entries", "stream=width,height,nb_read_packets", "-of", "json", str(f)], capture_output=True, text=True)
    try:
        s = json.loads(r.stdout)["streams"][0]
        q = dict(frames=int(s["nb_read_packets"]), size=[s["width"], s["height"]], bytes=f.stat().st_size)
    except (KeyError, IndexError, ValueError):
        return None
    note.write_text(json.dumps(q))
    return q


def have(work, shot, n):
    """Numbers of the pictures that are still missing. A loose PNG wins over the packed clip."""
    q = facts(work, shot)
    there = loose(work, shot) | set(range(q["frames"] if q else 0))
    return [i for i in range(n) if i not in there]


def size(work, shot):
    """(width, height) of a shot's pictures, or None."""
    q = facts(work, shot)
    if q:
        return tuple(q["size"])
    k = loose(work, shot)
    if not k:
        return None
    with open(folder(work, shot) / f"{min(k):04d}.png", "rb") as f:
        b = f.read(24)
    return int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")


def _png(path):
    b = np.fromfile(str(path), np.uint8) if pathlib.Path(path).exists() else np.empty(0, np.uint8)     # not cv2.imread: it cannot open a folder with a Bangla name
    a = cv2.imdecode(b, cv2.IMREAD_COLOR) if len(b) else None
    if a is None:
        raise SystemExit(f"Missing or broken picture: {path} (run the render again, it fills the gaps)")
    return a


def _clip(work, shot, start, count):
    w, h = facts(work, shot)["size"]
    f = clip(work, shot)
    skip = max(start - start % GOP, 0)
    fps = _fps(f)
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", f"{(skip - 0.5) / fps:.5f}"] if skip else []) + ["-i", str(f), "-frames:v", str(start - skip + count), "-vf", TO_RGB, "-r", "24", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3)
    try:
        for i in range(start - skip + count):
            b = p.stdout.read(w * h * 3)
            if len(b) < w * h * 3:
                raise SystemExit(f"{f} ends early (picture {skip + i}); delete it and draw the shot again")
            if i >= start - skip:
                yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.wait()


_rates = {}


def _fps(f):
    if f not in _rates:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", str(f)], capture_output=True, text=True).stdout.strip().strip(",")
        a, b = r.split("/")
        _rates[f] = int(a) / int(b)
    return _rates[f]


def read(work, shot, i):
    p = folder(work, shot) / f"{i:04d}.png"
    if p.exists():
        return _png(p)
    q = facts(work, shot)
    if not q or i >= q["frames"]:
        raise SystemExit(f"Missing picture: {p} (run the render again, it fills the gaps)")
    return next(_clip(work, shot, i, 1)).copy()


def stream(work, shot, n, start=0, ahead=6):
    """Pictures start ... start+n-1 in order."""
    k = loose(work, shot)
    if facts(work, shot) and not k:
        yield from _clip(work, shot, start, n)
        return
    with ThreadPoolExecutor(min(ahead, 6)) as ex:
        q, it = deque(), iter(range(start, start + n))
        for i in it:
            q.append(ex.submit(read, work, shot, i))
            if len(q) >= ahead:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()


def stamp(work, shot, n):
    k = loose(work, shot)
    if k:
        s = [e.stat() for e in os.scandir(folder(work, shot)) if re.fullmatch(r"\d+\.png", e.name)]
        return f"png {len(s)} {sum(x.st_size for x in s)} {max(x.st_mtime_ns for x in s)}"
    f = clip(work, shot)
    return f"mkv {f.stat().st_size} {f.stat().st_mtime_ns}" if f.exists() else "none"


def pack(work, shot, n, fps=24, keep=False):
    """Returns (bytes before, bytes after), or None when there is nothing to pack (already packed, or pictures missing)."""
    k = loose(work, shot)
    if not k or [i for i in range(n) if i not in k]:
        return None
    d, out = folder(work, shot), clip(work, shot)
    part = out.with_suffix(".part.mkv")
    before = sum((d / f"{i:04d}.png").stat().st_size for i in range(n))
    w, h = size_of(d / f"{min(k):04d}.png")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(fps), "-start_number", "0", "-i", str(d / "%04d.png"), "-frames:v", str(n), "-vf", TO_YUV, *QUALITY,
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "pc", str(part)], check=True)
    out.with_suffix(".pack.json").unlink(missing_ok=True)
    os.replace(part, out)
    out.with_suffix(".pack.json").write_text(json.dumps(dict(frames=n, size=[w, h], bytes=out.stat().st_size)))
    worst, seen = 99.0, 0
    look = set(np.linspace(0, n - 1, min(n, 6)).astype(int).tolist())
    for i, a in enumerate(_clip(work, shot, 0, n)):                       # read every picture back before anything is deleted
        seen += 1
        if i in look:
            e = float(np.mean((a.astype(np.float32) - _png(d / f"{i:04d}.png")) ** 2))
            worst = min(worst, 10 * np.log10(255 ** 2 / max(e, 1e-6)))
    if seen != n or worst < 36:
        out.unlink()
        out.with_suffix(".pack.json").unlink(missing_ok=True)
        raise SystemExit(f"Packing {shot} went wrong ({seen} of {n} pictures, {worst:.0f} dB); the PNG files are still there")
    if not keep:
        for i in range(n):
            (d / f"{i:04d}.png").unlink()
        if not any(d.iterdir()):
            d.rmdir()
    return before, out.stat().st_size


def size_of(path):
    with open(path, "rb") as f:
        b = f.read(24)
    return int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")


def drop(work, shot):
    for i in loose(work, shot):
        (folder(work, shot) / f"{i:04d}.png").unlink()
    for f in (clip(work, shot), clip(work, shot).with_suffix(".pack.json")):
        f.unlink(missing_ok=True)


def main():
    a = sys.argv[1:]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    work = pathlib.Path(a[0]) / opt("--work", "work")
    info = json.loads((work / "shots.json").read_text(encoding="utf-8"))
    only = opt("--shots").split(",") if "--shots" in a else None
    b0 = b1 = 0
    for s in info["shots"]:
        if only and s["name"] not in only:
            continue
        r = pack(work, s["name"], s["frames"], info["fps"])
        if r:
            b0, b1 = b0 + r[0], b1 + r[1]
            print(f"[pictures] {s['name']}: {r[0] / 1e6:.0f} -> {r[1] / 1e6:.0f} MB", flush=True)
    print(f"[pictures] saved {(b0 - b1) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
