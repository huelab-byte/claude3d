"""Watch a sample video and write down HOW it is told: cuts, rhythm, camera, picture sizes, light, sound and structure.

    python studio/study.py sample.mp4 my_sample [--no-voice] [--out folder]        a video, or a folder with pictures (a storyboard)
    python studio/study.py --sizes my_sample "1 wide, 2-4 close, 5 medium"         correct the guessed picture sizes after a look at the sheets

Writes samples/<name>/
    study.md          to read first: a page for whoever writes the story
    sheets/*.jpg      three pictures of every shot with number and time, and one overview of the whole film
    study.json        everything as numbers; "blueprint" is what a film uses that was told to be like this sample
    transcript.txt    who says what and when (ElevenLabs Scribe; --no-voice leaves it out and costs nothing)

Rhythm, structure and mood may be followed. The story, the characters and the words of a sample stay where they are.
"""
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import captions as words

F32 = np.float32
SR = 16000
PICTURES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _keep(path, pic, how=()):
    """cv2.imwrite cannot write into a folder with a Bangla name."""
    cv2.imencode(pathlib.Path(path).suffix, pic, how)[1].tofile(str(path))


def log(*a):
    print("[study]", *a, flush=True)


# ---------------------------------------------------------------- what kind of file

def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)], capture_output=True, text=True, encoding="utf-8")
    try:
        q = json.loads(r.stdout)
        v = next(s for s in q["streams"] if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic"))
    except (ValueError, KeyError, StopIteration):
        raise SystemExit(f"{path} is not a video that can be read")
    a, b = map(int, (v.get("avg_frame_rate") if v.get("avg_frame_rate", "0/0") != "0/0" else v["r_frame_rate"]).split("/"))
    w, h = v["width"], v["height"]
    turn = next((abs(int(float(d["rotation"]))) for d in v.get("side_data_list", []) if "rotation" in d), 0)
    if turn % 180 == 90:
        w, h = h, w
    sar = v.get("sample_aspect_ratio", "1:1").split(":")
    if len(sar) == 2 and int(sar[0]) and int(sar[1]) and abs(int(sar[0]) / int(sar[1]) - 1) > 0.02:
        w = int(round(w * int(sar[0]) / int(sar[1])))
    k = w / h
    return dict(file=pathlib.Path(path).name, seconds=round(float(q["format"].get("duration") or v.get("duration") or 0), 3), fps=round(a / max(b, 1), 3), size=[w, h],
                shape="tall" if k < 0.65 else "portrait" if k < 0.92 else "square" if k < 1.12 else "wide" if k < 2.1 else "cinema",
                sound=any(s["codec_type"] == "audio" for s in q["streams"]), subtitles=any(s["codec_type"] == "subtitle" for s in q["streams"]))


# ---------------------------------------------------------------- pictures

def decode(path, size, rate):
    w, h = size
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", f"fps={rate:.5f},scale={w}:{h}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 8)
    while True:
        b = p.stdout.read(w * h * 3)
        if len(b) < w * h * 3:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.stdout.close()
    p.wait()


def features(a, tiny, keep):
    """Everything one picture tells by itself."""
    s = cv2.resize(a, tiny, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB)
    L = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.0).astype(F32)
    m, d = float(L.mean()), float(L.std())
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    live = (hsv[..., 1] > 40) & (hsv[..., 2] > 40)
    hist = np.concatenate([np.histogram2d(hsv[..., 0][live], hsv[..., 1][live], (16, 3), ((0, 180), (40, 256)))[0].ravel(), np.histogram(hsv[..., 2][~live], 8, (0, 256))[0], 0.5 * np.histogram(hsv[..., 2], 8, (0, 256))[0]]).astype(F32)
    b, g, r = (float(x) for x in s.reshape(-1, 3).mean(0))
    return dict(small=((L - m) / (d + 4)).astype(F32).ravel(), raw=L.ravel(), hist=np.sqrt(hist / hist.sum()), grid=cv2.resize(lab, (8, 8), interpolation=cv2.INTER_AREA).astype(F32).ravel(),
                mean=m / 255, dev=d / 255, sat=float(hsv[..., 1].mean()) / 255, warm=(r - b) / 255, jpeg=cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 86])[1] if keep else None)


def movement(p, q, cells=(24, 14)):
    """Camera movement from picture p to q (gray): (dx, dy, zoom, turn, trust) and where something moves by itself."""
    h, w = p.shape
    pts = cv2.goodFeaturesToTrack(p, 220, 0.004, max(w, h) // 34)
    none = (0.0, 0.0, 1.0, 0.0, 0.0), None, 0.0
    if pts is None or len(pts) < 12:
        return none
    to, ok, err = cv2.calcOpticalFlowPyrLK(p, q, pts, None, winSize=(17, 17), maxLevel=4)
    ok = ok.ravel() == 1
    a, b = pts[ok].reshape(-1, 2), to[ok].reshape(-1, 2)
    if len(a) < 12:
        return none
    M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.3, maxIters=600, confidence=0.98)
    if M is None:
        return none
    s = float(np.hypot(M[0, 0], M[1, 0]))
    c = np.array([w / 2, h / 2])
    d = M[:, :2] @ c + M[:, 2] - c
    trust = float(inl.mean())
    if trust < 0.25 or not 0.7 < s < 1.4:
        return none
    rest = np.linalg.norm(b - (a @ M[:, :2].T + M[:, 2]), axis=1)
    diff = cv2.absdiff(cv2.warpAffine(p, M, (w, h), borderMode=cv2.BORDER_REPLICATE), q)
    own = cv2.resize((cv2.GaussianBlur(diff, (0, 0), 2) > 9).astype(F32), cells, interpolation=cv2.INTER_AREA)
    return (float(d[0] / w), float(d[1] / h), s, float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), trust), own, float(np.minimum(rest, 40).mean() / w)


def watch(path, info):
    """Go through the film once at small size; returns arrays, one row per analysed picture."""
    w, h = info["size"]
    k = 480 / max(w, h)
    size = (max(int(round(w * k / 2)) * 2, 16), max(int(round(h * k / 2)) * 2, 16))
    sec = max(info["seconds"], 0.1)
    rate = min(info["fps"], 30.0, max(15000 / sec, 5.0))
    tiny = (64, 36) if w > 1.12 * h else (36, 64) if h > 1.12 * w else (48, 48)
    near = (int(size[0] * 2 / 3), int(size[1] * 2 / 3))
    hop = max(int(round(rate / 10)), 1)                                   # camera movement is measured about ten times a second
    keep = max(int(np.ceil(sec * rate / 6000)), 1)
    rows, moves, batch, last = [], [], [], None

    def one(job):
        i, a = job
        gray = cv2.cvtColor(cv2.resize(a, near, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) if i % hop == 0 else None
        return features(a, tiny, i % keep == 0), gray
    with ThreadPoolExecutor(12) as ex:
        def flush():
            nonlocal last
            out = list(ex.map(one, batch))
            rows.extend(o[0] for o in out)
            grays = [(batch[n][0], o[1]) for n, o in enumerate(out) if o[1] is not None]
            if last is not None:
                grays.insert(0, last)
            if len(grays) > 1:
                moves.extend((i, *r) for (i, _), r in zip(grays[1:], ex.map(lambda z: movement(*z), [(p[1], q[1]) for p, q in zip(grays[:-1], grays[1:])])))
            last = grays[-1] if grays else last
            batch.clear()
        for i, a in enumerate(decode(path, size, rate)):
            batch.append((i, a))
            if len(batch) >= 192:
                flush()
        if batch:
            flush()
    if len(rows) < 2:
        raise SystemExit("The video has no pictures that could be read")
    col = lambda n: np.stack([r[n] for r in rows]) if isinstance(rows[0][n], np.ndarray) else np.array([r[n] for r in rows], F32)
    F = {n: col(n) for n in ("small", "raw", "hist", "grid", "mean", "dev", "sat", "warm")}
    F["jpeg"] = [r["jpeg"] for r in rows]
    F["keep"], F["rate"], F["n"], F["tiny"], F["size"] = keep, rate, len(rows), tiny, size
    F["mi"] = np.array([m[0] for m in moves], int)
    F["cam"] = np.array([m[1] for m in moves], F32).reshape(-1, 5)
    F["own"] = [m[2] for m in moves]
    F["self"] = np.array([m[3] for m in moves], F32)
    return F


def unlike(F, a, b):
    """How different pictures a and b are (0 = same, 0.6 and more = another shot); a, b: arrays of numbers."""
    a, b = np.clip(a, 0, F["n"] - 1), np.clip(b, 0, F["n"] - 1)
    out = np.empty(len(a), F32)
    for k in range(0, len(a), 4000):
        i, j = a[k:k + 4000], b[k:k + 4000]
        ncc = np.einsum("ij,ij->i", F["small"][i], F["small"][j]) / np.sqrt(np.maximum(np.einsum("ij,ij->i", F["small"][i], F["small"][i]) * np.einsum("ij,ij->i", F["small"][j], F["small"][j]), 1e-6))
        hel = np.sqrt(np.clip(1 - np.einsum("ij,ij->i", F["hist"][i], F["hist"][j]), 0, 1))
        grid = np.clip(np.abs(F["grid"][i] - F["grid"][j]).mean(1) / 26, 0, 1)
        out[k:k + 4000] = 0.40 * np.clip(1 - ncc, 0, 1) + 0.35 * hel + 0.25 * grid
    return out


def cuts(F):
    """[(picture number where a new shot starts, "cut" | "dissolve" | "fade")]"""
    n, rate = F["n"], F["rate"]
    i = np.arange(1, n)
    ago = (1, 2, 3) if rate > 18 else (1, 2)
    p = np.min([unlike(F, i - a, i + b) for a in ago for b in range(len(ago))], 0)      # everything before differs from everything after
    p[:0] = 0
    step = unlike(F, i - 1, i)
    r = max(int(0.5 * rate), 3)
    pad = np.pad(p, r, mode="reflect") if len(p) > r else np.pad(p, r, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * r + 1)
    usual = np.median(win, 1)
    second = np.partition(np.delete(win, [r - 1, r, r + 1], 1), -3, 1)[:, -3]            # what the neighbourhood reaches by movement alone
    lim = np.maximum(0.20, np.maximum(2.6 * usual + 0.09, 1.25 * np.minimum(second, 0.30)))
    q = max(int(round(0.14 * rate)), 1)
    out = []
    for k in np.argsort(-p):
        if p[k] <= 0.20:
            break
        if p[k] > lim[k] and step[k] > 0.5 * p[k] and all(abs(k - o) > q for o in out):
            out.append(int(k))
    found = {o + 1: "cut" for o in out}
    # a flash: the picture jumps to white (or black) and comes back as it was
    s = sorted(found)
    flash = []
    for a, b in zip(s[:-1], s[1:]):
        if a in found and b in found and b - a <= 0.45 * rate:
            blank = F["dev"][a:b].mean() < 0.06 or F["mean"][a:b].mean() > max(F["mean"][max(a - 2, 0)], F["mean"][min(b + 1, n - 1)]) + 0.12
            if blank and unlike(F, np.array([a - 1]), np.array([b + 1]))[0] < 0.24:
                found.pop(a), found.pop(b)
                flash.append((a, b))
    for a in list(found):                                                 # a flash that fades out slowly: one jump, then back to the same picture
        z = min(a + int(0.7 * rate), n - 1)
        if F["mean"][a] > F["mean"][a - 1] + 0.12 and unlike(F, np.array([a - 1]), np.array([z]))[0] < 0.16:
            found.pop(a)
            flash.append((a, z))
    # dissolves and fades: the pictures in between are a mixture of both ends
    best = {}
    for sec in (0.3, 0.5, 0.8, 1.2):
        L = max(int(round(sec * rate)), 4)
        if n <= L + 4:
            continue
        a = np.arange(0, n - L)
        d = unlike(F, a, a + L)
        for k in np.flatnonzero(d > 0.30):
            e0, e1 = F["raw"][k], F["raw"][k + L]
            span = float(np.linalg.norm(e1 - e0))
            if span < 1:
                continue
            miss = max(float(np.linalg.norm(F["raw"][k + int(round(u * L))] - ((1 - u) * e0 + u * e1))) / span for u in (0.25, 0.5, 0.75))
            if miss < 0.26:
                m = k + L // 2
                if d[k] - miss > best.get(m, (-1,))[0]:
                    best[m] = (d[k] - miss, L)
    for m in sorted(best, key=lambda m: -best[m][0]):
        L = best[m][1]
        a, b = max(m - L // 2, 0), min(m + L // 2, n - 1)
        lo, hi = (a, b) if F["dev"][a] < F["dev"][b] else (b, a)
        if F["dev"][lo] < 0.5 * F["dev"][hi] and F["dev"][lo] < 0.09 and F["mean"][lo] > 0.3 and any(abs(f - m) < 1.1 * rate for f in found):
            continue                                                      # the picture clears up out of white (snow, smoke, light) right after a cut: no new shot
        if all(abs(m - f) > max(0.6 * L, 0.35 * rate) for f in found) and not any(a - L <= m <= b + L for a, b in flash):
            black = F["mean"][max(m - L, 0):m + L].min() < 0.035
            found[m] = "fade" if black else "dissolve"
    # down to black and up again is one change; a longer black is a piece of its own
    dark = np.append((F["mean"] < 0.05) & (F["dev"] < 0.05), False)
    a = None
    for k, v in enumerate(dark):
        if v and a is None:
            a = k
        elif not v and a is not None:
            b, w = k, 0.5 * rate
            for f in [f for f in found if a - w < f < b + w]:
                found.pop(f)
            if b - a < 1.0 * rate and a > 2 and b < n - 2:
                found[(a + b) // 2] = "fade"
            elif b - a > 0.3 * rate:
                found.update({x: "fade" for x in (a, b) if 2 < x < n - 2})
            a = None
    return sorted(found.items()), flash


# ---------------------------------------------------------------- one shot

def frame(F, i):
    k = int(round(i / F["keep"])) * F["keep"]
    while F["jpeg"][min(max(k, 0), F["n"] - 1)] is None:
        k -= F["keep"]
    return cv2.imdecode(F["jpeg"][min(max(k, 0), F["n"] - 1)], cv2.IMREAD_COLOR)


def camera_of(F, a, b):
    """(name, amount, speed, dict of numbers) of the camera movement between pictures a and b."""
    k = np.flatnonzero((F["mi"] > a + 1) & (F["mi"] < b - 1) & (F["cam"][:, 4] > 0))
    sec = (b - a) / F["rate"]
    if len(k) < 2:
        return "still", 0.0, "", dict(pan=0, tilt=0, zoom=1, shake=0)
    c = F["cam"][k]
    full = sec / (len(k) * max(F["mi"][1] - F["mi"][0], 1) / F["rate"]) if len(F["mi"]) > 1 else 1.0
    full = min(max(full, 1.0), 1.6)
    med = lambda v: np.median(np.lib.stride_tricks.sliding_window_view(np.pad(v, 2, mode="edge"), 5), 1)
    x, y, z = med(c[:, 0]), med(c[:, 1]), med(np.log(c[:, 2]))
    pan, tilt, zoom = float(x.sum() * full), float(y.sum() * full), float(z.sum() * full)
    shake = float(np.sqrt(np.mean((c[:, 0] - x) ** 2 + (c[:, 1] - y) ** 2)))
    same = lambda v, s: float((np.sign(v) == np.sign(s))[np.abs(v) > 1e-4].mean()) if (np.abs(v) > 1e-4).any() else 0
    cand = [("push in" if zoom > 0 else "pull out", abs(zoom) * 0.5, same(z, zoom), abs(zoom)), ("pan left" if pan > 0 else "pan right", abs(pan), same(x, pan), abs(pan)),
            ("tilt up" if tilt > 0 else "tilt down", abs(tilt) * 0.8, same(y, tilt), abs(tilt))]
    name, weight, steady, amount = max(cand, key=lambda q: q[1] * (0.4 + q[2]))
    num = dict(pan=round(-pan, 3), tilt=round(tilt, 3), zoom=round(float(np.exp(zoom)), 3), shake=round(shake, 4))
    if weight < (0.022 if "p" == name[0] and name in ("push in", "pull out") else 0.05) or steady < 0.6:
        return ("shake" if shake > 0.010 else "handheld" if shake > 0.0022 else "still"), round(shake, 4), "", num
    if shake > 0.012 and weight < 12 * shake:
        return "shake", round(shake, 4), "", num
    v = weight / sec
    return name, round(float(np.exp(zoom)) if name in ("push in", "pull out") else amount, 3), "slow" if v < 0.05 else "medium" if v < 0.22 else "fast", num


def size_of(F, a, b, pic):
    """(wide | medium | close, share of the picture's height): only a guess, from what moves and what catches the eye."""
    k = [i for i in range(len(F["mi"])) if a + 1 < F["mi"][i] < b - 1 and F["own"][i] is not None]
    m = words.interest(pic)
    m = cv2.resize(m, (24, 14), interpolation=cv2.INTER_AREA)
    m = m / (m.max() + 1e-6)
    if k:
        o = np.mean([F["own"][i] for i in k[:80]], 0)
        if o.max() > 0.12:
            m = 0.55 * m + 0.65 * np.clip(o / max(np.percentile(o, 98), 1e-6), 0, 1)
    t = (m > max(0.45 * m.max(), m.mean() + 0.35 * m.std())).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(t, connectivity=8)
    if n < 2:
        return "medium", 0.5
    j = 1 + int(np.argmax([m[lab == i].sum() for i in range(1, n)]))
    share = max(st[j, 3] / 14, 0.8 * st[j, 2] / 24) * (0.6 + 0.4 * st[j, 4] / max(st[j, 2] * st[j, 3], 1))
    return ("wide" if share < 0.36 else "medium" if share < 0.66 else "close"), round(float(share), 2)


def palette(px, k=5):
    """[(hex, share)] of the main colours."""
    lab = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(F32)
    k = min(k, len(np.unique(lab, axis=0)))
    cv2.setRNGSeed(3)
    _, l, c = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 24, 0.6), 2, cv2.KMEANS_PP_CENTERS)
    n = np.bincount(l.ravel(), minlength=k) / len(lab)
    rgb = cv2.cvtColor(np.clip(c, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)
    return [("#%02x%02x%02x" % tuple(int(v) for v in rgb[i]), round(float(n[i]), 3)) for i in np.argsort(-n)]


def written(F, a, b):
    """Is there writing in the lower part, as burnt-in subtitles would be? One picture."""
    pic = frame(F, (a + b) // 2)
    h, w = pic.shape[:2]
    g = cv2.cvtColor(pic[int(0.58 * h):int(0.97 * h)], cv2.COLOR_BGR2GRAY)
    e = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    e = ((e > 90) & (cv2.dilate(g, np.ones((5, 5), np.uint8)) > 200)).astype(np.uint8)
    e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((3, 13), np.uint8))
    n, _, st, ce = cv2.connectedComponentsWithStats(e)
    return any(st[i, 2] > 0.14 * w and 0.02 * h < st[i, 3] < 0.13 * h and st[i, 2] > 2.8 * st[i, 3] and st[i, 4] > 0.5 * st[i, 2] * st[i, 3] and abs(ce[i, 0] / w - 0.5) < 0.16 for i in range(1, n))


# ---------------------------------------------------------------- sound

def listen(path, seconds):
    """Loudness, silences, accents, tempo."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True).stdout
    a = np.frombuffer(raw, np.int16)
    if len(a) < SR // 2:
        return None
    n = len(a) // 800
    db = np.concatenate([10 * np.log10(np.mean((a[k * 800:(k + 1000) * 800][:min(1000, n - k) * 800].astype(F32) / 32768).reshape(-1, 800) ** 2, 1) + 1e-9) for k in range(0, n, 1000)])   # every 50 ms
    top = float(np.percentile(db, 95))
    if top < -65:
        return None
    hop, size = 160, 512                                                  # 10 ms
    win = np.hanning(size).astype(F32)
    bands = np.unique(np.geomspace(2, size // 2, 26).astype(int))
    flux, talk, prev = [], [], None
    for k in range(0, len(a) - size, hop * 6000):
        x = a[k:k + hop * 6000 + size].astype(F32) / 32768
        m = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, size)[::hop][:6000] * win, axis=1)).astype(F32)
        e = np.log1p(60 * np.stack([m[:, i:j].mean(1) for i, j in zip(bands[:-1], bands[1:])], 1))
        d = np.diff(e, axis=0, prepend=e[:1] if prev is None else prev[None])
        flux.append(np.maximum(d, 0).mean(1))
        talk.append(m[:, 10:100].sum(1) / (m.sum(1) + 1e-6))
        prev = e[-1]
    flux, talk = np.concatenate(flux), np.concatenate(talk)
    slow = np.convolve(flux, np.ones(41) / 41, "same")
    on = np.maximum(flux - slow, 0)
    # tempo: how well the accents fit on top of themselves when shifted
    z = on[:120 * 100 * 3] - on[:120 * 100 * 3].mean()
    N = 1 << int(np.ceil(np.log2(2 * len(z))))
    f = np.fft.rfft(z, N)
    ac = np.fft.irfft(f * np.conj(f), N)[:400]
    lag = np.arange(30, 110)                                              # 55 to 200 beats a minute
    ac = ac / max(ac[0], 1e-9)
    score = (ac[lag] + 0.5 * ac[np.minimum(2 * lag, 399)]) * np.exp(-0.5 * (np.log2(6000 / lag / 118) / 0.75) ** 2)
    j = int(np.argmax(score))
    if 0 < j < len(lag) - 1:
        y0, y1, y2 = score[j - 1:j + 2]
        fine = lag[j] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-9)
    else:
        fine = lag[j]
    trust = float(np.clip(ac[lag[j]] * 2.2, 0, 1))
    # accents: sudden and loud
    lim = on.mean() + 3.2 * on.std()
    acc = []
    for i in np.argsort(-on):
        if on[i] < lim or len(acc) >= max(12, seconds * 1.2):
            break
        if all(abs(i - q) > 18 for q in acc):
            acc.append(int(i))
    quiet, run = [], None
    lim = max(-52.0, top - 34)
    for i, v in enumerate(np.append(db, 0)):
        if v < lim and run is None:
            run = i
        elif v >= lim and run is not None:
            if i - run >= 8:
                quiet.append([round(run * 0.05, 2), round(i * 0.05, 2)])
            run = None
    lively = np.convolve(np.abs(np.diff(db, prepend=db[0])) > 3.5, np.ones(20) / 20, "same")
    t50 = talk[np.minimum((np.arange(len(db)) * 5 + 2), len(talk) - 1)]
    voice = float(((t50 > 0.62) & (db > top - 22) & (lively > 0.25)).mean())
    return dict(db=db, top=top, tempo=round(6000 / fine, 1), tempo_trust=round(trust, 2), accents=sorted(round(i / 100, 2) for i in acc), silence=quiet, voice=voice, onset=on)


def transcribe(path, folder, language=None):
    """[(t0, t1, speaker, text)] through ElevenLabs Scribe; the answer is kept, the same sound never costs twice."""
    import eleven
    import requests
    mp3 = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-t", "2700", "-ac", "1", "-ar", "24000", "-b:a", "48k", "-map_metadata", "-1", "-f", "mp3", "-"], capture_output=True, check=True).stdout
    tag = hashlib.sha1(mp3).hexdigest()[:16]
    f = folder / "heard.json"
    q = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if q.get("sound") != tag:
        data = dict(model_id="scribe_v1", diarize="true", timestamps_granularity="word", tag_audio_events="true")
        if language:
            data["language_code"] = language
        r = requests.post(eleven.API + "speech-to-text", headers={"xi-api-key": eleven.key()}, data=data, files={"file": ("sample.mp3", mp3, "audio/mpeg")}, timeout=900)
        if r.status_code != 200:
            raise RuntimeError(f"speech to text answered {r.status_code}: {r.text[:160]}")
        r = r.json()
        q = dict(sound=tag, language=r.get("language_code"), words=[[w.get("text", ""), w.get("start"), w.get("end"), w.get("speaker_id"), w.get("type", "word")] for w in r.get("words", [])])
        f.write_text(json.dumps(q, ensure_ascii=False), encoding="utf-8")
    lines, events = [], []
    for text, a, b, who, kind in q["words"]:
        if kind == "audio_event":
            events.append([round(a or 0, 2), round(b or 0, 2), text.strip("() ")])
        elif kind == "word" and a is not None:
            last = lines[-1] if lines else None
            if last and last[2] == who and a - last[1] < 0.8 and not (re.search(r"[.!?।]$", last[3]) and len(last[3]) > 25):
                last[1], last[3] = b, last[3] + " " + text
            else:
                lines.append([a, b, who, text])
    return q.get("language"), [dict(t0=round(a, 2), t1=round(b, 2), who=w or "speaker", text=t) for a, b, w, t in lines], events


# ---------------------------------------------------------------- sheets

def clock(t):
    return f"{int(t) // 60}:{t % 60:05.2f}"


def label(a, text, x, y, k=0.46, c=(255, 255, 255)):
    cv2.putText(a, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, k, c, 1, cv2.LINE_AA)


def sheets(F, shots, folder, wide):
    d = folder / "sheets"
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.jpg"):
        f.unlink()
    ph = 118 if wide else 190
    pw = int(round(ph * F["size"][0] / F["size"][1]))
    cols = max(1, round(1720 / (3 * pw + 10)))
    per = cols * max(1, 1100 // (ph + 24))
    for s0 in range(0, len(shots), per):
        part = shots[s0:s0 + per]
        rows = int(np.ceil(len(part) / cols))
        sheet = np.full((rows * (ph + 24) + 6, cols * (3 * pw + 10) + 6, 3), 24, np.uint8)
        for k, s in enumerate(part):
            x, y = 6 + (k % cols) * (3 * pw + 10), 6 + (k // cols) * (ph + 24)
            for j, u in enumerate((0.12, 0.5, 0.88)):
                sheet[y + 18:y + 18 + ph, x + j * pw:x + (j + 1) * pw - 2] = cv2.resize(frame(F, s["_a"] + u * (s["_b"] - 1 - s["_a"])), (pw - 2, ph), interpolation=cv2.INTER_AREA)
            label(sheet, f"{s['n']}", x, y + 13, 0.52, (80, 220, 255))
            label(sheet, f"{clock(s['start'])}  {s['seconds']:.2f}s  {s['move']}  {s['size']}?", x + 34, y + 13, 0.42)
        _keep(str(d / f"shots_{part[0]['n']:03d}-{part[-1]['n']:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return d


COL = dict(hook=(60, 200, 255), setup=(200, 170, 90), build=(120, 190, 90), turn=(200, 110, 200), climax=(70, 80, 240), ending=(170, 170, 170))


def overview(F, shots, curves, beats, seconds, folder, wide):
    """The whole film on one page: a picture per shot and a time line."""
    pick = shots if len(shots) <= 60 else [shots[int(i)] for i in np.linspace(0, len(shots) - 1, 60)]
    ph = 104 if wide else 170
    pw = int(round(ph * F["size"][0] / F["size"][1]))
    cols = max(1, min(len(pick), 1600 // (pw + 4)))
    rows = int(np.ceil(len(pick) / cols))
    W = max(cols * (pw + 4) + 4, 1200)
    a = np.full((rows * (ph + 4) + 190, W, 3), 24, np.uint8)
    for k, s in enumerate(pick):
        x, y = 4 + (k % cols) * (pw + 4), 4 + (k // cols) * (ph + 4)
        a[y:y + ph, x:x + pw] = cv2.resize(frame(F, (s["_a"] + s["_b"]) // 2), (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.rectangle(a, (x, y), (x + 26, y + 15), (0, 0, 0), -1)
        label(a, str(s["n"]), x + 3, y + 12, 0.42, (80, 220, 255))
    y0, X = rows * (ph + 4) + 34, lambda t: int(10 + (W - 20) * t / max(seconds, 1e-6))
    for b in beats:
        cv2.rectangle(a, (X(b["t0"]), y0 - 20), (X(b["t1"]) - 2, y0 - 2), COL.get(b["role"], (120, 120, 120)), -1)
        label(a, b["role"], X(b["t0"]) + 4, y0 - 6, 0.42, (10, 10, 10))
    cv2.rectangle(a, (10, y0), (W - 10, y0 + 110), (44, 44, 44), -1)
    for s in shots:
        cv2.line(a, (X(s["start"]), y0), (X(s["start"]), y0 + 110), (90, 90, 90), 1)
    for (name, v), c in zip(curves.items(), ((90, 210, 90), (240, 170, 80), (80, 120, 250))):
        if v is None or len(v) < 2:
            continue
        v = np.interp(np.linspace(0, 1, W - 20), np.linspace(0, 1, len(v)), v)
        cv2.polylines(a, [np.stack([np.arange(W - 20) + 10, y0 + 106 - 100 * np.clip(v, 0, 1)], -1).astype(np.int32)], False, c, 1, cv2.LINE_AA)
    x = 10
    for name, c in zip(curves, ((90, 210, 90), (240, 170, 80), (80, 120, 250))):
        label(a, name, x, y0 + 126, 0.44, c)
        x += 12 + 9 * len(name)
    for t in np.linspace(0, seconds, 7):
        label(a, clock(t), min(X(t), W - 64), y0 + 144, 0.40, (190, 190, 190))
    _keep(str(folder / "sheets" / "overview.jpg"), a, [cv2.IMWRITE_JPEG_QUALITY, 88])


# ---------------------------------------------------------------- the whole film

def scale01(v):
    v = np.asarray(v, float)
    lo, hi = np.percentile(v, 5), np.percentile(v, 97)
    return np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)


def shape_of(shots, energy, seconds, curves):
    """hook, setup, build, turn, climax, ending: where they probably are. Edges fall on cuts."""
    edge = [s["start"] for s in shots] + [seconds]
    snap = lambda t: min(edge, key=lambda e: abs(e - t))
    n = len(energy)
    at = lambda i: i / n * seconds
    hook = next((e for e in edge[1:] if e >= min(max(0.05 * seconds, 2.0), 12)), seconds)
    hook = min(hook, max(0.22 * seconds, edge[1] if len(edge) > 1 else seconds))
    late = [e for e in edge[1:-1] if e >= 0.74 * seconds]
    end = min(late, key=lambda e: abs(e - 0.91 * seconds)) if late else seconds * 0.9
    lo, hi = int(0.55 * n), max(int(0.92 * n), int(0.55 * n) + 1)
    c = lo + int(np.argmax(np.convolve(energy, [0.5, 1, 0.5], "same")[lo:hi]))
    c0, c1 = snap(max(at(c - 1), hook)), snap(at(c + 2))
    if c1 <= c0:
        c0, c1 = max(at(c - 1), hook), at(c + 2)
    c0, c1 = min(c0, end), min(c1, end)
    if end > c1:                                                          # what follows the peak belongs to it while it stays lively, else to the ending
        if energy[int(c1 / seconds * n):max(int(end / seconds * n), int(c1 / seconds * n) + 1)].mean() > 0.55 * energy[c]:
            c1 = end
        else:
            end = c1
    a, b = int(0.34 * n), max(int(c0 / seconds * n), int(0.34 * n) + 1)
    d = np.abs(np.diff(energy, prepend=energy[0]))
    turn = snap(at(a + int(np.argmax(d[a:b])))) if b > a else c0
    setup = snap(max(0.28 * seconds, hook))
    pts = [("hook", 0.0, hook), ("setup", hook, setup), ("build", setup, turn), ("turn", turn, c0), ("climax", c0, c1), ("ending", end, seconds)]
    out, last = [], 0.0
    for role, a, b in pts:
        a = max(a, last)
        if b - a < min(0.4, 0.03 * seconds):
            continue
        if out and out[-1]["role"] == role:
            out[-1]["t1"] = round(b, 2)
        else:
            out.append(dict(t0=round(a, 2), t1=round(b, 2), role=role))
        last = b
    if out:
        out[-1]["t1"] = round(seconds, 2)
    for q in out:
        s = [x for x in shots if q["t0"] - 0.02 <= x["start"] < q["t1"] - 0.02]
        i0, i1 = int(q["t0"] / seconds * 100), max(int(np.ceil(q["t1"] / seconds * 100)), int(q["t0"] / seconds * 100) + 1)
        part = lambda v: float(np.interp(np.linspace(i0, i1, 12) / 100, np.linspace(0, 1, len(v)), v).mean()) if v is not None and len(v) > 1 else None
        say = [f"{len(s)} shot{'s' if len(s) != 1 else ''}"] + ([f"{np.mean([x['seconds'] for x in s]):.1f} s each"] if s else [])
        m, l = part(curves["movement"]), part(curves.get("loudness"))
        say.append("much movement" if m > 0.6 else "little movement" if m < 0.25 else "some movement")
        if l is not None:
            say.append("loud" if l > 0.75 else "quiet" if l < 0.4 else "medium loud")
        q["note"], q["energy"] = ", ".join(say), round(float(np.interp((q["t0"] + q["t1"]) / 2 / seconds, np.linspace(0, 1, n), energy)), 2)
    return out


def blueprint(info, shots, energy, beats, sound, captions, pal):
    sec = [s["seconds"] for s in shots]
    real = [s for s in shots if s["move"] != "black"]
    share = lambda key: {k: round(sum(s[key] == k for s in real) / max(len(real), 1), 3) for k in dict.fromkeys(s[key] for s in real)}
    usual = dict(wide=0.30, medium=0.40, close=0.30)                      # the size of a picture is a weak guess: meet the usual mixture half way
    sizes = {k: round(0.5 * usual[k] + 0.5 * share("size").get(k, 0), 3) for k in usual}
    mid = np.array([s["start"] + s["seconds"] / 2 for s in shots]) / max(info["seconds"], 1e-6)
    curve = [round(float(np.average(sec, weights=np.exp(-0.5 * ((mid - x) / 0.09) ** 2) + 1e-6)), 2) for x in np.linspace(0.05, 0.95, 10)]
    avg = lambda key: round(float(np.average([s[key] for s in shots], weights=sec)), 3)
    return dict(size=info["size"], shape=info["shape"], seconds=info["seconds"],
                pace=dict(min=round(float(np.percentile(sec, 5)), 2), mean=round(float(np.mean(sec)), 2), median=round(float(np.median(sec)), 2), max=round(float(np.percentile(sec, 97)), 2), curve=curve, lengths=[round(s, 2) for s in sec[:400]]),
                moves=share("move"), sizes=sizes, sizes_are_guesses=True,
                light=dict(brightness=avg("brightness"), contrast=avg("contrast"), warmth=avg("warmth"), saturation=avg("saturation"), palette=[c for c, _ in pal]),
                energy=[round(float(e), 2) for e in energy], beats=beats,
                music=dict(tempo=sound["tempo"] if sound and sound["tempo_trust"] > 0.25 else None, trust=sound["tempo_trust"] if sound else 0, energy=round(float(np.clip((sound["top"] + 40) / 30, 0, 1)), 2) if sound else 0),
                transitions={k: sum(s["enter"] == k for s in shots[1:]) for k in ("cut", "dissolve", "fade")}, captions=captions)


def pages(q, folder):
    """study.md"""
    b, i, shots, snd = q["blueprint"], q["facts"], q["shots"], q["sound"]
    pct = lambda d: ", ".join(f"{k} {v * 100:.0f}%" for k, v in sorted(d.items(), key=lambda z: -z[1]) if v > 0)
    p = b["pace"]
    out = [f"# How \"{i['file']}\" is told", "",
           "Follow the rhythm, the structure and the mood. Never copy the story, the characters, the places, the jokes or the words of the sample: they belong to somebody else.", "",
           f"- {i['shape']} {i['size'][0]}x{i['size'][1]}, {clock(i['seconds'])} long, {i['fps']:g} pictures a second, {len(shots)} shots",
           f"- Rhythm: {p['mean']} s a shot on average (half are shorter than {p['median']} s, the shortest about {p['min']} s, the longest about {p['max']} s); opening {q['pace']['opening']} s, middle {q['pace']['middle']} s, end {q['pace']['end']} s; {q['pace']['per_10s']} shots in 10 seconds",
           f"- Camera: {pct(b['moves'])}", f"- Picture sizes{' (guessed, look at the sheets)' if b['sizes_are_guesses'] else ''}: {pct(b['sizes'])}",
           f"- Light: brightness {b['light']['brightness']:.2f}, contrast {b['light']['contrast']:.2f}, warmth {b['light']['warmth']:+.2f} (below 0 = blue, above 0 = golden), colours {' '.join(b['light']['palette'])}",
           f"- Changes between shots: {', '.join(f'{k} {v}' for k, v in b['transitions'].items() if v) or 'none'}; writing on the picture: {'yes' if b['captions'] else 'no'}"]
    if snd:
        out.append(f"- Sound: loudest {snd['top']:.0f} dB, silence {sum(y - x for x, y in snd['silence']):.1f} s in all, {len(snd['accents'])} strong accents, {snd['cuts_on_accents'] * 100:.0f}% of the cuts sit on one"
                   + (f"; music about {snd['tempo']:.0f} beats a minute" if b["music"]["tempo"] else "; no clear beat"))
        out.append(f"- Speech: {snd['speech_note']}")
    else:
        out.append("- No sound")
    out += ["", "## Structure (guessed from movement, loudness and cutting speed)", "", "| from | to | part | what happens in picture and sound |", "|---|---|---|---|"]
    out += [f"| {clock(x['t0'])} | {clock(x['t1'])} | {x['role']} | {x['note']} |" for x in b["beats"]]
    out += ["", "Read the parts together with `sheets/overview.jpg` and the shot sheets, then write down in one sentence each: what hooks the viewer, what goes wrong, what turns it round, what the last picture is.",
            "", "## Shots", "", f"| no | at | seconds | camera | size{'?' if b['sizes_are_guesses'] else ''} | light | moves |", "|---|---|---|---|---|---|---|"]
    show = shots if len(shots) <= 90 else shots[:60] + shots[-30:]
    for s in show:
        amount = f" x{s['amount']:.2f}" if s["move"] in ("push in", "pull out") else f" {s['amount'] * 100:.0f}%" if s["move"].startswith(("pan", "tilt")) else ""
        out.append(f"| {s['n']} | {clock(s['start'])} | {s['seconds']:.2f} | {(s['speed'] + ' ') if s['speed'] else ''}{s['move']}{amount} | {s['size']} | {s['brightness']:.2f} {'warm' if s['warmth'] > 0.05 else 'cool' if s['warmth'] < -0.05 else 'neutral'} | {'much' if s['motion'] > 0.66 else 'some' if s['motion'] > 0.3 else 'little'} |")
    if len(shots) > 90:
        out.append(f"\n({len(shots) - 90} shots in the middle are left out here; study.json has them all)")
    out += ["", f"Use it in a film: `like=\"{q['name']}\"`. Wrong size guesses: `python studio/study.py --sizes {q['name']} \"1 wide, 2-4 close\"`."]
    if q.get("transcript"):
        out.append("What is said is in transcript.txt, only to understand the structure.")
    (folder / "study.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")


def study(path, name, voice=True, out=None, language=None):
    t0 = time.time()
    path = pathlib.Path(path)
    if not path.exists():
        raise SystemExit(f"{path} does not exist")
    folder = pathlib.Path(out) if out else ROOT / "samples" / name
    folder.mkdir(parents=True, exist_ok=True)
    if path.is_dir():
        return storyboard(path, name, folder)
    info = probe(path)
    with ThreadPoolExecutor(1) as ex:
        ear = ex.submit(listen, path, info["seconds"]) if info["sound"] else None
        F = watch(path, info)
        sound = ear.result() if ear else None
    log(f"{F['n']} pictures looked at in {time.time() - t0:.1f} s")
    info["seconds"] = round(min(info["seconds"], F["n"] / F["rate"] + 0.2) if info["seconds"] else F["n"] / F["rate"], 3)
    found, flash = cuts(F)
    marks = [(0, "start")] + [c for c in found if 2 <= c[0] < F["n"] - 2]
    ends = [m[0] for m in marks[1:]] + [F["n"]]
    shots = []
    for (a, how), b in zip(marks, ends):
        pic = frame(F, (a + b) // 2)
        k = (F["mi"] > a) & (F["mi"] < b)
        dark = F["mean"][a:b].max() < 0.045
        move, amount, speed, num = camera_of(F, a, b)
        size, share = size_of(F, a, b, pic)
        cam = np.abs(F["cam"][k][:, :2]).sum(1).mean() if k.any() else 0
        shots.append(dict(n=len(shots) + 1, start=round(a / F["rate"], 3), seconds=round((b - a) / F["rate"], 3), enter=how, move="black" if dark else move, amount=amount, speed=speed, camera=num, size=size, subject=share,
                          brightness=round(float(F["mean"][a:b].mean()), 3), contrast=round(float(F["dev"][a:b].mean() * 2), 3), saturation=round(float(F["sat"][a:b].mean()), 3), warmth=round(float(F["warm"][a:b].mean()), 3),
                          motion=float((F["self"][k].mean() * 6 if k.any() else 0) + 1.5 * cam), colours=palette(cv2.resize(pic, (48, 48), interpolation=cv2.INTER_AREA), 4), _a=a, _b=b))
    if len(shots) > 1 and shots[-1]["move"] == "black":                   # black at the very end or beginning is no shot
        info["black_end"] = shots.pop()["seconds"]
    if len(shots) > 1 and shots[0]["move"] == "black":
        info["black_start"] = shots.pop(0)["seconds"]
        for s in shots:
            s["n"] -= 1
    most = max(np.percentile([s["motion"] for s in shots], 95), 1e-6)
    for s in shots:
        s["motion"] = round(min(s["motion"] / most, 1.0), 3)
    # curves over the whole film, 100 points
    g = np.linspace(0, 1, 101)[:-1] + 0.005
    near = lambda t, v, wide: np.array([np.average(v, weights=np.exp(-0.5 * ((t - x) / wide) ** 2) + 1e-9) for x in g])
    act = np.abs(F["cam"][:, 0]) + np.abs(F["cam"][:, 1]) + 2 * np.abs(F["cam"][:, 2] - 1) + 6 * F["self"] if len(F["mi"]) else np.zeros(1)
    ti = F["mi"] / F["n"] if len(F["mi"]) else np.zeros(1)
    cutt = np.array([s["start"] for s in shots[1:]]) / info["seconds"]
    wide = max(0.02, min(1.5 / info["seconds"], 0.06))
    curves = dict(movement=scale01(near(ti, np.minimum(act, np.percentile(act, 98)), wide)), loudness=None, cutting=scale01(np.array([np.exp(-0.5 * ((cutt - x) / (1.6 * wide)) ** 2).sum() for x in g])) if len(cutt) > 1 else np.zeros(100))
    if sound:
        v = np.maximum(sound["db"], sound["top"] - 40)
        curves["loudness"] = np.clip((near(np.linspace(0, 1, len(v)), v, wide) - (sound["top"] - 34)) / 34, 0, 1)
    weigh = dict(movement=0.38, loudness=0.34, cutting=0.28)
    on = {k: v for k, v in curves.items() if v is not None}
    whole = sum(weigh[k] * v for k, v in on.items()) / sum(weigh[k] for k in on)
    energy = scale01(whole.reshape(20, 5).mean(1))
    beats = shape_of(shots, energy, info["seconds"], curves)
    pal = palette(np.concatenate([cv2.resize(frame(F, (s["_a"] + s["_b"]) // 2), (24, 24), interpolation=cv2.INTER_AREA).reshape(-1, 3) for s in shots[:: max(len(shots) // 60, 1)]]), 6)
    look = [written(F, a, a + 1) for a in np.linspace(2, F["n"] - 3, min(60, F["n"] // 6 + 2)).astype(int)]
    captions = bool(info["subtitles"] or np.mean(look) > 0.3)
    said, events, lang, note = [], [], None, "not looked for (--no-voice)"
    if sound:
        if voice and (sound["voice"] > 0.004 or info["seconds"] < 90):
            try:
                lang, said, events = transcribe(path, folder, language)
                talk = sum(x["t1"] - x["t0"] for x in said)
                n = sum(len(x["text"].split()) for x in said)
                note = f"{talk / info['seconds'] * 100:.0f}% of the time, {len({x['who'] for x in said})} voice(s), {n} words" + (f", language {lang}" if lang else "") if said else "nobody speaks" + (f" (heard: {', '.join(dict.fromkeys(e[2] for e in events))})" if events else "")
                (folder / "transcript.txt").write_text("Only to understand the structure. Do not reuse these words.\n\n" + "\n".join(f"{clock(x['t0'])}-{clock(x['t1'])}  {x['who']}: {x['text']}" for x in said) + "\n", encoding="utf-8")
            except (Exception, SystemExit) as e:
                note = f"could not be written down ({str(e)[:120]})"
        elif voice:
            note = "no voice noticed"
        acc = np.array(sound["accents"]) if sound["accents"] else np.array([-9.0])
        t = np.array([s["start"] for s in shots[1:]])
        hit = float((np.abs(t[:, None] - acc[None]).min(1) < 0.09).mean()) if len(t) else 0.0
        k = max(len(sound["db"]) // 240, 1)
        q = sound["db"][:len(sound["db"]) // k * k].reshape(-1, k).max(1)
        heard = dict(top=round(sound["top"], 1), loudness=[round(float(x), 1) for x in q], loudness_step=round(k * 0.05, 2), silence=sound["silence"], accents=sound["accents"], tempo=sound["tempo"], tempo_trust=sound["tempo_trust"],
                     cuts_on_accents=round(hit, 2), speech=round(sum(x["t1"] - x["t0"] for x in said) / info["seconds"], 3) if said else None, speech_note=note, noises=events)
    else:
        heard = None
    sec = np.array([s["seconds"] for s in shots])
    st = np.array([s["start"] for s in shots]) / info["seconds"]
    third = lambda a, b: round(float(sec[(st >= a) & (st < b)].mean()), 2) if ((st >= a) & (st < b)).any() else round(float(sec.mean()), 2)
    q = dict(name=name, made=time.strftime("%Y-%m-%d"), facts=info, blueprint=blueprint(info, shots, energy, beats, sound, captions, pal),
             pace=dict(shots=len(shots), average=round(float(sec.mean()), 2), median=round(float(np.median(sec)), 2), per_10s=round(10 * len(shots) / info["seconds"], 1), opening=third(0, 0.2), middle=third(0.2, 0.8), end=third(0.8, 1.01),
                       longest=[shots[i]["n"] for i in np.argsort(-sec)[:3]]),
             flashes=[[round(a / F["rate"], 2), round(b / F["rate"], 2)] for a, b in flash], sound=heard, transcript=said, curves={k: [round(float(x), 2) for x in v] for k, v in on.items()},
             shots=[{k: v for k, v in s.items() if k[0] != "_"} for s in shots])
    is_wide = info["size"][0] >= info["size"][1]
    sheets(F, shots, folder, is_wide)
    overview(F, shots, curves, beats, info["seconds"], folder, is_wide)
    best = max(shots, key=lambda s: s["saturation"] + 0.8 * s["contrast"] + 0.5 * s["subject"] - 2 * abs(s["brightness"] - 0.5) * (s["brightness"] < 0.25))
    _keep(str(folder / "thumb.jpg"), frame(F, (best["_a"] + best["_b"]) // 2), [cv2.IMWRITE_JPEG_QUALITY, 90])
    (folder / "study.json").write_text(json.dumps(q, ensure_ascii=False, indent=1), encoding="utf-8")
    pages(q, folder)
    log(f"{len(shots)} shots, {q['pace']['average']} s on average, {time.time() - t0:.1f} s of work -> {folder / 'study.md'}")
    return q


def storyboard(path, name, folder):
    """A folder of pictures: no time, but sizes, light and colours."""
    files = sorted((f for f in path.iterdir() if f.suffix.lower() in PICTURES), key=lambda f: [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", f.name)])
    if not files:
        raise SystemExit(f"No pictures in {path}")
    pics = [cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR) for f in files[:400]]
    pics = [p for p in pics if p is not None]
    h, w = pics[0].shape[:2]
    k = 480 / max(w, h)
    size = (int(w * k), int(h * k))
    small = [cv2.resize(p, size, interpolation=cv2.INTER_AREA) for p in pics]
    ks = w / h
    F = dict(n=len(small), rate=0.4, keep=1, size=size, jpeg=[cv2.imencode(".jpg", p)[1] for p in small], mi=np.zeros(0, int), own=[])
    shots = []
    for i, p in enumerate(small):
        f = features(p, (64, 36), False)
        sz, share = size_of(F, i, i + 1, p)
        shots.append(dict(n=i + 1, start=2.5 * i, seconds=2.5, enter="cut", move="still", amount=0, speed="", camera={}, size=sz, subject=share, brightness=round(f["mean"], 3), contrast=round(f["dev"] * 2, 3), saturation=round(f["sat"], 3), warmth=round(f["warm"], 3),
                          motion=0.5, colours=palette(cv2.resize(p, (48, 48), interpolation=cv2.INTER_AREA), 4), _a=i, _b=i + 1))
    info = dict(file=path.name, seconds=2.5 * len(shots), fps=0, size=[w, h], shape="tall" if ks < 0.65 else "portrait" if ks < 0.92 else "square" if ks < 1.12 else "wide", sound=False, subtitles=False, pictures_only=True)
    pal = palette(np.concatenate([cv2.resize(p, (24, 24), interpolation=cv2.INTER_AREA).reshape(-1, 3) for p in small[::max(len(small) // 60, 1)]]), 6)
    q = dict(name=name, made=time.strftime("%Y-%m-%d"), facts=info, blueprint=blueprint(info, shots, np.linspace(0.3, 0.8, 20), [], None, False, pal), pace=dict(shots=len(shots), average=2.5, median=2.5, per_10s=4, opening=2.5, middle=2.5, end=2.5, longest=[]),
             flashes=[], sound=None, transcript=[], curves={}, shots=[{k: v for k, v in s.items() if k[0] != "_"} for s in shots])
    q["blueprint"]["pace"]["guess"] = True                                # pictures say nothing about time
    sheets(F, shots, folder, w >= h)
    _keep(str(folder / "thumb.jpg"), small[len(small) // 2])
    (folder / "study.json").write_text(json.dumps(q, ensure_ascii=False, indent=1), encoding="utf-8")
    pages(q, folder)
    log(f"{len(shots)} pictures -> {folder / 'study.md'}")
    return q


def correct(folder, text):
    """Replace guessed picture sizes: "1 wide, 2-4 close, 7 medium"."""
    f = pathlib.Path(folder) / "study.json"
    q = json.loads(f.read_text(encoding="utf-8"))
    for a, b, s in re.findall(r"(\d+)(?:\s*-\s*(\d+))?\s*[:=]?\s*(wide|medium|close)", text):
        for x in q["shots"]:
            if int(a) <= x["n"] <= int(b or a):
                x["size"] = s
    real = [s for s in q["shots"] if s["move"] != "black"]
    q["blueprint"]["sizes"] = {k: round(sum(s["size"] == k for s in real) / max(len(real), 1), 3) for k in ("wide", "medium", "close")}
    q["blueprint"]["sizes_are_guesses"] = False
    f.write_text(json.dumps(q, ensure_ascii=False, indent=1), encoding="utf-8")
    pages(q, f.parent)
    log("picture sizes:", q["blueprint"]["sizes"])


def main():
    a = sys.argv[1:]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else d
    if "--sizes" in a:
        i = a.index("--sizes")
        where = pathlib.Path(a[i + 1])
        return correct(where if where.is_dir() else ROOT / "samples" / a[i + 1], a[i + 2])
    if not a or a[0].startswith("--"):
        raise SystemExit(__doc__)
    name = a[1] if len(a) > 1 and not a[1].startswith("--") else re.sub(r"[^a-z0-9]+", "_", pathlib.Path(a[0]).stem.lower()).strip("_") or "sample"
    study(a[0], name, "--no-voice" not in a, opt("--out"), opt("--language"))


if __name__ == "__main__":
    main()
