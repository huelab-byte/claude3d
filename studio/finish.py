"""Turn rendered pictures and the sound mix into the finished video (runs in the project's own Python).

    python studio/finish.py films/my_film [--work work] [--size 1920x1080] [--captions clean|pop|none] [--lang en|both] [--crf 18] [--preset medium|slow|veryfast|gpu] [--out film.mp4]
    python studio/finish.py films/my_film --frame 412 out.png            one finished picture
    python studio/finish.py films/my_film --thumb out.png --text "..."   thumbnail (1280x720 and 1080x1920, or one --size) with the title or other words ("none": without), --frame N chooses the moment, --pos left|right|top|bottom
    python studio/finish.py films/my_film --srt                          subtitles next to the video: film.srt, and film.en.srt when there are English lines

Per picture: enlarge if it was drawn smaller, a breath of glow around bright snow and sparkles, a gentle vignette, fine grain (keeps skies
from banding), the transitions, iris and white-out the film asked for, and on top the words from text.json.

The film is made in pieces of a few seconds, several at a time, kept in <work>/clips. A piece whose pictures, words and settings did not
change is used again, so a corrected subtitle or one new shot costs seconds. The pieces are joined without encoding them a second time.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

if __name__ != "__main__":                                               # the workers share the processor among themselves
    os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import captions as words
import pictures

VERSION = 5                                                              # raise it when a finished picture looks different than before
PIECE = 48                                                               # pictures in a piece at most
STRIP = 54                                                               # rows worked on at a time: fits into the processor's cache
LOOK = dict(glow=1.0, vignette=1.0, grain=1.0, saturation=1.0, contrast=1.0, warmth=0.0, brightness=0.0)


def smooth(a, b, x):
    x = min(max((x - a) / (b - a), 0.0), 1.0) if b > a else float(x >= b)
    return x * x * (3 - 2 * x)


class Finish:
    def __init__(self, film, size=None, work="work", captions=None, lang=None):
        self.film = pathlib.Path(film).resolve()
        self.work = self.film / work
        if not (self.work / "shots.json").exists():
            raise SystemExit(f"{self.work / 'shots.json'} is missing: studio preview makes it")
        self.info = json.loads((self.work / "shots.json").read_text(encoding="utf-8"))
        self.fps = self.info["fps"]
        self.size = tuple(size or self.info.get("size") or (1920, 1080))
        self.shots = self.info["shots"]
        self.first = np.cumsum([0] + [s["frames"] for s in self.shots]).tolist()
        self.total = self.first[-1]
        self.black = int(round(self.info.get("tail", 0) * self.fps))
        self.fx = self.info.get("finish", {}) or {}
        f = self.work / "text.json"
        self.text = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
        self.mode = captions or self.fx.get("captions") or "none"
        self.words = words.Captions(self.text, self.size, self.mode, lang or self.fx.get("caption_lang"))
        w, h = self.size
        end = self.total / self.fps
        for p in self.words.pages:                                        # no words over the black at the end
            p["t1"] = min(p["t1"], end)
        e, self.fade = self.fx.get("ending") or {}, None                  # film.ending() in the story
        if e.get("kind") == "iris" and "iris" not in self.fx:
            x, y, z = (self.shots[-1].get("faces") or [[0, 0.5, 0.45, 0.4]])[-1][1:4]
            s, r = max(e["sec"], 0.5), float(np.clip(0.62 * z * h / min(w, h), 0.16, 0.42))
            self.fx = self.fx | dict(iris=dict(centre=[float(np.clip(x, 0.1, 0.9)), float(np.clip(y, 0.1, 0.9))], radius=r, times=[end - s, end - 0.62 * s, end - 0.2 * s, end - 0.04]))
        elif e.get("kind") == "fade":
            self.fade = (end - e["sec"], end)
        x, y = np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
        self.x, self.y = x[None], y[:, None]
        r = np.sqrt(((x[None] - w / 2) / (w / 2)) ** 2 + ((y[:, None] - h / 2) / (h / 2)) ** 2) / np.sqrt(2)
        self.dark = (0.12 * np.clip(r, 0, 1) ** 2.6).astype(np.float32)
        self._edge, self._grain, self._held = {}, None, {}

    # ------------------------------------------------------------ one picture
    def grain(self, k):
        """One sheet of grain, moved about from picture to picture (three equal channels: far quicker than spreading one)."""
        w, h = self.size
        if self._grain is None:
            g = cv2.GaussianBlur(np.random.default_rng(1).standard_normal((h + 97, w + 97)).astype(np.float32), (0, 0), 0.7) * 0.0065
            self._grain = cv2.merge([g, g, g])
        y, x = (k % 7) * 41 % 97, (k % 7) * 59 % 97
        return self._grain[y:y + h, x:x + w]

    def edge(self, k):
        if k not in self._edge:
            e = 1 - self.dark * np.float32(k)
            self._edge[k] = cv2.merge([e, e, e])
        return self._edge[k]

    def shot_of(self, k):
        for i, s in enumerate(self.shots):
            if k < self.first[i + 1]:
                return i, k - self.first[i]
        return len(self.shots), k - self.total

    def lookof(self, i):
        q = LOOK | (self.info.get("finish", {}) or {}).get("look", {}) | (self.info.get("look") or {})
        return q | (self.shots[i].get("look") or {}) if i < len(self.shots) else q

    def develop(self, a, q, grain, extra=()):
        """Drawn picture -> finished picture (both 8 bit). extra: functions(strip, y0, y1) for iris, white-out and the like."""
        w, h = self.size
        if (a.shape[1], a.shape[0]) != (w, h):
            ka, kb = a.shape[1] / a.shape[0], w / h
            if abs(ka / kb - 1) > 0.02:
                raise SystemExit(f"The pictures are {a.shape[1]}x{a.shape[0]} but the film should be {w}x{h}: another shape needs its own render")
            a = cv2.resize(a.astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_LANCZOS4)
            a = np.clip(a + 0.45 * (a - cv2.GaussianBlur(a, (0, 0), 1.3)), 0, 1)
            unit = 1.0
        else:
            unit = np.float32(1 / 255)
        s = cv2.resize(a, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32) * unit
        glow = None
        if q["glow"] > 0:
            hot = s * np.clip((s.max(2, keepdims=True) - 0.74) / 0.26, 0, 1) ** 1.5
            glow = (0.6 * cv2.GaussianBlur(hot, (0, 0), 5) + 0.4 * cv2.GaussianBlur(hot, (0, 0), 22)) * np.float32(0.16 * q["glow"])
            glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
        colour = None
        if q["saturation"] != 1 or q["warmth"]:
            k, g = q["saturation"], np.array([0.0722, 0.7152, 0.2126])
            colour = (np.eye(3) * k + (1 - k) * g[None]) * (1 + 0.10 * q["warmth"] * np.array([-1.0, 0.0, 1.0]))[:, None]
            colour = colour.astype(np.float32)
        out = np.empty((h, w, 3), np.uint8)
        edge = self.edge(q["vignette"]) if q["vignette"] else None
        gr = grain * np.float32(q["grain"]) if q["grain"] not in (0, 1) else grain
        for y0 in range(0, h, STRIP):
            y1 = min(y0 + STRIP, h)
            b = a[y0:y1].astype(np.float32)
            if unit != 1.0:
                b *= unit
            if colour is not None:
                b = np.maximum(cv2.transform(b, colour), 0)
            if q["contrast"] != 1 or q["brightness"]:
                b = np.clip((b - 0.45) * q["contrast"] + 0.45 + q["brightness"], 0, 1).astype(np.float32)
            if glow is not None:                                          # screen: a + g - a g
                g = 1 - b
                g *= glow[y0:y1]
                b += g
            if edge is not None:
                b *= edge[y0:y1]
            for fn in extra:
                b = fn(b, y0, y1)
            if q["grain"]:
                b += gr[y0:y1]
            np.maximum(b, 0, out=b)
            cv2.convertScaleAbs(b, out[y0:y1], 255)
        return out

    def extras(self, k):
        """Iris and white-out at film picture k."""
        t, out = k / self.fps, []
        w, h = self.size
        for t0, t1, amount in self.fx.get("whiteout", []):
            if t0 <= t < t1:
                u = np.float32(((t - t0) / (t1 - t0)) ** 1.6 * amount)
                white = np.array([0.95, 0.93, 0.91], np.float32) * u
                out.append(lambda b, y0, y1, u=u, white=white: b * (1 - u) + white)
        return out

    def close(self, pic, t):
        """How the film ends (t = second of the film): a circle that closes, or slowly darker."""
        if self.fade and t > self.fade[0]:
            return cv2.convertScaleAbs(pic, alpha=1.0 - float(smooth(self.fade[0], self.fade[1], t)), beta=0)
        if "iris" in self.fx:
            i = self.fx["iris"]
            w, h = self.size
            cx, cy = i["centre"][0] * w, i["centre"][1] * h
            open_ = max(1.25, np.hypot(max(cx, w - cx), max(cy, h - cy)) / min(w, h))
            r = np.interp(t, i["times"], [open_, i["radius"], i["radius"] * 0.96, 0.0]) if t > i["times"][0] else 9
            if r < 9:
                self.hole(pic, cx, cy, r * min(w, h))
        return pic

    def hole(self, pic, cx, cy, r, other=None):
        """Keep a round part of the picture; the rest is black or another picture."""
        d = np.sqrt((self.x - cx) ** 2 + (self.y - cy) ** 2)
        m = np.clip((r - d) / 2.5 + 0.5, 0, 1)[..., None]
        pic[:] = (pic * m + (0 if other is None else other * (1 - m)) + 0.5).astype(np.uint8)
        return pic

    def held(self, i):
        """The finished last picture of shot i (a dissolve or wipe starts from it)."""
        if i not in self._held:
            self._held = {i: self.develop(pictures.read(self.work, self.shots[i]["name"], self.shots[i]["frames"] - 1), self.lookof(i), self.grain(0))}
        return self._held[i]

    def transition(self, pic, i, j):
        """Picture j of shot i with whatever happens at the start of this shot and at the start of the next one."""
        n, w, h = self.shots[i]["frames"], *self.size
        go = lambda s: ((s.get("transition") or {}).get("kind", "cut"), float((s.get("transition") or {}).get("seconds", 0.5)) * self.fps)
        kind, long = go(self.shots[i])
        full = np.hypot(w, h) / 2 + 4
        dim = lambda p, k: cv2.convertScaleAbs(p, alpha=float(k), beta=0)
        if kind in ("dissolve", "wipe") and i > 0 and j < long:
            u, old = smooth(0, 1, (j + 1) / (long + 1)), self.held(i - 1)
            if kind == "dissolve":
                pic = cv2.addWeighted(pic, u, old, 1 - u, 0)
            else:                                                         # a slanted soft edge runs from left to right
                e = u * (w * 1.3) - 0.15 * w
                m = np.clip((e - self.x - (self.y - h / 2) * 0.18) / (0.05 * w) + 0.5, 0, 1)[..., None].astype(np.float32)
                pic = (pic * m + old * (1 - m) + 0.5).astype(np.uint8)
        elif kind == "fade":
            half = long if i == 0 else long / 2
            if j < half:
                pic = dim(pic, smooth(0, 1, (j + 1) / (half + 1)))
        elif kind == "circle":
            half = long if i == 0 else long / 2
            if j < half:
                pic = self.hole(pic, w / 2, h / 2, full * smooth(0, 1, (j + 1) / (half + 1)))
        elif kind == "flash" and j < long:
            u = float((1 - j / long) ** 1.7)
            pic = cv2.convertScaleAbs(pic, alpha=1 - u, beta=255 * u)
        if i + 1 < len(self.shots):                                       # the way out belongs to the next shot's transition
            kind, long = go(self.shots[i + 1])
            left = n - j
            if kind == "fade" and left <= long / 2:
                pic = dim(pic, smooth(0, 1, left / (long / 2 + 1)))
            elif kind == "circle" and left <= long / 2:
                pic = self.hole(pic, w / 2, h / 2, full * smooth(0, 1, left / (long / 2 + 1)))
            elif kind == "flash" and left <= 2:
                u = 0.65 if left == 1 else 0.3
                pic = cv2.convertScaleAbs(pic, alpha=1 - u, beta=255 * u)
        return pic

    def look(self, k, raw=None):
        """Finished picture number k of the film as 8-bit BGR."""
        w, h = self.size
        i, j = self.shot_of(k)
        if i >= len(self.shots):
            pic = np.zeros((h, w, 3), np.uint8)
        else:
            a = pictures.read(self.work, self.shots[i]["name"], j) if raw is None else raw
            pic = self.develop(a, self.lookof(i), self.grain(j), self.extras(k))
            pic = self.close(self.transition(pic, i, j), k / self.fps)
        return self.words.draw(pic, k / self.fps)

    # ------------------------------------------------------------ the film in pieces
    def missing(self):
        out = {}
        for s in self.shots:
            m = pictures.have(self.work, s["name"], s["frames"])
            if m:
                out[s["name"]] = m
        return out

    def pieces(self):
        """[(first picture, one after the last)]: every shot by itself, long ones cut up, black tail last."""
        out = []
        for i, s in enumerate(self.shots):
            n = max(int(np.ceil(s["frames"] / PIECE)), 1)
            e = np.linspace(0, s["frames"], n + 1).round().astype(int) + self.first[i]
            out += [(int(a), int(b)) for a, b in zip(e[:-1], e[1:]) if b > a]
        for a in range(self.total, self.total + self.black, PIECE):
            out.append((a, min(a + PIECE, self.total + self.black)))
        return out

    def recipe(self, a, b, crf, preset):
        """Everything a piece depends on, with times counted from its own start."""
        i, j = self.shot_of(a)
        t0, t1 = a / self.fps, b / self.fps
        q = [VERSION, self.size, self.fps, crf, preset, b - a, self.words.key(t0, t1)]
        if i < len(self.shots):
            s = self.shots[i]
            q += [pictures.stamp(self.work, s["name"], s["frames"]), j, s["frames"], self.lookof(i), s.get("transition"), i == 0]
            near = self.shots[i + 1].get("transition") if i + 1 < len(self.shots) else None
            q.append(near if near and s["frames"] - (b - self.first[i]) < near.get("seconds", 0.5) * self.fps else None)
            if s.get("transition", {}) and s["transition"].get("kind") in ("dissolve", "wipe") and i:
                p = self.shots[i - 1]
                q += [pictures.stamp(self.work, p["name"], p["frames"]), self.lookof(i - 1)]
            q.append([[round(x - t0, 3), round(y - t0, 3), z] for x, y, z in self.fx.get("whiteout", []) if x < t1 and y > t0])
            ir = self.fx.get("iris")
            q.append([[round(x - t0, 3) for x in ir["times"]], ir["centre"], ir["radius"]] if ir and ir["times"][0] < t1 else None)
            if self.fade and self.fade[0] < t1:
                q.append([round(x - t0, 3) for x in self.fade])
        return hashlib.sha1(json.dumps(q, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def encode(self, a, b, out, crf, preset, threads):
        w, h = self.size
        part = out.with_suffix(".part.mp4")
        if preset == "gpu":
            how = ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(crf + 4), "-b:v", "0", "-g", "240", "-bf", "3", "-spatial-aq", "1", "-temporal-aq", "1"]
        else:
            how = ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-threads", str(threads), "-x264-params", "sliced-threads=0:ref=3:bframes=3:rc-lookahead=40:keyint=240:open-gop=0"]
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", *how, "-profile:v", "high", "-level", "4.2", "-video_track_timescale", "24000" if self.fps == 24 else str(self.fps * 1000),
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(part)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        i, j = self.shot_of(a)
        raw = pictures.stream(self.work, self.shots[i]["name"], b - a, j, ahead=4) if i < len(self.shots) else [None] * (b - a)
        for k, r in zip(range(a, b), raw):
            p.stdin.write(self.look(k, r).data)
        p.stdin.close()
        if p.wait():
            raise SystemExit("ffmpeg could not write a piece of the video")
        os.replace(part, out)

    def write(self, out, crf=18, preset=None, fresh=False):
        start = time.time()
        m = self.missing()
        if m:
            say = "; ".join(f"{k}: {len(v)} ({', '.join(map(str, v[:5]))}{' ...' if len(v) > 5 else ''})" for k, v in list(m.items())[:12])
            raise SystemExit(f"Pictures are missing, the video was not made. {say}. Run the render again, it fills the gaps.")
        n = self.total + self.black
        preset = preset or ("gpu" if n > 120 * self.fps and gpu_ready() else "medium")      # long films: the graphics card packs the video, three times as fast
        clips = self.work / "clips"
        clips.mkdir(exist_ok=True)
        jobs, names = [], []
        for a, b in self.pieces():
            f = clips / f"{self.recipe(a, b, crf, preset)}.mp4"
            names.append(f)
            if fresh or not f.exists():
                jobs.append((a, b, f))
        jobs = list({str(f): (a, b, f) for a, b, f in jobs}.values())
        if jobs:
            cores = os.cpu_count() or 8
            workers = max(1, min(len(jobs), 7 if preset == "gpu" else 10, cores * 5 // 8))   # a graphics card takes eight videos at a time
            threads = max(2, int(np.ceil(cores * 1.5 / workers))) if workers > 1 else cores
            args = (str(self.film), self.size, self.work.name, self.mode, self.words.lang)
            if len(jobs) == 1:
                self.encode(*jobs[0], crf, preset, threads)
            else:
                done = 0
                with ProcessPoolExecutor(workers, initializer=_begin, initargs=args) as ex:
                    todo = [ex.submit(_piece, a, b, str(f), crf, preset, threads) for a, b, f in sorted(jobs, key=lambda q: q[0] - q[1])]
                    for r in as_completed(todo):
                        r.result()
                        done += 1
                        if n > 60 * self.fps and done % 10 == 0:
                            print(f"[finish] {done} of {len(jobs)} pieces", flush=True)
        listing = clips / "list.txt"
        listing.write_text("".join(f"file '{f.name}'\nduration {(b - a) / self.fps:.6f}\n" for f, (a, b) in zip(names, self.pieces())), encoding="utf-8")
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing)]
        sound = self.work / "sound.wav"
        if sound.exists():
            cmd += ["-i", str(sound), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "320k" if n < 180 * self.fps else "256k"]
        title = self.info.get("title")
        cmd += ["-c:v", "copy", "-movflags", "+faststart", *(["-metadata", f"title={title}"] if title else []), "-t", f"{n / self.fps:.4f}", str(out)]
        if subprocess.run(cmd).returncode:
            raise SystemExit("ffmpeg could not write the video (is it open in a player?)")
        for f in clips.glob("*.mp4"):                                     # pieces of older versions
            if f not in names and time.time() - f.stat().st_mtime > 3 * 86400:
                f.unlink()
        w, h = self.size
        used = time.time() - start
        print(f"[finish] {out}  {n / self.fps:.2f} s, {w}x{h}, {pathlib.Path(out).stat().st_size / 1e6:.1f} MB ({len(jobs)} of {len(names)} pieces made in {used:.0f} s)")

    # ------------------------------------------------------------ thumbnails
    def best(self):
        """(picture number, face or None). When the film says where the faces are (shots.json: "faces" = [[picture, x, y, size], ...] as shares
        of the picture, size = height of the head), a large one near the middle wins; else a sharp, colourful picture with something large in it."""
        score = {}
        for i, s in enumerate(self.shots):
            known = {int(q[0]): q[1:4] for q in s.get("faces") or [] if 0 <= q[0] < s["frames"]}
            pick = sorted(known) if known else sorted({int(s["frames"] * q) for q in (0.3, 0.55, 0.8)})
            for j in pick[::max(len(pick) // 8, 1)]:
                k = self.first[i] + j
                if any(q["kind"] in ("title", "card") and q["t0"] <= k / self.fps <= q["t1"] for q in self.text) or self.extras(k) or not (0.1 < (j + 0.5) / s["frames"] < 0.95):
                    continue
                a = cv2.resize(pictures.read(self.work, s["name"], j), (480, int(480 * self.size[1] / self.size[0])), interpolation=cv2.INTER_AREA)
                g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
                hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV).astype(np.float32) / 255
                sharp = np.log1p(np.percentile(cv2.GaussianBlur(np.abs(cv2.Laplacian(g, cv2.CV_32F)), (0, 0), 6), 97))
                big, light, vivid = float((words.interest(a) > 0.35).mean()), g.mean() / 255, hsv[..., 1] * hsv[..., 2]
                v = 0.6 * sharp + 1.1 * float(vivid.mean() + vivid.std()) + 1.6 * min(big, 0.5) + 0.8 * g.std() / 128 - 2.0 * max(0.22 - light, 0) - 1.5 * max(light - 0.80, 0)
                if known:
                    x, y, z = known[j]
                    v += 4.0 - 6.0 * abs(z - 0.45) - 2.0 * max(abs(x - 0.5) - 0.2, 0) - 2.0 * max(abs(y - 0.45) - 0.2, 0)
                score[k] = (v, known.get(j))
        if not score:
            return 0, None
        k = max(score, key=lambda q: score[q][0])
        return k, score[k][1]

    def plain(self, k):
        """Finished picture without words on it."""
        i, j = self.shot_of(k)
        return self.develop(pictures.read(self.work, self.shots[i]["name"], j), self.lookof(i), self.grain(0))


def gpu_ready():
    """Can the graphics card write video here? (NVIDIA only; everything else uses the processor)"""
    r = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=640x360:r=24:d=0.2", "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True)
    return r.returncode == 0


_mine = None


def _begin(*args):
    global _mine
    cv2.setNumThreads(1)
    _mine = Finish(args[0], args[1], args[2], args[3], args[4])


def _piece(a, b, out, crf, preset, threads):
    _mine.encode(a, b, pathlib.Path(out), crf, preset, threads)


def main():
    a = sys.argv[1:]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a and a.index(k) + 1 < len(a) else d
    size = tuple(map(int, opt("--size").split("x"))) if "--size" in a and "--thumb" not in a else None
    f = Finish(a[0], size, opt("--work", "work"), opt("--captions"), opt("--lang"))
    tag = "" if opt("--work", "work") == "work" else "_" + opt("--work").replace("work_", "")
    film = pathlib.Path(opt("--out", f.film / f"{f.film.name}{tag}.mp4"))
    if "--thumb" in a:
        out = pathlib.Path(opt("--thumb"))
        c = f.info.get("cover") or {}                                     # film.cover() in the story
        k, face = (int(opt("--frame")), None) if "--frame" in a else (min(int(round(c["at"] * f.fps)), f.total - 1), None) if c else f.best()
        pic = f.plain(k)
        wide = f.size[0] >= f.size[1]
        text = opt("--text") or c.get("text") or str(f.info.get("title") or "")
        text = "" if text.lower() == "none" else text.upper() if "--text" not in a and not c.get("text") else text
        both = [(1280, 720), (1080, 1920)] if wide else [(1080, 1920), (1280, 720)]
        for n, s in enumerate([tuple(map(int, opt("--size").split("x")))] if "--size" in a else both):
            to = out if n == 0 else out.with_name(f"{out.stem}_{'tall' if s[1] > s[0] else 'wide'}{out.suffix}")
            cv2.imencode(to.suffix or ".png", words.thumbnail(pic, text, s, pos=opt("--pos") or (c.get("pos") if (c.get("pos") in ("top", "bottom")) == (s[1] > s[0]) else None), face=face))[1].tofile(str(to))
            print(f"[finish] {to}  {s[0]}x{s[1]} (picture {k}, {k / f.fps:.2f} s)")
        return
    if "--frame" in a:
        i = a.index("--frame")
        cv2.imencode(".png", f.look(int(a[i + 1])))[1].tofile(a[i + 2])
        return
    if "--srt" in a:
        for lang, end in ((None, ".srt"), ("en", ".en.srt")):
            s = words.srt(f.text, lang)
            if s:
                film.with_suffix(end).write_text(s, encoding="utf-8-sig", newline="\n")
                print(f"[finish] {film.with_suffix(end)}")
        if not any(i["kind"] == "say" for i in f.text):
            print("[finish] nobody speaks in this film, no subtitles written")
        if "--out" not in a and "--crf" not in a:
            return
    f.write(film, int(opt("--crf", 18)), opt("--preset"), "--fresh" in a)


if __name__ == "__main__":
    main()
