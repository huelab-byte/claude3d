"""Words on the picture: subtitles, titles, end cards, labels and thumbnails. Bangla, English and mixed lines.

finish.py uses it for everything in <work>/text.json, a list of

    dict(kind="say",   text, t0, t1, words=[[word, t0, t1], ...], who=..., en="English line")     subtitles
    dict(kind="title", text, t0, t1, style="bold|comic|epic|space|ice", sub="smaller line")       opening title
    dict(kind="card",  text, t0, t1, style=..., sub=...)                                          end card
    dict(kind="label", text, t0, t1, style="comic|dark", pos="top left")                          "Meanwhile..."

Times are film seconds. `|` starts a new line, *stars* give a word the accent colour, [stage directions] are left out.

    c = Captions(items, (1080, 1920), mode="pop")      mode: clean (two quiet lines), pop (big, the spoken word lights up), none
    c.draw(picture, t)                                 draws into the picture (BGR, 8 bit)
    srt(items), srt(items, "en")                       the same words as a subtitle file
    thumbnail(picture, "text", (1280, 720))            a finished thumbnail

Letters are joined by HarfBuzz and drawn by FreeType. Fonts: studio/fonts first, then the ones Windows brings along.
"""
import functools
import io
import pathlib
import re

import cv2
import freetype
import numpy as np
import uharfbuzz as hb

HERE = pathlib.Path(__file__).resolve().parent
WIN = pathlib.Path("C:/Windows/Fonts")
CHAIN = [(HERE / "fonts" / "BalooDa2-800.ttf", 0), (WIN / "Nirmala.ttc", "Bold"), (WIN / "segoeuib.ttf", 0), (WIN / "arialbd.ttf", 0), (WIN / "msyhbd.ttc", 0), (WIN / "YuGothB.ttc", 0),
         (WIN / "malgunbd.ttf", 0), (WIN / "seguisym.ttf", 0), (WIN / "seguiemj.ttf", 0)]
SS = 2                                                                   # letters are drawn twice as large and scaled down: soft, exact edges


def bgr(c):
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (4, 2, 0)], np.float32)


def ease(a, b, x):
    x = np.clip((x - a) / (b - a) if b != a else float(x >= b), 0, 1)
    return float(x * x * (3 - 2 * x))


# ---------------------------------------------------------------- letters

class Face:
    def __init__(self, path, index):
        b = pathlib.Path(path).read_bytes()                # not the path: freetype cannot open a folder with a Bangla name
        if isinstance(index, str):
            n = freetype.Face(io.BytesIO(b)).num_faces
            index = next((i for i in range(n) if index.encode() == freetype.Face(io.BytesIO(b), i).style_name), 0)
        self.ft = freetype.Face(io.BytesIO(b), index)
        self.hb = hb.Font(hb.Face(hb.Blob(b), index))
        self.px = None
        self.name = path.name

    def has(self, ch):
        return self.ft.get_char_index(ch) != 0

    def at(self, px):
        if px != self.px:
            self.ft.set_char_size(int(round(px * 64)))
            self.hb.scale = (int(round(px * 64)),) * 2
            self.px = px
        return self


@functools.lru_cache(None)
def faces():
    out = []
    for path, index in CHAIN:
        if path.exists():
            try:
                out.append(Face(path, index))
            except Exception:                                            # a damaged or odd font file is no reason to stop
                pass
    if not out:
        raise SystemExit("No font found: studio/fonts/BalooDa2-800.ttf is missing")
    return out


GLUE = re.compile(r"[\u0300-\u036f\u200c\u200d\ufe0f\u0981-\u0983\u09bc\u09be-\u09cd\u09d7\u0901-\u0903\u093c\u093e-\u094d]")
RTL = re.compile(r"[\u0590-\u08ff\ufb1d-\ufefc]")


def runs(word):
    """[(font, text)]: the first font that has the whole word, or piece by piece."""
    fs = faces()
    for f in fs:
        if all(f.has(c) or GLUE.match(c) for c in word):
            return [(f, word)]
    out = []
    for c in word:
        f = next((f for f in fs if f.has(c)), None)
        if f is None:
            if out and GLUE.match(c):
                out[-1][1] += c
            continue
        if out and (out[-1][0] is f or GLUE.match(c)):
            out[-1][1] += c
        else:
            out.append([f, c])
    return out


@functools.lru_cache(2048)
def mask(word, px, track=0.0):
    """(alpha picture SS times as large, x of its left edge, y of its top edge from the baseline, advance), all in SS pixels."""
    big, x, parts = px * SS, 0.0, []
    for f, s in runs(word):
        f.at(big)
        buf = hb.Buffer()
        buf.add_str(s)
        buf.guess_segment_properties()
        hb.shape(f.hb, buf)
        for g, p in zip(buf.glyph_infos, buf.glyph_positions):
            f.ft.load_glyph(g.codepoint, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING)
            b = f.ft.glyph.bitmap
            if b.width and b.rows:
                a = np.ctypeslib.as_array(b._FT_Bitmap.buffer, (b.rows, b.pitch))[:, :b.width].copy()
                parts.append((a, int(round(x + p.x_offset / 64)) + f.ft.glyph.bitmap_left, -int(round(p.y_offset / 64)) - f.ft.glyph.bitmap_top))
            x += p.x_advance / 64 + track * big
    if not parts:
        return np.zeros((2, 2), np.uint8), 0, 0, x
    x0, y0 = min(q[1] for q in parts), min(q[2] for q in parts)
    x1, y1 = max(q[1] + q[0].shape[1] for q in parts), max(q[2] + q[0].shape[0] for q in parts)
    out = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for a, gx, gy in parts:
        r = out[gy - y0:gy - y0 + a.shape[0], gx - x0:gx - x0 + a.shape[1]]
        np.maximum(r, a, out=r)
    return out, x0, y0, x


def width(word, px, track=0.0):
    return mask(word, px, track)[3] / SS


# ---------------------------------------------------------------- looks
# fill: one colour or several from top to bottom.  lines: outlines (colour, width in letter heights), inside first.  drop: the block behind the
# letters (colour, x, y).  glow: (colour, reach, strength).  shade: soft shadow (x, y, blur, strength).  cap: light on every upper edge (colour, height).
LOOKS = {
    "clean":  dict(fill="#ffffff", lines=[("#11151d", 0.075)], shade=(0, 0.045, 0.07, 0.60)),
    "small":  dict(fill="#ffe9b0", lines=[("#11151d", 0.080)], shade=(0, 0.045, 0.07, 0.60)),
    "pop":    dict(fill="#ffffff", lines=[("#0c0f16", 0.115)], shade=(0, 0.06, 0.06, 0.60)),
    "box":    dict(fill="#1b1d26"),
    "boxwhite": dict(fill="#ffffff"),
    "bold":   dict(fill="#ffffff", accent="#ffd21f", lines=[("#141824", 0.085)], drop=("#e8304a", 0.035, 0.085), shade=(0.02, 0.10, 0.08, 0.55)),
    "comic":  dict(fill=("#fff36b", "#ffc21a", "#ff8a12"), accent=("#ff9d8a", "#ff4b3a", "#d3142e"), lines=[("#241038", 0.070), ("#ffffff", 0.125)], drop=("#241038", 0.045, 0.080), shade=(0.02, 0.12, 0.09, 0.50)),
    "epic":   dict(fill=("#fff6c8", "#f6c64f", "#b9741a", "#f2b540"), accent=("#ffd9c2", "#ff6a3a", "#a3190e", "#ff7a3e"), lines=[("#2a1206", 0.055)], drop=("#160903", 0.0, 0.060), glow=("#ff8a24", 0.22, 0.75), shade=(0, 0.08, 0.10, 0.65), cap=("#fffbe6", 0.028)),
    "space":  dict(fill=("#e9fdff", "#69e4ff", "#7a7bff", "#d56bff"), accent=("#fff0fb", "#ff77d9", "#ff3f9e"), lines=[("#120b3c", 0.050)], glow=("#4fc3ff", 0.28, 1.0), shade=(0, 0.05, 0.10, 0.55)),
    "ice":    dict(fill=("#f4fdff", "#a9e2ff", "#4fa8ec", "#8fd4ff"), accent=("#ffe9f0", "#ff9ab8", "#e4315a"), lines=[("#123a68", 0.060)], drop=("#0d2c52", 0.0, 0.050), shade=(0, 0.08, 0.10, 0.55), cap=("#ffffff", 0.060)),
    "thumb":  dict(fill="#ffffff", accent="#ffe11a", lines=[("#0b0d14", 0.115)], drop=("#0b0d14", 0.030, 0.060), shade=(0.02, 0.10, 0.10, 0.70)),
}
LIT = ["#ffd91a", "#5ff08a", "#6fd3ff", "#ff9bd2", "#ffb15e"]            # the spoken word, one colour per speaker


@functools.lru_cache(768)
def sprite(word, px, look="clean", colour=None, accent=False, track=0.0):
    """(picture BGRA with colour already multiplied by its alpha, x and y of its corner from the start of the baseline, advance)."""
    q = LOOKS[look]
    m, x0, y0, adv = mask(word, px, track)
    em = px * SS
    lines, drop, glow, shade, cap = q.get("lines", []), q.get("drop"), q.get("glow"), q.get("shade"), q.get("cap")
    far = max([w for _, w in lines] or [0])
    pad = far + max(max(abs(drop[1]), abs(drop[2])) if drop else 0, glow[1] * 1.6 if glow else 0, (max(abs(shade[0]), abs(shade[1])) + 2 * shade[2]) if shade else 0)
    pad = int(np.ceil(pad * em / SS) + 2) * SS
    m = cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    m = cv2.copyMakeBorder(m, 0, m.shape[0] % SS, 0, m.shape[1] % SS, cv2.BORDER_CONSTANT)
    x0, y0 = x0 - pad, y0 - pad
    H, W = m.shape
    ink = m.astype(np.float32) / 255
    C, A = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)

    def over(a, colour):
        nonlocal C, A
        a = a[..., None]
        C = C * (1 - a) + (colour if isinstance(colour, np.ndarray) and colour.ndim == 3 else bgr(colour)[None, None]) * a
        A = A * (1 - a[..., 0]) + a[..., 0]
    far_from = cv2.distanceTransform((m < 128).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) - 0.5 if lines else None
    grown = [(c, np.clip(w * em - far_from + 0.5, 0, 1)) for c, w in lines]
    body = grown[-1][1] if grown else ink
    block = body
    if drop:
        dx, dy = int(round(drop[1] * em)), int(round(drop[2] * em))
        k = np.zeros((abs(dy) * 2 + 1, abs(dx) * 2 + 1), np.uint8)
        cv2.line(k, (abs(dx), abs(dy)), (abs(dx) - dx, abs(dy) - dy), 1)
        block = cv2.dilate(body, k)
    if shade:
        s = cv2.GaussianBlur(block, (0, 0), max(shade[2] * em, 0.6))
        s = cv2.warpAffine(s, np.float32([[1, 0, shade[0] * em], [0, 1, shade[1] * em]]), (W, H))
        over(np.clip(s * 1.25, 0, 1) * shade[3], "#000000")
    if glow:
        g = cv2.GaussianBlur(body, (0, 0), glow[1] * em * 0.5)
        over(np.clip(g * glow[2], 0, 1), glow[0])
    if drop:
        over(block, drop[0])
    for c, a in grown[::-1]:
        over(a, c)
    fill = colour or (q.get("accent", q["fill"]) if accent else q["fill"])
    if isinstance(fill, str):
        over(ink, fill)
    else:
        z = np.clip((np.arange(H) + y0 + 0.72 * em) / (0.76 * em), 0, 1) * (len(fill) - 1)
        stops = np.stack([bgr(c) for c in fill])
        over(ink, np.broadcast_to(np.stack([np.interp(z, np.arange(len(fill)), stops[:, i]) for i in range(3)], -1)[:, None], (H, W, 3)).astype(np.float32))
    if cap:
        n = max(int(cap[1] * em), 1)
        low = np.zeros_like(ink)
        low[n:] = ink[:-n]
        over(cv2.GaussianBlur(np.clip(ink - low, 0, 1), (0, 0), 0.6 + 0.10 * n) * ink * 0.95, cap[0])
    out = cv2.resize(np.dstack([C, A * 255]), (W // SS, H // SS), interpolation=cv2.INTER_AREA)
    return out, x0 / SS, y0 / SS, adv / SS


def paste(pic, spr, x, y, scale=1.0, turn=0.0, alpha=1.0, about=None):
    """Lay a sprite on the picture; (x, y) = start of its baseline, about = the point it grows and turns around (picture pixels)."""
    s, sx, sy, adv = spr
    if alpha <= 0.004 or scale <= 0.01:
        return
    H, W = pic.shape[:2]
    h, w = s.shape[:2]
    cx, cy = about if about is not None else (x + adv / 2, y)
    c, n = np.cos(np.radians(turn)) * scale, np.sin(np.radians(turn)) * scale
    M = np.array([[c, n, cx + c * (x + sx - cx) + n * (y + sy - cy)], [-n, c, cy - n * (x + sx - cx) + c * (y + sy - cy)]])
    q = M[:, :2] @ np.array([[0, w, 0, w], [0, 0, h, h]]) + M[:, 2:]
    x0, y0 = np.floor(q.min(1)).astype(int)
    x1, y1 = np.ceil(q.max(1)).astype(int) + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return
    M[:, 2] -= (x0, y0)
    flat = abs(turn) < 1e-3 and abs(scale - 1) < 1e-3
    if flat:
        M[:, 2] = np.round(M[:, 2])
    z = cv2.warpAffine(s, M, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_NEAREST if flat else cv2.INTER_LINEAR)
    r = pic[y0:y1, x0:x1]
    r[:] = np.clip(r * (1 - z[..., 3:] * (alpha / 255)) + z[..., :3] * alpha + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- lines

def tidy(text):
    return re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", " ", text or "")).strip()


def tokens(text):
    """[(word, accent?)] per line; `|` breaks the line."""
    out, on = [], False
    for part in tidy(text).split("|"):
        row = []
        for w in part.split():
            a = on or w.startswith("*")
            on = a and not w.rstrip(".,!?;:…।").endswith("*") if w != "*" else on
            w = w.replace("*", "")
            if w:
                row.append((w, a))
        out.append(row)
    return [r for r in out if r]


def break_lines(widths, space, limit, most=9):
    """Split words into lines no wider than limit, as even as possible. Returns lists of indices."""
    rows, x = [[]], 0
    for i, w in enumerate(widths):
        if rows[-1] and x + space + w > limit:
            rows.append([])
            x = 0
        x += (space if rows[-1] else 0) + w
        rows[-1].append(i)
    if 1 < len(rows) <= most:                                             # the same number of lines, but balanced
        lo, hi = max(widths), limit
        for _ in range(12):
            mid = (lo + hi) / 2
            r, x = [[]], 0
            for i, w in enumerate(widths):
                if r[-1] and x + space + w > mid:
                    r.append([])
                    x = 0
                x += (space if r[-1] else 0) + w
                r[-1].append(i)
            if len(r) <= len(rows):
                hi, rows = mid, r
            else:
                lo = mid
    return rows


class Block:
    """Words set in centred lines."""

    def __init__(self, words, px, look, limit, colour=None, leading=1.12, track=0.0, align=0.5, rows=None):
        self.px, self.look, self.words = px, look, words
        sp = width(" ", px) * (0.9 if look in ("clean", "small", "box", "boxwhite") else 1.0) + 2 * max([w for _, w in LOOKS[look].get("lines", [])] or [0]) * px * 0.55
        wd = [width(w, px, track) for w, _ in words]
        self.rows = rows or break_lines(wd, sp, limit)
        self.widths = [sum(wd[i] for i in r) + sp * (len(r) - 1) for r in self.rows]
        edge = 1.7 * max([w for _, w in LOOKS[look].get("lines", [])] or [0.03]) * px
        ink = [[(m[2] / SS, (m[2] + m[0].shape[0]) / SS) for m in (mask(words[i][0], px, track) for i in r)] for r in self.rows]
        down = [0.0]                                                      # baselines: the usual distance, more where signs hang below the letters
        for a, b in zip(ink[:-1], ink[1:]):
            down.append(down[-1] + max(leading * px, max(q[1] for q in a) - min(q[0] for q in b) + edge))
        self.w = max(self.widths)
        self.h = down[-1] + px * 0.98
        self.at = {}
        for k, r in enumerate(self.rows):
            rtl = sum(bool(RTL.search(words[i][0])) for i in r) > len(r) / 2
            x = (self.w - self.widths[k]) * align
            for i in (r[::-1] if rtl else r):
                self.at[i] = (x, 0.74 * px + down[k], wd[i])        # from the block's upper left corner
                x += wd[i] + sp
        self.colour, self.track = colour, track

    def spr(self, i, colour=None, look=None):
        w, a = self.words[i]
        return sprite(w, self.px, look or self.look, colour or self.colour, a, self.track)


def fit(rows, px, look, limit, most, least=0.25, **kw):
    """The largest size at which the words fit into `most` lines of `limit` pixels."""
    words = [w for r in rows for w in r]
    fixed = None
    if len(rows) > 1:
        fixed, k = [], 0
        for r in rows:
            fixed.append(list(range(k, k + len(r))))
            k += len(r)
    size = px
    while True:
        b = Block(words, size, look, limit, rows=fixed, **kw)
        if (b.w <= limit and len(b.rows) <= max(most, len(rows))) or size < px * least:
            return b
        size = int(size * 0.94)


# ---------------------------------------------------------------- what is on when

def timed(item, text=None):
    """[(word, t0, t1)] for a spoken line; without word times they are spread by length."""
    text = tidy(text if text is not None else item["text"]).replace("*", "").replace("|", " ")
    w = [q for q in item.get("words") or [] if tidy(q[0])]
    if w and [tidy(q[0]) for q in w] == text.split():
        return [(tidy(a), float(b), float(c)) for a, b, c in w]
    ws = text.split()
    if not ws:
        return []
    t0, t1 = (w[0][1], w[-1][2]) if w else (item["t0"], item["t1"])
    n = np.cumsum([0] + [len(x) + 1.5 for x in ws]) / sum(len(x) + 1.5 for x in ws)
    if w:                                                                 # follow the rhythm of the real words
        have = np.cumsum([0] + [len(q[0]) + 1.5 for q in w]) / sum(len(q[0]) + 1.5 for q in w)
        at = np.interp(n, have, [w[0][1]] + [q[2] for q in w])
    else:
        at = t0 + n * (t1 - t0)
    return [(x, float(at[i]), float(at[i + 1])) for i, x in enumerate(ws)]


STOP = re.compile(r"[.!?।…]+[\"'”’)]*$")
PAUSE = re.compile(r"[,;:—–-]+$")


class Captions:
    def __init__(self, items, size=(1920, 1080), mode="clean", lang=None):
        """lang: None = as spoken, "en" = the English lines, "both" = spoken with English below."""
        self.W, self.H = size
        self.u = min(size) / 1080
        self.mode, self.lang = mode or "none", lang
        a = self.H / self.W
        self.shape = "tall" if a > 1.5 else "portrait" if a > 1.1 else "square" if a > 0.9 else "wide"
        self.items = [dict(i, n=k) for k, i in enumerate(items or [])]
        who = []
        for i in self.items:
            if i["kind"] == "say" and i.get("who") not in who:
                who.append(i.get("who"))
        self.lit = {w: LIT[k % len(LIT)] for k, w in enumerate(who)}
        self.pages, self.rest = [], [i for i in self.items if i["kind"] != "say"]
        says = sorted((i for i in self.items if i["kind"] == "say"), key=lambda i: i["t0"])
        if self.mode != "none":
            for i in says:
                self.pages += self._pop(i) if self.mode == "pop" else self._clean(i)
        for a, b in zip(self.pages[:-1], self.pages[1:]):                 # stay a moment, but never into the next one of the same speaker
            if a["who"] == b["who"] and a["t1"] > b["t0"] - 0.02:
                a["t1"] = max(b["t0"], a["t0"] + 0.1)
        self.blocks = {}

    # -------------------- pages
    def _clean(self, i):
        px = int({"wide": 58, "square": 56, "portrait": 56, "tall": 58}[self.shape] * self.u)
        limit = {"wide": 0.70, "square": 0.86, "portrait": 0.84, "tall": 0.74}[self.shape] * self.W
        text = i.get("en") if self.lang == "en" and i.get("en") else i["text"]
        ws = timed(i, text)
        if not ws:
            return []
        rows = break_lines([width(w, px) for w, *_ in ws], width(" ", px) + 0.08 * px, limit)
        out = []
        if len(rows) <= 2:
            groups = [list(range(len(ws)))]
        else:                                                             # several pages; break after a sentence or a comma where possible
            groups, g = [], []
            most = 2 * limit * 0.92
            x = 0
            for k, (w, *_) in enumerate(ws):
                wd = width(w, px) + width(" ", px)
                if g and x + wd > most:
                    cut = max([j for j in range(len(g)) if STOP.search(ws[g[j]][0]) or PAUSE.search(ws[g[j]][0])] or [-1])
                    if cut >= len(g) * 0.45 and cut < len(g) - 1:
                        groups.append(g[:cut + 1])
                        g = g[cut + 1:]
                    else:
                        groups.append(g)
                        g = []
                    x = sum(width(ws[j][0], px) + width(" ", px) for j in g)
                g.append(k)
                x += wd
            groups.append(g)
        en = i.get("en") if self.lang == "both" and i.get("en") else None
        for n, g in enumerate(groups):
            t0, t1 = ws[g[0]][1], ws[g[-1]][2]
            out.append(dict(kind="clean", words=[(ws[k][0], False) for k in g], t0=t0 - 0.05, t1=max(t1 + 0.30, t0 + 0.8), who=i.get("who"), px=px, limit=limit, en=en))
        return out

    def _pop(self, i):
        px = int({"wide": 84, "square": 90, "portrait": 94, "tall": 104}[self.shape] * self.u)
        limit = {"wide": 0.60, "square": 0.86, "portrait": 0.84, "tall": 0.74}[self.shape] * self.W
        ws = timed(i, i.get("en") if self.lang == "en" and i.get("en") else i["text"])
        out, g = [], []

        def close():
            if g:
                out.append(dict(kind="pop", words=[(w, False) for w, *_ in g], when=[(a, b) for _, a, b in g], t0=g[0][1] - 0.04, t1=g[-1][2] + 0.28, who=i.get("who"), px=px, limit=limit))
        for k, w in enumerate(ws):
            wide = sum(width(q[0], px) for q in g) + width(w[0], px) + 0.3 * px * len(g)
            if g and (len(g) >= 4 or wide > limit * (1.0 if len(g) >= 2 else 1.5) or w[1] - g[-1][2] > 0.35 or STOP.search(g[-1][0]) or (PAUSE.search(g[-1][0]) and len(g) >= 2)):
                close()
                g = []
            g.append(w)
        close()
        return out

    # -------------------- drawing
    def busy(self, t0, t1):
        return any(p["t0"] < t1 and p["t1"] > t0 for p in self.pages) or any(i["t0"] < t1 and i["t1"] > t0 for i in self.rest)

    def key(self, t0, t1):
        """What is drawn between two moments, with times counted from t0 (the same words at the same place = the same pictures)."""
        r = lambda v: round(float(v) - t0, 3)
        a = [(p["kind"], p["words"], r(p["t0"]), r(p["t1"]), [(r(x), r(y)) for x, y in p.get("when", [])], p.get("en"), self.lit.get(p["who"])) for p in self.pages if p["t0"] < t1 and p["t1"] > t0]
        b = [(i["kind"], i["text"], r(i["t0"]), r(i["t1"]), i.get("style"), i.get("sub"), i.get("pos")) for i in self.rest if i["t0"] < t1 and i["t1"] > t0]
        return [a, b, self.mode, self.lang] if a or b else []

    def draw(self, pic, t):
        for i in self.rest:
            if i["t0"] <= t < i["t1"]:
                getattr(self, "_" + i["kind"])(pic, i, t)
        on = [p for p in self.pages if p["t0"] <= t < p["t1"]]
        lift = 0
        for p in on:
            lift += self._page(pic, p, t, lift)
        return pic

    def _page(self, pic, p, t, lift):
        k = id(p)
        if k not in self.blocks:
            if len(self.blocks) > 400:
                self.blocks.clear()
            b = Block(p["words"], p["px"], p["kind"], p["limit"], leading=1.06 if p["kind"] == "pop" else 1.12)
            e = Block([(w, False) for w in tidy(p["en"]).split()], int(p["px"] * 0.70), "small", p["limit"]) if p.get("en") else None
            self.blocks[k] = (b, e)
        b, e = self.blocks[k]
        tall = b.h + (e.h + 0.12 * b.px if e else 0)
        if p["kind"] == "clean":
            foot = {"wide": 0.945, "square": 0.93, "portrait": 0.90, "tall": 0.775}[self.shape] * self.H
            y, x = foot - tall - lift, (self.W - b.w) / 2
            a = min(ease(p["t0"], p["t0"] + 0.10, t), 1 - ease(p["t1"] - 0.10, p["t1"], t))
            for i, (dx, dy, _) in b.at.items():
                paste(pic, b.spr(i), x + dx, y + dy, alpha=a)
            if e:
                for i, (dx, dy, _) in e.at.items():
                    paste(pic, e.spr(i), (self.W - e.w) / 2 + dx, y + b.h + 0.12 * b.px + dy, alpha=a)
            return tall + 0.25 * b.px
        mid = {"wide": 0.845, "square": 0.83, "portrait": 0.80, "tall": 0.690}[self.shape] * self.H
        y, x = mid - tall / 2 - lift, (self.W - b.w) / 2
        u = t - p["t0"]
        grow = 1 - 0.32 * np.exp(-16 * u) * np.cos(17 * u)                # the group jumps in
        now = max([i for i, q in enumerate(p["when"]) if q[0] - 0.03 <= t] or [0])
        a = min(ease(-0.01, 0.07, u), 1 - ease(p["t1"] - 0.08, p["t1"], t))
        c = (self.W / 2, y + tall / 2)
        for i in sorted(b.at, key=lambda i: i == now):
            dx, dy, wd = b.at[i]
            X, Y, s = x + dx, y + dy, grow
            if i == now:
                v = t - p["when"][i][0] + 0.03
                s = grow * (1.07 + 0.13 * np.exp(-9 * v) * np.cos(12 * v) - 0.13 * np.exp(-40 * v))
            q = c[0] + (X + wd / 2 - c[0]) * grow, c[1] + (Y - 0.33 * b.px - c[1]) * grow
            paste(pic, b.spr(i, self.lit.get(p["who"], LIT[0]) if i == now else None), X + q[0] - (X + wd / 2), Y + q[1] - (Y - 0.33 * b.px), s, 0, a, about=q)
        return tall + 0.2 * b.px

    def _place(self, pos, w, h, default):
        """Upper left corner of a w x h block. pos: "top", "bottom", "middle", with left/right, or (x, y) as shares of the picture."""
        mx = {"tall": 0.075}.get(self.shape, 0.05) * self.W
        top = {"tall": 0.12, "portrait": 0.07}.get(self.shape, 0.07) * self.H
        foot = {"tall": 0.78, "portrait": 0.90}.get(self.shape, 0.92) * self.H
        if isinstance(pos, (list, tuple)):
            return pos[0] * self.W - w / 2, pos[1] * self.H - h / 2
        s = str(pos or default)
        x = mx if "left" in s else self.W - mx * (2.2 if self.shape == "tall" else 1) - w if "right" in s else (self.W - w) / 2
        y = top if "top" in s else foot - h if "bottom" in s else {"tall": 0.36, "portrait": 0.36}.get(self.shape, 0.42) * self.H - h / 2 if "upper" in s else self.H * 0.48 - h / 2
        return x, y

    def _set(self, i, big):
        k = ("rest", i["n"])
        if k not in self.blocks:
            style = i.get("style") if i.get("style") in LOOKS else "bold"
            limit = {"wide": 0.80, "square": 0.86, "portrait": 0.86, "tall": 0.84}[self.shape] * self.W
            rows = tokens(i["text"])
            b = fit(rows, int(big * self.u), style, limit, 3 if self.shape in ("tall", "portrait") else 2, leading=1.02, track=0.02 if style == "space" else 0)
            e = fit(tokens(i["sub"]), int(max(b.px * 0.40, 40 * self.u)), "clean", limit, 2) if tidy(i.get("sub")) else None
            self.blocks[k] = (b, e, style)
        return self.blocks[k]

    def _title(self, pic, i, t, big=230, default="upper middle"):
        b, e, style = self._set(i, big)
        h = b.h + (e.h + 0.16 * b.px if e else 0)
        x, y = self._place(i.get("pos"), b.w, h, default)
        u, left = t - i["t0"], i["t1"] - t
        end = ease(0.0, 0.28, left)
        for n in range(len(b.words)):
            dx, dy, wd = b.at[n]
            v = u - n * {"epic": 0.20, "space": 0.10}.get(style, 0.13)
            if v < 0:
                continue
            X, Y, s, r, a = x + dx, y + dy, 1.0, 0.0, 1.0
            if style == "epic":                                          # slams in from the front
                s = 1 + 1.7 * (1 - ease(0, 0.20, v)) - 0.05 * np.exp(-8 * max(v - 0.2, 0)) * np.sin(26 * max(v - 0.2, 0))
                a = ease(0, 0.12, v)
            elif style == "space":                                       # floats in
                a, s = ease(0, 0.45, v), 0.86 + 0.14 * ease(0, 0.6, v)
                Y += 5 * self.u * np.sin(1.4 * t + n)
            elif style == "ice":                                         # drops and settles
                Y -= (1 - ease(0, 0.22, v)) * 0.55 * self.H - 0.05 * b.px * np.exp(-7 * max(v - 0.22, 0)) * np.sin(22 * max(v - 0.22, 0))
                r = 0.7 * np.sin(1.3 * t + 2 * n)
            else:                                                        # pops with an overshoot
                s = 1 - np.exp(-9 * v) * np.cos(15 * v)
                r = (-1) ** n * (3.0 if style == "comic" else 0.0) + (-1) ** n * 10 * np.exp(-8 * v) * np.cos(12 * v) + 0.6 * np.sin(1.5 * t + n)
                a = ease(0, 0.05, v)
            s *= 1 + 0.012 * u if style == "epic" else 1
            c = (X + wd / 2, Y - 0.33 * b.px)
            paste(pic, b.spr(n), X, Y, s * (0.90 + 0.10 * end), r, a * end, about=c)
        if e:
            v = u - 0.13 * len(b.words) - 0.25
            if v > 0:
                a = ease(0, 0.22, v) * end
                for n, (dx, dy, _) in e.at.items():
                    paste(pic, e.spr(n), x + (b.w - e.w) / 2 + dx, y + b.h + 0.16 * b.px + dy + 0.35 * e.px * (1 - ease(0, 0.25, v)), alpha=a)

    def _card(self, pic, i, t):
        a = 0.58 * ease(0, 0.35, t - i["t0"])
        cv2.convertScaleAbs(pic, pic, 1 - a, 0)
        self._title(pic, dict(i, t0=i["t0"] + 0.15, t1=i["t1"] + 5), t, 180, "middle")

    def _label(self, pic, i, t):
        k = ("rest", i["n"])
        dark = i.get("style") == "dark"
        if k not in self.blocks:
            limit = (0.70 if self.shape == "tall" else 0.60) * self.W
            b = fit(tokens(i["text"]), int(56 * self.u), "boxwhite" if dark else "box", limit, 2, leading=1.05)
            e = fit(tokens(i["sub"]), int(38 * self.u), "boxwhite" if dark else "box", limit, 2) if tidy(i.get("sub")) else None
            self.blocks[k] = (b, e, None)
        b, e, _ = self.blocks[k]
        px, py = 0.42 * b.px, 0.20 * b.px
        w, h = max(b.w, e.w if e else 0) + 2 * px, b.h + 2 * py + (e.h if e else 0)
        x, y = self._place(i.get("pos"), w, h, "top left")
        u, left = t - i["t0"], i["t1"] - t
        a = min(ease(0, 0.12, u), ease(0, 0.18, left))
        x -= (1 - (1 - np.exp(-13 * u) * np.cos(9 * u))) * (0.35 * w if x < self.W / 2 else -0.35 * w)
        s = _plate(int(w), int(h), int(0.30 * b.px), dark, max(int(4 * self.u), 2))
        paste(pic, s, x, y, alpha=a, about=(x, y))
        for q, dy0 in ((b, py), (e, py + b.h)):
            if q:
                for n, (dx, dy, _) in q.at.items():
                    paste(pic, q.spr(n), x + (w - q.w) / 2 + dx, y + dy0 + dy, alpha=a)


@functools.lru_cache(64)
def _plate(w, h, r, dark, line):
    """The box behind a label."""
    pad = 24
    a = np.zeros(((h + 2 * pad) * 2, (w + 2 * pad) * 2), np.uint8)

    def box(grow):
        m = np.zeros_like(a)
        x0, y0, x1, y1, q = (pad - grow) * 2, (pad - grow) * 2, (pad + w + grow) * 2, (pad + h + grow) * 2, (r + grow) * 2
        cv2.rectangle(m, (x0 + q, y0), (x1 - q, y1), 255, -1)
        cv2.rectangle(m, (x0, y0 + q), (x1, y1 - q), 255, -1)
        for cx, cy in ((x0 + q, y0 + q), (x1 - q, y0 + q), (x0 + q, y1 - q), (x1 - q, y1 - q)):
            cv2.circle(m, (cx, cy), q, 255, -1)
        return cv2.resize(m, (w + 2 * pad, h + 2 * pad), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    inner, outer = box(0), box(0 if dark else line)
    sh = np.roll(cv2.GaussianBlur(outer, (0, 0), 6), 6, 0) * 0.45
    A, C = sh.copy(), np.zeros((*sh.shape, 3), np.float32)
    for m, c, k in ((outer, "#1b1d26", 0.72 if dark else 1.0), (inner, "#1b1d26" if dark else "#ffd84d", 0.0 if dark else 1.0)):
        m = m * k
        C = C * (1 - m[..., None]) + bgr(c) * m[..., None]
        A = A * (1 - m) + m
    return np.dstack([C, A * 255]), -pad, -pad, w


# ---------------------------------------------------------------- subtitle files

def srt(items, lang=None):
    """Text of an .srt file from the spoken lines; lang="en" takes the English lines. Empty when there are none."""
    stamp = lambda t: "%02d:%02d:%02d,%03d" % (t // 3600, t // 60 % 60, t % 60, round(t * 1000) % 1000)
    c = Captions([dict(i, text=i["en"], words=i.get("words")) if lang == "en" else i for i in items or [] if i["kind"] == "say" and (lang != "en" or i.get("en"))], (1920, 1080), "clean")
    out = []
    for n, p in enumerate(sorted(c.pages, key=lambda p: p["t0"]), 1):
        b = Block(p["words"], p["px"], "clean", p["limit"])
        out.append(f"{n}\n{stamp(max(p['t0'], 0))} --> {stamp(p['t1'])}\n" + "\n".join(" ".join(p["words"][k][0] for k in r) for r in b.rows) + "\n")
    return "\n".join(out)


# ---------------------------------------------------------------- thumbnails

def interest(pic):
    """Where the eye goes (0..1 map, small): strong colour, contrast and sharpness, a little towards the middle."""
    a = cv2.resize(pic, (160, max(int(160 * pic.shape[0] / pic.shape[1]), 8)), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
    odd = np.linalg.norm(cv2.GaussianBlur(lab, (0, 0), 2) - np.median(lab.reshape(-1, 3), 0), axis=2)
    g = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
    sharp = cv2.resize(np.abs(cv2.Laplacian(cv2.resize(g, (640, max(int(640 * g.shape[0] / g.shape[1]), 8)), interpolation=cv2.INTER_AREA), cv2.CV_32F)), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    sharp = cv2.GaussianBlur(sharp, (0, 0), 4)
    y, x = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float32)
    mid = np.exp(-(((x / a.shape[1] - 0.5) / 0.42) ** 2 + ((y / a.shape[0] - 0.5) / 0.42) ** 2))
    m = (odd / (odd.max() + 1e-6) + 1.2 * sharp / (sharp.max() + 1e-6)) * (0.35 + mid)
    return m / (m.max() + 1e-6)


def crop_to(pic, size, face=None):
    """Cut the picture to another shape around what matters in it, then scale it. face: (x, y, size) as shares of the picture."""
    W, H = size
    h, w = pic.shape[:2]
    k = min(w / W, h / H)
    cw, ch = min(int(round(W * k)), w), min(int(round(H * k)), h)
    m = interest(pic)
    sx, sy = m.sum(0), m.sum(1)
    bw, bh = max(int(round(cw / w * len(sx))), 1), max(int(round(ch / h * len(sy))), 1)
    best = lambda s, b: int(np.argmax(np.convolve(s, np.ones(b), "valid")))
    x, y = min(int(best(sx, bw) / len(sx) * w), w - cw), min(int(best(sy, bh) / len(sy) * h), h - ch)
    if face:
        x, y = int(np.clip(face[0] * w - cw / 2, 0, w - cw)), int(np.clip(face[1] * h - 0.45 * ch, 0, h - ch))
        face = ((face[0] * w - x) / cw, (face[1] * h - y) / ch, face[2] * h / ch)
    c = pic[y:y + ch, x:x + cw]
    return cv2.resize(c, size, interpolation=cv2.INTER_AREA if cw > W else cv2.INTER_CUBIC), face


def beside(pic, size, face=None):
    """A tall picture in a wide frame: the face on the right, room for the words on the left, its own colours out of focus behind."""
    (W, H), (h, w) = size, pic.shape[:2]
    pw = int(0.56 * W)                                                    # the part of the frame the picture gets
    ch = min(h, int(w * H / pw))
    y0 = int(np.clip((face[1] if face else 0.42) * h - 0.46 * ch, 0, h - ch))
    front = cv2.resize(pic[y0:y0 + ch], (pw, H), interpolation=cv2.INTER_AREA)
    back = cv2.GaussianBlur(cv2.resize(pic[y0:y0 + ch], (W, H), interpolation=cv2.INTER_AREA), (0, 0), 0.05 * W).astype(np.float32) * 0.80
    ramp = np.clip(np.arange(pw, dtype=np.float32) / (0.16 * W), 0, 1)
    ramp = (ramp * ramp * (3 - 2 * ramp))[None, :, None]
    back[:, W - pw:] = back[:, W - pw:] * (1 - ramp) + front.astype(np.float32) * ramp
    k = (1 - 0.5 * pw / W)
    return back.astype(np.uint8), (k, (face[1] * h - y0) / ch, face[2] * h / ch) if face else None, "left"


def aside(pic, face, pos):
    """A wide picture moved sideways until the words fit beside the face; what opens at the edge is its own mirror image, out of focus."""
    h, w = pic.shape[:2]
    half = min(0.55 * face[2] * h / w, 0.24)                               # half the head, as a share of the width
    to = max(face[0], min(0.56 + half, 1 - half)) if pos == "left" else min(face[0], max(0.44 - half, half))
    d = int(round((to - face[0]) * w))
    if abs(d) > 2:
        n = abs(d)
        big = cv2.copyMakeBorder(pic, 0, 0, n if d > 0 else 0, n if d < 0 else 0, cv2.BORDER_REFLECT_101)
        pic = big[:, :w].copy() if d > 0 else big[:, n:].copy()
        soft = cv2.GaussianBlur(pic, (0, 0), 0.018 * w).astype(np.float32)
        x = np.arange(w, dtype=np.float32) if d > 0 else np.arange(w, dtype=np.float32)[::-1]
        k = np.clip((n + 0.07 * w - x) / (0.10 * w), 0, 1)
        k = (k * k * (3 - 2 * k))[None, :, None]
        pic = (pic * (1 - k) + soft * k).astype(np.uint8)
    return pic, (to, face[1], face[2]), (to - half - 0.06) if pos == "left" else (0.94 - to - half)


def thumbnail(pic, text="", size=(1280, 720), style="thumb", pos=None, face=None):
    """The picture in the wanted shape, a little stronger, with large words where the picture is calm. pos: "left", "right", "top", "bottom".
    face: (x, y, size) of the face that must stay visible, as shares of the picture."""
    W, H = size
    if text and W > 1.3 * H and pic.shape[1] < pic.shape[0]:
        pic, face, pos = beside(pic, size, face)
    pic, face = crop_to(pic, size, face)
    a = pic.astype(np.float32) / 255
    g = a.mean(2, keepdims=True)
    a = np.clip(g + (a - g) * 1.22, 0, 1)
    a = np.clip(a + 0.10 * (a - 0.5) * (1 - np.abs(2 * a - 1)) * 2 + 0.45 * (a - cv2.GaussianBlur(a, (0, 0), 1.6 * W / 1280)), 0, 1)
    pic = (a * 255 + 0.5).astype(np.uint8)
    rows = tokens(text)
    if not rows:
        return pic
    m, tall = interest(pic), H > W
    if pos is None and face:
        pos = ("top" if face[1] - 0.55 * face[2] - 0.07 > 0.86 - face[1] - 0.55 * face[2] else "bottom") if tall else ("right" if face[0] < 0.5 else "left")
    if pos is None:
        if tall:
            n = m.shape[0]
            pos = "top" if m[int(0.06 * n):int(0.36 * n)].mean() <= m[int(0.60 * n):int(0.90 * n)].mean() * 1.5 else "bottom"
        else:
            n = m.shape[1] // 2
            pos = "left" if m[:, :n].mean() <= m[:, n:].mean() else "right"
    words = sum(len(r) for r in rows)
    limit = W * (0.88 if tall else 0.50 if words > 1 else 0.56)
    if face and not tall and pos in ("left", "right"):
        pic, face, room = aside(pic, face, pos)
        limit = min(limit, W * max(room, 0.30))
    b = fit(rows, int((0.24 if tall else 0.30) * min(W, H) * (1.15 if tall else 1.0)), style, limit, 3 if tall else 4, leading=1.0)
    while b.h > H * (0.34 if tall else 0.86):
        b = fit(rows, int(b.px * 0.92), style, limit, 3 if tall else 4, leading=1.0)
    x = (W - b.w) / 2 if tall else 0.045 * W if pos == "left" else W * 0.955 - b.w
    y = 0.07 * H if pos == "top" else 0.90 * H - b.h if pos == "bottom" else (H - b.h) / 2
    shade = np.ones((H, W), np.float32)                                    # a soft dark corner behind the words
    cv2.rectangle(shade, (int(x - 0.02 * W), int(y - 0.02 * H)), (int(x + b.w + 0.02 * W), int(y + b.h + 0.04 * H)), 0.62, -1)
    pic = (pic * cv2.GaussianBlur(shade, (0, 0), 0.075 * W)[..., None]).astype(np.uint8)
    if not any(q for _, q in b.words) and len(b.words) > 1:                # one word stands out by itself
        k = max(range(len(b.words)), key=lambda i: (len(b.words[i][0]), i))
        b.words = [(w, i == k) for i, (w, _) in enumerate(b.words)]
    c = (x + b.w / 2, y + b.h / 2)
    for i, (dx, dy, _) in b.at.items():
        paste(pic, b.spr(i), x + dx, y + dy, 1.0, 2.5 if not tall else 2.0, 1.0, about=c)
    return pic
