"""Turn any text (Bangla included) into distance fields for 3D letters.

Blender cannot join Bangla letters correctly, so the words are shaped here with HarfBuzz, the engine
browsers use, and handed over as pictures of distance: one for the letters, one for the snow lying
on top of them. Runs in the project's own Python; `studio/title.py` calls it for you:

    .venv/Scripts/python.exe studio/lettering.py "গুবলু আর | শেষ বেরি" out.npz      (| starts a new line)
"""
import pathlib
import sys

import numpy as np
import uharfbuzz as hb
from fontTools.misc.transform import Offset
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.freetypePen import FreeTypePen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from scipy.ndimage import binary_opening, distance_transform_edt, gaussian_filter, gaussian_filter1d

FONTS = pathlib.Path(__file__).resolve().parent / "fonts"


def static_font(weight):
    out = FONTS / f"BalooDa2-{weight}.ttf"
    if not out.exists():
        f = TTFont(FONTS / "BalooDa2.ttf")
        instancer.instantiateVariableFont(f, {"wght": weight}, inplace=True)
        f.save(out)
    return out


def distance(inside, soft):
    return gaussian_filter(distance_transform_edt(~inside) - distance_transform_edt(inside), soft)


def snow_on(inside, depth, seed, step):
    """Where snow would lie: a pillow on every upward edge, thinner towards its ends."""
    H, W = inside.shape
    ground = np.maximum.accumulate(np.where(inside, np.arange(H)[:, None], -10 ** 6), 0)  # last letter row below
    rng = np.random.default_rng(seed)
    wave = gaussian_filter1d(rng.normal(size=W + 400), 58 / step)[200:-200]
    h = depth * (1.0 + 0.22 * wave / wave.std()).clip(0.55, 1.5) / step
    roof = np.maximum.accumulate(inside[::-1], 0)[::-1]    # sheltered by a stroke above: only a dusting
    above = np.arange(H)[:, None] - ground
    m = (above <= h[None] * np.where(roof, 0.42, 1.0)) & (ground >= 0)
    r = int(0.36 * depth / step)
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    m = binary_opening(m, x * x + y * y <= r * r)          # round shoulders, no slivers
    sunk = np.roll(inside, -int(10 / step), 0) & inside    # sits a little into the letter, not across its face
    return m & ~sunk


def main(text, out, weight=800, pad=130, step=2, leading=1090, snow=92):
    path = static_font(weight)
    tt = TTFont(path)
    glyphs, order = tt.getGlyphSet(), tt.getGlyphOrder()
    font = hb.Font(hb.Face(hb.Blob.from_file_path(str(path))))
    space = tt["hmtx"][tt.getBestCmap()[32]][0]
    data, names, lines = {}, [], []
    for row, line in enumerate(text.split("|")):
        x0, mine = 0.0, []
        for w in line.split():
            buf = hb.Buffer()
            buf.add_str(w)
            buf.guess_segment_properties()
            hb.shape(font, buf)
            x, ink, box = 0.0, FreeTypePen(glyphs), BoundsPen(glyphs)
            for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
                if info.codepoint == 0:
                    raise SystemExit(f"the font has no letter for part of '{w}'")
                for pen in (ink, box):
                    glyphs[order[info.codepoint]].draw(TransformPen(pen, Offset(x + pos.x_offset, pos.y_offset)))
                x += pos.x_advance
            lo, hi = np.floor(box.bounds[:2]) - pad, np.ceil(box.bounds[2:]) + pad
            W, H = (hi - lo).astype(int)
            # overlapping strokes stay solid (non-zero winding); rows run bottom to top
            inside = ink.array(width=W, height=H, transform=Offset(*-lo), contain=False, evenOdd=False)[::-1] > 0.5
            i = len(names)
            small = inside[::step, ::step]
            data[f"sdf{i}"] = distance(inside, 2.2)[::step, ::step].astype(np.float32)
            data[f"snow{i}"] = (distance(snow_on(small, snow, i + 5, step), 2.6) * step).astype(np.float32)
            data[f"origin{i}"] = np.array([x0 + lo[0], lo[1] - row * leading])
            mine.append(i)
            names.append(w)
            x0 += x + space
        lines.append((mine, x0 - space))
    width = max(w for _, w in lines)
    for mine, w in lines:
        for i in mine:
            data[f"origin{i}"][0] += (width - w) / 2
    np.savez_compressed(out, count=len(names), step=step, width=width, em=tt["head"].unitsPerEm, words=np.array(names), **data)
    print(f"{len(names)} words, {width:.0f} units wide -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
