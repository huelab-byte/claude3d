"""3D ice lettering for film titles, in Bangla or any other language the font knows.

    s.title("গুবলু আর | শেষ বেরি", centre=(-1.6, 5.5, 3.9), width=5.6, at=0.15)

Every word is its own object with snow lying on it, so words can drop, bounce and shake one by one.
"""
import hashlib
import os
import subprocess

import numpy as np

from . import core, materials, sdf

ROOT = core.ROOT


def fields(text):
    """Distance pictures for the text, made once and kept in cache/titles."""
    out = ROOT / "cache" / "titles" / (hashlib.sha1((text + "|v3").encode()).hexdigest()[:12] + ".npz")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")} | {"PYTHONUTF8": "1"}
        r = subprocess.run([str(ROOT / ".venv/Scripts/python.exe"), str(ROOT / "studio/lettering.py"), text, str(out)], env=env, capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
    return np.load(out)


def _slab(field, step, k, half, r, seed, rough):
    """2D distance picture -> rounded slab in the XZ plane (front faces -Y)."""
    H, W = field.shape

    def fn(P):
        u, v = P[:, 0] / (k * step), P[:, 2] / (k * step)
        i, j = np.clip(np.floor(v).astype(int), 0, H - 2), np.clip(np.floor(u).astype(int), 0, W - 2)
        a, b = np.clip(v - i, 0, 1), np.clip(u - j, 0, 1)
        d = ((field[i, j] * (1 - b) + field[i, j + 1] * b) * (1 - a) + (field[i + 1, j] * (1 - b) + field[i + 1, j + 1] * b) * a) * k
        q, w = d + r, np.abs(P[:, 1]) - half + r
        return np.minimum(np.maximum(q, w), 0) + np.sqrt(np.maximum(q, 0) ** 2 + np.maximum(w, 0) ** 2) - r - rough * sdf.fbm(P, 2.2 / (120 * k), 3, seed=seed)

    e = half + rough
    return sdf.Shape(fn, (0, -e, 0), ((W - 1) * step * k, e, (H - 1) * step * k))


def words(coll, name, text, width=6.0, depth=0.20, colours=("#02235e", "#0b5cb0", "#58b4ea")):
    """Build the words around (0,0,0), facing -Y. Returns [(object, resting position)] in reading order."""
    d = fields(text)
    k, step, n = width / float(d["width"]), int(d["step"]), int(d["count"])
    ice = materials.ice(f"{name}_ice", *colours, snow_top=False, sss=0.22, scale=0.10, veins=0.22, layer=1.6, bump=0.25)
    white = materials.snow(f"{name}_snow", sparkle=0.6)
    lo = np.min([d[f"origin{i}"] for i in range(n)], 0)
    hi = np.max([d[f"origin{i}"] + np.array(d[f"sdf{i}"].shape[::-1]) * step for i in range(n)], 0)
    mid, out = (lo + hi) / 2, []
    for i in range(n):
        half = depth / 2
        parts = [(_slab(d[f"sdf{i}"], step, k, half, 34 * k, i, 5 * k), ice, 8.5 * k), (_slab(d[f"snow{i}"], step, k, half + 16 * k, 36 * k, 50 + i, 9 * k), white, 8.5 * k)]
        size = np.array(d[f"sdf{i}"].shape[::-1]) * step * k
        pivot = np.array([size[0] / 2, 0, size[1] / 2], np.float32)
        o = None
        for shape, mat, voxel in parts:
            V, Q = sdf.polygonize(shape, voxel)
            m = core.mesh_object(f"{name}_{i}{'_snow' if o else ''}", V - pivot, Q, coll, [mat])
            if o:
                m.parent = o
            o = o or m
        at = (d[f"origin{i}"] - mid) * k
        out.append((o, np.array([at[0], 0, at[1]]) + pivot))
    return out
