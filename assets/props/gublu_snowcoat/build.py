"""A lumpy coat of snow that fits Gublu: only the eyes and the tip of the nose stick out.

It is bound to Gublu's rig, so it squashes, leans and turns with him.
"""
import importlib.util
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

import bpy  # noqa: E402
from studio import core, library, materials, render  # noqa: E402
from studio.sdf import ellipsoid, fbm, polygonize, round_cone, smoothstep, sphere  # noqa: E402

NAME = "gublu_snowcoat"
spec = importlib.util.spec_from_file_location("gublu_build", ROOT / "assets/characters/gublu/build.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


def shape():
    s = G.body_shape().grow(0.050)
    for k in (1, -1):
        s = s.join(round_cone((k * 0.24, -0.04, 0.44), (k * 0.36, -0.10, 0.16), 0.10, 0.10), 0.08)      # arms under snow
        s = s.join(ellipsoid((k * 0.225, 0.02, 0.985), (0.115, 0.060, 0.110), (0, k * 26, 0)), 0.05)     # buried ears
    s = s.join(ellipsoid((0, -0.02, 0.965), (0.17, 0.16, 0.10)), 0.10)
    s = s.join(ellipsoid((0.0, -0.02, 0.02), (0.62, 0.56, 0.20)), 0.20)
    s = s.join(ellipsoid((0.36, -0.30, 0.02), (0.26, 0.20, 0.12)), 0.12)
    s = s.join(ellipsoid((-0.42, -0.18, 0.02), (0.24, 0.22, 0.10)), 0.12)
    s = s.bump(lambda P: fbm(P, 6.5, 3, seed=2), 0.030).bump(lambda P: fbm(P, 21, 2, seed=5), 0.009)
    for k in (1, -1):
        c = G.EYE * [k, 1, 1]
        s = s.cut(round_cone(c, c + np.array([k * 0.05, -0.30, 0.0]), 0.104, 0.150), 0.025)
    return s.cut(sphere(G.NOSE + [0, -0.012, 0], 0.044), 0.018)


def build():
    core.reset()
    coll = core.collection("PR_" + NAME)
    mat = materials.snow("PackedSnow", sss=0.45, sparkle=1.0, air=False, fine=1.5)
    V, Q = polygonize(shape(), 0.0095)
    o = core.mesh_object(NAME + "_body", V, Q, coll, [mat])
    z = V[:, 2]
    hip = 1 - smoothstep(0.22, 0.46, z)
    head = smoothstep(0.47, 0.66, z)
    root = smoothstep(0.10, 0.02, z)
    for n, w in {"root": root, "hips": hip * (1 - root), "spine": np.clip(1 - hip - head, 0, 1), "head": head}.items():
        g = o.vertex_groups.new(name=n)
        q = np.round(w * 200).astype(int)
        for level in np.unique(q):
            if level:
                g.add(np.nonzero(q == level)[0].tolist(), level / 200.0, "REPLACE")
    for side, k in (("L", 1), ("R", -1)):
        s = round_cone((-0.048, 0, -0.004), (0.050, 0.006, -0.006), 0.022, 0.017).bump(lambda P: fbm(P, 26, 2, seed=8), 0.006)
        V, Q = polygonize(s, 0.005)
        b = core.mesh_object(f"{NAME}_brow.{side}", V * [k, 1, 1], Q if k > 0 else Q[:, ::-1].copy(), coll, [mat])
        b.location = (k * 0.112, -0.300, 0.905)
    return coll


if __name__ == "__main__":
    args = core.argv()
    build()
    if "--look" in args:
        coll = core.collection("preview")
        render.studio_lights(coll, 1.0)
        out = args[args.index("--out") + 1] if "--out" in args else HERE
        render.stills(out, {"snowcoat": render.camera("cam", coll, (0.5, -3.0, 0.8), (0, 0, 0.5), 62)}, 520, 40)
    else:
        library.save("props", NAME, bpy.data.collections["PR_" + NAME], label="বরফে ঢাকা গুবলু (Snow coat)",
                     bn="হাঁচির ঝড়ের পর গুবলুর গায়ে জমা বরফ; ওর সঙ্গে সঙ্গে নড়ে।",
                     about="Snow shell worn by Gublu after a blast; follows his rig.", fits="gublu", tags=["snow", "costume", "gag"])
