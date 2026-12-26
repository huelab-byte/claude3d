"""Pictures of assets, straight from the library, drawn with Cycles like a finished film:  studio picture max    (studio picture all: every character, about ten seconds each)

Characters stand in the portrait studio of turntable.py, whole body and face; props in soft studio light; sets are shown as a landscape.

    blender -b --factory-startup --python studio/portrait.py -- NAME OUT.png [NAME OUT.png ...]
"""
import pathlib
import sys
import types

import bpy
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from studio import core, library, render  # noqa: E402
from studio.actor import Actor  # noqa: E402


def main():
    a = core.argv()
    for name, out in zip(a[::2], a[1::2]):
        core.reset()
        try:
            portrait(name, out)
        except Exception as e:                                            # the others still get their picture
            if len(a) < 4:
                raise
            core.log(f"no portrait of {name}: {type(e).__name__} {e}")


def portrait(name, out):
    scene = bpy.context.scene
    kind, info = library.find(name)
    if kind == "characters" and "figure" in info:
        from studio.turntable import look
        a = Actor.load(name)
        look(types.SimpleNamespace(name=name, coll=a.coll, arm=a.arm, info=lambda: dict(a.info)), out, views=("full", "face"), size=(480, 600), quality="good", samples=48)
        return core.log(f"portrait of {name}: {out}")
    if kind == "characters":
        a = Actor.load(name)
        coll, info = a.coll, a.info
        a.bake([1], {"head": dict(rot=np.array([[-2.0, 3.0, 8.0]]))}, dict(lids=1.05, smile=0.9, brow=0.35, look=(12, 2)))
        scene.frame_set(1)
    else:
        coll, info = library.load(name)
    look = core.collection("portrait")
    bpy.context.view_layer.update()
    if info["kind"] == "sets":
        cam = render.camera("cam", look, (0.0, -9.0, 1.6), (0.0, 4.0, 2.2), 30)
        size = (960, 540)
    else:
        P = np.array([o.matrix_world @ v.co for o in coll.all_objects if o.type == "MESH" for v in o.data.vertices])
        lo, hi = P.min(0), P.max(0)
        c, h = (lo + hi) / 2, max(hi[2] - lo[2], (hi[0] - lo[0]) * 0.9)
        render.studio_lights(look, h)
        for o in look.objects:
            if o.name.startswith("preview_"):
                o.location.x += c[0]
                o.location.y += c[1]
        d = np.array([0.42, -1.0, 0.10]) / np.linalg.norm([0.42, -1.0, 0.10])
        cam = render.camera("cam", look, c + d * h * 3.6, c, 85)
        size = (720, 720)
    render.setup(scene, *size, 32, blur=False, noise=0.08)
    scene.camera = cam
    scene.frame_set(1)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(pathlib.Path(out).resolve())
    bpy.ops.render.render(write_still=True)
    core.log(f"portrait of {name}: {out}")


main()
