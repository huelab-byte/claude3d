"""A 3D model from elsewhere becomes a thing for stories:   studio import model.glb name [--height 1.2]

    blender -b --factory-startup --python studio/importer.py -- MODEL NAME [--height=1.2]

glb gltf fbx obj stl ply usd usdz dae(as far as Blender reads it) blend. The parts are joined into one object that stands on the ground; its
materials and pictures are kept inside assets/props/NAME/NAME.blend. In a story: film.prop("NAME", at=(1, 0)). Only use models whose licence allows it.
"""
import pathlib
import sys

import bpy
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from studio import core, library  # noqa: E402


def read(path):
    kind = path.suffix.lower()
    if kind == ".blend":
        with bpy.data.libraries.load(str(path), link=False) as (src, dst):
            dst.objects = src.objects
        for o in dst.objects:
            if o is not None:
                bpy.context.scene.collection.objects.link(o)
        return
    ops = {".glb": ("import_scene", "gltf"), ".gltf": ("import_scene", "gltf"), ".fbx": ("wm", "fbx_import"), ".obj": ("wm", "obj_import"), ".stl": ("wm", "stl_import"), ".ply": ("wm", "ply_import"),
           ".usd": ("wm", "usd_import"), ".usdz": ("wm", "usd_import"), ".usdc": ("wm", "usd_import"), ".usda": ("wm", "usd_import"), ".dae": ("wm", "collada_import")}
    if kind not in ops:
        raise SystemExit(f"Cannot read {kind} files. Possible: {', '.join(ops)}, .blend")
    a, b = ops[kind]
    if not hasattr(getattr(bpy.ops, a), b):
        raise SystemExit(f"This Blender cannot read {kind} files")
    getattr(getattr(bpy.ops, a), b)(filepath=str(path))


def main():
    a = core.argv()
    path, name = pathlib.Path(a[0]), a[1]
    want = next((float(x.split("=")[1]) for x in a if x.startswith("--height=")), None)
    if not path.exists():
        raise SystemExit(f"There is no file {path}")
    if not name.isidentifier() or not name.isascii():
        raise SystemExit("Use a simple name: English letters, numbers and _")
    if name in library.names():
        raise SystemExit(f"There is already something called '{name}' in the library. Choose another name.")
    core.reset()
    read(path)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    parts = [o for o in bpy.context.scene.objects if o.type in ("MESH", "CURVE", "SURFACE", "FONT", "META") and not o.hide_render]
    if not parts:
        raise SystemExit("There is no visible shape in this file")
    made = []
    for o in parts:                                                       # as it looks now: modifiers, bones and shapes applied
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        if len(me.polygons):
            me.transform(o.matrix_world)
            if o.matrix_world.is_negative:
                me.flip_normals()
            made.append(bpy.data.objects.new(o.name, me))
    for o in list(bpy.context.scene.objects):
        bpy.data.objects.remove(o)
    coll = core.collection("PR_" + name)
    for o in made:
        coll.objects.link(o)
    if len(made) > 1:
        with bpy.context.temp_override(active_object=made[0], selected_editable_objects=made, selected_objects=made, object=made[0]):
            bpy.ops.object.join()
    o = made[0]
    o.name = o.data.name = name
    V = np.empty(len(o.data.vertices) * 3, np.float32)
    o.data.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    lo, hi = V.min(0), V.max(0)
    H = float(hi[2] - lo[2]) or 1.0
    k = (want or (H if 0.05 <= H <= 8 else 1.0)) / H
    V = (V - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]) * k
    o.data.vertices.foreach_set("co", V.astype(np.float32).ravel())
    o.data.update()
    try:
        bpy.ops.file.pack_all()                                           # pictures travel inside the file
    except RuntimeError as e:
        core.log(f"some pictures could not be packed: {str(e)[:100]}")
    s = (hi - lo) * k
    library.save("props", name, coll, label=name, about=f"Imported from {path.name}: {s[0]:.2f} x {s[1]:.2f} x {s[2]:.2f} units.", height=round(float(s[2]), 3), tags=["imported"])
    core.log(f'{name}: {len(V)} points, {s[0]:.2f} x {s[1]:.2f} x {s[2]:.2f} units. In a story: film.prop("{name}", at=(1, 0))')


if __name__ == "__main__":
    main()
