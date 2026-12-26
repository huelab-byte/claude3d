"""Take something out of a set (a tree, a rock, a block of ice) and keep it as a prop of its own.

    studio pick frost_valley pineat.0 pine_tree
    studio pick frost_valley                       shows what there is to pick

The set itself does not change. In a film: film.place("pine_tree", 3, 2, size=1.2, turn=40)
"""
import json
import pathlib
import re
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from studio import core, library  # noqa: E402


def waterline(me, P):
    """How deep a rock or a block of ice has to sit in the snow so that none of its pieces hangs in the air."""
    E = np.array([e.vertices[:] for e in me.edges])
    piece = np.arange(len(P))
    while True:  # give every connected piece the number of its first vertex
        low, new = np.minimum(piece[E[:, 0]], piece[E[:, 1]]), piece.copy()
        np.minimum.at(new, E[:, 0], low)
        np.minimum.at(new, E[:, 1], low)
        if (new == piece).all():
            break
        piece = new
    under = np.array([(piece[f.vertices[0]], max(P[v, 2] for v in f.vertices)) for f in me.polygons if f.normal.z < -0.6])
    bottom, height = P[:, 2].min(), np.ptp(P[:, 2])
    level = [bottom]
    for i in np.unique(piece):
        z = P[piece == i, 2]
        if len(z) < 0.03 * len(P) or z.min() > bottom + 0.4 * height:
            continue
        u = under[(under[:, 0] == i) & (under[:, 1] < z.min() + 0.3 * np.ptp(z)), 1]
        level.append(np.percentile(u, 90) if len(u) else z.min())
    return min(max(level) + 0.02 * height, bottom + 0.35 * height)


def main():
    a = core.argv()
    place = a[0]
    core.reset()
    coll, info = library.load(place)
    bpy.context.view_layer.update()
    short = {o.name[len(place) + 1:]: o for o in coll.all_objects if o.parent is None and o.type in {"MESH", "CURVES"}}
    if len(a) < 3:
        core.log("you can pick: " + ", ".join(sorted(short)))
        return
    what, name = a[1], a[2]
    if what not in short:
        raise SystemExit(f"{place} has no '{what}'. It has: {', '.join(sorted(short))}")
    o = short[what]
    out = core.collection("PR_" + name)
    keep = [o, *o.children_recursive]
    o.matrix_world = Matrix.Identity(4)
    if o.data.users > 1:
        o.data = o.data.copy()
    P = np.array([v.co for v in o.data.vertices])
    c = Vector(((P[:, 0].min() + P[:, 0].max()) / 2, (P[:, 1].min() + P[:, 1].max()) / 2, 0.0))
    if abs(c.x) + abs(c.y) > 0.5:  # modelled where it stands in the set: bring it to the middle of the stage
        c.z = float(waterline(o.data, P))
        o.data.transform(Matrix.Translation(-c))
        for k in o.children:
            k.matrix_local = Matrix.Translation(-c) @ k.matrix_local
    for k in keep:
        for x in list(k.users_collection):
            x.objects.unlink(k)
        out.objects.link(k)
        tail = "" if k is o else "_" + re.sub(r"\.\d+", "", k.name.rsplit("_", 1)[-1])
        k.name = name + (tail or "_main")
        k.data.name = k.name
    for x in list(coll.all_objects):
        bpy.data.objects.remove(x)
    bpy.data.collections.remove(coll)
    bpy.context.scene.world = None
    P = np.array([v.co for v in o.data.vertices])
    size = P.max(0) - P.min(0)
    old = library.LIB / "props" / name / "asset.json"
    bn = json.loads(old.read_text(encoding="utf-8")).get("bn") if old.exists() else None
    library.save("props", name, out, about=f"Picked from {place}: {what}. {size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} units.", height=round(float(size[2]), 2), tags=["scenery"],
                 bn=bn or f"{place} থেকে নেওয়া ({what})।")


main()
