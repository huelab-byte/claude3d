"""A quick sheet of pictures of a freshly built character: whole body, face, side and back (seconds, not minutes).

    from studio.turntable import look
    look(f, "work/rafi.png")                 # f: a Figure

The character stands the way it stands in a film (relaxed, looking at us, in a mood), in a portrait studio: a big soft light from the front left,
a cool fill, warm and cool light from behind and a curved paper background. Plastic, stiff or badly combed characters show it here at once.
"""
import pathlib

import bpy
import numpy as np
from mathutils import Vector

from . import core, render


def studio(coll, size=1.0, paper=((0.42, 0.355, 0.295), (0.165, 0.190, 0.225)), power=1.28):
    """The portrait studio: lights and a paper roll that runs up behind the character. paper: colour near the feet, colour at the top."""
    w = bpy.data.worlds.get("Portrait") or bpy.data.worlds.new("Portrait")
    w.use_nodes = True
    g = core.Graph(w.node_tree)
    up = g.sep(g.node("ShaderNodeTexCoord").outputs["Generated"])[2]
    g.node("ShaderNodeOutputWorld", {0: g.node("ShaderNodeBackground", {"Color": g.mix(g.range(up, -0.2, 0.8, smooth=True), (0.30, 0.27, 0.26), (0.42, 0.50, 0.62)), "Strength": 0.42 * power})})
    bpy.context.scene.world = w
    s = size
    P = lambda x, y, z: (x * s, y * s, z * s)
    a = lambda n, at, to, sz, e, c: render.area(n, coll, P(*at), P(*to), sz * s, e * s * s * power, c)
    a("portrait_key", (-1.7, -2.5, 2.2), (0, 0, 0.62), 1.25, 88, (1.0, 0.93, 0.84))
    a("portrait_fill", (2.4, -2.3, 1.1), (0, 0, 0.55), 2.2, 24, (0.74, 0.86, 1.0))
    a("portrait_sun", (1.55, 2.0, 2.15), (0, 0, 0.70), 0.62, 118, (1.0, 0.78, 0.52))
    a("portrait_rim", (-1.9, 1.7, 1.5), (0, 0, 0.62), 0.80, 58, (0.60, 0.78, 1.0))
    # paper: a round floor that bends up into a wall on all sides, so there is paper behind the character from wherever one looks
    t = np.linspace(0, 1, 30)
    r = np.concatenate([[0.00002, 1.5], 3.4 + 2.6 * np.sin(t * np.pi / 2), [6.0]])
    z = np.concatenate([[0.0, 0.0], 2.6 * (1 - np.cos(t * np.pi / 2)), [11.0]])
    q = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    V = np.stack([np.outer(r, np.sin(q)), -np.outer(r, np.cos(q)), np.repeat(z[:, None], 72, 1)], -1).reshape(-1, 3).astype(np.float32) * s
    i, j = np.meshgrid(np.arange(len(r) - 1), np.arange(72), indexing="ij")
    k = (j + 1) % 72
    o = core.mesh_object("portrait_paper", V, np.stack([i * 72 + j, i * 72 + k, (i + 1) * 72 + k, (i + 1) * 72 + j], -1).reshape(-1, 4).astype(np.int32), coll, [_paper(paper, s)])
    o.data.shade_smooth()
    return w


def _paper(paper, s):
    m = bpy.data.materials.get("PortraitPaper") or bpy.data.materials.new("PortraitPaper")
    m.use_nodes = True
    g = core.Graph(m.node_tree)
    q = g.sep(g.node("ShaderNodeNewGeometry").outputs["Position"])
    r = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", q[0], q[0]), g.math("MULTIPLY", q[1], q[1])))
    k = g.range(g.math("ADD", q[2], g.math("MULTIPLY", r, 0.16)), 0.25 * s, 2.9 * s, smooth=True)
    g.out(g.node("ShaderNodeBsdfPrincipled", {"Base Color": g.mix(k, *paper), "Roughness": 0.85, "Specular IOR Level": 0.15}))
    return m


def stand(actor, mood="happy", seed=3, look=(0.5, -6.0, 0.95), t=1.6):
    """The character at ease, as the films show it: arms down, weight on its feet, a mood in the face. Baked on picture 1."""
    from . import moves
    p = moves.Performer(actor, np.arange(0, 3.2, 1 / 24), seed=seed)
    top = actor.info.get("top", actor.info.get("height", 1.0))
    p.feel(0, mood)
    p.begin()
    p.look(0, tuple(np.array(look) * top))
    p.compose()
    p.bake(np.array([1]), p.at(t))


def look(f, out, views=("full", "face", "side", "back"), size=(620, 820), quality="fast", samples=32, face=None, pose=None, mood="happy", fstop=None):
    from .actor import Actor
    info = dict(name=f.name) | f.info()
    a = Actor(f.coll, info)
    if pose is None and face is None:
        stand(a, mood)
    else:                                                                 # a pose of one's own, bone by bone
        a.bake([1], pose or {}, dict(lids=1.05, smile=0.55, brow=0.25, look=(4, 2)) | (face or {}))
    sc = bpy.context.scene
    sc.frame_set(1)
    c = core.collection("lookdev")
    H, top = info["height"], info["top"]
    studio(c, top)
    d = lambda yaw, up=0.10: np.array([np.sin(np.radians(yaw)), -np.cos(np.radians(yaw)), up]) / np.linalg.norm([1, up])
    # what is really there, hair, antennae and wings included, where it stands or hovers now
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    box = np.array([(o.matrix_world @ Vector(q))[:] for o in f.coll.all_objects if o.type in ("MESH", "CURVES") and not o.hide_render for q in o.evaluated_get(dg).bound_box])
    lo, hi = box.min(0), box.max(0)
    lo[2] = min(lo[2], 0.0)
    mid = (lo + hi) / 2
    mid[1] = 0

    def tall(way):
        """How high the picture has to be, seen from there."""
        side = np.array([-way[1], way[0], 0]) / np.hypot(way[0], way[1])
        wide = 2 * np.abs((box - mid) @ side).max()
        return max((hi[2] - lo[2]) * 1.10, wide * 1.08 * size[1] / size[0])
    lens = 85
    dist = lambda h: h * lens / 36 * (1.0 if size[1] >= size[0] else size[0] / size[1])
    b = f.arm.pose.bones.get("head")
    e = np.array((f.arm.matrix_world @ b.matrix @ b.bone.matrix_local.inverted() @ Vector(info["eyes"]))[:] if b else info["eyes"])
    head = np.array([0, e[1] * 0.3, e[2] - 0.06 * info["unit"]])
    near = info["unit"] * 1.5
    b = f.arm.pose.bones.get("hand.L")
    palm = np.array(b.tail if b else mid)
    sets = {"full": (mid, d(18, 0.06), dist(tall(d(18)))), "side": (mid, d(82), dist(tall(d(82)))), "back": (mid, d(160), dist(tall(d(160)))), "front": (mid, d(0), dist(tall(d(0)))),
            "face": (head, d(18, 0.05), dist(near)), "straight": (head, d(0, 0.02), dist(near)), "profile": (head, d(75, 0.05), dist(near)), "nape": (head, d(155, 0.15), dist(info["unit"] * 1.6)),
            "eye": (np.array([e[0], e[1], e[2]]), d(12, 0.04), dist(info["unit"] * 0.55)), "hand": (palm, d(35, 0.12), dist(info["unit"] * 0.75)), "bust": (np.array([0, 0, e[2] - 0.45 * info["unit"]]), d(18, 0.05), dist(info["unit"] * 2.5))}
    render.setup(sc, *size, samples, blur=False, noise=0.05, quality=quality)
    sc.render.image_settings.file_format = "PNG"
    files = []
    out = pathlib.Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    for v in views:
        p, dr, r = sets[v]
        near = min(r, 4.6 * top)                                          # stay inside the paper: a wider lens instead of standing outside
        sc.camera = render.camera("look_" + v, c, p + dr * near, p, lens * near / r, fstop, e if fstop else None)
        sc.render.filepath = str(out.with_name(f"{out.stem}_{v}.png"))
        bpy.ops.render.render(write_still=True)
        files.append(sc.render.filepath)
    join(files, out)
    return out


def join(files, out):
    """Put pictures side by side (plain numpy, so it also works inside Blender)."""
    ims = []
    for f in files:
        im = bpy.data.images.load(f, check_existing=False)
        a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
        im.pixels.foreach_get(a)
        ims.append(a.reshape(im.size[1], im.size[0], 4))
        bpy.data.images.remove(im)
    A = np.concatenate(ims, 1)
    o = bpy.data.images.new("sheet", A.shape[1], A.shape[0])
    o.pixels.foreach_set(A.ravel())
    o.filepath_raw, o.file_format = str(out), "PNG"
    o.save()
    for f in files:
        pathlib.Path(f).unlink()
