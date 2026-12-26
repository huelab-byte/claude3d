"""Frostberry: a glowing red berry on a bendy, stretchy stem with frosty leaves.

Controls: move `frostberry_berry` freely; move `frostberry_tip` to bend/stretch the stem
(it is wherever the stem should end), `frostberry_base` is the root in the snow.
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import bpy  # noqa: E402
from studio import core, library, materials, render  # noqa: E402
from studio.sdf import ellipsoid, polygonize  # noqa: E402

NAME = "frostberry"
R = 0.138


def leaf_mesh(L=0.34, W=0.115, spikes=4, n=60, m=15, curl=0.5, fold=0.35):
    t = np.linspace(0, 1, n)
    v = np.linspace(-1, 1, m)
    T, U = np.meshgrid(t, v, indexing="ij")
    env = np.sin(np.pi * np.clip(T, 0, 1) ** 0.85) ** 0.8
    saw = 0.52 + 0.55 * (1 - np.abs(np.sin(np.pi * spikes * T)) ** 0.55)
    w = W * env * (1 - np.abs(U) ** 1.6 * (1 - saw))
    x = U * w
    y = -T * L * np.cos(curl * T * 0.6)
    z = np.abs(U) * w * fold + L * (0.42 * T - curl * T ** 2 * 0.75) + 0.010 * np.sin(np.pi * spikes * T) * np.abs(U)
    V = np.stack([x, y, z], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    q = lambda a, b: (a * m + b).ravel()
    return V.astype(np.float32), np.stack([q(i, j), q(i, j + 1), q(i + 1, j + 1), q(i + 1, j)], -1), np.abs(U).ravel()


def leaf(name, coll, parent, yaw, pitch, scale, loc=(0, 0, 0)):
    V, Q, vein = leaf_mesh()
    o = core.mesh_object(name, V * scale, Q, coll, [materials.leaf()])
    core.set_attr(o.data, "vein", vein)
    sol = o.modifiers.new("Thickness", "SOLIDIFY")
    sol.thickness = 0.006
    o.parent = parent
    o.location = loc
    o.rotation_euler = (np.radians(-pitch), 0, np.radians(yaw))
    return o


def stem_group():
    g = bpy.data.node_groups.new("BendyStem", "GeometryNodeTree")
    for n, t in (("Geometry", "NodeSocketGeometry"), ("Base", "NodeSocketObject"), ("Tip", "NodeSocketObject"), ("Material", "NodeSocketMaterial")):
        g.interface.new_socket(n, in_out="INPUT", socket_type=t)
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    G = core.Graph(g)
    i = G.node("NodeGroupInput")
    a = G.node("GeometryNodeObjectInfo", {"Object": i.outputs["Base"]}, transform_space="RELATIVE").outputs["Location"]
    b = G.node("GeometryNodeObjectInfo", {"Object": i.outputs["Tip"]}, transform_space="RELATIVE").outputs["Location"]
    d = G.vmath("DISTANCE", a, b)
    mid = G.vmath("ADD", a, G.comb(0, 0, G.math("MULTIPLY", d, 0.75)))
    c = G.node("GeometryNodeCurveQuadraticBezier", {"Resolution": 28, "Start": a, "Middle": mid, "End": b})
    thin = G.math("MULTIPLY", 0.0115, G.math("POWER", G.math("DIVIDE", 0.30, G.math("MAXIMUM", d, 0.05)), 0.5))
    f = G.node("GeometryNodeSplineParameter").outputs["Factor"]
    r = G.math("MULTIPLY", thin, G.range(f, 0, 1, 1.35, 0.8))
    prof = G.node("GeometryNodeCurvePrimitiveCircle", {"Resolution": 14, "Radius": 1.0})
    mesh = G.node("GeometryNodeCurveToMesh", {"Curve": c.outputs[0], "Profile Curve": prof.outputs[0], "Scale": r, "Fill Caps": True})
    m = G.node("GeometryNodeSetMaterial", {"Geometry": mesh.outputs[0], "Material": i.outputs["Material"]})
    G.node("NodeGroupOutput", {0: G.node("GeometryNodeSetShadeSmooth", {0: m.outputs[0]}).outputs[0]})
    return g


def build():
    core.reset()
    coll = core.collection("PR_" + NAME)
    base = core.empty(NAME + "_base", coll, (0, 0, 0), 0.05)
    tip = core.empty(NAME + "_tip", coll, (0, 0, 0.30), 0.05)

    s = ellipsoid((0, 0, 0), (1.0, 1.0, 1.03)).join(ellipsoid((0, 0, 0.94), (0.24, 0.24, 0.12)), 0.22)
    s = s.cut(ellipsoid((0, 0, 1.16), (0.17, 0.17, 0.13)), 0.05)
    V, Q = polygonize(s, 0.04)
    berry = core.mesh_object(NAME + "_berry", V, Q, coll, [materials.berry()])
    berry.scale = (R, R, R)
    berry.location = (0, 0, 0.30 + R * 0.86)
    berry.rotation_euler = (0, 0, 0)
    # dried star crown on top (like a rosehip) and a small green cup where the stem joins
    husk = materials.bark("BerryCrown", "#6a2a1c")
    for i in range(6):
        V, Q, vein = leaf_mesh(0.50, 0.125, 1, 24, 7, -0.55, 0.45)
        o = core.mesh_object(f"{NAME}_crown.{i}", V, Q, coll, [husk])
        o.modifiers.new("Thickness", "SOLIDIFY").thickness = 0.03
        o.parent = berry
        o.location = (0, 0, 1.02)
        o.rotation_euler = (np.radians(-6 - 12 * (i % 2)), 0, np.radians(i * 60 + 8))
    for i in range(5):
        V, Q, vein = leaf_mesh(0.60, 0.17, 1, 24, 7, 1.2, 0.2)
        o = core.mesh_object(f"{NAME}_cup.{i}", V, Q, coll, [materials.leaf()])
        core.set_attr(o.data, "vein", vein)
        o.parent = berry
        o.location = (0, 0, -1.02)
        o.rotation_euler = (np.radians(-26), 0, np.radians(i * 72))

    me = bpy.data.meshes.new(NAME + "_stem")
    stem = core.add(bpy.data.objects.new(NAME + "_stem", me), coll)
    m = stem.modifiers.new("Stem", "NODES")
    m.node_group = stem_group()
    core.set_input(m, "Base", base)
    core.set_input(m, "Tip", tip)
    core.set_input(m, "Material", materials.bark("Twig", "#7a5a3a"))
    for i, (yaw, pitch, sc) in enumerate(((35, 8, 1.0), (-70, 4, 0.88), (165, 10, 0.95), (-150, -2, 0.7))):
        leaf(f"{NAME}_leaf.{i}", coll, base, yaw, pitch, sc, (0, 0, 0.02))
    return coll


if __name__ == "__main__":
    args = core.argv()
    build()
    if "--look" in args:
        coll = core.collection("preview")
        render.studio_lights(coll, 0.6)
        out = args[args.index("--out") + 1] if "--out" in args else HERE
        cam = render.camera("cam", coll, (0.55, -1.35, 0.55), (0, 0, 0.27), 62)
        render.stills(out, {"berry": cam}, 520, 48)
    else:
        library.save("props", NAME, bpy.data.collections["PR_" + NAME], label="ফ্রস্টবেরি (Frostberry)",
                     bn="চকচকে লাল বেরি, বোঁটা টানলে লম্বা হয়; সবাই এটাই চায়।",
                     about="Shiny red berry on a stretchy stem; the thing everyone wants.", radius=R, stem=0.30,
                     tags=["berry", "food", "plant"], controls=["berry", "tip", "base"])
