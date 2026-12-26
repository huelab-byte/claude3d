"""Snow effects built with Geometry Nodes: endless snowfall, ballistic bursts, soft powder puffs.

All of them are exact functions of time (no simulation cache), so any frame can be rendered on
its own, on any machine, with correct motion blur.
"""
import bpy
import numpy as np

from . import core, materials


def _group(name, sockets):
    g = bpy.data.node_groups.new(name, "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for n, t, d in sockets:
        s = g.interface.new_socket(n, in_out="INPUT", socket_type=t)
        if d is not None:
            s.default_value = d
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    return g


def _attr(G, name, kind="FLOAT"):
    return G.node("GeometryNodeInputNamedAttribute", {"Name": name}, data_type=kind).outputs[0]


# ---------------------------------------------------------------- snowfall

def snowfall(name, coll, centre=(0, 0, 3.5), size=(18, 18, 8), count=5000, radius=(0.006, 0.018), fall=0.55,
             wind=(0.5, -0.15), seed=1, mat=None):
    """A box of falling flakes that wraps around forever. Animate the object's location to follow a camera."""
    me = bpy.data.meshes.new(name)
    rng = np.random.default_rng(seed)
    me.vertices.add(count)
    core.set_attr(me, "u", rng.random((count, 3)), "FLOAT_VECTOR")
    core.set_attr(me, "speed", rng.uniform(0.65, 1.35, count))
    core.set_attr(me, "phase", rng.random(count) * 6.283)
    core.set_attr(me, "size", rng.uniform(radius[0], radius[1], count) * rng.choice([1, 1, 1, 1.5], count))
    o = core.add(bpy.data.objects.new(name, me), coll)
    o.location = centre
    g = _group(name, [("Box", "NodeSocketVector", size), ("Fall", "NodeSocketFloat", fall),
                      ("Wind", "NodeSocketVector", (*wind, 0.0)), ("Amount", "NodeSocketFloat", 1.0)])
    G = core.Graph(g)
    i = G.node("NodeGroupInput")
    t = G.node("GeometryNodeInputSceneTime").outputs["Seconds"]
    sp, ph = _attr(G, "speed"), _attr(G, "phase")
    box = i.outputs["Box"]
    vel = G.vmath("ADD", i.outputs["Wind"], G.comb(0, 0, G.math("MULTIPLY", i.outputs["Fall"], -1.0)))
    move = G.vmath("DIVIDE", G.vmath("SCALE", vel, scale=G.math("MULTIPLY", t, sp)), box)
    f = G.vmath("FRACTION", G.vmath("ADD", G.vmath("ADD", _attr(G, "u", "FLOAT_VECTOR"), move), (100, 100, 100)))
    p = G.vmath("MULTIPLY", G.vmath("SUBTRACT", f, (0.5, 0.5, 0.5)), box)
    sway = G.math("MULTIPLY", G.math("SINE", G.math("ADD", G.math("MULTIPLY", t, G.math("MULTIPLY", sp, 1.9)), ph)), 0.10)
    sway2 = G.math("MULTIPLY", G.math("COSINE", G.math("ADD", G.math("MULTIPLY", t, 1.3), ph)), 0.08)
    p = G.vmath("ADD", p, G.comb(sway, sway2, 0))
    # shrink to nothing at the walls so wrapping never streaks
    e = G.vmath("ABSOLUTE", G.vmath("SUBTRACT", f, (0.5, 0.5, 0.5)))
    s = G.sep(e)
    edge = G.math("MAXIMUM", G.math("MAXIMUM", s[0], s[1]), s[2])
    r = G.math("MULTIPLY", G.math("MULTIPLY", _attr(G, "size"), G.range(edge, 0.495, 0.44)), i.outputs["Amount"])
    # no snowballs in front of the lens
    cam = G.node("GeometryNodeObjectInfo", {"Object": G.node("GeometryNodeInputActiveCamera").outputs[0]}, transform_space="RELATIVE")
    r = G.math("MULTIPLY", r, G.range(G.vmath("LENGTH", G.vmath("SUBTRACT", p, cam.outputs["Location"])), 1.0, 3.2))
    pts = G.node("GeometryNodeMeshToPoints", {"Mesh": i.outputs[0], "Position": p, "Radius": r})
    m = G.node("GeometryNodeSetMaterial", {"Geometry": pts.outputs[0], "Material": mat or materials.flakes()})
    G.node("NodeGroupOutput", {0: m.outputs[0]})
    mod = o.modifiers.new("Snowfall", "NODES")
    mod.node_group = g
    me.materials.append(mat or materials.flakes())
    o.visible_shadow = False
    return o


# ---------------------------------------------------------------- ballistics shared by bursts and puffs

def _ballistic(G, t0, gravity):
    """position(t) with linear air drag, age (s), 0..1 life."""
    t = G.math("SUBTRACT", G.node("GeometryNodeInputSceneTime").outputs["Seconds"], t0)
    age = G.math("SUBTRACT", t, _attr(G, "delay"))
    a = G.math("MAXIMUM", age, 0.0)
    k = _attr(G, "drag")
    e = G.math("DIVIDE", G.math("SUBTRACT", 1.0, G.math("EXPONENT", G.math("MULTIPLY", G.math("MULTIPLY", k, a), -1.0))), k)
    pull = G.comb(0, 0, G.math("MULTIPLY", gravity, -1.0))
    term = G.vmath("SCALE", pull, scale=G.math("DIVIDE", 1.0, k))
    v = G.vmath("SUBTRACT", _attr(G, "vel", "FLOAT_VECTOR"), term)
    p = G.vmath("ADD", G.vmath("SCALE", v, scale=e), G.vmath("SCALE", term, scale=a))
    pos = G.vmath("ADD", G.node("GeometryNodeInputPosition").outputs[0], p)
    life = G.math("DIVIDE", age, _attr(G, "life"))
    return pos, age, life


def _points_mesh(name, coll, P, V, delay, drag, life, size):
    n = len(P)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    me.vertices.foreach_set("co", np.asarray(P, np.float32).ravel())
    core.set_attr(me, "vel", V, "FLOAT_VECTOR")
    for k, v in (("delay", delay), ("drag", drag), ("life", life), ("size", size)):
        core.set_attr(me, k, np.broadcast_to(np.asarray(v, np.float32), (n,)))
    core.set_attr(me, "rand", np.random.default_rng(n).random(n))
    return core.add(bpy.data.objects.new(name, me), coll)


def burst(name, coll, start, P, V, size, drag=2.0, life=1.6, delay=0.0, gravity=5.0, floor=None, mat=None):
    """Flying snow grains. `start` in seconds; P, V arrays (N,3); size/drag/life/delay scalars or (N,)."""
    o = _points_mesh(name, coll, P, V, delay, drag, life, size)
    g = _group(name, [("Start", "NodeSocketFloat", start), ("Gravity", "NodeSocketFloat", gravity)])
    G = core.Graph(g)
    i = G.node("NodeGroupInput")
    pos, age, life_ = _ballistic(G, i.outputs["Start"], i.outputs["Gravity"])
    if floor is not None:
        s = G.sep(pos)
        pos = G.comb(s[0], s[1], G.math("MAXIMUM", s[2], floor))
    r = G.math("MULTIPLY", _attr(G, "size"), G.math("MULTIPLY", G.range(age, 0.0, 0.03), G.range(life_, 1.0, 0.6)))
    r = G.math("MULTIPLY", r, G.math("GREATER_THAN", age, 0.0))
    pts = G.node("GeometryNodeMeshToPoints", {"Mesh": i.outputs[0], "Position": pos, "Radius": r})
    m = G.node("GeometryNodeSetMaterial", {"Geometry": pts.outputs[0], "Material": mat or materials.flakes()})
    G.node("NodeGroupOutput", {0: m.outputs[0]})
    o.modifiers.new("Burst", "NODES").node_group = g
    o.data.materials.append(mat or materials.flakes())
    return o


def puffs(name, coll, start, P, V, size, grow=2.5, drag=2.5, life=1.2, delay=0.0, gravity=-0.15, alpha=0.5, tint=(0.93, 0.96, 1.0)):
    """Soft powder clouds: camera-facing cards that swell and fade."""
    o = _points_mesh(name, coll, P, V, delay, drag, life, size)
    g = _group(name, [("Start", "NodeSocketFloat", start), ("Gravity", "NodeSocketFloat", gravity), ("Grow", "NodeSocketFloat", grow)])
    G = core.Graph(g)
    i = G.node("NodeGroupInput")
    pos, age, life_ = _ballistic(G, i.outputs["Start"], i.outputs["Gravity"])
    on = G.math("MULTIPLY", G.math("GREATER_THAN", age, 0.0), G.math("LESS_THAN", life_, 1.0))
    grown = G.math("ADD", 1.0, G.math("MULTIPLY", i.outputs["Grow"], G.math("POWER", G.math("MAXIMUM", life_, 0.0001), 0.55)))
    s = G.math("MULTIPLY", G.math("MULTIPLY", _attr(G, "size"), grown), on)
    pts = G.node("GeometryNodeMeshToPoints", {"Mesh": i.outputs[0], "Position": pos, "Radius": 0.01})
    fade = G.math("MULTIPLY", G.range(life_, 0.0, 0.08), G.math("POWER", G.range(life_, 1.0, 0.05), 1.3))
    st = G.node("GeometryNodeStoreNamedAttribute", {"Geometry": pts.outputs[0], "Name": "fade", "Value": fade}, data_type="FLOAT", domain="POINT")
    cam = G.node("GeometryNodeInputActiveCamera")
    ci = G.node("GeometryNodeObjectInfo", {"Object": cam.outputs[0]}, transform_space="ORIGINAL")
    d = G.vmath("SUBTRACT", ci.outputs["Location"], pos)
    rot = G.node("FunctionNodeAlignRotationToVector", {"Vector": d}, axis="Z")
    spin = G.node("FunctionNodeRotateRotation", {0: rot.outputs[0], 1: G.comb(0, 0, G.math("MULTIPLY", _attr(G, "rand"), 6.283))}, rotation_space="LOCAL")
    card = G.node("GeometryNodeMeshCircle", {"Vertices": 12, "Radius": 1.0}, fill_type="NGON")
    uv = G.node("GeometryNodeStoreNamedAttribute", {"Geometry": card.outputs[0], "Name": "card", "Value": G.node("GeometryNodeInputPosition").outputs[0]},
                data_type="FLOAT_VECTOR", domain="POINT")
    ins = G.node("GeometryNodeInstanceOnPoints", {"Points": st.outputs[0], "Instance": uv.outputs[0], "Rotation": spin.outputs[0], "Scale": s})
    mat = _puff_material(name + "_mat", alpha, tint)
    m = G.node("GeometryNodeSetMaterial", {"Geometry": ins.outputs[0], "Material": mat})
    G.node("NodeGroupOutput", {0: m.outputs[0]})
    o.modifiers.new("Puffs", "NODES").node_group = g
    o.data.materials.append(mat)
    o.visible_shadow = False
    o.visible_diffuse = False
    o.visible_glossy = False
    return o


def _puff_material(name, alpha, tint):
    m, g = core.material(name)
    if g is None:
        return m
    p = g.attr("card", "Vector")
    r = g.vmath("LENGTH", p)
    fade = g.attr("fade", "Fac", "INSTANCER")
    rnd = g.node("ShaderNodeObjectInfo").outputs["Random"]
    n = g.noise(1.6, 4, 0.62, g.vmath("ADD", p, g.comb(g.math("MULTIPLY", rnd, 40.0), g.math("MULTIPLY", rnd, 17.0), 0)))
    a = g.math("MULTIPLY", g.range(r, 1.0, 0.05, smooth=True), g.range(n, 0.30, 0.72))
    a = g.math("MULTIPLY", g.math("MULTIPLY", a, fade), alpha, clamp=True)
    d = g.node("ShaderNodeBsdfDiffuse", {"Color": tint})
    tr = g.node("ShaderNodeBsdfTranslucent", {"Color": tint})
    em = g.node("ShaderNodeEmission", {"Color": tint, "Strength": 0.30})
    lit = g.node("ShaderNodeAddShader", {0: g.mixs(0.5, d, tr), 1: em})
    g.out(g.mixs(a, g.node("ShaderNodeBsdfTransparent"), lit))
    return m


def cone_burst(rng, n, origin, direction, speed, spread, jitter=0.05):
    """Random directions in a cone. Returns P, V."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    a = np.cross(d, [0, 0, 1.0])
    a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-3 else np.array([1.0, 0, 0])
    b = np.cross(d, a)
    r = np.sqrt(rng.random(n)) * np.tan(np.radians(spread))
    th = rng.random(n) * 6.283
    v = d + (r * np.cos(th))[:, None] * a + (r * np.sin(th))[:, None] * b
    v /= np.linalg.norm(v, axis=1)[:, None]
    s = rng.uniform(speed[0], speed[1], n) * (1 - 0.35 * r / max(r.max(), 1e-6))
    return np.asarray(origin, float) + rng.normal(0, jitter, (n, 3)), v * s[:, None]


def twinkle(name, coll, size=0.2, colour=(1.0, 0.93, 0.8), strength=5.0):
    """Camera-facing star glint. Animate its scale; aim it with a Track To constraint or move()."""
    m, g = core.material(name + "_mat")
    if g:
        p = g.sep(g.coord("Object"))
        r = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", p[0], p[0]), g.math("MULTIPLY", p[1], p[1])))

        def spike(u, v, reach, width):
            """A long needle of light along u, thinning to nothing at its tip."""
            k = g.math("MAXIMUM", g.math("SUBTRACT", 1.0, g.math("DIVIDE", g.math("ABSOLUTE", u), reach)), 0.0)
            w = g.math("ADD", g.math("MULTIPLY", g.math("MULTIPLY", k, k), width), 0.0001)
            return g.math("MULTIPLY", g.range(g.math("DIVIDE", g.math("ABSOLUTE", v), w), 1.0, 0.0, smooth=True), g.range(k, 0.0, 0.25))

        d1 = g.math("MULTIPLY", g.math("ADD", p[0], p[1]), 0.7071)
        d2 = g.math("MULTIPLY", g.math("SUBTRACT", p[0], p[1]), 0.7071)
        rays = g.math("MAXIMUM", spike(p[0], p[1], 1.0, 0.022), spike(p[1], p[0], 1.0, 0.022))
        rays = g.math("MAXIMUM", rays, g.math("MAXIMUM", spike(d1, d2, 0.40, 0.024), spike(d2, d1, 0.40, 0.024)))
        glow = g.math("MULTIPLY", g.math("POWER", g.range(r, 0.55, 0.0), 3.5), 0.16)
        a = g.math("ADD", g.math("ADD", rays, glow), g.math("POWER", g.range(r, 0.055, 0.0), 1.2), clamp=True)
        g.out(g.mixs(a, g.node("ShaderNodeBsdfTransparent"), g.node("ShaderNodeEmission", {"Color": colour, "Strength": strength})))
    V = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
    o = core.mesh_object(name, V, np.array([[0, 1, 2, 3]]), coll, [m])
    o.scale = (size,) * 3
    for k in ("visible_shadow", "visible_diffuse", "visible_glossy"):
        setattr(o, k, False)
    return o


def footprints(ground, prints, length=0.30, width=0.20, depth=0.04, rim=0.25):
    """Press prints into a snow mesh. prints: (x, y, yaw degrees, moment in scene seconds)."""
    me = ground.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    dz, when = np.zeros(n, np.float32), np.full(n, 1e6, np.float32)
    for x, y, yaw, t in prints:
        near = np.nonzero((np.abs(co[:, 0] - x) < length * 1.3) & (np.abs(co[:, 1] - y) < length * 1.3))[0]
        if not len(near):
            continue
        a = np.radians(yaw)
        d = co[near, :2] - [x, y]
        u, v = d[:, 0] * np.cos(a) + d[:, 1] * np.sin(a), -d[:, 0] * np.sin(a) + d[:, 1] * np.cos(a)
        r = np.sqrt((u / (width / 2)) ** 2 + (v / (length / 2)) ** 2)
        dent = np.where(r < 1.0, -1.0, 0.0) * np.clip((1.12 - r) / 0.30, 0, 1) + rim * np.exp(-((r - 1.22) / 0.17) ** 2)
        k = np.abs(dent) > np.abs(dz[near] / depth) - 1e-6
        dz[near[k]] = dent[k] * depth
        when[near[k]] = np.minimum(when[near[k]], t)
    core.set_attr(me, "print_dz", dz)
    core.set_attr(me, "print_t", when)
    g = _group("Footprints", [])
    G = core.Graph(g)
    i = G.node("NodeGroupInput")
    t = G.node("GeometryNodeInputSceneTime").outputs["Seconds"]
    k = G.range(G.math("SUBTRACT", t, _attr(G, "print_t")), -0.02, 0.05)
    sp = G.node("GeometryNodeSetPosition", {"Geometry": i.outputs[0], "Offset": G.comb(0, 0, G.math("MULTIPLY", k, _attr(G, "print_dz")))})
    G.node("NodeGroupOutput", {0: sp.outputs[0]})
    ground.modifiers.new("Footprints", "NODES").node_group = g
