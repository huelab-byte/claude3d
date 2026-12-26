"""Time of day and weather for a whole scene: sun or moon, a cartoon sky, and the haze that sets far things back.

    from studio import light
    L = light.setup("golden", scene, coll)          # morning noon golden dusk night overcast storm dream neon space cave indoor
    L["dir"], L["fill"]                              # where the light comes from, how much help a face needs (0..1)
    light.setup("night", scene, coll, azimuth=-40, sky=dict(moon=False))
    light.refresh()                                  # after loading assets: gives their own copies of the haze the same values

Azimuth: 0 = light from behind the stage (+Y), positive = from the right of the picture, 180 = from behind the camera.
"""
import math

import bpy
import numpy as np

from . import core, materials, render
from .anim import bake
from .core import hex_lin

# el/az     where the light stands          sun, tint, soft   its strength, colour and the softness of its shadows (degrees)
# zenith/mid/horizon/below   the colours of the sky          air = strength of the sky as a lamp
# fog       (cool colour, warm colour towards the light, start, distance, most)
PRESETS = {
    "morning": dict(el=32, az=-128, sun=4.4, tint="#ffdcae", soft=2.0, zenith="#3b8ce0", mid="#8ccaf4", horizon="#fff0d2", below="#a8b890", air=0.95, clouds=0.55, fill=0.40,
                    fog=("#bfe2f7", "#ffe6c2", 9, 75, 0.80)),
    "noon": dict(el=56, az=148, sun=5.0, tint="#fff2dc", soft=1.5, zenith="#2a7fe0", mid="#6fbdf5", horizon="#d8f1ff", below="#a9b99a", air=1.0, clouds=0.50, fill=0.35,
                 fog=("#c3e6fb", "#f3f6ee", 12, 100, 0.75)),
    "golden": dict(el=15, az=-52, sun=5.6, tint="#ffb365", soft=1.6, zenith="#5b8fd0", mid="#f6c79a", horizon="#ffd58a", below="#8a7a5a", air=0.75, clouds=0.60, fill=0.85, cloud_tint="#ffd0a4", cloud_shade="#b98aa6",
                   fog=("#d9b3a6", "#ffc985", 8, 60, 0.82)),
    "dusk": dict(el=9, az=46, sun=3.0, tint="#ff9270", soft=2.5, zenith="#2b3380", mid="#9a64b4", horizon="#ff9f7c", below="#4a3a58", air=0.86, clouds=0.60, stars=0.35, fill=0.90, cloud_tint="#ffa488", cloud_shade="#6c4a98",
                 fog=("#7a62a4", "#ff9f7c", 8, 55, 0.85), exposure=0.15),
    "night": dict(el=40, az=-46, sun=2.0, tint="#a9c6ff", soft=1.5, zenith="#0a1440", mid="#18307a", horizon="#3f66ac", below="#18243e", air=0.74, clouds=0.35, stars=1.0, moon=True, fill=0.95, cloud_tint="#5f7fc0", cloud_shade="#1b2c66",
                  fog=("#2c4a8c", "#5f86cc", 7, 55, 0.86), exposure=0.35),
    "overcast": dict(el=58, az=150, sun=1.7, tint="#f1f5fa", soft=30, zenith="#93a8bd", mid="#b7c7d5", horizon="#dbe4ea", below="#8a938e", air=1.10, clouds=0.95, fill=0.25, cloud_tint="#d9e2e9", cloud_shade="#93a5b6",
                     fog=("#c9d5de", "#dde4e8", 6, 45, 0.86)),
    "storm": dict(el=50, az=-120, sun=1.5, tint="#c3d4ea", soft=22, zenith="#232d3e", mid="#43536a", horizon="#8295a2", below="#3a444a", air=0.70, clouds=1.0, fill=0.55, cloud_tint="#6d7f92", cloud_shade="#1f2938",
                  fog=("#5d7080", "#8295a2", 5, 40, 0.88), exposure=0.1),
    "dream": dict(el=34, az=-126, sun=3.6, tint="#ffd3e2", soft=4, zenith="#7a63e0", mid="#f0a0d8", horizon="#ffe6cc", below="#c79ad0", air=0.95, clouds=0.75, stars=0.30, fill=0.45, cloud_tint="#fff0f6", cloud_shade="#d79ae6",
                  fog=("#e7b6ea", "#ffe0d2", 8, 60, 0.82)),
    "neon": dict(el=36, az=-34, sun=1.5, tint="#8f9bff", soft=4, zenith="#120a38", mid="#34187a", horizon="#a23a9e", below="#1c1236", air=0.55, clouds=0.40, stars=0.45, fill=0.95, cloud_tint="#8a4bb4", cloud_shade="#24125a",
                 fog=("#4a2a8c", "#b04aa8", 7, 60, 0.86), exposure=0.30),
    "space": dict(el=30, az=-58, sun=4.8, tint="#fff3df", soft=0.8, zenith="#050716", mid="#0a0d2a", horizon="#101640", below="#070a1e", air=0.75, clouds=0.0, stars=1.6, nebula=1.0, fill=0.75,
                  fog=("#0d1436", "#1d2a66", 60, 900, 0.25)),
    "cave": dict(el=66, az=18, sun=1.6, tint="#b4e4ff", soft=8, zenith="#0c1c2c", mid="#0f2436", horizon="#163248", below="#0a141e", air=0.55, clouds=0.0, fill=0.95,
                 fog=("#123048", "#1f5a78", 5, 32, 0.88), exposure=0.35),
    "indoor": dict(el=34, az=-70, sun=3.6, tint="#ffe3bd", soft=2.5, zenith="#6aaee8", mid="#a9d6f5", horizon="#fff3df", below="#c9b9a4", air=0.62, clouds=0.45, fill=0.55,
                   fog=("#f2e6d6", "#fff0da", 14, 160, 0.35)),
}


def lin(c):
    return tuple(hex_lin(c)) if isinstance(c, str) else tuple(c)


def sky_world(name, p, d):
    """The world behind and above everything. d: unit vector towards the sun or moon."""
    w = bpy.data.worlds.get(name) or bpy.data.worlds.new(name)
    w.use_nodes = True
    g = core.Graph(w.node_tree)
    v = g.vmath("NORMALIZE", g.coord("Generated"))
    x, y, z = g.sep(v)
    time = g.node("ShaderNodeValue", name="time", label="time").outputs[0]
    col = g.ramp(g.range(z, -0.25, 1.0), [(0.0, lin(p["below"])), (0.185, lin(p["below"])), (0.205, lin(p["horizon"])), (0.30, lin(p["mid"])), (0.62, lin(p["zenith"])), (1.0, lin(p["zenith"]))], "EASE")
    s = g.node("ShaderNodeCombineXYZ", {0: d[0], 1: d[1], 2: d[2]}, name="sun_dir").outputs[0]
    a = g.vmath("DOT_PRODUCT", v, s)
    up = g.range(z, -0.02, 0.05, smooth=True)
    if p.get("nebula"):
        q = g.vmath("ADD", v, g.vmath("SCALE", g.noise(1.3, 3, 0.55, v, color=True), scale=0.9))
        n1, n2, n3 = g.noise(1.6, 6, 0.62, q), g.noise(2.3, 5, 0.6, g.vmath("ADD", q, (3.1, 1.7, 0.4))), g.noise(5.0, 5, 0.65, q)
        k = p["nebula"]
        col = g.mix(g.math("MULTIPLY", g.range(n1, 0.44, 0.78, smooth=True), 0.80 * k), col, lin(p.get("nebula_a", "#5a2ba8")))
        col = g.mix(g.math("MULTIPLY", g.range(n2, 0.50, 0.80, smooth=True), 0.75 * k), col, lin(p.get("nebula_b", "#1486b8")))
        col = g.mix(g.math("MULTIPLY", g.math("MULTIPLY", g.range(n1, 0.52, 0.80, smooth=True), g.range(n3, 0.45, 0.75)), 0.9 * k), col, lin(p.get("nebula_c", "#ff7ab8")))
        up = 1.0
    if p.get("stars"):
        for scale, share, size, seed in ((46, 0.16, 0.105, 0.0), (105, 0.22, 0.16, 7.3)):
            vo = g.node("ShaderNodeTexVoronoi", {"Scale": scale, "Vector": g.vmath("ADD", v, (seed, seed * 0.3, 0))})
            r = g.sep(vo.outputs["Color"])
            big = g.math("ADD", 0.35, g.math("MULTIPLY", r[1], 0.65))
            dot = g.range(vo.outputs["Distance"], g.math("MULTIPLY", big, size), 0.0, smooth=True)
            tw = g.math("ADD", 0.75, g.math("MULTIPLY", 0.25, g.math("SINE", g.math("ADD", g.math("MULTIPLY", time, 3.1), g.math("MULTIPLY", r[2], 40.0)))))
            k = g.math("MULTIPLY", g.math("MULTIPLY", g.math("MULTIPLY", dot, g.math("LESS_THAN", r[0], share)), tw), p["stars"] * 1.5)
            if not isinstance(up, float):
                k = g.math("MULTIPLY", k, g.range(z, 0.04, 0.35, smooth=True))
            col = g.mix(k, col, g.mix(r[1], (1.0, 0.86, 0.72), (0.75, 0.88, 1.0)), "ADD")
    halo = g.math("POWER", g.math("MAXIMUM", a, 0.0), 9.0)
    halo2 = g.math("POWER", g.math("MAXIMUM", a, 0.0), 120.0)
    warm = lin(p.get("halo", p["tint"]))
    if not p.get("moon"):
        col = g.mix(g.math("MULTIPLY", halo, 0.34), col, warm)
        col = g.mix(g.math("MULTIPLY", halo2, 0.75), col, warm, "ADD")
    if p.get("clouds"):
        # thin clouds far up: a noise on a high ceiling, frayed at the edges, a little darker on the side away from the sun (the heaps in front of them are places.puffs)
        cz = g.math("MAXIMUM", g.math("ADD", z, 0.16), 0.02)
        uv = g.comb(g.math("ADD", g.math("DIVIDE", x, cz), g.math("MULTIPLY", time, 0.012)), g.math("DIVIDE", y, cz), 0.0)
        c = p["clouds"]
        n = g.noise(1.15, 8, 0.57, uv, dist=0.35)
        n2 = g.noise(1.15, 4, 0.50, g.vmath("ADD", uv, (d[0] * 0.16, d[1] * 0.16, 0.0)), dist=0.35)
        lo = 0.655 - 0.26 * c
        mask = g.math("MULTIPLY", g.math("POWER", g.range(n, lo - 0.02, lo + 0.17, smooth=True), 0.8), g.range(z, 0.03, 0.16, smooth=True))
        lit = g.range(g.math("SUBTRACT", n, n2), -0.10, 0.07, smooth=True)
        tone = g.mix(lit, lin(p.get("cloud_shade", "#bcd3ea")), lin(p.get("cloud_tint", "#ffffff")))
        tone = g.mix(g.math("MULTIPLY", halo, 0.55), tone, warm)
        col = g.mix(g.math("MULTIPLY", mask, 0.93), col, tone)
    if p.get("moon"):
        md = g.node("ShaderNodeCombineXYZ", {0: p["moon_dir"][0], 1: p["moon_dir"][1], 2: p["moon_dir"][2]}).outputs[0]
        m = g.vmath("DOT_PRODUCT", v, md)
        r0 = math.cos(math.radians(p.get("moon_size", 3.4)))
        disc = g.range(m, r0, r0 + 0.00022, smooth=True)
        spots = g.range(g.noise(9.0, 3, 0.5, v), 0.50, 0.58, 0.0, 1.0, smooth=True)
        col = g.mix(g.math("MULTIPLY", g.math("POWER", g.math("MAXIMUM", m, 0.0), 260.0), 0.55), col, (0.55, 0.70, 1.0), "ADD")
        col = g.mix(disc, col, g.mix(spots, (1.35, 1.35, 1.22), (0.92, 0.96, 1.02)))
    cam = g.node("ShaderNodeLightPath").outputs["Is Camera Ray"]
    bg = g.node("ShaderNodeBackground", {"Color": col, "Strength": g.mixf(cam, p["air"], p.get("shown", 1.0))})
    g.node("ShaderNodeOutputWorld", {0: bg})
    return w


HAZE = {}


def haze(**kw):
    """Set the haze of every material in the file: start, distance, maximum, strength, cool, warm, sun_dir."""
    HAZE.update(kw)
    refresh()


def refresh():
    """Loaded assets carry their own copy of the haze: give all copies the values of this scene."""
    materials.atmosphere()
    for t in bpy.data.node_groups:
        if t.name.split(".")[0] != "Atmosphere":
            continue
        for k, n in (("start", "start"), ("distance", "distance"), ("maximum", "max"), ("strength", "strength")):
            if k in HAZE:
                t.nodes[n].outputs[0].default_value = HAZE[k]
        for k in ("cool", "warm"):
            if k in HAZE:
                t.nodes[k].outputs[0].default_value = (*HAZE[k], 1)
        for i in range(3):
            if "sun_dir" in HAZE:
                t.nodes["sun_dir"].inputs[i].default_value = HAZE["sun_dir"][i]


def tell(p, d, strength=1.0):
    """What dust and smoke have to know about the light: they are pictures on cards and work out themselves how the sun falls on them (materials.smoke)."""
    n = materials.daylight().nodes
    z, m, h, b, tint, cl = (np.array(lin(p.get(k, "#ffffff"))) for k in ("zenith", "mid", "horizon", "below", "tint", "cloud_tint"))
    sun = tint * p["sun"] * strength / math.pi                            # as bright as a white wall in this light
    k = 0.45 * p.get("clouds", 0.0)
    top = p["air"] * ((0.38 * z + 0.34 * m + 0.28 * h) * (1 - k) + 0.75 * cl * k)
    low = b * (sun * max(d[2], 0.0) + top)
    side = 0.55 * p["air"] * (0.35 * m + 0.65 * h) + 0.45 * low
    for name, v in (("dir", d), ("sun", sun), ("top", top), ("side", side), ("low", low)):
        for i in range(3):
            n[name].inputs[i].default_value = float(v[i])


def setup(name="morning", scene=None, coll=None, azimuth=None, strength=1.0, fog=None, sky=None, elevation=None):
    """Light the scene. fog: factor for the distance of the haze (2 = clearer air), or False for none.
    sky: dict that changes values of the preset (zenith, horizon, clouds, stars, moon, tint, sun, air ...)."""
    if name not in PRESETS:
        raise SystemExit(f"Unknown light '{name}'. There is: {', '.join(PRESETS)}")
    sc = scene or bpy.context.scene
    coll = coll or sc.collection
    p = PRESETS[name] | (sky or {})
    az, el = p["az"] if azimuth is None else azimuth, p["el"] if elevation is None else elevation
    d = np.array(render.sun_dir(el, az))
    p["moon_dir"] = p.get("moon_dir") or render.sun_dir(17, -16)            # the painted moon hangs in the picture, its light comes from the side
    old = bpy.data.objects.get("SUN_" + name)
    if old:
        bpy.data.objects.remove(old)
    sun = render.sun("SUN_" + name, coll, el, az, p["sun"] * strength, lin(p["tint"]), p["soft"]) if p["sun"] else None
    sc.world = sky_world("SKY_" + name, p, d)
    cool, warm, start, dist, most = p["fog"]
    k = 1.0 if fog is None or fog is True else float(fog)
    haze(start=start * max(k, 0.2), distance=dist * max(k, 0.2), maximum=0.0 if fog is False or k == 0 else most, strength=1.0, cool=lin(cool), warm=lin(warm), sun_dir=tuple(d))
    tell(p, d, strength)
    sc.view_settings.exposure = p.get("exposure", 0.0)
    return dict(name=name, sun=sun, dir=d, colour=lin(p["tint"]), strength=p["sun"] * strength, fill=p["fill"], exposure=p.get("exposure", 0.0), haze=(lin(cool), dist * k), azimuth=az, elevation=el, world=sc.world)


def animate(world, frames, t):
    """Slow clouds and twinkling stars (t: scene seconds of the frames)."""
    n = world.node_tree.nodes.get("time")
    if n and n.outputs[0].links:
        bake(world.node_tree, 'nodes["time"].outputs[0].default_value', frames, t)
