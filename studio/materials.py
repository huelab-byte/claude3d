"""Shader library. Every function returns a material, created once per file."""
import bpy

from .core import Graph, hex_lin, material


# ---------------------------------------------------------------- atmosphere (cheap aerial haze)

def atmosphere():
    """Shared node group that fades distant scenery into the air. Tune with set_atmosphere()."""
    t = bpy.data.node_groups.get("Atmosphere")
    if t:
        return t
    t = bpy.data.node_groups.new("Atmosphere", "ShaderNodeTree")
    t.interface.new_socket("Shader", in_out="INPUT", socket_type="NodeSocketShader")
    t.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    g = Graph(t)
    i = g.node("NodeGroupInput")
    val = lambda name, v: _value(g, name, v)
    start, dist, top, strength = val("start", 14.0), val("distance", 120.0), val("max", 0.9), val("strength", 1.0)
    cool = g.node("ShaderNodeRGB", label="cool", name="cool")
    warm = g.node("ShaderNodeRGB", label="warm", name="warm")
    cool.outputs[0].default_value = (0.42, 0.62, 0.86, 1)
    warm.outputs[0].default_value = (1.0, 0.70, 0.45, 1)
    sun = g.node("ShaderNodeCombineXYZ", {0: 0.3, 1: 0.9, 2: 0.3}, name="sun_dir")
    inc = g.node("ShaderNodeNewGeometry").outputs["Incoming"]
    facing = g.vmath("DOT_PRODUCT", g.vmath("SCALE", inc, scale=-1.0), sun.outputs[0])
    col = g.mix(g.range(facing, 0.35, 1.0, smooth=True), cool.outputs[0], warm.outputs[0])
    d = g.node("ShaderNodeCameraData").outputs["View Distance"]
    e = g.math("DIVIDE", g.math("MAXIMUM", g.math("SUBTRACT", d, start), 0.0), dist)
    f = g.math("SUBTRACT", 1.0, g.math("EXPONENT", g.math("MULTIPLY", e, -1.0)))
    f = g.math("MULTIPLY", g.math("MINIMUM", f, top), g.node("ShaderNodeLightPath").outputs["Is Camera Ray"])
    em = g.node("ShaderNodeEmission", {"Color": col, "Strength": strength})
    g.node("NodeGroupOutput", {0: g.mixs(f, i.outputs[0], em)})
    return t


def _value(g, name, v):
    n = g.node("ShaderNodeValue", name=name, label=name)
    n.outputs[0].default_value = v
    return n.outputs[0]


def set_atmosphere(sun_dir, start=14.0, distance=120.0, maximum=0.9, strength=1.0, cool=None, warm=None):
    n = atmosphere().nodes
    for k, v in (("start", start), ("distance", distance), ("max", maximum), ("strength", strength)):
        n[k].outputs[0].default_value = v
    for i in range(3):
        n["sun_dir"].inputs[i].default_value = sun_dir[i]
    if cool:
        n["cool"].outputs[0].default_value = (*cool, 1)
    if warm:
        n["warm"].outputs[0].default_value = (*warm, 1)


def _air(g, shader):
    return g.node("ShaderNodeGroup", {0: shader}, node_tree=atmosphere()).outputs[0]


# ---------------------------------------------------------------- characters

def fur(name="Fur", rough=0.34, radial=0.42, coat=0.0, root_dark=0.55, vary=0.22):
    m, g = material(name)
    if g is None:
        return m
    info = g.node("ShaderNodeHairInfo")
    along = info.outputs["Intercept"]
    base = g.mix(g.range(along, 0.35, 1.0, smooth=True), g.attr("fur"), g.attr("tip"))
    shade = g.range(along, 0.0, 0.55, root_dark, 1.0, smooth=True)
    rnd = g.range(info.outputs["Random"], 0, 1, 1 - vary, 1 + vary)
    k = g.math("MULTIPLY", shade, rnd)
    col = g.vmath("MINIMUM", g.vmath("SCALE", base, scale=k), (0.93, 0.93, 0.93))
    b = g.node("ShaderNodeBsdfHairPrincipled",
               {"Color": col, "Roughness": rough, "Radial Roughness": radial, "Coat": coat, "Random Roughness": 0.2},
               model="CHIANG", parametrization="COLOR")
    g.out(b)
    return m


def skin(name="Skin", rough=0.55, sss=0.25, scale=0.03):
    """Skin under fur; colour comes from the mesh attribute 'skin'."""
    m, g = material(name)
    if g is None:
        return m
    n = g.noise(60, 3, 0.6, g.coord("Object"))
    b = g.node("ShaderNodeBsdfPrincipled", {
        "Base Color": g.attr("skin"), "Roughness": rough, "Subsurface Weight": sss, "Subsurface Scale": scale,
        "Subsurface Radius": (1.0, 0.45, 0.3), "Normal": g.bump(n, 0.15, 0.004)})
    g.out(b)
    return m


def mouth_inside(m, colour="#6d1520"):
    """The back of the skin is the inside of the mouth: a mouth that is wide open shows it behind its corners."""
    nt = m.node_tree
    b = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if b is None or "mouth inside" in nt.nodes:
        return m
    s, mix, geo = b.inputs["Base Color"], nt.nodes.new("ShaderNodeMix"), nt.nodes.new("ShaderNodeNewGeometry")
    mix.name, mix.data_type = "mouth inside", "RGBA"
    if s.links:
        nt.links.new(s.links[0].from_socket, mix.inputs[6])
    else:
        mix.inputs[6].default_value = s.default_value
    mix.inputs[7].default_value = (*hex_lin(colour)[:3], 1.0)
    nt.links.new(geo.outputs["Backfacing"], mix.inputs[0])
    nt.links.new(mix.outputs[2], s)
    return m


def wet(name, colour, rough=0.18, sss=0.35, scale=0.02, bump=0.12, bump_scale=70, coat=0.6):
    """Noses, tongues, gums."""
    m, g = material(name)
    if g is None:
        return m
    n = g.node("ShaderNodeTexVoronoi", {"Scale": bump_scale, "Vector": g.coord("Object")}).outputs[0]
    b = g.node("ShaderNodeBsdfPrincipled", {
        "Base Color": colour, "Roughness": rough, "Subsurface Weight": sss, "Subsurface Scale": scale,
        "Coat Weight": coat, "Coat Roughness": 0.08, "Normal": g.bump(n, bump, 0.004)})
    g.out(b)
    return m


def ivory(name="Ivory", colour="#efe2c4", dark="#a98a5c", rough=0.28, streaks=True, sss=0.3, scale=0.05):
    m, g = material(name)
    if g is None:
        return m
    c, d = hex_lin(colour), hex_lin(dark)
    if streaks:
        a = g.attr("along", "Fac")
        ring = g.noise(1.0, 3, 0.6, g.comb(g.math("MULTIPLY", a, 46.0), 0, 0))
        crack = g.noise(7, 4, 0.7, g.coord("Object"))
        f = g.math("MULTIPLY", g.range(ring, 0.42, 0.68), g.range(crack, 0.4, 0.75))
        f = g.math("MAXIMUM", g.math("MULTIPLY", f, 0.7), g.range(a, 0.45, 0.0, 0, 0.75, smooth=True))
        col = g.mix(f, c, d)
        nrm = g.bump(ring, 0.18, 0.02)
    else:
        col, nrm = c, None
    b = g.node("ShaderNodeBsdfPrincipled", {
        "Base Color": col, "Roughness": rough, "Subsurface Weight": sss, "Subsurface Scale": scale,
        "Subsurface Radius": (1, 0.7, 0.4), "Coat Weight": 0.35, "Coat Roughness": 0.15})
    if nrm:
        g.set(b, "Normal", nrm)
    g.out(b)
    return m


def eye(name, iris="#1f9aa8", inner="#7fe6d8", iris_r=0.56, sclera="#f4f1ea"):
    """Eyeball. The pupil size is read from the object's 'pupil' property (0.2 small .. 0.8 huge)."""
    m, g = material(name)
    if g is None:
        return m
    p = g.sep(g.coord("Object"))
    r = g.math("SQRT", g.math("ADD", g.math("POWER", p[0], 2.0), g.math("POWER", p[2], 2.0)))
    front = g.math("LESS_THAN", p[1], 0.0)
    ang = g.math("ARCTAN2", p[2], p[0])
    ring = g.comb(g.math("MULTIPLY", g.math("COSINE", ang), 5.0), g.math("MULTIPLY", g.math("SINE", ang), 5.0),
                  g.math("MULTIPLY", r, 1.2))
    streak = g.noise(2.2, 4, 0.65, ring)
    pupil = g.attr("pupil", "Fac", "OBJECT")
    pr = g.math("MULTIPLY", pupil, iris_r)
    u = g.range(r, pr, iris_r)  # 0 at the pupil edge, 1 at the rim
    body = g.mix(g.math("ADD", g.math("MULTIPLY", u, 0.75), g.math("MULTIPLY", g.math("SUBTRACT", streak, 0.5), 0.9)),
                 hex_lin(inner), hex_lin(iris))
    low = g.range(p[2], 0.40, -0.5, 0.42, 1.45)  # light pools in the lower half, as in painted eyes
    body = g.vmath("SCALE", body, scale=low)
    body = g.mix(g.range(r, iris_r * 0.80, iris_r * 0.98, smooth=True), body, (0.006, 0.02, 0.025))
    body = g.mix(g.range(r, g.math("ADD", pr, 0.012), g.math("SUBTRACT", pr, 0.012), smooth=True), body, (0.002, 0.002, 0.003))
    white = g.mix(g.range(r, 0.55, 1.0), hex_lin(sclera), hex_lin("#e6c9bd"))
    k = g.math("MULTIPLY", g.range(r, iris_r + 0.012, iris_r - 0.012, smooth=True), front)
    b = g.node("ShaderNodeBsdfPrincipled", {
        "Base Color": g.mix(k, white, body), "Roughness": 0.35, "Specular IOR Level": 0.2,
        "Subsurface Weight": g.math("SUBTRACT", 0.25, g.math("MULTIPLY", k, 0.25)), "Subsurface Scale": 0.06,
        "Emission Color": body, "Emission Strength": g.math("MULTIPLY", k, 0.06)})
    g.out(b)
    return m


def cornea(name="Cornea"):
    """Clear wet shell: adds reflections without blocking light."""
    m, g = material(name)
    if g is None:
        return m
    f = g.node("ShaderNodeFresnel", {"IOR": 1.42}).outputs[0]
    gl = g.node("ShaderNodeBsdfGlossy", {"Roughness": 0.015, "Color": (1, 1, 1)}) if hasattr(
        bpy.types, "ShaderNodeBsdfGlossy") else g.node("ShaderNodeBsdfAnisotropic", {"Roughness": 0.015})
    g.out(g.mixs(g.math("MULTIPLY", f, 1.25, clamp=True), g.node("ShaderNodeBsdfTransparent"), gl))
    return m


def human_skin(name="HumanSkin", u=0.36, rough=0.50):
    """Bare skin (people, elephants, frogs): colour from the mesh attribute 'skin', light glowing softly through it."""
    m, g = material(name)
    if g is None:
        return m
    p = g.coord("Object")
    fine = g.noise(150 / u * 0.36, 3, 0.6, p)
    big = g.noise(9 / u * 0.36, 3, 0.6, p)
    col = g.vmath("SCALE", g.attr("skin"), scale=g.range(big, 0.3, 0.7, 0.95, 1.05))
    b = g.node("ShaderNodeBsdfPrincipled", {
        "Base Color": col, "Roughness": g.range(big, 0.3, 0.7, rough - 0.05, rough + 0.06), "Specular IOR Level": 0.42,
        "Subsurface Weight": 0.40, "Subsurface Scale": 0.055 * u, "Subsurface Radius": (1.0, 0.36, 0.20),
        "Coat Weight": 0.06, "Coat Roughness": 0.35, "Normal": g.bump(fine, 0.10, 0.004)})
    g.out(b)
    return m


def painted(name="Painted", rough=0.45, coat=0.0, bump=0.0, scale=60, sss=0.0, metal=0.0):
    """Anything whose colour is painted on the mesh (attribute 'skin'): shoes, toys, beaks, hats."""
    m, g = material(name)
    if g is None:
        return m
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": g.attr("skin"), "Roughness": rough, "Coat Weight": coat, "Coat Roughness": 0.12,
                                            "Subsurface Weight": sss, "Subsurface Scale": 0.02, "Metallic": metal})
    if bump:
        g.set(b, "Normal", g.bump(g.noise(scale, 3, 0.6, g.coord("Object")), bump, 0.004))
    g.out(b)
    return m


def cloth(name, colour, colour2=None, pattern="plain", period=0.09, share=0.5, trim=None, rough=0.78, sheen=0.30, weave=1.0, u=0.36, nap=False):
    """Woven fabric. The pattern lives in cloth space (attribute 'cloth': across, round, along the garment part; 'girth': its radius),
    so stripes stay on the shirt when the body bends. pattern: plain, stripes, pinstripes, checks, gamcha, dots, flowers, chevron.
    nap: the same colours for the short fibres that stand on this cloth ("nap") or the wool of a collar ("wool", wardrobe.nap); they carry the same attributes."""
    m, g = material(name + (f"_{nap}" if nap else ""))
    if g is None:
        return m
    to = lambda h: hex_lin(h) if isinstance(h, str) else tuple(float(x) for x in h)
    c1 = to(colour)
    c2 = to(colour2) if colour2 is not None else tuple(min(1.0, x * 1.9 + 0.05) for x in c1)
    seam = g.attr("seam", "Fac")                                                      # below 0 trunk, above 0 sleeve or leg
    on = g.range(seam, -0.0004, 0.0004)
    q = g.sep(g.node("ShaderNodeMix", {0: on, 4: g.attr("cloth", "Vector"), 5: g.attr("cloth2", "Vector")}, data_type="VECTOR").outputs[1])
    R = g.mixf(on, g.attr("girth", "Fac"), g.attr("girth2", "Fac"))
    ang = g.math("DIVIDE", g.math("ARCTAN2", q[0], g.math("MULTIPLY", q[1], -1.0)), 6.28318)
    rep = g.math("MAXIMUM", g.math("ROUND", g.math("DIVIDE", g.math("MULTIPLY", R, 6.28318), period)), 1.0)
    a, z = g.math("MULTIPLY", ang, rep), g.math("DIVIDE", q[2], period)              # both count pattern repeats
    fr = lambda x: g.math("FRACT", g.math("ADD", x, 200.0))
    line = lambda x, w, s=0.02: g.range(g.math("ABSOLUTE", g.math("SUBTRACT", fr(x), 0.5)), w / 2 + s, w / 2 - s)
    col = g.vmath("SCALE", c1, scale=1.0)
    if pattern == "stripes":
        col = g.mix(line(z, share), c1, c2)
    elif pattern == "pinstripes":
        col = g.mix(line(a, share * 0.5), c1, c2)
    elif pattern in ("checks", "gamcha"):
        k, l = line(z, share), line(a, share)
        col = g.mix(g.math("MULTIPLY", g.math("ADD", k, l), 0.5), c1, c2)
        if pattern == "gamcha":                                                       # fine white lines between the squares
            w = g.math("MAXIMUM", line(g.math("ADD", z, 0.5), 0.07), line(g.math("ADD", a, 0.5), 0.07))
            col = g.mix(w, col, (0.86, 0.82, 0.70))
    elif pattern in ("dots", "flowers"):
        row = g.math("FLOOR", z)
        aa = g.math("ADD", a, g.math("MULTIPLY", g.math("MODULO", g.math("ABSOLUTE", row), 2.0), 0.5))
        x, y = g.math("SUBTRACT", fr(aa), 0.5), g.math("SUBTRACT", fr(z), 0.5)
        r = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", x, x), g.math("MULTIPLY", y, y)))
        if pattern == "dots":
            col = g.mix(g.range(r, share * 0.5 + 0.02, share * 0.5 - 0.02), c1, c2)
        else:
            turn = g.math("MULTIPLY", g.math("ADD", g.math("FLOOR", aa), g.math("MULTIPLY", row, 1.7)), 2.3)
            petal = g.math("MULTIPLY", g.math("ADD", 0.68, g.math("MULTIPLY", 0.32, g.math("COSINE", g.math("ADD", g.math("MULTIPLY", g.math("ARCTAN2", y, x), 5.0), turn)))), share * 0.62)
            col = g.mix(g.range(g.math("SUBTRACT", r, petal), 0.02, -0.02), c1, c2)
            col = g.mix(g.range(r, share * 0.17 + 0.015, share * 0.17 - 0.015), col, hex_lin("#f2b52c"))
    elif pattern == "chevron":
        zz = g.math("ADD", z, g.math("MULTIPLY", g.math("ABSOLUTE", g.math("SUBTRACT", fr(a), 0.5)), 1.0))
        col = g.mix(line(zz, share), c1, c2)
    if trim is not None:
        col = g.mix(g.range(g.attr("trim", "Fac"), -0.0004, 0.0004), col, to(trim))
    rest = g.attr("rest", "Vector")
    big = g.noise(5 / u * 0.36, 3, 0.6, rest)
    col = g.vmath("SCALE", col, scale=g.range(big, 0.3, 0.7, 0.93, 1.06))
    col = g.vmath("SCALE", col, scale=g.range(g.math("ABSOLUTE", seam), 0.002 * u / 0.36, 0.006 * u / 0.36, 0.72, 1.0))    # the stitched seam
    if nap:
        h = g.node("ShaderNodeHairInfo")
        c = g.vmath("SCALE", col, scale=g.math("MULTIPLY", g.range(h.outputs["Intercept"], 0.0, 0.9, 0.94, 1.22), g.range(h.outputs["Random"], 0, 1, 0.92, 1.10)))
        c = g.vmath("ADD", c, g.vmath("SCALE", (0.045, 0.045, 0.048), scale=g.range(h.outputs["Intercept"], 0.0, 0.9)))        # thin ends are paler: on dark cloth they would be black specks
        x = g.sep(c)                                                                  # a thin fibre catches light from every side: brighter than the cloth, in the same hue, and half of it through its back
        c = g.vmath("SCALE", c, scale=g.math("MINIMUM", 1.75, g.math("DIVIDE", 0.90, g.math("MAXIMUM", g.math("MAXIMUM", x[0], x[1]), x[2]))))
        c = g.vmath("ADD", c, (0.017, 0.017, 0.017))
        b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": 0.85, "Specular IOR Level": 0.15, "Sheen Weight": sheen, "Sheen Roughness": 0.45})
        g.out(g.mixs(0.50, b, g.node("ShaderNodeBsdfTranslucent", {"Color": c})))
        return m
    away = g.node("ShaderNodeCameraData").outputs["View Distance"]
    yarn = 6.28318 / (0.0125 * u)                                                     # the yarn itself, coarse enough to be seen in a film
    weft = g.math("MULTIPLY", g.math("SINE", g.math("MULTIPLY", g.math("MULTIPLY", ang, 6.28318), g.math("MULTIPLY", R, yarn))), g.math("SINE", g.math("MULTIPLY", q[2], yarn)))
    seen = g.range(away, 7.0 * u, 20.0 * u, weave, 0.0, smooth=True)
    col = g.vmath("SCALE", col, scale=g.math("ADD", 1.0, g.math("MULTIPLY", weft, g.math("MULTIPLY", seen, 0.075))))
    stitch = 0.0
    if trim is not None:                                                              # a row of stitches along every border
        t = g.math("ABSOLUTE", g.math("ADD", g.attr("trim", "Fac"), 0.015 * u))
        dash = g.math("GREATER_THAN", fr(g.math("DIVIDE", g.math("MULTIPLY", g.math("MULTIPLY", ang, 6.28318), R), 0.026 * u)), 0.36)
        stitch = g.math("MULTIPLY", g.range(t, 0.0042 * u, 0.0022 * u), dash)
        col = g.mix(g.math("MULTIPLY", stitch, 0.75), col, tuple(min(1.0, x * 0.9) for x in to(trim)))
    k = 6.28318 / (0.0042 * u)
    threads = g.math("MULTIPLY", g.math("SINE", g.math("MULTIPLY", g.math("MULTIPLY", ang, 6.28318), g.math("MULTIPLY", R, k))), g.math("SINE", g.math("MULTIPLY", q[2], k)))
    down = g.noise(330 * 0.36 / u, 2, 0.7, rest)                                      # little loose fibres
    fold = g.attr("fold", "Fac")
    col = g.vmath("SCALE", col, scale=g.range(fold, -0.9, 0.7, 0.80, 1.07, smooth=True))
    near = g.range(away, 2.6 * u, 6.5 * u, 1.0, 0.0, smooth=True)                     # from far the threads would only shimmer
    threads = g.math("ADD", g.math("MULTIPLY", threads, 0.17), g.math("MULTIPLY", down, 1.1))
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": rough, "Specular IOR Level": 0.25, "Sheen Weight": sheen, "Sheen Roughness": 0.45,
                                            "Normal": g.bump(g.math("ADD", g.math("MULTIPLY", weft, seen), g.math("MULTIPLY", stitch, 2.5)), 0.30, 0.0030 * u / 0.36,
                                                             g.bump(threads, g.math("MULTIPLY", near, 0.20 * weave), 0.0022 * u / 0.36))})
    g.out(b)
    return m


def metal(name, colour="#d9b25a", rough=0.22):
    m, g = material(name)
    if g is None:
        return m
    g.out(g.node("ShaderNodeBsdfPrincipled", {"Base Color": hex_lin(colour) if isinstance(colour, str) else colour, "Roughness": rough, "Metallic": 1.0}))
    return m


def glass(name="Glass", tint=(0.96, 0.98, 1.0), clear=0.0):
    """Thin window or spectacle glass: a reflection, no bending of light, no dark shadow. clear: so much less of it straight ahead (0.034 = none), so that lamps do not cover a face."""
    m, g = material(name)
    if g is None:
        return m
    f = g.node("ShaderNodeFresnel", {"IOR": 1.45}).outputs[0]
    gl = g.node("ShaderNodeBsdfAnisotropic", {"Roughness": 0.02})
    g.out(g.mixs(g.math("MULTIPLY", g.math("SUBTRACT", f, clear, clamp=True) if clear else f, 0.75, clamp=True), g.node("ShaderNodeBsdfTransparent", {0: tint}), gl))
    m.surface_render_method = "BLENDED"                                   # EEVEE: laid over the picture, no speckled reflections
    return m


# ---------------------------------------------------------------- props

def berry(name="Berry", colour="#a30618", glow=0.05):
    m, g = material(name)
    if g is None:
        return m
    co = g.coord("Object")
    n = g.noise(3.2, 3, 0.6, co)
    col = g.mix(g.range(n, 0.35, 0.7), hex_lin(colour), hex_lin("#d8141c"))
    z = g.sep(co)[2]
    col = g.mix(g.range(z, 0.25, 0.95, 0, 0.75, smooth=True), col, hex_lin("#5c0312"))
    col = g.mix(g.range(z, -0.55, -1.0, 0, 0.55, smooth=True), col, hex_lin("#ff7a3c"))
    speck = g.node("ShaderNodeTexVoronoi", {"Scale": 7.5, "Vector": co}).outputs[0]
    col = g.mix(g.range(speck, 0.075, 0.03, 0, 0.45), col, hex_lin("#ffb08a"))
    b = g.node("ShaderNodeBsdfPrincipled", {
        "Base Color": col, "Roughness": 0.20, "Subsurface Weight": 0.30, "Subsurface Scale": 0.05,
        "Subsurface Radius": (1.0, 0.12, 0.08), "Coat Weight": 1.0, "Coat Roughness": 0.03,
        "Emission Color": hex_lin("#ff1c10"), "Emission Strength": glow})
    g.out(b)
    return m


def leaf(name="Leaf"):
    m, g = material(name)
    if g is None:
        return m
    u = g.attr("vein", "Fac")
    n = g.noise(14, 3, 0.6, g.coord("Object"))
    col = g.mix(n, hex_lin("#123d22"), hex_lin("#2f7033"))
    col = g.mix(g.range(u, 0.07, 0.0, 0, 0.6), col, hex_lin("#7fae5a"))
    frost = g.math("MULTIPLY", g.range(g.noise(34, 5, 0.75, g.coord("Object")), 0.45, 0.62), g.range(u, 0.30, 0.95))
    col = g.mix(frost, col, (0.85, 0.93, 1.0))
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": g.mixf(frost, 0.42, 0.7), "Coat Weight": 0.08,
                                            "Coat Roughness": 0.3, "Subsurface Weight": 0.15, "Subsurface Scale": 0.02,
                                            "Subsurface Radius": (0.4, 1, 0.2),
                                            "Normal": g.bump(g.range(u, 0.0, 0.12), 0.35, 0.006)})
    g.out(b)
    return m


def bark(name="Bark", colour="#5b4030"):
    m, g = material(name)
    if g is None:
        return m
    n = g.noise(24, 5, 0.65, g.coord("Object"))
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": g.mix(n, hex_lin("#2c1c14"), hex_lin(colour)),
                                            "Roughness": 0.8, "Normal": g.bump(n, 0.5, 0.01)})
    g.out(_air(g, b))
    return m


# ---------------------------------------------------------------- environment

def snow(name="Snow", sss=0.3, sparkle=1.0, air=True, fine=1.0):
    m, g = material(name)
    if g is None:
        return m
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    big = g.noise(1.7, 4, 0.55, pos)
    grain = g.noise(38 * fine, 5, 0.7, pos)
    tiny = g.noise(160 * fine, 2, 0.6, pos)
    h = g.math("ADD", g.math("MULTIPLY", grain, 0.7), g.math("MULTIPLY", tiny, 0.3))
    nrm = g.bump(h, 0.42, 0.012 / fine)
    col = g.mix(g.range(big, 0.3, 0.7), (0.80, 0.87, 0.95), (0.93, 0.95, 0.97))
    b = g.node("ShaderNodeBsdfPrincipled", {
        "Base Color": col, "Roughness": 0.6, "Specular IOR Level": 0.35, "Subsurface Weight": sss,
        "Subsurface Scale": 0.10, "Subsurface Radius": (0.55, 0.8, 1.0), "Normal": nrm})
    s = b.outputs[0]
    if sparkle:
        v = g.node("ShaderNodeTexVoronoi", {"Scale": 130.0 * fine, "Vector": pos})
        rnd = g.vmath("SUBTRACT", v.outputs["Color"], (0.5, 0.5, 0.5))
        pick = g.math("GREATER_THAN", g.sep(v.outputs["Color"])[0], 0.90)
        n = g.vmath("NORMALIZE", g.vmath("ADD", g.vmath("SCALE", rnd, scale=1.5), nrm))
        near = g.range(g.node("ShaderNodeCameraData").outputs["View Distance"], 3.0, 14.0, 1.0, 0.0)
        w = g.math("MULTIPLY", g.math("MULTIPLY", pick, near), 0.22 * sparkle)
        gl = g.node("ShaderNodeBsdfAnisotropic", {"Roughness": 0.10, "Normal": n, "Color": g.comb(w, w, w)})
        s = g.node("ShaderNodeAddShader", {0: s, 1: gl}).outputs[0]
    g.out(_air(g, s) if air else s)
    return m


def ice(name="Ice", deep="#0b4f86", mid="#3fa3cf", light="#d6f3fb", snow_top=True, sss=0.7, scale=0.35, veins=0.55,
        layer=0.55, bump=0.35):
    """Glacier ice: milky blue with frosty veins; snow collects on upward faces."""
    m, g = material(name)
    if g is None:
        return m
    geo = g.node("ShaderNodeNewGeometry")
    pos = geo.outputs["Position"]
    st = g.vmath("MULTIPLY", pos, (1.0, 1.0, 0.28))
    layers = g.noise(layer, 6, 0.62, st, dist=0.8)
    crack = g.node("ShaderNodeTexVoronoi", {"Scale": 0.7, "Vector": g.vmath("ADD", pos, g.vmath(
        "SCALE", g.noise(0.8, 3, 0.6, pos, color=True), scale=1.6))}, feature="DISTANCE_TO_EDGE").outputs[0]
    col = g.ramp(layers, [(0.28, hex_lin(deep)), (0.50, hex_lin(mid)), (0.74, hex_lin(light))])
    col = g.mix(g.range(crack, 0.045, 0.0, 0, veins), col, (0.88, 0.96, 1.0))
    fine = g.noise(9, 5, 0.65, pos)
    nrm = g.bump(g.math("ADD", g.math("MULTIPLY", fine, 0.5), layers), bump, 0.12)
    b = g.node("ShaderNodeBsdfPrincipled", {
        "Base Color": col, "Roughness": g.range(fine, 0.3, 0.7, 0.10, 0.42), "Subsurface Weight": sss,
        "Subsurface Scale": scale, "Subsurface Radius": (0.25, 0.7, 1.0), "Coat Weight": 0.5,
        "Coat Roughness": 0.1, "Normal": nrm})
    s = b.outputs[0]
    if snow_top:
        up = g.sep(geo.outputs["Normal"])[2]
        k = g.range(g.math("ADD", up, g.math("MULTIPLY", g.math("SUBTRACT", g.noise(1.8, 4, 0.6, pos), 0.5), 0.5)),
                    0.50, 0.62, smooth=True)
        sn = g.node("ShaderNodeBsdfPrincipled", {
            "Base Color": (0.88, 0.92, 0.97), "Roughness": 0.65, "Subsurface Weight": 0.3, "Subsurface Scale": 0.1,
            "Subsurface Radius": (0.55, 0.8, 1), "Normal": g.bump(g.noise(20, 4, 0.7, pos), 0.4, 0.03)})
        s = g.mixs(k, s, sn)
    g.out(_air(g, s))
    return m


def mountain(name="Mountain"):
    m, g = material(name)
    if g is None:
        return m
    geo = g.node("ShaderNodeNewGeometry")
    pos = geo.outputs["Position"]
    up = g.sep(geo.outputs["Normal"])[2]
    n = g.noise(0.10, 6, 0.65, pos)
    k = g.range(g.math("ADD", up, g.math("MULTIPLY", g.math("SUBTRACT", n, 0.5), 0.9)), 0.52, 0.66, smooth=True)
    rock = g.mix(g.noise(0.25, 5, 0.7, pos), hex_lin("#27303f"), hex_lin("#6a7488"))
    col = g.mix(k, rock, (0.88, 0.92, 0.98))
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": 0.8, "Specular IOR Level": 0.2,
                                            "Normal": g.bump(g.noise(0.5, 6, 0.7, pos), 0.5, 1.2)})
    g.out(_air(g, b))
    return m


def rock(name="Rock"):
    m, g = material(name)
    if g is None:
        return m
    geo = g.node("ShaderNodeNewGeometry")
    pos = geo.outputs["Position"]
    n = g.noise(2.2, 6, 0.65, pos)
    col = g.ramp(n, [(0.3, hex_lin("#262b36")), (0.55, hex_lin("#4d5666")), (0.8, hex_lin("#8691a3"))])
    up = g.sep(geo.outputs["Normal"])[2]
    k = g.range(g.math("ADD", up, g.math("MULTIPLY", g.math("SUBTRACT", g.noise(3, 4, 0.6, pos), 0.5), 0.6)),
                0.55, 0.70, smooth=True)
    b = g.node("ShaderNodeBsdfPrincipled", {
        "Base Color": g.mix(k, col, (0.88, 0.92, 0.97)), "Roughness": g.mixf(k, 0.6, 0.7),
        "Normal": g.bump(g.noise(9, 6, 0.7, pos), 0.5, 0.05)})
    g.out(_air(g, b))
    return m


def flakes(name="Flakes", glow=0.25, alpha=1.0):
    """Falling or flying snow specks."""
    m, g = material(name)
    if g is None:
        return m
    d = g.node("ShaderNodeBsdfPrincipled", {"Base Color": (0.95, 0.97, 1.0), "Roughness": 0.7,
                                            "Emission Color": (0.85, 0.92, 1.0), "Emission Strength": glow,
                                            "Alpha": alpha})
    g.out(d)
    return m


def plain(name, colour, rough=0.5, **extra):
    m, g = material(name)
    if g is None:
        return m
    g.out(g.node("ShaderNodeBsdfPrincipled", {"Base Color": colour, "Roughness": rough, **extra}))
    return m


# ---------------------------------------------------------------- dust, smoke and what floats in the air (effects.py, places.py)

def daylight():
    """Shared node group that tells dust and smoke what light there is: where the sun stands, its colour, and the light from above, around and below. light.tell() fills it."""
    t = bpy.data.node_groups.get("Daylight")
    if t:
        return t
    t = bpy.data.node_groups.new("Daylight", "ShaderNodeTree")
    g = Graph(t)
    names = {"dir": (-0.6, -0.5, 0.6), "sun": (1.4, 1.2, 0.9), "top": (0.35, 0.55, 0.85), "side": (0.6, 0.65, 0.7), "low": (0.25, 0.22, 0.16)}
    for n in names:
        t.interface.new_socket(n, in_out="OUTPUT", socket_type="NodeSocketVector")
    g.node("NodeGroupOutput", {i: g.node("ShaderNodeCombineXYZ", {0: v[0], 1: v[1], 2: v[2]}, name=n).outputs[0] for i, (n, v) in enumerate(names.items())})
    return t


def smoke(kind="a"):
    """Dust or smoke on a card that looks to the camera, one of the four puffs made by smoke.py. The object says how old it is and what it is made of:
    color = (age 0..1, how thick, how hot, how much light gets there), and its own properties fx_turn (angle, turning, 1 or -1 for mirrored), fx_floor (height of the ground, how softly it
    ends there, shares of the sun and of the sky that get to it), fx_col and fx_low (colour in the light and deep inside), fx_lamp and fx_from (light of lamps and where it comes from)."""
    import pathlib

    from .smoke import COLS, FRAMES
    m, g = material("W_smoke_" + kind)
    if g is None:
        return m
    M = lambda op, a, b=0.0, c=0.0, clamp=False: g.math(op, a, b, c, clamp)
    own = lambda n: g.attr(n, "Vector", "OBJECT")
    info = g.node("ShaderNodeObjectInfo").outputs
    (age, thick, heat), bright = g.sep(info["Color"]), info["Alpha"]
    turn0, turn1, flip = g.sep(own("fx_turn"))
    fl = g.node("ShaderNodeAttribute", attribute_name="fx_floor", attribute_type="OBJECT").outputs
    (floor, soft, share), sky = g.sep(fl["Vector"]), fl["Alpha"]
    card = g.attr("card", "Vector")
    x, y, _ = g.sep(card)
    a = M("ADD", turn0, M("MULTIPLY", turn1, age))
    co, si = M("COSINE", a), M("SINE", a)
    spin = lambda p, q: (M("MULTIPLY", M("SUBTRACT", M("MULTIPLY", p, co), M("MULTIPLY", q, si)), flip), M("ADD", M("MULTIPLY", p, si), M("MULTIPLY", q, co)))
    px, py = spin(x, y)
    # small whirls of its own, so that no two cards look alike and big ones do not get blurred
    w = g.noise(2.3, 3, 0.6, g.comb(px, py, M("ADD", M("MULTIPLY", turn0, 3.1), M("MULTIPLY", age, 0.7))), color=True)
    w = g.sep(g.vmath("SUBTRACT", w, (0.5, 0.5, 0.5)))
    bent = M("ADD", 0.10, M("MULTIPLY", age, 0.16))
    px, py = M("ADD", px, M("MULTIPLY", w[0], bent)), M("ADD", py, M("MULTIPLY", w[1], bent))
    u, v = (g.range(q, -1.0, 1.0, 0.003, 0.997) for q in (px, py))
    f = M("MULTIPLY", M("MINIMUM", M("MAXIMUM", age, 0.0), 1.0), FRAMES - 1.001)
    f0 = M("FLOOR", f)

    def moment(i):
        col, row = M("MODULO", i, COLS), M("FLOOR", M("DIVIDE", i, COLS))
        return g.comb(M("DIVIDE", M("ADD", col, u), COLS), M("SUBTRACT", 1.0, M("DIVIDE", M("ADD", row, M("SUBTRACT", 1.0, v)), COLS)), 0.0)
    at = [moment(f0), moment(M("ADD", f0, 1.0))]
    k = M("SUBTRACT", f, f0)

    def look(n):
        """One of the two pictures between two moments: colour (three values) and the fourth."""
        path = pathlib.Path(__file__).resolve().parent / "textures" / f"smoke_{kind}_{n}.png"
        im = bpy.data.images.get(path.name) or bpy.data.images.load(str(path))
        im.colorspace_settings.name, im.alpha_mode = "Non-Color", "CHANNEL_PACKED"
        t = [g.node("ShaderNodeTexImage", {0: q}, image=im, interpolation="Linear", extension="EXTEND").outputs for q in at]
        return g.mix(k, t[0]["Color"], t[1]["Color"]), g.mixf(k, t[0]["Alpha"], t[1]["Alpha"])
    (one, bottom), (two, deep) = look(1), look(2)
    right, left, top = g.sep(one)
    front, back, cover = g.sep(two)
    N = g.node("ShaderNodeNewGeometry").outputs["Normal"]
    X = g.vmath("NORMALIZE", g.vmath("CROSS_PRODUCT", (0.0, 0.0, 1.0), N))
    Y = g.vmath("CROSS_PRODUCT", N, X)

    def lit(d, glow):
        """How the puff takes light from the direction d. glow: how much brighter it gets with the light behind it."""
        tx, ty = spin(g.vmath("DOT_PRODUCT", d, X), g.vmath("DOT_PRODUCT", d, Y))
        tz = g.vmath("DOT_PRODUCT", d, N)
        s = 0.0
        for q, pos, neg in ((tx, right, left), (ty, top, bottom), (tz, front, back)):
            s = M("ADD", s, M("MULTIPLY", M("MULTIPLY", q, q), M("ADD", M("MULTIPLY", M("GREATER_THAN", q, 0.0), pos), M("MULTIPLY", M("LESS_THAN", q, 0.0), neg))))
        behind = M("MAXIMUM", M("MULTIPLY", tz, -1.0), 0.0)
        return M("MULTIPLY", s, M("ADD", 1.0, M("MULTIPLY", M("MULTIPLY", behind, behind), glow)))
    day = g.node("ShaderNodeGroup", node_tree=daylight()).outputs
    # the same light from above and below whichever way the card is turned
    up = lit((0.0, 0.0, 1.0), 0.0)
    down = lit((0.0, 0.0, -1.0), 0.0)
    around = M("MULTIPLY", M("ADD", M("ADD", right, left), M("ADD", M("MULTIPLY", front, 1.6), M("MULTIPLY", back, 0.4))), 0.25)
    sun = M("MULTIPLY", M("POWER", lit(day["dir"], 1.1), 1.35), 1.12)     # a little more contrast than nature: the lumps read better
    many = lambda c, q: g.vmath("SCALE", c, scale=q)
    L = many(day["sun"], M("MULTIPLY", sun, share))
    for c, q in ((day["top"], M("MULTIPLY", M("MULTIPLY", up, 0.55), sky)), (day["side"], M("MULTIPLY", M("MULTIPLY", around, 0.45), sky)), (day["low"], M("MULTIPLY", down, 0.35)), (own("fx_lamp"), M("ADD", M("MULTIPLY", lit(own("fx_from"), 0.6), 0.75), M("MULTIPLY", around, 0.25)))):
        L = g.vmath("ADD", L, many(c, q))
    open_ = M("ADD", M("MULTIPLY", M("ADD", up, around), 0.35), M("MULTIPLY", sun, 0.45), clamp=True)
    body = g.mix(g.range(open_, 0.05, 0.75, smooth=True), own("fx_low"), own("fx_col"))
    z = g.sep(g.node("ShaderNodeNewGeometry").outputs["Position"])[2]
    high = M("SUBTRACT", z, floor)
    col = g.vmath("MULTIPLY", body, many(L, M("MULTIPLY", M("MULTIPLY", bright, 1.25), g.range(high, 0.0, M("MULTIPLY", soft, 4.0), 0.70, 1.0, smooth=True))))
    # fire inside: the deepest places are the hottest
    h = M("MULTIPLY", heat, g.range(M("ADD", deep, M("MULTIPLY", M("SUBTRACT", heat, 0.5), 0.8)), 0.10, 1.05, smooth=True))
    h = M("MULTIPLY", h, M("ADD", M("ADD", 0.95, M("MULTIPLY", w[2], 1.7)), M("MULTIPLY", M("SUBTRACT", 0.45, around), 1.1)), clamp=True)      # veins of soot
    fire = g.ramp(h, [(0.0, (0, 0, 0)), (0.20, (0.20, 0.008, 0.001)), (0.45, (0.80, 0.075, 0.005)), (0.75, (1.30, 0.30, 0.015)), (1.0, (2.0, 0.90, 0.12))])
    col = g.vmath("ADD", col, fire)
    fade = M("SUBTRACT", 1.0, M("POWER", M("SUBTRACT", 1.0, M("MINIMUM", cover, 0.985)), M("MAXIMUM", thick, 0.0)))
    fade = M("MULTIPLY", fade, g.range(high, 0.0, soft, smooth=True))
    fade = M("MULTIPLY", fade, g.attr("near", "Fac"), clamp=True)
    s = _air(g, g.node("ShaderNodeEmission", {"Color": col, "Strength": 1.0}).outputs[0])
    g.out(g.mixs(fade, g.node("ShaderNodeBsdfTransparent"), s))
    m.surface_render_method = "BLENDED"
    m.use_backface_culling = False
    return m


def _clock(g):
    """The time of the scene, written by Place.animate()."""
    return g.node("ShaderNodeValue", name="time", label="time").outputs[0]


def mote():
    """A speck of dust that floats in the air. It is lit by the sun itself: bright in a beam, next to nothing in the shade, and never darker than what is behind it."""
    m, g = material("W_mote")
    if g is None:
        return m
    day = g.node("ShaderNodeGroup", node_tree=daylight()).outputs
    r = g.vmath("LENGTH", g.attr("card", "Vector"))
    k = g.math("MULTIPLY", g.math("POWER", g.range(r, 1.0, 0.15, smooth=True), 1.4), g.attr("glow", "Fac"))
    col = g.vmath("SCALE", g.attr("fx_col", "Vector", "OBJECT"), scale=k)
    sun = g.node("ShaderNodeBsdfDiffuse", {"Color": col, "Normal": day["dir"]}).outputs[0]
    sky = g.node("ShaderNodeEmission", {"Color": g.vmath("MULTIPLY", col, g.vmath("ADD", day["top"], day["side"])), "Strength": 0.10}).outputs[0]
    g.out(g.node("ShaderNodeAddShader", {0: g.node("ShaderNodeBsdfTransparent").outputs[0], 1: g.node("ShaderNodeAddShader", {0: sun, 1: sky}).outputs[0]}).outputs[0])
    m.surface_render_method = "BLENDED"
    return m


def beam():
    """Sunlight on the dust in the air, a card along the beam that looks to the camera (places.shaft). fx_col: colour times brightness; fx_beam: height of the ground, how wide, a number of its own."""
    m, g = material("W_beam")
    if g is None:
        return m
    M = lambda op, a, b=0.0: g.math(op, a, b)
    x, y, _ = g.sep(g.attr("card", "Vector"))
    floor, wide, seed = g.sep(g.attr("fx_beam", "Vector", "OBJECT"))
    P = g.node("ShaderNodeNewGeometry").outputs["Position"]
    t = _clock(g)
    side = M("POWER", g.range(M("ABSOLUTE", x), 1.0, 0.0, smooth=True), 1.15)
    # threads of light side by side, as leaves or the bars of a window cut them, and slow clouds of dust that drift through
    rays = g.noise(1.0, 2, 0.6, g.comb(M("ADD", M("MULTIPLY", M("MULTIPLY", x, wide), 2.4), seed), M("ADD", M("MULTIPLY", y, 0.35), M("MULTIPLY", seed, 3.7)), M("MULTIPLY", t, 0.045)))
    dust = g.noise(0.55, 3, 0.6, g.vmath("ADD", P, g.comb(M("MULTIPLY", t, 0.10), M("MULTIPLY", seed, 5.1), M("MULTIPLY", t, -0.04))))
    k = M("MULTIPLY", M("MULTIPLY", side, g.range(rays, 0.34, 0.66, 0.30, 1.15, smooth=True)), g.range(dust, 0.32, 0.68, 0.55, 1.15, smooth=True))
    k = M("MULTIPLY", k, M("MULTIPLY", g.range(y, 1.0, 0.40, smooth=True), g.range(M("SUBTRACT", g.sep(P)[2], floor), 0.0, 1.1, 0.15, 1.0, smooth=True)))
    k = M("MULTIPLY", k, M("MULTIPLY", g.attr("thin", "Fac"), g.range(g.node("ShaderNodeCameraData").outputs["View Distance"], 1.2, 5.0, smooth=True)))
    e = g.node("ShaderNodeEmission", {"Color": g.attr("fx_col", "Vector", "OBJECT"), "Strength": k})
    g.out(g.node("ShaderNodeAddShader", {0: g.node("ShaderNodeBsdfTransparent"), 1: e}).outputs[0])
    m.surface_render_method = "BLENDED"
    return m


def mist():
    """A thin bank of mist, or snow that the wind blows along the ground (places.mist). fx_col: its colour; fx_mist: how thick, how often it changes along x and z, a number of its own; fx_wind: how fast it goes;
    fx_rags: 0 for a soft bank, 1 for single wisps with clear air between them."""
    m, g = material("W_mist")
    if g is None:
        return m
    M = lambda op, a, b=0.0: g.math(op, a, b)
    x, y, _ = g.sep(g.attr("card", "Vector"))
    A = g.node("ShaderNodeAttribute", attribute_name="fx_mist", attribute_type="OBJECT").outputs
    (thick, gx, gz), seed = g.sep(A["Vector"]), A["Alpha"]
    geo = g.node("ShaderNodeNewGeometry").outputs
    px, _, pz = g.sep(geo["Position"])
    t = _clock(g)
    px = M("SUBTRACT", px, M("MULTIPLY", t, g.attr("fx_wind", "Fac", "OBJECT")))
    n = g.noise(1.0, 3, 0.55, g.comb(M("MULTIPLY", px, gx), M("ADD", M("MULTIPLY", seed, 7.3), M("MULTIPLY", t, 0.06)), M("MULTIPLY", pz, gz)))
    rags = g.attr("fx_rags", "Fac", "OBJECT")
    k = g.range(n, M("ADD", 0.30, M("MULTIPLY", rags, 0.15)), M("ADD", 0.70, M("MULTIPLY", rags, 0.02)), M("SUBTRACT", 0.12, M("MULTIPLY", rags, 0.12)), 1.0, smooth=True)
    k = M("MULTIPLY", k, g.range(M("ABSOLUTE", x), 1.0, 0.62, smooth=True))
    k = M("MULTIPLY", k, M("MULTIPLY", g.range(y, 0.0, 0.16, smooth=True), M("POWER", g.range(y, 1.0, 0.12, smooth=True), 1.3)))
    side = g.range(M("ABSOLUTE", g.vmath("DOT_PRODUCT", geo["Incoming"], geo["Normal"])), 0.15, 0.55, smooth=True)      # seen from the side it would be a wall
    k = M("MULTIPLY", M("MULTIPLY", k, thick), M("MULTIPLY", side, g.range(g.node("ShaderNodeCameraData").outputs["View Distance"], 0.8, 3.0, smooth=True)))
    g.out(g.mixs(k, g.node("ShaderNodeBsdfTransparent"), g.node("ShaderNodeEmission", {"Color": g.attr("fx_col", "Vector", "OBJECT"), "Strength": 1.0})))
    m.surface_render_method = "BLENDED"
    m.use_backface_culling = False
    return m


def cloud():
    """A cloud in the sky: a card with one of the eight clouds that smoke.py makes, lit by the sun of the scene (places.puffs). fx_col: its colour in the light, fx_low: in the shade, fx_seed: a number of its own.
    The mesh says which cloud (card: place in the picture, 1 or -1 for mirrored)."""
    import pathlib
    m, g = material("W_cloud")
    if g is None:
        return m
    M = lambda op, a, b=0.0, c=0.0, clamp=False: g.math(op, a, b, c, clamp)
    own = lambda n: g.attr(n, "Vector", "OBJECT")
    card = g.attr("card", "Vector")
    u, v, flip = g.sep(card)
    w = g.noise(26.0, 3, 0.6, g.comb(u, v, M("ADD", M("MULTIPLY", _clock(g), 0.0016), g.attr("fx_seed", "Fac", "OBJECT"))), color=True)      # it changes slowly, and no two are the same
    w = g.sep(g.vmath("SUBTRACT", w, (0.5, 0.5, 0.5)))
    at = g.comb(M("ADD", u, M("MULTIPLY", w[0], 0.014)), M("ADD", v, M("MULTIPLY", w[1], 0.012)), 0.0)

    def look(n):
        path = pathlib.Path(__file__).resolve().parent / "textures" / f"clouds_{n}.png"
        im = bpy.data.images.get(path.name) or bpy.data.images.load(str(path))
        im.colorspace_settings.name, im.alpha_mode = "Non-Color", "CHANNEL_PACKED"
        return g.node("ShaderNodeTexImage", {0: at}, image=im, interpolation="Linear", extension="EXTEND").outputs
    one, two = look(1), look(2)
    (right, left, top), cover = g.sep(one["Color"]), one["Alpha"]
    front, back, sky = g.sep(two["Color"])
    d = g.node("ShaderNodeGroup", node_tree=daylight()).outputs["dir"]
    geo = g.node("ShaderNodeNewGeometry").outputs
    X = g.vmath("NORMALIZE", g.vmath("CROSS_PRODUCT", (0.0, 0.0, 1.0), geo["Normal"]))
    Y = g.vmath("CROSS_PRODUCT", geo["Normal"], X)
    s = 0.0
    for q, pos, neg in ((M("MULTIPLY", g.vmath("DOT_PRODUCT", d, X), flip), right, left), (g.vmath("DOT_PRODUCT", d, Y), top, 0.0), (g.vmath("DOT_PRODUCT", d, geo["Normal"]), front, M("MULTIPLY", back, 1.5))):
        s = M("ADD", s, M("MULTIPLY", M("MULTIPLY", q, q), M("ADD", M("MULTIPLY", M("GREATER_THAN", q, 0.0), pos), M("MULTIPLY", M("LESS_THAN", q, 0.0), neg))))
    lit = M("ADD", M("ADD", M("MULTIPLY", s, 0.50), M("MULTIPLY", top, 0.42)), M("MULTIPLY", sky, 0.22))      # as painters do it: some light from above even with the sun behind us
    k = g.range(lit, 0.08, 0.86, smooth=True)
    col = g.mix(k, own("fx_low"), own("fx_col"))
    col = g.vmath("SCALE", col, scale=M("ADD", 0.90, M("MULTIPLY", M("MINIMUM", lit, 1.05), 0.34)))      # the lumps stay visible in the light and in the shade
    near = M("POWER", M("MAXIMUM", M("MULTIPLY", g.vmath("DOT_PRODUCT", geo["Incoming"], d), -1.0), 0.0), 9.0)
    warm = g.node("ShaderNodeGroup", node_tree=daylight()).outputs["sun"]
    col = g.vmath("ADD", col, g.vmath("SCALE", warm, scale=M("MULTIPLY", M("MULTIPLY", near, back), 0.22)))
    g.out(g.mixs(M("MULTIPLY", cover, 0.985), g.node("ShaderNodeBsdfTransparent"), g.node("ShaderNodeEmission", {"Color": col, "Strength": 1.0})))
    m.surface_render_method = "BLENDED"
    m.use_backface_culling = False
    return m
