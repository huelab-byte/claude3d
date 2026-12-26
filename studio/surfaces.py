"""What things are made of: one material per kind of surface, for props.py, places.py and effects.py. The colour itself is painted on the mesh (attribute "skin").

Real things differ at three sizes, and so does every surface here: stains, wear and dust one sees from afar, the pattern of the stuff itself (grain, weave, pores, glaze), and a fine roughness for
the light to play in, which is left out from far away. Two more attributes of the mesh help:
  glow   1 / size of the thing in metres. The pattern grows with it: a mug on the table of a bug is five metres high and has the same glaze as a small one. (For "glow" and "crystal": how bright.)
  own    a number of its own for every part (Kit.put), so that no two planks and no two bricks are alike.

    k.box(at, half, "#c99a63", "cardboard")         k.lathe(profile, "#2f9fb0", "ceramic", glow=0.4)
"""
from functools import cached_property

from . import materials
from .core import material

SURFACES = {}


def surface(name):
    def reg(fn):
        SURFACES[name] = fn
        return fn
    return reg


def stuff(kind):
    m, g = material("W_" + kind)
    if g is None:
        return m
    if kind not in SURFACES:
        raise SystemExit(f"Unknown surface '{kind}'. There is: {', '.join(SURFACES)}")
    g.out(materials._air(g, SURFACES[kind](Look(m, g), g)))
    return m


class Look:
    """What every surface starts with. Only what is used becomes part of the material."""

    def __init__(self, m, g):
        self.m, self.g = m, g

    @cached_property
    def c(self):
        return self.g.attr("skin")

    @cached_property
    def obj(self):
        return self.g.coord("Object")

    @cached_property
    def size(self):
        return self.g.attr("glow", "Fac")

    @cached_property
    def own(self):
        return self.g.attr("own", "Fac")

    def any(self, n):
        """Another number between 0 and 1 of this part."""
        return self.g.math("FRACT", self.g.math("MULTIPLY", self.own, 7.0 + 11.317 * n))

    @cached_property
    def q(self):
        """Where we are, in sizes of the thing."""
        return self.g.vmath("SCALE", self.obj, scale=self.size)

    @cached_property
    def p(self):
        """The same, but somewhere else for every part."""
        return self.g.vmath("ADD", self.q, self.g.comb(self.g.math("MULTIPLY", self.own, 17.3), self.g.math("MULTIPLY", self.own, 31.7), self.g.math("MULTIPLY", self.own, 11.9)))

    @cached_property
    def real(self):
        """1 / size of the thing in the world: an object may be shown bigger or smaller than it was built."""
        t = self.g.node("ShaderNodeVectorTransform", {0: (1.0, 0.0, 0.0)}, vector_type="VECTOR", convert_from="OBJECT", convert_to="WORLD").outputs[0]
        return self.g.math("DIVIDE", self.size, self.g.vmath("LENGTH", t))

    @cached_property
    def far(self):
        return self.g.math("MULTIPLY", self.g.node("ShaderNodeCameraData").outputs["View Distance"], self.real)

    @cached_property
    def near(self):
        """1 near the camera, almost 0 where the fine things would only flicker."""
        return self.g.range(self.far, 5.0, 42.0, 1.0, 0.10)

    @cached_property
    def up(self):
        """1 where a surface looks to the sky."""
        return self.g.sep(self.g.node("ShaderNodeNewGeometry").outputs["Normal"])[2]

    @cached_property
    def uv(self):
        """Two axes along the surface, whichever way it looks: for patterns on flat things. In sizes of the thing."""
        g = self.g
        n, x = g.sep(g.vmath("ABSOLUTE", g.coord("Normal"))), g.sep(self.q)
        flat = g.math("MULTIPLY", g.math("GREATER_THAN", n[2], n[0]), g.math("GREATER_THAN", n[2], n[1]))
        side = g.math("MULTIPLY", g.math("GREATER_THAN", n[0], n[1]), g.math("SUBTRACT", 1.0, flat))
        return g.mixf(side, x[0], x[1]), g.mixf(flat, x[2], x[1])

    @cached_property
    def around(self):
        """Direction from the upright axis of the thing: for streaks that run from the stalk to the tip."""
        g = self.g
        x = g.sep(self.q)
        d = g.sep(g.vmath("NORMALIZE", g.comb(x[0], x[1], 0.0)))
        return d[0], d[1], x[2]

    # ---- little helpers
    def noise(self, scale, detail=4, rough=0.6, at=None, **kw):
        return self.g.noise(scale, detail, rough, self.p if at is None else at, **kw)

    def lines(self, at, scale, detail=2, rough=0.5):
        """Noise pulled into fibres: at (x, y, z) times scale (x, y, z)."""
        return self.g.noise(1.0, detail, rough, self.g.vmath("MULTIPLY", at, scale))

    def spots(self, scale, share, big, small=0.0, at=None):
        """Round spots of different size on some of the cells: 1 in the middle, soft rim."""
        g = self.g
        v = g.node("ShaderNodeTexVoronoi", {"Scale": scale, "Vector": self.p if at is None else at})
        r = g.sep(v.outputs["Color"])
        return g.math("MULTIPLY", g.range(g.math("SUBTRACT", v.outputs["Distance"], g.range(r[1], 0, 1, small, big)), -0.05, 0.03, 1.0, 0.0, smooth=True), g.math("LESS_THAN", r[0], share))

    def add(self, *what):
        """Sum of (value, weight)."""
        g, s = self.g, None
        for v, w in what:
            x = g.math("MULTIPLY", v, w)
            s = x if s is None else g.math("ADD", s, x)
        return s

    def times(self, c, k):
        return self.g.mix(1.0, c, k if not isinstance(k, (int, float)) else (k, k, k), "MULTIPLY")

    def toward(self, fac, c, k):
        """c, and where fac is 1 c times k."""
        return self.g.mix(fac, c, self.times(c, k))

    def bump(self, h, strength, deep, normal=None):
        """deep: height of the pattern in sizes of the thing."""
        return self.g.bump(h, strength, self.g.math("DIVIDE", deep, self.real), normal)

    def shader(self, **kw):
        return self.g.node("ShaderNodeBsdfPrincipled", {k.replace("_", " "): v for k, v in kw.items()}).outputs[0]

    def weave(self, threads):
        """Threads over and under each other: 1 on top of a thread, 0 between them."""
        g = self.g
        u, v = (g.math("MULTIPLY", w, threads) for w in self.uv)
        wob = g.math("MULTIPLY", g.math("SUBTRACT", self.noise(4.0, 2), 0.5), 1.6)
        u, v = g.math("ADD", u, wob), g.math("ADD", v, wob)
        fu, fv = (g.math("SINE", g.math("MULTIPLY", g.math("FRACT", w), 3.14159)) for w in (u, v))
        over = g.math("MODULO", g.math("ADD", g.math("FLOOR", u), g.math("ADD", g.math("FLOOR", v), 4000.0)), 2.0)
        return g.mixf(over, g.math("MULTIPLY", fu, g.math("ADD", 0.45, g.math("MULTIPLY", fv, 0.55))), g.math("MULTIPLY", fv, g.math("ADD", 0.45, g.math("MULTIPLY", fu, 0.55))))

    def tiles(self, w, h):
        """Bricks w wide and h high (sizes of the thing), every other row shifted: (distance from the joint, three random numbers of the brick, u, v)."""
        g = self.g
        u, v = self.uv
        y = g.math("DIVIDE", v, h)
        row = g.math("FLOOR", y)
        x = g.math("ADD", g.math("DIVIDE", u, w), g.math("MULTIPLY", g.math("MODULO", g.math("ADD", row, 2000.0), 2.0), 0.5))
        fx, fy = g.math("FRACT", x), g.math("FRACT", y)
        edge = g.math("MINIMUM", g.math("MULTIPLY", g.math("MINIMUM", fx, g.math("SUBTRACT", 1.0, fx)), w), g.math("MULTIPLY", g.math("MINIMUM", fy, g.math("SUBTRACT", 1.0, fy)), h))
        r = g.sep(g.node("ShaderNodeTexWhiteNoise", {"Vector": g.comb(g.math("FLOOR", x), row, 0.0)}, noise_dimensions="3D").outputs["Color"])
        return edge, r, u, v


# ---------------------------------------------------------------- painted and moulded things

@surface("matte")
def _(s, g):
    """Wall paint, plaster, chalk: dry, with a fine grain and faint stains."""
    big, stain, fine = g.noise(5.0, 4, 0.6, s.obj), g.noise(1.1, 4, 0.62, s.obj), g.noise(80.0, 3, 0.7, s.obj)
    c = s.toward(g.range(big, 0.35, 0.68, 0.12, 0.0), s.c, 0.0)
    c = s.toward(g.range(stain, 0.50, 0.74, 0.0, 0.34), c, (0.70, 0.64, 0.57))
    return s.shader(Base_Color=c, Roughness=g.range(fine, 0.3, 0.7, 0.60, 0.76), Specular_IOR_Level=0.30, Normal=g.bump(s.add((fine, 0.5), (big, 0.5)), g.math("MULTIPLY", s.near, 0.24), 0.004))


@surface("gloss")
def _(s, g):
    """Lacquer, enamel, hard sweets: the shine is broken by smears, faint waves and a little dust."""
    smear, wave = s.noise(4.2, 4, 0.65), s.noise(2.2, 2, 0.5)
    c = s.toward(g.range(wave, 0.35, 0.65, 0.0, 0.16), s.c, 0.55)
    c = g.mix(g.math("MULTIPLY", s.spots(42, 0.22, 0.10), g.math("MULTIPLY", s.near, 0.30)), c, (0.72, 0.70, 0.66))
    n = s.bump(s.add((wave, 1.0), (smear, 0.12)), 0.30, 0.030)
    return s.shader(Base_Color=c, Roughness=g.range(smear, 0.34, 0.70, 0.20, 0.38), Coat_Weight=0.45, Coat_Roughness=g.range(smear, 0.40, 0.72, 0.06, 0.20), Normal=n, Coat_Normal=n)


@surface("plastic")
def _(s, g):
    """Moulded plastic: an even fine grain, scuffed where it is handled."""
    fine, smear = s.noise(120, 2, 0.6), s.noise(3.6, 5, 0.68)
    scuff = g.math("MULTIPLY", g.range(s.lines(s.p, (9, 90, 60), 2), 0.62, 0.70), g.range(smear, 0.50, 0.66))
    c = g.mix(g.math("MULTIPLY", scuff, 0.30), s.toward(g.range(smear, 0.35, 0.65, 0.12, 0.0), s.c, 0.4), g.mix(0.5, s.c, (0.62, 0.61, 0.60)))
    return s.shader(Base_Color=c, Roughness=s.add((g.range(smear, 0.3, 0.7, 0.36, 0.50), 1.0), (scuff, 0.18)), Coat_Weight=0.10, Coat_Roughness=0.25, Normal=s.bump(fine, g.math("MULTIPLY", s.near, 0.20), 0.004))


@surface("rubber")
def _(s, g):
    """Tyres, soles, black grips: dull, greyish with dust."""
    fine, dust = s.noise(60, 3, 0.7), s.noise(3.0, 5, 0.65)
    c = g.mix(g.range(dust, 0.42, 0.72, 0.03, 0.34), s.c, (0.30, 0.27, 0.23))
    return s.shader(Base_Color=c, Roughness=g.range(dust, 0.3, 0.7, 0.62, 0.85), Specular_IOR_Level=0.35, Normal=s.bump(fine, g.math("MULTIPLY", s.near, 0.35), 0.008))


@surface("paint")
def _(s, g):
    """Painted sheet metal: cars, robots, ships. A clear coat like orange peel, dust on top, chips down to the grey metal."""
    dirt, chip = s.noise(2.2, 5, 0.65), s.noise(13, 6, 0.75)
    bare = g.math("MULTIPLY", g.range(chip, 0.700, 0.712), g.range(dirt, 0.44, 0.56))
    c = s.toward(g.range(dirt, 0.48, 0.78, 0.0, 0.42), s.c, (0.60, 0.53, 0.45))
    c = g.mix(g.math("MULTIPLY", g.range(s.up, 0.45, 1.0), g.range(dirt, 0.36, 0.64, 0.03, 0.20)), c, (0.46, 0.41, 0.34))
    c = g.mix(bare, c, (0.26, 0.26, 0.27))
    n = s.bump(s.add((s.noise(46, 2, 0.5), 0.10), (bare, -0.6)), g.math("MULTIPLY", s.near, 0.35), 0.010)
    return s.shader(Base_Color=c, Roughness=s.add((g.range(dirt, 0.3, 0.72, 0.24, 0.46), 1.0), (bare, 0.15)), Metallic=g.mixf(bare, 0.18, 0.85), Coat_Weight=g.mixf(bare, 0.55, 0.0),
                    Coat_Roughness=g.range(dirt, 0.4, 0.75, 0.05, 0.22), Normal=n, Coat_Normal=n)


# ---------------------------------------------------------------- metal, glass, light

@surface("metal")
def _(s, g):
    """Bare metal that has been used: fine scratches, finger marks, tarnish in patches, small dents."""
    mid, dent, tarnish = s.noise(3.4, 5, 0.65), s.noise(1.8, 2, 0.5), s.noise(2.4, 6, 0.70)
    bent = g.vmath("ADD", s.p, g.vmath("SCALE", g.noise(2.0, 2, 0.5, s.p, color=True), scale=0.14))
    scratch = g.math("MULTIPLY", g.math("MAXIMUM", g.range(s.lines(bent, (150, 150, 8)), 0.64, 0.70), g.range(s.lines(bent, (10, 130, 130)), 0.66, 0.72)), g.math("MULTIPLY", g.range(mid, 0.42, 0.62), s.near))
    c = s.toward(g.range(tarnish, 0.50, 0.74, 0.0, 0.45), s.c, (0.60, 0.52, 0.44))
    c = s.toward(g.math("MULTIPLY", scratch, 0.5), c, 1.5)
    r = s.add((g.range(mid, 0.32, 0.70, 0.17, 0.42), 1.0), (scratch, 0.12), (g.range(tarnish, 0.50, 0.74), 0.12))
    return s.shader(Base_Color=c, Roughness=r, Metallic=g.range(tarnish, 0.55, 0.80, 1.0, 0.85), Normal=s.bump(s.add((dent, 1.0), (scratch, -0.03)), 0.35, 0.040))


@surface("glow")
def _(s, g):
    return g.node("ShaderNodeEmission", {"Color": s.c, "Strength": g.math("MULTIPLY", s.size, 0.42)}).outputs[0]


@surface("glass")
def _(s, g):
    f = g.node("ShaderNodeFresnel", {"IOR": 1.42}).outputs[0]
    s.m.surface_render_method = "BLENDED"                                 # laid over the picture: dithered glass is grainy in front of something bright
    return g.mixs(g.math("ADD", g.math("MULTIPLY", f, 0.9), 0.05, clamp=True), g.node("ShaderNodeBsdfTransparent", {0: s.c}), g.node("ShaderNodeBsdfAnisotropic", {"Roughness": 0.04}))


@surface("pane")
def _(s, g):
    """A window by day: dark, and the sky is reflected in it, a little crooked."""
    wave = s.noise(0.9, 2, 0.5)
    n = s.bump(wave, 0.5, 0.05)
    return s.shader(Base_Color=s.times(s.c, 0.35), Roughness=0.05, Specular_IOR_Level=0.9, Coat_Weight=1.0, Coat_Roughness=0.02, Normal=n, Coat_Normal=n)


@surface("crystal")
def _(s, g):
    """Gems from the rock and alien crystals: lit from inside towards the edges, with veils and cracks in them."""
    fr = g.node("ShaderNodeLayerWeight", {"Blend": 0.45}).outputs["Facing"]
    into = g.vmath("ADD", s.obj, g.vmath("SCALE", g.node("ShaderNodeNewGeometry").outputs["Incoming"], scale=-0.10))        # what lies behind the face moves against it
    veil = g.noise(3.0, 5, 0.66, g.vmath("ADD", into, g.comb(g.math("MULTIPLY", s.own, 9.0), 0.0, 0.0)), dist=0.8)
    crack = g.range(g.math("ABSOLUTE", g.math("SUBTRACT", g.noise(1.5, 1, 0.45, into), 0.5)), 0.0, 0.009, 1.0, 0.0)
    c = s.toward(g.range(veil, 0.36, 0.62, 0.75, 0.0), s.c, (0.30, 0.38, 0.52))
    c = g.mix(g.math("MULTIPLY", crack, 0.22), c, (1.0, 1.0, 1.0))
    return s.shader(Base_Color=c, Roughness=0.08, Coat_Weight=0.8, Coat_Roughness=0.03, Subsurface_Weight=0.4, Subsurface_Scale=0.15, Emission_Color=c, Emission_Strength=g.math("MULTIPLY", s.size, g.math("ADD", 0.35, fr)))


@surface("gem")
def _(s, g):
    """A cut stone: every facet shows another piece of the light inside, and another one as soon as it turns."""
    geo = g.node("ShaderNodeNewGeometry")
    n = geo.outputs["True Normal"]
    back = g.vmath("SCALE", geo.outputs["Incoming"], scale=-1.0)
    d = g.node("ShaderNodeVectorMath", {0: back, 1: n, "Scale": 0.45}, operation="REFRACT").outputs["Vector"]
    r = g.sep(g.node("ShaderNodeTexVoronoi", {"Scale": 2.6, "Vector": g.vmath("ADD", g.vmath("SCALE", d, scale=1.6), g.vmath("SCALE", n, scale=2.3))}).outputs["Color"])
    c = g.vmath("SCALE", s.c, scale=g.range(g.math("MULTIPLY", r[0], r[0]), 0.0, 1.0, 0.10, 1.55))
    c = g.mix(g.math("MULTIPLY", g.math("GREATER_THAN", r[1], 0.86), 0.75), c, (1.0, 1.0, 1.0))
    return s.shader(Base_Color=c, Roughness=0.05, IOR=2.1, Coat_Weight=1.0, Coat_Roughness=0.01, Emission_Color=c, Emission_Strength=0.30)


@surface("flame")
def _(s, g):
    """A tongue of fire (props.flame): thick and yellow in the middle of its foot, eaten away by noise that climbs, until only red licks are left at the tip. It keeps its colour when the camera is
    opened wide at night. glow: how far up we are, 0 at the foot .. 1 at the tip. own: how high the flame is, in metres."""
    import bpy
    M = g.math
    tm, eye = (g.node("ShaderNodeValue", name=n, label=n).outputs[0] for n in ("time", "eye"))
    tm.driver_add("default_value").driver.expression = "frame / 24"       # wherever it burns: nobody has to bake it
    d = eye.driver_add("default_value").driver
    v = d.variables.new()
    v.name, v.targets[0].id_type = "e", "SCENE"
    v.targets[0].id, v.targets[0].data_path = bpy.context.scene, "view_settings.exposure"
    d.expression = "pow(2, -e)"
    up, high = s.size, s.own
    seed = M("MULTIPLY", M("FRACT", M("MULTIPLY", high, 917.31)), 10.0)
    rise = M("DIVIDE", tm, M("POWER", high, 0.35))                        # small flames flicker faster
    p = g.vmath("SCALE", s.obj, scale=M("DIVIDE", 1.0, high))
    lick = lambda k, fast, wide, tall: g.range(g.noise(1.0, 3, 0.55, g.vmath("ADD", g.vmath("MULTIPLY", p, (wide, wide, tall)), g.comb(seed, M("MULTIPLY", rise, 0.35 * k), M("MULTIPLY", rise, -fast * tall))), dist=0.5), 0.28, 0.72, 0.0, 1.0)
    n = g.mixf(0.40, lick(1.0, 1.55, 4.4, 1.35), lick(2.0, 2.1, 10.0, 3.2))
    face = M("SUBTRACT", 1.0, g.node("ShaderNodeLayerWeight", {"Blend": 0.5}).outputs["Facing"])                             # 1 where we look at the middle of it, 0 at its outline
    e = M("SUBTRACT", M("MULTIPLY", g.range(face, 0.0, 1.0, smooth=True), 1.20), M("MULTIPLY", n, M("ADD", 0.30, M("MULTIPLY", up, 1.70))))
    a = M("MULTIPLY", g.range(e, 0.0, 0.50, smooth=True), g.range(M("SUBTRACT", up, M("MULTIPLY", M("SUBTRACT", n, 0.5), 0.14)), 0.0, 0.30, smooth=True))
    hot = M("SUBTRACT", M("MULTIPLY", e, 1.25), M("MULTIPLY", up, 0.45))
    c = g.mix(g.range(hot, -0.10, 0.45, smooth=True), g.vmath("MULTIPLY", s.c, (0.95, 0.30, 0.16)), s.c)
    c = g.mix(g.range(hot, 0.40, 0.95, 0.0, 0.55, smooth=True), c, (1.0, 0.74, 0.20))
    back = g.node("ShaderNodeNewGeometry").outputs["Backfacing"]
    s.m.surface_render_method = "BLENDED"
    a = M("MULTIPLY", a, M("SUBTRACT", 1.0, back))
    thru = M("SUBTRACT", 1.0, M("MULTIPLY", a, 0.55))                      # half of what is behind still shines through: tongues in front of each other melt into one fire
    return g.node("ShaderNodeAddShader", {0: g.node("ShaderNodeBsdfTransparent", {"Color": g.comb(thru, thru, thru)}), 1: g.node("ShaderNodeEmission", {"Color": c, "Strength": M("MULTIPLY", M("MULTIPLY", eye, a), g.range(hot, 0.0, 1.0, 0.50, 0.92))})}).outputs[0]


# ---------------------------------------------------------------- wood

def timber(s, g, x):
    """Sawn wood, its grain along the axis x (0, 1, 2): rings of the tree, fibres, pores, here and there a knot. Every board comes from another place in the trunk."""
    P = g.sep(g.vmath("SCALE", s.obj, scale=g.math("DIVIDE", s.size, 3.0)))   # in metres for a thing of common size
    L, a, b = P[x], P[(x + 1) % 3], P[(x + 2) % 3]
    at = g.comb(a, b, g.math("ADD", L, g.math("MULTIPLY", s.own, 23.7)))
    v = g.node("ShaderNodeTexVoronoi", {"Scale": 1.0, "Vector": g.vmath("ADD", g.vmath("MULTIPLY", at, (4.2, 4.2, 1.25)), g.comb(g.math("MULTIPLY", s.own, 5.1), 0.0, 0.0))})
    has = g.math("GREATER_THAN", g.sep(v.outputs["Color"])[0], 0.66)
    around = g.math("MULTIPLY", g.range(v.outputs["Distance"], 0.03, 0.46, 1.0, 0.0, smooth=True), has)          # the grain flows round a knot
    knot = g.math("MULTIPLY", g.range(v.outputs["Distance"], 0.05, 0.13, 1.0, 0.0, smooth=True), has)
    bend = g.noise(1.0, 3, 0.55, g.vmath("MULTIPLY", at, (3.0, 3.0, 0.9)))
    back = lambda v, off, w: g.math("PINGPONG", g.math("ADD", v, g.math("ADD", g.math("MULTIPLY", off, w), 200.0 * w)), w)   # there and back again: the heart of the tree is never far
    A = g.math("ADD", g.math("SUBTRACT", back(a, s.any(1), 0.34), 0.15), g.math("MULTIPLY", g.math("SUBTRACT", bend, 0.5), 0.11))
    B = g.math("ADD", g.math("ADD", g.math("MULTIPLY", back(b, s.any(4), 0.34), 0.5), 0.05), g.math("MULTIPLY", g.math("PINGPONG", L, 1.5), g.math("MULTIPLY", g.math("SUBTRACT", s.any(2), 0.5), 0.10)))
    r = g.math("ADD", g.math("MULTIPLY", g.math("SQRT", g.math("ADD", g.math("MULTIPLY", A, A), g.math("MULTIPLY", B, B))), 62.0), g.math("MULTIPLY", around, 2.6))
    ring = g.math("FRACT", r)
    late = g.math("MULTIPLY", g.range(ring, 0.25, 0.90, smooth=True), g.range(ring, 0.92, 1.0, 1.0, 0.0))           # the dark end of a year
    late = g.math("MULTIPLY", late, g.range(g.noise(1.0, 2, 0.5, g.comb(g.math("FLOOR", r), s.own, 0.0)), 0.3, 0.7, 0.35, 1.0))
    fibre = g.noise(1.0, 4, 0.66, g.vmath("MULTIPLY", at, (120, 120, 3.4)))
    pore = g.math("MULTIPLY", g.range(g.noise(1.0, 2, 0.5, g.vmath("MULTIPLY", at, (260, 260, 10))), 0.62, 0.70), s.near)
    c = g.vmath("SCALE", s.c, scale=g.range(s.any(3), 0, 1, 0.84, 1.14))
    c = s.toward(g.math("MULTIPLY", late, 0.72), c, (0.55, 0.43, 0.33))
    c = s.toward(g.range(fibre, 0.34, 0.68, 0.42, 0.0), c, (0.62, 0.54, 0.47))
    c = s.toward(g.math("MULTIPLY", pore, 0.50), c, (0.40, 0.32, 0.27))
    c = s.toward(g.math("MULTIPLY", knot, 0.85), c, (0.30, 0.20, 0.15))
    h = s.add((late, 0.30), (fibre, 0.55), (pore, -0.45), (knot, -0.5))
    return c, h, s.add((g.range(fibre, 0.3, 0.7, 0.68, 0.50), 1.0), (late, -0.08))


@surface("wood")
def _(s, g):
    c, h, r = timber(s, g, 2)
    return s.shader(Base_Color=c, Roughness=r, Specular_IOR_Level=0.35, Normal=s.bump(h, 0.40, 0.012))


@surface("plank")
def _(s, g):
    """Wood whose grain runs along x."""
    c, h, r = timber(s, g, 0)
    return s.shader(Base_Color=c, Roughness=r, Specular_IOR_Level=0.35, Normal=s.bump(h, 0.40, 0.012))


@surface("joist")
def _(s, g):
    """Wood whose grain runs along y."""
    c, h, r = timber(s, g, 1)
    return s.shader(Base_Color=c, Roughness=r, Specular_IOR_Level=0.35, Normal=s.bump(h, 0.40, 0.012))


@surface("polish")
def _(s, g):
    """Wood under varnish: a guitar, a good table."""
    c, h, r = timber(s, g, 2)
    smear = s.noise(4.0, 4, 0.65)
    return s.shader(Base_Color=c, Roughness=0.42, Specular_IOR_Level=0.4, Coat_Weight=0.75, Coat_Roughness=g.range(smear, 0.38, 0.72, 0.05, 0.18), Normal=s.bump(h, 0.12, 0.012))


def bark(s, g, x):
    """Bark along the axis x: long ridges with torn furrows between them, moss."""
    P = g.sep(s.obj)
    at = g.comb(P[(x + 1) % 3], P[(x + 2) % 3], P[x])
    q = g.vmath("ADD", at, g.vmath("SCALE", g.vmath("SUBTRACT", g.noise(2.6, 4, 0.65, g.vmath("MULTIPLY", at, (1.0, 1.0, 0.6)), color=True), (0.5, 0.5, 0.5)), scale=0.34))
    grain = g.noise(1.0, 6, 0.70, g.vmath("MULTIPLY", q, (15.0, 15.0, 2.2)))
    e = g.node("ShaderNodeTexVoronoi", {"Scale": 1.0, "Vector": g.vmath("MULTIPLY", q, (8.0, 8.0, 1.15))}, feature="DISTANCE_TO_EDGE").outputs["Distance"]
    ridge = g.range(s.add((e, 1.0), (grain, 0.22)), 0.07, 0.36, smooth=True)
    c = s.toward(g.range(ridge, 0.0, 0.75, 0.80, 0.0), s.c, (0.36, 0.29, 0.26))
    c = s.toward(g.range(grain, 0.36, 0.64, 0.60, 0.0), c, (0.50, 0.44, 0.41))
    c = s.toward(g.range(g.noise(0.9, 4, 0.6, at), 0.42, 0.66, 0.0, 0.40), c, (1.18, 1.14, 1.08))
    moss = g.math("MULTIPLY", g.range(g.noise(1.5, 5, 0.65, at), 0.52, 0.66), g.range(g.noise(24, 3, 0.7, at), 0.40, 0.60))
    c = g.mix(g.math("MULTIPLY", moss, 0.40), c, (0.10, 0.15, 0.045))
    return s.shader(Base_Color=c, Roughness=0.88, Specular_IOR_Level=0.2, Normal=g.bump(s.add((ridge, 1.0), (grain, 0.55)), 0.8, 0.05))


@surface("bark")
def _(s, g):
    return bark(s, g, 2)


@surface("log")
def _(s, g):
    """Bark of a trunk that lies along x."""
    return bark(s, g, 0)


@surface("stump")
def _(s, g):
    """Sawn across: years, cracks from the heart outwards, saw marks. The trunk lies along x."""
    P = g.sep(s.q)
    d = g.vmath("LENGTH", g.comb(0.0, P[1], g.math("SUBTRACT", P[2], 0.564)))
    wob = g.noise(3.0, 4, 0.6, s.q)
    year = g.math("FRACT", g.math("MULTIPLY", g.math("ADD", d, g.math("MULTIPLY", wob, 0.10)), 26.0))
    c = s.toward(g.math("MULTIPLY", g.range(year, 0.2, 0.95), 0.60), s.c, (0.62, 0.46, 0.33))
    c = s.toward(g.range(d, 0.30, 0.52, 0.0, 0.55), c, (0.70, 0.55, 0.42))
    c = s.toward(g.range(g.noise(22.0, 4, 0.7, s.q), 0.35, 0.65, 0.30, 0.0), c, 0.6)
    return s.shader(Base_Color=c, Roughness=0.82, Specular_IOR_Level=0.25, Normal=s.bump(s.add((year, 0.5), (wob, 1.0)), 0.4, 0.02))


# ---------------------------------------------------------------- stone, clay, walls

@surface("stone")
def _(s, g):
    """A stone from the field: grains of several minerals, fine cracks, broken faces, lichen."""
    p = g.vmath("SCALE", s.p, scale=1 / 3)
    big, mid, fine = g.noise(1.4, 5, 0.6, p), g.noise(5.5, 5, 0.66, p), g.noise(30.0, 4, 0.74, p)
    w = g.vmath("ADD", p, g.vmath("SCALE", g.noise(2.4, 4, 0.6, p, color=True), scale=0.32))
    e = g.node("ShaderNodeTexVoronoi", {"Scale": 2.1, "Vector": w}, feature="DISTANCE_TO_EDGE").outputs["Distance"]
    crack = g.math("MULTIPLY", g.range(e, 0.0, 0.030, 1.0, 0.0, smooth=True), g.range(g.noise(1.9, 3, 0.6, p), 0.47, 0.58))
    bit = g.sep(g.node("ShaderNodeTexVoronoi", {"Scale": 105.0, "Vector": p}).outputs["Color"])
    c = s.toward(g.range(big, 0.35, 0.66, 0.80, 0.0), s.c, (0.64, 0.66, 0.70))
    c = s.toward(g.range(mid, 0.40, 0.66, 0.0, 0.45), c, (0.74, 0.68, 0.60))
    k = g.math("MULTIPLY", g.math("SUBTRACT", bit[0], 0.5), g.math("MULTIPLY", s.near, 0.50))
    c = g.vmath("SCALE", c, scale=g.math("ADD", 1.0, k))
    c = g.mix(g.math("MULTIPLY", g.math("GREATER_THAN", bit[1], 0.90), g.math("MULTIPLY", s.near, 0.55)), c, (0.045, 0.045, 0.05))      # mica
    c = s.toward(g.math("MULTIPLY", g.math("LESS_THAN", bit[1], 0.07), g.math("MULTIPLY", s.near, 0.7)), c, 1.7)                        # quartz
    li = g.math("MULTIPLY", g.range(g.noise(3.4, 6, 0.72, g.vmath("ADD", p, (7.3, 1.1, 4.0))), 0.585, 0.625), g.range(s.up, -0.3, 0.5))
    c = g.mix(g.math("MULTIPLY", li, 0.62), c, g.mix(g.range(mid, 0.4, 0.6), (0.34, 0.36, 0.24), (0.46, 0.43, 0.30)))
    c = s.toward(g.math("MULTIPLY", crack, 0.80), c, 0.25)
    h = s.add((big, 1.0), (mid, 0.65), (g.math("MULTIPLY", fine, s.near), 0.30), (crack, -0.45), (li, 0.05))
    return s.shader(Base_Color=c, Roughness=g.range(fine, 0.3, 0.7, 0.74, 0.92), Specular_IOR_Level=0.30, Normal=g.bump(h, 0.85, g.math("DIVIDE", 0.20, s.real)))


@surface("concrete")
def _(s, g):
    """Kerbs, steps, flat roofs: pores, water stains, hairline cracks."""
    p = s.obj
    stain, mid, fine = g.noise(0.9, 5, 0.66, p), g.noise(6.0, 5, 0.68, p), g.noise(42.0, 4, 0.74, p)
    pore = s.spots(26, 0.30, 0.20, 0.04, p)
    c = s.toward(g.range(stain, 0.42, 0.70, 0.0, 0.60), s.c, (0.66, 0.62, 0.56))
    c = s.toward(g.range(mid, 0.36, 0.62, 0.34, 0.0), c, 0.55)
    c = s.toward(g.math("MULTIPLY", pore, g.math("MULTIPLY", s.near, 0.6)), c, 0.35)
    return s.shader(Base_Color=c, Roughness=g.range(mid, 0.3, 0.7, 0.72, 0.92), Specular_IOR_Level=0.30, Normal=g.bump(s.add((mid, 0.5), (fine, 0.4), (pore, -0.6)), g.math("MULTIPLY", s.near, 0.55), 0.016))


@surface("worn")
def _(s, g):
    """Paint on a road: tyres have rubbed it off in places, the stones of the road show through."""
    wear, bit = g.noise(2.2, 6, 0.72, s.obj), g.noise(38.0, 3, 0.7, s.obj)
    off = g.range(s.add((wear, 0.62), (bit, 0.38)), 0.535, 0.585)
    c = g.mix(g.math("MULTIPLY", off, 0.85), s.toward(g.range(wear, 0.36, 0.60, 0.0, 0.4), s.c, 0.62), (0.075, 0.077, 0.082))
    return s.shader(Base_Color=c, Roughness=0.80, Specular_IOR_Level=0.3, Normal=g.bump(bit, g.math("MULTIPLY", s.near, 0.45), 0.008))


@surface("earth")
def _(s, g):
    """Loose earth in a pot or round a tree."""
    v = g.node("ShaderNodeTexVoronoi", {"Scale": 15.0, "Vector": g.vmath("ADD", s.p, g.vmath("SCALE", g.noise(9.0, 3, 0.6, s.p, color=True), scale=0.05))})
    tone, d = g.sep(v.outputs["Color"])[0], v.outputs["Distance"]
    c = g.vmath("SCALE", s.c, scale=g.range(tone, 0, 1, 0.60, 1.45))
    c = s.toward(g.range(d, 0.35, 0.80, 0.0, 0.85), c, 0.25)
    return s.shader(Base_Color=c, Roughness=0.95, Specular_IOR_Level=0.15, Normal=s.bump(s.add((d, -1.0), (s.noise(46, 4, 0.75), 0.4)), 0.9, 0.05))


@surface("brick")
def _(s, g):
    """A wall of bricks, painted or bare: no brick has quite the tone of the next, rain has left its marks. One size is a metre here (glow=1)."""
    edge, r, u, v = s.tiles(0.40, 0.135)
    rough = g.noise(9.0, 4, 0.7, s.q)
    edge = g.math("ADD", edge, g.math("MULTIPLY", g.math("SUBTRACT", rough, 0.5), 0.012))
    joint = g.range(edge, 0.005, 0.013, 1.0, 0.0, smooth=True)
    c = g.vmath("SCALE", s.c, scale=g.range(r[0], 0, 1, 0.74, 1.20))
    c = s.toward(g.math("MULTIPLY", g.math("GREATER_THAN", r[1], 0.86), 0.70), c, (0.55, 0.50, 0.52))
    c = g.mix(g.math("MULTIPLY", joint, 0.75), c, g.mix(0.62, s.times(s.c, 0.8), (0.42, 0.39, 0.35)))
    rain = g.noise(1.0, 5, 0.66, g.comb(g.math("MULTIPLY", u, 1.7), g.math("MULTIPLY", v, 0.22), 0.0))
    c = s.toward(g.range(rain, 0.48, 0.74, 0.0, 0.62), c, (0.56, 0.53, 0.50))
    c = g.mix(g.math("MULTIPLY", g.range(g.noise(0.9, 5, 0.7, s.q), 0.58, 0.74), 0.22), c, (0.66, 0.62, 0.56))
    h = s.add((joint, -0.8), (rough, 0.30), (r[2], 0.18))
    return s.shader(Base_Color=c, Roughness=0.86, Specular_IOR_Level=0.28, Normal=g.bump(h, g.math("MULTIPLY", s.near, 0.75), g.math("DIVIDE", 0.016, s.real)))


def glazed(s, g, wheel):
    pool, wob = s.noise(3.0, 4, 0.6), s.noise(2.0, 3, 0.55)
    c = s.toward(g.range(pool, 0.40, 0.66, 0.0, 0.55), s.c, (0.60, 0.64, 0.72))
    h = [(wob, 1.0), (pool, 0.25)]
    if wheel:
        ring = g.math("SINE", g.math("ADD", g.math("MULTIPLY", g.sep(s.q)[2], 74.0), g.math("MULTIPLY", wob, 9.0)))
        c = s.toward(g.range(ring, -0.2, 1.0, 0.0, 0.16), c, 1.45)
        h.append((ring, 0.045))
    c = s.toward(g.math("MULTIPLY", s.spots(27, 0.16, 0.13, 0.03), 0.62 if wheel else 0.35), c, (0.30, 0.22, 0.18))
    n = s.bump(s.add(*h), 0.55, 0.030)
    return s.shader(Base_Color=c, Roughness=g.range(pool, 0.3, 0.7, 0.24, 0.12), Specular_IOR_Level=0.55, Coat_Weight=0.65, Coat_Roughness=0.045, Subsurface_Weight=0.06, Subsurface_Scale=0.02, Normal=n, Coat_Normal=n)


@surface("ceramic")
def _(s, g):
    """Glazed pottery: rings from the potter's wheel, glaze that pooled darker here and thinner there, tiny specks, a clear wet shine."""
    return glazed(s, g, True)


@surface("tile")
def _(s, g):
    """The same glaze on something pressed in a mould: wall tiles, plates."""
    return glazed(s, g, False)


@surface("clay")
def _(s, g):
    """Unglazed clay, a flower pot: rings, pores, white blooms of lime, a dark damp foot."""
    p = s.p
    ring = g.math("SINE", g.math("ADD", g.math("MULTIPLY", g.sep(s.q)[2], 60.0), g.math("MULTIPLY", s.noise(1.6, 3), 8.0)))
    lime, fine, stain = s.noise(2.6, 6, 0.72), s.noise(50, 4, 0.74), s.noise(1.2, 4, 0.6)
    c = s.toward(g.range(stain, 0.40, 0.68, 0.0, 0.50), s.c, (0.66, 0.56, 0.50))
    c = s.toward(g.range(fine, 0.35, 0.65, 0.25, 0.0), c, 0.55)
    c = g.mix(g.range(lime, 0.52, 0.74, 0.0, 0.26), c, (0.72, 0.62, 0.54))
    return s.shader(Base_Color=c, Roughness=0.90, Specular_IOR_Level=0.22, Normal=s.bump(s.add((ring, 0.10), (fine, g.math("MULTIPLY", s.near, 0.30)), (s.spots(30, 0.25, 0.16, 0.04, p), -0.25)), 0.55, 0.018))


# ---------------------------------------------------------------- paper, cloth, leather

@surface("cardboard")
def _(s, g):
    """Brown board of a parcel: the flutes inside show as faint stripes, fibres, stains, rubbed places."""
    u, v = s.uv
    flute = g.math("SINE", g.math("MULTIPLY", u, 190.0))
    fib = g.math("MAXIMUM", s.lines(s.p, (70, 70, 9), 3, 0.65), s.lines(s.p, (9, 70, 70), 3, 0.65))
    stain, rub = s.noise(1.7, 4, 0.62), s.noise(7.0, 6, 0.72)
    c = s.toward(g.range(fib, 0.45, 0.72, 0.0, 0.34), s.c, (0.62, 0.52, 0.42))
    c = s.toward(g.range(flute, -1, 1, 0.0, 0.13), c, 0.45)
    c = s.toward(g.range(stain, 0.48, 0.72, 0.0, 0.45), c, (0.68, 0.58, 0.48))
    c = s.toward(g.range(rub, 0.62, 0.72, 0.0, 0.35), c, 1.45)
    return s.shader(Base_Color=c, Roughness=0.90, Specular_IOR_Level=0.20, Normal=s.bump(s.add((flute, 0.10), (fib, 0.35), (stain, 0.7)), 0.45, 0.012))


@surface("carton")
def _(s, g):
    """Printed board of a milk carton: a thin wax shine, soft dents, scuffs that show the white fibres."""
    dent, fine, wear = s.noise(2.3, 3, 0.55), s.noise(70, 3, 0.7), s.noise(8.0, 6, 0.76)
    scuff = g.math("MULTIPLY", g.range(wear, 0.615, 0.680), g.range(s.noise(1.9, 3), 0.42, 0.60))
    c = s.toward(g.range(dent, 0.34, 0.66, 0.16, 0.0), s.c, 0.45)
    c = g.mix(g.math("MULTIPLY", scuff, 0.50), c, (0.80, 0.78, 0.74))
    n = s.bump(s.add((dent, 1.0), (fine, g.math("MULTIPLY", s.near, 0.020)), (scuff, -0.03)), 0.50, 0.050)
    return s.shader(Base_Color=c, Roughness=s.add((g.range(fine, 0.3, 0.7, 0.38, 0.50), 1.0), (scuff, 0.30)), Coat_Weight=0.14, Coat_Roughness=0.22, Normal=n)


@surface("paper")
def _(s, g):
    """Old paper: fibres, brown stains, a little light comes through."""
    fib = g.math("MAXIMUM", s.lines(s.p, (60, 60, 14), 3, 0.65), s.lines(s.p, (14, 60, 60), 3, 0.65))
    stain, crease = s.noise(3.2, 5, 0.68), s.noise(2.4, 3, 0.55)
    c = s.toward(g.range(fib, 0.45, 0.72, 0.0, 0.20), s.c, (0.72, 0.62, 0.50))
    c = s.toward(g.range(stain, 0.54, 0.72, 0.0, 0.55), c, (0.74, 0.60, 0.42))
    b = s.shader(Base_Color=c, Roughness=0.88, Specular_IOR_Level=0.18, Normal=s.bump(s.add((crease, 1.0), (fib, 0.12)), 0.35, 0.020))
    return g.mixs(0.12, b, g.node("ShaderNodeBsdfTranslucent", {"Color": c}))


@surface("pages")
def _(s, g):
    """The cut edge of a book: hundreds of sheets."""
    line = g.noise(1.0, 3, 0.7, g.comb(0.0, g.math("MULTIPLY", g.sep(s.q)[1], 210.0), 0.0))
    c = s.toward(g.range(line, 0.35, 0.62, 0.55, 0.0), s.c, (0.55, 0.46, 0.36))
    return s.shader(Base_Color=c, Roughness=0.90, Specular_IOR_Level=0.18, Normal=s.bump(line, 0.45, 0.010))


def creased(s, g, dots):
    u, v = s.uv
    a, b = g.math("MULTIPLY", g.math("ADD", u, v), 7.5), g.math("MULTIPLY", g.math("SUBTRACT", u, v), 7.5)
    d = g.vmath("LENGTH", g.comb(g.math("SUBTRACT", g.math("FRACT", a), 0.5), g.math("SUBTRACT", g.math("FRACT", b), 0.5), 0.0))
    dot = g.range(d, 0.150, 0.175, 1.0, 0.0)
    w = g.vmath("ADD", s.p, g.vmath("SCALE", g.noise(2.0, 3, 0.6, s.p, color=True), scale=0.30))
    fold = g.node("ShaderNodeTexVoronoi", {"Scale": 2.6, "Vector": w}).outputs["Distance"]
    c = g.mix(g.math("MULTIPLY", dot, 0.80 * dots), s.c, g.mix(0.72, s.c, (0.95, 0.93, 0.90)))
    c = s.toward(g.range(fold, 0.2, 0.8, 0.0, 0.18), c, 0.5)
    n = s.bump(s.add((fold, 1.0), (s.noise(5.0, 3), 0.4)), 0.40, 0.040)
    return s.shader(Base_Color=c, Roughness=g.range(s.noise(4.0), 0.3, 0.7, 0.24, 0.40), Coat_Weight=0.30, Coat_Roughness=0.12, Normal=n, Coat_Normal=n)


@surface("wrap")
def _(s, g):
    """Gift paper: printed dots, sharp little creases, a silky shine."""
    return creased(s, g, 1.0)


@surface("foil")
def _(s, g):
    """The paper round a sweet."""
    return creased(s, g, 0.0)


@surface("ribbon")
def _(s, g):
    """Satin: threads so fine that one only sees how they turn the light."""
    thread, wave = s.lines(s.p, (240, 240, 240), 1), s.noise(3.0, 3)
    c = s.toward(g.range(wave, 0.35, 0.65, 0.22, 0.0), s.c, 0.45)
    return s.shader(Base_Color=c, Roughness=0.34, Anisotropic=0.6, Sheen_Weight=0.35, Sheen_Roughness=0.3, Normal=s.bump(s.add((thread, g.math("MULTIPLY", s.near, 0.10)), (wave, 1.0)), 0.35, 0.020))


def fibres(s, g, scale):
    """Straw lying side by side: single stalks that differ in tone, darker gaps, some grey, some still green."""
    f, big = s.lines(s.obj, scale, 3, 0.62), s.noise(2.0, 4, 0.62)
    tone = g.sep(g.noise(0.55, 2, 0.5, g.vmath("MULTIPLY", s.obj, scale), color=True))
    c = s.toward(g.range(f, 0.30, 0.56, 0.90, 0.0), s.c, (0.34, 0.26, 0.17))
    c = g.mix(g.range(tone[1], 0.46, 0.66, 0.0, 0.45), c, g.mix(0.6, s.c, (0.86, 0.72, 0.42)))
    c = g.mix(g.range(tone[2], 0.54, 0.70, 0.0, 0.40), c, (0.34, 0.27, 0.15))
    c = s.toward(g.range(big, 0.40, 0.66, 0.0, 0.40), c, 0.62)
    return s.shader(Base_Color=c, Roughness=0.72, Specular_IOR_Level=0.3, Normal=g.bump(s.add((f, 1.0), (big, 0.4)), 0.9, 0.035))


@surface("thatch")
def _(s, g):
    """A straw roof whose ridge runs along x."""
    return fibres(s, g, (58.0, 2.6, 2.6))


@surface("hay")
def _(s, g):
    """A stack of straw: the stalks hang down all round."""
    return fibres(s, g, (34.0, 34.0, 2.2))


@surface("cloth")
def _(s, g):
    """Woven cloth: threads, soft waves, a little fuzz at the rim."""
    h, fuzz, fold = s.weave(46.0), s.noise(90, 3, 0.7), s.noise(2.2, 3, 0.55)
    c = s.toward(g.range(fold, 0.34, 0.66, 0.24, 0.0), s.c, 0.5)
    c = s.times(c, g.mix(s.near, (0.90, 0.89, 0.89), g.mix(g.range(h, 0.05, 0.75), (0.58, 0.54, 0.53), (1.12, 1.12, 1.12))))
    c = s.toward(g.range(fuzz, 0.35, 0.68, 0.16, 0.0), c, 0.6)
    n = s.bump(s.add((g.math("MULTIPLY", h, s.near), 0.40), (fuzz, 0.12), (fold, 1.0)), 0.55, 0.022)
    return s.shader(Base_Color=c, Roughness=0.90, Specular_IOR_Level=0.22, Sheen_Weight=0.40, Sheen_Roughness=0.4, Normal=n)


@surface("napkin")
def _(s, g):
    """Checked cloth so near that one sees the threads (it lies 9 degrees round)."""
    obj = s.obj
    q = g.sep(g.vmath("SCALE", g.node("ShaderNodeVectorRotate", {"Vector": obj, "Angle": -0.157}, rotation_type="Z_AXIS").outputs[0], scale=26.0))
    wob = g.math("MULTIPLY", g.math("SUBTRACT", g.noise(1.7, 3, 0.6, obj), 0.5), 2.2)
    u, v = g.math("ADD", q[0], wob), g.math("ADD", q[1], wob)
    fu, fv = (g.math("SINE", g.math("MULTIPLY", g.math("FRACT", w), 3.14159)) for w in (u, v))
    over = g.math("MODULO", g.math("ADD", g.math("FLOOR", u), g.math("ADD", g.math("FLOOR", v), 400.0)), 2.0)
    h = g.mixf(over, g.math("MULTIPLY", fu, g.math("ADD", 0.45, g.math("MULTIPLY", fv, 0.55))), g.math("MULTIPLY", fv, g.math("ADD", 0.45, g.math("MULTIPLY", fu, 0.55))))
    near = g.range(g.node("ShaderNodeCameraData").outputs["View Distance"], 5.0, 16.0, 1.0, 0.0)
    fuzz = g.noise(150.0, 3, 0.7, obj)
    c = s.toward(g.range(g.noise(5.0, 4, 0.6, obj), 0.35, 0.68, 0.12, 0.0), s.c, 0.0)
    c = g.mix(g.math("MULTIPLY", near, 0.50), c, g.mix(1.0, c, g.mix(g.range(h, 0.05, 0.75), (0.40, 0.36, 0.36), (1.12, 1.12, 1.12)), "MULTIPLY"))
    return s.shader(Base_Color=c, Roughness=0.92, Specular_IOR_Level=0.2, Sheen_Weight=0.45, Sheen_Roughness=0.4, Normal=g.bump(g.math("ADD", g.math("MULTIPLY", h, near), g.math("MULTIPLY", fuzz, 0.35)), 0.55, 0.020))


@surface("leather")
def _(s, g):
    """Pebbled leather with scuffs: a football, a saddle, an old case."""
    v = g.node("ShaderNodeTexVoronoi", {"Scale": 52.0, "Vector": s.p}).outputs["Distance"]
    wear, dirt = s.noise(5.0, 6, 0.74), s.noise(2.0, 5, 0.66)
    c = s.toward(g.range(dirt, 0.46, 0.72, 0.0, 0.50), s.c, (0.66, 0.56, 0.44))
    c = g.mix(g.range(wear, 0.60, 0.70, 0.0, 0.45), c, (0.24, 0.20, 0.155))
    c = s.toward(g.range(v, 0.30, 0.75, 0.0, g.math("MULTIPLY", s.near, 0.35)), c, 0.45)
    return s.shader(Base_Color=c, Roughness=g.range(wear, 0.35, 0.70, 0.40, 0.66), Coat_Weight=0.12, Coat_Roughness=0.3, Normal=s.bump(s.add((v, g.math("MULTIPLY", s.near, -0.5)), (dirt, 0.4)), 0.45, 0.014))


# ---------------------------------------------------------------- what grows

@surface("soft")
def _(s, g):
    """Flesh of plants, cheese, wax: light goes in a little way."""
    big, mid, fine = g.noise(5.0, 4, 0.6, s.obj), s.noise(6.0, 4, 0.65), s.noise(55, 3, 0.7)
    c = s.toward(g.range(big, 0.35, 0.68, 0.10, 0.0), s.c, 0.0)
    c = s.toward(g.range(mid, 0.38, 0.66, 0.26, 0.0), c, (0.74, 0.62, 0.48))
    n = s.bump(s.add((mid, 0.8), (g.math("MULTIPLY", fine, s.near), 0.12)), 0.40, 0.014)
    return s.shader(Base_Color=c, Roughness=g.range(mid, 0.3, 0.7, 0.36, 0.52), Coat_Weight=0.14, Coat_Roughness=0.24, Subsurface_Weight=0.30, Subsurface_Scale=0.05, Subsurface_Radius=(1.0, 0.45, 0.3), Normal=n)


def leafy(s, g, through, dry=0.0):
    n = g.noise(5.0, 4, 0.6, s.obj)
    q = s.toward(g.range(n, 0.35, 0.68, 0.22, 0.0), s.c, 0.0)
    far = g.node("ShaderNodeCameraData").outputs["View Distance"]
    v, near = g.attr("glow", "Fac"), g.range(far, 4.0, 13.0, 1.0, 0.0)      # glow: how far across the blade, -1..1
    vein = g.math("MULTIPLY", g.math("ADD", g.math("MULTIPLY", g.math("SINE", g.math("ADD", g.math("MULTIPLY", v, 46.0), g.math("MULTIPLY", n, 5.0))), 0.5), 0.5), near)
    rib = g.math("MULTIPLY", g.range(g.math("ABSOLUTE", v), 0.02, 0.09, 1.0, 0.0), near)
    q = g.mix(g.math("MULTIPLY", rib, 0.45), g.mix(g.math("MULTIPLY", vein, 0.55), q, g.mix(1.0, q, (0.62, 0.72, 0.55), "MULTIPLY")), g.mix(0.45, q, (0.75, 0.88, 0.42) if not dry else (0.70, 0.52, 0.28)))
    if dry:
        q = g.mix(g.range(g.noise(9.0, 5, 0.7, s.obj), 0.50, 0.66, 0.0, 0.7), q, s.times(q, (0.36, 0.26, 0.20)))
    b = s.shader(Base_Color=q, Roughness=0.46 + 0.25 * dry, Specular_IOR_Level=0.35, Normal=g.bump(g.math("ADD", g.math("MULTIPLY", vein, -0.5), rib), 0.35, 0.012))
    s.m.use_transparent_shadow = False
    b = g.mixs(0.36 - 0.12 * dry, b, g.node("ShaderNodeBsdfTranslucent", {"Color": g.mix(0.45, q, through)}))
    return g.mixs(g.range(far, 0.30, 0.60, 1.0, 0.0, smooth=True), b, g.node("ShaderNodeBsdfTransparent"))      # a blade right in front of the lens would hide the whole picture


@surface("leaf")
def _(s, g):
    return leafy(s, g, (0.50, 0.72, 0.10))


@surface("dryleaf")
def _(s, g):
    """A leaf in autumn: brown blotches, less light comes through."""
    return leafy(s, g, (0.62, 0.30, 0.06), 1.0)


@surface("petal")
def _(s, g):
    """Petals: fine veins from the heart outwards, velvet, the light shines through."""
    big, vein = s.noise(4.0, 3), s.lines(s.p, (34, 34, 5), 3, 0.6)
    c = s.toward(g.range(vein, 0.40, 0.66, 0.30, 0.0), s.c, (0.72, 0.55, 0.62))
    c = s.toward(g.range(big, 0.35, 0.68, 0.14, 0.0), c, 0.4)
    b = s.shader(Base_Color=c, Roughness=0.62, Specular_IOR_Level=0.25, Sheen_Weight=0.35, Sheen_Roughness=0.35, Normal=s.bump(s.add((vein, 0.35), (big, 1.0)), 0.35, 0.018))
    return g.mixs(0.34, b, g.node("ShaderNodeBsdfTranslucent", {"Color": c}))


@surface("cap")
def _(s, g):
    """The cap of a toadstool: a thin damp skin, paler where it is stretched, small scars."""
    big, mid = s.noise(1.6, 4, 0.6), s.noise(9.0, 5, 0.70)
    c = s.toward(g.range(big, 0.36, 0.62, 0.45, 0.0), s.c, (0.62, 0.46, 0.44))
    c = g.mix(g.range(mid, 0.56, 0.72, 0.0, 0.26), c, g.mix(0.5, s.c, (0.95, 0.70, 0.42)))
    n = s.bump(s.add((big, 1.0), (mid, 0.35)), 0.40, 0.030)
    return s.shader(Base_Color=c, Roughness=g.range(mid, 0.3, 0.7, 0.26, 0.48), Coat_Weight=0.20, Coat_Roughness=0.16, Subsurface_Weight=0.20, Subsurface_Scale=0.04, Subsurface_Radius=(1.0, 0.35, 0.2), Normal=n, Coat_Normal=n)


@surface("stalk")
def _(s, g):
    """The stem of a mushroom: fibres from bottom to top, brown where it was touched."""
    fib, big = s.lines(s.p, (26, 26, 2.6), 4, 0.66), s.noise(2.2, 4, 0.62)
    c = s.toward(g.range(fib, 0.38, 0.62, 0.45, 0.0), s.c, (0.72, 0.60, 0.46))
    c = s.toward(g.range(big, 0.48, 0.70, 0.0, 0.50), c, (0.74, 0.62, 0.46))
    return s.shader(Base_Color=c, Roughness=0.72, Specular_IOR_Level=0.25, Subsurface_Weight=0.25, Subsurface_Scale=0.04, Subsurface_Radius=(1.0, 0.7, 0.5), Normal=s.bump(s.add((fib, 1.0), (big, 0.8)), 0.55, 0.025))


@surface("wart")
def _(s, g):
    """The white crumbs on a toadstool."""
    a, b = s.noise(12, 5, 0.72), s.noise(44, 3, 0.75)
    c = s.toward(g.range(a, 0.36, 0.60, 0.55, 0.0), s.c, (0.74, 0.62, 0.48))
    return s.shader(Base_Color=c, Roughness=0.88, Specular_IOR_Level=0.2, Subsurface_Weight=0.20, Subsurface_Scale=0.02, Normal=s.bump(s.add((a, 1.0), (b, 0.4)), 0.85, 0.035))


@surface("berry")
def _(s, g):
    """Juicy skin."""
    n = g.noise(5.0, 4, 0.6, s.obj)
    return s.shader(Base_Color=s.c, Roughness=g.range(n, 0.3, 0.7, 0.26, 0.40), Coat_Weight=0.30, Coat_Roughness=0.12, Subsurface_Weight=0.35, Subsurface_Scale=0.10, Subsurface_Radius=(1.0, 0.25, 0.15))


@surface("grape")
def _(s, g):
    """Grapes, plums, blueberries: a pale bloom that is rubbed off here and there."""
    rub = s.noise(5.0, 5, 0.68)
    bloom = g.math("MULTIPLY", g.range(rub, 0.38, 0.60), g.range(s.up, -0.8, 0.8, 0.35, 1.0))
    c = g.mix(g.math("MULTIPLY", bloom, 0.34), s.toward(g.range(s.any(1), 0, 1, 0.0, 0.5), s.c, (0.75, 0.45, 0.60)), (0.42, 0.44, 0.62))
    return s.shader(Base_Color=c, Roughness=g.range(bloom, 0, 1, 0.22, 0.62), Coat_Weight=g.range(bloom, 0, 1, 0.35, 0.0), Coat_Roughness=0.10, Subsurface_Weight=0.35, Subsurface_Scale=0.04, Subsurface_Radius=(1.0, 0.25, 0.5))


@surface("apple")
def _(s, g):
    """Skin of an apple: fine streaks from the stalk to the bottom, yellow where the sun did not reach and round the stalk, pale dots, wax."""
    dx, dy, z = s.around
    streak = g.noise(1.0, 5, 0.70, g.comb(g.math("MULTIPLY", dx, 11.0), g.math("MULTIPLY", dy, 11.0), g.math("MULTIPLY", z, 2.2)))
    fine = g.noise(1.0, 3, 0.65, g.comb(g.math("MULTIPLY", dx, 42.0), g.math("MULTIPLY", dy, 42.0), g.math("MULTIPLY", z, 5.0)))
    side = g.noise(1.0, 2, 0.5, g.comb(dx, dy, g.math("MULTIPLY", z, 1.2)))
    pale = g.math("MULTIPLY", g.range(s.add((streak, 0.6), (fine, 0.4)), 0.46, 0.64), g.range(side, 0.42, 0.66, 0.12, 0.95))
    c = s.toward(g.range(streak, 0.32, 0.50, 0.50, 0.0), s.c, (0.62, 0.36, 0.36))
    c = g.mix(g.math("MULTIPLY", pale, 0.55), c, (0.80, 0.47, 0.09))
    c = g.mix(g.math("MULTIPLY", g.range(g.math("ADD", z, g.math("MULTIPLY", g.math("SUBTRACT", streak, 0.5), 0.10)), 0.165, 0.235), 0.55), c, (0.66, 0.50, 0.10))
    c = g.mix(g.math("MULTIPLY", s.spots(17, 0.70, 0.10, 0.03), 0.55), c, (0.86, 0.66, 0.38))
    n = s.bump(s.noise(4.0, 3), 0.30, 0.020)
    return s.shader(Base_Color=c, Roughness=g.range(streak, 0.3, 0.7, 0.30, 0.42), Coat_Weight=0.28, Coat_Roughness=0.14, Subsurface_Weight=0.12, Subsurface_Scale=0.02, Subsurface_Radius=(1.0, 0.4, 0.2), Normal=n, Coat_Normal=n)


@surface("peel")
def _(s, g):
    """Banana, lemon: matt wax, brown freckles, bruises."""
    fib, bruise = s.lines(s.p, (12, 60, 60), 3, 0.6), s.noise(2.6, 5, 0.7)
    c = s.toward(g.range(fib, 0.36, 0.64, 0.22, 0.0), s.c, (0.78, 0.62, 0.30))
    c = g.mix(g.range(bruise, 0.60, 0.74, 0.0, 0.50), c, (0.17, 0.085, 0.02))
    c = g.mix(g.math("MULTIPLY", s.spots(15, 0.42, 0.24, 0.03), 0.72), c, (0.13, 0.055, 0.015))
    return s.shader(Base_Color=c, Roughness=g.range(fib, 0.3, 0.7, 0.40, 0.54), Coat_Weight=0.10, Coat_Roughness=0.25, Subsurface_Weight=0.18, Subsurface_Scale=0.02, Subsurface_Radius=(1.0, 0.7, 0.2), Normal=s.bump(s.add((fib, 0.25), (bruise, 1.0)), 0.35, 0.018))


@surface("nut")
def _(s, g):
    """The shell of an acorn, a hazelnut, a chestnut: fine streaks from top to bottom, a silky shine."""
    dx, dy, z = s.around
    fib = g.noise(1.0, 4, 0.62, g.comb(g.math("MULTIPLY", dx, 26.0), g.math("MULTIPLY", dy, 26.0), g.math("MULTIPLY", z, 1.6)))
    big = s.noise(2.4, 4)
    c = s.toward(g.range(fib, 0.36, 0.62, 0.62, 0.0), s.c, (0.50, 0.36, 0.26))
    c = s.toward(g.range(big, 0.45, 0.70, 0.0, 0.40), c, (0.60, 0.46, 0.36))
    return s.shader(Base_Color=c, Roughness=g.range(fib, 0.3, 0.7, 0.42, 0.30), Coat_Weight=0.25, Coat_Roughness=0.18, Normal=s.bump(s.add((fib, 0.35), (big, 0.8)), 0.35, 0.014))


@surface("husk")
def _(s, g):
    """Overlapping scales round an upright axis: the cap of an acorn, a cone."""
    x = g.sep(s.q)
    turn = g.math("MULTIPLY", g.math("ARCTAN2", x[1], x[0]), 26 / 6.28319)
    row = g.math("ADD", g.math("MULTIPLY", x[2], 46.0), 200.0)
    k = g.math("FLOOR", row)
    fx, fy = g.math("SUBTRACT", g.math("FRACT", g.math("ADD", turn, g.math("MULTIPLY", g.math("MODULO", k, 2.0), 0.5))), 0.5), g.math("SUBTRACT", g.math("FRACT", row), 0.35)
    h = g.range(g.vmath("LENGTH", g.comb(fx, g.math("MULTIPLY", fy, 0.9), 0.0)), 0.08, 0.62, 1.0, 0.0, smooth=True)
    fine = s.noise(30, 4, 0.7)
    c = s.toward(g.range(h, 0.0, 0.6, 0.80, 0.0), s.c, (0.36, 0.28, 0.24))
    c = s.toward(g.range(fine, 0.35, 0.65, 0.30, 0.0), c, 0.6)
    return s.shader(Base_Color=c, Roughness=0.84, Specular_IOR_Level=0.22, Normal=s.bump(s.add((h, 1.0), (fine, 0.25)), 0.75, 0.030))


# ---------------------------------------------------------------- food

@surface("crumb")
def _(s, g):
    """What is baked. glow: 1 / size of the thing, so that small and big ones get the same grain."""
    q = s.q
    a, b = g.noise(13.0, 5, 0.72, q), g.noise(46.0, 4, 0.75, q)
    col = g.mix(g.range(a, 0.36, 0.62), g.mix(1.0, s.c, (0.82, 0.74, 0.62), "MULTIPLY"), s.c)
    return s.shader(Base_Color=g.mix(g.range(b, 0.58, 0.72), col, g.mix(0.5, col, (1.0, 0.86, 0.60))), Roughness=0.88, Specular_IOR_Level=0.22, Subsurface_Weight=0.12, Subsurface_Scale=0.03, Subsurface_Radius=(1.0, 0.6, 0.3),
                    Normal=g.bump(g.math("ADD", g.math("MULTIPLY", a, 0.6), g.math("MULTIPLY", b, 0.6)), 0.9, g.math("DIVIDE", 0.035, s.real)))


@surface("choc")
def _(s, g):
    a = g.noise(9.0, 4, 0.65, s.q)
    return s.shader(Base_Color=g.mix(g.range(a, 0.35, 0.68), s.c, g.mix(0.16, s.c, (0.62, 0.42, 0.30))), Roughness=g.range(a, 0.32, 0.68, 0.30, 0.55), Coat_Weight=0.15, Coat_Roughness=0.25, Normal=g.bump(a, 0.35, g.math("DIVIDE", 0.03, s.real)))


@surface("bread")
def _(s, g):
    """The crust of a bun, a pizza, a donut: baked darker here and lighter there, small wrinkles and blisters, a touch of flour."""
    toast, wrinkle, fine = s.noise(2.4, 5, 0.62), s.noise(11, 5, 0.72), s.noise(38, 4, 0.74)
    c = s.toward(g.range(toast, 0.40, 0.68, 0.0, 0.80), s.c, (0.62, 0.42, 0.26))
    c = s.toward(g.range(wrinkle, 0.36, 0.62, 0.34, 0.0), c, (0.66, 0.50, 0.36))
    c = g.mix(g.math("MULTIPLY", g.range(s.noise(6.0, 5, 0.7), 0.60, 0.74), g.range(fine, 0.42, 0.62, 0.0, 0.34)), c, (0.90, 0.82, 0.68))
    return s.shader(Base_Color=c, Roughness=g.range(toast, 0.4, 0.7, 0.62, 0.42), Coat_Weight=0.16, Coat_Roughness=0.32, Subsurface_Weight=0.14, Subsurface_Scale=0.02, Subsurface_Radius=(1.0, 0.6, 0.3),
                    Normal=s.bump(s.add((wrinkle, 0.8), (fine, 0.25), (s.spots(9, 0.35, 0.30, 0.10), 0.25)), 0.60, 0.030))


@surface("meat")
def _(s, g):
    """Minced and fried: lumps, dark edges, shining with fat."""
    w = g.vmath("ADD", s.p, g.vmath("SCALE", g.noise(9.0, 3, 0.6, s.p, color=True), scale=0.06))
    v = g.node("ShaderNodeTexVoronoi", {"Scale": 14.0, "Vector": w})
    lump, tone = v.outputs["Distance"], g.sep(v.outputs["Color"])[0]
    c = g.vmath("SCALE", s.c, scale=g.range(tone, 0, 1, 0.70, 1.45))
    c = s.toward(g.range(lump, 0.35, 0.80, 0.0, 0.85), c, 0.25)
    wet = s.noise(7.0, 4)
    return s.shader(Base_Color=c, Roughness=g.range(wet, 0.36, 0.64, 0.24, 0.66), Coat_Weight=0.30, Coat_Roughness=0.12, Subsurface_Weight=0.10, Subsurface_Scale=0.01, Normal=s.bump(s.add((lump, -1.0), (s.noise(40, 4, 0.7), 0.25)), 0.85, 0.045))


@surface("salami")
def _(s, g):
    """Slices of sausage and tomato: pale flecks, a wet shine."""
    fat = s.spots(20, 0.42, 0.34, 0.10, g.vmath("ADD", s.p, g.vmath("SCALE", g.noise(12.0, 3, 0.6, s.p, color=True), scale=0.05)))
    fine = s.noise(9.0, 5, 0.7)
    c = g.mix(g.math("MULTIPLY", fat, 0.55), s.toward(g.range(fine, 0.36, 0.64, 0.45, 0.0), s.c, (0.55, 0.42, 0.40)), (0.86, 0.50, 0.38))
    return s.shader(Base_Color=c, Roughness=0.36, Coat_Weight=0.45, Coat_Roughness=0.10, Subsurface_Weight=0.18, Subsurface_Scale=0.015, Subsurface_Radius=(1.0, 0.3, 0.2), Normal=s.bump(s.add((fine, 0.6), (fat, 0.12)), 0.45, 0.020))


@surface("melt")
def _(s, g):
    """Molten cheese: flows, blisters, browned where the oven was hottest."""
    flow, blister = s.noise(4.5, 3, 0.55), s.spots(8, 0.50, 0.42, 0.14)
    brown = g.math("MULTIPLY", blister, g.range(s.noise(3.0, 4), 0.42, 0.62))
    c = g.mix(g.math("MULTIPLY", brown, 0.70), s.toward(g.range(flow, 0.34, 0.62, 0.30, 0.0), s.c, (0.80, 0.62, 0.36)), (0.36, 0.145, 0.035))
    return s.shader(Base_Color=c, Roughness=g.range(flow, 0.3, 0.7, 0.26, 0.44), Coat_Weight=0.35, Coat_Roughness=0.12, Subsurface_Weight=0.35, Subsurface_Scale=0.03, Subsurface_Radius=(1.0, 0.6, 0.2), Normal=s.bump(s.add((flow, 1.0), (blister, 0.35)), 0.60, 0.040))


@surface("cream")
def _(s, g):
    """Ice cream and whipped cream: crystals, streaks of the scoop, small holes."""
    streak, fine = s.lines(s.p, (4, 4, 21), 4, 0.68), s.noise(42, 4, 0.76)
    hole = s.spots(15, 0.26, 0.26, 0.08)
    c = s.toward(g.range(streak, 0.38, 0.64, 0.24, 0.0), s.c, (0.80, 0.70, 0.66))
    c = s.toward(g.math("MULTIPLY", hole, 0.45), c, (0.66, 0.52, 0.50))
    return s.shader(Base_Color=c, Roughness=g.range(fine, 0.3, 0.7, 0.40, 0.62), Specular_IOR_Level=0.4, Subsurface_Weight=0.45, Subsurface_Scale=0.04, Subsurface_Radius=(1.0, 0.7, 0.6),
                    Normal=s.bump(s.add((streak, 1.0), (fine, 0.35), (hole, -0.45)), 0.70, 0.030))


@surface("icing")
def _(s, g):
    """Sugar icing: thick and smooth, the light goes in, small bubbles."""
    wave = s.noise(3.0, 3, 0.5)
    c = s.toward(g.range(wave, 0.35, 0.65, 0.20, 0.0), s.c, (0.72, 0.62, 0.66))
    n = s.bump(s.add((wave, 1.0), (s.spots(24, 0.12, 0.16, 0.05), -0.05)), 0.45, 0.030)
    return s.shader(Base_Color=c, Roughness=0.30, Coat_Weight=0.40, Coat_Roughness=0.10, Subsurface_Weight=0.35, Subsurface_Scale=0.02, Subsurface_Radius=(1.0, 0.5, 0.5), Normal=n, Coat_Normal=n)


@surface("waffle")
def _(s, g):
    """A baked cone or wafer: crossing ribs."""
    dx, dy, z = s.around
    a = g.math("ARCTAN2", dy, dx)
    r1, r2 = (g.math("ABSOLUTE", g.math("SINE", g.math("ADD", g.math("MULTIPLY", a, 5.0 * d), g.math("MULTIPLY", z, 17.0)))) for d in (1, -1))
    rib = g.range(g.math("MINIMUM", r1, r2), 0.10, 0.42, 1.0, 0.0, smooth=True)
    toast, fine = s.noise(3.0, 5, 0.65), s.noise(34, 4, 0.74)
    c = s.toward(g.range(rib, 0.0, 1.0, 0.55, 0.0), s.c, (0.62, 0.44, 0.28))
    c = s.toward(g.range(toast, 0.42, 0.68, 0.0, 0.55), c, (0.62, 0.42, 0.26))
    return s.shader(Base_Color=c, Roughness=0.74, Specular_IOR_Level=0.25, Normal=s.bump(s.add((rib, 1.0), (fine, 0.25)), 0.80, 0.030))


@surface("sugar")
def _(s, g):
    """Pressed sugar: little crystals, a few of them flash."""
    v = g.node("ShaderNodeTexVoronoi", {"Scale": 30.0, "Vector": s.obj})
    nrm = g.vmath("NORMALIZE", g.vmath("ADD", g.vmath("SCALE", g.vmath("SUBTRACT", v.outputs["Color"], (0.5, 0.5, 0.5)), scale=1.1), g.bump(g.math("MULTIPLY", v.outputs["Distance"], -1.0), 0.9, 0.03)))
    return s.shader(Base_Color=g.mix(g.range(v.outputs["Distance"], 0.2, 0.9), s.c, g.mix(1.0, s.c, (0.86, 0.88, 0.94), "MULTIPLY")), Roughness=0.30, Specular_IOR_Level=0.5, Subsurface_Weight=0.35, Subsurface_Scale=0.10,
                    Subsurface_Radius=(1.0, 0.95, 0.9), Normal=nrm)


@surface("fishskin")
def _(s, g):
    """Scales in rows, silver at the belly, slippery."""
    x = g.sep(s.q)
    row = g.math("ADD", g.math("MULTIPLY", x[0], 30.0), 300.0)
    k = g.math("FLOOR", row)
    y = g.math("ADD", g.math("MULTIPLY", x[2], 24.0), g.math("MULTIPLY", g.math("MODULO", k, 2.0), 0.5))
    d = g.vmath("LENGTH", g.comb(g.math("SUBTRACT", g.math("FRACT", row), 0.15), g.math("SUBTRACT", g.math("FRACT", y), 0.5), 0.0))
    h = g.range(d, 0.10, 0.72, 1.0, 0.0)
    tone = g.sep(g.node("ShaderNodeTexWhiteNoise", {"Vector": g.comb(k, g.math("FLOOR", y), 0.0)}, noise_dimensions="3D").outputs["Color"])[0]
    c = g.vmath("SCALE", s.c, scale=g.range(tone, 0, 1, 0.80, 1.22))
    c = s.toward(g.range(h, 0.0, 0.35, 0.65, 0.0), c, 0.45)
    return s.shader(Base_Color=c, Roughness=g.range(tone, 0, 1, 0.20, 0.36), Metallic=0.35, Coat_Weight=0.6, Coat_Roughness=0.08, Normal=s.bump(h, 0.40, 0.014))


# ---------------------------------------------------------------- snow, ice, sand

@surface("snow")
def _(s, g):
    return s.shader(Base_Color=s.c, Roughness=0.60, Subsurface_Weight=0.35, Subsurface_Scale=0.10, Subsurface_Radius=(0.55, 0.8, 1.0), Normal=g.bump(g.noise(26.0, 4, 0.7, s.obj), 0.35, 0.012))


@surface("packed")
def _(s, g):
    """Snow pressed by hands, seen from near: grains, pits and glitter."""
    grain, fine = g.noise(95.0, 5, 0.75, s.obj), g.noise(420.0, 2, 0.6, s.obj)
    nrm = g.bump(g.math("ADD", g.math("MULTIPLY", grain, 0.75), g.math("MULTIPLY", fine, 0.25)), 0.85, 0.0045)
    v = g.node("ShaderNodeTexVoronoi", {"Scale": 420.0, "Vector": s.obj})
    turn = g.vmath("NORMALIZE", g.vmath("ADD", g.vmath("SCALE", g.vmath("SUBTRACT", v.outputs["Color"], (0.5, 0.5, 0.5)), scale=1.6), nrm))
    w = g.math("MULTIPLY", g.math("GREATER_THAN", g.sep(v.outputs["Color"])[0], 0.93), 0.20)
    b = s.shader(Base_Color=g.mix(g.range(grain, 0.36, 0.60), g.mix(1.0, s.c, (0.80, 0.87, 0.96), "MULTIPLY"), s.c), Roughness=0.75, Specular_IOR_Level=0.25, Subsurface_Weight=0.35, Subsurface_Scale=0.03,
                 Subsurface_Radius=(0.55, 0.8, 1.0), Normal=nrm)
    return g.node("ShaderNodeAddShader", {0: b, 1: g.node("ShaderNodeBsdfAnisotropic", {"Roughness": 0.12, "Normal": turn, "Color": g.comb(w, w, w)}).outputs[0]}).outputs[0]


@surface("ice")
def _(s, g):
    """Old ice: layers of blue, white cracks and air bubbles inside it, rubbed dull in places. What lies inside moves against the surface when the camera moves."""
    into = g.vmath("ADD", s.obj, g.vmath("SCALE", g.node("ShaderNodeNewGeometry").outputs["Incoming"], scale=-0.16))
    lay = g.noise(1.6, 6, 0.62, g.vmath("MULTIPLY", into, (1, 1, 0.35)), dist=0.8)
    crack = g.range(g.math("ABSOLUTE", g.math("SUBTRACT", g.noise(1.6, 3, 0.60, into), 0.5)), 0.0, 0.010, 1.0, 0.0)
    crack = g.math("MULTIPLY", crack, g.range(g.noise(1.9, 2, 0.5, g.vmath("ADD", into, (7.0, 3.0, 5.0))), 0.54, 0.66))             # they start somewhere and end somewhere
    cloud = g.range(g.noise(1.2, 5, 0.70, g.vmath("ADD", into, (3.0, 9.0, 1.0))), 0.52, 0.74)                                       # milky places with air in them
    air = g.math("MULTIPLY", s.spots(17, 0.22, 0.10, 0.02, into), g.range(g.noise(1.4, 3, 0.6, into), 0.46, 0.60))
    dull = g.noise(5.0, 5, 0.70, s.obj)
    c = g.mix(g.range(lay, 0.36, 0.66), g.mix(1.0, s.c, (0.26, 0.56, 0.78), "MULTIPLY"), s.c)
    c = g.mix(g.math("ADD", g.math("ADD", g.math("MULTIPLY", crack, 0.42), g.math("MULTIPLY", cloud, 0.38)), g.math("MULTIPLY", air, 0.40), clamp=True), c, (0.93, 0.98, 1.0))
    return s.shader(Base_Color=c, Roughness=g.range(dull, 0.36, 0.66, 0.05, 0.34), Coat_Weight=0.65, Coat_Roughness=0.05, Subsurface_Weight=0.55, Subsurface_Scale=0.22,
                    Subsurface_Radius=(0.3, 0.75, 1.0), Normal=g.bump(s.add((lay, 1.0), (dull, 0.30), (crack, -0.12)), 0.32, 0.05), Emission_Color=c, Emission_Strength=0.05)


@surface("mountain")
def _(s, g):
    """Far rocks with snow on them: the colours say which is which, this gives them clefts and drifts."""
    P = g.node("ShaderNodeNewGeometry").outputs["Position"]
    cleft = g.node("ShaderNodeTexNoise", {"Vector": g.vmath("MULTIPLY", P, (1.0, 1.0, 0.55)), "Scale": 0.20, "Detail": 8.0, "Roughness": 0.62, "Distortion": 0.6}, noise_type="RIDGED_MULTIFRACTAL").outputs[0]
    fine = g.noise(0.9, 6, 0.70, P)
    white = g.range(s.add((g.sep(s.c)[0], 1.0), (fine, 1.1), (cleft, -0.12)), 0.92, 1.12)                # the colours say roughly where snow lies, the clefts where its edge runs
    red = g.sep(s.c)[0]
    stone, drift = g.mix(g.range(red, 0.12, 0.30), s.c, (0.085, 0.115, 0.185)), g.mix(g.range(red, 0.55, 0.85), (0.86, 0.91, 0.98), s.c)                       # at the edge the colours of the corners are mixed: there it takes the pure ones
    rock = s.toward(g.range(cleft, 0.35, 1.25, 0.0, 0.75), s.toward(g.range(fine, 0.36, 0.64, 0.55, 0.0), stone, 0.55), 1.55)
    snow = g.mix(g.range(fine, 0.38, 0.62, 0.30, 0.0), drift, (0.66, 0.77, 0.92))
    ledge = g.math("MULTIPLY", g.range(s.up, 0.40, 0.62), g.range(s.add((cleft, 0.5), (fine, 0.7)), 0.52, 0.70))              # snow also lies on ledges
    c = g.mix(g.math("MAXIMUM", white, g.math("MULTIPLY", ledge, 0.85)), rock, snow)
    return s.shader(Base_Color=c, Roughness=0.9, Specular_IOR_Level=0.2, Normal=g.bump(s.add((cleft, 0.7), (fine, 0.5)), 0.85, 0.9))


@surface("fir")
def _(s, g):
    """The inside of a fir and the snow on it (see fir() in props.py)."""
    return s.shader(Base_Color=s.c, Roughness=0.75, Specular_IOR_Level=0.3, Normal=g.bump(g.noise(12.0, 4, 0.7, g.node("ShaderNodeNewGeometry").outputs["Position"]), 0.45, 0.03))


@surface("sand")
def _(s, g):
    c = s.toward(g.range(g.noise(5.0, 4, 0.6, s.obj), 0.35, 0.68, 0.12, 0.0), s.c, 0.0)
    return s.shader(Base_Color=c, Roughness=0.9, Specular_IOR_Level=0.2, Normal=g.bump(g.noise(48.0, 4, 0.7, s.obj), 0.4, 0.012))
