"""Render settings and quick look-dev previews."""
import math
import pathlib

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import core, turns
from .anim import look_at


def use_gpu():
    """Prefer OptiX, then CUDA, HIP, oneAPI, Metal; fall back to the CPU."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        found = [d for d in prefs.devices if d.type == kind]
        if found:
            for d in prefs.devices:
                d.use = d.type == kind
            return kind, found[0].name
    return "CPU", "CPU"


# Picture sizes. Every film picks one; the director frames its shots for it.
SIZES = {"wide": (1920, 1080), "tall": (1080, 1920), "square": (1080, 1080), "portrait": (1080, 1350), "cinema": (1920, 804)}

# All three draw true full HD.
#   fast   EEVEE, 1 to 2 seconds a picture: long films, previews, anything needed soon
#   good   Cycles, about 7 seconds a picture: real bounced light, soft fur against the light
#   best   Cycles, about 25 seconds a picture; side by side with "good" it hardly shows
# walk: light inside snow, skin and fruit is traced step by step ("best") or estimated ("good"). Glowing ice always gets the real thing.
QUALITY = {
    "fast": dict(engine="eevee", size=(1920, 1080), samples=16),
    "good": dict(size=(1920, 1080), samples=24, least=5, noise=0.10, bounces=(5, 1, 2, 4, 96), tree=False, walk=False),
    "best": dict(size=(1920, 1080), samples=64, least=8, noise=0.03, bounces=(10, 3, 4, 8, 160), tree=True, walk=True),
}


def _patience(*_):
    turns.patience(core.log)


def setup(scene=None, width=1920, height=1080, samples=64, blur=True, noise=0.02, fps=24, quality="good"):
    if _patience not in bpy.app.handlers.render_pre:                      # before every picture: is there memory left?
        bpy.app.handlers.render_pre.append(_patience)
    q = QUALITY[quality]
    sc = scene or bpy.context.scene
    if q.get("engine") == "eevee":
        return setup_eevee(sc, width, height, samples, fps)
    sc.render.engine = "CYCLES"
    kind, name = use_gpu()
    c = sc.cycles
    c.device = "CPU" if kind == "CPU" else "GPU"
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = noise
    c.adaptive_min_samples = max(q["least"], samples // 4)
    c.sampling_pattern = "TABULATED_SOBOL"  # the automatic choice (blue noise) makes the denoiser draw a fine maze in dark reflections
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.denoising_prefilter = "ACCURATE"
    c.denoising_quality = "HIGH"
    c.denoising_use_gpu = kind != "CPU"
    c.use_light_tree = q["tree"]
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = q["bounces"]
    c.volume_bounces = 0
    for m in bpy.data.materials:
        # The haze on far hills is drawn as emission. Unless told otherwise Cycles takes every hill and tree for a lamp
        # and wastes half its light samples on them. A material that really should light the scene gets m["lamp"] = True.
        m.cycles.emission_sampling = "AUTO" if m.get("lamp") else "NONE"
        for n in (m.node_tree.nodes if m.node_tree else ()):
            if n.type == "BSDF_PRINCIPLED":
                w = n.inputs["Subsurface Weight"]
                deep = not w.is_linked and w.default_value >= 0.5
                n.subsurface_method = "RANDOM_WALK" if q["walk"] or deep else "BURLEY"
    c.sample_clamp_indirect = 6.0
    c.sample_clamp_direct = 0.0
    c.blur_glossy = 1.0
    c.caustics_reflective = c.caustics_refractive = False
    sc.cycles_curves.shape = "THICK_LINEAR"  # a quarter faster than RIBBONS on OptiX and looks the same, close-ups too
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = width, height, 100
    r.fps = fps
    r.use_persistent_data = True
    r.use_motion_blur = blur
    r.motion_blur_shutter = 0.5
    r.motion_blur_position = "START"  # inside one frame gap every path is straight, so shaken snow never streaks in hooks
    r.film_transparent = False
    r.filter_size = 1.3
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    core.log("render device", kind, name)
    return sc


def setup_fast(scene=None, width=800, height=450, samples=4, fps=24):
    """For previews: the film's own light and fur in about a second per picture (small, few samples, no motion blur)."""
    return setup(scene, width, height, samples, blur=False, noise=0.1, fps=fps)


def _plain(m):
    """The same material with a shadow that is not see-through."""
    q = bpy.data.materials.get(m.name + "_plain")
    if q is None:
        q = m.copy()
        q.name, q.use_transparent_shadow = m.name + "_plain", False
    return q


def setup_eevee(sc, width=1920, height=1080, samples=16, fps=24, blur=False):
    """The quick engine: the same scene, materials and light, drawn the way games do it."""
    sc.render.engine = "BLENDER_EEVEE"
    e = sc.eevee
    e.taa_render_samples = samples
    e.use_shadows = True
    e.shadow_ray_count, e.shadow_step_count = 1, 6
    e.use_raytracing = True
    e.ray_tracing_options.resolution_scale = "2"
    e.use_fast_gi = True
    e.fast_gi_method = "GLOBAL_ILLUMINATION"
    e.clamp_surface_indirect = 6.0
    for m in bpy.data.materials:
        _eevee_material(m)
    for o in bpy.data.objects:                                            # panes and jars of a place: a see-through shadow would make it draw all shadows anew for every sample, half of the time
        for k in o.material_slots if o.type == "MESH" and o.name.startswith("SET_") and o.visible_shadow else ():
            if k.material and k.material.name == "W_glass":
                k.material = _plain(k.material)
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = width, height, 100
    r.fps = fps
    r.use_persistent_data = True
    r.use_motion_blur = blur
    r.motion_blur_shutter = 0.5
    r.motion_blur_position = "START"
    r.film_transparent = False
    r.filter_size = 1.3
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    core.log("render engine EEVEE", samples, "samples")
    return sc


def _eevee_material(m):
    """Hair gets a shader of its own for EEVEE (its version of the real hair shader is dull); Cycles keeps the real one."""
    t = m.node_tree
    if not t or t.nodes.get("eevee_out"):
        return
    if m.name.split(".")[0] == "Cornea":                                 # bending light needs real rays; here a clear film with a reflection does it
        for n in t.nodes:
            if n.type == "OUTPUT_MATERIAL":
                n.target = "CYCLES"
        g = core.Graph(t, clear=False)
        f = g.math("ADD", 0.035, g.math("MULTIPLY", g.node("ShaderNodeFresnel", {"IOR": 1.40}).outputs[0], 0.9), clamp=True)
        s = g.mixs(f, g.node("ShaderNodeBsdfTransparent"), g.node("ShaderNodeBsdfAnisotropic", {"Roughness": 0.06}))
        g.node("ShaderNodeOutputMaterial", {"Surface": s}, name="eevee_out", target="EEVEE")
        m.surface_render_method = "BLENDED"                               # dithering would leave specks in dark eyes
        return
    if m.name.split(".")[0].endswith("_nap"):                             # the short fibres on cloth are finer than a point of the picture: in this engine only dark specks
        for n in t.nodes:
            if n.type == "OUTPUT_MATERIAL":
                n.target = "CYCLES"
        g = core.Graph(t, clear=False)
        g.node("ShaderNodeOutputMaterial", {"Surface": g.node("ShaderNodeBsdfTransparent")}, name="eevee_out", target="EEVEE")
        return
    h = next((n for n in t.nodes if n.type == "BSDF_HAIR_PRINCIPLED"), None)
    if h is None:
        return
    for n in t.nodes:
        if n.type == "OUTPUT_MATERIAL":
            n.target = "CYCLES"
    g = core.Graph(t, clear=False)
    c = h.inputs["Color"]
    col = g.node("ShaderNodeGamma", {0: c.links[0].from_socket if c.is_linked else tuple(c.default_value), 1: 0.80}).outputs[0]
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": 0.40, "Specular IOR Level": 0.40, "Sheen Weight": 0.25, "Sheen Roughness": 0.4})
    s = g.mixs(0.38, b, g.node("ShaderNodeBsdfTranslucent", {"Color": col}))
    g.node("ShaderNodeOutputMaterial", {"Surface": s}, name="eevee_out", target="EEVEE")


def camera(name, coll, loc, target, lens=50, fstop=None, focus=None):
    cam = bpy.data.cameras.new(name)
    cam.lens = lens
    cam.clip_end = 2000
    cam.clip_start = 0.01
    o = core.add(bpy.data.objects.new(name, cam), coll)
    loc, target = np.array([loc], float), np.array([target], float)
    o.matrix_world = Matrix.LocRotScale(Vector(loc[0]), Matrix(look_at(loc, target)[0].tolist()), None)
    if fstop:
        cam.dof.use_dof = True
        cam.dof.aperture_fstop = fstop
        cam.dof.focus_distance = float(np.linalg.norm((np.array(focus) if focus is not None else target[0]) - loc[0]))
    return o


def sun(name, coll, elevation, azimuth, strength=5.0, colour=(1, 0.75, 0.5), angle=1.5):
    """Azimuth in degrees: 0 = light coming from behind the stage (+Y), positive = from camera right."""
    l = bpy.data.lights.new(name, "SUN")
    l.energy, l.color, l.angle = strength, colour, math.radians(angle)
    o = core.add(bpy.data.objects.new(name, l), coll)
    d = sun_dir(elevation, azimuth)
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector(d).to_track_quat("Z", "Y")
    return o


def sun_dir(elevation, azimuth):
    e, a = math.radians(elevation), math.radians(azimuth)
    return (math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))


def area(name, coll, loc, target, size, power, colour=(1, 1, 1), size_y=None):
    l = bpy.data.lights.new(name, "AREA")
    l.energy, l.color, l.size = power, colour, size
    l.shape = "RECTANGLE" if size_y else "DISK"  # round lights leave round sparkles in eyes and berries
    if size_y:
        l.size_y = size_y
    o = core.add(bpy.data.objects.new(name, l), coll)
    o.location = loc
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = (Vector(loc) - Vector(target)).to_track_quat("Z", "Y")
    return o


def studio_lights(coll, size=1.0, sky=(0.30, 0.48, 0.80), strength=0.7):
    """Neutral turntable: warm back sun, cool sky, soft front fill."""
    w = bpy.data.worlds.get("Preview") or bpy.data.worlds.new("Preview")
    w.use_nodes = True
    g = core.Graph(w.node_tree)
    bg = g.node("ShaderNodeBackground", {"Color": sky, "Strength": strength})
    out = g.node("ShaderNodeOutputWorld", {0: bg})
    bpy.context.scene.world = w
    sun("preview_sun", coll, 32, 140, 3.2, (1.0, 0.86, 0.70), 3)
    sun("preview_rim", coll, 25, -28, 4.5, (1.0, 0.80, 0.58), 2)
    s = size
    area("preview_key", coll, (-1.6 * s, -3.0 * s, 1.9 * s), (0, 0, 0.6 * s), 1.6 * s, 45 * s * s, (1, 0.95, 0.9))
    V = np.array([[-40, -40, 0], [40, -40, 0], [40, 40, 0], [-40, 40, 0]], np.float32) * s
    from .materials import plain
    core.mesh_object("preview_floor", V, np.array([[0, 1, 2, 3]]), coll, [plain("PreviewFloor", (0.62, 0.68, 0.76), 0.7)])


def stills(path, views, size=640, samples=40, scene=None):
    """views: {label: camera object}. Renders one picture per view."""
    sc = scene or bpy.context.scene
    path = pathlib.Path(path)
    path.mkdir(parents=True, exist_ok=True)
    setup(sc, size, size, samples, blur=False, noise=0.04)
    out = []
    for label, cam in views.items():
        sc.camera = cam
        sc.render.image_settings.file_format = "PNG"
        sc.render.filepath = str(path / f"{label}.png")
        bpy.ops.render.render(write_still=True)
        out.append(sc.render.filepath)
    return out
