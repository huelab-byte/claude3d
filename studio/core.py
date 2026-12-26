"""Small helpers around bpy: meshes from numpy, attributes, collections, bones, node graphs."""
import pathlib
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = pathlib.Path(__file__).resolve().parents[1]


def log(*a):
    print("[studio]", *a, flush=True)


def argv():
    """Arguments after `--` on the Blender command line."""
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def collection(name, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c


def add(obj, coll):
    coll.objects.link(obj)
    return obj


def empty(name, coll, loc=(0, 0, 0), size=0.1):
    o = bpy.data.objects.new(name, None)
    o.empty_display_size = size
    o.location = loc
    return add(o, coll)


# ---------------------------------------------------------------- meshes

def make_mesh(name, V, faces, smooth=True):
    """Fast mesh from numpy. `faces` is an (M,3)/(M,4) array, or a list of such arrays."""
    if isinstance(faces, np.ndarray):
        faces = [faces]
    V = np.asarray(V, np.float32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    loops = np.concatenate([f.ravel() for f in faces]).astype(np.int32)
    sizes = np.concatenate([np.full(len(f), f.shape[1], np.int32) for f in faces])
    me.loops.add(len(loops))
    me.loops.foreach_set("vertex_index", loops)
    me.polygons.add(len(sizes))
    me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
    me.update(calc_edges=True)
    me.validate()
    if smooth:
        me.shade_smooth()
    return me


def mesh_object(name, V, faces, coll, mats=(), smooth=True):
    me = make_mesh(name, V, faces, smooth)
    for m in mats if isinstance(mats, (list, tuple)) else [mats]:
        me.materials.append(m)
    return add(bpy.data.objects.new(name, me), coll)


_KEY = {"FLOAT": "value", "INT": "value", "FLOAT_VECTOR": "vector", "FLOAT2": "vector", "FLOAT_COLOR": "color"}


def set_attr(data, name, values, type="FLOAT", domain="POINT"):
    a = data.attributes.get(name) or data.attributes.new(name, type, domain)
    dtype = np.int32 if type == "INT" else np.float32
    a.data.foreach_set(_KEY[type], np.asarray(values, dtype).ravel())
    return a


def rgba(c):
    c = np.asarray(c, np.float32)
    return np.concatenate([c, np.ones(c.shape[:-1] + (1,), np.float32)], -1)


def hex_lin(h):
    """'#rrggbb' (sRGB) -> linear rgb tuple."""
    h = h.lstrip("#")
    s = np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return tuple(float(x) for x in np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4))


def uv_sphere(R=1.0, nu=64, nv=32, axis="y"):
    """Sphere whose poles are on `axis` (eyes want the pole at the pupil)."""
    th = np.linspace(0, np.pi, nv + 1)[1:-1]
    ph = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    a, b, c = np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), -np.cos(T)
    V = np.concatenate([[[0, 0, -1]], np.stack([a, b, c], -1).reshape(-1, 3), [[0, 0, 1]]])
    n = nv - 1
    i = np.arange(n - 1)[:, None] * nu + 1
    j = np.arange(nu)[None]
    k = (j + 1) % nu
    quads = np.stack([i + j, i + k, i + nu + k, i + nu + j], -1).reshape(-1, 4)
    bot = np.stack([np.zeros(nu, int), k[0] + 1, j[0] + 1], -1)
    last = 1 + (n - 1) * nu
    top = np.stack([np.full(nu, len(V) - 1), last + j[0], last + k[0]], -1)
    if axis == "y":  # pole at -Y (the front of a character)
        V = V[:, [0, 2, 1]] * [1, 1, 1]
        quads, bot, top = quads[:, ::-1], bot[:, ::-1], top[:, ::-1]
    return (V * R).astype(np.float32), [quads.copy(), np.concatenate([bot, top]).copy()]


def sweep(points, radii, sides=24, twist=0.0, cap=True):
    """Tube along a polyline with a rotation-minimising frame."""
    P = np.asarray(points, float)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    up = np.array([0, 0, 1.0]) if abs(T[0][2]) < 0.9 else np.array([1.0, 0, 0])
    N = np.cross(T[0], up)
    N /= np.linalg.norm(N)
    ring = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    V = []
    for i, p in enumerate(P):
        N = N - T[i] * (N @ T[i])
        N /= np.linalg.norm(N)
        B = np.cross(T[i], N)
        a = ring + twist * i
        V.append(p + radii[i] * (np.cos(a)[:, None] * N + np.sin(a)[:, None] * B))
    n = len(P)
    V = np.concatenate(V)
    i = np.arange(n - 1)[:, None] * sides
    j = np.arange(sides)[None]
    k = (j + 1) % sides
    Q = [np.stack([i + j, i + k, i + sides + k, i + sides + j], -1).reshape(-1, 4)]
    if cap:
        V = np.concatenate([V, P[:1], P[-1:]])
        c0, c1 = len(V) - 2, len(V) - 1
        e = (n - 1) * sides
        Q.append(np.concatenate([np.stack([np.full(sides, c0), k[0], j[0]], -1),
                                 np.stack([np.full(sides, c1), e + j[0], e + k[0]], -1)]))
    return V.astype(np.float32), Q


# ---------------------------------------------------------------- armatures

def armature(name, bones, coll):
    """bones: list of (name, head, tail, parent or None)."""
    arm = bpy.data.armatures.new(name)
    obj = add(bpy.data.objects.new(name, arm), coll)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    for n, h, t, p in bones:
        b = arm.edit_bones.new(n)
        b.head, b.tail = Vector(h), Vector(t)
        b.roll = 0.0
        if p:
            b.parent = arm.edit_bones[p]
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
    return obj


def bone_parent(obj, arm, bone):
    """Attach an object to a bone, keeping where it sits in the rest pose."""
    b = arm.data.bones[bone]
    rest = arm.matrix_world @ b.matrix_local @ Matrix.Translation((0, b.length, 0))
    obj.parent, obj.parent_type, obj.parent_bone = arm, "BONE", bone
    obj.matrix_parent_inverse = rest.inverted()


def skin(obj, arm, weights):
    """weights: {bone: (N,) array}; adds vertex groups and the armature modifier."""
    total = sum(weights.values())
    for bone, w in weights.items():
        g = obj.vertex_groups.new(name=bone)
        w = w / np.maximum(total, 1e-6)
        q = np.round(w * 255).astype(int)  # bucket equal weights so groups fill quickly
        for level in np.unique(q):
            if level:
                g.add(np.nonzero(q == level)[0].tolist(), level / 255.0, "REPLACE")
    m = obj.modifiers.new("Armature", "ARMATURE")
    m.object = arm
    obj.parent = arm
    return m


def node_input(mod, name):
    """(owner, attribute, F-curve data path) of a Geometry Nodes modifier input, by its label."""
    ident = next(i.identifier for i in mod.node_group.interface.items_tree
                 if getattr(i, "in_out", "") == "INPUT" and i.name == name)
    base = f'modifiers["{mod.name}"]'
    if hasattr(mod, "properties") and hasattr(mod.properties, "inputs"):  # Blender 5.2+
        return getattr(mod.properties.inputs, ident), "value", f"{base}.properties.inputs.{ident}.value"
    return mod, ident, f'{base}["{ident}"]'


def set_input(mod, name, value):
    owner, key, path = node_input(mod, name)
    if key == "value":
        owner.value = value
    else:
        owner[key] = value
    return path


# ---------------------------------------------------------------- node graphs

class Graph:
    """Compact node-tree builder.

    g = Graph(mat.node_tree)
    n = g.noise(4, detail=3)                       # returns the output socket
    b = g.node('ShaderNodeBsdfPrincipled', {'Base Color': g.ramp(n, [...]), 'Roughness': .4})
    """

    def __init__(self, tree, clear=True):
        self.t = tree
        if clear:
            tree.nodes.clear()

    def node(self, type, inputs=None, **props):
        n = self.t.nodes.new(type)
        for k, v in props.items():
            setattr(n, k, v)
        for k, v in (inputs or {}).items():
            self.set(n, k, v)
        return n

    def set(self, n, key, v):
        s = n.inputs[key]
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, s)
        elif isinstance(v, bpy.types.Node):
            self.t.links.new(v.outputs[0], s)
        elif s.type == "RGBA" and not isinstance(v, (int, float)) and len(v) == 3:
            s.default_value = (*v, 1.0)
        else:
            s.default_value = v

    def math(self, op, a, b=0.0, c=0.0, clamp=False):
        return self.node("ShaderNodeMath", {0: a, 1: b, 2: c}, operation=op, use_clamp=clamp).outputs[0]

    def vmath(self, op, a, b=(0, 0, 0), scale=None):
        n = self.node("ShaderNodeVectorMath", {0: a}, operation=op)
        if scale is not None:
            self.set(n, "Scale", scale)
        elif len(n.inputs) > 1:
            self.set(n, 1, b)
        return n.outputs["Value"] if op in {"LENGTH", "DOT_PRODUCT", "DISTANCE"} else n.outputs["Vector"]

    def mix(self, fac, a, b, blend="MIX"):
        n = self.node("ShaderNodeMix", {0: fac, 6: a, 7: b}, data_type="RGBA", blend_type=blend)
        return n.outputs[2]

    def mixf(self, fac, a, b):
        return self.node("ShaderNodeMix", {0: fac, 2: a, 3: b}, data_type="FLOAT").outputs[0]

    def mixs(self, fac, a, b):
        return self.node("ShaderNodeMixShader", {0: fac, 1: a, 2: b}).outputs[0]

    def ramp(self, fac, stops, interp="LINEAR"):
        n = self.node("ShaderNodeValToRGB", {0: fac})
        r = n.color_ramp
        r.interpolation = interp
        while len(r.elements) < len(stops):
            r.elements.new(0.5)
        for e, (p, c) in zip(r.elements, stops):
            e.position = p
            e.color = (*c, 1.0) if not isinstance(c, (int, float)) else (c, c, c, 1.0)
        return n.outputs[0]

    def range(self, v, a, b, c=0.0, d=1.0, smooth=False):
        n = self.node("ShaderNodeMapRange", {0: v, 1: a, 2: b, 3: c, 4: d})
        n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        return n.outputs[0]

    def noise(self, scale=5.0, detail=2.0, rough=0.5, vector=None, dist=0.0, color=False):
        n = self.node("ShaderNodeTexNoise", {"Scale": scale, "Detail": detail, "Roughness": rough, "Distortion": dist})
        if vector is not None:
            self.set(n, "Vector", vector)
        return n.outputs[1 if color else 0]

    def coord(self, which="Object"):
        return self.node("ShaderNodeTexCoord").outputs[which]

    def attr(self, name, out="Color", kind="GEOMETRY"):
        return self.node("ShaderNodeAttribute", attribute_name=name, attribute_type=kind).outputs[out]

    def sep(self, v):
        return self.node("ShaderNodeSeparateXYZ", {0: v}).outputs

    def comb(self, x=0.0, y=0.0, z=0.0):
        return self.node("ShaderNodeCombineXYZ", {0: x, 1: y, 2: z}).outputs[0]

    def bump(self, height, strength=0.3, distance=0.01, normal=None):
        n = self.node("ShaderNodeBump", {"Height": height, "Strength": strength, "Distance": distance})
        if normal is not None:
            self.set(n, "Normal", normal)
        return n.outputs[0]

    def out(self, surface=None, volume=None, displacement=None):
        n = self.node("ShaderNodeOutputMaterial")
        for k, v in (("Surface", surface), ("Volume", volume), ("Displacement", displacement)):
            if v is not None:
                self.set(n, k, v)
        return n


def material(name):
    m = bpy.data.materials.get(name)
    if m:
        return m, None
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, Graph(m.node_tree)
