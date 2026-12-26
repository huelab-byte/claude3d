"""Things that are alive: fruit, crockery, toys, clouds, robots and cars with a face.

    from studio.figure import thing
    thing("aamu", kind="mango")
    thing("lal_gari", kind="car", colour="#d8302a")

Kinds: mango apple orange tomato potato chili egg ball drop cloud star moon sun heart cup pot book pencil phone robot rocket ghost car bus.
They share the skeleton and the face of everybody else. limbs=False leaves out arms and legs. A car has wheels that roll.
Any other shape: thing("x", shape=<sdf.Shape>, colour="#...", face_at=0.6)
What keeps a face whole: turn=(a, b) between these heights the body gives way when the head turns (by itself just below the mouth); still=fn(P) -> 1 where no smile
may move the skin; room=fn(P) -> how far it is to a frame round the face. Everything on the head bone belongs above b, everything on the spine below a.
How the mouth opens: gape (1.0) how far, less where little room is below it; full (2.3) how full the lower lip hangs, 2 is an ellipse.
"""
import numpy as np

from . import core, face, fur, materials
from .figure import C, Figure, both, join, keep_below, v3
from .sdf import Shape, capsule, crumbs, ellipsoid, euler, fbm, gradient, noise3, polygonize, round_cone, rounded_box, smoothstep, sphere, unit
from .wardrobe import girth, ring

F32 = np.float32


def _disc(P, c, r):
    return np.linalg.norm((P - np.asarray(c)) / np.asarray(r), axis=1)


# ---------------------------------------------------------------- meshing and painting helpers

def graded(shape, voxel, box, fine=1.8, soft=0.07, project=3):
    """polygonize() with a finer grid inside box = (low corner, high corner): faces get clean lids and lips without a million points on the back."""
    maps = []
    for a in range(3):
        x = np.linspace(float(shape.lo[a]) - 0.3, float(shape.hi[a]) + 0.3, 6000)
        d = 1 + (fine - 1) * smoothstep(box[0][a] - soft, box[0][a], x) * smoothstep(box[1][a] + soft, box[1][a], x)
        maps.append((x, np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(x))])))
    f = shape.fn
    back = lambda G: np.stack([np.interp(G[:, a], maps[a][1], maps[a][0]) for a in range(3)], -1).astype(F32)
    there = lambda p: np.array([np.interp(float(p[a]), *maps[a]) for a in range(3)])
    V, Q = polygonize(Shape(lambda G: f(back(G)), there(shape.lo), there(shape.hi)), voxel, 0)
    V, h = back(V), voxel / fine
    for _ in range(project):
        V = V - gradient(shape, V, h * 0.25) * np.clip(shape(V), -voxel, voxel)[:, None]
    return V.astype(F32), Q


def deep(shape, V, N, h=0.02):
    """0 on open skin, towards 1 down in folds and corners: shade, dirt and moisture collect there."""
    return 1 - np.clip(shape((V + N * h).astype(F32)) / h, 0, 1)


def edge(shape, V, N, h=0.012):
    """0 on flat ground, towards 1 on sharp outer edges: where paint wears off and stone breaks."""
    return 1 - np.clip(-shape((V - N * h).astype(F32)) / h, 0, 1)


def blend(a, b, k):
    k = np.asarray(k)[:, None] if np.ndim(k) == 1 else k
    return a * (1 - k) + b * k


def face_shapes(V, mouth):
    """The mouth shapes of face.py, with a smile and a frown that bend the whole line of the mouth in one clean curve, and an open mouth that is an oval: its corners go down with the jaw."""
    out = face.mouth_shapes(V, mouth)
    c, w, s = np.asarray(mouth["c"], float), mouth["w"], mouth["s"]
    e = mouth.get("slit", 0.9 * w)                                                                          # the corners: the slit is a little shorter on the skin than inside
    d = V - c
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    ax, sg = np.abs(x), np.sign(x)
    t = ax / w
    bend = np.where(t < 1, t ** 2, 1 + 1.4 * (t - 1)) * np.exp(-np.clip(t - 1.0, 0, None) ** 2 / (2 * max(0.42, 0.043 * s / w) ** 2))       # beside a small mouth it needs some way to fade, or a fold stays there
    near = np.exp(-(z / (s * np.where(z < 0, mouth.get("reach", 0.150), 0.150))) ** 2) * np.exp(-np.clip(y - s * 0.05, 0, None) ** 2 / (2 * (s * 0.12) ** 2))
    cheek = np.exp(-(((ax - mouth.get("cheek", w * 1.55)) / (s * 0.120)) ** 2 + ((z - s * 0.090) / (s * 0.105)) ** 2 + (np.clip(y, 0, None) / (s * 0.18)) ** 2))
    up = mouth.get("smile", 1.0) * (1 + mouth.get("crook", 0.0) * np.tanh(2 * x / w))                       # crook: one corner knows more than the other

    def shape(name, dx=0.0, dy=0.0, dz=0.0):
        D = np.zeros_like(V, dtype=float)
        D[:, 0] += dx
        D[:, 1] += dy
        D[:, 2] += dz
        out[name] = (V + D).astype(F32)
    shape("smile", dx=sg * (s * 0.030 * bend * near * up + s * 0.012 * cheek), dy=s * 0.016 * bend * near - s * 0.030 * cheek, dz=s * 0.056 * up * (bend - 0.24 * np.exp(-(t * 1.1) ** 2)) * near + s * 0.018 * cheek)
    soft = np.interp(ax, [w * 0.92, w * 1.6], [s * 0.004, s * 0.09])
    low = smoothstep(0.0, 1.0, 0.5 - z / (2 * soft))
    oval = np.sqrt(np.clip(1 - (ax / (e * 1.02)) ** 2, 0, 1))
    lip = np.exp(-(np.clip(-z, 0, None) / (s * 0.055)) ** 2)
    chin = np.exp(-np.clip(y, 0, None) ** 2 / (2 * (s * 0.17) ** 2)) * np.exp(-(np.clip(-z, 0, None) / (s * mouth.get("jaw", 0.17))) ** 2)
    full = np.sqrt(np.clip(1 - (ax / (e * 1.02)) ** mouth.get("full", 2.3), 0, 1))                          # the lower lip hangs a little fuller than the upper one
    jaw = low * chin * (full * lip + np.maximum(0.9 * full, np.exp(-(ax / (w * 1.15)) ** 4)) * (1 - lip)) * mouth.get("gape", 1.0)
    top = (1 - low) * oval * np.exp(-((z / (s * 0.10)) ** 2 + (np.clip(y, 0, None) / (s * 0.14)) ** 2))
    side = np.exp(-(((ax - e) / (s * 0.075)) ** 2 + (z / (s * 0.085)) ** 2 + (np.clip(np.abs(y) - s * 0.05, 0, None) / (s * 0.10)) ** 2))
    sink = np.clip(1.25 * mouth.get("gape", 1.0) - 0.25, 0, 1) * (1 - oval) * np.exp(-((np.clip(ax - e, 0, None) / (s * 0.070)) ** 2 + (z / (s * 0.095)) ** 2 + (np.clip(np.abs(y) - s * 0.05, 0, None) / (s * 0.10)) ** 2))
    pout = np.exp(-((x / (w * 1.3)) ** 2 + (z / (s * 0.10)) ** 2 + (y / (s * 0.14)) ** 2))
    shape("open", dy=s * 0.05 * jaw, dz=-s * 0.20 * jaw + s * 0.040 * top - s * 0.062 * sink)
    shape("wide_open", dx=sg * s * 0.030 * side, dy=s * 0.028 * jaw, dz=-s * 0.33 * mouth.get("drop", 1.0) * jaw + s * 0.062 * top - s * 0.092 * sink)
    shape("ooh", dx=-x * 0.52 * pout, dy=-s * 0.045 * pout, dz=-s * 0.085 * jaw + s * 0.036 * top - s * 0.026 * sink)
    shape("frown", dx=sg * s * 0.010 * bend * near, dy=s * 0.004 * bend * near, dz=-s * 0.052 * (bend - 0.34 * np.exp(-(t * 1.1) ** 2)) * near)
    return out


class Thing(Figure):
    def __init__(self, name, kind="mango", **spec):
        if kind not in KINDS and "shape" not in spec:
            raise SystemExit(f"Unknown kind of thing: {kind}. There is: {', '.join(sorted(KINDS))}")
        self.what = kind
        self.k = (KINDS[kind](spec) if kind in KINDS else {}) | spec
        super().__init__(name, "thing", **(dict(eyes="#2c1a10", lips=0.0, blush=0.4, sex="boy", age="cub_") | self.k))

    def measure(self):
        k = self.k
        self.solid_shape = S = k["shape"]
        self.leg_len = 0.0 if not k.get("limbs", True) or k.get("wheels") else k.get("leg", 0.20)
        lift = self.leg_len
        f, d = S.fn, np.array([0, 0, lift], F32)
        self.S = Shape(lambda P: f(P - d), S.lo + d, S.hi + d)
        z0, z1 = float(self.S.lo[2]), float(self.S.hi[2])
        self.H = z1
        body = z1 - z0
        self.u = u = k.get("face", 0.62 * min(body, 1.15 * float(S.hi[0] - S.lo[0])))
        zc = z0 + k.get("face_at", 0.60) * body
        self.hc = v3(0, 0, zc)
        self.neck, self.waist, self.crotch = z0 + 0.50 * body, z0 + 0.28 * body, z0 + 0.06 * body
        self.fat, self.female, self.grown = 0.0, False, False
        self.eye_r, self.eye_x = k.get("eye_size", 0.150) * u, k.get("eye_gap", 0.195) * u
        self.eye_z, self.mouth_z = zc + k.get("eye_height", 0.05) * u, zc + k.get("mouth_height", -0.235) * u
        za = z0 + k.get("arm_at", 0.40) * body
        w = girth(self.S, za, 1.0)[0]
        self.sw, self.ra, self.rl, self.hs = w, 0.030, 0.034, k.get("hand", 0.135)
        self.up_dir, self.fo_dir = unit(v3(0.80, -0.05, -0.60)), unit(v3(0.50, -0.30, -0.80))
        self.shoulder = v3(w - 0.03, 0, za)
        self.elbow = self.shoulder + self.up_dir * 0.155 * k.get("arm_scale", 1.0)
        self.wrist = self.elbow + self.fo_dir * 0.145 * k.get("arm_scale", 1.0)
        hx = k.get("leg_gap", 0.45) * girth(self.S, z0 + 0.12 * body, 1.0)[0]
        self.ankle = 0.075
        self.hip = v3(hx, 0, z0 + 0.10 * body)
        self.foot_x = hx
        self.knee = v3(hx, -0.012, (self.hip[2] + self.ankle) / 2)
        self.foot = v3(hx, 0.008, self.ankle)

    def bones(self):
        B = super().bones()
        B[1:4] = [("hips", (0, 0, float(self.S.lo[2]) + 0.02), (0, 0, self.waist), "root"), ("spine", (0, 0, self.waist), (0, 0, self.neck), "hips"), ("head", (0, 0, self.neck), (0, 0, self.H), "spine")]
        for tag, p, r in self.k.get("wheels", []):
            B.append((f"wheel.{tag}", p, np.array(p) + [0, 0, r], "root"))
        return B

    # ------------------------------------------------------------ body and face
    def body_shape(self):
        u = self.u
        self.head = self.S
        w = self.k.get("mouth_width", 0.135) * u
        self.mouth = dict(c=(0.0, self.front(0, self.mouth_z) + 0.006 * u, self.mouth_z), w=w, s=1.35 * u, drop=self.k.get("drop", 0.72), gape=self.k.get("gape", 1.0), full=self.k.get("full", 2.3), jaw=0.26, smile=self.k.get("grin", 1.0), reach=self.k.get("reach", 0.150), crook=self.k.get("crook", 0.0), cheek=max(1.55 * w, 1.32 * self.eye_x))     # more drop, and the chest shows inside the mouth
        cut, a, b = self.mouth_cut(), 0.5 * w, 1.1 * w
        for _ in range(9):
            x = (a + b) / 2
            a, b = (x, b) if cut(np.array([[x, self.front(x, self.mouth_z), self.mouth_z]], F32))[0] < 0 else (a, x)
        self.mouth["slit"] = a
        self.nose = v3(0, self.front(0, self.mouth_z + 0.12 * u), self.mouth_z + 0.12 * u)
        self.neck_r = 0.1 * u
        return self.S

    def trunk(self):
        return self.S

    def body_weights(self, V):
        z = V[:, 2]
        q = (self.H - self.waist) * 0.22
        hp = 1 - smoothstep(self.waist - q, self.waist + q, z)
        b, car = self.neck + q, "wheels" in self.k
        b = b if car else min(b, self.mouth_z - 0.135 * self.u)
        a, b = self.k.get("turn", (min(self.neck - q, b - (0 if car else 1.2 * q)) - self.leg_len, b - self.leg_len))        # between these heights the body gives way when the head turns; the face has to lie above, or it is twisted
        hd = smoothstep(a, b, z - self.leg_len)
        if not car:
            hp = hp * (1 - hd)
        return {"hips": hp, "spine": np.clip(1 - hp - hd, 0, 1), "head": hd * (1 - hp)}

    def place_eyes(self):
        """Centre of the left eye, sunk into the skin, and the way it looks (`eye_turn`: its axes as columns)."""
        k, x, z, R = self.k, self.eye_x, self.eye_z, self.eye_r
        self.eye_stretch = np.array(k.get("eye_shape", (1.0, 0.98, 1.10)), float)
        self.eye = v3(x, self.front(x, z, self.outside) + R * k.get("eye_depth", 0.66), z)
        a, b = self.front(max(x - 0.5 * R, 0), z, self.outside), self.front(x + 0.5 * R, z, self.outside)
        self.splay = 0.0 if k.get("one_eye") else k.get("splay", float(np.degrees(np.arctan2(b - a, R)) * 0.45))
        self.cant = 0.0 if k.get("one_eye") else k.get("cant", 4.0)
        self.eye_turn = euler(0, -self.cant, self.splay)
        return self.eye

    def eye_rim(self, solid):
        """The skin grows up round each eye like a soft hood; the lids slide out from under it."""
        q = self.k.get("hood", 1.18)
        if not q:
            return solid
        return solid.join(both(ellipsoid(self.eye, self.eye_stretch * self.eye_r * q, self.eye_turn)), self.k.get("hood_soft", 0.55) * self.eye_r)

    def crust(self, solid):
        """A last change to the form of the whole body (creatures.py: plates of rock)."""
        return solid

    def pieces(self, whole):
        """The closed bodies the skin is made of: more than one where parts must be able to move apart."""
        return [whole]

    def polish(self, V, Q):
        """A last change to the mesh of the body before anything hangs on it."""
        return V

    def sockets(self):
        """What is cut out of the skin so that the eye can look out: an oval in front of the eyeball."""
        c, M, size = self.eye.astype(F32), self.eye_turn, (self.eye_stretch * self.eye_r).astype(F32)
        a, up, lo = self.k.get("eye_open", (0.985, 0.90, 0.84))
        m = float(size.min())

        def fn(P):
            q = ((P - c) @ M) / size
            r = np.sqrt((q[:, 0] / a) ** 2 + (q[:, 2] / np.where(q[:, 2] > 0, up, lo)) ** 2)
            return np.maximum((r - 1) * min(a, lo), q[:, 1] + 0.12) * m
        return both(Shape(fn, c - 2 * m, c + 2 * m))

    def face_box(self):
        u, z0, z1 = self.u, self.mouth_z - 0.16 * self.u, self.eye_z + 1.35 * self.eye_r * self.eye_stretch[2]
        x = max(self.eye_x + 1.25 * self.eye_r, self.mouth["w"] * 1.3)
        return (-x, -9.0, z0), (x, 0.02 * u, z1)

    def body(self, mat, voxel=None):
        u, k = self.u, self.k
        solid = self.body_shape()
        self.outside = solid
        self.place_eyes()
        self.skin_shape = skin_ = self.crust(self.eye_rim(solid))
        self.whole = whole = skin_.cut(self.mouth_cut(), 0.012 * u).cut(self.sockets(), k.get("lid_soft", 0.13) * self.eye_r)
        V, Q = [], []
        for q in self.pieces(whole):
            a, b = crumbs(*graded(q, voxel or 0.0125 * u, self.face_box(), k.get("fine", 1.8), project=k.get("project", 3)))
            Q.append(b + sum(map(len, V)))
            V.append(a)
        self.piece = np.repeat(np.arange(len(V)), [len(a) for a in V])
        V, Q = np.concatenate(V), np.concatenate(Q)
        V = self.polish(V, Q)
        inside = -self.mouth_cut()(V)
        lining = smoothstep(-0.0045, -0.001, inside)
        skin = smoothstep(0.0015, 0.0065, -skin_(V.astype(F32)))         # red from just below the skin on, never on the lips themselves
        lining = lining * skin
        E = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
        for op in (np.maximum,) * 3 + (np.minimum,) * 3:                  # close little gaps in the red
            new = lining.copy()
            op.at(new, E[:, 0], lining[E[:, 1]])
            op.at(new, E[:, 1], lining[E[:, 0]])
            lining = new
        rim = skin.copy()                                                 # a face that touches the lips has their colour, or red teeth show on a closed mouth
        np.minimum.at(rim, E[:, 0], skin[E[:, 1]])
        np.minimum.at(rim, E[:, 1], skin[E[:, 0]])
        lining = lining * rim
        self.lining, self.lips, self.V_rest, self.Q = lining, smoothstep(-0.0120, -0.0030, inside), V, Q
        shapes = self.shapes(V)
        if "mouth inside" not in materials.mouth_inside(mat).node_tree.nodes:
            raise RuntimeError(f"{mat.name} needs a Principled shader")
        g = core.Graph(mat.node_tree, clear=False)                        # only the skin round the mouth is red behind, not the rims of the eyes
        red = mat.node_tree.nodes["mouth inside"].inputs[0]
        if red.links[0].from_node.type != "MATH":
            mat.node_tree.links.new(g.math("MULTIPLY", red.links[0].from_socket, g.attr("gum", "Fac")), red)
        colour, weights = self.paint(V), self.body_weights(V)
        self.tint = colour
        form = self.form(whole, V, Q)
        shut = (shapes["press"] - V) * k.get("lips_shut", 1.22)           # modelled a little open, resting closed
        V = (V + shut).astype(F32)
        o = self.solid("body", V, Q, mat, weights, colour=colour)
        form["gum"] = (smoothstep(2.6, 1.7, np.linalg.norm((self.V_rest - self.mouth["c"]) / (self.mouth["w"], 9, self.mouth["w"]), axis=1)) * smoothstep(0.0, 0.03 * u, self.sockets()(self.V_rest))).astype(F32)
        for n, a in form.items():
            core.set_attr(o.data, n, a)
        face.add_shapes(o, {n: v + shut for n, v in shapes.items()})
        self.V, self.body_obj = V, o
        self.inside_mouth()
        return o

    def form(self, shape, V, Q):
        """What a material may want to know about the form: attributes "deep" (folds) and "edge" (sharp outer edges)."""
        N, h = fur.vertex_normals(V, fur.triangulate(Q)), self.k.get("relief", 0.016)
        return dict(deep=deep(shape, V, N, h).astype(F32), edge=edge(shape, V, N, h * 0.7).astype(F32))

    def shaded(self, tag, shape, voxel, mat, project=3, side="LR", **kw):
        """A part made from a shape, with the attributes of form(); side "LR" makes it for both sides. Returns (objects, V, Q)."""
        V, Q = polygonize(shape, voxel, project)
        a = self.form(shape, V, Q)
        kw["attrs"] = {n: (lambda P, x=x: x) for n, x in a.items()} | (kw.get("attrs") or {})
        return [self.solid(tag, V, Q, mat, side=s, **kw) for s in (side or [None])], V, Q

    def inside_mouth(self):
        """Teeth and tongue, a little farther back than those of people, or they shine through closed lips. On a round body the lips follow a nod only half: so do they."""
        c, solid = self.mouth["c"], self.solid
        self.mouth["c"] = (c[0], c[1] + self.k.get("teeth_in", 0.012) * self.u, c[2])
        self.solid = lambda tag, V, Q, mat, bone=None, **kw: solid(tag, V, Q, mat, self.body_weights(V), **kw)
        super().inside_mouth()
        self.solid = solid
        self.mouth["c"] = c

    def shapes(self, V):
        """The mouth shapes; the skin may slide up round the eye but never into the lids."""
        out = face_shapes(V, self.mouth)
        size = self.eye_stretch * self.eye_r
        one = self.k.get("one_eye")
        for k in (1,) if one else (1, -1):
            c = self.eye * v3(k, 1, 1)
            r0 = np.linalg.norm((V - c) / size, axis=1)
            near = np.nonzero(r0 < 2.2)[0]
            free = (0.30 + 0.70 * smoothstep(1.02, 1.60, r0[near]))[:, None]
            for name, S in out.items():
                if name == "press":                                       # what closes the lips has to close them right under the eye, too
                    continue
                way = S[near] - V[near]
                if one:                                                   # the mouth is right below the eye: its lower lip may open as far as it likes
                    way = way * np.maximum(free, (smoothstep(0.0, -0.02 * self.u, way[:, 2]) * smoothstep(0.012, -0.012, (V[near, 2] - self.mouth_z) / self.u))[:, None])
                else:
                    way = way * free
                q = (V[near] + way - c) / size
                r = np.linalg.norm(q, axis=1)
                want = np.minimum(r0[near], 1.15)
                q = q * np.maximum(1.0, want / np.maximum(r, 1e-6))[:, None]
                S[near] = (c + q * size).astype(S.dtype)
        if "still" in self.k:                                             # places no smile may move (the frame round a robot's face): fn(P) -> 1
            free = (1 - np.asarray(self.k["still"](V.astype(float) - [0, 0, self.leg_len]), F32))[:, None]
            out = {n: (V + (S - V) * free).astype(S.dtype) for n, S in out.items()}
        if "room" in self.k:                                              # and no point goes farther than 0.8 of the way to that frame: fn(P) -> distance
            most = 0.8 * np.maximum(self.k["room"](V.astype(float) - [0, 0, self.leg_len]), 1e-5)
            for n, S in out.items():
                far = np.linalg.norm(S - V, axis=1)
                out[n] = (V + (S - V) * (most * np.tanh(far / most) / np.maximum(far, 1e-9))[:, None]).astype(S.dtype)
        return out

    def paint(self, V):
        P = V - [0, 0, self.leg_len]
        base = self.k.get("colour", "#e8b52c")
        c = self.k["paint"](P.astype(float)) if "paint" in self.k else np.tile(C(base), (len(V), 1))
        self.skin = C(self.k.get("lid", base))
        e = self.front(0.30 * self.u, self.hc[2] - 0.12 * self.u)
        x = np.abs(V[:, 0])
        k = self.k.get("blush", 0.4) * np.exp(-((x - 0.34 * self.u) ** 2 + (V[:, 1] - e) ** 2 + (V[:, 2] - self.hc[2] + 0.12 * self.u) ** 2) / (0.085 * self.u) ** 2)[:, None]
        c = blend(c, np.clip(c * [0.95, 0.40, 0.42] + C("#e8705a") * 0.42, 0, 1), k)
        m = self.lips[:, None] * self.k.get("lip_tint", 0.55)
        c = c * (1 - m) + np.clip(self.skin * [0.75, 0.45, 0.45], 0, 1) * m
        return c * (1 - self.lining[:, None]) + C("#6d1520") * self.lining[:, None]

    # ------------------------------------------------------------ eyes and brows
    def eyes(self, skin_mat, colour=None, hairs=0, fur_mat=None, hair_len=0.0, iris_r=0.64, cant=None, splay=None):
        """Eyeballs and lids. The lids belong to the skin: same material, same colour, a dark line along the edge, short coat if the body has one."""
        k, R, c0 = self.k, self.eye_r, self.eye
        iris = k.get("eyes", self.spec.get("eyes", "#5a3416"))
        c = C(iris)
        inner = k.get("eyes_inner") or "#" + "".join(f"{int(255 * min(1, v)):02x}" for v in (np.clip(c * 2.6 + 0.02, 0, 1) ** (1 / 2.2)))
        em, cm = materials.eye(f"{self.name}_eye", iris, inner, iris_r), materials.cornea()
        if colour is None:                                                # the colour of the skin round the eye
            e = (self.V_rest - c0) @ self.eye_turn / (self.eye_stretch * R)
            q = (np.abs(np.linalg.norm(e, axis=1) - 1.32) < 0.16) & (self.lining < 0.1)
            lids = [np.median(self.tint[q & up], 0) if (q & up).any() else self.skin for up in (e[:, 2] > 0.4, e[:, 2] < -0.4)]
        else:
            lids = [colour, colour]
        self.lid = np.asarray(lids[0], F32)
        line = C(k["lash"]) if "lash" in k else np.clip(self.lid * 0.16, 0, 1)
        wide = k.get("lash_wide", 5.0)
        for side, s in (("L", 1), ("R", -1)):
            sock = core.empty(f"{self.name}_socket.{side}", self.coll, (s * c0[0], c0[1], c0[2]), R)
            sock.rotation_euler = (0, np.radians(-s * self.cant), np.radians(s * self.splay))
            sock.scale = self.eye_stretch * R
            core.bpy.context.view_layer.update()
            core.bone_parent(sock, self.arm, "head")
            V, F = core.uv_sphere(1.0, 72, 40)
            rr, front = np.hypot(V[:, 0], V[:, 2]), V[:, 1] < 0
            q = front & (rr < iris_r)
            V[q, 1] = -(np.sqrt(1 - iris_r ** 2) - 0.10 * (1 - (rr[q] / iris_r) ** 2))      # the iris is a shallow bowl
            ball = core.mesh_object(f"{self.name}_eye.{side}", V, F, self.coll, [em])
            ball["pupil"] = 0.46
            ball.parent = sock
            V, F = core.uv_sphere(1.0, 72, 40)
            rr = np.hypot(V[:, 0], V[:, 2])
            V = V * (1.010 + np.where(V[:, 1] < 0, np.clip(1 - (rr / (iris_r * 1.25)) ** 2, 0, 1) ** 1.5 * 0.045, 0))[:, None].astype(F32)
            glass = core.mesh_object(f"{self.name}_cornea.{side}", V, F, self.coll, [cm])
            glass.visible_shadow = False
            glass.parent = ball
            for tag, up in (("lidU", True), ("lidD", False)):
                lid = np.asarray(lids[0 if up else 1], F32)
                V, Q = face.lid_mesh(up, inner=1.032, outer=k.get("lid_out", 1.110))
                o = core.mesh_object(f"{self.name}_{tag}.{side}", V, Q, self.coll, [skin_mat])
                a = np.degrees(np.arctan2(V[:, 2] * (1 if up else -1), -V[:, 1]))
                rest = V * [s, 1, 1] * (self.eye_stretch * R) + c0 + [0.31, 0.17, 0.0]                  # its own piece of the skin's pattern
                col = np.tile(lid, (len(V), 1)) * (1 + 0.10 * noise3(rest, 26, 5))[:, None]
                col = blend(col, np.clip(lid * [0.95, 0.62, 0.58], 0, 1), 0.35 * smoothstep(26, 6, a))
                col = blend(col, line, smoothstep(wide + 1.5, wide - 1.5, a) * (np.linalg.norm(V, axis=1) > 1.034))
                core.set_attr(o.data, "rest", rest, "FLOAT_VECTOR")
                core.set_attr(o.data, "skin", core.rgba(col), "FLOAT_COLOR")
                o.parent = sock
                if hairs:
                    T = fur.triangulate(Q)
                    dens = ((np.linalg.norm(V, axis=1) > 1.06) & (a > wide + 1)).astype(F32)
                    tri, bary, P0, N0 = fur.scatter(V, T, hairs, dens, self.rng)
                    flow = np.stack([P0[:, 0] * 0.8, np.zeros(len(P0)), np.full(len(P0), 1.0 if up else -1.0)], -1)
                    long = self.rng.uniform(0.6, 1.1, len(P0)) * (1 - (0 if up else k.get("lid_short", 0.0)) * (0.55 + 0.45 * smoothstep(20, 50, np.degrees(np.arctan2(-P0[:, 2], -P0[:, 1])))))
                    P = fur.grow(P0, N0, (hair_len / R) * long.astype(F32), flow, self.rng, segs=3, lift=0.42, wave=0.12, wave_scale=2.0, frizz=0.12, clumps=((9, 0.25, 1.4),))
                    h = fur.curves_object(f"{self.name}_{tag}_fur.{side}", P, self.coll, fur_mat, k.get("fuzz_r", 0.0010) / R, colour=np.tile(lid, (len(P0), 1)), tip=np.tile(np.clip(lid * 1.5 + 0.03, 0, 1), (len(P0), 1)))
                    h.parent = o
        return self.eye

    def brows(self, fur_mat, skin_mat, colour):
        """Brows made of what the body is made of. style: tuft (short soft hair), feather (like a moth's feeler), ridge (a fold of skin, a plate)."""
        k, u, R = self.k, self.u, self.eye_r
        b = dict(size=1.0, height=0.150, thick=1.0, style="tuft", length=1.0, arch=1.0, out=0.012) | (k.get("brows") or {}) | (self.spec.get("brows") or {})
        z = self.eye_z + b["height"] * u + 0.25 * R
        x = self.eye_x * b.get("apart", 1.04)
        at = self.skin_shape
        y = self.front(x, z, at) - b["out"] * u
        self.brow = v3(x, y, z)
        L, H = 0.088 * b["size"] * u, 0.0165 * b["thick"] * u
        d = 0.06 * u
        yaw = 0.0 if k.get("one_eye") else float(np.degrees(np.arctan2(self.front(x + d, z, at) - self.front(max(x - d, 0), z, at), 2 * d)))
        n = 9
        t = np.linspace(-1, 1, n)                                          # from the nose to the temple
        path = np.stack([L * t, 0.10 * L * t ** 2, H * b["arch"] * (0.9 - 1.6 * (t - 0.05) ** 2)], -1)
        fat = H * np.interp(t, [-1, -0.55, 0.2, 1], [0.55, 1.0, 0.85, 0.28])
        if b["style"] == "ridge":
            fat = fat * b.get("fat", 1.6)
        s0 = join([round_cone(p, q, r, w) for p, q, r, w in zip(path[:-1], path[1:], fat[:-1], fat[1:])], 0.4 * H)
        if b.get("shape"):                                                 # a brow of one's own: fn(L, H) -> Shape for the left side
            s0 = b["shape"](L, H)
        V0, Q0 = polygonize(s0, max(H * 0.16, 0.0022))
        for side, s in (("L", 1), ("R", -1)):
            V = (V0 * [s, 1, 1]).astype(F32)
            Q = Q0 if s > 0 else Q0[:, ::-1].copy()
            o = core.mesh_object(f"{self.name}_brow.{side}", V, Q.copy(), self.coll, [skin_mat])
            rest = V0 + self.brow + [0.4, 0.2, 0]
            tone = 1.0 if b["style"] == "ridge" else 0.62
            core.set_attr(o.data, "rest", rest, "FLOAT_VECTOR")
            col = b["paint"](V0, rest) if "paint" in b else np.tile(colour * tone, (len(V), 1)) * (1 + 0.12 * noise3(rest, 40, 3))[:, None]
            core.set_attr(o.data, "skin", core.rgba(col), "FLOAT_COLOR")
            o.location = (s * x, y, z)
            o.rotation_euler = (0, 0, np.radians(s * yaw))
            core.bpy.context.view_layer.update()
            core.bone_parent(o, self.arm, "head")
            if b["style"] == "ridge" and not b.get("hairs"):
                continue
            m = int(b.get("hairs", 1300 if b["style"] == "tuft" else 420))
            T = fur.triangulate(Q)
            tri, bary, P0, N0 = fur.scatter(V, T, m, (V[:, 1] < H * 0.6).astype(F32), self.rng)
            q = np.clip(P0[:, 0] * s / L, -1, 1)
            flow = np.stack([s * (0.35 + 0.65 * smoothstep(-0.9, 0.2, q)), np.full(m, -0.10), 0.85 - 0.95 * smoothstep(-0.8, 0.9, q)], -1)
            ln = 0.050 * u * b["length"] * self.rng.uniform(0.6, 1.15, m) * np.interp(q, [-1, -0.3, 0.7, 1], [0.70, 1.0, 0.95, 0.75])
            P = fur.grow(P0, N0, ln.astype(F32), flow, self.rng, segs=5, lift=0.30 if b["style"] == "tuft" else 0.12, wave=0.10, wave_scale=1.2 / L, frizz=0.07, clumps=((26, 0.55, 1.2),))
            c = np.tile(colour, (m, 1)) * self.rng.uniform(0.8, 1.15, (m, 1))
            h = fur.curves_object(f"{self.name}_brow_fur.{side}", P, self.coll, fur_mat, 0.0024 * u * b.get("r", 1.0), 0.2, colour=c, tip=np.clip(c * 1.6 + 0.01, 0, 1))
            h.parent = o

    # ------------------------------------------------------------ hands
    def fingers(self):
        """Short, round fingers (the bones follow them): thumb, first and middle finger; the little one rides with the middle one."""
        d, W, hs = self.fo_dir, self.wrist, self.hs
        n = unit(v3(-1, -0.15, 0.0) - d * (v3(-1, -0.15, 0.0) @ d))
        a = unit(np.cross(n, d))
        a = -a if a[1] > 0 else a
        self.palm, self.across = n, a
        bend = lambda q: unit(d * np.cos(np.radians(q)) + n * np.sin(np.radians(q)))
        kn = W + d * hs * 0.50
        return [("th", W + d * hs * 0.20 + a * hs * 0.19 + n * hs * 0.04, unit(a * 0.92 + d * 0.50 + n * 0.20), unit(a * 0.52 + d * 0.84 + n * 0.18), hs * 0.36),
                ("ix", kn + a * hs * 0.180, unit(bend(10) + a * 0.20), unit(bend(22) + a * 0.12), hs * 0.42),
                ("fg", kn - a * hs * 0.015, unit(bend(12) - a * 0.02), bend(27), hs * 0.45)]

    def finger_shapes(self, r=0.118):
        out = []
        r = self.k.get("finger", r)
        for tag, b, d1, d2, ln in self.fingers():
            many = [(b, ln, 0.0)] if tag != "fg" else [(b, ln, 0.0), (b - self.across * self.hs * 0.195 - self.fo_dir * self.hs * 0.06, ln * 0.84, 0.16)]
            for p, l, side in many:
                e1, e2 = unit(d1 - self.across * side), unit(d2 - self.across * side * 0.6)
                j, t = p + e1 * l * 0.52, p + e1 * l * 0.52 + e2 * l * 0.48
                q = self.hs * r * (1.08 if tag == "th" else 1.0)
                out.append((tag, p, j, t, round_cone(p - e1 * self.hs * 0.08, j, q * 1.04, q * 0.98).join(round_cone(j, t, q * 0.98, q * 1.02), 0.02 * self.hs)))
        return out

    def hand_shape(self):
        d, n, a, W, hs = self.fo_dir, self.palm, self.across, self.wrist, self.hs
        R = np.stack([a, d, n], 1)
        s = ellipsoid(W + d * hs * 0.30, v3(0.285, 0.290, 0.175) * hs, R.astype(F32)).join(round_cone(W - d * hs * 0.10, W + d * hs * 0.12, self.ra * 0.72, hs * 0.17), 0.08 * hs)
        for tag, p, j, t, f in self.finger_shapes():
            s = s.join(f, 0.050 * hs)
        return s

    # ------------------------------------------------------------ a coat of very short hair
    def corner_of(self, verts):
        """For each vertex of the body a triangle (as in fur.triangulate) that starts with it: the place to bind a hair to."""
        if not hasattr(self, "_corner"):
            M = len(self.Q)
            self._corner = np.full(len(self.V), -1)
            self._corner[self.Q[:, 0]] = np.arange(M)
            left = self._corner < 0                                       # corners that never come first in a face: take a neighbour
            for j in (1, 2, 3):
                self._corner[self.Q[:, j]] = np.where(self._corner[self.Q[:, j]] < 0, np.arange(M), self._corner[self.Q[:, j]])
        return self._corner[verts]

    def fuzz(self, tag, o, V, Q, n, length, colour, density=None, flow=None, side=None, bound=True, lift=0.55, r=None, tip=1.6, segs=3, clumps=((22, 0.30, 1.3), (6, 0.25, 1.5)), droop=0.05, wave=0.16, frizz=0.10):
        """Velvet, down, a bumblebee's collar: short hair on any part. length, colour, flow and density: a value, one per vertex of V, or a function of the points (left side)."""
        m = np.array([-1 if side == "R" else 1, 1, 1], F32)
        V, Q = (V * m).astype(F32), Q if side != "R" else Q[:, ::-1].copy()
        T = fur.triangulate(Q)
        dens = density(V.astype(float) * m) if callable(density) else 1.0 if density is None else density
        tri, bary, P0, N0 = fur.scatter(V, T, int(n), np.broadcast_to(np.asarray(dens, float), (len(V),)), self.rng)
        L = P0.astype(float) * m
        fn = lambda q: q(L) if callable(q) else np.einsum("ni...,ni->n...", np.asarray(q)[T[tri]], bary) if np.ndim(q) and len(q) == len(V) else q
        ln = np.broadcast_to(np.asarray(fn(length), float), (len(L),)) * self.rng.uniform(0.65, 1.15, len(L))
        fl = np.broadcast_to(np.asarray(fn(flow if flow is not None else v3(0, 0.12, -1)), float), L.shape) * m
        S = fur.grow(P0, N0, ln.astype(F32), fl.astype(F32), self.rng, segs=segs, lift=lift, droop=droop, wave=wave, wave_scale=9.0, frizz=frizz, clumps=clumps)
        c = np.broadcast_to(np.asarray(fn(colour), float), L.shape) * self.rng.uniform(0.86, 1.12, (len(L), 1))
        h = fur.curves_object(f"{self.name}_{tag}_fuzz{'.' + side if side else ''}", S, self.coll, self.fuzz_mat, r or self.k.get("fuzz_r", 0.0010), 0.2, c, np.clip(c * tip + 0.02, 0, 0.96))
        if bound:
            fur.bind(h, o, self.atlas(o), tri, bary)
        else:
            h.parent = o
        self.hairs.append(h)
        return h

    def atlas(self, o):
        """The map that tells hair where on a mesh it grows (made once)."""
        if not hasattr(self, "_atlas"):
            self._atlas = {}
        if o.name not in self._atlas:
            self._atlas[o.name] = fur.atlas_uv(o, None)
        return self._atlas[o.name]

    def limbs(self):
        """Rubber arms with white gloves, thin legs with round shoes."""
        k, u = self.k, self.u
        rub = materials.painted("Rubber", 0.45, 0.2)
        glove = materials.painted("Glove", 0.7, 0, 0.2, 200)
        c = C(k.get("limb_colour", "#241a18"))
        S, E, W, r = self.shoulder, self.elbow, self.wrist, self.ra
        s = round_cone(S - self.up_dir * 0.03, E, r, r * 0.92).join(round_cone(E, W + self.fo_dir * 0.02, r * 0.92, r * 0.88), 0.02)
        V, Q = polygonize(s, 0.0085)
        for side in "LR":
            self.solid("arm", V, Q, rub, self.arm_weights(V, fingers=False), colour=c, side=side)
        h = self.hand_shape().join(ring(W, self.fo_dir, r * 1.05, 0.013), 0.01)
        h = keep_below(h, W - self.fo_dir * 0.012, -self.fo_dir)
        V, Q = polygonize(h, 0.0062)
        for side in "LR":
            w = self.arm_weights(V)
            w["hand.*"] = w["hand.*"] + w.pop("arm.*") + w.pop("fore.*")
            self.solid("glove", V, Q, glove, w, colour=C(k.get("glove", "#f7f5ef")), side=side)
        V, Q = polygonize(round_cone(self.hip, self.foot, self.rl, self.rl * 0.9), 0.0095)
        for side in "LR":
            self.solid("leg", V, Q, rub, self.leg_weights(V), colour=c, side=side)
        x = self.foot_x
        shoe = ellipsoid((x + 0.004, -0.050, 0.048), (0.056, 0.105, 0.052), (0, 0, 5)).join(ellipsoid((x, 0.02, 0.055), (0.048, 0.055, 0.052)), 0.03).join(ring((x, 0.012, 0.092), (0, 0, 1), 0.036, 0.013), 0.01)
        V, Q = polygonize(keep_below(shoe, (0, 0, 0), (0, 0, -1)), 0.008)
        sh, so = C(k.get("shoe", "#c8362c")), C("#f4f1e8")
        for side in "LR":
            self.solid("shoe", V, Q, materials.painted("ShoeLeather", 0.45, 0.15), bone="foot.*", colour=np.where(V[:, 2:3] < 0.016, so, sh), side=side)


# ---------------------------------------------------------------- shapes. The bottom of each stands at z = 0.

def grad(*stops):
    """Colour by height: (z, '#hex') pairs."""
    zs, cs = [s[0] for s in stops], np.array([C(s[1]) for s in stops])
    return lambda P: np.stack([np.interp(P[:, 2], zs, cs[:, i]) for i in range(3)], -1)


def _leaf(p, d, size, colour="#3f8f2a"):
    def make(f):
        q = p + v3(0, 0, f.leg_len)
        a = unit(v3(*d))
        side = unit(np.cross(a, v3(0, 0, 1)))
        R = np.stack([side, a, np.cross(side, a)], 1).astype(F32)
        s = ellipsoid(q + a * size * 0.55, v3(size * 0.30, size * 0.60, size * 0.05), R)
        stem = round_cone(q - v3(0, 0, 0.03), q + v3(0.01, 0, 0.06), 0.014, 0.010)
        f.mesh("leaf", s, 0.008, materials.painted("LeafSkin", 0.35, 0.3, 0.2, 40, sss=0.1), bone="head", colour=C(colour))
        f.mesh("stem", stem, 0.006, materials.painted("Stem", 0.7), bone="head", colour=C("#6b4a2a"))
    return make


def mango(s):
    e = ellipsoid((0.0, 0, 0.34), (0.295, 0.250, 0.340)).join(ellipsoid((0.075, 0, 0.52), (0.215, 0.205, 0.180)), 0.20)
    def paint(P):
        k = smoothstep(0.25, 0.68, P[:, 2] + 0.45 * P[:, 0] + 0.05 * fbm(P, 6, 2))[:, None]
        red = smoothstep(0.35, 0.75, P[:, 2] - 0.7 * P[:, 0] + 0.10 * fbm(P, 5, 2, seed=3))[:, None] * 0.55
        c = C("#f2a516") * (1 - k) + C("#8fae2a") * k
        c = c * (1 - red) + C("#e4572a") * red
        return c * (1 - 0.25 * smoothstep(0.55, 0.75, noise3(P, 55, 2)))[:, None]
    return dict(shape=e, paint=paint, lid="#f0a51c", face_at=0.55, rough=0.34, sss=0.25, extra=[_leaf(v3(0.10, 0, 0.685), (0.9, -0.25, 0.35), 0.24)])


def apple(s, c="#d02a26", top="#e8b23a", leaf=True):
    e = ellipsoid((0, 0, 0.30), (0.325, 0.310, 0.300)).cut(ellipsoid((0, 0, 0.64), (0.13, 0.13, 0.085)), 0.10)
    return dict(shape=e, paint=lambda P: C(s.get("colour", c)) * (1 - 0.35 * _r(P)[:, None]) + C(top) * 0.35 * _r(P)[:, None], lid=s.get("colour", c), rough=0.25, sss=0.2, extra=[_leaf(v3(0, 0, 0.56), (0.9, -0.2, 0.45), 0.22)] if leaf else [])


def _r(P):
    return smoothstep(0.42, 0.58, P[:, 2] + 0.05 * fbm(P * [1, 1, 0.2], 14, 2))


def orange(s):
    return apple(s, "#f0861a", "#f5a53a") | dict(dimples=0.5, rough=0.42)


def tomato(s):
    e = ellipsoid((0, 0, 0.27), (0.335, 0.325, 0.265)).bump(lambda P: np.cos(5 * np.arctan2(P[:, 0], P[:, 1])) * np.clip(P[:, 2] / 0.5, 0, 1), 0.010)
    return dict(shape=e, colour=s.get("colour", "#dd2f22"), rough=0.20, sss=0.25, extra=[_leaf(v3(0, 0, 0.53), (a, b, 0.1), 0.15) for a, b in ((0.9, -0.5),)])


def potato(s):
    e = ellipsoid((0, 0, 0.36), (0.275, 0.235, 0.360)).join(ellipsoid((-0.03, 0, 0.52), (0.21, 0.20, 0.17)), 0.15).bump(lambda P: fbm(P, 5, 2, seed=4), 0.018)
    return dict(shape=e, paint=lambda P: C("#c69a5c") * (1 - 0.30 * smoothstep(0.35, 0.6, noise3(P, 16, 3)))[:, None], lid="#bd9155", rough=0.75, dimples=0.3)


def chili(s):
    pts = [v3(0, 0, 0.78), v3(0, 0, 0.55), v3(0.02, 0, 0.32), v3(0.07, 0, 0.14), v3(0.15, 0, 0.05)]
    e = join([round_cone(a, b, r1, r2) for a, b, r1, r2 in zip(pts[:-1], pts[1:], (0.15, 0.17, 0.125, 0.07), (0.17, 0.125, 0.07, 0.03))], 0.05)
    return dict(shape=e, colour=s.get("colour", "#cf1f1a"), rough=0.18, sss=0.15, face_at=0.66, face=0.36, limbs=s.get("limbs", True), leg_gap=0.5, extra=[_leaf(v3(0, 0, 0.90), (0.6, 0, 0.8), 0.12)])


def egg(s):
    e = ellipsoid((0, 0, 0.34), (0.260, 0.255, 0.340)).join(ellipsoid((0, 0, 0.26), (0.275, 0.27, 0.26)), 0.15)
    return dict(shape=e, colour=s.get("colour", "#f3e3cd"), rough=0.5, sss=0.3)


def ball(s):
    c1, c2 = C(s.get("colour", "#e23b2e")), C(s.get("colour2", "#f5f2e8"))
    def paint(P):
        q = P - [0, 0, 0.33]
        a = np.arctan2(q[:, 0], -q[:, 1]) + 0.26
        return np.where((np.floor(a / np.pi * 3) % 2 == 0)[:, None], c1, c2)
    return dict(shape=sphere((0, 0, 0.33), 0.33), paint=paint, lid=s.get("colour", "#e23b2e"), rough=0.28)


def drop(s):
    e = sphere((0, 0, 0.27), 0.27).join(round_cone((0, 0, 0.38), (0, 0, 0.74), 0.20, 0.012), 0.12)
    return dict(shape=e, paint=grad((0, "#2f86d8"), (0.4, "#58b4ee"), (0.75, "#c9ecff")), lid="#58b4ee", rough=0.08, sss=0.5, face_at=0.40)


def cloud(s):
    b = [sphere((0, 0, 0.30), 0.27), sphere((0.27, 0.02, 0.24), 0.20), sphere((-0.28, 0.02, 0.22), 0.19), sphere((0.13, 0.03, 0.46), 0.19), sphere((-0.13, 0.03, 0.44), 0.18)]
    return dict(shape=keep_below(join(b, 0.07), (0, 0, 0.05), (0, 0, -1), 0.06), colour=s.get("colour", "#f4f8fd"), rough=0.9, sss=0.6, limbs=s.get("limbs", False), face=0.42, face_at=0.50)


def star(s):
    def fn(P):
        q = P - np.array([0, 0, 0.38], F32)
        a = np.arctan2(q[:, 0], q[:, 2])
        k = np.abs(((a / (2 * np.pi) * 5 + 0.5) % 1) - 0.5) * 2                      # 0 at a tip, 1 between two tips
        r = np.hypot(q[:, 0], q[:, 2])
        R = 0.385 - 0.185 * k ** 0.85
        edge = (r - R) * 0.72
        return np.sqrt(np.clip(edge + 0.09, 0, None) ** 2 + q[:, 1] ** 2) - 0.09 + np.minimum(edge + 0.09, 0) * 0.25
    return dict(shape=Shape(fn, (-0.42, -0.14, -0.04), (0.42, 0.14, 0.80)), colour=s.get("colour", "#f7c92e"), rough=0.3, sss=0.3, face=0.40, face_at=0.52, glow=0.4, limbs=s.get("limbs", False))


def moon(s):
    c = C(s.get("colour", "#f0e3b8"))
    e = sphere((0, 0, 0.36), 0.36).bump(lambda P: -smoothstep(0.35, 0.6, noise3(P, 6, 8)), 0.012)
    return dict(shape=e, paint=lambda P: c * (1 - 0.22 * smoothstep(0.35, 0.6, noise3(P, 6, 8)))[:, None], lid=s.get("colour", "#e8dcb0"), rough=0.8, glow=0.35, limbs=s.get("limbs", False))


def sun(s):
    def rays(f):
        q = v3(0, 0.02, 0.36 + f.leg_len)
        sh = join([round_cone(q + v3(np.sin(a), 0, np.cos(a)) * 0.33, q + v3(np.sin(a), 0, np.cos(a)) * (0.52 if i % 2 else 0.46), 0.055, 0.012) for i, a in enumerate(np.linspace(0, 2 * np.pi, 14, endpoint=False))])
        f.mesh("rays", sh, 0.011, f.skin_mat, bone="head", colour=C("#f59a1c"))
    return dict(shape=sphere((0, 0, 0.36), 0.33), colour=s.get("colour", "#fbc02a"), rough=0.4, glow=0.8, limbs=s.get("limbs", False), extra=[rays])


def heart(s):
    e = both(round_cone((0.145, 0, 0.47), (0.0, 0, 0.13), 0.175, 0.085))
    return dict(shape=e.grow(0.01), colour=s.get("colour", "#e2274a"), rough=0.2, sss=0.2, face=0.42, face_at=0.62)


def cup(s):
    c, c2 = C(s.get("colour", "#f4efe4")), C(s.get("colour2", "#c8362c"))
    e = round_cone((0, 0, 0.10), (0, 0, 0.62), 0.20, 0.29)
    e = keep_below(keep_below(e, (0, 0, 0.56), (0, 0, 1), 0.02), (0, 0, 0.0), (0, 0, -1), 0.05)
    e = e.cut(keep_below(round_cone((0, 0, 0.16), (0, 0, 0.66), 0.175, 0.262), (0, 0, 0.40), (0, 0, -1)), 0.012)
    def extra(f):
        z = v3(0, 0, f.leg_len)
        tea = keep_below(keep_below(round_cone((0, 0, 0.16), (0, 0, 0.66), 0.180, 0.266), (0, 0, 0.49), (0, 0, 1)), (0, 0, 0.42), (0, 0, -1))
        V, Q = polygonize(tea, 0.011)
        f.solid("tea", (V + z).astype(F32), Q, materials.painted("Tea", 0.08, 0.6), bone="head", colour=C("#a5561c"))
        h = ring(v3(0.33, 0, 0.32) + z, (0, 1, 0), 0.105, 0.030)
        f.mesh("handle", h, 0.010, f.skin_mat, weights=f.body_weights, colour=c)
    paint = lambda P: np.where(((np.abs(P[:, 2] - 0.50) < 0.018) | (P[:, 2] < 0.045))[:, None], c2, c)
    return dict(shape=e, paint=paint, lid=s.get("colour", "#e9e2d4"), rough=0.12, coat=0.6, arm_at=0.45, face=0.44, face_at=0.52, extra=[extra])


def pot(s):
    c = C(s.get("colour", "#b4562c"))
    e = ellipsoid((0, 0, 0.27), (0.33, 0.32, 0.27)).join(keep_below(round_cone((0, 0, 0.44), (0, 0, 0.70), 0.17, 0.23), (0, 0, 0.62), (0, 0, 1)), 0.08).join(ring((0, 0, 0.61), (0, 0, 1), 0.215, 0.030), 0.02)
    e = e.cut(round_cone((0, 0, 0.45), (0, 0, 0.9), 0.14, 0.24), 0.01)
    def paint(P):
        z = P[:, 2]
        a = np.arctan2(P[:, 0], -P[:, 1])
        w = (np.abs(z - 0.445) < 0.012) | (np.abs(z - 0.12 - 0.012 * np.cos(a * 16)) < 0.010)
        return np.where(w[:, None], C("#f2e6cf"), c * (1 + 0.10 * fbm(P * [1, 1, 6], 9, 2))[:, None])
    return dict(shape=e, paint=paint, lid=s.get("colour", "#b4562c"), rough=0.75, face=0.40, face_at=0.42)


def book(s):
    c, page = C(s.get("colour", "#2f6fb0")), C("#f3ead2")
    e = rounded_box((0, 0, 0.40), (0.29, 0.075, 0.40), 0.03).cut(rounded_box((0.06, 0, 0.40), (0.26, 0.048, 0.375), 0.005), 0.004).join(rounded_box((0.02, 0, 0.40), (0.255, 0.052, 0.372), 0.01))
    def paint(P):
        inside = (np.abs(P[:, 1]) < 0.050) & (P[:, 0] > -0.24)
        frame = (np.abs(np.maximum(np.abs(P[:, 0]) / 0.255, np.abs(P[:, 2] - 0.40) / 0.365) - 0.93) < 0.022) & (P[:, 1] < -0.05)
        lines = 1 - 0.12 * (np.sin(P[:, 1] * 900) > 0)
        return np.where(inside[:, None], page * lines[:, None], np.where(frame[:, None], C("#e9c65a"), c))
    return dict(shape=e, paint=paint, lid=s.get("colour", "#2f6fb0"), rough=0.5, face=0.42, face_at=0.56)


def pencil(s):
    c = C(s.get("colour", "#f2b41e"))
    def fn(P):
        a = np.arctan2(P[:, 0], P[:, 1])
        r = np.hypot(P[:, 0], P[:, 1]) * np.cos(((a + np.pi / 6) % (np.pi / 3)) - np.pi / 6)
        cone = 0.150 - np.clip(P[:, 2] - 0.80, 0, None) * 0.52
        return np.maximum((r - np.maximum(cone, 0.0)) * 0.88, np.maximum(-P[:, 2], P[:, 2] - 1.07))
    def paint(P):
        z = P[:, 2] + 0.018 * np.cos(np.arctan2(P[:, 0], P[:, 1]) * 6)
        out = np.tile(c, (len(P), 1))
        out[z > 0.80] = C("#e9c79a")
        out[P[:, 2] > 0.99] = C("#26262b")
        out[P[:, 2] < 0.17] = C("#b9bcc2")
        out[P[:, 2] < 0.10] = C("#e8837f")
        return out
    return dict(shape=Shape(fn, (-0.17, -0.17, 0), (0.17, 0.17, 1.08)), paint=paint, lid=s.get("colour", "#f2b41e"), rough=0.35, coat=0.3, face=0.30, face_at=0.56, leg=0.16)


def phone(s):
    e = rounded_box((0, 0, 0.40), (0.215, 0.040, 0.40), 0.036)
    def paint(P):
        scr = (np.abs(P[:, 0]) < 0.19) & (np.abs(P[:, 2] - 0.40) < 0.355) & (P[:, 1] < -0.02)
        return np.where(scr[:, None], grad((0, "#2b7fd4"), (0.8, "#8fd6f0"))(P), C(s.get("colour", "#1f2229")))
    return dict(shape=e, paint=paint, lid="#5db0e2", rough=0.10, coat=0.8, face=0.36, face_at=0.56)


def robot(s):
    """A small robot of painted sheet metal: plates with seams and screws, a dial on his chest, rubber hoses for arms and legs, and a lamp that shows he is awake."""
    c, c2, dark = C(s.get("colour", "#5fb0c9")), C(s.get("colour2", "#e9eef0")), C("#33373e")
    steel = C("#c9ced2")
    rect = lambda x, z, a, b, r: np.hypot(np.maximum(np.abs(x) - a + r, 0), np.maximum(np.abs(z) - b + r, 0)) + np.minimum(np.maximum(np.abs(x) - a + r, np.abs(z) - b + r), 0) - r
    line = lambda d, w=0.0042: -np.exp(-(d / w) ** 2)
    front = lambda P, y=-0.10: smoothstep(y + 0.03, y, P[:, 1])
    plate = lambda P: rect(P[:, 0], P[:, 2] - 0.62, 0.222, 0.152, 0.075)
    chest = lambda P: rect(P[:, 0], P[:, 2] - 0.215, 0.150, 0.132, 0.030)
    dent = lambda P, *many: -np.minimum(sum(a * np.exp(-(np.linalg.norm(P - np.array(p), axis=1) / r) ** 2) for p, r, a in many), 1.0)

    def corners(P, c, half, r):
        """1 along the edges of a box, 0 on its sides."""
        n = np.sort(np.maximum(np.abs(P - np.array(c)) - np.array(half) + r, 0), axis=1)
        return smoothstep(0.22, 0.62, n[:, 1] / np.maximum(np.linalg.norm(n, axis=1), 1e-6))
    hd = rounded_box((0, 0, 0.62), (0.27, 0.22, 0.20), 0.085).bump(lambda P: np.maximum(-1.0, line(plate(P), 0.0064) * front(P) - 0.40 * smoothstep(0.002, -0.004, plate(P)) * front(P) + line(P[:, 1] - 0.055) + dent(P, ((0.185, 0.14, 0.82), 0.050, 0.9), ((-0.27, 0.13, 0.55), 0.045, 1.0), ((0.06, 0.22, 0.70), 0.060, 0.8), ((-0.21, -0.17, 0.80), 0.032, 0.8))), 0.0078)
    slots = lambda P: np.max([smoothstep(0.0040, 0.0012, np.abs(P[:, 2] - z)) for z in (0.112, 0.128, 0.144)], 0) * smoothstep(0.066, 0.060, np.abs(P[:, 0])) * front(P)
    bd = rounded_box((0, 0, 0.21), (0.21, 0.17, 0.19), 0.055).bump(lambda P: np.maximum(-1.0, line(chest(P), 0.0058) * front(P) + line(P[:, 1] - 0.045) + line(P[:, 2] - 0.052) - slots(P) + dent(P, ((0.21, -0.10, 0.36), 0.034, 0.9), ((-0.10, 0.17, 0.27), 0.055, 0.9), ((0.21, 0.11, 0.12), 0.040, 1.0), ((-0.19, -0.16, 0.10), 0.030, 0.8))), 0.0078)
    neck = capsule((0, 0, 0.36), (0, 0, 0.46), 0.070).bump(lambda P: np.cos(P[:, 2] * 2 * np.pi / 0.0185), 0.0050)
    e = hd.join(bd).join(neck, 0.004)
    in_neck = lambda P: smoothstep(0.003, -0.001, np.abs(P[:, 2] - 0.41) - 0.0115) * (np.hypot(P[:, 0], P[:, 1]) < 0.10)
    rub = lambda P: np.where(P[:, 2] > 0.41, corners(P, (0, 0, 0.62), (0.27, 0.22, 0.20), 0.085), corners(P, (0, 0, 0.21), (0.21, 0.17, 0.19), 0.055))

    def paint(P):
        soft = lambda d: smoothstep(0.004, -0.004, d)                     # colours meet softly over a voxel or two, or the edge looks chewed
        out = blend(np.tile(c, (len(P), 1)), c2, soft(plate(P)) * (P[:, 1] < -0.10))
        out = blend(out, c * 0.62, soft(P[:, 2] - 0.050) * (P[:, 2] < 0.3))                                      # a darker skirt
        out = blend(out, dark, slots(P))
        return blend(out, dark * 0.7, in_neck(P))

    def screw(p, n, r=0.0105):
        """A round head with a slot."""
        n = unit(np.asarray(n, float))
        a = unit(np.cross(n, unit(v3(0.4, 0.2, 1.0))))
        R = np.stack([a, np.cross(n, a), n], 1).astype(F32)
        return ellipsoid(p, (r, r, r * 0.55), R).cut(rounded_box(p + n * r * 0.56, (r * 1.2, r * 0.13, r * 0.30), 0.0004, R))

    def on(f, x, z, back=False):
        """A point of the front (or back) of the body and the way it faces."""
        y = f.front(x, z, f.S)
        p = v3(x, y, z)
        return p, gradient(f.S, p[None].astype(F32), 0.004)[0].astype(float)

    def extra(f):
        z, m = f.leg_len, f.skin_mat
        part = lambda tag, shape, vox, bone, colour, side=None, **at: f.shaded(tag, shape, vox, m, side=side, bone=bone, colour=colour, attrs={n: (lambda P, v=v: np.full(len(P), v, F32)) for n, v in at.items()})
        # screws
        L = [(x, h + z, "head") for x, h in ((0.231, 0.62 + 0.160), (0.231, 0.62 - 0.160))] + [(0.130, 0.215 + h + z, "spine") for h in (0.112, -0.112)]
        for i, (x, h, bone) in enumerate(L):
            p, n = on(f, x, h)
            part(f"screw{i}", screw(p + n * 0.001, n), 0.0019, bone, steel, "LR", bare=1)
        # ears, antenna, lamp
        ear = capsule((0.255, 0, 0.62 + z), (0.296, 0, 0.62 + z), 0.062).join(capsule((0.30, 0, 0.62 + z), (0.322, 0, 0.62 + z), 0.036), 0.004)
        ear = keep_below(ear, (0.338, 0, 0), (1, 0, 0), 0.010).bump(lambda P: line(np.hypot(P[:, 1], P[:, 2] - 0.62 - z) - 0.047, 0.0030), 0.004)
        part("ear", ear, 0.0052, "head", steel * [1.0, 0.92, 0.74], "LR", bare=1)
        t = np.linspace(0, 1, 44)
        coil = join([round_cone(a, b, 0.0050, 0.0050) for a, b in zip(*(lambda X: (X[:-1], X[1:]))(np.stack([0.0165 * np.cos(t * 5 * 2 * np.pi), 0.0165 * np.sin(t * 5 * 2 * np.pi), 0.822 + 0.050 * t + z], -1)))])
        rod = capsule((0, 0, 0.80 + z), (0, 0, 0.925 + z), 0.0085).join(ellipsoid((0, 0, 0.818 + z), (0.036, 0.036, 0.014)), 0.004).join(ellipsoid((0, 0, 0.918 + z), (0.022, 0.022, 0.010)), 0.003).join(coil)
        part("antenna", rod, 0.0034, "head", steel, bare=1)
        lamp, g = core.material(f"{f.name}_lamp")
        if g is not None:
            side = g.node("ShaderNodeLayerWeight", {"Blend": 0.45}).outputs["Facing"]
            g.out(g.node("ShaderNodeBsdfPrincipled", {"Base Color": g.attr("skin"), "Roughness": 0.10, "Coat Weight": 1.0, "Coat Roughness": 0.03, "Emission Color": g.mix(side, (1.0, 0.055, 0.020), (0.45, 0.006, 0.006)), "Emission Strength": g.range(side, 0.0, 0.8, 0.85, 0.10)}))
        f.mesh("bulb", ellipsoid((0, 0, 0.952 + z), (0.034, 0.034, 0.037)), 0.006, lamp, bone="head", colour=C("#c81c14"))
        # the dial
        p, _ = on(f, 0.0, 0.250 + z)
        face_ = ellipsoid(p + v3(0, 0.004, 0), (0.064, 0.012, 0.064))
        f.mesh("dial", face_, 0.0040, materials.painted("Dial", 0.30, 0.3), bone="spine", colour=lambda V: dial(V - p))
        part("dialring", ring(p + v3(0, -0.004, 0), (0, 1, 0), 0.066, 0.0085), 0.0034, "spine", steel, bare=1)
        a = np.radians(38)
        needle = round_cone(p + v3(0, -0.0110, 0), p + v3(np.sin(a) * 0.046, -0.0085, np.cos(a) * 0.046), 0.0050, 0.0016)
        f.mesh("needle", needle.join(ellipsoid(p + v3(0, -0.0115, 0), (0.0085, 0.0045, 0.0085))), 0.0018, materials.painted("Needle", 0.35, 0.2), bone="spine", colour=C("#c22a20"))
        for i, (x, col) in enumerate(((-0.105, "#e2542f"), (-0.105, "#7bbf4a"))):
            q, _ = on(f, x, 0.140 - 0.034 * i + z)
            part(f"button{i}", ellipsoid(q, (0.0115, 0.0085, 0.0115)), 0.0024, "spine", C(col))
        f.top = 1.0 + z

    def dial(P):
        """A yellow face with black ticks and a red corner."""
        r, a = np.hypot(P[:, 0], P[:, 2]), np.degrees(np.arctan2(P[:, 0], P[:, 2]))
        out = np.tile(C(s.get("dial", "#f2b632")), (len(P), 1))
        tick = np.max([smoothstep(4.0, 2.5, np.abs(a - t)) for t in range(-120, 121, 30)], 0) * smoothstep(0.040, 0.043, r) * smoothstep(0.056, 0.053, r)
        out = blend(out, C("#d8402a"), smoothstep(62, 66, a) * smoothstep(124, 120, a) * smoothstep(0.045, 0.047, r) * smoothstep(0.056, 0.054, r))
        return blend(out, C("#241c14"), tick)

    def limbs(f):
        """Hoses of black rubber between plates: a steel ball in the shoulder, a painted cuff on the forearm, painted boots with rubber soles."""
        m, r = f.skin_mat, 0.0275
        S, E, W, u_, d = f.shoulder, f.elbow, f.wrist, f.up_dir, f.fo_dir
        val = lambda v: (lambda P: np.full(len(P), v, F32))
        rib = lambda a, n, q=0.0165: (lambda P: np.cos(((P - a) @ n) * 2 * np.pi / q))
        c3, c4 = C(s.get("glove", s.get("colour", "#5fb0c9"))), C(s.get("shoe", "#4a4f58"))
        hose = round_cone(S - u_ * 0.03, E, r, r).bump(rib(S, u_), 0.0042)
        hose = hose.join(round_cone(E, W, r, r).bump(rib(E, d), 0.0042), 0.010)
        V, Q = polygonize(hose, 0.0060)
        for side in "LR":
            f.solid("arm", V, Q, m, f.arm_weights(V, fingers=False), colour=dark * 0.8, side=side, attrs=dict(rubber=val(1.0)))
        f.shaded("shoulder", ellipsoid(S - u_ * 0.004, (0.043, 0.043, 0.043)).join(ring(S + u_ * 0.020, u_, 0.030, 0.0085), 0.003), 0.0052, m, bone="arm.*", colour=steel, attrs=dict(bare=val(1.0)))
        a, b = E + d * 0.050, W - d * 0.006
        cuff = keep_below(keep_below(round_cone(a, b, 0.036, 0.045), a, -d, 0.006), b, d, 0.006)
        cuff = cuff.join(ring(a, d, 0.036, 0.0075), 0.002).join(ring(b, d, 0.043, 0.0085), 0.002).bump(lambda P: line(((P - a) @ d) - 0.030, 0.0032), 0.004)
        f.shaded("cuff", cuff, 0.0050, m, bone="fore.*", colour=lambda V: blend(np.tile(c, (len(V), 1)), steel, smoothstep(0.012, 0.006, np.minimum(np.abs((V - a) @ d), np.abs((V - b) @ d)))),
                 attrs=dict(bare=lambda V: smoothstep(0.012, 0.006, np.minimum(np.abs((V - a) @ d), np.abs((V - b) @ d))), rub=lambda V: 0.75 * smoothstep(0.030, 0.012, np.minimum(np.abs((V - a) @ d), np.abs((V - b) @ d)))))
        hand = f.hand_shape()
        V, Q = polygonize(hand, 0.0056)
        w = f.arm_weights(V)
        w["hand.*"] = w["hand.*"] + w.pop("arm.*") + w.pop("fore.*")
        gap = np.max([np.exp(-(((V - j) @ unit(unit(j - p) + unit(t - j))) / 0.0042) ** 2) * (np.linalg.norm(V - j, axis=1) < 0.026) for _, p, j, t, _ in f.finger_shapes()], 0)      # rubber in the joints of the fingers
        at = f.form(hand, V, Q) | dict(rub=(0.85 * smoothstep(-0.1, 0.6, -fur.vertex_normals(V, fur.triangulate(Q)) @ f.palm) * smoothstep(0.04, 0.10, (V - W) @ d)).astype(F32))       # knuckles
        for side in "LR":
            f.solid("glove", V, Q, m, w, colour=blend(np.tile(c3, (len(V), 1)), dark * 0.8, gap), side=side, attrs={n: (lambda P, x=x: x) for n, x in (at | dict(rubber=gap.astype(F32))).items()})
        H, K, A = f.hip, f.knee, f.foot
        leg = round_cone(H, K, 0.030, 0.030).join(round_cone(K, A, 0.030, 0.030), 0.008).bump(rib(H, v3(0, 0, 1)), 0.0042)
        V, Q = polygonize(leg, 0.0062)
        for side in "LR":
            f.solid("leg", V, Q, m, f.leg_weights(V), colour=dark * 0.8, side=side, attrs=dict(rubber=val(1.0)))
        x = f.foot_x
        boot = ellipsoid((x + 0.004, -0.046, 0.052), (0.066, 0.112, 0.056), (0, 0, 5)).join(round_cone((x, 0.012, 0.050), (x, 0.010, 0.100), 0.056, 0.045), 0.030)
        boot = keep_below(boot, (0, 0, 0.112), (0, 0, 1), 0.006).join(ring((x, 0.010, 0.108), (0, 0, 1), 0.043, 0.0080), 0.002)
        boot = keep_below(boot, (0, 0, 0), (0, 0, -1), 0.006).bump(lambda P: line(P[:, 2] - 0.024, 0.0030) + line(P[:, 1] + 0.075, 0.0032) * smoothstep(0.024, 0.030, P[:, 2]), 0.0045)
        sole = lambda V: smoothstep(0.025, 0.022, V[:, 2])
        rim = lambda V: smoothstep(0.099, 0.102, V[:, 2])
        f.shaded("shoe", boot, 0.0058, m, bone="foot.*", colour=lambda V: blend(blend(np.tile(c4 * 1.25, (len(V), 1)), dark * 0.7, sole(V)), steel, rim(V)), attrs=dict(rubber=sole, bare=rim, rub=lambda V: smoothstep(-0.085, -0.140, V[:, 1]) + 0.6 * smoothstep(0.045, 0.030, V[:, 2])))

    def bar(L, H):
        """A bar of steel with two rivets."""
        q = rounded_box((0, 0, 0), (L * 0.98, H * 0.75, H * 0.95), H * 0.45)
        return q.join(join([ellipsoid((x * L, -H * 0.80, 0), (H * 0.42, H * 0.30, H * 0.42)) for x in (-0.68, 0.68)]), H * 0.10)
    return dict(shape=e, paint=paint, surface=enamel, attrs=dict(rubber=in_neck, rub=rub), gape=0.40, full=1.5, still=lambda P: np.maximum(smoothstep(-0.034, -0.004, plate(P)), P[:, 1] > 0.0), room=lambda P: np.where(P[:, 2] > 0.41, -plate(P), 1.0), turn=(0.388, 0.434), mouth_height=-0.212, lid=s.get("colour2", "#dfe6e9"), face=0.44, face_at=0.77, arm_at=0.33, eye_size=0.155, extra=[limbs, extra], own_limbs=True, blush=0.0, lip_tint=0.30, relief=0.030, eyes=s.get("eyes", "#d9861a"),
                brows=dict(style="ridge", shape=bar, size=1.18, thick=1.35, height=0.158, out=0.014, arch=0.0), reach=0.095)            # a smile that ends above the straight lower edge of the head, or the edge gets wavy


def rocket(s):
    c = C(s.get("colour", "#e23b2e"))
    e = ellipsoid((0, 0, 0.52), (0.215, 0.215, 0.54)).cut(rounded_box((0, 0, -0.42), (0.5, 0.5, 0.5)), 0.03)
    def paint(P):
        return np.where((P[:, 2] > 0.80)[:, None] | (P[:, 2] < 0.17)[:, None], c, C("#f3f1ea"))
    def extra(f):
        z = f.leg_len
        fins = join([Shape(lambda P, a=a: _fin(P - np.array([0, 0, z], F32), a), (-0.42, -0.42, z), (0.42, 0.42, 0.46 + z)) for a in (np.pi / 2, -np.pi / 2, np.pi)])
        f.mesh("fins", fins, 0.011, f.skin_mat, bone="hips", colour=c)
    return dict(shape=e, paint=paint, lid="#e9e6dc", rough=0.25, coat=0.5, face=0.36, face_at=0.56, limbs=s.get("limbs", False), extra=[extra])


def _fin(P, a):
    d = P[:, 0] * np.sin(a) - P[:, 1] * np.cos(a)
    w = P[:, 0] * np.cos(a) + P[:, 1] * np.sin(a)
    edge = np.maximum(d - (0.40 - 0.75 * np.clip(P[:, 2] - 0.05, 0, None) ** 1.0), np.maximum(0.10 - d, np.maximum(0.01 + 0.0 * d - P[:, 2], P[:, 2] - 0.40)))
    return np.maximum(np.abs(w) - 0.018, edge * 0.75)


def _sleeves(s):
    """Two short soft arms that grow out of a sheet, with a mitten at the end (arms=True; no legs, it floats)."""
    def make(f):
        d, r = f.fo_dir, 0.046
        arm = round_cone(f.shoulder - f.up_dir * 0.05, f.elbow, r * 1.25, r).join(round_cone(f.elbow, f.wrist, r, r * 0.95), 0.03)
        arm = arm.join(ellipsoid(f.wrist + d * 0.055, (0.052, 0.046, 0.066), (0, 0, 0)), 0.035).join(ellipsoid(f.wrist + d * 0.030 + v3(-0.030, -0.040, 0.012), (0.024, 0.030, 0.026)), 0.022)
        V, Q = polygonize(arm, 0.0075)
        w = f.arm_weights(V, fingers=False)
        for side in "LR":
            f.solid("sleeve", V, Q, f.skin_mat, w, colour=C(s.get("colour", "#eef3fa")), side=side)
    return make


def sheet(name, k):
    """What a ghost is made of: thin old linen that lets the light through, with soft folds, and a cool shine along its outline."""
    m, g = core.material(f"{name}_skin")
    if g is None:
        return m
    p = g.attr("rest")
    x, y, z = g.sep(p)
    mul, add = (lambda a, b: g.math("MULTIPLY", a, b)), (lambda a, b: g.math("ADD", a, b))
    folds = g.noise(1.0, 3, 0.55, g.vmath("MULTIPLY", p, (9, 9, 2.2)))
    warp, weft = (g.node("ShaderNodeTexWave", {"Vector": p, "Scale": q, "Distortion": 0.5, "Detail": 1.0}, bands_direction=d).outputs[0] for d, q in (("DIAGONAL", 150.0), ("Z", 170.0)))
    worn, fine = g.noise(5, 4, 0.6, p), g.noise(90, 3, 0.7, p)
    c = g.vmath("SCALE", g.attr("skin"), scale=mul(g.range(worn, 0.3, 0.7, 0.90, 1.04), g.range(folds, 0.3, 0.7, 0.90, 1.05)))
    low = g.range(z, 0.02, 0.34, 1.0, 0.0, smooth=True)                      # towards the hem the linen gets thin and blue
    c = g.mix(mul(low, 0.34), c, g.vmath("MULTIPLY", c, (0.62, 0.78, 1.10)))
    edge = g.math("POWER", g.node("ShaderNodeLayerWeight", {"Blend": 0.32}).outputs["Facing"], 2.2)
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": 0.88, "Specular IOR Level": 0.18, "Sheen Weight": 0.45, "Sheen Roughness": 0.4, "Sheen Tint": (0.80, 0.88, 1.0, 1.0), "Subsurface Weight": 0.45, "Subsurface Scale": 0.06,
                                            "Subsurface Radius": (0.55, 0.75, 1.0), "Emission Color": (0.50, 0.72, 1.0, 1.0), "Emission Strength": mul(edge, k.get("shine", 0.35)),
                                            "Normal": g.bump(add(mul(folds, 3.2), add(mul(add(warp, weft), 0.10), mul(fine, 0.16))), 0.55, 0.0060)})
    g.out(b)
    return m


def ghost(s):
    def fn(P):
        a = np.arctan2(P[:, 0], P[:, 1])
        r = np.hypot(P[:, 0], P[:, 1])
        z = P[:, 2]
        top = np.linalg.norm(P - np.array([0, 0, 0.50], F32), axis=1) - 0.27
        wall = (r - 0.27 - 0.06 * np.clip(0.5 - z, 0, 1) - 0.022 * np.cos(a * 7) * np.clip(0.4 - z, 0, 1) / 0.4) * 0.9
        return np.maximum(np.where(z > 0.5, top, wall), 0.03 + 0.03 * np.cos(a * 7) - z)
    return dict(shape=Shape(fn, (-0.36, -0.36, 0), (0.36, 0.36, 0.78)), colour=s.get("colour", "#eef3fa"), rough=0.6, sss=0.5, limbs=s.get("limbs", False), surface=sheet, face=0.50, face_at=0.57, eye_size=0.170, eye_gap=0.205, arm_at=0.45, arm_scale=0.74,
                extra=[_sleeves(s)] if s.get("arms") else [])


def _wheel_parts(f, wheels):
    tyre, hub = materials.painted("Tyre", 0.8, 0, 0.3, 80), materials.metal("Hub", "#c9ced4", 0.25)
    for tag, p, r in wheels:
        p = np.array(p, float)
        t = Shape(lambda P, p=p, r=r: np.sqrt(np.clip(np.hypot(P[:, 1] - p[1], P[:, 2] - p[2]) - r * 0.68, 0, None) ** 2 + (np.abs(P[:, 0] - p[0]) * 0.95) ** 2) - r * 0.32, p - r * 1.05, p + r * 1.05)
        f.mesh(f"tyre{tag}", t, r * 0.075, tyre, bone=f"wheel.{tag}", colour=C("#1c1c20"))
        k = 1 if p[0] > 0 else -1
        h = ellipsoid(p + v3(k * r * 0.24, 0, 0), v3(r * 0.10, r * 0.50, r * 0.50))
        for a in np.linspace(0, 2 * np.pi, 5, endpoint=False):
            h = h.cut(sphere(p + v3(k * r * 0.34, np.sin(a) * r * 0.30, np.cos(a) * r * 0.30), r * 0.09), 0.004)
        f.mesh(f"hub{tag}", h, r * 0.05, hub, bone=f"wheel.{tag}")


def car(s, bus=False):
    c = C(s.get("colour", "#d8302a" if not bus else "#f0a81c"))
    L, W, h = (0.86, 0.40, 0.30) if not bus else (1.35, 0.44, 0.40)
    r = 0.155 if not bus else 0.17
    base = rounded_box((0, 0, r + h * 0.72), (W, L, h * 0.62), 0.16)
    if not bus:
        cab = rounded_box((0, 0.16, r + h * 1.30 + 0.12), (W * 0.86, L * 0.56, 0.27), 0.17)
        e = base.join(cab, 0.10)
    else:
        e = base.join(rounded_box((0, 0.03, r + h + 0.36), (W * 0.98, L * 0.97, 0.42), 0.13), 0.05)
    wy = L * 0.60
    for y in (-wy, wy):
        e = e.cut(Shape(lambda P, y=y: np.maximum(np.hypot(P[:, 1] - y, P[:, 2] - r) - r * 1.22, W * 0.62 - np.abs(P[:, 0])), (-1, y - 0.3, 0), (1, y + 0.3, 0.5)), 0.01)
    wheels = [(t, (k * (W - 0.055), y, r), r) for t, k, y in (("FL", 1, -wy), ("FR", -1, -wy), ("BL", 1, wy), ("BR", -1, wy))]
    top = r + h * 1.30 + 0.12 if not bus else r + h + 0.42
    glass_, trim = C("#a9d6ea"), C("#f3efe4")
    ws = (0.62 * W, 0.17 if not bus else 0.20)

    def paint(P):
        front = (P[:, 1] < (-0.05 if not bus else -0.6)) & (np.abs(P[:, 0]) < ws[0] * 1.22) & (np.abs(P[:, 2] - top - 0.01) < ws[1])
        side = (np.abs(P[:, 0]) > W * 0.70) & (np.abs(P[:, 2] - top - 0.02) < ws[1] * 0.72) & (np.abs(P[:, 1] - 0.16) < L * 0.40 if not bus else ((P[:, 1] * 2.9 + 0.2) % 1 > 0.18) & (np.abs(P[:, 1]) < L * 0.8))
        band = (P[:, 2] < r + 0.10) | (np.abs(P[:, 2] - r - h * 0.95) < 0.016) * bus
        out = np.where(band[:, None], trim * 0.85, c)
        out = np.where(side[:, None], C("#5b8ea6"), out)
        return np.where(front[:, None], glass_ * 0.95, out)

    def extra(f):
        _wheel_parts(f, wheels)
        z = r + h * 0.72
        yl = f.front(W * 0.68, z, f.S)
        f.mesh("lamps", both(ellipsoid((W * 0.68, yl + 0.01, z), (0.070, 0.035, 0.070))), 0.008, materials.painted("Lamp", 0.05, 0.8, sss=0.3), bone="hips", colour=C("#fff3c4"))
        f.mesh("bumper", rounded_box((0, f.front(0, r + 0.02, f.S) - 0.01, r - 0.005), (W * 0.92, 0.045, 0.045), 0.04), 0.010, materials.metal("Chrome", "#d3d8dd", 0.18), bone="hips")
    return dict(shape=e, paint=paint, lid=s.get("colour", "#8fc3da"), rough=0.18, coat=0.9, limbs=False, wheels=wheels, face=0.70 if not bus else 0.74, face_at=0.70 if not bus else 0.68, eye_height=0.10 if not bus else 0.06, mouth_height=-0.42 if not bus else -0.44,
                mouth_width=0.20, eye_gap=0.20, eye_size=0.165, blush=0.0, extra=[extra], eye_shape=(1.0, 0.7, 1.05), eye_depth=0.40)


KINDS = dict(mango=mango, apple=apple, orange=orange, tomato=tomato, potato=potato, chili=chili, egg=egg, ball=ball, drop=drop, cloud=cloud, star=star, moon=moon, sun=sun, heart=heart, cup=cup, pot=pot, book=book, pencil=pencil,
             phone=phone, robot=robot, rocket=rocket, ghost=ghost, car=car, bus=lambda s: car(s, True))


CRISP = {"cup", "robot", "car", "bus", "pencil", "book", "phone", "rocket", "ball", "pot"}      # sharp paint needs a finer mesh


def body_material(name, k):
    m, g = core.material(f"{name}_skin")
    if g is None:
        return m
    p = g.coord("Object")
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": g.attr("skin"), "Roughness": k.get("rough", 0.4), "Coat Weight": k.get("coat", 0.15), "Coat Roughness": 0.1, "Subsurface Weight": k.get("sss", 0.1), "Subsurface Scale": 0.04,
                                            "Subsurface Radius": (1.0, 0.5, 0.3)})
    n = g.noise(70, 3, 0.6, p)
    if k.get("dimples"):
        n = g.node("ShaderNodeTexVoronoi", {"Scale": 34, "Vector": p}).outputs[0]
    g.set(b, "Normal", g.bump(n, 0.10 + 0.4 * k.get("dimples", 0), 0.006))
    if k.get("glow"):
        g.set(b, "Emission Color", g.attr("skin"))
        g.set(b, "Emission Strength", k["glow"])
    g.out(b)
    return m


def _sum(g, *parts):
    """Weighted sum of sockets: (socket, weight), ..."""
    out = None
    for v, w in parts:
        q = g.math("MULTIPLY", v, w)
        out = q if out is None else g.math("ADD", out, q)
    return out


def enamel(name, k):
    """Painted metal with a life behind it: smudged enamel, worn through to bright metal at the edges, chips with a dark rim, scratches, dust where no cloth ever comes.
    Attributes: "bare" 1 = metal without paint (joints, screws), "rubber" 1 = dull rubber, "rub" 1 = where he bumps into things (the paint goes first there)."""
    m, g = core.material(f"{name}_skin")
    if g is None:
        return m
    p, d, e, bare, rub = g.attr("rest"), g.attr("deep", "Fac"), g.attr("edge", "Fac"), g.attr("bare", "Fac"), g.attr("rubber", "Fac")
    no = lambda x: g.math("SUBTRACT", 1.0, x)
    mul = lambda a, b: g.math("MULTIPLY", a, b)
    big, mid, fine = g.noise(3.4, 3, 0.55, p), g.noise(16, 5, 0.65, p), g.noise(115, 4, 0.7, p)
    bow = g.vmath("ADD", p, g.vmath("SCALE", g.noise(4, 2, 0.5, p, color=True), scale=0.05))
    lines = g.math("MAXIMUM", g.range(g.noise(1.0, 2, 0.5, g.vmath("MULTIPLY", bow, (420, 420, 20))), 0.66, 0.71), g.range(g.noise(1.0, 2, 0.5, g.vmath("MULTIPLY", bow, (22, 340, 340))), 0.67, 0.72))
    scratch = mul(mul(lines, g.range(mid, 0.46, 0.60)), no(rub))
    worn = g.math("MAXIMUM", mul(g.range(e, 0.10, 0.95), k.get("worn", 0.50)), mul(g.attr("rub", "Fac"), k.get("rubbed", 0.47)))
    eat = g.math("ADD", worn, g.math("ADD", mul(g.math("SUBTRACT", mid, 0.5), 1.5), mul(g.math("SUBTRACT", fine, 0.5), 0.55)))
    chip = g.range(eat, 0.60, 0.64, smooth=True)
    metal = mul(g.math("MAXIMUM", chip, bare), no(rub))
    rim = mul(mul(g.range(eat, 0.535, 0.60, smooth=True), no(chip)), mul(no(bare), no(rub)))
    brushed = g.noise(1.0, 3, 0.6, g.vmath("MULTIPLY", p, (26, 26, 620)))
    paint = g.vmath("SCALE", g.attr("skin"), scale=mul(g.range(big, 0.3, 0.7, 0.86, 1.10), g.range(mid, 0.3, 0.7, 0.93, 1.06)))
    grey = g.node("ShaderNodeRGBToBW", {0: paint}).outputs[0]
    paint = g.mix(mul(g.range(g.noise(2.1, 3, 0.6, g.vmath("ADD", p, (4.0, 1.0, 2.0))), 0.42, 0.70, smooth=True), 0.34), paint, g.vmath("ADD", g.vmath("SCALE", g.comb(grey, grey, grey), scale=1.10), (0.055, 0.05, 0.04)))      # bleached by many summers
    runs = mul(g.range(g.noise(1.0, 3, 0.6, g.vmath("MULTIPLY", bow, (46, 46, 2.6))), 0.55, 0.74, smooth=True), g.range(big, 0.36, 0.62))                                                                # where rain ran down
    paint = g.mix(mul(runs, 0.42), paint, g.vmath("MULTIPLY", paint, (0.52, 0.44, 0.36)))
    steel = g.vmath("SCALE", (0.60, 0.605, 0.62), scale=mul(g.range(brushed, 0.3, 0.7, 0.78, 1.10), g.range(big, 0.3, 0.7, 0.82, 1.05)))
    c = g.mix(metal, g.mix(mul(scratch, 0.45), paint, g.vmath("ADD", g.vmath("SCALE", paint, scale=1.3), (0.06, 0.06, 0.06))), g.mix(mul(bare, no(chip)), steel, g.vmath("MULTIPLY", steel, g.vmath("ADD", g.vmath("SCALE", g.attr("skin"), scale=0.9), (0.10, 0.10, 0.10)))))
    c = g.mix(mul(rim, 0.80), c, (0.045, 0.040, 0.038))
    up = g.sep(g.node("ShaderNodeNewGeometry").outputs["Normal"])[2]
    dust = g.math("MAXIMUM", mul(g.range(d, 0.25, 0.95, smooth=True), g.range(mid, 0.30, 0.62, 0.35, 0.95)), mul(g.range(up, 0.55, 1.0, smooth=True), g.range(g.math("ADD", mul(big, 0.6), mul(fine, 0.4)), 0.44, 0.66, 0.0, 0.42)))
    c = g.mix(g.range(d, 0.3, 1.0, 0.0, 0.60), c, g.vmath("SCALE", c, scale=0.30))
    c = g.mix(mul(dust, 0.62), c, tuple(C(k.get("dust", "#9a8a72"))))
    r = g.mixf(metal, g.range(g.math("ADD", mul(mid, 0.6), mul(fine, 0.4)), 0.32, 0.68, 0.36, 0.60), g.range(g.math("ADD", mul(brushed, 0.5), mul(mid, 0.5)), 0.32, 0.68, 0.24, 0.48))
    r = g.math("ADD", g.mixf(rub, r, g.range(mid, 0.3, 0.7, 0.62, 0.80)), g.math("ADD", mul(dust, 0.35), mul(scratch, 0.14)), clamp=True)
    h = _sum(g, (big, 2.6), (mid, 0.40), (fine, 0.12), (chip, -0.85), (scratch, -0.22), (mul(brushed, metal), 0.10))
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": c, "Metallic": mul(metal, no(mul(dust, 0.8))), "Roughness": r, "Specular IOR Level": 0.5, "Normal": g.bump(h, 0.40, 0.0050),
                                            "Coat Weight": mul(mul(no(metal), no(rub)), mul(no(dust), 0.20)), "Coat Roughness": g.range(mid, 0.3, 0.7, 0.12, 0.28), "Coat Normal": g.bump(_sum(g, (big, 2.2), (fine, 0.12)), 0.30, 0.005)})
    g.out(b)
    return m


def build(name, kind, spec):
    from . import wardrobe
    f = Thing(name, kind, **spec)
    k = f.k
    f.outfit = dict(top=None, bottom=None, shoes=None)
    mat = f.skin_mat = k.get("surface", body_material)(name, k)
    f.hair_mat = f.fur_mat = f.fuzz_mat = materials.fur("BrowHair")
    f.rig(wardrobe.wear_bones(f))
    crisp = "paint" in k and kind in CRISP
    if crisp:
        k.setdefault("fine", 1.0)                                         # the whole body is as fine as other faces already; finer still, a bus had 930,000 points
    o = f.body(mat, voxel=k.get("voxel", 0.0058 if crisp else min(0.0125 * f.u / 0.42, 0.010)))
    for n, fn in (k.get("attrs") or {}).items():                          # what the material wants to know about each place
        core.set_attr(o.data, n, np.asarray(fn(f.V_rest.astype(float) - [0, 0, f.leg_len]), F32) * (1 - f.lining))
    f.eyes(mat, C(k.get("lid", k.get("colour", "#e8b52c"))), 0, cant=4, iris_r=0.66)
    f.spec["brows"] = dict(size=0.95, thick=1.0, height=0.150) | (k.get("brows") or {})
    f.brows(f.hair_mat, mat, C(k.get("brow_colour", "#2a1a12")))
    if k.get("limbs", True) and not k.get("wheels") and not k.get("own_limbs"):
        f.limbs()
    for e in k.get("extra", []):
        e(f)
    f.spec["_hair"] = 0.0
    wardrobe.extras(f)
    f.wind()
    return f
