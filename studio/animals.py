"""Two-legged cartoon animals: the same skeleton, face and clothes as people, with fur, ears, tails, beaks and horns.

    from studio.figure import animal
    animal("tuni", species="cat", coat="#e08a2c", top=dict(kind="vest", colour="#2f7fb8"))

Species: bear cat dog rabbit mouse fox tiger lion monkey panda elephant cow goat deer pig frog owl crow parrot penguin chick duck.
Every colour and part of a species can be changed by naming it (coat, light, dark, pattern, ears, muzzle, tail, horns, beak ...).
"""
import numpy as np

from . import core, face, fur, materials
from .core import hex_lin, material
from .figure import AGES, C, Figure, both, join, keep_below, v3
from .sdf import Shape, crumbs, ellipsoid, fbm, noise3, polygonize, round_cone, rounded_box, smoothstep, tube, unit

F32 = np.float32

#            height heads legs  shoulders neck  eye   eye_x  arm    leg    hand
AGES |= {"cub":   (1.00, 2.45, 0.24, 0.43, 0.00, 0.128, 0.165, 0.122, 0.175, 0.31),
         "beast": (1.55, 3.30, 0.30, 0.60, 0.02, 0.098, 0.145, 0.150, 0.215, 0.35)}

#  muzzle: half width, length, half height (head heights).  ears: kind, size.  fur: length of the coat
SPECIES = {
    "bear":     dict(coat="#7b4a25", light="#d8ae7c", ears=("round", 0.125), muzzle=(0.185, 0.155, 0.135), tail="stub", fur=0.15),
    "panda":    dict(coat="#f3f0e8", light="#f3f0e8", dark="#17151a", pattern="panda", ears=("round", 0.130), muzzle=(0.170, 0.120, 0.120), tail="stub", fur=0.15),
    "cat":      dict(coat="#df8427", light="#fff2df", dark="#a04f12", pattern="tabby", ears=("pointed", 0.215), muzzle=(0.150, 0.075, 0.100), tail="long", whiskers=True, nose_colour="#d9767a", eyes="#4f8a2a"),
    "dog":      dict(coat="#c8894a", light="#fbeedd", dark="#6b3f20", pattern="patch", ears=("floppy", 0.460), muzzle=(0.165, 0.200, 0.125), tail="up"),
    "rabbit":   dict(coat="#cfc4b8", light="#ffffff", ears=("long", 0.430), muzzle=(0.135, 0.080, 0.090), tail="puff", nose_colour="#e08d92", buck=True, whiskers=True),
    "mouse":    dict(coat="#8f8b94", light="#eee2e0", ears=("round", 0.225), muzzle=(0.110, 0.165, 0.090), tail="thin", nose_colour="#e08d92", whiskers=True, fur=0.085, buck=True),
    "lion":     dict(coat="#d8993a", light="#f7e3bd", dark="#7c3f14", mane="#8b4816", ears=("round", 0.110), muzzle=(0.180, 0.140, 0.125), tail="tufted", whiskers=True, eyes="#a8761a", age="beast"),
    "monkey":   dict(coat="#6c4325", light="#e9bd92", pattern="mask", ears=("side", 0.150), muzzle=(0.200, 0.105, 0.140), tail="curl", nose_colour="#9a5f48", fur=0.12),
    "elephant": dict(coat="#8c97a8", light="#a9b3c2", bare=True, ears=("fan", 0.36), muzzle=(0.170, 0.09, 0.12), trunk=True, tail="tufted", age="beast", nose_colour=None),
    "cow":      dict(coat="#f4efe6", light="#f4efe6", dark="#3a2318", pattern="patch", ears=("side", 0.20), horns=("short", "#d9c6a0"), muzzle=(0.205, 0.165, 0.145), muzzle_colour="#e7a9a0", tail="tufted", fur=0.07, nose_colour="#d98f88"),
    "goat":     dict(coat="#e9e2d4", light="#ffffff", dark="#5a4030", pattern="socks", ears=("side", 0.22), horns=("back", "#8a7558"), muzzle=(0.130, 0.185, 0.110), tail="stub", goatee=True, fur=0.10, eyes="#b98a2a"),
    "deer":     dict(coat="#b9713a", light="#fbeedb", pattern="spots", dark="#fff6e8", ears=("side", 0.22), horns=("antler", "#8a6a48"), muzzle=(0.115, 0.185, 0.095), tail="stub", fur=0.08),
    "pig":      dict(coat="#f0a5a0", light="#f7bdb8", bare=True, ears=("pointed", 0.17), muzzle=(0.130, 0.140, 0.105), snout=True, tail="curly", nose_colour="#e58a86"),
    "frog":     dict(coat="#5fa83a", light="#e4efb0", bare=True, dark="#3b7a26", pattern="blotch", ears=None, muzzle=(0.235, 0.040, 0.120), tail=None, nose_colour=None, eyes="#c98f1c", eye_height=0.235, eye_size=0.140, eye_gap=0.225, brows=False, pop=True, mouth_width=0.235),
    "owl":      dict(coat="#8a623c", light="#efdcb8", dark="#5a3d24", pattern="speckle", ears=("tuft", 0.15), beak=(0.085, 0.125, "#e0a02c"), bird=True, tail="fan", eyes="#e09a12", eye_size=0.150, eye_gap=0.185, fur=0.11),
    "crow":     dict(coat="#1b1c24", light="#3b3d4b", ears=None, beak=(0.085, 0.260, "#2a2a30"), bird=True, tail="fan", eyes="#3a2616", fur=0.09),
    "parrot":   dict(coat="#2f9e3c", light="#8fd15a", dark="#d8362b", ears=None, pattern="cap", beak=(0.105, 0.150, "#e4562c"), hooked=True, bird=True, tail="fan", eyes="#8a4a16", fur=0.09),
    "chick":    dict(coat="#f7cf3a", light="#fbe58a", ears=None, beak=(0.075, 0.115, "#ef8a1e"), bird=True, tail="stub", crest=True, fur=0.13),
    "raccoon":  dict(coat="#8b8a8e", light="#ece8e0", dark="#29272c", pattern="panda", ears=("round", 0.125), muzzle=(0.125, 0.150, 0.090), tail="bushy", whiskers=True),
    "koala":    dict(coat="#9aa1ab", light="#f0f2f2", ears=("round", 0.225), muzzle=(0.125, 0.080, 0.095), tail="stub", fur=0.17, nose_colour="#2b2a30"),
    "beaver":   dict(coat="#6b4226", light="#c99c6c", ears=("round", 0.090), muzzle=(0.165, 0.115, 0.115), tail="stub", buck=True, whiskers=True),
    "hippo":    dict(coat="#9a8fae", light="#e6bcc2", bare=True, ears=("round", 0.085), muzzle=(0.235, 0.185, 0.160), tail="stub", age="beast", nose_colour=None),
    "duck":     dict(coat="#f6f3ea", light="#ffffff", ears=None, beak=(0.155, 0.230, "#f0a11e"), flat=True, bird=True, tail="stub", fur=0.09),
}


class Animal(Figure):
    def __init__(self, name, species="bear", **spec):
        if species not in SPECIES:
            raise SystemExit(f"Unknown species: {species}. There is: {', '.join(sorted(SPECIES))}")
        base = dict(age="cub", eyes="#4a2a17", nose_colour="#2a1a18", fur=0.115, tail="stub", light="#f3e4cc", dark="#3a2418", pattern="plain", sex="boy", mouth_width=0.115, lashes=spec.get("sex") == "girl")
        self.sp = base | SPECIES[species] | spec
        self.species = species
        super().__init__(name, "animal", **self.sp)

    # ------------------------------------------------------------ measures and shape
    def measure(self):
        super().measure()
        s, u, hc = self.spec, self.u, self.hc
        self.bare = bool(s.get("bare"))
        w, ln, h = s.get("muzzle", (0.0, 0.0, 0.0))
        self.mz = v3(0, -0.330 - 0.42 * ln, -0.155) * u + hc
        self.mr = v3(w, 0.10 + 0.62 * ln, h) * u
        if not s.get("beak"):
            self.mouth_z = s["mouth_z"] * u + hc[2] if "mouth_z" in s else self.mz[2] - 0.40 * self.mr[2]
        self.up_dir, self.fo_dir = unit(v3(0.66, -0.02, -0.75)), unit(v3(0.46, -0.30, -0.84))
        ln = (self.neck - self.crotch)
        self.elbow = self.shoulder + self.up_dir * ln * 0.47
        self.wrist = self.elbow + self.fo_dir * ln * 0.42

    def head_shape(self):
        s, u, hc = self.spec, self.u, self.hc
        if self.species == "frog":
            h = ellipsoid(hc + v3(0, 0.02, -0.06) * u, v3(0.50, 0.42, 0.36) * u)
            h = h.join(both(ellipsoid(hc + v3(self.eye_x / u, -0.16, 0.20) * u, v3(0.165, 0.165, 0.165) * u)), 0.10 * u)
            return h.join(ellipsoid(hc + v3(0, -0.20, -0.18) * u, v3(0.40, 0.27, 0.20) * u), 0.14 * u)
        h = ellipsoid(hc + v3(0, 0.03, 0.03) * u, v3(0.470, 0.430, 0.435) * u)
        h = h.join(both(ellipsoid(hc + v3(0.235, -0.16, -0.17) * u, v3(0.190, 0.190, 0.165) * u)), 0.13 * u)
        if not s.get("beak"):
            h = h.join(ellipsoid(self.mz, self.mr), 0.075 * u)
            h = h.join(ellipsoid(self.mz + v3(0, 0.05 * u, -0.75 * self.mr[2]), v3(0.62 * self.mr[0], 0.55 * self.mr[1], 0.55 * self.mr[2])), 0.05 * u)
            if s.get("snout"):
                h = h.join(round_cone(self.mz + v3(0, -0.55 * self.mr[1], 0.25 * self.mr[2]), self.mz + v3(0, -1.10 * self.mr[1], 0.30 * self.mr[2]), 0.085 * u, 0.080 * u), 0.02 * u)
        return h

    def body_shape(self):
        u, hc = self.u, self.hc
        self.head = h = self.head_shape()
        ym = self.front(0, self.mouth_z, h)
        self.nose = v3(0, self.front(0, self.mz[2] + 0.55 * self.mr[2]) - 0.008 * u, self.mz[2] + 0.55 * self.mr[2])
        w = min(self.spec.get("mouth_width", 0.115), 0.62 * self.mr[0] / u if self.mr[0] else 9) * u
        self.mouth = dict(c=(0.0, ym + 0.006 * u, self.mouth_z), w=w, s=1.20 * u)
        self.neck_r = 0.24 * u
        b = round_cone(hc + v3(0, 0.05, -0.22) * u, v3(0, 0.03 * u, self.neck - 0.12 * u), 0.25 * u, 0.27 * u)
        return h.join(b, 0.10 * u).join(self.trunk(), 0.10 * u)

    def trunk(self):
        sw, u, f = self.sw, self.u, self.fat
        ln = self.neck - self.crotch
        s = ellipsoid((0, 0.01 * u, self.neck - 0.30 * ln), (sw * 0.84, sw * 0.70, ln * 0.36))
        s = s.join(ellipsoid((0, -0.03 * u, self.crotch + 0.36 * ln), v3(sw * 0.96, sw * 0.86, ln * 0.40) * (1 + 0.6 * f)), 0.12 * u)
        return s.join(ellipsoid((0, 0.02 * u, self.crotch + 0.12 * ln), (sw * 0.80, sw * 0.72, ln * 0.22)), 0.10 * u)

    # ------------------------------------------------------------ colours
    def coat_colour(self, P):
        """Colour of the coat at rest-space points."""
        s, u, hc = self.spec, self.u, self.hc
        coat, light, dark = C(s["coat"]), C(s["light"]), C(s["dark"])
        x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
        head = z > self.neck + 0.02 * u
        ln = self.neck - self.crotch
        belly = smoothstep(1.10, 0.86, np.sqrt((x / (0.62 * self.sw)) ** 2 + ((z - self.crotch - 0.42 * ln) / (0.50 * ln)) ** 2)) * (y < 0.02 * u) * ~head
        q = (P - self.mz) / np.maximum(self.mr * [1.25, 1.35, 1.45], 1e-3)
        muz = smoothstep(1.12, 0.90, np.sqrt((q ** 2).sum(-1))) * head * (0.0 if s.get("beak") else 1.0)
        p = s["pattern"]
        L = np.maximum(belly, muz)
        n = fbm(P / u, 3.1, 2, seed=5)
        D = np.zeros(len(P))
        if p in ("tiger", "tabby"):
            k = 15.0 if p == "tiger" else 17.0
            around = np.where(head, np.arctan2(x, z - hc[2] + 0.05 * u) * 2.3 + 0.35 * (y / u), z / u * 2.2 + 0.55 * np.abs(y) / u)
            w = np.sin(around * k * 0.62 + 2.2 * n)
            D = smoothstep(0.50 if p == "tiger" else 0.62, 0.78, w) * (1 - belly) * (1 - muz)
            face_ = head * (y < -0.12 * u)
            brow = np.exp(-(((x - self.eye_x) / (0.10 * u)) ** 2 + ((z - self.eye_z - 0.215 * u) / (0.060 * u)) ** 2)) * face_
            D = D * (1 - face_ * smoothstep(0.30 * u, 0.10 * u, np.abs(x - self.eye_x)) * (z < self.eye_z + 0.16 * u))
            L = np.maximum(L, smoothstep(0.35, 0.65, brow))
            top = head * smoothstep(0.02, 0.0, np.abs((x / u + 0.012 * n) - 0.0) - 0.025) * (z > hc[2] + 0.22 * u) * (y < 0.1 * u)
            D = np.maximum(D * (1 - L), top * (p == "tiger"))
        elif p == "patch":
            blob = fbm(P / u + 3.7, 1.55, 2, seed=int(s.get("patch_seed", 8)))
            D = smoothstep(0.10, 0.16, blob) * (1 - 0.9 * muz) * (1 - 0.6 * belly)
            if self.species == "dog":
                eye = np.exp(-(((P[:, 0] - self.eye_x) / (0.17 * u)) ** 2 + ((z - self.eye_z - 0.03 * u) / (0.20 * u)) ** 2) * 1.3) * head * (y < 0)
                D = np.maximum(D * ~head, smoothstep(0.42, 0.55, eye))
        elif p == "panda":
            a = ((x - self.eye_x * 1.08) + 0.35 * (z - self.eye_z)) / (0.150 * u)
            b = (z - self.eye_z + 0.045 * u) / (0.200 * u)
            D = smoothstep(1.1, 0.92, np.sqrt(a * a + b * b)) * head * (y < 0)
            D = np.maximum(D, smoothstep(self.neck - 0.30 * u, self.neck - 0.22 * u, z + 0.05 * n * u) * ~head)
            L = L * 0
        elif p == "mask":                                        # monkey: a bare heart-shaped face
            h = np.minimum(np.hypot((x - 0.13 * u) / 1.0, (z - self.eye_z - 0.02 * u) / 1.15), np.hypot(x / 1.35, (z - self.mz[2]) / 1.1))
            L = np.maximum(L, smoothstep(0.235 * u, 0.205 * u, h) * head * (y < -0.05 * u))
        elif p == "spots":
            f = noise3(P / u, 9.5, 21)
            D = smoothstep(0.52, 0.62, f) * (1 - belly) * (y > -0.1 * u) * ~head
        elif p == "blotch":
            D = 0.8 * smoothstep(0.18, 0.30, fbm(P / u, 4.0, 2, seed=2)) * (1 - belly) * (y > -0.15 * u)
        elif p == "speckle":
            D = 0.7 * smoothstep(0.25, 0.45, noise3(P / u * [1, 1, 0.6], 13, 4))
            disc = np.hypot(x - self.eye_x, z - self.eye_z) / u
            L = np.maximum(L, smoothstep(0.25, 0.20, disc) * head * (y < 0))
            D = D * (1 - 0.7 * L)
        elif p == "cap":
            D = smoothstep(hc[2] + 0.20 * u, hc[2] + 0.28 * u, z - 0.2 * np.abs(y)) * head
        elif p == "tuxedo":
            f = np.minimum(np.hypot(x - 0.125 * u, z - self.eye_z + 0.02 * u) / 0.215, np.hypot(x / 1.35, z - self.eye_z + 0.17 * u) / 0.20) / u
            L = np.maximum(smoothstep(1.06, 0.96, f) * head * (y < 0), smoothstep(1.06, 0.94, np.sqrt((x / (0.78 * self.sw)) ** 2 + ((z - self.crotch - 0.42 * ln) / (0.66 * ln)) ** 2)) * (y < 0.05 * u) * ~head)
        c = coat * (1 - L[:, None]) + light * L[:, None]
        if s.get("muzzle_colour"):
            c = c * (1 - muz[:, None]) + C(s["muzzle_colour"]) * muz[:, None]
        c = c * (1 - D[:, None]) + dark * D[:, None]
        return np.clip(c * (1 + 0.10 * n[:, None]), 0, 1)

    def limb_colour(self, P, t, leg=False):
        """Colour along an arm or leg (t: 0 at the body, 1 at the wrist or ankle, more on the paw)."""
        s, u = self.spec, self.u
        c = np.tile(C(s["coat"]), (len(P), 1))
        p, dark = s["pattern"], C(s["dark"])
        if p == "panda":
            c[:] = dark
        elif p == "socks":
            k = smoothstep(0.55, 0.75, t)[:, None]
            c = c * (1 - k) + dark * k
        elif p in ("tiger", "tabby"):
            k = smoothstep(0.45, 0.75, np.sin(t * 17 + 1.5 * noise3(P / u, 4, 3)))[:, None] * (t < 1.02)[:, None]
            c = c * (1 - k) + dark * k
        elif p == "patch" and self.species == "cow":
            k = (smoothstep(0.10, 0.16, fbm(P / u + 3.7, 1.55, 2, seed=8)))[:, None]
            c = c * (1 - k) + dark * k
        elif p == "mask":
            k = smoothstep(0.95, 1.05, t)[:, None]
            c = c * (1 - k) + C(s["light"]) * 0.8 * k
        elif p == "tuxedo" and leg:
            c[:] = C("#f09a24")
        return c

    def paint(self, V):
        s = self.spec
        c = self.coat_colour(V)
        self.skin = C(s["coat"])
        if not self.bare:
            c = c * 0.62
        if not s.get("beak"):
            k = self.lips[:, None] * (0.75 if not self.bare else 0.35)
            c = c * (1 - k) + (C("#4a2420") if not self.bare else self.skin * [0.75, 0.55, 0.55]) * k
            c = c * (1 - self.lining[:, None]) + C("#6d1520") * self.lining[:, None]
        return c

    # ------------------------------------------------------------ fur
    def covered(self, P):
        """True where clothes lie over the coat."""
        o = self.outfit
        z, out = P[:, 2], np.zeros(len(P), bool)
        from .wardrobe import level
        if o["top"]:
            top = self.neck + (0.02 if o["top"]["collar"] != "low" else -0.02) * self.u
            out |= (z < top) & (z > level(self, o["top"]["hem"])) & (self.head(P.astype(F32)) > 0.02 * self.u)
        if o["bottom"]:
            out |= (z < self.waist + 0.05 * self.u) & (z > level(self, o["bottom"].get("skirt", o["bottom"].get("length", 3))))
        return out

    def coat(self, tag, o, V, Q, n, length, flow, colour, density=None, lift=0.42, side=None, tip=1.14, bound=True, clumps=((46, 0.36, 1.2), (13, 0.42, 1.5)), r=0.0040, segs=5, droop=0.10):
        """Cover a mesh with fur. length, flow, colour and density are functions of left-side rest positions."""
        u, m = self.u, np.array([-1 if side == "R" else 1, 1, 1], F32)
        V = (V * m).astype(F32)
        Q = Q if side != "R" else Q[:, ::-1].copy()
        T = fur.triangulate(Q)
        dens = np.ones(len(V)) if density is None else np.asarray(density(V * m), float)
        if dens.max() <= 0:
            return None
        n = int(n * self.spec.get("fur_density", 1.0))
        tri, bary, P0, N0 = fur.scatter(V, T, n, dens, self.rng)
        L = P0 * m
        ln = (np.broadcast_to(length(L) if callable(length) else length, (n,)) * u * self.rng.uniform(0.70, 1.12, n)).astype(F32)
        fl = (np.broadcast_to(flow(L) if callable(flow) else flow, (n, 3)) * m).astype(F32)
        P = fur.grow(P0, N0, ln, fl, self.rng, segs=segs, lift=lift, droop=droop, wave=0.15, wave_scale=4.0 / u, frizz=0.07, clumps=clumps, strays=0.05)
        c = np.asarray(colour(L) if callable(colour) else np.broadcast_to(colour, (n, 3)), F32)
        h = fur.curves_object(f"{self.name}_{tag}_fur{'.' + side if side else ''}", P, self.coll, self.fur_mat, r * u, 0.15, c, np.clip(c * tip + 0.015, 0, 0.95))
        if bound:
            uv = fur.atlas_uv(o, Q)
            fur.bind(h, o, uv, tri, bary)
        else:
            h.parent = o
        self.hairs.append(h)
        return h

    def body_coat(self):
        s, u, hc = self.spec, self.u, self.hc
        fl = s["fur"]
        e, mz = self.eye, self.mz

        def length(P):
            x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
            ln = fl * (1 + 0.25 * smoothstep(-0.1 * u, 0.4 * u, y))
            faceward = smoothstep(0.0, -0.28 * u, y) * smoothstep(self.neck, self.neck + 0.2 * u, z)
            ln = ln * (1 - faceward) + 0.42 * fl * faceward
            cheek = np.exp(-(((x - 0.40 * u) / (0.11 * u)) ** 2 + ((z - hc[2] + 0.17 * u) / (0.14 * u)) ** 2 + ((y + 0.08 * u) / (0.15 * u)) ** 2))
            ln = ln + 0.55 * fl * cheek
            if not s.get("beak"):
                ln = ln * (1 - 0.70 * np.exp(-(((P - self.nose) / (0.13 * u)) ** 2).sum(-1)))
                ln = ln * (0.45 + 0.55 * smoothstep(0.03 * u, 0.12 * u, np.hypot(x / 1.4, z - self.mouth_z) + 5 * (y > -0.2 * u)))
            d = np.sqrt((x - e[0]) ** 2 + ((z - e[2]) / 1.1) ** 2)
            return np.where(y < -0.1 * u, ln * (0.40 + 0.60 * smoothstep(1.05 * self.eye_r, 1.9 * self.eye_r, d)), ln)

        def flow(P):
            y, z = P[:, 1], P[:, 2]
            f = (smoothstep(0.15 * u, -0.25 * u, y) * smoothstep(self.neck, self.neck + 0.15 * u, z))[:, None]
            away = unit(P - (self.nose if not s.get("beak") else v3(0, self.front(0, self.eye_z - 0.1 * u), self.eye_z - 0.1 * u)))
            down = np.stack([P[:, 0] * 0.5 / u, np.full(len(P), 0.45), np.full(len(P), -1.0)], -1)
            top = smoothstep(hc[2] + 0.25 * u, hc[2] + 0.42 * u, z)[:, None]
            down = down * (1 - top) + v3(0, 1.0, 0.15) * top
            q = P - e * np.stack([np.sign(P[:, 0]), np.ones(len(P)), np.ones(len(P))], -1)
            near = np.exp(-(np.linalg.norm(q, axis=1) / (1.5 * self.eye_r)) ** 4)[:, None] * (y < 0)[:, None]
            return (away * f + unit(down) * (1 - f)) * (1 - near) + unit(q) * near

        def density(P):
            x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
            d = np.ones(len(P))
            q = (np.stack([x, y, z], -1) - e) / np.array(self.eye_stretch)
            d[np.linalg.norm(q, axis=1) < self.eye_r * 1.13] = 0
            if not s.get("beak"):
                d[np.linalg.norm((P - self.nose) / [1.35, 1.0, 1.0], axis=1) < 0.075 * u] = 0
                d[(self.lining_at(P) > 0.05)] = 0
            if s["pattern"] == "mask":
                h = np.minimum(np.hypot(x - 0.13 * u, (z - self.eye_z - 0.02 * u) / 1.15), np.hypot(x / 1.35, (z - mz[2]) / 1.1))
                d[(h < 0.205 * u) & (y < -0.05 * u) & (z > self.neck)] = 0
            if s.get("muzzle_colour"):
                d[(((P - mz) / (self.mr * [1.15, 1.2, 1.2])) ** 2).sum(-1) < 1] *= 0.12
            d[self.covered(P)] = 0
            return d * np.where((y < -0.15 * u) & (z > self.neck), 1.5, 1.0)
        self.coat("body", self.body_obj, self.V_rest, self.Q, 62000, length, flow, self.coat_colour, density)
        if s.get("mane"):
            self.mane(C(s["mane"]))

    def lining_at(self, P):
        inside = -self.mouth_cut()(P.astype(F32))
        (x, y, z), w = self.mouth["c"], self.mouth["w"]
        seam = (np.abs(P[:, 0]) < 1.02 * w) * smoothstep(0.0075, 0.0045, np.abs(P[:, 2] - z)) * (P[:, 1] < y + 0.10 * self.u)    # no hair on the line where the lips meet
        out = np.maximum(smoothstep(-0.0045, -0.001, inside), seam)
        k = np.where(np.linalg.norm(P - [x, y, z], axis=1) < 0.30 * self.u)[0]                     # and none on what is painted as the inside of the mouth
        v = np.where(np.linalg.norm(self.V_rest - [x, y, z], axis=1) < 0.33 * self.u)[0]
        for part in np.array_split(k, len(k) // 400 + 1):
            if len(part) and len(v):
                d = ((P[part, None, :] - self.V_rest[None, v, :]) ** 2).sum(2)
                out[part] = np.maximum(out[part], self.lining[v[d.argmin(1)]] > 0.6)
        return out

    def mane(self, c):
        """A lion's mane: long hair in a ring round the face and over the neck."""
        u, hc = self.u, self.hc

        def density(P):
            q = P - hc
            r = np.hypot(q[:, 0], q[:, 2] + 0.02 * u)
            ring_ = smoothstep(0.34 * u, 0.42 * u, r + 0.25 * np.clip(q[:, 1], 0, None)) * smoothstep(-0.30 * u, -0.20 * u, q[:, 1])
            return ring_ * smoothstep(self.neck - 0.10 * u, self.neck + 0.02 * u, P[:, 2]) * ~self.covered(P)
        flow = lambda P: unit((P - hc) * [1, 0.2, 1]) + v3(0, 0.35, -0.1)
        self.coat("mane", self.body_obj, self.V_rest, self.Q, 15000, lambda P: 0.36 + 0.08 * noise3(P / u, 6, 2), flow, lambda P: c * (0.75 + 0.5 * self.rng.random((len(P), 1))), density,
                  lift=0.50, clumps=((90, 0.62, 1.1), (18, 0.4, 1.4)), r=0.0058, segs=7, droop=0.30)

    # ------------------------------------------------------------ limbs
    def limbs(self, mat):
        u, s = self.u, self.spec
        bird = s.get("bird")
        # arms and paws (wings for birds)
        if bird:
            d = unit(self.wrist - self.shoulder)
            across = unit(v3(0.05, 0.95, 0.25) - d * (v3(0.05, 0.95, 0.25) @ d))
            R = np.stack([across, d, np.cross(across, d)], 1).astype(F32)
            L = np.linalg.norm(self.wrist - self.shoulder)
            shape = ellipsoid(self.shoulder + d * L * 0.50 + across * 0.03 * u, v3(0.185 * u, L * 0.66, 0.055 * u), R).join(round_cone(self.shoulder, self.elbow, 0.10 * u, 0.07 * u), 0.05 * u)
            for tag, p, j, t, f in self.finger_shapes(0.115):
                shape = shape.join(f, 0.05 * u)
        else:
            shape = self.arm_shape().join(self.hand_shape(), 0.03 * u)
        V, Q = polygonize(shape, 0.0165 * u)
        W = self.arm_weights(V)
        t = lambda P: np.where((P - self.elbow) @ self.fo_dir < 0, 0.5 * _al(P, self.shoulder, self.elbow), 0.5 + 0.5 * _al(P, self.elbow, self.wrist))
        o_ = self.outfit["top"]
        sleeve = (o_["sleeve"] if o_ else 0.0) / 2
        V0 = V.copy()
        if sleeve:
            N = fur.vertex_normals(V, fur.triangulate(Q))
            V = V - N * (0.16 * self.ra * smoothstep(sleeve - 0.03, sleeve - 0.10, t(V)))[:, None]
        for side in "LR":
            o = self.solid("arm", V.astype(F32), Q, mat, W, colour=self.limb_colour(V0, t(V0)) * (1 if self.bare else 0.62), side=side)
            if not self.bare:
                ln = lambda P: self.spec["fur"] * (0.80 - 0.52 * smoothstep(0.55, 1.0, t(P)))
                self.coat("arm", o, V, Q, 13000 if not bird else 15000, ln, unit(self.wrist - self.shoulder), lambda P: self.limb_colour(P, t(P)), lambda P: ((t(P) > sleeve - 0.02) | (sleeve == 0)) * np.where(t(P) > 1.12, 0.55, 1.0), lift=0.32, side=side)
        # legs
        orange = C(s["beak"][2]) if s.get("beak") else None
        if bird:
            shape = round_cone(self.hip, self.foot + v3(0, 0, 0.0), 0.060 * u, 0.040 * u)
            shape = shape.join(ellipsoid(self.hip - v3(0, 0, 0.02 * u), v3(0.16, 0.16, 0.12) * u), 0.05 * u)
        else:
            shape = keep_below(self.leg_shape(), self.hip + v3(0, 0, 0.06 * u), (0, 0, 1))
        V, Q = polygonize(shape, 0.019 * u)
        hem = s.get("_trouser")
        tl = lambda P: _al(P, self.hip, self.foot)
        for side in "LR":
            c = self.limb_colour(V, tl(V), True) * (1 if self.bare else 0.62)
            if bird:
                k = smoothstep(self.hip[2] - 0.06 * u, self.hip[2] - 0.10 * u, V[:, 2])[:, None]
                c = c * (1 - k) + orange * k
            o = self.solid("leg", V, Q, mat, self.leg_weights(V), colour=c, side=side)
            if not self.bare:
                top = self.hip[2] - (0.09 * u if bird else 9)
                self.coat("leg", o, V, Q, 11000 if not bird else 3500, lambda P: self.spec["fur"] * 0.75, v3(0, 0.1, -1), lambda P: self.limb_colour(P, tl(P), True),
                          lambda P: (P[:, 2] > top) * (P[:, 2] < (hem if hem is not None else 9) + 0.02 * u), lift=0.34, side=side)
        if self.outfit["shoes"]:
            from .wardrobe import shoes
            shoes(self, self.outfit["shoes"])
        else:
            self.paws(mat, orange)

    def paws(self, mat, orange):
        u, fx = self.u, self.foot_x
        s = ellipsoid((fx + 0.01 * u, -0.110 * u, 0.080 * u), v3(0.135, 0.230, 0.085) * u, (0, 0, 5)).join(round_cone(self.foot + v3(0, 0, 0.06 * u), (fx, 0.02 * u, 0.10 * u), self.rl * 0.62, self.rl * 0.70), 0.06 * u)
        if orange is not None:                                           # webbed or clawed bird feet
            s = ellipsoid((fx, 0.0, 0.050 * u), v3(0.055, 0.075, 0.050) * u).join(round_cone(self.foot, (fx, 0.01 * u, 0.05 * u), 0.040 * u, 0.045 * u), 0.03 * u)
            for a in (-24, 0, 24):
                tip = v3(fx + 0.27 * u * np.sin(np.radians(a)), -0.27 * u * np.cos(np.radians(a)), 0.026 * u)
                s = s.join(round_cone((fx, -0.03 * u, 0.045 * u), tip, 0.036 * u, 0.026 * u), 0.05 * u if self.spec.get("flat") or self.species == "penguin" else 0.02 * u)
        else:
            for a in (-1, 0, 1):
                s = s.join(ellipsoid((fx + 0.012 * u + a * 0.078 * u, (-0.300 + 0.030 * abs(a)) * u, 0.060 * u), v3(0.052, 0.070, 0.056) * u), 0.022 * u)
        s = keep_below(s, (0, 0, 0), (0, 0, -1))
        V, Q = polygonize(s, 0.015 * u)
        for side in "LR":
            c = np.tile(orange, (len(V), 1)) if orange is not None else self.limb_colour(V, np.ones(len(V)) * 1.02, True)
            o = self.solid("foot", V, Q, mat, bone="foot.*", colour=c * (1 if self.bare or orange is not None else 0.62), side=side)
            if not self.bare and orange is None:
                self.coat("foot", o, V, Q, 9000, lambda P: self.spec["fur"] * 0.42, v3(0, -1.0, -0.4), lambda P: self.limb_colour(P, np.ones(len(P)) * 1.02, True), lambda P: (P[:, 2] > 0.02 * u) * 1.0, lift=0.30, side=side, bound=False)

    # ------------------------------------------------------------ ears, horns, tails, noses
    def ear_bones(self):
        e = self.spec.get("ears")
        if not e:
            return []
        kind, r = e
        u, hc = self.u, self.hc
        at, ax = {"round": ((0.300, 0.03, 0.335), (0.60, 0, 0.80)), "pointed": ((0.245, 0.0, 0.350), (0.36, 0, 0.93)), "long": ((0.150, 0.03, 0.400), (0.22, 0.05, 0.97)),
                  "floppy": ((0.340, 0.04, 0.335), (0.66, -0.10, -0.74)), "side": ((0.440, 0.05, 0.110), (0.97, 0.05, 0.10)), "fan": ((0.400, 0.10, 0.10), (0.97, 0.15, 0.05)),
                  "tuft": ((0.230, -0.02, 0.370), (0.55, 0, 0.83))}[kind]
        if self.species in ("cow", "goat", "deer"):
            at, ax = (0.380, 0.06, 0.200), (0.93, 0.05, -0.10 if self.species != "deer" else 0.35)
        self.ear_at, self.ear_ax = hc + v3(*at) * u, unit(v3(*ax))
        return [(f"ear.{s}", self.ear_at * [k, 1, 1], (self.ear_at + self.ear_ax * r * u * 1.6) * [k, 1, 1], "head") for s, k in (("L", 1), ("R", -1))]

    def ears(self, mat):
        e = self.spec.get("ears")
        if not e:
            return
        kind, r = e
        u, a, ax = self.u, self.ear_at, self.ear_ax
        r *= u
        side_ = unit(np.cross(v3(0, 1, 0), ax))
        front = unit(np.cross(ax, side_))
        front = front if front[1] < 0 else -front
        if kind == "floppy":                                             # the pink inside lies against the head
            front = unit(v3(-0.86, -0.10, -0.50) - ax * (v3(-0.86, -0.10, -0.50) @ ax))
            side_ = np.cross(front, ax)
        R = np.stack([side_, front, ax], 1).astype(F32)
        if kind in ("round", "side") and self.species not in ("cow", "goat", "deer"):
            c = a + ax * r * 0.75
            s = ellipsoid(c, v3(1.0, 0.34, 1.0) * r, R)
            dish = ellipsoid(c + front * 0.36 * r + ax * 0.02 * r, v3(0.70, 0.34, 0.70) * r, R)
        elif kind == "pointed":
            s = round_cone(a - ax * 0.15 * r, a + ax * r * 1.35, r * 0.66, r * 0.07)
            s = Shape(_flatten(s.fn, a, front, 0.42), a - 2 * r, a + 2 * r)
            dish = Shape(_flatten(round_cone(a + ax * 0.05 * r, a + ax * r * 1.02, r * 0.42, r * 0.05).fn, a, front, 0.55), a - 2 * r, a + 2 * r)
            fn = dish.fn
            dish = Shape(lambda P: fn(P - (front * 0.24 * r).astype(F32)), dish.lo, dish.hi)
        elif kind == "fan":
            c = a + ax * r * 0.80 + v3(0, 0, -0.10 * r)
            s = ellipsoid(c, v3(1.05, 0.13, 0.95) * r, R)
            dish = ellipsoid(c + front * 0.16 * r, v3(0.85, 0.13, 0.75) * r, R)
        elif kind == "tuft":
            s = round_cone(a, a + ax * r * 1.1, r * 0.40, r * 0.05)
            dish = None
        else:                                                            # long, floppy, side ears of cow and goat
            wide = {"long": 0.26, "floppy": 0.42}.get(kind, 0.36)
            L = r * (1.0 if kind != "side" else 0.95)
            c = a + ax * L * 0.62
            s = ellipsoid(c, v3(wide * L, 0.13 * L, 0.72 * L), R).join(round_cone(a - ax * 0.05 * L, a + ax * 0.15 * L, 0.16 * L, 0.18 * L), 0.10 * L)
            dish = ellipsoid(c + front * 0.13 * L - ax * 0.02 * L, v3(wide * 0.68 * L, 0.10 * L, 0.55 * L), R)
        self.top = max(getattr(self, "top", 0), float((a + ax * r * 1.45)[2]))
        if dish is not None:
            s = s.cut(dish, 0.05 * r)
        V, Q = polygonize(s, max(0.013 * u, 0.05 * r))
        coat, dark = C(self.spec["coat"]), C(self.spec["dark"])
        p = self.spec["pattern"]
        c0 = dark if p in ("panda",) or (p == "patch" and self.species == "dog") else coat
        pink = C("#e2938d") if not self.bare else np.clip(coat * [1.15, 0.92, 0.95], 0, 1)
        ins = lambda P: (smoothstep(0.03 * r, -0.05 * r, dish(P.astype(F32)) - 0.01 * u) if dish is not None else np.zeros(len(P)))
        end = lambda P: smoothstep(0.75, 1.25, ((P - a) @ ax) / (r * 1.0)) * (p in ("socks", "tiger") or self.species == "rabbit" and 0.0)

        def col(P):
            i, k = ins(P)[:, None], end(P)[:, None]
            c = c0 * (1 - k) + dark * k
            return c * (1 - i) + pink * i
        for side in "LR":
            o = self.solid("ear", V, Q, mat, bone="ear.*", colour=lambda P: col(P) * (1 if self.bare else 0.62), side=side)
            if not self.bare:
                self.coat("ear", o, V, Q, 7000 if kind != "tuft" else 2500, lambda P: self.spec["fur"] * (0.55 if kind != "tuft" else 1.1) * (1 - 0.35 * ins(P)), lambda P: ax * 1.0 + unit(P - a) * 0.6,
                          lambda P: col(P) * (1 - ins(P)[:, None] * 0.3) + 0.3 * ins(P)[:, None] * C(self.spec["light"]), lambda P: 1 - 0.80 * ins(P), lift=0.26, side=side, bound=False)

    def tail_points(self):
        k, u = self.spec.get("tail"), self.u
        b = v3(0, 0.52 * self.sw, self.crotch + 0.30 * u)
        T = {"stub": [(0, 0, 0), (0, 0.13, 0.03)], "puff": [(0, 0.02, 0), (0, 0.14, 0.04)], "up": [(0, 0, 0), (0, 0.14, 0.10), (0, 0.20, 0.27), (0, 0.13, 0.42)],
             "long": [(0, 0, 0), (0, 0.22, -0.10), (0, 0.42, 0.0), (0, 0.50, 0.24), (0, 0.44, 0.47)], "thin": [(0, 0, 0), (0, 0.24, -0.20), (0, 0.50, -0.22), (0, 0.72, -0.06), (0, 0.84, 0.16)],
             "bushy": [(0, 0, 0), (0, 0.22, -0.10), (0, 0.44, 0.00), (0, 0.56, 0.24), (0, 0.52, 0.50)], "tufted": [(0, 0, 0), (0, 0.16, -0.12), (0, 0.22, -0.34), (0, 0.24, -0.56)],
             "curl": [(0, 0, 0), (0, 0.26, -0.08), (0, 0.50, 0.06), (0, 0.56, 0.34), (0, 0.40, 0.50), (0, 0.28, 0.38)], "curly": [(0, 0, 0), (0.03, 0.08, 0.03), (0, 0.13, 0.09), (-0.03, 0.15, 0.03)],
             "fan": [(0, 0, -0.02), (0, 0.26, -0.16)], "thick": [(0, -0.10, 0.02), (0, 0.24, -0.20), (0, 0.56, -0.34), (0, 0.88, -0.36), (0, 1.16, -0.24)]}.get(k)
        return None if T is None else b + np.array(T) * u

    def tail_bones(self):
        P = self.tail_points()
        if P is None:
            return []
        if len(P) == 2:
            return [("tail", P[0], P[1], "hips")]
        n = ["tail"] + [f"tail{i + 1}" for i in range(1, len(P) - 1)]
        self.dangly.append(n)
        return [(n[i], P[i], P[i + 1], "hips" if i == 0 else n[i - 1]) for i in range(len(P) - 1)]

    def tail(self, mat):
        from .wardrobe import spline
        P = self.tail_points()
        if P is None:
            return
        u, k = self.u, self.spec["tail"]
        coat, light, dark = C(self.spec["coat"]), C(self.spec["light"]), C(self.spec["dark"])
        if k in ("stub", "puff"):
            r = (0.115 if k == "stub" else 0.135) * u
            V, Q = polygonize(ellipsoid(P[1], (r, r * 1.05, r)), 0.016 * u)
            col = coat if k == "stub" else light
            o = self.solid("tail", V, Q, mat, bone="tail", colour=col * (1 if self.bare else 0.62))
            if not self.bare:
                self.coat("tail", o, V, Q, 6000, self.spec["fur"] * (1.0 if k == "stub" else 1.5), lambda p: unit(p - P[0]) + v3(0, 0, 0.1), col, lift=0.60, bound=False)
            return
        if k == "fan":                                                   # tail feathers
            s = None
            for a in (-30, -15, 0, 15, 30):
                d = unit(v3(np.sin(np.radians(a)), 0.9, -0.45))
                q = ellipsoid(P[0] + d * 0.24 * u, v3(0.062, 0.20, 0.018) * u, np.stack([unit(np.cross(d, v3(0, 0, 1))), d, np.cross(unit(np.cross(d, v3(0, 0, 1))), d)], 1).astype(F32))
                s = q if s is None else s.join(q, 0.015 * u)
            V, Q = polygonize(s, 0.014 * u)
            o = self.solid("tail", V, Q, mat, bone="tail", colour=lambda p: np.where((((p - P[0]) @ unit(v3(0, 0.9, -0.45)) > 0.34 * u))[:, None], dark, coat) * 0.8)
            self.coat("tail", o, V, Q, 6000, self.spec["fur"] * 0.5, unit(v3(0, 0.9, -0.45)), lambda p: np.where((((p - P[0]) @ unit(v3(0, 0.9, -0.45)) > 0.34 * u))[:, None], dark, coat), lift=0.10, bound=False)
            return
        n = 60
        X, t = spline(P, n), np.linspace(0, 1, n)
        prof = {"bushy": ([0, 0.15, 0.5, 0.8, 1], [0.05, 0.09, 0.155, 0.120, 0.015]), "thin": ([0, 1], [0.036, 0.012]), "tufted": ([0, 0.8, 0.85, 0.95, 1], [0.040, 0.026, 0.050, 0.045, 0.010]),
                "curly": ([0, 1], [0.034, 0.018]), "thick": ([0, 0.2, 0.5, 1], [0.235, 0.185, 0.110, 0.018]), "up": ([0, 0.6, 1], [0.060, 0.060, 0.022])}.get(k, ([0, 0.7, 1], [0.062, 0.055, 0.030]))
        V, Q = core.sweep(X, np.interp(t, *prof) * u * (self.spec.get("big_tail", 1.0) if k == "bushy" else 1.0), 18)
        Q = np.concatenate([Q[0], np.concatenate([Q[1], Q[1][:, 2:]], 1)]).astype(np.int32)
        tv = np.concatenate([np.repeat(t, 18), [0, 1]])
        m = len(P) - 1
        names = ["tail"] + [f"tail{i + 1}" for i in range(1, m)]
        x, W = np.clip(tv * m, 0, m - 1e-6), {}
        for i, b in enumerate(names):
            W[b] = (smoothstep(i - 0.35, i + 0.35, x) if i else np.ones(len(x))) - (smoothstep(i + 0.65, i + 1.35, x) if i < m - 1 else 0)
        G = np.concatenate([np.repeat(unit(np.gradient(X, axis=0)), 18, 0), [X[1] - X[0], X[-1] - X[-2]]])

        def col(tt):
            c = np.tile(coat, (len(tt), 1))
            if k == "bushy":
                q = smoothstep(0.70, 0.80, tt)[:, None]
                c = c * (1 - q) + light * q
            elif k == "tufted":
                q = (tt > 0.80)[:, None]
                c = np.where(q, dark if not self.bare else coat * 0.35, c)
            elif self.spec["pattern"] in ("tiger", "tabby"):
                q = smoothstep(0.3, 0.6, np.sin(tt * 30))[:, None]
                c = c * (1 - q) + dark * q
            elif k == "thin":
                c = np.tile(C("#e2a39d"), (len(tt), 1))
            return c
        o = self.solid("tail", V, Q, mat, W, colour=col(tv) * (1 if self.bare or k == "thin" else 0.62))
        if (not self.bare and k != "thin") or k == "tufted":
            T = fur.triangulate(Q)
            dens = np.ones(len(V)) if not self.bare else (tv > 0.8) * 1.0
            tri, bary, P0, N0 = fur.scatter(V.astype(F32), T, 9000 if k != "bushy" else 14000, dens, self.rng)
            tt, g = np.einsum("ni,ni->n", tv[T[tri]], bary), np.einsum("nij,ni->nj", G[T[tri]], bary)
            ln = self.spec["fur"] * (2.0 if k == "bushy" else 0.8) * (1 + (1.2 if k == "tufted" else 0) * (tt > 0.8)) * u * self.rng.uniform(0.7, 1.1, len(tt))
            S = fur.grow(P0, N0, ln.astype(F32), g.astype(F32), self.rng, segs=5, lift=0.34, wave=0.15, wave_scale=4 / u, frizz=0.07, clumps=((40, 0.4, 1.2), (12, 0.4, 1.4)))
            c = col(tt)
            h = fur.curves_object(f"{self.name}_tail_fur", S, self.coll, self.fur_mat, 0.0040 * u, 0.15, c, np.clip(c * 1.15, 0, 0.95))
            fur.bind(h, o, fur.atlas_uv(o, Q), tri, bary)
            self.hairs.append(h)

    # ------------------------------------------------------------ plates and wings of dinosaurs and dragons
    def wing_bones(self):
        if not self.spec.get("bat_wings"):
            return []
        u, p = self.u, v3(0.12, 0.50, 0) * [self.u, self.sw, 1] + v3(0, 0, self.neck - 0.16 * self.u)
        self.wing_at = p
        return [(f"flap0.{s}", p * [k, 1, 1], (p + v3(0.3, 0.1, 0.1) * u) * [k, 1, 1], "spine") for s, k in (("L", 1), ("R", -1))]

    def scales(self):
        """A row of plates from the head to the tip of the tail, and leathery wings if the animal has them."""
        c, u = self.spec.get("plates"), self.u
        if c:
            from .wardrobe import spline
            m = materials.painted("Plates", 0.4, 0.3)
            solid = self.outside
            def cone(p, n, r, h):
                p, n = v3(*p), unit(v3(*n))
                return ellipsoid(p + n * h * 0.25, v3(r * 0.34, r, r) * [1, 1, 1], (0, 0, 0)).join(round_cone(p, p + n * h, r * 0.42, r * 0.12), 0.05 * u)
            rows = {"head": [], "spine": [], "hips": []}
            for z, n, b, r in ((self.hc[2] + 0.36 * u, (0, 0.25, 1), "head", 0.085), (self.hc[2] + 0.16 * u, (0, 0.8, 0.6), "head", 0.095), (self.neck + 0.02 * u, (0, 0.9, 0.5), "spine", 0.090), ((self.neck + self.waist) / 2, (0, 1, 0.3), "spine", 0.100), (self.waist - 0.04 * u, (0, 1, 0.1), "hips", 0.095)):
                P = np.array([[0, 3 * u, z]], F32)
                for _ in range(80):
                    d = float(solid(P)[0])
                    P[0, 1] -= d
                    if d < 1e-4:
                        break
                rows[b].append(cone(P[0], n, r * u, 0.20 * u))
            for b, L in rows.items():
                q = L[0]
                for x in L[1:]:
                    q = q.join(x)
                self.mesh(f"plates_{b}", q, 0.012 * u, m, bone=b, colour=C(c))
            P = self.tail_points()
            X = spline(P, 60)
            for i, a in enumerate((0.32, 0.46, 0.60, 0.74)):
                j = int(a * 59)
                T = unit(X[j + 1] - X[j - 1])
                n = unit(v3(0, 0, 1) - T * T[2])
                r = float(np.interp(a, [0, 0.2, 0.5, 1], [0.235, 0.185, 0.110, 0.018])) * u
                bone = int(np.clip(a * (len(P) - 1), 0, len(P) - 2))
                self.mesh(f"plates_t{i}", cone(X[j] + n * r * 0.92, n, (0.085 - 0.03 * a) * u, (0.20 - 0.11 * a) * u), 0.010 * u, m, bone="tail" if bone == 0 else f"tail{bone + 1}", colour=C(c))
        if self.spec.get("bat_wings"):
            p, s = self.wing_at, 0.95 * u * self.spec.get("wing_size", 1.0)
            out = np.array([(0, 0), (0.30, 0.42), (0.62, 0.62), (0.98, 0.52), (0.80, 0.30), (0.86, 0.08), (0.60, 0.06), (0.52, -0.16), (0.34, -0.06), (0.18, -0.20)], float) * s
            c2 = np.array([0.34, 0.16]) * s
            n = 8
            V, Q = [], []
            ring_ = []
            for a, b in zip(out, np.roll(out, -1, 0)):
                ring_ += [a + (b - a) * i / n for i in range(n)]
            ring_ = np.array(ring_)
            G = np.stack([c2 + (ring_ - c2) * q for q in np.linspace(0.02, 1, 9)])
            yy = lambda g: 0.16 * g[..., 0] + 0.10 * s * (np.linalg.norm(g - c2, axis=-1) / s) ** 2
            V = np.stack([G[..., 0], yy(G), G[..., 1]], -1).reshape(-1, 3) + p
            m_, k_ = 9, len(ring_)
            i, j = np.meshgrid(np.arange(m_ - 1), np.arange(k_), indexing="ij")
            q = np.stack([i * k_ + j, (i + 1) * k_ + j, (i + 1) * k_ + (j + 1) % k_, i * k_ + (j + 1) % k_], -1).reshape(-1, 4)
            nn = len(V)
            off = v3(0, 0.012 * u, 0)
            V = np.concatenate([V + off, V - off]).astype(F32)
            e = (m_ - 1) * k_ + np.arange(k_)
            e2 = np.roll(e, -1)
            Q = np.concatenate([q, q[:, ::-1] + nn, np.stack([e, e + nn, e2 + nn, e2], -1)]).astype(np.int32)
            for side in "LR":
                self.solid("wing", V, Q, materials.painted("Membrane", 0.5, 0.1, sss=0.2), bone="flap0.*", colour=C(self.spec.get("plates", "#f2a93a")) * 0.9, side=side)
            bones = [round_cone(p + v3(a[0], 0.16 * a[0], a[1]), p + v3(b[0], 0.16 * b[0] + 0.02 * s, b[1]), r1 * u, r2 * u) for a, b, r1, r2 in ((out[0], out[1], 0.055, 0.045), (out[1], out[2], 0.045, 0.034), (out[2], out[3], 0.034, 0.012), (out[1], out[5], 0.030, 0.010), (out[1], out[7], 0.028, 0.010))]
            b = bones[0]
            for x in bones[1:]:
                b = b.join(x, 0.01 * u)
            for side in "LR":
                self.mesh("wingarm", b, 0.012 * u, mat_ := self.skin_mat, bone="flap0.*", colour=C(self.spec["coat"]), side=side)

    def details(self, mat):
        self.scales()
        """Nose, whiskers, horns, beak, trunk, crest."""
        s, u, hc = self.spec, self.u, self.hc
        if s.get("nose_colour") and not s.get("beak"):
            n = self.nose
            if s.get("snout"):
                y = self.front(0, n[2], self.outside)
                for k in (1, -1):
                    self.mesh("nostril" + "LR"[k < 0], ellipsoid((k * 0.030 * u, y + 0.002 * u, n[2]), v3(0.014, 0.010, 0.022) * u), 0.005 * u, materials.plain("Nostril", (0.10, 0.03, 0.03), 0.5), bone="head")
            else:
                w = 0.066 if self.species not in ("cow", "monkey") else 0.095
                q = ellipsoid(n, v3(w, 0.044, 0.045) * u).join(ellipsoid(n + v3(0, 0.012, -0.038) * u, v3(0.024, 0.034, 0.032) * u), 0.035 * u)
                self.mesh("nose", q, 0.0075 * u, materials.wet(f"{self.name}_nose", C(s["nose_colour"]), 0.22, bump_scale=90), bone="head")
        if s.get("buck"):
            x, y, z = self.mouth["c"]
            r = self.mouth["s"] / 0.62
            q = both(ellipsoid((0.0165 * r, y - 0.004 * r, z - 0.016 * r), v3(0.0158, 0.0070, 0.024) * r))
            self.mesh("buck", q, 0.0032 * r, materials.ivory("Teeth", "#fbf4e2", streaks=False, scale=0.01), bone="head")
        if s.get("whiskers"):
            pts, m = [], materials.plain("Whiskers", (0.75, 0.72, 0.68), 0.4)
            VV, QQ, c = [], [], 0
            for k in (1, -1):
                for i, a in enumerate((-14, 2, 18)):
                    p = self.mz + v3(k * 0.80 * self.mr[0], -0.35 * self.mr[1], 0.10 * self.mr[2] + (i - 1) * 0.025 * u)
                    d = unit(v3(k * 1.0, -0.10, np.tan(np.radians(a)) * 0.9))
                    t = np.linspace(0, 1, 8)[:, None]
                    V, Q = core.sweep(p + d * t * 0.34 * u + v3(0, 0.05, -0.06) * u * t ** 2, 0.0038 * u * (1 - 0.9 * t[:, 0]), 6)
                    VV.append(V)
                    QQ.append(Q[0] + c)
                    c += len(V)
            self.solid("whiskers", np.concatenate(VV), np.concatenate(QQ).astype(np.int32), m, bone="head")
        if s.get("horns"):
            self.horns(*s["horns"])
        if s.get("beak"):
            self.beak(*s["beak"])
        if s.get("trunk"):
            self.nose_trunk(mat)
        if s.get("crest"):
            p = hc + v3(0, 0.02, 0.44) * u
            V, Q = polygonize(ellipsoid(p, v3(0.035, 0.035, 0.02) * u), 0.01 * u)
            o = self.solid("tuftbase", V, Q, mat, bone="head", colour=C(s["coat"]))
            self.coat("tuft", o, V, Q, 260, 0.26, lambda P: v3(0, -0.5, 0.6) + (P - p) * 6 / u, C(s["coat"]), lift=0.85, bound=False, clumps=((60, 0.8, 1.0),), r=0.007, segs=7, droop=0.4)
        if s.get("goatee"):
            from .wardrobe import tuft
            p = self.mz + v3(0, -0.2 * self.mr[1], -1.35 * self.mr[2])
            self.hair_mat = self.fur_mat
            self.skin_mat = mat
            tuft(self, "goatee", ellipsoid(p, v3(0.05, 0.05, 0.04) * u), dict(colour=s["light"]), lambda P: np.tile(v3(0, -0.25, -1), (len(P), 1)), 1800, 0.26)

    def horns(self, kind, colour):
        u, hc = self.u, self.hc
        P = {"short": [(0.20, 0.02, 0.38), (0.33, 0.0, 0.50), (0.36, -0.02, 0.66)], "back": [(0.13, 0.0, 0.40), (0.19, 0.08, 0.62), (0.25, 0.28, 0.72), (0.28, 0.45, 0.66)],
             "antler": [(0.14, 0.02, 0.40), (0.24, 0.04, 0.62), (0.36, 0.05, 0.80), (0.40, 0.0, 1.00)]}[kind]
        from .wardrobe import spline
        X = hc + spline(np.array(P), 14) * u
        r = np.interp(np.linspace(0, 1, 14), [0, 1], [0.052 if kind != "antler" else 0.036, 0.014]) * u
        s = tube(list(X), list(r), 0.01 * u)
        if kind == "antler":
            for i, d in ((5, (-0.10, -0.16, 0.10)), (9, (0.12, -0.10, 0.12))):
                s = s.join(round_cone(X[i], X[i] + v3(*d) * u, 0.026 * u, 0.012 * u), 0.02 * u)
        self.mesh("horns", both(s), 0.012 * u, materials.painted("Horn", 0.4, 0.2, 0.3, 60), bone="head", colour=lambda V: C(colour) * (0.72 + 0.5 * np.clip((V[:, 2:3] - hc[2] - 0.35 * u) / (0.4 * u), 0, 1)))
        self.top = max(getattr(self, "top", 0), float(X[:, 2].max()) + 0.02 * u)

    def beak(self, w, ln, colour):
        """Two halves of a beak; the lower one opens with the mouth shapes, so birds talk like everybody else."""
        u, z = self.u, self.eye_z - 0.105 * self.u
        y = self.front(0, z, self.outside)
        w, L = w * u, ln * u
        flat, hook = self.spec.get("flat"), self.spec.get("hooked")
        h = w * (0.62 if flat else 0.95)
        base = v3(0, y + 0.05 * u, z)
        tip = base + v3(0, -L - 0.05 * u, (-0.02 if not hook else -0.10) * u)
        if flat:
            up = ellipsoid(base + v3(0, -0.45 * L, 0.012 * u), (w, 0.68 * L + 0.03 * u, h * 0.55), (4, 0, 0)).join(ellipsoid(base + v3(0, -0.02 * u, 0.02 * u), (w * 0.75, 0.05 * u, h * 0.9)), 0.03 * u)
            lo = ellipsoid(base + v3(0, -0.40 * L, -0.014 * u), (w * 0.86, 0.62 * L + 0.02 * u, h * 0.36), (4, 0, 0))
        else:
            up = round_cone(base + v3(0, 0, 0.012 * u), tip + v3(0, 0, 0.006 * u), w, 0.010 * u)
            if hook:
                up = up.join(round_cone(base + v3(0, -0.55 * L, 0.0), base + v3(0, -0.98 * L, -0.13 * u), w * 0.62, 0.014 * u), 0.03 * u)
            lo = round_cone(base + v3(0, 0.0, -0.016 * u), base + v3(0, -0.72 * L, -0.030 * u), w * 0.80, 0.012 * u)
        cut = lambda P: -(P[:, 2] - z + 0.10 * (P[:, 1] - y))
        f1, f2 = up.fn, lo.fn
        up = Shape(lambda P: np.maximum(f1(P), cut(P)), up.lo, up.hi)
        lo = Shape(lambda P: np.maximum(f2(P), -cut(P) + 0.003 * u), lo.lo, lo.hi)
        m = materials.painted("Beak", 0.32, 0.35, 0.1, 40)
        self.mesh("beak", up, 0.0095 * u, m, bone="head", colour=lambda V: C(colour) * (0.80 + 0.30 * np.clip((y - V[:, 1:2]) / L, 0, 1)))
        V, Q = polygonize(lo, 0.0085 * u)
        o = self.solid("jaw", V, Q, m, bone="head", colour=C(colour) * 0.86)
        piv = base + v3(0, 0.02 * u, 0)

        def turn(deg, sx=1.0, dy=0.0):
            a = np.radians(deg)
            q = V - piv
            return (piv + np.stack([q[:, 0] * sx, q[:, 1] * np.cos(a) - q[:, 2] * np.sin(a) + dy, q[:, 1] * np.sin(a) + q[:, 2] * np.cos(a)], -1)).astype(F32)
        face.add_shapes(o, dict(open=turn(20), wide_open=turn(36), smile=turn(4, 1.06), frown=turn(-1), ooh=turn(12, 0.92), stretch=turn(3, 1.08), puff=turn(0), press=turn(0)))
        # the dark of the mouth
        self.mesh("throat", ellipsoid(base + v3(0, -0.012 * u, -0.012 * u), v3(w * 0.72, 0.03 * u, h * 0.42)), 0.008 * u, materials.plain("Throat", core.hex_lin("#5a141c"), 0.6), bone="head")
        self.mouth = dict(c=(0.0, y - L, z), w=w, s=1.2 * u)

    def nose_trunk(self, mat):
        """An elephant's trunk: a chain of bones that hangs and swings (Figure.dangly)."""
        u = self.u
        P = self.trunk_path()
        from .wardrobe import spline
        n = 70
        X, t = spline(P, n), np.linspace(0, 1, n)
        r = np.interp(t, [0, 0.15, 1], [0.120, 0.095, 0.050]) * u * (1 + 0.035 * np.sin(t * 95))
        V, Q = core.sweep(X, r, 26)
        Q = np.concatenate([Q[0], np.concatenate([Q[1], Q[1][:, 2:]], 1)]).astype(np.int32)
        tv = np.concatenate([np.repeat(t, 26), [0, 1]])
        m = len(P) - 1
        x, W = np.clip(tv * m, 0, m - 1e-6), {}
        for i in range(m):
            W[f"nose{i + 1}"] = (smoothstep(i - 0.4, i + 0.4, x) if i else np.ones(len(x))) - (smoothstep(i + 0.6, i + 1.4, x) if i < m - 1 else 0)
        self.solid("trunk", V, Q, mat, W, colour=C(self.spec["coat"]) * (0.92 + 0.08 * np.sin(tv * 95))[:, None])

    def trunk_path(self):
        u, z = self.u, self.eye_z - 0.14 * self.u
        return self.hc * [1, 1, 0] + np.array([(0, -0.34, 0), (0, -0.52, -0.10), (0, -0.58, -0.30), (0, -0.60, -0.52), (0, -0.72, -0.66)]) * u + v3(0, 0, z)

    def trunk_bones(self):
        if not self.spec.get("trunk"):
            return []
        P = self.trunk_path()
        n = [f"nose{i + 1}" for i in range(len(P) - 1)]
        self.dangly.append(n)
        return [(n[i], P[i], P[i + 1], "head" if i == 0 else n[i - 1]) for i in range(len(P) - 1)]


def _al(P, a, b):
    d = b - a
    return (P - a) @ d / (d @ d)


def _flatten(fn, p, n, k):
    """Squash a shape along direction n (for ears)."""
    p, n = np.asarray(p, F32), np.asarray(n, F32)

    def f(P):
        q = P - p
        h = q @ n
        return fn(p + q + n * (h * (1 / k - 1))[:, None]) * k
    return f


def build(name, species, spec):
    if species in KINDS:
        return build_beast(name, species, spec)
    from . import wardrobe
    spec.setdefault("top", None)
    spec.setdefault("bottom", None)
    spec.setdefault("shoes", None)
    f = Animal(name, species, **spec)
    f.outfit = wardrobe.plan(f)
    f.spec["_hair"] = f.spec["fur"] * 0.5 if not f.bare else 0.0
    f.fur_mat = f.hair_mat = materials.fur(f"{name}_coat")
    mat = materials.human_skin(f"{name}_skin", f.u) if f.bare else materials.skin(f"{name}_skin")
    f.skin_mat = mat
    f.rig(f.ear_bones() + f.tail_bones() + f.trunk_bones() + wardrobe.skirt_bones(f, f.outfit) + wardrobe.wear_bones(f) + f.wing_bones())
    if f.spec.get("beak"):
        f.spec["lips_shut"] = 0.0
        f.no_mouth = True
    f.body(mat)
    lid = C(f.spec.get("lid", f.spec["dark"] if f.spec["pattern"] == "panda" else (f.spec["light"] if f.spec["pattern"] in ("mask", "speckle", "tuxedo") else f.spec["coat"])))
    f.eyes(mat, lid, 0 if f.bare else 2600, f.fur_mat, 0.030 * f.u, cant=5, iris_r=0.66)
    b = f.spec.get("brows")
    if b is not False:
        f.spec["brows"] = dict(size=0.85, thick=0.85) | (b or {})
        c = C(f.spec["brow_colour"]) if "brow_colour" in f.spec else (C(f.spec["dark"]) if f.spec["pattern"] not in ("spots", "panda") else C(f.spec["coat"]) * 0.25)
        if f.species in ("crow", "penguin"):
            c = C("#5b5f70")
        f.brows(f.fur_mat, mat, c)
    if not f.bare:
        f.body_coat()
    f.limbs(mat)
    f.ears(mat)
    f.tail(mat)
    f.details(mat)
    if f.outfit["bottom"] or f.outfit["top"]:
        o = dict(f.outfit, shoes=None)
        wardrobe.dress(f, o)
    wardrobe.extras(f)
    f.wind()
    return f


# ================================================================ animals with a body of their own
#
# Pip, Foxy, Rex and the others are not people in a fur suit: each has a solid of its own (no neck, a big head, short legs, paws), a mouth that runs
# round the muzzle and a coat that is combed place by place. All places below are head heights: x to the side, y into the head, z up.


# ---------------------------------------------------------------- materials

def coat_fur(name="Coat", rough=0.34, root_dark=0.50, vary=0.20, shine=0.42):
    """Fur that keeps its colour in both engines. The real hair shader answers far too pale with the few bounces of a film (blue turns grey, orange mustard):
    in Cycles half of the light therefore comes from plain, painted strands, and the glossy half gets a deeper colour."""
    m, g = material(name)
    if g is None:
        return m
    info = g.node("ShaderNodeHairInfo")
    along = info.outputs["Intercept"]
    base = g.mix(g.range(along, 0.35, 1.0, smooth=True), g.attr("fur"), g.attr("tip"))
    low = g.range(g.sep(base)[1], 0.35, 0.80, root_dark, 0.35 * root_dark + 0.65, smooth=True)                         # white fur is not dirty at its roots
    k = g.math("MULTIPLY", g.range(along, 0.0, 0.55, low, 1.0, smooth=True), g.range(info.outputs["Random"], 0, 1, 1 - vary, 1 + vary))
    col = g.vmath("MINIMUM", g.vmath("SCALE", base, scale=k), (0.93, 0.93, 0.93))
    gam = lambda e: g.node("ShaderNodeGamma", {0: col, 1: e}).outputs[0]
    c = gam(0.80)
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": 0.45, "Specular IOR Level": 0.20})
    s = g.mixs(0.42, b, g.node("ShaderNodeBsdfTranslucent", {"Color": c}))
    h = g.node("ShaderNodeBsdfHairPrincipled", {"Color": gam(1.90), "Roughness": rough, "Radial Roughness": 0.42, "Coat": 0.0, "Random Roughness": 0.2}, model="CHIANG", parametrization="COLOR")
    g.out(g.mixs(shine, s, h)).target = "CYCLES"
    c = gam(0.84)
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": 0.42, "Specular IOR Level": 0.36, "Sheen Weight": 0.20, "Sheen Roughness": 0.45})
    g.node("ShaderNodeOutputMaterial", {"Surface": g.mixs(0.36, b, g.node("ShaderNodeBsdfTranslucent", {"Color": c}))}, name="eevee_out", target="EEVEE")
    return m


def keratin(name="Keratin", rough=0.40, sss=0.22, grain=60.0, bump=0.25, creases=0.0, u=0.45):
    """Beaks, claws, webbed feet, pads: painted colour, a fine grain and light that goes a little way in."""
    m, g = material(name)
    if g is None:
        return m
    p = g.attr("rest", "Vector")
    fine, big = g.noise(grain / u, 4, 0.6, p), g.noise(6 / u, 3, 0.6, p)
    h = fine
    if creases:                                                           # little folds across the toes
        w = g.node("ShaderNodeTexVoronoi", {"Scale": creases / u, "Vector": g.vmath("MULTIPLY", p, (0.6, 1.6, 1.0)), "Randomness": 0.9}, feature="DISTANCE_TO_EDGE").outputs[0]
        h = g.math("ADD", g.math("MULTIPLY", fine, 0.35), g.range(w, 0.0, 0.16, 0.0, 1.0, smooth=True))
    col = g.vmath("SCALE", g.attr("skin"), scale=g.range(big, 0.30, 0.70, 0.88, 1.08))
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": g.range(fine, 0.3, 0.7, rough - 0.05, rough + 0.10), "Subsurface Weight": sss, "Subsurface Scale": 0.03 * u,
                                            "Subsurface Radius": (1.0, 0.5, 0.25), "Specular IOR Level": 0.45, "Normal": g.bump(h, bump, 0.006 * u)})
    g.out(b)
    return m


def knit(name="Knit"):
    """Wool: ribs along the cloth and little stitches (attributes along, across: places on the cloth in head heights; colour from 'skin')."""
    m, g = material(name)
    if g is None:
        return m
    a, b = g.attr("along", "Fac"), g.attr("across", "Fac")
    rib = g.math("ABSOLUTE", g.math("SINE", g.math("MULTIPLY", b, 105.0)))
    st = g.math("SINE", g.math("ADD", g.math("MULTIPLY", a, 250.0), g.math("MULTIPLY", rib, 2.6)))
    h = g.math("ADD", g.math("MULTIPLY", g.math("POWER", rib, 0.6), 0.70), g.math("MULTIPLY", st, 0.16))
    col = g.vmath("SCALE", g.attr("skin"), scale=g.math("MULTIPLY", g.range(h, 0.1, 0.85, 0.52, 1.10), g.range(g.noise(9.0, 3), 0.3, 0.7, 0.88, 1.08)))
    g.out(g.node("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": 0.92, "Specular IOR Level": 0.15, "Sheen Weight": 0.55, "Sheen Roughness": 0.4, "Normal": g.bump(h, 0.85, 0.008)}))
    return m


# ---------------------------------------------------------------- a mouth that runs round the muzzle

class Lips:
    """The line of a mouth, seen from above it follows the outline of the face, and it rises towards its ends. `to` turns places into
    (along the line, into the head, above the line): there a mouth is straight and flat and everything face.py knows about mouths holds."""

    def __init__(self, solid, z, w, s, rise, u, front=None, long=False):
        self.z, self.w, self.s, self.k, self.u, self.r = z, w, s, rise, u, s / 0.62
        yf = _ray(solid, (0, -3 * u, z), (0, 1, 0))[1] if front is None else front
        yc = yf + 0.42 * u
        a = np.radians(np.linspace(0, 112, 260))
        D = np.stack([np.sin(a), -np.cos(a)], -1)
        up = np.zeros(len(a))
        for _ in range(3):                                                # the line rises, so its outline has to be taken a little higher at the ends
            P = np.tile(np.array([0, yc, z], F32), (len(a), 1))
            P[:, 2] += up
            for _ in range(70):
                P[:, :2] += (D * np.clip(-solid(P), -0.05 * u, 0.2 * u)[:, None]).astype(F32)
            X = P[:, :2].astype(float)
            t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])
            up = self.rise(t)
        n = 240                                                           # even steps along the line, a little smoothed
        tt = np.linspace(0, t[-1], n)
        X = np.stack([np.interp(tt, t, X[:, 0]), np.interp(tt, t, X[:, 1])], -1)
        X[0, 0] = 0
        self.t, self.X = tt, X
        T = np.gradient(X, axis=0)
        T[0] = (1, 0)
        k = np.hanning(9) / np.hanning(9).sum()
        full = np.concatenate([T[8:0:-1] * [1, -1], T, np.repeat(T[-1:], 8, 0)])
        T = np.stack([np.convolve(full[:, i], k, "same")[8:-8] for i in (0, 1)], -1)
        self.T = T / np.linalg.norm(T, axis=1)[:, None]
        self.N = np.stack([-self.T[:, 1], self.T[:, 0]], -1)
        m = 2 * int(0.055 * u / (tt[1] - tt[0])) + 1                      # the same, soft round the corners of a broad muzzle: along these the lips move
        k = np.hanning(2 * m + 1) / np.hanning(2 * m + 1).sum()
        full = np.concatenate([self.T[m:0:-1] * [1, -1], self.T, np.repeat(self.T[-1:], m, 0)])
        T = np.stack([np.convolve(full[:, i], k, "valid") for i in (0, 1)], -1)
        self.T2 = T / np.linalg.norm(T, axis=1)[:, None]
        # a map from places to the nearest point of the line
        self.lo, self.hi = np.array([0.0, yf - 0.14 * u]), np.array([0.70 * u, yf + 0.62 * u])
        self.n = (150, 160)
        g = np.stack(np.meshgrid(*[np.linspace(self.lo[i], self.hi[i], self.n[i]) for i in (0, 1)], indexing="ij"), -1).reshape(-1, 2)
        A, B = X[:-1], X[1:] - X[:-1]
        L2 = (B ** 2).sum(-1)
        S, Dp = np.empty(len(g)), np.empty(len(g))
        for i in range(0, len(g), 4000):
            q = g[i:i + 4000, None] - A[None]
            f = np.clip((q * B).sum(-1) / L2, 0, 1)
            d = np.linalg.norm(q - f[..., None] * B, axis=-1)
            j = d.argmin(1)
            r = np.arange(len(j))
            S[i:i + 4000] = tt[j] + f[r, j] * (tt[1] - tt[0])
            nn = self.N[np.minimum(j + (f[r, j] > 0.5), n - 1)]
            Dp[i:i + 4000] = d[r, j] * np.where(((g[i:i + 4000] - X[j]) * nn).sum(-1) >= 0, 1, -1)
        if not long:                                                      # deep inside, the nearest point of the line jumps from the front to the sides: there the place across the face counts
            i = int(X[:, 0].argmax())
            across = np.interp(g[:, 0], X[:i + 1, 0], tt[:i + 1]) + np.clip(g[:, 0] - X[i, 0], 0, None)
            S += smoothstep(0.022 * u, 0.066 * u, Dp) * (across - S)
            M, k = S.reshape(self.n), np.hanning(19)[1:-1] / np.hanning(19).sum()                                   # and no steep steps in it
            F = np.concatenate([-M[8:0:-1], M, np.repeat(M[-1:], 8, 0)])
            F = np.apply_along_axis(lambda a: np.convolve(a, k, "valid"), 0, F)
            F = np.apply_along_axis(lambda a: np.convolve(np.pad(a, 8, "edge"), k, "valid"), 1, F)
            S = S + smoothstep(0.004 * u, 0.034 * u, np.abs(Dp)) * (F.ravel() - S)
        self.S, self.D = S.reshape(self.n), Dp.reshape(self.n)

    def rise(self, s):
        t = np.abs(s) / self.w
        return self.k * np.where(t < 1, t * t, 1 + 2 * (t - 1) * np.exp(-1.5 * np.clip(t - 1, 0, None)))

    def to(self, P):
        P = np.asarray(P, float)
        a = np.stack([np.abs(P[:, 0]), P[:, 1]], -1)
        c = np.clip(a, self.lo, self.hi)
        out = np.linalg.norm(a - c, axis=1)
        q = (c - self.lo) / (self.hi - self.lo) * (np.array(self.n) - 1)
        i = np.minimum(q.astype(int), np.array(self.n) - 2)
        f = q - i
        w = [(1 - f[:, 0]) * (1 - f[:, 1]), f[:, 0] * (1 - f[:, 1]), (1 - f[:, 0]) * f[:, 1], f[:, 0] * f[:, 1]]
        at = lambda M: sum(k * M[i[:, 0] + dx, i[:, 1] + dy] for k, (dx, dy) in zip(w, ((0, 0), (1, 0), (0, 1), (1, 1))))
        s, d = at(self.S) + out, at(self.D)
        return np.stack([np.where(P[:, 0] < 0, -s, s), d, P[:, 2] - self.z - self.rise(s)], -1)

    def frame(self, s, soft=False):
        """Directions at a place on the line: along it (rising with it) and into the head."""
        a, k = np.abs(s), np.where(s < 0, -1.0, 1.0)
        if soft:
            x, y = np.interp(a, self.t, self.T2[:, 0]), np.interp(a, self.t, self.T2[:, 1])
            up = (self.rise(a + 0.03 * self.u) - self.rise(np.abs(a - 0.03 * self.u))) / (0.06 * self.u)
            return np.stack([x, k * y, k * up], -1), np.stack([-k * y, x, np.zeros(len(a))], -1)
        T = np.stack([np.interp(a, self.t, self.T[:, 0]), k * np.interp(a, self.t, self.T[:, 1]), k * (self.rise(a + 1e-4) - self.rise(np.abs(a - 1e-4))) / 2e-4], -1)
        N = np.stack([k * np.interp(a, self.t, self.N[:, 0]), np.interp(a, self.t, self.N[:, 1]), np.zeros(len(a))], -1)
        return T, N

    def back(self, q):
        q = np.asarray(q, float)
        a, k = np.abs(q[:, 0]), np.where(q[:, 0] < 0, -1.0, 1.0)
        _, N = self.frame(q[:, 0])
        p = np.stack([k * np.interp(a, self.t, self.X[:, 0]), np.interp(a, self.t, self.X[:, 1]), self.z + self.rise(a) + q[:, 2]], -1)
        return p + N * q[:, 1:2]

    def cut(self, tall=1.0, deep=1.0):
        r, u = self.r, self.u
        E = ellipsoid((0, 0.055 * r * deep, 0), (self.w, 0.120 * r * deep, 0.0135 * r * tall))
        yf = self.lo[1]
        return Shape(lambda P: E.fn(self.to(P).astype(F32)), (-0.7 * u, yf, self.z - 0.2 * u), (0.7 * u, yf + 0.8 * u, self.z + 0.4 * u))

    def shapes(self, V, jaw=0.17, hinge=None, **more):
        """The mouth shapes of face.py, bent round the muzzle. hinge: (degrees open, degrees wide open, how deep the lower jaw is in head heights):
        the lower jaw of a long muzzle turns as a whole; pushing its lip down would crumple it."""
        q = self.to(V)
        T, N = self.frame(q[:, 0], soft=not hinge)
        out = {}
        for name, S in face.mouth_shapes(q, dict(c=(0, 0, 0), w=self.w, s=self.s, jaw=jaw) | more).items():
            d = S - q
            if hinge and name in ("open", "wide_open"):
                d, turn = self.jaw(V, q, name, hinge)
                V_ = V + turn
            elif name in ("open", "wide_open"):
                d, V_ = np.zeros_like(q), V + self.gape(V, q, name, jaw)
            elif name == "smile":
                d, V_ = self.smile(q), V
            else:
                V_ = V
            out[name] = (V_ + T * d[:, :1] + N * d[:, 1:2] + np.array([0, 0, 1.0]) * d[:, 2:3]).astype(F32)
        return out

    def smile(self, q):
        """As in face.py, but what is below a corner goes along to the side: together with an open mouth it would turn over there."""
        w, s = self.w, self.s
        ax, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]
        end = lambda up, down: np.exp(-(((ax - w) / (s * 0.075)) ** 2 + (z / (s * np.where(z > 0, up, down))) ** 2 + (np.clip(np.abs(y) - s * 0.05, 0, None) / (s * 0.10)) ** 2))
        cheek = np.exp(-(((ax - w * 1.75) / (s * 0.10)) ** 2 + ((z - s * 0.06) / (s * 0.09)) ** 2 + (np.clip(y, 0, None) / (s * 0.18)) ** 2))
        near = np.exp(-((ax / (w * 1.3)) ** 2 + (z / (s * 0.10)) ** 2 + (y / (s * 0.14)) ** 2))
        side, up = end(0.115, 0.26), end(0.115, 0.085)
        return s * np.stack([np.sign(q[:, 0]) * (0.045 * side + 0.018 * cheek), 0.012 * side - 0.022 * cheek, 0.062 * up + 0.040 * cheek - 0.012 * near * (1 - up)], -1)

    def gape(self, V, q, name, jaw):
        """A short face opens its mouth: at the lips the opening is an ellipse, further down the whole chin goes along. Straight down and a little back,
        and softly enough that nothing turns over: neither below the chin nor beside the corners."""
        w, s, wide = self.w, self.s, name == "wide_open"
        i = int(self.X[:, 0].argmax())
        a = np.abs(V[:, 0]) / float(np.interp(w, self.t[:i + 1], self.X[:i + 1, 0]))                                 # 1 at the corners
        ax, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]
        soft = np.interp(ax, [w * 0.92, w * 1.6], [s * 0.004, s * 0.09])
        low = smoothstep(0, 1, 0.5 - z / (2 * soft))
        across, bell = np.where(a < 1, np.sqrt(np.clip(1 - (a / 1.04) ** 2, 0, 1)), 0.275 * np.exp(-(a - 1) / 0.08)), np.exp(-(a / 1.25) ** 4)
        lip = np.exp(-(np.clip(-z, 0, None) / (s * 0.060)) ** 2)
        depth = np.exp(-np.clip(y, 0, None) ** 2 / (2 * (s * 0.17) ** 2))
        chin = np.exp(-(np.clip(-z, 0, None) / (s * jaw)) ** 2)
        k = low * depth * chin * (0.35 * np.exp(-(a / 1.5) ** 2) + 0.65 * (across * lip + np.maximum(across, bell) * (1 - lip)))
        corner = np.exp(-(((ax - w) / (s * 0.075)) ** 2 + (z / (s * 0.085)) ** 2 + (np.clip(np.abs(y) - s * 0.05, 0, None) / (s * 0.10)) ** 2))
        near = np.exp(-((ax / (w * 1.3)) ** 2 + (z / (s * 0.10)) ** 2 + (y / (s * 0.14)) ** 2))
        up = (1 - low) * near * np.sqrt(np.clip(1 - (ax / (w * 1.04)) ** 2, 0, 1))
        d = (0.0, 0.055, 0.285, 0.038, 0.050) if wide else (0.0, 0.040, 0.185, 0.018, 0.022)
        return s * np.stack([0 * k, d[1] * k, -d[2] * k + d[3] * up - d[4] * corner], -1)

    def jaw(self, V, q, name, hinge):
        w, s, u = self.w, self.s, self.u
        ax, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]
        soft = np.interp(ax, [w * 0.92, w * 1.6], [s * 0.004, s * 0.09])
        low = smoothstep(0, 1, 0.5 - z / (2 * soft))
        across = np.sqrt(np.clip(1 - (ax / (w * 1.04)) ** 2, 0, 1))
        corner = np.exp(-(((ax - w) / (s * 0.075)) ** 2 + (z / (s * 0.085)) ** 2 + (np.clip(np.abs(y) - s * 0.05, 0, None) / (s * 0.10)) ** 2))
        near = np.exp(-((ax / (w * 1.3)) ** 2 + (z / (s * 0.10)) ** 2 + (y / (s * 0.14)) ** 2))
        wide = name == "wide_open"
        d = np.zeros_like(q)                                              # upper lip and corners as in face.py
        d[:, 0] = np.sign(q[:, 0]) * s * (0.030 if wide else 0.0) * corner
        d[:, 2] = s * (0.038 if wide else 0.018) * (1 - low) * near * across - s * (0.030 if wide else 0.014) * corner
        yc, zc = float(np.interp(0.96 * w, self.t, self.X[:, 1])), self.z + float(self.rise(np.array([w]))[0])
        fore = smoothstep(yc + 0.045 * u, yc - 0.085 * u, V[:, 1]) * smoothstep(-(hinge[2] + 0.11) * u, -hinge[2] * u, z)
        a = np.radians(hinge[1 if wide else 0]) * low * fore
        Y, Z = V[:, 1] - yc, V[:, 2] - zc
        return d, np.stack([np.zeros(len(V)), Y * np.cos(a) - Z * np.sin(a) - Y, Z * np.cos(a) + Y * np.sin(a) - Z], -1)


def _ray(shape, p, d, far=8.0):
    """First hit of a ray from outside."""
    p, d = np.array([p], F32), unit(np.array([d], F32))
    for _ in range(140):
        s = float(shape(p)[0])
        p = p + d * s * 0.92
        if s < 1e-5:
            break
    return p[0].astype(float)


def _zone(P, c, r, soft=0.13, wob=0.05, u=0.45, seed=3):
    """How much a place belongs to an ellipsoid of colour (0..1), with a soft and slightly wavy border. Both sides of the body alike."""
    q = np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], -1) - np.asarray(c, float)
    d = np.sqrt(((q / np.asarray(r, float)) ** 2).sum(-1))
    return smoothstep(1 + soft, 1 - soft, d + wob * noise3(P.astype(F32), 9 / u, seed))


def core_rot(rx, ry, rz):
    """A turn as a matrix (degrees), to be put behind the frame of a part."""
    from .sdf import euler
    return euler(rx, ry, rz)


def _mix(a, b, k):
    k = np.asarray(k, float)
    k = k[:, None] if k.ndim else k
    return a * (1 - k) + b * k


def _wide(shape, k):
    """The same shape k times as wide."""
    f, m = shape.fn, np.array([1 / k, 1, 1], F32)
    return Shape(lambda P: f(P * m), shape.lo * [k, 1, 1], shape.hi * [k, 1, 1])


# ---------------------------------------------------------------- bare hands and feet

def leather(name="Leather", rough=0.60, sss=0.16, u=0.45, grain=1.0):
    """Thick skin of a bare paw: a net of fine wrinkles, pores, mottled colour. The colour with its darker folds comes from 'skin'."""
    m, g = material(name)
    if g is None:
        return m
    p, a = g.attr("rest", "Vector"), g.attr("grain", "Vector")           # grain: places in a frame of its own, drawn out across the fingers, as wrinkles run
    q = g.vmath("ADD", a, g.vmath("SCALE", g.noise(7.0, 3, 0.6, a, color=True), scale=0.075))
    net = lambda s, w: g.range(g.node("ShaderNodeTexVoronoi", {"Scale": s * grain, "Vector": q, "Randomness": 1.0}, feature="DISTANCE_TO_EDGE").outputs[0], 0.0, w, 0.0, 1.0, smooth=True)
    n1, n2 = net(38.0, 0.10), net(84.0, 0.14)
    pore = g.range(g.node("ShaderNodeTexVoronoi", {"Scale": 150 * grain / u, "Vector": p, "Randomness": 1.0}).outputs[0], 0.05, 0.42, 0.0, 1.0, smooth=True)
    big, mid = g.noise(5 / u, 3, 0.6, p), g.noise(26 / u, 3, 0.6, p)
    h = g.math("ADD", g.math("MULTIPLY", n1, 0.34), g.math("ADD", g.math("MULTIPLY", n2, 0.30), g.math("ADD", g.math("MULTIPLY", pore, 0.16), g.math("MULTIPLY", mid, 0.30))))
    k = g.math("MULTIPLY", g.math("MULTIPLY", g.range(n1, 0.0, 1.0, 0.88, 1.02), g.range(n2, 0.0, 1.0, 0.92, 1.02)), g.math("MULTIPLY", g.range(mid, 0.3, 0.7, 0.92, 1.08), g.range(big, 0.30, 0.70, 0.84, 1.13)))
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": g.vmath("SCALE", g.attr("skin"), scale=k), "Roughness": g.range(h, 0.2, 0.9, rough + 0.12, rough - 0.06), "Subsurface Weight": sss,
                                            "Subsurface Scale": 0.022 * u, "Subsurface Radius": (1.0, 0.55, 0.40), "Specular IOR Level": 0.36, "Sheen Weight": 0.08, "Normal": g.bump(h, 0.40, 0.0055 * u)})
    g.out(b)
    return m


class Digit:
    """A thick finger or toe: a knuckle on its back, pads below, folds where it bends.
    p: knuckle at the root, j: joint, t: middle of the tip, r: radius at the root, back: where the back of the hand looks."""

    def __init__(self, p, j, t, r, back, tip=0.68, root=0.8):
        self.p, self.j, self.t, self.r, self.tip = np.asarray(p, float), np.asarray(j, float), np.asarray(t, float), r, tip
        p, j, t = self.p, self.j, self.t
        self.e1, self.e2 = unit(j - p), unit(t - j)
        up = lambda e: unit(back - e * (back @ e))
        self.b1, self.b2 = up(self.e1), up(self.e2)
        self.em, self.bm = unit(self.e1 + self.e2), up(unit(self.e1 + self.e2))
        box = lambda e, b: np.stack([e, np.cross(b, e), b], 1).astype(F32)
        mid, end = p + (j - p) * 0.50, j + (t - j) * 0.50
        s = tube([p - self.e1 * root * r, p, mid, j, end, t], [v * r for v in (0.98, 1.0, 0.90, 0.92, 0.5 * (0.84 + tip), tip)], 0.35 * r)
        s = s.join(ellipsoid(j + self.bm * 0.24 * r, v3(0.52, 0.76, 0.76) * r, box(self.em, self.bm)), 0.22 * r)                             # the knuckle
        s = s.join(ellipsoid(p + self.b1 * 0.20 * r, v3(0.62, 0.86, 0.88) * r, box(self.e1, self.b1)), 0.25 * r)
        ln = np.linalg.norm(j - p)
        s = s.join(ellipsoid(mid + self.e1 * 0.05 * ln - self.b1 * 0.26 * r, v3(0.34 * ln, 0.74 * r, 0.74 * r), box(self.e1, self.b1)), 0.12 * r)  # pads
        self.shape = s.join(ellipsoid(t - self.e2 * 0.12 * r - self.b2 * 0.16 * r, v3(0.74, tip * 1.02, tip * 0.96) * r, box(self.e2, self.b2)), 0.14 * r)

    def folds(self, P):
        """0 smooth .. 1 at the bottom of a fold: wrinkles over the knuckles, two deep folds on the inner side of the joint, one at the root and one behind the tip."""
        r, P = self.r, np.asarray(P, F32)
        near = smoothstep(0.34 * r, 0.06 * r, self.shape(P))
        out = np.zeros(len(P))
        k = np.nonzero(near > 0)[0]
        if not len(k):
            return out
        P = P[k]
        w = 0.07 * noise3(P, 1.3 / r, 21)
        s, b = (P - self.j) @ self.em / r + w, (P - self.j) @ self.bm / r
        dent = lambda x, c, wd: np.exp(-((x - c) / wd) ** 2)
        back, palm = smoothstep(0.20, 0.62, b), smoothstep(0.10, -0.38, b)
        f = back * (0.66 * dent(s, 0.0, 0.105) + 0.52 * dent(s, -0.33, 0.100) + 0.52 * dent(s, 0.32, 0.100) + 0.26 * dent(s, 0.62, 0.090)) + palm * (dent(s, -0.17, 0.115) + 0.85 * dent(s, 0.20, 0.110))
        s0, b0 = (P - self.p) @ self.e1 / r + w, (P - self.p) @ self.b1 / r
        f = f + 0.38 * smoothstep(0.35, 0.75, b0) * (dent(s0, -0.16, 0.110) + dent(s0, 0.20, 0.110)) + 0.80 * smoothstep(0.0, -0.40, b0) * dent(s0, 0.12, 0.120)
        s2, b2 = (P - self.t) @ self.e2 / r + w, (P - self.t) @ self.b2 / r
        f = f + 0.65 * smoothstep(0.0, -0.35, b2) * dent(s2, -0.86, 0.105)
        out[k] = np.clip(f, 0, 1) * near[k]
        return out

    def claw(self, ln=1.0, fat=0.42, grow=0.0):
        """A blunt claw that comes out of the back of the tip and bends towards the palm (ln: its length in radii)."""
        r, a = self.r, self.tip
        at = lambda x, z: self.t + self.e2 * x * r + self.b2 * z * a * r
        X = [at(0.05, 0.46), at(0.80 * a, 0.52), at(a + 0.28 * ln, 0.42), at(a + 0.62 * ln, 0.16), at(a + 0.86 * ln, -0.16)]
        return tube(X, [(v * fat + grow) * r for v in (0.92, 1.0, 0.82, 0.52, 0.20)], 0.16 * r)


def folded(shape, digits, depth, more=None):
    """The solid with the folds of its fingers pressed in; more: further folds (a function of places, 0..1)."""
    f = shape.fn

    def folds(P):
        out = np.zeros(len(P))
        for q in digits:
            out = np.maximum(out, q.folds(P))
        return np.maximum(out, more(P)) if more else out
    return Shape(lambda P: (f(P) + depth * folds(P)).astype(F32), shape.lo, shape.hi), folds


# ---------------------------------------------------------------- the common animal

class Beast(Animal):
    """What the animals share. M: measures in head heights (heads: how many heads tall)."""
    BASE = dict(height=1.0, heads=2.15, neck=1.14, waist=0.64, crotch=0.30, sw=0.40, blend=0.26,
                shoulder=(0.285, 0.02, 0.98), elbow=(0.455, -0.03, 0.755), wrist=(0.535, -0.15, 0.545), arm=0.115, hand=0.26,
                hip=(0.190, 0.02, 0.40), knee=(0.205, -0.045, 0.25), ankle=0.13, foot_x=0.210, leg=0.150, paw=(0.155, 0.27, 0.115),
                eye=0.190, eye_x=0.200, eye_z=0.02, stretch=(1.0, 0.98, 1.12), depth=0.62, cant=5, splay=9, iris=0.62,
                mouth_z=-0.26, mouth_w=0.150, mouth_s=1.20, rise=0.045, jaw=0.17, hinge=None, shut=1.55, press=0.6, nose=None, relax=0.52, seat=0.26, pivot=-0.14,
                hairs=100000, thick=0.0031, root_dark=0.50)
    M = {}
    no_mouth = False

    def measure(self):
        m = self.m = self.BASE | self.M | {k: v for k, v in self.spec.items() if k in self.BASE}
        s = self.spec
        self.H, self.u = m["height"], m["height"] / m["heads"]
        u = self.u
        self.fat, self.female, self.grown, self.bare = 0.0, s.get("sex") in ("girl", "woman"), False, bool(s.get("bare"))
        self.hc = v3(0, 0, m["heads"] - 0.5) * u
        self.neck, self.waist, self.crotch, self.sw = (m[k] * u for k in ("neck", "waist", "crotch", "sw"))
        self.ra, self.rl, self.hs, self.ankle = (m[k] * u for k in ("arm", "leg", "hand", "ankle"))
        self.eye_r, self.eye_x, self.eye_z = m["eye"] * u, m["eye_x"] * u, self.hc[2] + m["eye_z"] * u
        self.mouth_z = self.hc[2] + m["mouth_z"] * u
        self.shoulder, self.elbow, self.wrist, self.hip, self.knee = (v3(*m[k]) * u for k in ("shoulder", "elbow", "wrist", "hip", "knee"))
        self.up_dir, self.fo_dir = unit(self.elbow - self.shoulder), unit(self.wrist - self.elbow)
        self.foot_x = m["foot_x"] * u
        self.foot = v3(self.foot_x, 0.02 * u, self.ankle)
        w, ln, h = s.get("muzzle", (0.15, 0.1, 0.1))
        self.mz, self.mr = self.hc + v3(0, -0.40, -0.18) * u, v3(w, 0.1 + 0.6 * ln, h) * u
        self.neck_r = 0.30 * u

    def bones(self):
        """Whoever sits down sinks until the hips bone is a tenth of the height above the ground: here that is where the round bottom touches it."""
        z, y = 0.10 * self.H + self.m["seat"] * self.u, self.m["pivot"] * self.u                                      # who bows turns about the front of the belly and does not dive into the ground
        w = (0, 0, max(self.waist, z + 0.1 * self.u))
        return [(n, (0, y, z), w, p) if n == "hips" else (n, w, t, p) if n == "spine" else (n, h, t, p) for n, h, t, p in super().bones()]

    # ------------------------------------------------------------ the solid
    def body_shape(self):
        u, m = self.u, self.m
        s = self.whole()
        if not self.no_mouth:
            self.lip = Lips(s, self.mouth_z, m["mouth_w"] * u, m["mouth_s"] * u, m["rise"] * u, u, long=bool(m["hinge"]))
            self.mouth = dict(c=(0.0, float(self.lip.X[0, 1]), self.mouth_z), w=m["mouth_w"] * u, s=m["mouth_s"] * u)
        n = m["nose"] or (0.0, -0.10)
        z = self.hc[2] + n[1] * u
        self.nose = v3(0, _ray(s, (0, -3 * u, z), (0, 1, 0))[1], z)
        return s

    def whole(self):
        self.head = self.head_shape()
        return self.head.join(self.trunk(), self.m["blend"] * self.u)

    def place_eyes(self):
        m, x, z = self.m, self.eye_x, self.eye_z
        self.eye_stretch = m["stretch"]
        self.eye = v3(x, self.front(x, z, self.outside) + self.eye_r * m["depth"], z)
        return self.eye

    def mouth_cut(self):
        return self.lip.cut()

    def shapes(self, V):
        out = self.lip.shapes(V, self.m["jaw"], self.m["hinge"])
        size = np.array(self.eye_stretch) * self.eye_r
        for k in (1, -1):                                                 # a smile may push the cheek against the lids but not into them
            c = self.eye * v3(k, 1, 1)
            r0 = np.linalg.norm((V - c) / size, axis=1)
            near = np.nonzero(r0 < 2.2)[0]
            for S in out.values():
                q = (S[near] - c) / size
                r = np.linalg.norm(q, axis=1)
                S[near] = (c + q * np.maximum(1.0, np.minimum(r0[near], 1.165) / np.maximum(r, 1e-6))[:, None] * size).astype(S.dtype)
        return out

    def body(self, mat, voxel=None):
        u = self.u
        solid = self.outside = self.body_shape()
        shape = solid if self.no_mouth else solid.cut(self.mouth_cut(), 0.010 * u)
        near = None
        if not self.no_mouth:                                             # finer round the mouth: close-ups show it
            x, y = self.lip.X[self.lip.t < 1.15 * self.lip.w].max(0)
            near = ((0, (self.lip.X[0, 1] + y) / 2, self.lip.z), (x + 0.02 * u, (y - self.lip.X[0, 1]) / 2 + 0.05 * u, 0.09 * u), 2.0)
        V, Q = crumbs(*polygonize(shape.cut(self.sockets(), 0.022 * u), voxel or 0.0140 * u, focus=near))
        self.lining = self.lips = np.zeros(len(V))
        if not self.no_mouth:
            inside = -self.mouth_cut()(V)
            skin = smoothstep(0.004 * u, 0.016 * u, -solid(V.astype(F32)))
            lining = smoothstep(-0.011 * u, -0.0025 * u, inside) * skin
            E = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
            for op in (np.maximum,) * 3 + (np.minimum,) * 3:              # close little gaps in the red
                new = lining.copy()
                op.at(new, E[:, 0], lining[E[:, 1]])
                op.at(new, E[:, 1], lining[E[:, 0]])
                lining = new
            rim = skin.copy()
            np.minimum.at(rim, E[:, 0], skin[E[:, 1]])
            np.minimum.at(rim, E[:, 1], skin[E[:, 0]])
            self.lining, self.lips = lining * rim, smoothstep(-0.034 * u, -0.012 * u, inside)
        self.Q, self.V_rest = Q, V
        colour, weights = self.paint(V), self.body_weights(V)
        shapes = self.body_keys(V)
        if not self.no_mouth:
            materials.mouth_inside(mat)
            shut = (shapes["press"] - V) * self.m["shut"]                 # modelled a little open, resting closed
            shapes["press"] = V + (shapes["press"] - V) * self.m["press"]
            V = (V + shut).astype(F32)
            shapes = {k: v + shut for k, v in shapes.items()}
        o = self.solid("body", V, Q, mat, weights, colour=colour, attrs=self.skin_attrs())
        if shapes:
            face.add_shapes(o, shapes)
        self.V, self.V_rest, self.body_obj = V, V, o
        if not self.no_mouth:
            self.inside_mouth()
        return o

    def body_keys(self, V):
        return {} if self.no_mouth else self.shapes(V)

    def paint(self, V):
        c = self.coat_colour(V)
        self.skin = C(self.spec["coat"])
        c = c * (1.0 if self.bare else 0.60 + 0.40 * self.naked(V)[:, None])
        lip = C(self.spec.get("lip_colour", "#4a2420"))
        return _mix(_mix(c, lip, self.lips * (0.85 if not self.bare else 0.45)), C("#6d1520"), self.lining)

    def naked(self, P):
        """Where a furry animal shows its skin (0..1): the face of a yeti."""
        return np.zeros(len(P))

    # ------------------------------------------------------------ teeth and tongue
    def sticks_out(self, P, r=0.0):
        """How far round things of the radius r stand out of the closed, even the pressed mouth (below 0: they are hidden)."""
        q = self.lip.to(P)
        s, z = self.lip.s, 0.022 * (self.m["shut"] + self.m["press"]) * self.lip.s
        P = np.asarray(P, float) - np.stack([0 * q[:, 0], 0 * q[:, 0], z * np.exp(-((q[:, 0] / (1.3 * self.lip.w)) ** 2 + ((q[:, 2] - z) / (0.10 * s)) ** 2))], -1)
        return self.outside(P.astype(F32)).astype(float) + r

    def inside_mouth(self):
        """Little rounded teeth behind the upper lip and a tongue; both go where the lips go."""
        u, L, m = self.u, self.lip, self.m
        r, w = L.r, L.w

        def keys(P, press=m["press"]):
            out = self.shapes(P.astype(F32))
            out["press"] = P + (out["press"] - P) * press
            return out
        ivory = materials.ivory("Teeth", "#fbf4e2", streaks=False, scale=0.01)
        shape = None
        for s, wd, ln in self.teeth():                                    # place along the lip (share of its half width), half width, length (below 0: a tooth of the lower jaw that shows outside)
            if ln < 0:
                continue
            for k in ((1, -1) if s else (1,)):
                if ln > 3 * wd and s < 0.35:                              # front teeth of a rodent: flat, broad and in front of the lower lip
                    p, q = L.back(np.array([[k * s * w, 0.006 * r, 0.014 * r], [k * s * w, -0.002 * r, 0.014 * r - ln * u]]))
                    t = rounded_box((p + q) / 2, v3(wd, 0.0130, 0.5 * ln) * u, 0.0125 * u, (float(np.degrees(np.arctan2(p[1] - q[1], p[2] - q[2]))), 0, 0))
                else:
                    p, q = L.back(np.array([[k * s * w, 0.030 * r, 0.012 * r], [k * s * w, 0.024 * r, 0.012 * r - ln * u]]))
                    thin = 0.75 if ln < 1.7 * wd else 0.45
                    f = np.linspace(0.35, 1, 6)[:, None]
                    back = np.clip(self.sticks_out(p + (q - p) * f, wd * u * (1 + (thin - 1) * f[:, 0])) + 0.007 * u, 0, None).max()          # a receding chin: the tooth stands further back
                    p, q = p + [0, 0.5 * back, 0], q + [0, 1.15 * back, 0]
                    t = round_cone(p, q, wd * u, wd * u * thin)
                shape = t if shape is None else shape.join(t, 0.004 * u)
        if shape is not None:
            V, Q = polygonize(shape, 0.0075 * u)
            o = self.solid("teeth", V, Q, ivory, bone="head")
            q = L.to(V)
            q[:, 2] = 0.0125 * r
            up = L.back(q)
            tooth = {k: V + (v - up) * [0.5, 0.8, 0.55] for k, v in keys(up).items()}
            if not any(ln > 3 * wd and s < 0.35 for s, wd, ln in self.teeth()):
                tooth["press"] = V + np.array([0, 0.004, 0.012]) * L.s                                             # pressed lips: the teeth make room
            face.add_shapes(o, tooth)
        y = L.X[0, 1]
        low = L.z - 0.0095 * r
        for s, wd, ln in self.teeth():
            if ln < 0:
                p, q = L.back(np.array([[s * w, 0.012 * r, -0.020 * r], [s * w * 1.03, -0.004 * r - 0.25 * wd * u, -0.012 * r - ln * u]]))
                V, Q = polygonize(both(round_cone(p, q, wd * u, wd * u * 0.32)), 0.0070 * u)
                q = L.to(V)
                q[:, 1:] = (0.0, -0.0125 * r)
                low_ = L.back(q)
                move = keys(low_)
                V = (V + (move["press"] - low_) / m["press"] * (m["shut"] - 1.05)).astype(F32)                      # it stands on the closed lip
                o = self.solid("fangs", V, Q, ivory, bone="head")
                face.add_shapes(o, {k: V + (v - low_) * 0.9 for k, v in move.items()})
        if m["hinge"] and self.LOWER:                                     # small teeth of the lower jaw, behind its lip; they turn with it
            shape = None
            for s, wd, ln in self.LOWER:
                p, q = L.back(np.array([[s * w, 0.036 * r, -0.024 * r], [s * w, 0.036 * r, -0.024 * r + ln * u]]))
                f = np.linspace(0, 1, 5)[:, None]
                for _ in range(12):                                       # hidden behind the chin, however far that goes back
                    out = float(self.sticks_out(p + (q - p) * f, wd * u).max()) + 0.012 * u
                    if out <= 0:
                        break
                    p, q = p + [0, 0.6 * out + 0.002 * u, 0], q + [0, 0.6 * out + 0.002 * u, 0]
                t = round_cone(p, q, wd * u, 0.55 * wd * u)
                shape = t if shape is None else shape.join(t, 0.003 * u)
            V, Q = polygonize(both(shape), 0.0070 * u)
            o = self.solid("teethlow", V, Q, ivory, bone="head")
            q = L.to(V)
            q[:, 1:] = (0.0, -0.0125 * r)
            low_, q2 = L.back(q), L.to(V)
            q2[:, 2] = -0.06 * L.s
            move = {k: V + (v - low_) * 0.9 for k, v in keys(low_).items()}
            for k in ("open", "wide_open"):
                move[k] = V + L.jaw(V.astype(float), q2, k, m["hinge"])[1]
            face.add_shapes(o, move)
        long = m["hinge"] is not None                                     # a long jaw has a long tongue
        yt, deep = y + (0.105 if long else 0.085) * r, (0.088 if long else 0.056) * r
        n, k, t, q = 44, 28, np.linspace(0, 1, 44)[:, None], np.linspace(0, 2 * np.pi, 28, endpoint=False)[None]
        round_ = np.sqrt(np.clip(1 - (2 * t - 1) ** 2, 0, 1)) ** 0.9 * (1 + 0.10 * (1 - t)) + 1e-3                                                                          # a little broader in front
        line = 0.30 * np.exp(-(np.cos(q) / 0.17) ** 2) * (np.sin(q) > 0) * smoothstep(0.03, 0.30, t)                                                                      # a line along its middle
        slim = 1.0
        for _ in range(24):
            a = min(0.62 * w, 0.72 * float(np.interp(yt, L.X[:, 1], L.X[:, 0]))) * slim
            if long:                                                      # nowhere wider than the jaw it lies in
                a = min(a, *[0.74 * slim * float(np.interp(yt + e * deep, L.X[:, 1], L.X[:, 0])) / np.sqrt(1 - e * e) for e in (-0.75, -0.5, -0.25)])
            V = np.stack([a * round_ * np.cos(q), yt + (2 * t - 1) * deep + 0 * q, low + (0.0115 if long else 0.0095) * r * round_ * (np.sin(q) - line)], -1).reshape(-1, 3).astype(F32)
            out = self.sticks_out(V)                                      # hidden while the mouth is shut
            if out.max() < -0.010 * u:
                break
            if abs(V[out.argmax(), 0]) > 0.45 * a:
                slim *= 0.94
            else:
                yt, deep = yt + 0.008 * u, deep - 0.003 * u
        i, j = np.meshgrid(np.arange(n - 1), np.arange(k), indexing="ij")
        Q = np.stack([i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j], -1).reshape(-1, 4).astype(np.int32)
        o = self.solid("tongue", V, Q, materials.wet("Tongue", hex_lin("#d8606a"), 0.40, bump=0.03, bump_scale=160, coat=0.25), bone="head")
        off = np.array([0, 0, 0.014 * r])
        up = {"open": 0.018, "wide_open": 0.040} if long else {}          # it rises out of its bed, the tip most of all
        rise = np.stack([0 * V[:, 0], 0 * V[:, 0], 0.55 + 0.45 * np.clip((yt - V[:, 1]) / deep, -1, 1)], -1) * u
        face.add_shapes(o, {k: V + (0.0 if k == "press" else 1.0 if k in up else 0.80) * (v + off - V) + up.get(k, 0.0) * rise for k, v in keys(V - off).items()})

    LOWER = ((0.13, 0.0135, 0.026), (0.36, 0.0135, 0.025), (0.58, 0.0150, 0.034))    # teeth of a long lower jaw: place along the lip, half width, length

    def teeth(self):
        return [(0.10, 0.026, 0.040), (0.62, 0.017, 0.055)]

    # ------------------------------------------------------------ coat
    def coat(self, tag, o, V, Q, n, length, flow, colour, density=None, lift=0.42, side=None, tip=1.16, bound=True, clumps=((60, 0.35, 1.2), (14, 0.42, 1.5)), r=None, segs=5, droop=0.10,
             sdf=None, light=0.03, under=0.22, wave=0.16, strays=0.05, curl=0.0):
        """Cover a mesh with fur. length, flow, colour, density, lift are functions of left-side places (or constants); lengths are head heights.
        under: share of short, dense undercoat between the long hairs."""
        u, m = self.u, np.array([-1 if side == "R" else 1, 1, 1], F32)
        V = (V * m).astype(F32)
        Q = Q if side != "R" else Q[:, ::-1].copy()
        T = fur.triangulate(Q)
        dens = np.ones(len(V)) if density is None else np.clip(np.asarray(density(V * m), float), 0, None)
        if dens.max() <= 0:
            return None
        n = int(n * self.spec.get("fur_density", 1.0))
        rng = self.rng
        tri, bary, P0, N0 = fur.scatter(V, T, n, dens, rng)
        L = P0 * m
        val = lambda f, s: np.broadcast_to(f(L) if callable(f) else f, s)
        ln = val(length, (n,)) * u * rng.uniform(0.74, 1.12, n) * np.where(rng.random(n) < under, 0.60, 1.0)
        fl = (val(flow, (n, 3)) * m).astype(F32)
        P = fur.grow(P0, N0, ln.astype(F32), fl, rng, segs=segs, lift=val(lift, (n,)), droop=val(droop, (n,)), sdf=sdf, wave=wave, wave_scale=5.0 / u, frizz=0.07, clumps=clumps, strays=strays, curl=curl)
        c = np.asarray(val(colour, (n, 3)), F32) * rng.uniform(0.90, 1.08, (n, 1)).astype(F32)
        h = fur.curves_object(f"{self.name}_{tag}_fur{'.' + side if side else ''}", P, self.coll, self.fur_mat, (r or self.m["thick"]) * u, 0.15, np.clip(c, 0, 0.95), np.clip(c * tip + light, 0, 0.95))
        if bound:                                                         # Blender leaves out faces that name a corner twice (the lids of a swept tube): then the hairs would hang on the wrong ones
            assert len(o.data.polygons) >= len(Q), f"{tag}: hair on faces that the mesh does not have"
            fur.bind(h, o, fur.atlas_uv(o, Q)[:len(Q)], tri, bary)
        else:
            h.parent = o
        self.hairs.append(h)
        return h

    # how long the coat is, which way it lies, where it is missing (all in head heights, changed by the species)
    GROOM = dict(body=0.135, back=0.175, belly=0.125, face=0.052, muzzle=0.020, crown=0.085, cheek=0.085, chest=0.060, cheek_at=(0.40, -0.10, -0.19), cheek_r=0.17, chest_at=(0.0, -0.30, 0.98), chest_r=(0.24, 0.22, 0.20))
    G = {}

    def faceward(self, P):
        u, hc = self.u, self.hc
        return smoothstep(-0.02 * u, -0.34 * u, P[:, 1]) * smoothstep(hc[2] - 0.52 * u, hc[2] - 0.34 * u, P[:, 2])

    def fur_length(self, P):
        u, hc, g = self.u, self.hc, self.GROOM | self.G
        x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
        blob = lambda c, r: np.exp(-((((np.stack([x, y, z], -1) - np.asarray(c)) / np.asarray(r)) ** 2).sum(-1)))
        ln = g["body"] + (g["back"] - g["body"]) * smoothstep(-0.05 * u, 0.35 * u, y) + (g["belly"] - g["body"]) * smoothstep(-0.10 * u, -0.30 * u, y)
        f = self.faceward(P)
        ln = ln * (1 - f) + g["face"] * f
        ln = ln + (g["crown"] - g["face"]) * smoothstep(hc[2] + 0.26 * u, hc[2] + 0.44 * u, z) * f
        ln = ln + g["cheek"] * blob(hc + v3(*g["cheek_at"]) * u, g["cheek_r"] * u) + g["chest"] * blob(v3(*g["chest_at"]) * u, v3(*g["chest_r"]) * u)
        if not self.no_mouth:
            q = self.lip.to(P)
            near = np.sqrt((q[:, 0] / (1.9 * self.lip.w)) ** 2 + (q[:, 2] / (0.15 * u)) ** 2 + (np.clip(q[:, 1], 0, None) / (0.16 * u)) ** 2)
            k = smoothstep(1.25, 0.45, near)
            ln = ln * (1 - k) + g["muzzle"] * k
            ln = ln * (1 - 0.6 * np.exp(-((P - self.nose) ** 2).sum(-1) / (0.10 * u) ** 2))
        if any(w["kind"] == "scarf" for w in self.outfit["wear"]):
            ln = ln * (1 - 0.72 * np.exp(-((z - self.neck - 0.02 * u + 0.30 * y) / (0.085 * u)) ** 4))
            ln = ln * (1 - 0.68 * np.exp(-((P[:, 0] - 0.13 * u) / (0.125 * u)) ** 4 - ((z - self.neck + 0.37 * u) / (0.27 * u)) ** 6) * (y < 0))         # below its loose ends too
        e = np.sqrt(((x - self.eye[0]) / self.eye_stretch[0]) ** 2 + ((z - self.eye[2]) / self.eye_stretch[2]) ** 2) / self.eye_r
        return np.where((y < -0.08 * u), ln * (0.36 + 0.64 * smoothstep(1.02, 1.85, e)), ln).astype(F32)

    def fur_lift(self, P):
        return (0.48 - 0.21 * self.faceward(P)).astype(F32)

    def fur_flow(self, P):
        u, hc = self.u, self.hc
        y, z = P[:, 1], P[:, 2]
        f = (smoothstep(0.18 * u, -0.40 * u, y) * smoothstep(hc[2] - 0.56 * u, hc[2] - 0.30 * u, z))[:, None]
        away = unit(P - (self.nose + v3(0, -0.05 * u, 0)))
        down = np.stack([P[:, 0] * 0.5 / u, np.full(len(P), 0.45), np.full(len(P), -1.0)], -1)
        top = smoothstep(hc[2] + 0.20 * u, hc[2] + 0.44 * u, z)[:, None]
        down = down * (1 - top) + v3(0, 1.0, 0.15) * top
        fl = away * f + unit(down) * (1 - f)
        q = P - self.eye * np.stack([np.where(P[:, 0] < 0, -1.0, 1.0), np.ones(len(P)), np.ones(len(P))], -1)
        near = np.exp(-(np.linalg.norm(q, axis=1) / (1.40 * self.eye_r)) ** 4)[:, None] * (y < 0)[:, None]
        return (fl * (1 - near) + unit(q) * near).astype(F32)

    def fur_density(self, P):
        u = self.u
        x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
        d = np.where((y < -0.20 * u) & (z > self.hc[2] - 0.5 * u), 1.45, 1.0)
        q = (np.stack([x, y, z], -1) - self.eye) / np.array(self.eye_stretch)
        d[np.linalg.norm(q, axis=1) < self.eye_r * 1.12] = 0
        if not self.no_mouth:
            d[np.linalg.norm((P - self.nose) / [1.30, 1.0, 1.05], axis=1) < 0.062 * u] = 0
            d[self.lining_at(P) > 0.05] = 0
            for s, wd, ln in self.teeth():                                # no hair in front of teeth that show
                if ln > 3 * wd and s < 0.35:
                    q = self.lip.to(P)
                    d[(np.abs(q[:, 0]) < 2.5 * wd * u) & (q[:, 2] < 0.01 * u) & (q[:, 2] > -(ln + 0.02) * u) & (q[:, 1] < 0.05 * u)] = 0
        d = d * np.where(z < 0.10 * u, 0.4, 1.0) * (1 - self.naked(P))
        d[self.covered(P)] = 0
        return d

    def lining_at(self, P):
        """Where the lips meet and inside the mouth nothing grows."""
        q, L, u = self.lip.to(P), self.lip, self.u
        out = (np.abs(q[:, 0]) < 1.03 * L.w) * smoothstep(0.024 * u, 0.012 * u, np.abs(q[:, 2])) * (q[:, 1] < 0.5 * u)
        k = np.where(np.linalg.norm(P - np.array(self.mouth["c"]), axis=1) < 0.45 * u)[0]
        v = np.where(np.linalg.norm(self.V_rest - np.array(self.mouth["c"]), axis=1) < 0.48 * u)[0]
        for part in np.array_split(k, len(k) // 400 + 1):
            if len(part) and len(v):
                d = ((P[part, None, :] - self.V_rest[None, v, :]) ** 2).sum(2)
                out[part] = np.maximum(out[part], self.lining[v[d.argmin(1)]] > 0.4)
        return out

    def body_coat(self):
        self.coat("body", self.body_obj, self.V_rest, self.Q, self.m["hairs"], self.fur_length, self.fur_flow, self.coat_colour, self.fur_density, lift=self.fur_lift, segs=6, sdf=self.outside)

    # ------------------------------------------------------------ paws
    def fingers(self):
        """Three short, thick fingers and a thumb (the outer finger shares the bones of the middle one)."""
        d, W, hs = self.fo_dir, self.wrist, self.hs
        n = unit(v3(-1, -0.15, 0.0) - d * (v3(-1, -0.15, 0.0) @ d))
        a = unit(np.cross(n, d))
        a = -a if a[1] > 0 else a
        self.palm, self.across = n, a
        bend = lambda q: unit(d * np.cos(np.radians(q)) + n * np.sin(np.radians(q)))
        kn = W + d * hs * 0.46
        return [("th", W + d * hs * 0.20 + a * hs * 0.20 + n * hs * 0.05, unit(a * 0.85 + d * 0.50 + n * 0.30), unit(a * 0.45 + d * 0.85 + n * 0.25), hs * 0.34),
                ("ix", kn + a * hs * 0.20, unit(bend(10) + a * 0.22), unit(bend(26) + a * 0.12), hs * 0.40),
                ("fg", kn, bend(12), bend(30), hs * 0.43)]

    def finger_shapes(self, r=0.125):
        out, hs = [], self.hs
        for tag, b, d1, d2, ln in self.fingers():
            for p, l, e1, e2 in ([(b, ln, d1, d2)] if tag != "fg" else [(b, ln, d1, d2), (b - self.across * hs * 0.21 - self.fo_dir * hs * 0.03, ln * 0.90, unit(d1 - self.across * 0.22), unit(d2 - self.across * 0.12))]):
                j = p + e1 * l * 0.52
                t = j + e2 * l * 0.48
                out.append((tag, p, j, t, round_cone(p - e1 * hs * 0.10, j, hs * r, hs * r).join(round_cone(j, t, hs * r, hs * r * 0.92), 0.01 * hs)))
        return out

    def hand_shape(self):
        d, W, hs = self.fo_dir, self.wrist, self.hs
        parts = self.finger_shapes()
        R = np.stack([self.across, d, self.palm], 1).astype(F32)
        s = ellipsoid(W + d * hs * 0.27, v3(0.30, 0.31, 0.21) * hs, R).join(round_cone(W - d * hs * 0.15, W + d * hs * 0.10, self.ra * 0.66, hs * 0.20), 0.08 * hs)
        for *_, f in parts:
            s = s.join(f, 0.05 * hs)
        return s

    def arm_shape(self):
        S, E, W, r, u = self.shoulder, self.elbow, self.wrist, self.ra, self.u
        return round_cone(S - self.up_dir * 0.04 * u, E, r * 1.12, r * 0.92).join(round_cone(E, W, r * 0.92, r * 0.70), 0.03 * u)

    def leg_shape(self, grow=0.0, a=0.0):
        T, K, A, r = self.hip, self.knee, self.foot, self.rl
        return round_cone(T, K, r, r * 0.86).join(round_cone(K, A - v3(0, 0, 0.02 * self.u), r * 0.86, r * 0.72), 0.03 * self.u)

    def foot_shape(self):
        u, fx, (w, ln, h) = self.u, self.foot_x, self.m["paw"]
        s = ellipsoid((fx + 0.01 * u, -0.40 * ln * u, h * 0.50 * u), v3(w * 0.86, ln * 0.72, h * 0.58) * u, (0, 0, 6)).join(round_cone(self.foot, (fx, 0.0, 0.5 * h * u), self.rl * 0.70, self.rl * 0.72), 0.08 * u)
        for a in (-1, 0, 1):
            s = s.join(ellipsoid((fx + (0.02 + a * w * 0.60) * u, (-0.98 + 0.12 * abs(a)) * ln * u, 0.44 * h * u), v3(w * 0.37, ln * 0.27, h * 0.44) * u), 0.030 * u)
        return keep_below(s, (0, 0, 0), (0, 0, -1), 0.02 * u)

    def paw_colour(self, P, t, leg=False):
        return self.limb_colour(P, t, leg)

    def limbs(self, mat):
        self.arms(mat)
        self.legs(mat)
        self.feet(mat)
        self.claws()

    PADS = 1.0                                                            # 0: the hands are pieces of their own

    def along_arm(self, P):
        """0 shoulder .. 0.5 elbow .. 1 wrist and further on."""
        S, E, W = self.shoulder, self.elbow, self.wrist
        return np.where((P - E) @ self.fo_dir < 0, 0.5 * _al(P, S, E), 0.5 + 0.5 * _al(P, E, W))

    def arm_solid(self):
        return self.arm_shape().join(self.hand_shape(), 0.04 * self.u)

    def arms(self, mat):
        S, W, t = self.shoulder, self.wrist, self.along_arm
        V, Q = polygonize(self.arm_solid(), 0.0155 * self.u)
        w = self.arm_weights(V)
        g = self.GROOM | self.G
        a0, a1 = g.get("arm", (0.120, 0.038)), g.get("paw", 0.026)
        palm = lambda P: smoothstep(0.10, 0.45, (P - W - self.fo_dir * self.hs * 0.35) @ self.palm / self.hs) * (t(P) > 1.0) * self.PADS
        pad, dim, paw = C(self.spec.get("pad", "#4a3034")), 1.0 if self.bare else 0.60, C(self.spec["coat"])
        more = self.skin_attrs()
        for side in "LR":
            o = self.solid("arm", V, Q, mat, w, colour=_mix(_mix(self.limb_colour(V, t(V)) * dim, paw, self.paw_bare(V, t(V))), pad, palm(V)), side=side, attrs=more)
            if self.bare:
                continue
            ln = lambda P: a0[0] + (a0[1] - a0[0]) * smoothstep(0.15, 1.0, t(P)) + (a1 - a0[1]) * smoothstep(1.0, 1.12, t(P))
            self.coat("arm", o, V, Q, g.get("arm_hairs", 10500), ln, unit(W - S), lambda P: self.limb_colour(P, t(P)), lambda P: (1 - 0.92 * palm(P)) * np.where(t(P) > 1.12, 0.8, 1.0) * (1 - self.paw_bare(P, t(P))), lift=0.34, side=side)

    def legs(self, mat):
        u, g, dim, more = self.u, self.GROOM | self.G, 1.0 if self.bare else 0.60, self.skin_attrs()
        V, Q = polygonize(keep_below(self.leg_shape(), self.hip + v3(0, 0, 0.05 * u), (0, 0, 1)), 0.0185 * u)
        tl = lambda P: _al(P, self.hip, self.foot)
        for side in "LR":
            o = self.solid("leg", V, Q, mat, self.leg_weights(V), colour=self.limb_colour(V, tl(V), True) * dim, side=side, attrs=more)
            if self.bare:
                continue
            self.coat("leg", o, V, Q, g.get("leg_hairs", 5500), g.get("leg", 0.10), v3(0.1, 0.1, -1), lambda P: self.limb_colour(P, tl(P), True), lift=0.36, side=side)

    def feet(self, mat):
        u, g, dim, more = self.u, self.GROOM | self.G, 1.0 if self.bare else 0.60, self.skin_attrs()
        pad, paw = C(self.spec.get("pad", "#4a3034")), C(self.spec["coat"])
        V, Q = polygonize(self.foot_shape(), 0.0150 * u)
        sole = lambda P: smoothstep(0.045 * u, 0.012 * u, P[:, 2])
        one = lambda P: np.full(len(P), 1.05)
        for side in "LR":
            o = self.solid("foot", V, Q, mat, bone="foot.*", colour=_mix(_mix(self.limb_colour(V, one(V), True) * dim, paw, self.paw_bare(V, one(V), True)), pad, sole(V)), side=side, attrs=more)
            if self.bare:
                continue
            self.coat("foot", o, V, Q, g.get("foot_hairs", 6500), lambda P: g.get("foot", 0.050) * (1 + 0.7 * smoothstep(-0.18 * u, 0.02 * u, P[:, 1])), v3(0, -1.0, -0.5), lambda P: self.limb_colour(P, one(P), True), lambda P: (1 - sole(P)) * (1 - self.paw_bare(P, one(P), True)), lift=0.34, side=side, bound=False)

    def paw_bare(self, P, t, leg=False):
        """Where hands and feet show their skin (0..1)."""
        return np.zeros(len(P))

    def skin_attrs(self):
        return {}

    def horns_ringed(self, at, r0, r1, dark, light, rings):
        """A pair of horns with growth rings along the points at (from the middle of the head, in head heights), dark at the root."""
        from .wardrobe import spline
        n, m, t = 110, 28, np.linspace(0, 1, 110)
        X = spline(np.array([self.hc + v3(*p) * self.u for p in at]), n)
        wave = (0.5 + 0.5 * np.cos(2 * np.pi * rings * t ** 0.85)) * smoothstep(0.96, 0.80, t)
        r = (r0 + (r1 - r0) * t ** 0.9) * self.u * (1 + 0.13 * wave) * np.sqrt(np.clip((1.012 - t) / 0.05, 0.02, 1))
        V, Q = core.sweep(X, r, m)
        Q = np.concatenate([Q[0], np.concatenate([Q[1], Q[1][:, 2:]], 1)]).astype(np.int32)
        k = np.concatenate([np.repeat(np.stack([t, wave], -1), m, 0), [[0, 0], [1, 0]]])
        c = _mix(np.tile(C(dark), (len(V), 1)), C(light), smoothstep(0.0, 0.55, k[:, 0])) * (0.70 + 0.30 * k[:, 1:])
        for side in "LR":
            self.solid("horn", V, Q, keratin("Horn", 0.42, 0.15, 70, 0.30, u=self.u), bone="head", colour=c, side=side)
        self.top = max(getattr(self, "top", 0), float(V[:, 2].max()) + 0.03 * self.u)

    # ------------------------------------------------------------ ears
    EAR = None                                                            # at, ax: place and direction; ln, w, t: length, half width, half thickness; turn: how far the opening looks aside; cup: how much the edges bend forward

    def ear_bones(self):
        e = self.EAR
        if not e:
            return []
        self.ear_at, self.ear_ax = self.hc + v3(*e["at"]) * self.u, unit(v3(*e["ax"]))
        tip = self.ear_at + self.ear_ax * e["ln"] * self.u
        return [(f"ear.{s}", self.ear_at * [k, 1, 1], tip * [k, 1, 1], "head") for s, k in (("L", 1), ("R", -1))]

    def ears(self, mat):
        """Two leaves with a hollow side: long hair at the edges inside, short dense hair outside, a dark tip if there is one."""
        e = self.EAR
        if not e:
            return
        u, a, ax = self.u, self.ear_at, self.ear_ax
        L, W, T, cup = e["ln"] * u, e["w"] * u, e.get("t", 0.040) * u, e.get("cup", 0.55)
        q = np.radians(e.get("turn", 24))
        front = v3(np.sin(q), -np.cos(q), e.get("up", 0.0))
        front = unit(front - ax * (front @ ax))
        side_ = unit(np.cross(front, ax))
        wide = {"pointed": [0.60, 0.80, 0.97, 1.0, 0.90, 0.70, 0.45, 0.25, 0.04], "round": [0.55, 0.78, 0.97, 1.0, 0.97, 0.85, 0.62, 0.42, 0.06]}[e.get("kind", "pointed")]
        tt = np.linspace(-0.15, 1.0, 80)
        hh = np.convolve(np.pad(np.interp(tt, [-0.15, 0.0, 0.18, 0.36, 0.58, 0.76, 0.90, 0.96, 1.0], wide), 4, "edge"), np.ones(9) / 9, "valid")

        def place(P):
            q = P - a
            x, t = q @ side_, (q @ ax) / L
            w = np.maximum(np.interp(t, tt, hh) * W, 0.004 * u)
            return x / w, q @ front - cup * x * x / W, t, w

        def fn(P):
            x, y, t, w = place(P)
            th = T * (0.45 + 0.55 * w / W)
            d = (np.sqrt(x * x + (y / th) ** 2) - 1) * np.minimum(w, th)
            return (0.75 * np.maximum(d, np.maximum((t - 1) * L, (-0.14 - t) * L))).astype(F32)
        r = max(L, W) * 1.25
        V, Q = polygonize(Shape(fn, a - r, a + ax * L + r), 0.0125 * u)

        def inside(P):
            x, y, t, w = place(P)
            return smoothstep(0.0, 0.40 * T, y) * smoothstep(1.0, 0.78, np.abs(x)) * smoothstep(1.0, 0.90, t)
        pink, hair, coat = C(e.get("inner", "#d58d80")), C(e.get("hair", self.spec["light"])), C(e.get("back", self.spec["coat"]))
        tipc, t0 = C(e["tip"][0]) if e.get("tip") else coat, e["tip"][1] if e.get("tip") else 2.0
        out = lambda P: np.tile(coat, (len(P), 1)) * (1 - smoothstep(t0 - 0.10, t0 + 0.10, place(P)[2]))[:, None] + tipc * smoothstep(t0 - 0.10, t0 + 0.10, place(P)[2])[:, None]
        n, ln = e.get("hairs", 4200), e.get("fur", 0.050)
        for side in "LR":
            o = self.solid("ear", V, Q, mat, bone="ear.*", colour=_mix(out(V) * 0.6, pink, inside(V)), side=side)
            self.coat("ear", o, V, Q, n, lambda P: ln * (1 + 0.9 * smoothstep(0.35, -0.05, place(P)[2])), ax + front * -0.15, out, lambda P: 1 - inside(P), lift=0.30, side=side, bound=False, clumps=((24, 0.4, 1.3), (8, 0.4, 1.5)))
            self.coat("earin", o, V, Q, int(n * 0.42), lambda P: e.get("long", 0.115) * (1.15 - 0.75 * np.clip(place(P)[2], 0, 1)), lambda P: ax * 0.9 - side_ * np.clip(place(P)[0], -1, 1)[:, None] * 0.55 + front * 0.2, hair,
                      lambda P: inside(P) * (0.25 + 0.75 * smoothstep(0.25, 0.85, np.abs(place(P)[0]))) * smoothstep(0.95, 0.45, place(P)[2]), lift=0.42, side=side, bound=False, clumps=((30, 0.5, 1.2), (9, 0.4, 1.5)), r=0.0025)
            if e.get("tuft"):
                k = place(V)[2]
                self.coat("eartuft", o, V, Q, 420, e["tuft"], ax * 1.0 + v3(0.12, 0.10, 0.1), out, lambda P: smoothstep(0.86, 0.96, place(P)[2]), lift=0.55, side=side, bound=False, clumps=((420, 0.55, 0.8), (40, 0.4, 1.2)), droop=0.15, r=0.0034, segs=7)
        self.top = max(getattr(self, "top", 0), float((a + ax * L)[2]) + max(0.03, 0.92 * e.get("tuft", 0)) * u)                          # with the tufts, or pictures cut them off

    # ------------------------------------------------------------ nose, the line below it, whiskers
    NOSE = None                                                           # w, h, d: half sizes; colour; tri: how pointed it is below; holes
    CLEFT = True
    WHISKERS = None                                                       # colour, length, place on the pad (x, y, z from the middle of the head)

    def details(self, mat):
        self.nose_mesh()
        self.whiskers()

    def nose_mesh(self):
        N, u, n = self.NOSE, self.u, self.nose
        if not N:
            return
        w, h, d, tri = N["w"] * u, N["h"] * u, N["d"] * u, N.get("tri", 0.6)
        at = lambda x, y, z: n + v3(x * w, y * d, z * h)
        s = ellipsoid(at(0, -0.15, 0.22), v3(w, d, 0.78 * h), (N.get("tilt", 14), 0, 0)).join(ellipsoid(at(0, 0.05, -0.50), v3((1 - 0.75 * tri) * w, 0.80 * d, 0.55 * h)), 0.55 * h)
        if N.get("holes", True):
            hole = both(ellipsoid(at(0.52, -0.80, -0.06), v3(0.20 * w, 0.42 * d, 0.24 * h), (0, 24, 28)))
            s = s.cut(hole, 0.12 * h)
            self.mesh("nostrils", both(ellipsoid(at(0.52, -0.52, -0.06), v3(0.19 * w, 0.30 * d, 0.22 * h), (0, 24, 28))), 0.0052 * u, materials.plain("Nostril", (0.020, 0.008, 0.008), 0.6), bone="head")
        self.mesh("nose", s, 0.0068 * u, materials.wet(f"{self.name}_nose", C(N["colour"]), 0.24, bump=0.16, bump_scale=62 / u * 0.45), bone="head")
        if self.CLEFT and not self.no_mouth:                              # the line from the nose to the lip goes along with the mouth
            Z = np.linspace(float(at(0, 0, -0.80)[2]), self.lip.z + 0.014 * u, 14)
            X = np.array([[0, _ray(self.outside, (0, -3 * u, z), (0, 1, 0))[1] - 0.0005 * u, z] for z in Z])
            V, Q = core.sweep(X, np.interp(np.linspace(0, 1, 14), [0, 0.8, 1], [0.0044, 0.0056, 0.0030]) * u, 10)
            o = self.solid("cleft", V, np.concatenate([Q[0], np.concatenate([Q[1], Q[1][:, 2:]], 1)]).astype(np.int32), materials.plain("Cleft", np.clip(C(self.spec.get("lip_colour", "#4a2420")) * 0.8, 0, 1), 0.5), bone="head")
            face.add_shapes(o, self.shapes(V))

    def whiskers(self):
        w, u = self.WHISKERS, self.u
        if not w:
            return
        VV, QQ, c = [], [], 0
        x, y, z = w["at"]
        for k in (1, -1):
            for i, (dy, dz, a, ln) in enumerate(((0.0, 0.020, 14, 1.0), (0.030, 0.002, 2, 1.08), (0.010, -0.022, -10, 0.92), (0.055, -0.014, -4, 0.80))):
                p = self.hc + v3(k * (x + 0.35 * dy), y + dy, z + dz) * u
                d = unit(v3(k * 1.0, -0.22 + 6 * dy, np.tan(np.radians(a))))
                t = np.linspace(0, 1, 12)[:, None]
                V, Q = core.sweep(p + d * t * w.get("ln", 0.36) * ln * u + v3(0, 0.07, -0.085) * u * t ** 2, 0.0036 * u * (1 - 0.92 * t[:, 0]), 6)
                VV.append(V)
                QQ.append(Q[0] + c)
                c += len(V)
        self.solid("whiskers", np.concatenate(VV), np.concatenate(QQ).astype(np.int32), materials.plain(f"{self.name}_whiskers", C(w.get("colour", "#efe9df")), 0.4), bone="head")

    # ------------------------------------------------------------ tail
    TAIL = None                                                           # at: places of the bones; r: radius along it; fur: length of the hair along it; hairs, lift, droop

    def tail_points(self):
        return None if self.TAIL is None else np.array(self.TAIL["at"], float) * self.u

    def tail_colour(self, P, t):
        return np.tile(C(self.spec["coat"]), (len(P), 1))

    def tail(self, mat):
        from .wardrobe import spline
        T, P, u = self.TAIL, self.tail_points(), self.u
        if P is None:
            return
        n, m = 72, max(len(P) - 1, 1)
        X, t = spline(P, n), np.linspace(0, 1, n)
        r = np.interp(t, *zip(*T["r"])) * u
        r[-3:] *= (0.90, 0.64, 0.04)                                      # a round end; the lids of a sweep do not survive in Blender
        V, Q = core.sweep(X, r, 22)
        Q = np.concatenate([Q[0], np.concatenate([Q[1], Q[1][:, 2:]], 1)]).astype(np.int32)
        tv = np.concatenate([np.repeat(t, 22), [0, 1]])
        names = ["tail"] + [f"tail{i + 1}" for i in range(1, m)]
        x, W = np.clip(tv * m, 0, m - 1e-6), {}
        for i, b in enumerate(names):
            W[b] = (smoothstep(i - 0.35, i + 0.35, x) if i else np.ones(len(x))) - (smoothstep(i + 0.65, i + 1.35, x) if i < m - 1 else 0)
        D = unit(np.gradient(X, axis=0))
        X32 = X.astype(F32)

        def where(P):
            return np.concatenate([((q[:, None] - X32[None]) ** 2).sum(-1).argmin(1) for q in np.array_split(P.astype(F32), len(P) // 4000 + 1)])
        o = self.tail_obj = self.solid("tail", V, Q, mat, W, colour=self.tail_colour(V, tv) * (1.0 if self.bare else 0.6), attrs=self.skin_attrs())
        if self.bare:
            return
        L = np.array(T["fur"], float).T
        self.coat("tail", o, V, Q[:(n - 1) * 22], T.get("hairs", 22000), lambda P: np.interp(t[where(P)], *L), lambda P: D[where(P)] + v3(0, 0, -T.get("fall", 0.10)), lambda P: self.tail_colour(P, t[where(P)]),
                  lambda P: np.interp(t[where(P)], [0, 0.012, 0.08, 1], [0, 0.4, 1, 1]), lift=T.get("lift", 0.42), segs=6, droop=T.get("droop", 0.06), clumps=((55, 0.35, 1.2), (13, 0.42, 1.5)), under=0.26)

    # ------------------------------------------------------------ a knitted scarf that lies on the coat
    def scarf(self, w):
        u, solid, n = self.u, self.outside, 96
        a = np.linspace(-np.pi, np.pi, n)
        cy = 0.01 * u

        def ring(z0, off, high, thick, lean, seed):
            Z = lambda ang: z0 - lean * np.cos(ang) * 0.30 * u + 0.012 * u * np.sin(2 * ang + seed)
            R = []
            for q in a:                                                   # as wide as the neck is there
                d = v3(np.sin(q), -np.cos(q), 0)
                h = _ray(solid, v3(0, cy, float(Z(q))) + d * 1.2 * u, -d)
                R.append(np.hypot(h[0], h[1] - cy))
            R = np.array(R[:-1])
            k = np.hanning(17) / np.hanning(17).sum()
            R = np.stack([np.convolve(np.concatenate([R[-8:], R, R[:8]]), k, "valid")]).ravel()
            R = np.append(R, R[0]) + off * u

            def fn(P):
                ang, rad = np.arctan2(P[:, 0], -(P[:, 1] - cy)), np.hypot(P[:, 0], P[:, 1] - cy)
                h = (P[:, 2] - Z(ang)) / (0.5 * high * u)
                q = rad - np.interp(ang, a, R) - 0.016 * u * np.sin(2.2 * h + 1.5 * np.sin(ang * 2 + seed)) - 0.020 * u * (1 - h * h) - 0.006 * u * np.sin(9 * ang + 3 * h + seed)
                e = np.maximum(np.stack([np.abs(q) - (0.5 * thick - 0.014) * u, np.abs(P[:, 2] - Z(ang)) - (0.5 * high - 0.014) * u], -1), 0)
                return (0.72 * (np.hypot(e[:, 0], e[:, 1]) - 0.014 * u)).astype(F32)
            top = float(R.max()) + 0.10 * u
            return Shape(fn, (-top, cy - top, z0 - 0.35 * u), (top, cy + top, z0 + 0.35 * u))
        s = ring(self.neck - 0.050 * u, 0.066, 0.185, 0.060, 0.32, 0.4).join(ring(self.neck + 0.060 * u, 0.052, 0.145, 0.052, 0.20, 2.1), 0.012 * u)
        xk, zk = 0.105 * u, self.neck - 0.135 * u
        yk = self.front(xk, zk, solid) - 0.115 * u
        s = s.join(ellipsoid((xk, yk, zk), v3(0.070, 0.048, 0.066) * u, (0, 20, 0)), 0.022 * u)
        for dx, z1, wide in ((-0.035, 0.47, 0.066), (0.095, 0.36, 0.060)):   # two loose ends that follow the chest
            zz = np.linspace(zk + 0.01 * u, zk - z1 * u, 14)
            xx = xk + dx * u * np.linspace(0, 1, 14) ** 0.8
            yy = np.minimum(np.array([self.front(x, z, solid) for x, z in zip(xx, zz)]) - 0.128 * u, yk + 0.05 * u) + 0.010 * u * np.sin(np.linspace(0, 7, 14) + dx * 30)
            yy = np.convolve(np.pad(yy, 2, "edge"), np.ones(5) / 5, "valid")

            def end(P, zz=zz[::-1], xx=xx[::-1], yy=yy[::-1], wide=wide):
                x, y = np.interp(P[:, 2], zz, xx), np.interp(P[:, 2], zz, yy)
                e = np.maximum(np.stack([np.abs(P[:, 0] - x) - (wide - 0.012) * u, np.abs(P[:, 1] - y - 0.012 * u * np.sin((P[:, 0] - x) * 32 / u)) - 0.004 * u, zz[0] - P[:, 2], P[:, 2] - zz[-1]], -1), 0)
                return (0.8 * (np.sqrt((e ** 2).sum(-1)) - 0.012 * u)).astype(F32)
            s = s.join(Shape(end, (xx.min() - 0.1 * u, yy.min() - 0.05 * u, zz[-1] - 0.03 * u), (xx.max() + 0.1 * u, yy.max() + 0.05 * u, zz[0] + 0.03 * u)), 0.016 * u)
            for i in np.linspace(-0.82, 0.82, 7):                         # fringe
                p = v3(xx[-1] + i * wide * u, yy[-1], zz[-1] + 0.006 * u)
                s = s.join(round_cone(p, p + v3(0.010 * np.sin(9 * i + dx), -0.006, -0.066) * u, 0.0085 * u, 0.0060 * u), 0.004 * u)
        V, Q = polygonize(s, 0.0105 * u)
        ang = np.arctan2(V[:, 0], -(V[:, 1] - cy))
        hang = smoothstep(zk - 0.03 * u, zk - 0.09 * u, V[:, 2])
        along, across = ang * 0.40 * (1 - hang) + V[:, 2] / u * hang, V[:, 2] / u * (1 - hang) + V[:, 0] / u * hang
        c = C(w.get("colour", "#c8322c"))
        o = self.solid("scarf", V, Q, knit(f"{self.name}_scarf"), {"spine": np.ones(len(V))}, colour=c, attrs=dict(along=lambda _: along.astype(F32), across=lambda _: across.astype(F32)))
        flow = self.rng.normal(0, 1, (len(V), 3))
        self.coat("scarf", o, V, Q, 9000, 0.017, lambda P: self.rng.normal(0, 1, (len(P), 3)), c, lift=0.55, clumps=((5, 0.2, 1.2),), r=0.0016, segs=3, under=0.5)

    BROWS = {}
    CLAWS = None                                                          # (colour, length on the feet, length on the hands)

    def claws(self):
        if not self.CLAWS:
            return
        c, lf, lh, fat = (*self.CLAWS, 1.0)[:4]                           # fat: 1 for a paw, more for hooks
        u, (w, ln, h) = self.u, self.m["paw"]
        m = keratin("Claws", 0.30, 0.15, 90, 0.15, u=u)
        if lf:
            s = join([round_cone((self.foot_x + (0.02 + a * w * 0.60) * u, (-1.17 + 0.12 * abs(a)) * ln * u, 0.50 * h * u), (self.foot_x + (0.02 + a * w * 0.66) * u, (-1.17 + 0.12 * abs(a)) * ln * u - lf * u, 0.22 * h * u), 0.022 * fat * u, 0.007 * fat * u) for a in (-1, 0, 1)])
            V, Q = polygonize(s, 0.007 * u)
            for side in "LR":
                self.solid("claw", V, Q, m, bone="foot.*", colour=C(c), side=side)
        if lh:
            parts = self.finger_shapes()
            s = None
            for q in parts:                                               # bent towards the palm
                d = unit(q[3] - q[2])
                X = [q[3] - d * 0.02 * self.hs, q[3] + unit(d + 0.20 * self.palm) * (0.06 * self.hs + 0.55 * lh * u), q[3] + unit(d + 0.55 * self.palm) * (0.12 * self.hs + lh * u)]
                t = tube(X, [0.055 * fat * self.hs, 0.044 * fat * self.hs, 0.016 * fat * self.hs], 0.01 * self.hs)
                s = t if s is None else s.join(t)
            V, Q = polygonize(s, 0.0065 * u)
            for side in "LR":
                self.solid("nail", V, Q, m, self.claw_weights(V), colour=C(c), side=side)

    def claw_weights(self, V):
        """A claw is hard: it goes with the last joint of its finger and does not bend."""
        parts = self.finger_shapes()
        D = np.stack([np.min([np.linalg.norm(V - (q[3] + unit(q[3] - q[2]) * k * self.hs), axis=1) for k in (0.0, 0.15, 0.30)], 0) for q in parts], 1).argmin(1)
        out = {}
        for i, q in enumerate(parts):
            out[f"{q[0]}2.*"] = out.get(f"{q[0]}2.*", 0) + (D == i).astype(float)
        return out

    # ------------------------------------------------------------ eyes
    def lid_colour(self):
        return self.coat_colour(np.array([[self.eye[0], self.eye[1] - self.eye_r, self.eye[2] + 1.15 * self.eye_r]], F32))[0]

    def lids(self, mat):
        s, m = self.spec, self.m
        c = C(s.get("eyes", "#40220f"))
        inner = s.get("eyes_inner") or "#" + "".join(f"{int(255 * min(1, v)):02x}" for v in (np.clip(c * 2.4 + 0.012, 0, 1) ** (1 / 2.2)))
        em = materials.eye(f"{self.name}_eye", s.get("eyes", "#40220f"), inner, m["iris"])
        lid = np.asarray(C(s["lid"]) if s.get("lid") else self.lid_colour(), F32)
        rim = C(s["rim"]) if s.get("rim") else np.clip(lid * 0.36, 0, 1)
        n = 0 if self.bare or s.get("bare_lids") else 4000
        face.build_eyes(self.name, self.coll, self.arm, "head", self.eye, self.eye_r, self.eye_stretch, (em, materials.cornea(), mat), lid if n else lid / 0.55, self.fur_mat, 0.0024 * self.u, 0.045 * self.u,
                        self.rng, cant=m["cant"], splay=m["splay"], iris_r=m["iris"], lid_hairs=0, rim=rim)
        self.lid_line(rim)
        if n:
            self.lid_coat(n, lid)
        for side in "LR":                                                 # a dark line only above the eye; below it the edge is soft and light
            o = self.coll.objects[f"{self.name}_lidD.{side}"]
            V = np.empty(len(o.data.vertices) * 3, F32)
            o.data.vertices.foreach_get("co", V)
            V = V.reshape(-1, 3)
            e = np.clip(1 - np.degrees(np.arctan2(-V[:, 2], -V[:, 1])) / 9.0, 0, 1)
            core.set_attr(o.data, "skin", core.rgba(_mix(np.tile(lid * (0.55 if n else 1.0), (len(V), 1)), np.clip(lid * v3(0.62, 0.50, 0.46) + 0.02, 0, 1), e)), "FLOAT_COLOR")
        if s.get("lashes"):
            self.lashes()

    LINE = (4.3, 0.036)                                                   # half its width (degrees on the lid) and half its thickness (eye radii)

    def lid_line(self, colour):
        """The edge of the upper lid, thick and dark: a frame above the open eye, one clear curve when the eye is shut."""
        n, m, (wide, high) = 72, 14, self.LINE
        U, b = np.linspace(0.05, np.pi - 0.05, n)[:, None], np.linspace(0, 2 * np.pi, m, endpoint=False)[None]
        mat = materials.plain(f"{self.name}_lidline", tuple(np.asarray(colour, float) * 0.55), 0.42)
        for side, k in (("L", 1), ("R", -1)):
            out = smoothstep(-0.55, 0.75, k * np.cos(U))                  # a little heavier towards the temple
            t = np.sin(U) ** 0.9
            half = np.radians(wide) * (0.62 + 0.38 * t) * (0.74 + 0.40 * out)
            a = half - np.radians(1.6) + half * np.sin(b)
            r = 1.106 + high * (0.35 + 0.65 * t) * np.cos(b)
            V = np.stack([r * np.cos(U), -r * np.sin(U) * np.cos(a), r * np.sin(U) * np.sin(a)], -1).reshape(-1, 3)
            i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
            q = lambda i, j: (i * m + j % m).ravel()
            Q = np.stack([q(i, j), q(i, j + 1), q(i + 1, j + 1), q(i + 1, j)], -1)
            o = core.mesh_object(f"{self.name}_line.{side}", V.astype(F32), Q.astype(np.int32), self.coll, [mat])
            o.parent = self.coll.objects[f"{self.name}_lidU.{side}"]

    LID_SHADE = 0.30                                                      # how much of the coat is in the colour of the upper lid

    def lid_coat(self, n, colour):
        """Short hair on the lids; it leaves their edges free, so that a shut eye keeps its line."""
        R, u, rng = self.eye_r, self.u, self.rng
        upper = np.asarray(colour, F32) * (1 - self.LID_SHADE) + np.asarray(C(self.spec["coat"]), F32) * self.LID_SHADE
        for side in "LR":
            for tag, up in (("lidU", True), ("lidD", False)):
                V, Q = face.lid_mesh(up)
                a = np.degrees(np.arctan2(V[:, 2] * (1 if up else -1), -V[:, 1]))
                dens = ((np.linalg.norm(V, axis=1) > 1.09) & (a > (8.5 if up else 3.0))).astype(F32)
                tri, bary, P0, N0 = fur.scatter(V, fur.triangulate(Q), n, dens, rng)
                flow = np.stack([P0[:, 0] * 0.5, np.zeros(len(P0)), np.full(len(P0), 1.0 if up else -1.0)], -1).astype(F32)
                P = fur.grow(P0, N0, (0.045 * u / R) * rng.uniform(0.6, 1.1, len(P0)).astype(F32), flow, rng, segs=3, lift=0.25, wave=0.12, wave_scale=2.0, frizz=0.10, clumps=((16, 0.4, 1.4),))
                h = fur.curves_object(f"{self.name}_{tag}_fur.{side}", P, self.coll, self.fur_mat, 0.0024 * u / R, colour=np.tile(np.asarray(upper if up else colour, F32), (len(P0), 1)))
                h.parent = self.coll.objects[f"{self.name}_{tag}.{side}"]

    def info(self):
        out = super().info()
        out["relax"] = self.m["relax"]
        return out | self.more_info()

    def more_info(self):
        return {}


# ================================================================ Pip

class Penguin(Beast):
    """A chick-shaped egg: the round head flows into the belly. Small sleek feathers on the back, down on the belly, flippers, broad webbed feet."""
    no_mouth = True
    BROWS = dict(size=0.74, thick=0.52, height=0.150)
    M = dict(heads=2.17, neck=1.17, waist=0.80, crotch=0.22, sw=0.55, blend=0.44,
             shoulder=(0.455, 0.01, 1.175), elbow=(0.680, -0.02, 0.900), wrist=(0.790, -0.09, 0.640), arm=0.12, hand=0.23,
             hip=(0.215, 0.02, 0.40), knee=(0.228, -0.045, 0.265), ankle=0.125, foot_x=0.228, leg=0.055, seat=0.095, pivot=-0.25,
             eye=0.158, eye_x=0.208, eye_z=0.055, stretch=(1.0, 0.98, 1.16), depth=0.60, cant=6, splay=12, iris=0.74, relax=0.62, hairs=128000, thick=0.0027, root_dark=0.72)

    def head_shape(self):
        u, hc = self.u, self.hc
        h = ellipsoid(hc + v3(0, -0.01, -0.02) * u, v3(0.525, 0.505, 0.490) * u)
        return h.join(both(ellipsoid(hc + v3(0.205, -0.290, -0.185) * u, v3(0.225, 0.190, 0.165) * u)), 0.15 * u)

    def trunk(self):
        u = self.u
        s = ellipsoid(v3(0, 0.03, 0.73) * u, v3(0.605, 0.560, 0.655) * u)
        s = s.join(ellipsoid(v3(0, -0.10, 0.585) * u, v3(0.505, 0.480, 0.440) * u), 0.18 * u)
        return s.join(ellipsoid(v3(0, 0.44, 0.30) * u, v3(0.20, 0.22, 0.13) * u, (-22, 0, 0)), 0.24 * u)

    def body_weights(self, V):
        u = self.u
        hd = smoothstep(1.02 * u, 1.38 * u, V[:, 2])
        hp = 1 - smoothstep(0.50 * u, 0.95 * u, V[:, 2])
        return {"hips": hp, "spine": np.clip(1 - hp - hd, 0, 1), "head": hd}

    def body_keys(self, V):
        """The cheeks go along with the beak."""
        u, hc = self.u, self.hc
        x, y, z = np.abs(V[:, 0]) / u, V[:, 1] / u, (V[:, 2] - hc[2]) / u
        c = np.exp(-(((x - 0.24) / 0.12) ** 2 + ((z + 0.22) / 0.11) ** 2 + ((y + 0.45) / 0.18) ** 2))
        chin = np.exp(-((x / 0.20) ** 2 + ((z + 0.33) / 0.12) ** 2 + ((y + 0.45) / 0.18) ** 2))
        put = lambda dx=0.0, dy=0.0, dz=0.0: (V + np.stack([np.sign(V[:, 0]) * dx, dy * np.ones(len(V)), dz * np.ones(len(V))], -1) * u).astype(F32)
        return dict(open=put(0, 0.012 * chin, -0.045 * chin), wide_open=put(0, 0.020 * chin, -0.080 * chin), smile=put(0.020 * c, -0.020 * c, 0.050 * c), frown=put(0, 0, -0.030 * c), ooh=put(-0.02 * c, 0, -0.02 * chin),
                    stretch=put(0.025 * c), puff=put(0.045 * c, -0.050 * c, 0), press=put())

    # ------------------------------------------------------------ colours
    def mask(self, P):
        """White: a heart round the eyes with a dark peak that points at the beak, running down over the belly."""
        u, hc = self.u, self.hc
        x, y, z = np.abs(P[:, 0]) / u, P[:, 1] / u, (P[:, 2] - hc[2]) / u
        w = 0.035 * noise3(P.astype(F32), 11 / u, 3) + 0.02 * noise3(P.astype(F32), 26 / u, 5)
        eye = np.hypot((x - 0.205) / 0.235, (z - 0.055) / 0.275)
        cheek = np.hypot((x - 0.13) / 0.335, (z + 0.235) / 0.215)
        front = smoothstep(-0.10, -0.24, y)
        fc = smoothstep(1.08, 0.94, np.minimum(eye, cheek) + w) * front
        zb = P[:, 2] / u
        half = np.interp(zb, [0.05, 0.30, 0.60, 0.90, 1.12, 1.26, 1.36], [0.36, 0.445, 0.470, 0.430, 0.345, 0.315, 0.34])
        belly = smoothstep(1.10, 0.92, x / half + w) * smoothstep(0.10, -0.06, y) * (zb < 1.42)
        return np.maximum(fc, belly)

    def coat_colour(self, P):
        u, hc = self.u, self.hc
        s = self.spec
        x, y, z = np.abs(P[:, 0]) / u, P[:, 1] / u, P[:, 2] / u
        slate, white = C(s["coat"]), C(s["light"])
        n = fbm(P / u, 2.4, 2, seed=5)
        back = _mix(np.tile(slate, (len(P), 1)), C(s.get("coat2", "#2f4160")), np.clip(0.30 + 0.55 * n + 0.35 * smoothstep(1.3, 0.4, z), 0, 1))
        w = np.tile(white, (len(P), 1))
        w = _mix(w, C("#f6b96a"), 0.55 * np.exp(-((x / 0.30) ** 2 + ((z - 1.12) / 0.16) ** 2)) * (y < 0))            # a breath of apricot on the breast
        w = _mix(w, C("#b9c4d6"), 0.45 * smoothstep(0.45, 0.12, z))
        return np.clip(_mix(back, w, self.mask(P)), 0, 1)

    def lid_colour(self):
        return C("#e9e6e0")

    # ------------------------------------------------------------ feathers
    def fur_length(self, P):
        u, hc = self.u, self.hc
        x, y, z = np.abs(P[:, 0]) / u, P[:, 1] / u, P[:, 2] / u
        w = self.mask(P)
        body = 0.050 * (1 - w) + 0.082 * w
        head = 0.034 * (1 - w) + 0.030 * w
        k = smoothstep(1.02, 1.34, z)
        ln = body * (1 - k) + head * k
        ln = ln + 0.055 * np.exp(-(((x - 0.40) / 0.12) ** 2 + ((z - 1.40) / 0.13) ** 2 + ((y + 0.28) / 0.16) ** 2))    # downy cheeks
        ln = ln + 0.040 * smoothstep(0.45, 0.15, z)
        ln = ln * (0.68 + 0.32 * smoothstep(0.02 * u, 0.12 * u, self.beak_solid(P.astype(F32))))
        e = np.sqrt((x - self.eye[0] / u) ** 2 + ((z - self.eye[2] / u) / 1.16) ** 2) * u / self.eye_r
        return np.where(y < -0.1, ln * (0.42 + 0.58 * smoothstep(1.05, 1.7, e)), ln).astype(F32)

    def fur_lift(self, P):
        w, z = self.mask(P), P[:, 2] / self.u
        return (0.17 + 0.24 * w * smoothstep(1.42, 1.10, z) + 0.06 * w).astype(F32)

    def fur_flow(self, P):
        u, hc = self.u, self.hc
        y, z = P[:, 1], P[:, 2]
        f = (smoothstep(0.10 * u, -0.42 * u, y) * smoothstep(hc[2] - 0.50 * u, hc[2] - 0.22 * u, z))[:, None]
        away = unit(P - v3(0, self.beak_y - 0.02 * u, hc[2] - 0.12 * u))
        down = np.stack([P[:, 0] * 0.25 / u, np.full(len(P), 0.30), np.full(len(P), -1.0)], -1)
        top = smoothstep(hc[2] + 0.16 * u, hc[2] + 0.46 * u, z)[:, None]
        down = down * (1 - top) + v3(0, 1.0, 0.10) * top
        fl = away * f + unit(down) * (1 - f)
        q = P - self.eye * np.stack([np.where(P[:, 0] < 0, -1.0, 1.0), np.ones(len(P)), np.ones(len(P))], -1)
        near = np.exp(-(np.linalg.norm(q, axis=1) / (1.40 * self.eye_r)) ** 4)[:, None] * (y < 0)[:, None]
        return (fl * (1 - near) + unit(q) * near).astype(F32)

    def fur_density(self, P):
        u = self.u
        d = np.where((P[:, 1] < -0.20 * u) & (P[:, 2] > self.hc[2] - 0.5 * u), 1.5, 1.0)
        q = (np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], -1) - self.eye) / np.array(self.eye_stretch)
        d[np.linalg.norm(q, axis=1) < self.eye_r * 1.12] = 0
        d[self.beak_solid(P.astype(F32)) < 0.016 * u] = 0
        return d * np.where(P[:, 2] < 0.12 * u, 0.5, 1.0)

    def body_coat(self):
        self.coat("body", self.body_obj, self.V_rest, self.Q, self.m["hairs"], self.fur_length, self.fur_flow, self.coat_colour, self.fur_density, lift=self.fur_lift, segs=5, sdf=self.outside,
                  tip=1.22, light=0.022, clumps=((26, 0.45, 1.1), (8, 0.45, 1.4)), wave=0.10, under=0.15, strays=0.03, droop=0.05)
        u = self.u                                                                                                    # a cowlick of three curly feathers
        for i, (x, ln, dx, dy) in enumerate(((0.0, 0.265, 0.10, -0.55), (0.042, 0.205, 0.70, -0.30), (-0.036, 0.180, -0.62, -0.20))):
            p = v3(x * u, 0.0, _ray(self.outside, (x * u, 0.0, 4 * u), (0, 0, -1))[2] - 0.004 * u)
            self.top = max(getattr(self, "top", 0), float(p[2]) + 0.80 * ln * u)                                      # or pictures cut it off
            V, Q = polygonize(ellipsoid(p, v3(0.019, 0.019, 0.012) * u), 0.006 * u)
            o = self.solid(f"tuftbase{i}", V, Q, self.skin_mat, bone="head", colour=C(self.spec["coat"]) * 0.6)
            self.coat(f"tuft{i}", o, V, Q, 260, ln, v3(dx, dy, 0.9), C(self.spec["coat"]), lift=0.92, bound=False, clumps=((260, 0.66, 0.6), (30, 0.5, 1.0)), r=0.0048, segs=10, droop=1.0, wave=0.03, under=0, strays=0)

    # ------------------------------------------------------------ flippers and feet
    def fingers(self):
        return []

    def finger_shapes(self, r=0.1):
        return []

    def limbs(self, mat):
        u, S, E, W = self.u, self.shoulder, self.elbow, self.wrist
        d = unit(W - S)
        tip = W + unit(self.fo_dir + v3(0.06, -0.10, 0)) * 0.235 * u
        a = unit(v3(0.06, 1.0, 0.05) - d * (v3(0.06, 1.0, 0.05) @ d))                                                 # across the flipper, towards its back edge
        n = unit(np.cross(d, a))
        n = -n if n[0] < 0 else n                                                                                     # away from the body
        self.palm, self.across = -n, -a
        fat = tube([S - self.up_dir * 0.05 * u, S + (E - S) * 0.5, E, E + (W - E) * 0.6 + a * 0.012 * u, W + a * 0.012 * u, W + (tip - W) * 0.55 + a * 0.012 * u, tip], [r * u for r in (0.125, 0.165, 0.180, 0.172, 0.150, 0.112, 0.050)], 0.05 * u)
        s = Shape(_flatten(fat.fn, (S + W) / 2, n, 0.30), fat.lo - 0.02 * u, fat.hi + 0.02 * u)
        s = s.join(ellipsoid(S - v3(0.02, 0, 0.0) * u, v3(0.085, 0.125, 0.100) * u), 0.10 * u)
        V, Q = polygonize(s, 0.0150 * u)
        w = self.arm_weights(V, fingers=False)
        slate, white = C(self.spec["coat"]), C(self.spec["light"])
        inner = lambda P: smoothstep(0.004 * u, -0.012 * u, (P - (S + W) / 2) @ n) * smoothstep(0.02 * u, 0.12 * u, (P - S) @ d) * smoothstep(-0.120 * u, -0.080 * u, (P - S - d * ((P - S) @ d)[:, None]) @ a)
        col = lambda P: _mix(_mix(np.tile(slate, (len(P), 1)), C(self.spec.get("coat2", "#2f4160")), np.clip(0.35 + 0.6 * fbm(P / u, 2.6, 2, seed=9), 0, 1)), white * 0.94, inner(P))
        for side in "LR":
            o = self.solid("arm", V, Q, mat, w, colour=col(V) * 0.6, side=side)
            self.coat("arm", o, V, Q, 21000, lambda P: 0.036 + 0.020 * smoothstep(0.10 * u, -0.05 * u, (P - S) @ d), d, col, lift=0.13, side=side, tip=1.22, light=0.022, clumps=((22, 0.45, 1.1), (8, 0.45, 1.4)), wave=0.08, under=0.1, strays=0.02, droop=0.0)
        # legs and feet
        orange, deep = C(self.spec.get("foot_colour", "#ef8a1c")), C("#c9541a")
        m = keratin(f"{self.name}_feet", 0.42, 0.25, 70, 0.55, 15, u)
        shape = round_cone(self.hip, self.knee, 0.075 * u, 0.060 * u).join(round_cone(self.knee, self.foot, 0.060 * u, 0.056 * u), 0.02 * u)
        V, Q = polygonize(shape, 0.0150 * u)
        for side in "LR":
            self.solid("leg", V, Q, m, self.leg_weights(V), colour=orange * 0.92, side=side)
        fx = self.foot_x
        s = ellipsoid((fx, 0.01 * u, 0.072 * u), v3(0.078, 0.100, 0.075) * u).join(round_cone(self.foot, (fx, 0.0, 0.07 * u), 0.056 * u, 0.066 * u), 0.05 * u)
        s = s.join(ellipsoid((fx + 0.02 * u, 0.115 * u, 0.045 * u), v3(0.034, 0.060, 0.034) * u), 0.04 * u)
        ends = []
        for i, g in enumerate((-27, 2, 31)):
            q = v3(np.sin(np.radians(g)), -np.cos(np.radians(g)), 0)
            ln = (0.355, 0.400, 0.345)[i] * u
            p0, p1, p2 = v3(fx, -0.02 * u, 0.075 * u), v3(fx, -0.02 * u, 0.062 * u) + q * ln * 0.55, v3(fx, -0.02 * u, 0.040 * u) + q * ln
            s = s.join(round_cone(p0, p1, 0.056 * u, 0.050 * u).join(round_cone(p1, p2, 0.050 * u, 0.044 * u), 0.03 * u), 0.05 * u)
            ends.append((p2, q))
        web = [ellipsoid(v3(fx, -0.02 * u, 0.030 * u) + unit(ends[i][1] + ends[i + 1][1]) * 0.215 * u, v3(0.098, 0.135, 0.021) * u, (0, 0, float(np.degrees(np.arctan2(*(unit(ends[i][1] + ends[i + 1][1])[:2] * [1, -1])))))) for i in (0, 1)]
        s = keep_below(join([s] + web, 0.045 * u), (0, 0, 0), (0, 0, -1), 0.015 * u)
        V, Q = polygonize(s, 0.0125 * u)
        far = np.linalg.norm(V[:, :2] - [fx, 0], axis=1) / u
        thin = smoothstep(0.060 * u, 0.035 * u, V[:, 2])
        col = _mix(np.tile(orange, (len(V), 1)), deep, np.clip(0.55 * smoothstep(0.12, -0.02, far) + 0.45 * thin * smoothstep(0.1, 0.25, far), 0, 1))
        cl = join([round_cone(p + q * 0.026 * u + v3(0, 0, 0.012 * u), p + q * 0.070 * u - v3(0, 0, 0.022 * u), 0.021 * u, 0.007 * u) for p, q in ends])
        Vc, Qc = polygonize(cl, 0.0065 * u)
        for side in "LR":
            self.solid("foot", V, Q, m, bone="foot.*", colour=col, side=side)
            self.solid("claw", Vc, Qc, keratin("Claws", 0.30, 0.15, 90, 0.15, u=u), bone="foot.*", colour=C("#3a2a26"), side=side)

    # ------------------------------------------------------------ tail
    def tail_points(self):
        return np.array([(0, 0.50, 0.330), (0, 0.72, 0.205)]) * self.u

    def tail_bones(self):
        P = self.tail_points()
        return [("tail", P[0], P[1], "hips")]

    def tail(self, mat):
        u, P = self.u, self.tail_points()
        d = unit(P[1] - P[0])
        s = round_cone(P[0] - d * 0.10 * u, P[1], 0.200 * u, 0.095 * u)
        s = Shape(_flatten(s.fn, P[0], unit(np.cross(d, v3(1, 0, 0))), 0.42), s.lo, s.hi)
        V, Q = polygonize(s, 0.016 * u)
        o = self.solid("tail", V, Q, mat, bone="tail", colour=C(self.spec["coat"]) * 0.6)
        self.coat("tail", o, V, Q, 7000, 0.095, d, self.coat_colour, lift=0.13, bound=False, tip=1.22, light=0.022, clumps=((26, 0.5, 1.0), (8, 0.4, 1.4)), droop=0.0, r=0.0031)

    # ------------------------------------------------------------ beak
    def body_shape(self):
        s = super().body_shape()
        u, z = self.u, self.hc[2] - 0.135 * self.u
        self.beak_z, self.beak_y = z, _ray(s, (0, -3 * u, z), (0, 1, 0))[1]
        y, L = self.beak_y, 0.185 * u
        at = lambda a, b: v3(0, y + a * u, z + b * u)
        up = ellipsoid(at(0.030, 0.010), v3(0.118, 0.140, 0.082) * u).join(round_cone(at(-0.040, 0.022), at(-0.150, -0.002), 0.066 * u, 0.038 * u), 0.06 * u)
        up = up.join(round_cone(at(-0.130, 0.006), at(-0.200, -0.036), 0.038 * u, 0.014 * u), 0.04 * u)
        lo = ellipsoid(at(0.030, -0.024), v3(0.106, 0.130, 0.060) * u).join(round_cone(at(-0.040, -0.030), at(-0.140, -0.026), 0.052 * u, 0.024 * u), 0.06 * u)
        self.beak_up, self.beak_lo = up, lo
        self.beak_solid = self.beak_up.join(self.beak_lo)
        self.mouth = dict(c=(0.0, y - 0.6 * L, z), w=0.10 * u, s=1.2 * u)
        return s

    def details(self, mat):
        """The beak: two halves with a hollow inside; the line between them rises to the corners like a smile."""
        u, y0, z0 = self.u, self.beak_y, self.beak_z
        line = lambda P: z0 + u * (-0.028 + 0.034 * np.clip((P[:, 1] - (y0 - 0.185 * u)) / (0.20 * u), 0, 1.15) ** 1.7 + 0.030 * smoothstep(0.05 * u, 0.13 * u, np.abs(P[:, 0])))
        fu, fl = self.beak_up.fn, self.beak_lo.fn
        hole = ellipsoid((0, y0 - 0.018 * u, z0 - 0.011 * u), v3(0.064, 0.112, 0.025) * u)
        up = Shape(lambda P: np.maximum(fu(P), line(P) - P[:, 2]), self.beak_up.lo, self.beak_up.hi).cut(hole, 0.010 * u)
        lo = Shape(lambda P: np.maximum(fl(P), P[:, 2] - line(P) + 0.0035 * u), self.beak_lo.lo, self.beak_lo.hi).cut(hole, 0.010 * u)
        m = keratin(f"{self.name}_beak", 0.30, 0.30, 55, 0.14, 0, u)
        top, low, red, tipc = C(self.spec["beak"][2]), C("#f7b23c"), C("#7a1c22"), C("#b5481a")
        hinge = v3(0, y0 + 0.030 * u, z0 + 0.004 * u)

        def keys(V, jaw):
            x, y, z = V[:, 0], V[:, 1], V[:, 2]
            c = np.exp(-(((np.abs(x) - 0.105 * u) / (0.050 * u)) ** 2 + ((y - y0 + 0.01 * u) / (0.070 * u)) ** 2))

            def turn(deg, sx=1.0, dz=0.0, dx=0.0):
                a = np.radians(deg)
                q = V - hinge
                return (hinge + np.stack([q[:, 0] * sx + np.sign(x) * c * dx * u, q[:, 1] * np.cos(a) - q[:, 2] * np.sin(a), q[:, 1] * np.sin(a) + q[:, 2] * np.cos(a) + c * dz * u], -1)).astype(F32)
            j = 1.0 if jaw else -0.22
            return dict(open=turn(19 * j), wide_open=turn(37 * j), smile=turn(5 * j if jaw else -1, 1.02, 0.026, 0.010), frown=turn(0, 0.98, -0.030), ooh=turn(12 * j, 0.88), stretch=turn(3 * j, 1.07), puff=turn(0), press=turn(0))
        for tag, s, f, base in (("beak", up, fu, top), ("jaw", lo, fl, low)):
            V, Q = polygonize(s, 0.0072 * u)
            deep = smoothstep(0.006 * u, 0.018 * u, -f(V.astype(F32))) * smoothstep(0.0, 0.03 * u, V[:, 1] - (y0 - 0.17 * u))
            t = np.clip((y0 - V[:, 1]) / (0.185 * u), 0, 1)
            c = np.tile(base, (len(V), 1))
            c = _mix(c, tipc, 0.75 * smoothstep(0.62, 1.0, t))
            c = c * (0.86 + 0.20 * smoothstep(-0.02 * u, 0.06 * u, V[:, 2:3] - z0))
            if tag == "beak":                                                                                         # nostrils
                nose = np.exp(-(((np.abs(V[:, 0]) - 0.040 * u) / (0.013 * u)) ** 2 + ((V[:, 1] - y0 + 0.072 * u) / (0.024 * u)) ** 2)) * (V[:, 2] > z0 + 0.03 * u)
                c = _mix(c, C("#5a2410"), 0.85 * smoothstep(0.35, 0.75, nose))
            o = self.solid(tag, V, Q, m, bone="head", colour=_mix(c, red, deep))
            face.add_shapes(o, keys(V, tag == "jaw"))
        V, Q = polygonize(ellipsoid((0, y0 - 0.012 * u, z0 - 0.027 * u), v3(0.046, 0.084, 0.013) * u), 0.006 * u)
        o = self.solid("tongue", V, Q, materials.wet("Tongue", hex_lin("#d8606a"), 0.40, bump=0.03, bump_scale=160, coat=0.25), bone="head")
        face.add_shapes(o, keys(V, True))
        self.mesh("throat", ellipsoid((0, y0 + 0.022 * u, z0 - 0.002 * u), v3(0.106, 0.050, 0.046) * u), 0.009 * u, materials.plain("Throat", hex_lin("#4a0f16"), 0.6), bone="head")

    def more_info(self):
        return dict(wings=True)


# ================================================================ Foxy

class Fox(Beast):
    """A slim fox with very big dark-backed ears, a pointed muzzle, a white ruff on the cheeks, black socks and a tail as big as herself."""
    M = dict(heads=2.14, neck=1.12, waist=0.62, crotch=0.30, sw=0.38, blend=0.22,
             shoulder=(0.215, 0.02, 0.925), elbow=(0.410, -0.03, 0.720), wrist=(0.510, -0.15, 0.520), arm=0.098, hand=0.235, hip=(0.175, 0.02, 0.40), knee=(0.190, -0.045, 0.25), ankle=0.125, foot_x=0.185, leg=0.135, paw=(0.135, 0.25, 0.105),
             eye=0.166, eye_x=0.196, eye_z=0.035, stretch=(1.0, 0.98, 1.12), depth=0.60, cant=11, splay=13, iris=0.68, mouth_z=-0.258, mouth_w=0.190, mouth_s=1.02, rise=0.040, jaw=0.15, hinge=(16, 37, 0.15), nose=(0.0, -0.150), seat=0.20)
    GROOM = Beast.GROOM | dict(body=0.115, back=0.140, belly=0.120, face=0.046, muzzle=0.017, crown=0.080, cheek=0.150, cheek_at=(0.400, -0.10, -0.170), cheek_r=0.150, chest=0.100, chest_at=(0.0, -0.26, 1.02), chest_r=(0.20, 0.20, 0.17),
                               arm=(0.095, 0.040), paw=0.024, leg=0.090, foot=0.045)
    EAR = dict(at=(0.255, 0.03, 0.330), ax=(0.36, 0.06, 0.93), ln=0.50, w=0.185, t=0.036, turn=26, cup=0.60, inner="#c98276", hair="#fff3e4", back="#d2541a", tip=("#231612", 0.46), fur=0.040, long=0.130)
    NOSE = dict(w=0.066, h=0.052, d=0.052, colour="#1d1413", tri=0.55)
    BROWS = dict(size=0.80, thick=0.50, height=0.128)
    TAIL = dict(at=[(0.0, 0.26, 0.46), (0.07, 0.58, 0.27), (0.24, 0.86, 0.32), (0.40, 0.96, 0.62), (0.44, 0.88, 0.98)], r=[(0, 0.050), (0.15, 0.080), (0.45, 0.150), (0.70, 0.150), (0.90, 0.095), (1, 0.030)],
                fur=[(0, 0.06), (0.2, 0.12), (0.5, 0.165), (0.8, 0.150), (1, 0.085)], hairs=26000, lift=0.40, droop=0.05)

    def head_shape(self):
        u, hc = self.u, self.hc
        at = lambda x, y, z: hc + v3(x, y, z) * u
        h = ellipsoid(at(0, 0.030, 0.020), v3(0.455, 0.445, 0.435) * u)
        h = h.join(both(ellipsoid(at(0.250, -0.120, -0.160), v3(0.190, 0.220, 0.165) * u, (0, 0, -14))), 0.14 * u)                     # cheeks
        h = h.join(round_cone(at(0, -0.30, -0.110), at(0, -0.635, -0.165), 0.165 * u, 0.082 * u), 0.10 * u)                             # muzzle
        return h.join(round_cone(at(0, -0.28, -0.270), at(0, -0.545, -0.283), 0.120 * u, 0.056 * u), 0.045 * u)                         # lower jaw

    def trunk(self):
        u = self.u
        s = ellipsoid(v3(0, 0.035, 0.490) * u, v3(0.372, 0.340, 0.385) * u)
        return s.join(ellipsoid(v3(0, 0.000, 0.930) * u, v3(0.232, 0.222, 0.300) * u), 0.24 * u)

    def coat_colour(self, P):
        u, hc, s = self.u, self.hc, self.spec
        x, y, z, zb = np.abs(P[:, 0]) / u, P[:, 1] / u, (P[:, 2] - hc[2]) / u, P[:, 2] / u
        w = 0.030 * noise3(P.astype(F32), 10 / u, 3) + 0.016 * noise3(P.astype(F32), 24 / u, 5)
        n = fbm(P / u, 2.2, 2, seed=5)
        c = _mix(np.tile(C(s["coat"]), (len(P), 1)), C(s.get("coat2", "#a83a10")), np.clip(0.18 + 0.45 * n + 0.45 * smoothstep(0.05, 0.40, y), 0, 1))
        c = _mix(c, C("#ef8a34"), 0.45 * smoothstep(0.10, 0.34, z) * smoothstep(-0.10, -0.34, y))                                        # light on the brow
        white = C(s["light"])
        zl = np.interp(x, [0, 0.06, 0.13, 0.22, 0.34, 0.46, 0.60], [-0.155, -0.150, -0.150, -0.130, -0.075, -0.020, 0.000])
        face = smoothstep(0.030, -0.030, z - zl + w) * smoothstep(0.10, -0.04, y + 0.25 * x) * (z > -0.62)
        half = np.interp(zb, [0.10, 0.35, 0.60, 0.85, 1.05, 1.20, 1.35], [0.080, 0.150, 0.172, 0.170, 0.205, 0.290, 0.420])
        bib = smoothstep(1.12, 0.88, x / half + 1.6 * w) * smoothstep(0.06, -0.08, y) * (zb < 1.36)
        spot = np.exp(-(((x - 0.150) / 0.055) ** 2 + ((z - 0.262) / 0.032) ** 2)) * (y < -0.1)
        return np.clip(_mix(c, white, np.maximum(np.maximum(face, bib), 0.55 * spot)), 0, 1)

    def limb_colour(self, P, t, leg=False):
        c = np.tile(C(self.spec["coat"]), (len(P), 1))
        return _mix(c, C(self.spec["dark"]), smoothstep(0.48, 0.74, t + 0.05 * noise3(P.astype(F32), 14 / self.u, 7)) if not leg else smoothstep(0.35, 0.70, t))

    def tail_colour(self, P, t):
        w = 0.05 * noise3(P.astype(F32), 9 / self.u, 4)
        c = _mix(np.tile(C(self.spec["coat"]), (len(P), 1)), C("#8c2f0e"), 0.75 * smoothstep(0.40, 0.66, t + w))
        return _mix(c, C(self.spec["light"]), smoothstep(0.70, 0.78, t + w))


# ================================================================ Aska

class Wolf(Beast):
    """A lone wolf: broad chest with a big ruff, strong muzzle, a dark saddle that runs down to the nose, a light mask, the bushy tail hangs."""
    M = dict(heads=2.26, neck=1.235, waist=0.68, crotch=0.32, sw=0.42, blend=0.24,
             shoulder=(0.250, 0.02, 0.985), elbow=(0.465, -0.03, 0.765), wrist=(0.560, -0.15, 0.550), arm=0.118, hand=0.265, hip=(0.185, 0.02, 0.42), knee=(0.200, -0.045, 0.26), ankle=0.13, foot_x=0.200, leg=0.150, paw=(0.150, 0.275, 0.115),
             eye=0.150, eye_x=0.190, eye_z=0.040, stretch=(1.0, 0.98, 1.08), depth=0.58, cant=13, splay=12, iris=0.66, mouth_z=-0.272, mouth_w=0.215, mouth_s=1.05, rise=0.040, jaw=0.15, hinge=(16, 37, 0.15), nose=(0.0, -0.150), seat=0.20, hairs=93000)
    GROOM = Beast.GROOM | dict(body=0.130, back=0.175, belly=0.125, face=0.048, muzzle=0.018, crown=0.090, cheek=0.185, cheek_at=(0.400, -0.08, -0.170), cheek_r=0.165, chest=0.150, chest_at=(0.0, -0.28, 1.02), chest_r=(0.26, 0.22, 0.19),
                               arm=(0.115, 0.050), paw=0.028, leg=0.100, foot=0.050)
    EAR = dict(at=(0.235, 0.05, 0.330), ax=(0.27, 0.05, 0.96), ln=0.385, w=0.150, t=0.040, turn=22, cup=0.55, inner="#a9837d", hair="#dfe3ea", back="#6b7482", tip=("#2b303a", 0.62), fur=0.048, long=0.120)
    NOSE = dict(w=0.080, h=0.062, d=0.058, colour="#15161a", tri=0.50)
    BROWS = dict(size=0.95, thick=0.62, height=0.118)
    TAIL = dict(at=[(0.0, 0.26, 0.50), (0.06, 0.50, 0.30), (0.17, 0.68, 0.17), (0.30, 0.86, 0.16), (0.42, 1.04, 0.26)], r=[(0, 0.060), (0.15, 0.080), (0.50, 0.125), (0.75, 0.110), (0.92, 0.060), (1, 0.025)],
                fur=[(0, 0.08), (0.2, 0.14), (0.5, 0.175), (0.8, 0.155), (1, 0.10)], hairs=22000, lift=0.36, droop=0.12)

    def measure(self):
        super().measure()
        self.neck_r = 0.268 * self.u

    def teeth(self):
        return [(0.44, 0.0150, 0.044)]

    def head_shape(self):
        u, hc = self.u, self.hc
        at = lambda x, y, z: hc + v3(x, y, z) * u
        h = ellipsoid(at(0, 0.035, 0.025), v3(0.445, 0.445, 0.430) * u)
        h = h.join(both(ellipsoid(at(0.235, -0.115, -0.165), v3(0.195, 0.220, 0.175) * u, (0, 0, -14))), 0.14 * u)
        h = h.join(round_cone(at(0, -0.30, -0.110), at(0, -0.600, -0.170), 0.180 * u, 0.106 * u), 0.09 * u)
        return h.join(round_cone(at(0, -0.27, -0.285), at(0, -0.520, -0.305), 0.135 * u, 0.072 * u), 0.045 * u)

    def trunk(self):
        u = self.u
        s = ellipsoid(v3(0, 0.040, 0.540) * u, v3(0.340, 0.320, 0.375) * u)
        return s.join(ellipsoid(v3(0, -0.005, 0.955) * u, v3(0.300, 0.285, 0.310) * u), 0.22 * u)

    def coat_colour(self, P):
        u, hc, s = self.u, self.hc, self.spec
        x, y, z, zb = np.abs(P[:, 0]) / u, P[:, 1] / u, (P[:, 2] - hc[2]) / u, P[:, 2] / u
        w = 0.034 * noise3(P.astype(F32), 10 / u, 3) + 0.018 * noise3(P.astype(F32), 24 / u, 5)
        n = fbm(P / u, 2.6, 2, seed=5)
        c = _mix(np.tile(C(s["coat"]), (len(P), 1)), C(s["dark"]), np.clip(0.10 + 0.55 * n + 0.62 * smoothstep(0.02, 0.36, y + 0.05 * n) * smoothstep(0.25, 0.75, zb), 0, 0.92))
        peak = smoothstep(-0.215, -0.170, z) * smoothstep(1.15, 0.80, x / np.interp(z, [-0.25, -0.10, 0.05, 0.18, 0.30, 0.45], [0.035, 0.050, 0.055, 0.110, 0.260, 0.420]) + 2 * w) * smoothstep(0.10, -0.15, y)     # dark from the brow down to the nose
        white = C(s["light"])
        zl = np.interp(x, [0, 0.05, 0.10, 0.20, 0.32, 0.44, 0.60], [-0.165, -0.080, 0.080, 0.235, 0.185, 0.030, -0.040])
        face = smoothstep(0.035, -0.035, z - zl + w) * smoothstep(0.06, -0.08, y + 0.25 * x) * (z > -0.70)
        half = np.interp(zb, [0.10, 0.35, 0.60, 0.85, 1.05, 1.25, 1.40], [0.100, 0.170, 0.190, 0.215, 0.255, 0.330, 0.440])
        bib = smoothstep(1.15, 0.85, x / half + 1.6 * w) * smoothstep(0.04, -0.10, y) * (zb < 1.42)
        c = _mix(c, white, np.maximum(face * (1 - 0.85 * peak), bib))
        return np.clip(_mix(c, C(s["dark"]), 0.55 * peak), 0, 1)

    def limb_colour(self, P, t, leg=False):
        n = 0.06 * noise3(P.astype(F32), 12 / self.u, 7)
        c = _mix(np.tile(C(self.spec["coat"]), (len(P), 1)), C(self.spec["dark"]), 0.35 * smoothstep(0.35, 0.0, t + n))
        return _mix(c, C(self.spec["light"]) * 0.86, smoothstep(0.52, 0.86, t + n) if not leg else smoothstep(0.35, 0.80, t + n))

    def tail_colour(self, P, t):
        w = 0.05 * noise3(P.astype(F32), 9 / self.u, 4)
        up = smoothstep(-0.05 * self.u, 0.08 * self.u, P[:, 2] - np.interp(t, np.linspace(0, 1, 5), self.tail_points()[:, 2]))
        c = _mix(np.tile(C("#aab2be"), (len(P), 1)), C(self.spec["dark"]), np.clip(0.15 + 0.75 * up, 0, 1))
        return _mix(c, C("#1d2129"), smoothstep(0.80, 0.90, t + w))


# ================================================================ Hazel

class Squirrel(Beast):
    """Cheeks full of nuts, two big front teeth, tufts on the ears and a tail that is taller than she is."""
    M = dict(heads=2.02, neck=1.03, waist=0.56, crotch=0.27, sw=0.34, blend=0.24,
             shoulder=(0.200, 0.01, 0.845), elbow=(0.390, -0.04, 0.655), wrist=(0.455, -0.17, 0.485), arm=0.088, hand=0.215, hip=(0.185, 0.02, 0.35), knee=(0.215, -0.05, 0.225), ankle=0.105, foot_x=0.195, leg=0.135, paw=(0.120, 0.280, 0.090),
             eye=0.176, eye_x=0.212, eye_z=0.030, stretch=(1.0, 0.98, 1.14), depth=0.60, cant=5, splay=14, iris=0.76, mouth_z=-0.278, mouth_w=0.125, mouth_s=1.12, rise=0.030, jaw=0.34, nose=(0.0, -0.118), seat=0.17, relax=0.50)
    GROOM = Beast.GROOM | dict(body=0.095, back=0.115, belly=0.105, face=0.044, muzzle=0.018, crown=0.075, cheek=0.085, cheek_at=(0.430, -0.10, -0.190), cheek_r=0.150, chest=0.070, chest_at=(0.0, -0.24, 0.92), chest_r=(0.17, 0.18, 0.13),
                               arm=(0.070, 0.034), paw=0.020, leg=0.080, foot=0.034)
    EAR = dict(at=(0.250, 0.05, 0.340), ax=(0.34, 0.08, 0.94), ln=0.285, w=0.112, t=0.034, turn=28, cup=0.55, inner="#d09283", hair="#f6dfc2", back="#8f3f18", tip=("#4a1f10", 0.72), fur=0.034, long=0.070, tuft=0.230, hairs=3200)
    NOSE = dict(w=0.044, h=0.034, d=0.036, colour="#7a3d36", tri=0.60, tilt=8)
    WHISKERS = dict(at=(0.135, -0.490, -0.185), ln=0.34, colour="#f2e8da")
    BROWS = dict(size=0.72, thick=0.48, height=0.150)
    TAIL = dict(at=[(0.0, 0.27, 0.33), (0.08, 0.56, 0.30), (0.20, 0.80, 0.66), (0.27, 0.82, 1.12), (0.31, 0.74, 1.54), (0.38, 0.92, 1.88)], r=[(0, 0.055), (0.12, 0.085), (0.35, 0.150), (0.65, 0.165), (0.86, 0.130), (1, 0.040)],
                fur=[(0, 0.06), (0.15, 0.12), (0.4, 0.20), (0.75, 0.20), (1, 0.13)], hairs=26000, lift=0.46, droop=0.03)

    def head_shape(self):
        u, hc = self.u, self.hc
        at = lambda x, y, z: hc + v3(x, y, z) * u
        h = ellipsoid(at(0, 0.025, 0.030), v3(0.450, 0.435, 0.430) * u)
        h = h.join(both(ellipsoid(at(0.250, -0.215, -0.205), v3(0.220, 0.230, 0.185) * u)), 0.12 * u)                                    # cheeks
        h = h.join(ellipsoid(at(0, -0.405, -0.180), v3(0.150, 0.130, 0.108) * u), 0.08 * u)
        return h.join(ellipsoid(at(0, -0.355, -0.345), v3(0.135, 0.125, 0.080) * u), 0.07 * u)

    def trunk(self):
        u = self.u
        s = ellipsoid(v3(0, 0.030, 0.445) * u, v3(0.352, 0.328, 0.350) * u)
        return s.join(ellipsoid(v3(0, 0.000, 0.820) * u, v3(0.222, 0.212, 0.270) * u), 0.22 * u)

    def tail_bones(self):
        """Only the lower part swings by itself, the rest goes along: whoever is afraid or sad lets the tail droop bone by bone, and one as tall as this would fall through the face."""
        B = super().tail_bones()
        self.dangly[-1] = self.dangly[-1][:2]
        return B

    def teeth(self):
        return [(0.205, 0.0245, 0.088)]

    def coat_colour(self, P):
        u, hc, s = self.u, self.hc, self.spec
        x, y, z, zb = np.abs(P[:, 0]) / u, P[:, 1] / u, (P[:, 2] - hc[2]) / u, P[:, 2] / u
        w = 0.030 * noise3(P.astype(F32), 11 / u, 3) + 0.016 * noise3(P.astype(F32), 26 / u, 5)
        n = fbm(P / u, 2.6, 2, seed=5)
        c = _mix(np.tile(C(s["coat"]), (len(P), 1)), C(s.get("coat2", "#6a2c10")), np.clip(0.10 + 0.45 * n + 0.50 * smoothstep(0.00, 0.36, y), 0, 0.9))
        c = _mix(c, C("#c8743a"), 0.40 * smoothstep(0.10, 0.34, z) * smoothstep(-0.10, -0.34, y))
        cream = C(s["light"])
        e = np.hypot((x - self.eye[0] / u) / 0.250, (z - 0.030) / 0.285)
        ring = smoothstep(1.10, 0.90, e + 2 * w) * smoothstep(-0.08, -0.22, y)                                                        # light rings round the eyes
        zl = np.interp(x, [0, 0.10, 0.20, 0.32, 0.46, 0.60], [-0.105, -0.095, -0.100, -0.120, -0.160, -0.200])
        face = smoothstep(0.030, -0.030, z - zl + w) * smoothstep(0.00, -0.14, y + 0.12 * x) * (z > -0.60)
        half = np.interp(zb, [0.08, 0.30, 0.52, 0.74, 0.95, 1.10, 1.25], [0.120, 0.215, 0.235, 0.200, 0.200, 0.280, 0.400])
        bib = smoothstep(1.12, 0.88, x / half + 1.6 * w) * smoothstep(0.05, -0.08, y) * (zb < 1.28)
        return np.clip(_mix(c, cream, np.maximum(np.maximum(face, bib), 0.80 * ring)), 0, 1)

    def limb_colour(self, P, t, leg=False):
        c = np.tile(C(self.spec["coat"]), (len(P), 1))
        return _mix(c, C(self.spec["dark"]), 0.75 * (smoothstep(0.75, 1.10, t) if not leg else smoothstep(0.75, 1.05, t)))

    def tail_colour(self, P, t):
        w = 0.05 * noise3(P.astype(F32), 9 / self.u, 4)
        c = _mix(np.tile(C(self.spec["coat"]), (len(P), 1)), C(self.spec.get("coat2", "#6a2c10")), smoothstep(0.10, 0.45, t + w) * 0.7)
        return _mix(c, C("#e8a868"), 0.55 * smoothstep(0.72, 0.98, t + w))


# ================================================================ Moss

class Sloth(Beast):
    """A round flat face with dark stripes beside the eyes, a wide easy smile, long arms with three hooks and a shaggy coat with moss in it."""
    M = dict(heads=2.20, neck=1.14, waist=0.64, crotch=0.30, sw=0.40, blend=0.30,
             shoulder=(0.235, 0.02, 0.960), elbow=(0.500, -0.03, 0.665), wrist=(0.605, -0.17, 0.350), arm=0.112, hand=0.235, hip=(0.195, 0.02, 0.38), knee=(0.220, -0.05, 0.24), ankle=0.12, foot_x=0.220, leg=0.150, paw=(0.145, 0.240, 0.105),
             eye=0.138, eye_x=0.186, eye_z=-0.005, stretch=(1.0, 0.98, 1.06), depth=0.56, cant=-9, splay=9, iris=0.74, mouth_z=-0.262, mouth_w=0.215, mouth_s=1.12, rise=0.065, jaw=0.34, nose=(0.0, -0.110), seat=0.19, relax=0.42)
    GROOM = Beast.GROOM | dict(body=0.175, back=0.225, belly=0.150, face=0.040, muzzle=0.020, crown=0.165, cheek=0.120, cheek_at=(0.430, -0.06, -0.120), cheek_r=0.200, chest=0.050, chest_at=(0.0, -0.28, 1.00), chest_r=(0.22, 0.20, 0.16),
                               arm=(0.185, 0.120), paw=0.040, leg=0.150, foot=0.060, arm_hairs=13000)
    NOSE = dict(w=0.098, h=0.056, d=0.052, colour="#2b1d18", tri=0.35, tilt=10)
    BROWS = dict(size=0.85, thick=0.55, height=0.120)
    CLAWS = ("#e2d5b2", 0.085, 0.150, 1.65)
    TAIL = dict(at=[(0.0, 0.34, 0.34), (0.0, 0.46, 0.28)], r=[(0, 0.070), (1, 0.050)], fur=[(0, 0.13), (1, 0.13)], hairs=2500, lift=0.45)

    def head_shape(self):
        u, hc = self.u, self.hc
        at = lambda x, y, z: hc + v3(x, y, z) * u
        h = ellipsoid(at(0, 0.030, 0.010), v3(0.470, 0.425, 0.425) * u)
        h = h.join(ellipsoid(at(0, -0.205, -0.075), v3(0.355, 0.215, 0.295) * u), 0.10 * u)                                            # the flat face
        h = h.join(ellipsoid(at(0, -0.375, -0.155), v3(0.165, 0.095, 0.115) * u), 0.09 * u)
        return h.join(ellipsoid(at(0, -0.330, -0.315), v3(0.155, 0.085, 0.060) * u), 0.07 * u)

    def trunk(self):
        u = self.u
        s = ellipsoid(v3(0, 0.040, 0.520) * u, v3(0.405, 0.365, 0.415) * u)
        return s.join(ellipsoid(v3(0, 0.010, 0.960) * u, v3(0.290, 0.265, 0.310) * u), 0.24 * u)

    def faceward(self, P):
        u, hc = self.u, self.hc
        q = np.hypot(P[:, 0] / (0.40 * u), (P[:, 2] - hc[2] + 0.05 * u) / (0.36 * u))
        return smoothstep(-0.10 * u, -0.26 * u, P[:, 1]) * smoothstep(1.12, 0.86, q)

    def coat_colour(self, P):
        u, hc, s = self.u, self.hc, self.spec
        x, y, z, zb = np.abs(P[:, 0]) / u, P[:, 1] / u, (P[:, 2] - hc[2]) / u, P[:, 2] / u
        w = 0.034 * noise3(P.astype(F32), 10 / u, 3) + 0.018 * noise3(P.astype(F32), 24 / u, 5)
        n, moss = fbm(P / u, 2.4, 2, seed=5), smoothstep(0.02, 0.30, fbm(P / u, 1.9, 2, seed=21) + 0.30 * smoothstep(-0.05, 0.30, y) - 0.02)
        c = _mix(np.tile(C(s["coat"]), (len(P), 1)), C(s["dark"]), np.clip(0.12 + 0.6 * n, 0, 0.7))
        c = _mix(c, C(s.get("coat2", "#76863a")), 0.62 * moss * smoothstep(-0.30, 0.05, y))
        light = C(s["light"])
        q = np.hypot(x / 0.375, (z + 0.055) / 0.325)
        face = smoothstep(1.06, 0.92, q + 1.5 * w) * smoothstep(-0.12, -0.24, y)
        stripe = np.abs((z + 0.030) + 0.62 * (x - 0.190) + 0.9 * (x - 0.190) ** 2)                                                      # from the inner corner of the eye down to the cheek
        dark = smoothstep(0.105, 0.070, stripe + w - 0.05 * smoothstep(0.20, 0.10, np.abs(x - 0.19))) * smoothstep(0.085, 0.120, x + w) * smoothstep(0.400, 0.360, x) * face
        c = _mix(c, light, face)
        c = _mix(c, C("#5a3f2c"), 0.92 * dark)
        half = np.interp(zb, [0.10, 0.35, 0.62, 0.90, 1.08, 1.25], [0.12, 0.215, 0.230, 0.200, 0.18, 0.12])
        return np.clip(_mix(c, _mix(np.tile(light, (len(P), 1)), C(s["coat"]), 0.30), 0.80 * smoothstep(1.2, 0.80, x / half + 1.6 * w) * smoothstep(0.02, -0.12, y) * (zb < 1.20)), 0, 1)

    def fur_flow(self, P):
        """From a whorl at the back of the crown down over the ears and forward as a fringe. (A whorl that is seen from the front glints white: some of its hairs point into the back light.)"""
        u, hc = self.u, self.hc
        fl = super().fur_flow(P)
        k = (smoothstep(hc[2] + 0.05 * u, hc[2] + 0.28 * u, P[:, 2]) * (1 - self.faceward(P)))[:, None]
        out = np.stack([P[:, 0] * 3.0 / u, (P[:, 1] - 0.27 * u) * 1.9 / u, np.full(len(P), -0.35)], -1)
        return (fl * (1 - k) + unit(out) * k).astype(F32)

    def limb_colour(self, P, t, leg=False):
        n, moss = fbm(P / self.u, 2.4, 2, seed=5), smoothstep(0.02, 0.30, fbm(P / self.u, 1.9, 2, seed=21))
        c = _mix(np.tile(C(self.spec["coat"]), (len(P), 1)), C(self.spec["dark"]), np.clip(0.10 + 0.6 * n + 0.35 * smoothstep(0.75, 1.05, t), 0, 0.8))
        return _mix(c, C(self.spec.get("coat2", "#76863a")), 0.50 * moss * smoothstep(1.0, 0.6, t))

    def more_info(self):
        return dict(lids=0.74)


# ================================================================ Stripes

class Tiger(Beast):
    """A proud tiger: broad chest, heavy paws, a wide face with white pads and beard, stripes that bend round the body, a long ringed tail."""
    M = dict(height=1.55, heads=2.42, neck=1.36, waist=0.76, crotch=0.34, sw=0.46, blend=0.26,
             shoulder=(0.290, 0.02, 1.095), elbow=(0.525, -0.03, 0.845), wrist=(0.625, -0.16, 0.590), arm=0.140, hand=0.310, hip=(0.205, 0.02, 0.45), knee=(0.225, -0.045, 0.28), ankle=0.14, foot_x=0.220, leg=0.172, paw=(0.180, 0.300, 0.130),
             eye=0.142, eye_x=0.196, eye_z=0.050, stretch=(1.0, 0.98, 1.06), depth=0.57, cant=9, splay=12, iris=0.68, mouth_z=-0.284, mouth_w=0.178, mouth_s=1.15, rise=0.050, jaw=0.34, nose=(0.0, -0.105), seat=0.18, thick=0.0029)
    GROOM = Beast.GROOM | dict(body=0.085, back=0.100, belly=0.105, face=0.038, muzzle=0.017, crown=0.060, cheek=0.165, cheek_at=(0.440, -0.08, -0.200), cheek_r=0.160, chest=0.095, chest_at=(0.0, -0.30, 1.16), chest_r=(0.24, 0.20, 0.20),
                               arm=(0.075, 0.045), paw=0.026, leg=0.080, foot=0.040)
    EAR = dict(at=(0.330, 0.05, 0.270), ax=(0.60, 0.06, 0.80), ln=0.235, w=0.142, t=0.044, turn=20, cup=0.62, kind="round", inner="#c9837a", hair="#fff4e4", back="#1c130f", tip=("#1c130f", 0.90), fur=0.034, long=0.095, hairs=3600)
    NOSE = dict(w=0.078, h=0.048, d=0.048, colour="#cf6f6c", tri=0.80, tilt=16)
    WHISKERS = dict(at=(0.150, -0.545, -0.185), ln=0.40, colour="#fffaf0")
    BROWS = dict(size=0.95, thick=0.60, height=0.130)
    CLAWS = ("#efe4cc", 0.030, 0.022)
    TAIL = dict(at=[(0.0, 0.30, 0.52), (0.08, 0.62, 0.30), (0.28, 0.90, 0.32), (0.46, 0.98, 0.62), (0.50, 0.88, 0.96), (0.42, 0.78, 1.16)], r=[(0, 0.072), (0.2, 0.066), (0.8, 0.066), (0.95, 0.055), (1, 0.030)],
                fur=[(0, 0.06), (0.3, 0.055), (0.85, 0.060), (1, 0.05)], hairs=17000, lift=0.34, droop=0.05)

    def head_shape(self):
        u, hc = self.u, self.hc
        at = lambda x, y, z: hc + v3(x, y, z) * u
        h = ellipsoid(at(0, 0.030, 0.020), v3(0.480, 0.440, 0.415) * u)
        h = h.join(both(ellipsoid(at(0.265, -0.130, -0.170), v3(0.215, 0.225, 0.185) * u)), 0.13 * u)
        h = h.join(round_cone(at(0, -0.300, 0.020), at(0, -0.440, -0.100), 0.135 * u, 0.088 * u), 0.10 * u)                             # broad bridge of the nose
        h = h.join(ellipsoid(at(0, -0.400, -0.185), v3(0.210, 0.145, 0.118) * u), 0.09 * u)                                             # one round muzzle, so that the mouth runs over an even curve
        h = h.join(ellipsoid(at(0, -0.350, -0.352), v3(0.185, 0.138, 0.086) * u), 0.08 * u)
        return h.join(both(ellipsoid(at(0.098, -0.462, -0.176), v3(0.100, 0.082, 0.076) * u)), 0.05 * u)                                # whisker pads above the lip

    def trunk(self):
        u = self.u
        s = ellipsoid(v3(0, 0.035, 0.590) * u, v3(0.385, 0.350, 0.400) * u)
        return s.join(ellipsoid(v3(0, -0.005, 1.075) * u, v3(0.360, 0.325, 0.350) * u), 0.24 * u)

    def teeth(self):
        return [(0.10, 0.0240, 0.034), (0.56, 0.0175, 0.052)]

    def stripes(self, P, a, z, k, seed):
        """Bands across (z) that bend with the way round (a), break off and end in points."""
        n = noise3(P.astype(F32), 2.6 / self.u, seed) * 0.9 + 0.35 * noise3(P.astype(F32), 7 / self.u, seed + 1)
        wide = 0.30 + 0.45 * noise3(P.astype(F32), 3.4 / self.u, seed + 7)
        return smoothstep(0.62 - 0.30 * wide, 0.78 - 0.30 * wide, np.sin(z * k + 1.4 * a * a + 1.7 * n))

    def coat_colour(self, P):
        u, hc, s = self.u, self.hc, self.spec
        x, y, z, zb = np.abs(P[:, 0]) / u, P[:, 1] / u, (P[:, 2] - hc[2]) / u, P[:, 2] / u
        w = 0.030 * noise3(P.astype(F32), 10 / u, 3) + 0.016 * noise3(P.astype(F32), 24 / u, 5)
        n = fbm(P / u, 2.2, 2, seed=5)
        c = _mix(np.tile(C(s["coat"]), (len(P), 1)), C(s["coat2"]), np.clip(0.10 + 0.5 * n + 0.45 * smoothstep(0.0, 0.36, y), 0, 1))
        zl = np.interp(x, [0, 0.10, 0.20, 0.32, 0.46, 0.62], [-0.115, -0.105, -0.120, -0.150, -0.190, -0.230])
        face = smoothstep(0.030, -0.030, z - zl + w) * smoothstep(0.02, -0.12, y + 0.14 * x) * (z > -0.70)
        spot = smoothstep(1.15, 0.85, np.hypot((x - 0.185) / 0.125, (z - 0.232 - 0.10 * (x - 0.185)) / 0.062) + 2 * w) * (y < -0.05)      # white over the eyes and below them
        under = smoothstep(1.1, 0.9, np.hypot((x - 0.215) / 0.190, (z + 0.085) / 0.085) + 2 * w) * (y < -0.05)
        half = np.interp(zb, [0.10, 0.35, 0.62, 0.90, 1.12, 1.30, 1.45], [0.140, 0.215, 0.220, 0.190, 0.215, 0.300, 0.420])
        bib = smoothstep(1.12, 0.88, x / half + 1.6 * w) * smoothstep(0.02, -0.12, y) * (zb < 1.50)
        c = _mix(c, C(s["light"]), np.maximum(np.maximum(face, bib), np.maximum(0.95 * spot, 0.65 * under)))
        head, ang = smoothstep(1.34, 1.46, zb), np.arctan2(x, -y)
        body = self.stripes(P, ang - 0.6, zb, 27.0, 31) * smoothstep(0.30, 0.62, ang + 2 * w) * (1 - head)
        top = smoothstep(-0.02, -0.12, y)                                                                                                 # forehead: three bows and a line, like a sign; cheeks: bows round the face
        bow = lambda z0, r, wd, x1: smoothstep(wd, wd * 0.45, np.abs(z - z0 - r * x * x) + 0.8 * np.abs(w)) * smoothstep(x1, x1 * 0.72, x)
        brow = np.maximum.reduce([bow(0.255, 1.2, 0.020, 0.105), bow(0.315, 0.9, 0.023, 0.170), bow(0.380, 0.55, 0.024, 0.240), smoothstep(0.020, 0.009, x + 0.5 * np.abs(w)) * smoothstep(0.235, 0.265, z)]) * top
        r = np.hypot(x / 1.02, (z + 0.02) / 0.98)
        q = np.degrees(np.arctan2(z + 0.02, x))
        cheek = smoothstep(0.30, 0.62, np.sin((r - 0.30) * 46 + 0.6 * np.sin(5 * np.arctan2(z, x)))) * smoothstep(0.355, 0.385, r + w) * smoothstep(-62, -46, q) * smoothstep(44, 30, q) * smoothstep(-0.02, -0.12, y)
        back = self.stripes(P, 0.6 * (x - 0.1), zb, 27.0, 33) * smoothstep(0.02, 0.14, y) * head
        return np.clip(_mix(c, C(s["dark"]), np.clip(np.maximum.reduce([body, brow, cheek, back]), 0, 1) * 0.96), 0, 1)

    def limb_colour(self, P, t, leg=False):
        c = _mix(np.tile(C(self.spec["coat"]), (len(P), 1)), C(self.spec["light"]), 0.85 * (smoothstep(0.90, 1.05, t) if leg else smoothstep(1.02, 1.12, t)))
        k = smoothstep(0.38, 0.66, np.sin(t * (15 if leg else 20) + 1.6 * noise3(P.astype(F32), 4 / self.u, 3))) * smoothstep(1.04, 0.98, t)
        return _mix(c, C(self.spec["dark"]), 0.96 * k)

    def tail_colour(self, P, t):
        w = 0.012 * noise3(P.astype(F32), 9 / self.u, 4)
        return _mix(np.tile(C(self.spec["coat"]), (len(P), 1)), C(self.spec["dark"]), 0.96 * np.maximum(smoothstep(0.25, 0.60, np.sin((t + w) * 46)) * (t > 0.10), smoothstep(0.86, 0.90, t + w)))


# ================================================================ Yuko

class Yeti(Beast):
    """A shy boulder of long white hair: a bare blue face, big blue hands and feet, small ringed horns and two little fangs that look out of the lower lip."""
    M = dict(height=1.55, heads=2.22, neck=1.24, waist=0.74, crotch=0.28, sw=0.60, blend=0.40,
             shoulder=(0.425, 0.02, 1.060), elbow=(0.690, -0.04, 0.790), wrist=(0.785, -0.17, 0.540), arm=0.165, hand=0.450, hip=(0.250, 0.02, 0.38), knee=(0.275, -0.05, 0.24), ankle=0.135, foot_x=0.275, leg=0.185, paw=(0.195, 0.310, 0.135),
             eye=0.128, eye_x=0.158, eye_z=0.030, stretch=(1.0, 0.98, 1.10), depth=0.58, cant=-3, splay=8, iris=0.74, mouth_z=-0.262, mouth_w=0.175, mouth_s=1.15, rise=0.035, jaw=0.34, nose=(0.0, -0.095), seat=0.12, relax=0.58, thick=0.0034, root_dark=0.62)
    GROOM = Beast.GROOM | dict(body=0.260, back=0.300, belly=0.240, face=0.055, muzzle=0.030, crown=0.200, cheek=0.150, cheek_at=(0.430, -0.10, -0.120), cheek_r=0.230, chest=0.060, chest_at=(0.0, -0.40, 1.05), chest_r=(0.30, 0.22, 0.20),
                               arm=(0.270, 0.125), leg=0.180, arm_hairs=14000, leg_hairs=6000)
    NOSE = dict(w=0.092, h=0.058, d=0.060, colour="#2f5a86", tri=0.20, tilt=6)
    CLEFT = False
    BROWS = dict(size=1.05, thick=0.95, height=0.118)

    def head_shape(self):
        u, hc = self.u, self.hc
        at = lambda x, y, z: hc + v3(x, y, z) * u
        h = ellipsoid(at(0, 0.030, 0.010), v3(0.500, 0.445, 0.425) * u)
        h = h.join(ellipsoid(at(0, -0.225, -0.060), v3(0.315, 0.205, 0.290) * u), 0.10 * u)                                            # the bare face stands out a little
        h = h.join(ellipsoid(at(0, -0.355, -0.185), v3(0.190, 0.105, 0.110) * u), 0.09 * u)
        return h.join(ellipsoid(at(0, -0.330, -0.335), v3(0.165, 0.110, 0.070) * u), 0.06 * u)

    def trunk(self):
        u = self.u
        s = ellipsoid(v3(0, 0.040, 0.600) * u, v3(0.560, 0.475, 0.520) * u)
        return s.join(ellipsoid(v3(0, 0.030, 1.060) * u, v3(0.475, 0.395, 0.380) * u), 0.26 * u)

    def teeth(self):
        return [(0.12, 0.022, 0.022), (0.36, 0.019, 0.018), (0.60, 0.0215, -0.068)]

    def oval(self, P):
        """1 at the edge of the bare face: two rounds for the eyes, one for the mouth."""
        u, hc = self.u, self.hc
        x, z = np.abs(P[:, 0]) / u, (P[:, 2] - hc[2]) / u
        return np.minimum(np.hypot((x - 0.13) / 0.200, (z - 0.030) / 0.215), np.hypot(x / 0.300, (z + 0.190) / 0.215)) + 0.030 * noise3(P.astype(F32), 9 / u, 3)

    def naked(self, P):
        return smoothstep(1.04, 0.94, self.oval(P)) * smoothstep(-0.08 * self.u, -0.20 * self.u, P[:, 1])

    # ------------------------------------------------------------ mitts and big feet of thick blue skin
    PADS = 0.0

    def fingers(self):
        """A thumb and two heavy fingers."""
        d, W, hs = self.fo_dir, self.wrist, self.hs
        n = unit(v3(-1, -0.15, 0.0) - d * (v3(-1, -0.15, 0.0) @ d))
        a = unit(np.cross(n, d))
        a = -a if a[1] > 0 else a
        self.palm, self.across = n, a
        bend = lambda q: unit(d * np.cos(np.radians(q)) + n * np.sin(np.radians(q)))
        kn = W + d * hs * 0.50
        return [("th", W + d * hs * 0.25 + a * hs * 0.25 + n * hs * 0.07, unit(a * 0.80 + d * 0.62 + n * 0.26), unit(a * 0.38 + d * 0.88 + n * 0.30), hs * 0.40),
                ("ix", kn + a * hs * 0.175, unit(bend(8) + a * 0.13), unit(bend(26) + a * 0.05), hs * 0.50),
                ("fg", kn - a * hs * 0.165 - d * hs * 0.03, unit(bend(10) - a * 0.15), unit(bend(30) - a * 0.05), hs * 0.47)]

    def digits(self):
        if not hasattr(self, "_digits"):
            self._digits = []
            for tag, b, d1, d2, ln in self.fingers():
                j = b + d1 * ln * 0.52
                back = -self.palm if tag != "th" else unit(-self.palm + 0.55 * self.across)
                self._digits.append((tag, Digit(b, j, j + d2 * ln * 0.48, self.hs * (0.158 if tag != "th" else 0.146), back)))
        return self._digits

    def finger_shapes(self, r=0.0):
        return [(tag, q.p, q.j, q.t, q.shape) for tag, q in self.digits()]

    def hand_shape(self):
        d, W, hs, n, a = self.fo_dir, self.wrist, self.hs, self.palm, self.across
        R = np.stack([a, d, n], 1).astype(F32)
        s = ellipsoid(W + d * hs * 0.30, v3(0.33, 0.33, 0.215) * hs, R).join(round_cone(W - d * hs * 0.42, W + d * hs * 0.10, self.ra * 0.62, hs * 0.215), 0.10 * hs)
        for _, q in self.digits():
            s = s.join(q.shape, 0.055 * hs)
        s = s.join(ellipsoid(W + d * hs * 0.25 + a * hs * 0.17 + n * hs * 0.13, v3(0.145, 0.205, 0.115) * hs, R @ core_rot(0, 0, -24)), 0.04 * hs)                                    # the balls of the hand
        return s.join(ellipsoid(W + d * hs * 0.27 - a * hs * 0.16 + n * hs * 0.13, v3(0.125, 0.225, 0.100) * hs, R @ core_rot(0, 0, 8)), 0.04 * hs)

    def hand_lines(self, P):
        """Two lines across the palm and little folds at the wrist."""
        d, W, hs, n, a = self.fo_dir, self.wrist, self.hs, self.palm, self.across
        q = (np.asarray(P, F32) - W) / hs
        x, y, z = q @ a, q @ d, q @ n
        dent = lambda v, wd: np.exp(-(v / wd) ** 2)
        inner = smoothstep(0.08, 0.15, z) * smoothstep(0.36, 0.26, np.abs(x)) * smoothstep(0.60, 0.50, y)
        wob = 0.012 * noise3(np.asarray(P, F32), 9 / hs, 4)
        out = inner * np.maximum(0.90 * dent(y - 0.455 - 0.50 * x * x - 0.06 * x + wob, 0.014), 0.80 * dent(y - 0.375 + 0.42 * x + 1.1 * x * x + wob, 0.014))
        back = smoothstep(-0.05, -0.14, z)
        rows = np.maximum(np.maximum(dent(y - 0.02 + 0.25 * x * x + wob, 0.016), 0.8 * dent(y - 0.075 + 0.35 * x * x + wob, 0.015)), 0.6 * dent(y - 0.130 + 0.40 * x * x + wob, 0.015))
        return np.maximum(out, 0.55 * back * rows)

    def skin_blue(self, V, folds, digits, tip):
        """Blue, darker towards the tips, in the folds and between the fingers, paler on the knuckles."""
        r = digits[0].r
        D = np.sort(np.stack([q.shape(V.astype(F32)) for q in digits], 1), 1)
        between = smoothstep(0.42 * r, 0.02 * r, D[:, 1])
        knuckle = np.max([np.exp(-(np.linalg.norm(V - q.j - q.bm * 0.95 * r, axis=1) / (0.55 * r)) ** 2) for q in digits] + [0.8 * np.exp(-(np.linalg.norm(V - q.p - q.b1 * 1.05 * r, axis=1) / (0.60 * r)) ** 2) for q in digits], 0)
        n = noise3(V.astype(F32), 7 / self.u, 12)
        c = _mix(np.tile(C(self.spec["coat"]) * 0.92, (len(V), 1)), C("#3a6f9f"), np.clip(0.55 * tip + 0.16 * n, 0, 1))
        c = _mix(c, C("#8fbfe0"), 0.42 * knuckle)
        return np.clip(_mix(c, C("#1c3a5c"), np.clip(0.72 * folds(V) + 0.55 * between, 0, 0.88)), 0, 1)

    def arm_solid(self):
        self.fingers()
        S, E, W, r, u = self.shoulder, self.elbow, self.wrist, self.ra, self.u
        return round_cone(S - self.up_dir * 0.04 * u, E, r * 1.12, r * 0.94).join(round_cone(E, W + self.fo_dir * 0.01 * u, r * 0.94, r * 0.76), 0.03 * u)

    def arms(self, mat):
        super().arms(mat)
        u, hs, W, d, n, a = self.u, self.hs, self.wrist, self.fo_dir, self.palm, self.across
        D = [q for _, q in self.digits()]
        claws = join([q.claw(0.62, 0.38) for q in D])
        solid, folds = folded(self.hand_shape().cut(join([q.claw(0.62, 0.38, 0.03) for q in D]), 0.16 * D[0].r), D, 0.115 * D[0].r, self.hand_lines)
        V, Q = polygonize(solid, 0.0054 * u)
        m, w = leather(f"{self.name}_leather", u=u), self.arm_weights(V)
        tip = lambda P: np.max([smoothstep(-1.0, 0.8, (P - q.t) @ q.e2 / q.r) * smoothstep(0.5, 0.1, q.shape(P.astype(F32)) / q.r) for q in D], 0)
        colour = self.skin_blue(V, folds, D, tip(V))
        VC, QC = polygonize(claws, 0.0046 * u)
        horn = keratin(f"{self.name}_claws", 0.50, 0.10, 60, 0.45, u=u)

        def back(P):
            """The back of the hand and the first half of the fingers."""
            q = (P - W) / hs
            one = smoothstep(0.03, -0.07, q @ n) * smoothstep(0.62, 0.50, q @ d)
            for g in D:
                s = (P - g.p) @ g.e1 / np.linalg.norm(g.j - g.p)
                one = np.maximum(one, smoothstep(0.05, 0.45, (P - g.p) @ g.b1 / g.r) * smoothstep(0.86, 0.52, s) * smoothstep(-0.4, 0.0, s) * (g.shape(P.astype(F32)) < 0.12 * g.r))
            return one * (1 - 0.65 * folds(P))
        length = lambda P: 0.105 - 0.068 * smoothstep(0.05, 0.62, ((P - W) @ d) / hs)
        frost = lambda P: _mix(np.tile(C(self.spec["light"]), (len(P), 1)), C(self.spec["coat2"]), np.clip(0.35 + 0.5 * noise3(P.astype(F32), 9 / u, 2) + 0.45 * smoothstep(0.35, 0.8, ((P - W) @ d) / hs), 0, 1))
        frame = np.stack([a * 0.62, d * 1.45, n], 1) / u
        for side in "LR":
            o = self.solid("hand", V, Q, m, w, colour=colour, side=side)
            core.set_attr(o.data, "grain", (V - W) @ frame, "FLOAT_VECTOR")
            self.coat("hand", o, V, Q, 5200, length, d - n * 0.10, frost, back, lift=0.36, side=side, clumps=((26, 0.4, 1.2), (8, 0.4, 1.5)))
            self.solid("nail", VC, QC, horn, self.claw_weights(VC), colour=self.claw_colour(VC, D), side=side)

    def claw_colour(self, V, D):
        s = np.max([np.where(np.linalg.norm(V - q.t, axis=1) < 3.2 * q.r, (V - q.t) @ q.e2 / q.r, -9) for q in D], 0)
        return _mix(np.tile(C("#7d7c80"), (len(V), 1)), C("#34373f"), smoothstep(0.4, 1.3, s))

    def toes(self):
        u, fx, (w, ln, h) = self.u, self.foot_x, self.m["paw"]
        out = []
        for i, (x, g, l, r) in enumerate(((-0.62, -9, 1.06, 0.078), (0.02, 3, 1.12, 0.074), (0.62, 17, 0.98, 0.070))):                                               # from the big toe outwards
            q = v3(np.sin(np.radians(g)), -np.cos(np.radians(g)), 0)
            p = v3(fx + (0.02 + x * w) * u, -0.50 * ln * u, 0.60 * h * u)
            j = p + q * 0.34 * l * ln * u + v3(0, 0, 0.020 * u)
            out.append(Digit(p, j, j + q * 0.28 * l * ln * u - v3(0, 0, 0.034 * u), r * u, v3(0, 0, 1), tip=0.80, root=0.4))
        return out

    def foot_shape(self):
        u, fx, (w, ln, h) = self.u, self.foot_x, self.m["paw"]
        s = ellipsoid((fx + 0.005 * u, -0.26 * ln * u, h * 0.50 * u), v3(w * 0.96, ln * 0.62, h * 0.62) * u, (0, 0, 5)).join(round_cone(self.foot, (fx, 0.02 * u, 0.5 * h * u), self.rl * 0.72, self.rl * 0.74), 0.08 * u)
        for q in self._toes:
            s = s.join(q.shape, 0.026 * u)
        return s

    def feet(self, mat):
        u, fx = self.u, self.foot_x
        D = self._toes = self.toes()
        claws = join([q.claw(0.58, 0.40) for q in D])
        between = lambda P: 0.5 * np.exp(-(((np.asarray(P)[:, 1] + 0.115 * u + 0.35 * (np.asarray(P)[:, 0] - fx) ** 2 / u) / (0.012 * u)) ** 2)) * smoothstep(0.09 * u, 0.13 * u, np.asarray(P)[:, 2])
        solid, folds = folded(self.foot_shape().cut(join([q.claw(0.58, 0.40, 0.03) for q in D]), 0.16 * D[0].r), D, 0.115 * D[0].r, between)
        V, Q = polygonize(keep_below(solid, (0, 0, 0), (0, 0, -1), 0.02 * u), 0.0058 * u)
        front = lambda P: np.max([smoothstep(-1.2, 0.8, (P - q.t) @ q.e2 / q.r) for q in D], 0)
        colour = _mix(self.skin_blue(V, folds, D, front(V)), C("#2f5a86"), 0.6 * smoothstep(0.045 * u, 0.012 * u, V[:, 2]))
        m, horn = leather(f"{self.name}_leather", u=u), keratin(f"{self.name}_claws", 0.50, 0.10, 60, 0.45, u=u)
        VC, QC = polygonize(keep_below(claws, (0, 0, 0.002 * u), (0, 0, -1)), 0.0052 * u)
        y1 = D[1].j[1]

        def fur_on(P):
            top = smoothstep(0.045 * u, 0.080 * u, P[:, 2])
            return top * smoothstep(y1 + 0.005 * u, y1 + 0.055 * u, P[:, 1]) * (1 - 0.65 * folds(P))
        for side in "LR":
            o = self.solid("foot", V, Q, m, bone="foot.*", colour=colour, side=side)
            core.set_attr(o.data, "grain", V * [0.62, 1.45, 1.0] / u, "FLOAT_VECTOR")
            self.coat("foot", o, V, Q, 7500, lambda P: 0.040 + 0.120 * smoothstep(y1, 0.02 * u, P[:, 1]), v3(0, -1.0, -0.45), lambda P: self.limb_colour(P, np.full(len(P), 0.9), True), fur_on, lift=0.36, side=side, bound=False)
            self.solid("claw", VC, QC, horn, bone="foot.*", colour=self.claw_colour(VC, D), side=side)

    def paw_bare(self, P, t, leg=False):
        return np.zeros(len(P))

    def faceward(self, P):
        return smoothstep(1.45, 1.02, self.oval(P)) * smoothstep(-0.05 * self.u, -0.22 * self.u, P[:, 1])

    def coat_colour(self, P):
        u, hc, s = self.u, self.hc, self.spec
        z, zb, n = (P[:, 2] - hc[2]) / u, P[:, 2] / u, fbm(P / u, 1.9, 2, seed=5)
        c = _mix(np.tile(C(s["light"]), (len(P), 1)), C(s["coat2"]), np.clip(0.12 + 0.75 * n + 0.42 * smoothstep(0.75, 0.15, zb), 0, 0.85))
        warm = np.exp(-(((np.abs(P[:, 0]) / u - 0.245) / 0.085) ** 2 + ((z + 0.130) / 0.070) ** 2))                                      # shy: the cheeks glow
        f = _mix(np.tile(C(s["coat"]), (len(P), 1)), C("#9fd0ee"), 0.45 * smoothstep(0.05, -0.25, z))
        f = _mix(f, C("#c77f9a"), 0.60 * warm) * (1 + 0.10 * noise3(P.astype(F32), 22 / u, 8))[:, None]
        return np.clip(_mix(c, f, self.naked(P)), 0, 1)

    def fur_flow(self, P):
        """Combed away from the face all round; everything else hangs."""
        u, fl = self.u, super().fur_flow(P)
        f = (smoothstep(2.3, 1.2, self.oval(P)) * smoothstep(0.02 * u, -0.16 * u, P[:, 1]))[:, None]
        out = unit((P - (self.hc + v3(0, -0.10, -0.06) * u)) * [1.0, 0.5, 1.0]) + v3(0, 0.15, -0.30)
        return (fl * (1 - f) + unit(out) * f).astype(F32)

    def limb_colour(self, P, t, leg=False):
        return _mix(np.tile(C(self.spec["light"]), (len(P), 1)), C(self.spec["coat2"]), np.clip(0.15 + 0.7 * fbm(P / self.u, 1.9, 2, seed=5) + 0.45 * smoothstep(0.5, 1.0, t), 0, 0.85))

    def lid_colour(self):
        return C(self.spec["coat"]) * 0.92

    def details(self, mat):
        super().details(mat)
        self.horns_ringed([(0.255, 0.02, 0.315), (0.375, 0.00, 0.430), (0.415, -0.03, 0.570), (0.375, -0.08, 0.690)], 0.066, 0.016, "#7b6748", "#e0d2ac", 7)


# ================================================================ Rex and Scorch

def scales(name="Scales", rough=0.52, sss=0.20, u=0.45, glow=False):
    """Hide of a reptile: horny scales of two sizes with darker gaps, no two alike, matt with a little light that goes in.
    Attributes: scales (0 smooth lips and lids .. 1), large (where the big ones are), glow (warm light from inside)."""
    m, g = material(name)
    if g is None:
        return m
    p = g.vmath("SCALE", g.attr("rest", "Vector"), scale=1 / u)
    q = g.vmath("ADD", p, g.vmath("SCALE", g.vmath("SUBTRACT", g.noise(2.5, 2, 0.5, p, color=True), (0.5, 0.5, 0.5)), scale=0.10))
    edge = lambda s: g.node("ShaderNodeTexVoronoi", {"Scale": s, "Vector": q, "Randomness": 0.78}, feature="DISTANCE_TO_EDGE").outputs[0]
    cell = lambda s: g.sep(g.node("ShaderNodeTexVoronoi", {"Scale": s, "Vector": q, "Randomness": 0.78}).outputs["Color"])[0]
    w = g.range(g.math("ADD", g.attr("large", "Fac"), g.math("MULTIPLY", g.math("SUBTRACT", g.noise(2.1, 3, 0.5, p), 0.5), 0.9)), 0.42, 0.58, 0.0, 1.0, smooth=True)
    e, r, sc = g.mixf(w, edge(44.0), edge(21.0)), g.mixf(w, cell(44.0), cell(21.0)), g.attr("scales", "Fac")
    fine, big = g.noise(150.0, 3, 0.6, p), g.noise(4.0, 3, 0.6, p)
    k = g.math("MULTIPLY", g.range(e, 0.012, 0.11, 0.46, 1.0, smooth=True), g.range(r, 0.0, 1.0, 0.84, 1.15))
    col = g.vmath("SCALE", g.attr("skin"), scale=g.math("MULTIPLY", g.mixf(sc, 1.0, k), g.range(big, 0.30, 0.70, 0.90, 1.08)))
    dome = g.range(e, 0.0, 0.30, 0.0, 1.0, smooth=True)
    h = g.math("ADD", g.math("MULTIPLY", dome, sc), g.math("MULTIPLY", fine, 0.10))
    more = {"Emission Color": g.vmath("MULTIPLY", g.attr("skin"), (1.0, 0.62, 0.30)), "Emission Strength": g.math("MULTIPLY", g.attr("glow", "Fac"), 0.42)} if glow else {}
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": g.range(dome, 0.0, 1.0, rough + 0.20, rough + 0.03), "Subsurface Weight": sss, "Subsurface Scale": 0.030 * u,
                                            "Subsurface Radius": (1.0, 0.45, 0.25), "Specular IOR Level": 0.27, "Normal": g.bump(h, 0.55, 0.0062 * u)} | more)
    g.out(b)
    return m


def wing_skin(name="WingSkin", u=0.45):
    """Thin skin between the bones of a wing: light shines through, veins run outwards ('grain': place between two bones, along them, which pair)."""
    m, g = material(name)
    if g is None:
        return m
    a = g.attr("grain", "Vector")
    q = g.vmath("ADD", a, g.vmath("SCALE", g.noise(3.0, 3, 0.6, a, color=True), scale=0.22))
    vein = lambda s, w: g.range(g.node("ShaderNodeTexVoronoi", {"Scale": s, "Vector": q, "Randomness": 1.0}, feature="DISTANCE_TO_EDGE").outputs[0], 0.0, w, 0.0, 1.0, smooth=True)
    v = g.math("MULTIPLY", g.range(vein(1.0, 0.055), 0, 1, 0.50, 1.0), g.range(vein(2.6, 0.050), 0, 1, 0.78, 1.0))
    col = g.vmath("SCALE", g.attr("skin"), scale=g.math("MULTIPLY", v, g.range(g.noise(5.0, 3, 0.6, a), 0.3, 0.7, 0.86, 1.10)))
    n = g.bump(g.math("ADD", g.math("MULTIPLY", v, -0.7), g.math("MULTIPLY", g.noise(26.0, 3, 0.6, a), 0.3)), 0.45, 0.006 * u)
    b = g.node("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": 0.50, "Specular IOR Level": 0.35, "Sheen Weight": 0.10, "Normal": n})
    t = g.node("ShaderNodeBsdfTranslucent", {"Color": g.vmath("MINIMUM", g.vmath("MULTIPLY", col, (1.75, 1.35, 1.10)), (0.95, 0.95, 0.95)), "Normal": n})
    g.out(g.mixs(0.50, b, t))
    return m


class Reptile(Beast):
    """Hide instead of fur, and one skin from the snout to the tip of the tail: arms, legs and tail grow out of the trunk, plates lie on the belly, scutes stand on the back."""
    M = dict(mouth_s=1.35, jaw=0.34, seat=0.20, relax=0.36, press=0.6)
    CLAWS = ("#5a4a3c", "#e9dcc0")
    PLATE = dict(long=0.60, thick=0.036, lean=0.24, point=0.45)           # length along the back, half thickness, lean to the back, how pointed (all shares of the height)
    HEAD_PLATES = ()                                                       # (degrees over the head from the face backwards, height)
    BACK_PLATES = ()                                                       # (height above the ground in heads, height)
    TAIL_PLATES = ()                                                       # (place along the tail 0..1, height)
    BELLY = ([0.20, 0.36, 0.62, 0.86, 1.08, 1.26, 1.45], [0.110, 0.225, 0.290, 0.255, 0.190, 0.150, 0.140])
    STUDS = (0.016, 0.034, 130)

    def rows(self, z):
        return z / 0.098

    # ------------------------------------------------------------ hands and feet
    fingers, digits, finger_shapes, toes = Yeti.fingers, Yeti.digits, Yeti.finger_shapes, Yeti.toes

    def hand_shape(self):
        d, W, hs = self.fo_dir, self.wrist, self.hs
        s = ellipsoid(W + d * hs * 0.30, v3(0.31, 0.32, 0.21) * hs, np.stack([self.across, d, self.palm], 1).astype(F32))
        s = s.join(round_cone(W - d * hs * 0.45, W + d * hs * 0.10, self.ra * 0.70, hs * 0.20), 0.09 * hs)
        for _, q in self.digits():
            s = s.join(q.shape, 0.05 * hs)
        return s

    def foot_shape(self):
        self._toes = self.toes()
        return keep_below(Yeti.foot_shape(self), (0, 0, 0), (0, 0, -1), 0.02 * self.u)

    def haunch(self):
        """The thigh of an animal that sits back on its tail."""
        u, T, K = self.u, self.hip, self.knee
        return ellipsoid((T + K) / 2 + v3(0.015, 0.045, 0.060) * u, v3(self.rl * 1.06, self.rl * 1.42, self.rl * 1.45), (16, 0, -6)).join(self.leg_shape(), 0.05 * u)

    def tail_solid(self):
        T, X = self.TAIL, None
        X = self.tail_line = spline_(self.tail_points(), 26)
        self.tail_r = np.interp(np.linspace(0, 1, 26), *zip(*T["r"])) * self.u
        return tube(X, self.tail_r, 0.02 * self.u)

    def tail_place(self, P):
        """Along the tail (0..1), nearest point of its middle line, direction there."""
        X = self.tail_line
        A, B = X[:-1], X[1:] - X[:-1]
        k, f = np.empty(len(P), int), np.empty(len(P))
        for i in range(0, len(P), 20000):
            q = np.asarray(P[i:i + 20000], float)[:, None] - A[None]
            t = np.clip((q * B).sum(-1) / (B * B).sum(-1), 0, 1)
            j = ((q - t[..., None] * B) ** 2).sum(-1).argmin(1)
            k[i:i + 20000], f[i:i + 20000] = j, t[np.arange(len(j)), j]
        return (k + f) / (len(X) - 1), A[k] + f[:, None] * B[k], unit(B[k])

    # ------------------------------------------------------------ the solid, all in one piece
    def whole(self):
        u = self.u
        self.fingers()
        self.head = self.head_shape()
        self.middle = self.head.join(self.trunk(), self.m["blend"] * u)
        S, E, r = self.shoulder, self.elbow, self.ra
        upper = round_cone(S - self.up_dir * 0.03 * u, S + (E - S) * 0.75, r * 1.20, r * 0.98)
        self.arm1, self.leg1, self.tail1 = both(Beast.arm_solid(self)), both(self.haunch()), self.tail_solid()
        self.foot1 = both(self.foot_shape())
        s = self.middle.join(self.tail1, 0.20 * u).join(self.leg1, 0.09 * u).join(self.foot1, 0.035 * u).join(both(upper), 0.050 * u).join(self.arm1, 0.010 * u)
        self.smooth = s
        self.ridge_line(s)
        self.place_studs(s)
        f = s.fn

        def fn(P):
            d = f(P)
            k = np.nonzero(np.abs(d) < 0.07 * u)[0]
            if len(k):
                d = d.copy()
                d[k] -= (self.relief(P[k]) * u).astype(F32)
            return d
        return Shape(fn, s.lo - 0.02 * u, s.hi + 0.02 * u)

    def ridge_line(self, s):
        """The line along the back, from the forehead to the tip of the tail, and the scutes on it."""
        u, hc, out = self.u, self.hc, []
        seen = lambda c, d: _ray(s, c + d * 1.6 * u, -d)
        c0 = hc + v3(0, 0.05, 0.02) * u
        head = [(a, h) for a, h in self.HEAD_PLATES]
        P = [(seen(c0, v3(0, -np.cos(np.radians(a)), np.sin(np.radians(a)))), h) for a, h in head]
        P += [(seen(v3(0, 0.02 * u, z * u), unit(v3(0, 1, 0.12))), h) for z, h in self.BACK_PLATES]
        for t, h in self.TAIL_PLATES:
            i = t * (len(self.tail_line) - 1)
            x = np.array([np.interp(i, np.arange(len(self.tail_line)), self.tail_line[:, k]) for k in range(3)])
            d = self.tail_line[min(int(i) + 1, len(self.tail_line) - 1)] - self.tail_line[max(int(i) - 1, 0)]
            up = unit(v3(0, 0, 1) - unit(d) * unit(d)[2])
            P.append((_ray(s, x + up * 0.5 * u, -up), h))
        X = np.array([p for p, _ in P])
        self.scutes = [(p, h * u) for p, h in P]
        first, last = X[0] + (X[0] - X[1]) * 1.2, self.tail_line[-1]
        X = spline_(np.concatenate([[first], X, [last]]), 240)
        self.ridge, self.ridge_s = X, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]) / u

    def from_ridge(self, P):
        """(place along the line of the back, distance from it) in head heights."""
        k, d = np.empty(len(P), int), np.empty(len(P))
        for i in range(0, len(P), 20000):
            q = ((np.asarray(P[i:i + 20000], float)[:, None] - self.ridge[None]) ** 2).sum(-1)
            k[i:i + 20000] = j = q.argmin(1)
            d[i:i + 20000] = np.sqrt(q[np.arange(len(j)), j])
        return self.ridge_s[k], d / self.u

    def place_studs(self, s):
        """Raised round scales on the shoulders, thighs, flanks and beside the back, thinned out so that none touch."""
        u, (r0, r1, n) = self.u, self.STUDS
        rng = np.random.default_rng(11)
        P = (rng.uniform([0.0, s.lo[1], 0.16 * u], [0.62 * u, s.hi[1], s.hi[2]], (9000, 3))).astype(F32)
        e = 0.004 * u
        for _ in range(9):
            d = s(P)
            g = np.stack([s(P + np.eye(3, dtype=F32)[i] * e) - s(P - np.eye(3, dtype=F32)[i] * e) for i in range(3)], -1)
            P = (P - unit(g) * np.clip(d, -0.15 * u, 0.15 * u)[:, None]).astype(F32)
        P = P[(np.abs(s(P)) < 0.004 * u) & (P[:, 0] > 0.03 * u) & (P[:, 2] > 0.14 * u)]
        P = P[rng.random(len(P)) < np.clip(self.stud_mask(P), 0, 1)]
        keep, rad = np.zeros((0, 3), F32), []
        for p in P:
            r = rng.uniform(r0, r1) ** 1.0 * u
            if not len(keep) or (np.linalg.norm(keep - p, axis=1) > 1.10 * (np.array(rad) + r)).all():
                keep, rad = np.concatenate([keep, p[None]]), rad + [r]
            if len(rad) >= n:
                break
        self.stud_at, self.stud_r = keep, np.array(rad, F32)

    def stud_mask(self, P):
        """How likely a raised scale is at a place: near the back, on shoulders and thighs; not in the face, on the belly and on hands and feet."""
        u = self.u
        _, d = self.from_ridge(P)
        face = smoothstep(self.hc[2] - 0.36 * u, self.hc[2] - 0.20 * u, P[:, 2]) * smoothstep(0.10 * u, -0.04 * u, P[:, 1])
        front = smoothstep(-0.02 * u, -0.10 * u, P[:, 1]) * smoothstep(0.30 * u, 0.24 * u, P[:, 0])
        hand = smoothstep(0.030 * u, 0.0, self.arm1(P)) * (self.along_arm(P) > 0.45)
        return np.clip(smoothstep(0.62, 0.16, d) * 0.8 + 0.25, 0, 1) * (1 - face) * (1 - front) * (1 - hand) * smoothstep(0.045, 0.09, d)

    def studs(self, P):
        u, X, r = self.u, self.stud_at, self.stud_r
        out = np.zeros(len(P), F32)
        if not len(X):
            return out
        Q = np.concatenate([np.abs(P[:, :1]), P[:, 1:]], 1).astype(F32)
        for i in range(0, len(Q), 60000):
            q = Q[i:i + 60000]
            d = np.sqrt(np.maximum((q * q).sum(1)[:, None] + (X * X).sum(1)[None] - 2 * q @ X.T, 0)) / r[None]
            j = d.argmin(1)
            d = d[np.arange(len(j)), j]
            out[i:i + 60000] = np.sqrt(np.clip(1 - d * d, 0, 1)) * smoothstep(1.0, 0.86, d) * r[j] / u
        return out

    def belly(self, P):
        """(share of the belly plates 0..1, place within one plate 0..1 from its lower edge up)"""
        u = self.u
        x, z = np.abs(P[:, 0]) / u, P[:, 2] / u
        half = np.interp(z, *self.BELLY)
        k = smoothstep(1.09, 0.91, x / half) * smoothstep(0.06, -0.06, P[:, 1] / u) * smoothstep(0.17, 0.25, z) * smoothstep(0.050 * u, 0.012 * u, self.middle(np.asarray(P, F32))) * smoothstep(self.hc[2] / u - 0.31, self.hc[2] / u - 0.40, z)
        return k, (self.rows(z) + 0.42 * (x / half) ** 2) % 1.0

    def relief(self, P):
        b, f = self.belly(P)
        dent = np.exp(-(np.minimum(f, 1 - f) / 0.135) ** 2)
        over = 1 - f - smoothstep(0.26, 0.0, f)                          # 0 at both ends: a step between two plates would tear the skin
        t, X, D = self.tail_place(P)
        near = smoothstep(0.05 * self.u, 0.0, self.tail1(P.astype(F32))) * smoothstep(0.22, 0.34, t)
        g = (t * 21) % 1.0
        low = smoothstep(0.35, 0.70, (X - P)[:, 2] / (np.linalg.norm(P - X, axis=1) + 1e-6)) * near
        ring = np.exp(-(np.minimum(g, 1 - g) / 0.10) ** 2)
        b = b * smoothstep(self.hc[2] - 0.42 * self.u, self.hc[2] - 0.53 * self.u, P[:, 2])
        return b * (0.010 + 0.0065 * over - 0.0115 * dent) + low * (0.005 - 0.011 * ring) + 0.62 * self.studs(P) * (1 - b)

    # ------------------------------------------------------------ which bone moves what
    def body_weights(self, V):
        u, P = self.u, V.astype(F32)
        L = np.concatenate([np.abs(P[:, :1]), P[:, 1:]], 1)
        B, dB = Figure.body_weights(self, V), self.middle(P)
        ta = self.along_arm(L)
        ka = np.interp(ta, [0.02, 0.12, 0.24, 0.40], [0.062, 0.045, 0.018, 0.006]) * u
        a = smoothstep(ka, -ka, self.arm1(P) - dB) * smoothstep(-0.30, 0.02, ta)
        dL = np.minimum(self.leg1(P), self.foot1(P))
        l = smoothstep(0.075 * u, -0.075 * u, dL - np.minimum(dB, self.tail1(P))) * (1 - a)
        t = smoothstep(0.09 * u, -0.09 * u, self.tail1(P) - np.minimum(dB, dL)) * smoothstep(0.05 * u, 0.22 * u, P[:, 1]) * (1 - a) * (1 - l)
        out = {k: w * (1 - a - l - t) for k, w in B.items()}
        AW, LW = self.arm_weights(L), self.leg_weights(L)
        ft = smoothstep(self.ankle + 0.055 * u, self.ankle - 0.045 * u, L[:, 2])
        for side, on in (("L", V[:, 0] >= 0), ("R", V[:, 0] < 0)):
            for k, w in AW.items():
                out[k.replace("*", side)] = w * a * on
            out["hips"] = out["hips"] + LW["hips"] * l * on
            out[f"leg.{side}"], out[f"shin.{side}"], out[f"foot.{side}"] = LW["leg.*"] * l * on, LW["shin.*"] * l * on * (1 - ft), LW["shin.*"] * l * on * ft
        m = len(self.TAIL["at"]) - 1
        x = np.clip(self.tail_place(V)[0] * m, 0, m - 1e-6)
        for i in range(m):
            w = (smoothstep(i - 0.35, i + 0.35, x) if i else np.ones(len(x))) - (smoothstep(i + 0.65, i + 1.35, x) if i < m - 1 else 0)
            out["tail" + (str(i + 1) if i else "")] = w * t
        return {k: np.clip(w, 0, 1).astype(F32) for k, w in out.items()}

    def make_skin(self):
        return scales(f"{self.name}_hide", u=self.u, glow=bool(self.spec.get("throat")))

    def skin_attrs(self):
        u = self.u

        def rough(P):
            b, _ = self.belly(P)
            q = self.lip.to(P)
            lip = np.exp(-(q[:, 2] / (0.055 * u)) ** 2) * (np.abs(q[:, 0]) < 1.25 * self.lip.w) * (np.abs(q[:, 1]) < 0.12 * u)
            eye = np.linalg.norm((np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], -1) - self.eye) / (np.array(self.eye_stretch) * self.eye_r), axis=1)
            hand = smoothstep(0.015 * u, 0.0, self.arm1(P.astype(F32))) * smoothstep(1.0, 1.15, self.along_arm(np.concatenate([np.abs(P[:, :1]), P[:, 1:]], 1)))
            face = smoothstep(-0.10 * u, -0.40 * u, P[:, 1]) * (P[:, 2] > self.hc[2] - 0.45 * u)
            return np.clip((1 - 0.85 * b) * (1 - 0.9 * lip) * smoothstep(1.05, 1.45, eye) * (1 - 0.45 * hand) * (1 - 0.35 * face), 0, 1).astype(F32)

        def large(P):
            _, d = self.from_ridge(P)
            return np.clip(smoothstep(0.60, 0.20, d) * smoothstep(-0.25 * u, -0.05 * u, P[:, 1]), 0, 1).astype(F32)
        out = dict(scales=rough, large=large)
        if self.spec.get("throat"):
            out["glow"] = lambda P: self.throat(P).astype(F32)
        return out

    def limbs(self, mat):
        """Everything is in the skin already; only the claws are pieces of their own."""
        u, D, T = self.u, [q for _, q in self.digits()], self._toes
        horn, (dark, light) = keratin(f"{self.name}_claws", 0.38, 0.14, 60, 0.35, u=u), self.CLAWS

        def colour(V, D):
            s = np.max([np.where(np.linalg.norm(V - q.t, axis=1) < 3.2 * q.r, (V - q.t) @ q.e2 / q.r, -9) for q in D], 0)
            return _mix(np.tile(C(dark), (len(V), 1)), C(light), smoothstep(0.3, 1.5, s))
        VC, QC = polygonize(join([q.claw(0.95, 0.46) for q in D]), 0.0058 * u)
        VT, QT = polygonize(keep_below(join([q.claw(0.82, 0.50) for q in T]), (0, 0, 0.002 * u), (0, 0, -1)), 0.0064 * u)
        for side in "LR":
            self.solid("nail", VC, QC, horn, self.claw_weights(VC), colour=colour(VC, D), side=side)
            self.solid("claw", VT, QT, horn, bone="foot.*", colour=colour(VT, T), side=side)

    def tail(self, mat):
        self.plates()

    def plates(self):
        """A row of horny scutes from the forehead to the tip of the tail; each stands on the bones of the skin below it."""
        u, k, c = self.u, self.PLATE, self.spec["plate_colours"]
        VV, QQ, CC, BB, n0 = [], [], [], [], 0
        for i, (p, h) in enumerate(self.scutes):
            e = 0.01 * u
            n = np.array([0.0] + [float(self.smooth((p + np.eye(3)[a] * e)[None].astype(F32))[0] - self.smooth((p - np.eye(3)[a] * e)[None].astype(F32))[0]) for a in (1, 2)])
            n = unit(n)
            j = int(np.linalg.norm(self.ridge - p, axis=1).argmin())
            b = unit(self.ridge[min(j + 3, len(self.ridge) - 1)] - self.ridge[max(j - 3, 0)])
            b = unit(b - n * (b @ n))
            x_ = np.cross(b, n)

            def place(P, p=p, h=h, n=n, b=b, x_=x_):
                q = (np.asarray(P, float) - p) / h
                c = q @ n
                return q @ x_, q @ b - k["lean"] * np.clip(c, 0, None) ** 1.6, c

            def fn(P, h=h, place=place):
                a, q, c = place(P)
                t = np.clip((c + 0.30) / 1.30, 0, 1)
                w = np.maximum(k["long"] * np.clip(1 - np.clip(c, 0, 1) ** (2.2 - 1.2 * k["point"]), 0, 1) ** (0.50 + 0.35 * k["point"]), 0.02)
                th = np.maximum(k["thick"] * u / h * (0.10 + 0.90 * (1 - t) ** 0.80), 0.0052 * u / h)      # a wedge: from the front a point, no finger
                d = (np.sqrt((q / w) ** 2 + (a / th) ** 2) - 1) * np.minimum(w, th)
                return (0.6 * h * np.maximum(d, np.maximum(c - 1, -0.32 - c))).astype(F32)
            box = 1.25 * h
            V, Q = polygonize(Shape(fn, p - box, p + box), max(0.055 * h, 0.0050 * u))
            a, q, cc = place(V)
            w = np.sin(cc * 34 + 3 * q * q) * 0.5 + 0.5                    # lines of growth
            col = _mix(_mix(np.tile(C(c[0]), (len(V), 1)), C(c[1]), smoothstep(0.0, 0.50, cc)), C(c[2]), smoothstep(0.55, 1.0, cc)) * (0.86 + 0.14 * w)[:, None]
            VV.append(V), QQ.append(Q + n0), CC.append(col), BB.append(np.full(len(V), i))
            n0 += len(V)
        V, B = np.concatenate(VV), np.concatenate(BB)
        W = self.body_weights(np.array([p for p, _ in self.scutes], F32))
        self.solid("plates", V, np.concatenate(QQ).astype(np.int32), keratin(f"{self.name}_plates", 0.50, 0.10, 55, 0.35, u=u), {b: w[B] for b, w in W.items() if w.max() > 0}, colour=np.concatenate(CC))
        self.top = max(getattr(self, "top", 0), self.H, float(V[:, 2].max()) + 0.02 * u)

    def brows(self, fur_mat, mat, colour):
        """A few horny scales over each eye instead of hair; they move like brows."""
        s, u = self.spec, self.u
        b = dict(size=1.0, height=0.135, thick=0.8) | s.get("brows", {})
        z, x = self.eye_z + b["height"] * u + 0.25 * self.eye_r, self.eye_x * 1.05
        y = self.front(x, z, self.outside) - 0.004 * u
        self.brow = v3(x, y, z)
        a, c = self.front(x - 0.06 * u, z, self.outside), self.front(x + 0.06 * u, z, self.outside)
        yaw = float(np.degrees(np.arctan2(c - a, 0.12 * u)))
        L, H = 0.105 * b["size"] * u, 0.034 * b["thick"] * u
        shape = None
        for q, k in ((-0.84, 0.70), (-0.42, 0.92), (0.02, 1.0), (0.44, 0.90), (0.84, 0.64)):
            e = ellipsoid((q * L, 0.012 * u * q * q, (0.55 - 0.85 * (q - 0.05) ** 2) * H), v3(0.34 * L, 0.026 * u, H * k), (0, 24 + 16 * q, 0))
            shape = e if shape is None else shape.join(e, 0.010 * u)
        V, Q = polygonize(shape, 0.0062 * u)
        horn = keratin(f"{self.name}_brows", 0.48, 0.14, 60, 0.30, u=u)
        col = np.asarray(colour, F32) * (0.80 + 0.45 * smoothstep(-0.5 * H, 1.2 * H, V[:, 2]))[:, None]
        for side, k in (("L", 1), ("R", -1)):
            o = core.mesh_object(f"{self.name}_brow.{side}", (V * [k, 1, 1]).astype(F32), (Q if k > 0 else Q[:, ::-1]).copy(), self.coll, [horn])
            core.set_attr(o.data, "skin", core.rgba(np.clip(col, 0, 1)), "FLOAT_COLOR")
            core.set_attr(o.data, "rest", V, "FLOAT_VECTOR")
            o.location, o.rotation_euler = (k * x, y, z), (0, 0, np.radians(k * yaw))
            core.bpy.context.view_layer.update()
            core.bone_parent(o, self.arm, "head")

    def nostrils(self):
        """Holes in the two mounds at the end of the snout."""
        x, y, z, r = self.NOSTRIL
        return both(ellipsoid(self.hc + v3(x, y, z) * self.u, v3(0.62, 1.1, 0.80) * r * self.u, (20, 0, 32)))

    def base_colour(self, P):
        """What both have in common: a dark back, bright flanks, pale belly plates, throat, jaw and underside of the tail, dark nostrils."""
        u, s = self.u, self.spec
        P = np.asarray(P, float)
        at, d = self.from_ridge(P)
        n = fbm(P / u, 2.4, 3, seed=5)
        c = _mix(np.tile(C(s["coat"]), (len(P), 1)), C(s["coat2"]), np.clip(smoothstep(0.62, 0.10, d + 0.10 * n) * 0.95, 0, 1))
        c = _mix(c, C(s["flank"]), 0.75 * smoothstep(0.42, 0.85, d + 0.08 * n))
        return c, at, d, n

    def undersides(self, c, P, n):
        u, s, hc = self.u, self.spec, self.hc
        P = np.asarray(P, float)
        b, f = self.belly(P)
        t, X, D = self.tail_place(P)
        low = smoothstep(0.10, 0.62, (X - P)[:, 2] / (np.linalg.norm(P - X, axis=1) + 1e-6) + 0.12 * n) * smoothstep(0.03 * u, 0.0, self.tail1(P.astype(F32))) * smoothstep(0.04, 0.16, t)
        q = self.lip.to(P)
        zl = (P[:, 2] - hc[2]) / u
        wide = np.interp(zl, [-0.62, -0.50, -0.42, -0.34, -0.24], [0.12, 0.15, 0.20, 0.30, 0.42])
        jaw = smoothstep(0.012 * u, -0.045 * u, q[:, 2] + 0.02 * u * n) * smoothstep(-0.02, -0.18, P[:, 1] / u) * smoothstep(-0.60, -0.46, zl) * smoothstep(1.12, 0.78, np.abs(P[:, 0]) / u / wide + 0.12 * n)
        k = np.maximum(np.maximum(smoothstep(0.35, 0.65, b), 0.92 * low), jaw)
        pale = C(s["light"]) * (1 - 0.34 * np.exp(-(np.minimum(f, 1 - f) / 0.10) ** 2) * b)[:, None] * (0.94 + 0.10 * f * b + 0.05 * n)[:, None]
        return _mix(c, pale, k)

    def finish(self, c, P):
        s, u = self.spec, self.u
        hole = self.nostrils()(np.asarray(P, F32))
        c = _mix(c, C("#1c0d0a"), smoothstep(0.012 * u, -0.004 * u, hole))
        sole = smoothstep(0.035 * u, 0.012 * u, P[:, 2]) * (np.asarray(P)[:, 1] < 0.2 * u)
        return np.clip(_mix(c, C(s["light"]) * 0.62, 0.8 * sole), 0, 1)

    def lid_colour(self):
        return C(self.spec["lid_colour"])

    def lids(self, mat):
        """Scales on the lids too, small ones; darker towards the brow."""
        super().lids(mat)
        for side in "LR":
            for tag, up in (("lidU", 1), ("lidD", -1)):
                o = self.coll.objects[f"{self.name}_{tag}.{side}"]
                V = np.empty(len(o.data.vertices) * 3, F32)
                o.data.vertices.foreach_get("co", V)
                V = V.reshape(-1, 3)
                a = np.degrees(np.arctan2(V[:, 2] * up, -V[:, 1]))
                core.set_attr(o.data, "rest", V * self.eye_r * 0.80 + [0.7, 0.3, 0.1], "FLOAT_VECTOR")
                core.set_attr(o.data, "scales", (0.75 * smoothstep(5, 20, a)).astype(F32))
                core.set_attr(o.data, "large", np.zeros(len(V), F32))
                if up > 0:
                    c = _mix(np.tile(self.lid_colour(), (len(V), 1)), C(self.spec["coat2"]), 0.75 * smoothstep(22, 75, a))
                    c = _mix(c, C(self.spec["rim"]), smoothstep(4.0, 0.5, a))
                    core.set_attr(o.data, "skin", core.rgba(np.clip(c, 0, 1)), "FLOAT_COLOR")


def spline_(P, n):
    from .wardrobe import spline
    return spline(np.asarray(P, float), n)


class Dino(Reptile):
    """A sturdy little dinosaur who sits back on a heavy tail: a big blunt snout with a wide grin, tiny arms, broad thighs, a row of orange scutes and dark patches over the back."""
    M = Reptile.M | dict(height=1.0, heads=2.16, neck=1.25, waist=0.70, crotch=0.34, sw=0.40, blend=0.24,
                         shoulder=(0.240, -0.045, 1.050), elbow=(0.435, -0.125, 0.965), wrist=(0.505, -0.305, 0.905), arm=0.078, hand=0.215,
                         hip=(0.228, 0.040, 0.440), knee=(0.262, -0.055, 0.275), ankle=0.135, foot_x=0.255, leg=0.160, paw=(0.170, 0.300, 0.120),
                         eye=0.158, eye_x=0.212, eye_z=0.105, stretch=(1.0, 0.98, 1.08), depth=0.60, cant=-3, splay=13, iris=0.72, mouth_z=-0.245, mouth_w=0.335, mouth_s=1.35, rise=0.075, hinge=(18, 39, 0.205))
    TAIL = dict(at=[(0.0, 0.16, 0.52), (0.0, 0.52, 0.355), (0.02, 0.86, 0.268), (0.09, 1.16, 0.305), (0.22, 1.39, 0.415)], r=[(0, 0.250), (0.22, 0.205), (0.5, 0.135), (0.78, 0.085), (1, 0.038)])
    HEAD_PLATES = ((66, 0.070), (84, 0.100), (102, 0.125), (120, 0.140), (139, 0.150))
    BACK_PLATES = ((1.28, 0.150), (1.10, 0.165), (0.92, 0.170), (0.75, 0.160))
    TAIL_PLATES = ((0.20, 0.145), (0.32, 0.130), (0.44, 0.115), (0.55, 0.100), (0.65, 0.084), (0.75, 0.068), (0.84, 0.052), (0.92, 0.038))
    NOSTRIL = (0.092, -0.752, -0.010, 0.030)
    LOWER = ()                                                            # his chin goes back too far for them
    BROWS = dict(size=1.0, thick=0.95, height=0.128)

    def head_shape(self):
        u, hc = self.u, self.hc
        at = lambda x, y, z: hc + v3(x, y, z) * u
        h = ellipsoid(at(0, 0.055, 0.060), v3(0.405, 0.415, 0.400) * u)
        h = h.join(ellipsoid(at(0, -0.415, -0.135), v3(0.290, 0.330, 0.200) * u), 0.17 * u)
        h = h.join(both(ellipsoid(at(0.250, -0.110, -0.170), v3(0.175, 0.205, 0.165) * u)), 0.12 * u)
        h = h.join(ellipsoid(at(0, -0.330, -0.320), v3(0.245, 0.295, 0.110) * u), 0.075 * u)
        h = h.join(both(round_cone(at(0.105, -0.330, 0.255), at(0.300, -0.190, 0.265), 0.050 * u, 0.038 * u)), 0.085 * u)
        h = h.join(both(ellipsoid(at(0.095, -0.690, -0.022), v3(0.066, 0.070, 0.050) * u)), 0.055 * u)
        return h.cut(self.nostrils(), 0.022 * u)

    def trunk(self):
        u = self.u
        s = ellipsoid(v3(0, 0.030, 0.620) * u, v3(0.415, 0.385, 0.425) * u)
        return s.join(ellipsoid(v3(0, 0.010, 1.080) * u, v3(0.275, 0.262, 0.320) * u), 0.24 * u)

    def teeth(self):
        return [(0.10, 0.0200, 0.034), (0.27, 0.0185, 0.030), (0.43, 0.0180, 0.033), (0.59, 0.0165, 0.028), (0.74, 0.0145, 0.024)]

    def coat_colour(self, P):
        u, s = self.u, self.spec
        c, at, d, n = self.base_colour(P)
        wob = 0.55 * noise3(np.asarray(P, F32), 3.1 / u, 31) + 0.20 * noise3(np.asarray(P, F32), 8 / u, 32)
        wave = 0.5 + 0.5 * np.cos(2 * np.pi * (at / 0.262 + 0.16 * wob))
        thr = np.interp(d + 0.07 * wob, [0.0, 0.10, 0.34, 0.52, 0.60], [0.34, 0.36, 0.60, 0.92, 1.12])
        band = smoothstep(thr - 0.09, thr + 0.09, wave)
        c = _mix(c, C(s["dark"]), 0.88 * band)
        spots = smoothstep(0.42, 0.56, noise3(np.asarray(P, F32), 6.2 / u, 77)) * smoothstep(0.42, 0.62, d) * smoothstep(-0.30, -0.10, P[:, 1] / u)
        c = _mix(c, C(s["dark"]), 0.62 * spots)
        c = _mix(c, C(s["flank"]) * 1.06, 0.55 * smoothstep(-0.30, -0.62, P[:, 1] / u) * (P[:, 2] > self.hc[2] - 0.5 * u))           # a paler snout
        return self.finish(self.undersides(c, P, n), P)


class Dragon(Reptile):
    """A slim little dragon: horns that sweep back, webbed ears, spikes along the back, wings of thin glowing skin, a tail that ends in a leaf, and a throat that is warm from inside."""
    M = Reptile.M | dict(height=1.0, heads=2.20, neck=1.24, waist=0.70, crotch=0.34, sw=0.38, blend=0.22,
                         shoulder=(0.225, -0.020, 1.040), elbow=(0.450, -0.060, 0.930), wrist=(0.555, -0.215, 0.815), arm=0.078, hand=0.235,
                         hip=(0.185, 0.040, 0.435), knee=(0.215, -0.050, 0.275), ankle=0.130, foot_x=0.208, leg=0.138, paw=(0.150, 0.280, 0.112),
                         eye=0.162, eye_x=0.196, eye_z=0.075, stretch=(1.0, 0.98, 1.10), depth=0.60, cant=2, splay=12, iris=0.72, mouth_z=-0.225, mouth_w=0.290, mouth_s=1.25, rise=0.075, hinge=(18, 39, 0.185))
    TAIL = dict(at=[(0.0, 0.16, 0.50), (0.0, 0.48, 0.325), (0.03, 0.80, 0.238), (0.13, 1.09, 0.285), (0.31, 1.29, 0.420)], r=[(0, 0.200), (0.22, 0.150), (0.5, 0.092), (0.78, 0.058), (1, 0.030)])
    HEAD_PLATES = ((72, 0.055), (92, 0.080), (112, 0.100), (132, 0.110))
    BACK_PLATES = ((1.28, 0.105), (1.13, 0.110), (0.98, 0.110), (0.84, 0.110), (0.70, 0.105))
    TAIL_PLATES = ((0.18, 0.095), (0.29, 0.090), (0.40, 0.080), (0.50, 0.070), (0.60, 0.060), (0.69, 0.050), (0.78, 0.040))
    PLATE = dict(long=0.42, thick=0.026, lean=0.52, point=1.0)
    BELLY = ([0.20, 0.36, 0.60, 0.84, 1.06, 1.26, 1.45], [0.095, 0.185, 0.235, 0.205, 0.160, 0.135, 0.125])
    NOSTRIL = (0.070, -0.742, 0.002, 0.026)
    BROWS = dict(size=0.95, thick=0.85, height=0.132)
    STUDS = (0.014, 0.028, 110)

    def head_shape(self):
        u, hc = self.u, self.hc
        at = lambda x, y, z: hc + v3(x, y, z) * u
        h = ellipsoid(at(0, 0.055, 0.060), v3(0.385, 0.400, 0.380) * u)
        h = h.join(ellipsoid(at(0, -0.400, -0.110), v3(0.215, 0.330, 0.158) * u), 0.16 * u)
        h = h.join(ellipsoid(at(0, -0.640, -0.080), v3(0.168, 0.125, 0.118) * u), 0.07 * u)
        h = h.join(both(ellipsoid(at(0.235, -0.110, -0.160), v3(0.165, 0.200, 0.155) * u)), 0.11 * u)
        h = h.join(ellipsoid(at(0, -0.340, -0.285), v3(0.190, 0.300, 0.095) * u), 0.065 * u)
        h = h.join(both(round_cone(at(0.095, -0.320, 0.235), at(0.290, -0.170, 0.270), 0.044 * u, 0.034 * u)), 0.075 * u)
        h = h.join(both(ellipsoid(at(0.074, -0.690, -0.005), v3(0.054, 0.062, 0.046) * u)), 0.045 * u)
        return h.cut(self.nostrils(), 0.020 * u)

    def trunk(self):
        u = self.u
        s = ellipsoid(v3(0, 0.030, 0.600) * u, v3(0.335, 0.325, 0.390) * u)
        return s.join(ellipsoid(v3(0, 0.000, 1.060) * u, v3(0.255, 0.240, 0.320) * u), 0.22 * u)

    def teeth(self):
        return [(0.13, 0.0165, 0.028), (0.34, 0.0165, 0.030), (0.58, 0.0185, 0.044), (0.77, 0.0130, 0.022)]

    def throat(self, P):
        """Where the fire waits: warmest under the jaw, fading down the chest."""
        z = P[:, 2] / self.u
        b, _ = self.belly(P)
        return b * smoothstep(0.72, 1.12, z)

    def coat_colour(self, P):
        u, s = self.u, self.spec
        c, at, d, n = self.base_colour(P)
        wob = noise3(np.asarray(P, F32), 3.4 / u, 41)
        c = _mix(c, C(s["dark"]), 0.55 * smoothstep(0.30, 0.55, noise3(np.asarray(P, F32), 7.0 / u, 42) + 0.25 * wob) * smoothstep(0.75, 0.25, d) * smoothstep(-0.32, -0.12, P[:, 1] / u))
        L = np.concatenate([np.abs(np.asarray(P)[:, :1]), np.asarray(P)[:, 1:]], 1)
        paw = np.maximum(smoothstep(0.02 * u, 0.0, self.arm1(np.asarray(P, F32))) * smoothstep(0.55, 1.05, self.along_arm(L)), smoothstep(0.26 * u, 0.10 * u, P[:, 2]) * (P[:, 1] < 0.18 * u))
        c = _mix(c, C(s["dark"]), 0.80 * paw)                             # dark gloves and boots
        c = _mix(c, C(s["flank"]), 0.45 * smoothstep(-0.34, -0.66, P[:, 1] / u) * (P[:, 2] > self.hc[2] - 0.45 * u))
        c = self.undersides(c, P, n)
        c = _mix(c, C(s["throat"]), 0.80 * self.throat(P))
        soot = np.exp(-(np.clip(self.nostrils()(np.asarray(P, F32)), 0, None) / (0.040 * u)) ** 2)                                        # a little soot round the nostrils
        return self.finish(_mix(c, C("#3a1416"), 0.55 * soot), P)

    # ------------------------------------------------------------ wings, ears, horns, the leaf at the tail
    def wing_bones(self):
        u = self.u
        z = 1.085 * u
        p = v3(0.105 * u, 0.22 * u, z)
        self.wing_at = p
        fins = [(f"ear.{s}", (self.hc + v3(0.345, 0.045, -0.015) * u) * [k, 1, 1], (self.hc + v3(0.345 + 0.20, 0.045 + 0.13, 0.08) * u) * [k, 1, 1], "head") for s, k in (("L", 1), ("R", -1))]
        return fins + [(f"flap0.{s}", p * [k, 1, 1], (p + v3(0.3, 0.1, 0.1) * u) * [k, 1, 1], "spine") for s, k in (("L", 1), ("R", -1))]

    def webbed(self, ribs, sag, deep, n=26, m=30):
        """Thin skin between neighbouring ribs that start at one place: (points, faces, place in it)."""
        VV, QQ, GG = [], [], []
        a, t = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m), indexing="ij")
        for i in range(len(ribs) - 1):
            A, B = (spline_(r, 80) for r in ribs[i:i + 2])
            tt = (t * (1 - sag[i] * 4 * a * (1 - a))).ravel() * 79
            at = lambda X: np.stack([np.interp(tt, np.arange(80), X[:, k]) for k in range(3)], -1)
            V = at(A) * (1 - a.ravel()[:, None]) + at(B) * a.ravel()[:, None]
            nn = unit(np.cross(A[-1] - A[0], B[-1] - B[0]))
            nn = nn if nn[1] > 0 else -nn
            V = V + nn * (deep * 4 * a * (1 - a) * t ** 0.8).ravel()[:, None]
            g, h = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
            q = (g * m + h).ravel()
            VV.append(V), QQ.append(np.stack([q, q + m, q + m + 1, q + 1], -1) + i * n * m), GG.append(np.stack([a.ravel() * 3.0 + 5 * i, t.ravel() * 3.4, np.full(n * m, 7.0 * i)], -1))
        return np.concatenate(VV).astype(F32), np.concatenate(QQ).astype(np.int32), np.concatenate(GG).astype(F32)

    def fin(self, tag, bone, ribs, radii, sag, deep, mat, colours, weights=None, voxel=0.0095):
        """Skin between ribs, and the ribs themselves."""
        u = self.u
        V, Q, G = self.webbed(ribs, sag, deep * u)
        edge = G[:, 1] / 3.4
        thin = _mix(_mix(np.tile(C(colours[0]), (len(V), 1)), C(colours[1]), smoothstep(0.05, 0.65, edge)), C(colours[2]), smoothstep(0.70, 1.0, edge))
        s = None
        for r, w in zip(ribs, radii):
            if w is None:
                continue
            X = spline_(r, 12)
            t = tube(X, np.interp(np.linspace(0, 1, 12), np.linspace(0, 1, len(w)), w) * u, 0.01 * u)
            s = t if s is None else s.join(t, 0.022 * u)
        VR, QR = polygonize(s, voxel * u)
        skin = wing_skin(f"{self.name}_wing", u)
        col = self.base_colour(VR)[0]
        far = smoothstep(0.10 * u, 0.80 * u, np.linalg.norm(VR - np.asarray(ribs[0][0]), axis=1))[:, None]
        col = _mix(np.tile(C(self.spec["coat"]), (len(VR), 1)) * 0.92, C(self.spec["dark"]), 0.55 * far[:, 0])
        for side in "LR":
            W = None if weights is None else weights(V)
            o = self.solid(tag, V, Q, skin, W, bone=None if W else bone, colour=thin, side=side)
            core.set_attr(o.data, "grain", G, "FLOAT_VECTOR")
            W = None if weights is None else weights(VR)
            self.solid(tag + "bones", VR, QR, mat, W, bone=None if W else bone, colour=col, side=side, attrs=dict(scales=lambda P: np.full(len(P), 0.55, F32), large=lambda P: np.zeros(len(P), F32)))

    def ears(self, mat):
        u = self.u
        a = self.hc + v3(0.330, 0.045, -0.020) * u
        rib = lambda *q: np.array([a + v3(*x) * u for x in ((0, 0, 0), *q)])
        ribs = [rib((0.110, 0.055, 0.105), (0.205, 0.130, 0.225)), rib((0.140, 0.080, 0.050), (0.285, 0.185, 0.115)), rib((0.130, 0.090, -0.015), (0.255, 0.190, -0.020)), rib((0.085, 0.070, -0.060), (0.160, 0.145, -0.115))]
        c = self.spec["wing_colours"]
        self.fin("ear", "ear.*", ribs, [(0.026, 0.017, 0.007), (0.024, 0.016, 0.006), (0.022, 0.014, 0.006), (0.020, 0.012, 0.006)], (0.22, 0.24, 0.22), 0.012, mat, c, voxel=0.0070)

    def details(self, mat):
        u, p = self.u, self.wing_at
        at = lambda x, y, z: p + v3(x, y, z) * u
        wrist, el = at(0.480, 0.130, 0.500), at(0.265, 0.110, 0.210)
        ribs = [np.array([wrist, at(0.760, 0.200, 0.640), at(1.060, 0.300, 0.600)]), np.array([wrist, at(0.740, 0.215, 0.400), at(1.000, 0.330, 0.190)]),
                np.array([wrist, at(0.620, 0.190, 0.210), at(0.730, 0.280, -0.110)]), np.array([wrist, el, at(0.03, 0.03, 0.02), at(0.02, 0.06, -0.170), at(0.02, 0.08, -0.330)])]
        c = self.spec["wing_colours"]

        def weights(V):
            k = smoothstep(0.02 * u, 0.17 * u, np.linalg.norm(V - p, axis=1)) * smoothstep(0.02 * u, 0.12 * u, V[:, 0])
            return {"flap0.*": k, "spine": 1 - k}
        arm = np.array([at(-0.02, -0.03, -0.03), at(0.12, 0.05, 0.09), el, at(0.375, 0.125, 0.360), wrist])
        self.fin("wing", "flap0.*", ribs, [(0.026, 0.017, 0.007), (0.024, 0.015, 0.007), (0.022, 0.014, 0.007), None], (0.20, 0.20, 0.17), 0.050, mat, c, weights, 0.0095)
        V, Q = polygonize(tube(spline_(arm, 12), np.interp(np.linspace(0, 1, 12), [0, 0.25, 0.6, 1], [0.085, 0.058, 0.036, 0.031]) * u, 0.02 * u), 0.0095 * u)
        horn = keratin("Horn", 0.42, 0.15, 70, 0.30, u=u)
        VC, QC = polygonize(tube([wrist + v3(-0.005, 0, 0.015) * u, wrist + v3(-0.010, -0.030, 0.075) * u, wrist + v3(-0.045, -0.045, 0.125) * u], [0.024 * u, 0.017 * u, 0.004 * u], 0.01 * u), 0.0060 * u)
        for side in "LR":
            self.solid("wingarm", V, Q, mat, weights(V), colour=C(self.spec["coat"]) * 0.90, side=side, attrs=dict(scales=lambda P: np.full(len(P), 0.8, F32), large=lambda P: np.zeros(len(P), F32)))
            self.solid("thumb", VC, QC, horn, bone="flap0.*", colour=_mix(np.tile(C("#6a4a34"), (len(VC), 1)), C("#f3e2b4"), smoothstep(0.02 * u, 0.11 * u, VC[:, 2] - wrist[2])), side=side)
        self.horns_ringed([(0.165, -0.010, 0.330), (0.225, 0.110, 0.490), (0.275, 0.300, 0.590), (0.285, 0.480, 0.585)], 0.062, 0.012, "#7a5436", "#f6e6bc", 8)
        s = None                                                          # spikes at the edge of the cheeks
        for x, y, z, l, dx, dz in ((0.350, -0.030, -0.170, 0.110, 0.85, -0.05), (0.325, -0.015, -0.275, 0.095, 0.80, -0.38), (0.268, -0.025, -0.365, 0.078, 0.66, -0.70)):
            a = self.hc + v3(x, y, z) * u
            d = unit(v3(dx, 0.62, dz))
            t = tube([a - d * 0.05 * u, a + d * 0.45 * l * u, a + (d + v3(0, 0.12, 0.16)) * l * u], [0.034 * u, 0.022 * u, 0.005 * u], 0.01 * u)
            s = t if s is None else s.join(t)
        V, Q = polygonize(s, 0.0068 * u)
        out = smoothstep(0.0, 0.10 * u, -self.head(V.astype(F32)) * -1)
        for side in "LR":
            self.solid("spike", V, Q, horn, bone="head", colour=_mix(np.tile(C("#8a5a34"), (len(V), 1)), C("#f6e6bc"), out), side=side)
        X, D = self.tail_line, unit(self.tail_line[-1] - self.tail_line[-4])                                                              # the leaf at the end of the tail
        e, L, w_ = X[-1] - D * 0.03 * u, 0.33 * u, 0.130 * u
        across = unit(np.cross(D, v3(0, 0, 1)))
        across = unit(across * np.cos(np.radians(52)) + np.cross(across, D) * np.sin(np.radians(52)))
        nn = np.cross(across, D)

        def leaf(P):
            q = np.asarray(P, float) - e
            t, x, y = (q @ D) / L, q @ across, q @ nn
            w = np.maximum(np.interp(t, [-0.05, 0.05, 0.22, 0.36, 0.60, 0.85, 1.0], [0.20, 0.30, 0.86, 1.0, 0.66, 0.24, 0.03]) * w_, 0.004 * u)
            th = 0.020 * u * (0.45 + 0.55 * w / w_)
            d = (np.sqrt((x / w) ** 2 + (y / th) ** 2) - 1) * np.minimum(w, th)
            return (0.7 * np.maximum(d, np.maximum((t - 1) * L, (-0.05 - t) * L))).astype(F32)
        V, Q = polygonize(Shape(leaf, e - 0.36 * u, e + 0.36 * u), 0.0075 * u)
        k = np.abs((V - e) @ across) / w_
        rib = 0.5 + 0.5 * np.cos(2 * np.pi * (((V - e) @ D) / L * 7 - 1.6 * k))
        c = self.spec["plate_colours"]
        self.solid("leaf", V, Q, keratin(f"{self.name}_plates", 0.50, 0.10, 55, 0.35, u=u), bone="tail4", colour=_mix(np.tile(C(c[0]), (len(V), 1)), C(c[1]), smoothstep(0.0, 0.6, k)) * (0.80 + 0.20 * rib)[:, None])


# ================================================================ build

KINDS = dict(penguin=Penguin, fox=Fox, wolf=Wolf, squirrel=Squirrel, sloth=Sloth, tiger=Tiger, yeti=Yeti, dino=Dino, dragon=Dragon)
SPECIES |= {
    "penguin": dict(coat="#1f2533", coat2="#2f4160", light="#fdfbf5", dark="#1d2738", brow_colour="#1d2738", rim="#2a3040", ears=None, beak=(0.12, 0.19, "#f09a24"), foot_colour="#ef8a1c", bird=True, fur=0.06),
    "fox": dict(coat="#e06a1a", coat2="#b2450f", light="#fff4e6", dark="#241713", brow_colour="#3a1a10", rim="#2a1410", lip_colour="#3a1a16", ears=("pointed", 0.30), tail="bushy", eyes="#7a4a10", eyes_inner="#e0a030", pad="#3a2422", fur=0.115),
    "wolf": dict(coat="#76808f", light="#f1f4f8", dark="#343b47", brow_colour="#2b313b", rim="#20242c", lip_colour="#24262c", ears=("pointed", 0.26), tail="bushy", eyes="#9a6a0c", eyes_inner="#ffcf4a", pad="#2c2e36", fur=0.13),
    "squirrel": dict(coat="#a14e1f", coat2="#6a2c10", light="#fbe7c8", dark="#4a2412", brow_colour="#54260f", rim="#3a1a0c", lip_colour="#54261c", ears=("pointed", 0.20), tail="bushy", eyes="#3a1c0e", eyes_inner="#8a4a22", pad="#6b3a30", fur=0.095),
    "sloth": dict(coat="#917d60", coat2="#76863a", light="#f0e0c0", dark="#55432e", brow_colour="#4f3a28", rim="#33241a", lip_colour="#4a3024", ears=None, tail="stub", eyes="#3f2412", eyes_inner="#8a5a2a", pad="#5a4236", fur=0.17),
    "tiger": dict(coat="#ec861f", coat2="#c4540e", light="#fff6ea", dark="#1c130f", brow_colour="#1c130f", rim="#22140e", lip_colour="#3a1c1a", ears=("round", 0.20), tail="long", eyes="#8a7a18", eyes_inner="#e8c840", pad="#8a4a44", fur=0.085, age="beast"),
    "yeti": dict(coat="#5d9bcb", coat2="#a9cbe6", light="#f6faff", dark="#33527a", brow_colour="#33527a", rim="#274a70", lip_colour="#2c4f78", ears=None, tail="stub", eyes="#2f7fb8", eyes_inner="#8fdcf2", pad="#3f78ab", bare_lids=True, fur=0.24, age="beast"),
    "dino": dict(coat="#4f9a3c", coat2="#2f7434", flank="#8fbf56", light="#f3e6b4", dark="#1f5230", bare=True, ears=None, tail="thick", nose_colour=None, eyes="#8a4a08", eyes_inner="#ffc23c", brow_colour="#234f2c", rim="#1d2f18",
                 lid_colour="#5fa244", lip_colour="#3f5a2a", plate_colours=("#93330f", "#e2661a", "#f9a846"), fur=0.02),
    "dragon": dict(coat="#c22f2c", coat2="#7c1526", flank="#e2603a", light="#f7cf86", dark="#5a1022", bare=True, ears=None, tail="thick", nose_colour=None, eyes="#a86a04", eyes_inner="#ffe04a", brow_colour="#5a1020", rim="#2e0a12",
                   lid_colour="#b93a30", lip_colour="#6a1a1c", plate_colours=("#b4521a", "#ee9a2c", "#fbd27c"), wing_colours=("#a81e30", "#e8622c", "#ffb04a"), throat="#ff9a2e", bat_wings=True, fur=0.02),
}


def build_beast(name, species, spec):
    from . import wardrobe
    for k in ("top", "bottom", "shoes"):
        spec.setdefault(k, None)
    f = KINDS[species](name, species, **spec)
    f.outfit = wardrobe.plan(f)
    f.spec["_hair"] = f.spec["fur"] * 0.5 if not f.bare else 0.0
    f.fur_mat = f.hair_mat = coat_fur(f"{name}_coat", root_dark=f.m["root_dark"])
    mat = f.skin_mat = f.make_skin() if f.bare else materials.skin(f"{name}_skin")
    f.rig(f.ear_bones() + f.tail_bones() + wardrobe.wear_bones(f) + f.wing_bones())
    f.body(mat)
    f.lids(mat)
    b = f.spec.get("brows")
    if b is not False:
        f.spec["brows"] = dict(size=0.85, thick=0.70) | f.BROWS | (b or {})
        f.brows(f.fur_mat, mat, C(f.spec.get("brow_colour", f.spec["dark"])))
    if not f.bare:
        f.body_coat()
    f.limbs(mat)
    f.ears(mat)
    f.tail(mat)
    f.details(mat)
    fluffy = f.trunk().grow(0.0 if f.bare else 0.085 * f.u)               # what is worn lies on the coat, not on the skin
    f.trunk = lambda: fluffy
    wear = f.spec.get("wear", [])
    f.spec["wear"] = [w for w in wear if w["kind"] != "scarf"]
    wardrobe.extras(f)
    f.spec["wear"] = wear
    for w in wear:
        if w["kind"] == "scarf":
            f.scarf(w)
    f.wind()
    if not f.bare and not f.EAR:
        f.top = max(getattr(f, "top", 0), f.H + 0.62 * f.spec["fur"] * f.u)                                          # nothing but fur on top: it counts too, or pictures cut it off
    return f
