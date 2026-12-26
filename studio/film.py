"""Turn a list of shots into one Blender file.

    film = Film("my_film")
    hero = film.cast("gublu")

    @film.shot("s01_hello", 3.0)
    def s01(s):
        s.camera((0, -4, .8), (0, 0, .6), lens=45)
        s.act(hero, pose={...}, face={...})
        s.cue("step", 0.5)

    film.save()

Each shot owns its own frame range (shot 1 starts at frame 1001, shot 2 at 2001 ...) so cuts never
bleed into each other's motion blur. Timeline markers switch the cameras; `cues.json` tells the
sound mixer exactly when everything happens.
"""
import json
import pathlib

import bpy
import numpy as np
from mathutils import Vector

from . import core, library, render
from .actor import Actor, bake_hide_all
from .anim import bake, bake_hide, bake_object, drift, keys, look_at, rot_xyz, wobble


def vec(v, F):
    v = np.asarray(v, float)
    return np.broadcast_to(v, (F, 3)).copy() if v.ndim == 1 else v


class Film:
    def __init__(self, name, folder, fps=24, tail=0.4):
        self.name, self.dir, self.fps, self.tail = name, pathlib.Path(folder), fps, tail  # tail: seconds of black for the last note
        self.scene = core.reset()
        self.scene.render.fps = fps
        self.coll = core.collection("FILM_" + name)
        self.defs, self.groups, self.cues, self.table, self.lens = [], {}, [], [], {}
        self.each, self.stock = None, {}

    # ------------------------------------------------------------ loading
    def cast(self, asset):
        a = Actor.load(asset, self.scene)
        self.groups[asset] = a.coll
        return a

    def prop(self, asset):
        coll, info = library.load(asset, self.scene)
        self.groups[asset] = coll
        o = {x.name.split(asset + "_", 1)[-1]: x for x in coll.all_objects}
        return o

    def place(self, asset, x, y, size=1.0, turn=0.0, lift=0.0):
        """Stand a copy of a prop on the ground for the whole film, as many as you like (call it after stage()):
        film.place("pine_tree", 3, 2, size=1.2, turn=40)"""
        if asset not in self.stock:
            coll, _ = library.load(asset, self.scene)
            self.scene.collection.children.unlink(coll)  # the original waits off stage
            self.stock[asset] = coll
        base = core.empty(f"{asset}_at_{len(self.coll.objects)}", self.coll, (x, y, self.ground(x, y) + lift))
        base.rotation_euler.z, base.scale = np.radians(turn), (size,) * 3
        twin = {o: o.copy() for o in self.stock[asset].all_objects}
        for o, c in twin.items():
            self.coll.objects.link(c)
            c.parent = twin.get(o.parent, base)
        return base

    def stage(self, asset):
        coll, info = library.load(asset, self.scene)
        self.set, self.set_info = {o.name.split(asset + "_", 1)[-1]: o for o in coll.all_objects}, info
        self.ground_obj = bpy.data.objects[info["ground"]]
        self.sun = bpy.data.objects[info["sun"]]
        bpy.context.view_layer.update()
        return self.set

    def ground(self, x, y):
        """Snow height under a point (or arrays of points)."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        out = np.empty(x.shape)
        for i in np.ndindex(x.shape):
            hit, p, *_ = self.ground_obj.ray_cast(Vector((x[i], y[i], 50)), Vector((0, 0, -1)))
            out[i] = p.z if hit else 0.0
        return out if out.shape else float(out)

    # ------------------------------------------------------------ shots
    def shot(self, name, seconds):
        def reg(fn):
            self.defs.append((name, seconds, fn))
            return fn
        return reg

    def build(self, only=None):
        t0 = 0.0
        for i, (name, sec, fn) in enumerate(self.defs):
            n = int(round(sec * self.fps))
            s = Shot(self, name, (i + 1) * 1000 + 1, n, t0)
            if only is None or name in only:
                if self.each:
                    self.each(s)
                fn(s)
                s.finish()
                core.log(f"built {name}: frames {s.base}-{s.base + n - 1}")
            self.table.append(dict(name=name, start=s.base, frames=n, time=round(t0, 4), camera="cam_" + name))
            t0 += n / self.fps
        self.length = t0
        self.scene.frame_start, self.scene.frame_end = self.table[0]["start"], self.table[-1]["start"] + self.table[-1]["frames"] - 1
        self.scene.frame_set(self.table[0]["start"])

    def notes(self, folder=None):
        """shots.json and cues.json: what the renderer, the sound mixer and the finisher need to know."""
        d = pathlib.Path(folder or self.dir / "work")
        d.mkdir(parents=True, exist_ok=True)
        (d / "shots.json").write_text(json.dumps(dict(film=self.name, fps=self.fps, seconds=self.length, tail=self.tail, finish=self.lens, shots=self.table), indent=2))
        (d / "cues.json").write_text(json.dumps(sorted(self.cues, key=lambda c: c["t"]), indent=1, ensure_ascii=False), encoding="utf-8")

    def save(self, path=None):
        path = pathlib.Path(path or self.dir / "work" / f"{self.name}.blend")
        self.notes(path.parent)
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
        core.log(f"saved {path} ({path.stat().st_size / 1e6:.0f} MB, {self.length:.2f} s)")

    # ------------------------------------------------------------ command line
    def run(self):
        """What every film script ends with.

        --only s01,s02           build just these shots
        --notes                  write only the timing for sound and finishing (pictures stay as they are)
        --peek "s05@0.5,1.2;s07@0.3" [--out dir] [--final] [--size 800x450] [--samples 4]
                                 build those shots and draw quick pictures instead of saving the film
        --play s05[,s06] [--step 3]   the same, for whole shots (motion check)
        """
        a = core.argv()
        opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
        full = lambda x: next(n for n, *_ in self.defs if n.startswith(x))
        jobs = []
        if "--peek" in a:
            for part in opt("--peek").split(";"):
                name, times = part.split("@")
                jobs += [(full(name), float(x)) for x in times.split(",")]
        if "--play" in a:
            step = int(opt("--step", 3))
            for x in opt("--play").split(","):
                sec = next(d[1] for d in self.defs if d[0] == full(x))
                jobs += [(full(x), i / self.fps) for i in range(0, round(sec * self.fps), step)]
        only = {j[0] for j in jobs} or ({full(x) for x in opt("--only").split(",")} if "--only" in a else None)
        self.build(only)
        if not jobs:
            return self.notes() if "--notes" in a else self.save(opt("--save"))
        w, h = map(int, opt("--size", "800x450").split("x"))
        n = int(opt("--samples", 24 if "--final" in a else 4))
        if "--final" in a:
            render.setup(self.scene, w, h, n, blur="--blur" in a, noise=0.06)
        else:
            render.setup_fast(self.scene, w, h, n)
        out = pathlib.Path(opt("--out", self.dir / "work" / "peek"))
        out.mkdir(parents=True, exist_ok=True)
        for name, t in jobs:
            s = next(x for x in self.table if x["name"] == name)
            self.scene.camera = bpy.data.objects[s["camera"]]
            self.scene.frame_set(s["start"] + round(t * self.fps))
            self.scene.render.image_settings.file_format = "PNG"
            self.scene.render.filepath = str(out / f"{name}_{t:.2f}.png")
            bpy.ops.render.render(write_still=True)
        core.log(f"{len(jobs)} pictures in {out}")


class Shot:
    def __init__(self, film, name, base, n, t0):
        self.film, self.name, self.base, self.n, self.t0 = film, name, base, n, t0
        self.fps = film.fps
        self.f = np.arange(base - 2, base + n + 2)  # two-frame handles keep motion blur honest at cuts
        self.t = (self.f - base) / film.fps
        self.F = len(self.f)
        self.sec = n / film.fps
        self.used, self.shakes = set(), []

    def abs(self, t):
        """Shot time -> scene seconds (what the snow effects count in)."""
        return (self.base + t * self.fps) / self.fps

    def cue(self, name, t, gain=0.0, **kw):
        self.film.cues.append(dict(name=name, t=round(self.t0 + t, 4), shot=self.name, gain=gain, **kw))

    def speak(self, actor, text, at=0.3, take=0, gain=0.0, amount=1.0, shift=0.0, room=0.12):
        """The character says `text`. Returns mouth channels for act(face=...); the mixer plays the voice by itself."""
        from . import speech
        d = speech.line(actor.name, text, take, shift)
        x = (self.t - at) * speech.RATE
        c = {k: np.interp(x, np.arange(len(d[k])), d[k], left=0, right=0) for k in ("open", "ooh", "wide", "press", "loud")}
        self.cue("line", at, gain, file=d["wav"], room=room, who=actor.name, text=text)
        self.said = at + d["seconds"]  # the moment the line ends
        return dict(open=0.95 * amount * c["open"], ooh=0.85 * amount * c["ooh"], stretch=0.45 * amount * c["wide"], press=0.7 * amount * c["press"])

    # ------------------------------------------------------------ who is on screen
    def act(self, actor, **kw):
        self.used.add(actor.name)
        actor.bake(self.f, **kw)

    def show(self, *assets):
        for a in assets:
            self.used.add(a)
            bake_hide_all(self.film.groups[a], self.f[[0]], False)

    def only(self, obj):
        """Make a helper object (light, effect) exist in this shot only."""
        for f, h in ((0, 1), (self.f[0], 0), (self.f[-1] + 1, 1)):
            bake_hide(obj, np.array([f]), np.array([h]))
        return obj

    def finish(self):
        for a, coll in self.film.groups.items():
            if a not in self.used:
                bake_hide_all(coll, self.f[[0]], True)

    def move(self, obj, loc=None, R=None, scale=None):
        bake_object(obj, self.f, loc=None if loc is None else vec(loc, self.F), R=R, scale=scale)

    # ------------------------------------------------------------ camera and light
    def shake(self, at, strength=0.03, fall=0.35, freq=13):
        self.shakes.append((at, strength, fall, freq))

    def camera(self, pos, target, lens=45, fstop=2.8, focus=None, roll=0.0, handheld=0.006):
        F, t = self.F, self.t
        pos, target = vec(pos, F), vec(target, F)
        seed = self.base // 1000
        hh = np.stack([drift(t, 0.45, seed * 10 + i) for i in range(6)], -1) * handheld
        for at, k, fall, freq in self.shakes:
            env = k * np.where(t < at, 0, np.exp(-(t - at) / fall * 2.2))
            for i in range(3):
                hh[:, i] += env * np.sin(2 * np.pi * freq * (t - at) * (1 + 0.13 * i) + i * 1.7) * (1.0 if i == 2 else 0.6)
                hh[:, 3 + i] += env * np.sin(2 * np.pi * freq * 0.9 * (t - at) + i * 2.1) * 0.7
        dist = np.linalg.norm(target - pos, axis=1)[:, None]
        p, q = pos + hh[:, :3], target + hh[:, 3:] * dist
        cam = bpy.data.cameras.new("cam_" + self.name)
        cam.clip_start, cam.clip_end = 0.02, 2000
        o = core.add(bpy.data.objects.new("cam_" + self.name, cam), self.film.coll)
        bake_object(o, self.f, loc=p, R=look_at(p, q, roll))
        bake(cam, "lens", self.f, np.broadcast_to(np.asarray(lens, float), (F,)))
        cam.dof.use_dof = fstop is not None
        if fstop is not None:
            bake(cam, "dof.aperture_fstop", self.f, np.broadcast_to(np.asarray(fstop, float), (F,)))
            fwd = (q - p) / np.linalg.norm(q - p, axis=1)[:, None]
            c = vec(target if focus is None else focus, F)
            bake(cam, "dof.focus_distance", self.f, np.einsum("ij,ij->i", c - p, fwd))
            cam.dof.aperture_blades = 7
        m = self.film.scene.timeline_markers.new(self.name, frame=self.base)
        m.camera = o
        self.cam = o
        return o

    def iris(self, point, times, radius=0.20):
        """Old-cartoon ending: a circle closes on `point`, waits, snaps shut. times = start, waiting, go on, black.
        finish.py draws it. Call it after camera()."""
        from bpy_extras.object_utils import world_to_camera_view
        sc = self.film.scene
        sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
        sc.frame_set(self.base + round(times[1] * self.fps))
        x, y, _ = world_to_camera_view(sc, self.cam, Vector(point))
        self.film.lens["iris"] = dict(times=[round(self.t0 + t, 4) for t in times], centre=[round(x, 4), round(1 - y, 4)], radius=radius)

    def whiteout(self, t0, t1, amount=1.0):
        """Snow fills the lens between two moments (finish.py draws it); it ends at the cut."""
        self.film.lens.setdefault("whiteout", []).append([round(self.t0 + t0, 4), round(self.t0 + t1, 4), amount])

    def title(self, text, centre, width=6.0, at=0.15, gap=0.13, depth=0.22, turn=(0, 0, 0), height=6.0, shadow=False):
        """3D ice lettering: the words drop in one after another and stay until the cut. `|` starts a new line."""
        from . import title
        t, out = self.t, []
        for i, (o, p) in enumerate(title.words(self.film.coll, f"title_{self.name}", text, width, depth)):
            a = at + i * gap
            z = keys(t, (a, height), (a + 0.24, 0.0, "in"))
            b = wobble(t, a + 0.24, 4.0, 5.0)
            side = 1 if i % 2 else -1
            P = np.asarray(centre, float) + p + np.stack([0 * z, 0 * z, z - 0.10 * b], -1)
            e = np.asarray(turn, float) + np.stack([4 * b + 0.8 * np.sin(t * 1.7 + i), side * (3.5 * b + 9 * np.minimum(z / height, 1)), 1.2 * np.sin(t * 1.3 + 2 * i)], -1)
            s = np.stack([1 + 0.10 * b, 1 + 0.10 * b, 1 - 0.16 * b], -1)
            bake_object(o, self.f, loc=P, R=rot_xyz(e), scale=s)
            for x in (o, *o.children):
                x.visible_shadow = shadow
                self.only(x)
            self.cue("title", a + 0.24, gain=-1.5 * i)
            out.append(o)
        return out

    def area(self, tag, loc, target, size, power, colour=(1, 1, 1), size_y=None, energy=None):
        o = render.area(f"light_{self.name}_{tag}", self.film.coll, loc, target, size, power, colour, size_y)
        if energy is not None:
            bake(o.data, "energy", self.f, np.broadcast_to(np.asarray(energy, float), (self.F,)))
        return self.only(o)

    def fill(self, who, loc, target, size, power, colour=(1.0, 0.88, 0.74), energy=None, tag="fill"):
        """Soft light that only touches the named characters, never the snow around them."""
        o = self.area(f"{tag}_{'_'.join(who)}", loc, target, size, power, colour, energy=energy)
        c = bpy.data.collections.get("LINK_" + "_".join(who))
        if c is None:
            c = bpy.data.collections.new("LINK_" + "_".join(who))
            for w in who:
                c.children.link(self.film.groups[w])
        o.light_linking.receiver_collection = c
        return o

    def point(self, tag, loc, power, colour=(1, 1, 1), radius=0.1, energy=None):
        l = bpy.data.lights.new(f"light_{self.name}_{tag}", "POINT")
        l.energy, l.color, l.shadow_soft_size = power, colour, radius
        o = core.add(bpy.data.objects.new(l.name, l), self.film.coll)
        o.location = loc
        if energy is not None:
            bake(l, "energy", self.f, np.broadcast_to(np.asarray(energy, float), (self.F,)))
        return self.only(o)
