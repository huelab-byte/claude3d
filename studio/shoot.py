"""Draw the pictures of a built film or scene (runs inside Blender).

    blender -b films/x/work/scene.blend --python studio/shoot.py -- [options]

    --shots s01_a,s02_b     only these shots (default: all that live in this .blend)
    --stills s01_a@0.5,...  single moments instead of whole shots (seconds inside the shot)
    --quality fast|good|best (see render.QUALITY)   --size 1920x1080  --samples 72  --noise 0.02
    --out folder  --no-blur  --blur  --step 1  --force

Finished pictures are kept, so a stopped render continues where it left off. Several copies can work on the same film at
once: each one claims a handful of pictures before drawing them. farm.py starts them and looks after them.
"""
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import bpy  # noqa: E402
from studio import core, render  # noqa: E402

RUN = 48  # pictures drawn in one go


def options():
    a, o = core.argv(), {}
    i = 0
    while i < len(a):
        k = a[i].lstrip("-")
        if i + 1 < len(a) and not a[i + 1].startswith("--"):
            o[k] = a[i + 1]
            i += 2
        else:
            o[k] = True
            i += 1
    return o


def main():
    o = options()
    me = pathlib.Path(bpy.data.filepath)
    work = me.parent
    info = json.loads((work / "shots.json").read_text(encoding="utf-8"))
    quality = o.get("quality") or info.get("quality") or "good"
    if "fast" in o:                                                       # the old word for a rough preview
        quality = "fast"
    q = render.QUALITY[quality]
    w, h = map(int, o["size"].split("x")) if "size" in o else info.get("size") or q["size"]
    sc = bpy.context.scene
    ev = sc.view_settings.exposure
    render.setup(sc, w, h, int(o.get("samples", q["samples"])), blur="no-blur" not in o and (quality != "fast" or "blur" in o), noise=float(o.get("noise", q.get("noise", 0.1))), fps=info["fps"], quality=quality)
    sc.view_settings.exposure = ev
    if "1024" in sc.eevee.bl_rna.properties["shadow_pool_size"].enum_items:                 # a street full of houses needs more room for its shadows than there is by default: those left out at random were patches of light that flickered
        sc.eevee.shadow_pool_size = "1024"
    r = sc.render
    r.image_settings.file_format = "PNG"
    r.image_settings.color_depth = "8"
    r.image_settings.compression = 20
    r.use_overwrite, r.use_placeholder = True, False
    for m in list(sc.timeline_markers):                                   # the camera is chosen below, for every shot
        m.camera = None
    out = pathlib.Path(o.get("out", work / "frames")).resolve()
    table = {s["name"]: s for s in info["shots"] if s.get("blend", me.name) == me.name}
    if "stills" in o:
        for x in o["stills"].split(","):
            name, t = x.split("@")
            name = next((n for n in table if n.startswith(name)), None)
            if name is None:
                continue
            s = table[name]
            sc.camera = bpy.data.objects[s["camera"]]
            sc.frame_set(s["start"] + min(round(float(t) * info["fps"]), s["frames"] - 1))
            out.mkdir(parents=True, exist_ok=True)
            r.filepath = str(out / f"{name}_{float(t):.2f}.png")
            bpy.ops.render.render(write_still=True)
        return
    want = o["shots"].split(",") if "shots" in o else [""]
    step = int(o.get("step", 1))
    names = [n for n in table if any(n.startswith(x) for x in want)]
    there = lambda n, i: (out / n / f"{i:04d}.png").exists()
    core.log(f"{sum(not there(n, i) or 'force' in o for n in names for i in range(0, table[n]['frames'], step))} pictures to draw at {w}x{h}, {quality}")
    done, t0 = [0], time.time()
    now = {}

    def finished(scene, *_):                                              # called when a picture is safely on the disk: give it its real name
        i = scene.frame_current - now["start"]
        src = pathlib.Path(r.frame_path(frame=scene.frame_current))
        src.replace(now["dir"] / f"{i:04d}.png")
        done[0] += 1
        if done[0] % 10 == 0 or done[0] < 4:
            core.log(f"{now['name']} {i:04d}  ({done[0]} done here, {(time.time() - t0) / done[0]:.2f}s each)")
    bpy.app.handlers.render_write.append(finished)
    for name in names:
        s = table[name]
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        sc.camera = bpy.data.objects[s["camera"]]
        todo = [i for i in range(0, s["frames"], step) if "force" in o or not there(name, i)]
        while todo:
            run = [todo[0]]
            while len(run) < RUN and len(run) < len(todo) and todo[len(run)] == run[-1] + step:
                run.append(todo[len(run)])
            todo = todo[len(run):]
            claim = d / f"run_{run[0]:04d}.busy"
            try:
                claim.touch(exist_ok=False)
            except FileExistsError:
                continue                                                  # another copy is drawing these
            now.update(start=s["start"], dir=d, name=name)
            sc.frame_start, sc.frame_end, sc.frame_step = s["start"] + run[0], s["start"] + run[-1], step
            r.filepath = str(d / "part_#####.png")
            bpy.ops.render.render(animation=True)
            claim.unlink(missing_ok=True)


main()
