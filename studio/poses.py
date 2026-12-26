"""A sheet with the character in the middle of every action (runs inside Blender): studio poses rafi [wave,jump,...]
`studio poses rafi faces` shows the face from near in different moods."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from studio import core, moves, render  # noqa: E402
from studio.actor import Actor  # noqa: E402


FACES = "happy joy sly proud sad angry afraid surprised disgust sleepy".split()


def sheet(actor, out, names, moods=("happy",), size=(300, 380), samples=8, when=0.5, yaw=20, close=False):
    """One small picture per action (or per mood, or per way of walking), written next to each other."""
    info = actor.info
    if names == ["faces"]:
        from studio import moods as M
        names, close, size, samples, yaw = [f"mood:{m}" for m in FACES if m in M.MOODS], True, (480, 480), 16, 14
    t = np.arange(0, 3.2, 1 / 24)
    sc = bpy.context.scene
    c = core.collection("poses")
    top = info.get("top", info.get("height", 1) * 1.05)
    render.studio_lights(c, top)
    files = []
    for i, n in enumerate(names):
        p = moves.Performer(actor, t, seed=i)
        p.feel(0, n[5:] if n.startswith("mood:") else moods[i % len(moods)])
        p.begin()
        k = p.at(1.6)
        if n in moves.STYLES:
            d = moves.speed(info, n) * 2.6
            p.put(0, (-d / 2, 0), 60)
            p.travel([(d / 2, 0)], 0.3, 2.9, n)
            k = p.at(1.6 + 0.11 * (i % 4))
        elif n in ("sit", "lie"):
            getattr(p, n)(0.2, 3.0)
        elif not n.startswith("mood:") and n != "stand":
            s = moves.ACTIONS[moves.ALIAS.get(n, n)]
            p.act(n, 0.3, s)
            k = p.at(0.3 + s * when)
        p.look(0, (0.4 * top, -6 * top, 0.9 * top))
        p.compose()
        p.bake(np.array([i + 1]), k)
        files.append((i + 1, n))
    a, H = np.radians(yaw), top
    mid = np.array([0, 0, H * 0.54])
    pos = mid + np.array([np.sin(a), -np.cos(a), 0.10]) * H * 4.0
    lens = 1.0
    if close:                                                             # the head only
        lo, hi = float(info.get("chin") or 0.55 * top), top
        mid = np.array([0, 0, 0.5 * (lo + hi)])
        lens = 1.75 * H / (1.55 * (hi - lo))
        pos = mid + np.array([np.sin(a), -np.cos(a), 0.05]) * H * 4.0
    render.setup(sc, *size, samples, blur=False, quality="fast")
    out = pathlib.Path(out).resolve()
    sc.camera = render.camera("pose_cam", c, pos, mid, 36 * 4.0 / 1.75 * min(1, size[0] / size[1]) / (size[0] / size[1]) * 0.80 * lens)
    sc.render.image_settings.file_format = "PNG"
    for f, n in files:
        sc.frame_set(f)
        x = actor.rig.arm.pose.bones["root"].head
        sc.camera.location.x = pos[0] + x[0]
        sc.camera.location.y = pos[1] + x[1]
        sc.render.filepath = str(out.with_name(f"{out.stem}__{f:03d}_{n.replace(':', '-')}.png"))
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    a = core.argv()
    core.reset()
    act = Actor.load(a[0])
    sheet(act, a[1], a[2].split(",") if len(a) > 2 else ["stand", *sorted(moves.ACTIONS)])
