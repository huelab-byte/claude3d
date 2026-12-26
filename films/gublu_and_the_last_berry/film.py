"""গুবলু আর শেষ বেরি (Gublu and the Last Berry): a 20 second cartoon.

s01 arrive   Gublu waddles across the snow ... and stops.
s02 wonder   His eyes go huge.
s03 berry    The last berry, glowing.
s04 tug      It is stuck. Really stuck. POP!
s05 shadow   Happy hug. THUMP. Something enormous is behind him. It sniffs.
s06 reveal   A giant towers over him.
s07 aah      The monster opens its mouth ... "Aah ... aaah ..."
s08 choo     CHOO!
s09 button   A snowman with two eyes. The berry lands on his head. Then the trunk comes back.

Run:  studio film gublu_and_the_last_berry
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from studio import core, fx  # noqa: E402
from studio.anim import bake_hide, blink, keys, look_at, pulse, rot_xyz, wobble  # noqa: E402
from studio.film import Film, vec  # noqa: E402
from studio.motion import Trunk, aim_rotation, girth, heading, overlap, squash, stack, waddle  # noqa: E402

film = Film("gublu_and_the_last_berry", HERE)
film.stage("frost_valley")
gublu, bhombol = film.cast("gublu"), film.cast("bhombol")
plant, coat = film.prop("frostberry"), film.prop("gublu_snowcoat")
trunk = Trunk(bhombol)
G = film.ground
rng = np.random.default_rng(11)

R = 0.138                                     # berry radius
BASE = np.array([0, 0, G(0, 0) - 0.015])
TIP0 = BASE + [0, 0, 0.30]
BERRY0 = TIP0 + [0, 0, R * 1.0]
START = np.array([-1.05, -0.32])               # where he first sees the berry
SPOT = np.array([-1.30, 0.0])                 # where he ends up sitting
HAPPY = (0.62, -1.42)                         # lids for a smiling "^ ^" squint
HAND_REST = {"L": np.array([0.025, -0.06, -0.07]), "R": np.array([-0.025, -0.06, -0.07])}

# the coat follows Gublu's own bones and brows
for o in film.groups["gublu_snowcoat"].all_objects:
    if o.name.endswith("_body"):
        m = o.modifiers.new("Armature", "ARMATURE")
        m.object = gublu.arm
    else:
        side = o.name[-1]
        b = gublu.obj[f"brow.{side}"]
        core.bpy.context.view_layer.update()
        w = o.matrix_world.copy()
        o.parent = b
        o.matrix_parent_inverse = b.matrix_world.inverted()
        o.matrix_world = w


def defaults(s):
    """Every shot starts from the same world: plant with its berry, calm wind."""
    s.show("frostberry")
    s.move(plant["base"], BASE, rot_xyz(np.zeros((s.F, 3))))
    s.move(plant["tip"], TIP0)
    s.move(plant["berry"], BERRY0, rot_xyz(np.zeros((s.F, 3))), np.full(s.F, R))


film.each = defaults


# ---------------------------------------------------------------- small acting helpers

def gr(n, lo=0.0016, hi=0.0085):
    """Snow grain sizes: mostly fine powder, a few crumbs."""
    return lo * (hi / lo) ** (rng.random(n) ** 2.4)


def root_space(pose, p, F):
    """World points -> the space hands and feet are posed in."""
    M = gublu.rig.fk(pose, "root", F) @ np.linalg.inv(gublu.rig.rest["root"])[None]
    return np.einsum("fji,fj->fi", M[:, :3, :3], vec(p, F) - M[:, :3, 3])


def hold(pose, centre, F, wide=0.95, back=0.075, low=-0.02, r=R):
    """Both hands on a round thing whose centre is given in world space."""
    c = root_space(pose, centre, F)
    for side, k in (("L", 1), ("R", -1)):
        t = c + np.array([k * r * wide, back, low])
        pose[f"hand_ik.{side}"] = dict(loc=gublu.reach(side, t, F),
                                       R=np.broadcast_to(aim_rotation(HAND_REST[side], (-k * 0.62, -0.78, 0.12)), (F, 3, 3)))
    return pose


def stand(xy, yaw, F, lift=0.0):
    xy = np.broadcast_to(np.asarray(xy, float), (F, 2))
    return dict(loc=stack(xy[:, 0], xy[:, 1], G(xy[:, 0], xy[:, 1]) + lift), rot=stack(0, 0, np.broadcast_to(yaw, (F,))))


def sit(pose, F, k=1.0):
    """Legs out in front, bottom on the snow (k blends from standing)."""
    k = np.broadcast_to(np.asarray(k, float), (F,))
    for side, s in (("L", 1), ("R", -1)):
        pose[f"foot.{side}"] = dict(loc=stack(s * 0.035 * k, -0.075 * k, 0.045 * k), rot=stack(-62 * k, 0, s * 12 * k))
    return pose


def grains(name, s, at, where, n, up=(0.6, 1.6), out=0.7, size=(0.0016, 0.008), gravity=5.0):
    """A little kick of snow."""
    a = rng.random(n) * 6.283
    v = np.stack([np.cos(a) * rng.random(n) * out, np.sin(a) * rng.random(n) * out, rng.uniform(*up, n)], -1)
    P = np.asarray(where, float) + rng.normal(0, 0.05, (n, 3)) * [1, 1, 0.2]
    return s.only(fx.burst(f"{s.name}_{name}", film.coll, s.abs(at), P, v, gr(n, *size), 1.6, 0.9, rng.random(n) * 0.04, gravity))


# ================================================================ 1. ARRIVE

@film.shot("s01_arrive", 2.65)
def s01(s):
    t, F = s.t, s.F
    A, B = np.array([-4.80, 1.95]), np.array([-1.18, 0.34])
    u = keys(t, (-0.2, -0.095), (1.95, 0.94, "lin"), (2.26, 1.0, "out"))
    path = lambda u: A + (B - A) * u[:, None] + np.array([0.0, 0.22]) * np.sin(np.pi * np.clip(u, 0, 1))[:, None]
    xy = path(u)
    seg = np.linalg.norm(B - A) * 1.02
    amt = keys(t, (1.88, 1.0), (2.24, 0.0))
    STRIDE = 0.64
    w = waddle(u * seg, STRIDE, 0.095, 0.060, 9.5, amt)
    e = 0.01
    yaw = heading(path(u + e) - path(u - e)) - 12 * keys(t, (1.7, 0), (2.3, 1))
    stop = wobble(t, 2.18, 3.2, 5.5, 1.0)
    see = keys(t, (2.24, 0), (2.46, 1, "back"))

    pose = {"root": stand(xy, yaw, F)}
    v = np.gradient(w["bob"], t)
    pose["hips"] = dict(loc=stack(0, 0, w["bob"]), rot=stack(7 * amt + 13 * stop, w["sway"], 0), scale=squash(0.10 * v / 1.2 - 0.05 * stop))
    pose["spine"] = dict(rot=stack(4 * stop, -0.45 * w["sway"], 6 * w["swing"]))
    pose["head"] = dict(rot=stack(-4 * see - 7 * stop + 2 * np.sin(t * 5), -0.65 * w["sway"] + 5 * see, 9 * np.sin(t * 2.4) * amt + 6 * see), loc=stack(0, 0, 0.03 * see))
    for side in "LR":
        pose[f"foot.{side}"] = w[f"foot.{side}"]
    k = w["swing"]
    pose["arm.L"] = dict(rot=stack(20 * k, -30 - 8 * np.abs(k) - 14 * see, 0))
    pose["arm.R"] = dict(rot=stack(-20 * k, 30 + 8 * np.abs(k) + 14 * see, 0))
    pose.update(overlap(gublu, pose, F, 0.9, extra={"ear.L": stack(0, -12 * see, 0), "ear.R": stack(0, 12 * see, 0)}))
    face = dict(lids=keys(t, (2.26, 0.95), (2.42, 1.45, "back")), blink=blink(t, 0.8, 1.7), smile=keys(t, (2.24, 1.0), (2.44, 0.2)),
                open=keys(t, (0, 0.35), (2.24, 0.3), (2.46, 0.55)), ooh=0.6 * see, brow=0.35 + 0.7 * see,
                look=stack(keys(t, (0, 8), (0.7, -20), (1.5, -14), (2.1, 6), (2.32, 11)), keys(t, (0, 4), (2.6, 0))))
    s.act(gublu, pose=pose, face=face, wind=(-0.30, -0.10, 0.02), flutter=0.4, ik=0.0)

    # footprints: pressed into the snow at the moment each foot lands
    prints, D = [], np.arange(-9, 60) * 0.5 * STRIDE
    dist = u * seg
    kicks = []
    for i, d in enumerate(D):
        side = 1 if i % 2 == (0 if 9 % 2 == 0 else 1) else -1
        mid = d + 0.25 * STRIDE
        if mid > seg - 0.02:
            break
        uu = np.array([mid / seg])
        p, h = path(uu)[0], np.radians(heading(path(uu + e) - path(uu - e))[0])
        c, q = np.cos(h), np.sin(h)
        off = np.array([side * 0.135, -0.10])
        x = p + [c * off[0] - q * off[1], q * off[0] + c * off[1]]
        when = float(np.interp(d, dist, t)) if d >= dist[0] else -5.0
        prints.append((x[0], x[1], np.degrees(h), s.abs(when)))
        if when > 0:
            s.cue("step", when, gain=-4 - 2 * (i % 2), pan=float(np.interp(x[0], [-4.5, 0], [-0.7, 0.0])))
            kicks.append((when, x))
    fx.footprints(film.ground_obj, prints, length=0.30, width=0.20, depth=0.042)
    P, V, dl = [], [], []
    for when, x in kicks:
        n = 150
        a = rng.random(n) * 6.283
        P.append(np.column_stack([x[0] + np.cos(a) * 0.10, x[1] + np.sin(a) * 0.10, np.full(n, float(G(*x)) + 0.01)]))
        V.append(np.column_stack([np.cos(a) * 0.35 - 0.25, np.sin(a) * 0.35, rng.uniform(0.35, 1.05, n)]))
        dl.append(np.full(n, when) + rng.random(n) * 0.05)
    P, V, dl = map(np.concatenate, (P, V, dl))
    s.only(fx.burst("s01_kicks", film.coll, s.abs(0), P, V, gr(len(P)), 1.5, 0.7, dl, 5.5))
    s.cue("skid", 2.16)
    s.cue("ears_up", 2.30)
    s.cue("hum", 0.15)

    s.title("গুবলু আর | শেষ বেরি", centre=(-0.78, 5.5, 3.30), width=4.7, at=0.12, turn=(0, 0, -4))
    pos = keys(t, (0, (-2.35, -6.5, 0.58)), (2.9, (-0.95, -5.3, 0.66)))
    tgt = keys(t, (0, (-1.65, 0.8, 1.20)), (2.9, (-0.90, 0.6, 1.02)))
    s.camera(pos, tgt, lens=30, fstop=2.8, focus=stack(xy[:, 0], xy[:, 1], 0.5), handheld=0.004)
    s.fill(["gublu"], (-3.4, -5.4, 2.6), (-2.6, 0, 0.5), 3.0, 330)
    s.area("berry_kick", (-0.8, -2.0, 1.6), BERRY0, 0.5, 14, (1.0, 0.93, 0.85))


# ================================================================ 2. WONDER

@film.shot("s02_wonder", 1.6)
def s02(s):
    t, F = s.t, s.F
    xy = START
    yaw = heading(-xy)
    wow = keys(t, (0.22, 0), (0.42, 1, "back"))
    melt = keys(t, (1.0, 0), (1.3, 1))
    ant = pulse(t, 0.20, 0.12, 0.10)
    pose = {"root": stand(xy, yaw, F)}
    breath = keys(t, (0.2, 0), (0.55, 1, "out"), (1.8, 0.6))
    pose["hips"] = dict(rot=stack(3 + 7 * wow, 0, 0), scale=squash(-0.05 * ant + 0.055 * breath))
    pose["spine"] = dict(rot=stack(2 * wow, 0, 0))
    pose["head"] = dict(rot=stack(7 * ant - 7 * wow + 2 * melt, 7 * melt, -3), loc=stack(0, -0.045 * wow, 0.02 * wow - 0.02 * ant))
    pose["arm.L"] = dict(rot=stack(-24 * wow, -10, 0))
    pose["arm.R"] = dict(rot=stack(-24 * wow, 10, 0))
    perk = keys(t, (0.24, 0), (0.46, 1, "elastic"))
    pose.update(overlap(gublu, pose, F, 1.1, extra={"ear.L": stack(-6 * perk, 8 - 24 * perk, 0), "ear.R": stack(-6 * perk, -8 + 24 * perk, 0),
                                                 "tuft": stack(0, 0, 0)}))
    shimmer = 0.018 * np.sin(t * 27) * wow
    face = dict(lids=1.0 - 0.25 * ant + 0.45 * wow, blink=blink(t, 0.16), pupil=0.44 + 0.32 * wow + shimmer, brow=1.15 * wow - 0.2 * ant,
                brow_tilt=10 * wow, ooh=1.0 * wow * (1 - 0.8 * melt), open=0.12 + 0.34 * wow + 0.18 * melt, smile=0.25 * (1 - wow) + 0.95 * melt,
                look=gublu.aim(pose, BERRY0, F) + stack(1.2 * np.sin(t * 9) * wow, 0))
    s.act(gublu, pose=pose, face=face, wind=(-0.22, -0.05, 0.02), flutter=0.35, ik=0.0)
    g = float(G(*xy))
    face_c = np.array([-0.88, -0.27, g + 0.73])
    pos = keys(t, (0, (1.40, -0.34, g + 0.86)), (1.6, (1.02, -0.33, g + 0.83)))
    s.camera(pos, face_c + [0, 0.045, 0.01], lens=68, fstop=2.0, focus=face_c + [0.02, 0.0, 0], handheld=0.0025)
    s.point("glow", BERRY0 + [-0.17, 0, 0.02], 3.0, (1.0, 0.16, 0.10), 0.12, energy=0.8 + 1.7 * wow)
    s.fill(["gublu"], (0.9, -1.7, 1.7), face_c, 0.8, 34, (1.0, 0.92, 0.82))
    s.cue("gasp", 0.26)
    s.cue("sparkle", 0.44)


# ================================================================ 3. THE BERRY

@film.shot("s03_berry", 0.9)
def s03(s):
    t, F = s.t, s.F
    sway = 3.0 * np.sin(t * 3.0)
    b = BERRY0 + stack(0.006 * np.sin(t * 3), 0, 0)
    s.move(plant["berry"], b, rot_xyz(stack(0, sway, 18 + 9 * t)), np.full(F, R))
    s.move(plant["tip"], b - [0, 0, R])
    pos = keys(t, (0, (-0.80, -0.42, BERRY0[2] + 0.10)), (1.0, (-0.61, -0.33, BERRY0[2] + 0.07)))
    s.camera(pos, BERRY0 + [0.02, 0.0, 0.015], lens=40, fstop=2.2, focus=BERRY0 + [-0.09, -0.05, 0.02], handheld=0.002)
    star = s.only(fx.twinkle("s03_star", film.coll, 0.16))
    glint = vec(b + [-0.088, -0.070, 0.080], F)
    k = 0.62  # hang the star between lens and berry so it never cuts into the fruit
    p = pos + (glint - pos) * k
    s.move(star, p, look_at(pos, p) @ rot_xyz(stack(0, 0, 6 + 26 * t)), 0.001 + 0.30 * k * pulse(t, 0.44, 0.16, 0.36))
    s.area("glint", (-0.9, -0.7, BERRY0[2] + 0.75), BERRY0, 0.35, 3.0, (1, 0.97, 0.92))
    s.point("inner", BERRY0 + [0.10, 0.16, 0.05], 1.6, (1.0, 0.5, 0.3), 0.05)
    s.cue("choir", 0.0)
    s.cue("ting", 0.40)


# ================================================================ 4. TUG

POP, LAND = 1.66, 2.05

@film.shot("s04_tug", 2.9)
def s04(s):
    t, F = s.t, s.F
    x0 = -0.66
    j = int(np.searchsorted(t, POP)) - 1  # last frame before the pop
    pull = keys(t, (0.0, -0.02), (0.20, -0.03), (0.44, 0.075, "out"), (0.64, 0.066), (0.86, -0.01), (0.94, -0.02), (1.22, 0.150, "out3"), (POP - 0.04, 0.215, "in"))
    strain = keys(t, (0.20, 0), (0.42, 0.6), (0.82, 0.1), (0.94, 0.1), (1.20, 1.0), (POP, 1.0))
    shiver = 0.0065 * np.sin(2 * np.pi * 15 * t) * keys(t, (1.02, 0), (1.30, 1), (POP, 1.3), (POP + 0.01, 0, "hold"))
    after = t >= POP
    fly = np.clip((t - POP) / (LAND - POP), 0, 1)
    x = np.where(after, x0 + (SPOT[0] + 0.10 - x0) * (1 - (1 - fly) ** 1.35), x0) + keys(t, (LAND, 0), (LAND + 0.40, -0.10, "out3"))
    air = np.where(after, 0.25 * 4 * fly * (1 - fly), 0) + 0.075 * pulse(t, LAND + 0.13, 0.12, 0.12)
    sitk = keys(t, (POP + 0.05, 0), (LAND, 1, "in"))
    turn = keys(t, (LAND + 0.22, 90), (LAND + 0.70, 34))
    pose = {"root": stand(np.stack([x, 0 * x], -1), turn, F, air)}
    lean = np.where(after, keys(t, (POP, -30), (POP + 0.18, -46, "out"), (LAND, -14), (LAND + 0.3, -4)), 9 - 33 * np.clip(pull / 0.2, -0.2, 1.1))
    hit = wobble(t, LAND, 4.2, 6.5, 1.0)
    pose["hips"] = dict(loc=stack(shiver * 0.6, np.where(after, 0, 0.55 * np.clip(pull, 0, 1)), -0.045 * strain * (~after) - 0.055 * sitk), rot=stack(lean, 0, 0),
                        scale=squash(np.where(after, 0.10 * (fly > 0) * (fly < 1) - 0.26 * hit * np.exp(-3 * np.maximum(t - LAND, 0)), 0.10 * strain - 0.03 + 5 * shiver)))
    look_down = keys(t, (LAND + 0.10, 0), (LAND + 0.28, 1))
    joy = keys(t, (LAND + 0.36, 0), (LAND + 0.56, 1, "back"))
    pose["spine"] = dict(rot=stack(-5 * strain * (~after) + 5 * joy, 0, 0))
    pose["head"] = dict(rot=stack(np.where(after, 10 * (1 - fly), -13 * strain) + 13 * look_down - 11 * joy, 8 * joy * np.sin(t * 8), 4 * np.sin(t * 38) * (strain > 0.9) * (~after)))
    for side, k in (("L", 1), ("R", -1)):
        dig = np.clip(pull / 0.2, 0, 1) * (~after)
        pose[f"foot.{side}"] = dict(loc=stack(k * 0.030 * sitk, -0.075 * dig - 0.075 * sitk - 0.05 * np.sin(np.pi * fly), 0.012 * dig + 0.045 * sitk + 0.10 * np.sin(np.pi * fly)),
                                    rot=stack(-24 * dig - 62 * sitk, 0, k * 12 * sitk))
    # berry: anchored to the plant until it pops, then hugged
    tilt = 170 * np.clip(pull, -0.03, 1)
    B = BERRY0 + stack(-pull + shiver, 0, 0.20 * pull - 0.55 * pull ** 2)
    cheer = joy * (1 - keys(t, (LAND + 0.72, 0), (LAND + 0.92, 1)))
    held = gublu.point(pose, "spine", (0, -0.405, 0.315), F) + stack(0, 0, 0.09 * cheer)
    mixk = keys(t, (POP, 0), (POP + 0.17, 1, "out"))[:, None]
    berry = np.where(after[:, None], B[j] * (1 - mixk) + held * mixk, B)
    s.move(plant["berry"], berry, np.einsum("fij,fjk->fik", rot_xyz(stack(0, 0, turn)), rot_xyz(stack(58 * mixk[:, 0], 0, 0))) @ rot_xyz(stack(0, 0, -turn)) @ rot_xyz(stack(0, -np.where(after, tilt[j] * (1 - mixk[:, 0]), tilt), 0)), np.full(F, R))
    a = np.radians(tilt)
    back = TIP0 + stack(-0.20 * np.exp(-4.5 * np.maximum(t - POP, 0)) * np.cos(2 * np.pi * 5.5 * (t - POP)), 0, -0.02)
    s.move(plant["tip"], np.where(after[:, None], back, B + R * stack(np.sin(a), 0, -np.cos(a))))
    s.move(plant["base"], BASE, rot_xyz(stack(0, -60 * np.clip(pull, 0, 1) * (~after) + 9 * wobble(t, POP, 5.5, 4.5), 0)))
    hold(pose, berry, F)
    pose.update(overlap(gublu, pose, F, 1.0, extra={"ear.L": stack(0, 24 * strain * (~after) - 10 * joy, 0), "ear.R": stack(0, -24 * strain * (~after) + 10 * joy, 0)}))
    L_ = LAND
    face = dict(lids=keys(t, (0, 1.05), (0.20, 0.9), (0.40, 0.45), (0.8, 0.95), (0.95, 0.9), (1.16, 0.10), (POP - 0.02, 0.05), (POP + 0.06, 1.5, "out"), (L_, 1.5), (L_ + 0.05, 0.0), (L_ + 0.12, 0.0),
                          (L_ + 0.24, 1.38, "back"), (L_ + 0.62, 1.3), (L_ + 0.76, *HAPPY[:1])),
                lid_lo=keys(t, (0, 1.0), (0.40, 0.3), (0.8, 0.9), (1.16, -0.5), (POP - 0.02, -0.6), (POP + 0.06, 1.4, "out"), (L_, 1.4), (L_ + 0.05, 0.0), (L_ + 0.12, 0.0), (L_ + 0.24, 1.2), (L_ + 0.62, 0.9),
                            (L_ + 0.76, *HAPPY[1:])),
                pupil=keys(t, (POP, 0.46), (POP + 0.1, 0.30), (L_ + 0.12, 0.34), (L_ + 0.34, 0.68, "back")),
                brow=keys(t, (0.20, 0.2), (0.42, -0.6), (0.8, 0.1), (1.16, -1.0), (POP, -1.0), (POP + 0.08, 1.2), (L_ + 0.3, 0.9), (L_ + 0.66, 0.7)),
                brow_tilt=keys(t, (0.20, 0), (0.42, -12), (0.8, -4), (1.16, -22), (POP, -24), (POP + 0.08, 14), (L_ + 0.5, 7)), brow_in=0.5 * strain * (~after),
                puff=0.95 * strain * (~after), press=0.8 * strain * (~after), stretch=0.7 * strain * (~after), frown=0.5 * strain * (~after),
                wide_open=np.where(after, keys(t, (POP + 0.05, 0), (POP + 0.14, 0.75), (L_, 0.6), (L_ + 0.1, 0.05), (L_ + 0.38, 0.05), (L_ + 0.54, 0.8)), 0),
                smile=keys(t, (0, 0.5), (0.24, 0.1), (L_ + 0.36, 0.1), (L_ + 0.54, 1.15)),
                look=np.where(after[:, None], gublu.aim(pose, berry, F) * keys(t, (L_, 0.0), (L_ + 0.2, 1.0))[:, None], stack(0, -4)))
    s.act(gublu, pose=pose, face=face, wind=stack(0.9 * (fly > 0) * (fly < 1) - 0.12, -0.08, 0.05), flutter=0.3, ik=1.0)

    ground = float(G(SPOT[0] + 0.1, 0))
    grains("land", s, LAND, (SPOT[0] + 0.05, 0, ground + 0.02), 3500, (0.5, 2.3), 1.7, (0.0018, 0.011))
    n = 26
    a = rng.random(n) * 6.283
    s.only(fx.puffs("s04_poof", film.coll, s.abs(LAND), np.column_stack([SPOT[0] + 0.05 + np.cos(a) * 0.15, np.sin(a) * 0.15, np.full(n, ground + 0.06)]),
                    np.column_stack([np.cos(a) * rng.uniform(0.6, 1.6, n), np.sin(a) * rng.uniform(0.6, 1.6, n), rng.uniform(0.1, 0.6, n)]),
                    rng.uniform(0.10, 0.20, n), 2.2, 3.2, 0.9, 0.0, -0.1, 0.42))
    grains("rip", s, POP, BASE + [0, 0, 0.05], 1400, (0.8, 2.4), 0.9)
    cx = keys(t, (POP - 0.05, -0.40), (LAND + 0.15, -1.06), (3.0, -1.18))
    s.camera(stack(cx + keys(t, (0, 1.75), (POP, 1.62), (LAND + 0.15, 1.45), (3.0, 1.20)), keys(t, (0, -2.95), (POP, -2.65), (LAND + 0.15, -2.75), (3.0, -2.35)), 0.64), stack(cx, 0, keys(t, (0, 0.60), (POP, 0.62), (LAND, 0.60), (3.0, 0.56))), lens=44, fstop=2.4,
             focus=stack(x, -0.14, 0.5), handheld=0.004)
    s.fill(["gublu"], (0.1, -3.0, 2.0), (-0.8, 0, 0.5), 1.4, 58)
    s.area("berry_kick", (0.3, -1.8, 1.7), (-0.3, 0, 0.6), 0.5, 9, (1.0, 0.95, 0.9))
    s.cue("grab", 0.04); s.cue("creak", 0.22); s.cue("strain_a", 0.22); s.cue("creak_big", 0.96); s.cue("strain_b", 0.98)
    s.cue("pop", POP); s.cue("whee", POP + 0.05); s.cue("boing", POP + 0.02); s.cue("land", LAND); s.cue("yay", LAND + 0.40)


# ================================================================ 5. SHADOW

THUMPS = (0.80, 1.40, 2.00)
SNIFFS = (2.92, 3.34)
GIANT = np.array([-0.60, 3.95])


@film.shot("s05_shadow", 3.65)
def s05(s):
    t, F = s.t, s.F
    T1, T2, T3 = THUMPS
    hop = sum(k * pulse(t, at + 0.07, 0.07, 0.11) for at, k in zip(THUMPS, (0.040, 0.075, 0.125)))
    calm = keys(t, (T1, 1), (T1 + 0.12, 0.25), (T2, 0.2), (T2 + 0.1, 0))
    scared = keys(t, (T2, 0.0), (T2 + 0.2, 0.35), (T3, 0.4), (T3 + 0.16, 1.0))
    trem = 0.0034 * np.sin(2 * np.pi * 13 * t) * keys(t, (T3 + 0.1, 0), (T3 + 0.5, 1))
    sway = 7.0 * np.sin(2 * np.pi * 0.95 * t + 0.4) * calm
    suck = sum(pulse(t, at, 0.12, 0.15) for at in SNIFFS)
    pose = {"root": stand(SPOT, 0.0, F, hop)}
    pose["root"]["loc"] = pose["root"]["loc"] + stack(trem, 0, 0)
    pose["hips"] = dict(loc=stack(0, 0, -0.055), rot=stack(-6 + 5 * scared, sway, 0), scale=squash(0.9 * np.gradient(hop, t) * 0.06 + 0.012 * np.sin(t * 5.2) - 0.05 * scared))
    sit(pose, F)
    pose["spine"] = dict(rot=stack(4 * calm, 0.4 * sway, 0))
    look_x = keys(t, (T1 + 0.08, 0), (T1 + 0.18, 17), (T1 + 0.30, 17), (T1 + 0.42, -17), (T2, -17), (T2 + 0.2, 0))
    pose["head"] = dict(rot=stack(9 * calm - 3 * scared - 5 * suck, 9 * calm * np.sin(2 * np.pi * 0.95 * t + 1.0), 0.55 * look_x + 300 * trem), loc=stack(0, 0, 0.028 * suck - 0.035 * scared * (1 - suck)))
    berry = gublu.point(pose, "spine", (0, -0.395, 0.315), F)
    s.move(plant["berry"], berry, rot_xyz(stack(64, sway, 24)), np.full(F, R))
    s.move(plant["tip"], TIP0 + [-0.03, 0, -0.03])
    hold(pose, berry, F)
    droop = 34 * scared - 6 * calm
    pose.update(overlap(gublu, pose, F, 1.0, extra={"ear.L": stack(-6 * scared, droop - 26 * suck, 0), "ear.R": stack(-6 * scared, -droop + 26 * suck, 0), "tuft": stack(-46 * suck, 0, 0)}))
    pose["tuft"]["scale"] = squash(np.clip(0.75 * suck, 0, 1))
    up = keys(t, (SNIFFS[0] - 0.1, 0), (SNIFFS[0] + 0.30, 1))
    face = dict(lids=keys(t, (0, HAPPY[0]), (T1, HAPPY[0]), (T1 + 0.09, 1.2, "back"), (T2, 1.15), (T2 + 0.1, 1.35), (T3, 1.3), (T3 + 0.1, 1.58, "back")),
                lid_lo=keys(t, (0, HAPPY[1]), (T1, HAPPY[1]), (T1 + 0.09, 1.0), (T3, 1.1), (T3 + 0.1, 1.45)),
                blink=blink(t, T1 + 0.33, T2 + 0.32), pupil=0.50 - 0.27 * scared,
                brow=keys(t, (0, 0.55), (T1 + 0.1, 0.7), (T3, 0.6), (T3 + 0.12, 1.15)), brow_tilt=3 + 22 * scared,
                smile=keys(t, (0, 1.15), (T1, 1.1), (T1 + 0.15, 0.45), (T2, 0.35), (T2 + 0.15, 0.0)),
                open=0.40 * calm + 0.20 * scared + 0.10 * scared * np.sin(2 * np.pi * 11 * t), frown=0.85 * scared, stretch=0.75 * scared,
                look=stack(look_x, -3 * calm + 27 * up))
    s.act(gublu, pose=pose, face=face, wind=stack(0.10 * calm, -0.10, 1.3 * suck), flutter=0.3 + 0.5 * suck, ik=1.0)

    # the giant walks in from the right, out of focus, one thump at a time
    q = keys(t, (-0.2, (9.8, 11.0)), (T1 - 0.10, (7.1, 9.2)), (T1, (6.9, 9.1)), (T2 - 0.10, (2.0, 5.9)), (T2, (1.85, 5.8)), (T3 - 0.10, tuple(GIANT + [0.06, 0.05])), (T3, tuple(GIANT)))
    dip = -sum(pulse(t, at + 0.05, 0.10, 0.30) for at in THUMPS) * 0.16
    legs = 15 * np.sin(np.pi * keys(t, (-0.2, 0), (T1, 1, "lin"), (T2, 2, "lin"), (T3, 3, "lin")) + 0.4) * keys(t, (T3 - 0.2, 1), (T3 + 0.1, 0.1))
    big = {"root": dict(loc=stack(q[:, 0], q[:, 1], G(q[:, 0], q[:, 1] + 2.5)), rot=stack(0, 0, keys(t, (0, -57), (T2, -52), (T3, 0)))),
           "body": dict(loc=stack(0, 0, dip), rot=stack(dip * 8, legs * 0.16, 0)), "neck": dict(rot=stack(6 * keys(t, (T3, 0), (2.8, 1)), 0, 0)),
           "head": dict(rot=stack(5 + 11 * keys(t, (T3, 0), (2.8, 1)) - 20 * dip, 0, 0))}
    for n, k in (("leg_f.L", 1), ("leg_f.R", -1), ("leg_b.L", -1), ("leg_b.R", 1)):
        big[n] = dict(rot=stack(k * legs, 0, 0))
    H = bhombol.rig.fk(big, "head", F)
    top = gublu.point(pose, "head", (0.0, 0.05, 0.985), F).mean(0)
    z0 = np.zeros((trunk.n, 2))
    i0 = int(np.argmin(np.abs(t - 2.75)))
    swan = trunk.solve(top + [0.02, 0.20, 0.58], (0.03, -0.62, -0.78), H[i0], z0, via=(8, H[i0][:3, 3] * [1, 0, 0] + [0.10, 1.75, 2.35]))
    A_ = trunk.curve(t, (0, z0), (T3 + 0.08, z0), (2.72, swan), wave=keys(t, (0, 7), (T3, 6), (2.7, 0.8)), lag=0.06)
    path = keys(t, (T3, top + [0.10, 0.60, 1.8]), (2.66, top + [0.03, 0.24, 0.62], "smoother"), (SNIFFS[0] - 0.05, top + [0.02, 0.17, 0.43]), (SNIFFS[0] + 0.18, top + [0.03, 0.21, 0.56]),
                (SNIFFS[1] - 0.04, top + [0.0, 0.15, 0.40]), (SNIFFS[1] + 0.2, top + [0.02, 0.18, 0.50]))
    A_ = trunk.pin(A_, H, path + stack(0.02 * np.sin(t * 5), 0.01 * np.sin(t * 7), 0), keys(t, (T3 + 0.15, 0), (2.62, 1)), direction=(0.03, -0.55, -0.83))
    big.update(trunk.channels(A_))
    for i in range(1, 6):  # nostrils flare on each sniff
        big[f"trunk.{trunk.n - i + 1:02d}"]["lscale"] = girth(1 + 0.10 * suck / i ** 0.4)
    s.act(bhombol, pose=big, face=dict(lids=0.7), wind=(0.1, -0.1, 0), flutter=0.25)

    for i, at in enumerate(THUMPS):
        s.shake(at, (0.009, 0.018, 0.034)[i], 0.42, 11)
        s.cue("thump", at, gain=(-9, -4, 0)[i])
        n = 1500
        a = rng.random(n) * 6.283
        rad = rng.uniform(0.35, 1.9, n)
        P = np.column_stack([SPOT[0] + np.cos(a) * rad, SPOT[1] - 0.3 + np.sin(a) * rad, np.zeros(n)])
        P[:, 2] = G(P[:, 0], P[:, 1]) + 0.004
        v = np.column_stack([rng.normal(0, 0.12, n), rng.normal(0, 0.12, n), rng.uniform(0.3, 1.0, n) * (0.55, 0.85, 1.25)[i]])
        s.only(fx.burst(f"s05_hop{i}", film.coll, s.abs(at), P, v, gr(n), 0.8, 0.75, rng.random(n) * 0.03, 6.5))
    s.camera(keys(t, (0, (SPOT[0] + 0.12, -2.75, 0.60)), (T3, (SPOT[0] + 0.06, -2.80, 0.62)), (2.75, (SPOT[0] + 0.02, -3.15, 0.66)), (3.8, (SPOT[0], -2.95, 0.68))),
             keys(t, (0, (SPOT[0] + 0.06, 0, 0.58)), (T3, (SPOT[0] + 0.04, 0, 0.60)), (2.72, (SPOT[0] + 0.02, 0, 0.90)), (3.8, (SPOT[0] + 0.02, 0, 0.88))), lens=44, fstop=1.25, focus=(SPOT[0], -0.24, 0.6), handheld=0.004)
    s.fill(["gublu"], (SPOT[0] - 1.6, -2.9, 1.9), (SPOT[0], 0, 0.5), 1.4, 48, energy=keys(t, (0, 50), (T2, 46), (T3, 24), (2.4, 17)))
    s.area("berry_kick", (SPOT[0] + 0.8, -2.2, 1.6), (SPOT[0], -0.4, 0.4), 0.4, 6, (1.0, 0.95, 0.9))
    s.area("rim", (SPOT[0] + 1.5, 1.2, 1.5), (SPOT[0], 0, 0.7), 0.6, 10, (0.55, 0.75, 1.0), energy=keys(t, (T3 - 0.2, 0), (T3 + 0.3, 16)))
    s.cue("lalala", 0.02); s.cue("dark", T2 + 0.1); s.cue("huh", T1 + 0.12); s.cue("shiver", T3 + 0.30)
    for at in SNIFFS:
        s.cue("sniff", at - 0.12)


# ================================================================ 6. REVEAL

def giant(s, head_pitch, head_yaw=0.0, body=0.0, root=GIANT, yaw=0.0):
    F = s.F
    g = float(G(root[0], root[1] + 2.5))
    br = 0.035 * np.sin(s.t * 2.1)
    return {"root": dict(loc=stack(root[0], root[1], np.full(F, g)), rot=stack(0, 0, np.full(F, float(yaw)))),
            "body": dict(loc=stack(0, np.broadcast_to(body, (F,)), br), rot=stack(br * 12, 0, 0)),
            "neck": dict(rot=stack(np.asarray(head_pitch) * 0.35, 0, np.asarray(head_yaw) * 0.4)),
            "head": dict(rot=stack(np.asarray(head_pitch) * 0.65, 0, np.asarray(head_yaw) * 0.6))}


@film.shot("s06_reveal", 1.6)
def s06(s):
    t, F = s.t, s.F
    trem = 0.0045 * np.sin(2 * np.pi * 13 * t)
    yaw = keys(t, (0.0, 12), (0.42, 176, "smoother"))
    tall = keys(t, (0.05, 0), (0.45, 1))
    pose = {"root": stand(SPOT, yaw, F)}
    pose["root"]["loc"] += stack(trem, 0, 0.02 * pulse(t, 0.25, 0.2, 0.2))
    back = keys(t, (0.45, 0), (0.95, 1, "out"))
    pose["hips"] = dict(loc=stack(0, 0, -0.05 * (1 - tall) - 0.03 * back), rot=stack(-5 - 15 * back, 0, 0), scale=squash(-0.06 * back + 0.02 * np.sin(t * 9)))
    pose["head"] = dict(rot=stack(-6 - 27 * back, 0, 150 * trem))
    for side, k in (("L", 1), ("R", -1)):
        st = np.abs(np.sin(2 * np.pi * 3.2 * t + (0 if k > 0 else np.pi / 2))) * keys(t, (0, 1), (0.46, 0))
        pose[f"foot.{side}"] = dict(loc=stack(0, 0, 0.05 * st), rot=stack(-12 * st, 0, 0))
    berry = gublu.point(pose, "spine", (0, -0.385, 0.41), F)
    s.move(plant["berry"], berry, rot_xyz(np.zeros((F, 3))), np.full(F, R))
    s.move(plant["tip"], TIP0 + [-0.03, 0, -0.03])
    hold(pose, berry, F)
    pose.update(overlap(gublu, pose, F, 0.9, extra={"ear.L": stack(16 * back, 30, 0), "ear.R": stack(16 * back, -30, 0)}))
    s.act(gublu, pose=pose, face=dict(lids=1.55, pupil=0.22, brow=1.1, brow_tilt=24, frown=0.9, stretch=0.8, open=0.4, look=(0, 24)), wind=(0.1, -0.15, 0), flutter=0.4, ik=1.0)

    loom = keys(t, (0.3, 0), (1.5, 1))
    big = giant(s, 14 + 16 * loom, -6, -0.20 * loom)
    H = bhombol.rig.fk(big, "head", F)
    z0 = np.zeros((trunk.n, 2))
    e = len(t) - 4
    cobra = trunk.solve((0.75, 0.95, 2.05), (-0.80, -0.42, -0.42), H[e], z0, via=(8, (0.42, 1.75, 1.75)))
    first = trunk.solve((-1.0, 0.75, 1.75), (-0.10, -0.55, -0.83), H[0], z0, via=(8, (-0.45, 1.85, 2.30)))
    A_ = trunk.curve(t, (0, first), (1.05, cobra), (1.7, cobra), lag=0.10, wave=1.5, speed=0.7)
    big.update(trunk.channels(A_))
    for side, k in (("L", 1), ("R", -1)):
        big[f"ear.{side}"] = dict(rot=stack(0, -k * 14 * loom, k * 16 * loom))
    s.act(bhombol, pose=big, face=dict(lids=0.66, lid_lo=0.75, brow=-0.75, brow_tilt=-17, brow_in=0.35, frown=0.9, pupil=0.32, press=0.5,
                                       look=bhombol.aim(big, (SPOT[0], 0, 0.6), F)), wind=(0.25, -0.2, 0.0), flutter=0.3)
    HIT = 0.98
    J, D = trunk.joints(A_, H)
    k = int(np.argmin(np.abs(t - HIT)))
    P, V = fx.cone_burst(rng, 44, J[k, -1] + D[k] * 0.30, D[k], (1.6, 5.2), 17, 0.05)
    s.only(fx.puffs("s06_steam", film.coll, s.abs(HIT), P, V, rng.uniform(0.09, 0.19, 44), 3.4, 3.6, 0.85, rng.random(44) * 0.20, -0.35, 0.55))
    tilt = keys(t, (0.26, 0), (HIT, 1, "smoother"))[:, None]
    a, b = np.array([SPOT[0], 0, 0.62]), np.array([-0.48, 2.2, 3.36])
    s.camera(keys(t, (0, (-1.95, -1.95, 0.36)), (1.7, (-2.05, -2.45, 0.26))), a * (1 - tilt) + b * tilt, lens=keys(t, (0, 30), (HIT, 24.5), (1.7, 25.5)), fstop=4.0,
             focus=np.array([SPOT[0], -0.1, 0.7]) * (1 - tilt) + np.array([-0.6, 2.4, 4.0]) * tilt, roll=keys(t, (0.3, 0), (1.7, -5)), handheld=0.006)
    s.shake(HIT, 0.012, 0.5, 9)
    s.fill(["gublu"], (-2.9, -2.4, 1.6), (SPOT[0], 0, 0.6), 1.0, 40)
    s.fill(["bhombol"], (-3.2, -2.0, 1.2), (-0.6, 2.4, 4.0), 1.6, 230, (0.62, 0.80, 1.0), tag="under")
    s.fill(["bhombol"], (0.6, -1.9, 4.4), (-0.6, 2.5, 4.3), 0.7, 90, (1.0, 0.94, 0.86), tag="eye")
    s.cue("whoosh_up", 0.30); s.cue("growl", 0.50); s.cue("hit", HIT - 0.03); s.cue("snort", HIT); s.cue("gulp", 0.20)


# ================================================================ 7. AAH...

@film.shot("s07_aah", 2.0)
def s07(s):
    t, F = s.t, s.F
    tickle = keys(t, (0.30, 0), (0.40, 1, "back"))
    a1 = pulse(t, 0.80, 0.24, 0.22)
    a2 = keys(t, (1.04, 0), (1.90, 1, "smooth"))
    judder = np.sin(2 * np.pi * 9 * t) * a2
    big = giant(s, 16 * (1 - tickle) + 6 * tickle - 9 * a1 - 25 * a2 + 0.7 * judder, 4 * np.sin(t * 7) * tickle * (1 - a2) - 6 * a2, 0.22 * a2)
    H = bhombol.rig.fk(big, "head", F)
    at = lambda x: H[int(np.argmin(np.abs(t - x)))]
    r = np.array([GIANT[0], GIANT[1], 0])
    z0 = np.zeros((trunk.n, 2))
    low = trunk.solve(r + [1.25, -3.10, 2.35], (-0.25, -0.85, 0.35), at(0), z0, via=(8, r + [0.75, -2.45, 2.15]))
    twitch = trunk.solve(r + [1.35, -3.05, 2.85], (-0.20, -0.75, 0.6), at(0.5), low, via=(8, r + [0.90, -2.45, 2.30]))
    curl = trunk.solve(r + [0.55, -2.95, 5.05], (-0.10, 0.40, 0.90), at(1.85), twitch, via=(8, r + [0.50, -3.35, 3.55]))
    A_ = trunk.curve(t, (0, low), (0.30, low), (0.42, twitch, "back"), (0.58, twitch), (0.84, twitch * 0.5 + curl * 0.5), (1.04, twitch * 0.8 + curl * 0.2), (1.86, curl), lag=0.05, wave=1.0 + 1.6 * a2, speed=1.6)
    big.update(trunk.channels(A_))
    for i in range(1, 7):
        big[f"trunk.{trunk.n - i + 1:02d}"]["lscale"] = girth(1 + 0.07 * (a1 + a2) + 0.035 * np.sin(2 * np.pi * 7 * t) * tickle * (1 - a2))
    for side, k in (("L", 1), ("R", -1)):
        flare = 6 + 26 * a2 + 12 * a1
        big[f"ear.{side}"] = dict(rot=stack(0, -k * flare, k * flare * 0.9 + 3 * judder))
    face = dict(lids=keys(t, (0, 0.62), (0.29, 0.62), (0.40, 1.38, "back"), (0.58, 1.3), (0.80, 0.45), (1.00, 0.95), (1.4, 0.42), (1.86, 0.10)),
                lid_lo=keys(t, (0, 0.75), (0.40, 1.2), (0.58, 1.1), (0.80, 0.2), (1.00, 0.7), (1.4, 0.0), (1.86, -0.55)),
                brow=keys(t, (0, -0.8), (0.29, -0.8), (0.42, 0.7, "back"), (0.80, 0.85), (1.02, 0.5), (1.86, 1.1)),
                brow_tilt=keys(t, (0, -18), (0.29, -18), (0.42, 4), (0.80, 16), (1.02, 6), (1.86, 24)), brow_in=0.3 * (1 - tickle),
                frown=0.8 * (1 - tickle), press=0.5 * (1 - tickle), ooh=0.7 * tickle * (1 - np.maximum(a1, a2)), open=0.2 * tickle + 0.8 * a1 * (1 - a2),
                wide_open=1.25 * a2 + 0.03 * judder, pupil=0.32 + 0.16 * tickle, stretch=0.4 * a2,
                look=stack(9 * tickle * (1 - a2), -14 + 6 * tickle + 20 * a2), cross=12 * tickle * (1 - a2))
    s.act(bhombol, pose=big, face=face, wind=stack(0.25, -0.15 + 0.45 * (a1 + a2), 0.0), flutter=0.3 + 0.3 * a2)
    s.show("frostberry")
    s.move(plant["berry"], (0, 0, -5))
    az, D_ = np.radians(keys(t, (0, 13), (0.55, 15), (1.80, 26, "smoother"))), keys(t, (0, 5.5), (0.6, 5.5), (2.0, 6.0))
    c = r + [0, -1.45, 0]
    s.camera(np.stack([c[0] - np.sin(az) * D_, c[1] - np.cos(az) * D_, keys(t, (0, 3.7), (0.6, 3.6), (1.80, 2.25, "smoother"))], -1), keys(t, (0, c + [0.10, 0, 3.80]), (0.6, c + [0.10, 0, 3.85]), (1.9, c + [0.18, -0.30, 4.12])), lens=36, fstop=3.2,
             focus=c + [-0.3, -0.2, 4.2], roll=keys(t, (0, -4), (2.0, 2)), handheld=0.006)
    s.fill(["bhombol"], r + (-4.6, -5.6, 5.0), r + (0, -1.4, 3.9), 2.0, 420, (0.96, 0.95, 1.0), tag="key")
    s.fill(["bhombol"], r + (-1.4, -6.2, 4.9), r + (0, -1.4, 4.35), 0.6, 60, (1.0, 0.96, 0.9), tag="eye")
    s.cue("tickle", 0.32); s.cue("aah1", 0.54); s.cue("aah2", 1.06)


# ================================================================ 8. CHOO!

BLAST = 0.22

@film.shot("s08_choo", 1.0)
def s08(s):
    t, F = s.t, s.F
    root = np.array([-1.0, 5.2])
    r = np.array([*root, 0])
    go = keys(t, (BLAST - 0.08, 0), (BLAST + 0.03, 1, "in"))
    rec = wobble(t, BLAST + 0.03, 3.2, 4.0)
    big = giant(s, -24 + 42 * go + 8 * rec, 0, 0.30 - 0.60 * go + 0.25 * keys(t, (BLAST + 0.05, 0), (BLAST + 0.35, 1, "out")), root)
    H = bhombol.rig.fk(big, "head", F)
    hb, hf = H[int(np.argmin(np.abs(t - 0.05)))], H[int(np.argmin(np.abs(t - (BLAST + 0.30))))]
    z0 = np.zeros((trunk.n, 2))
    curl = trunk.solve(r + [-0.30, -2.70, 4.75], (0, 0.45, 0.8), hb, z0, via=(8, r + [-0.10, -3.20, 3.30]))
    fire = trunk.solve(r + [-0.20, -3.75, 1.50], (-0.04, -1.0, -0.20), hf, z0, via=(8, r + [-0.05, -2.85, 2.60]))
    A_ = trunk.curve(t, (0, curl), (BLAST - 0.10, curl * 1.05), (BLAST + 0.03, fire, "in"), (1.0, fire), lag=0.03, wave=6 * np.abs(rec), speed=5)
    big.update(trunk.channels(A_))
    for i in range(1, 8):
        big[f"trunk.{trunk.n - i + 1:02d}"]["lscale"] = girth(1 + 0.24 * pulse(t, BLAST + 0.07 - 0.008 * i, 0.06, 0.40) / i ** 0.35)
    for side, k in (("L", 1), ("R", -1)):
        big[f"ear.{side}"] = dict(rot=stack(0, -k * (30 - 62 * go + 26 * rec), k * (26 - 60 * go + 30 * rec)))
    s.act(bhombol, pose=big, face=dict(lids=0.05, lid_lo=-0.6, brow=1.0 - 2.0 * go, brow_tilt=22 - 40 * go, wide_open=1.2 - 0.9 * go, stretch=0.4, puff=0.8 * go),
          wind=stack(0.2, 1.2 * go * np.exp(-3 * np.maximum(t - BLAST, 0)), 0.2), flutter=0.4 + 0.9 * go)

    # Gublu leaves
    hit = BLAST + 0.12
    u = np.clip((t - hit) / 0.72, 0, 1)
    y = -5.6 * (1 - (1 - u) ** 1.7)
    z = 0.42 + 0.95 * 4 * u * (1 - u) * 0.66
    spin = np.where(t > hit, 250 * u ** 0.9, 0)
    cower = keys(t, (0, 0.7), (BLAST, 1))
    M = np.einsum("fij,fjk->fik", rot_xyz(stack(0, 0, np.full(F, 178.0))), rot_xyz(stack(-12 - spin, 0, 0)))
    centre = stack(SPOT[0] + 0.012 * np.sin(t * 80) * (t < hit), y, G(np.full(F, SPOT[0]), y) + z)
    pose = {"root": dict(loc=centre - np.einsum("fij,j->fi", M, np.array([0, 0, 0.42])), R=M)}
    fly = (u > 0).astype(float)
    pose["hips"] = dict(scale=squash(-0.10 * cower + 0.34 * fly * (1 - u)), rot=stack(-6 * cower, 0, 0))
    pose["head"] = dict(rot=stack(-16 + 30 * u, 0, 0))
    for side, k in (("L", 1), ("R", -1)):
        pose[f"arm.{side}"] = dict(rot=stack(-30 - 60 * u + 25 * np.sin(t * 30 + k), -k * (20 + 70 * fly), 0))
        pose[f"foot.{side}"] = dict(loc=stack(k * 0.05 * fly, -0.10 * fly, 0.06 * fly), rot=stack(-40 * fly + 20 * np.sin(t * 26 + k) * fly, 0, k * 20 * fly))
    flat = keys(t, (hit, 0), (hit + 0.05, 1))
    for side, k in (("L", 1), ("R", -1)):
        pose[f"ear.{side}"] = dict(rot=stack(38 * flat + 8 * np.sin(t * 60 + k), k * (30 - 12 * flat), 0))
    pose["tuft"] = dict(rot=stack(58 * flat, 0, 0))
    b0 = np.array([SPOT[0], 0.40, float(G(*SPOT)) + 0.40])
    tb = np.maximum(t - hit - 0.02, 0)
    berry = b0 + stack(0.15 * tb, -4.6 * tb, 7.0 * tb - 3.6 * tb ** 2)
    grip = 1 - keys(t, (hit, 0), (hit + 0.03, 1))
    hold(pose, b0, F)
    s.act(gublu, pose=pose, face=dict(lids=1.55 - 1.5 * keys(t, (hit - 0.05, 0), (hit, 1)), brow=1.1, brow_tilt=24, wide_open=0.95 * fly, frown=0.6 * (1 - fly), stretch=0.6),
          wind=stack(0, -4.2 * flat * np.exp(-1.2 * u), 0.5 * flat), flutter=0.4 + 2.2 * flat, ik=grip)
    s.move(plant["berry"], berry, rot_xyz(stack(-900 * tb, 300 * tb, 0)), np.full(F, R))
    s.move(plant["tip"], TIP0 + stack(-0.03, -0.35 * flat * np.exp(-2 * np.maximum(t - hit, 0)) + 0.02 * np.sin(t * 50) * flat, -0.05 * flat))

    J, D = trunk.joints(A_, H)

    LATE = 0.07

    def spray(n, speed, spread, jitter, late, power=1.0):
        """Grains released over `late` seconds from the moving nostrils."""
        dl = rng.random(n) ** power * late
        i = np.clip(np.round((BLAST + LATE + dl) * s.fps).astype(int) + 2, 0, F - 1)
        P, V = np.empty((n, 3)), np.empty((n, 3))
        for q in np.unique(i):
            m = i == q
            P[m], V[m] = fx.cone_burst(rng, int(m.sum()), J[q, -1] + D[q] * 0.18, D[q] * [1, 1, 0.6], speed, spread, jitter)
        return P, V, dl

    n = 42000
    P, V, dl = spray(n, (4, 17), 17, 0.05, 0.42, 1.5)
    s.only(fx.burst("s08_blast", film.coll, s.abs(BLAST + LATE), P, V, gr(n, 0.002, 0.013), rng.uniform(1.2, 3.0, n), 1.5, dl, 2.5))
    n = 90
    P, V, dl = spray(n, (4, 15), 15, 0.06, 0.34)
    s.only(fx.puffs("s08_cloud", film.coll, s.abs(BLAST + LATE), P, V, rng.uniform(0.18, 0.36, n), 5.0, 2.4, 1.5, dl, -0.2, 0.55))
    n = 16000  # snow torn off the ground along the way
    yy = 0.6 - rng.random(n) ** 0.8 * 7.0
    P = np.column_stack([SPOT[0] + rng.normal(0, 0.45, n), yy, np.zeros(n)])
    P[:, 2] = G(P[:, 0], P[:, 1])
    V = np.column_stack([rng.normal(0, 1.1, n), rng.uniform(-7, -1.5, n), rng.uniform(0.4, 4.2, n)])
    s.only(fx.burst("s08_ground", film.coll, s.abs(BLAST), P, V, gr(n, 0.002, 0.015), 1.8, 1.4, 0.07 + (0.6 - yy) / 14.0 + rng.random(n) * 0.06, 5.0))
    n = 48
    yy = 0.4 - rng.random(n) * 6.8
    P = np.column_stack([SPOT[0] + rng.normal(0, 0.5, n), yy, np.full(n, 0.15)])
    V = np.column_stack([rng.uniform(-3.4, 0.8, n), rng.uniform(-5, -1.0, n), rng.uniform(0.2, 1.8, n)])
    s.only(fx.puffs("s08_wave", film.coll, s.abs(BLAST), P, V, rng.uniform(0.28, 0.55, n), 4.5, 1.6, 1.4, 0.08 + (0.4 - yy) / 13.0, -0.4, 0.46))
    s.shake(BLAST, 0.026, 0.50, 12)
    s.camera(keys(t, (0, (-7.0, -0.55, 1.20)), (BLAST, (-6.9, -0.60, 1.20)), (1.0, (-6.9, -1.60, 1.30))),
             keys(t, (0, (-1.1, 1.15, 1.95)), (BLAST + 0.05, (-1.1, 1.0, 1.92)), (0.86, (-1.1, -1.30, 1.60))), lens=22, fstop=4.0, focus=(-1.1, 0.4, 1.0), roll=keys(t, (BLAST, 0), (BLAST + 0.1, -3), (1.0, 1)), handheld=0.006)
    s.fill(["bhombol"], (-6.4, -1.4, 4.4), (-1.0, 2.2, 2.8), 2.6, 420, (0.88, 0.92, 1.0))
    s.fill(["gublu"], (-4.6, -1.6, 2.4), (-1.3, -1.0, 0.6), 1.6, 110)
    s.cue("choo", BLAST - 0.10); s.cue("blast", BLAST); s.cue("scream", hit + 0.02)
    s.whiteout(0.77, 1.0, 0.88)  # the snow reaches the lens, which is where the next shot begins


# ================================================================ 9. BUTTON

@film.shot("s09_button", 3.85)
def s09(s):
    t, F = s.t, s.F
    PLOP, SLURP, STARE = 1.00, 2.18, 3.02
    s.show("gublu_snowcoat")
    bump = wobble(t, PLOP, 4.6, 6.5)
    tug = pulse(t, SLURP + 0.02, 0.16, 0.10)
    pop_ = wobble(t, SLURP + 0.08, 4.2, 6.0)
    pose = {"root": stand(SPOT, -3.0, F)}
    pose["hips"] = dict(rot=stack(-2, 2.2 * np.sin(t * 1.7), 0), scale=squash(-0.17 * bump + 0.05 * tug - 0.09 * pop_ + 0.010 * np.sin(t * 2.6)))
    sigh = keys(t, (STARE + 0.30, 0), (STARE + 0.50, 1), (STARE + 0.90, 0.2))
    pose["head"] = dict(rot=stack(-1.5 + 3 * bump - 3 * tug + 3.5 * sigh, 0, 0), loc=stack(0, 0, 0.018 * tug - 0.012 * sigh))
    look = keys(t, (0, (0, 0)), (PLOP + 0.20, (0, 0)), (PLOP + 0.32, (0, 30), "back"), (2.58, (0, 31)), (2.72, (13, 24)), (2.86, (-13, 24)), (STARE, (0, -1), "out"))
    lids = keys(t, (0.0, 0.0), (0.46, 0.0), (0.55, 1.12, "back"), (PLOP - 0.02, 1.1), (PLOP + 0.03, 0.0), (PLOP + 0.14, 0.0), (PLOP + 0.25, 1.35, "back"), (1.55, 1.2), (1.72, 0.82), (SLURP - 0.05, 0.86),
                (SLURP + 0.05, 1.55, "back"), (2.90, 1.5), (STARE + 0.05, 0.50), (4.0, 0.47))
    lo = keys(t, (0.0, 0.0), (0.46, 0.0), (0.55, 1.0), (PLOP - 0.02, 1.0), (PLOP + 0.03, 0.0), (PLOP + 0.14, 0.0), (PLOP + 0.25, 1.1), (1.55, 0.9), (1.72, -0.35), (SLURP - 0.05, -0.35), (SLURP + 0.05, 1.45), (2.90, 1.3), (STARE + 0.05, 0.5))
    face = dict(lids=lids, lid_lo=lo, blink=blink(t, 0.70, 0.86, STARE + 0.42), look=look, cross=keys(t, (PLOP + 0.24, 0), (PLOP + 0.34, 7), (2.55, 7), (2.7, 0)),
                pupil=keys(t, (0, 0.44), (PLOP + 0.25, 0.44), (PLOP + 0.42, 0.66), (SLURP, 0.62), (SLURP + 0.08, 0.26), (2.9, 0.28), (STARE + 0.1, 0.42)),
                brow=keys(t, (0, 0), (0.55, 0.2), (PLOP, 0.1), (PLOP + 0.28, 1.0, "back"), (SLURP, 0.8), (SLURP + 0.08, 1.35, "back"), (2.9, 1.2), (STARE + 0.05, -0.35)),
                brow_tilt=keys(t, (0, 0), (PLOP + 0.28, 9), (SLURP, 9), (SLURP + 0.08, 18), (2.9, 16), (STARE + 0.05, -5)))
    s.act(gublu, pose=pose, face=face, wind=(0, 0, 0), flutter=0.0, ik=0.0)
    keep = ("eye.", "cornea.", "lidU", "lidD", "nose")
    for n, o in gublu.obj.items():
        if o.type in {"MESH", "CURVES"} and not n.startswith(keep):
            bake_hide(o, s.f, np.ones(F))

    root, turn = np.array([-3.10, 3.25]), 22.0
    big = giant(s, keys(t, (0, 8), (1.8, 14), (2.4, 14), (2.7, 4)), 0, 0, root, turn)
    H = bhombol.rig.fk(big, "head", F)
    crown = gublu.point(pose, "head", (0, -0.015, 1.075 + R * 0.93), F)
    still = gublu.point({"root": pose["root"]}, "head", (0, -0.015, 1.075 + R * 0.93), F)[0]
    z0 = np.zeros((trunk.n, 2))
    k = int(np.argmin(np.abs(t - SLURP)))
    ready = trunk.solve(still + [-0.06, 0.10, 0.45], (0.16, -0.25, -0.95), H[k], z0, via=(8, still + [-0.72, 1.15, 1.35]))
    top = R + 0.20  # the last joint sits this far above the fruit when the nostrils touch it
    path = keys(t, (1.30, still + [-0.42, 0.45, 1.55]), (1.72, still + [-0.12, 0.18, 0.66], "smoother"), (1.86, still + [-0.10, 0.15, 0.52]), (1.96, still + [-0.12, 0.17, 0.63]), (SLURP - 0.06, still + [-0.030, 0.045, top + 0.03], "in"),
                (SLURP + 0.10, still + [-0.030, 0.045, top + 0.05]), (SLURP + 0.55, still + [-0.45, 0.50, 1.75], "in"), (SLURP + 0.9, still + [-0.7, 0.8, 2.4]))
    A_ = trunk.pin(np.repeat(ready[None], F, 0), H, path, 1.0, direction=(0.16, -0.22, -0.96), bend=0.012)
    big.update(trunk.channels(A_))
    travel = keys(t, (SLURP + 0.06, 0), (SLURP + 0.50, 9.5, "lin"))
    for i in range(trunk.n):  # the berry's bulge runs up the trunk
        d = (trunk.n - 1 - i) - travel
        amp = np.exp(-(d / 0.75) ** 2) * (t > SLURP + 0.05) * (t < SLURP + 0.54)
        w = 1 + 0.55 * amp + 0.25 * pulse(t, SLURP, 0.10, 0.10) * max(0, 1 - (trunk.n - 1 - i) / 3)
        big[f"trunk.{i + 1:02d}"]["lscale"] = girth(w)
    s.act(bhombol, pose=big, face=dict(lids=1.0, smile=0.8), wind=(0.12, -0.1, 0), flutter=0.3)

    fall = np.clip((t - (PLOP - 0.40)) / 0.40, 0, 1)
    b = crown + stack(0.03 * (1 - fall), 0, 2.9 * (1 - fall ** 2) - 0.030 * keys(t, (PLOP, 0), (PLOP + 0.05, 1)) + 0.05 * pulse(t, PLOP + 0.16, 0.09, 0.09))
    inn = keys(t, (SLURP, 0), (SLURP + 0.085, 1, "in"))[:, None]
    b = b * (1 - inn) + trunk.joints(A_, H)[0][:, -1] * inn
    sq = 1 - 0.5 * inn[:, 0]
    s.move(plant["berry"], np.where(t[:, None] < PLOP - 0.40, 30.0, b), rot_xyz(stack(-160 * (1 - fall), 40 * (1 - fall), 0)), R * stack(sq, sq, 1 + 0.35 * inn[:, 0]))
    for o in [plant["berry"], *plant["berry"].children_recursive]:
        bake_hide(o, s.f, (t > SLURP + 0.10).astype(float))
    s.move(plant["tip"], TIP0 + [-0.05, -0.05, -0.06])

    n = 46  # the powder cloud clears towards the lens
    P0 = np.column_stack([SPOT[0] + rng.normal(0, 0.9, n), rng.uniform(-1.7, 0.5, n), rng.uniform(0.0, 1.5, n)])
    V0 = np.column_stack([rng.normal(0, 0.9, n) + 0.3, rng.uniform(-0.7, 0.6, n), rng.uniform(-0.1, 0.9, n)])
    s.only(fx.puffs("s09_clear", film.coll, s.abs(-0.25), P0, V0, rng.uniform(0.45, 0.80, n), 1.6, 1.2, rng.uniform(0.6, 1.25, n), 0.0, -0.1, 0.72))
    n = 3500
    P0 = np.column_stack([SPOT[0] + rng.normal(0, 1.3, n), rng.uniform(-0.7, 2.0, n), rng.uniform(0.1, 3.2, n)])
    V0 = np.column_stack([rng.normal(0, 0.4, n), rng.normal(-0.2, 0.4, n), rng.uniform(-0.6, 0.5, n)])
    s.only(fx.burst("s09_dust", film.coll, s.abs(-0.2), P0, V0, gr(n, 0.0014, 0.0065), 1.0, rng.uniform(0.9, 2.8, n), 0.0, 0.8))
    top_ = np.array([SPOT[0], -0.02, float(G(*SPOT)) + 1.09])
    grains("plop", s, PLOP, top_, 1800, (0.4, 1.7), 1.2, (0.0016, 0.009))
    grains("slurp", s, SLURP + 0.04, top_, 1100, (0.8, 2.4), 0.6, (0.0016, 0.008))
    s.camera(keys(t, (0, (SPOT[0] + 0.12, -3.20, 0.74)), (2.8, (SPOT[0] + 0.08, -3.05, 0.76)), (4.0, (SPOT[0] + 0.04, -2.45, 0.76))),
             keys(t, (0, (SPOT[0] + 0.02, 0, 0.90)), (1.5, (SPOT[0] + 0.02, 0, 0.96)), (2.7, (SPOT[0] + 0.02, 0, 0.96)), (4.0, (SPOT[0], 0, 0.78))), lens=keys(t, (0, 42), (1.5, 39), (2.7, 39), (4.0, 46)), fstop=1.8, focus=(SPOT[0], -0.28, 0.75), handheld=0.003)
    s.area("fill", (SPOT[0] - 1.7, -2.8, 1.9), (SPOT[0], 0, 0.6), 1.3, 26, (1.0, 0.95, 0.88))
    s.iris((SPOT[0], -0.28, float(G(*SPOT)) + 0.69), (3.30, 3.48, 3.62, 3.72), radius=0.30)
    s.cue("wind_settle", 0.0); s.cue("blink", 0.70); s.cue("blink", 0.86); s.cue("fall", PLOP - 0.40); s.cue("plop", PLOP); s.cue("happy", PLOP + 0.34)
    s.cue("sneak", 1.42); s.cue("slurp", SLURP - 0.02); s.cue("bulge", SLURP + 0.10); s.cue("yummy", 2.50); s.cue("deadpan", STARE); s.cue("blink", STARE + 0.42); s.cue("sigh", STARE + 0.32); s.cue("end", 3.45)


if __name__ == "__main__":
    film.run()
