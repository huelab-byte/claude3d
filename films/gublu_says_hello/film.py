"""gublu_says_hello: a new cartoon with characters from the library.

Each @film.shot is one camera set-up. Inside it `s.t` is the time in seconds, one value per frame.

    studio preview gublu_says_hello      quick look (1-2 minutes)
    studio film gublu_says_hello         the finished video
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from studio import acting as act  # noqa: E402
from studio.anim import blink, keys, pulse  # noqa: E402
from studio.film import Film  # noqa: E402
from studio.motion import stack  # noqa: E402

film = Film("gublu_says_hello", HERE)
film.stage("frost_valley")                                    # the set
gublu, bhombol = film.cast("gublu"), film.cast("bhombol")     # the characters
PLACE = (-1.2, 0.0)                                           # where Gublu stands
film.place("ice_shards", -3.3, 1.7, size=0.55, turn=30)       # extra objects, as many as you like
film.place("pine_tree", 2.3, 3.2, size=0.42, turn=80)


@film.shot("s01_hello", 2.9)
def s01(s):
    t = s.t
    lips = s.speak(gublu, "[cheerful] হ্যালো বন্ধুরা! আমি গুবলু!", at=0.55)
    pose = act.blend(act.stand(PLACE, 0, s), act.breathe(s), act.hop(s, 0.10), act.wave(s, "L", 0.45, 2.3), act.nod(s, 1.75))
    face = dict(lids=1.05 + 0.25 * pulse(t, 0.6, 0.15, 0.5), blink=blink(t, 1.35, 2.5), smile=0.75, brow=0.35 + 0.4 * pulse(t, 0.7, 0.2, 0.5), **lips)
    s.act(gublu, pose=act.finish(gublu, pose, s), face=face, wind=(0.15, -0.05, 0), flutter=0.3)
    s.camera(keys(t, (0, (-1.00, -3.90, 0.70)), (2.9, (-1.10, -2.45, 0.80))), keys(t, (0, (-1.12, 0, 0.60)), (2.9, (-1.12, 0, 0.78))), lens=44, fstop=2.0, focus=(PLACE[0], -0.2, 0.7), handheld=0.004)
    s.fill(["gublu"], (-2.9, -2.9, 2.0), (PLACE[0], 0, 0.6), 1.4, 55)
    s.cue("hop", 0.10)
    s.cue("land", 0.46)


@film.shot("s02_friend", 3.4)
def s02(s):
    t = s.t
    lips = s.speak(bhombol, "[shy, sweet] আর আমি… ভোম্বল!", at=0.75, amount=2.6)
    down = keys(t, (0.0, 0), (0.6, 1))
    big = act.giant(s, (-0.55, 4.2), yaw=8, pitch=8 - 5 * down)
    big = act.trunk_wave(bhombol, big, s, 0.30, 2.5)
    s.act(bhombol, pose=big, face=dict(lids=1.0, blink=blink(t, 0.5, 2.6), smile=0.6, brow=0.4, look=(-4, -14), **lips), wind=(0.15, -0.1, 0), flutter=0.3)

    pose = act.blend(act.stand(PLACE, keys(t, (0, 0), (0.35, 0), (0.75, 38), (2.0, 38), (2.4, 0)), s), act.breathe(s),
                     act.turn_head(s, (0.3, 0, 0), (0.7, 26, -24), (1.95, 26, -24), (2.35, 0, 0)), act.laugh(s, 2.3, 3.5))
    face = act.laughing_face(s, 2.35, 3.6)
    face["lids"] = face["lids"] + 0.35 * pulse(t, 0.75, 0.12, 0.8)
    s.act(gublu, pose=act.finish(gublu, pose, s), face=dict(face, look=stack(keys(t, (0.25, 0), (0.5, 24), (1.9, 24), (2.2, 0)), keys(t, (0.25, 0), (0.5, 22), (1.9, 22), (2.2, 0)))), wind=(0.15, -0.05, 0), flutter=0.3)
    s.camera(keys(t, (0, (-2.0, -4.9, 0.60)), (3.4, (-1.9, -4.5, 0.65))), (-0.70, 1.2, 1.95), lens=23, fstop=5.6, focus=(PLACE[0], 0.4, 0.8), handheld=0.004)
    s.fill(["gublu"], (-2.9, -2.9, 2.0), (PLACE[0], 0, 0.6), 1.4, 55)
    s.fill(["bhombol"], (-4.8, -2.6, 4.6), (-0.55, 2.7, 3.8), 2.0, 420, (0.96, 0.95, 1.0), tag="key")
    s.cue("giggle", 2.35)
    s.cue("end", 2.95)
    s.iris((PLACE[0], -0.2, film.ground(*PLACE) + 0.72), (2.85, 3.05, 3.20, 3.32), radius=0.24)


if __name__ == "__main__":
    film.run()
