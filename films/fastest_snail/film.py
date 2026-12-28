"""The Fastest Snail: she sleeps through a race, facing the wrong way, and wins it with one sneeze. No words.

    studio board fastest_snail       storyboard in seconds
    studio preview fastest_snail     quick video with sound
    studio make fastest_snail        the finished video

Wish: to win. In the way: she is a snail and asleep. Turn: the dust of the favourites makes her sneeze, and the recoil carries her over the line
while those two fight. Last laugh: she has not noticed any of it, and at the finish her nose tickles again. Picture 9 is the first one again
(FINISH instead of START), and the second sneeze would blow her back to the start: a Reel can run round and round.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from studio.story import Story  # noqa: E402

film = Story("fastest_snail", __file__, title="The Fastest Snail", size="tall", pace="quick", captions="none", lang="en", tail=0, seed=1)

noodle, bruno, grit = film.cast("noodle", size=0.9), film.cast("bruno", size=1.1), film.cast("grit", size=1.05)

START, FINISH, SIDE = -2.8, 1.6, 0.64                                     # where the snail sleeps, where she comes down, how far the others stand from her

with film.scene("garden", light="morning", music="funny", name="race"):
    film.prop("sign", at=(START, 1.3), size=1.6, text="START")
    film.prop("sign", at=(FINISH, 1.3), size=1.6, text="FINISH")
    bruno.place(START - SIDE, 0.3, face=50)
    grit.place(START + SIDE, 0.3, face=50)
    noodle.place(START, -0.4, face=-50)                                   # asleep, and the wrong way round
    noodle.feel("sleep")

    # 1. on the start line: two who want to win and one who sleeps
    film.shot("full", [noodle, bruno, grit], angle=-8, move="push")
    film.effect("zzz", at=noodle, sec=5, size=0.8)
    with film.together():
        bruno.look(noodle).feel("sly").do("point", at=noodle)
        grit.look(noodle).feel("joy").do("laugh")
    with film.together():                                                 # ready ...
        bruno.look("right").feel("determined")
        grit.look("right").feel("determined")
    film.wait(0.2)

    # 2. GO! A cloud of dust, and she has not noticed
    film.title("GO!", sec=0.7)                                            # gone again before the next picture, where it would cover her eyes
    film.sfx("honk")
    film.wait(0.2)
    with film.together():
        bruno.run(to=(START + 1.9, 0.5), sec=0.9)
        grit.run(to=(START + 2.6, 0.0), sec=0.9)
        film.effect("trail", at=bruno.feet, sec=0.9, size=1.5)
        film.effect("trail", at=grit.feet, sec=0.9, size=1.5)
        with film.track(after=0.5):
            film.shot("full", noodle, angle=-12)
            for k in range(4):
                film.effect("dust", at=noodle, size=1.7, after=0.28 * k)
            film.wait(1.9)

    # 3. neck and neck (they change places at the cut, nobody sees it)
    bruno.place(-1.25, 0.1, face="right")
    grit.place(-0.45, 0.0, face="right")
    film.shot("follow", [bruno, grit], angle=25, move="track")
    with film.together():
        bruno.run(to=(0.05, 0.3), sec=1.4)
        grit.run(to=(0.75, 0.1), sec=1.4)
        bruno.look(grit, after=0.6)
        grit.look(bruno, after=0.8)
        film.effect("trail", at=bruno.feet, sec=1.4)
        film.effect("trail", at=grit.feet, sec=1.4)
        film.effect("speedlines", at=grit, sec=1.4)

    # 4. one step before the line they get in each other's way
    bruno.feel("angry")
    grit.feel("angry")
    film.shot("full", [bruno, grit, (FINISH, -0.4, 1.6)], angle=-8)
    with film.together():
        film.brawl(bruno, grit, sec=4.7)
        with film.track(after=1.3):
            # 5. the dust tickles
            film.music(None)
            film.shot("close", noodle, angle=-30, move="push")
            film.effect("dust", at=noodle, size=0.8)
            noodle.do("sneeze", sec=2.2, wait=False)
            film.wait(1.3)
            film.shot("full", noodle, angle=-8)
            film.wait(0.12)
            film.effect("puff", at=(START - 0.5, -0.7, 0.45), size=0.7)   # what comes out in front pushes her away behind
            noodle.fly(to=(FINISH, -0.4), height=1.6, sec=2.0, face=50, wait=False)
            noodle.do("spin", sec=0.6, times=3, wait=False)
            film.wait(0.4)
            # 6. over their heads and over the line
            film.music("funny")
            film.shot("full", [bruno, grit, (FINISH, -0.4, 1.9)], angle=-8)
            film.wait(0.98)
            film.cover("THE *FASTEST*|SNAIL", pos="top", after=0.11)      # a snail in the air and FINISH to read; the words in the sky, on nobody
            film.wait(0.62)

    # 7. silence, and two open mouths
    film.music(None)
    noodle.feel("sleep")
    film.effect("dust", at=noodle, size=1.2)
    film.effect("zzz", at=noodle, sec=5, size=0.8, after=0.4)
    bruno.look(noodle).feel("surprised")
    grit.look(noodle).feel("surprised")
    film.wait(0.6)
    film.shot("medium", [bruno, grit], angle=14)
    with film.together():
        bruno.do("peek", side="R", sec=1.2)                               # leans back, wide-eyed
        film.sfx("gasp")
        grit.do("gasp", after=0.1)
        bruno.look("camera", after=0.65)
        grit.look("camera", after=0.75)
        film.wait(1.25)

    film.shot("close", noodle, angle=30, move="push")                     # what they see
    noodle.look("camera").feel("sleep").voice("giggle", wait=False)
    film.wait(1.7)

    # 8. the first picture again, at the other end (and in the mirror: now she looks to the right)
    bruno.place(FINISH - SIDE, 0.3, face=35)
    grit.place(FINISH + SIDE, 0.3, face=-35)
    film.shot("full", [noodle, bruno, grit], angle=8, move="push")
    film.music("funny")
    film.effect("confetti", at=noodle.above, size=1.2)
    film.sfx("crowd")
    with film.together():
        bruno.feel("sad").do("facepalm")
        grit.look(noodle).feel("confused").do("shrug")

    # 9. oh no, not again: back to the start, where the film begins
    film.shot("medium", [bruno, grit], angle=4)
    film.music(None)
    bruno.look(noodle).feel("afraid")
    grit.look(noodle).feel("afraid")
    noodle.do("sneeze", sec=1.9, wait=False)
    film.wait(1.25)
    film.effect("splat", at=(FINISH + 0.45, -0.7, 0.45), size=0.55)       # a thin spray this time: a poof would hide Grit, who stands behind it
    noodle.fly(to=(START, -0.4), height=1.6, sec=1.0, wait=False)
    film.wait(0.5)
    bruno.look("camera").feel("confused")
    grit.look("camera").feel("confused")
    film.wait(0.6)

film.run()
