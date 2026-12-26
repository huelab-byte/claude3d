"""The Wrong Snowball: a small joke wakes something big."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from studio.story import Story  # noqa: E402

film = Story("wrong_snowball", __file__, title="The Wrong Snowball", size="wide", pace="lively", captions="clean", lang="en", seed=2)
pip, aska, yuko = film.cast("pip"), film.cast("aska"), film.cast("yuko", size=2.1)

with film.scene("snow", light="morning", music="funny"):
    ball, big = film.prop("snowball", size=1.6), film.prop("snowball", size=9)
    pip.place(-2.0, -0.5)
    aska.place(0.7, -0.4, face="right")
    yuko.place(2.9, 2.2, face="left")
    yuko.feel("sleep")
    # 1. a plan
    pip.hold(ball)
    film.shot("medium", pip, move="push")
    pip.look(aska).feel("sly").voice("snicker")
    film.auto()
    # 2. it goes wrong
    aska.look(yuko).feel("wonder")
    film.shot("full", [pip, aska, yuko], angle=-8)
    pip.throw(ball, at=yuko.head, sec=0.75, height=0.7)
    film.shot("close", yuko, move="push")
    yuko.feel("furious").voice("growl")
    film.wait(0.3)
    film.auto()
    # 3. who was that?
    film.shot("low", yuko, move="push")
    yuko.walk(to=(2.3, 0.7))
    yuko.voice("roar", do="roar")
    film.shot("medium", pip, move="push")
    pip.say("It was him!", "afraid", to=yuko, do="point", at=aska)
    film.shot("close", aska, move="push")
    aska.say("What?!", "surprised", to=pip)
    # 4. a fair answer
    film.shot("low", yuko, move="push")
    yuko.hold(big, "B")
    yuko.feel("sly")
    film.wait(0.7)
    film.shot("full", [pip, aska, yuko], angle=-8)
    pip.feel("afraid")
    yuko.throw(big, at=pip, sec=0.55, height=0.5)
    pip.do("fall")
    film.shot("medium", pip, move="push")
    film.effect("stars", at=pip.above)
    pip.feel("confused").do("dizzy")
    film.shot("close", aska)
    aska.look("camera").feel("joy").voice("laugh", do="laugh")
film.run()
