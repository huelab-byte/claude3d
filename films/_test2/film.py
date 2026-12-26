import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from studio.story import Story  # noqa: E402

film = Story("_test2", __file__, title="Max and the Blob", size="tall", pace="lively", seed=2, captions="pop", lang="en")
max_, nova, bolt, gloop = film.cast("max"), film.cast("nova"), film.cast("bolt"), film.cast("gloop")
with film.scene("city", light="golden", music="action"):
    max_.place(-1.0, 0.2)
    nova.place(0.6, 0.0)
    bolt.enter("right", to=(2.2, 0.3), style="run")
    bolt.say("Intruder alert!", "afraid", to=max_, do="point", at="left")
    max_.say("I will handle this.", "determined", to=nova, do="hips")
    gloop.enter("left", to=(-3.2, -0.2))
    gloop.voice("growl")
    nova.do("startle")
    ball = film.prop("football", at=(0.0, -0.7), size=1.4)
    max_.pick(ball)
    max_.throw(ball, at=gloop)
    gloop.fling(to=(-3.9, 0.6), height=0.7, turns=0)
    with film.together():
        max_.do("cheer")
        nova.do("dance")
    nova.fly(to=(2.0, 1.5), height=1.6)
    nova.do("high_five", at=max_) if False else nova.do("wave", at="camera")
with film.scene("ship", music="space", transition="flash"):
    max_.place(-0.8, 0)
    max_.sit(on=0.35)
    bolt.place(1.0, 0.2)
    tab = film.prop("tablet", at=(1.0, 0.0))
    bolt.hold(tab, "B")
    bolt.say("Course is set, captain.", "happy", to=max_)
    film.shot("over", on=max_, to=bolt)
    max_.say("To the stars!", "excited", do="point", at="up")
    film.auto()
    bolt.give(tab, max_)
    max_.look("camera")
    film.wait(0.5)
film.run()
