"""Max to the Rescue: a boy, a strange watch and a very big problem."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from studio.story import Story  # noqa: E402

film = Story("max_to_the_rescue", __file__, title="Max to the Rescue", size="wide", pace="quick", captions="clean", lang="en", seed=6)
max_, gorr, thorn = film.cast("max"), film.cast("gorr", size=1.5), film.cast("thorn", size=1.6)

with film.scene("city", light="dusk", music="action"):
    # 1. trouble
    film.shot("low", thorn)
    thorn.place(2.0, 0.6)
    film.effect("shockwave", at=thorn.feet, size=1.4)
    thorn.feel("angry").do("stomp")
    film.effect("explosion", at=(3.6, 2.6), size=1.2)
    thorn.voice("roar", do="roar")
    # 2. a boy who is not afraid
    film.shot("medium", max_, move="push")
    max_.place(-2.0, 0.0)
    max_.say("Not in my city!", "determined", to=thorn)
    film.auto()
    max_.becomes(gorr, colour="#46e0ff")
    # 3. one punch
    film.shot("low", gorr, move="push")
    gorr.feel("determined").do("flex")
    film.auto()
    gorr.run(to=(0.1, 0.35), face=thorn)
    film.shot("low", [gorr, thorn], move="shake")
    thorn.feel("wonder")
    film.wait(0.35)
    gorr.do("punch", at=thorn)
    film.effect("hit", at=thorn.head, size=1.8)
    thorn.feel("pain").fling(to=(3.5, 2.6), height=0.85, wait=False)
    film.wait(1.45)
    # 4. and back to normal life
    film.auto()
    gorr.becomes(max_, colour="#46e0ff")
    film.shot("close", max_, move="push")
    max_.look("camera").feel("proud")
    max_.say("Easy.", "sly")
    film.ending("iris")
film.run()
