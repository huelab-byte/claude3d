import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from studio.story import Story  # noqa: E402

film = Story("_test", __file__, title="Berry Trouble", size="wide", pace="lively", seed=4)
ziggy, plop = film.cast("ziggy"), film.cast("plop")
with film.scene("garden", light="morning", music="playful"):
    berry = film.prop("berry", at=(0.5, -0.1), size=2.2)
    ziggy.place(-1.6, 0)
    ziggy.feel("happy")
    ziggy.do("look_around")
    ziggy.look(berry)
    ziggy.feel("excited").voice("wow")
    plop.enter("right", to=(1.6, 0))
    plop.look(berry)
    plop.feel("sly")
    film.wait(0.6)
    with film.together():
        ziggy.run(to=berry)
        plop.run(to=berry)
    ziggy.say("Mine!", "angry", to=plop, do="stomp")
    plop.say("No, mine!", "furious", to=ziggy)
    plop.do("push", at=ziggy)
    ziggy.do("fall")
    plop.feel("joy").do("laugh")
    film.wait(0.4)
film.run()
