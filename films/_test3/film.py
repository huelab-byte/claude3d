import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from studio.story import Story  # noqa: E402

film = Story("_test3", __file__, title="Snow Thief", size="wide", pace="normal", seed=9)
aska, yuko, pip, hazel, scorch, gublu, bhombol = [film.cast(n) for n in ("aska", "yuko", "pip", "hazel", "scorch", "gublu", "bhombol")]
with film.scene("snow", light="golden", music="adventure"):
    fish = film.prop("fish", at=(0.2, -0.3), size=1.5)
    aska.place(-1.8, 0.2)
    pip.place(1.4, 0.0)
    pip.look(fish)
    pip.walk(to=fish, style="waddle")
    pip.pick(fish)
    aska.say("Hey! Drop it!", "angry", to=pip, do="stomp")
    pip.exit("right", style="run")
    aska.run(to=(2.0, 0.2))
    aska.do("sigh")
    yuko.enter("back", to=(0.4, 1.6), style="march")
    yuko.do("roar")
    film.wait(0.3)
with film.scene("forest", music="mystery"):
    hazel.place(-0.9, 0)
    scorch.place(1.0, 0.3)
    hazel.sneak(to=(-0.2, -0.2))
    scorch.sleep(sec=2.0)
    film.shot("close", on=scorch)
    film.wait(1.2)
    film.auto()
    hazel.do("tiptoe")
    scorch.stand()
    scorch.feel("surprised")
    hazel.do("startle")
    hazel.do("hug", at=scorch)
with film.scene("beach", music="happy"):
    gublu.place(-1.2, -0.3)
    bhombol.place(2.6, 2.0)
    gublu.do("wave", at=bhombol)
    bhombol.look(gublu)
    bhombol.feel("happy")
    gublu.do("dance")
film.run()
