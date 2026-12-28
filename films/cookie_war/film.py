"""Cookie War: two hungry bugs, one cookie, and somebody slow. No words. Told in the rhythm of samples/last_berry."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from studio.story import Story  # noqa: E402

film = Story("cookie_war", __file__, title="Cookie War", size="tall", pace="quick", like="last_berry", seed=4)
ziggy, plop, noodle = film.cast("ziggy"), film.cast("plop"), film.cast("noodle")

with film.scene("kitchen", light="morning", music="playful"):
    cookie = film.prop("cookie", at=(0.0, 0.0), size=3.2)
    ziggy.place(-1.7, 0.0)
    noodle.hide()
    # 1. something wonderful
    film.shot("close", ziggy, move="push")
    ziggy.look(cookie).feel("wonder").voice("wow")
    film.auto()
    plop.enter("right", to=(1.7, 0.0), style="run")
    plop.look(cookie).feel("excited").voice("yum")
    # 2. mine! no, mine!
    film.shot("two", [ziggy, plop])
    with film.together():
        ziggy.look(plop).feel("angry")
        plop.look(ziggy).feel("angry")
    film.wait(0.6)
    film.shot("full", [ziggy, plop], angle=4)
    with film.together():
        ziggy.run(to=cookie)
        plop.run(to=cookie)
    film.shot("two", [ziggy, plop], move="shake", angle=4)
    film.cover(pos="top", after=1.68)                                     # nose to nose, the cookie between them; the words above, on nobody
    film.brawl(ziggy, plop, sec=2.0)
    # 3. somebody slow was faster
    noodle.place(2.1, -1.5, face="left")
    noodle.show()
    film.shot("full", [noodle, cookie], angle=-16)
    cookie.move((1.35, -1.6), sec=0.7, height=0.9, spin=500)
    noodle.feel("sly").eat(cookie)
    film.shot("close", noodle, move="push")
    noodle.look("camera").feel("happy").voice("burp")
    # 4. too late
    film.shot("two", [ziggy, plop], angle=-6)
    with film.together():
        ziggy.look(noodle).feel("surprised")
        plop.look(noodle).feel("surprised")
        ziggy.voice("gasp")
    film.shot("full", [ziggy, plop], angle=-6)
    with film.together():
        ziggy.do("faint")
        with film.track():                                               # first his eyes, then all of him
            plop.do("dizzy", sec=0.64, after=0.2).feel("sleep")
            plop.do("fall", sec=0.96)
    film.shot("close", noodle)
    noodle.look("camera").feel("sly").voice("giggle")
film.run()
