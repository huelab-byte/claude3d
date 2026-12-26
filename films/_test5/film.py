import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from studio.story import Story  # noqa: E402

film = Story("_test5", __file__, title="Trophy Trouble", size="tall", pace="quick", captions="pop", lang="en", seed=5)
leo, zoe, grit, bruno, pip, moss = (film.cast(n) for n in ("leo", "zoe", "grit", "bruno", "pip", "moss"))

with film.scene("park", light="noon", music="happy", name="bench"):
    film.title("TROPHY TROUBLE")
    cup = film.prop("frostberry", at=(0.0, -0.3), size=1.2)
    zoe.place(-1.4, 0.2)
    leo.enter("right", to=(1.0, 0.0))
    seats = film.map()["seats"]
    if seats:
        zoe.sit(next(iter(seats)))
        zoe.say("Finally, a break.", "happy")
        zoe.stand()
    leo.pick(cup, "B").feel("proud")
    leo.say("It is mine!", "excited", do="jump")
    film.effect("shield", at=leo.body, size=0.9)
    zoe.do("facepalm")
with film.scene("kitchen", light="day", music="funny", name="ants", transition="wipe"):
    ants = film.crowd("grit", 4)
    crumb = film.prop("cookie", at=(0.0, 0.2), size=3)
    for i, a in enumerate(ants):
        a.place(-1.5 + i, 0.9 - 0.25 * (i % 2))
    bruno.place(0.2, -0.9)
    bruno.do("dance")
    film.label("Meanwhile...")
    with film.together():
        for a in ants:
            a.do("cheer")
    bruno.grow(1.9)
    film.effect("shockwave", at=bruno.feet)
    bruno.do("roar")
    with film.together():
        for a in ants:
            a.do("tremble")
with film.scene("snow", light="day", music="adventure", name="ice", transition="circle"):
    rock = film.prop("ice_shards", at=(-1.9, 1.5), size=0.5)
    b = film.prop("frostberry", at=(0.3, -0.2), size=1.3)
    pip.place(-0.9, 0)
    moss.place(1.2, 0.1)
    film.narrate("Far away, in the north.")
    pip.look(b).feel("wonder")
    film.effect("splash", at=(0.3, -0.2))
    pip.hide()
    film.wait(0.5)
    pip.show()
    moss.sleep()
    film.effect("zzz", at=moss.above)
    film.wait(1.0)
    film.card("To be continued", sub="Follow for part 2")
film.run()
