import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from studio.story import Story  # noqa: E402

film = Story("_test4", __file__, title="Everywhere", size="wide", pace="lively", seed=3)
C = {n: film.cast(n) for n in ("max", "thorn", "gorr", "nova", "zorp", "inky", "noodle", "bruno", "dotty", "buzzby", "grit", "pest", "leo", "zoe", "dr_vex", "bolt", "blink", "cinder", "moss", "foxy", "rex", "stripes", "rafi", "mini", "dadu", "nila")}


def two(place, a, b, light=None, **o):
    s = film.scene(place, light=light, **o)
    return s, C[a], C[b]


s, a, b = two("planet", "max", "thorn")
with s:
    a.place(-1.4, 0)
    b.place(1.5, 0.2)
    a.do("point", at=b)
    film.effect("beam", at=a.hand_r, to=b)
    film.effect("explosion", at=b, after=0.4)
    b.do("fall", after=0.4)
    a.becomes(C["gorr"])
    C["gorr"].do("roar")
s, a, b = two("rooftop", "nova", "dr_vex")
with s:
    a.place(-1.2, 0)
    b.place(1.4, 0.4)
    b.feel("sly").do("laugh")
    film.effect("lightning", at=(0.2, 1.0))
    a.do("punch", at=b)
    film.effect("hit", at=b.head)
s, a, b = two("space", "leo", "inky")
with s:
    a.place(-1.0, 0)
    b.place(1.0, 0.2)
    b.do("wave", at=a)
    film.effect("portal", at=(0, 2.0, 1.2), size=1.4)
    a.do("startle")
s, a, b = two("kitchen", "noodle", "grit")
with s:
    a.place(-0.9, 0)
    b.place(1.0, 0)
    c = film.prop("cookie", at=(0.1, -0.4), size=3)
    b.pick(c, "B")
    a.feel("sad")
    film.effect("tears", at=a.head)
s, a, b = two("cave", "cinder", "blink")
with s:
    a.place(-1.0, 0)
    b.place(1.0, 0)
    film.effect("fire", at=(0, 0.6))
    a.do("dance")
    b.do("clap")
s, a, b = two("desert", "rex", "foxy")
with s:
    a.place(-1.5, 0)
    b.place(0.8, 0)
    a.run(to=b)
    film.effect("dust", at=a.feet)
    b.do("jump")
s, a, b = two("meadow", "dotty", "buzzby")
with s:
    a.place(-0.8, 0)
    b.place(0.9, 0.1)
    b.fly(to=(0.3, -0.4), height=0.8)
    film.effect("hearts", at=b.above)
s, a, b = two("room", "rafi", "mini")
with s:
    a.place(-0.8, 0)
    b.place(0.8, 0)
    g = film.prop("gift", at=(0, -0.4))
    a.do("clap")
    film.effect("confetti", at=(0, 0, 1.6))
s, a, b = two("lab", "zoe", "bolt")
with s:
    a.place(-0.9, 0)
    b.place(0.9, 0)
    a.do("think")
    film.effect("idea", at=a.above)
    b.do("nod")
s, a, b = two("park", "nila", "dadu")
with s:
    a.place(-0.8, 0)
    b.place(0.9, 0)
    b.do("explain", at=a)
    film.effect("bubbles", at=(0, 0, 1.2))
s, a, b = two("village", "stripes", "moss")
with s:
    a.place(-1.1, 0)
    b.place(1.0, 0)
    a.do("roar")
    b.do("faint")
    film.effect("stars", at=b.above)
s, a, b = two("studio", "zorp", "pest", colour="#ffcf4a")
with s:
    a.place(-0.8, 0)
    b.place(0.9, 0)
    a.do("salaam")
    b.do("dizzy")
film.run()
