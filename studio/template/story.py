"""__NAME__: a new cartoon.

    studio board __NAME__       storyboard in seconds
    studio preview __NAME__     quick video with sound
    studio make __NAME__        the finished video
    studio words                every character, place, thing, action, feeling and sound there is
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent)]                   # the studio, and files of your own next to this one
from studio.story import Story  # noqa: E402

# size: wide (YouTube) tall (Reels, Shorts, TikTok) square portrait cinema     pace: calm normal lively quick     like="name" follows a studied sample
film = Story("__NAME__", __file__, title="A Snack for Two", size="wide", pace="lively", captions="none", lang="en")

ziggy, plop = film.cast("ziggy"), film.cast("plop")                       # the characters

with film.scene("garden", light="morning", music="playful"):
    cookie = film.prop("berry", at=(0.4, -0.1), size=2.0)
    ziggy.place(-1.6, 0)
    ziggy.look(cookie).feel("wonder").voice("wow")
    plop.enter("right", to=(1.7, 0))
    plop.look(cookie).feel("sly")
    with film.together():                                                 # both at the same time
        ziggy.run(to=cookie)
        plop.run(to=cookie)
    ziggy.feel("angry").do("stomp")
    plop.do("shrug", at=ziggy)
    ziggy.feel("happy").do("laugh")

film.run()
