# Writing films

Normally Claude writes the story file for you. This page is for everybody who wants to read it, change it or write one alone.

- [The first film](#the-first-film)
- [People](#people) · [Things and effects](#things-and-effects) · [Time](#time) · [Cameras](#cameras) · [Sound and words](#sound-and-words)
- [Formats and quality](#formats-and-quality) · [Following a sample](#following-a-sample) · [Long films](#long-films) · [Extending the studio](#extending-the-studio)

## The first film

```powershell
.\studio new my_film        # a small ready-made story in films/my_film/film.py
.\studio board my_film      # storyboard: films/my_film/board.png
.\studio preview my_film    # small video with sound
.\studio make my_film       # the finished film, subtitles and cover
```

Add `--mute` to `plan`, `board` and `preview` while you try things out: then no voices are bought and their length is guessed.

A story file is Python that reads like a play. Calls follow one another; the studio finds out how long everything takes.

```python
film = Story("my_film", __file__, title="Berry Trouble", size="tall", pace="lively")
ziggy, plop = film.cast("ziggy"), film.cast("plop", size=1.1)

with film.scene("garden", light="morning", music="playful", name="morning"):
    berry = film.prop("berry", at=(0.5, 0), size=2.0)
    ziggy.place(-1.2, 0)
    ziggy.look(berry).feel("excited").voice("wow")
    plop.enter("right", to=(1.5, 0.1), style="sneak")
    ziggy.say("Mine!", "angry", to=plop, do="stomp")
    film.brawl(ziggy, plop, sec=2)
    film.shot("close", ziggy, move="push")
    ziggy.do("cry")
    film.ending("iris")
film.run()
```

`x` runs from left to right (about -4 to 4), `y` away from the audience (about -2 to 3). A bug is about 1 high, a child 1.1, an adult 1.7.

**`.\studio words` prints every name a story understands**: characters, places, props, effects, actions, moods, sounds, music and voices. A wrong name is answered with a suggestion.

## People

| | |
|---|---|
| Coming and going | `place(x, y)`, `enter("left", to=(0, 0), style="run")`, `exit("right")`, `hide()`, `show()` |
| Moving | `walk(to)`, `run(to)`, `sneak(to)`, `fly(to, height=1.6)`, `turn(to)`, `fling(to, height=0.9)` for somebody who is thrown through the air |
| Acting | `do("wave")` and 77 more, `do("spin", sec=0.6, times=3)`, `do("point", at=berry)` |
| Feeling | `feel("sly")` lasts until the next feeling |
| Looking | `look(berry)`, `look(plop)`, `look("camera")`, `look("up")`. Without a word from you everybody looks at whoever speaks or moves |
| Speaking | `say("Mine!", "angry", to=plop, do="stomp")`, `voice("giggle")` for sounds without words |
| Resting | `sit("bench")`, `lie()`, `sleep()`, `stand()` |
| Changing | `grow(1.8)`, `max_.becomes(gorr)` |

Two of a kind: `film.cast("grit", name="ant2")`. A whole crowd: `film.crowd("grit", 5)`.

A blow lands before the story goes on, so the result comes right after it:

```python
gorr.do("punch", at=thorn)
film.effect("hit", at=thorn.head)
thorn.feel("pain").fling(to=(3.5, 2.6), height=0.9)
```

## Things and effects

```python
ball = film.prop("ball")                    # nowhere until somebody holds it
plop.pick(ball).throw(ball, at=ziggy)       # also: hold, drop, give, eat
film.prop("sign", at=(1.6, 1.3), size=1.6, text="FINISH")
film.effect("stars", at=ziggy.above)
film.effect("explosion", at=(0.5, 1.0), after=0.4)
film.brawl(ziggy, plop, sec=2)              # the two fight in a rolling cloud of dust
```

Blows, falls, landings and explosions already have their sounds.

## Time

| | |
|---|---|
| `with film.together():` | everything inside begins at the same moment |
| `with film.track():` | inside `together()`: one after another |
| `film.wait(0.5)` | a pause; every joke needs one |
| `after=0.4` | begins a little later |
| `wait=False` | the story goes on at once |

## Cameras

Without a word from you the director frames and cuts by himself. For the shots that matter, say it before the action:

```python
film.shot("close", ziggy, move="push")
film.shot("full", [ziggy, plop], angle=-20)
film.shot("low", gorr, move="shake")
```

The shot holds until the next one, or until `film.auto()`.

- **Kinds:** `wide full medium close extreme two over low high top behind pov insert follow`
- **Moves:** `still push pull orbit pan track crane shake zoom`
- **`angle`:** degrees around the subject, from -45 (left) to 45 (right)

In `tall` the picture is narrow: put two people at most 1.5 apart.

## Sound and words

```python
film.music("chase")                         # film.music(None) is silence
film.sfx("slide_whistle_down")              # a name from the list, or any sound in your own words
film.narrate("Long ago, in a small garden ...")
film.title("BERRY TROUBLE")
film.label("Five minutes later")
film.card("To be continued", sub="Part 2 tomorrow")
film.cover(pos="bottom")                    # the picture of this moment becomes the cover
film.ending("iris")                         # or "fade", "cut"
```

Subtitles: `Story(..., captions="clean")` or `"pop"`. `say(..., en="...")` adds an English line to another language.
How a line is spoken can stand in brackets: `say("[whispering] Is it gone?")`.

## Formats and quality

| `size` | Pixels | For |
|---|---|---|
| `wide` | 1920 × 1080 | YouTube |
| `tall` | 1080 × 1920 | Reels, Shorts, TikTok |
| `square` | 1080 × 1080 | feeds |
| `portrait` | 1080 × 1350 | feeds |
| `cinema` | 1920 × 804 | the big screen |

`.\studio make my_film --size tall,wide` makes both; each one is framed and drawn by itself.
`--quality good` draws finer, and about three times slower.

## Following a sample

```powershell
.\studio study "C:\Videos\sample.mp4" my_sample
```

The studio measures cuts, rhythm, sizes, camera moves, light and music and writes `samples/my_sample/study.md`. `Story(..., like="my_sample")` then gives your film the same rhythm. Your characters and your story stay your own.

## Long films

- Build them out of scenes of 20 to 60 seconds. Every new place or time is a new `with film.scene(...)`.
- One minute is about 1,440 pictures, 35 to 70 minutes of drawing on an RTX 3060. `.\studio make my_film --shots s01,s02` draws a part.
- After a change only the changed shot and what follows it in the same scene is drawn again. Several scenes make changes cheap.
- Put the acts into files of their own next to `film.py`: `acts/one.py` with `def act(film, ziggy, plop): ...`, then `from acts import one` and `one.act(film, ziggy, plop)`.

## Extending the studio

| You want | Write |
|---|---|
| a character | `assets/characters/<name>/build.py`, then `.\studio build <name>`. The easiest start is a copy of a similar one |
| an action | a method of `Performer` in `studio/moves.py` and an entry in `ACTIONS` |
| a prop, an effect, a place | a function with `@prop`, `@effect` or `@place` in `studio/props.py`, `effects.py` or `places.py` |
| a material | a function with `@surface("name")` in `studio/surfaces.py` |
| something nobody thought of | `film.custom(fn)` runs `fn(director, scene)` inside Blender |

The names appear in `.\studio words` by themselves. [CLAUDE.md](../CLAUDE.md) explains how the parts hang together, and `.\studio test` tells whether everything still works.

[Back to the README](../README.md)
