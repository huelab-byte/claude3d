---
name: video
description: Make a finished 3D cartoon video in this studio from one message - an idea, a script, or a sample video to follow. Use whenever the user wants a new cartoon, short, reel, episode, story or motion video, gives a video as a sample, or wants an existing film of this project changed. Works for long and short films in every format.
argument-hint: "<idea or sample video> [length] [tall|wide|square]"
---

# One message in, a finished video out

The user gives an idea, a script or a sample video: $ARGUMENTS
You are writer, director and producer. Do every step yourself and deliver the finished file. Ask only when something cannot be decided sensibly
(at most one question). Talk to the user in the language they write (many write Bengali, also in Latin letters), short and plain, and say in a few words what you are doing while you work.
They dislike waiting without news: show the storyboard and the preview as soon as they exist.

All commands run in the project folder with PowerShell: `.\studio <command>` (in Bash `./studio.sh <command>`).

## 0. What is wanted

- **Kind**: slapstick without words (tiny bugs), snow and jungle adventure, hero and alien action, talking comedy, song, explainer, advert. International by default:
  English or wordless. Use Bengali speech only when they ask for it or the story is about the Bangla family characters.
- **Format**: `tall` for Reels, Shorts and TikTok, `wide` for YouTube, `square`/`portrait` for feeds. Nothing said: short film -> `tall`, over 90 seconds -> `wide`.
- **Length**: nothing said -> 20 to 40 seconds. Long films: see "Long films".
- **Originality**: designs, names, melodies and stories are our own. When they name a cartoon (Larva, Ice Age, Ben 10 ...) take the *type* (pace, humour, setting),
  never its characters, names, logos or plots. The same goes for a sample: follow how it is told, not what it shows.

## 1. A sample video (when there is one)

`.\studio study "C:\path\sample.mp4" my_sample` writes `samples/my_sample/`. Speech in the sample costs a few credits; `--no-voice` leaves it out.
Read `study.md` and look at the pictures in `sheets/`. The guessed picture sizes are often wrong: correct them from the sheets with
`.venv\Scripts\python.exe studio\study.py --sizes my_sample "1 wide, 2-4 close, 5 medium"`.
Then `Story(..., like="my_sample")` gives the film the same rhythm, near/far mixture and camera movement. Take over yourself: how the opening catches, where the turns
come (`beats`), whether anybody speaks, humour, length, format, kind of music, captions, how it ends. Characters and plot are new.
A link instead of a file: ask for the file (downloading other people's videos is the user's decision).

## 2. Write the story

Write it down for yourself first: who wants what, what is in the way, three attempts that get worse, a turn nobody expects, a last laugh.
- **Seconds 0-2**: something is already happening or strange. No greeting, no slow pan. The first picture decides whether anyone stays.
- One clear wish everybody understands without words. One place, two or three characters, one or two things for a short film.
- Something changes every 2-4 seconds: action -> reaction -> consequence. Give every joke its reaction (`feel`, `look("camera")`, a pause of 0.3-0.6 s).
- Contrast: big and small, loud and silent, fast and frozen. Silence before the bang.
- The end returns to the beginning or turns it round; for Reels it may flow into the first picture (`Story(..., tail=0)` leaves out the dark half second at the end).
- Lines are short (3-9 words). In wordless films use `voice("giggle")`, `voice("gasp")`, `voice("blah")` instead of `say`.
- 30 seconds are about 12-18 calls that take time. `.\studio plan` tells the true length.

## 3. Write the film

`.\studio new my_film`, then rewrite `films/my_film/film.py` below its import lines. `.\studio words` prints all names (`.\studio words props` only one group); unknown names are refused with
suggestions. `assets/characters/cast.jpg` shows everybody. The finished films are good examples: `fastest_snail` (tall, wordless), `cookie_war` (tall, a fight over one thing), `wrong_snowball` and
`max_to_the_rescue` (wide, with words).

```python
film = Story("my_film", __file__, title="Berry Trouble", size="tall", pace="lively", like=None, quality="fast", captions="pop", lang="en", seed=1)
ziggy, plop = film.cast("ziggy"), film.cast("plop", size=1.1)            # film.cast("grit", name="ant2") for a second one; film.crowd("grit", 5)
with film.scene("garden", light="morning", music="playful", name="morning"):      # transition="fade|dissolve|flash|wipe|circle" for the way it begins
    berry = film.prop("berry", at=(0.5, 0), size=2.0)                    # at=None: nowhere until somebody holds it
    ziggy.place(-1.2, 0)                                                 # x: left - right +   y: towards the audience - , away +   (about -4..4, -2..3)
    ziggy.look(berry).feel("excited").voice("wow")
    plop.enter("right", to=(1.5, 0.1), style="sneak")                    # walk run sneak march skip tired sad strut waddle
    ziggy.say("Mine!", "angry", to=plop, do="stomp")                     # words, feeling, listener, action with it; en="..." adds an English subtitle
    with film.together():                                                # at the same time; `with film.track():` inside = one after another
        ziggy.run(to=berry); plop.run(to=berry)
    plop.pick(berry).throw(berry, at=ziggy)                              # hold drop give eat; berry.move((2, 0), height=1)
    film.effect("stars", at=ziggy.above); ziggy.do("dizzy")
    film.brawl(ziggy, plop, sec=2)                                       # the two fight: fists, shoves, bangs, a little dust
    film.shot("close", ziggy, move="push"); ziggy.do("cry")              # your own camera: it holds for what is told after it, until the next shot() or auto()
    film.shot("full", [ziggy, plop, (0, 0, 1.6)], angle=-8)              # several people, and a point that has to be in the picture too
    film.sfx("slide_whistle_down"); film.music(None)                     # an accent by name, any sound by description, silence
    film.title("BERRY TROUBLE"); film.label("Five minutes later"); film.card("To be continued", sub="Follow for part 2")
    film.cover(pos="bottom")                                             # the picture of this moment becomes the cover (without it: the best face)
    film.ending("iris")                                                  # last of all: a circle closes around the last face ("fade", "cut"); never cut right after the last line
film.run()
```
- Calls follow one another. `wait=False` goes on at once, `after=0.4` starts later, `film.wait(0.5)` is a pause.
- `feel` lasts until the next feeling. Everybody looks at whoever speaks or moves by themselves; `look(...)` when it matters (a character, a thing, a point, `"camera"`, `"up"`).
- More to say about a call: `place(x, y, face="right")` (degrees, a side or somebody), `turn(to)`, `run(to, sec=1.2)`, `do("spin", sec=0.6, times=3)`, `look(plop, after=0.5)`, `effect(..., sec=5, size=0.8)`.
- Coming and going: `enter("left", to=(0, 0), style="run")`, `exit("right", style="run")`, `hide()`, `show()`. Things: `pick(x)`, `hold(x, "B")` (both hands), `give(x, to)`, `throw(x, at=)`, `drop()`, `eat(x)`.
- A story-teller: `film.narrate("Long ago ...")`; `film.narrator = "narrator_woman"` for another voice. For explainers and fairy tales; keep the pictures moving under it.
- `fly(to, height=1.6, sec=2)`, `sit("bench")`, `lie()`, `sleep()`, `stand()`, `grow(1.8)`, `max_.becomes(gorr)` (transformation).
- Asleep on their feet: `feel("sleep")` with `film.effect("zzz", at=noodle, sec=5)`. `sleep()` lays down whoever has legs. Who sleeps does not follow the others with the eyes.
- To put somebody elsewhere unseen: `place(...)` right before the `film.shot(...)` that begins the next picture.
- A blow: `gorr.do("punch", at=thorn)` (or `"kick"`) walks up first and goes on at the very moment it lands, so tell the result right after it:
  `film.effect("hit", at=thorn.head)`, `thorn.feel("pain").fling(to=(3.5, 2.6), height=0.9)` or `thorn.do("fall")`. `film.shot("low", [gorr, thorn], move="shake")` before it makes it big.
- `fling(to, height, turns=1)`: thrown backwards through the air, head over heels, lands on the back in a puff of dust and gets up again. After a blow, an explosion, a slip, a huge sneeze. `fly` is for those who want to fly.
- **Cameras**: without a word from you the director frames and cuts by itself, which is a fair first draft. The good films set nearly every shot by hand: one `film.shot(...)` before each beat, big enough to read on a
  phone. In `tall` the picture is narrow: two people at most 1.5 apart, `medium` and `close` for faces, `full` for actions; three people side by side get small. `angle=` + moves the camera to the right (-45 to 45).
  `over` needs a wide picture. `.\studio board` names the shots in which something stands in the way.
- **Room**: keep the action between x -3.5 and 3.5, in the garden and the jungle in `tall` between -3.5 and 2.3 (tall leaves at the edge), and signs and big things behind it (y 1 to 2).
- A new scene for every new place or time. The same place twice keeps its look; give the scenes names.
- Blows, falls, explosions and landings already have their sounds. `film.sfx("honk")` adds an accent (`.\studio words noises`).
- Contests over one thing: let both `run(to=thing)` inside `together()`, then `film.brawl(...)`, and let a third one get it. The camera steps back by itself so that both and the bangs fit in; do not ask for `close` during a brawl.
- No fitting character? See the skill `character`, or write a `build.py` like the ones in `assets/characters/`; it takes minutes.
- Something the language has no word for: `film.custom(fn)` runs `fn(director, scene)` in Blender.

## 4. Look, then improve

`--mute` guesses the voices instead of buying them. Without it `plan`, `board`, `preview` and `make` buy what is new, once: spoken lines, laughs and gasps (`voice(...)`), the shouting in a `brawl`.

1. `.\studio plan my_film --mute`: length and shot list. Too long: cut, do not speed up.
2. `.\studio board my_film --mute`, then **look at `films/my_film/board.png`** (with titles and labels, one picture from the middle of each shot). Check: is every picture readable at a glance? Is the joke visible? Faces free, nobody inside
   somebody else, nothing cut off that matters, things where hands are, three shots in a row not alike, first picture strong? Fix the story and repeat; it takes seconds.
   Doubtful moments: `tools\blender\blender.exe -b --factory-startup --python films\my_film\film.py -- --mute --play s03 --step 4` draws a movement into `work/peek/`,
   `--peek "s03@0.1,0.8;s05@0.3"` single moments (seconds inside the shot). `.venv\Scripts\python.exe studio\sheet.py out.png 6 300 films\my_film\work\peek\*.png` puts them on one sheet.
3. Send the storyboard to the user with two or three sentences about the story, and go on without waiting for an answer.
4. `.\studio preview my_film` speaks the lines (credits: about one per letter; a new music mood once about 760), makes the sound and a small video. Look at two pictures a second of it, then send it.
   See `.\studio doctor` for the credits left. Tell the user before a film would use more than 5,000. `--no-credits` makes sound and music only from what is already there.

## 5. The finished video

`.\studio make my_film` draws, mixes, writes subtitles and a cover with the title (`.\studio thumb my_film "other words"` for another one). Look at the cover too: face or joke visible, no words over it? Run it in the background. One picture takes 1.5 (kitchen, town) to 3 seconds (fur, snow), 24 pictures a second: half a
minute of film is 18 to 35 minutes. The command says how long it will take; **above one hour ask the user first** (then `--yes`). It can be stopped any time and carries on later. After a
change only the changed shot and what follows it in the same scene is drawn again; earlier shots and other scenes stay, so several scenes make changes cheap. Several films may be started at once, their drawing queues by itself; never start a second command on a film that is still at work. `--size tall,wide` makes both formats (each is framed and drawn by itself). `--quality good` is a finer, three times slower drawing.
Then `.\studio check my_film`, and look yourself at 8-12 pictures of the finished video (ffmpeg, `studio/sheet.py`). Repair what is wrong before you deliver.

Deliver: the video, the cover, and a caption for the post in the user's language and in English (a hook in the first line, short sentences the way people talk, a question that makes them
comment, 5-8 hashtags; keep it as `films/my_film/caption.txt`). Say plainly what you did not check. Publishing is the user's step.

## Long films

- Build acts out of scenes of 20-60 seconds; every scene has its own small wish, turn and end. A new place or light every minute, a running joke, a quiet moment before the last third.
- One minute is about 1,440 pictures, 35 to 70 minutes of drawing. For more than 2 minutes agree on story and preview first; an episode of 5 minutes and more is best drawn overnight (the PC stays awake by itself).
- Write long stories in several files next to `film.py`: `acts/one.py` with `def act(film, ziggy, plop): ...`, then `from acts import one, two` and `one.act(film, ziggy, plop)`, so that a change touches one part.
- `.\studio make my_film --shots s01,s02` draws a part. Scenes that did not change are neither built nor drawn again.
- Series: same characters, `title` with the number, same opening picture. Clips for Reels: a second story file with the best scene, `size="tall"`.

## When something is wrong

| What you see | What to do |
|---|---|
| Two characters inside each other | more distance in `place`/`enter(to=...)`, or `walk(to=other)` |
| Someone hidden behind another | other x or y, or `film.shot("full", who, angle=35)` |
| A face too dark | another `light=`; `night`, `neon`, `space` are dark by nature |
| A line sounds wrong | another stage direction `"[whispering] ..."`, or `take=1` for another try |
| Dull, slow | shorter waits, `pace="quick"`, one more turn, a reaction close-up |
| "unknown ..." | the message lists what there is |
| Blender stopped | the end of `films/my_film/work/build_<scene>.log` tells why |
| Anything else | `.\studio doctor`, `.\studio test` |
