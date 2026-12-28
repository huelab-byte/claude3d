# 3D Cartoon Studio: working notes

One message in, a finished 3D cartoon out. A story file says who does what; the studio acts, frames, cuts, lights, draws, speaks and mixes it.
Blender (EEVEE) draws, ElevenLabs and Python make the sound, ffmpeg joins them. `README.md` is the guide for users (English), `README.bn.md` the same in Bangla, `docs/` has the details.

- **Not set up yet** (no `.venv` or no `tools/blender`), or something is missing: use the skill `setup`.
- **A new video, a sample to follow, a change to a film**: use the skill `video` (`.claude/skills/video/SKILL.md`). It has the whole way from the idea to the caption.
- **A new or changed character**: use the skill `character`.
- Characters, names and stories are always the user's own: never copy a known cartoon.
- Talk to the user in the language they write (many write Bengali, also in Latin letters), short and plain. Show storyboard and preview early. Ask before anything draws longer than an hour.

## Commands

`.\studio help` lists them all (in Git Bash: `./studio.sh help`; the `.cmd` stumbles over spaces in arguments there). `new`, `plan`, `board`, `preview`, `make`, `check` take the name of a film; `words` prints every name a story understands.
`board` takes seconds, `preview` about two minutes, `make` 1.5 to 3 seconds a picture (24 a second; a minute of film is 35 to 70 minutes), with `--quality good` 4 to 7. `make` carries on where it stopped and draws only what changed.
`.\studio test` runs all self-tests, `.\studio test plan` one group (code words library plan guides draw video sound study). `.\studio build all` makes every character again: half a minute to a minute each, for all 38 about half an hour.

## How it hangs together

```
films/NAME/film.py  -> story.py     plans: speaks the lines, lays every action on a timeline
                    -> cutting.py   cuts: which shot when, in the rhythm of a sample if there is one
                    -> direct.py    in Blender: place, characters, props, effects, cameras  -> work/SCENE.blend
                       moves.py (actions), hands.py (hands on the face, never in the head), moods.py (feelings), speech.py (lips),
                       places.py props.py effects.py light.py (the world)
                       surfaces.py: what things are made of (wood, brick, glaze, clay, bark, straw, peel ...), for props.py and places.py
                    -> farm.py/shoot.py   draw   -> work/frames/
                    -> mix.py       voices, music (eleven.py), effects (foley.py, synth.py)   -> work/sound.wav
                    -> finish.py    joins, titles, captions, cover
study.py            looks at a sample video -> samples/NAME/study.json, study.md
smoke.py            simulates the puffs of dust and the clouds once -> studio/textures/ (12 minutes, only after a change in it); effects.py and places.py show them on cards lit by the scene
figure.py           the body they all share; people.py (faces, skin, hands), hairdo.py, wardrobe.py, animals.py, creatures.py, things.py:
                    the model kit behind assets/characters/*/build.py
```

- `work/` belongs to the main format, `work_wide/`, `work_tall/` ... to the others.
- Every shot has a fingerprint of the story, the characters and the code that draws it. **Changing `studio/direct.py`, `places.py`, `props.py`, `effects.py`, `light.py`, `materials.py`, `surfaces.py`,
  `smoke.py` or `render.py` makes finished pictures stale**: finish code work first, then draw. The same is true for `moves.py`, `hands.py` and `cutting.py` when somebody moves or is framed differently.
  One fault in a finished film: draw only its shots again with `make NAME --shots s10 --again`, the other pictures stay. `make` writes the cover anew: keep one made by hand.
- A change in a story must spare the shots before it. So nothing may depend on the length or the number of a scene: no mean over the whole scene, chance only from a generator of its own
  (`dice` in `cutting.py`, `default_rng(self.seed + n)` in `moves.py`). `.\studio test guides` checks this.
- One command per film at a time (`films/NAME/.busy` guards it); several films may be started together, their drawing queues by itself.
- A character is rebuilt with `.\studio build name` after a change in its `build.py`, all of them after a change in `figure.py` and friends. Hand edits in Blender are lost then.
  After such a change run `.\studio test library`: in a few seconds it tells whether every recipe still works (an option of one family must not have the name of another family's option).

## Conventions

- "Gublu and the Last Berry" is the measure for every look: put new characters and effects next to a picture of it. No plastic skin, no clay dust, no two people with the same face.
- **Dust and smoke are a thin, low veil: characters stay visible in every picture.** `thick` in `effects.py` is an optical depth (0.10 takes a third of the light, 1.0 is a wall) and overlapping cards add up.
  Clouds of different effects that meet share it (`room`), and `through` limits what one burst of puffs may add up to: a story may ask for dust as often as it likes at one spot.
- Shapes are cartoon, materials are close to the real ones: give everything a surface from `surfaces.py` (`kit.box(..., "brick")`), `glow=` is then 1 / its size in metres (about 3 for things in the hand, 0.2 for giant ones in the kitchen).
  "matte", "gloss" and "plastic" are for what really is plain. A new surface: a function with `@surface("name")`.
  Materials share one namespace (`W_<name>`), so a surface must not be called like one that `places.py` or `effects.py` already makes: beam, mist, cloud, puff, halo, rim, ray, wave. Otherwise boards turn black.
- One unit is about a metre. Bugs and animals are about 1 high, children 1.1, adults 1.7, Bhombol 5. Z is up. Characters face the camera at yaw 0, that is -Y; + turns them to screen right.
- Angles are (pitch, roll, yaw) in degrees. Pitch + leans forward or looks down. "L" is the character's own left, +X. 24 pictures a second.
- Face: look lids lid_lo lid_tilt blink brow brow_tilt brow_in pupil cross, and the mouth shapes listed in each `asset.json`. The header of `studio/actor.py` says what the numbers mean.
  In films the pupils stay on the camera's side when somebody looks far aside (`_seen_eyes` in `direct.py`), otherwise only white is left.
- Clothes of people are woven cloth with short fibres on it (`materials.cloth`, `wardrobe.nap`); `nap=0` in a garment leaves the fibres out, `nap=2` makes it woolly.
- `preview.png` and `cast.jpg` are drawn with Cycles, the engine of Gublu's film (`portrait.py`, `.\studio picture name|all`, about ten seconds each). `fast` films leave the finest cloth fibres out: there they would be dark specks.
- A gesture that belongs to the face gets a line `self.touch(side, w, spot)` besides `self.arm(...)` (spots: `SPOTS` in `hands.py`). The directions of `arm` fit somebody built like a child;
  with short arms or a big head `hands.py` lays the hand on the spot, makes the arms a little longer for it and keeps every hand out of the head. Noodle's stumps stay down, except when she eats.
- A new action is a method of `Performer` in `moves.py` plus an entry in `ACTIONS`; a new effect, prop or place a function with the decorator used in its file. `lexicon.py` collects the names.

## Things that went wrong before

- Two commands on the same film destroyed each other's pictures. That is why there is a lock: wait, do not work around it.
- Nobody likes long renders. Preview first; `--quality good` only when asked for.
- Weather and other endless effects must not decide how long a shot is.
- Several Blenders at once can fill the graphics card ("Malloc returns null"); `blender()` in `cli.py` then tries again and in the end waits for the film that is being drawn.
- The memory is shared with other programs. With less than about 8 GB free Blender stops, or ends normally with pink and purple skin and cloth ("C9999: out of memory" in the log),
  once even with black clothes and grass in the sky and nothing in the log. `turns.patience` waits for memory before every picture, `turns.hands` says how many Blenders fit side by side,
  `farm.py` and `cli.py` notice the rest and draw again. A strange picture: draw it once more before looking for a fault in the code. Start one Blender at a time.
- Patches of light that come and go on the ground from picture to picture (Max's city, 2,500 times): EEVEE had no room for all the shadows, `render_1.log` says "Shadow buffer full".
  `shoot.py` gives them 1024 MB, `farm.py` tells when that is not enough either. Both files are not part of the fingerprint: nothing becomes stale.
- Somebody who changes places at a cut: every shot has two extra pictures at each end for the motion blur. `_cut` and `_hold` in `direct.py` and `since` in `moves.py` keep the old place out of the new picture.
- `Performer.eyes()` may only be kept once `settled` is set: before that the ways are not laid out yet and everybody would look at where somebody used to be.
- Caterpillars on their back had the tail in the floor: `_chain` in `moves.py` lets it sweep round to the front, and the snail goes over sideways. Whoever lies: height from `_bed()`, no number of your own.
- Speed lines swung with the steps of the runner: they follow `course()` in `effects.py`, the way without the bobbing. Use it for everything that trails behind somebody.
- Colour borders between big faces look like saw teeth: soft edges or an own mesh.
- A form of your own (`Shape(lambda P: ...)` in `sdf.py`) needs honest `lo` and `hi`: `join` and `cut` skip points far from that box, so with a wrong one parts disappear.
- Mouths: the back of the skin is painted as the inside of the mouth (`materials.mouth_inside`). Look at a new face with `.\studio poses name faces` before using it in close-ups.
- Bhombol's trunk hides his mouth. When he speaks turn him a few degrees.
- `--quality good` (Cycles) used to draw dark hair and coloured fur far too pale. The people of `people.py` and the new animals (Aska, Yuko, Pip) are right in both engines (looked at on 24.12.2026); look at one picture of anybody else with coloured fur first.
- Materials with a glow must not count as lamps (`render.setup` takes care of it); set `m["lamp"] = True` if one should light the scene.
- The ElevenLabs key is in `.env.local`. Never open or print that file. A new key: skill `set-api-key` (`.\studio key`), a window of its own takes it (`studio/key.ps1`). Finished sounds are kept in `cache/`, so only new ones cost credits.
- Printing Bangla from Python on Windows needs `PYTHONUTF8=1`.
- The folder of a user may have a Bangla name: `cv2.imread`, `cv2.imwrite` and freetype cannot open such paths, read and write the bytes yourself.
- `setup.ps1` started from Git Bash finds the tar of Git first, which knows no zip: it calls curl and tar by their full Windows paths.

## Films written shot by shot (the older way)

`films/gublu_and_the_last_berry` and `films/gublu_says_hello` use `studio.film.Film` with one function per camera set-up and a `sound.py`. That way still works (`preview`, `make`, `sound`,
`finish`) and gives full control over every bone, for a shot that needs it:

- Inside a shot `s.t` is the time in seconds, one value per frame. Animate with `keys(t, (time, value), ...)`. Ready-made moves are in `studio/acting.py`; add them with `act.blend(...)`, close with `act.finish(...)`.
- Bones, Gublu: root hips spine head ear.L/R arm.L/R fore.L/R hand.L/R foot.L/R tail tuft, and hand_ik.L/R with `ik=1` to hold things.
  Bhombol: root body neck head tail ear.L/R leg_f.L/R leg_b.L/R; move the trunk with `motion.Trunk` or `act.trunk_wave`.
- `s.speak(actor, "[cheerful] ...", at=0.5)` returns the mouth movement and places the voice; `s.cue("name", time)` marks a moment that `sound.py` gives a sound.
- Every cut starts at a new thousand (shot 2 is frame 2001 onwards), so motion blur never mixes two shots.
