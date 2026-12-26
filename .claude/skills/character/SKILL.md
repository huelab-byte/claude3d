---
name: character
description: Create a new 3D character, creature or object for this cartoon studio, or change the look of an existing one. Use when the user describes someone new for a film (person, animal, bug, robot, alien, monster, talking object, mascot) or wants a saved one changed.
argument-hint: "<who it is and what it looks like>"
---

# A new character: $ARGUMENTS

Characters are short Python files: `assets/characters/<name>/build.py` describes the look, `.\studio build <name>` models, rigs and saves it (seconds), and from then on every
film can say `film.cast("<name>")`. All share the same skeleton, face, lip movement and actions.

1. **Design something of our own.** A silhouette one recognises in black, one main colour and one accent, one odd detail (a scarf, one big tooth), a clear temper. Never copy a known character.
   Similar to one from a film the user names: keep the type, change shape, colours, clothes and name.
2. **Pick the family** and read the head of its module for every option:
   - `studio/figure.py` `person(name, age="child|teen|adult|old", sex=, skin=, eyes=, hair={"style":..}, top={"kind":..}, bottom={..}, shoes={..}, wear=[{"kind":"cape"}])` people, clothes and gear from `studio/wardrobe.py` (jacket suit robe cape mask goggles helmet jetpack ...), hair from `studio/hairdo.py`
     A face of its own for everybody (head of `studio/people.py`): `head_width cheeks jaw chin eye_size eye_gap eye_height eye_open mouth_width mouth_height lips nose={"w","l","h","bridge"} ears freckles blush stubble wrinkles brows={"size","thick","height","arch","tilt"} lashes`; change three or four of them
   - `studio/animals.py` `animal(name, species="fox", ...)` more than 25 species on two legs, dressed or not
   - `studio/creatures.py` `creature(name, kind="caterpillar", ...)` bugs, aliens, monsters
   - `studio/things.py` `thing(name, kind="car", ...)` objects with a face: cars, fruit, robots, cups, clouds
   The best start is the closest existing file in `assets/characters/`; `studio/roster.py` shows all of them on one page.
3. Write `assets/characters/<name>/build.py`. End with `f.save(label="Zed", bn="জেড", about="one sentence about the temper", voice="robot", tags=["alien"])`. Voices: `.\studio words voices`.
4. `.\studio build <name>`, then look at `assets/characters/<name>/preview.png`, and at `.\studio poses <name>` (stand, walk, run, wave, jump, sit, feelings on one sheet).
   `.\studio poses <name> faces` shows ten feelings from near: look at eyes and mouth before the first close-up.
   Put the preview next to a picture of Gublu: skin with texture and little shine, hair that falls in locks, cloth with folds, a warm look. A character that looks like a plastic toy is not finished.
   Check: face free (hair, hat), nothing pokes through the clothes, hands visible, readable when small. Change the numbers and build again.
5. Show the picture to the user with one sentence and say how to call the character in a film.

A model from elsewhere (glb, fbx, obj): `.\studio import file.glb name` makes it a thing for stories (it does not get a face). Only use models whose licence allows it.
