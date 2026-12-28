# Changelog

## 1.1.1 (2026-12-28)

A repair of four things that looked wrong in films:

- Hands stay out of the head. Whatever belongs to the face (thinking, gasping, sneezing, hiding the eyes ...) now ends on the cheek, on the brow or in front of the mouth, however big the head and however short the arms
- Caterpillars and snails that land on their back no longer push the tail into the ground
- Speed lines stay level behind a runner, and are gone when the runner stops
- No loose hairs in the air any more (Aska, Buzzby and Plop had some)

Also new:

- Cookie War and The Fastest Snail leave room for the title on their covers
- A character that is modelled again no longer changes files of the project, so `git pull` goes through later
- The same self-test started in two windows waits for its turn

**You have an older version?** Run `git pull`, or download the ZIP again, unpack it to the same place and let Windows replace the files. Your films, your key and everything `/setup` has downloaded stay.
Have you already used Aska, Buzzby or Plop? Then model them once more, about a minute each: `.\studio build aska`, `.\studio build buzzby`, `.\studio build plop`.

## 1.1.0 (2026-12-26)

- `/set-api-key`: a small window takes your ElevenLabs key and saves it on your computer. Claude never sees it
- Claude may not open the file with the key (`.claude/settings.json`)
- Clear messages when a key is wrong, restricted or out of credits
- Streets full of houses: patches of light no longer flicker on the ground (there is room for all the shadows now)

## 1.0.0 (2026-12-26)

The first public version.

- `/video`: from one message to a finished film with story, acting, cameras, light, voices, music, sound effects, subtitles and cover
- `/character`: a sentence becomes a character that is modelled, rigged and saved
- `/setup`: gets Blender 5.2, Python and ffmpeg and checks the computer
- 38 characters, 18 places, about 90 props, 42 effects, 78 actions
- Formats: wide, tall, square, portrait, cinema
- `studio study`: learns rhythm and camera work from a sample video
- Six example films to learn from
