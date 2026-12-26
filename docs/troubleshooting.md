# Troubleshooting

First step, always:

```powershell
.\studio doctor
```

It lists what is installed and what is missing. Every line should say `OK`; only ElevenLabs may be missing. Or tell Claude in your own words what you see: it can read the reports and repairs most things itself.

## Setting up

| What you see | What to do |
|---|---|
| Claude does not know `/setup` or `/video` | The wrong folder is open. Open the one in which you see `setup.ps1`: Windows sometimes unpacks a ZIP into a folder of the same name inside a folder of the same name. |
| `Not set up yet` | Send `/setup`, or run `powershell -ExecutionPolicy Bypass -File setup.ps1`. |
| `running scripts is disabled on this system` | Start the setup with the line above; `-ExecutionPolicy Bypass` counts for this one start only. |
| The download stops | Start the setup again. It carries on where it stopped. |
| `Only ... GB are free on this drive` | Move the folder to a drive with 20 GB of free space. |

## Drawing

| What you see | What to do |
|---|---|
| Drawing stops, or skin and cloth turn pink | Too little memory. Close the browser and games, then start the same command again. It carries on and draws the bad pictures once more. |
| `The graphics card stays full` | Another program uses the graphics card. Close it and start again. |
| `Blender stopped with an error` | The end of `films/my_film/work/build_<scene>.log` names the reason. |
| `... is being worked on in another window right now` | Two commands on one film. Wait for the first one. |
| Patches of light flicker on the ground, `there was no room for all the shadows` | The scene has too much in it. Take fewer props and characters, or split it into two scenes. |
| It takes very long | `--quality fast` is the quick one. Watch `.\studio preview my_film` first, and draw only what has changed: `.\studio make my_film` does that by itself. |
| The disk is full | A minute of film leaves about 1 GB of single pictures. `.\studio clean my_film` removes them; the finished film stays. |

## Voices and music

| What you see | What to do |
|---|---|
| `No ElevenLabs key yet` | Send `/set-api-key`, or run `.\studio key`, and paste your key into the window. |
| `ElevenLabs does not accept the key` | Make a new one at [elevenlabs.io](https://elevenlabs.io/app/developers/api-keys) and put it in the same way. |
| `the ElevenLabs key has no permission for this` | The key is a restricted one. Allow Text to Speech, Sound Effects, Music and Speech to Text for it, or make a key without restrictions. |
| The window for the key does not come up | Look behind the other windows. By hand: open `.env.local` in Notepad, paste the key right after `ELEVENLABS_API_KEY=` and save. No file of this name? Copy `.env.example` and call the copy `.env.local`. |
| `the ElevenLabs credits are used up` | Wait for the next month or take a bigger plan. `--no-credits` makes the sound from what is already there. |
| The music is simple | Music from ElevenLabs needs a paid plan. Until then the studio plays its own. |
| No voices wanted | `--mute`, or a story without words. |

## Pictures

| What you see | What to do |
|---|---|
| Two characters stand inside each other | More distance in `place(...)` or `enter(to=...)`. |
| Somebody is hidden | Another `x` or `y`, or `film.shot("full", who, angle=35)`. |
| A face is too dark | Another `light=`. `night`, `neon` and `space` are dark by nature. |
| One picture looks strange | Draw it once more before you look for a fault: memory was short. |

## Still stuck?

[Open an issue](https://github.com/huelab-byte/claude3d/issues/new/choose) with the text that `.\studio doctor` prints and the last lines of the report. **Never send your `.env.local` or your key.**

[Back to the README](../README.md)
