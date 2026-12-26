---
name: setup
description: Get this cartoon studio ready on a computer - after downloading it from GitHub, on a new PC, or when a command says that Blender, Python, ffmpeg or the ElevenLabs key is missing. Use when the user types /setup or asks to install, set up or repair the project.
---

# From a downloaded folder to a working studio

The user may never have used a terminal. Do the work yourself, say in a few plain words what is happening, in the language they write (Bengali if you cannot tell from their words: most users come from a Bangla tutorial).
Everything goes into this folder. Nothing is installed in Windows, so there is nothing to undo later: deleting the folder removes it all.

1. **Look first** (one command): Windows version, free space on this drive, memory, graphics card (`nvidia-smi --query-gpu=name,memory.total --format=csv`, or `Get-CimInstance Win32_VideoController`).
   - Less than 15 GB free: say so and suggest another drive. The studio needs about 4 GB, a minute of film about 1 GB more, and all characters together 1.3 GB.
   - Less than 16 GB of memory or no NVIDIA card: say honestly that drawing will be slow or may stop, and go on if they want.
   - Not Windows: `setup.ps1` is for Windows only. Say so.
2. **Run** `powershell -ExecutionPolicy Bypass -File setup.ps1` in the background and tell the user it takes 5 to 20 minutes, depending on the internet (about 650 MB: Blender, ffmpeg, Python libraries).
   It may be started again at any time and carries on where it stopped. A line that begins with STOPPED says what is wrong.
3. **Read the list at the end** (`.\studio doctor` prints it again). Every line should say OK. LOOK at ElevenLabs only means that the key is still missing.
4. **The key for the voices.** The setup has made `.env.local`, a copy of `.env.example`. Open it for the user: `notepad .env.local`. Tell them:
   elevenlabs.io, sign in (a free account is enough to begin), Developers, API Keys, Create Key, copy it, paste it after `ELEVENLABS_API_KEY=` and save.
   Never ask them to paste the key into this chat, never read, print or repeat the content of that file. `.\studio doctor` shows whether the key works.
   A free account has 10,000 credits a month and no licence for commercial use; music from ElevenLabs needs a paid plan, until then the studio plays its own simple music.
   No key at all is fine too: films without words work, with home-made sounds and music.
5. **A first proof, one minute**: `.\studio new hello` (a small ready-made story), then `.\studio board hello --mute`. The two bugs in it are modelled first, once, about a minute each. Look at `films/hello/board.png` yourself and show it to the user.
6. **Say what comes next**, with one example they can copy: `/video a tiny ghost who is afraid of the dark, 15 seconds, for Reels`. New characters: `/character ...`.

When something fails: the end of the message names the reason. Missing memory is the most common one (close the browser and games, try again). `.\studio test plan` checks the parts without drawing.
