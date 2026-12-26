---
name: set-api-key
description: Save the user's ElevenLabs API key (voices and music) for this cartoon studio without ever seeing it - a small window on their screen asks for the key and writes it into .env.local. Use when the user types /set-api-key, wants to enter, change or replace the key, or when a command says that the ElevenLabs key is missing or not accepted.
allowed-tools: Bash(./studio.sh key) PowerShell(.\studio key)
---

# The key for the voices

The key is the user's secret and never passes through you. A window of the studio takes it, asks ElevenLabs whether it works and writes it into `.env.local`. You only open the window and read the result.

1. Run `.\studio key` (in Bash `./studio.sh key`) **in the background**: it ends when the user closes the window, and that may take minutes.
2. Tell the user at once, short and in the language they write: a small window is open on the screen; paste the key there, press **Save**.
   No key yet? The button **Get a free key** opens the right page of ElevenLabs: sign in (a free account is enough to begin), Create Key, copy. **Later** is fine too: films without words work without a key.
3. When the command has ended, its last line says how it went. Pass it on in a few words: it works and so many credits are left, or it is saved but could not be checked, or nothing was changed.

Rules:
- Never ask for the key in the chat, never put it into a command, never open, search or print `.env.local` or `.env`. Whether the key works says `.\studio doctor`.
- The user writes the key into the chat all the same: do not repeat it and do not save it. Say kindly that it can be read here now: delete it at ElevenLabs (Developers, API Keys), make a new one and put that into the window.
- The command says that no window can be shown: the user opens `.env.local` in an editor, pastes the key after `ELEVENLABS_API_KEY=` and saves.
- A key with limited permissions needs Text to Speech, Sound Effects, Music and Speech to Text.
- A free account has 10,000 credits a month and no licence for commercial use. Music from ElevenLabs needs a paid plan, until then the studio plays its own simple music.
