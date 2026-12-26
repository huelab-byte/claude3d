<p align="center">
  <img src="docs/images/banner.jpg" alt="claude3d: write one message, get a finished 3D cartoon" width="100%">
</p>

<p align="center">
  <b>Claude directs. Blender draws. ElevenLabs speaks.</b><br>
  Story, acting, cameras, light, voices, music, sound effects, subtitles and a cover picture,<br>
  all from one sentence, on your own Windows PC.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2ea44f"></a>
  <img alt="Windows 10 and 11" src="https://img.shields.io/badge/Windows-10%20%7C%2011-0078d4">
  <a href="https://www.blender.org"><img alt="Blender 5.2 LTS" src="https://img.shields.io/badge/Blender-5.2%20LTS-e87d0d?logo=blender&logoColor=white"></a>
  <img alt="Python 3.13" src="https://img.shields.io/badge/Python-3.13-3776ab?logo=python&logoColor=white">
  <a href="https://claude.com/claude-code"><img alt="Works with Claude Code" src="https://img.shields.io/badge/works%20with-Claude%20Code-d97757?logo=claude&logoColor=white"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#gallery">Gallery</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="README.bn.md">বাংলা</a>
</p>

https://github.com/user-attachments/assets/40d92a6c-9855-4e7b-bf28-53779d348023

<p align="center">
  <b>Gublu and the Last Berry.</b> 20 seconds, 9 shots, 484 pictures, all drawn on one home PC. Turn the sound on.
</p>

## What you get

- **One message is enough.** Claude writes the story and shows a storyboard, then a small preview with sound, then the film. Ask for changes in plain words: "move the camera closer", "make the room darker".
- **A cast that is ready to act.** 38 characters, 18 places, about 90 props, 42 effects and 78 actions, all made for this project.
- **New characters from a sentence.** They are modelled, rigged and saved, and look the same in every film.
- **Real 3D, no video model.** Every picture is a Blender scene. Change one shot, and the shots before it stay as they are.
- **Sound included.** Voices and music come from ElevenLabs, sound effects and simple music are made on your computer. A film without words needs no key at all.
- **Every format.** Wide for YouTube, tall for Reels, Shorts and TikTok, square, portrait and cinema.

## Gallery

### 38 characters

Bugs, animals, aliens, robots, heroes and a family. Everybody can walk, run, dance, talk, laugh and cry. **[Meet them all](docs/characters.md)**

![All characters](docs/images/characters.jpg)

### 18 places

Each one is a complete set: the camera can go anywhere, by day or by night. **[See them all](docs/places.md)**

![Snow, garden, city, beach, spaceship and forest](docs/images/places.jpg)

### Your own ideas

Two messages, and a new character has his first storyboard:

<table>
  <tr>
    <td width="19%" valign="top"><code>/character A tiny ghost in a sleeping cap. He looks scared.</code></td>
    <td width="81%" valign="top"><code>/video The ghost can't sleep. He is afraid of the dark. 15 seconds, for Reels.</code></td>
  </tr>
  <tr>
    <td><img src="docs/images/ghost.jpg" alt="The ghost" width="100%"></td>
    <td><img src="docs/images/storyboard.jpg" alt="Six pictures of the storyboard" width="100%"></td>
  </tr>
</table>

A video you like can show the way: `/video C:\Videos\sample.mp4 tell it like this, but with a penguin and a yeti`. The studio takes over its rhythm and camera work, never its characters or its story.

## Quick start

| You need | |
|---|---|
| **Claude** | the [Claude app](https://claude.com/download) with a Pro plan or higher (the free plan does not include Claude Code) |
| **Computer** | Windows 10 or 11, best with an NVIDIA graphics card, 16 GB of memory and 20 GB of free space |
| **ElevenLabs** | optional, for voices and music. A free account is enough to begin |

**1. Get the project.** [Download the ZIP](https://github.com/huelab-byte/claude3d/archive/refs/heads/main.zip) and unpack it, or clone it:

```
git clone --depth 1 https://github.com/huelab-byte/claude3d.git
```

**2. Open it.** In the Claude app choose the **Code** tab, below the message box **Local**, then **Open folder...** and the folder in which you see `setup.ps1`.

**3. Set it up.** Send this message. Claude downloads Blender, Python and ffmpeg into the folder (about 650 MB) and checks your computer. Nothing is installed in Windows.

```
/setup
```

**4. Add your key** (optional, for voices and music).

```
/set-api-key
```

A small window opens. Paste your key from [elevenlabs.io](https://elevenlabs.io/app/developers/api-keys) and press Save. It goes straight into the file `.env.local` on your computer. Claude never sees it. You never have to write it into the chat.

<img src="docs/images/key.png" alt="The window that asks for the key" width="420">

**5. Make a cartoon.** In any language you like:

```
/video A penguin finds a snowball that is afraid of the sun. Funny, 20 seconds, for Reels.
```

<details>
<summary><b>Setting it up without Claude</b></summary>

<br>

Double-click `studio.cmd`, or run this in the folder:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

`.\studio help` shows all commands.

</details>

## How it works

```mermaid
flowchart LR
    A(["Your message"]) --> B["<b>Claude</b><br>writes the story"]
    B --> C["<b>film.py</b><br>who does what, where"]
    C --> D["<b>Blender</b><br>sets, acting,<br>cameras, light"]
    C --> E["<b>ElevenLabs + Python</b><br>voices, music,<br>sound effects"]
    D --> F["<b>ffmpeg</b><br>cut, subtitles, cover"]
    E --> F
    F --> G(["Your film"])
    G ~~~ H["&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"]
    style H fill:none,stroke:none
```

Every film is a small file that reads like a play. Claude writes it, and you can write it yourself:

```python
film = Story("my_film", __file__, title="Mine!", size="wide", pace="lively")
ziggy, plop = film.cast("ziggy"), film.cast("plop")

with film.scene("garden", light="morning", music="playful"):
    berry = film.prop("berry", at=(0.3, 0), size=2)
    ziggy.place(-1.4, 0)
    ziggy.look(berry).feel("excited").voice("wow")
    plop.enter("right", to=(1.6, 0), style="sneak")
    ziggy.say("Mine!", "angry", to=plop, do="stomp")
    with film.together():
        ziggy.run(to=berry)
        plop.run(to=berry)
    film.brawl(ziggy, plop, sec=2)
film.run()
```

The director finds the cameras by itself. This is the storyboard of exactly these lines:

![Ziggy finds a berry, Plop comes, they quarrel and fight](docs/images/example.jpg)

| Command | What it does | How long it takes |
|---|---|---|
| `.\studio new my_film` | begins a story | at once |
| `.\studio board my_film` | storyboard, one picture of every shot | half a minute |
| `.\studio preview my_film` | small video with sound | 2 to 3 minutes |
| `.\studio make my_film` | the film in Full HD, with subtitles and cover | 35 to 70 minutes for one minute of film |

Measured on an RTX 3060 (12 GB) with 32 GB of memory. The first film takes a little longer, because every character is modelled once on your computer. You can stop at any time: the same command carries on where it stopped.

## What it costs

The project, Blender, Python and ffmpeg are free. Claude needs a paid plan, and many films use up its limits faster.

ElevenLabs counts credits, about one for each spoken letter; a free account has 10,000 a month. **Its free plan does not allow commercial use**, so take a paid plan before you earn money with a film. Music from ElevenLabs needs a paid plan too. Until then the studio plays its own simple music.

## Documentation

| Guide | What is in it |
|---|---|
| [Characters](docs/characters.md) | all 38 with their pictures and names |
| [Places](docs/places.md) | all 18 with their pictures and names |
| [Writing films](docs/writing-films.md) | the language of the stories, cameras, sound, formats, long films |
| [Troubleshooting](docs/troubleshooting.md) | what to do when something is stuck |
| [The example films](films/README.md) | six stories to learn from |
| [Working notes](CLAUDE.md) | how the code hangs together; Claude reads them too |

```
claude3d
├── .claude/skills/   what Claude knows: video, character, setup
├── assets/           characters, props and sets
├── docs/             guides and pictures
├── films/            one folder for every film
├── samples/          what the studio has learned from sample videos
├── studio/           the program: story, acting, cameras, light, sound
├── .env.example      the place for your key
└── setup.ps1         gets Blender, Python and ffmpeg
```

## Contributing

Bug reports, ideas and new characters are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) tells how. What has changed is in the [changelog](CHANGELOG.md).

## License

The program is under the [MIT License](LICENSE). Characters, places and props may play in your own films, also in films you earn money with. Only Gublu, Bhombol and the stories in `films/` are reserved: learn from them, but please do not publish them as your own. The details are in [assets/LICENSE.md](assets/LICENSE.md).

Blender, ffmpeg and the Python libraries have licences of their own and are downloaded from their makers. The font [Baloo 2](https://github.com/EkType/Baloo2) is under the [SIL Open Font License](studio/fonts/OFL-BalooDa2.txt).

<sub>claude3d is an independent project. It is not made, sponsored or endorsed by Anthropic, the Blender Foundation or ElevenLabs. Claude, Blender and ElevenLabs are names of their owners.</sub>
