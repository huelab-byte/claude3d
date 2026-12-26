"""The starter cast. Writes one short build.py per character; from then on those files are the truth (change them freely).

    python studio/roster.py            writes the files that do not exist yet
Used once; kept because it shows how little it takes to describe a character.
"""
import pathlib
import pprint
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

HEAD = '''"""{label}: {about}"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import {maker}  # noqa: E402

f = {maker}("{name}", {first}{spec})
f.save(label="{label}", bn="{bn}", about="{about}", voice="{voice}", tags={tags})
'''

R = {
    # ---------------------------------------------------------------- bugs: slapstick without words, macro world
    "ziggy": ("creature", "caterpillar", dict(), "Ziggy", "জিগি", "a cheerful green caterpillar who always finds the food first", "small_animal", ["bug"]),
    "plop": ("creature", "grub", dict(), "Plop", "প্লপ", "a plump teal grub to whom every accident happens", "naughty_animal", ["bug"]),
    "noodle": ("creature", "snail", dict(), "Noodle", "নুডল", "a dreamy snail, never in a hurry", "old_man", ["bug"]),
    "bruno": ("creature", "beetle", dict(), "Bruno", "ব্রুনো", "a rhinoceros beetle who thinks he is the king of the garden", "big_animal", ["bug"]),
    "dotty": ("creature", "ladybug", dict(wear=[dict(kind="bow", colour="#f4b9c8")]), "Dotty", "ডটি", "a ladybug with excellent manners and a short fuse", "girl", ["bug"]),
    "buzzby": ("creature", "bee", dict(), "Buzzby", "বাজবি", "an over-excited bee who hovers all day", "bird", ["bug"]),
    "grit": ("creature", "ant", dict(), "Grit", "গ্রিট", "a tireless little ant", "boy", ["bug"]),
    "pest": ("creature", "fly", dict(), "Pest", "পেস্ট", "a nosy fly nobody invited", "villain", ["bug"]),
    # ---------------------------------------------------------------- heroes and aliens: action, city, space
    "max": ("person", None, dict(age="child", sex="boy", skin="#dca077", eyes="#6a3d1a", hair=dict(style="spiky", colour="#231c2c", tip="#4a3a5e"), top=dict(kind="jacket", colour="#d63a2c", trim="#f6e7c8", inner="#ffc53a"), bottom=dict(kind="jeans", colour="#2c3a58"),
                                 shoes=dict(kind="sneakers", colour="#ffc53a"), wear=[dict(kind="gadget"), dict(kind="goggles")]), "Max", "ম্যাক্স", "a curious boy with a strange device on his wrist", "boy", ["hero"]),
    "nova": ("person", None, dict(age="teen", sex="girl", skin="#c98a5e", eyes="#5a3cc0", hair=dict(style="ponytail", colour="#2a1a4a"), top=dict(kind="suit", colour="#3a2f8f", trim="#3fe0e8"), bottom=dict(kind="leggings", colour="#2a2466"), shoes=dict(kind="boots", colour="#3fe0e8"),
                                  wear=[dict(kind="cape", colour="#e0325a"), dict(kind="mask", colour="#3fe0e8"), dict(kind="belt"), dict(kind="emblem", shape="bolt"), dict(kind="pads", colour="#3fe0e8")]), "Nova", "নোভা", "a young superhero, fast and fearless", "teen_girl", ["hero"]),
    "leo": ("person", None, dict(age="child", sex="boy", skin="#f0c4a0", hair=dict(style="messy", colour="#c98a3a"), top=dict(kind="suit", colour="#f0f2f5", trim="#f08a2c", loose=1.4), bottom=dict(kind="trousers", colour="#f0f2f5"), shoes=dict(kind="boots", colour="#f08a2c"),
                                 wear=["helmet", "jetpack", dict(kind="belt", colour="#f08a2c")]), "Leo", "লিও", "a boy astronaut with a jetpack", "boy2", ["hero", "space"]),
    "zoe": ("person", None, dict(age="child", sex="girl", skin="#8a5a3a", eyes="#3a2212", hair=dict(style="afro", colour="#1c120e"), top=dict(kind="hoodie", colour="#f2b52c", trim="#e0562c"), bottom=dict(kind="shorts", colour="#3f6fb0"), shoes=dict(kind="sneakers", colour="#ffffff", colour2="#e0562c"),
                                 wear=[dict(kind="headphones", colour="#36c5c0")]), "Zoe", "জোয়ি", "a clever girl who builds gadgets", "girl2", ["hero"]),
    "dr_vex": ("person", None, dict(age="adult", sex="man", build="slim", skin="#cfd6b8", eyes="#7a1fa0", hair=dict(style="quiff", colour="#e8e8ee"), brow_colour="#2a2a34", nose=dict(l=1.7, w=0.8), chin=1.5, top=dict(kind="robe", colour="#2c2440", trim="#9be23a"), bottom=dict(kind="trousers", colour="#1c1a26"),
                                    shoes=dict(kind="boots", colour="#1a1820"), wear=[dict(kind="goggles", glass="#9be23a", colour="#23222c")]), "Dr. Vex", "ড. ভেক্স", "a vain inventor with bad plans", "villain", ["villain"]),
    "bolt": ("thing", "robot", dict(brow_colour="#1f4a5e"), "Bolt", "বোল্ট", "a helpful little robot who takes everything literally", "robot", ["robot", "space"]),
    "blink": ("creature", "cyclops", dict(), "Blink", "ব্লিংক", "a friendly one-eyed alien, strong and clumsy", "giant", ["alien"]),
    "zorp": ("creature", "visitor", dict(), "Zorp", "জর্প", "a small visitor from the stars in a neat blue suit", "robot", ["alien", "space"]),
    "gorr": ("creature", "golem", dict(), "Gorr", "গর", "a walking rock with fire in the cracks", "giant", ["alien", "monster"]),
    "cinder": ("creature", "ember", dict(), "Cinder", "সিন্ডার", "a creature of living fire: quick temper, warm heart", "hero", ["alien"]),
    "inky": ("creature", "squid", dict(), "Inky", "ইংকি", "a floating pink squid", "girl", ["alien", "space"]),
    "gloop": ("creature", "slime", dict(), "Gloop", "গ্লুপ", "a jumping drop of slime", "small_animal", ["alien", "monster"]),
    "thorn": ("creature", "spike", dict(), "Thorn", "থর্ন", "a spiky henchman, not very bright", "warrior", ["alien", "villain"]),
    # ---------------------------------------------------------------- ice, forest and adventure
    "aska": ("animal", "wolf", dict(wear=[dict(kind="scarf", colour="#c8322c")]), "Aska", "আস্কা", "a lone wolf with a red scarf", "hero", ["animal", "forest"]),
    "yuko": ("animal", "yeti", dict(brow_colour="#33527a"), "Yuko", "ইউকো", "a big shy yeti", "giant", ["animal", "snow"]),
    "moss": ("animal", "sloth", dict(), "Moss", "মস", "a sloth who talks faster than he moves", "naughty_animal", ["animal", "forest"]),
    "hazel": ("animal", "squirrel", dict(), "Hazel", "হেজেল", "a squirrel with too many plans", "girl2", ["animal", "forest"]),
    "pip": ("animal", "penguin", dict(), "Pip", "পিপ", "a brave little penguin", "small_animal", ["animal", "snow"]),
    "rex": ("animal", "dino", dict(), "Rex", "রেক্স", "a young dinosaur who does not know how loud he is", "boy2", ["animal"]),
    "scorch": ("animal", "dragon", dict(), "Scorch", "স্করচ", "a small dragon, still learning to breathe fire", "naughty_animal", ["animal", "fantasy"]),
    "stripes": ("animal", "tiger", dict(), "Stripes", "স্ট্রাইপস", "a proud tiger", "big_animal", ["animal", "forest"]),
    "foxy": ("animal", "fox", dict(), "Foxy", "ফক্সি", "a quick-witted fox", "teen_boy", ["animal", "forest"]),
    # ---------------------------------------------------------------- the family from the village
    "rafi": ("person", None, dict(age="child", sex="boy", skin="#a8703f", hair=dict(style="short", colour="#1a110c"), top=dict(kind="tshirt", colour="#e8402f", colour2="#f7ead2", pattern="stripes"), bottom=dict(kind="shorts", colour="#27508f"), shoes=dict(kind="sneakers", colour="#f2f2ee", colour2="#e8402f")),
             "Rafi", "রাফি", "a lively boy of eight", "boy", ["family"]),
    "mini": ("person", None, dict(age="child", sex="girl", skin="#b27a4a", height=1.08, hair=dict(style="braids", colour="#17100c", tie="#e4315a"), top=dict(kind="frock", colour="#f2b631", colour2="#ffffff", pattern="flowers", trim="#d8342b"), bottom=None, shoes=dict(kind="sandals", colour="#b5342b")),
             "Mini", "মিনি", "Rafi's clever little sister", "girl", ["family"]),
    "baba": ("person", None, dict(age="adult", sex="man", skin="#8f5a34", build="strong", hair=dict(style="side", colour="#15100d"), top=dict(kind="shirt", colour="#3f8f7a", colour2="#d9efe6", pattern="checks"), bottom=dict(kind="lungi", colour="#2f4f8f", colour2="#c9d6ee", pattern="checks", period=0.34),
                                  shoes=dict(kind="sandals", colour="#4a2d1c"), wear=["moustache", "gamcha"]), "Baba", "বাবা", "the father, calm and strong", "man", ["family"]),
    "ma": ("person", None, dict(age="adult", sex="woman", skin="#a86c40", hair=dict(style="bun", colour="#120c0a"), bottom=dict(kind="saree", colour="#c92a3e", colour2="#f4d58a", pattern="dots", trim="#e3b23c", blouse="#7d1c2b"), shoes=dict(kind="sandals", colour="#5b2f1c"), wear=["bindi", "bangles"]),
           "Ma", "মা", "the mother in a red saree", "woman", ["family"]),
    "dadu": ("person", None, dict(age="old", sex="man", skin="#94623c", hair=dict(style="bald", colour="#e9e6e0"), brow_colour="#dcd8d0", top=dict(kind="kurta", colour="#f3efe4", trim="#cdb98a"), bottom=dict(kind="trousers", colour="#e9e4d6"), shoes=dict(kind="shoes", colour="#3a2418"), wear=["glasses", "beard", "topi"]),
             "Dadu", "দাদু", "the grandfather who tells stories", "old_man", ["family"]),
    "nila": ("person", None, dict(age="teen", sex="girl", skin="#c08a5a", hair=dict(style="long", colour="#2a1a12"), top=dict(kind="kameez", colour="#2f8f9d", colour2="#e9f6f4", pattern="chevron"), bottom=dict(kind="salwar", colour="#f3e9d6"), shoes=dict(kind="shoes", colour="#a83c2c"), wear=["bag"]),
             "Nila", "নীলা", "a girl on her way to school", "teen_girl", ["family"]),
}


def write(only=None):
    out = []
    for name, (maker, kind, spec, label, bn, about, voice, tags) in R.items():
        d = ROOT / "assets" / "characters" / name
        if only and name not in only:
            continue
        if not (d / "build.py").exists():
            d.mkdir(parents=True, exist_ok=True)
            body = "".join(f"\n    {k}={pprint.pformat(v, width=150, compact=True, sort_dicts=False)}," for k, v in spec.items())
            (d / "build.py").write_text(HEAD.format(name=name, maker=maker, first=f'"{kind}"' + (", " if spec else "") if kind else "", spec=body, label=label, bn=bn, about=about, voice=voice, tags=tags), encoding="utf-8")
        out.append(name)
    return out


if __name__ == "__main__":
    print(" ".join(write(set(sys.argv[1:]))))
