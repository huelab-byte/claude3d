"""Every word a story understands:  python studio/lexicon.py [characters|places|props|effects|actions|moods|sounds|music|voices|shots]"""
import ast
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def decorated(module, word):
    """{name: about} of everything that is registered with @word("name", "about", ...)."""
    f = ROOT / "studio" / f"{module}.py"
    t = f.read_text(encoding="utf-8") if f.exists() else ""
    return {m[0]: m[1] for m in re.findall(rf'^@{word}\("(\w+)",\s*"([^"]*)"', t, re.M)}


def table(module, name):
    """A dict written in the source of a module (read without importing it)."""
    t = ast.parse((ROOT / "studio" / f"{module}.py").read_text(encoding="utf-8"))
    v = next((n.value for n in t.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == name), None)
    if isinstance(v, ast.Dict):
        return [k.value for k in v.keys]
    return [k.arg for k in v.keywords] if isinstance(v, ast.Call) else []


def characters():
    out = {}
    for f in sorted(ROOT.glob("assets/characters/*/asset.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        out[j["name"]] = f"{j.get('height', 1):.1f} high, {', '.join(j.get('tags', []))}: {j.get('about', '')}"
    return out


def noises():
    """Every ready-made sound effect of foley.py."""
    return sorted(set(re.findall(r'^@named\("(\w+)"', (ROOT / "studio" / "foley.py").read_text(encoding="utf-8"), re.M)))


def models():
    return {p.parent.name: json.loads(p.read_text(encoding="utf-8")).get("about", "") for p in sorted(ROOT.glob("assets/props/*/asset.json"))}


def everything():
    from studio import moves, story
    return dict(characters=characters(), places=decorated("places", "place"), props=decorated("props", "prop") | {k: v + " (saved model)" for k, v in models().items()}, effects=decorated("effects", "effect"),
                actions={k: f"{v} s" for k, v in moves.ACTIONS.items()}, moods=table("moods", "MOODS"), sounds=table("foley", "VOICE_SOUNDS"), noises=noises(), music=table("foley", "MOODS"), light=table("light", "PRESETS"),
                voices=table("voices", "VOICES"), styles=list(moves.STYLES), shots=list(story.SHOTS), camera_moves=list(story.MOVES), sizes=list(story.SIZES), pace=list(story.PACE))


TITLE = dict(characters="film.cast(...)", places="film.scene(...)", props="film.prop(...)", effects="film.effect(...)", actions="x.do(...)", moods="x.feel(...), x.say(..., mood)", sounds="x.voice(...)", noises="film.sfx(...), or any other sound in your own words", music="film.scene(..., music=...), film.music(...)",
             light="film.scene(..., light=...)", voices="film.cast(..., voice=...)", styles="x.walk(..., style)", shots="film.shot(...)", camera_moves="film.shot(..., move=...)", sizes="Story(size=...)", pace="Story(pace=...)")


def main():
    W = everything()
    want = sys.argv[1:] or list(W)
    for k in want:
        k = next((x for x in W if x.startswith(k.rstrip("s"))), None) or sys.exit(f"Choose from: {', '.join(W)}")
        v = W[k]
        print(f"\n{k.upper()}  {TITLE[k]}")
        if isinstance(v, dict) and k not in ("actions",):
            for n, about in v.items():
                print(f"  {n:<14} {about}")
        else:
            print("  " + "  ".join(f"{n} ({v[n]})" for n in v) if isinstance(v, dict) else "  " + "  ".join(v))


if __name__ == "__main__":
    main()
