"""castsheet.py: all saved characters on one picture  -> assets/characters/cast.jpg   (studio build all makes it anew)"""
import json
import pathlib

from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIRST = "max nova leo zoe dr_vex bolt blink zorp gorr cinder inky gloop thorn ziggy plop noodle bruno dotty buzzby grit pest aska yuko moss hazel pip rex scorch stripes foxy gublu bhombol".split()
W, H, ACROSS = 240, 300, 10


def main():
    names = [p.parent.name for p in sorted(ROOT.glob("assets/characters/*/asset.json")) if (p.parent / "preview.png").exists()]
    names.sort(key=lambda n: (FIRST.index(n) if n in FIRST else len(FIRST), n))
    out = Image.new("RGB", (ACROSS * W, -(-len(names) // ACROSS) * (H + 32)), "#20242c")
    d, font = ImageDraw.Draw(out), ImageFont.truetype(str(next(iter(sorted((ROOT / "studio" / "fonts").rglob("*.ttf"))))), 19)
    for k, n in enumerate(names):
        p = Image.open(ROOT / "assets" / "characters" / n / "preview.png").convert("RGB")
        if p.width > 1.4 * p.height:                                      # the body on the left, the face on the right
            p = p.crop((0, 0, p.width // 2, p.height))
        w, h = min(p.width, p.height * W / H), min(p.height, p.width * H / W)
        p = p.crop((int((p.width - w) / 2), int((p.height - h) / 2), int((p.width + w) / 2), int((p.height + h) / 2))).resize((W - 6, H - 6), Image.LANCZOS)
        x, y = k % ACROSS * W, k // ACROSS * (H + 32)
        out.paste(p, (x + 3, y + 3))
        label = json.loads((ROOT / "assets" / "characters" / n / "asset.json").read_text(encoding="utf-8")).get("label") or n
        d.text((x + W / 2, y + H + 13), label if label.isascii() else n.title(), font=font, fill="#f2efe8", anchor="mm")
    out.save(ROOT / "assets" / "characters" / "cast.jpg", quality=88)
    print(f"{len(names)} characters on assets/characters/cast.jpg")


if __name__ == "__main__":
    main()
