"""Contact sheet: python studio/sheet.py out.png cols width img1 img2 ..."""
import pathlib
import sys

from PIL import Image, ImageDraw, ImageFont

out, cols, width, *files = sys.argv[1:]
cols, width = int(cols), int(width)
font = ImageFont.truetype("arial.ttf", 16)
cells = []
for f in files:
    im = Image.open(f).convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 9 * len(pathlib.Path(f).stem) + 10, 22), fill=(0, 0, 0))
    d.text((5, 2), pathlib.Path(f).stem, font=font, fill=(255, 255, 255))
    cells.append(im)
h = max(c.height for c in cells)
rows = -(-len(cells) // cols)
sheet = Image.new("RGB", (cols * width, rows * h))
for i, c in enumerate(cells):
    sheet.paste(c, (i % cols * width, i // cols * h))
sheet.save(out)
