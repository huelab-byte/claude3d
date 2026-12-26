"""Dadu: the grandfather who tells stories"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import person  # noqa: E402

f = person("dadu", 
    ears=1.15, nose={'l': 1.9, 'w': 1.30}, cheeks=1.10, brows={'thick': 1.25, 'arch': 1.6, 'height': 0.012},
    age='old',
    sex='man',
    skin='#94623c',
    hair={'style': 'bald', 'colour': '#e9e6e0'},
    brow_colour='#dcd8d0',
    top={'kind': 'kurta', 'colour': '#f3efe4', 'trim': '#cdb98a'},
    bottom={'kind': 'trousers', 'colour': '#e9e4d6'},
    shoes={'kind': 'shoes', 'colour': '#3a2418'},
    wear=['glasses', 'beard', 'topi'],)
f.save(label="Dadu", bn="দাদু", about="the grandfather who tells stories", voice="old_man", tags=['family'])
