"""Aska: a lone wolf with a red scarf"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import animal  # noqa: E402

f = animal("aska", "wolf", 
    wear=[{'kind': 'scarf', 'colour': '#c8322c'}],)
f.save(label="Aska", bn="আস্কা", about="a lone wolf with a red scarf", voice="hero", tags=['animal', 'forest'])
