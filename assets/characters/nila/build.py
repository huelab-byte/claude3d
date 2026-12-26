"""Nila: a girl on her way to school"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import person  # noqa: E402

f = person("nila", 
    nose={'l': 1.0, 'w': 0.90}, eye_size=0.118, lips=0.85, brows={'arch': 1.15},
    age='teen',
    sex='girl',
    skin='#c08a5a',
    hair={'style': 'long', 'colour': '#2a1a12'},
    top={'kind': 'kameez', 'colour': '#2f8f9d', 'colour2': '#e9f6f4', 'pattern': 'chevron'},
    bottom={'kind': 'salwar', 'colour': '#f3e9d6'},
    shoes={'kind': 'shoes', 'colour': '#a83c2c'},
    wear=['bag'],)
f.save(label="Nila", bn="নীলা", about="a girl on her way to school", voice="teen_girl", tags=['family'])
