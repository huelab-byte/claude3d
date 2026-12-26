"""Zoe: a clever girl who builds gadgets"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import person  # noqa: E402

f = person("zoe", 
    cheeks=1.05, chin=1.0, nose={'l': 0.80, 'w': 1.25, 'bridge': 0.15}, lips=0.95, eye_size=0.134, mouth_width=0.090, brows={'arch': 1.25},
    age='child',
    sex='girl',
    skin='#8a5a3a',
    eyes='#3a2212',
    hair={'style': 'afro', 'colour': '#1c120e'},
    top={'kind': 'hoodie', 'colour': '#f2b52c', 'trim': '#e0562c'},
    bottom={'kind': 'shorts', 'colour': '#3f6fb0'},
    shoes={'kind': 'sneakers', 'colour': '#ffffff', 'colour2': '#e0562c'},
    wear=[{'kind': 'headphones', 'colour': '#36c5c0'}],)
f.save(label="Zoe", bn="জোয়ি", about="a clever girl who builds gadgets", voice="girl2", tags=['hero'])
