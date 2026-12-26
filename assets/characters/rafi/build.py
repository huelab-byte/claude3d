"""Rafi: a lively boy of eight"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import person  # noqa: E402

f = person("rafi", 
    cheeks=1.22, jaw=1.06, chin=0.70, nose={'l': 0.85, 'w': 1.18, 'bridge': 0.25}, ears=1.18, ear_out=36, eye_size=0.124, eye_gap=0.190, mouth_width=0.100, brows={'thick': 0.80, 'height': 0.012, 'arch': 1.5},
    age='child',
    sex='boy',
    skin='#a8703f',
    hair={'style': 'short', 'colour': '#1a110c'},
    top={'kind': 'tshirt', 'colour': '#e8402f', 'colour2': '#f7ead2', 'pattern': 'stripes'},
    bottom={'kind': 'shorts', 'colour': '#27508f'},
    shoes={'kind': 'sneakers', 'colour': '#f2f2ee', 'colour2': '#e8402f'},)
f.save(label="Rafi", bn="রাফি", about="a lively boy of eight", voice="boy", tags=['family'])
