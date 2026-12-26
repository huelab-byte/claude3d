"""Max: a curious boy with a strange device on his wrist"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import person  # noqa: E402

f = person("max", 
    chin=1.25, jaw=1.02, ears=1.05, nose={'l': 1.15, 'w': 0.92}, mouth_width=0.094, brows={'thick': 1.05, 'tilt': 4},
    age='child',
    sex='boy',
    skin='#dca077',
    eyes='#6a3d1a',
    hair={'style': 'spiky', 'colour': '#231c2c', 'tip': '#4a3a5e'},
    top={'kind': 'jacket', 'colour': '#d63a2c', 'trim': '#f6e7c8', 'inner': '#ffc53a', 'sleeve': 1.50},
    bottom={'kind': 'jeans', 'colour': '#2c3a58'},
    shoes={'kind': 'sneakers', 'colour': '#ffc53a'},
    wear=[{'kind': 'gadget'}, {'kind': 'goggles'}],)
f.save(label="Max", bn="ম্যাক্স", about="a curious boy with a strange device on his wrist", voice="boy", tags=['hero'])
