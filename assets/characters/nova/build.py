"""Nova: a young superhero, fast and fearless"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import person  # noqa: E402

f = person("nova", 
    chin=1.20, jaw=0.96, cheeks=0.95, nose={'l': 1.15, 'w': 0.80, 'bridge': 0.8}, brows={'tilt': 7, 'thick': 1.15},
    age='teen',
    sex='girl',
    skin='#c98a5e',
    eyes='#5a3cc0',
    hair={'style': 'ponytail', 'colour': '#2a1a4a'},
    top={'kind': 'suit', 'colour': '#3a2f8f', 'trim': '#3fe0e8'},
    bottom={'kind': 'leggings', 'colour': '#2a2466'},
    shoes={'kind': 'boots', 'colour': '#3fe0e8'},
    wear=[{'kind': 'cape', 'colour': '#e0325a'}, {'kind': 'mask', 'colour': '#3fe0e8'}, {'kind': 'belt'}, {'kind': 'emblem', 'shape': 'bolt'},
 {'kind': 'pads', 'colour': '#3fe0e8'}],)
f.save(label="Nova", bn="নোভা", about="a young superhero, fast and fearless", voice="teen_girl", tags=['hero'])
