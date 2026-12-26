"""Mini: Rafi's clever little sister"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import person  # noqa: E402

f = person("mini", 
    cheeks=1.28, chin=0.55, jaw=1.05, nose={'l': 0.70, 'w': 0.78, 'h': 0.85}, eye_size=0.138, mouth_width=0.074, brows={'thick': 0.75, 'height': 0.010, 'size': 0.9},
    age='child',
    sex='girl',
    skin='#b27a4a',
    height=1.08,
    hair={'style': 'braids', 'colour': '#17100c', 'tie': '#e4315a'},
    top={'kind': 'frock', 'colour': '#f2b631', 'colour2': '#ffffff', 'pattern': 'flowers', 'trim': '#d8342b'},
    bottom=None,
    shoes={'kind': 'sandals', 'colour': '#b5342b'},)
f.save(label="Mini", bn="মিনি", about="Rafi's clever little sister", voice="girl", tags=['family'])
