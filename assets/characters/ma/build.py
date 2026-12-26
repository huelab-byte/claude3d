"""Ma: the mother in a red saree"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import person  # noqa: E402

f = person("ma", 
    cheeks=1.15, jaw=1.02, nose={'l': 1.1, 'w': 0.95}, brows={'thick': 0.95},
    age='adult',
    sex='woman',
    skin='#a86c40',
    hair={'style': 'bun', 'part': 0.0, 'colour': '#120c0a'},
    bottom={'kind': 'saree', 'colour': '#c92a3e', 'colour2': '#f4d58a', 'pattern': 'dots', 'trim': '#e3b23c', 'blouse': '#7d1c2b'},
    shoes={'kind': 'sandals', 'colour': '#5b2f1c'},
    wear=['bindi', 'bangles'],)
f.save(label="Ma", bn="মা", about="the mother in a red saree", voice="woman", tags=['family'])
