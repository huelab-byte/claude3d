"""Baba: the father, calm and strong"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import person  # noqa: E402

f = person("baba", 
    jaw=1.06, nose={'l': 1.6, 'w': 1.25}, brows={'thick': 1.15}, stubble=0.45,
    age='adult',
    sex='man',
    skin='#8f5a34',
    build='strong',
    hair={'style': 'side', 'colour': '#15100d'},
    top={'kind': 'shirt', 'colour': '#3f8f7a', 'colour2': '#d9efe6', 'pattern': 'checks'},
    bottom={'kind': 'lungi', 'colour': '#2f4f8f', 'colour2': '#c9d6ee', 'pattern': 'checks', 'period': 0.34},
    shoes={'kind': 'sandals', 'colour': '#4a2d1c'},
    wear=['moustache', 'gamcha'],)
f.save(label="Baba", bn="বাবা", about="the father, calm and strong", voice="man", tags=['family'])
