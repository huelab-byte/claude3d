"""Moss: a sloth who talks faster than he moves"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import animal  # noqa: E402

f = animal("moss", "sloth")
f.save(label="Moss", bn="মস", about="a sloth who talks faster than he moves", voice="naughty_animal", tags=['animal', 'forest'])
