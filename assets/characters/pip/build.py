"""Pip: a brave little penguin"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import animal  # noqa: E402

f = animal("pip", "penguin")
f.save(label="Pip", bn="পিপ", about="a brave little penguin", voice="small_animal", tags=['animal', 'snow'])
