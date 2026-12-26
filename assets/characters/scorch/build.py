"""Scorch: a small dragon, still learning to breathe fire"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import animal  # noqa: E402

f = animal("scorch", "dragon")
f.save(label="Scorch", bn="স্করচ", about="a small dragon, still learning to breathe fire", voice="naughty_animal", tags=['animal', 'fantasy'])
