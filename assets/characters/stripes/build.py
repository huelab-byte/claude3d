"""Stripes: a proud tiger"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import animal  # noqa: E402

f = animal("stripes", "tiger")
f.save(label="Stripes", bn="স্ট্রাইপস", about="a proud tiger", voice="big_animal", tags=['animal', 'forest'])
