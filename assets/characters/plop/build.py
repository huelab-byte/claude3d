"""Plop: a plump teal grub to whom every accident happens"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("plop", "grub")
f.save(label="Plop", bn="প্লপ", about="a plump teal grub to whom every accident happens", voice="naughty_animal", tags=['bug'])
