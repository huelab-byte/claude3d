"""Buzzby: an over-excited bee who hovers all day"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("buzzby", "bee")
f.save(label="Buzzby", bn="বাজবি", about="an over-excited bee who hovers all day", voice="bird", tags=['bug'])
