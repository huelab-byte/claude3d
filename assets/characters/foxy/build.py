"""Foxy: a quick-witted fox"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import animal  # noqa: E402

f = animal("foxy", "fox")
f.save(label="Foxy", bn="ফক্সি", about="a quick-witted fox", voice="teen_boy", tags=['animal', 'forest'])
