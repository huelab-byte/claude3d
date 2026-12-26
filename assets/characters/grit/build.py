"""Grit: a tireless little ant"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("grit", "ant")
f.save(label="Grit", bn="গ্রিট", about="a tireless little ant", voice="boy", tags=['bug'])
