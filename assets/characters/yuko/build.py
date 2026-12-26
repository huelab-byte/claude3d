"""Yuko: a big shy yeti"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import animal  # noqa: E402

f = animal("yuko", "yeti", brow_colour="#33527a")
f.save(label="Yuko", bn="ইউকো", about="a big shy yeti", voice="giant", tags=['animal', 'snow'])
