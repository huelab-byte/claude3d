"""Bolt: a helpful little robot who takes everything literally"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import thing  # noqa: E402

f = thing("bolt", "robot", brow_colour="#1f4a5e")
f.save(label="Bolt", bn="বোল্ট", about="a helpful little robot who takes everything literally", voice="robot", tags=['robot', 'space'])
