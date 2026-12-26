"""Zorp: a small visitor from the stars in a neat blue suit"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("zorp", "visitor")
f.save(label="Zorp", bn="জর্প", about="a small visitor from the stars in a neat blue suit", voice="robot", tags=['alien', 'space'])
