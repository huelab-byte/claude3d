"""Thorn: a spiky henchman, not very bright"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("thorn", "spike")
f.save(label="Thorn", bn="থর্ন", about="a spiky henchman, not very bright", voice="warrior", tags=['alien', 'villain'])
