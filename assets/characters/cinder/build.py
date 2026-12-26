"""Cinder: a creature of living fire: quick temper, warm heart"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("cinder", "ember")
f.save(label="Cinder", bn="সিন্ডার", about="a creature of living fire: quick temper, warm heart", voice="hero", tags=['alien'])
