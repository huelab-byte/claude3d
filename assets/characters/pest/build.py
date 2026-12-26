"""Pest: a nosy fly nobody invited"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("pest", "fly")
f.save(label="Pest", bn="পেস্ট", about="a nosy fly nobody invited", voice="villain", tags=['bug'])
