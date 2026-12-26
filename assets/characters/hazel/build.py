"""Hazel: a squirrel with too many plans"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import animal  # noqa: E402

f = animal("hazel", "squirrel")
f.save(label="Hazel", bn="হেজেল", about="a squirrel with too many plans", voice="girl2", tags=['animal', 'forest'])
