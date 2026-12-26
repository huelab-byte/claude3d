"""Noodle: a dreamy snail, never in a hurry"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("noodle", "snail")
f.save(label="Noodle", bn="নুডল", about="a dreamy snail, never in a hurry", voice="old_man", tags=['bug'])
