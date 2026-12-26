"""Ziggy: a cheerful green caterpillar who always finds the food first"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("ziggy", "caterpillar")
f.save(label="Ziggy", bn="জিগি", about="a cheerful green caterpillar who always finds the food first", voice="small_animal", tags=['bug'])
