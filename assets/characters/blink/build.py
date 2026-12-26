"""Blink: a friendly one-eyed alien, strong and clumsy"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("blink", "cyclops")
f.save(label="Blink", bn="ব্লিংক", about="a friendly one-eyed alien, strong and clumsy", voice="giant", tags=['alien'])
