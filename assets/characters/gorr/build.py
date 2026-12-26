"""Gorr: a walking rock with fire in the cracks"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("gorr", "golem")
f.save(label="Gorr", bn="গর", about="a walking rock with fire in the cracks", voice="giant", tags=['alien', 'monster'])
