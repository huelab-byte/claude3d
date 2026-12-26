"""Gloop: a jumping drop of slime"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("gloop", "slime")
f.save(label="Gloop", bn="গ্লুপ", about="a jumping drop of slime", voice="small_animal", tags=['alien', 'monster'])
