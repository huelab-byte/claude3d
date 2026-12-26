"""Inky: a floating pink squid"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("inky", "squid")
f.save(label="Inky", bn="ইংকি", about="a floating pink squid", voice="girl", tags=['alien', 'space'])
