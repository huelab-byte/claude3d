"""Dotty: a ladybug with excellent manners and a short fuse"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("dotty", "ladybug", 
    wear=[{'kind': 'bow', 'colour': '#f4b9c8'}],)
f.save(label="Dotty", bn="ডটি", about="a ladybug with excellent manners and a short fuse", voice="girl", tags=['bug'])
