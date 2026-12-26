"""Bruno: a rhinoceros beetle who thinks he is the king of the garden"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import creature  # noqa: E402

f = creature("bruno", "beetle")
f.save(label="Bruno", bn="ব্রুনো", about="a rhinoceros beetle who thinks he is the king of the garden", voice="big_animal", tags=['bug'])
