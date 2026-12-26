"""Rex: a young dinosaur who does not know how loud he is"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import animal  # noqa: E402

f = animal("rex", "dino")
f.save(label="Rex", bn="রেক্স", about="a young dinosaur who does not know how loud he is", voice="boy2", tags=['animal'])
