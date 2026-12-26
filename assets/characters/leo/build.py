"""Leo: a boy astronaut with a jetpack"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import person  # noqa: E402

f = person("leo", 
    eyes='#3f7f8c', head_width=0.97, cheeks=0.92, chin=1.10, jaw=0.95, freckles=1.0, nose={'l': 1.25, 'w': 0.82, 'z': -0.150}, mouth_width=0.084, brows={'thick': 0.85, 'arch': 1.2},
    age='child',
    sex='boy',
    skin='#f0c4a0',
    hair={'style': 'messy', 'colour': '#c98a3a'},
    top={'kind': 'suit', 'colour': '#f0f2f5', 'trim': '#f08a2c', 'loose': 1.4},
    bottom={'kind': 'trousers', 'colour': '#f0f2f5'},
    shoes={'kind': 'boots', 'colour': '#f08a2c'},
    wear=['helmet', 'jetpack', {'kind': 'belt', 'colour': '#f08a2c'}],)
f.save(label="Leo", bn="লিও", about="a boy astronaut with a jetpack", voice="boy2", tags=['hero', 'space'])
