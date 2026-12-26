"""Dr. Vex: a vain inventor with bad plans"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from studio.figure import person  # noqa: E402

f = person("dr_vex", 
    head_width=0.94, jaw=0.86, cheeks=0.62, mouth_width=0.104, wrinkles=0.5, eye_size=0.090, eye_open=(0.60, 0.58), brows={'tilt': 16, 'arch': 1.4, 'thick': 0.9, 'size': 1.12}, stubble=0.0,
    age='adult',
    sex='man',
    build='slim',
    skin='#cfd6b8',
    eyes='#7a1fa0',
    hair={'style': 'quiff', 'colour': '#e8e8ee'},
    brow_colour='#2a2a34',
    nose={'l': 1.7, 'w': 0.8, 'h': 0.95},
    chin=1.5,
    top={'kind': 'robe', 'colour': '#2c2440', 'trim': '#9be23a'},
    bottom={'kind': 'trousers', 'colour': '#1c1a26'},
    shoes={'kind': 'boots', 'colour': '#1a1820'},
    wear=[{'kind': 'goggles', 'glass': '#9be23a', 'colour': '#23222c'}],)
f.save(label="Dr. Vex", bn="ড. ভেক্স", about="a vain inventor with bad plans", voice="villain", tags=['villain'])
