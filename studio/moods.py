"""Feelings. Each mood sets the face, the posture and how lively a character moves.

face      smile frown open puff ooh stretch  mouth shapes
          lids      1 relaxed, above 1 wide open, below 1 half shut       lid_lo  lower lid (below 1 pushes up: a smiling eye)
          lid_tilt, brow_tilt   + sad, - angry       brow  height      brow_in  knitted       pupil  size (0.46 is normal)
body      chest, head   degrees forward (- leans back)      drop  arms hang limp (1) or are held ready (-1)
energy    how much and how fast everything moves (1 is normal)
"""

MOODS = {
    "neutral":    dict(face=dict(smile=0.28, brow=0.08), energy=0.8),
    "happy":      dict(face=dict(smile=0.85, lid_lo=0.42, brow=0.30, pupil=0.50), chest=-3, head=-2, energy=1.1),
    "joy":        dict(face=dict(smile=1.10, wide_open=0.34, lids=0.92, lid_lo=-0.35, brow=0.55, pupil=0.52), chest=-6, head=-6, drop=-0.5, energy=1.5),
    "excited":    dict(face=dict(smile=1.00, wide_open=0.22, lids=1.24, brow=0.70, pupil=0.56), chest=-4, head=-3, drop=-0.6, energy=1.6),
    "sad":        dict(face=dict(frown=0.75, lids=0.74, lid_tilt=11, brow=0.15, brow_tilt=17, brow_in=0.35), chest=9, head=12, drop=1.0, energy=0.55),
    "cry":        dict(face=dict(frown=0.95, open=0.28, stretch=0.35, lids=0.52, lid_lo=0.35, lid_tilt=13, brow=0.25, brow_tilt=22, brow_in=0.5), chest=11, head=10, drop=0.8, energy=0.9),
    "angry":      dict(face=dict(frown=0.62, press=0.25, lids=0.82, lid_lo=0.72, lid_tilt=-13, brow=-0.55, brow_tilt=-19, brow_in=0.6, pupil=0.40), chest=6, head=5, drop=-0.4, energy=1.15),
    "furious":    dict(face=dict(frown=0.70, stretch=0.55, open=0.18, lids=1.02, lid_lo=0.60, lid_tilt=-17, brow=-0.75, brow_tilt=-25, brow_in=0.8, pupil=0.34), chest=10, head=7, drop=-0.8, energy=1.5),
    "afraid":     dict(face=dict(stretch=0.55, frown=0.35, open=0.12, lids=1.42, lid_tilt=6, brow=0.75, brow_tilt=16, brow_in=0.5, pupil=0.32), chest=-4, head=4, drop=-0.9, energy=1.3),
    "surprised":  dict(face=dict(ooh=0.45, open=0.45, lids=1.45, brow=1.0, pupil=0.36), chest=-7, head=-5, drop=-0.5, energy=1.1),
    "wonder":     dict(face=dict(open=0.24, smile=0.35, lids=1.28, brow=0.80, brow_tilt=4, pupil=0.60), chest=-4, head=-8, energy=0.8),
    "sly":        dict(face=dict(smile=(0.95), lids=0.62, lid_lo=0.55, lid_tilt=-6, brow=(0.35, -0.35), brow_tilt=(-4, -12), pupil=0.44), chest=2, head=4, energy=0.9),
    "proud":      dict(face=dict(smile=0.62, lids=0.70, lid_lo=0.70, brow=0.40), chest=-10, head=-9, energy=0.9),
    "shy":        dict(face=dict(smile=0.48, lids=0.74, lid_tilt=5, brow=0.25, brow_tilt=11, look=(-10, -9)), chest=4, head=10, energy=0.7),
    "love":       dict(face=dict(smile=0.90, lids=0.80, lid_lo=0.25, brow=0.45, brow_tilt=8, pupil=0.68), chest=-2, head=-2, energy=0.9),
    "sleepy":     dict(face=dict(smile=0.10, lids=0.36, lid_tilt=4, brow=0.28, brow_tilt=6), chest=6, head=11, drop=0.9, energy=0.4),
    "bored":      dict(face=dict(frown=0.22, lids=0.54, brow=0.05), chest=7, head=5, drop=0.8, energy=0.45),
    "disgust":    dict(face=dict(frown=0.55, stretch=0.35, lids=0.66, lid_lo=0.35, lid_tilt=-5, brow=-0.25, brow_tilt=-7, brow_in=0.5), chest=-8, head=-4, energy=0.8),
    "confused":   dict(face=dict(frown=0.20, ooh=0.12, lids=(1.18, 0.86), brow=(0.85, -0.25), brow_tilt=(5, -7), brow_in=0.2), head=0, energy=0.8),
    "think":      dict(face=dict(frown=0.10, press=0.15, lids=0.86, brow=(0.55, -0.15), brow_in=0.2, look=(12, 13)), head=-3, energy=0.6),
    "determined": dict(face=dict(smile=0.30, press=0.35, lids=0.86, lid_lo=0.78, lid_tilt=-9, brow=-0.35, brow_tilt=-13, brow_in=0.35), chest=-4, head=3, drop=-0.5, energy=1.2),
    "worried":    dict(face=dict(frown=0.42, lids=1.08, lid_tilt=7, brow=0.42, brow_tilt=16, brow_in=0.55, pupil=0.42), chest=3, head=4, drop=-0.3, energy=0.9),
    "pain":       dict(face=dict(stretch=0.85, frown=0.35, open=0.12, lids=0.22, lid_lo=0.10, brow=-0.15, brow_tilt=12, brow_in=0.9), chest=12, head=8, drop=-0.6, energy=1.2),
    "sleep":      dict(face=dict(smile=0.20, lids=0.0, lid_lo=0.12, brow=0.20), chest=4, head=14, drop=1.0, energy=0.25),
}
ALIAS = dict(laugh="joy", laughing="joy", scared="afraid", fear="afraid", crying="cry", shocked="surprised", shock="surprised", curious="wonder", amazed="wonder", mad="angry", naughty="sly", cunning="sly",
             thinking="think", tired="sleepy", calm="neutral", normal="neutral", kind="love", tender="love", brave="determined", serious="determined", nervous="worried", hurt="pain", embarrassed="shy", rage="furious", asleep="sleep")

# How the voice should sound for each feeling (stage directions ElevenLabs v3 understands). A line may bring its own [tag].
VOICE = dict(happy="[cheerfully]", joy="[laughing]", excited="[excited]", sad="[sad]", cry="[crying]", angry="[angry]", furious="[shouting]", afraid="[scared]", surprised="[surprised]", wonder="[in awe]", sly="[mischievously]",
             proud="[proudly]", shy="[shyly]", love="[warmly]", sleepy="[yawning]", bored="[bored]", disgust="[disgusted]", confused="[confused]", think="[thoughtful]", determined="[determined]", worried="[worried]", pain="[groaning]")


def mood(name):
    """The settings of a mood by name (or a nickname of it)."""
    n = str(name).lower()
    n = ALIAS.get(n, n)
    if n not in MOODS:
        raise ValueError(f"Unknown feeling '{name}'. There is: {', '.join(sorted(MOODS))}")
    return n, MOODS[n]
