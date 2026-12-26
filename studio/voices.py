"""Voices by role. A character's asset.json holds its own voice; new characters take one from here.

    voice("girl")                    -> dict(voice_id=..., pitch=...)
    voice("girl", pitch=+1)          a little higher
The ids are ElevenLabs' ready-made voices, which every account has. All of them speak Bangla (model eleven_v3).
"""
VOICES = {
    "boy": ("cgSgspJ2msm6clMCkdW9", 2.0), "boy2": ("FGY2WhTYpPnrIDTdsKH5", 1.0), "girl": ("FGY2WhTYpPnrIDTdsKH5", 3.0), "girl2": ("cgSgspJ2msm6clMCkdW9", 3.6), "baby": ("cgSgspJ2msm6clMCkdW9", 6.0),
    "teen_boy": ("TX3LPaxmHKxFdv7VOQHJ", 1.5), "teen_girl": ("cgSgspJ2msm6clMCkdW9", 0.0),
    "man": ("iP95p4xoKVk53GoZ742B", 0.0), "man2": ("cjVigY5qzO86Huf0OWal", 0.0), "man_deep": ("nPczCjzI2devNBz1zQrb", 0.0), "young_man": ("bIHbv24MWmeRgasZH58o", 0.0),
    "woman": ("EXAVITQu4vr4xnSDxMaL", 0.0), "woman2": ("hpp4J3VqNfWAUOO0d1Us", 0.0), "old_man": ("pqHfZKP75CvOlQylNhV4", 0.0), "old_woman": ("pFZP5JQG7iQjIQuC4Bku", 1.0),
    "narrator": ("JBFqnCBsd6RMkjVDRZzb", 0.0), "narrator_woman": ("Xb7hH8MSUJpSbSDYk0k2", 0.0), "news": ("onwK4e9ZLuTAKqWW03F9", 0.0),
    "hero": ("IKne3meq5aSn9XLyUdCD", 0.0), "villain": ("N2lVS1w4EtoT3dr4eOWO", -1.5), "warrior": ("SOYHLrjzK2X1ezoPC6cr", 0.0), "giant": ("nPczCjzI2devNBz1zQrb", -3.5), "robot": ("SAz9YHcvj6GT2YYXdXww", 1.0),
    "small_animal": ("cgSgspJ2msm6clMCkdW9", 5.0), "naughty_animal": ("N2lVS1w4EtoT3dr4eOWO", 4.0), "big_animal": ("nPczCjzI2devNBz1zQrb", -2.0), "bird": ("FGY2WhTYpPnrIDTdsKH5", 5.0), "thing": ("bIHbv24MWmeRgasZH58o", 4.5),
}


def voice(role, pitch=0.0):
    if isinstance(role, dict):
        return role
    if role in VOICES:
        v, p = VOICES[role]
        return dict(voice_id=v, pitch=p + pitch, note=role)
    if len(str(role)) >= 18 and str(role).isalnum():                      # an id from the ElevenLabs website
        return dict(voice_id=role, pitch=pitch)
    raise SystemExit(f"Unknown voice '{role}'. There is: {', '.join(VOICES)}, or an ElevenLabs voice id")
