"""What gublu_says_hello sounds like. Spoken lines (s.speak in film.py) are placed automatically; the rest goes here."""
from studio import synth as sy
from studio.eleven import effect, music

TUNE = ("Playful orchestral cartoon score for a tiny furry animal waddling through snow. Tiptoe pizzicato strings, cheeky clarinet and bassoon melody, "
        "glockenspiel accents, 124 BPM, C major. The melody starts immediately on the first beat. Whimsical animated feature film, no drum kit.")


def sound(m):
    gublu = m.voice("gublu")
    m.wind(-26)
    last = 7.97                                                # the final beat of the tune ...
    end = m.time("end") + 0.25                                 # ... lands here
    m.music(music(TUNE, 12), 0.0, m.seconds, gain=-9, start=last - end, fade=(0.02, 0.10))
    m.on("hop", sy.whistle(420, 900, 0.18, 0, 0), -12)
    m.on("land", effect("one single soft footstep crunching into fresh powder snow, close up, dry, isolated", 0.6, 0.7, 2), -6)
    m.say("giggle", gublu("[giggles] হি হি!", 2), -1)
    m.used.add("end")
