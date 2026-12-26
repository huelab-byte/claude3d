"""What the film sounds like.

The moments ("pop at 6.83 s") come from film.py through work/cues.json. Here each one gets its sound.
Run:  studio sound gublu_and_the_last_berry
"""
from studio import synth as sy
from studio.eleven import effect, music
from studio.mix import cut, level, pitch, trim, tune

WADDLE = ("Playful orchestral cartoon score for a tiny furry animal waddling through snow. Tiptoe pizzicato strings, cheeky clarinet and bassoon melody, "
          "glockenspiel accents, 124 BPM, C major. The melody starts immediately on the first beat. Whimsical animated feature film, no drum kit.")
WONDER = ("Magical wonder cue for an animated film: a harp glissando opens into shimmering celesta and a soft warm children's choir singing aah, glowing, "
          "rising to one bright sparkling chord. C major, no drums.")
DARK = ("Ominous orchestral suspense cue for an animated film. Low string tremolo and contrabassoon creep in very quietly, a slow giant approaches, constant "
        "crescendo with rumbling timpani and dark low brass, ending in one huge orchestral hit. D minor.")
SNEAKY = ("Sneaky comic tiptoe cue for a cartoon: soft pizzicato double bass and bassoon creeping on the beat, light triangle, mischievous, very sparse. "
          "Starts immediately. C minor, 112 BPM.")
STEP = "one single soft footstep crunching into fresh powder snow, close up, dry, isolated"
SNIFF = "huge animal nose sniffs the air twice, short wet curious sniffs, close up"
STRAIN = "[straining, pulling hard] নননননগগগহহহ!"
AAH = "[about to sneeze] আ… আআ… আআআআআ…"
CHOO = "[sneezes loudly] হ্যাঁচ্চোওও!"


def sound(m):
    gublu, bhombol = m.voice("gublu"), m.voice("bhombol")
    at = m.time
    m.wind(-26)

    # ------------------------------------------------ 1. he waddles in, humming; music stops when he does
    waddle = music(WADDLE, 12)
    m.music(waddle, 0.0, at("skid") + 0.05, gain=-5, start=0.20, fade=(0.01, 0.09))
    m.say("hum", tune(gublu("[humming happily] হুম হুম হুম, হুম হুম হুম হুমমম!", 1)), -4, length=at("skid") - at("hum"), fade=0.05)
    m.on("title", [sy.ice_word(i) for i in range(4)], -4)
    m.on("step", [effect(STEP, 0.6, 0.7, i) for i in range(4)], -7)
    m.on("skid", effect("small animal skids to a stop in snow, short sliding scrape", 0.8, 0.6, 1), -6, length=0.40, fade=0.15)
    m.on("ears_up", sy.whistle(520, 1350, 0.17, 0, 0), -11)

    # ------------------------------------------------ 2-3. wonder
    wonder = music(WONDER, 5)
    m.say("gasp", gublu("[gasps] ওয়াওওও…!", 2), 0.5, room=0.25)
    m.music(wonder, at("gasp") + 0.05, at("choir") + 0.10, gain=-9, fade=(0.02, 0.25))
    m.on("sparkle", sy.sparkle(), -12, room=0.4)
    m.music(wonder, at("choir") - 0.03, at("grab") + 0.22, gain=-6, start=1.96, fade=(0.02, 0.30))
    m.on("choir", effect("heavenly choir sings one bright holy aah chord, angelic light from above", 2.0, 0.6, 1), -8, length=1.05, fade=0.35, room=0.4)
    m.on("ting", sy.mix((0, 1.0, sy.bell(sy.hz("C7"), 1.4)), (0.03, 0.5, sy.sparkle(0.9, ("G7", "C8")))), -4, room=0.45)

    # ------------------------------------------------ 4. stuck, really stuck, POP
    m.on("grab", sy.creak(0.16, 90, 170), -12)
    m.on("creak", sy.creak(0.55, 48, 105), -7)
    m.say("strain_a", gublu(STRAIN, 1, (0.66, 1.96)), -2, length=0.62, fade=0.08)
    m.on("creak_big", sy.creak(0.70, 58, 240, seed=5), -3)
    m.say("strain_b", gublu(STRAIN, 1, (2.21, 3.12), glide=3), 0, length=at("pop") - at("strain_b"), fade=0.02)
    roll = at("pop") - at("grab") - 0.16
    m.music(sy.drumroll(roll), at("grab") + 0.15, at("grab") + 0.15 + roll, gain=-5, fade=(0.05, 0.008), room=0.05, tag="drum roll")
    m.on("pop", sy.pop(), 4, room=0.4)
    m.on("boing", sy.boing(0.55), -8)
    m.say("whee", gublu("[screaming in surprise] ওয়াআআআ!", 1), -1, length=at("land") - at("whee") + 0.02, fade=0.03)
    m.on("land", sy.mix((0, 0.9, sy.thump(0.6)), (0, 1.0, level(trim(effect("small soft body lands on its bottom in deep powder snow, muffled poof", 1.0, 0.6, 1)), -8))), -4, length=0.5, fade=0.2)
    m.say("yay", gublu("[overjoyed] ইয়েএএ! [giggles]", 1), 0, length=0.50, fade=0.10)

    # ------------------------------------------------ 5. a happy song ... THUMP
    thumps = m.times("thump")
    m.music(waddle, at("yay") - 0.02, thumps[0] + 0.02, gain=-7, start=3.98, fade=(0.02, 0.02))
    m.say("lalala", tune(gublu("[singing sweetly] লা লা লা!", 2)), 0, length=thumps[0] - at("lalala"), fade=0.02)
    m.on("thump", [sy.thump(1, 7), sy.thump(1, 17), sy.thump(1, 27)], 3, room=0.25, length=0.85, fade=0.5)
    m.say("huh", gublu("হুঁ?", 1), -2)
    peak = 6.20  # seconds into the piece where it is loudest: that moment belongs to the reveal
    m.music(music(DARK, 8), thumps[0] + 0.05, at("hit") + 1.0, gain=-6, start=peak - (at("hit") - thumps[0] - 0.05), fade=(0.30, 0.60))
    m.used.add("dark")
    m.say("shiver", gublu("[terrified, teeth chattering, whimpering] উ-উ-উ-উ-উ…", 2), 4, length=1.35, fade=0.2)
    sniffs = effect(SNIFF, 1.2, 0.6, 1)
    m.on("sniff", [pitch(level(cut(sniffs, 0.0, 0.27)), -2), pitch(level(cut(sniffs, 0.36, 0.68)), -2)], 3, room=0.25)

    # ------------------------------------------------ 6. the giant
    m.on("gulp", pitch(effect("cartoon nervous gulp swallow, close up", 0.6, 0.7, 1), 5), -4)
    m.on("whoosh_up", sy.whoosh(0.72, 170, 1500, 0.8), -8)
    m.on("growl", effect("gigantic beast deep rumbling growl, low and menacing, close up", 2.0, 0.5, 1), -2, length=1.05, fade=0.35, fade_in=0.15, room=0.3)
    m.on("hit", sy.impact(), 4, room=0.4)
    m.on("snort", pitch(effect("gigantic bull snorts hot air through its nose, powerful short exhale", 1.0, 0.6, 0), -4), 0, room=0.3)

    # ------------------------------------------------ 7-8. aah ... aaah ... CHOO
    m.say("tickle", bhombol("[sniffling, nose tickles] উঁ? উঁ…", 0, (0.45, 0.80)), -3)
    m.say("aah1", bhombol(AAH, 1, (0.09, 0.52)), -1, room=0.25)
    m.say("aah2", bhombol(AAH, 1, (1.66, 2.58), shift=-1, glide=5), 1, room=0.3)
    m.music(sy.tremble(1.0, 147, 294), at("aah2"), at("aah2") + 0.93, gain=-9, fade=(0.05, 0.02), room=0.2, tag="tremolo")
    m.say("choo", bhombol(CHOO, 0, (0.12, 0.37)), 1, delay=-0.09)
    tcho = bhombol(CHOO, 0, (0.58, 1.12))
    m.on("blast", tcho, 5, bus="voice", raw=True, room=0.5)
    m.on("blast", pitch(tcho, -11), 2, raw=True, room=0.5)                                   # the size of the chest behind it
    m.on("blast", effect("enormous explosive gust of wind and snow, a hurricane blast that starts instantly", 2.5, 0.5, 1), 4, length=1.3, fade=1.0, room=0.35)
    m.on("blast", sy.thump(1.0, 37), 5)
    m.say("scream", gublu("[screaming, flying away] আআআআআআহহ!", 1, glide=-5), 3, length=0.90, fade=0.60, room=0.6)

    # ------------------------------------------------ 9. a snowman with two eyes
    m.on("wind_settle", effect("powder snow drifting down and settling after an avalanche, soft hiss fading to silence", 3.0, 0.5, 0), -9, length=1.5, fade=0.9, fade_in=0.05)
    m.put(bhombol("[embarrassed, tiny voice] উপস!", 0), at("wind_settle") + 0.14, -1, bus="voice", raw=True, room=0.5, pan=-0.25, tag="oops")
    m.on("blink", [sy.tick(1750), sy.tick(2150), sy.tick(1750)], -8)
    m.on("fall", sy.whistle(1500, 430, 0.40, 9, 0.02), -9)
    m.on("plop", sy.mix((0, 1.0, level(trim(effect("small round fruit lands softly in a pile of snow, squishy plop", 0.6, 0.6, 1)), -10)), (0, 0.5, sy.gloop(170, 0.10))), -1)
    m.say("happy", gublu("[giggles] হি হি!", 2), -4, hi=3000)
    m.music(music(SNEAKY, 5), at("blink") - 0.17, at("slurp") - 0.02, gain=-5, start=2.17 - (at("plop") - at("blink") + 0.17), fade=(0.01, 0.04))
    m.on("sneak", pitch(level(cut(sniffs, 0.36, 0.68)), 0), -12)
    m.on("slurp", pitch(effect("cartoon elephant trunk sucks up a berry, quick wet slurp with a pop", 1.0, 0.6, 2), 7), 0, delay=-0.02)
    m.on("bulge", sy.mix(*[(0.085 * i, 0.8 * 0.86 ** i, sy.gloop(210 * 1.17 ** i, 0.09)) for i in range(5)]), -5, delay=0.12)
    m.say("yummy", bhombol("[delighted] উমমম… মজা!", 1), 0, room=0.25)
    m.on("deadpan", sy.pluck(sy.hz("C3"), 0.7), -9)
    m.say("sigh", gublu("[long tired sigh] হাআআহ…", 1), -5, delay=-0.12)
    last = 7.97  # the final beat of the waddle tune
    m.music(waddle, at("end") - 0.27, m.seconds, gain=-4, start=last - 0.49, fade=(0.02, 0.10), tag="last notes")
    m.used.add("end")
