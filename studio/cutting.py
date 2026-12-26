"""The editor: where to cut, and what every shot shows.

cut(film, scene) looks at what happens when (lines, walks, actions, effects, changes of feeling) and lays shots over it: a wide one to show the
place, the speaker while speaking, the listener now and then, whole figures for action, faces for feelings. The rhythm and the share of near and
far pictures come from the pace of the film or from a studied sample. Whatever the script fixed with film.shot(...) stays as it is.
How a shot is really framed is decided later, by direct.py, from where everybody stands.
"""
import random
import zlib

LEVEL = dict(top=0.0, wide=0.0, high=0.6, two=1.0, full=1.0, follow=1.0, behind=1.2, low=1.3, over=2.0, medium=2.0, pov=2.0, insert=3.0, close=3.0, extreme=4.0)
BIG = {"jump", "dance", "cheer", "celebrate", "fall", "faint", "spin", "kick", "fight", "punch", "fly", "swim", "climb", "stomp", "throw", "push", "pull", "pick", "hop", "bounce", "balance", "dig", "sweep", "wheelie", "tiptoe",
       "hug", "stretch", "startle", "bow", "namaste", "salaam", "flex", "sneak_look", "peek", "give", "take", "beckon", "wag"}
FACE = {"gasp", "sneeze", "yawn", "cry", "laugh", "think", "sigh", "whisper", "cover_mouth", "cover_eyes", "facepalm", "listen", "dizzy", "roar", "drink", "eat", "sing", "shiver", "tremble", "nod", "shake"}
STRONG = {"joy", "excited", "sad", "cry", "angry", "furious", "afraid", "surprised", "wonder", "sly", "love", "disgust", "pain", "determined", "confused", "worried", "shy", "proud"}
TOUCH = {"push", "pull", "kick", "punch", "fight", "hug", "give", "take", "high_five", "handshake", "slap", "kiss", "pat", "tickle", "whisper", "stop"}   # with somebody: both belong in the picture
LOUD = {"explosion", "shockwave", "lightning", "portal", "transform", "debris", "fire", "splash", "beam", "bolt"}


def beats(film, sc):
    """What is worth looking at, when, and how much it matters."""
    B = []

    def add(t0, t1, who, kind, weight, **kw):
        if t1 > t0:
            B.append(dict(t0=t0, t1=t1, who=[w for w in who if w is not None], kind=kind, weight=weight, **kw))
    for e in sc.events:
        k, w, a, b = e["kind"], e.get("who"), e["t0"], e["t1"]
        if k == "say":
            add(a - 0.10, b + 0.05, [w], "talk", 5, e=e, to=e.get("to") or w.partner)
        elif k == "narrate":
            add(a, b, [], "view", 0.5, e=e)
        elif k == "act":
            n = e["name"]
            both = [e["to"]] if n in TOUCH and hasattr(e.get("to"), "asset") else []
            add(a - 0.12, b, [w] + both, "group" if both else "big" if n in BIG else "face" if n in FACE else "hand", 4 if n in BIG else 3.4 if n in FACE else 3, e=e, to=e.get("to"))
        elif k == "travel":
            add(a - 0.05, b + 0.15, [w], "go", 3.6 if e.get("style") == "run" or e.get("height") else 3.2, e=e, to=e.get("face"))
        elif k == "feel" and e["mood"] in STRONG and a > 0.5:
            add(a - 0.08, a + 1.0, [w], "feel", 3.3, e=e)
        elif k == "effect" and e["name"] == "brawl":                      # both of them and what flies about have to fit in
            add(a - 0.10, b + 0.30, e.get("fight") or [], "brawl", 9, e=e)
        elif k == "effect":
            from studio.story import Role, Where
            at = e["at"]
            who = [at.role] if isinstance(at, Where) else [at] if isinstance(at, Role) else []
            big = e["name"] in LOUD or e["size"] > 1.4
            add(a - 0.20, a + (1.2 if big else 0.7), who, "effect", 4.6 if big else 1.5, e=e)
        elif k == "look" and e.get("to") is not None and not isinstance(e["to"], str):
            add(a, a + 0.8, [w], "look", 2.2, e=e, to=e["to"])
            if not isinstance(e["to"], tuple):
                add(a + 0.7, a + 1.8, [e["to"]], "see", 2.4, e=e, by=w)
        elif k in ("sit", "lie", "grow"):
            add(a, b + 0.2, [w], "big", 2.8, e=e)
        elif k == "prop":
            add(a - 0.1, b + 0.2, [e["prop"]], "see", 2.6, e=e)
    for i, x in enumerate(B):                                             # two who do something at the same time are shown together
        for y in B[i + 1:]:
            if x["kind"] in ("go", "big", "hand", "face", "feel") and y["kind"] == x["kind"] and abs(x["t0"] - y["t0"]) < 0.3 and all(w is not v for w in x["who"] for v in y["who"]):
                for q in (x, y):
                    q["who"], q["t1"] = x["who"] + y["who"], max(x["t1"], y["t1"])
                y["weight"] = 0                                           # one of the pair is enough
                x["weight"] += 0.3
    return [x for x in B if x["weight"] > 0]


def cut(film, sc):
    fps, P = film.fps, film.pace
    def dice(f, n):
        """Chance hangs on the scene and the moment, not on what else happens: a change later in the story leaves the shots before it alone."""
        return random.Random(zlib.crc32(f"{film.seed} {sc.name} {f} {n}".encode()))
    N = round(sc.length * fps)
    fixed = []
    for s in sc.spans:
        a, b = round(s["t0"] * fps), min(N, round((s["t1"] if s["t1"] is not None else sc.length) * fps))
        if a <= 0.4 * fps:
            a = 0                                                         # a shot asked for before anything happened opens the scene
        if b - a >= 3:
            fixed.append(s | dict(f0=a, f1=b, auto=False, why="script"))
    B = beats(film, sc)
    out, at = [], 0
    for s in fixed + [None]:
        end = s["f0"] if s else N
        if end - at >= 3:
            out += auto(film, sc, B, at, end, dice, first=at == 0, last=end == N)
        elif end > at and out:
            out[-1]["f1"] = end
        elif end > at and s:
            s["f0"] = at
        if s:
            out.append(s)
            at = s["f1"]
    for i, s in enumerate(out):
        s["scene"], s["seed"] = sc, dice(s["f0"], "seed").randrange(10 ** 6)
        s["on"] = s["on"] or []
        s.setdefault("to", None)
        for k in ("angle", "height", "lens"):
            s.setdefault(k, None)
        s["move"] = s.get("move") or _move(film, s, i, dice(s["f0"], "move"))
    _balance(film, out)
    return out


def auto(film, sc, B, a, b, dice, first, last):
    """Shots for a stretch the script left open (frame numbers of the scene)."""
    fps, P = film.fps, film.pace
    lo, mean, hi = (P[k] * fps for k in ("min", "mean", "max"))
    here = [x for x in B if x["t1"] * fps > a and x["t0"] * fps < b]
    line = []
    for f in range(a, b):                                                 # the strongest beat at every moment
        t = f / fps
        on = [x for x in here if x["t0"] <= t < x["t1"]]
        line.append(max(on, key=lambda x: (x["weight"], x["t0"])) if on else None)
    segs = []
    for i, x in enumerate(line):
        if segs and (x is segs[-1]["beat"] or x is None):
            segs[-1]["f1"] = a + i + 1
        else:
            segs.append(dict(f0=a + i, f1=a + i + 1, beat=x))
    if segs and segs[0]["beat"] is None and len(segs) > 1 and segs[0]["f1"] - segs[0]["f0"] < 0.7 * lo:
        segs[1]["f0"] = segs[0]["f0"]
        segs.pop(0)
    for s in segs:
        x = s["beat"] or dict(kind="view", who=[], weight=0, to=None)
        s |= dict(kind=x["kind"], who=list(x["who"]), to=x.get("to"), weight=x["weight"], e=x.get("e"))
        s["busy"] = any(y["kind"] == "big" and any(w is v for w in y["who"] for v in s["who"]) and min(y["t1"], s["f1"] / fps) - max(y["t0"], s["f0"] / fps) > 0.35 for y in here)
    segs = _join(segs, lo)
    if first and segs and segs[0]["kind"] not in ("view",):
        segs = _establish(segs, lo, mean)
    segs = _split(segs, lo, mean, hi, dice, sc)
    out, n = [], 0
    for i, s in enumerate(segs):
        prev = out[-1] if out else None
        s["shot"] = _kind(film, sc, s, prev, i, first, last and i == len(segs) - 1, dice(s["f0"], "kind"))
        out.append(dict(f0=s["f0"], f1=s["f1"], kind=s["shot"], on=s["who"], to=s["to"], move=None, auto=True, why=s["kind"], e=s.get("e")))
    return out


def _same(p, q):
    return {id(x) for x in p["who"]} == {id(x) for x in q["who"]}


def _merge(p, q):
    keep = p if p["weight"] >= q["weight"] else q
    who = p["who"] + [w for w in q["who"] if all(w is not v for v in p["who"])]
    kind = keep["kind"] if _same(p, q) or not p["who"] or not q["who"] else "group"
    long = max((p, q), key=lambda s: s["f1"] - s["f0"])
    if "brawl" in (p["kind"], q["kind"]):
        return dict(keep, f0=p["f0"], f1=q["f1"])
    if kind != "group" and long["kind"] == "go" and keep["kind"] in ("feel", "look", "hand", "face", "see"):
        kind, keep = "go", long                                           # somebody on the way needs room, whatever they feel
    return dict(keep, f0=p["f0"], f1=q["f1"], who=who, kind=kind, to=keep.get("to"))


def _join(S, lo):
    """No shot shorter than the shortest one allowed: short moments share a shot with their neighbour."""
    S = list(S)
    i = 0
    while i < len(S) - 1:                                                 # one person doing two things in a row stays in one shot
        n = S[i + 1]["f1"] - S[i]["f0"]
        if _same(S[i], S[i + 1]) and (n < 1.6 * lo or S[i]["kind"] == S[i + 1]["kind"] and n < 3.2 * lo) and "effect" not in (S[i]["kind"], S[i + 1]["kind"]):
            S[i:i + 2] = [_merge(S[i], S[i + 1])]
        else:
            i += 1
    while len(S) > 1:
        k = min(range(len(S)), key=lambda j: S[j]["f1"] - S[j]["f0"])
        if S[k]["f1"] - S[k]["f0"] >= lo:
            break
        opts = [j for j in (k - 1, k + 1) if 0 <= j < len(S)]
        j = min(opts, key=lambda j: (not _same(S[j], S[k]), S[j]["f1"] - S[j]["f0"]))
        p, q = min(j, k), max(j, k)
        S[p:q + 1] = [_merge(S[p], S[q])]
    return S


def _establish(S, lo, mean):
    """A scene begins by showing where we are."""
    s = S[0]
    n = s["f1"] - s["f0"]
    want = int(min(max(1.15 * lo, 0.62 * mean), 60))
    if n >= want + lo:
        return [dict(s, f1=s["f0"] + want, kind="view", who=[], weight=0, open=True), dict(s, f0=s["f0"] + want)] + S[1:]
    return [dict(s, kind="view", who=[], open=True)] + S[1:]


def _split(S, lo, mean, hi, dice, sc):
    """Nothing stays on screen for too long: long speeches get a look at the listener, long walks a second angle."""
    out = []
    for s in S:
        n = s["f1"] - s["f0"]
        if n <= hi:
            out.append(s)
            continue
        k, rng = max(2, round(n / mean)), dice(s["f0"], "split")
        listener = s["to"] if s["kind"] == "talk" and s["to"] is not None and hasattr(s["to"], "asset") else None
        w = [1.0 if i % 2 == 0 else 0.62 for i in range(k)] if listener else [1.0 + rng.uniform(-0.18, 0.18) for _ in range(k)]
        while k > 2 and min(w) / sum(w) * n < lo:
            k -= 1
            w = w[:k]
        f = s["f0"]
        for i in range(k):
            g = s["f1"] if i == k - 1 else f + int(round(n * w[i] / sum(w)))
            q = dict(s, f0=f, f1=g, part=i)
            if listener and i % 2 == 1:
                q |= dict(who=[listener], kind="hear", to=s["who"][0] if s["who"] else None)
            out.append(q)
            f = g
    return out


def _kind(film, sc, s, prev, i, first, last, rng):
    """The size of the picture for a moment."""
    k, who, n = s["kind"], s["who"], s["f1"] - s["f0"]
    tall = film.size in ("tall", "portrait")
    pk = prev["kind"] if prev else None
    same = bool(prev) and [id(x) for x in prev["on"]] == [id(x) for x in who]
    if k == "view":
        if s.get("open") or not prev:
            return "wide"
        return rng.choice(["wide", "high", "full"]) if pk not in ("wide",) else "full"
    if k == "brawl":
        return "wide" if not who else "two" if pk != "two" else "full"
    if k == "group":
        n = (s.get("e") or {}).get("name")
        return "full" if len(who) > 2 or n in BIG or pk == "two" else "two"
    if k == "talk":
        mood = (s.get("e") or {}).get("mood", "neutral")
        partner = s["to"] is not None and hasattr(s["to"], "asset")
        if s.get("busy"):                                                 # talking and jumping: the body matters more than the lips
            return "full" if pk != "full" else "low"
        if same and pk in ("medium", "over"):
            return "close"
        if same and pk == "close":
            return "medium"
        if mood in ("cry", "furious", "love", "sad", "afraid") or n < 1.3 * film.fps and pk not in ("close",):
            return "close"
        q = rng.random()
        if partner and pk in ("close", "medium") and q < 0.34 and not tall:
            return "over"
        if partner and q > 0.86 and pk not in ("two", "wide"):
            return "two"
        return "close" if q > 0.55 and pk != "close" else "medium"
    if k == "hear":
        return "close" if pk != "close" or tall else "medium"
    if len(who) > 1 and k in ("face", "feel", "hand"):
        return "two" if len(who) == 2 else "full"
    if k in ("feel", "face"):
        return "close" if not (same and pk == "close") else "medium"
    if k == "look":
        return "close" if pk != "close" else "medium"
    if k == "see":
        return "insert" if who and not hasattr(who[0], "asset") and not hasattr(who[0], "part") else "medium"
    if k == "go":
        e = s.get("e") or {}
        if e.get("style") == "run" and n > 1.6 * film.fps:
            return "follow"
        return "full" if pk != "full" or not same or len(who) > 1 else "low"
    if k == "effect":
        return "full" if who else "wide"
    if k == "hand":
        return "medium" if not (same and pk == "medium") else "full"
    return "low" if same and pk == "full" else "full"                     # big movements need the whole figure


def _move(film, s, i, rng):
    """Most shots rest; feelings pull the camera closer, places open up slowly, runners are followed."""
    k, why, n = s["kind"], s.get("why"), (s["f1"] - s["f0"]) / film.fps
    if k == "follow":
        return "track"
    if why == "view" or k in ("wide", "high", "top"):
        return rng.choice(["push", "crane", "push", "orbit"]) if n > 1.2 else "push"
    if why in ("feel", "face", "hear"):
        return "push"
    if why == "effect":
        return "still"
    if why == "brawl":
        return "shake"
    if why == "talk":
        return "push" if n > 2.2 or rng.random() < 0.4 else "still"
    if k in ("insert", "extreme"):
        return "push"
    if why == "big" and n > 2.5:
        return "orbit"
    return "still"


def _balance(film, S):
    """Follow the studied sample: as many near and far pictures, as much camera movement as it had."""
    bp = film.blueprint
    if not bp:
        return
    free = [s for s in S if s["auto"]]
    share = bp.get("sizes") or {}
    tot = sum(share.values())
    if tot and len(free) > 2:
        want = sum(LEVEL.get(k, 1.5) * v for k, v in share.items()) / tot
        step = dict(wide="full", high="full", full="medium", low="medium", two="medium", follow="full", medium="close", over="close")
        back = dict(close="medium", extreme="close", medium="full", over="two", insert="medium")
        for _ in range(len(free)):
            have = sum(LEVEL[s["kind"]] for s in free) / len(free)
            gap = want - have
            if abs(gap) < 0.30:
                break
            table = step if gap > 0 else back
            ok = [s for s in free if s["kind"] in table and not s.get("moved") and s["why"] not in (("view", "big", "effect", "go", "group", "brawl") if gap > 0 else ("feel", "see"))]
            if not ok:
                break
            s = min(ok, key=lambda x: LEVEL[x["kind"]]) if gap > 0 else max(ok, key=lambda x: LEVEL[x["kind"]])
            s["kind"], s["moved"] = table[s["kind"]], True
    mv = bp.get("moves") or {}
    tot = sum(mv.values())
    if tot:
        still = mv.get("still", 0) / tot
        moving = [s for s in free if s["move"] not in ("still", "track")]
        most = round((1 - still) * len(free))
        for s in moving[most:] if most else moving:
            s["move"] = "still"
