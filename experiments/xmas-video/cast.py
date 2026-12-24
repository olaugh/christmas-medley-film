"""cast.py - who plays what, and when they change instruments: build/xmas-anim/perf.json -> cast.json, and cast.png to look at.
    cast.py            solve and write; cast.py --show prints the timetable
Fixed: Santa conducts, Mrs. Claus has the rhythm and the nylon guitar, Rudolph the lead. The rest is searched for: nobody plays two things at once, there is time to change (and to walk), few people, everything that is written is played,
and it is fun to watch. No times or bar numbers are written here, only parts. If the score changes, so does the answer; what can't be done is listed in `problems`.
    import cast; C = cast.load(); cast.playing(C, 'rudolph', t) -> role or None; cast.holding(C, name, t) -> instrument kind; cast.players(C, 'violin1', t) -> [names]; cast.notes(P, C, name) -> [(role, note)] (chords divided between desk partners)"""
import sys, json, math, random
from extract import OUT, load as load_perf, write
MOST = 28; PLAN = 'cast.json'
KIND = dict(rhythm='egtr', lead='egtr', mid='egtr', high='egtr', bass='bassgtr', nylon='nylon', drums='drumkit', violin1='violin', violin2='violin', viola='viola', cello='cello', solo_cello='cello', dbass='dbass', piano='piano', organ='organ', glock='glock', chimes='chimes', sleigh='sleigh', timpani='timpani', bassdrum='bassdrum', cymbal='cymbals', choir_s='voice', choir_a='voice', choir_t='voice', choir_b='voice')
LOOK = dict(rhythm=0, lead=1, mid=0, high=1)       # which electric guitar body
DESK = ('violin1', 'violin2', 'viola', 'cello', 'dbass'); CHOIR = ('choir_s', 'choir_a', 'choir_t', 'choir_b'); PERC = ('glock', 'chimes', 'sleigh', 'timpani', 'bassdrum', 'cymbal'); FIXED = ('drumkit', 'piano', 'organ', 'glock', 'chimes', 'timpani', 'bassdrum', 'cymbals', 'sleigh')       # these stay where they are, the player goes to them
SECOND = dict(violin1=1.6, violin2=1.3, viola=.7, cello=.8, dbass=.4)       # how much the second player of a desk is missed
DOWN = dict(egtr=1.1, bassgtr=1.1, nylon=1.2, violin=1.0, viola=1.0, cello=1.4, dbass=1.6, voice=.3); UP = dict(egtr=1.7, bassgtr=1.7, nylon=1.8, violin=1.4, viola=1.4, cello=1.8, dbass=1.8, voice=.4, piano=1.4, organ=1.4, drumkit=1.4)       # s; percussion: .5
PAIR = {frozenset(('sleigh', 'bassdrum'))}       # one hand each, side by side: one player may do both at once
# ---- the stage plan: metres, the conductor at (0, -3.2). (angle from straight ahead, + = +X; distance from the conductor; riser)
PODIUM = (0., -3.2)
SEAT = {'rhythm/1': (-33, 2.55, 0), 'lead/1': (33, 2.55, 0), 'nylon/1': (-33, 2.55, 0), 'violin1/1': (-86, 2.7, 0), 'violin1/2': (-68, 3.1, 0), 'violin2/1': (-84, 3.95, 0), 'violin2/2': (-67, 4.35, 0), 'viola/1': (-49, 4.0, 0), 'viola/2': (-34, 4.15, 0), 'solo_cello/1': (68, 3.1, 0), 'cello/2': (68, 3.1, 0), 'cello/1': (86, 2.7, 0), 'dbass/1': (82, 4.15, 0), 'dbass/2': (64, 4.5, 0), 'bass/1': (46, 4.1, 0), 'piano/1': (-56, 7.1, 0), 'drums/1': (0, 5.2, 1),
    'organ/1': (66, 7.5, 1), 'timpani/1': (25, 5.85, 1), 'glock/1': (50.5, 5.6, 1), 'chimes/1': (43, 7.35, 1), 'bassdrum/1': (-24, 6.0, 1), 'cymbal/1': (-31, 6.9, 1), 'sleigh/1': (-24, 6.0, 1), 'mid/1': (-21, 4.4, 0), 'high/1': (21, 4.4, 0), **{f'choir_{v}/{k + 1}': (x, 7.0 + .6 * k, 2) for k in (0, 1) for v, x in zip('satb', ((-19.5, -6.5, 6.5, 19.5) if k == 0 else (-24, -12, 0, 12)))}}
FACE = {'piano/1': (1, -.12), 'organ/1': (-1, -.22)}       # these two sit sideways, so that the camera sees face and hands; everybody else faces the conductor
ELVES = 'Pip Juniper Tinsel Bramble Clove Marzipan Fern Nutmeg Birch Holly Thistle Cocoa Maple Figgy Sorrel Wren Alder Poppy Hazel Quill'.split(); DEER = dict(drums='Blitzen', timpani='Donner', bass='Dasher', dbass='Prancer', organ='Vixen', cello='Cupid', choir_b='Comet', chimes='Dancer', viola='Dancer')
WORD = dict(egtr='electric guitar', bassgtr='bass guitar', nylon='classical guitar', drumkit='drums', dbass='double bass', glock='glockenspiel', chimes='tubular bells', sleigh='sleigh bells', bassdrum='bass drum', cymbals='cymbals', voice='choir', baton='conductor'); VOICE = dict(choir_s='soprano', choir_a='alto', choir_t='tenor', choir_b='bass')
# Where the choir really stands (owner, 2026-12-23: closer together, and the gaps not all alike): metres to the side, metres from the conductor, degrees turned away from facing the conductor.
# Shoulder to shoulder in little groups; heads are .7 m wide, comet's 1 m with the ears. SEAT's places above only serve to share out the parts, so moving a singer here never recasts the orchestra.
CHOIR_AT = {'choir_s/1': (-1.27, 6.84, 4), 'choir_a/1': (-.56, 7.02, -5), 'choir_t/1': (.42, 6.80, 3), 'choir_b/1': (1.55, 6.96, 0), 'choir_s/2': (-1.75, 7.52, -3), 'choir_a/2': (-1.02, 7.80, 5), 'choir_t/2': (.03, 7.52, 2), 'choir_b/2': (.93, 7.72, -4)}
def gather(C):
    """the singers to their places in CHOIR_AT"""
    for seat, (x, r, turn) in CHOIR_AT.items():
        y = PODIUM[1] + math.sqrt(r * r - x * x); a = math.atan2(PODIUM[1] - y, PODIUM[0] - x) + math.radians(turn); q = dict(pos=[round(x, 3), round(y, 3)], face=[round(math.cos(a), 4), round(math.sin(a), 4)])
        for e in [r_['place'] for r_ in C['roles'] if f"{r_['part']}/{r_['chair']}" == seat] + [c['home'] for c in C['characters'] if c['seat'] == seat] + [s for k, s in C['stations'].items() if k == seat]: e.update(q)
    at = lambda ch, part: next(r_['place']['pos'] for r_ in C['roles'] if r_['char'] == ch and r_['part'] == part)
    for c in C['changes']:
        if 'voice' in (c['from'], c['to']): c['walk'] = round(math.dist(at(c['char'], c['from_part']), at(c['char'], c['to_part'])), 2)
    return C
def place(seat):
    a, r, z = SEAT.get(seat) or SEAT[seat.split('/')[0] + '/1']; a = math.radians(a); x, y = PODIUM[0] + r * math.sin(a), PODIUM[1] + r * math.cos(a); u, v = FACE.get(seat, (PODIUM[0] - x, PODIUM[1] - y)); d = math.hypot(u, v) or 1; return dict(pos=[round(x, 3), round(y, 3)], face=[round(u / d, 4), round(v / d, 4)], riser=z)
far = lambda a, b: math.dist(place(a)['pos'], place(b)['pos'])

class Item:       # something one person must play: a part, or a stretch of it
    def __init__(s, part, chair, spans, must=True, whole=True): s.part, s.chair, s.spans, s.must, s.whole = part, chair, spans, must, whole; s.kind = KIND[part]; s.seat = f'{part}/{chair}'; s.len = sum(b - a for a, b in spans)
def spans(notes, rest=8.):
    o = []
    for n in notes:
        e = max(n['end'], n['t'] + .5)
        if o and n['t'] - o[-1][1] < rest: o[-1][1] = max(o[-1][1], e)
        else: o.append([n['t'], e])
    return o
def need(a, b):
    """seconds from the end of a's last note to b's first"""
    if a.part == b.part or a.seat == b.seat: return 0.
    if a.kind == b.kind and a.kind not in FIXED: return .4 if a.kind != 'voice' else 0.
    s = 1.0 if a.part in PERC and b.part in PERC else max(2.5 if a.kind != 'voice' and b.kind != 'voice' else 1.6, DOWN.get(a.kind, .5) + UP.get(b.kind, .5)); return s + walk(a, b) / 1.3
def walk(a, b): return 0. if {a.kind, b.kind} == {'bassgtr', 'dbass'} or a.kind in LOOSE and b.kind not in FIXED or b.kind in LOOSE and a.kind not in FIXED else far(a.seat, b.seat)
LOOSE = ('egtr', 'nylon')       # played at the player's own chair, if there is one
EARLY = 5.       # the second player of a desk may leave it so many seconds before the end of a stretch, to be ready with the next instrument
def slack(a, b): return EARLY if not a.must and a.len > 10 and b.must else 0.
def fits(a, b):
    if frozenset((a.part, b.part)) in PAIR: return True
    return all(y0 - x1 >= need(a, b) - slack(a, b) - 1e-6 or x0 - y1 >= need(b, a) - slack(b, a) - 1e-6 for x0, x1 in a.spans for y0, y1 in b.spans)
def can_nylon(P): p = P['parts']; return 'nylon' in p and ('rhythm' not in p or fits(Item('rhythm', 1, spans(p['rhythm'])), Item('nylon', 1, spans(p['nylon']))))
def items(P):
    parts, cuts, bars, why = P['parts'], sorted({p['t0'] for p in P['sections']}), sorted(b['t'] for b in P['beats'] if b['down']), []; I = []; mrs = can_nylon(P); mrs or 'nylon' not in parts or why.append('Mrs. Claus has no time to change to the nylon guitar: somebody else plays it')
    for p, L in parts.items():
        if p not in KIND: why.append(f'nobody knows how to play the part "{p}"'); continue
        if p in ('rhythm', 'lead') or p == 'nylon' and mrs: continue
        n = 2 if p in DESK or p in CHOIR else 1
        for k in range(1, n + 1):
            if p in DESK and k == 2 or p in ('mid', 'high', 'solo_cello', *PERC):       # may be shared out: by stretches between rests, the desks' also where a new tune begins
                L2, piece = [], []
                for a, b in spans(L, 5.):
                    c = [t for t in cuts if a + 5 < t < b - 5] if p in DESK else []; e = [a, *c, b]; L2 += [(x, y) for x, y in zip(e, e[1:])]
                for a, b in L2:
                    q = spans([m for m in L if a - .06 <= m['t'] < b - .06 or m['t'] == a], 99)
                    if q: q[0][1] = min(q[0][1], b) if b in cuts else q[0][1]; piece.append(Item(p, k, q, must=p not in DESK, whole=False))
                I += piece
            else: I.append(Item(p, k, spans(L)))
    return I, bars, why
def solve(P, seed=7, rounds=120000):
    I, bars, why = items(P); n = len(I); OK = [[a is b or fits(a, b) for b in I] for a in I]; memo = {}
    def group(g):       # what a person with these items costs
        if g in memo: return memo[g]
        L = sorted(((a, b, I[i]) for i in g for a, b in I[i].spans), key=lambda q: q[0]); c = 0.; ch = 0
        for x, y in zip(L, L[1:]):
            if x[2].part == y[2].part or frozenset((x[2].part, y[2].part)) in PAIR: continue
            gap = y[0] - x[1]; c += .8 * (gap < need(x[2], y[2]) + 1) + 1.5 * (gap < need(x[2], y[2])) + .5 * walk(x[2], y[2]); ch += x[2].kind != y[2].kind
        K = {I[i].kind for i in g}; big = K & {'piano', 'organ', 'drumkit'}; sing = 'voice' in K
        c -= 0 if len(K) < 2 else (1. if sing or big else 4.5) + (.8 if len(K) == 3 else 0) - 1.5 * max(0, len(K) - 3); c += .9 * max(0, ch - 2 - (len(K) == 3)) + (1.5 if sing and ch else 0)
        by = {}; [by.__setitem__(I[i].part, by.get(I[i].part, 0) + I[i].len) for i in g]; c += sum(1.2 for p, d in by.items() if d < 5)       # taking something up for a few seconds only
        if any(frozenset((I[i].part, I[j].part)) in PAIR for i in g for j in g if i < j): c += 1.
        c -= 2.5 if {'solo_cello', 'cello'} <= set(by) else 0; c -= 2. if {'bass', 'dbass'} <= set(by) else 0       # the soloist comes out of the section; one bass player, two basses
        memo[g] = c; return c
    TAKE = 3        # Santa, Mrs. Claus and Rudolph
    def cost(where):
        G = {}; [G.setdefault(w, []).append(i) for i, w in enumerate(where) if w >= 0]; c = sum(group(frozenset(g)) for g in G.values()); m = len(G) + TAKE; c += 4 * m + 12 * max(0, m - MOST); hold = {}
        for i, w in enumerate(where):
            if w < 0: c += .8 + .12 * I[i].len * SECOND[I[i].part]
            else: hold.setdefault((I[i].part, I[i].chair), set()).add(w)
        return c + sum((7. if k[0] in DESK or k[0] == 'solo_cello' else 3.) * (len(v) - 1) for k, v in hold.items())
    R = random.Random(seed); where = [-1] * n; free = 0
    for i in sorted(range(n), key=lambda i: I[i].spans[0][0]):       # start: everything that must be played, first person who can
        if I[i].must:
            w = next((w for w in range(free) if all(OK[i][j] for j in range(n) if where[j] == w) and not I[i].whole), free); where[i] = w; free = max(free, w + 1)
    now = cost(where); best = (now, where[:])
    for k in range(rounds):
        T = 3.5 * (1 - k / rounds) ** 2 + .02; new = where[:]; i = R.randrange(n); r = R.random(); used = sorted(set(where) - {-1}); empty = next(w for w in range(n + 1) if w not in used)
        if r < .62: new[i] = R.choice([*used, empty] + ([-1] if not I[i].must else []))
        elif r < .85: j = R.randrange(n); new[i], new[j] = new[j], new[i]
        elif r < .93 and len(used) > 1:       # two people become one, as far as that goes
            a, b = R.sample(used, 2); new = [b if w == a and all(OK[j][q] for q in range(n) if where[q] == b) else w for j, w in enumerate(where)]
        else:       # all of a part at once
            w = R.choice([*used, empty]); 
            for j in range(n):
                if (I[j].part, I[j].chair) == (I[i].part, I[i].chair): new[j] = w
        if new == where or any(new[j] < 0 and I[j].must for j in range(n)): continue
        moved = [j for j in range(n) if new[j] != where[j] and new[j] >= 0]
        if any(new[j] == new[q] and not OK[j][q] for j in moved for q in range(n)): continue
        c = cost(new)
        if c <= now or R.random() < math.exp((now - c) / T): where, now = new, c; best = min(best, (now, where[:]), key=lambda q: q[0])
    G = {}; [G.setdefault(w, []).append(I[i]) for i, w in enumerate(best[1]) if w >= 0]; return list(G.values()), [I[i] for i, w in enumerate(best[1]) if w < 0], why, bars, best[0]
def make(P):
    best = min((solve(P, s) for s in range(1, 13)), key=lambda q: q[4]); G, left, why, bars, c = best; parts = P['parts']; chars, roles, changes = [], [], []; names = iter(ELVES); used = set(); nv = dict(elf=0, reindeer=0)
    star = [('santa', 'santa', [], 'Santa Claus'), ('mrs_claus', 'mrs_claus', [Item(p, 1, spans(parts[p])) for p in ('rhythm', 'nylon') if p in parts and (p == 'rhythm' or can_nylon(P))], 'Mrs. Claus'), ('rudolph', 'rudolph', [Item('lead', 1, spans(parts['lead']))] if 'lead' in parts else [], 'Rudolph')]
    order = ['rhythm', 'lead', 'nylon', *DESK, 'solo_cello', 'bass', 'drums', 'piano', 'organ', *PERC, 'mid', 'high', *CHOIR]; main = lambda g: min(g, key=lambda q: (not (q.whole or q.part in DESK), order.index(q.part), q.chair)); G.sort(key=lambda g: (order.index(main(g).part), main(g).chair))
    want = {}       # which players are reindeer: the eight of the sleigh, Donner and Blitzen where the thunder is
    for p, nm in DEER.items():
        for g in G:
            if nm not in used and id(g) not in want and any(q.part == p for q in g): want[id(g)] = nm; used.add(nm); break
    cast = star + [(want[id(g)].lower(), 'reindeer', g, want[id(g)]) if id(g) in want else ((nm := next(names, None) or f'Elf {nv["elf"]}').lower().replace(' ', '_'), 'elf', g, nm) for g in G]
    for name, kind, g, label in cast:
        fx = [q for q in g if q.kind in FIXED]; sits = []; m = main(g) if g else None; sits = [q for q in g if q.kind not in FIXED and (q.whole or q.part in DESK or q.part == 'solo_cello')]; home = place(max(sits or fx or g, key=lambda q: (q.whole, q.len)).seat) if g else dict(pos=list(PODIUM), face=[0, 1], riser=0); L = []
        for q in sorted(((a, b, q) for q in g for a, b in q.spans), key=lambda x: (x[0], x[1])):
            a, b, it = q; last = next((r for r in reversed(L) if r['part'] == it.part), None)
            if last and (L[-1] is last or last['with'] or frozenset((it.part, L[-1]['part'])) in PAIR): last['t1'] = max(last['t1'], b); continue       # the same thing after a rest
            L.append(dict(char=name, part=it.part, chair=it.chair, of=1, instrument=it.kind, look=LOOK.get(it.part, 0), t0=a, t1=b, place=place(it.seat) if it.kind in FIXED or not sits else home, **{'with': None}))
        for x in L:
            for y in L:
                if frozenset((x['part'], y['part'])) in PAIR and x['t0'] < y['t1'] and y['t0'] < x['t1']: x['with'] = y['part']; x['hand'] = 'L' if x['part'] == 'sleigh' else 'R'
        for x, y in zip(L, L[1:]):       # leave the desk at a bar line, in time for the next instrument
            A, B = Item(x['part'], x['chair'], [[x['t0'], x['t1']]]), Item(y['part'], y['chair'], [[y['t0'], y['t1']]])
            if x['part'] in DESK and x['chair'] == 2 and y['t0'] - x['t1'] < need(A, B): x['t1'] = max([b for b in bars if x['t0'] < b <= y['t0'] - need(A, B) + .1], default=y['t0'] - need(A, B)) - .1; x['leaves_early'] = True
        solo = [r for r in L if not r['with'] or r['part'] == 'sleigh']
        for x, y in zip(solo, solo[1:]):
            if x['instrument'] == y['instrument'] and x['place'] == y['place']: continue
            A, B = Item(x['part'], x['chair'], [[x['t0'], x['t1']]]), Item(y['part'], y['chair'], [[y['t0'], y['t1']]]); n_, gap = need(A, B), y['t0'] - x['t1']; dur = min(gap, n_ * (1 + .5 * min(1, max(0, gap - n_) / 4))); t0 = x['t1'] + min(1.2, .3 * (gap - dur)); changes.append(dict(char=name, **{'from': x['instrument'], 'to': y['instrument']}, from_part=x['part'], to_part=y['part'], t0=round(t0, 3), t1=round(t0 + dur, 3), next_note=round(y['t0'], 3), walk=round(math.dist(x['place']['pos'], y['place']['pos']), 2)))
            if gap < n_ - .01: why.append(f"{label}: only {gap:.1f} s to go from {x['part']} to {y['part']} at {x['t1']:.1f} s ({n_:.1f} s wanted)")
        roles += L; v = nv.get(kind, 0); nv[kind] = v + 1; ps = list(dict.fromkeys(r['part'] for r in L)); ks = list(dict.fromkeys(r['instrument'] for r in L)) or ['baton']; sings = next((r['part'] for r in L if r['part'] in CHOIR), None)
        chars.append(dict(name=name, label=label, kind=kind, variant=v, parts=ps, instruments=ks, home=home, seat=m.seat if m else 'podium', **({'gender': 'f' if sings in ('choir_s', 'choir_a') else 'm'} if sings else {})))
    for r in roles:
        r['t0'], r['t1'] = round(r['t0'], 3), round(r['t1'], 3)
        if r['with'] is None: del r['with']
        r['spans'] = [[round(max(a, r['t0']), 3), round(min(b, r['t1']), 3)] for a, b in spans([n for n in parts[r['part']] if r['t0'] - .06 <= n['t'] <= r['t1'] + .06], 2.5)]; r['label'] = VOICE.get(r['part']) or WORD.get(r['instrument'], r['instrument'])
    for r in roles: r['of'] = max(1, len({q['chair'] for q in roles if q['part'] == r['part'] and q['t0'] < r['t1'] and q['t1'] > r['t0']}))
    # is everything played?
    for p, L in parts.items():
        lost = [n for n in L if not any(r['part'] == p and r['t0'] - .06 <= n['t'] <= r['t1'] + .06 for r in roles)]
        if lost: why.append(f"{p}: {len(lost)} of {len(L)} notes have no player, the first at {lost[0]['t']:.1f} s")
    for c in chars:       # nobody in two places
        L = sorted((r for r in roles if r['char'] == c['name']), key=lambda r: r['t0'])
        for x, y in zip(L, L[1:]):
            if y['t0'] < x['t1'] - .01 and frozenset((x['part'], y['part'])) not in PAIR: why.append(f"{c['label']} has {x['part']} and {y['part']} at the same time, {y['t0']:.1f} s")
    if len(chars) > MOST: why.append(f'{len(chars)} characters are needed, {MOST} were wanted')
    left = [q for q in left if not any(r['part'] == q.part and r['chair'] == q.chair and r['t0'] <= q.spans[0][0] + .1 and r['t1'] >= q.spans[-1][1] - .1 for r in roles)]       # a desk player who has nothing else to do simply plays on
    alone = {}; [alone.setdefault(q.part, []).append(q) for q in left]; info = [f"{p}: one player instead of two {', '.join(f'{a:.0f}-{b:.0f} s' for q in v for a, b in q.spans)}" for p, v in alone.items()]
    st = {f"{r['part']}/{r['chair']}": dict(instrument=r['instrument'], look=r['look'], fixed=r['instrument'] in FIXED, **r['place']) for r in roles}
    return dict(perf_hash=P['source_hash'], podium=dict(pos=list(PODIUM), face=[0, 1]), characters=chars, roles=sorted(roles, key=lambda r: (r['t0'], r['char'])), changes=sorted(changes, key=lambda c: c['t0']), stations=st, info=info, problems=why)

# ---- for the others
def load(): return json.loads((OUT / PLAN).read_text())
def roles(C, name): return [r for r in C['roles'] if r['char'] == name]
def playing(C, name, t, part=None):
    """the role somebody has at t (from their first note of it to the last), or None"""
    return next((r for r in roles(C, name) if r['t0'] - .06 <= t <= r['t1'] + .06 and part in (None, r['part'])), None)
def sounding(C, name, t, rest=0.):
    """the roles somebody is really playing at t (rests longer than 2.5 s are not playing)"""
    return [r for r in roles(C, name) if any(a - .06 - rest <= t <= b + rest for a, b in r['spans'])]
def players(C, part, t): return [r['char'] for r in sorted(C['roles'], key=lambda r: r['chair']) if r['part'] == part and r['t0'] - .06 <= t <= r['t1'] + .06]
def holding(C, name, t):
    """the instrument in hand (or in front of them) at t; None in the middle of a change"""
    R = [r for r in roles(C, name) if r.get('hand') != 'R']
    if not R: return 'baton' if name == 'santa' else None
    for c in C['changes']:
        if c['char'] == name:
            if t < c['t0']: return c['from']
            if t < c['t1']: return None
    last = [c for c in C['changes'] if c['char'] == name]; return last[-1]['to'] if last else R[0]['instrument']
def notes(P, C, name):
    """[(role, note)] in time order. Where a desk has a chord and two players, each takes some of its notes; a desk player on their own takes them all if two strings can, else the top one"""
    o = []
    for r in roles(C, name):
        L = [n for n in P['parts'][r['part']] if r['t0'] - .06 <= n['t'] <= r['t1'] + .06]
        if r['part'] in DESK or r['part'] in CHOIR:
            by = {}; [by.setdefault(round(n['t'], 2), []).append(n) for n in L]; L = []
            for t, g in sorted(by.items()):
                g.sort(key=lambda n: -n['midi']); two = len(players(C, r['part'], t)) > 1; L += [g[(r['chair'] - 1) % len(g)]] if two or r['part'] in CHOIR else g[:2] if len(g) > 1 and g[0]['midi'] - g[1]['midi'] in range(3, 10) else g[:1]
        o += [(r, n) for n in L]
    return sorted(o, key=lambda q: q[1]['t'])
def draw(P, C, path):
    from PIL import Image, ImageDraw, ImageFont
    f = lambda s: ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', s); COL = dict(egtr='#c0392b', bassgtr='#8e44ad', nylon='#d68910', drumkit='#566573', violin='#b9770e', viola='#a04000', cello='#784212', dbass='#4a235a', piano='#1c2833', organ='#7d6608', glock='#2e86c1', chimes='#1a5276', sleigh='#c39bd3', timpani='#117a65', bassdrum='#0e6251', cymbals='#d4ac0d', voice='#27ae60')
    ch = C['characters']; W_, row, x0 = 1900, 30, 190; H = 60 + row * len(ch) + 30; X = lambda t: x0 + t / P['duration'] * (W_ - x0 - 20); im = Image.new('RGB', (W_, H + 1000), 'white'); g = ImageDraw.Draw(im)
    for s in P['sections']: g.line((X(s['t0']), 30, X(s['t0']), H - 20), fill='#aaa'); g.text((X(s['t0']) + 4, 10), s['name'], font=f(16), fill='#333')
    for i, c in enumerate(ch):
        y = 40 + i * row; g.text((8, y + 4), f"{c['label']} ({c['kind']})", font=f(15), fill='#111'); g.line((x0, y + row - 2, W_ - 20, y + row - 2), fill='#eee')
        for q in C['changes']:
            if q['char'] == c['name']: g.rectangle((X(q['t0']), y + 9, max(X(q['t1']), X(q['t0']) + 2), y + 17), fill='#f5b7b1')
        for r in roles(C, c['name']):
            hi = r.get('hand') == 'R'; g.rectangle((X(r['t0']), y + (14 if hi else 3), max(X(r['t1']), X(r['t0']) + 3), y + row - 6), fill=COL[r['instrument']])
            for a, b in r['spans']: g.line((X(a), y + row - 5, max(X(b), X(a) + 2), y + row - 5), fill='#111', width=3)
            for n in P['parts'][r['part']]:
                if r['t0'] - .06 <= n['t'] <= r['t1'] + .06: g.line((X(n['t']), y + row - 9, X(n['t']), y + row - 6), fill='white')
            g.text((X(r['t0']) + 3, y + 4), r['part'], font=f(13), fill='white')
    ox, oy, k = W_ / 2, H + 960, 82; XY = lambda p: (ox + p[0] * k, oy - (p[1] + 4.6) * k); g.text((20, H + 10), 'The stage from above (audience below). Grey: fixed instruments', font=f(20), fill='#111'); SIZE = dict(piano=1.15, organ=.95, drumkit=1.0, timpani=.75, glock=.55, chimes=.6, bassdrum=.6, cymbals=.45, sleigh=.2)
    for s in C['stations'].values():
        if s['fixed']: d = SIZE[s['instrument']]; p = [s['pos'][i] + s['face'][i] * (.35 + d * .6) for i in (0, 1)]; x, y = XY(p); g.ellipse((x - d * k * .6, y - d * k * .6, x + d * k * .6, y + d * k * .6), fill='#dfe3e6', outline='#99a'); 
    for c in ch:
        x, y = XY(c['home']['pos']); u = c['home']['face']; r = .24 * k; g.ellipse((x - r, y - r, x + r, y + r), fill=COL.get(c['instruments'][0], '#c0392b')); g.line((x, y, x + u[0] * r * 1.6, y - u[1] * r * 1.6), fill='#111', width=3); t = c['label'] + ': ' + ', '.join(c['parts']); g.text((x - g.textlength(t, f(12)) / 2, y + r + 1), t, font=f(12), fill='#111')
    im.save(path)
def main():
    P = load_perf(); C = gather(make(P)); write(OUT / PLAN, json.dumps(C, indent=1)); draw(P, C, OUT / 'cast.png'); multi = {c['char'] for c in C['changes']}
    print(f"cast.json: {len(C['characters'])} characters, {len(C['changes'])} changes of instrument by {len(multi)} of them, {sum(len(c['instruments']) > 1 for c in C['characters'])} play more than one"); [print('  only', i) for i in C['info']]; print('problems:', *(C['problems'] or ['none']), sep='\n  ')
    if '--show' in sys.argv:
        for c in C['characters']: print(f"{c['label']:12}{c['kind']:10}{c['seat']:12}", '  '.join(f"{r['part']}{'/' + str(r['chair']) if r['of'] > 1 else ''} {r['t0']:.0f}-{r['t1']:.0f}" for r in roles(C, c['name'])))
        for c in C['changes']: print(f"  {c['t0']:6.1f}-{c['t1']:.1f}  {c['char']}: {c['from']} -> {c['to']}, next note {c['next_note']:.1f}, walk {c['walk']} m")
if __name__ == '__main__': main()
