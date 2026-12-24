"""shots.py - the editor: perf.json + audio.npz + cast.json -> build/xmas-anim/shots.json (what the cameras film, what the overlay shows).
    shots.py            make shots.json and print the list with the reasons;  --quiet, --check (only test the shots.json that is there), --audit (what each score panel plays and how its phrase ends)
No times are written here. The editor weighs, for every stretch between two strong beats, who is worth looking at (the tune, first entries, solos, runs, fills, rolls, sheer exposure), and searches for the best sequence:
cuts on bar lines, 2-7 s by loudness and place in the phrase, variety of people and of framings, everybody seen, nobody shown who rests or changes instruments.
By hand: shots_override.json beside this file, a list of {"section": "joy", "bar": 4, "bars": 2, "kind": "portrait", "char": "rudolph"} (or "group": "choir", or "cam"), bars counted from 0 in the section; the rest is edited round it.
The fields are described in DESIGN.md, CHANGES 3 and "Notes: director.py ..."."""
import sys, json, math, hashlib, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract import OUT, load as load_perf, write
import cast as K

FPS = 30; HERE = Path(__file__).resolve().parent; OVER = HERE / 'shots_override.json'; FILE = OUT / 'shots.json'
# ---- taste, all in one place
MIN, MAX, LAST = 1.9, 7.4, 10.          # s; the last shot may be longer
PRIOR = dict(lead=1.12, nylon=1.12, solo_cello=1.05, rhythm=.90, high=.78, mid=.62, bass=.55, drums=.72, violin1=.70, violin2=.52, viola=.55, cello=.52, dbass=.48, piano=.60, organ=.54, glock=.58, chimes=.55, sleigh=.42, timpani=.66, bassdrum=.40, cymbal=.62, choir_s=.55, choir_a=.50, choir_t=.50, choir_b=.50)
FAMILY = dict(rhythm='gtr', lead='gtr', mid='gtr', high='gtr', nylon='gtr', bass='band', drums='band', piano='keys', organ='keys', glock='bells', chimes='bells', sleigh='perc', timpani='perc', bassdrum='perc', cymbal='perc', **{p: 'str' for p in ('violin1', 'violin2', 'viola', 'cello', 'dbass', 'solo_cello')}, **{f'choir_{v}': 'voice' for v in 'satb'})
SPARSE = ('chimes', 'timpani', 'bassdrum', 'cymbal')       # a few strokes: film the stroke, not the wait
CHOIR = ('choir_s', 'choir_a', 'choir_t', 'choir_b')
GROUPS = {                # name: (parts, label, weight)
    'violins': (('violin1', 'violin2'), 'Violins', .74), 'strings': (('violin1', 'violin2', 'viola'), 'Strings', .74), 'low_strings': (('solo_cello', 'cello', 'dbass'), 'Cellos and double basses', .66), 'choir': (CHOIR, 'Choir', .84),
    'front': (('lead', 'rhythm'), 'Guitars', .92), 'guitars': (('lead', 'high', 'mid', 'rhythm'), 'Guitars', .86), 'engine': (('drums', 'bass'), 'Drums and bass', .74), 'bells': (('glock', 'chimes', 'timpani'), 'Bells and timpani', .66), 'percussion': (('sleigh', 'bassdrum', 'cymbal'), 'Percussion', .50)}
SAYS = dict(rhythm='rhythm guitar', lead='lead guitar', mid='electric guitar', high='electric guitar', nylon='classical guitar', bass='bass guitar', solo_cello='solo cello', dbass='double bass', glock='glockenspiel', chimes='tubular bells', sleigh='sleigh bells', bassdrum='bass drum', cymbal='cymbal', violin1='violin', violin2='violin', choir_s='soprano', choir_a='alto', choir_t='tenor', choir_b='bass')
SHARE = dict(rudolph=.16, mrs_claus=.16, santa=.10)       # of the film; the others .035
CLOSE = ('portrait', 'left_hand', 'right_hand', 'instrument')


class Music:
    """the score as the editor asks about it"""
    def __init__(s, P, C, A):
        s.P, s.C, s.A = P, C, A; s.dur = P['duration']; s.end = math.ceil(s.dur * FPS - 1e-6) / FPS; s.N = P['parts']; s.T = {p: np.array([n['t'] for n in L]) for p, L in s.N.items()}; s.E = {p: np.array([max(n['end'], n['t'] + .1) for n in L]) for p, L in s.N.items()}
        s.loud = A['loud_slow']; s.names = [c['name'] for c in C['characters']]; s.label = {c['name']: c['label'] for c in C['characters']}; s.roles = {n: K.roles(C, n) for n in s.names}; s.changes = {n: [(c['t0'], c['t1']) for c in C['changes'] if c['char'] == n] for n in s.names}
        s.entries = []       # (time, part, seconds of rest before it, first ever)
        for p, t in s.T.items():
            q = [(t[0], t[0] + 1e-3, True)] + [(b, b - max(s.E[p][:i + 1]), False) for i, b in enumerate(t[1:], 0) if b - max(s.E[p][:i + 1]) > 3.5]; s.entries += [(float(a), p, float(r), f) for a, r, f in q if p not in SPARSE or f]
        s.big = [(p['t0'], sum(1 for t, q, r, f in s.entries if abs(t - p['t0']) < 1.1)) for p in P['phrases']]       # phrase starts, and how many parts come in there
        s.at = lambda t, L: next((x for x in reversed(L) if x['t0'] <= t + 1e-3), L[0])
        s.last = max(float(t.max()) for t in s.T.values()); s._m = {}
    def notes(s, p, a, b): i, j = np.searchsorted(s.T[p], (a - .03, b - .03)); return s.N[p][i:j]
    def cover(s, p, a, b):
        """share of a..b in which the part sounds or has just sounded"""
        g = np.arange(a, b, .1) + .05; i = np.searchsorted(s.T[p], g, 'right') - 1; ok = np.zeros(len(g), bool)
        for d in range(6): k = i - d; ok |= (k >= 0) & (s.E[p][np.maximum(k, 0)] + .35 > g)
        return float(ok.mean())
    def loudness(s, a, b): i, j = int(a * FPS), max(int(b * FPS), int(a * FPS) + 1); return float(s.loud[i:j].mean())
    def families(s, a, b): return {FAMILY[p] for p in s.N if s.cover(p, a, b) > .4}
    def part(s, p, a, b):
        """-> how much this part deserves the picture during a..b, and why"""
        k = (p, a, b)
        if k in s._m: return s._m[k]
        n = s.notes(p, a, b); why = []; cov = s.cover(p, a, b); g = 0.
        if p in SPARSE:
            hit = [x for x in n if a + .1 <= x['t'] <= b - .5 or x.get('end', 0) - x['t'] > 1 or x['t'] <= a + .2 and b - a < 4.5]; roll = p == 'cymbal' or any(x.get('roll') for x in n)
            if hit: g = PRIOR[p] * (1.15 if roll and cov > .5 else min(1., .55 + .12 * len(hit)) if b - a < 4.8 else .45); why.append(('roll building up' if b - a > 1 and roll else f'{len(hit)} strokes' if len(hit) > 1 else 'the stroke'))
        elif cov > .62 and n: g = PRIOR[p] * (.55 + .45 * cov)
        if not g: s._m[k] = 0., []; return 0., []
        fam = len(s.families(a, b)); ex = {1: 1.45, 2: 1.28, 3: 1.12}.get(fam, 1.); g *= ex
        if fam <= 2: why.append('nearly alone')
        for t, q, rest, first in s.entries:
            if q == p and a - .9 <= t <= a + min(1.6, .5 * (b - a)): g += (.42 if first else .22) * min(1, rest / 8 + .5 * first); why.insert(0, 'first entry' if first else f'back after {rest:.0f} s')
        rate = len({round(x['t'], 1) for x in n}) / (b - a)
        if p in ('lead', 'high', 'nylon', 'solo_cello', 'glock', 'violin1', 'piano') and rate > 4.6: g += .10; why.append(f'fast, {rate:.0f} notes a second')
        if p in ('lead', 'high', 'nylon', 'solo_cello'): why.append('the tune')
        if p == 'drums':
            tom = sum(x['what'].startswith(('tom', 'floor')) for x in n); toms = [x['t'] for x in n if x['what'].startswith(('tom', 'floor'))]
            if tom >= 4 and tom / (b - a) > .9: g += .30 * min(1, tom / 8); why.insert(0, f'drum fill ({tom} tom strokes)')
            kick = [x['t'] for x in n if x['what'] == 'kick'];
            if len(kick) / (b - a) > 5: g += .10; why.append('double kicks')
        if p == 'rhythm' and n: pm = sum(bool(x.get('pm')) for x in n) / len(n); why.append('palm-muted riff' if pm > .5 else 'power chords')
        if p.startswith('choir') and any(x['end'] - x['t'] > 3 for x in n): g += .06; why.append('long held vowel')
        s._m[k] = g, why; return g, why
    def doing(s, name, a, b):
        """the parts this person really plays during a..b (none if changing instruments), best first: [(value, part, why)]"""
        if any(x < b - .05 and y > a + .05 for x, y in s.changes[name]): return []
        o = []
        for r in s.roles[name]:
            if r['t0'] <= a + 1.0 and r['t1'] >= b - .8 and min(r['t1'], b) - max(r['t0'], a) > .7 * (b - a): v, w = s.part(r['part'], a, b); o += [(v, r['part'], w, r)] if v else []
        return sorted(o, key=lambda q: -q[0])


TITLES = False       # the owner, 2026-12-23 20:03: no big names of the tunes over the picture

def kinds(M, name, role, a, b, why):
    """framings for one player: [(kind, bonus, reason)]"""
    p, k = role['part'], role['instrument']; n = M.notes(p, a, b); d = b - a; rate = len({round(x['t'], 1) for x in n}) / d
    if k in ('egtr', 'bassgtr', 'nylon'):
        f = [x['fret'] for x in n if x['fret']]; span = max(f) - min(f) if f else 0; move = sum(abs(y - x) for x, y in zip(f, f[1:])) / d if f else 0; pm = sum(bool(x.get('pm')) for x in n) / max(1, len(n)); art = sum(any(x.get(q) for q in ('slide', 'tap', 'vib', 'from')) for x in n) / max(1, len(n)); high = max(f, default=0)
        return [('portrait', .16, ''), ('instrument', .10, 'both hands'), ('left_hand', -.10 + min(.26, move * .02) + .12 * art + .10 * (high >= 12) + (.10 if k == 'nylon' else 0), f'frets {min(f)}-{max(f)}' if span else ''), ('right_hand', -.14 + .22 * pm + min(.16, rate * .018) + (.12 if k == 'nylon' else 0), f'{pm:.0%} palm-muted' if pm > .5 else 'plucking' if k == 'nylon' else 'picking')]
    if k in ('violin', 'viola', 'cello', 'dbass'):
        sh = sum(x.get('art') in ('short', 'trem') for x in n) / max(1, len(n)); return [('portrait', .16, ''), ('instrument', .10, 'bow and fingers'), ('left_hand', -.10 + .02 * rate + (.12 if k == 'cello' and rate < 2.5 else 0), 'fingers on the strings'), ('right_hand', -.12 + .16 * sh + (.08 if rate < 1.8 else 0), 'short bows' if sh > .5 else 'long bows')]
    if k in ('piano', 'organ'): return [('instrument', .18, 'hands on the keys'), ('portrait', .08, ''), ('right_hand', -.05 + .02 * rate, 'right hand')]
    if k == 'drumkit': return [('instrument', .16 + (.10 if any('fill' in w for w in why) else 0), 'the whole kit'), ('portrait', .08, ''), ('right_hand', -.06, 'sticks')]
    if k == 'voice': return [('portrait', .04, 'singing')]
    return [('instrument', .10, ''), ('portrait', .09, '')]


def candidates(M, a, b, first_of=None):
    """everything that could be filmed from a to b: (value per second, shot)"""
    sec = M.at(a, M.P['sections']); o = []; L = M.loudness(a, b); mid = (a + b) / 2
    def add(v, why, **q): o.append((v, dict(dict(section=sec['name'], wide=False, char=None, group=None, instrument=None, parts=[], label=None, panel='bottom', cam=None), **q, why=why)))
    for n in M.names:
        D = M.doing(n, a, b)
        if not D: continue
        v, p, why, r = D[0]; ps = [q[1] for q in D]; says = 'sleigh bells and bass drum' if set(ps) == {'sleigh', 'bassdrum'} else SAYS.get(p, p)
        if r.get('leaves_early') and r['t1'] < b: continue
        second = -.05 * (r['chair'] > 1)
        for k, bonus, w in kinds(M, n, r, a, b, why): add(v + bonus + second, ', '.join([SAYS.get(p, p) + ': ' + ', '.join(why[:3]) if why else SAYS.get(p, p)] + ([w] if w else [])), kind=k, char=n, instrument=r['instrument'], parts=ps, label=says[0].upper() + says[1:])
    for g, (parts, label, w) in GROUPS.items():
        V = {}; who = []
        for n in M.names:
            for v, p, why, r in M.doing(n, a, b):
                if p in parts: V[p] = max(V.get(p, (0, []))[0], v), why; who.append(n); break
        if len(set(who)) < (2 if g != 'guitars' else 4) or len(V) < (2 if g in ('front', 'engine', 'bells', 'percussion') else 1) or g == 'choir' and len(V) < 4: continue
        if g in ('bells', 'percussion'): label = (lambda w: w[0].upper() + w[1:])(' and '.join(SAYS.get(p, p) for p in sorted(V, key=lambda p: -V[p][0])[:2]))
        rel = np.mean([v / PRIOR[p] for p, (v, _) in V.items()]); new = {t for t, q, r, f in M.entries if q in parts and a - .9 <= t <= a + 1.6}; order = sorted(V, key=lambda p: -V[p][0]) if g != 'choir' else list(parts)
        add(w * rel + .06 * (g == 'choir') + .12 * bool(new) + (.30 if g in ('front', 'engine', 'guitars') and any(abs(t - a) < 1.1 and k >= 4 for t, k in M.big) else 0), f"{label.lower() if g not in ('front', 'guitars') else 'the two guitars' if g == 'front' else 'all four guitars'} together" + (', coming in' if new else ''), kind='section', group=g, parts=order, label=label, who=sorted(set(who), key=M.names.index))
    # Santa: he matters before something begins, when it stops, and at a change of tempo
    ahead = [(t, k) for t, k in M.big if b - .15 <= t <= b + .15]; here = [(t, k) for t, k in M.big if abs(t - a) < .15]; v, w = .60 + .18 * L, 'keeping time'
    if ahead and ahead[0][1] >= 3 and b - a < 4.5: v, w = v + .40, f'the upbeat: {ahead[0][1]} parts come in at the next bar'
    elif ahead: v, w = v + .12, 'leading into the next phrase'
    elif b - a < 5 and here and here[0][1] >= 2: v, w = v + .12, f'bringing in {here[0][1]} parts'
    add(v, w, kind='conductor', char='santa', instrument='baton', panel='none', label=None); add(v - .06, w + ', over his shoulder', kind='conductor', cam='shoulder', char='santa', instrument='baton', panel='none', label=None)
    # everybody
    fam = len(M.families(a, b)); st = abs(a - sec['t0']) < .1; ph = any(abs(a - t) < .1 for t, k in M.big if k >= 2); v = .52 + .055 * fam + (.55 if st else .22 if ph else 0); w = f"the start of {sec['title']}" if st else f'everybody in ({fam} families)' if fam >= 5 else 'the scene'
    for k, c, e in (('wide', 'front', 0.), ('wide', 'side', -.01), ('crane', 'sweep', .02 if L > .6 else -.05), ('wide', 'behind', .03 if fam >= 4 and not st else -.12)): add(v + e, w + {'behind': ', from behind the choir', 'sweep': ', flying over'}.get(c, ''), kind=k, cam=c, wide=True, panel='none')
    return o


def wanted(M, t):
    """how long a shot should be at t: long when quiet, short when loud, shorter towards the end of a phrase"""
    L = M.loudness(max(0, t - .2), t + 2.5); ph = M.at(t, M.P['phrases']); u = (t - ph['t0']) / max(1, ph['t1'] - ph['t0']); return (6.5 - 4.2 * L) * (1.12 - .27 * u)


def grid(M):
    """where cuts may fall: (time on a frame, cost)"""
    g = {}; ph = [p['t0'] for p in M.P['phrases']]
    for b in M.P['beats']:
        sec = next(s for s in M.P['sections'] if s['name'] == b['section']) if isinstance(b['section'], str) else M.P['sections'][b['section']]; n = sec['beats']; k = b.get('beat', 0); base = min(q.get('beat', 0) for q in M.P['beats'][:8]); k -= base
        cost = (.22 if n / sec['bpm'] * 60 < 1.5 and b['bar'] % 2 else 0.) if b['down'] else .30 if n == 4 and k == 2 else .5 if n == 2 and k == 1 else None
        if cost is not None and b['t'] < M.last + .05: g[round(b['t'] * FPS)] = cost - (.25 if any(abs(b['t'] - t) < .05 for t in ph) else 0)
    g[0] = 0.; g[round(M.end * FPS)] = 0.; return sorted((f / FPS, c) for f, c in g.items())


def forced(M):
    if not OVER.exists(): return []
    o = []
    for q in json.loads(OVER.read_text()):
        s = next((x for x in M.P['sections'] if x['name'] == q['section']), None)
        if not s: print('shots_override.json: no section', q['section']); continue
        bar = (s['t1'] - s['t0']) / s['bars']; a, b = (round((s['t0'] + bar * x) * FPS) / FPS for x in (q['bar'], q['bar'] + q['bars'])); o.append((a, min(b, M.end), {k: v for k, v in q.items() if k not in ('section', 'bar', 'bars')}))
    return sorted(o, key=lambda x: x[0])


def edit(M, beams=70, width=26, need=None, say=print):
    """beam search over cuts and pictures"""
    need = need or {}; G = grid(M); F = forced(M); extra = {t: 0. for a, b, _ in F for t in (a, b)}; G = sorted({**dict(G), **extra}.items()); T = [t for t, _ in G]; cost = dict(G); S0 = {round(s['t0'] * FPS) / FPS: s for s in M.P['sections']}; tunes = {t for t, s in S0.items() if s['tune']}; memo = {}
    def segs(a, b):
        if (a, b) not in memo:
            c = candidates(M, a, b); f = next((q for x, y, q in F if (x, y) == (a, b)), None)
            if f: c = [(v + 9, s) for v, s in c if all(s.get(k) == w for k, w in f.items())] or [(9., dict(c[-1][1], **f, why='by hand'))]
            if a in tunes or a == 0:       # a title: the picture must leave room for it; wide, a crane, or a calm portrait
                c = [(v if s['wide'] else v - .35 if s['kind'] in ('portrait', 'instrument', 'section') else v - 9, s) for v, s in c]
            if a in S0 and not S0[a]['tune']: c = [(v - .4 * s['wide'], s) for v, s in c]       # the returns follow each other quickly
            if b == T[-1]: c = [(v + 3, dict(s, why='the last chord dies away, the camera rises')) for v, s in c if s['cam'] == 'sweep']
            if a == 0: c = [(v + 3, dict(s, cam='open', why='the opening: down from the northern lights to the stage')) for v, s in c if s['cam'] == 'sweep']
            who = lambda s: [s['char']] if s['char'] else s.get('who', [])
            long = lambda v, s: v - .16 * max(0., b - a - (3.2 if s['char'] and s['char'] not in SHARE and 'the tune' not in s['why'] else 4.6 if not s['wide'] else 5.)) ** 1.3       # an accompanist is no picture for six seconds
            c = [(long(v, s) + (.6 if any(n in need for n in who(s)) else 0), s) for v, s in c]
            # the best of each person and group, so that the search has something to choose from
            c.sort(key=lambda q: -q[0]); seen = {}; keep = []
            for v, s in c:
                k = (s['char'], s['group'], s['wide']); seen[k] = seen.get(k, 0) + 1
                if seen[k] <= 3 and v > c[0][0] - .75: keep.append((v - (.6 if any(n in need for n in who(s)) else 0), s))
            memo[a, b] = keep[:width]
        return memo[a, b]
    state = {T[0]: [(0., (), None)]}; count = 0
    for i, a in enumerate(T[:-1]):
        B = sorted(state.pop(a, []), key=lambda q: -q[0]); lasts = {}; keep = []
        for q in B:       # a varied beam: at most a few with the same last two pictures
            k = tuple((s['char'], s['group'], s['kind']) for _, _, s in q[1][-2:])
            if lasts.get(k, 0) < 3: lasts[k] = lasts.get(k, 0) + 1; keep.append(q)
            if len(keep) >= beams: break
        for b in T[i + 1:]:
            d = b - a; last = b == T[-1]
            if d > (LAST if last else MAX) + 1e-6: break
            if d < MIN - .02 or last and (a < M.last - 1.2 and not any(x == a for x, _, _ in F)) or any(x < b - 1e-3 and y > a + 1e-3 and (x, y) != (a, b) for x, y, _ in F): continue
            w = wanted(M, a); base = -(.9 * math.log(d / w) ** 2 * d + .12 if not last else 0.) - cost[b]
            if any(a + 1e-3 < t < b - 1e-3 for t in S0): continue
            C = segs(a, b)
            for sc, H, _ in keep:
                for v, s in C:
                    g = v * d + base; count += 1; who = s['char'] or s['group'] or 'all'; el = 0.
                    for j in range(len(H) - 1, -1, -1):
                        x, y, q = H[j]; ago = len(H) - 1 - j; qw = q['char'] or q['group'] or 'all'; since = a - y
                        if s['wide'] and q['wide']: g -= 2.6 * max(0., 1 - since / 20) + 4 * (ago == 0)
                        elif s['wide'] or q['wide']: pass
                        elif qw == who: g -= (1.3 if ago == 0 else 1.0) * max(0., 1 - since / (11 if who in SHARE or 'the tune' in s['why'] else 30)) * (1 if q['kind'] != s['kind'] else 1.7) + (3. if ago == 0 and (q['kind'] == s['kind'] or who == 'santa') else 0) + (2.5 if ago == 1 and qw == (H[-1][2]['char'] or H[-1][2]['group'] or 'all') else 0)
                        elif since < 9 and (q.get('who') and s['char'] in q['who'] or s.get('who') and q['char'] in s['who'] or q['group'] and s['group'] and set(q['who']) & set(s['who'])): g -= .55
                        if ago < 2 and s['parts'] and s['parts'][:1] == q['parts'][:1] and qw != who: g -= .9       # the same line of the score again
                        if ago < 3 and s['kind'] == q['kind'] and not s['wide']: g -= (.45, .25, .12)[ago]
                        if ago == 0 and {s['kind'], q['kind']} <= {'left_hand', 'right_hand', 'instrument'}: g -= .5
                        if q.get('cam') == s.get('cam') and s.get('cam') and s['wide']: g -= .5
                        if qw == who and q['kind'] == s['kind']: g -= .30 if who != 'santa' else 1.3 * (q['cam'] == s['cam']) - .3 * (q['cam'] != s['cam'])       # Santa from the front, then over his shoulder
                        if q['char'] and q['char'] == s['char'] or q['group'] and q['group'] == s['group']: el += y - x
                    if need:
                        W = [s['char']] if s['char'] else s.get('who', ()); new = [n for n in W if n in need]
                        if new: old = {n for _, _, q in H for n in ([q['char']] if q['char'] else q.get('who', ()))}; g += 3. * sum(need[n] for n in new if n not in old) / len(W) ** .5
                    share = SHARE.get(who, .10 if s['group'] == 'choir' else .045) * M.end
                    if not s['wide'] and el + d > share: g -= .8 * (el + d - max(el, share))
                    state.setdefault(b, []).append((sc + g, H + ((a, b, s),), None))
        for b in list(state):
            if len(state[b]) > beams * 40: state[b] = sorted(state[b], key=lambda q: -q[0])[:beams * 12]
    best = max(state[T[-1]], key=lambda q: q[0]); say(f'edit: {count} pictures weighed, score {best[0]:.1f}, {len(best[1])} shots'); return best


def seen(M, H):
    o = {n: [] for n in M.names}
    for i, (a, b, s) in enumerate(H):
        for n in ([s['char']] if s['char'] else s.get('who', [])): o[n].append(i)
    return o


SPLIT = [(162.325, 164.468, dict(char='blitzen', who=['blitzen'], instrument='drumkit', kind='portrait', group=None, parts=[], label=None, panel='none', cam=None, wide=False, why='drums: both arms up while the last great hit rings'))]
def split(S):
    """OWNER, 2026-12-23 21:49: flourishes on hits that ring out must be seen. A shot of its own for the drummer at the start of the shot that holds this time; no other cut moves"""
    for a, b, q in SPLIT:
        a, b = round(a * FPS) / FPS, round(b * FPS) / FPS; i = next((i for i, s in enumerate(S) if abs(s['t0'] - a) < .05 and s['t1'] - b > 1.9), None)
        if i is not None: s = S[i]; S[i:i + 1] = [dict(s, t1=round(b, 6), rings=True, **q), dict(s, t0=round(b, 6), title=None, rings=True)]
    return [dict(s, id=i) for i, s in enumerate(S)]


# ---- a score that is shown plays at least one note and finishes its phrase (the owner, 2026-12-24)
CLEAR, HEARD, UPBEAT = .3, .7, .8       # s: the panel is fully there; a long last note has been heard; the next phrase's upbeat may already begin
def phrase(M, s, nxt=None):
    """(ok, notes struck while the panel is clear, what ends or what is wrong) for a shot with a panel; its first part, the tune of the picture, decides"""
    a, c = s['t0'], s['t1']; p = s['parts'][0]; L = M.N[p]; T = np.array(sorted({round(float(t), 2) for t in M.T[p]})); T = T[np.r_[True, np.diff(T) > .04]]; D = np.r_[np.diff(T), 99.]; end = lambda t: max(n['end'] for n in L if abs(n['t'] - t) < .05)
    med = lambda i: float(np.median(D[max(0, i - 4):i])) if i else 9.; goal = [D[i] >= .9 and D[i] >= 1.45 * med(i) for i in range(len(T))]       # goal: the long note a phrase runs to
    struck = [i for i, t in enumerate(T) if a + CLEAR <= t <= c - .1]; k = len(struck); inside = [i for i, t in enumerate(T) if a - .05 <= t < c - .05]; after = next((i for i, t in enumerate(T) if t >= c - .05), None)
    if nxt and nxt['parts'] == s['parts'] and nxt['panel'] == s['panel']: return k > 0, k, 'goes on in the next shot' if k else 'no note is struck'
    if not k: return False, 0, 'no note is struck'
    if p == 'cymbal' and any(a <= n['t'] < c and n['end'] > c + .5 for n in L): return False, k, 'the swell does not arrive'
    if D[inside[-1]] >= 1.45 * max(.5, med(inside[-1])) and T[inside[-1]] <= c - HEARD: return True, k, f'last note {T[inside[-1]]:.2f}, heard for {c - T[inside[-1]]:.1f} s'
    bar = next((b['t'] for b in M.P['beats'] if b['down'] and b['t'] > c + .1), M.end) - c
    if any(c - .05 <= t < c + bar and d > 1.9 for t, d in zip(T, D)) and D[inside[-1]] < 1.9: return False, k, 'its last bar is left out'
    if after is not None and T[after] <= c + .05 and goal[after]: return False, k, f'the last note comes at the cut ({T[after]:.2f})'
    for i in reversed(inside):
        if goal[i] and T[i] <= c - HEARD:
            if c - T[i + 1] <= UPBEAT: return (True, k, f'last note {T[i]:.2f}, then the upbeat of the next phrase') if i in struck else (False, k, 'only an upbeat is struck')
            break
    if (after is None or T[after] > c + .5) and end(T[inside[-1]]) < c + .3: return True, k, f'last note {T[inside[-1]]:.2f}, a rest follows'
    B = [b['t'] for b in M.P['beats'] if b['down']]; j = min(range(len(B)), key=lambda j: abs(B[j] - c))
    if abs(B[j] - c) > .05: return False, k, 'breaks off within a bar'
    if p in ('drums', 'sleigh'): return True, k, 'whole bars of the pattern'
    def figure(i, n): return [t - B[i] for t in T if B[i] - .04 <= t < B[i + n] - .04] if 0 <= i and i + n < len(B) else []
    def like(x, y): return bool(x and y) and min(sum(any(abs(t - u) < .06 for u in v) for t in w) / len(w) for w, v in ((x, y), (y, x))) >= .7
    if any(like(figure(j - n, n), figure(j, n)) or like(figure(j - n, n), figure(j - 2 * n, n)) for n in (1, 2, 4)): return True, k, 'whole bars of the figure'
    return False, k, 'leaves before the phrase ends'


MOVED = [       # cuts that fell into a phrase: (old, new), s
    (24., 23.25), (36., 36.75), (68.6, 69.61), (70.633, 71.66), (87., 88.02), (122.167, 123.234), (138.233, 138.948), (155.367, 157.519), (158.233, 160.279)]
SWAPPED = [66.533]       # the shot that begins here changes places with the next: the bells' next stroke (70.64) then falls into the middle of theirs
JOINED = [(66.533, 71.66, ['glock', 'chimes'], 'Glockenspiel and tubular bells')]       # one panel goes on over these shots: the glockenspiel plays to its last note (70.30) and the bell answers
def settle(M, S):
    """OWNER, 2026-12-24: the few cuts above move to where the phrase is over; a panel that still doesn't play and finish is not shown. Nothing else changes"""
    if any(abs(s['t0'] - a) < .02 for s in S for a, b in MOVED):
        for t in SWAPPED:
            i = next((i for i, s in enumerate(S) if abs(s['t0'] - t) < .02), None)
            if i is not None: x, y = S[i], S[i + 1]; S[i:i + 2] = [dict(y, t0=x['t0'], t1=x['t1']), dict(x, t0=y['t0'], t1=y['t1'])]
        at = {round(a * FPS): round(round(b * FPS - 1e-6) / FPS, 6) for a, b in MOVED}; S = [dict(s, **{k: at.get(round(s[k] * FPS), s[k]) for k in ('t0', 't1')}) for s in S]
    S = [dict(s, **next((dict(parts=p, label=w) for a, b, p, w in JOINED if a - .02 <= s['t0'] and s['t1'] <= b + .02), {}), id=i) for i, s in enumerate(S)]; off = [i for i, s in enumerate(S) if s['parts'] and not phrase(M, s, S[i + 1] if i + 1 < len(S) else None)[0]]
    return [dict(s, parts=[], label=None, panel='none') if i in off else s for i, s in enumerate(S)]


def audit(M, S):
    for i, s in enumerate(S):
        if s['parts']: ok, k, w = phrase(M, s, S[i + 1] if i + 1 < len(S) else None); print(f"{s['id']:3d} {s['t0']:7.2f}-{s['t1']:7.2f} {s['parts'][0]:11s} {k:3d} struck  {'ok ' if ok else 'NO '} {w}")
        elif s['who'] and s['char'] != 'santa': print(f"{s['id']:3d} {s['t0']:7.2f}-{s['t1']:7.2f} {s['who'][0]:11s} no panel")


def make(P, C, A, say=print):
    M = Music(P, C, A); need = {}
    for go in range(8):       # everybody at least once: raise the price of those who are missing and search again
        _, H, _ = edit(M, need=need, say=say); miss = [n for n, L in seen(M, H).items() if not L]
        if not miss: break
        say('  not seen yet:', ', '.join(M.label[n] for n in miss)); need = {n: need.get(n, 0) + .35 for n in {*need, *miss}}
    o = []
    for i, (a, b, s) in enumerate(H):
        sec = next(x for x in P['sections'] if x['name'] == s['section']); q = dict(id=i, t0=round(a, 6), t1=round(b, 6), **s); q['who'] = s.get('who') or ([s['char']] if s['char'] else []); q['title'] = sec['title'] if TITLES and sec['tune'] and abs(a - sec['t0']) < .05 else None; o.append(q)
    return M, settle(M, split(o))


def check(M, S):
    """the promises of DESIGN.md -> list of complaints"""
    e = []; fr = lambda t: abs(t * FPS - round(t * FPS)) < 1e-3
    if S[0]['t0'] or abs(S[-1]['t1'] - M.end) > 1e-3: e.append('does not run from 0 to the end')
    for x, y in zip(S, S[1:]):
        if abs(x['t1'] - y['t0']) > 1e-6: e.append(f"gap or overlap after shot {x['id']}")
        if x['char'] and x['char'] == y['char'] and x['kind'] == y['kind']: e.append(f"shots {x['id']} and {y['id']} show the same thing")
    for s in S:
        if not (fr(s['t0']) and fr(s['t1'])): e.append(f"shot {s['id']} is not on frames")
        if not MIN - .05 <= s['t1'] - s['t0'] <= (LAST if s is S[-1] else MAX) + .05: e.append(f"shot {s['id']} lasts {s['t1'] - s['t0']:.1f} s")
        if s['wide'] and (s['parts'] or s['panel'] != 'none'): e.append(f"shot {s['id']}: a wide shot with an overlay")
        for n in s['who']:
            if n == 'santa': continue
            if any(a < s['t1'] - .1 and b > s['t0'] + .1 for a, b in M.changes[n]): e.append(f"shot {s['id']}: {n} is changing instruments")
            if not M.doing(n, s['t0'], s['t1']) and not s.get('rings'): e.append(f"shot {s['id']}: {n} is not playing")
        for p in s['parts']:
            if p not in M.N: e.append(f"shot {s['id']}: no part {p}")
            elif not M.notes(p, s['t0'] - .1, s['t1']) and M.cover(p, s['t0'], s['t1']) < .3: e.append(f"shot {s['id']}: {p} is silent")
    for s, n in zip(S, S[1:] + [None]):
        if s['parts']:
            ok, k, w = phrase(M, s, n)
            if not ok: e.append(f"shot {s['id']}: the score of {s['parts'][0]}: {w}")
    miss = [n for n, L in seen(M, [(s['t0'], s['t1'], s) for s in S]).items() if not L]
    if miss: e.append('never featured: ' + ', '.join(miss))
    tunes = [s for s in M.P['sections'] if s['tune']]
    if [q['title'] for q in S if q['title']] != [s['title'] for s in tunes if TITLES]: e.append('titles are wrong')
    return e


def show(M, S):
    now = None; bars = [b for b in M.P['beats'] if b['down']]
    for s in S:
        if s['section'] != now: now = s['section']; q = next(x for x in M.P['sections'] if x['name'] == now); print(f"\n{q['title']} ({now}, {q['bpm']:g} bpm)")
        bar = [b['bar'] for b in bars if b['t'] <= s['t0'] + .03][-1]; print(f"{s['id']:3d} {s['t0']:7.2f} {s['t1'] - s['t0']:4.1f} s bar {bar + 1:3d}  {s['kind']:10s} {' '.join(x for x in (M.label.get(s['char']), s['group'], s['label'] and '"' + s['label'] + '"', s['cam']) if x):40s} [{' '.join(s['parts'])}]  {s['why']}")
    d = np.array([s['t1'] - s['t0'] for s in S]); k = [s['kind'] for s in S]; print(f"\n{len(S)} shots, {d.mean():.1f} s on average ({d.min():.1f}-{d.max():.1f}); " + ', '.join(f'{x} {k.count(x)}' for x in dict.fromkeys(k)))
    t = {}; [t.__setitem__(n, t.get(n, 0) + s['t1'] - s['t0']) for s in S for n in s['who']]; print('featured, s: ' + ', '.join(f'{M.label[n]} {v:.0f}' for n, v in sorted(t.items(), key=lambda q: -q[1])))


def load(): return json.loads(FILE.read_text())
def signature(): return hashlib.sha256(b''.join(f.read_bytes() for f in (OUT / 'perf.json', OUT / 'cast.json', OUT / 'audio.npz', HERE / 'shots.py', OVER) if f.exists())).hexdigest()[:16]
def main():
    P, C, A = load_perf(), K.load(), np.load(OUT / 'audio.npz')
    if '--check' in sys.argv or '--audit' in sys.argv: M, S = Music(P, C, A), load()
    else:
        M, S = make(P, C, A); write(FILE, json.dumps(S, indent=1)); (OUT / 'shots.sig').write_text(signature())
    if '--audit' in sys.argv: audit(M, S)
    elif '--quiet' not in sys.argv: show(M, S)
    e = check(M, S); print('\nSHOTS OK' if not e else '\n' + '\n'.join('! ' + x for x in e)); return 1 if e else 0


if __name__ == '__main__': sys.exit(main())
