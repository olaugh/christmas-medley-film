"""Blinks for everybody.   face() ends with blinks.add(p);  Show calls dress(character) once after loading and cheeks(character, f) for every picture.
A blink is drawn on whole film frames (30 a second), from tables of how far the eye LOOKS shut (0 = as the lids are just then, 1 = shut), so that at least one picture of every whole blink has the eyes shut and at most one, going down or coming up, shows them half shut: half shut is what looked sleepy.
Numbers: k = Kwon et al. 2013, J R Soc Interface 10:20130227 (600 pictures a second: closing 76 ms, shut 58 ms, 97 % open again 299 ms after the start, the last 3 % as long again; about 12 a minute) - b = bloopanimation.com, four blinks (frames closing / shut / opening: regular 2/1/3, fast 2/0/3, long 3/2/4) - u = Tuo Yang, UAL animation notes (2/1/8; brows only in deliberate blinks; blinks come with a change of gaze, thought or head) - o = ours, by eye on renders."""
import numpy as np
from .tracks import RATE, rng
FPS = 30; STEP = RATE // FPS
# kind: (first frame before the first shut one, how far shut in each picture)
KINDS = dict(
    quick=(2, (-.04, .42, 1., 1., .31, .09, -.02, -.03, -.01)),                                # b fast: closing 2, opening 3; for fast music. One shut picture alone flickers (o)
    normal=(3, (-.03, -.05, .42, 1., 1., .36, .16, .07, .01, -.03, -.03, -.01)),              # k closing 76 ms = 2.3 frames, shut 58 ms = 1.7, open again after 9; the lid opens .03-.05 wider before and after (o: squash and stretch, u)
    soft=(4, (-.02, .06, .18, .42, 1., 1., 1., .38, .24, .15, .08, .04, .01)),                # b long 3/2/4, u opening 8 pictures; the slow end as k. Nothing between .45 and 1 in any kind: that looks broken or drunk, and so did a half blink (b eye batting), now gone
    double=(2, (-.04, .42, 1., 1., .40, .28, .42, 1., 1., .36, .16, .06, -.02, -.03, -.01)))  # o: the eye does not open fully in between
SHUT = dict(quick=2, normal=2, soft=3, double=7)                                      # frames from the first shut picture to the end of the last
BUSY, CALM, MIX = dict(quick=.68, normal=.32), dict(soft=.60, normal=.40), dict(normal=.80, quick=.20)      # o
SETTING = dict(mean=(4.7, 7.0),        # o: seconds between two blinks, each person their own mean (k: 12 a minute = 5 s; a little calmer for a film)
    sing=1.15, idle=.92,               # o: longer while singing, shorter while waiting
    least=1.4, most=8.5, dip=5., nod=1.5, cheek=.42, brow=.30, frown=.10, apart=.22, behind=.25, rested=.08)       # o: s, the shortest and the longest time between two; degrees the eyes and the head go down; share of the squint and brow keys; how often one eye is behind the other, and how much of a frame (half a frame already looks like a wink)
SINGERS = ('thistle', 'cocoa', 'maple', 'figgy', 'sorrel', 'wren', 'alder', 'comet')
# the film's cuts and who the shot from there on features (shots.json, 2026-12-24; a copy, so that a new shots.json doesn't bake everybody again): none of them has the eyes shut within 8 pictures of the cut
CUTS = [(float(q[0]), SINGERS if q[1:] == ['choir'] else tuple(q[1:])) for q in (c.split() for c in (
    '0; 6 marzipan; 10.5 marzipan; 15 choir; 21 santa; 23.233 pip; 27 fern; 30 cupid marzipan prancer dasher; 33 juniper; 36.733 santa; 39 comet; 42; 46.1 birch; '
    '50.167 pip juniper tinsel bramble; 53.267 dasher blitzen; 58.367 rudolph; 62.467 choir; 66.533 nutmeg; 69.6 donner; 71.667 rudolph; 74.733 mrs_claus; 78.833; 82.9 rudolph; '
    '88.033 fern; 91.1; 93.233 mrs_claus; 97.533 mrs_claus; 101.8 choir; 106.1 mrs_claus; 110.367 pip juniper tinsel bramble clove; 114.667; 118.933 cupid; 123.233 holly; '
    '125.367 blitzen; 127.533 vixen; 129.667 mrs_claus rudolph; 132.533 bramble; 135.367 dancer; 138.933 rudolph; 141.1 choir; 143.933 bramble; 146.8 pip; 149.667 mrs_claus; '
    '152.533 rudolph; 157.533 blitzen; 160.267 santa; 162.333 blitzen; 164.467 mrs_claus rudolph juniper bramble; 166.6').split(';'))]


# ---------------------------------------------------------------- when
def turns(name, others, n):
    """the frames in which this person may start to have the eyes shut. Everybody is baked alone, but phrases end and heads turn together: so the time is dealt out, in a new order every time round (a fixed order gave every singer a blink each 2.64 s, like a metronome).
    Singers: eight turns of five frames, one person each, only its first two frames: no two have their eyes shut together. The others: five turns of four frames, a quarter of them each"""
    ok = np.zeros(n, bool); sing = name in SINGERS; who = SINGERS if sing else tuple(sorted(o for o in others if o not in SINGERS)); k, w, use = (8, 5, 2) if sing else (5, 4, 4); i = who.index(name) if name in who else 0
    for c in range(n // (k * w) + 1):
        o = rng('blink turns', 'singers' if sing else 'others', c).permutation(max(len(who), k)); a = c * k * w + int(np.nonzero(o == i)[0][0]) % k * w; ok[a:a + use] = True
    return ok


def reasons(p):
    """[(frame the eyes would shut, frames before, after, weight, why)], and what speaks against each frame"""
    n = len(p.T) // STEP; g = rng(p.name, 'blink why'); R = []; no = np.zeros(n)
    for t, a in getattr(p, 'shifts', []):                                  # with the turn: the lids start down just before or with the eyes, which are shut on their way
        if a > 20: R.append((t * FPS + 1.5, 2.5, 3.5, .9 + min(a, 70) / 60, 'turn'))
    for t in getattr(p, 'blinks', []): R.append((t * FPS, 6, 14, 1.1, 'phrase'))
    for (c, who), (_, old) in zip(CUTS[1:], CUTS):
        if p.name in who + old: a = round(c * FPS); no[a - 9:a + 9] = 9.
    for q in p.stints:
        N = sorted((x['t'], max(x['end'], x['t'] + .05), x.get('vel', 80)) for x in q.notes)
        if not N: continue
        t, e, v = np.array(N).T; e = np.maximum.accumulate(e); gap = np.r_[t[1:] - e[:-1], 9.]; loud = np.quantile(v, .8)
        if q.kind != 'voice':
            for i in np.nonzero(gap > .40)[0]: R.append((e[i] * FPS + 4 + 6 * g.random(), 4, 12, 1.0 if gap[i] < 2 else 1.3, 'phrase' if gap[i] < 2 else 'rest'))
        else:
            for i in np.nonzero(gap > .18)[0]: R.append((e[i] * FPS + 3, 3, 9, .8, 'phrase'))
        new = np.r_[True, np.diff(t) > .03]; on = t[new]; rate = np.array([((on > x - .45) & (on < x + .45)).sum() / .9 for x in on]) if len(on) else on
        for x, r, w in zip(on, rate, v[new]):
            a = int(round(x * FPS))
            if r > 5.5: m = slice(max(0, a - 3), a + 4); no[m] = np.maximum(no[m], .9)      # inside a fast run
            if w >= loud and r < 9: m = slice(max(0, a - 2), a + 4); no[m] = np.maximum(no[m], 1.6)      # not on an accent, nor in the frames that lead to it
    return [r for r in R if min(abs(r[0] / FPS - c) for c, who in CUTS if not who) > 1.5 or rng(p.name, 'blink together', round(r[0] / FPS)).random() < .4], no      # at the cuts to the whole orchestra the music changes and everybody turns or stops at once: only some blink at it, else a ripple runs through the picture


def when(p, shut):
    """[(frame, kind, why)]: from one blink to the next, the moment with the best reason not too far from this person's own time. shut: frames in which the eyes are closed or nearly so anyway"""
    n = len(p.T) // STEP; g = rng(p.name, 'blink when'); st = SETTING; names = sorted(c['name'] for c in p.show.C['characters']); ok = turns(p.name, names, n); R, no = reasons(p); S = np.zeros(n); why = np.full(n, 'time', object); f = np.arange(n); no[shut] = 99.
    for a, b0, b1, w, y in R:
        m = slice(max(0, int(a - 2 * b0)), max(0, min(n, int(a + 2 * b1) + 1))); x = f[m] - a; v = w * np.exp(-(x / np.where(x < 0, b0, b1)) ** 2 * (2.5 if y == 'turn' else 1.)); q = v > S[m]; S[m][q] = v[q]; why[m][q] = y
    i = names.index(p.name); mean = st['mean'][0] + (st['mean'][1] - st['mean'][0]) * rng('blink rates').permutation(len(names))[i] / max(1, len(names) - 1)
    play = np.asarray(p.body.play)[::STEP][:n]; A = getattr(p, 'act_face', None); sing = A['w'][::STEP][:n] if A else np.zeros(n); quiet = quietly(p)[::STEP][:n]; fast = np.array([q['bpm'] > 130 for q in p.show.P['sections']])[np.clip(np.searchsorted([q['t0'] for q in p.show.P['sections']], f / FPS, 'right') - 1, 0, None)]
    out = []; last = int(-FPS * mean * g.random()); d0 = lambda t: FPS * mean * (st['sing'] if sing[t] > .5 else 1. if play[t] > .3 else st['idle']) * float(np.clip(np.exp(g.normal(-.04, .36)), .42, 1.7))
    while True:
        d = d0(min(max(last, 0), n - 1)); lo, hi = last + max(st['least'] * FPS, .35 * d), min(last + 1.6 * d, last + st['most'] * FPS); m = np.nonzero(ok & (f >= max(lo, 2)) & (f <= hi))[0]
        if hi >= n - 4: break
        if not len(m): last = int(last + .5 * d); continue
        s = S[m] - no[m] - 1.3 * ((m - last - d) / d) ** 2; k = int(m[np.argmax(s)])
        if s.max() < -5: last = int(last + d); continue
        K = CALM if quiet[k] > .5 and why[k] != 'turn' else BUSY if fast[k] or quiet[k] < .15 and why[k] == 'time' else MIX; y = str(g.choice(list(K), p=np.array(list(K.values())) / sum(K.values())))
        if why[k] in ('rest', 'phrase') and y == 'normal' and g.random() < .14 and no[k:k + 8].max() < 1 and p.name not in SINGERS: y = 'double'
        out.append((k, y, str(why[k]))); last = k + SHUT[y]
    return out


def quietly(p):
    """0..1: soft music where this person is"""
    A = getattr(p, 'act_face', None); q = np.clip(1.25 - 2.2 * np.asarray(p.show.loud), 0, 1); return np.maximum(q, A['quiet'] * A['w']) if A and 'quiet' in A else q


# ---------------------------------------------------------------- how
def drawn(v, ease):
    """set_lids' number -> how far the eye looks shut (cute.py and Character.set_lids bend the scale for drawn eyes); back() is the way back"""
    if not ease: return v
    k, w, f = ease; u = np.clip((v - k) / (f - k), 0, 1); return np.where(v < k, v * w / k, w + (1 - w) * u * u * (3 - 2 * u))
def back(d, ease):
    if not ease: return d
    k, w, f = ease; u = np.linspace(0, 1, 400); return np.where(d < w, d * k / w, np.where(d >= .995, 1., k + (f - k) * np.interp((d - w) / (1 - w), u * u * (3 - 2 * u), u)))


def add(p):
    """the blinks into p.facec (lids L, R, brows, and a tenth column: cheeks), the eyes and the head"""
    F = p.facec; n = len(p.T); nf = n // STEP; st = SETTING; ease = p.char.meta.get('lid_ease'); shut = F[::STEP, 4][:nf] > .5; w = np.convolve(shut, np.ones(15), 'same') > 0; B = p.blinkplan = when(p, w); g = rng(p.name, 'blink how')
    L = np.zeros((nf + 40, 2)); cheek, brow, nod, dip = (np.zeros(nf + 40) for _ in range(4)); still = [(q.a, q.b) for q in p.stints if q.kind in ('violin', 'viola')]; play = np.asarray(p.body.play); A = getattr(p, 'act_face', None)
    for k, y, why in B:
        a, c = KINDS[y]; c = np.array(c); i = k - a; j = np.arange(len(c)); big = dict(quick=.7, normal=1., soft=1., double=1.)[y]
        if i < 0: continue
        both = np.stack([c, c], 1)
        if g.random() < st['apart']: late = np.interp(j - st['behind'], j, c); both[:, int(g.integers(0, 2))] = np.where(c >= 1, 1., np.minimum(late, .45))       # shut together, but one eye comes a little behind
        L[i:i + len(c)] = both; v = np.clip(np.r_[np.zeros(1), c, np.zeros(9)], 0, 1); at = slice(i - 1 if i else 0, None); hold = v.copy()
        for q in range(1, len(v)): hold[q] = max(v[q], hold[q - 1] * .62)                    # cheeks and brows let go more slowly than the lids
        def put(X, x, late): s = max(0, i - 1 + late); x = x[:max(0, len(X) - s)]; X[s:s + len(x)] = np.maximum(X[s:s + len(x)], x)
        put(cheek, big * hold, 0); put(brow, big * np.convolve(hold, (.25, .5, .25), 'same'), 1); put(dip, v, 0)
        if y in ('normal', 'soft') and g.random() < (.55 if y == 'soft' else .35) and (A or play[k * STEP] < .3) and not any(s <= k / FPS <= e for s, e in still): m = 15; put(nod, np.sin(np.pi * np.arange(m) / (m - 1)) ** 2 * (.7 + .5 * g.random()), -2)
    up = lambda x: np.interp(np.arange(n) / STEP, np.arange(len(x)), x); fresh = np.zeros(nf + 40)
    for k, y, why in B: j = np.arange(26); m = slice(k + SHUT[y] - 1, k + SHUT[y] + 25); fresh[m] = np.maximum(fresh[m], np.interp(j, (0, 1, 13, 25), (0, 1, 1, 0)))
    m = F[::STEP, 4][:nf] > .5; fresh[:nf][np.convolve(m, np.ones(31), 'same') > 0] = 0; fresh = up(fresh)[:, None]; F[:, 4:6] -= fresh * np.maximum(F[:, 4:6] - st['rested'], 0) * .8      # after a blink the lids are a little higher for half a second: with a singer's heavy lids it never seemed to end
    for e in (0, 1): b = L[:, e]; q = up(b); m = np.abs(q) > 1e-6; d = drawn(F[m, 4 + e], ease); q = q[m]; F[m, 4 + e] = back(np.where(q > 0, d + (1 - d) * q, d + q), ease)
    c, b = up(cheek), up(brow); F[:, 6] -= np.minimum(st['brow'] * b, F[:, 6]) * .6; F[:, 7] = np.clip(F[:, 7] + st['frown'] * b, 0, 1); p.facec = np.c_[F, st['cheek'] * c]; X = lambda deg: _rx(np.radians(deg)); R = p.P.R
    for e in ('eye.L', 'eye.R'): R[e] = R[e] @ X(-st['dip'] * up(dip))
    if p.char.meta.get('kind') == 'reindeer':                                                # their eyeballs are flattened to the front when shut: turned aside, a white speck comes through the lid. Nobody sees the gaze then
        under = up((L.min(1) >= 1) * 1.) >= 1
        for e in ('eye.L', 'eye.R'): R[e][under] = np.eye(3)
    if nod.any() and 'head' in R: R['head'] = R['head'] @ X(st['nod'] * up(nod)); p.P._w = {}
def _rx(a): c, s, o, i = np.cos(a), np.sin(a), 0 * a, 0 * a + 1; return np.stack([i, o, o, o, c, -s, o, s, c], 1).reshape(-1, 3, 3)


# ---------------------------------------------------------------- on the character
SKIN, ARC, RAMP = .45, .68, (.27, .93)
def dress(char):
    """a better closed eye for the reindeer, without touching their files: the keys that shut it are driven by the lid bones, and only the drivers' formulas change, in memory. As built, the skin round the eye comes forward all the way: a bald white plate up to the brow, twice the size of the eye, with a grey ridge beside the nose. SKIN of that is enough to close the gap (.65 still left a grey smudge between nose and brow for the shut pictures); the line of the lashes becomes the same soft upward ARC the elves have; RAMP: from which part of the lids' way to which. The eyeball draws back in step with the lids: later, and it comes through the half-shut lid as a white fleck above the lashes when the eyes look down (tried). ARC .95 lifts the lashes further but shows a larger round pouch under them (tried)"""
    if char.meta.get('kind') != 'reindeer': return
    a = np.radians(char.meta['lid_close'][0]); shut = f'smoothstep({RAMP[0] * a:.4f}, {RAMP[1] * a:.4f}, abs(r))'
    for o in [char.body] + list(char.extras):
        k = getattr(getattr(o, 'data', None), 'shape_keys', None); q = k.animation_data if k else None
        for b in (k.key_blocks if k and 'lids' in o.name else ()): b.mute = b.mute or b.name.startswith('squint')      # the cheeks rise, the lids don't ride up with them: the line of the lashes has no such key and would sink into the fur
        for f in (q.drivers if q else ()):
            if 'happy' in f.data_path: f.driver.expression = f'{shut} * max({ARC}, smoothstep(0.25, 0.75, max(m, q)))'
            elif 'shut' in f.data_path: f.driver.expression = shut if any(w in o.name for w in ('lids', 'lash', 'eyes')) else f'{shut} * {SKIN}'
def cheeks(char, f):
    """lower lids and cheeks rise a little with the blink; people's smiles lift them already"""
    if len(f) > 9: v = f[9]; s = .55 * max(0., f[3]) if char.meta.get('cute') else 0.; char.key({'squintL': max(s, v), 'squintR': max(s, v)})
