"""The same bar twice is never the same movement (OWNER, 2026-12-23 20:10). One small helper for everybody who plays:
    v = vary.of(player)                    all the notes of one character;   vary.Vary(name, T, sections, notes) for a part of them
    v.occ, v.of, v.run, v.period           for every note, in the order given: which repeat it stands in (0, 1, ..), how many there are, the run's number (-1: not in one), the pattern's length in bars
    v.stroke('height'), v.bar('elbow'), v.long('drift')     curves on the grid T, about -1..1, any number of channels by name: a new value for every stroke, for every bar, and slow wandering over 4 to 8 bars
    v.each('height')                       the value of 'stroke' for every note (notes struck together share it), for whoever builds a path from keys
    v.grow                                 0..1 toward the end of a run of repeats, 0 outside
All of it is a pure function of the player's name, the channel and the score. `bar` always takes a clearly other value than the bar before and than the same bar of the last repeat. Move shoulder, elbow and wrist from ONE channel, not one each."""
import numpy as np
from .tracks import ease, smooth, noise, rng, RATE
LENGTHS = (1, 2, 4, 6, 8)                                  # of a pattern, in half bars


def token(n): return (n.get('midi'), n.get('what'), n.get('string'), n.get('fret'), bool(n.get('pm')), bool(n.get('roll')), n.get('down'), n.get('art'), n.get('hand'), round(4 * n.get('qd', 0)))
def bars_of(sections): return np.array([q['t0'] + (q['t1'] - q['t0']) * k / q['bars'] for q in sections for k in range(q['bars'])] + [sections[-1]['t1']])


def runs(notes, sections):
    """passages that repeat exactly: [dict(t0, half (s of half a bar), m (half bars of the pattern), times, notes [indices, one list per repeat], section)]"""
    out = []
    for q in sections:
        L = q['meter'][0] * 4 / q['meter'][1] / 2; N = 2 * q['bars']; half = (q['t1'] - q['t0']) / N; cell = [[] for _ in range(N)]; who = [[] for _ in range(N)]
        for i, n in enumerate(notes):
            if n['sec'] == q['name']:
                k = int((n['q'] + 1e-3) // L)
                if 0 <= k < N: cell[k].append((round(24 * (n['q'] - k * L)), *token(n))); who[k].append(i)
        key = [tuple(sorted(c, key=str)) for c in cell]; k = 0
        while k < N:
            best = None
            for m in LENGTHS:
                if m > 1 and k % 2 or k + 2 * m > N or not any(key[k:k + m]): continue
                r = 1
                while k + (r + 1) * m <= N and key[k + r * m:k + (r + 1) * m] == key[k:k + m]: r += 1
                if r > 1 and (best is None or r * m > best[0] * best[1]): best = (r, m)
            if best is None or not key[k]: k += 1; continue
            r, m = best; out.append(dict(t0=q['t0'] + k * half, half=half, m=m, times=r, section=q['name'], notes=[sum(who[k + j * m:k + (j + 1) * m], []) for j in range(r)])); k += r * m
    return out


class Vary:
    def __init__(s, name, T, sections, notes=()):
        s.name, s.T, s.notes = name, T, list(notes); n = len(s.notes); s.runs = runs(s.notes, sections); s.occ = np.zeros(n, int); s.of = np.ones(n, int); s.run = np.full(n, -1); s.period = np.zeros(n); s.grow = np.zeros(len(T)); b = bars_of(sections); s.bars = np.r_[b[0] - 9., b, b[-1] + 2.5, b[-1] + 60.]; s.back = np.ones(len(s.bars), int)
        for k, r in enumerate(s.runs):
            for j, I in enumerate(r['notes']): s.occ[I], s.of[I], s.run[I], s.period[I] = j, r['times'], k, r['m'] / 2
            a, e = r['t0'], r['t0'] + r['times'] * r['m'] * r['half']; s.grow = np.maximum(s.grow, np.clip((T - a) / (e - a), 0, 1) * (1 - ease((T - e) / .8))); s.back[(s.bars >= a - .01) & (s.bars < e - .01)] = max(1, r['m'] // 2)
        s.grow = smooth(s.grow, .15); o = []; s.group = np.zeros(n, int)
        for i in np.argsort([q['t'] for q in s.notes], kind='stable') if n else []:
            if not o or s.notes[i]['t'] - o[-1] > .035: o.append(s.notes[i]['t'])
            s.group[i] = len(o) - 1
        s.onsets = np.array(o)
    def each(s, channel): return s._strokes(channel)[s.group]
    def _strokes(s, channel): return np.clip(rng(s.name, 'stroke', channel).normal(0, .55, len(s.onsets)), -1.1, 1.1)
    def stroke(s, channel):
        """holds a value of its own round every stroke, and goes over to the next between them"""
        t = s.onsets
        if len(t) < 2: return np.zeros(len(s.T))
        v = s._strokes(channel); i = np.clip(np.searchsorted(t, s.T, 'right') - 1, 0, len(t) - 1); j = np.minimum(i + 1, len(t) - 1); u = ease(np.clip((s.T - t[i]) / np.maximum(1e-6, t[j] - t[i]), 0, 1)); return v[i] * (1 - u) + v[j] * u
    def bar(s, channel):
        g = rng(s.name, 'bar', channel); v = np.zeros(len(s.bars))
        for k in range(1, len(v)):
            c = g.uniform(-1, 1, 6); a, b = v[k - 1], v[max(0, k - s.back[k])]; v[k] = c[np.argmax(np.minimum(np.abs(c - a), 1.3 * np.abs(c - b)))]
        d = np.diff(s.bars); w = np.minimum(.8, .7 * np.r_[d[0], np.minimum(d[1:], d[:-1])]); i = np.clip(np.searchsorted(s.bars + np.r_[w, .8] / 2, s.T), 1, len(v) - 1); W = np.r_[w, .8][i]; u = ease((s.T - s.bars[i] + W / 2) / W); return v[i - 1] * (1 - u) + v[i] * u
    def long(s, channel):
        """slow: about six bars, never faster than four seconds"""
        d = np.diff(s.bars[1:-2]); p = float(np.clip(5 * np.median(d), 4., 9.)); return np.clip(1.5 * noise(s.T, p, s.name, 'long', channel), -1.2, 1.2)


def of(player):
    """the helper for one character of plan.Player, made once"""
    if getattr(player, '_vary', None) is None:
        seen = {}; [seen.setdefault((n['t'], n.get('role'), n.get('midi'), n.get('string'), n.get('what')), n) for q in player.stints for n in q.notes]; player._vary = Vary(player.name, player.T, player.show.P['sections'], sorted(seen.values(), key=lambda n: n['t']))
    return player._vary
