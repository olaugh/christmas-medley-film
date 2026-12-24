"""Time: the grid everything is baked on, smooth paths between timed places, pulse, breath and quiet noise. All pure functions of the score."""
import hashlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
RATE = 60                                                   # samples a second; film frames are every second one
def ease(u): u = np.clip(u, 0, 1); return u * u * u * (10 - 15 * u + 6 * u * u)          # minimum jerk
def smooth(x, sec): return gaussian_filter1d(np.asarray(x, float), sec * RATE, axis=0, mode='nearest') if sec > 0 else x
def grid(duration): return np.arange(int(np.ceil(duration * RATE)) + 2) / RATE
def seed(*k): return int(hashlib.md5('/'.join(map(str, k)).encode()).hexdigest()[:8], 16)
def rng(*k): return np.random.default_rng(seed(*k))


def path(T, keys):
    """keys [(t, value)]: the value rests at each key and moves to the next on a minimum-jerk path; two keys with the same value hold it"""
    t = np.array([k[0] for k in keys], float); v = np.array([k[1] for k in keys], float); t = np.maximum.accumulate(t + np.arange(len(t)) * 1e-9); i = np.clip(np.searchsorted(t, T, 'right') - 1, 0, len(t) - 1); j = np.minimum(i + 1, len(t) - 1); u = ease((T - t[i]) / np.maximum(1e-9, t[j] - t[i])); u = u.reshape(-1, *[1] * (v.ndim - 1)); return v[i] * (1 - u) + v[j] * u


def through(T, keys):
    """a curve that passes through all keys without stopping (monotone cubic, no overshoot)"""
    from scipy.interpolate import PchipInterpolator
    t = np.array([k[0] for k in keys], float); v = np.array([k[1] for k in keys], float); k = np.r_[True, np.diff(t) > 1e-6]; t, v = t[k], v[k]
    return PchipInterpolator(t, v, axis=0)(np.clip(T, t[0], t[-1])) if len(t) > 1 else np.broadcast_to(v[0], (len(T), *v[0].shape)).copy()


def window(T, spans, up, down=None):
    """1 inside the spans, easing in over `up` seconds before each and out over `down` after"""
    down = up if down is None else down; w = np.zeros(len(T))
    for a, b in spans: w = np.maximum(w, np.minimum(ease((T - a + up) / up), 1 - ease((T - b) / down)))
    return w


def join(spans, gap):
    o = []
    for a, b in sorted(spans):
        if o and a - o[-1][1] < gap: o[-1][1] = max(o[-1][1], b)
        else: o.append([a, b])
    return o


def noise(T, period, *key):
    """slow wandering in about -1..1, always the same for the same key"""
    g = rng(*key); n = int(T[-1] / period) + 5; v = g.normal(0, .5, n); x = T / period + g.random(); i = x.astype(int); u = x - i; u = u * u * (3 - 2 * u); return v[i] * (1 - u) + v[i + 1] * u


class Pulse:
    """the beat as a continuous count, and motions tied to it"""
    def __init__(s, P, T):
        b = [x['t'] for x in P['beats']]; s.t = np.array(b); s.T = T; d = np.diff(s.t); s.t = np.r_[s.t[0] - d[0] * np.arange(8, 0, -1), s.t, s.t[-1] + d[-1] * np.arange(1, 9)]; s.phase = np.interp(T, s.t, np.arange(len(s.t)) - 8.)
        s.sec = np.array([next((i for i, q in enumerate(P['sections']) if q['t0'] - 1e-6 <= x < q['t1']), len(P['sections']) - 1) for x in T]); s.S = P['sections']
        bar = [i for i, x in enumerate(P['beats']) if x['down']]; bt = s.t[8:][bar]; bt = np.r_[bt[0] - (bt[1] - bt[0]), bt, bt[-1] + (bt[-1] - bt[-2]) * np.arange(1, 4)]; s.bars = bt; s.barphase = np.interp(T, bt, np.arange(len(bt)) - 1.)
        s.fast = np.array([q['bpm'] > 130 for q in s.S])[s.sec]; f = smooth(s.fast.astype(float), .25); s.f = f
    def bob(s, sharp=.35):
        """1 at the bottom, on each felt beat (the bar where the music goes in one), 0 at the top"""
        c = lambda p: (.5 + .5 * np.cos(2 * np.pi * (p - np.floor(p) - sharp * .0))) ; g = lambda p: c(p) ** 1.5; return g(s.phase) * (1 - s.f) + g(s.barphase) * s.f
    def sway(s, bars=2., shift=0.):
        """-1..1 from one leg to the other: over `bars` bars, twice as many when the bars are short"""
        k = 1 - .5 * s.f; import scipy.integrate as si; p = np.r_[0, np.cumsum(np.diff(s.barphase) * k[1:])] / bars; return np.sin(2 * np.pi * (p + shift))
