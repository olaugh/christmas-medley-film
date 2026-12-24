"""Where each stem's attacks fall against the written beats (ms), in the loud sections, and the level of single moments."""
from mix import *
def flux(x):      # how much new energy arrives, summed over bands, every 2 ms
    o = 0
    for lo, hi in ((150, 600), (600, 2400), (2400, 9000)): e = np.log(uniform_filter1d(sosfilt(butter(2, (lo, hi), 'band', fs=SR, output='sos'), x.sum(0)) ** 2, 330)[::88] + 1e-7); d = np.maximum(0, e[4:] - e[:-4]); o = o + d
    return o
def lag(x, times):      # the shift of the written attacks that collects the most new energy, not more than half a step
    f = flux(x); L = np.arange(-40, 41); v = [np.mean([f[i + l] for i in (round(t * SR / 88) - 2 for t in times) if 0 <= i + l < len(f)]) for l in L]; k = int(np.argmax(v)); return int(L[k] * 2), round(float(v[k] / np.median(v)), 1)
if __name__ == '__main__':
    from concurrent.futures import ThreadPoolExecutor
    ks = ('rhythm', 'lead', 'bass', 'drums', 'strings', 'bells', 'perc', 'organ', 'piano'); T = dict(carol=[at('carol', b, o) for b in range(12, 32) for o in (0, 2)], carol_end=[at('carol', b, o) for b in range(36, 44) for o in (0, 2)], joy=[at('joy', b, o) for b in range(10) for o in (0, 2)], tag=[at('tag', b, o) for b in range(4) for o in (0, 2)])
    with ThreadPoolExecutor(6) as ex: ST = dict(zip(ks, ex.map(stem, ks)))
    for n, t in T.items(): print(n, 'ms late (clarity):', {k: lag(ST[k], t) for k in ks})
    for k in ('rhythm', 'bass', 'drums'): p = lambda a, b: round(float(abs(ST[k][:, round(a * SR):round(b * SR)]).max()), 3); print(k, 'pick-up', p(at('carol', 11), at('carol', 12)), 'breath', p(at('green', 17, .5), at('joy', 0)), 'final chord', p(at('end', 0), at('end', 1)))
