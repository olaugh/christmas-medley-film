"""One clip per new sound, playing what the medley will give it. Page: build/review-xmas-sounds"""
from xlib import *
OUT = ROOT / 'build/review-xmas-sounds'; OUT.mkdir(exist_ok=True); q = 60 / 152
G4, Fs, E4 = 67, 66, 64
def carol(t0, bars, tr=0): return [(m + tr, t0 + (3 * b + o) * q) for b in range(bars) for m, o in ((G4, 0), (Fs, 1), (G4, 1.5), (E4, 2))]
def main():
    build(); H = hall(); R = {}
    with ProcessPoolExecutor(8) as ex:
        def mix(d, amt=.35): return d + amt * wet(d, H)
        d = 13.; ev = [('chime', m, t, 0, v) for t, m, v in ((.1, 64, .9), (.1 + 3 * q, 67, .75), (.1 + 6 * q, 71, .8), (.1 + 9 * q, 76, 1), (.1 + 15 * q, 64, .55), (.1 + 15 * q, 71, .5))]; R['chime'] = mix(orch(ev, d, 3, ex))
        ev = [('glock', m + 24, t + .1, 0, .75 if i % 4 == 0 else .5) for i, (m, t) in enumerate(carol(0, 6))] + [('glock', 88, .1 + 18 * q, 0, .8)]; R['glock'] = mix(orch(ev, 11, 4, ex), .3)
        ev = [('sleigh', 0, .1 + i * q / 2, 0, (1, .45, .65, .45)[i % 4]) for i in range(40)]; R['sleigh'] = mix(orch(ev, 9.5, 5, ex), .2)
        roll = [('timpani', 40, 3.2 + i * .078 + .006 * (i % 3), 0, .18 + .75 * (i / 34) ** 1.6) for i in range(35)]
        ev = [('timpani', 40, .1, 0, .95), ('timpani', 47, .1 + 2 * q, 0, .7), ('timpani', 40, .1 + 3 * q, 0, .9), ('timpani', 47, .1 + 5 * q, 0, .6)] + roll + [('timpani', 40, 5.95, 0, 1), ('bassdrum', 0, 5.95, 0, 1), ('swell', 0, 3.2, 2.75, .9), ('chime', 64, 5.95, 0, .8)]; R['timpani'] = mix(orch(ev, 11, 6, ex), .3)
        ch = [(40, 52, 59, 64, 67, 71), (43, 50, 59, 62, 67, 74), (45, 52, 60, 64, 69, 72), (47, 54, 59, 63, 66, 71), (40, 52, 59, 64, 68, 76)]; b = 2.1
        R['organ'] = mix(orch([('organ', m, .1 + i * b, b * (.96 if i < 4 else 1.9), .75 if i < 3 else 1) for i, c in enumerate(ch) for m in c], 15, 7, ex), .5)
        v = {'violin': (76, 74, 76, 75, 76), 'violin2': (71, 71, 72, 71, 71), 'viola': (67, 67, 69, 66, 68), 'cello': (52, 55, 57, 59, 52), 'doublebass': (40, 43, 45, 47, 40)}
        P_ = {k: [(m, .1 + i * b, .1 + (i + (1 if i < 4 else 1.8)) * b, 82 + 8 * (i > 2)) for i, m in enumerate(n)] for k, n in v.items()}; R['strings'] = mix(section(P_, 14, ex), .4)
        ost = lambda tr: [(m + tr, t + .1, t + .1 + (q * .5 if i % 4 in (1, 2) else q) * .55, 96 if i % 4 == 0 else 80, 13) for i, (m, t) in enumerate(carol(0, 8))]
        low = lambda tr: [(m + tr, .1 + (6 * i) * q, .1 + (6 * i + 5.7) * q, 98) for i, m in enumerate((52, 50, 48, 47))]
        R['strings2'] = mix(section({'violin': ost(12), 'violin2': ost(0), 'viola': ost(0), 'cello': low(0), 'doublebass': low(-12)}, 11.5, ex), .35)
        R['choir'] = mix(orch([('ahh' if i > 1 else 'ooh', m, .1 + i * b, b * (.97 if i < 4 else 1.8), .6 + .1 * i) for i, c in enumerate(ch) for m in c[1:]], 15, 8, ex), .55)
    for k, x in R.items(): print(k, save(OUT / f'{k}.wav', x, -20), flush=True)
if __name__ == '__main__': main()
