"""Instrument changes that must happen out of sight, checked against the solved cameras.   off_camera.py -> lists all changes; exit code 1 if a hidden one can be seen
The owner (2026-12-23 13:10): the elf with 2.8 s between violin and electric guitar changes off camera."""
import json, sys
from pathlib import Path
OUT = Path(__file__).resolve().parents[2] / 'build/xmas-anim'
HIDDEN = {('bramble', 'violin', 'egtr')}
SINGER, WIDEST = 'comet', .125          # the reindeer who sings: never featured, never a close-up (the owner, 14:05)
def seen(a, b, name, S, K, eps=.02): return [(s['id'], round(max(a, s['t0']), 2), round(min(b, s['t1']), 2)) for s in S if s['t1'] > a + eps and s['t0'] < b - eps and name in K[s['id']]['see']]
def framed(a, b, name, S, K, C, reach=.55):
    """is any of this player, with arms and instrument `reach` metres round them, really inside the picture between a and b?"""
    import director as D, numpy as np; r = max((r for r in C['roles'] if r['char'] == name and r['t0'] <= b), key=lambda r: r['t0']); x, y = r['place']['pos'][:2]; z0 = (0., .40, .95, 1.45)[r['place'].get('riser', 0) or 0]; out = []
    for s, t0, t1 in seen(a, b, name, S, K):
        q = next(q for q in S if q['id'] == s); cam = D.Camera(K[s])
        for t in np.linspace(t0, t1, 9):
            p, R, l, _ = cam.at((t - q['t0']) / (q['t1'] - q['t0'])); H = [D.project((x, y, z0 + z), p, R, l) for z in (.2, .6, 1., 1.3)]
            if any(h[2] > .1 and -(m := reach * l / 36 / h[2]) < h[0] < 1 + m and -m * 1.78 < h[1] < 1 + m * 1.78 for h in H): out.append((s, round(float(t), 2)))
    return out[:3]
def main():
    S, C = (json.loads((OUT / f).read_text()) for f in ('shots.json', 'cast.json')); K = {c['id']: c for c in json.loads((OUT / 'cameras.json').read_text())['cams']}; bad = 0
    for c in C['changes']:
        must = (c['char'], c['from'], c['to']) in HIDDEN; v = framed(c['t0'], c['next_note'], c['char'], S, K, C) if must else seen(c['t0'], c['t1'], c['char'], S, K); bad += bool(must and v)
        print(f"{c['char']:10s} {c['from']:>8s} -> {c['to']:8s} {c['t0']:7.2f}-{c['t1']:7.2f}  {'MUST BE HIDDEN  ' if must else ''}{'seen in shots ' + str(v) if v else 'out of every shot'}{'   FAULT' if must and v else ''}")
    sings = [z for r in C['roles'] if r['char'] == SINGER and r['instrument'] == 'voice' for z in r['spans']]; pos = next(r['place']['pos'] for r in C['roles'] if r['char'] == SINGER and r['instrument'] == 'voice'); big = 0.
    for s in S:
        c = K[s['id']]
        if SINGER in c['see'] and any(a < s['t1'] and b > s['t0'] for a, b in sings):
            import director as D, numpy as np; cam = D.Camera(c); inside = False
            for u in np.linspace(0, 1, 7):
                C_, R_, l_, _ = cam.at(u); h = D.project((pos[0], pos[1], (pos[2] if len(pos) > 2 else 1.45) + 1.05), C_, R_, l_); m = .4 / max(.3, h[2]) * l_ / 36; inside |= bool(h[2] > .1 and -m < h[0] < 1 + m and -m * 1.78 < h[1] < 1 + m * 1.78)
            if not inside: continue          # the head is not in the picture at all
            w = max(.55 / max(.3, ((k['p'][0] - pos[0]) ** 2 + (k['p'][1] - pos[1]) ** 2) ** .5) * k['lens'] / 36 for k in c['keys']); big = max(big, w)      # a head .55 m wide
            if w > WIDEST or s['who'] == [SINGER]: bad += 1; print(f"FAULT: shot {s['id']} is a close-up of the singing reindeer ({w:.3f} of the picture's width)")
    print(f'the singing reindeer: head at most {big:.3f} of the picture\'s width while singing (limit {WIDEST})')
    return bad
if __name__ == '__main__': sys.exit(1 if main() else 0)
