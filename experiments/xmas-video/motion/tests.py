"""The numbers of check.py: worst and typical errors at every note, reach, speed and jumps, from the finished curves."""
import json
import numpy as np
LIMIT = {'finger': 4., 'pick': 5., 'pluck': 5., 'neck': 5., 'bow': 3., 'stop': 4., 'tip': 6., 'key': 6., 'miss': 3., 'bend': 75., 'twist': 125., 'speed': 6., 'elbow speed': 4., 'wrist': 45., 'upperarm01': 35., 'lowerarm01': 40., 'lowerarm02': 60., 'fingers': 75., 'head': 14., 'foot': 3., 'slide': 5., 'in head': 4., 'in trunk': 4., 'arm L in': 8., 'arm R in': 8., 'in face': 5., 'swing': 6.}
def run(S, names):
    bad = 0
    for n in names:
        print(f'== {n}')
        for k, (t, v) in S.D[n]['checks'].items():
            if not len(v): continue
            w = k[-1]; m = 1000. if w in ('finger', 'pick', 'pluck', 'neck', 'bow', 'stop', 'tip', 'key', 'miss', 'foot', 'slide', 'in head', 'in trunk', 'arm L in', 'arm R in', 'in face', 'swing') else 1.; u = 'mm' if m > 1 else 'm/s' if 'speed' in w else 'deg'; v = v * m; L = LIMIT.get(w, 1e9); o = v > L; i = int(np.nanargmax(v)); bad += o.sum()
            if o.any() or w not in ('bend', 'twist', 'elbow speed', 'upperarm01', 'lowerarm01', 'lowerarm02'): print(f"  {' '.join(map(str, k)):34s} n {len(v):6d}  median {np.nanmedian(v):7.2f}  99% {np.nanpercentile(v, 99):7.2f}  worst {v[i]:7.2f} {u} at {t[i]:7.2f} s" + (f'   OVER {L:g}: {int(o.sum())}, e.g. ' + ', '.join(f'{x:.1f}' for x in t[o][np.linspace(0, o.sum() - 1, min(5, o.sum())).astype(int)]) if o.any() else ''))
    print('values over their limit:', int(bad)); return bad
