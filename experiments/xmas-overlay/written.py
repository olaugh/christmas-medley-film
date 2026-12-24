"""written.py - the written score where it differs from what sounds, so that people can play it (approved 2026-12-23). The audio and perf.json stay as they are.
    apply(parts) changes perf.json's parts in place and returns the list of changes; run as a program it saves build/xmas-overlay/edits.json"""
def apply(P):
    o = []; log = lambda n, part, change, **k: o.append(dict(t=n['t'], sec=n['sec'], bar=n['bar'], q=n['q'], part=part, change=change, **k))
    for n in [n for n in P['piano'] if n.get('skip')]: P['piano'].remove(n); log(n, 'piano', 'left out: the organ has it', midi=n['midi'])
    for n in P['chimes']:
        if n['midi'] < 60: log(n, 'chimes', 'an octave higher', midi=n['midi'], to=n['midi'] + 12); n['midi'] += 12
    D = P['drums']; hand = [n for n in D if n['what'] not in ('kick', 'foot')]
    for a in hand[:]:
        c = [n for n in hand if abs(n['t'] - a['t']) < .02]; w = {n['what'] for n in c}
        if len(w) < 3: continue
        n = next(n for k in ('ride', 'crash2', 'crash1') for n in c if n['what'] == k); D.remove(n); hand.remove(n); log(n, 'drums', 'to the second percussionist', what=n['what'], to='cymbal'); P['cymbal'].append({**n, 'from': 'drums'})
    P['cymbal'].sort(key=lambda n: n['t']); return o
if __name__ == '__main__':
    import json; from pathlib import Path
    R = Path(__file__).resolve().parents[2]; P = json.loads((R / 'build/xmas-anim/perf.json').read_text())['parts']; e = apply(P); (R / 'build/xmas-overlay/edits.json').write_text(json.dumps(e, indent=1))
    for x in e: print({k: round(v, 2) if isinstance(v, float) else v for k, v in x.items()})
    hits = [n for n in P['drums'] if n['what'] not in ('kick', 'foot')]; print('three-hand moments left', sum(len({m['what'] for m in hits if abs(m['t'] - n['t']) < .02}) > 2 for n in hits), '; lowest bell', min(n['midi'] for n in P['chimes'])); C = P['cymbal']
    print('cymbal player', [(round(n['t'], 1), round(n['end'], 1), n.get('what', 'swell')) for n in C])
    b = sorted({(round(n['t'], 1), n['midi']) for n in P['chimes'] if n['sec'] in {x['sec'] for x in e if x['part'] == 'chimes'}}); print('bells', b)
