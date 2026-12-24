"""What each character plays: perf.json as written for the hands (written.py's changes), their own notes (cast.notes) and the fingerings."""
import copy, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '../../..'))
sys.path[:0] = [p for p in (os.path.dirname(HERE),) if p not in sys.path]


def written(P):
    """a copy of the score with the changes the overlay shows, and each note's fingering"""
    P = copy.deepcopy(P); d = os.path.join(ROOT, 'experiments/xmas-overlay'); F = os.path.join(ROOT, 'build/xmas-overlay/fingering.json')
    G = json.load(open(F)) if os.path.exists(F) else {}; fits = lambda k, L: len(P['parts'].get(k, [])) == len(L) and all(abs(a['t'] - b['t']) <= .004 for a, b in zip(P['parts'][k], L)); done = set()
    def attach():
        for k, L in G.items():
            if k not in done and fits(k, L): [a.__setitem__('fing', b) for a, b in zip(P['parts'][k], L)]; done.add(k)
    attach()                                                        # the file may have been made before or after the written changes
    if os.path.exists(os.path.join(d, 'written.py')):
        import importlib.util
        sp = importlib.util.spec_from_file_location('xmas_written', os.path.join(d, 'written.py')); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); m.apply(P['parts'])
    attach(); bad = [k for k in G if k not in done and k in P['parts']]
    if bad: print('motion: fingering.json does not match', bad, '- ignored there')
    return P


def chords(notes, gap=.035):
    """notes struck together -> [[note, ...]]"""
    o = []
    for n in sorted(notes, key=lambda n: n['t']):
        if o and n['t'] - o[-1][0]['t'] < gap and all(n.get('string') != m.get('string') or 'string' not in n for m in o[-1]): o[-1].append(n)
        else: o.append([n])
    return o
