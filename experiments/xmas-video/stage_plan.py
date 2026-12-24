"""The floor of the stage: how high it is where, and the places from the one table in cast.py. Plain Python (no bpy, no numpy).
    floor_z(x, y) -> height of the floor, or None beside the stage
    seats() -> {'violin1/1': dict(pos=[x, y], face=[fx, fy], riser=n, z=height, yaw=rotation about Z of a figure that faces -Y, pose='sit'|'stand'), ...}: cast.json's stations, plus the podium
    python stage_plan.py checks that every place stands on the riser the cast gives it
The risers are drawn round the real instruments (instruments.py): the first one comes forward in the middle for the drum kit and draws back on the right behind the basses; the piano has the left wing to itself, on the floor."""
import math, json, os, sys
PODIUM = (0., -3.2)
LEVEL = (0., .40, .95, 1.45)            # floor, first riser, choir's front row, choir's back row
RISER1 = (-35., 78.); RISER2 = (-27.5, 27.5); R2, R3 = 6.58, 7.30          # degrees from straight ahead of the conductor (+ = +X); metres from him
SIT = ('violin', 'viola', 'cello', 'piano', 'drumkit', 'organ')
_f = lambda a, b, x: (lambda u: u * u * (3 - 2 * u))(min(1., max(0., (x - a) / (b - a))))


def riser1_edge(angle):
    """radius of the first riser's front edge"""
    return 4.62 - 1.0 * math.exp(-(angle / 16.2)**8) + .85 * _f(56, 63, angle)


def back_edge(angle):
    """radius of the stage's outline at the sides and the back"""
    a = abs(angle); return 8.75 - .20 * _f(22, 36, a) - 1.75 * _f(66, 94, a)


def polar(x, y): return math.degrees(math.atan2(x - PODIUM[0], y - PODIUM[1])), math.hypot(x - PODIUM[0], y - PODIUM[1])


def floor_z(x, y):
    a, r = polar(x, y)
    if r > back_edge(a) or y < -4.95 - .65 * max(0., 1 - (x / 6.6)**2): return None
    if RISER2[0] <= a <= RISER2[1] and r >= R2: return LEVEL[3 if r >= R3 else 2]
    return LEVEL[1] if RISER1[0] <= a <= RISER1[1] and r >= riser1_edge(a) else 0.


def seats(path=None):
    here = os.path.dirname(os.path.abspath(__file__)); path = path or os.path.join(here, '../../build/xmas-anim/cast.json')
    if os.path.exists(path): S = {k: dict(v) for k, v in json.load(open(path))['stations'].items()}
    else: sys.path.insert(0, here); import cast; S = {k: dict(cast.place(k), instrument=cast.KIND[k.split('/')[0]]) for k in cast.SEAT}
    S['podium'] = dict(pos=list(PODIUM), face=[0, 1], riser=0, instrument='baton')
    for p in S.values(): p['z'] = floor_z(*p['pos']); p['yaw'] = math.atan2(p['face'][0], -p['face'][1]); p['pose'] = 'sit' if p['instrument'] in SIT else 'stand'
    return S


if __name__ == '__main__':
    bad = 0
    for k, p in seats().items():
        a, r = polar(*p['pos']); ok = p['z'] is not None and (p['z'] == LEVEL[p['riser']] or p['riser'] == 2 and p['z'] == LEVEL[3]); bad += not ok; print(f"{k:14s} {p['instrument']:10s} {a:6.1f} deg {r:5.2f} m  z {p['z']}  {p['pose']}{'' if ok else '   <- not on riser ' + str(p['riser'])}")
    print('misplaced:', bad)
