"""Checks of people.py.   people_test.py <what> [names...]   pictures go to build/xmas-anim/people-test/"""
import os, sys, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, bpy
import base as B, base_test as T
OUT = os.path.join(B.OUT, 'people-test'); T.OUT = OUT


def eyes_mid(c): return (np.array(c.j('eye.L')) + c.j('eye.R')) / 2


def lid(n='elf'):
    import people as P
    f = []
    for sc in (0, 1, 2):
        T.scene(560, 560, 16); sh, pr = T.SPEC[n]
        if sc: sh = dict(sh, sculpt=P.appeal(ear=(.03, .035, .035)))
        if sc == 2: pr = dict(pr, eye_space=-.2)
        c = B.make_body(n, sh, pr); H = T.hsz(c); t = eyes_mid(c) + [0, .03, -.03 * H]
        if sc: ink = B.simple('ink', (.02, .012, .01), .6); P.lid_line(c, ink); P.lashes(c, ink)
        f += [T.shot(f'_lid{sc}{a}', t, .5 * H, a, 0, 70) for a in (0, 40, 90)]
        c.set_lids(1, 1); f += [T.shot(f'_lid{sc}c', t, .5 * H, 30, 0, 70)]
    T.sheet('lid_' + n, f, 4)


def look(*names):
    """each person at rest: whole figure from three sides, face from three"""
    import people as P
    for n in names or list(P.CAST):
        T.scene(440, 620, 16); t0 = time.time(); c = P.make(n); print(n, 'built', round(time.time() - t0, 1), 's', sum(len(o.data.polygons) for o in c.objects[1:]), 'faces', len(c.objects), 'objects'); h = c.height; H = T.hsz(c); e = eyes_mid(c); s = bpy.context.scene
        f = [T.shot(f'_{n}{a}', (0, 0, h * .56), h * 1.72, a, 5, 50) for a in (0, 40, 180)] + [T.shot(f'_{n}f{a}', e + [0, .03, .0 * H], .86 * H, a, 0, 60) for a in (0, 38, 90)]
        T.sheet('look_' + n, f, 6)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); globals()[sys.argv[1]](*sys.argv[2:])
