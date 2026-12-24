"""director.py - the cameras, and the film as a scene that can be set to any frame.
    director.py                        solve the cameras of every shot -> build/xmas-anim/cameras.json, and check them (faces, hands and contact points in the picture, nothing in the way)
    director.py --shots 3,17-20        only these;   --stills DIR  one picture of each shot from its middle;   --quick  stand-ins only, no set;   --scale .5 --samples 12
    F = Film(...); F.frame(i); F.render(i, path)       used by render.py
A camera is solved, not placed: a shot says who and how (SPEC), the points that must be seen come from the performers themselves (head, hands, contact) at several moments of the shot, many directions are tried, rays look for
obstacles, and the distance follows from the picture's free area (above the score panel). The result is a start and an end; between them the camera glides. Pure functions of time."""
import sys, os, json, math, hashlib, time, argparse
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
from mathutils import Matrix, Vector
from extract import OUT, load as load_perf, write
import cast as K, shots as SH, beard
FPS = 30; FILE = OUT / 'cameras.json'; HERE = Path(__file__).resolve().parent; V = Vector; ASPECT = 16 / 9
FRET, BOW, KEYS, MALLET = ('egtr', 'bassgtr', 'nylon'), ('violin', 'viola', 'cello', 'dbass'), ('piano', 'organ'), ('timpani', 'glock', 'chimes', 'bassdrum', 'cymbals', 'sleigh')
# free area of the picture (left, top, right, bottom), 0..1 from the top left
BOX = dict(none=(.05, .06, .95, .94), bottom=(.05, .06, .95, .665), top=(.05, .345, .95, .95))
# framings. az: degrees from straight in front of the player, + = towards the player's left hand; el: above; need: points and the room round them (m; 'h' = head radii); lens mm; arc degrees and push (distance start -> end) during the shot; least: m to the nearest point
S_ = lambda az, el, need, lens, arc=6., push=(1.05, .97), least=.7, best=None: dict(az=az, el=el, need=need, lens=lens, arc=arc, push=push, least=least, best=best)
SPEC = {
    ('portrait', FRET): S_((-80, 80), (-6, 24), dict(top=.03, head='1.3h', hand_l=.08, hand_r=.08, contact=.03), 48, 7, best=(22, 4)), ('instrument', FRET): S_((-30, 55), (-14, 24), dict(hand_l=.10, hand_r=.12, contact=.05, tip_l=.05), 40, 8, best=(30, 8)),
    ('left_hand', FRET): S_((0, 48), (0, 40), dict(tip_l=.085, hand_l=.075), 65, 4, (1.04, .98), .42, (28, 16)), ('right_hand', FRET): S_((-60, 30), (-10, 35), dict(contact=.10, hand_r=.08), 65, 4, (1.04, .98), .42, (-18, 10)),
    ('portrait', BOW): S_((-70, 60), (-6, 25), dict(top=.03, head='1.3h', hand_l=.06, hand_r=.06, contact=.03), 50, 7, best=(-25, 8)), ('instrument', BOW): S_((-60, 60), (-8, 32), dict(hand_l=.08, contact=.08, hand_r=.05), 45, 8, best=(20, 12)),
    ('left_hand', BOW): S_((-30, 110), (-8, 45), dict(tip_l=.075, hand_l=.07), 65, 4, (1.04, .98), .42, (45, 14)), ('right_hand', BOW): S_((-80, 45), (-10, 40), dict(contact=.07, hand_r=.07), 60, 4, (1.04, .98), .42, (-30, 12)),
    # these two stand behind their tubes, or sit in a niche: from the side and from behind
    ('portrait', ('chimes',)): S_((-70, 100), (0, 26), dict(top=.03, head='1.35h', hand_l=.07, hand_r=.07, contact=.05), 42, 7, best=(50, 10)), ('instrument', ('chimes',)): S_((62, 128), (0, 25), dict(contact=.16, hand_l=.08, hand_r=.08, head='1.1h'), 40, 9, best=(105, 10)),
    ('instrument', ('organ',)): S_((95, 265), (18, 55), dict(hand_l=.10, hand_r=.10, contact=.05), 38, 9, (1.04, .97), .5, (145, 36)), ('portrait', ('organ',)): S_((75, 285), (0, 28), dict(top=.03, head='1.4h', hand_l=.06, hand_r=.06), 42, 8, best=(110, 12)),
    ('portrait', KEYS): S_((-115, 115), (0, 28), dict(top=.03, head='1.4h', hand_l=.06, hand_r=.06), 45, 8, best=(-62, 10)), ('instrument', KEYS): S_((-150, 150), (14, 48), dict(hand_l=.11, hand_r=.11, contact=.05), 42, 9, (1.04, .97), .5, (-85, 28)), ('left_hand', KEYS): S_((40, 150), (14, 50), dict(hand_l=.13), 55, 5, (1.03, .98), .45, (95, 28)), ('right_hand', KEYS): S_((-150, -40), (14, 50), dict(hand_r=.13), 55, 5, (1.03, .98), .45, (-95, 28)),
    ('portrait', ('drumkit',)): S_((-60, 60), (0, 12), dict(top=.17, head='1.4h', tip_l=.05, tip_r=.05, hand_l=.05, hand_r=.05), 45, 7, best=(28, 8)), ('instrument', ('drumkit',)): S_((-75, 75), (4, 18), dict(top=.12, head='1.3h', tip_l=.12, tip_r=.12, instr=0.), 32, 10, best=(-35, 12)), ('right_hand', ('drumkit',)): S_((-120, 120), (10, 50), dict(tip_r=.12, hand_r=.08), 50, 5, best=(-70, 25)),
    ('portrait', ('voice',)): S_((-40, 40), (-8, 12), dict(top=.03, head='1.7h'), 70, 5, best=(-18, 0)), ('portrait', MALLET): S_((-65, 65), (-4, 25), dict(top=.03, head='1.35h', hand_l=.07, hand_r=.07, contact=.05), 48, 7, best=(25, 8)), ('instrument', MALLET): S_((-100, 100), (4, 45), dict(contact=.16, tip_l=.08, tip_r=.08, head='1.1h'), 40, 9, best=(-35, 20)),
    ('conductor', ('baton',)): S_((-38, 38), (-10, 14), dict(top=.03, head='1.5h', hand_l=.10, hand_r=.10), 40, 9, (1.06, .95), 1.2, (14, 2)), ('section', None): S_((-75, 75), (0, 26), dict(head='1.25h', hand_l=.03, hand_r=.03), 38, 9, (1.05, .96), 1.4, (0, 10)), ('choir', None): S_((-36, -20), (2, 20), dict(head='1.4h'), 45, 9, (1.05, .96), 1.6, (-32, 10))}
LIGHT = dict(portrait='close', instrument='close', left_hand='hands', right_hand='hands', section='group', conductor='reverse', wide='wide', crane='wide')
OWN = .5        # how bad it is when players hide themselves (a hand before the face), against something else in the way


LOW = (-6, 11)  # portraits of guitarists who stand free: from the height of their eyes, with trees and sky behind them; from above there are only floorboards. Not for the elves in the back row: others hide them
def spec(s):
    if s['kind'] == 'portrait' and s['instrument'] in FRET and s['char'] in ('rudolph', 'mrs_claus'): return dict(SPEC['portrait', FRET], el=LOW)
    if s['kind'] == 'section': return SPEC['choir' if s.get('group') == 'choir' else 'section', None]
    return next((v for (k, i), v in SPEC.items() if k == s['kind'] and i and s['instrument'] in i), None) or SPEC['portrait', MALLET]


def turn(d):
    """the camera's rotation when it looks along d, horizon level: columns right, up, back"""
    b = -np.asarray(d, float) / np.linalg.norm(d); r = np.cross((0, 0, 1.), b); r /= np.linalg.norm(r); return np.stack([r, np.cross(b, r), b], 1)
def fit(P, R, lens, box, least=.5, scale=1., zone=None):
    """the nearest place for a camera with rotation R from which every ball (x, y, z, r) of P lies in the box. In the camera's frame each edge of the box is a plane through the camera, so the depth follows in closed form"""
    k = 18. / lens; l, t, r, b = box; X0, X1, Y0, Y1 = (2 * l - 1) * k, (2 * r - 1) * k, (1 - 2 * b) * k / ASPECT, (1 - 2 * t) * k / ASPECT; Q = P[:, :3] @ R; rad = P[:, 3]; x, y, z = Q.T
    a1, a0, b1, b0 = max(x + rad + X1 * z), min(x - rad + X0 * z), max(y + rad + Y1 * z), min(y - rad + Y0 * z); cz = max((a1 - a0) / (X1 - X0), (b1 - b0) / (Y1 - Y0), max(z + rad) + least); m = float(np.mean(z)); cz = m + (cz - m) * scale
    cx, cy = (a1 - X1 * cz + a0 - X0 * cz) / 2, (b1 - Y1 * cz + b0 - Y0 * cz) / 2; return R @ np.array([cx, cy, cz])
def project(p, C, R, lens): q = (np.asarray(p, float) - C) @ R; d = max(1e-3, -q[..., 2]) if np.ndim(q) == 1 else np.maximum(1e-3, -q[..., 2]); k = 18. / lens; return np.stack([.5 + q[..., 0] / d / k / 2, .5 - q[..., 1] / d / k * ASPECT / 2, -q[..., 2]], -1)
def quat(R): return np.array(Matrix(R.tolist()).to_quaternion())


class Camera:
    """a solved shot: keys [(u 0..1, position, rotation as a quaternion, lens, focus distance)], fstop, lights"""
    def __init__(s, d): s.d = d; s.K = d['keys']
    def at(s, u):
        K_ = s.K; j = max(i for i in range(len(K_)) if K_[i]['u'] <= u + 1e-9) if u > 0 else 0; j = min(j, len(K_) - 2); a, b = K_[j], K_[j + 1]; v = min(1., max(0., (u - a['u']) / (b['u'] - a['u'])))
        if s.d.get('ease'): v = v * v * (3 - 2 * v)
        q0, q1 = V4(a['q']), V4(b['q']); f = lambda k: np.array(a[k]) * (1 - v) + np.array(b[k]) * v; return f('p'), np.array(q0.slerp(q1, v).to_matrix()), float(f('lens')), float(f('focus'))
def V4(q): from mathutils import Quaternion; return Quaternion(q)


class Stage:
    """what the solver asks the scene: where the performers are, and what a ray meets"""
    def __init__(s, film): s.F = film; s.scene = bpy.context.scene; s.own = {n: {o.name for o in film.show_of(n).objects(n)} for n in film.names}; s.skip = ('XS_snowfall', 'XS_halos', 'XS_smoke', 'XS_stars', 'XS_aurora', 'XS_festoon')
    def pose(s, t, names=None): s.F.pose(t, names); s.dg = bpy.context.evaluated_depsgraph_get()
    def points(s, n): return s.F.points(n)
    def ray(s, a, b, far=None):
        """the first thing between a and b: (distance, object name) or None"""
        a, b = V(a), V(b); d = b - a; L = far or d.length; d.normalize(); o = a.copy(); gone = 0.
        for _ in range(8):
            ok, p, n, i, ob, m = s.scene.ray_cast(s.dg, o, d, distance=L - gone)
            if not ok: return None
            gone += (p - o).length
            if not ob.name.startswith(s.skip): return gone, ob.name
            o = p + d * .005; gone += .005
        return None


def balls(pt, need, hull=None):
    """the points of one performer at one moment that must be in the picture, as (x, y, z, room)"""
    o = []
    for k, r in need.items():
        if k == 'instr': o += [(*q, 0.) for q in inner(pt['instr'])]; continue
        p = pt.get(k)
        if p is not None: o.append((*p, float(r[:-1]) * pt['radius'] if isinstance(r, str) else r))
    return o
def facing(m): return m.get('facing')
def inner(P): P = np.array(P); return [] if not len(P) else (P.mean(0) + (P - P.mean(0)) * .72).tolist()


def solve(ST, s, past, say=print):
    """one shot -> its camera"""
    F, P = ST.F, ST.F.P; a, b = s['t0'], s['t1'] - 1 / FPS
    if s['wide']: return wide(ST, s, a, b)
    who = s['who'] or [s['char']]; sp = spec(s); T = np.linspace(a + .02, b, 7 if b - a > 3 else 5); pts = []; ST.pose((a + b) / 2)
    for t in T: ST.pose(t, who); pts.append({n: ST.points(n) for n in who})
    ST.pose((a + b) / 2); mid = {n: ST.points(n) for n in who}; H0 = np.mean([mid[n]['head'] for n in who], 0); box = BOX[s['panel']]; title = any(q['title'] and s['t0'] - 4.5 < q['t0'] <= s['t0'] for q in F.S)       # the tune's name stays 4.5 s, at the top left
    if s.get('cam') == 'shoulder': return shoulder(ST, s, a, b, mid[who[0]])
    B = np.array([q for x in pts for n in who for q in balls(x[n], sp['need'])]); C0 = B[:, :3].mean(0); others = [(m['skull'], m['radius']) for n in F.names if n not in who for m in [ST.points(n)]]
    import off_camera; secret = [q for g in F.C['changes'] if (g['char'], g['from'], g['to']) in off_camera.HIDDEN and g['t0'] < b and g['next_note'] > a and g['char'] not in who for m in [ST.points(g['char'])] for q in (m['skull'], m['chest'])]
    face = np.zeros(2)
    for n in who: r = next((r for r in K.roles(F.C, n) if r['part'] in s['parts'] and r['t0'] - 1.5 <= a <= r['t1']), None); f = (r['place'] if r else next(c for c in F.C['characters'] if c['name'] == n)['home'])['face']; face += np.array(f)
    if np.linalg.norm(face) < .4 * len(who): face = np.array([0., -1.])
    phi = math.atan2(face[1], face[0]); best = []; step = 4 if secret else 12 if sp['az'][1] - sp['az'][0] < 140 else 16; sp = dict(sp, arc=sp['arc'] * .3) if secret else sp; own = set().union(*(ST.own[n] for n in who)); same = [q for q in past if set(q['who']) & set(who)][-2:]
    for az in np.arange(sp['az'][0], sp['az'][1] + 1, step):
        for el in np.linspace(*sp['el'], 4):
            x = phi + math.radians(az); d = np.array([math.cos(x) * math.cos(math.radians(el)), math.sin(x) * math.cos(math.radians(el)), math.sin(math.radians(el))]); R = turn(-d); C = fit(B, R, sp['lens'], box, sp['least']); c = 0.; c += ((az - sp['best'][0]) / 60) ** 2 * .7 + ((el - sp['best'][1]) / 22) ** 2 * .4
            z = F.floor(C); inside = z is not None
            if C[2] < (z if inside else -.1) + .22: c += 3 + 6 * ((z if inside else -.1) + .22 - C[2])
            if not inside and (C[1] > -4.8 or abs(C[0]) > 5.5) and C[2] < 3.: c += 4 + math.hypot(max(0, abs(C[0]) - 5.5), max(0, C[1]))      # trees and presents
            if 'head' in sp['need']:       # faces towards the camera, at every sampled moment (a quarter profile costs nothing, the back of a head a lot)
                look = [float(np.dot(d[:2], g) / max(1e-6, np.hypot(*d[:2]))) for x_ in pts for n in who for g in [facing(x_[n])] if g is not None]; c += 5. * float(np.mean([max(0., .5 - q) for q in look])) if look else 0.
            for q in same: c += 1.2 * max(0, 1 - math.degrees(math.acos(min(1, max(-1, float(np.dot(d, q['dir'])))))) / 32)
            if past and not same: c += .15 * max(0, 1 - math.degrees(math.acos(min(1, max(-1, float(np.dot(d, past[-1]['dir'])))))) / 30)
            if 'head' not in sp['need']:       # a face is in the picture or not, but not cut in half
                for n in who: h = project(mid[n]['head'], C, R, sp['lens']); rr = 1.1 * mid[n]['radius'] / max(.1, h[2]) / (18. / sp['lens']) / 2; c += 1.1 * (h[2] > 0 and -rr < h[0] < 1 + rr and -rr * ASPECT < h[1] < rr * ASPECT * .8) + 1.6 * (h[2] > 0 and 0 < h[0] < 1 and 0 < h[1] < .5 * rr * ASPECT)
            for (p, rad), own_ in [((p_, r_ * 1.4), 0) for p_, r_ in others] + [((mid[n]['skull'], mid[n]['radius']), 1) for n in who if 'head' not in sp['need']]:       # a big head near the lens: a neighbour's, or the player's own in a picture of the hands
                h = project(p, C, R, sp['lens']); w = 2.2 * rad * sp['lens'] / 36. / max(.15, h[2])
                if h[2] > -.1 and (own_ or h[2] < .9 * np.linalg.norm(C0 - C)): vis = max(0., min(1, h[0] + w / 2) - max(0, h[0] - w / 2)) * max(0., min(1, h[1] + w * ASPECT / 2) - max(0, h[1] - w * ASPECT / 2)); c += min(4., 9. * max(0., vis - .06)) if own_ else min(9., 40. * max(0., vis - .008))
            for p in secret:       # somebody changes instruments in a hurry: out of the picture
                h = project(p, C, R, sp['lens']); m_ = .45 * sp['lens'] / 18. / 2 / max(.3, h[2]); c += 12. * bool(h[2] > .1 and -m_ < h[0] < 1 + m_ and -m_ * ASPECT < h[1] < 1 + m_ * ASPECT)
            if title and 'head' in sp['need']: c += 2.5 * any((h := project(mid[n]['head'], C, R, sp['lens']))[0] < .42 and h[1] < .15 + mid[n]['radius'] / h[2] * sp['lens'] / 18. * ASPECT / 2 for n in who)
            best.append((c, az, el, R, C, d))
    best.sort(key=lambda q: q[0]); done = []; best = best[:120 if secret else 44]; sg = 1 if (s['id'] % 2 == 0) else -1; quick = min(1.25, max(.6, (b - a) / 4.)); hides = [{n: [] for n in who} for _ in best]
    def along(az, el, w):       # where the camera is at w = -.5 (start) .. .5 (end) of its arc
        x = phi + math.radians(az + sg * w * sp['arc'] * quick); e = math.radians(el + w * 1.5 * sg); d_ = np.array([math.cos(x) * math.cos(e), math.sin(x) * math.cos(e), math.sin(e)]); R_ = turn(-d_); return d_, R_, fit(B, R_, sp['lens'], box, sp['least'], 1. + (max(1., sp['push'][0]) - 1.) * (.5 - w))
    cams = [[along(az, el, w)[2] for w in (-.4, 0., .4)] for c, az, el, R, C, d in best]
    if secret:       # out of the picture during the whole arc, not only in its middle
        def shown(az, el, w):
            _, R_, C_ = along(az, el, w); m_ = lambda z: .62 * sp['lens'] / 18. / 2 / max(.3, z); return any(h[2] > .1 and -m_(h[2]) < h[0] < 1 + m_(h[2]) and -m_(h[2]) * ASPECT < h[1] < 1 + m_(h[2]) * ASPECT for h in (project(p, C_, R_, sp['lens']) for p in secret))
        best = [(c + 14. * sum(shown(az, el, w) for w in (-.5, -.25, 0., .25, .5)), az, el, R, C, d) for c, az, el, R, C, d in best]
    for j, w in enumerate((-.4, .4, 0.)):       # obstacles, at three moments and from where the camera is then: faces, hands, contact points of each player. The middle comes last: the pose stays for the rest
        ST.pose(a + (.5 + w) * (b - a)); now = {n: ST.points(n) for n in who}
        for i, q_ in enumerate(best):
            C_ = cams[i][(0, 2, 1)[j]]
            for n in who:
                m = now[n]; G = [(m['head'], 1.6, m['radius'] * 1.35)] if 'head' in sp['need'] else []; up = V((0, 0, m['radius'] * .55)); G += [((V(m['head']) + up)[:], .7, m['radius'] * 1.35), ((V(m['head']) - up)[:], .7, m['radius'] * 1.35)] if 'head' in sp['need'] and len(who) < 5 else []
                G += [(m[k], 1. if len(who) < 3 else .4, .10 if k != 'contact' else .06) for k in ('contact', 'hand_l', 'hand_r', 'tip_l', 'tip_r') if k in sp['need'] and m.get(k) is not None]; bad = tot = 0.
                for p, w_, r in G:
                    h = ST.ray(C_, p); tot += w_
                    if h and h[0] < (V(p) - V(C_)).length - r: bad += w_ * (OWN if h[1] in ST.own[n] else 1.)
                hides[i][n].append(bad / max(tot, 1e-6))
    for (c, az, el, R, C, d), hd in zip(best, hides):
        each = [float(np.mean(x)) for x in hd.values()]; hid = float(np.mean(each)); worst = max(each); c += 5. * hid + (4. * worst if len(who) > 1 else 0.); near = 0; C_ = C; dep = float(np.linalg.norm(C0 - C_)); k = 18. / sp['lens']
        if not done or c < min(q[0] for q in done) + .02:
            for u in (.03, .2, .4, .6, .8, .97):        # clutter close to the lens
                for v in (.04, .25, .45, .65):
                    y = R @ np.array([(2 * u - 1) * k, (1 - 2 * v) * k / ASPECT, -1.]); h = ST.ray(C_, C_ + y, far=30.)
                    if h and h[1] not in own and h[0] < .55 * dep: near += 1
        c += .38 * near; done.append((c, az, el, R, C, d, hid if len(who) > 4 else worst, near))
    c, az, el, R, C, d, hid, near = min(done, key=lambda q: q[0]); keys = []; depths = []
    for u, w in ((0., -.5), (1., .5)):
        x = phi + math.radians(az + sg * w * sp['arc'] * quick); e = math.radians(el + w * 1.5 * sg); d_ = np.array([math.cos(x) * math.cos(e), math.sin(x) * math.cos(e), math.sin(e)]); R_ = turn(-d_); p = fit(B, R_, sp['lens'], box, sp['least'], max(1., sp['push'][int(u)]) if u == 0 else 1.); z = F.floor(p)
        if z is not None: p[2] = max(p[2], z + .2)
        fo = [m[k_] for n, m in mid.items() for k_ in (('head',) if 'head' in sp['need'] else ()) + (('contact',) if s['kind'] != 'left_hand' and len(who) == 1 else ()) + (('tip_l',) if s['kind'] == 'left_hand' else ()) if m.get(k_) is not None] or [tuple(C0)]; dd = [-((np.array(q) - p) @ R_)[2] for q in fo]; focus = 2 / (1 / min(dd) + 1 / max(dd)); depths += [(focus, min(dd), max(dd))]; keys.append(dict(u=u, p=p.tolist(), q=quat(R_).tolist(), lens=float(sp['lens']), focus=float(focus)))
    f_ = sp['lens'] / 1000; N = max(f_ * f_ * max(abs(z - fo_) / z for z in (lo - .06, hi + .06)) / (max(.1, fo_ - f_) * 2.6e-5) for fo_, lo, hi in depths); tgt = np.array(mid[who[0]]['head']) if s['kind'] == 'portrait' or s['kind'] == 'conductor' else C0
    if s['kind'] == 'section': tgt = H0
    return dict(id=s['id'], kind=s['kind'], who=who, keys=keys, fstop=round(min(14., max(2.4 if len(who) == 1 else 4., N)), 2), light=[LIGHT[s['kind']], [float(q) for q in tgt], keys[0]['p']], dir=d.tolist(), az=float(az), el=float(el), cost=round(float(c), 2), hidden=round(float(hid), 2), clutter=near)


def shoulder(ST, s, a, b, m):
    """over Santa's shoulder to the orchestra: he fills one side of the foreground"""
    sg = 1 if s['id'] % 2 else -1; h = np.array(m['skull']); keys = []; best = None
    for u, w in ((0., 0.), (1., 1.)):
        p = h + np.array([sg * (.80 - .22 * w), -(1.75 - .25 * w), .34 + .06 * w]); t = np.array([sg * (.10 + .25 * w), .9, .75]); keys.append(dict(u=u, p=p.tolist(), q=quat(turn(t - p)).tolist(), lens=30., focus=float(np.linalg.norm(t - p) * .92)))
    return dict(id=s['id'], kind=s['kind'], who=['santa'], keys=keys, fstop=2.8, light=['wide', None, keys[0]['p']], dir=[0., -1., .1], az=180., el=10., cost=0., hidden=0., clutter=0)


def wide(ST, s, a, b):
    """the authored views of everybody. Their size follows from where the players stand"""
    F = ST.F; H = np.array([c['home']['pos'] for c in F.C['characters']]); L = s['t1'] - s['t0']; mid = float(H[:, 0].mean()) * .3; ends = {}; sg = 1 if s['id'] % 2 else -1; w = min(1., L / 5); ease = False
    lvl = lambda p, t, lens: (np.array(p, float), np.array(t, float), float(lens))
    P = {'front': [lvl((mid - .5 * sg, -12.0, 2.45), (mid, 0, 1.75), 31), lvl((mid + .5 * sg * w, -12.0 + 1.0 * w, 2.25), (mid, 0, 1.70), 31)],
         'side': [lvl((sg * 5.2, -10.0, 1.9), (-sg * .5, 0, 1.5), 32), lvl((sg * (5.2 - 1.5 * w), -10.5, 2.1), (-sg * .5, 0, 1.5), 32)],
         'behind': [lvl((3.15, 8.0, 4.25), (-.05, -3.2, .6), 28), lvl((3.15 - .53 * w, 7.6, 4.5), (-.05, -3.2, .6), 28)],       # OWNER, 12-24: heads and arms of comet, donner and blitzen ran into each other in the picture; from here, over them, they stand apart (never mirrored)
         'sweep': [lvl((-sg * 4.6, -11.5, 2.6), (.0, .2, 1.4), 31), lvl((sg * (-4.6 + 5.6 * w), -11.8, 2.6 + 3.2 * w), (.0, .2, 1.2), 31)],
         'open': [lvl((0, -16.6, 6.2), (0, 20, 17.), 26), lvl((0, -13.0, 2.6), (0, 0, 2.0), 30)], 'end': [lvl((0, -11.6, 2.1), (0, 0, 1.6), 30), lvl((0, -16.8, 6.4), (0, 14, 5.6), 27)]}
    c = 'end' if s['t1'] >= ST.F.M.end - .01 else s.get('cam') or 'front'; ease = c in ('open', 'end'); K_ = []
    ST.pose((a + b) / 2); B = np.array([(*ST.points(n)['head'], .22) for n in F.names]); need = {'front': (0, 1), 'side': (0, 1), 'sweep': (0, 1), 'open': (1,), 'end': (0,)}.get(c, ())
    for i, (p, t, lens) in enumerate(P[c]):
        R = turn(t - p); q = project(B[:, :3], p, R, lens); m = .22 / q[:, 2] / (36. / lens)
        if i in need and (min(q[:, 0] - m) < .02 or max(q[:, 0] + m) > .98 or min(q[:, 1]) < .05): p = fit(B, R, lens, (.025, .30, .975, .97), 1.)       # step back until everybody is in
        K_.append(dict(u=float(i), p=p.tolist(), q=quat(R).tolist(), lens=lens, focus=float(np.linalg.norm(np.array([0, -.5, 1.]) - p))))
    return dict(id=s['id'], kind=s['kind'], cam=c, who=[], keys=K_, ease=ease, fstop=5.6, light=['wide', None, K_[0]['p']], dir=((np.array(K_[0]['p'])) / np.linalg.norm(K_[0]['p'])).tolist(), az=0., el=0., cost=0., hidden=0., clutter=0)


def check(ST, s, c):
    """the promises: faces, playing hands and contact points inside the free area, all through the shot -> complaints"""
    e = []; cam = Camera(c)
    if s['wide']:
        for u in (0., .5, 1.):
            if c.get('cam') in ('open', 'end') and u != (1. if c['cam'] == 'open' else 0.): continue
            ST.pose(s['t0'] + u * (s['t1'] - s['t0'] - .04)); C, R, lens, _ = cam.at(u); out = [n for n in ST.F.names if not (0 < (q := project(ST.points(n)['head'], C, R, lens))[0] < 1 and 0 < q[1] < 1)]
            if out and c.get('cam') != 'behind': e.append(f"{len(out)} heads outside the picture at u={u}: {', '.join(out[:4])}")
        return e
    if s.get('cam') == 'shoulder': return e
    need = spec(s)['need']; l, t, r, b = BOX[s['panel']]; tol = .012; worst = {}
    for u in np.linspace(0, 1, 9):
        tt = s['t0'] + u * (s['t1'] - s['t0'] - 1 / FPS); ST.pose(tt, c['who']); C, R, lens, _ = cam.at(u)
        for n in c['who']:
            m = ST.points(n)
            for k in ('head', 'chin', 'hand_l', 'hand_r', 'contact', 'tip_l', 'tip_r'):
                if k.replace('chin', 'head') not in need or m.get(k) is None: continue
                q = project(m[k], C, R, lens); x = max(l - q[0], q[0] - r, t - q[1], q[1] - b)
                if x > tol and x > worst.get((n, k), (0,))[0]: worst[n, k] = (x, u)
    e += [f'{n} {k} is {x:.0%} outside the free area at u={u:.2f}' for (n, k), (x, u) in worst.items()]
    if c['hidden'] > .34: e.append(f"{c['hidden']:.0%} of what matters is hidden")
    return e


# ---------------------------------------------------------------- the film as a scene
class Film:
    def __init__(s, quick=False, samples=16, scale=1., only=None, standins=None, say=print):
        """only: names of the characters to load (for a few shots). quick: dolls and instruments only, no set. standins: 'all' or 'a,b,c' = dolls for these"""
        t0 = time.time(); bpy.ops.wm.read_factory_settings(use_empty=True); s.say = say; s.P, s.C = load_perf(), K.load(); s.M = SH.Music(s.P, s.C, np.load(OUT / 'audio.npz')); s.names = [c['name'] for c in s.C['characters'] if only is None or c['name'] in only]; sc = s.scene = bpy.context.scene; s.missing = []; s.stage = s.aurora = None; s.now = None; s.cams = {}
        s.shows = []; left = list(s.names)
        dolls = set(s.names if standins in (True, 'all') else (standins or '').split(','))
        if not quick and set(s.names) - dolls:
            try: from motion.show import Show as Real; r = Real(s.P, s.C, [n for n in left if n not in dolls]); s.shows.append(r); left = [n for n in left if n not in r.names]
            except ModuleNotFoundError as e: s.missing.append(f'motion ({e})')
            except Exception as e: raise RuntimeError('motion/ is there but failed: no film with dolls instead of the characters. --standins asks for dolls') from e
        if left:
            import director_standins as D; s.shows.append(D.Show(s.P, s.C, left))
            if len(left) < len(s.names): s.missing.append('stand-ins for ' + ', '.join(left))
        s.by = {n: x for x in reversed(s.shows) for n in x.names}
        if 'santa' in s.by and (c := getattr(s.by['santa'], 'chars', {}).get('santa')): beard.tuck(c)          # his shirt stays under the waistcoat when an arm goes up
        for o in bpy.data.objects:      # the limit surface costs 3-5 s a frame for every body and changes nothing to be seen (0.26 s without)
            for m in o.modifiers:
                if m.type == 'SUBSURF': m.use_limit_surface = False
        if not quick:
            try: import stage; stage.load(); stage.soft_flakes(); stage.podium(); stage.setup_render(sc, samples); s.stage = stage
            except ModuleNotFoundError as e: s.missing.append(f'stage ({e})')
            try: import aurora; aurora.build(); s.aurora = aurora
            except ModuleNotFoundError as e: s.missing.append(f'aurora ({e})')
        if not s.stage: s.bare()
        sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1920, 1080, round(100 * scale); sc.render.fps = FPS; sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGB'; sc.render.image_settings.color_depth = '8'; sc.render.image_settings.compression = 25; sc.render.dither_intensity = 1.; sc.render.use_persistent_data = True; sc.render.use_overwrite = True
        cam = bpy.data.objects.new('FILM_cam', bpy.data.cameras.new('FILM_cam')); sc.collection.objects.link(cam); sc.camera = s.cam = cam; cam.rotation_mode = 'QUATERNION'; cam.data.clip_start = .05; cam.data.clip_end = 3000.; cam.data.sensor_width = 36.; cam.data.dof.use_dof = not quick; s.fast = None
        if s.stage and not quick:
            import speed
            if speed.ON: s.fast = speed.Fast(s)          # the same pictures, faster; XMAS_FAST=0 switches it off
        say(f"scene ready in {time.time() - t0:.1f} s" + (f"; missing: {'; '.join(s.missing)}" if s.missing else ''))
    def bare(s):
        """no set: a floor, a lamp, plain colours"""
        import stage_plan; g = np.arange(-8.5, 8.51, .25); s.scene.render.engine = 'BLENDER_WORKBENCH'; d = s.scene.display.shading; d.light = 'STUDIO'; d.color_type = 'MATERIAL'; d.show_shadows = True; s.scene.display.render_aa = 'FXAA'; w = bpy.data.worlds.new('bare'); w.color = (.05, .07, .13); s.scene.world = w; F = []; P = []
        for x in g:
            for y in g:
                z = stage_plan.floor_z(float(x), float(y))
                if z is not None: i = len(P); P += [(x, y, z), (x + .25, y, z), (x + .25, y + .25, z), (x, y + .25, z)]; F.append((i, i + 1, i + 2, i + 3))
        me = bpy.data.meshes.new('floor'); me.from_pydata([tuple(map(float, p)) for p in P], [], F); m = bpy.data.materials.new('floor'); m.diffuse_color = (.22, .15, .10, 1); me.materials.append(m); s.scene.collection.objects.link(bpy.data.objects.new('XS_floor', me))
        for m in bpy.data.materials:       # the viewport colour that Workbench uses
            b = m.node_tree.nodes.get('Principled BSDF') if m.node_tree else None
            if b and not b.inputs['Base Color'].is_linked: m.diffuse_color = b.inputs['Base Color'].default_value[:]
    def floor(s, C):
        import stage_plan; return stage_plan.floor_z(float(C[0]), float(C[1]))
    def show_of(s, n): return s.by[n]
    def points(s, n):
        """the performer's points, with those that a show may leave out: radius of the head, its middle, the top of the hat or between the antlers"""
        m = dict(s.by[n].points(n)); h = np.array(m['head']); ch = getattr(s.by[n], 'chars', {}).get(n); pb = ch.arm.pose.bones.get('head') if ch is not None and getattr(ch, 'arm', None) else None
        if pb: v = (ch.arm.matrix_world.to_3x3() @ pb.matrix.to_3x3() @ pb.bone.matrix_local.to_3x3().inverted()) @ V((0, -1, 0)); L = math.hypot(v[0], v[1]); m['facing'] = np.array([v[0], v[1]]) / L if L > .2 else None
        q = np.array(m.get('chin') or h - [0, 0, .11]); r_ = m.setdefault('radius', float(np.linalg.norm(h - q)) * 1.12); m.setdefault('skull', tuple(h)); m.setdefault('top', tuple(h + [0, 0, r_ * 1.75])); m.setdefault('instr', []); m.setdefault('chest', tuple(h - [0, 0, 2.6 * r_])); return m
    def pose(s, t, names=None):
        for x in s.shows:
            q = [n for n in (names or s.names) if s.by.get(n) is x]
            if q: x.apply(t, q)
        bpy.context.view_layer.update()
    # -- cameras
    def solve(s, only=None, S=None, keep=True):
        S = s.S = S or SH.load(); ST = Stage(s); old = {c['id']: c for c in json.loads(FILE.read_text())['cams']} if only and FILE.exists() else {}; out = []; bad = {}; t0 = time.time(); [x.visible(s.names) for x in s.shows]; s.coats({n: 2 for n in s.names})
        for q in S:
            if only and q['id'] not in only: (out.append(old[q['id']]) if q['id'] in old else None); continue
            c = solve(ST, q, out); e = check(ST, q, c); c['see'] = s.seen(ST, q, c); c['detail'] = s.details(ST, q, c); c['problems'] = e; out.append(c); s.say(f"{q['id']:3d} {q['kind']:10s} {(q['char'] or q.get('group') or q.get('cam') or ''):12s} az {c['az']:5.0f} el {c['el']:3.0f}  f/{c['fstop']:<5g} {np.linalg.norm(np.array(c['keys'][0]['p']) - np.array(c['light'][1] or [0, 0, 1])):4.1f} m  hidden {c['hidden']:4.0%} clutter {c['clutter']:2d}  sees {len(c['see']):2d}  {'OK' if not e else '! ' + '; '.join(e)}")
        if not keep: return out
        write(FILE, json.dumps(dict(sig=s.sig(), standins=[n for n in s.names if type(s.by[n]).__module__ == 'director_standins'], cams=out), indent=1)); n = sum(bool(c['problems']) for c in out); s.say(f'{len(out)} cameras in {time.time() - t0:.0f} s, ' + ('CAMERAS OK' if not n else f'{n} with problems')); return out
    def sig(s): return camera_sig()
    def seen(s, ST, q, c):
        """who can be in the picture at all: the others are neither posed nor drawn"""
        o = set(c['who']); cam = Camera(c)
        for u in (0., .5, 1.):
            ST.pose(q['t0'] + u * (q['t1'] - q['t0'] - .04)); C, R, lens, _ = cam.at(u)
            for n in s.names:
                m = ST.points(n); P = np.array([m[k] for k in ('skull', 'top', 'hand_l', 'hand_r', 'chest', 'feet') if m.get(k) is not None] + list(m['instr'])); X = project(P, C, R, lens); X = X[X[:, 2] > .02]; near = min(np.linalg.norm(P - C, axis=1)) < 1.
                if near or len(X) and X[:, 0].max() > -.12 and X[:, 0].min() < 1.12 and X[:, 1].max() > -.2 and X[:, 1].min() < 1.2: o.add(n)
        return [n for n in s.names if n in o]
    def details(s, ST, q, c):
        """how fine each character's coat must be in this shot: 0 all of it, 1 a tenth, 2 the wide one. By the size of a hair in the picture: distance against the lens"""
        cam = Camera(c); o = {}
        for u in (0., .5, 1.):
            ST.pose(q['t0'] + u * (q['t1'] - q['t0'] - .04), c['see']); C, R, lens, _ = cam.at(u)
            for n in c['see']: d = float(np.linalg.norm(np.array(ST.points(n)['head']) - C)) * 45. / lens; k = 0 if n in c['who'] and q['kind'] != 'section' and d < 4.5 or d < 2.2 else 1 if d < 6.5 else 2; o[n] = min(o.get(n, 2), k)
        return o
    def cameras(s, solve=True):
        """the solved cameras, solved again if anything they depend on has changed"""
        S = SH.load(); d = json.loads(FILE.read_text()) if FILE.exists() else {}
        if d.get('sig') != s.sig() or len(d.get('cams', [])) != len(S): assert solve, 'cameras.json is stale: run director.py'; s.solve(); d = json.loads(FILE.read_text())
        s.S = S; s.cams = {c['id']: c for c in d['cams']}; return s.cams
    # -- frames
    def frame(s, i):
        """set everything to frame i"""
        if not s.cams: s.cameras()
        t = i / FPS; q = next((q for q in reversed(s.S) if round(q['t0'] * FPS) <= i), s.S[0]); c = s.cams[q['id']]; n = round((q['t1'] - q['t0']) * FPS); u = (i - round(q['t0'] * FPS)) / max(1, n - 1); C, R, lens, focus = Camera(c).at(u); see = c['see']
        s.pose(t, see)
        if s.now != q['id']:
            s.now = q['id']; [x.visible([n for n in see if n in x.names]) for x in s.shows]; s.coats(c.get('detail', {})); d = s.cam.data.dof; d.aperture_fstop = c['fstop']
            if s.stage: p, tg, pos = c['light']; s.stage.lights(p, tg, pos)
            if s.fast: s.fast.cut(q, c)
            s.pose(t, see)          # once more: visible() has just shown what the pose had put away (a second instrument, spare sticks), for one frame after every cut
        for n in see: beard.lay(getattr(s.by.get(n), 'chars', {}).get(n))          # beards lie on the clothes
        s.cam.location = C; s.cam.rotation_quaternion = Matrix(R.tolist()).to_quaternion(); s.cam.data.lens = lens; s.cam.data.dof.focus_distance = focus; bpy.context.view_layer.update()
        for n in see:       # the line of the smile grows with the distance, smoothly: 1 when the head is a sixth of the picture's width or more, 2 when it is a thirtieth
            ch = getattr(s.by.get(n), 'chars', {}).get(n)
            if callable(getattr(ch, 'mouth_line', None)): m = s.points(n); w = 2 * m['radius'] / max(.1, float(np.linalg.norm(np.array(m['head']) - C))) * lens / 36.; ch.mouth_line(float(np.clip(1 + np.log(.167 / w) / np.log(5.), 1, 2)))
        if s.stage: s.stage.apply(t, s.cam)
        if s.aurora: s.aurora.apply(t)
        return q
    def coats(s, D_):
        """tell the characters which level of detail this shot needs, if they have levels"""
        for n, k in D_.items():
            ch = getattr(s.by.get(n), 'chars', {}).get(n)
            if callable(getattr(ch, 'detail', None)): ch.detail(k)
            elif ch is not None and any('detail' in o for o in ch.extras if o): import reindeer; reindeer.detail(ch, k)
    def render(s, i, path): s.frame(i); s.scene.render.filepath = str(path); bpy.ops.render.render(write_still=True)


def camera_sig():
    f = [HERE / 'director.py', HERE / 'cast.py', OUT / 'cast.json', OUT / 'shots.json']; h = hashlib.sha256(b''.join(x.read_bytes() for x in f if x.exists()))
    h.update(repr([(x.name, x.stat().st_size, x.stat().st_mtime_ns) for x in sorted((OUT / 'assets').glob('*.blend'))]).encode())      # new characters have other sizes; and their motion is made once, here, before the workers start
    m = HERE / 'motion'; h.update(b''.join(x.read_bytes() for x in sorted(m.glob('*.py'))) if m.exists() else (HERE / 'director_standins.py').read_bytes()); return h.hexdigest()[:16]
def numbers(x): return [i for q in x.split(',') for i in (range(int(q.split('-')[0]), int(q.split('-')[-1]) + 1))]
class quiet:
    """Blender prints a line for every frame: keep it out of the way"""
    def __enter__(s): sys.stdout.flush(); s.o = os.dup(1); n = os.open(os.devnull, os.O_WRONLY); os.dup2(n, 1); os.close(n)
    def __exit__(s, *a): sys.stdout.flush(); os.dup2(s.o, 1); os.close(s.o)
def main():
    A = argparse.ArgumentParser(); A.add_argument('--shots'); A.add_argument('--stills'); A.add_argument('--quick', action='store_true'); A.add_argument('--standins', nargs='?', const='all', default='', metavar='NAMES', help='dolls instead of the characters: all, or only these (a,b,c)'); A.add_argument('--scale', type=float, default=.5); A.add_argument('--samples', type=int, default=12); A.add_argument('--at', type=float, default=.5); A.add_argument('--keep', action='store_true', help='use the cameras that are there'); z = A.parse_args()
    if not SH.FILE.exists() or not (OUT / 'shots.sig').exists() or (OUT / 'shots.sig').read_text() != SH.signature(): SH.main()
    F = Film(z.quick, z.samples, z.scale, standins=z.standins); only = numbers(z.shots) if z.shots else None
    if not z.keep: F.solve(only)
    if z.stills:
        d = Path(z.stills); d.mkdir(parents=True, exist_ok=True); F.S = SH.load(); F.cams = {c['id']: c for c in json.loads(FILE.read_text())['cams']}
        for q in F.S:
            if only and q['id'] not in only: continue
            t = time.time(); i = round((q['t0'] + z.at * (q['t1'] - q['t0'])) * FPS)
            with quiet(): F.render(i, d / f"{q['id']:02d}.png")
            print(f"still {q['id']} frame {i}: {time.time() - t:.2f} s", flush=True)


if __name__ == '__main__': main()
