"""What people do with each instrument. An act has body() (before the trunk is built: posture, breaths, seat) and hands() (after: wrists, fingers, tools, moving parts)."""
import numpy as np
from . import ik, hands, style, place, body as bd
from .ik import nrm, mv, tr, rotvec, basis, mat, inv, apply, mixm
from .tracks import ease, path, smooth, window, join, noise, rng, RATE, through
from .score import chords
from .fretted import Fretting, Picking, Plucking
X, Y, Z = np.eye(3); I4 = np.eye(4)
def hand_size(rig): return sum(rig.meta['fingers']['L'][2])
def size_for(rig, kind):
    """how large an instrument suits these arms and hands (1 = full size)"""
    a, h = rig.arm / .53, hand_size(rig) / .108; k = dict(violin=(.92, .08), viola=(.88, .08), cello=(.62, .28), dbass=(.62, .24), bassgtr=(.60, .28), egtr=(.62, .34), nylon=(.62, .34))[kind]; return float(np.clip(k[0] * a + k[1] * h, .5, 1.))


class Act:
    def __init__(s, p, q):
        s.p, s.q, s.rig, s.T = p, q, p.rig, p.T; s.key = f'{p.name}.{q.kind}.{q.look}'; s.i = np.nonzero((s.T >= q.a - 1.2) & (s.T <= q.b + 1.2))[0]; s.t = s.T[s.i]; s.inst = None; s.held = True
    def body(s): pass
    def hands(s): pass
    def set(s, side, W, Q, pole):
        """this act's wrist (armature space) for its frames, eased in and out over the changes"""
        H = s.p.H[side]; w = np.minimum(ease((s.t - s.q.a + 1.15) / 1.05), ease((s.q.b + 1.15 - s.t) / 1.05)); H[0][s.i] = mixm(H[0][s.i], W, w); H[1][s.i] += (Q - H[1][s.i]) * w[:, None, None]; H[2][s.i] += (np.broadcast_to(pole, (len(s.i), 3)) - H[2][s.i]) * w[:, None]; s.mine = getattr(s, 'mine', {}); s.mine[side] = (W, Q, np.array(np.broadcast_to(pole, (len(s.i), 3))))
    def swivel(s, side, W, pole, sm=.12, avoid=None):
        P = s.p.P; return ik.swivel(s.sub(), side, W[:, :3, 3], W[:, :3, :3], pole, smooth=lambda a: smooth(a, sm), avoid=avoid)
    def sub(s):
        """the trunk at this act's frames only"""
        if not hasattr(s, '_sub'): q = s._sub = ik.Pose(s.rig, len(s.i)); q.loc = s.p.P.loc[s.i]; q.R = {k: v[s.i] for k, v in s.p.P.R.items()}
        return s._sub
    def frame(s, bone):
        """how a bone has moved from its rest place, at this act's frames"""
        return s.p.P.fk(bone)[s.i] @ np.linalg.inv(s.rig.M[s.rig.i[bone]])
    def carry(s, key, M):
        """where a thing is (armature space) while this act has it; changes() decides where it is before and after"""
        A = s.p.objs.setdefault(key, np.full((s.p.n, 4, 4), np.nan)); m = (s.t >= s.q.a) & (s.t < s.q.b); A[s.i[m]] = (s.p.world[s.i] @ M)[m]
    def ball(s, side, f):
        """the middle of a fingertip as finally posed (armature space, this act's frames)"""
        P = s.p.P; return apply(P.fk(f'finger{f}-3.{side}')[s.i], np.broadcast_to(s.rig.tip[side, f], (len(s.i), 3)))
    def at(s, A, t):
        """the nearest film frame's value of an array over this act's frames, at times t"""
        k = np.clip(np.rint(np.asarray(t) * 30).astype(int) * 2 - s.i[0], 0, len(s.i) - 1); return A[k]
    def solid_at(s, p):
        """distance of points (n,m,3) from the instrument in hand (armature space, this act's frames)"""
        k = s.inst.scale; return s.unit.F(((p - s.X[:, None, :3, 3]) @ s.X[:, :3, :3]) / k) * k
    def keep_out(s, side, W, **kw):
        """a cost for the elbow: the arm stays out of the instrument"""
        from . import rest
        s.__dict__.setdefault('around', {})[side] = a = rest.Around(s.rig, s.p.cloud, side, s.solid_at, **kw); return a.avoid(s.sub().fk(f'upperarm01.{side}')[:, :3, 3], W[:, :3, 3])
    def depths(s, step=4, held=None):
        """how deep the instrument is in head, trunk and legs, and the arms in the instrument (m), after everything is posed"""
        from . import rest, solid
        P = s.p.P; B = s.p.solid; j = np.arange(0, len(s.i), step); j = j if held is None else j[held[j]]; j = j[~np.any([(s.t[j] > w.t0 - .1) & (s.t[j] < w.t1 + .1) for w in getattr(s.p, 'swaps', [])] or [np.zeros(len(j), bool)], axis=0)]; k = s.i[j]; at = lambda b: P.fk(b)[k] @ np.linalg.inv(s.rig.M[s.rig.i[b]]); q = rest.place(s.X[j, :3, :3], s.X[j, :3, 3], np.full(len(j), s.inst.scale), s.unit.pts[::2]); o = {}
        for name, F, b in (('in head', B.head, 'head'), ('in trunk', B.torso, 'spine02')): o[name] = (s.t[j], solid.deep(F, rest.back(at(b), q)).max(1))
        for x, a in getattr(s, 'around', {}).items(): f = lambda b: P.fk(f'{b}.{x}')[s.i, :3, 3]; o[f'arm {x} in'] = (s.t[j], a.deep(f('upperarm01'), f('lowerarm01'), f('wrist'))[j])
        return o
    def finish(s): """after arms, fingers and feet are solved: moving parts that follow them"""
    def measure(s): return {}
    def notes(s, *parts): return [n for n in s.q.notes if n['role'] in parts]


AT = dict(egtr=(-.075, .115), bassgtr=(-.095, .10), nylon=(-.055, .155))          # where the bridge hangs, of H, from the middle and the hip joint
class Guitar(Act):
    def __init__(s, p, q):
        super().__init__(p, q); k = q.kind; s.tech = {'bassgtr': 'bassgtr', 'nylon': 'nylon'}.get(k) or ('rhythm' if q.roles and q.roles[0]['part'] in ('rhythm', 'mid') else 'lead'); s.st = style.of(s.tech); look = {('mrs_claus', 0): 0, ('rudolph', 1): 1}.get((p.name, q.look), 2 + q.look % 2) if k == 'egtr' else 0; from . import changes as CH, rest, strings; s.lap = bool(p.swaps) and CH.on_lap(p, q); s.found = None if s.lap else rest.kept(lambda: rest.strap(s.rig, p.solid, p.cloud, strings.Unit(k, look), size_for(s.rig, k), s.st, AT[k], k == 'bassgtr'), k, s.rig, p.solid, p.cloud, strings.Unit(k, look), size_for(s.rig, k), s.st, AT[k]); s.inst = p.show.instrument(s.key, k, look, size_for(s.rig, k) if s.lap else s.found[1]); s.lap or p.report.__setitem__(s.key + ' place', (round(s.found[1], 3), s.found[2], np.round(s.found[3], 3).tolist()))
        P = np.vstack([p.cloud['torso'], p.cloud['legs']]); s.G = place.guitar(s.rig, s.inst, P, s.st.neck_up, s.st.neck_forward, bridge=AT[k]) if s.lap else np.array(s.found[0]); p.changes or p.show.strap(s.key, s.inst, s.G, p.cloud, s.rig)
        s.unit = strings.Unit(k, look)
        if s.lap: G0 = CH.lap_guitar(p, s.inst, s.st); s.G, left, _ = rest.kept(lambda: rest.lap(s.rig, p.solid, p.cloud, s.unit, s.inst.scale, G0), k + '-lap', s.rig, p.solid, p.cloud, s.unit, s.inst.scale, np.round(G0, 4).tolist()); p.report[s.key + ' place'] = left
    def body(s):
        B = s.p.body; q = s.q; w = window(s.T, [(q.a, q.b)], .6); pl = window(s.T, q.spans, .5, .8); B.spine[:, 0] += np.radians(s.st.body * 4.) * pl; B.spine[:, 2] += np.radians(-5.) * w; gw = window(s.T, [(q.a, q.b)], 1.2); s.p.groove = np.broadcast_to(s.p.groove, s.T.shape) * (1 - gw) + getattr(s.st, 'groove', 1.15) * gw        # each instrument its own
        if hasattr(s.st, 'head'): B.neck[:, 0] += np.radians(s.st.head) * pl; B.spine[:, 0] += np.radians(s.st.lean) * pl; sw = s.p.show.pulse.sway(4., .1); B.shift[:, 0] += s.st.weight * s.rig.H * smooth(sw, .3) * pl; B.nod_scale = 1 - (1 - s.st.nod) * pl
        for g in chords(s.q.notes):                                          # accents go through the knees and the chest
            if any('accent' in n for n in g) and len(g) > 1: d = s.T - g[0]['t']; e = np.exp(-np.clip(d, 0, None) / .16) * ease((d + .10) / .10); B.spine[:, 0] += np.radians(1.7) * e; B.shift[:, 2] -= .004 * s.rig.H * e
    def hands(s):
        p, I, rig, t = s.p, s.inst, s.rig, s.t; Xi = s.X = s.frame('spine03') @ s.G; N = s.q.notes; s.f = Fretting(rig, I, s.G, N, t, s.st, s.key); W = Xi @ s.f.W; R3 = Xi[:, :3, :3] @ s.G[:3, :3].T; s.set('L', W, s.f.Q, s.swivel('L', W, mv(R3, np.array([.35, -.1, -1.])), avoid=s.keep_out('L', W, weight=.6, to=.85)))
        if s.tech in ('rhythm', 'lead'): pk = p.show.tool(s.key + '.pick', 'pick', 1, float(np.clip((rig.rad['R', 1] + rig.rad['R', 2]) / .024, .8, 1.5)) * s.st.pick_size); s.r = Picking(rig, I, s.G, N, t, s.st, pk); s.carry(s.key + '.pick', Xi @ s.r.tool)
        else: s.r = Plucking(rig, I, s.G, N, t, s.st, bass=s.tech == 'bassgtr')
        W = Xi @ s.r.W; s.set('R', W, s.r.Q, s.swivel('R', W, mv(R3, np.array([-.75, .35, -.55])), avoid=s.keep_out('R', W))); s.carry(s.key, Xi); s.strings(); c = np.array([h[1] for h in s.r.hits]); th = np.array([h[0] for h in s.r.hits]); k = np.clip(np.searchsorted(th, t) - 1, 0, len(th) - 1); on = (t > q0(s) - .5) & (t < q1(s) + .5); w = apply(p.world[s.i] @ Xi, c[k]); w[~on] = np.nan; p.contact[s.i] = w; p.extra['tip_l'] = put(p, 'tip_l', s.i, apply(p.world[s.i] @ Xi, s.f.contact))
        if I.kind == 'egtr' and 'jewel' in I.parts: e = np.zeros(p.n); [np.maximum(e, np.exp(-np.clip(s.T - n['t'], 0, None) / .5) * (s.T >= n['t'] - .01) * min(1, n['vel'] / 110), out=e) for n in N]; p.parts[s.key, 'flash', 'jewel'] = np.maximum(p.parts.get((s.key, 'flash', 'jewel'), 0), e * .8).astype('f4')
    def measure(s):
        iX = inv(s.X); f = []; pk = np.array([h[0] for h in s.r.hits]); t = []
        for k in range(1, 5):
            b = apply(iX, s.ball('L', k + 1))
            for a, _, L, _ in s.f.press[k]: g = np.mean([s.f.neck.ball(k, *q)[0] for q in L], 0); f.append(np.linalg.norm(s.at(b, a) - g)); t.append(a)
        o = dict(finger=(np.array(t), np.array(f))); F = s.f.neck.field; d = np.maximum(0, -F(np.stack([apply(iX, s.ball('L', k)) for k in range(1, 6)], 1)) - 0).max(1); Q = s.p.H['L'][1][s.i]; iX = inv(s.p.objs[s.key][s.i]) @ s.p.world[s.i]; K, r = hands.points(s.rig, 'L', Q); T = apply((iX @ s.p.P.fk('wrist.L')[s.i])[:, None], K); o['neck'] = (s.t[::2], np.maximum(0, r * .95 - F(T)).max(1)[::2])
        if hasattr(s.r, 'tool'): tip = np.array(s.p.show.I[s.key + '.pick'].at('tip'))[:3, 3]; q = apply(s.r.tool, np.broadcast_to(tip, (len(s.i), 3))); L = s.inst.meta['scale_length']; fine = np.linspace(s.t[0], s.t[-1], 6 * len(s.t)); qf = np.stack([np.interp(fine, s.t, q[:, c]) for c in range(3)], 1); lo = np.array([np.linalg.norm(qf[(j_ := np.searchsorted(fine, h[0])) - 9:j_ + 10] - h[1], axis=1).min() for h in s.r.hits]); o['pick'] = (pk, lo)
        elif s.r.err: o['pluck'] = tuple(np.concatenate(v) for v in zip(*s.r.err.values()))
        o.update(s.depths()); return o
    def head_room(s):
        """how deep the guitar is inside the head (big heads hang over the neck), per film frame"""
        from scipy.spatial import cKDTree
        F = s.p.cloud['face']; F = F[::max(1, len(F) // 6000)]; c = F.mean(0); K = cKDTree(F); rF = np.linalg.norm(F - c, axis=1); V = np.vstack([np.array(s.inst.at('neck_edge', f, e))[:3, 3] for f in (0, 1, 3, 5, 7, 9, 12) for e in (-1, 1)] + [np.array([x, s.inst.meta['scale_length'] + y * s.inst.scale, z * s.inst.scale]) for x in (-.03, 0, .03) for y in (.05, .10, .15, .19) for z in (0, -.02)]); H = s.p.P.fk('head')[s.i] @ np.linalg.inv(s.rig.M[s.rig.i['head']]); k = np.arange(0, len(s.i), 4); q = apply((inv(H[k]) @ s.X[k])[:, None], V[None]); d, j = K.query(q); return s.t[k], np.maximum(0, rF[j] - np.linalg.norm(q - c, axis=-1)).max(1)
    def strings(s):
        """which fret stops each string, and how far it swings"""
        st = style.of('string'); I = s.inst; ns = I.meta['strings']; a = np.zeros((s.p.n, ns), 'f4')
        for n in s.q.notes: m = (s.T >= n['t'] - .004) & (s.T < n['end'] + .02); d = s.T[m] - n['t']; a[m, n['string'] - 1] = st.amp * I.scale * np.exp(-d / (.10 if n.get('pm') else st.decay)) * (.4 + .6 * n['vel'] / 110) * (1.6 if s.q.kind == 'bassgtr' else 1.)
        o = s.p.strings.get(s.key); f = full(s.p, s.i, s.f.stop, 0).astype('i2'); s.p.strings[s.key] = (f, a) if o is None else (np.maximum(o[0], f), np.maximum(o[1], a))
def q0(s): return s.q.spans[0][0] if s.q.spans else 0.
def q1(s): return s.q.spans[-1][1] if s.q.spans else 0.
def full(p, i, M, fill=None):
    """an array over all frames from one over the frames i; before and after it holds its ends (or `fill`)"""
    M = np.asarray(M); o = np.empty((p.n, *M.shape[1:]), M.dtype); o[:i[0]] = M[0] if fill is None else fill; o[i] = M; o[i[-1] + 1:] = M[-1] if fill is None else fill; return o
def put(p, k, i, v): o = p.extra.get(k, np.full((p.n, 3), np.nan)); o[i] = v; return o


class Bowed(Act):
    """violin, viola under the chin; cello between the knees; double bass standing"""
    def __init__(s, p, q):
        from . import strings
        super().__init__(p, q); k = q.kind; s.S = strings; s.st = style.of('bowed'); s.big = k in ('cello', 'dbass'); rig = s.rig; s.chin = not s.big; from . import rest; s.unit = strings.Unit(k); s.lean = np.radians({'cello': 5., 'dbass': 7.}.get(k, 0.)); s.hs = style.of('hold' if s.chin else 'hold_' + k)
        p.report[s.key + ' stopped anew'] = strings.refinger(q.notes, k)
        for m in q.notes: d = m.get('dt'); dt = d[min(m['chair'], len(d)) - 1] if d else 0.; m['t'] += dt; m['end'] += dt; m['string'], m['fret'] = m['fing']['string'], float(m['fing']['semis']); (m.__setitem__('vib', .17) if m['end'] - m['t'] > .32 and m['fret'] > 0 and m['art'] == 'plain' else None); m['vib_t'] = .10
        # the body as it will be: head laid on the chin rest, or sitting with the knees apart
        c = {a: b.copy() for a, b in p.cloud.items()}; pv = rig.head('neck01'); sz = rig.head('upperarm01.L')[2]
        if s.chin: G, size, s.hold, cost, xs = (lambda size: rest.kept(lambda: rest.chin(k, rig, p.solid, p.cloud, size, s.unit), k, rig, p.solid, p.cloud, size, s.unit))(size_for(rig, k) * (s.hs.larger if k == 'violin' else s.hs.larger_viola))
        else: sit = rig.meta['ankle_z'] + rig.meta['leg'][1] - rig.meta['hip_z'] if k == 'cello' else 0.; G, size, s.hold, cost, xs = (lambda size: rest.kept(lambda: rest.pin(k, rig, p.solid, p.cloud, size, s.unit, s.lean), k, rig, p.solid, p.cloud, size, s.unit, s.lean))({'cello': (sz + sit + .07 * rig.H) / 1.22, 'dbass': (sz + .13 * rig.H) / 1.66}[k] * s.hs.size)
        if s.chin: c['face'] = (c['face'] - pv) @ rotvec(s.hold).T + pv; c['face_n'] = c['face_n'] @ rotvec(s.hold).T
        dz = 0.
        if k in ('violin', 'viola', 'cello'):
            m = rig.meta; dz = m['ankle_z'] + m['leg'][1] - m['hip_z']; hp = rig.head('upperleg01.L')
            for a in ('torso', 'face'): c[a] = c[a] + [0, 0, dz]
            L = []; out = np.radians(34 if k == 'cello' else 12)
            for sg in (1, -1): u = np.linspace(0, 1, 26)[:, None]; hip = np.array([sg * abs(hp[0]), hp[1], hp[2] + dz]); d = np.array([sg * np.sin(out), -np.cos(out), 0]) * m['leg'][0]; kn = hip + d; an = kn + np.array([0, -.02, -m['leg'][1]]); r = .040 * rig.H; ring = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 6.283, 10)[:-1]]) * r; sd = nrm(np.cross(d, Z)); L += [hip + d * u + sd * x + Z * y for x, y in ring] + [kn + (an - kn) * u + sd * x + nrm(d) * y for x, y in ring]
            c['legs'] = np.vstack(L); s.p.body.spread = max(getattr(s.p.body, 'spread', 0), 34. if k == 'cello' else 12.)
        s.dz = dz
        for x in 'LR': c['shoulder' + x] = rig.head(f'upperarm01.{x}') + [0, 0, dz]
        t = c['torso']; m = (np.abs(t[:, 0]) < .06 * rig.H) & (np.abs(t[:, 2] - (c['shoulderL'][2] - .12 * rig.H)) < .05 * rig.H); c['front'] = t[m, 1].min(); j = np.array(rig.meta['chin'], float); c['jaw'] = rotvec(s.hold) @ (j + np.array([.022 * rig.H, .035 * rig.H, 0]) - pv) + pv + [0, 0, dz]
        s.sits = c; s.C0 = np.linalg.inv(rest.solid.trunk(rig, 1, s.lean)[0][0]); G = G.copy(); G[2, 3] += dz; s.inst = p.show.instrument(s.key, k, 0, size); p.report[s.key + ' place'] = (round(size, 3), cost, np.round(xs, 3).tolist()); print('   ', s.key, *p.report[s.key + ' place'], flush=True); s.Gs = G; s.G = np.array(G); s.G[2, 3] -= dz        # s.G: as if the body stood at rest
    def body(s):
        B, q, T = s.p.body, s.q, s.T; s.p.groove = .75 if s.chin else .6; w = window(T, [(a - .5, b + .5) for a, b in q.spans], .9, 1.1); s.up = window(T, join([(a - .9, b + .9) for a, b in q.spans], 7.), 1.1, 1.3); s.up[T > q.b] = 0
        if s.chin: B.hold = np.maximum(getattr(B, 'hold', 0), s.up); hv = np.broadcast_to(getattr(B, 'hold_v', np.zeros(3)), (len(T), 3)).copy(); m = (T > q.a - 1.) & (T < q.b + 1.); hv[m] = s.hold; B.hold_v = hv; B.spine[:, 0] += np.radians(2.) * w
        else: v = window(T, [(q.a, q.b)], .8); B.spine[:, 0] += s.lean * v; hv = np.broadcast_to(getattr(B, 'hold_v', np.zeros(3)), (len(T), 3)).copy(); m = (T > q.a - 1.) & (T < q.b + 1.); hv[m] = s.hold; B.hold_v = hv; B.hold = np.maximum(B.hold, s.hs.stay * v)          # the neck stands beside the head as long as the instrument is held
    def hands(s):
        from . import rest as R_
        S, p, I, rig, t, st = s.S, s.p, s.inst, s.rig, s.t, s.st; N = s.q.notes; k = s.q.kind; bone = 'spine01' if s.chin else 'spine02'; C = s.frame(bone); up = s.up[s.i]
        if s.chin: Xi = C @ s.G; Xi = ik.mixm(s.resting(), Xi, up)
        else:                                                             # stands on its pin; the shoulder of the instrument follows the chest
            pin, ch = (apply(s.Gs, np.array(I.at(a))[:3, 3]) for a in ('endpin', 'chest')); c1 = apply(C, np.broadcast_to(apply(s.C0, ch - [0, 0, s.dz]), (len(t), 3))); R = ik.swing(np.broadcast_to(ch - pin, (len(t), 3)), smooth(c1, .05) - pin); Xi = mat(R @ s.Gs[:3, :3], pin + mv(R, np.broadcast_to(s.Gs[:3, 3] - pin, (len(t), 3)))) 
        s.X = Xi; neck = S.Board(rig, I, s.G, k); at = np.array([.12, .26, .40, .55]); neck.fore = (at, .92 * R_.radii(rig, p.cloud, 'L')[1](1 - at)) if s.chin else None; s.f = Fretting(rig, I, s.G, N, t, st, s.key, neck=neck, vb=style.of('vib_bow')); Xi = s.X = Xi @ mat(rotvec(np.outer(style.of('vib_bow').scroll * s.f.vib, [1., 0, 0])), np.zeros((len(t), 3))) if s.chin else Xi; W = Xi @ s.f.W; Rb = C[:, :3, :3]; po = s.swivel('L', W, mv(Rb, neck.pole), avoid=s.keep_out('L', W, weight=.8, to=.85, thin=.9)); ax = nrm(W[:, :3, 3] - s.sub().fk('upperarm01.L')[:, :3, 3]); po = mv(rotvec(ax * (style.of('vib_bow').elbow * s.f.vib * np.sign(ik.dot(np.cross(ax, po), Xi[:, :3, 1])[:, 0].mean()))[:, None]), po) if s.big else po; s.set('L', W, s.f.Q, po)
        s.b = S.Bowing(rig, I, s.G, N, t, st, k, p.name, s.room); bow = Xi @ s.b.bow; act = window(t, [(a - .35, b + .30) for a, b in s.b.busy], st.take, st.leave); rest = s.bow_rest(); pole = mv(Rb, s.b.pole); bow, s.bow_deep = S.swing_bow(k, rig, s.sits, s.sub().fk('upperarm01.R')[:, :3, 3], s.b.H, pole, s.b.hair, I.scale, rest, bow, Xi, act, s.key, S.Sleeve(rig, s.sits), s.solids()); W = bow @ s.b.H; s.head = s.held_head(); s.sleeve = S.Sleeve(rig, p.cloud); s.from_face = R_.Around(rig, p.cloud, 'R', lambda q: p.solid.head(R_.back(s.head if q.shape[0] == len(s.head) else s.head[::2], q)), 1., .95, .4); SR = s.sub().fk('upperarm01.R')[:, :3, 3]; f1, f2 = s.from_face.avoid(SR, W[:, :3, 3]), s.keep_out('R', W, to=.8); pole = s.swivel('R', W, pole, avoid=lambda E: f1(E) + f2(E)); s.set('R', W, s.b.Q, s.b.trem.steady(s.sub(), 'R', W, pole)); s.act = act; s.bowM = bow; s.carry(s.key, Xi); s.carry(s.key + '.bow', bow); p.show.I.setdefault(s.key + '.bow', I.bow)
        on = act > .98; w = apply(p.world[s.i] @ Xi, s.b.contact); w[~on] = np.nan; p.contact[s.i] = w; p.extra['tip_l'] = put(p, 'tip_l', s.i, apply(p.world[s.i] @ Xi, s.f.contact)); s.strings()
    def held_head(s):
        """how the head will have moved, before it is posed: held at the instrument"""
        from .body import NECK
        B, q = s.p.body, s.sub(); P = ik.Pose(s.rig, len(s.i)); P.loc = q.loc; P.R = dict(q.R); v = np.broadcast_to(B.hold_v, (s.p.n, 3))[s.i] * np.broadcast_to(B.hold, (s.p.n,))[s.i][:, None]; [P.turn(b, rotvec(v * k)) for b, k in NECK]; return P.fk('head') @ np.linalg.inv(s.rig.M[s.rig.i['head']])
    def room(s, W):
        """how deep the right forearm gets into the held head or the instrument with the hand at W (n,4,4; instrument's space), the elbow at its best"""
        from . import rest as R_
        rig = s.rig; n = len(W); _, Hd, _, S, _ = R_.solid.trunk(rig, n, s.lean, np.broadcast_to(s.hold, (n, 3))); w = apply(s.G, W[:, :3, 3]); a = R_.Around(rig, s.p.cloud, 'R', lambda q: s.p.solid.head(R_.back(Hd, q)), 1., .95, .4); po = nrm(np.array([-.75, .10, -.65] if s.chin else [-.9, .1, -.25])); k = s.inst.scale; b = R_.Around(rig, s.p.cloud, 'R', lambda q: s.unit.F((q - s.G[:3, 3]) @ s.G[:3, :3] / k) * k, 1., .8); return np.min([np.maximum(a.deep(S, e, w), b.deep(S, e, w)) for e in (R_.elbow(S, w, *rig.meta['arm'], po, np.full(n, x)) for x in np.linspace(-1, 1, 9))], 0)
    def resting(s):
        """a violin in the lap: upright on the left thigh, the left hand still on its neck"""
        return s.lap(s.p.P.fk('upperleg01.L')[s.i][:, :3, 3])
    def lap(s, hip): m = s.rig.meta; o = hip + np.array([.045 * s.rig.H, -m['leg'][0] * .62, .062 * s.rig.H]); y = nrm(np.array([.22, -.10, 1.])); R = basis(y, np.array([-.25, -1., 0])); return mat(np.broadcast_to(R, (*o.shape[:-1], 3, 3)), o)
    def solids(s):
        from . import solid; C, Hd, *_ = solid.trunk(s.rig, 1, s.lean, np.asarray(s.hold)[None]); up = mat(np.eye(3), np.array([0, 0, s.dz])) if s.dz else np.eye(4); return [(s.p.solid.torso, up @ C[0], s.rig.head('upperleg01.L')[2] - .01 * s.rig.H), (s.p.solid.head, up @ Hd[0], -9.)]
    def bow_rest(s):
        """the bow when nothing is played: low beside the right knee (sitting) or hanging at the side"""
        hip = s.p.P.fk('upperleg01.R')[s.i][:, :3, 3]
        if not hasattr(s, 'waits'): h = s.rig.head('upperleg01.R') + [0, 0, s.dz]; s.waits = s.S.rest_bow(s.q.kind, s.rig, s.sits, s.b.Hu(np.zeros(1))[0], s.b.pole, s.b.hair, [(s.Gs, s.inst.scale)] + ([(s.lap(s.rig.head('upperleg01.L') + [0, 0, s.dz]), s.inst.scale)] if s.chin else []), h, s.solids()); s.p.report[s.key + ' bow waits'] = s.waits[2]
        R, o, _ = s.waits; return mat(np.broadcast_to(R, (len(hip), 3, 3)), hip + o)
    def measure(s):
        iX = inv(s.X); f, t = [], []; s.head = s.frame('head')
        for k in range(1, 5):
            b = apply(iX, s.ball('L', k + 1))
            for a, _, L, _ in s.f.press[k]: f.append(np.linalg.norm(s.at(b, a) - np.mean([s.f.neck.ball(k, *q)[0] for q in L], 0))); t.append(a)
        o = dict(stop=(np.array(t), np.array(f))); K, r = hands.points(s.rig, 'L', s.f.Q); q = apply((iX @ s.p.P.fk('wrist.L')[s.i])[:, None], K); o['neck'] = (s.t[::2], np.maximum(0, r * .95 - s.f.neck.field(q)).max(1)[::2])
        W = s.p.P.fk('wrist.R')[s.i]; real = W @ inv(s.b.H); th = np.array([h[0] for h in s.b.hits]); x = apply(iX, real[:, :3, 3]); u = nrm(mv(tr(s.X[:, :3, :3]), real[:, :3, 0])); d = s.b.contact - x; d = np.linalg.norm(d - u * dot3(d, u), axis=1); o['bow'] = (th, s.at(d, th)); A = [s.p.P.fk(b)[s.i][::2, :3, 3] for b in ('upperarm01.R', 'lowerarm01.R', 'wrist.R')]; o['in face'] = (s.t[::2], s.from_face.deep(A[0], A[1], A[2])); o['swing'] = (s.t[::2], np.maximum(0, s.bow_deep)[::2]); o['grip mm'] = (s.t[::2], 1e3 * s.b.err.max(0)[::2]); o.update(s.depths(held=s.up[s.i] > .97)); return o
    def strings(s):
        """stopped strings and those the bow moves"""
        I = s.inst; a = np.zeros((s.p.n, 4), 'f4')
        for n in s.q.notes: m = (s.T >= n['t'] - .004) & (s.T < n['end'] + .04); a[m, n['string'] - 1] = .0009 * I.scale * (.5 + .6 * n['vel'] / 110) * (1. if s.chin else 1.9)
        s.p.strings[s.key] = (full(s.p, s.i, s.f.stop, 0).astype('f4'), a)
def dot3(a, b): return (a * b).sum(-1, keepdims=True)


class Free(Act):
    """no instrument yet written for: idle hands"""


PLAY = {k: Free for k in ('baton', 'violin', 'viola', 'cello', 'dbass', 'piano', 'organ', 'drumkit', 'timpani', 'glock', 'chimes', 'sleigh', 'bassdrum', 'cymbals', 'voice')}
PLAY.update(violin=Bowed, viola=Bowed, cello=Bowed, dbass=Bowed, egtr=Guitar, bassgtr=Guitar, nylon=Guitar)
from . import keys                                                    # registers piano and organ


def changes(p, acting):
    from . import changes as CH; CH.run(p, acting)                       # stands, strap, hands and instruments between two parts
    for k, A in p.objs.items():                                          # before the first and after the last use: where it was
        ok = np.nonzero(~np.isnan(A[:, 0, 0]))[0]; j = np.clip(np.searchsorted(ok, np.arange(p.n), 'right') - 1, 0, len(ok) - 1); A[:] = A[ok[j]]
from .perc import KINDS                                                  # noqa: E402  (perc.py needs Act)
PLAY.update(KINDS)
from . import voices                                                  # noqa: E402  registers voice and baton, and sets look() and face() here: everybody's gaze and face
