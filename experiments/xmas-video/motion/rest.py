"""Where instruments rest on these bodies, found by search on the bodies as they are drawn (solid.py): under the jaw, between the knees, on a strap.
Every search weighs the same things: instrument inside chest, legs or head (nothing deeper than the cloth gives), arms round it and not through it, hands in reach with easy wrists, bow or picking arm clear of the face, and then how people hold it.
    chin(kind, rig, body, arms, size)    violin, viola: (matrix, size, turn of the head on the chin rest, report)
    pin(kind, rig, body, arms, size, ..) cello, double bass on their pins: the same
    strap(rig, body, arms, I, kind, st)  guitars: (matrix, report)"""
import numpy as np
from . import ik, solid, style
from .ik import nrm, mv, tr, rotvec, mat, apply
from .solid import deep, segment, elbow
X, Y, Z = np.eye(3)


def frame_of(y, z): y = nrm(y); z = nrm(z - y * (y * z).sum(-1, keepdims=True)); return np.stack([np.cross(y, z), y, z], -1)
def place(R, o, k, p):
    """points p (m,3) of the instrument at full size -> (n,m,3) on the body"""
    return (p[None] * np.reshape(k, (-1, 1, 1))) @ tr(R) + o[:, None]
def back(M, p):
    """points p (n,...,3) seen from a part that has moved by M (n,4,4)"""
    R = M[:, :3, :3]; q = p.reshape(len(p), -1, 3) - M[:, None, :3, 3]; return (q @ R).reshape(p.shape)
def cost_in(d, ref): return .3 * (d.max(-1) / ref) ** 2 + 30 * (d / ref).mean(-1)
def radii(rig, cloud, side):
    """how thick the arm is along the upper arm and along the forearm, sleeves included: two functions of the place (0 to 1)"""
    A = cloud['arms']; J = [rig.head(f'{b}.{side}') for b in ('upperarm01', 'lowerarm01', 'wrist')]; o = []; at = np.linspace(.15, .9, 6)
    for a, b in zip(J, J[1:]):
        u = b - a; t = (A - a) @ u / (u @ u); d = np.linalg.norm(A - a - t[:, None] * u, axis=1); r = []
        for x in at: q = d[(np.abs(t - x) < .09) & (d < .09 * rig.H)]; r.append(float(np.percentile(q, 80)) if len(q) > 9 else np.nan)
        r = np.array(r); ok = ~np.isnan(r); r = np.interp(at, at[ok], r[ok]) if ok.any() else np.full(6, .035 * rig.H); o.append(lambda x, r=r: np.interp(x, at, r))
    return o
def bend_cost(a, easy): return (np.maximum(0, a - easy) / 14.) ** 2
def angle(a, b): return np.degrees(np.arccos(np.clip((nrm(a) * nrm(b)).sum(-1), -1, 1)))


def chin(kind, rig, body, cloud, size, U, seed=3):
    """x: yaw, rise, roll, the tail's place, log size, pitch / roll / yaw of the head on the chin rest"""
    st = style.of('hold'); H = rig.H; La = rig.arm; a1, a2 = rig.meta['arm']; rL, rR = radii(rig, cloud, 'L'), radii(rig, cloud, 'R'); hl = sum(rig.meta['fingers']['L'][2]) + np.linalg.norm(rig.palm['L'][:3, 3]); lw = np.array([.35, 0, -.70]) * hl; fy = nrm(np.array([-.45, -.25, .85])); pl = np.linalg.norm(rig.palm['R'][:3, 3]); wy, wz = .063 + .21 * pl, .88 * pl; pts = U.pts; far = pts[:, 1] > U.nut * .62; SL = rig.head('upperarm01.L'); poleL, poleR = nrm(np.array([.25, -.15, -1.])), nrm(np.array([-.75, .10, -.65]))
    x0 = np.r_[np.radians([st.yaw, st.rise, st.roll]), SL[0] * .45, rig.head('neck01')[1] - .07 * H, SL[2] + .035 * H, np.log(size), np.radians(st.head)]; sd = np.r_[np.radians([4., 2.5, 7.]), np.array([.03, .035, .03]) * H, .013, np.radians([6., 5., 6.])]; ref = .003; top = pts[(pts[:, 1] < .30 * U.nut * .73) & (pts[:, 0] < .05 * U.nut) & (pts[:, 2] > 0)]          # chin rest and the plate beside it: what the jaw may lie on
    t = np.linspace(0, 1, 9)[:, None]; bows = np.vstack([B[:3, 3] + B[:3, 0] * (t * U.hair) + B[:3, 1] * .018 for s_ in (1, 4) for u in (.05, .5, .9) for B in [U.bow[s_, u]]])
    def cost(x, parts=False):
        n = len(x); a, e, r = x[:, 0], x[:, 1], x[:, 2]; y = np.stack([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)], 1); side = nrm(np.cross(y, Z)); up = np.cross(side, y); R = frame_of(y, up * np.cos(r)[:, None] + side * np.sin(r)[:, None]); o = x[:, 3:6]; k = np.exp(x[:, 6]); w = lambda p: place(R, o, k, np.atleast_2d(p)); _, Hd, SL_, SR_, _ = solid.trunk(rig, n, 0., x[:, 7:10]); c = {}; P = w(pts)
        c['trunk'] = cost_in(deep(body.torso, P, .005), ref); c['head'] = cost_in(deep(body.head, back(Hd, P), .0035), ref); g = body.head(back(Hd, w(top))).min(1); c['chin'] = (np.maximum(0, g - .005) / (.008 * H)) ** 2; c['rest'] = (np.maximum(0, body.torso(w(U.tail)).min(1) - .008 * H) / (.012 * H)) ** 2 + .3 * (np.maximum(0, body.torso(w(U.back))[:, 0] - .02 * H) / (.03 * H)) ** 2
        B = w(bows); c['bow'] = (np.maximum(0, .010 * H - body.head(back(Hd, B))).max(1) / (.008 * H)) ** 2 + (np.maximum(0, .012 * H - body.torso(B)).max(1) / (.008 * H)) ** 2; m = R * 1.
        for name, key, wt in (('first', (2, 2.), 1.), ('high', (1, 7.), .7)):
            p = w(U.stop[key])[:, 0] + mv(R, np.broadcast_to(lw, (n, 3))); D = np.linalg.norm(p - SL_, axis=1) / La; E = elbow(SL_, p, a1, a2, poleL); q = np.concatenate([segment(SL_, E, 7)[:, 1:], segment(E, p, 7)[:, 1:-1]], 1); rr = np.r_[rL[0](np.linspace(0, 1, 7)[1:]), rL[1](np.linspace(0, 1, 7)[1:-1])]; F = U.F(((q - o[:, None]) @ R) / k[:, None, None]) * k[:, None]; bend = angle(p - E, mv(R, np.broadcast_to(fy, (n, 3)))); hand = segment(p, w(U.stop[key])[:, 0], 5)[:, 1:4]
            c['reach ' + name] = wt * ((np.maximum(0, D - .93) / .03) ** 2 + (np.maximum(0, .42 - D) / .05) ** 2); c['through arm ' + name] = wt * (np.maximum(0, rr - F).max(1) / .006) ** 2 * .45; c['wrist ' + name] = wt * .4 * bend_cost(bend, 52.); c['hand at face ' + name] = wt * (np.maximum(0, .020 * H - body.head(back(Hd, hand))).max(1) / (.01 * H)) ** 2; c['arm in trunk ' + name] = .15 * wt * (np.maximum(0, .7 * rL[1](.5) - body.torso(segment(E, p, 5))).max(1) / .01) ** 2
        rr = 0.; fc = 0.; sw = np.array([-.8, -.4, 0, .4, .8]); ra = np.r_[rR[0](np.linspace(0, 1, 5)[2:]), rR[1](np.linspace(0, 1, 6)[1:])]
        for key, wt in (((2, .05), .3), ((4, .05), .3), ((2, .25), 1.), ((4, .25), 1.), ((4, .5), 1.), ((4, .75), .4), ((3, .5), 1.), ((2, .5), .5), ((1, .75), 1.)):
            B_ = U.bow[key]; p = w(B_[:3, 3])[:, 0] + mv(R, np.broadcast_to(B_[:3, 1] * wy - B_[:3, 2] * wz, (n, 3))); D = np.linalg.norm(p - SR_, axis=1) / La; rr = rr + (np.maximum(0, D - .93) / .04) ** 2 + (np.maximum(0, .34 - D) / .05) ** 2; f = []
            for s_ in sw: E = elbow(SR_, p, a1, a2, poleR, np.full(n, s_)); q = np.concatenate([segment(SR_, E, 5)[:, 2:], segment(E, p, 6)[:, 1:]], 1); f.append((np.maximum(0, ra + .003 - body.head(back(Hd, q))).max(1) / (.010 * H)) ** 2 + .3 * s_ * s_)
            fc = fc + wt * np.minimum(np.min(f, 0), 60)
        c['reach bow'] = rr; c['bow arm at face'] = fc; c['like people'] = .16 * (((x - x0) / sd) ** 2).sum(1); return {a: v[0] for a, v in c.items()} if parts else sum(c.values())
    x, f = solid.search(cost, x0, sd, seed=seed); a, e, r = x[:3]; y = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]); side = nrm(np.cross(y, Z)); up = np.cross(side, y); return mat(frame_of(y, up * np.cos(r) + side * np.sin(r)), x[3:6]), float(np.exp(x[6])), x[7:10], {a: round(float(v), 2) for a, v in cost(x[None], True).items() if v > .02}, x


def kept(f, name, rig, body, cloud, *a, **k):
    """the result of a search, kept on disk for as long as body, instrument, settings and this code stay the same"""
    import hashlib, os, pickle
    from . import hands
    here = os.path.dirname(__file__); h = hashlib.sha1(b''.join(open(os.path.join(here, q), 'rb').read() for q in ('rest.py', 'solid.py'))); [h.update(np.ascontiguousarray(cloud[q]).tobytes()) for q in ('torso', 'head', 'legs', 'arms')]; h.update(repr([style.TABLE[q] for q in ('hold', 'hold_cello', 'hold_dbass', 'hang')]).encode())
    for q in (*a, *k.values()): h.update(np.ascontiguousarray(q.pts).tobytes() if hasattr(q, 'pts') else repr((q.neck_up, q.neck_forward)).encode() if hasattr(q, 'neck_up') else repr(q).encode())
    p = os.path.join(hands.OUT, 'fields', f'rest-{rig.name}-{name}-{h.hexdigest()[:12]}.pkl')
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    o = f(); os.makedirs(os.path.dirname(p), exist_ok=True); t = f'{p}.{os.getpid()}'; pickle.dump(o, open(t, 'wb')); os.replace(t, p); return o


def capsules(p, A, B, r):
    """distance of points p (n,m,3) from capsules between A[i] and B[i]"""
    o = np.full(p.shape[:2], 9.)
    for a, b, q in zip(A, B, r): d = b - a; u = np.clip((p - a) @ d / (d @ d), 0, 1)[..., None]; o = np.minimum(o, np.linalg.norm(p - a - u * d, axis=-1) - q)
    return o
def sitting(rig, cloud, spread):
    """thighs level and shins upright, as seen by the trunk: capsules (A, B, radii) and the height of the floor"""
    m = rig.meta; hp = rig.head('upperleg01.L'); A, B, r = [], [], []; L = cloud['legs']
    for x, sg in (('L', 1), ('R', -1)):
        a, b, c = (rig.head(f'{q}.{x}') for q in ('upperleg01', 'lowerleg01', 'foot')); q = []
        for i, j in ((a, b), (b, c)): u = j - i; t = (L - i) @ u / (u @ u); k = (t > .45) & (t < .9); d = np.linalg.norm(L[k] - i - t[k, None] * u, axis=1); d = d[d < .10 * rig.H]; q.append(float(np.percentile(d, 65)) if len(d) > 9 else .040 * rig.H)
        hip = np.array([sg * abs(hp[0]), hp[1], hp[2]]); kn = hip + np.array([sg * np.sin(spread), -np.cos(spread), 0]) * m['leg'][0]; A += [hip * .6 + kn * .4, kn]; B += [kn, kn + [0, -.02, -m['leg'][1]]]; r += q
    return np.array(A), np.array(B), r, m['hip_z'] - m['ankle_z'] - m['leg'][1]


def pin(kind, rig, body, cloud, size, U, lean, seed=3):
    """x: lean back, sideways to the left, turn, place of the pin, log size, how the head is held. The neck passes the left side of the head, never through it"""
    st = style.of('hold_' + kind); H = rig.H; La = rig.arm; a1, a2 = rig.meta['arm']; cello = kind == 'cello'; rL, rR = radii(rig, cloud, 'L'), radii(rig, cloud, 'R'); hl = sum(rig.meta['fingers']['L'][2]) + np.linalg.norm(rig.palm['L'][:3, 3]); lw = np.array([.80, 0, .20]) * hl; fy = nrm(np.array([-.90, .12, .20])); pl = np.linalg.norm(rig.palm['R'][:3, 3]); wy, wz = .063 + .21 * pl, .88 * pl; pts = U.pts; poleL, poleR = nrm(np.array([.9, -.15, -.35])), nrm(np.array([-.9, .1, -.25]))
    if cello: LA, LB, lr, floor = sitting(rig, cloud, np.radians(34)); leg = lambda P: capsules(P, LA, LB, lr)
    else: floor = 0.; leg = body.legs
    front = cloud['torso']; m_ = (np.abs(front[:, 0]) < .06 * H) & (np.abs(front[:, 2] - (rig.head('upperarm01.L')[2] - .12 * H)) < .05 * H); front = front[m_, 1].min(); x0 = np.r_[np.radians([st.lean, st.side, st.turn]), st.pin[0] * H, front + st.pin[1] * H, np.log(size), np.radians(st.head)]; sd = np.r_[np.radians([5., 5., 8.]), .06 * H, .06 * H, .018, np.radians([4., 5., 8.])]; ref = .003
    t = np.linspace(0, 1, 9)[:, None]; bows = np.vstack([B[:3, 3] + B[:3, 0] * (t * U.hair) + B[:3, 1] * .018 for s_ in (1, 4) for u in (.05, .5, .9) for B in [U.bow[s_, u]]]); edge = pts[(pts[:, 2] < 0) & (pts[:, 1] > .72 * U.body) & (pts[:, 1] < 1.0 * U.body)]
    def pose(x):
        a, b, c = x[:, 0], x[:, 1], x[:, 2]; y = nrm(np.stack([np.sin(b), np.sin(a), np.cos(a) * np.cos(b)], 1)); R = frame_of(y, np.stack([np.sin(c), -np.cos(c), 0 * c], 1)); k = np.exp(x[:, 5]); return R, np.stack([x[:, 3], x[:, 4], 0 * k + floor], 1) - mv(R, U.pin[None] * k[:, None]), k
    def cost(x, parts=False):
        n = len(x); R, o, k = pose(x); w = lambda p: place(R, o, k, np.atleast_2d(p)); C, Hd, SL_, SR_, _ = solid.trunk(rig, n, lean, x[:, 6:9]); c = {}; P = w(pts); up = w(pts[pts[:, 1] > .8 * U.body])
        c['trunk'] = cost_in(deep(body.torso, back(C, P), .0015), ref); c['legs'] = cost_in(np.maximum(0, .001 - leg(P)), ref); h = 0.
        for v in st.play: _, Hv, *_ = solid.trunk(rig, n, lean, x[:, 6:9] + np.radians(v)); h = np.maximum(h, cost_in(deep(body.head, back(Hv, up), .005), ref))
        q = back(Hd, up); eye, er = rig.head('eye.L'), rig.meta['eye_radius']; c['before the eye'] = (np.where((q[..., 1] < eye[1]) & (q[..., 2] > eye[2] - 1.6 * er), np.clip(eye[0] + er - q[..., 0], 0, 2.5 * er), 0).max(1) / (.03 * H)) ** 2
        c['head'] = h; c['chest'] = (np.maximum(0, body.torso(back(C, w(edge))).min(1) - .006 * H) / (.012 * H)) ** 2; B = w(bows); c['bow'] = (np.maximum(0, .012 * H - np.minimum(body.head(back(Hd, B)), np.minimum(body.torso(back(C, B)), leg(B)))).max(1) / (.008 * H)) ** 2
        for name, key, wt in (('first', (2, 1.), 1.), ('high', (2, 6.), .8)):
            s_ = w(U.stop[key])[:, 0]; p = s_ + mv(R, np.broadcast_to(lw, (n, 3))); D = np.linalg.norm(p - SL_, axis=1) / La; E = elbow(SL_, p, a1, a2, poleL); bend = angle(p - E, mv(R, np.broadcast_to(fy, (n, 3)))); hand = segment(p, s_, 5)[:, :4]; q = np.concatenate([segment(SL_, E, 6)[:, 2:], segment(E, p, 6)[:, 1:-1]], 1); F = U.F(((q - o[:, None]) @ R) / k[:, None, None]) * k[:, None]
            c['reach ' + name] = wt * ((np.maximum(0, D - .93) / .03) ** 2 + (np.maximum(0, .34 - D) / .05) ** 2); c['wrist ' + name] = wt * .3 * bend_cost(bend, 50.); c['hand at face ' + name] = wt * (np.maximum(0, .020 * H - body.head(back(Hd, hand))).max(1) / (.01 * H)) ** 2; c['through arm ' + name] = wt * .3 * (np.maximum(0, np.r_[rL[0](np.linspace(0, 1, 6)[2:]), rL[1](np.linspace(0, 1, 6)[1:-1])] - F).max(1) / .006) ** 2
        rr = 0.
        for key in ((2, .05), (3, .75), (1, .75), (4, .05)): B_ = U.bow[key]; p = w(B_[:3, 3])[:, 0] + mv(R, np.broadcast_to(B_[:3, 1] * wy - B_[:3, 2] * wz, (n, 3))); D = np.linalg.norm(p - SR_, axis=1) / La; rr = rr + (np.maximum(0, D - .95) / .04) ** 2 + (np.maximum(0, .34 - D) / .05) ** 2
        c['reach bow'] = rr; c['like people'] = .12 * (((x - x0) / sd) ** 2).sum(1); return {a: v[0] for a, v in c.items()} if parts else sum(c.values())
    x, f = solid.search(cost, x0, sd, seed=seed); R, o, k = pose(x[None]); return mat(R[0], o[0]), float(k[0]), x[6:9], {a: round(float(v), 2) for a, v in cost(x[None], True).items() if v > .02}, x


def strap(rig, body, cloud, U, size, st, at, bass=False, seed=3):
    """x: how steep the neck is, how far forward it points, how far the front looks up, the bridge's place (from the hip joint), log size. The horn stays below chin and snout, the picking arm lies over the edge and not in the wood"""
    q_ = style.of('hang'); H = rig.H; La = rig.arm; a1, a2 = rig.meta['arm']; ms = rig.meta['scale']; rL, rR = radii(rig, cloud, 'L'), radii(rig, cloud, 'R'); hl = sum(rig.meta['fingers']['L'][2]) + np.linalg.norm(rig.palm['L'][:3, 3]); lw = np.array([.45, 0, -.65]) * hl; pts = U.pts; pr = np.linalg.norm(rig.palm['R'][:3, 3]); fr = nrm(np.array([.80, .52 if not bass else .25, -.10 if not bass else -.48])); off = np.array([-.050, -.055, .030]) * ms * 1.25 - fr * pr; poleL, poleR = nrm(np.array([.35, -.1, -1.])), nrm(np.array([-.75, .35, -.55])); hz = rig.meta['hip_z']; T = cloud['torso']; m_ = (np.abs(T[:, 0]) < .08 * H) & (np.abs(T[:, 2] - hz - at[1] * H) < .05 * H); front = T[m_, 1].min()
    x0 = np.r_[np.radians([st.neck_up, st.neck_forward]), .12, at[0] * H, front - .035 * H, at[1] * H, np.log(size)]; sd = np.r_[np.radians([4., 5.]), .08, np.array([.03, .02, .03]) * H, .025]; ref = .003; behind = pts[(pts[:, 2] < 0) & (pts[:, 1] < .45 * U.nut)]
    def pose(x): e, s_ = x[:, 0], x[:, 1]; y = np.stack([np.cos(e) * np.cos(s_), -np.sin(s_) * np.cos(e), np.sin(e)], 1); return frame_of(y, np.stack([0 * e, 0 * e - 1, x[:, 2]], 1)), np.stack([x[:, 3], x[:, 4], hz + x[:, 5]], 1), np.exp(x[:, 6])
    def cost(x, parts=False):
        n = len(x); R, o, k = pose(x); w = lambda p: place(R, o, k, np.atleast_2d(p)); c = {}; P = w(pts); _, _, SL_, SR_, _ = solid.trunk(rig, n); F = lambda q: U.F(((q - o[:, None]) @ R) / k[:, None, None]) * k[:, None]
        c['trunk'] = cost_in(deep(body.torso, P, .0015), ref); c['legs'] = cost_in(deep(body.legs, P, .0015), ref); h = 0.
        for v in q_.looks: _, Hv, *_ = solid.trunk(rig, n, 0., np.radians(np.broadcast_to(v, (n, 3)))); h = np.maximum(h, cost_in(deep(body.head, back(Hv, P), .006), ref))
        c['head'] = h; c['on the body'] = (np.maximum(0, body.torso(w(behind)).min(1) - .006 * H) / (.010 * H)) ** 2; tr_ = 0.; sw = np.array([-1.2, -.8, -.4, 0, .4, .8, 1.2]); ra = np.r_[rR[0](np.linspace(0, 1, 6)[2:]), rR[1](np.linspace(0, 1, 7)[1:6])]
        for key in U.pluck:
            p = w(U.pluck[key])[:, 0] + mv(R, np.broadcast_to(off, (n, 3))); D = np.linalg.norm(p - SR_, axis=1) / La; tr_ = tr_ + (np.maximum(0, D - .95) / .04) ** 2 + (np.maximum(0, .36 - D) / .05) ** 2; f = []
            for s_ in sw: E = elbow(SR_, p, a1, a2, poleR, np.full(n, s_)); q = np.concatenate([segment(SR_, E, 6)[:, 2:], segment(E, p, 7)[:, 1:6]], 1); f.append(.4 * (np.maximum(0, ra - F(q)).max(1) / .006) ** 2 + .5 * s_ * s_ + .3 * bend_cost(angle(p - E, mv(R, np.broadcast_to(fr, (n, 3)))), 45.) + .1 * (np.maximum(0, .7 * rR[1](.5) - body.torso(q[:, 4:])).max(1) / .01) ** 2)
            tr_ = tr_ + np.min(f, 0)
        c['picking arm'] = tr_
        for name, key, wt in (('low frets', (3, 2), 1.), ('middle', (3, 7), 1.), ('high frets', (2, 14), .5)): s_ = w(U.stop[key])[:, 0]; p = s_ + mv(R, np.broadcast_to(lw, (n, 3))); D = np.linalg.norm(p - SL_, axis=1) / La; c['reach ' + name] = wt * ((np.maximum(0, D - .95) / .03) ** 2 + (np.maximum(0, .34 - D) / .05) ** 2); c['hand at face ' + name] = .5 * wt * (np.maximum(0, .02 * H - body.head(segment(p, s_, 4))).max(1) / (.01 * H)) ** 2
        c['like people'] = .15 * (((x - x0) / sd) ** 2).sum(1); return {a: v[0] for a, v in c.items()} if parts else sum(c.values())
    x, f = solid.search(cost, x0, sd, seed=seed); R, o, k = pose(x[None]); return mat(R[0], o[0]), float(k[0]), {a: round(float(v), 2) for a, v in cost(x[None], True).items() if v > .02}, x


def lap(rig, body, cloud, U, size, G0, spread=.20):
    """a guitar on the right thigh of somebody who sits: from where it was laid (G0), turned and moved a little until neither chest, thighs, head nor the hand at the high frets go through it"""
    H = rig.H; La = rig.arm; a1, a2 = rig.meta['arm']; pts = U.pts; LA, LB, lr, _ = sitting(rig, cloud, spread); rR = radii(rig, cloud, 'R'); hl = sum(rig.meta['fingers']['L'][2]) + np.linalg.norm(rig.palm['L'][:3, 3]); lw = np.array([.45, 0, -.65]) * hl; ms = rig.meta['scale']; pr = np.linalg.norm(rig.palm['R'][:3, 3]); fr = nrm(np.array([.70, .35, -.40])); off = np.array([-.050, -.012, .055]) * ms * 1.2 - fr * pr; pole = nrm(np.array([-.75, .35, -.55])); sd = np.r_[np.radians([5., 5., 5.]), np.array([.02, .02, .02]) * H]; ref = .003; low = pts[pts[:, 0] > 0]
    def pose(x): return rotvec(x[:, :3]) @ G0[:3, :3], G0[:3, 3] + x[:, 3:]
    def cost(x, parts=False):
        n = len(x); R, o = pose(x); k = np.full(n, size); w = lambda p: place(R, o, k, np.atleast_2d(p)); c = {}; P = w(pts); leg = capsules(P, LA, LB, lr); _, _, SL_, SR_, _ = solid.trunk(rig, n); F = lambda q: U.F(((q - o[:, None]) @ R) / k[:, None, None]) * k[:, None]
        c['trunk'] = cost_in(deep(body.torso, P, .0015), ref); c['legs'] = cost_in(np.maximum(0, .001 - leg), ref); c['on the thigh'] = (np.maximum(0, leg.min(1) - .004) / .006) ** 2; h = 0.
        for v in style.of('hang').looks: _, Hv, *_ = solid.trunk(rig, n, 0., np.radians(np.broadcast_to(v, (n, 3)))); h = np.maximum(h, cost_in(deep(body.head, back(Hv, P), .006), ref))
        c['head'] = h; tr_ = 0.; ra = np.r_[rR[0](np.linspace(0, 1, 6)[2:]), rR[1](np.linspace(0, 1, 7)[1:6])]
        for key in U.pluck:
            p = w(U.pluck[key])[:, 0] + mv(R, np.broadcast_to(off, (n, 3))); D = np.linalg.norm(p - SR_, axis=1) / La; tr_ = tr_ + (np.maximum(0, D - .95) / .04) ** 2 + (np.maximum(0, .36 - D) / .05) ** 2; f = []
            for s_ in np.linspace(-1.2, 1.2, 7): E = elbow(SR_, p, a1, a2, pole, np.full(n, s_)); q = np.concatenate([segment(SR_, E, 6)[:, 2:], segment(E, p, 7)[:, 1:6]], 1); f.append(.4 * (np.maximum(0, ra - F(q)).max(1) / .006) ** 2 + .5 * s_ * s_ + .3 * bend_cost(angle(p - E, mv(R, np.broadcast_to(fr, (n, 3)))), 45.))
            tr_ = tr_ + np.min(f, 0)
        c['picking arm'] = tr_
        for name, key, wt in (('low frets', (3, 2), 1.), ('middle', (3, 7), 1.)): p = w(U.stop[key])[:, 0] + mv(R, np.broadcast_to(lw, (n, 3))); D = np.linalg.norm(p - SL_, axis=1) / La; c['reach ' + name] = wt * ((np.maximum(0, D - .95) / .03) ** 2 + (np.maximum(0, .34 - D) / .05) ** 2)
        c['like people'] = .15 * ((x / sd) ** 2).sum(1); return {a: v[0] for a, v in c.items()} if parts else sum(c.values())
    x, f = solid.search(cost, np.zeros(6), sd, seed=3); R, o = pose(x[None]); return mat(R[0], o[0]), {a: round(float(v), 2) for a, v in cost(x[None], True).items() if v > .02}, x


class Around:
    """keeps an arm out of something while the elbow looks for its place: F(p) distance to it, p (n,m,3) in armature space at the same frames"""
    def __init__(s, rig, cloud, side, F, weight=1., to=.92, frm=.2, thin=1.): u, f = radii(rig, cloud, side); s.F, s.w = F, weight; s.u, s.f = np.linspace(frm, 1, 5), np.linspace(.16, to, 6); s.r = np.r_[u(s.u), f(s.f)] * thin
    def deep(s, S, E, W): P = np.concatenate([S[..., None, :] * (1 - s.u[:, None]) + E[..., None, :] * s.u[:, None], E[..., None, :] * (1 - s.f[:, None]) + W[..., None, :] * s.f[:, None]], -2); return np.maximum(0, s.r - s.F(P)).max(-1)
    def avoid(s, S, W): return lambda E: np.minimum(40, s.w * (s.deep(S, E, W) / .006) ** 2)


def guard(p, acting, v):
    """the head's turn against the chest (rotation vectors v (n,3), shared by the neck's bones), taken back where chin, snout or hair would touch the instrument in hand"""
    from scipy.ndimage import minimum_filter1d
    from .tracks import RATE, smooth, window
    from .body import NECK
    P, T = p.P, p.T; H = p.rig.H; st = style.of('hang'); k = np.ones(p.n); base0 = {b: P.R.get(b) for b, _ in NECK}; iM = np.linalg.inv(p.rig.M[p.rig.i['head']]); grid = np.array([1., .85, .7, .55, .4, .25, .1, 0.]); neutral = np.zeros((p.n, 3))
    for a in acting:
        if not hasattr(a, 'unit') or not hasattr(a, 'X'): continue
        j = np.arange(0, len(a.i), 4); held = (a.t[j] > a.q.a - .3) & (a.t[j] < a.q.b + .3); j = j[held]
        if not len(j): continue
        i = a.i[j]; u = a.unit; q = place(a.X[j, :3, :3], a.X[j, :3, 3], np.full(len(j), a.inst.scale), u.pts[::2]); rest_v = np.broadcast_to(a.hold, (p.n, 3)) if hasattr(a, 'hold') else neutral; neutral = np.where(((T > a.q.a - .3) & (T < a.q.b + .3))[:, None], rest_v, neutral); ok = np.zeros((len(grid), len(j)))
        for g, s_ in enumerate(grid):
            for b, _ in NECK: (P.R.pop(b, None) if base0[b] is None else P.set(b, base0[b]))
            P._w = {}; w = neutral + (v - neutral) * s_
            for b, c in NECK: P.turn(b, rotvec(w * c))
            ok[g] = deep(p.solid.head, back(P.fk('head')[i] @ iM, q), st.gap * H).max(1)
        good = ok <= np.maximum(.0005, ok.min(0) + .0005); m = grid[good.argmax(0)]; f = np.interp(np.arange(p.n), i, m, left=1., right=1.); k = np.minimum(k, f)
    for b, _ in NECK: (P.R.pop(b, None) if base0[b] is None else P.set(b, base0[b]))
    P._w = {}; n = int(st.ahead * RATE); k = smooth(minimum_filter1d(k, 2 * n + 1), .5 * st.ahead); p.report['head held back'] = f'{100 * (k < .95).mean():.0f} % of the time, least {k.min():.2f}'; return neutral + (v - neutral) * k[:, None]
