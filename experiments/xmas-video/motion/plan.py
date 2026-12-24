"""One Player per character: notes in, baked curves out. Every kind of playing is a class acts.PLAY[kind](player, stint) that fills hands, tools and moving parts."""
import numpy as np
from . import ik, hands, style, place, body as bd, score
from .ik import nrm, mv, tr, rotvec, basis, mat
from .tracks import ease, path, smooth, window, join, noise, rng, grid, Pulse, RATE
SEATED = {'violin', 'viola', 'cello', 'piano', 'organ', 'drumkit'}; STATIC = {'piano', 'organ', 'drumkit', 'timpani', 'glock', 'chimes', 'bassdrum', 'cymbals'}


class Stint:
    """one instrument in hand: roles, their notes, from when to when it is held (a, b), and when it is played"""
    def __init__(s, kind, roles, notes, a, b): s.kind, s.roles, s.notes, s.a, s.b = kind, roles, notes, a, b; s.look = roles[0]['look'] if roles else 0; s.place = roles[0]['place'] if roles else None; s.t0 = min((n['t'] for n in notes), default=a); s.t1 = max((n['end'] for n in notes), default=b); s.spans = join([(n['t'], max(n['end'], n['t'] + .2)) for n in notes], 1.6)


class Player:
    def __init__(s, show, info, char):
        import cast
        s.show, s.info, s.char, s.name, s.kind = show, info, char, info['name'], info['kind']; s.rig = ik.Rig.of(char); s.T = show.T; s.n = len(s.T); s.objs, s.parts, s.strings, s.extra, s.report = {}, {}, {}, {}, {}
        s.cloud = place.cloud(char); s.body = bd.Body(s.rig, s.T, show.pulse, s.name); s.contact = np.full((s.n, 3), np.nan); s.gaze = []; s.groove = 1.
        N = cast.notes(show.P, show.C, s.name); ch = sorted((c for c in show.C['changes'] if c['char'] == s.name), key=lambda c: c['t0']); s.changes = ch; R = cast.roles(show.C, s.name); s.stints = []; a = -5.
        for i in range(len(ch) + 1 if R else 0):
            b = ch[i]['t0'] if i < len(ch) else s.T[-1] + 5; k = ch[i]['from'] if i < len(ch) else ch[-1]['to'] if ch else next(r for r in R if r.get('hand') != 'R')['instrument']
            rr = [r for r in R if a - .3 <= r['t0'] <= b + .3 and (r['instrument'] == k or r.get('hand') == 'R')]; s.stints.append(Stint(k, rr, [dict(n, role=r['part'], chair=r['chair']) for r, n in N if any(r is q for q in rr)], a, b)); a = ch[i]['t1'] if i < len(ch) else a
        if not R: s.stints = [Stint('baton', [], [], -5., s.T[-1] + 5)]
        from . import changes as CH; CH.retime(s)
    @property
    def solid(s):
        """the body as a solid (solid.py), made when somebody asks"""
        if getattr(s, '_solid', None) is None: from .solid import Solid; s._solid = Solid.of(s.char, s.rig)
        return s._solid
    def places(s):
        """the character's place in the world for every frame"""
        import stage_plan as SP
        from . import changes as CH
        n, T = s.n, s.T; pos, yaw = np.zeros((n, 3)), np.zeros(n); s.walks = []
        for q in s.stints: p = q.place or s.info['home']; z = SP.floor_z(*p['pos']); z = (z if z is not None else SP.LEVEL[p['riser']]) + (s.show.podium_z if s.name == 'santa' else 0.); q.pos = np.array([*p['pos'], z]); q.yaw = np.arctan2(p['face'][0], -p['face'][1])
        for i, q in enumerate(s.stints): m = T >= (s.changes[i - 1]['t0'] if i else -9); pos[m], yaw[m] = q.pos, q.yaw
        for i, c in enumerate(s.changes):
            if np.linalg.norm(s.stints[i + 1].pos[:2] - s.stints[i].pos[:2]) > .05: CH.walk(s, pos, yaw, c)
        s.pos, s.yaw = pos, yaw; s.world = mat(rotvec(np.outer(yaw, [0, 0, 1.])), pos); return s.world
    def bake(s):
        """everything together"""
        from . import acts, rest
        T, n, rig, B = s.T, s.n, s.rig, s.body; s.places()
        for q in s.stints:
            if q.kind in SEATED: B.sit = np.maximum(B.sit, window(T, [(q.a, q.b)], .9))
            B.play = np.maximum(B.play, window(T, q.spans, .5, .8))
        acting = [acts.PLAY[q.kind](s, q) for q in s.stints]             # .body() before the trunk is built, .hands() after
        for q in acting: q.body()
        from . import changes as CH; CH.prepare(s, acting)
        from . import vary; B.vary = vary.of(s); B.calm = 1 - window(T, [(c['t0'] - .2, c['t1'] + .2) for c in s.changes], .9); B.near = window(T, [(q.a, q.b) for q in s.stints if q.kind in ('violin', 'viola', 'cello', 'dbass')], .8); B.planted = window(T, [(q.a, q.b) for q in s.stints if q.kind == 'dbass'], .8); B.groove(s.groove, s.show.loud); P = s.P = B.build(getattr(s, 'foot_plan', None)); s.H = {k: [v[0], v[1], np.broadcast_to(v[2], (n, 3)).copy()] for k, v in bd.idle_hands(rig, P, s.name, T, B.sit).items()}
        idle0 = {x: [np.array(v) for v in s.H[x]] for x in 'LR'}
        for q in acting: q.hands()
        twice = [q for q in acting if getattr(q, 'sees', False)]           # hands before a big face: where the head goes follows the hands, so look first, then place them again
        if twice:
            K = {b: P.R[b].copy() for b, _ in bd.NECK if b in P.R}; E = {b: v.copy() for b, v in P.R.items() if b.startswith('eye')}; g = len(s.gaze); acts.look(s, acting); B.head(s.world, s.look_at, s.head_at); H = P.fk('head') @ np.linalg.inv(rig.M[rig.i['head']]); [P.R.pop(b, None) for b, _ in bd.NECK]; [P.R.pop(b) for b in list(P.R) if b.startswith('eye')]; P.R.update(K); P.R.update(E); P._w = {}
            for q in twice:
                q.head_now = H[q.i]; m = q.i[(q.t >= q.q.a) & (q.t < q.q.b)]
                for x in 'LR':
                    for k in range(3): s.H[x][k][m] = idle0[x][k][m]
                q.hands()
            del s.gaze[g:]
        acts.changes(s, acting); acts.look(s, acting); B.head(s.world, s.look_at, getattr(s, 'head_at', None), (lambda v: rest.guard(s, acting, v)) if any(hasattr(q, 'unit') for q in acting) else None); s.arms = {}
        for x in 'LR': M, Q, pole = s.H[x]; s.arms[x] = ik.limb(P, x, M[:, :3, 3], M[:, :3, :3], pole); ik.set_fingers(P, x, Q)
        from . import sleeves; sleeves.clear(s, acting)
        s.legs = B.legs(getattr(s, 'foot_plan', None)); [q.finish() for q in acting]; acts.face(s, acting); o = s.out(); o['checks'] = s.checks(acting); return o
    def checks(s, acting):
        """numbers about the finished motion: contacts per act, reach, wrists, speeds and jumps"""
        P = s.P; o = {}; dt = 2 / RATE
        for a in acting: o.update({(a.q.kind, round(a.q.t0, 1), k): v for k, v in a.measure().items()})
        for w in s.swaps + s.walkers: o.update(w.measure())
        for x in 'LR':
            r = s.arms[x]; o['arm', x, 'miss'] = (s.T[::2], r['miss'][::2]); o['arm', x, 'bend'] = (s.T[::2], r['bend'][::2]); o['arm', x, 'twist'] = (s.T[::2], np.abs(r['twist'])[::2]); w = P.fk(f'wrist.{x}')[::2, :3, 3]; v = np.linalg.norm(np.diff(w, axis=0), axis=1) / dt; o['arm', x, 'speed'] = (s.T[2::2], v); e = r['elbow'][::2]; o['arm', x, 'elbow speed'] = (s.T[2::2], np.linalg.norm(np.diff(e, axis=0), axis=1) / dt)
            for b in ('wrist', 'upperarm01', 'lowerarm01', 'lowerarm02'): R = P.fk(f'{b}.{x}')[::2, :3, :3]; o['turn', x, b] = (s.T[2::2], np.degrees(np.linalg.norm(ik.logvec(tr(R[:-1]) @ R[1:]), axis=1)))
            q = np.stack([ik.logvec(tr(P.R[f'finger{f}-{j}.{x}'][::2][:-1]) @ P.R[f'finger{f}-{j}.{x}'][::2][1:]) for f in range(1, 6) for j in (1, 2, 3)], 1); o['turn', x, 'fingers'] = (s.T[2::2], np.degrees(np.linalg.norm(q, axis=-1)).max(1)); r = s.legs[x]; o['leg', x, 'miss'] = (s.T[::2], r['miss'][::2])
        H = P.fk('head')[::2, :3, :3]; o['turn', '', 'head'] = (s.T[2::2], np.degrees(np.linalg.norm(ik.logvec(tr(H[:-1]) @ H[1:]), axis=1))); return o
    def out(s):
        """the arrays the show plays back"""
        P, r, n = s.P, s.rig, s.n; names = list(P.R); q = np.stack([ik.quat(P.R[b]) for b in names], 1); sg = np.where((q[1:] * q[:-1]).sum(-1) < 0, -1., 1.); q[1:] *= np.cumprod(sg, 0)[..., None]; W = s.world; w = lambda p: ik.apply(W, p); pack = lambda M: np.concatenate([M[:, :3, 3], ik.quat(M[:, :3, :3])], 1)
        knuck = lambda x: w(np.mean([P.fk(f'finger{f}-1.{x}')[:, :3, 3] for f in (2, 3, 4, 5)], 0)); tip = lambda x: w(np.mean([ik.apply(P.fk(f'finger{f}-3.{x}'), np.broadcast_to(r.tip[x, f], (n, 3))) for f in (2, 3, 4)], 0)); H = P.fk('head') @ np.linalg.inv(r.M[r.i['head']]); at = lambda v: w(ik.apply(H, np.broadcast_to(np.asarray(v, float), (n, 3))))
        pts = dict(head=at([0, r.meta['nose'][1] * .6, r.head('eye.L')[2] - .02 * r.H]), chin=at(r.meta['chin']), hand_l=knuck('L'), hand_r=knuck('R'), tip_l=s.extra.get('tip_l', tip('L')), tip_r=s.extra.get('tip_r', tip('R')), contact=s.contact, chest=w(P.fk('spine01')[:, :3, 3]), feet=w(.5 * (P.fk('foot.L')[:, :3, 3] + P.fk('foot.R')[:, :3, 3])))
        return dict(bones=names, quat=q.astype('f4'), root=mv(r.M[r.i['root']][:3, :3].T, P.loc).astype('f4'), world=pack(W), face=s.facec.astype('f4'), points={k: v.astype('f4') for k, v in pts.items()}, objs={k: pack(v) for k, v in s.objs.items()}, parts=s.parts, strings=s.strings, sit=s.body.sit.astype('f4'), sash=dict(s.sash.data, rows=s.sash.rows) if getattr(s, 'sash', None) else None)
