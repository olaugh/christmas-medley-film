"""The players on stage, posed at any time:   S = Show(P, C, names=None);  S.apply(t);  S.points(name)
Characters come from build/xmas-anim/assets/<name>.blend; where one is missing, a mannequin of base_test.py stands in. The curves are cached in build/xmas-anim/motion/ under a hash of the score, cast, style, code and the character's file."""
import hashlib, json, math, os, pickle, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [p for p in (str(HERE.parent),) if p not in sys.path]
import bpy
from mathutils import Matrix, Vector, Quaternion
import base, instruments as ins
from . import ik, score, plan, place, tracks, changes, blinks
OUT = HERE.parents[2] / 'build/xmas-anim'; CACHE = OUT / 'motion'; MANNEQUIN = dict(santa='santa', mrs_claus='lady', rudolph='reindeer', elf='elf', reindeer='reindeer')


def digest(*files): h = hashlib.sha1(); [h.update(Path(f).read_bytes()) for f in files if Path(f).exists()]; return h.hexdigest()[:12]


class Show:
    def __init__(s, P, C, names=None, mannequins=False, verbose=True, cache=True):
        s.C = C; s.P = score.written(P); s.T = tracks.grid(P['duration']); s.pulse = tracks.Pulse(s.P, s.T); a = np.load(OUT / 'audio.npz'); s.loud = np.interp(s.T, np.arange(len(a['loud_slow'])) / 30, a['loud_slow']); s.fast = np.interp(s.T, np.arange(len(a['loud'])) / 30, a['loud']); s.podium_z = .20
        s.I, s.tools, s.straps, s.D, s.cloned, s.players, s._last, s._own, s._vis = {}, {}, {}, {}, {}, {}, {}, {}, None; s.names = [c['name'] for c in C['characters'] if names is None or c['name'] in names]; s.chars = {}; s.root = bpy.data.collections.new('MOTION'); bpy.context.scene.collection.children.link(s.root); s.verbose = verbose; code = digest(*sorted(HERE.glob('*.py')), HERE.parent / 'instruments.py', HERE.parent / 'instruments_geo.py', HERE.parent / 'cast.py', OUT / 'audio.npz', OUT.parent / 'xmas-overlay/fingering.json', OUT.parent / 'xmas-overlay/edits.json') + P['source_hash'] + hashlib.sha1(json.dumps(C, sort_keys=True).encode()).hexdigest()[:10]
        for c in C['characters']:
            if c['name'] not in s.names: continue
            f = OUT / 'assets' / (c['name'] + '.blend'); t = time.time()
            if f.exists() and not mannequins: ch = base.load(c['name'], link_to=s.root); sig = digest(f)
            elif c['kind'] == 'reindeer' and (OUT / 'assets/blitzen.blend').exists(): ch = base.load('blitzen', link_to=s.root); ch.name = n = c['name']; sig = 'as-blitzen' + digest(OUT / 'assets/blitzen.blend')       # not built yet: another reindeer stands in
            else:
                import base_test as BT
                m = MANNEQUIN[c['kind']]; ch = base.make_body(m, *BT.SPEC[m]); BT.dress(ch, m) if m != 'reindeer' else None; ch.name = c['name']; sig = 'mannequin' + digest(HERE.parent / 'base.py', HERE.parent / 'base_test.py')
            s.chars[c['name']] = ch; blinks.dress(ch); n = c['name']; s._now = n; s._own[n] = []; path = CACHE / f'{n}-{hashlib.sha1((code + sig).encode()).hexdigest()[:14]}.pkl'; pl = plan.Player(s, c, ch); s.players[n] = pl
            if cache and path.exists():
                d = pickle.loads(path.read_bytes()); s.rebuild(pl, d)
            else:
                d = pl.bake(); d['made'] = s._made(n); CACHE.mkdir(parents=True, exist_ok=True); [q.unlink() for q in CACHE.glob(n + '-*.pkl')]; tmp = path.with_suffix(f'.{os.getpid()}'); tmp.write_bytes(pickle.dumps(d, 4)); os.replace(tmp, path)
            s.D[n] = d; s._bones(n)
            if verbose: print(f'motion: {n} {time.time() - t:.1f} s', flush=True)
        s._frame = {}
    # -- things people hold or play; built once, by key
    def instrument(s, key, kind, variant=0, scale=1.):
        if key not in s.I: I = ins.build(kind, variant, scale, ); s.I[key] = I; (s.I.__setitem__(key + '.bow', I.bow) if getattr(I, 'bow', None) else None); s._own[s._now].append(('instrument', key, kind, variant, scale))
        return s.I[key]
    def tool(s, key, kind, variant=0, scale=1.): return s.instrument(key, kind, variant, scale)
    def prop(s, key, maker, *a):
        """a small extra thing (props.py), as a footrest"""
        if key not in s.I: from . import props; s.I[key] = props.MAKE[maker](*a); s._own[s._now].append(('prop', key, maker, *a))
        return s.I[key]
    def adjust(s, key, part, M):
        """set a part of an instrument to suit its player for good (the height and place of a bench); M: 16 numbers, in the unscaled instrument's space"""
        I = s.I[key]; M = [float(v) for v in np.ravel(M)]; I.rest[part] = Matrix([M[k:k + 4] for k in range(0, 16, 4)]); I.parts[part].matrix_basis = I.rest[part]; s._own[s._now].append(('adjust', key, part, M))
    def stand(s, key, how, k):
        """set a standing instrument to its player where one part is not enough (stands.STAND: heights, the drummer's stool and snare)"""
        from . import stands
        if (key, how) not in s.straps: s.straps[key, how] = k; stands.STAND[how](s.I[key], **k); s._own[s._now].append(('stand', key, how, k))
    def strap(s, key, I, G, cloud, rig):
        """a strap from the horn over the left shoulder and round the back, laid on the clothes; it moves with the guitar"""
        if key in s.straps: return
        from scipy.spatial import ConvexHull
        iG = np.linalg.inv(G); A, B = (np.array(G @ np.array(I.at(q)))[:3, 3] for q in ('strap_a', 'strap_b')); nk, sh = rig.head('neck01'), rig.head('upperarm01.L'); S = nk * .45 + sh * .55; n = np.cross(A - S, B - S); n /= np.linalg.norm(n); e = ik.nrm(A - B); f = np.cross(n, e); T = np.vstack([cloud['torso']]); d = (T - S) @ n; L = T[np.abs(d) < .022 * rig.H]; p2 = np.c_[(L - S) @ e, (L - S) @ f]; h = p2[ConvexHull(p2).vertices]; c = h.mean(0); a2, b2 = np.array([(A - S) @ e, (A - S) @ f]), np.array([(B - S) @ e, (B - S) @ f]); s2 = np.zeros(2)
        h = h + ik.nrm(h - c) * .007; ang = lambda q: np.arctan2(q[1] - c[1], q[0] - c[0]); a0, a1, a_s = ang(a2), ang(b2), ang(s2); way = 1 if ((a_s - a0) % (2 * np.pi)) < ((a1 - a0) % (2 * np.pi)) else -1; span = ((a1 - a0) * way) % (2 * np.pi); H = np.array([ang(q) for q in h]); k = ((H - a0) * way) % (2 * np.pi); o = np.argsort(k); o = [i for i in o if .12 < k[i] < span - .12]; q = np.vstack([a2, h[o], b2]); w = np.array([S + e * x + f * y for x, y in q]); nn = np.array([e * x + f * y for x, y in ik.nrm(q - c)])
        s.sew(key, [tuple(iG[:3, :3] @ v + iG[:3, 3]) for v in w], [tuple(iG[:3, :3] @ v) for v in nn])
    def sew(s, key, pts, normals): I = s.I[key]; o = ins.strap(pts, normals, width=.05 * max(.6, I.scale), kind=1 if I.variant == 0 else 0, name=f'{I.name}.strapband', parent=I.root); s.straps[key] = o; I.objs.append(o); s._own[s._now].append(('strap', key, pts, normals))
    def _made(s, n): return list(s._own[n])
    def rebuild(s, pl, d):
        """the same things again from a cached plan"""
        for how, *a in d['made']: dict(instrument=s.instrument, strap=s.sew, prop=s.prop, adjust=s.adjust, stand=s.stand)[how](*a)
    def _bones(s, n):
        d, ch = s.D[n], s.chars[n]; pb = ch.arm.pose.bones; d['pb'] = [pb[b] for b in d['bones']]; d['order'] = [k for k in d['objs']]
        for b in pb: b.rotation_mode = 'QUATERNION'
        ch.arm.rotation_mode = 'QUATERNION'
        me = [o for o in [ch.body] + ch.extras if o and o.type == 'MESH' and o.data.shape_keys]; d['keys'] = me
    # -- playback
    def apply(s, t, names=None):
        x = min(max(float(t), 0.), s.T[-1] - 1e-6) * tracks.RATE; i = int(x + 1e-6); u = x - i; u = 0. if u < 1e-4 else u; j = min(i + 1, len(s.T) - 1)
        for n in names or s.names: s._apply(n, i, j, u)
        s.t = t; bpy.context.view_layer.update()
    def _mix(s, A, i, j, u): return A[i] if not u else A[i] * (1 - u) + A[j] * u
    def _mixq(s, A, i, j, u):
        q = A[i]
        if u: r = A[j]; q = q * (1 - u) + np.where((q * r).sum(-1, keepdims=True) < 0, -r, r) * u; q = q / np.linalg.norm(q, axis=-1, keepdims=True)
        return q
    def _matrix(s, A, i, j, u): p = s._mix(A[:, :3], i, j, u); q = s._mixq(A[:, 3:], i, j, u); M = Quaternion([float(v) for v in q]).to_matrix().to_4x4(); M.translation = [float(v) for v in p]; return M
    def _apply(s, n, i, j, u):
        d, ch = s.D[n], s.chars[n]; ch.arm.matrix_world = s._matrix(d['world'], i, j, u); Q = s._mixq(d['quat'], i, j, u)
        for b, q in zip(d['pb'], Q.tolist()): b.rotation_quaternion = q
        ch.arm.pose.bones['root'].location = [float(v) for v in s._mix(d['root'], i, j, u)]; f = [float(v) for v in s._mix(d['face'], i, j, u)]; ch.set_mouth(*f[:4]); ch.set_lids(f[4], f[5]); ch.brow(*f[6:9]); blinks.cheeks(ch, f); ch.sit(float(s._mix(d['sit'], i, j, u)))
        for k, A in d['objs'].items(): s.I[k].root.matrix_world = s._matrix(A, i, j, u)
        changes.play(s, d, i, j, u)
        for (key, how, *arg), A in d['parts'].items(): s._part(key, how, arg, float(s._mix(A, i, j, u)))
        for key, (stop, amp) in d['strings'].items():
            I = s.I[key]
            for k in range(stop.shape[1]):
                v = (int(stop[i, k]) if stop.dtype.kind == 'i' else round(float(s._mix(stop, i, j, u)[k]), 3), float(amp[i, k]) if amp[i, k] > 2e-5 else 0.); c = (key, k)
                if s._last.get(c) == v and not v[1]: continue
                s._last[c] = v; I.set_string(k + 1, v[0], v[1], (i + u) / tracks.RATE * 2 * math.pi * 11.3 + k * 1.7)
    def _part(s, key, how, arg, v):
        c = (key, how, *arg); v = round(v, 4)
        if s._last.get(c) == v: return
        s._last[c] = v; I = s.I[key]
        if how == 'flash': I.flash(arg[0], v)
        elif how == 'press': I.press(arg[0], v, *arg[1:])
        elif how == 'swing': I.swing(arg[0], v, *arg[1:])
        elif how == 'hat': I.hat(v)
        elif how == 'beat': I.beat(v, arg[0])
        elif how == 'step': I.step(arg[0], v)
        elif how == 'slide': I.move(arg[0], Matrix.Translation((0, 0, v)))
        elif how == 'hide': I.hide(v > .5 or s._vis is not None and key.split('.')[0] not in s._vis)
    def objects(s, n): return list(s.chars[n].objects) + [o for k, I in s.I.items() if k.split('.')[0] == n for J in (I, getattr(I, 'bow', None)) if J for o in J.objs]
    def visible(s, names):
        s._vis = set(names); s._last = {k: v for k, v in s._last.items() if k[1] != 'hide'}
        for n in s.names: s.chars[n].hide(n not in s._vis)
        for k, I in s.I.items(): I.hide(k.split('.')[0] not in s._vis)
    def points(s, n):
        """world positions for the pose last applied (DESIGN.md)"""
        d = s.D[n]; x = min(max(float(s.t), 0.), s.T[-1]) * tracks.RATE; i = min(int(x + 1e-6), len(s.T) - 1); o = {}
        for k, A in d['points'].items(): v = A[i]; o[k] = None if np.isnan(v).any() else tuple(float(q) for q in v)
        for k in ('tip_l', 'tip_r'): o[k] = o[k] or o['hand_' + k[-1]]
        o['instr'] = [tuple(I.root.matrix_world @ Vector(q)) for k, I in s.I.items() if k in d['objs'] and k.count('.') == 2 and k.split('.')[0] == n for q in s.box(k)] ; return o
    def box(s, k):
        if k not in s.cloned:
            I = s.I[k]; W = I.root.matrix_world.inverted(); P = np.array([W @ o.matrix_world @ Vector(c) for o in I.objs if o.type == 'MESH' for c in o.bound_box]); a, b = P.min(0), P.max(0); s.cloned[k] = [(x, y, z) for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])]
        return s.cloned[k]
