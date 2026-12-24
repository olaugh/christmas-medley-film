"""director_standins.py - simple dolls with the real instruments, for everybody `motion` can't animate yet. The same interface as motion.show.Show (DESIGN.md, "Notes: director.py").
Their hands go to the true places on strings, keys and drums at the true times, so that cameras and edit can be judged with the music. Nothing here is meant for the film."""
import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
from mathutils import Matrix, Vector
import cast as K
V = Vector; T = lambda *p: Matrix.Translation(p)
HEIGHT = dict(santa=1.75, mrs_claus=1.6, elf=1.15, reindeer=1.7, rudolph=1.7); SMALL = dict(violin=.75, viola=.72, cello=.70, dbass=.8, egtr=.72, bassgtr=.8, nylon=.75, sleigh=.8)
SIT = ('violin', 'viola', 'cello', 'piano', 'organ', 'drumkit'); HELD = ('egtr', 'bassgtr', 'nylon', 'violin', 'viola', 'cello', 'dbass'); TUNE = dict(violin=(76, 69, 62, 55), viola=(69, 62, 55, 48), cello=(57, 50, 43, 36), dbass=(43, 38, 33, 28))
VOWEL = dict(a=(.9, 1.1), e=(.5, 1.3), i=(.3, 1.4), o=(.8, .7), u=(.4, .5)); LEVEL = (0., .40, .95, 1.20)
ease = lambda u: (lambda u: u * u * (3 - 2 * u))(min(1., max(0., u)))


def mat(name, rgb, rough=.7):
    m = bpy.data.materials.get('SI_' + name)
    if not m: m = bpy.data.materials.new('SI_' + name); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*rgb, 1); b.inputs['Roughness'].default_value = rough
    return m
def ball(name, r, m, seg=24, squash=(1, 1, 1)):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, seg, endpoint=False), np.linspace(0, np.pi, seg // 2 + 1)); P = np.stack([np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), np.cos(v)], -1).reshape(-1, 3) * r * np.array(squash); return mesh(name, P, seg, seg // 2 + 1, m)
def lathe(name, prof, m, seg=24): u = np.linspace(0, 2 * np.pi, seg, endpoint=False); return mesh(name, np.array([[r * math.cos(a), r * math.sin(a), z] for z, r in prof for a in u]), seg, len(prof), m)
def mesh(name, P, seg, rows, m):
    F = [(i * seg + j, (i + 1) * seg + j, (i + 1) * seg + (j + 1) % seg, i * seg + (j + 1) % seg) for i in range(rows - 1) for j in range(seg)]; me = bpy.data.meshes.new('SI_' + name); me.from_pydata([tuple(p) for p in P], [], F); me.materials.append(m); me.shade_smooth(); return me
def stick(name, r, m): return lathe(name, [(0, 0), (0, r), (1, r), (1, 0)], m, 12)


class Doll:
    def __init__(s, show, c):
        s.S, s.c, s.name, s.H = show, c, c['name'], HEIGHT[c['kind']]; s.objs = []; s.tools = {}; s.R = K.roles(show.C, s.name); H = s.H; big = H > 1.4; s.hr = H * (.115 if big else .155); kind = c['kind']; hue = (c['variant'] * .37 + .1) % 1; import colorsys
        suit = dict(santa=(.45, .01, .01), mrs_claus=(.40, .02, .05), rudolph=(.10, .22, .12), reindeer=(.10, .13, .25)).get(kind) or colorsys.hsv_to_rgb(hue, .75, .28); skin = (.20, .10, .05) if kind in ('reindeer', 'rudolph') else [(.62, .38, .26), (.30, .16, .09), (.48, .28, .17)][c['variant'] % 3]
        a, b = mat(f'suit{s.name}', suit), mat(f'skin{kind}{c["variant"] % 3}', skin); q = s.obj; s.torso = q(lathe('torso', [(0, 0), (0, .12 * H), (.30 * H, .125 * H * (1.25 if kind == 'santa' else 1)), (.55 * H, .10 * H), (.68 * H, .05 * H), (.70 * H, 0)], a)); s.head = q(ball('head', s.hr, b, squash=(1, 1.02, 1.08)))
        s.face = [q(ball('eye', s.hr * .13, mat('eye', (.01, .01, .012), .2))) for _ in 'LR'] + [q(ball('nose', s.hr * (.30 if kind == 'rudolph' else .2), mat('red', (.8, .01, .01), .3) if kind == 'rudolph' else b))]; s.mouth = q(ball('mouth', s.hr * .22, mat('mouth', (.12, .01, .015))))
        s.hat = q(lathe('hat', [(0, s.hr * 1.02), (.25 * s.hr, s.hr * .98), (1.6 * s.hr, 0)], a if kind != 'santa' else mat('red2', (.5, .01, .01)))) if kind in ('elf', 'santa') else None; s.ant = [q(lathe('antler', [(0, 0), (0, .02), (.32, .008), (.33, 0)], mat('horn', (.35, .24, .13)))) for _ in 'LR'] if kind in ('reindeer', 'rudolph') else []
        s.arm = {x: (q(stick('up', .036 * H, a)), q(stick('fore', .030 * H, a)), q(ball('hand', .045 * H, b)), q(ball('elbow', .036 * H, a))) for x in 'LR'}; s.key = {}; s.pts = {}; s.off = False
    def obj(s, me): o = bpy.data.objects.new(f'SI_{s.name}', me); s.S.col.objects.link(o); s.objs.append(o); return o
    def tool(s, kind, look=0):
        """the instrument in this player's hands, or the one that stands there"""
        k = (kind, look)
        if k in s.tools: return s.tools[k]
        if kind in ('voice',): s.tools[k] = None; return None
        I = s.S.station(kind, s) if kind not in HELD + ('sleigh', 'baton') else s.S.ins.build(kind, look if kind == 'egtr' else 0, SMALL.get(kind, 1.) if s.H < 1.4 else 1.); s.tools[k] = I
        if kind in ('violin', 'viola', 'cello', 'dbass'): I.stick = I.bow; I.len = I.bow.at('hair', 1.).translation.length
        return I
    def hold(s, kind, M):
        """where a held instrument is, in the world"""
        H = s.H; f = lambda o, y, z: (lambda y, z: Matrix((( *y.cross(z), 0), (*y, 0), (*z, 0), (0, 0, 0, 1))).transposed())(V(y).normalized(), (V(z) - V(y).normalized() * V(z).dot(V(y).normalized())).normalized()); sit = s.sit
        if kind in ('egtr', 'bassgtr', 'nylon'): q = T(-.07 * H, -.155 * H, .56 * H) @ f(0, (.93, -.05, .36), (0, -1, .12))
        elif kind in ('violin', 'viola'): q = T(.045 * H, -.05 * H, .735 * H - sit) @ f(0, (.62, -.78, .02), (-.25, -.1, 1))
        else: y = (0, .30, 1) if kind == 'cello' else (.05, .20, 1); e = .28 if kind == 'cello' else .17; q = T(0, -.36 * H if kind == 'cello' else -.30 * H, e * s.tools[kind, 0].scale + .02) @ f(0, y, (0, -1, .25))
        return M @ q
    def track(s, side, role, kind, I):
        """times and places of one hand for one role, in the instrument's space"""
        k = (side, role['part'], role['t0'])
        if k in s.key: return s.key[k]
        N = [n for r, n in K.notes(s.S.P, s.S.C, s.name) if r is role]; o = []; last = 0
        for j, n in enumerate(N):
            p = None; t = n['t']
            if kind in ('egtr', 'bassgtr', 'nylon'): p = I.at('fret', n['string'], max(1, n['fret'])).translation - V((0, .0, .0)) if side == 'L' and n['fret'] else I.at('pluck', n['string']).translation if side == 'R' else None
            elif kind in TUNE:
                op = TUNE[kind]; m = n['midi']; st = next((i for i, x in enumerate(op) if x <= m), 3); p = I.at('stop', st + 1, max(1, min(24, m - op[st]))).translation if side == 'L' else (st + 1)
            elif kind in ('piano', 'organ'):
                if n.get('hand', 'R') == side: g = [x['midi'] for x in N[max(0, j - 6):j + 7] if x.get('hand') == side and abs(x['t'] - t) < .05]; p = sum((I.at('key', x).translation for x in g), V()) / len(g)
            elif kind == 'drumkit':
                w = n['what']
                if w != 'kick' and n.get('how') != 'foot': want = 'R' if w in ('hat', 'ride', 'crash1', 'crash2', 'floor') else 'L' if w == 'snare' else 'RL'[last]; last ^= w.startswith('tom'); p = I.at('hit', w).translation if want == side else None
            elif kind in ('timpani', 'glock', 'chimes'): last ^= 1; p = I.at('hit', n['midi']).translation if (last == 1) == (side == 'R') else None
            elif kind in ('bassdrum', 'cymbals'): p = I.at('hit', 'bassdrum' if kind == 'bassdrum' else 'cymbal').translation if side == 'R' or kind == 'cymbals' else None
            if p is not None and (not o or t - o[-1][0] > .03): o.append((t, p))
        s.key[k] = (np.array([x[0] for x in o]), [x[1] for x in o]); return s.key[k]
    def between(s, tr, t):
        """the point of a track at t: it moves in the last part of the way to the next note; and how long ago / until the strokes are"""
        ts, ps = tr
        if not len(ts): return None, 9, 9
        i = int(np.searchsorted(ts, t, 'right')) - 1
        if i < 0: return ps[0], 9, ts[0] - t
        if i + 1 >= len(ts): return ps[i], t - ts[i], 9
        d = ts[i + 1] - ts[i]; go = min(.22, d * .8); u = ease((t - ts[i + 1] + go) / go); return (ps[i].lerp(ps[i + 1], u) if isinstance(ps[i], Vector) else (ps[i] if u < .5 else ps[i + 1])), t - ts[i], ts[i + 1] - t
    def apply(s, t):
        C, H = s.S.C, s.H; hold = K.holding(C, s.name, t); live = K.sounding(C, s.name, t); r = next((x for x in s.R if x['t0'] - 1.2 <= t <= x['t1'] + 1.2 and x['instrument'] == hold), None) or next((x for x in s.R if x['instrument'] == hold), None); ch = next((c for c in C['changes'] if c['char'] == s.name and c['t0'] <= t <= c['t1']), None)
        a = r['place'] if r else s.c['home']; pos, face, z = V((*a['pos'], 0)), a['face'], LEVEL[a['riser']]
        if ch: A = [x for x in s.R if x['part'] == ch['from_part'] and x['t0'] <= ch['t0'] + .1][-1]['place']; B = [x for x in s.R if x['part'] == ch['to_part'] and x['t1'] > ch['t1']][0]['place']; u = ease((t - ch['t0']) / (ch['t1'] - ch['t0'])); pos = V((*A['pos'], 0)).lerp(V((*B['pos'], 0)), u); face = V(A['face']).lerp(V(B['face']), u); z = LEVEL[A['riser']] * (1 - u) + LEVEL[B['riser']] * u
        if a['riser'] == 2: z = s.S.floor(pos) or z
        if s.name == 'santa': z = .20
        s.sit = .14 * H if hold in SIT else 0.; sway = .012 * H * math.sin(2 * math.pi * t / 3.1 + s.c['variant']); M = T(pos.x, pos.y, z) @ Matrix.Rotation(math.atan2(face[0], -face[1]), 4, 'Z'); s.torso.matrix_world = M @ T(sway * .3, 0, -s.sit); hd = M @ V((sway, -.02 * H, .70 * H + s.hr * .95 - s.sit)); s.M = M
        s.visible_tool(hold, r, M); I = s.now; w = {}; contact = None; ptsI = []
        L = {'L': M @ V((.17 * H, -.12 * H, .42 * H - s.sit)), 'R': M @ V((-.17 * H, -.12 * H, .42 * H - s.sit))}; tip = {}
        if I and r:
            X = I.root.matrix_world
            for side in 'LR':
                p, ago, to = s.between(s.track(side, r, hold, I), t)
                if p is None: continue
                if hold in TUNE and side == 'R':
                    m = X @ I.at('bow_contact', p); d = (X.to_3x3() @ I.at('bow_dir', p)).normalized(); tr = s.track('R', r, hold, I)[0]; i = max(0, int(np.searchsorted(tr, t, 'right')) - 1); e = tr[i + 1] if i + 1 < len(tr) else tr[i] + 2; u = min(1, max(0, (t - tr[i]) / max(.1, min(e - tr[i], 3)))); q = (.12 + .5 * u) if i % 2 == 0 else (.62 - .5 * u)
                    if len(tr) and min(e - tr[i], 3) < .4: q = .35 + (q - .35) * .35
                    contact = m.translation; b = m.translation + d * q * I.len; w['R'] = b; I.bow.place(X @ I.at('bow_frame', p, q)); b = I.bow.root.matrix_world @ I.bow.at('frog').translation; w['R'] = b; tip['R'] = contact
                else:
                    g = X @ p; up = 0.
                    if hold in ('drumkit', 'timpani', 'glock', 'chimes', 'bassdrum', 'cymbals'): lift = .16 if hold == 'drumkit' else .10; up = lift * min(1, max(0, min(ago / .12, to / .10))) ; tip[side] = g + V((0, 0, up)); back = (M.to_3x3() @ V((0, 1, 0))) * .30 * (1 if H > 1.4 else .8); w[side] = tip[side] + back + V((0, 0, .05 + up * .3)); contact = contact or g
                    else:
                        n = X.to_3x3() @ V((0, 0, 1)) if hold in HELD else V((0, 0, 1)); tip[side] = g; w[side] = g + n * .05 * H + ((X.to_3x3() @ V((1, 0, 0))) * .03 * H if hold in ('egtr', 'nylon', 'bassgtr') else V())
                        if hold in ('egtr', 'nylon', 'bassgtr') and side == 'R': contact = g; w[side] = w[side] + n * .015 * math.sin(min(ago, .15) / .15 * 3.14)
                        if hold in ('piano', 'organ'): contact = g if contact is None else (contact + g) / 2; w[side] = g + (M.to_3x3() @ V((0, 1, 0))) * .05 + V((0, 0, .05 + .02 * min(1, to / .1)))
            ptsI = [I.root.matrix_world @ V(p) for p in s.S.box(I)]
        if hold == 'voice': L = {x: M @ V((sg * .07 * H, -.19 * H, .50 * H)) for x, sg in (('L', 1), ('R', -1))}
        if hold == 'sleigh' or r and r.get('with'):
            tr = s.S.times('sleigh'); i = max(0, int(np.searchsorted(tr, t, 'right')) - 1); w['L'] = M @ V((.20 * H, -.24 * H, .60 * H + .05 * math.exp(-8 * abs(t - tr[i])))); J = s.tool('sleigh'); J.place(T(*w['L']) @ M.to_3x3().to_4x4()); contact = contact or w['L']
            if any(x['part'] == 'bassdrum' for x in s.R): D = s.tool('bassdrum'); rb = next(x for x in s.R if x['part'] == 'bassdrum'); p, ago, to = s.between(s.track('R', rb, 'bassdrum', D), t); g = D.root.matrix_world @ p; w['R'] = g + (M.to_3x3() @ V((-.6, 1, 0))) * (.10 + .15 * min(1, min(ago, to) / .3)); tip['R'] = w['R']
        if s.name == 'santa':
            B = s.S.beats; i = max(0, int(np.searchsorted(B[0], t, 'right')) - 1); d = (B[0][i + 1] - B[0][i]) if i + 1 < len(B[0]) else 1.; u = min(1, (t - B[0][i]) / d); k = B[1][i]; big = .5 + .7 * s.S.loud(t); P = {0: (0, -.13), 1: (.10, -.05), 2: (-.18, -.04), 3: (0, .04)}; n = 3 if B[2][i] == 3 else 4; p0, p1 = V(P[k % 4]), V(P[(k + 1) % n]); q = p0.lerp(p1, ease(u)); hop = .16 * math.sin(math.pi * u)
            for x, sg in (('R', -1), ('L', 1)): w[x] = M @ V((sg * .22 * H - sg * -q.x * H * big, -.26 * H, .66 * H + (q.y + hop) * H * big * .6))
            J = s.tool('baton'); J.place(T(*w['R']) @ (M.to_3x3() @ Matrix.Rotation(math.radians(70), 3, 'X')).to_4x4()); contact = w['R']; ptsI = [w['R'], w['L']]
        for x, sg in (('L', 1), ('R', -1)):
            sh = M @ V((sg * .125 * H, 0, .60 * H - s.sit)); h = w.get(x, L[x]); L[x] = h; v = h - sh; d = v.length; l = max(.20 * H, d / 1.96); m = (sh + h) / 2; pole = (M.to_3x3() @ V((sg * .5, .35, -1))); pole = (pole - v * pole.dot(v) / max(d * d, 1e-6)).normalized(); el = m + pole * math.sqrt(max(0, l * l - d * d / 4)); up, fo, ha, eb = s.arm[x]; aim(up, sh, el); aim(fo, el, h); ha.matrix_world = T(*h); eb.matrix_world = T(*el)
        # the head: towards Santa, the singers' mouths with their vowels
        look = V((0, -3.2, 1.45)) if s.name != 'santa' else M @ V((.8 * math.sin(t * .5), -3, .7 * H)); f = (look - hd); f.z *= .5; f.normalize(); hands = L['L'].lerp(L['R'], .5)
        if hold in HELD + ('piano', 'organ') and math.sin(t * .7 + s.c['variant']) > 0: f = (f + (L['L'] - hd).normalized() * .8).normalized()
        R = f.to_track_quat('-Y', 'Z').to_matrix().to_4x4(); N = T(*hd) @ R; s.head.matrix_world = N; hr = s.hr
        for e, sg in zip(s.face[:2], (1, -1)): e.matrix_world = N @ T(sg * .36 * hr, -.90 * hr, .18 * hr)
        s.face[2].matrix_world = N @ T(0, -1.05 * hr, -.08 * hr); op, wd = .12, 1.
        if hold == 'voice':
            for x in live: ts = s.S.notes(s.name, x['part']); i = int(np.searchsorted([n['t'] for n in ts], t, 'right')) - 1; n = ts[i] if i >= 0 else None; op, wd = VOWEL[n['then'] if t > (n['t'] + n['end']) / 2 else n['vowel']] if n and t < n['end'] else (.12, 1.)
        s.mouth.matrix_world = N @ T(0, -.86 * hr, -.45 * hr) @ Matrix.Diagonal((wd, .6, max(.12, op) * 1.3, 1))
        if s.hat: s.hat.matrix_world = N @ T(0, .05 * hr, .45 * hr) @ Matrix.Rotation(-.25, 4, 'X')
        for a_, sg in zip(s.ant, (1, -1)): a_.matrix_world = N @ T(sg * .4 * hr, 0, .8 * hr) @ Matrix.Rotation(sg * .5, 4, 'Y')
        s.pts = dict(head=hd - V((0, 0, .05 * hr)) + f * hr * .8, skull=hd, chin=hd + f * hr * .7 - V((0, 0, hr)), top=hd + V((0, 0, hr * (1.25 if s.H > 1.4 else 1.5))), hand_l=L['L'], hand_r=L['R'], contact=contact, tip_l=tip.get('L'), tip_r=tip.get('R'), instr=ptsI, chest=M @ V((0, -.1 * H, .55 * H - s.sit)), feet=M @ V((0, 0, 0)), face=f, radius=hr)
    def visible_tool(s, hold, r, M):
        s.now = s.tool(hold, r['look'] if r else 0) if hold else None
        for (k, l), I in s.tools.items():
            if I and k in HELD: I.hide(s.off or I is not s.now); I.stick.hide(s.off or I is not s.now) if hasattr(I, 'stick') else None
        if s.now and hold in HELD: s.now.place(s.hold(hold, M))
        bpy.context.view_layer.update() if s.now and s.now.root.matrix_world != s.now.root.matrix_basis else None


def aim(o, a, b): v = b - a; o.matrix_world = T(*a) @ v.to_track_quat('Z', 'Y').to_matrix().to_4x4() @ Matrix.Diagonal((1, 1, max(v.length, 1e-4), 1))


class Show:
    def __init__(s, P, C, names=None):
        import instruments
        s.ins, s.P, s.C = instruments, P, C; s.col = bpy.data.collections.new('standins'); bpy.context.scene.collection.children.link(s.col); s.stations = {}; s._box = {}; s._n = {}; s.beats = ([b['t'] for b in P['beats']], [b['beat'] for b in P['beats']], [next(q['beats'] for q in P['sections'] if q['name'] == b['section']) for b in P['beats']]); a = np.load(Path(K.OUT) / 'audio.npz'); s._loud = a['loud_slow']
        s.D = {c['name']: Doll(s, c) for c in C['characters'] if names is None or c['name'] in names}; s.names = list(s.D)
        for d in s.D.values():
            for r in d.R: d.tool(r['instrument'], r['look'])
    def loud(s, t): return float(s._loud[min(len(s._loud) - 1, max(0, int(t * 30)))])
    def times(s, part): s._n[part] = s._n.get(part) or [n['t'] for n in s.P['parts'].get(part, [])] or [0]; return s._n[part]
    def notes(s, name, part):
        k = (name, part); s._n[k] = s._n.get(k) or [n for r, n in K.notes(s.P, s.C, name) if r['part'] == part]; return s._n[k]
    def floor(s, p):
        import stage_plan; return stage_plan.floor_z(p.x, p.y)
    def station(s, kind, doll):
        """an instrument that stays where it is, set so that its player's place is the one in cast.json"""
        if kind not in s.stations:
            I = s.ins.build(kind); r = next(r for r in s.C['roles'] if r['instrument'] == kind); a = r['place']; q = I.at('bench' if 'bench' in I.anchors else 'reach').translation; M = T(*a['pos'], LEVEL[a['riser']]) @ Matrix.Rotation(math.atan2(a['face'][0], -a['face'][1]), 4, 'Z') @ T(-q.x, -q.y, 0); I.place(M); s.stations[kind] = I
        return s.stations[kind]
    def box(s, I):
        if I.name not in s._box:
            bpy.context.view_layer.update(); W = I.root.matrix_world.inverted(); P = np.array([W @ o.matrix_world @ V(c) for o in I.objs if o.type == 'MESH' for c in o.bound_box]); a, b = P.min(0), P.max(0); s._box[I.name] = [V((x, y, z)) for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])]
        return s._box[I.name]
    def apply(s, t, names=None):
        for n in names or s.names: s.D[n].apply(t)
        bpy.context.view_layer.update()
    def objects(s, name): d = s.D[name]; return d.objs + [o for I in d.tools.values() if I for o in I.objs + (I.bow.objs if hasattr(I, 'stick') else [])]
    def visible(s, names):
        for n, d in s.D.items():
            d.off = n not in names
            for o in d.objs: o.hide_render = d.off
            for (k, l), I in d.tools.items():
                if I and k in HELD + ('sleigh', 'baton'): I.hide(d.off or k in HELD and I is not getattr(d, 'now', None)); I.bow.hide(d.off or I is not getattr(d, 'now', None)) if hasattr(I, 'stick') else None
    def points(s, name): return {k: v if isinstance(v, (float, type(None))) else [tuple(q) for q in v] if k == 'instr' else tuple(v) for k, v in s.D[name].pts.items()}
