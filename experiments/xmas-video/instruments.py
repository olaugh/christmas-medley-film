"""The orchestra's instruments: original designs, real playing dimensions, exact anchors (DESIGN.md, "Instruments").

    I = build(kind, variant=0, scale=1.0)      kinds: KINDS
    I.root       an empty. Move it with a rigid matrix; the scale is already inside, so anchors are in metres of the scene
    I.at(name, *args)      the anchor in root space (Matrix 4x4, or Vector for a direction)
    I.world(name, *args)   the same in world space
Anchor matrices: origin on the thing touched, Z = its outward normal (where a finger, bow or stick comes from),
Y = along the string to the head / away from the player / along the stick.
Held instruments: x to the highest string, y tail -> head, z out of the top. Standing ones: floor at z = 0, the player at +Y
facing -Y (`reach`, `bench`: put a character whose rest pose faces -Y there as it is), low notes and the hi-hat at +X (the player's left).
"""
import math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np
from mathutils import Matrix, Vector
from instruments_geo import *
from instruments_geo import A, T, R, S, define

# ---------------------------------------------------------------- the palette
define('chrome', '#dfe4ea', .12, 1., wear=1); define('steel', '#c9ccd0', .28, 1.); define('gold', '#f0b83c', .2, 1., wear=1); define('brass', '#d9a441', .24, 1., wear=1); define('iron', '#3b3d42', .45, 1.)
define('string', '#dcdbd6', .22, 1.); define('wound', '#c79a5e', .3, 1.); define('silverwound', '#c3c4c6', .3, 1.); define('gut', '#f2ead2', .35, 0., coat=.5)
define('black', '#0d0c0f', .3, 0., coat=.6); define('satin', '#17161b', .5); define('rubber', '#111114', .75); define('cream', '#f7ecd2', .35, coat=.5); define('white', '#f4f3ef', .4, coat=.3); define('ivory', '#fbf6ea', .22, coat=.8)
define('pearl', '#f5f1ea', .2, 0., coat=1, pattern='noise', size=60, dark='#d3dfe6'); define('red', '#b5121b', .3, coat=1); define('green', '#12613a', .35, coat=.8); define('leaf', '#1c7a40', .35, coat=.6); define('berry', '#d3121c', .16, coat=1, ecol='#ff2010', glow=.15)
define('ebony', '#120d0b', .36, coat=.4, pattern='wood', dark='#070504', light='#241a15', grain=160); define('rosewood', '#4a2216', .42, coat=.35, pattern='wood', dark='#22100a', light='#6d3a24', grain=110)
define('maple', '#d99c55', .3, coat=1, pattern='flame', dark='#b97836', light='#f2c98a', grain=120); define('neckred', '#5a1712', .28, coat=1, pattern='flame', dark='#390b08', light='#8a2f22'); define('spruce', '#e3ac62', .28, coat=1, pattern='wood', dark='#b97834', light='#f3cc8c', grain=230)
define('rose_side', '#5a2716', .2, coat=1, pattern='wood', dark='#260e08', light='#82432a', grain=55); define('bridgewood', '#e8c794', .55, pattern='wood', dark='#d0a468', light='#f3dcb4', axis='x', grain=160)
define('candy', '#c8101c', .22, coat=1, pattern='candy', light='#fbf6ee', pitch=.034, turn=1.); define('candybig', '#c8101c', .22, coat=1, pattern='candy', light='#fbf6ee', pitch=.11, turn=1.); define('candyring', '#c8101c', .25, coat=1, pattern='candy', light='#fbf6ee', pitch=.15, turn=.25)
define('fbinding', '#fbf1da', .3, coat=.8); define('dark', '#050406', .7); define('hornwhite', '#fff8ea', .5, sss=.2)
define('snow', '#eef4ff', .62, fuzz=.5, size=90., bdist=.004, sss=.35, sscale=.03); define('plush', '#f7f3ec', .95, fuzz=.9, size=420., bdist=.002, sheen=.4); define('felt', '#b0141c', .95, fuzz=.6, size=700., sheen=.3); define('feltwhite', '#eee7da', .95, fuzz=.7, size=600., sheen=.3); define('velvet', '#8e0d18', .9, sheen=.25, fuzz=.2, size=900.)
define('ribbon', '#c30f1d', .38, sheen=.8, coat=.15); define('cork', '#b98352', .8, pattern='noise', size=300, dark='#7d5230')

class Instrument:
    def __init__(s, kind, variant=0, scale=1., name=None):
        s.kind, s.variant, s.scale, s.anchors, s.parts, s.meta, s.objs, s.rest = kind, variant, scale, {}, {}, {}, [], {}
        s.coll = bpy.context.scene.collection; s.name = name or f'{kind}{variant}'; s.root = bpy.data.objects.new(s.name, None); s.coll.objects.link(s.root); s.root.empty_display_size = .1
        s.inner = bpy.data.objects.new(s.name + '.scale', None); s.coll.objects.link(s.inner); s.inner.parent = s.root; s.inner.scale = (scale,) * 3; s.inner.empty_display_size = .01; s.objs += [s.inner]
    # building
    def part(s, name, geo, origin=None, sharp=38, parent=None):
        o = geo.obj(f'{s.name}.{name}', parent or s.inner, s.coll, sharp, origin); s.parts[name] = o; s.objs.append(o); s.rest[name] = o.matrix_basis.copy(); return o
    def share(s, name, mesh, origin):
        o = bpy.data.objects.new(f'{s.name}.{name}', mesh); s.coll.objects.link(o); o.parent = s.inner; o.matrix_basis = origin; s.parts[name] = o; s.objs.append(o); s.rest[name] = origin.copy(); return o
    def anchor(s, name, f):
        """f: a matrix, a Vector (direction) or a function of them, in unscaled units"""
        def fix(m):
            if isinstance(m, Matrix): m = m.copy(); m.translation *= s.scale
            return m
        s.anchors[name] = (lambda *a, **k: fix(f(*a, **k))) if callable(f) else fix(f); return f
    # use
    def at(s, name, *a, **k): x = s.anchors[name]; return x(*a, **k) if callable(x) else x.copy()
    def world(s, name, *a, **k):
        m = s.at(name, *a, **k); w = s.root.matrix_world if not s.root.parent else s.root.parent.matrix_world @ s.root.matrix_local
        return w @ m if isinstance(m, Matrix) else (w.to_3x3() @ m).normalized()
    def place(s, m): s.root.matrix_world = m; return s
    def hide(s, b=True, bow=True):
        for o in s.objs: o.hide_render = o.hide_viewport = b
        if bow and hasattr(s, 'bow'): s.bow.hide(b)
    def delete(s):
        if hasattr(s, 'bow'): s.bow.delete()
        for o in s.objs + [s.root]: bpy.data.objects.remove(o)
    def flash(s, name, v):
        """light a part that can glow (bars, tubes, jewels): 0 = its rest look, 1 = full"""
        o = s.parts.get(name if isinstance(name, str) else f'n{name}')
        if o: c = o.color; o.color = (c[0], c[1], c[2], 1 + v)
    def move(s, name, m):
        """a moving part: m is applied in the part's own frame, on top of its rest place"""
        s.parts[name].matrix_basis = s.rest[name] @ m
    def swing(s, name, deg, axis=(1, 0, 0)):
        """tip a cymbal, a chime, a pedal ... about its hanging point"""
        s.move(name, Matrix.Rotation(math.radians(deg), 4, Vector(axis)))
    def press(s, midi, v=1., manual=1):
        """a key down: v = 0..1 of its travel"""
        s.move(f'k{manual}.{midi}', R(-s.meta['key_deg'] * v, 'X'))
    # strings that can be stopped and can swing (fretted and bowed)
    def set_string(s, k, stop=0, amp=0., phase=0.):
        """bend the drawn string k to the fret (or semitone) `stop`, swinging amp metres to each side; the pressed point is where the anchor puts the finger"""
        q = s._string(k, stop); P, sound = q; n = len(P)
        if amp:
            u = (P[:, 1] - P[sound[0], 1]) / (P[sound[1], 1] - P[sound[0], 1]); w = np.where((np.arange(n) >= sound[0]) & (np.arange(n) <= sound[1]), np.sin(np.pi * np.clip(u, 0, 1)), 0) * math.sin(phase) * amp / s.scale
            P = P.copy(); P[:, 0] += w; P[:, 2] += w * .25
        o = s.parts[f'string{k}']; r = s.meta['string_r'][k - 1] / s.scale; me = o.data; seg = 6; a = np.arange(seg) * 2 * math.pi / seg; t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; e = np.cross(t, (1., 0, 0)); e /= np.linalg.norm(e, axis=1)[:, None]
        V = P[:, None] + r * (np.cos(a)[None, :, None] * np.cross(e, t)[:, None] + np.sin(a)[None, :, None] * e[:, None])
        me.vertices.foreach_set('co', V.astype('f').ravel()); me.update()
    def _make_strings(s, n, mats):
        for k in range(1, n + 1): P, _ = s._string(k, 0); g = Geo().tube(P, .001, mats[k - 1], 6, caps=False); s.part(f'string{k}', g); s.set_string(k)

# ---------------------------------------------------------------- small decorations
def flake_arms(r, n=6):
    """a snowflake as strokes in the plane: [(points, width)]"""
    out = []
    for i in range(n):
        a = 2 * math.pi * i / n + math.pi / 2; d = A((math.cos(a), math.sin(a))); out.append((A([d * 0, d * r]), .13 * r))
        for q, l in ((.45, .34), (.72, .24)):
            for sg in (-1, 1): b = a + sg * math.radians(52); e = A((math.cos(b), math.sin(b))); out.append((A([d * r * q, d * r * q + e * r * l]), .1 * r))
    return out
def put_flake(g, r, m, M, height=None, lift=.0003, n=6, c=(0, 0)):
    for i, (p, w) in enumerate(flake_arms(r, n)):
        q = np.linspace(p[0], p[1], 4) + A(c); z = height(q[:, 0], q[:, 1]) if height else np.zeros(4); g.strip(np.c_[q, z], w, (0, 0, 1), m, M, lift=lift + i * 2e-6)
def star(r, r2=.45, n=5, c=(0, 0), rot=90): return A([(c[0] + (r if i % 2 == 0 else r * r2) * math.cos(math.radians(rot + 180 * i / n)), c[1] + (r if i % 2 == 0 else r * r2) * math.sin(math.radians(rot + 180 * i / n))) for i in range(2 * n)])
def leaf_outline(L=1., w=.42, n=4):
    """a holly leaf from (0,0) to (L,0) with spines"""
    up = []
    for i in range(n):
        a, b = i / n, (i + 1) / n; f = lambda u: w * L * math.sin(math.pi * min(1, max(0, u))) ** .8
        for t in np.linspace(0, 1, 7)[:-1]: u = a + (b - a) * t; up.append((u * L, f(u) * .5 * (1 - .42 * math.sin(math.pi * t)) + (.02 * L if i and t == 0 else 0)))
    return A(up + [(L, 0)] + [(x, -y) for x, y in up[:0:-1]])
def holly(g, M, size=.03, leaves=((20, 1), (150, 1), (265, .8)), berries=3, height=None, c=(0, 0)):
    """leaves and berries on a surface"""
    h = height or (lambda x, y: np.zeros(np.size(x)))
    for a, q in leaves:
        r = np.array([[math.cos(math.radians(a)), -math.sin(math.radians(a))], [math.sin(math.radians(a)), math.cos(math.radians(a))]]); o = leaf_outline(size * q) @ r.T + r @ A((size * .12, 0)) + A(c); d = r @ A((1, 0))
        def z(x, y, dd, hill, r=r, q=q): v = np.abs((np.c_[x, y] - A(c)) @ r[:, 1]); return h(x, y) + .0006 + size * .1 * hill ** .7 - .05 * size * np.exp(-(v / (size * .03)) ** 2)
        g.sheet(o, z, 'leaf', step=size * .1, M=M); ot = np.vstack([o, o[:1]]); g.tube(np.c_[ot, h(ot[:, 0], ot[:, 1]) + .0004], size * .012, 'leaf', 5, M=M)
    for i in range(berries): a = 2 * math.pi * i / max(1, berries) + .5; x, y = c[0] + math.cos(a) * size * .16, c[1] + math.sin(a) * size * .16; g.ball(size * .15, 'berry', M @ T(x, y, float(h(A([x]), A([y]))[0]) + size * .11), 14, 9)
def bow_tie(g, M, w=.05, m='ribbon'):
    """a gift ribbon's bow, w wide, lying on M's xy plane"""
    for sg in (-1, 1):                                              # each loop runs out along the surface and back over it; the ribbon is pinched at the knot
        a = np.linspace(0, 2 * math.pi, 40); tilt = .30 * np.sin(a / 2); p = np.c_[sg * w * .52 * np.sin(a / 2) ** .9, w * tilt * .45, w * (.05 + .19 * np.sin(a / 2) ** 1.2 * (1 - np.cos(a - .5)) * .75)]
        f = np.gradient(p, axis=0); nn_ = np.cross(f, (0, 1, 0)); nn_ /= np.linalg.norm(nn_, axis=1)[:, None]; g.strip(p, w * (.13 + .24 * np.sin(a / 2) ** .8), nn_, m, M, thick=.012 * w)
        d = np.linspace(0, 1, 18); q = np.c_[sg * w * (.03 + .34 * d ** .9), -w * (.02 + .60 * d), w * (.07 * (1 - d) ** 2 + .035 + .03 * np.sin(d * 8))]; f = np.gradient(q, axis=0); e_ = np.cross((sg * 1., .35, 0), f) * sg; e_ /= np.linalg.norm(e_, axis=1)[:, None]; e_ *= np.sign(e_[:, 2:]); g.strip(q, w * (.12 + .12 * d), e_, m, M, thick=.012 * w)
    g.ball(w * .1, m, M @ T(0, 0, w * .10) @ S(.95, 1.1, 1), 20, 12)
def garland(g, path, r=.05, M=None, every=.09, bulbs=('warm', 'bulbred', 'bulbgreen'), dens=1., bow=None):
    """evergreen rope: needles round a cord, with bulbs"""
    p = A(path, float); L = np.linalg.norm(np.diff(p, axis=0), axis=1).sum(); n = int(L * 2300 * dens); p = resample(p, max(20, int(L * 60))); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; g.tube(p, r * .42, 'pine2', 8, M=M)
    i = np.arange(n); u = (i + .5) / n * (len(p) - 1); k = u.astype(int).clip(0, len(p) - 2); o = p[k] + (p[k + 1] - p[k]) * (u - k)[:, None]; d = t[k]; a = i * 2.399963; e = np.cross(d, (0.3, .2, 1.)); e /= np.linalg.norm(e, axis=1)[:, None]; f = np.cross(d, e); q = e * np.cos(a)[:, None] + f * np.sin(a)[:, None]
    ln = r * (.8 + .35 * np.sin(i * 7.7)); tip = o + q * ln[:, None] + d * (ln * (.55 * np.sin(i * 3.1)))[:, None]; w = np.cross(q, d) * r * .075; V = np.stack([o - w * .8, o + w * .8, tip + w * .5, tip - w * .5], 1).reshape(-1, 3); F = np.arange(4 * n).reshape(-1, 4); c = np.zeros((n, 4, 2))
    g.add(V[: 4 * (n // 2)], F[:n // 2], 'pine', M); V2 = V[4 * (n // 2):]; g.add(V2, np.arange(len(V2)).reshape(-1, 4), 'pine2', M)
    for j, s_ in enumerate(np.arange(every / 2, L, every)):
        u = s_ / L * (len(p) - 1); k = int(u); a = j * 2.4; e = unit(np.cross(t[k], (.3, .2, 1))); f = np.cross(t[k], e); q = p[k] + (e * math.cos(a) + f * math.sin(a)) * r * .8
        if bulbs: g.ball(r * .17, bulbs[j % len(bulbs)], (M or Matrix()) @ T(*q), 10, 7)
define('pine', '#1d5a33', .6, sheen=.3); define('pine2', '#123f25', .65, sheen=.2)
for n_, c_ in dict(warm='#ffc46a', bulbred='#ff3a26', bulbgreen='#4dff7c', bulbblue='#5aa0ff').items(): define(n_, c_, .3, glow=5., ecol=c_)
def snowcap(g, outline, z, h=.04, M=None, step=.02, over=.012, seed=0.):
    """settled snow on a flat top: a soft, uneven heap that hangs a little over the edge"""
    o = ccw(outline); nn = outnormals(o); s_ = np.arange(len(o)); w = over * (1 + .8 * np.sin(s_ * 2 * math.pi / len(o) * 5 + seed) * np.cos(s_ * 2 * math.pi / len(o) * 3 + 2 * seed)); o2 = o + nn * w[:, None]; dr = .35 * h * (1 + np.sin(s_ * 2 * math.pi / len(o) * 7 + 3 * seed))
    f = lambda x, y, d, hill: z + h * .42 + h * .62 * hill ** .45 * (1 + .22 * np.sin(x * 17 + seed) * np.cos(y * 23 + seed * 2))
    g.sheet(o2, f, 'snow', step=step, M=M); q = np.linspace(0, 1, 6); rim = [np.c_[o2 + nn * (h * .22 * math.sin(math.pi * t)), z + h * .42 - (h * .42 + dr) * t] for t in q]; g.grid(np.stack(rim[::-1]), 'snow', True, 'snow', None, M)

# ================================================================ fretted instruments
ELEC = dict(L=.628, n=6, nut=.043, br=.0515, nf=24, Rb=.305, a12=.002, zfb=.012, tune=(64, 59, 55, 50, 45, 40), r=(.00038, .00042, .0005, .0006, .00072, .00085), mats=('string',) * 3 + ('silverwound',) * 3, pick=.082, mute=.018, nd=(.0205, .0235))
FRET = {
    'egtr0': dict(ELEC, L=.628), 'egtr1': dict(ELEC, L=.648, nut=.0425, br=.0525),
    'bassgtr': dict(ELEC, L=.864, n=4, nut=.041, br=.057, nf=21, a12=.0024, tune=(43, 38, 33, 28), r=(.0008, .00105, .0013, .0016), mats=('silverwound',) * 4, pick=.13, mute=.03, nd=(.0215, .025)),
    'nylon': dict(ELEC, L=.650, nut=.051, br=.058, nf=19, Rb=9., a12=.0034, zfb=.0065, tune=(64, 59, 55, 50, 45, 40), r=(.00055, .00065, .00075, .00062, .00072, .00085), mats=('gut',) * 3 + ('silverwound',) * 3, pick=.135, mute=.02, nd=(.0215, .0235))}
def fretted(I, d, joint):
    """the neck, fingerboard, frets, strings and every playing anchor, in one frame: bridge at y = 0, nut at y = L, z = 0 on the top at the bridge.
    joint: y where the neck leaves the body. Returns the geometry to add to."""
    L, n, nf, Rb = d['L'], d['n'], d['nf'], d['Rb']; FH = .0011; sc = I.scale
    yf = lambda f: L * 2 ** (-f / 12); fb = lambda x, y: d['zfb'] - x * x / (2 * Rb)
    X = lambda k, y: (d['br'] + (d['nut'] - .0075 - d['br']) * y / L) * (.5 - (k - 1) / (n - 1)); half = lambda y: X(1, y) + .0036
    rr = d['r']; zo = lambda k, y: fb(X(k, L), L) + FH + .0004 + rr[k - 1] + (d['a12'] - .0002) * 2 * (L - y) / L + (fb(X(k, 0), 0) - fb(X(k, L), L)) * (1 - y / L)
    end = yf(nf) - .006; I.meta.update(scale_length=L * sc, frets=nf, tuning=d['tune'], string_r=[r * sc for r in rr], fret_y=[yf(f) * sc for f in range(nf + 1)], strings=n)
    def ypress(f): return yf(f) + min(.009, max(.0035, .3 * (yf(f - 1) - yf(f)))) if f > 0 else L
    def pressed(k, f): f = int(round(f)); y = ypress(f); x = X(k, y); return A((x, y, fb(x, y) + rr[k - 1] + .0005 if f > 0 else zo(k, L)))
    def fret(string, fret, pressed_=True):
        p = pressed(string, fret); 
        if not pressed_: p[2] = zo(string, p[1])
        return frame(p, (p[0] / Rb, 0, 1), (X(string, L) - X(string, 0), L, 0))
    def along(string, y, up=0.): return frame((X(string, y), y, zo(string, y) + up), (X(string, y) / Rb, 0, 1), (X(string, L) - X(string, 0), L, zo(string, L) - zo(string, 0)))
    I.anchor('fret', fret); I.anchor('pluck', lambda string, pos=None: along(string, (d['pick'] if pos is None else pos / sc))); I.anchor('mute', lambda string: along(string, d['mute'])); I.anchor('string_at', lambda string, y: along(string, y / sc))
    I.anchor('neck_axis', Vector((0, 1, 0))); I.anchor('normal', Vector((0, 0, 1))); I.anchor('string_dir', lambda string=1: Vector(unit((X(string, L) - X(string, 0), L, zo(string, L) - zo(string, 0)))))
    nd = lambda y: d['nd'][0] + (d['nd'][1] - d['nd'][0]) * (L - y) / (L * .5)
    I.anchor('thumb', lambda fret=1.: (lambda y: frame((0, y, fb(0, y) - nd(y)), (0, 0, -1), (0, 1, 0)))(yf(max(.6, fret)) + .01)); I.anchor('neck_edge', lambda fret, side=1: (lambda y: frame((side * half(y), y, fb(half(y), y) - .003), (side, 0, 0), (0, 1, 0)))(yf(fret)))
    I.meta['neck_half'] = lambda fret: half(yf(fret)) * sc; I.meta['neck_depth'] = lambda fret: nd(yf(fret)) * sc
    I.meta['pitch'] = lambda string, fret: d['tune'][string - 1] + fret
    posts = {}
    def string(k, f):
        yb = d.get('tail', [(X(k, 0) * .97, -.03, zo(k, 0) - .009)] * n)[k - 1] if isinstance(d.get('tail'), list) else (X(k, 0), -.004, zo(k, 0) - .004) if not d.get('tail') else (X(k, 0) * .97, d['tail'][0], d['tail'][1])
        s0 = A((X(k, 0), 0, zo(k, 0))); m = 26; post = A(posts[k]) if k in posts else A((X(k, L), L + .03, zo(k, L) - .005)); nutp = A((X(k, L), L, zo(k, L)))
        if f > 0: p = pressed(k, f); x = X(k, yf(f)); c = A((x, yf(f), fb(x, yf(f)) + FH + rr[k - 1])); mid = [p, p + (nutp - p) * .5]
        else: c = s0 + (nutp - s0) * .955; mid = [s0 + (nutp - s0) * .97, s0 + (nutp - s0) * .985]
        return np.vstack([[yb], s0 + (c - s0) * np.linspace(0, 1, m)[:, None], mid, [nutp, post]]), (1, m)
    I._string = string
    return dict(L=L, yf=yf, fb=fb, X=X, half=half, zo=zo, nd=nd, end=end, posts=posts, FH=FH)
def neck(g, q, d, joint, wood='maple', board='rosewood', fretm='chrome', bind=None, heel=0.):
    """neck, bound fingerboard, frets and nut"""
    L, fb, half, nd, end = (q[k] for k in ('L', 'fb', 'half', 'nd', 'end')); rings = []
    for y in np.linspace(joint - .012, L + .004, 26):
        h = half(min(y, L)) - .0006; t = np.linspace(0, math.pi, 17); e = max(0, 1 - (y - joint) / .055) ** 2 if y < joint + .055 else 0; dp = nd(y) - .0055 + heel * e; z = fb(half(y), y) - .0055
        rings.append(np.c_[-h * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .85, np.full(17, y), z - dp * np.sin(t) ** (.8 - .3 * e)])
    g.loft([r[::-1] for r in rings][::1], wood)
    rings = []
    for y in np.linspace(end, L - .0005, 24): h = half(y); x = np.linspace(h, -h, 11); rings.append(np.vstack([[(h - .0004, y, fb(h, y) - .006)], np.c_[x[::-1] * 0 + x, np.full(11, y), fb(x, y)], [(-h + .0004, y, fb(h, y) - .006)]]))
    g.loft([r[::-1] for r in rings], board)
    if bind:
        for sg in (-1, 1): y = np.linspace(end, L, 24); g.tube(np.c_[sg * half(y), y, fb(half(y), y) - .0022], .0021, bind, 8, squash=1.25, up=(0, 0, 1))
    for f in range(1, d['nf'] + 1): y = q['yf'](f); x = np.linspace(-half(y) + .0008, half(y) - .0008, 7); g.tube(np.c_[x, np.full(7, y), fb(x, y) - .0002], .0013, fretm, 8)
    h = half(L); g.loft([np.c_[A([h, h, h * .8, 0, -h * .8, -h, -h]), np.full(7, y_), A([-.006] + [q['FH'] + z] * 5 + [-.006]) + A([fb(h, L), *(fb(A([h, h * .8, 0, h * .8, h]), L)), fb(h, L)])][::-1] for y_, z in ((L - .0004, .0005), (L + .0045, .0002))], d.get('nutmat', 'ivory'))
def headstock(g, q, outline, posts, buttons, th=.0145, ang=12., wood='maple', face='red', hw='gold', bind=None, y0=-.002, slots=None, btn='gold', drop=0.):
    """a tilted head; posts [(x, y) by string] and the side (+-1) each button points to. Fills the strings' post points."""
    L = q['L']; H = T(0, L + .004, q['fb'](0, L) - .0045 - drop) @ R(-ang, 'X'); o = ccw(outline); g.slab(o, -th, 0, wood, .0016, .0024, M=H, top=face)
    if bind: c = np.vstack([o, o[:1]]); g.tube(np.c_[c, np.full(len(c), -.0012)], .0017, bind, 8, M=H)
    for k, ((x, y), sd) in enumerate(zip(posts, buttons), 1):
        r = .0032 if d_n(posts) > 4 else .0055; g.cyl(r * 1.9, .002, hw, 20, M=H @ T(x, y, 0)); g.lathe([(r, 0), (r, .008), (r * .72, .0095), (r * .72, .0125), (r, .014), (r, .0165), (.0001, .0175)], hw, 18, H @ T(x, y, .0015)); p = H @ Vector((x + (-r if x > q['X'](k, L) else r) * .8, y, .0125)); q['posts'][k] = tuple(p)
        ex = np.interp(y, *zip(*sorted((b, a) for a, b in o if (a > 0) == (sd > 0)))) if sd else x; g.box(.016 * r / .0032, .013 * r / .0032, .009, hw, .003, H @ T(x, y, -th - .004)); a = float(ex) + sd * .010; g.tube([(x, y, -th - .004), (a, y, -th * .75)], .0021 * r / .0032, hw, 10, M=H); g.slab(spline([(0, -.007), (.008, -.0085), (.0155, -.004), (.0155, .004), (.008, .0085), (0, .007)], 28, True) * (r / .0032) ** .7 * A((sd, 1)), -.0032, .0032, btn, .0024, M=H @ T(a, y, -th * .75))
    return H
def d_n(p): return len(p)

def humbucker(g, y, z, cover='gold', ring='cream', w=.07, h=.037, n=6, sp=.0515, tilt=0., hh=.009, poles='steel'):
    M = T(0, y, 0) @ R(tilt, 'Z'); g.box(w + .018, h + .008, .005, ring, .002, M @ T(0, 0, .0015)); g.box(w, h, hh, cover, .003, M @ T(0, 0, z - hh / 2))
    for i in range(n): x = sp * (i / (n - 1) - .5); g.lathe([(.0026, 0), (.0023, .0008), (.0001, .0012)], poles, 14, M @ T(x, -.0085, z - .0002)); g.box(.0042, .0009, .0005, 'dark', .0002, M @ T(x, -.0085, z + .0009))
    for sg in (-1, 1): g.lathe([(.003, 0), (.0024, .001), (.0001, .0014)], 'steel', 12, M @ T(sg * (w / 2 + .0055), 0, .004))

def egtr(I):
    v = I.variant % 2; (guitar_noel if v == 0 else guitar_antler)(I, I.variant // 2)
define('noel', '#c1101d', .22, .35, coat=1, pattern='burst', ell=(0, .02, .19, .25), stops=((0, '#e8202a'), (.55, '#b80e1c'), (.95, '#4c040c'))); define('noelside', '#6d0711', .22, .25, coat=1); define('evergreen', '#0f5a35', .22, .35, coat=1, pattern='burst', ell=(0, .02, .19, .25), stops=((0, '#2fa05a'), (.55, '#0f5a35'), (.95, '#04240f'))); define('evergreenside', '#06331b', .22, .25, coat=1)
define('gumred', '#d6141f', .18, coat=1, sss=.3, sscale=.004); define('gumgreen', '#159a49', .18, coat=1, sss=.3, sscale=.004); define('gumwhite', '#f5efe6', .2, coat=1, sss=.3, sscale=.004); define('gumyellow', '#f1ae1c', .18, coat=1, sss=.3, sscale=.004)
def knob(g, M, r=.0095, h=.0125, m='gold', top='candytop'):
    a = np.arange(48) * 2 * math.pi / 48; e = 1 + .045 * np.cos(a * 16); P = [np.c_[rr * e * np.cos(a), rr * e * np.sin(a), np.full(48, z)] for rr, z in ((r * 1.08, 0), (r, h * .8), (r * .93, h * .95), (r * .84, h))]; g.loft(P, m, M=M)
    n = 8; t = np.linspace(0, 1, 7)                                  # a peppermint: swirling wedges on the cap
    for i in range(n):
        q = lambda b: np.stack([r * .84 * t * np.cos(2 * math.pi * (i + b) / n + 1.1 * t), r * .84 * t * np.sin(2 * math.pi * (i + b) / n + 1.1 * t), h + .0015 * (1 - t * t) + 1e-5], 1); g.grid(np.stack([q(0), q(.5), q(1)], 0), 'gumred' if i % 2 else 'gumwhite', M=M)
def guitar_noel(I, colour=0):
    """Mrs. Claus's guitar: a carved, semi-hollow single-cut in candy red, piped with cream cord, gold hardware, holly on the upper bout, snowflakes up the neck"""
    d = FRET['egtr0']; joint = .243; TOP, SIDE = (('noel', 'noelside'), ('evergreen', 'evergreenside'))[colour % 2]; d = dict(d, tail=(-.062, .0125)); q = fretted(I, d, joint); g = Geo(); hw = 'gold'
    o = spline([(0, -.186), (.075, -.183), (.142, -.150), (.176, -.085), (.166, -.015), (.130, .040), (.112, .085), (.119, .125), (.140, .158), (.146, .190), (.126, .205), (.098, .192), (.072, .168), (.045, .160), (.0325, .176), (.0315, .215), (.0305, .243), (0, .2465), (-.036, .247), (-.085, .252), (-.125, .232), (-.146, .190), (-.139, .140), (-.119, .092), (-.128, .040), (-.162, -.015), (-.178, -.085), (-.142, -.150), (-.075, -.183)], 260, True)
    rail = .046; cane = spline([(-.098, .045), (-.112, .02), (-.121, -.015), (-.119, -.05), (-.103, -.074), (-.082, -.070), (-.078, -.052)], 40); w = np.interp(np.linspace(0, 1, 40), [0, .12, .5, .85, 1], [.0022, .0034, .0048, .0042, .0026]); t = np.gradient(cane, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; nn = np.c_[-t[:, 1], t[:, 0]]
    hole = resample(np.vstack([cane + nn * w[:, None], (cane - nn * w[:, None])[::-1], (cane + nn * w[:, None])[:1]]), 90, True)
    zt = lambda x, y, dd, hill: -.0095 + .0095 * np.clip(hill * 1.55, 0, 1) ** .55 - .0012 * np.exp(-(dd - .008) ** 2 / .00002)
    top = g.sheet(o, zt, TOP, [hole], .0065, wall=.006, wallmat='fbinding'); g.slab(o, -.052, -.009, SIDE, .0002, .007, 5); c = np.vstack([o, o[:1]])
    n = len(o); g.tube(np.c_[o, np.full(n, -.0095)], .0036, 'fbinding', 10, True); g.tube(np.c_[o - outnormals(o) * .0052, top(*(o - outnormals(o) * .0052).T) + .0002], .0008, hw, 6, True); g.tube(np.c_[o + outnormals(o) * -.0005, np.full(n, -.0445)], .0026, 'fbinding', 8, True)
    neck(g, q, d, joint, 'neckred', 'ebony', 'gold', 'fbinding', .006); g.slab(spline([(.028, .16), (.030, .2), (.027, .243), (0, .254), (-.027, .243), (-.03, .2), (-.028, .16)], 60, True), -.047, .004, 'neckred', .001, .010)
    for f in (3, 5, 7, 9, 12, 15, 17, 19, 21, 24):                  # snowflakes; a big one between two stars at 12
        y = (q['yf'](f) + q['yf'](f - 1)) / 2; r = min(.0125, .4 * (q['yf'](f - 1) - q['yf'](f))); H = lambda x, yy: q['fb'](x, yy)
        put_flake(g, r, 'pearl', Matrix(), H, .00025, c=(0, y))
        if f in (12, 24):
            for sg in (-1, 1): g.sheet(star(r * .42, c=(sg * .0165, y)), lambda x, yy, *_: H(x, yy) + .0003, 'gold', step=.002)
    zb = q['zo'](1, 0) - .0014
    g.box(.076, .010, .0072, hw, .003, c=(0, 0, zb - .0052)); [g.lathe([(.0042, -.004), (.0042, zb - .008), (.007, zb - .0078), (.007, zb - .0055), (.004, zb - .005)], hw, 18, T(sg * .033, 0, 0), True, True) for sg in (-1, 1)]
    for k in range(1, 7): x = q['X'](k, 0); z = q['zo'](k, 0) - d['r'][k - 1]; g.loft([A([(x + .0032, y_, z - .006), (x + .0032, y_, z - h_), (x + .0008, y_, z - h_ * .7), (x - .0008, y_, z - h_ * .7), (x - .0032, y_, z - h_), (x - .0032, y_, z - .006)])[::-1] for y_, h_ in ((-.0032, .003), (0, .0), (.0032, .003))], 'steel')
    # trapeze tail: two rods to a crossbar with a snowflake medallion
    g.tube([(-.031, -.062, .0125), (0, -.0625, .0135), (.031, -.062, .0125)], .0042, hw, 12); zz = top(0, -.120)[0]
    for sg in (-1, 1): p = spline([(sg * .029, -.062, .012), (sg * .025, -.095, .0085), (sg * .012, -.135, .004), (sg * .008, -.176, -.0055), (sg * .008, -.1885, -.012), (sg * .008, -.1885, -.026)], 40); g.tube(p, .0024, hw, 10)
    g.lathe([(.0185, 0), (.0185, .002), (.0165, .0034), (.015, .0026), (.0001, .0026)], hw, 40, T(0, -.120, .0035)); put_flake(g, .0135, 'pearl', T(0, -.12, .0062)); g.box(.026, .003, .02, hw, .001, c=(0, -.1885, -.021))
    humbucker(g, .036, q['zo'](1, .036) - .0055, hw, 'fbinding'); humbucker(g, .128, q['zo'](1, .128) - .0050, hw, 'fbinding')
    pts = [(.105, -.070), (.133, -.035), (.092, -.115), (.128, -.082)]
    for x, y in pts: knob(g, T(x, y, top(x, y)[0]))
    x, y = -.092, .205; zz = top(x, y)[0]; g.lathe([(.0085, 0), (.0085, .0015), (.006, .0028), (.0035, .006), (.0001, .006)], hw, 24, T(x, y, zz)); g.tube([(x, y, zz + .005), (x + .003, y - .006, zz + .018)], .0014, hw, 8); g.ball(.0034, 'fbinding', T(x + .003, y - .006, zz + .019))
    holly(g, Matrix(), .036, ((205, 1), (62, .95), (128, .8)), 3, top, (-.092, .150))
    ol = spline([(.0225, .0), (.0255, .012), (.0385, .040), (.0415, .075), (.0375, .110), (.043, .138), (.030, .156), (.012, .150), (0, .168), (-.012, .150), (-.030, .156), (-.043, .138), (-.0375, .110), (-.0415, .075), (-.0385, .040), (-.0255, .012), (-.0225, .0), (0, -.001)], 160, True)
    H = headstock(g, q, ol, [(.022, .044), (.0235, .080), (.0235, .116), (-.0235, .116), (-.0235, .080), (-.022, .044)], (1, 1, 1, -1, -1, -1), wood='neckred', face=SIDE, hw=hw, bind='fbinding', btn='pearl'); holly(g, H, .022, ((0, 1), (180, 1), (90, .7)), 3, c=(0, .133)); g.slab(spline([(.007, .012), (.0085, .02), (0, .034), (-.0085, .02), (-.007, .012), (0, .010)], 40, True), 0, .0018, hw, .0008, M=H)
    I.part('body', g); I._make_strings(6, d['mats'])
    for nm, p, no in (('strap_a', (-.105, .2475, -.026), (-.35, 1, 0)), ('strap_b', (.032, -.1865, -.030), (.12, -1, 0))):
        m = frame(p, no, (0, 0, 1)); I.anchor(nm, m); b = Geo().lathe([(.0045, -.003), (.0045, .001), (.003, .004), (.003, .009), (.0065, .011), (.0065, .0135), (.0001, .015)], hw, 20, m); I.part(nm, b)
    I.anchor('lap', frame((.118, .06, -.03), (1, .1, 0), (0, 1, 0))); I.anchor('forearm', frame((-.150, -.02, -.006), (-1, 0, .8), (0, 1, 0))); I.anchor('back', frame((0, .02, -.052), (0, 0, -1), (0, 1, 0))); I.meta['outline'] = o * I.scale; I.meta['body_z'] = (-.052 * I.scale, 0.)

define('aurora', '#0d2a52', .2, .55, coat=1, pattern='burst', ell=(.0, .0, .20, .27), stops=((0, '#27d9a0'), (.34, '#1587a0'), (.62, '#2340a8'), (.85, '#1d2470'), (1, '#2a2f8c')), flake=.5, fsize=800., glitter='#d8fff0', gcut=.965); define('auroraside', '#0b1038', .22, .5, coat=1, flake=.5, fsize=700.)
define('frost', '#a9c8e8', .2, .55, coat=1, pattern='burst', ell=(.0, .0, .20, .27), stops=((0, '#f4fbff'), (.4, '#a9c8e8'), (.95, '#3d62a8')), flake=.5, fsize=700., glitter='#ffffff', gcut=.965); define('frostside', '#33569c', .22, .5, coat=1)
define('nose', '#ff1d12', .08, coat=1, sss=.4, sscale=.01, glow=1.4, ecol='#ff1408', flash=14.); define('nightneck', '#182052', .25, .2, coat=1)
def guitar_antler(I, colour=0):
    """the red-nosed reindeer's guitar: two antler horns, aurora sparkle finish, candy-cane binding, stars up the neck, vibrato arm, and a round red jewel that lights with the notes (part 'jewel')"""
    d = dict(FRET['egtr1'], tail=(-.012, .006)); joint = .252; TOP, SIDE = (('aurora', 'auroraside'), ('frost', 'frostside'))[colour % 2]; q = fretted(I, d, joint); g = Geo(); hw = 'chrome'
    base = spline([(.012, -.186), (.080, -.186), (.145, -.156), (.174, -.098), (.162, -.036), (.131, .018), (.113, .068), (.110, .115), (.094, .150), (.062, .158), (.0345, .176), (.0325, .215), (.0315, .250), (0, .2535), (-.0335, .254), (-.062, .240), (-.095, .222), (-.117, .182), (-.121, .12), (-.121, .06), (-.147, .002), (-.176, -.052), (-.178, -.106), (-.150, -.154), (-.092, -.176), (-.040, -.180)], 260, True)
    o = branched(base, [([(-.098, .170), (-.140, .255), (-.146, .330), (-.112, .392)], .030, .0085), ([(-.143, .268), (-.176, .292), (-.196, .334)], .013, .0065), ([(-.146, .325), (-.166, .352), (-.172, .392)], .011, .006), ([(.096, .110), (.137, .155), (.150, .205), (.133, .248)], .026, .0075), ([(.143, .172), (.172, .188), (.188, .220)], .012, .006)], .028, 560)
    nn = outnormals(o); top = g.sheet(o - nn * .0035, lambda x, y, dd, hill: np.full(len(x), 0.), TOP, step=.012); g.slab(o, -.042, -.003, SIDE, .0002, .0045, 5)
    k = np.array([math.pi / 2 * i / 5 for i in range(6)]); g.grid(np.stack([np.c_[o - nn * (.0035 * (1 - math.cos(t))), np.full(len(o), -.0035 * (1 - math.sin(t)))] for t in k]), TOP, True); g.tube(np.c_[o - nn * .0009, np.full(len(o), -.0030)], .0031, 'candy', 10, True, up=(0, 0, 1))
    neck(g, q, d, joint, 'nightneck', 'ebony', 'chrome', 'white', .006); g.slab(spline([(.029, .16), (.031, .2), (.028, .252), (0, .264), (-.028, .252), (-.031, .2), (-.029, .16)], 60, True), -.0375, .004, 'nightneck', .001, .010); g.box(.045, .034, .003, hw, .0012, c=(0, .222, -.0385))
    for sx in (-1, 1): [g.lathe([(.0038, 0), (.003, .001), (.0001, .0014)], 'steel', 14, T(sx * .016, .222 + sy * .011, -.040) @ R(180, 'X')) for sy in (-1, 1)]
    for f in (3, 5, 7, 9, 12, 15, 17, 19, 21, 24):                  # stars, with a crescent of small ones at 12 and 24
        y = (q['yf'](f) + q['yf'](f - 1)) / 2; r = min(.0098, .42 * (q['yf'](f - 1) - q['yf'](f))); cs = [(0, r)] if f % 12 else [(-.0125, r * .72), (0, r * .95), (.0125, r * .72)]
        for x, rr in cs: g.sheet(star(rr, .5, c=(x, y)), lambda a, b, *_: q['fb'](a, b) + .00028, 'pearl', step=.003)
    # a snowdrift pickguard with a chrome edge
    pg = spline([(-.030, .148), (-.058, .140), (-.082, .108), (-.090, .060), (-.080, .015), (-.062, -.020), (-.040, -.022), (-.0405, .010), (-.0405, .06), (-.0405, .11), (-.037, .140)], 150, True); g.slab(pg, .0002, .0026, 'pearl', .0008, 0); g.tube(np.c_[pg, np.full(len(pg), .0008)], .0009, hw, 6, True)
    for x, y in ((-.079, .105), (-.082, .035), (-.052, -.012), (-.046, .128)): g.lathe([(.0028, 0), (.0022, .0008), (.0001, .0011)], hw, 12, T(x, y, .0026))
    # bridge: plate, six saddles, arm
    zb = .0055; g.box(.079, .034, .006, hw, .002, c=(0, -.008, .004))
    for k_ in range(1, 7):
        x = q['X'](k_, 0); z = q['zo'](k_, 0) - d['r'][k_ - 1]; g.loft([A([(x + .0045, y_, .006), (x + .0045, y_, h_ - .001), (x + .0018, y_, h_), (x - .0018, y_, h_), (x - .0045, y_, h_ - .001), (x - .0045, y_, .006)])[::-1] for y_, h_ in ((-.017, z - .0045), (-.006, z - .0035), (0, z), (.0045, z - .004))], 'steel'); g.tube([(x, -.022, .009), (x, -.015, .009)], .0016, hw, 8)
    for sg in (-1, 1): g.lathe([(.0036, 0), (.0036, .004), (.003, .005), (.0001, .005)], hw, 16, T(sg * .034, .004, .006))
    arm = spline([(.031, -.010, .006), (.031, -.010, .024), (.038, -.022, .034), (.064, -.060, .036), (.088, -.096, .034)], 40); g.tube(arm, .0027, hw, 10); g.tube(arm[-10:], .0046, 'white', 12); g.lathe([(.006, 0), (.006, .004), (.0045, .006), (.0001, .006)], hw, 16, T(.031, -.010, .006)); I.anchor('whammy', frame(arm[-5], (0, 0, 1), arm[-1] - arm[-5]))
    humbucker(g, .040, q['zo'](1, .04) - .0055, 'white', 'dark', sp=.052, poles='chrome'); humbucker(g, .118, q['zo'](1, .118) - .005, 'white', 'dark', sp=.050, poles='chrome')
    x, y = .118, -.052; g.lathe([(.021, 0), (.021, .003), (.0185, .0055), (.0165, .006), (.0165, .004)], hw, 48, T(x, y, 0)); j = Geo(); j.ball(.0165, 'nose', T(x, y, .0045) @ S(1, 1, .86), 40, 24); I.part('jewel', j, T(x, y, 0))
    for x, y in ((.134, -.105), (.098, -.128)): knob(g, T(x, y, 0), m=hw)
    x, y = .062, -.052 - .05; x, y = .143, .108; g.lathe([(.006, 0), (.006, .002), (.004, .004), (.0001, .004)], hw, 20, T(.121, .068, 0)); g.tube([(.121, .068, .003), (.119, .060, .016)], .0014, hw, 8); g.ball(.0034, 'white', T(.119, .0595, .017))
    for i, (x, y, r) in enumerate(((-.128, -.078, .0105), (-.150, -.040, .006), (-.103, -.118, .007), (-.148, -.115, .005), (-.096, -.062, .0045))): g.sheet(star(r, .42, c=(x, y), rot=90 + 20 * i), lambda a, b, *_: np.full(len(a), .0003), 'pearl', step=.004)
    ol = branched(spline([(.022, 0), (.0245, .012), (.031, .034), (.0355, .070), (.0365, .104), (.030, .134), (.014, .143), (0, .1435), (-.014, .143), (-.030, .134), (-.0365, .104), (-.0355, .070), (-.031, .034), (-.0245, .012), (-.022, 0), (0, -.001)], 140, True), [([(sg * .024, .125), (sg * .038, .163), (sg * .030, .212)], .0115, .0045) for sg in (1, -1)] + [([(sg * .034, .155), (sg * .050, .164), (sg * .060, .186)], .007, .0038) for sg in (1, -1)], .012, 320, .0012)
    H = headstock(g, q, ol, [(.0195, .040), (.0215, .073), (.0235, .106), (-.0235, .106), (-.0215, .073), (-.0195, .040)], (1, 1, 1, -1, -1, -1), wood='nightneck', face='auroraside', hw=hw, bind='candy', btn='white'); g.sheet(star(.011, .42, c=(0, .115)), lambda a, b, *_: np.full(len(a), .0004), 'pearl', step=.004, M=H); g.slab(spline([(.007, .012), (.0085, .02), (0, .034), (-.0085, .02), (-.007, .012), (0, .010)], 40, True), 0, .0018, 'white', .0008, M=H)
    I.part('body', g); I._make_strings(6, d['mats'])
    for nm, p, no in (('strap_a', (-.104, .3985, -.021), (.5, 1, 0)), ('strap_b', (.045, -.1885, -.021), (.12, -1, 0))):
        m = frame(p, no, (0, 0, 1)); I.anchor(nm, m); b = Geo().lathe([(.0045, -.003), (.0045, .001), (.003, .004), (.003, .009), (.0065, .011), (.0065, .0135), (.0001, .015)], hw, 20, m); I.part(nm, b)
    I.anchor('lap', frame((.113, .065, -.02), (1, 0, 0), (0, 1, 0))); I.anchor('forearm', frame((-.158, -.01, -.002), (-1, 0, .8), (0, 1, 0))); I.anchor('back', frame((0, .02, -.042), (0, 0, -1), (0, 1, 0))); I.meta['outline'] = o * I.scale; I.meta['body_z'] = (-.042 * I.scale, 0.)

define('ginger', '#a35a26', .55, coat=.25, pattern='noise', size=45, dark='#7c3d15'); define('gingerneck', '#8a4a22', .4, coat=.6, pattern='wood', dark='#5d2c10', light='#ad6a38'); define('icing', '#fff7ea', .38, coat=.5, sss=.3, sscale=.004)
define('pinebass', '#0f5a35', .22, .35, coat=1, pattern='burst', ell=(0, .02, .19, .30), stops=((0, '#2fa05a'), (.5, '#0f5a35'), (.95, '#04240f')))
def bassgtr(I):
    """the bass: a gingerbread cookie with piped icing, gumdrop knobs and icing stars (variant 1: evergreen lacquer)"""
    d = dict(FRET['bassgtr'], tail=(-.038, .010)); joint = .345; q = fretted(I, d, joint); g = Geo(); BODY, NK = (('ginger', 'gingerneck'), ('pinebass', 'maple'))[I.variant % 2]; hw = 'gold'
    o = spline([(0, -.182), (.075, -.187), (.142, -.160), (.172, -.100), (.160, -.035), (.128, .020), (.112, .080), (.120, .145), (.146, .195), (.160, .240), (.146, .264), (.116, .256), (.088, .222), (.058, .205), (.036, .222), (.034, .285), (.033, .343), (0, .3465), (-.034, .347), (-.055, .335), (-.082, .345), (-.112, .388), (-.142, .418), (-.166, .408), (-.170, .372), (-.156, .310), (-.139, .240), (-.120, .165), (-.114, .095), (-.130, .030), (-.162, -.030), (-.174, -.095), (-.148, -.155), (-.080, -.186)], 340, True)
    n = len(o); g.slab(o, -.043, 0, BODY, .011, .011, 6); nn = outnormals(o); i = np.arange(n); s_ = i / n * 2 * math.pi
    p = o - nn * (.0165 + .0026 * np.sin(s_ * 46))[:, None]; g.tube(np.c_[p, np.full(n, .0008)], .0026 * (1 + .12 * np.sin(s_ * 23)), 'icing', 9, True) if I.variant % 2 == 0 else g.tube(np.c_[o - nn * .003, np.full(n, -.004)], .0036, 'fbinding', 10, True)
    neck(g, q, d, joint, NK, 'rosewood', 'gold', 'fbinding', .006); g.slab(spline([(.031, .24), (.032, .29), (.030, .343), (0, .356), (-.030, .343), (-.032, .29), (-.031, .24)], 60, True), -.036, .004, NK, .001, .010)
    for f in (3, 5, 7, 9, 12, 15, 17, 19, 21):
        y = (q['yf'](f) + q['yf'](f - 1)) / 2; r = .0088
        for x in ((0,) if f != 12 else (-.013, .013)): h_ = float(q['fb'](x, y)); g.lathe([(r, 0), (r * .97, .0003), (.0001, .0004)], 'gumwhite' if f % 2 else 'pearl', 24, T(x, y, h_ - .00005 - r * r / 2 / d['Rb'])); put_flake(g, r * .85, 'gold', T(x, y, h_ + .0002))
    g.box(.084, .052, .0045, hw, .0018, c=(0, -.018, .002)); g.box(.084, .006, .012, hw, .0018, c=(0, -.040, .006))
    for k in range(1, 5): x = q['X'](k, 0); z = q['zo'](k, 0) - d['r'][k - 1]; g.lathe([(.0001, -.0075), (.0052, -.0075), (.0055, -.005), (.0055, .005), (.0052, .0075), (.0001, .0075)], 'steel', 20, T(x, 0, z - .0055) @ R(90, 'Y')); g.box(.006, .02, .005, hw, .0015, c=(x, -.012, .008)); g.tube([(x, -.046, .0095), (x, -.02, .0095)], .002, hw, 8)
    for y, w in ((.060, .076), (.185, .072)): g.box(w + .012, .038, .006, 'fbinding', .003, c=(0, y, .0025)); z = q['zo'](1, y) - .0065; g.box(w, .026, z, 'satin', .005, c=(0, y, z / 2)); [g.lathe([(.0035, 0), (.003, .001), (.0001, .0013)], hw, 14, T(q['X'](k, y) + sg * .0055, y, z - .0003)) for k in range(1, 5) for sg in (-1, 1)]
    for (x, y), m in zip(((.112, -.045), (.128, -.082), (.108, -.118), (.070, -.142)), ('gumred', 'gumgreen', 'gumyellow', 'gumwhite')): g.lathe([(.0115, 0), (.0122, .002), (.0112, .0075), (.009, .0125), (.0055, .0155), (.0001, .0163)], m, 28, T(x, y, .0002))
    if I.variant % 2 == 0:
        for x, y, r in ((-.118, -.085, .017), (-.084, .262, .012), (.079, .158, .010), (-.141, .372, .006)): [g.tube(np.c_[np.linspace(a[0], b[0], 5) + x, np.linspace(a[1], b[1], 5) + y, np.full(5, .0008)], w * .8, 'icing', 7) for (a, b), w in flake_arms(r)]
        hs = spline([(0, -.012), (.013, .003), (.011, .013), (.004, .012), (0, .006), (-.004, .012), (-.011, .013), (-.013, .003)], 60, True) * 1.05 + A((-.070, .010)); g.slab(hs, 0, .003, 'gumred', .0025, 0)
    ol = spline([(.0215, 0), (.024, .015), (.040, .045), (.043, .10), (.041, .155), (.047, .195), (.038, .222), (.014, .225), (0, .210), (-.014, .225), (-.038, .222), (-.047, .195), (-.041, .155), (-.043, .10), (-.040, .045), (-.024, .015), (-.0215, 0), (0, -.001)], 200, True)
    H = headstock(g, q, ol, [(.021, .062), (.022, .130), (-.022, .130), (-.021, .062)], (1, 1, -1, -1), .016, 10., NK, BODY if I.variant % 2 == 0 else 'green', hw, None, btn='gold'); nn = outnormals(ccw(ol)); p = ccw(ol) - nn * .0055; p = p[p[:, 1] > .012]; g.tube(np.c_[p, np.full(len(p), .0008)], .0017, 'icing', 8, M=H); put_flake(g, .013, 'icing', H @ T(0, .182, .0002), lift=.0004)
    I.part('body', g); I._make_strings(4, d['mats'])
    for nm, p, no in (('strap_a', (-.150, .4155, -.021), (-.2, 1, 0)), ('strap_b', (0, -.1825, -.021), (0, -1, 0))):
        m = frame(p, no, (0, 0, 1)); I.anchor(nm, m); I.part(nm, Geo().lathe([(.0045, -.003), (.0045, .001), (.003, .004), (.003, .009), (.0065, .011), (.0065, .0135), (.0001, .015)], hw, 20, m))
    I.anchor('lap', frame((.111, .085, -.02), (1, 0, 0), (0, 1, 0))); I.anchor('forearm', frame((-.150, -.01, -.004), (-1, 0, .8), (0, 1, 0))); I.anchor('back', frame((0, .02, -.043), (0, 0, -1), (0, 1, 0))); I.meta['outline'] = o * I.scale; I.meta['body_z'] = (-.043 * I.scale, 0.)

define('mosaic', '#b5121b', .4, coat=1, pattern='candy', light='#12613a', pitch=.0075, turn=.5, duty=.5)
def nylon(I):
    """a classical guitar: spruce top, rosewood back and sides, a red-and-green mosaic rosette, slotted head"""
    d = dict(FRET['nylon'], tail=(-.009, .0065), nutmat='ivory'); joint = .3255; q = fretted(I, d, joint); g = Geo()
    h = [(0, -.166), (.075, -.158), (.142, -.118), (.180, -.045), (.176, .030), (.140, .092), (.1165, .140), (.119, .185), (.136, .230), (.138, .275), (.110, .312), (.060, .3255)]; o = spline(h + [(0, .327)] + [(-x, y) for x, y in h[:0:-1]], 260, True); HY = .172; hole = circle(.0435, 72, (0, HY)); n = len(o); nn = outnormals(o)
    top = g.sheet(o, lambda x, y, dd, hill: -.0015 + .0015 * hill ** .5, 'spruce', [hole], .008, wall=.004, wallmat='spruce'); g.sheet(o, lambda x, y, dd, hill: -.098 - .006 * hill, 'rose_side', step=.014, flip=True); g.grid(np.stack([np.c_[o, np.full(n, z)] for z in (-.098, -.0015)]), 'rose_side', True)
    for z in (-.0018, -.0975): g.tube(np.c_[o - nn * .001, np.full(n, z)], .0028, 'rosewood', 8, True)
    pu = np.c_[o - nn * .0055, np.full(n, 0.)]; pu[:, 2] = top(pu[:, 0], pu[:, 1]); pu = np.vstack([pu, pu[:1]]); g.strip(pu, .0026, (0, 0, 1), 'fbinding', lift=.0002); pu[:-1, :2] -= nn * .0026; pu[-1] = pu[0]; g.strip(pu, .0016, (0, 0, 1), 'dark', lift=.00025)
    def ring(r, w, m, l):
        a = np.linspace(0, 2 * math.pi, 97); g.strip(np.c_[r * np.sin(a), HY + r * np.cos(a), top(r * np.sin(a), HY + r * np.cos(a))], w, (0, 0, 1), m, lift=l)
    for r, w, m, l in ((.0555, .0175, 'dark', .0002), (.0480, .0014, 'fbinding', .0004), (.0630, .0014, 'fbinding', .0004), (.0555, .0095, 'mosaic', .0004), (.0502, .0008, 'gold', .0005), (.0608, .0008, 'gold', .0005)): ring(r, w, m, l)
    for i in range(12): a = 2 * math.pi * i / 12 + .26; put_flake(g, .0042, 'fbinding', T(.0555 * math.sin(a), HY + .0555 * math.cos(a), top(.0555 * math.sin(a), HY + .0555 * math.cos(a))[0]), lift=.0006)
    neck(g, q, d, joint, 'rosewood', 'ebony', 'chrome', None, .070)
    g.slab(rrect(.19, .029, .004) + A((0, -.004)), .0002, .0055, 'rosewood', .0025, 0); g.slab(rrect(.084, .029, .002) + A((0, -.004)), .0002, .0095, 'rosewood', .0015, 0); z1 = q['zo'](1, 0) - .0006; g.box(.074, .0026, z1, 'ivory', .001, c=(0, 0, z1 / 2)); g.box(.080, .009, .0016, 'mosaic', .0004, c=(0, -.0125, .0099))
    for k in range(1, 7): x = q['X'](k, 0) * .97; g.tube([(x - .003, -.0165, .0098), (x + .003, -.0155, .0116), (x + .001, -.009, .0108), (x - .002, -.0135, .0114)], .0007, d['mats'][k - 1], 6)
    # slotted head
    H = T(0, q['L'] + .004, q['fb'](0, q['L']) - .005) @ R(-13, 'X'); ol = spline([(.0265, 0), (.0285, .012), (.0365, .035), (.0365, .09), (.0365, .150), (.0395, .172), (.028, .182), (.012, .180), (0, .192), (-.012, .180), (-.028, .182), (-.0395, .172), (-.0365, .150), (-.0365, .09), (-.0365, .035), (-.0285, .012), (-.0265, 0), (0, -.001)], 200, True); sl = [rrect(.0145, .112, .007) + A((sg * .0165, .092)) for sg in (1, -1)]
    g.sheet(ol, lambda x, y, *_: np.zeros(len(x)), 'rosewood', sl, .009, H, wall=.021); g.sheet(ol, lambda x, y, *_: np.full(len(x), -.021), 'rosewood', sl, .009, H, flip=True); g.grid(np.stack([np.c_[ccw(ol), np.full(200, z)] for z in (-.021, 0)]), 'rosewood', True, M=H); c = np.vstack([ccw(ol), ccw(ol)[:1]]); g.tube(np.c_[c, np.full(len(c), -.0008)], .0011, 'fbinding', 6, M=H); holly(g, H, .017, ((0, 1), (180, 1), (90, .7)), 3, c=(0, .166))
    for k in range(1, 7):
        sg = 1 if k < 4 else -1; y = (.050, .088, .126)[k - 1 if k < 4 else 6 - k]; g.tube([(sg * .003, y, -.010), (sg * .0355, y, -.010)], .0045, 'fbinding', 14, M=H); g.box(.0015, .016, .013, 'gold', .0005, H @ T(sg * .0372, y, -.0105)); g.tube([(sg * .037, y - .005, -.0125), (sg * .046, y - .005, -.0125), (sg * .047, y - .005, -.017), (sg * .047, y - .005, -.0285)], .0017, 'gold', 8, M=H); g.slab(spline([(-.006, 0), (-.0075, .006), (0, .0145), (.0075, .006), (.006, 0), (0, -.001)], 28, True), -.0022, .0022, 'pearl', .0018, M=H @ T(sg * .047, y - .005, -.027) @ R(-90, 'X') @ R(90, 'Y')); q['posts'][k] = tuple(H @ Vector((sg * (.0105 + .004 * (k % 3 == 1)), y - .001, -.0052)))
        g.tube([(sg * (.010 + .0012 * t), y + .0052 * math.sin(t * 6.283 * .99), -.010 + .0052 * math.cos(t * 6.283 * .99)) for t in np.linspace(0, 4, 40)], .0007, d['mats'][k - 1], 5, M=H)
    I.part('body', g); I._make_strings(6, d['mats']); I.anchor('lap', frame((.1165, .140, -.05), (1, 0, 0), (0, 1, 0))); I.anchor('forearm', frame((-.172, .005, -.002), (-1, 0, .8), (0, 1, 0))); I.anchor('back', frame((0, .02, -.104), (0, 0, -1), (0, 1, 0))); I.anchor('strap_a', frame((-.03, .327, -.07), (0, 1, 0), (0, 0, 1))); I.anchor('strap_b', frame((0, -.166, -.05), (0, -1, 0), (0, 0, 1)))
    I.meta['outline'] = o * I.scale; I.meta['body_z'] = (-.104 * I.scale, 0.)

# ================================================================ bowed instruments
# body length, half widths as a fraction of it, ribs, bridge place, nut, end of the fingerboard, arching of top and back, bridge height above the top, spacing at bridge and nut, arc of the bridge
define('violinwood', '#a8481a', .2, coat=1, crough=.08, pattern='wood', dark='#8a3510', light='#bd5f24', grain=420); define('violinback', '#7d2c0e', .2, coat=1, pattern='flame', dark='#4f1806', light='#c8702e', grain=150, flk=95., fl=5.)
define('violawood', '#8a3a16', .22, coat=1, pattern='wood', dark='#6f2b0e', light='#a04e20', grain=360); define('violaback', '#6a240c', .22, coat=1, pattern='flame', dark='#421405', light='#ad5a24', grain=130, flk=80., fl=4.5)
define('cellowood', '#a33c15', .22, coat=1, pattern='wood', dark='#852d0e', light='#b85522', grain=260); define('celloback', '#74260d', .22, coat=1, pattern='flame', dark='#481505', light='#bd6128', grain=80, flk=55., fl=2.5)
define('basswood', '#6d3416', .25, coat=1, pattern='wood', dark='#552710', light='#80431f', grain=200); define('bassback', '#51230e', .25, coat=1, pattern='flame', dark='#301106', light='#86481f', grain=55, flk=40., fl=1.8)
define('bowstick', '#5a1f0d', .28, coat=1, pattern='wood', dark='#35110a', light='#7a3018', axis='x', grain=200); define('hair', '#f4eee0', .7, sheen=.5); define('silver', '#d9dde2', .18, 1.)
BOWED = dict(
    violin=dict(L=.356, w=1., rib=.031, yb=.161, nut=.486, fb=.216, h=.0150, bh=.034, sb=.0345, sn=.0168, Rb=.042, th=.0205, tune=(76, 69, 62, 55), r=(.00036, .00046, .00054, .00062), gaps=(.0008, .0042), hold='chin', wood='violin', bow=dict(hair=.65, w=.0105, d=1.)),
    viola=dict(L=.410, w=1.0, rib=.036, yb=.185, nut=.558, fb=.248, h=.0170, bh=.038, sb=.0385, sn=.0185, Rb=.047, th=.0225, tune=(69, 62, 55, 48), r=(.0004, .0005, .0006, .0007), gaps=(.0009, .0048), hold='chin', wood='viola', bow=dict(hair=.64, w=.0112, d=1.08)),
    cello=dict(L=.755, w=1.0, rib=.116, yb=.340, nut=1.030, fb=.448, h=.0270, bh=.088, sb=.047, sn=.0225, Rb=.064, th=.030, tune=(57, 50, 43, 36), r=(.0007, .0009, .0011, .0013), gaps=(.0012, .0068), hold='pin', pin=.30, wood='cello', bow=dict(hair=.60, w=.0125, d=1.3)),
    dbass=dict(L=1.110, w=1.03, rib=.185, yb=.470, nut=1.520, fb=.655, h=.0330, bh=.150, sb=.081, sn=.031, Rb=.090, th=.038, tune=(43, 38, 33, 28), r=(.0011, .0014, .0017, .0021), gaps=(.0018, .0100), hold='pin', pin=.17, wood='bass', bow=dict(hair=.55, w=.015, d=1.5)))
def _outline(kind):
    """half of the outline as fractions of the body length: lower bout, corner, waist, corner, upper bout"""
    if kind == 'dbass':
        a = [(0, .0), (.10, .010), (.200, .052), (.262, .125), (.281, .215), (.268, .295), (.252, .340)]; b = [(.262, .366), (.226, .384), (.190, .430), (.178, .495), (.192, .556), (.232, .588)]; c = [(.219, .628), (.222, .690), (.215, .765), (.183, .840), (.130, .905), (.082, .952), (.048, .988), (0, 1.003)]
    else:
        a = [(0, .0), (.075, .003), (.165, .026), (.236, .083), (.281, .185), (.283, .290), (.258, .372), (.244, .407)]; b = [(.262, .438), (.214, .447), (.176, .487), (.155, .545), (.158, .598), (.180, .640), (.224, .655)]; c = [(.214, .688), (.224, .735), (.236, .800), (.229, .870), (.192, .938), (.130, .985), (.060, 1.001), (0, 1.003)]
    # corners: the bouts' curves run into the points at the first and the last of the middle list
    s1 = spline(a + [b[0]], 70); s2 = spline(b, 60) ; s3 = spline([b[-1]] + c, 70); return np.vstack([s1[:-1], s2[:-1], s3])
def bowed(I):
    k_ = I.kind; d = BOWED[k_]; g = Geo(); L, RIB, yb, NUT, fbE, sc = d['L'], d['rib'], d['yb'], d['nut'], d['fb'], I.scale; W, BK = d['wood'] + 'wood', d['wood'] + 'back'; u = L / .356; e = u ** .75    # u: size, e: thickness of small parts
    half = _outline(k_) * L * A((d['w'], 1)); o = np.vstack([half, (half * A((-1, 1)))[-2:0:-1]]); n = len(o); nn = outnormals(o); edge = .0022 * e; ov = o + nn * .0028 * e
    ZT = RIB / 2 + d['h']; zb, zn = ZT + d['bh'], RIB / 2 + d['h'] * .3 + .0085 * e + .0025 * e                    # string height at the middle of the bridge, and over the nut
    sx = lambda k, y: (d['sb'] + (d['sn'] - d['sb']) * (y - yb) / (NUT - yb)) * (.5 - (k - 1) / 3); drop = lambda x: x * x / (2 * d['Rb']); zc = lambda y: zb + (zn - zb) * (y - yb) / (NUT - yb)
    dn = drop(d['sn'] / 2); zs = lambda k, y: (lambda t: zc(y) - (drop(sx(k, yb)) * (1 - t) + drop(sx(k, NUT)) * t))((y - yb) / (NUT - yb)); r = d['r']
    def fb(x, y): t = np.clip((NUT - A(y, float)) / (NUT - fbE), 0, 1); return zc(y) - drop(A(x, float)) - (d['gaps'][0] + (d['gaps'][1] - d['gaps'][0]) * t)
    fh = lambda y: sx(1, y) + .0042 * e; stop_y = lambda s: yb + (NUT - yb) * 2 ** (-s / 12); I.meta.update(scale_length=(NUT - yb) * sc, tuning=d['tune'], string_r=[q * sc for q in r], strings=4, stop_y=lambda s: stop_y(s) * sc, body_length=L * sc, body_z=(-(RIB / 2 + d['h']) * sc, ZT * sc), bridge_y=yb * sc, nut_y=NUT * sc, board_end=fbE * sc, pitch=lambda string, semitones: d['tune'][string - 1] + semitones)
    # anchors
    norm = lambda k, y: unit((sx(k, y) / d['Rb'], 0, 1)); dirs = lambda k: A((sx(k, NUT) - sx(k, yb), NUT - yb, zs(k, NUT) - zs(k, yb)))
    def pressed(k, s): y = stop_y(s); x = sx(k, y); return A((x, y, min(zs(k, y), float(fb(x, y)) + r[k - 1] + .00005) if s > 0 and y > fbE + .003 else zs(k, y)))
    def stop(string, semitones, pressed_=True): p = pressed(string, semitones); y = p[1]; return frame(p if pressed_ else (p[0], y, zs(string, y)), norm(string, y), dirs(string))
    def contact(string, pos=.42): y = yb + (fbE - yb) * pos; q = norm(string, y); return frame(A((sx(string, y), y, zs(string, y))) + q * r[string - 1], q, dirs(string))
    side = -1 if d['hold'] == 'chin' else 1                          # the bow hand is on the high string's side for violins, on the low string's side for cello and bass
    def bdir(string, pos=.42): m = contact(string, pos); return (m.to_3x3() @ Vector((side, 0, 0))).normalized()
    def bow_frame(string, s=.5, pos=.42, tilt=0., skew=0.):
        """where the bow object goes so that the point s (0 frog .. 1 tip) of its hair lies on the string. tilt: degrees the stick leans to the fingerboard, skew: degrees off square"""
        m = contact(string, pos); m = m @ R(-skew, 'Z'); x = m.to_3x3() @ Vector((side, 0, 0)); z = m.to_3x3() @ Vector((0, 0, 1)); w = x.cross(z); rot = Matrix((x, z, w)).transposed().to_4x4() @ R(tilt * side, 'X'); return Matrix.Translation(m.translation) @ rot @ T(-s * d['bow']['hair'], 0, 0)
    I.anchor('stop', stop); I.anchor('bow_contact', contact); I.anchor('bow_dir', bdir); I.anchor('bow_frame', bow_frame); I.anchor('normal', Vector((0, 0, 1))); I.anchor('neck_axis', Vector((0, 1, 0))); I.anchor('string_dir', lambda string=1: Vector(unit(dirs(string)))); I.anchor('pizz', lambda string: (lambda y: frame((sx(string, y), y, zs(string, y)), norm(string, y), dirs(string)))(fbE + .10 * (NUT - fbE)))
    NB = lambda y: fb(0, y) - .006 * e; nk = lambda y: d['th'] * (.62 + .22 * (NUT - y) / (NUT - L)); hl_ = lambda y: max(0, 1 - (y - L + .012 * u) / (.05 * u)) ** 2 if y < L + .038 * u else 0
    back = lambda y: NB(y) - nk(y) - (RIB * .5 + NB(L) - nk(L)) * hl_(y) * .85          # the neck's back at its middle, with the heel
    def thumb(semitones=2.): y = max(L + .006 * u, stop_y(max(.5, semitones))); t = (back(y + .001) - back(y - .001)) / .002; return frame((0, y, back(y)), (0, t, -1), (0, 1, 0))
    I.anchor('thumb', thumb); I.meta['neck_half'] = lambda s: fh(stop_y(s)) * sc
    # body
    top_a = lambda x, y, dd, hill: RIB / 2 + d['h'] * np.clip(hill, 0, 1) ** .62 - .0010 * e * np.exp(-((dd - .0075 * e) / (.004 * e)) ** 2)
    fhs = []
    for sg in (-1, 1):
        eT, eB = (.062 * L, yb + .115 * L), (.117 * L, yb - .102 * L); t = np.linspace(0, 1, 30); x = eT[0] + (eB[0] - eT[0]) * t + .026 * L * np.sin(2 * math.pi * t) * .55 + .012 * L * np.sin(math.pi * t); y = eT[1] + (eB[1] - eT[1]) * t; c = np.c_[x, y]; tg = np.gradient(c, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; q = np.c_[-tg[:, 1], tg[:, 0]]; w = .0062 * L * (.55 + .9 * np.sin(math.pi * t))
        lim = lambda a0, a1, c_, rr: [(c_[0] + rr * math.cos(math.radians(a)), c_[1] + rr * math.sin(math.radians(a))) for a in np.linspace(a0, a1, 14)]
        f = np.vstack([c[2:-2] + (q * w[:, None])[2:-2], lim(10, -250, (eB[0] - .004 * L, eB[1] - .004 * L), .0125 * L), (c - q * w[:, None])[2:-2][::-1], lim(190, -70, (eT[0] + .003 * L, eT[1] + .004 * L), .0100 * L)]); fhs.append(resample(np.vstack([f, f[:1]]), 80, True) * A((sg, 1)))
    top = g.sheet(ov, lambda *a: top_a(*a) + edge, W, fhs, .0065 * u, wall=.004 * e, wallmat='dark'); g.sheet(ov, lambda x, y, dd, hill: -RIB / 2 - edge - .85 * d['h'] * np.clip(hill, 0, 1) ** .62, BK, step=.010 * u, flip=True)
    g.sheet(o, lambda x, y, dd, hill: np.full(len(x), -RIB / 2 + .001), 'dark', step=.03 * u); g.grid(np.stack([np.c_[o, np.full(n, z)] for z in (-RIB / 2, RIB / 2)]), BK, True)
    for z0, m in ((RIB / 2, W), (-RIB / 2, BK)): s_ = 1 if z0 > 0 else -1; a = np.linspace(-math.pi / 2, math.pi / 2, 7); ring = [np.c_[o - nn * .001, np.full(n, z0)]] * (z0 > 0) + [np.c_[ov + nn * (edge * .55 * math.cos(t)), np.full(n, z0 + s_ * edge * .5 + edge * .5 * math.sin(t))] for t in a] + [np.c_[o - nn * .001, np.full(n, z0)]] * (z0 < 0); g.grid(np.stack(ring), m, True)
    pu = ov - nn * .0047 * e; pu = np.vstack([pu, pu[:1]]); pz = top(pu[:, 0], pu[:, 1]); g.strip(np.c_[pu, pz], .0014 * e, (0, 0, 1), 'dark', lift=.00025 * e); g.strip(np.c_[pu, pz], .0005 * e, (0, 0, 1), 'bridgewood', lift=.00032 * e)
    # neck, fingerboard, nut
    rings = []
    for y in np.r_[np.linspace(L - .012 * u, L + .04 * u, 14)[:-1], np.linspace(L + .04 * u, NUT + .006 * e, 14)]: h = min(fh(min(y, NUT)), .0135 * e + .0055 * e * max(0, 1 - (y - L) / (.12 * u))) ; t = np.linspace(0, math.pi, 17); hl = hl_(y); dp = NB(y) - back(y); rings.append(np.c_[-h * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** .85, np.full(17, y), NB(y) - dp * np.sin(t) ** (.85 - .35 * hl)][::-1])
    g.loft(rings, BK); rings = []
    for y in np.linspace(fbE, NUT - .0004, 20): h = fh(y); x = np.linspace(h, -h, 13); rings.append(np.vstack([[(h * .97, y, fb(h, y) - .0062 * e)], np.c_[x, np.full(13, y), fb(x, y)], [(-h * .97, y, fb(h, y) - .0062 * e)]])[::-1])
    g.loft(rings, 'ebony'); h = fh(NUT); x = np.linspace(h, -h, 9); g.loft([np.vstack([[(h, y, fb(h, NUT) - .006 * e)], np.c_[x, np.full(9, y), zc(NUT) - drop(x) + z], [(-h, y, fb(h, NUT) - .006 * e)]])[::-1] for y, z in ((NUT - .0004, -.0001), (NUT + .005 * e, -.0008 * e))], 'ebony')
    # pegbox and scroll: a tapered beam that rolls up, its turns widening to the eye
    zp = NB(NUT) - nk(NUT) * .5; big = k_ in ('cello', 'dbass'); R0 = .0215 * e; pl = .066 * u ** .88; c0 = A((NUT + pl + .008 * e, zp - .1 * pl)); path, wid, thk = [], [], []
    for t in np.linspace(0, 1, 16)[:-1]: path.append((NUT + .004 * e + t * (pl - .006 * e), zp - .11 * pl * t + .012 * e * t * t)); wid.append(.0118 * e * (1 - .30 * t)); thk.append(nk(NUT) * .52 * (1 - .25 * t))
    for th in np.linspace(0, 2.15 * 2 * math.pi, 90): q = R0 * math.exp(-.135 * th); a = -math.pi / 2 * 0 - th; path.append((c0[0] + q * math.sin(th + .15) * .98 + 0, c0[1] + .004 * e + R0 * .0 - q * math.cos(th + .15))); wid.append(e * (.0080 + .0062 * min(1, th / (1.7 * 2 * math.pi)) ** 1.5)); thk.append(q * .30)
    path = A(path); P3 = np.c_[np.zeros(len(path)), path]
    for _ in range(3): P3[1:-1] = (P3[:-2] + 2 * P3[1:-1] + P3[2:]) / 4
    tg = np.gradient(P3, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; a = np.linspace(0, 2 * math.pi, 21)[:-1]; ca, sa = np.cos(a), np.sin(a); sq = lambda v: np.sign(v) * np.abs(v) ** .55; rings = [p + w * sq(ca)[:, None] * A((1, 0, 0)) + th * sq(sa)[:, None] * np.cross(t, (1, 0, 0)) for p, t, w, th in zip(P3, tg, wid, thk)]
    g.grid(np.stack(rings), BK, True, BK, BK); g.lathe([(.0001, -.0163 * e), (.0045 * e, -.0158 * e), (.0055 * e, -.0148 * e), (.0055 * e, .0148 * e), (.0045 * e, .0158 * e), (.0001, .0163 * e)], BK, 24, T(0, *P3[-1][1:]) @ R(90, 'Y'))
    pbz = lambda y: np.interp(y, path[:14, 0], path[:14, 1]) + np.interp(y, path[:14, 0], thk[:14]); y = np.linspace(NUT + .010 * e, NUT + pl * .86, 10); g.strip(np.c_[y * 0, y, pbz(y)], .0125 * e * (1 - .25 * (y - NUT) / pl), (0, 0, 1), 'dark', lift=.0004 * e)
    posts = {}
    for i, k in enumerate((4, 1, 3, 2)):                              # pegs: G and E below, D and A above
        y = NUT + pl * (.20 + .20 * i); sd = 1 if k <= 2 else -1; z = float(pbz(y)) - .0052 * e; g.lathe([(.0026 * e, -.018 * e), (.0040 * e, .024 * e)], 'ebony' if k_ != 'dbass' else 'brass', 14, T(0, y, z) @ R(90 * sd, 'Y'), True, True); posts[k] = (sx(k, NUT) * .35, y, z + .0030 * e)
        if k_ == 'dbass': g.box(.002, .042, .030, 'brass', .0008, c=(sd * .0275, y, z)); g.lathe([(.013, 0), (.013, .004), (.011, .005), (.0001, .005)], 'brass', 26, T(sd * .0285, y, z) @ R(90 * sd, 'Y')); g.tube([(sd * .034, y - .012, z - .008), (sd * .066, y - .012, z - .012)], .003, 'brass', 10); g.slab(spline([(0, -.006), (.012, -.017), (.026, -.012), (.026, .012), (.012, .017), (0, .006)], 32, True), -.003, .003, 'brass', .002, M=T(sd * .064, y - .012, z - .012) @ R(0 if sd > 0 else 180, 'Z'))
        else: hp = spline([(0, -.0032), (.004, -.0045), (.010, -.0092), (.017, -.0085), (.0205, 0), (.017, .0085), (.010, .0092), (.004, .0045), (0, .0032)], 36, True) * e; m = T(sd * .023 * e, y, z) @ R(0 if sd > 0 else 180, 'Z') @ R(35 * (i % 3), 'X'); g.slab(hp, -.0026 * e, .0026 * e, 'ebony', .0022 * e, M=m); g.lathe([(.0048 * e, 0), (.0048 * e, .0018 * e)], 'gold', 16, T(sd * .0218 * e, y, z) @ R(90 * sd, 'Y'), True, True); g.ball(.0018 * e, 'gold', T(sd * .0438 * e, y, z), 10, 7)
    # bridge: feet on the top, a waist, a heart, kidneys; cut to the strings' arc
    fx = d['sb'] * .60; bw = d['sb'] / 2 + .0045 * e; z0 = float(top(A([fx]), A([yb]))[0]) - .0004; H = zb - z0; xt = np.linspace(bw, -bw, 15); arc = np.c_[xt, H - drop(xt) - .0004 * e]; Ha = H - drop(bw); kn = [tuple(q_) for q_ in spline([(bw * 1.0, Ha - .0012 * e), (bw * .985, .84 * Ha), (bw * .88, .66 * Ha), (bw * 1.0, .43 * Ha), (fx * .90, .20 * Ha), (fx * 1.02, .085 * Ha), (fx * 1.16, .04 * Ha), (fx * 1.18, 0)], 26)]; low = [tuple(q_) for q_ in spline([(fx * .50, 0), (fx * .56, .07 * Ha), (fx * .42, .17 * Ha), (fx * .12, .21 * Ha)], 10)]; bo = np.vstack([[(-x_, z_) for x_, z_ in low], low[::-1], kn[::-1], arc, [(-x_, z_) for x_, z_ in kn]])
    hs = [spline([(0, .33), (.10, .42), (.085, .49), (.03, .49), (0, .455), (-.03, .49), (-.085, .49), (-.10, .42)], 30, True) * H * A((.9, 1))] + [spline([(s_ * .60 * bw, .40 * H), (s_ * .84 * bw, .47 * H), (s_ * .72 * bw, .60 * H), (s_ * .56 * bw, .53 * H)], 24, True) for s_ in (1, -1)]; BM = lambda y_: T(0, y_, z0) @ R(90, 'X')
    for y_, fl in ((yb - .0022 * e, False), (yb + .0022 * e, True)): g.sheet(bo, lambda x_, y__, *_: np.zeros(len(x_)), 'bridgewood', hs, .004 * u, BM(y_), flip=fl, wall=-.0044 * e if not fl else 0)
    g.grid(np.stack([np.c_[ccw(bo), np.full(len(bo), z_)] for z_ in (-.0022 * e, .0022 * e)]), 'bridgewood', True, M=BM(yb))
    # tailpiece, gut, saddle, tuners, chinrest or endpin
    ty0, ty1 = .034 * L, yb - .150 * L * (1 if not big else .9); zt0, zt1 = RIB / 2 + d['h'] * .55 + .010 * e, zb - (.012 if not big else .034) * e * 1.15; tl = ty1 - ty0; tw = d['sb'] * .60; tp = spline([(tw * .42, 0), (tw * .62, tl * .35), (tw * .93, tl * .82), (tw * .94, tl * .97), (0, tl * 1.0), (-tw * .94, tl * .97), (-tw * .93, tl * .82), (-tw * .62, tl * .35), (-tw * .42, 0), (0, -tl * .02)], 90, True); TM = T(0, ty0, zt0) @ R(math.degrees(math.atan2(zt1 - zt0, tl)), 'X'); th_ = .0055 * e
    g.slab(tp, -th_, 0, 'ebony', .0024 * e, .001 * e, 5, M=TM); holly(g, TM, .30 * tw, ((160, 1), (20, 1), (270, .8)), 3, c=(0, tl * .50)); g.box(.030 * e, .006 * e, .008 * e, 'ebony', .002 * e, c=(0, .0025 * e, RIB / 2 + .004 * e))
    for sg in (-1, 1): g.tube(spline([TM @ Vector((sg * tw * .25, .003 * e, -th_ * .8)), (sg * .006 * e, .001 * e, RIB / 2 + .0088 * e), (sg * .005 * e, -.0045 * e, RIB / 2 - .001 * e), (0, -.005 * e, 0)], 24), .0010 * e, 'dark', 8)
    ends = {}
    for k in range(1, 5):
        q = TM @ Vector((tw * .80 * (.5 - (k - 1) / 3) * 2 * .82, tl * .90, .0012 * e)); ends[k] = tuple(q); g.lathe([(.0021 * e, 0), (.0021 * e, .007 * e), (.0032 * e, .0085 * e), (.0032 * e, .0125 * e), (.0001, .013 * e)], 'silver' if not big else 'gold', 14, T(q.x, q.y - .011 * e, q.z - .001 * e)); g.box(.0042 * e, .014 * e, .002 * e, 'silver' if not big else 'gold', .0008 * e, T(q.x, q.y - .006 * e, q.z - .0008 * e))
    if d['hold'] == 'chin':
        cup = spline([(-.012, -.004), (.004, .012), (.002, .034), (-.020, .044), (-.048, .040), (-.066, .020), (-.060, -.002), (-.036, -.010)], 80, True) * u + A((-.009 * u, .014 * u)); cc = A((-.040, .031)) * u; cz = float(top(A([cc[0]]), A([cc[1]]))[0]) + .0055 * e
        prof = [(.94, .0010), (1.0, .0060), (1.03, .0085), (1.035, .0115), (1.01, .0142), (.965, .0150), (.92, .0143), (.84, .0122), (.70, .0100), (.52, .0085), (.30, .0077), (.10, .0074)]; g.grid(np.stack([np.c_[cc + (cup - cc) * q_, np.full(80, cz + z_ * e)] for q_, z_ in prof]), 'ebony', True, 'ebony', 'ebony'); m_ = (cc[0], cc[1], cz + .0074 * e)
        for sg in (-1, 1): g.tube([(-.018 * u + sg * .008 * e, -.0052 * e, -RIB * .52), (-.018 * u + sg * .008 * e, -.0052 * e, RIB * .5 + .007 * e), (-.018 * u + sg * .008 * e, .010 * e, RIB * .5 + .012 * e)], .0018 * e, 'silver', 8)
        g.box(.024 * e, .010 * e, .0025 * e, 'silver', .001 * e, c=(-.018 * u, -.001 * e, -RIB * .53)); g.lathe([(.0055 * e, 0), (.0055 * e, .003 * e), (.0035 * e, .006 * e), (.0001, .0062 * e)], 'ebony', 20, T(0, -.004 * e, 0) @ R(90, 'X'))
        I.anchor('chin', frame(m_, (0, 0, 1), (0, 1, 0))); I.anchor('shoulder', frame((-.012 * u, .055 * u, -RIB / 2 - d['h'] * .7), (0, 0, -1), (0, 1, 0)))
    else:
        pl_ = d['pin']; tip = A((0, -pl_, 0)); g.lathe([(.020 * e / 1.76 * 1.5, -.002), (.020 * e / 1.76 * 1.5, .006), (.014 * e / 1.76 * 1.5, .030), (.010 * e / 1.76 * 1.4, .040), (.0001, .040)], 'ebony', 28, T(0, -.004 * e, 0) @ R(90, 'X')); rp = .0042 * e / 1.76 * 1.15; g.tube([(0, -.01, 0), (0, -pl_ + .03, 0)], rp, 'steel', 14); g.lathe([(rp * 1.9, 0), (rp * 1.9, .016), (rp * 1.2, .030), (.0012, .034)], 'rubber', 18, T(0, -pl_ + .034, 0) @ R(90, 'X'), True, True); I.anchor('endpin', frame(tip, (0, -1, 0), (0, 0, 1))); I.meta['endpin_length'] = pl_ * sc
        kx = np.interp(.52, _outline(k_)[70:130, 1], _outline(k_)[70:130, 0]) * L * d['w']; [I.anchor(nm, frame((sg * kx, .50 * L, -RIB * .1), (sg, 0, 0), (0, 1, 0))) for nm, sg in (('knee_l', 1), ('knee_r', -1))]; I.anchor('chest', frame((0, .93 * L, -RIB / 2 - d['h'] * .35), (0, 0, -1), (0, 1, 0)))
        if I.variant % 2 == 0: bow_tie(g, T(0, NUT + pl * .80, float(pbz(NUT + pl * .80)) + .001 * e) , .058 * e)
    I.part('body', g)
    def string(k, s):
        s0 = A((sx(k, yb), yb, zs(k, yb))); nu = A((sx(k, NUT), NUT, zs(k, NUT))); m = 26; hot = s > 0 and stop_y(s) > fbE + .003
        if hot: c = pressed(k, s); mid = [c + (nu - c) * .04, c + (nu - c) * .5]; mid = [A((p[0], p[1], max(p[2], float(fb(p[0], p[1])) + r[k - 1]))) for p in mid]
        else: c = s0 + (nu - s0) * .955; mid = [s0 + (nu - s0) * .97, s0 + (nu - s0) * .985]
        return np.vstack([[ends[k]], s0 + (c - s0) * np.linspace(0, 1, m)[:, None], mid, [nu, posts[k]]]), (1, m)
    I._string = string; I._make_strings(4, ('string', 'silverwound', 'silverwound', 'silverwound')); b = I.bow = Instrument('bow_' + k_, I.variant, I.scale, I.name + '.bow'); bow(b)
def bow(I):
    """the bow, a separate object: x from the frog to the tip, the hair at y = 0, the stick at +y. The hair begins at x = 0"""
    d = BOWED[I.kind[4:]]['bow']; h, w, z = d['hair'], d['w'], d['d']; g = Geo(); SH = lambda x: z * (.0185 - .0085 * np.sin(math.pi * np.clip((x + .02) / (h + .03), 0, 1)) + .0015 * x / h); x = np.linspace(-.052 * z, h + .006, 70); rad = z * (.0044 - .0014 * np.clip(x / h, 0, 1)); st = np.c_[x, SH(x), x * 0]; g.tube(st, rad, 'bowstick', 14); I.meta['hair_length'] = h * I.scale; I.meta['stick'] = lambda x_: SH(x_ / I.scale) * I.scale
    rh = SH(-.02) - .0035 * z                                          # the frog
    fo = spline([(.002, .001), (-.016 * z, .0002), (-.040 * z, .0005), (-.046 * z, .004), (-.047 * z, rh * .55), (-.046 * z, rh), (-.022 * z, rh + .0002), (.001, rh), (-.0045 * z, rh * .62), (.0015, rh * .30)], 80, True); g.slab(fo, -w * .56, w * .56, 'ebony', .0014, M=Matrix()); g.box(.004 * z, .0065 * z, w * 1.20, 'silver', .0012, c=(-.001, .0026 * z, 0))
    for sg in (-1, 1): m = T(-.024 * z, rh * .5, sg * w * .56) @ R(0 if sg > 0 else 180, 'X'); g.lathe([(.0040 * z, 0), (.0040 * z, .0005), (.0032 * z, .0006), (.0030 * z, .0002)], 'gold', 28, m); g.lathe([(.0030 * z, .0004), (.0001, .0008)], 'pearl', 28, m)
    g.lathe([(.0046 * z, 0), (.0046 * z, .012 * z), (.0036 * z, .0145 * z), (.0001, .015 * z)], 'silver', 18, T(-.051 * z, SH(-.052 * z), 0) @ R(-90, 'Y')); g.tube([(.012 * z, SH(.012 * z), 0), (.085 * z, SH(.085 * z), 0)], .0053 * z, 'silver', 16); g.tube([(.003 * z, SH(.003), 0), (.020 * z, SH(.02), 0)], .0060 * z, 'satin', 16)
    yt = SH(h); hd = spline([(h - .010 * z, yt - .001), (h - .006 * z, .006 * z), (h - .008 * z, .0012), (h + .002, .0004), (h + .012 * z, .0012), (h + .009 * z, .007 * z), (h + .006 * z, yt + .002), (h - .004, yt + .003)], 60, True); g.slab(hd, -.0046 * z, .0046 * z, 'bowstick', .0022); g.box(.021 * z, .0012, .0088 * z, 'ivory', .0005, c=(h + .001, .0006, 0))
    g.slab(np.stack([A((0, h, h, 0)), A((-w / 2, -w * .42, w * .42, w / 2))], 1), 0, .0009, 'hair', .0002, M=R(-90, 'X')); I.part('bow', g); c = lambda x_, y_, z_, no: frame((x_, y_, z_), no, (1, 0, 0))
    I.anchor('frog', c(0, 0, 0, (0, -1, 0))); I.anchor('tip', c(h, 0, 0, (0, -1, 0))); I.anchor('hair', lambda s: c(s * h, 0, 0, (0, -1, 0))); I.anchor('stick_dir', Vector((1, 0, 0)))
    def on(x_, deg): rr = z * .0060 if .003 * z <= x_ <= .020 * z else z * .0053 if .012 * z < x_ <= .085 * z else z * (.0044 - .0014 * max(0, x_ / h)); t = math.radians(deg); return c(x_, SH(x_) + rr * math.cos(t), rr * math.sin(t), (0, math.cos(t), math.sin(t)))
    # finger places on the stick, by the angle round it from the top towards +z: thumb below at the frog's nose, the others over it
    F = dict(thumb=on(.010 * z, 180), index=on(.042 * z, 35), middle=on(.014 * z, 55), ring=on(-.012 * z, 45), pinky=on(-.034 * z, 5)); I.anchor('grip', lambda finger='thumb': F[finger].copy())

# ================================================================ keyboards
define('keywhite', '#fbf7ec', .16, coat=1, sss=.1, sscale=.004); define('keyblack', '#0c0b0d', .2, coat=1); define('lacwhite', '#f6efe2', .16, coat=1, crough=.03); define('lacblue', '#0d1742', .14, .1, coat=1, crough=.03); define('lacred', '#8a0b16', .16, .1, coat=1, crough=.03)
define('plate', '#d9a23c', .32, .85); define('board', '#d9a861', .3, coat=.8, pattern='wood', dark='#c08a45', light='#efc887', grain=60); define('walnut', '#5e3018', .3, coat=.8, pattern='wood', dark='#341608', light='#83492a', grain=40, axis='z'); define('walnutx', '#5e3018', .3, coat=.8, pattern='wood', dark='#341608', light='#83492a', grain=40, axis='x')
define('paper', '#fbf4e2', .8); define('ink', '#1a1820', .8); define('pipemetal', '#eadfca', .3, 1., wear=1); define('mouthglow', '#ffb255', .5, glow=.35, ecol='#ff9a3c', flash=9.); define('stopwhite', '#fff8ea', .25, coat=1)
BLACKS = {1: -.0022, 3: .0022, 6: -.0028, 8: 0., 10: .0028}
WW = .0235
def key_x(midi, first):
    """distance of a key's middle from the left edge of the first (white) key"""
    w = lambda m: sum(1 for q in range(first, m) if q % 12 not in BLACKS); return (w(midi) + .5) * WW if midi % 12 not in BLACKS else w(midi) * WW + BLACKS[midi % 12]
def make_keys(I, lo, hi, y0, z0, manual=1, length=.150, pivot=.24, travel=.010):
    """separate keys; the low end at +x (the player's left), fronts at y0, white tops at z0"""
    tot = sum(1 for m in range(lo, hi + 1) if m % 12 not in BLACKS) * WW; X = lambda m: tot / 2 - key_x(m, lo); meshes = {}; bh = .0125; bf = .050; ang = math.degrees(math.atan(travel / pivot)); I.meta['key_deg'] = ang
    for m in range(lo, hi + 1):
        pc = m % 12; blk = pc in BLACKS; ends = (m == lo, m == hi); kk = (pc, ends)
        if kk not in meshes:
            g = Geo(); f = pivot
            if blk: g.loft([A([(-w, y, -.012), (w, y, -.012), (w, y, h - .0015), (w - .0012, y, h - .0002), (w * .3, y, h), (-w * .3, y, h), (-w + .0012, y, h - .0002), (-w, y, h - .0015)])[::-1 if False else 1][:, :] for y, w, h in ((f - length, .0050, bh), (f - bf - .009, .0050, bh), (f - bf - .004, .0050, bh - .0012), (f - bf - .001, .0051, bh - .005), (f - bf, .0053, .0)) ][::-1], 'keyblack')
            else:
                gap = .0006; cut = {}
                for sg, nb in ((1, m - 1), (-1, m + 1)): cut[sg] = abs(X(nb) - X(m)) - .0053 - .0008 if nb % 12 in BLACKS and lo <= nb <= hi else WW / 2 - gap
                h = WW / 2 - gap; o = [(h, f), (h, f - bf), (cut[1], f - bf), (cut[1], f - length), (-cut[-1], f - length), (-cut[-1], f - bf), (-h, f - bf), (-h, f)]; o = [q for i, q in enumerate(o) if i == 0 or abs(q[0] - o[i - 1][0]) + abs(q[1] - o[i - 1][1]) > 1e-6]
                p = resample(np.vstack([o, o[:1]]), 120, True); p = np.vstack([o, []]) if False else A(o); g.slab(_round(p, .0012), -.019, 0, 'keywhite', .0011, .0002, 3); g.box(WW - .0016, .004, .0022, 'keywhite', .0008, c=(0, f + .0006, -.0011))
            meshes[kk] = g.mesh(f'key{pc}{ends}')
        I.share(f'k{manual}.{m}', meshes[kk], T(X(m), y0 - pivot, z0))
    def key(midi, pressed=0., inset=None):
        """where the fingertip lands; inset: metres in from the front edge of the white keys"""
        blk = midi % 12 in BLACKS; i = (.068 if blk else .034) if inset is None else inset / I.scale; i = max(i, bf + .008) if blk else i; t = R(-ang * pressed, 'X'); return T(X(midi), y0 - pivot, z0) @ t @ frame((0, pivot - i, bh if blk else 0), (0, 0, 1), (0, -1, 0))
    return key, tot
def _round(o, r, k=3):
    """round the convex and hollow corners of a polygon a little"""
    o = ccw(o); out = []
    for i in range(len(o)):
        p, a, b = o[i], o[i - 1] - o[i], o[(i + 1) % len(o)] - o[i]; q = min(r, .45 * np.linalg.norm(a), .45 * np.linalg.norm(b)); s0, s1 = p + unit(a) * q, p + unit(b) * q
        out += [(1 - t) ** 2 * s0 + 2 * t * (1 - t) * p + t * t * s1 for t in np.linspace(0, 1, k + 1)]
    return A(out)
def wall(g, path, z0, z1, th, m, bev=.006, M=None):
    """a standing wall along an open path in xy; its outer face on the path, the thickness to the left of its direction"""
    p = A(path, float); d = np.gradient(p, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; n = np.c_[-d[:, 1], d[:, 0]]; b = bev; pr = [(0, z0 + b), (b * .3, z0 + b * .3), (b, z0), (th - b, z0), (th - b * .3, z0 + b * .3), (th, z0 + b), (th, z1 - b), (th - b * .3, z1 - b * .3), (th - b, z1), (b, z1), (b * .3, z1 - b * .3), (0, z1 - b)]
    g.loft([np.c_[p[i] + n[i] * A([q for q, _ in pr])[:, None], [z for _, z in pr]] for i in range(len(p))], m, M=M)
def sheet_music(g, M, w=.21, h=.28, seed=0, lines=6):
    """a page with staves and notes, on M's xy plane, facing its z"""
    g.box(w, h, .0012, 'paper', .0005, M); rng = np.random.default_rng(seed)
    for i in range(lines):
        y0 = h * (.36 - .72 * i / max(1, lines - 1)) if lines > 1 else 0; sp = h * .011
        for j in range(5): g.add([(-w * .42, y0 + (j - 2) * sp - .0003, .0009), (w * .42, y0 + (j - 2) * sp - .0003, .0009), (w * .42, y0 + (j - 2) * sp + .0003, .0009), (-w * .42, y0 + (j - 2) * sp + .0003, .0009)], np.array([[0, 1, 2, 3]]), 'ink', M)
        for x in np.linspace(-.36, .40, 13): q = int(rng.integers(-4, 5)); y = y0 + q * sp / 2; o = circle(sp * .62, 10) * A((1.25, 1)); g.add(np.c_[o + A((x * w, y)), np.full(10, .0011)], [list(range(10))], 'ink', M); s_ = 1 if q < 0 else -1; xx = x * w + s_ * sp * .7; g.add([(xx - .0004, y, .001), (xx + .0004, y, .001), (xx + .0004, y + s_ * sp * 3.4, .001), (xx - .0004, y + s_ * sp * 3.4, .001)], np.array([[0, 1, 2, 3]]), 'ink', M)
def swags(g, pts, sag, r=.035, bows=.10, path=None, off=0., **kw):
    """garlands hung between points, with a bow at each. path: a polyline whose points number pts are the hooks (a curved rim); off lifts the rope off it"""
    if path is not None: runs = [A(path, float)[a:b + 1] for a, b in zip(pts, pts[1:])]
    else: runs = [np.linspace(A(a, float), A(b, float), 24) for a, b in zip(pts, pts[1:])]
    for q in runs: q = resample(q, 26); t = np.linspace(0, 1, 26)[:, None]; garland(g, q - A((0, 0, 1)) * 4 * sag * t * (1 - t), r, **kw)
    hooks = [q[0] for q in runs] + [runs[-1][-1]]; ds = [q[1] - q[0] for q in runs]; de = [q[-1] - q[-2] for q in runs]
    for i, p in enumerate(hooks):
        if bows: d = unit(ds[i] if i < len(ds) else de[-1]) + unit(de[i - 1] if i else ds[0]); z = unit(np.cross(d, (0, 0, 1))); bow_tie(g, frame(p + z * r * .9, z, (0, 0, 1)), bows)

def piano(I):
    """a grand piano. Origin: the floor under the middle of the keys' front edge; the tail runs to -y"""
    zk = .735; LAC = ('lacwhite', 'lacblue', 'lacred')[I.variant % 3]; hw = 'gold'; key, tot = make_keys(I, 21, 108, 0, zk); g = Geo(); I.anchor('key', key)
    rim = np.vstack([[(-.755, .02), (-.755, -.25)], spline([(-.755, -.50), (-.735, -.66), (-.62, -.80), (-.47, -.95), (-.33, -1.15), (-.22, -1.40), (-.10, -1.64), (.07, -1.82), (.30, -1.915), (.53, -1.90), (.69, -1.79), (.755, -1.62)], 90), [(.755, -.25), (.755, .02)]]); z0, z1, th = .655, 1.0, .038
    # the path runs with the inside on its left? the tail is walked from the treble (-x) round to the bass (+x), so the inside is on the left
    wall(g, rim, z0, z1, th, LAC, .007); inner = rim.copy(); d = np.gradient(rim, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; inner = rim + np.c_[-d[:, 1], d[:, 0]] * (th - .002); inner = inner[(inner[:, 1] < -.30)]; edge = np.vstack([[(-.717, -.30)], inner, [(.717, -.30)]])
    for zz in (z0 + .012, z1 - .012): g.tube(np.c_[rim + np.c_[d[:, 1], -d[:, 0]] * .0005, np.full(len(rim), zz)], .0028, hw, 8)
    g.sheet(edge, lambda x, y, *_: np.full(len(x), .83), 'board', step=.05); g.sheet(np.vstack([[(-.74, .02)], rim[1:-1], [(.74, .02)]]), lambda x, y, *_: np.full(len(x), z0 + .004), 'black', step=.08, flip=True)
    tail = lambda x: np.interp(x, edge[:, 0], edge[:, 1])                # the inner edge of the bent side at x
    def slot(x0, x1): x = np.linspace(x0, x1, 9); return _round(np.vstack([[(x1, -.60), (x0, -.60)], np.c_[x, [tail(v) + .13 for v in x]]]), .03, 5)
    holes = [slot(a, b) for a, b in ((-.40, -.25), (-.21, -.02), (.02, .22), (.26, .44), (.48, .64))]; pe = np.vstack([[(-.70, -.315)], edge[1:-1] * A((.985, .992)), [(.70, -.315)]]); g.sheet(pe, lambda x, y, dd, hill: .868 + .006 * np.clip(dd / .03, 0, 1), 'plate', holes, .025, wall=.014)
    nst = 74
    for i in range(nst):
        x = .665 - 1.33 * i / (nst - 1); ye = tail(np.clip(x - .02, -.70, .70)) + .055; yb_ = -.335 - .03 * (i % 3) * .5
        if ye < yb_ - .08: g.tube([(x, yb_, .893), (x - .01, -.42, .899), (x - .02, ye, .892)], .0011 if i < 20 else .0006, 'wound' if i < 20 else 'string', 4); g.lathe([(.0028, 0), (.0028, .018), (.0001, .0185)], 'steel', 8, T(x, yb_, .880)); g.box(.011, .05, .016, 'satin', .002, c=(x - .012, -.505 + .06 * max(0, i - 50) / 24, .911))
    # front: key bed, slip, cheeks, fallboard, pin block, desk
    g.box(1.50, .40, .05, LAC, .006, c=(0, -.165, .635)); g.box(1.23, .020, .092, LAC, .006, c=(0, .018, .672)); [g.box(.092, .20, .115, LAC, .012, c=(sg * (tot / 2 + .0475), -.075, .705)) for sg in (-1, 1)]; g.box(tot, .15, .012, 'satin', .002, c=(0, -.09, .690)); g.tube([(tot / 2, -.1515, .748), (-tot / 2, -.1515, .748)], .003, 'felt', 8)
    fb_ = R(12, 'X'); g.box(1.42, .022, .165, LAC, .006, T(0, -.176, .825) @ fb_); g.box(1.36, .14, .022, LAC, .004, c=(0, -.255, .938)); put_flake(g, .030, hw, T(0, -.1655 + .003, .835) @ fb_ @ R(-90, 'X') @ R(180, 'Z'), lift=.0008); [g.tube([T(0, -.1645, .835) @ fb_ @ Vector((sg * a, 0, 0)) for a in (.05, .20)], .0014, hw, 6) for sg in (-1, 1)]
    D = T(0, -.385, .985) @ R(18, 'X'); do = [(.36, 0), (.36, .17), (.30, .225), (.16, .235), (0, .265), (-.16, .235), (-.30, .225), (-.36, .17), (-.36, 0)]; g.slab(_round(do, .03, 5), -.008, .008, LAC, .004, M=D @ R(90, 'X') @ R(180, 'Y')); g.box(.74, .045, .012, LAC, .003, c=(0, -.366, .985)); g.box(.70, .14, .014, LAC, .003, c=(0, -.42, .972))
    for i, x in enumerate((.115, -.105)): sheet_music(g, D @ T(x, .0105, .145) @ R(-90, 'X') @ R(180, 'Z'), .205, .265, i + 3)
    # legs, lyre, pedals
    leg = [(.036, 0), (.040, .012), (.030, .030), (.034, .045), (.046, .075), (.044, .10), (.030, .14), (.034, .30), (.052, .46), (.058, .50), (.046, .52), (.064, .545), (.064, .575)]
    for x, y in ((.63, -.16), (-.63, -.16), (.30, -1.58)): g.lathe(leg, LAC, 30, T(x, y, .055)); g.box(.15, .15, .035, LAC, .006, c=(x, y, .640)); g.lathe([(.020, -.012), (.026, 0), (.020, .012)], hw, 20, T(x, y, .027) @ R(90, 'Y') @ T(0, 0, 0), True, True); g.cyl(.016, .035, hw, 16, M=T(x, y, .035)); [g.lathe([(r_ - .002, 0), (r_ + .002, .004), (r_ - .002, .008)], hw, 30, T(x, y, .055 + z_)) for r_, z_ in ((.0465, .071), (.0590, .496))]
    for sg in (-1, 1): g.tube(spline([(sg * .06, -.20, .62), (sg * .105, -.20, .48), (sg * .06, -.20, .34), (sg * .085, -.20, .16)], 30), .010, LAC, 12); g.tube([(sg * .03, -.20, .62), (sg * .03, -.20, .14)], .004, hw, 8)
    g.box(.30, .12, .055, LAC, .012, c=(0, -.20, .125)); I.meta['pedals'] = {}
    for nm, x in (('pedal', -.075), ('sostenuto', 0), ('una_corda', .075)):
        q = Geo(); q.slab(spline([(-.010, -.14), (.010, -.14), (.011, -.05), (.021, -.005), (.018, .018), (0, .026), (-.018, .018), (-.021, -.005), (-.011, -.05)], 50, True) + A((0, .14)), -.004, .004, hw, .003); I.part(nm, q, None).matrix_basis = T(x, -.20, .098); I.rest[nm] = T(x, -.20, .098); I.anchor(nm, (lambda x: lambda pressed=0.: T(x, -.20, .098) @ R(-6 * pressed, 'X') @ frame((0, .135, .004), (0, 0, 1), (0, -1, 0)))(x))
    # lid, open to the treble side
    lo_ = np.vstack([[(-.775, -.305)], rim[2:-2] + np.c_[d[2:-2, 1], -d[2:-2, 0]] * .02, [(.775, -.305)]]); P = A((.765, 0, 1.012)); LM = T(*P) @ R(36, 'Y') @ T(-P[0], 0, 0); q = Geo(); q.slab(lo_, 0, .018, LAC, .006, M=LM); q.box(1.53, .27, .016, LAC, .006, LM @ T(0, -.455, .028)); c = np.vstack([lo_, lo_[:1]]); q.tube(np.c_[c * A((.97, 1)) * A((1, .985)) + A((0, -.012)), np.full(len(c), .0002)], .0022, hw, 6, M=LM)
    put_flake(q, .20, hw, LM @ T(.10, -.95, -.0003) @ R(180, 'X'), lift=.0005); [q.sheet(star(.035, .4, c=(x, y)), lambda a, b, *_: np.zeros(len(a)), hw, step=.02, M=LM @ T(0, 0, -.0008) @ R(180, 'X')) for x, y in ((-.25, .60), (.45, .62), (.42, 1.35), (-.10, 1.32))]; I.part('lid', q)
    foot = Vector((-.70, -.70, 1.0)); head_ = LM @ Vector((-.62, -.70, 0)); g.tube([foot, head_], .010, LAC, 12); g.ball(.014, hw, T(*foot)); g.ball(.014, hw, T(*head_))
    I.part('case', g); q = Geo(); q.box(.78, .36, .05, LAC, .008, c=(0, .47, .425)); [q.lathe([(.016, 0), (.020, .02), (.018, .10), (.028, .32), (.030, .40)], LAC, 20, T(x, y, 0), True) for x in (.34, -.34) for y in (.34, .60)]; rr = rrect(.77, .35, .03, 6); I.seat = q.sheet(rr, lambda x, y, dd, hill: .463 + .040 * np.clip(dd / .045, 0, 1) ** .5 - .010 * np.exp(-((np.mod(x + .0963, .1925) - .0963) ** 2 + (np.mod(np.abs(y), .15) - .075) ** 2) / .0007), 'velvet', step=.012, M=T(0, .47, 0)); q.grid(np.stack([np.c_[rr, np.full(len(rr), z)] for z in (.448, .463)]), 'velvet', True, M=T(0, .47, 0)); q.tube(np.c_[rr * 1.0, np.full(len(rr), .452)], .004, hw, 8, True, M=T(0, .47, 0)); I.part('bench', q)
    I.anchor('bench', T(0, .43, float(I.seat(0, -.04)[0]))); I.anchor('page', D @ T(0, .0105, .145) @ R(-90, 'X') @ R(180, 'Z')); I.meta['range'] = (21, 108)
    q = Geo(); out = rim + np.c_[d[:, 1], -d[:, 0]] * .02; q3 = resample(np.c_[out[1:-1], np.full(len(out) - 2, z1 - .045)], 240); swags(q, [2, 42, 82, 120, 158, 198, 237], .085, .034, .12, path=q3, every=.11); I.part('garland', q)

def organ(I):
    """a small two-manual organ. Origin: the floor under the front edge of the lower manual; pipes behind it, dressed on both faces"""
    hw = 'gold'; g = Geo(); W = 'walnut'; WX = 'walnutx'; ke = {}
    for m, y, z in ((1, 0, .755), (2, -.118, .822)): ke[m], tot = make_keys(I, 36, 96, y, z, m, .118, .24)
    I.anchor('key', lambda midi, pressed=0., inset=None, manual=1: ke[manual](midi, pressed, min(inset or .034, .10) if inset else None)); I.meta['range'] = (36, 96); I.meta['pedal_range'] = (24, 55)
    # console
    for sg in (-1, 1): g.slab(_round([(-.62, 0), (.02, 0), (.02, .06), (-.20, .10), (-.20, .62), (.03, .67), (.05, .74), (.05, .80), (.0, .84), (-.16, 1.02), (-.24, 1.20), (-.62, 1.20)], .025, 5), -.024, .024, W, .006, M=T(sg * .735, 0, 0) @ Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1))))
    g.box(1.43, .30, .04, WX, .006, c=(0, -.135, .705)); g.box(1.43, .024, .055, WX, .006, c=(0, .022, .715)); g.box(tot + .012, .02, .046, WX, .004, c=(0, -.106, .786)); g.box(1.43, .03, .60, WX, .004, c=(0, -.42, .38)); g.box(1.43, .02, .13, WX, .004, c=(0, -.245, .885)); g.box(1.45, .40, .035, WX, .008, c=(0, -.43, 1.20))
    for sg in (-1, 1):
        g.box(.115, .14, .035, WX, .008, c=(sg * (tot / 2 + .062), -.05, .752)); g.box(.115, .14, .035, WX, .008, c=(sg * (tot / 2 + .062), -.168, .820)); J = T(sg * .60, -.215, .98) @ R(sg * 28, 'Z') ; g.box(.27, .02, .34, WX, .006, J)
        for i in range(3):
            for j in range(4): q = J @ T((i - 1) * .078, .010, (j - 1.5) * .078); g.cyl(.0065, .045, 'walnut', 12, M=q @ R(-90, 'X')); g.lathe([(.008, 0), (.020, .004), (.0215, .010), (.019, .015), (.0001, .0165)], 'stopwhite', 22, q @ R(-90, 'X') @ T(0, 0, .040)); g.lathe([(.0215, .008), (.0225, .0095), (.0215, .011)], hw, 22, q @ R(-90, 'X') @ T(0, 0, .040))
    g.box(.90, .02, .36, WX, .006, c=(0, -.262, 1.02)); D = T(0, -.235, 1.13) @ R(16, 'X'); g.box(.80, .014, .28, WX, .006, D); g.box(.80, .05, .014, WX, .004, D @ T(0, .024, -.135)); [sheet_music(g, D @ T(x, .0085, .0) @ R(-90, 'X') @ R(180, 'Z'), .20, .25, i + 9) for i, x in enumerate((.215, 0, -.215))]
    I.anchor('page', D @ T(0, .0085, 0) @ R(-90, 'X') @ R(180, 'Z'))
    # pedals
    nat = [m for m in range(24, 56) if m % 12 not in BLACKS]; pw = .060; zp = .105; PX = lambda m: (len(nat) / 2 - (sum(1 for q in nat if q < m) + .5) * pw) if m % 12 not in BLACKS else (len(nat) / 2) * pw - sum(1 for q in nat if q < m) * pw - (0)
    PX = lambda m: (len(nat) / 2 - sum(1 for q in nat if q < m) - (.5 if m % 12 not in BLACKS else 0)) * pw
    ga, gb = Geo(), Geo(); ga.box(.034, .62, .022, 'maple', .006, c=(0, .29, -.011)); gb.box(.026, .30, .034, 'ebony', .008, c=(0, .15, .010)); ma, mb = ga.mesh('ped_n'), gb.mesh('ped_s')
    for m in range(24, 56): I.share(f'p{m}', mb if m % 12 in BLACKS else ma, T(PX(m), -.36, zp))
    def pedal(midi, pressed=0., heel=False): b = midi % 12 in BLACKS; return T(PX(midi), -.36, zp) @ R(-1.8 * pressed, 'X') @ frame((0, (.26 if b else .52 if heel else .40), .027 if b else 0), (0, 0, 1), (0, -1, 0))
    I.anchor('pedal', pedal); g.box(1.26, .04, .10, WX, .008, c=(0, -.37, .055)); g.box(1.26, .03, .055, WX, .008, c=(0, .275, .030)); [g.box(.03, .66, .09, WX, .008, c=(sg * .615, -.05, .05)) for sg in (-1, 1)]
    # case and pipes
    yc, cd = -.86, .46; zt = 1.36; g.box(1.74, cd, zt - .10, W, .012, c=(0, yc, (zt - .10) / 2 + .10)); g.box(1.82, cd + .07, .11, WX, .015, c=(0, yc, .055)); g.box(1.84, cd + .09, .05, WX, .014, c=(0, yc, zt + .005)); [g.tube([(x0, yc + sy * (cd / 2 + .046), zt + .005) for x0 in (-.915, .915)], .006, hw, 8) for sy in (-1, 1)]
    for sy in (-1, 1):
        for x in (-.60, 0, .60):
            M = T(x, yc + sy * (cd / 2 + .001), .70) @ R(-90 * sy, 'X'); o = _round([(-.23, -.44), (.23, -.44), (.23, .36), (0, .47), (-.23, .36)], .03, 5) * A((1, -1 if sy > 0 else 1)); o = ccw(o) * A((1, 1)); M = T(x, yc + sy * (cd / 2 + .001), .70) @ Matrix(((1, 0, 0, 0), (0, 0, sy, 0), (0, 1, 0, 0), (0, 0, 0, 1))); o = ccw(_round([(-.23, -.44), (.23, -.44), (.23, .36), (0, .47), (-.23, .36)], .03, 5)); g.slab(o, 0, .012, 'lacred', .006, 0, M=M); c = np.vstack([o, o[:1]]); g.tube(np.c_[c, np.full(len(c), .003)], .007, hw, 8, M=M); put_flake(g, .15 if x == 0 else .12, hw, M @ T(0, 0, .0125), lift=.001)
    n = 25; prof = [];
    for i in range(n): u = abs(i - 12) / 12; tower = u < .20; side = u > .70; prof.append((1.22 - .9 * u, .050) if tower else (.62 + .42 * (1 - abs(u - .86) / .16) if side else .84 - .62 * (u - .2), .041 if side else .030))
    xs = np.cumsum([0] + [prof[i][1] + prof[i + 1][1] + .003 for i in range(n - 1)]); xs = (xs - xs[-1] / 2); xs *= 1.66 / (xs[-1] - xs[0] + .08) if xs[-1] - xs[0] + .08 > 1.66 else 1
    for i, ((h, r), x) in enumerate(zip(prof, xs)):
        q = Geo(); f = .17 + (.05 if h > 1.0 else 0) - .03 * (i % 2); z = zt + .03; dy = 0 if r < .035 else 0; q.lathe([(r * .28, 0), (r, f)], 'pipemetal', 26, T(x, yc, z)); q.lathe([(r, f), (r, f + h), (r * .93, f + h), (r * .90, f + h - .06)], 'pipemetal', 26, T(x, yc, z)); q.lathe([(r * 1.01, f + h - .012), (r * 1.05, f + h - .006), (r * 1.01, f + h)], hw, 26, T(x, yc, z))
        for sy in (-1, 1):                                              # a mouth on both faces
            a = np.linspace(-.62, .62, 9); ring = lambda rr, zz: np.stack([x + rr * np.sin(a), yc + sy * rr * np.cos(a), np.full(9, zz)], 1); mh = r * .55; q.grid(np.stack([ring(r * 1.012, z + f + .004), ring(r * 1.012, z + f + mh)]), 'mouthglow'); q.grid(np.stack([ring(r * 1.03, z + f + mh), ring(r * 1.02, z + f + mh + r * 1.4 * .55), ring(r * 1.004, z + f + mh + r * 1.5)]), hw); q.grid(np.stack([ring(r * 1.004, z + f - r * 1.1), ring(r * 1.035, z + f + .002)]), hw)
        I.part(f'pipe{i}', q)
    order = sorted(range(n), key=lambda i: -prof[i][0]); I.meta['pipe_for'] = lambda midi: f'pipe{order[int(np.clip((midi - 28) * (n - 1) / 48, 0, n - 1))]}'
    for sg in (-1, 1): g.box(.055, .30, 1.05, W, .010, c=(sg * .885, yc, zt + .52)); g.ball(.045, hw, T(sg * .885, yc, zt + 1.09)); g.lathe([(.030, 0), (.018, .012), (.0001, .045)], hw, 20, T(sg * .885, yc, zt + 1.125))
    t = np.linspace(-1, 1, 41); wall(g, np.c_[t * .86, np.full(41, yc + .10)][::1], 0, .001, .02, hw) if False else None; arch = np.c_[t * .885, np.full(41, yc), zt + .80 + .10 * np.cos(t * math.pi) * 0 + .0 * t]; q = Geo(); swags(q, [(-.86, yc + cd / 2 + .05, zt - .03), (-.30, yc + cd / 2 + .05, zt - .03), (.30, yc + cd / 2 + .05, zt - .03), (.86, yc + cd / 2 + .05, zt - .03)], .09, .034, .13); swags(q, [(.86, yc - cd / 2 - .05, zt - .03), (.30, yc - cd / 2 - .05, zt - .03), (-.30, yc - cd / 2 - .05, zt - .03), (-.86, yc - cd / 2 - .05, zt - .03)], .09, .034, .13); I.part('garland', q)
    I.part('case', g); q = Geo(); q.box(1.20, .27, .035, WX, .010, c=(0, .40, .56)); [q.slab(_round([(-.15, 0), (.15, 0), (.13, .05), (.07, .12), (.07, .42), (.12, .54), (-.12, .54), (-.07, .42), (-.07, .12), (-.13, .05)], .02, 4), -.016, .016, W, .005, M=T(sg * .56, .40, 0) @ Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))) for sg in (-1, 1)]; rr = rrect(.86, .25, .03, 6); q.sheet(rr, lambda x, y, dd, hill: .580 + .025 * np.clip(dd / .035, 0, 1) ** .5, 'velvet', step=.02, M=T(0, .40, 0)); q.grid(np.stack([np.c_[rr, np.full(len(rr), z)] for z in (.577, .580)]), 'velvet', True, M=T(0, .40, 0)); I.part('bench', q); I.anchor('bench', T(0, .37, .605))

def cushion(g, r, z, h, M=None, m='velvet'):
    """a round upholstered seat whose middle is at height z"""
    p = spline([(r * .90, z - h), (r * .985, z - h * .86), (r, z - h * .50), (r * .955, z - h * .13), (r * .80, z + h * .03), (r * .45, z + h * .045), (r * .12, z + .001), (0, z)], 30); p[:, 0] = np.maximum(p[:, 0], 1e-4); g.lathe([(1e-4, z - h)] + list(map(tuple, p)), m, 56, M)
# ================================================================ percussion
define('shell', '#a30d1a', .2, .5, coat=1, flake=.55, fsize=420., glitter='#ffd9b0', gcut=.93); define('shellg', '#0f5f38', .2, .5, coat=1, flake=.55, fsize=420., glitter='#e6ffd0', gcut=.93); define('shellb', '#16307e', .2, .5, coat=1, flake=.55, fsize=420., glitter='#d8ecff', gcut=.93)
define('head', '#f7f4ec', .55, sss=.15, sscale=.01, fuzz=.08, size=250.); define('cym', '#e0b04c', .22, 1., pattern='rings', dark='#a87424', size=420., bump=.10, bdist=.0008); define('cymbell', '#eebf5c', .2, 1.); define('copper', '#c9663a', .22, 1., wear=1); define('emblem', '#c8101c', .3, coat=.6, ecol='#ff5a30', glow=.12)
define('barsteel', '#d7dce6', .16, 1., ecol='#6fb4ff', glow=0., flash=.9); define('bell', '#f0bf4e', .16, 1., ecol='#ffa030', glow=0., flash=.4); define('hickory', '#e3b878', .45, coat=.4, pattern='wood', dark='#c99a58', light='#f1d09a', grain=300)
def stand(g, x, y, z, foot=.26, r=.011, base=.0, hw='chrome', tilt=None, turn=0.):
    """a tripod with a tube up to z"""
    zc = .22 + base
    for i in range(3):
        a = math.radians(turn + 90 + 120 * i); d = A((math.cos(a), math.sin(a), 0)); f = A((x, y, 0)) + d * foot; g.tube(spline([A((x, y, zc + .17)) + d * .014, A((x, y, zc)) + d * foot * .42, f + A((0, 0, .022)) - d * .02, f + A((0, 0, .012))], 14), r * .62, hw, 8, squash=.6); g.tube([A((x, y, .10 + base)) + d * .012, A((x, y, zc - .02)) + d * foot * .47], r * .45, hw, 6); g.ball(.017, 'rubber', T(*(f + A((0, 0, .013)))) @ S(1, 1, .8), 14, 9)
    g.cyl(r * 1.25, zc + .28 - .08 - base, hw, 16, M=T(x, y, .08 + base)); g.cyl(r, z - .10 - base, hw, 16, M=T(x, y, .10 + base)); g.cyl(r * 1.9, .035, hw, 18, .004, T(x, y, zc + .24)); wing(g, T(x, y, zc + .258) @ R(turn, 'Z') @ R(90, 'Y') @ T(0, 0, r * 1.7), .8)
def wing(g, M, k=1., hw='chrome'):
    g.cyl(.005 * k, .014 * k, hw, 12, M=M); [g.tube([(0, 0, .008 * k), (0, sg * .010 * k, .012 * k), (0, sg * .017 * k, .021 * k)], A((.0036, .0036, .0044)) * k, hw, 8, M=M, squash=.6) for sg in (-1, 1)]
def drum(g, M, r, h, shell='shell', hoop='chrome', lugs=8, front='head', back=None, hr=.007, two=True):
    """a drum with its struck head at z = 0 of M, the shell below"""
    g.lathe([(r - .010, -h + .004), (r - .001, -h + .001), (r, -h + .006), (r, -.006), (r - .001, -.001), (r - .010, -.004)], shell, 64, M); tops = [(0, 1)] + ([(-h, -1)] if two else [])
    for z0, sg in tops:
        q = M @ T(0, 0, z0) @ (Matrix() if sg > 0 else R(180, 'X')); m = front if sg > 0 else (back or front); g.lathe([(r + .003, -.006), (r + .003, -.0012), (r - .001, 0), (r - .012, -.0006), (r * .5, 0), (.0001, 0)], m, 64, q); g.lathe([(r + .0035, -.034), (r + hr * .7, -.035), (r + hr, -.031), (r + hr, .003), (r + hr * .7, .008), (r + .003, .008), (r + .0015, .003), (r + .0025, -.034)], hoop, 64, q)
    for i in range(lugs):
        a = 2 * math.pi * (i + .5) / lugs; q = M @ R(math.degrees(a), 'Z') @ T(r + .006, 0, 0)
        for z0, sg in tops: g.cyl(.0024, .055, 'chrome', 8, M=q @ T(hr * .5 + .001, 0, z0 - .058 if sg > 0 else z0 + .003)); g.box(.013, .013, .006, 'chrome', .002, q @ T(hr * .5 + .001, 0, z0 + sg * .007)); g.box(.013, .019, min(.045, h * .3), 'chrome', .005, q @ T(.002, 0, z0 - sg * min(.075, h * .32)))
def cymbal(g, M, r, bell=.27, h=.13, m='cym'):
    """a cymbal: its hole at the origin, the rim below"""
    b = r * bell; hb = b * .42; dr = r * h; zf = lambda q: -hb - dr * ((q - b) / (r - b)) ** 1.25; pr = [(r, zf(r)), (r - .001, zf(r) + .0012)] + [(q, zf(q) + .0014) for q in np.linspace(r * .98, b * 1.06, 14)]; g.lathe(pr, m, 72, M); a = np.linspace(0, 1, 9); g.lathe([(b * 1.06 - (b * 1.06 - .006) * math.sin(t * math.pi / 2) if False else b * 1.06 * math.cos(t * math.pi / 2) + .006, zf(b * 1.06) + .0014 + (hb + .0008) * math.sin(t * math.pi / 2)) for t in a], 'cymbell', 48, M); g.lathe([(.006, -.001), (b * .9, zf(b) - .0005)] + [(q, zf(q)) for q in np.linspace(b * 1.1, r, 12)], m, 72, M); return lambda q: zf(q) + .0014 if q > b * 1.06 else zf(b * 1.06) + .0014 + (hb + .0008) * math.sqrt(max(0, 1 - ((q - .006) / (b * 1.06)) ** 2))
def cym_frame(M, zf, r, az, r_in):
    """the point at r_in on the bow towards the azimuth, with the surface's normal"""
    e = 1e-4; s_ = (zf(r_in + e) - zf(r_in - e)) / 2 / e; c, k = math.cos(az), math.sin(az); return M @ frame((r_in * c, r_in * k, zf(r_in)), (-s_ * c, -s_ * k, 1), (-c, -k, -s_))

DRUM_ID = {0: 'kick', 1: 'snare', 2: 'hat', 3: 'hat_open', 4: 'hat_foot', 5: 'crash', 6: 'crash2', 7: 'ride', 8: 'bell', 9: 'tom1', 10: 'tom2', 11: 'tom3', 12: 'choke', 'crash1': 'crash', 'floor': 'tom3'}
def drumkit(I):
    """a rock kit with a double pedal. Origin: the floor under the kick; the drummer sits at +y facing -y, the hi-hat on their left (+x)"""
    g = Geo(); SH = ('shell', 'shellg', 'shellb')[I.variant % 3]; hw = 'chrome'; H = {}; ZK, RK, LK = .305, .285, .40; seat = A((.02, .90, .52)); I.anchor('reach', T(*seat[:2], 0)); I.anchor('bench', T(*seat)); toward = lambda x, y: math.atan2(seat[1] - .22 - y, seat[0] - x)
    # kick: the front head to the audience, a snowflake on it that glows with the beat
    MF = T(0, -LK / 2 - .02, ZK) @ R(90, 'X'); g.lathe([(RK - .008, -LK), (RK, -LK + .004), (RK, -.004), (RK - .008, 0)], SH, 72, MF)
    for z0, sg in ((0, 1), (-LK, -1)): q = MF @ T(0, 0, z0) @ (Matrix() if sg > 0 else R(180, 'X')); g.lathe([(RK + .002, -.012), (RK + .002, -.001), (RK - .003, .001), (RK - .02, 0), (.0001, 0)], 'head', 72, q); a = np.linspace(0, 2 * math.pi, 97)[:-1]; g.tube(np.c_[(RK + .011) * np.cos(a), (RK + .011) * np.sin(a), a * 0 - .012], .0135, 'candybig', 12, True, up=(0, 0, 1), M=q, squash=1.35)
    for i in range(10): a = 36 * i + 18; q = MF @ R(a, 'Z') @ T(RK + .012, 0, 0); [(g.box(.016, .020, .05, hw, .006, q @ T(-.006, 0, z)),) for z in (-.105, -LK + .105)]; [g.cyl(.003, .10, hw, 8, M=q @ T(.011, 0, z)) for z in (-.105, -LK + .005)]; [g.box(.022, .016, .010, hw, .003, q @ T(.012, 0, z)) for z in (.006, -LK - .006)]
    for sg in (-1, 1): g.tube(spline([MF @ Vector((sg * RK * .80, -RK * .62, -.09)), (sg * (RK + .05), -.21, .10), (sg * (RK + .10), -.25, .012)], 14), .007, hw, 10); g.ball(.016, 'rubber', T(sg * (RK + .10), -.25, .014), 12, 8); g.box(.03, .05, .03, hw, .008, MF @ T(sg * RK * .80, -RK * .62, -.09))
    q = Geo(); put_flake(q, .165, 'emblem', MF, lift=.0010); a = np.linspace(0, 2 * math.pi, 73); [q.strip(np.c_[rr * np.cos(a), rr * np.sin(a), a * 0], w, (0, 0, 1), 'emblem', MF, lift=.0008) for rr, w in ((.205, .008), (.222, .0035))]; [q.sheet(star(.013, .42, c=(.245 * math.cos(b), .245 * math.sin(b)), rot=math.degrees(b)), lambda x, y, *_: np.full(len(x), .001), 'emblem', step=.01, M=MF) for b in np.arange(12) * math.pi / 6]; I.part('kick', q)
    H['kick'] = MF @ T(0, 0, -LK) @ R(180, 'X') @ T(0, 0, 0)
    # snare, toms
    tilt = lambda x, y, z, deg, az=None: (lambda a: T(x, y, z) @ Matrix.Rotation(math.radians(deg), 4, Vector((-math.sin(a), math.cos(a), 0))))(toward(x, y) if az is None else az)
    D = dict(snare=(tilt(.185, .40, .655, 6), .170, .135, 'chrome', 10), tom1=(tilt(.165, -.005, .850, 24), .128, .19, 'chrome', 6), tom2=(tilt(-.155, -.005, .835, 24), .150, .22, 'chrome', 6), tom3=(tilt(-.425, .40, .640, 7), .200, .36, 'chrome', 8))
    for nm, (M, r, h, hoop, n) in D.items():
        drum(g, M, r, h, SH if nm != 'snare' else 'shellw', hoop, n); a = toward(*M.translation[:2]); d = M.inverted().to_3x3() @ Vector((math.cos(a), math.sin(a), 0)); d.z = 0; d.normalize(); p = d * r * (.22 if nm == 'snare' else .30); yy = (M.translation - Vector((seat[0], seat[1] - .22, M.translation.z))); H[nm] = frame(M @ p, M.to_3x3() @ Vector((0, 0, 1)), yy); I.meta['r_' + nm] = r * I.scale; H['rim_' + nm] = frame(M @ (d * (r + .005) + Vector((0, 0, .008))), M.to_3x3() @ Vector((0, 0, 1)), yy); c = M @ Vector((0, 0, -h * .5))
    # snare basket, floor tom legs, tom arms
    M = D['snare'][0]; stand(g, .185, .40, .40, .21, .011, turn=15); c = M @ Vector((0, 0, -.142)); g.cyl(.022, .05, hw, 18, M=T(.185, .40, .40)); [g.tube(spline([(.185, .40, .43), M @ (Matrix.Rotation(2.094 * i + .4, 3, 'Z') @ Vector((.09, 0, -.150))), M @ (Matrix.Rotation(2.094 * i + .4, 3, 'Z') @ Vector((.172, 0, -.142))), M @ (Matrix.Rotation(2.094 * i + .4, 3, 'Z') @ Vector((.183, 0, -.110)))], 14), .006, hw, 8) for i in range(3)]; [g.tube([M @ Vector((-.125, -.024 + .0048 * i, -.1385)), M @ Vector((.125, -.024 + .0048 * i, -.1385))], .0009, 'steel', 4) for i in range(11)]
    g.box(.035, .02, .05, hw, .006, M @ R(200, 'Z') @ T(.180, 0, -.066)); M = D['tom3'][0]
    for i in range(3): a = 2.094 * i + .3; p = M @ Vector((.216 * math.cos(a), .216 * math.sin(a), -.10)); d = Vector((p.x, p.y, 0)) - Vector((M.translation.x, M.translation.y, 0)); d.normalize(); g.tube([p, p - Vector((0, 0, .30)), (p.x + d.x * .02, p.y + d.y * .02, .10), (p.x + d.x * .045, p.y + d.y * .045, .015)], .0055, hw, 8); g.ball(.013, 'rubber', T(p.x + d.x * .045, p.y + d.y * .045, .014), 12, 8); g.box(.026, .026, .045, hw, .006, T(*p) @ T(0, 0, -.02))
    g.cyl(.017, .165, hw, 18, M=T(0, -.06, ZK + RK - .005)); g.cyl(.032, .012, hw, 22, M=T(0, -.06, ZK + RK - .001)); g.ball(.024, hw, T(0, -.06, .752))
    for nm, sg in (('tom1', 1), ('tom2', -1)): M, r, h = D[nm][:3]; a = Vector((0, -.06, .752)); b = M.inverted() @ a; b.z = -h * .55; b = M @ (Vector((b.x, b.y, 0)).normalized() * r + Vector((0, 0, b.z))); g.tube(spline([a, (a + b) / 2 + Vector((0, 0, .015)), b], 12), .009, hw, 12); g.box(.034, .034, .05, hw, .008, frame(b, (0, 0, 1), b - a))
    # cymbals
    C = dict(crash=(.500, -.040, 1.13, .215, 16, .245), crash2=(-.420, -.230, 1.17, .230, 17, .245), ride=(-.580, .080, .945, .262, 15, .27))
    for nm, (x, y, z, r, deg, bl) in C.items():
        M = tilt(x, y, z, deg); stand(g, x + .10 * (1 if x > 0 else -1), y - .06, z - .16, .27, .011, turn=30 if x > 0 else -30); top = A((x + .10 * (1 if x > 0 else -1), y - .06, z - .155)); lo = M @ Vector((0, 0, -.05)); g.tube([top + (top - A(tuple(lo))) * .55, top, tuple(lo)], .0075, hw, 12); g.ball(.017, hw, T(*top)); g.ball(.014, hw, T(*lo)); g.tube([lo, M @ Vector((0, 0, .030))], .0042, hw, 10); g.lathe([(.013, -.026 - r * bl * .0), (.014, -.022), (.013, -.004), (.0045, -.003)], 'felt', 16, M); g.lathe([(.0045, .0), (.013, .001), (.013, .008), (.0045, .010)], 'felt', 16, M); wing(g, M @ T(0, 0, .010), 1.15)
        q = Geo(); zf = cymbal(q, M, r, bl); I.part(nm, q, M); az = math.pi + 0; dv = M.inverted().to_3x3() @ Vector((seat[0] - x, seat[1] - .22 - y, 0)); az = math.atan2(dv.y, dv.x); H[nm] = cym_frame(M, zf, r, az, r * (.90 if nm != 'ride' else .62)); I.meta['r_' + nm] = r * I.scale
        if nm == 'ride': H['bell'] = cym_frame(M, zf, r, az, r * bl * .55)
    # hi-hat
    x, y, z = .515, .375, .835; stand(g, x, y, z - .02, .22, .010, turn=65); g.cyl(.0038, .16, hw, 10, M=T(x, y, z - .03)); g.cyl(.018, .012, hw, 18, M=T(x, y, z - .030)); q = Geo(); BM = T(x, y, z - .016) @ R(180, 'X'); r = .178; cymbal(q, BM, r, .30, .11); I.part('hat_bottom', q, BM); hh = r * .30 * .42 + r * .11; TM = T(x, y, z - .016 + hh * 2 + .0008); q = Geo(); zf = cymbal(q, TM, r, .30, .11); q.lathe([(.0045, 0), (.013, .001), (.013, .009), (.0045, .011)], 'felt', 16, TM); q.cyl(.010, .022, hw, 16, M=TM @ T(0, 0, .010)); wing(q, TM @ T(0, 0, .02) @ R(90, 'Y') @ T(0, 0, .009), .7); I.part('hat', q, TM); az = toward(x, y); H['hat'] = cym_frame(TM, zf, r, az, r * .88); H['hat_bow'] = cym_frame(TM, zf, r, az, r * .60); H['hat_bell'] = cym_frame(TM, zf, r, az, r * .16)
    I.meta['hat_gap'] = .020; I.hat = lambda v=0.: I.move('hat', T(0, 0, .020 * v))
    # pedals: boards that hinge at the heel, beaters that swing
    def board(g_, M, m='chrome'): g_.slab(_round([(-.043, 0), (.043, 0), (.046, .05), (.046, .20), (.038, .245), (-.038, .245), (-.046, .20), (-.046, .05)], .012, 4), -.006, .004, m, .003, M=M); [g_.box(.066, .006, .003, 'rubber', .001, M @ T(0, .06 + .022 * i, .005)) for i in range(8)]
    ft = {}; yh = LK / 2 - .02                                          # the batter head's y
    for nm, x, tw in (('kick', -.075, 6), ('kick2', .315 - .02, -14)):
        base = T(x, yh + .335 if nm == 'kick' else .62, .022) @ R(180 + tw, 'Z'); q = Geo(); BMx = base @ R(15, 'X'); board(q, BMx); I.part('pedal_' + nm, q, base); g.box(.095, .30, .010, 'satin', .003, base @ T(0, .125, -.014)); ft[nm] = (base, 15)
        a = base @ Vector((0, .262, 0)); [g.tube([(a.x + sg * .055, a.y, .012), (a.x + sg * .050, a.y, .205)], .0075, hw, 10) for sg in (-1, 1)]; g.tube([(a.x - .055, a.y, .205), (a.x + .055, a.y, .205)], .0065, hw, 10); g.tube([(a.x, a.y, .205), base @ Vector((0, .238, .066))], .0035, 'steel', 6); [g.lathe([(.017, -.006), (.022, -.003), (.022, .003), (.017, .006)], hw, 20, T(a.x, a.y, .205) @ R(90, 'Y')) for _ in (0,)]
    a, b = ft['kick'][0] @ Vector((0, .262, 0)), ft['kick2'][0] @ Vector((0, .262, 0)); g.tube([(a.x + .055, a.y, .205), (a.x + .085, a.y, .205), (b.x - .085, b.y, .205), (b.x - .055, b.y, .205)], .0055, hw, 10)
    for nm, xx in (('beater', -.035 - .04), ('beater2', .02 - .02)):
        Lb = .205; q = Geo(); q.tube([(0, 0, 0), (0, 0, Lb)], .0032, hw, 8); q.lathe([(.0001, -.021), (.016, -.021), (.021, -.016), (.023, .012), (.017, .021), (.0001, .021)], 'feltwhite', 22, T(0, .0, Lb) @ R(90, 'X')); M = T(xx, a.y, .205); o = q.obj(f'{I.name}.{nm}', I.inner, I.coll); o.matrix_basis = M; I.parts[nm] = o; I.objs.append(o); I.rest[nm] = M; rest = math.degrees(math.asin(min(.99, (a.y - yh - .021) / Lb)))
        I.meta['beater_hit_deg'] = rest
    H['kick'] = frame((-.075, yh, .205 + math.sqrt(.205 ** 2 - (a.y - yh - .021) ** 2)), (0, 1, 0), (0, 0, 1)); H['kick2'] = Matrix.Translation((.075, 0, 0)) @ H['kick']
    I.beat = lambda v, foot=1: I.move('beater' + ('' if foot == 1 else '2'), R(-26 + (I.meta['beater_hit_deg'] + 26) * v, 'X'))       # v = 0 back, 1 on the head
    base = T(.515 - .02, .375 + .27, .022) @ R(180 - 6, 'Z'); q = Geo(); board(q, base @ R(12, 'X')); I.part('pedal_hat', q, base); g.box(.095, .28, .010, 'satin', .003, base @ T(0, .115, -.014)); ft['hat'] = (base, 12); g.tube([base @ Vector((0, .235, .05)), (.515, .375, .14)], .003, 'steel', 6)
    def foot(which='kick', down=0.): b, dg = ft[which]; return b @ R(dg * (1 - .75 * down), 'X') @ T(0, .150, .0065)
    I.anchor('foot', foot); I.step = lambda which='kick', v=0.: I.move('pedal_' + which, R(-ft[which][1] * .75 * v, 'X'))
    H['hat_foot'] = H['hat']; H['hat_open'] = T(0, 0, .020) @ H['hat']; H['choke'] = H['crash']
    def hit(what, side=0): w = DRUM_ID.get(what, what); w = DRUM_ID.get(w, w); return H[w] @ T(.045 * side, 0, 0)
    I.anchor('hit', hit); I.meta['pieces'] = list(H)
    # throne
    cushion(g, .165, 0, .066, T(*seat)); a = np.linspace(0, 2 * math.pi, 65)[:-1]; g.tube(np.c_[seat[0] + .164 * np.cos(a), seat[1] + .164 * np.sin(a), a * 0 + seat[2] - .058], .005, 'gold', 8, True); stand(g, seat[0], seat[1], seat[2] - .07, .22, .014)
    I.part('kit', g)
define('shellw', '#f4ead8', .2, .1, coat=1, flake=.3, fsize=420., glitter='#ffcf70', gcut=.95)

def timpani(I):
    """four kettledrums round the player (at +y), the low one on their left (+x)"""
    R_ = (.405, .365, .325, .290); lo = (33, 40, 45, 50); g = Geo(); D = []; P0 = A((0, .72)); I.anchor('reach', T(P0[0], P0[1], 0)); ds = [r + .44 for r in R_]; an = [0.]
    for i in range(3): gap = R_[i] + R_[i + 1] + .055; an.append(an[-1] + math.acos((ds[i] ** 2 + ds[i + 1] ** 2 - gap ** 2) / (2 * ds[i] * ds[i + 1])))
    xs = [P0 + d * A((math.sin(an[3] * .5 - a), -math.cos(an[3] * .5 - a))) for d, a in zip(ds, an)]      # rims 5 cm apart, all the same step from the player
    for i, (r, c) in enumerate(zip(R_, xs)):
        z = .835; tw = unit(P0 - c); M = frame((c[0], c[1], z), (tw[0] * .07, tw[1] * .07, 1), (-tw[0], -tw[1], 0)); q = np.linspace(0, 1, 18); g.lathe([(max(.03, r * math.sin(t * math.pi / 2) ** .80), -r * 1.12 * math.cos(t * math.pi / 2) ** .9 - .03) for t in q] + [(r, -.004)], 'copper', 72, M); g.lathe([(r + .004, -.05), (r + .013, -.048), (r + .014, -.006), (r + .006, .003), (r + .001, .001)], 'brass', 72, M); h = Geo(); h.lathe([(r + .006, -.004), (r + .005, .001), (r - .006, .0008), (r * .5, 0), (.0001, 0)], 'headw', 72, M); I.part(f'head{i + 1}', h, M)
        for j in range(8): a = math.pi * (j + .5) / 4; e = M @ R(math.degrees(a), 'Z') @ T(r + .020, 0, 0); g.cyl(.004, .085, 'chrome', 8, M=e @ T(0, 0, -.095)); g.box(.030, .020, .012, 'brass', .004, e @ T(-.005, 0, -.002)); g.box(.010, .024, .008, 'chrome', .003, e @ T(0, 0, .013)); g.box(.024, .026, .04, 'brass', .008, e @ T(-.006, 0, -.10))
        for j in range(4): a = math.pi * (j + .5) / 2; e = R(math.degrees(a), 'Z'); m = T(c[0], c[1], 0); g.tube(spline([m @ e @ Vector((r * 1.00, 0, z - .10)), m @ e @ Vector((r * 1.02, 0, z - .30)), m @ e @ Vector((r * .62, 0, .24)), m @ e @ Vector((r * .60, 0, .10))], 20), .011, 'brass', 10, squash=.7)
        m = T(c[0], c[1], 0); g.lathe([(.06, .06), (r * .66, .085), (r * .68, .10), (r * .66, .115), (.05, .15), (.035, .30), (.03, z - r * 1.1)], 'iron', 40, m); [(g.lathe([(.020, -.012), (.030, -.006), (.030, .006), (.020, .012)], 'rubber', 20, m @ R(120 * j + 90, 'Z') @ T(r * .62, 0, .031) @ R(90, 'X'), True, True), g.box(.05, .03, .05, 'iron', .008, m @ R(120 * j + 90, 'Z') @ T(r * .60, 0, .075))) for j in range(3)]
        pd = frame((c[0] + tw[0] * r * .66, c[1] + tw[1] * r * .66, .075), (tw[0] * .35, tw[1] * .35, 1), (-tw[0], -tw[1], 0)); g.slab(_round([(-.045, -.13), (.045, -.13), (.038, .10), (-.038, .10)], .015, 4), 0, .012, 'chrome', .004, M=pd); [g.box(.065, .008, .004, 'rubber', .001, pd @ T(0, -.10 + .03 * k, .0135)) for k in range(6)]
        qf = M @ R(0, 'Z'); g.box(.12, .012, .05, 'brass', .004, qf @ T(0, r + .035, .035) @ R(-30, 'X')); g.box(.104, .003, .036, 'cream', .001, qf @ T(0, r + .0295, .037) @ R(-30, 'X')); D.append((M, r))
        br = lambda z_, r=r: np.interp(-z_, *zip(*[(r * 1.12 * math.cos(t * math.pi / 2) ** .9 + .03, max(.03, r * math.sin(t * math.pi / 2) ** .80)) for t in q[::-1]])); f0 = M.inverted().to_3x3() @ Vector((0, -1, 0)); f0 = math.atan2(f0.y, f0.x); g.tube([M @ Vector((0, r + .012, -.01)), M @ Vector((0, r + .034, .015))], .005, 'brass', 8)
        for b0 in (f0, f0 + 2.4, f0 - 2.4):                              # snowflakes laid on the copper
            for j, (p_, w) in enumerate(flake_arms(r * .24)): e = np.linspace(p_[0], p_[1], 6); z_ = -r * .50 + e[:, 1]; rr = br(z_); a_ = b0 + e[:, 0] / rr; P = np.c_[rr * np.cos(a_), rr * np.sin(a_), z_]; dz = (br(z_ + .002) - br(z_ - .002)) / .004; N_ = np.c_[np.cos(a_), np.sin(a_), -dz]; g.strip(P, w, N_ / np.linalg.norm(N_, axis=1)[:, None], 'gold', M, lift=.0028 + 2e-5 * j)
    def which(midi): k = min(range(4), key=lambda i: (abs(midi - (lo[i] + (3.5, 3, 3, 3.5)[i])), i)); return k
    def hit(what, side=0):
        """a pitch (midi) or a drum '1' (low) .. '4'; side -1 / 1: the places of two sticks in a roll"""
        i = int(what) - 1 if isinstance(what, str) or what <= 4 else which(what); M, r = D[i]; return M @ T(side * .055, -r * .70, 0)
    I.anchor('hit', hit); I.meta.update(drum_for=lambda midi: which(midi) + 1, radii=[r * I.scale for r in R_], range=(33, 57)); I.part('kettles', g)
define('headw', '#f6eedb', .5, coat=.15, sss=.2, sscale=.02)

def rows(lo, hi, w):
    """x of each bar of a two-row instrument, low at +x"""
    nat = [m for m in range(lo, hi + 1) if m % 12 not in BLACKS]; f = lambda m: (nat.index(m) + .5) * w if m % 12 not in BLACKS else (nat.index(m + 1) if m + 1 in nat else len(nat)) * w; tot = len(nat) * w; return {m: tot / 2 - f(m) for m in range(lo, hi + 1)}, tot
def fold(m, lo, hi):
    while m < lo: m += 12
    while m > hi: m -= 12
    return m
def glock(I):
    """a glockenspiel on a stand, F4 to E7 as sounding (65..101): steel bars that light when struck"""
    lo, hi = 65, 101; X, tot = rows(lo, hi, .0315); g = Geo(); Z = .90; W = 'lacred' if I.variant % 2 == 0 else 'lacblue'; I.meta['range'] = (lo, hi); ln = lambda m: .255 * 2 ** (-(m - lo) / 24) ; yn = lambda m: .075; ys = lambda m: -.118
    y1, y2 = lambda x: .0, None
    B = {}
    for m in range(lo, hi + 1):
        blk = m % 12 in BLACKS; L = ln(m) * (.82 if blk else 1); y = -.128 - .012 if blk else .085; z = Z + (.018 if blk else 0); q = Geo(); q.box(.0268, L, .009, 'barsteel', .0028); [q.lathe([(.0042, 0), (.0042, .0012), (.0028, .0026), (.0001, .003)], 'gold', 12, T(0, sg * L * .29, .0045)) for sg in (-1, 1)]; M = T(X[m], y, z + .0045); o = q.obj(f'{I.name}.n{m}', I.inner, I.coll); o.matrix_basis = M; I.parts[f'n{m}'] = o; I.objs.append(o); I.rest[f'n{m}'] = M; B[m] = (M, L)
    x0, x1 = tot / 2 + .03, -tot / 2 - .03; o = _round([(x0, .235), (x0, -.265), (x1, -.215), (x1, .175)][::-1], .03, 6); g.slab(o, Z - .075, Z - .060, W, .005); c = np.vstack([o, o[:1]]); wall(g, c[::-1] if False else c, Z - .075, Z - .006, .014, W, .004); g.tube(np.c_[o, np.full(len(o), Z - .006)], .003, 'gold', 8, True); g.tube(np.c_[o, np.full(len(o), Z - .073)], .003, 'gold', 8, True)
    for f_, z in ((.29, Z - .003), (-.29, Z - .003)):
        for blk in (0, 1): p = [(X[m], B[m][0].translation.y + f_ * B[m][1], B[m][0].translation.z - .0085) for m in range(lo, hi + 1) if (m % 12 in BLACKS) == bool(blk)]; g.tube(p, .004, 'feltwhite', 8); [g.tube([(p_[0], p_[1], p_[2] - .004), (p_[0], p_[1], Z - .062)], .003, 'gold', 6) for p_ in p[::3]]
    for sg in (-1, 1): xx = sg * tot * .36; [g.tube([(xx, sy * .20 - .02, .02), (xx, -sy * .15 - .02, Z - .076)], .012, 'gold', 12) for sy in (-1, 1)]; [g.ball(.017, 'rubber', T(xx, sy * .20 - .02, .018), 12, 8) for sy in (-1, 1)]; g.ball(.018, 'gold', T(xx, -.02 + .012, .49))
    g.tube([(tot * .36, -.012, .49), (-tot * .36, -.012, .49)], .010, 'gold', 12); q = Geo(); swags(q, [(X_, -.262 + .022 * (1 - X_ / tot * 2) - .012, Z - .035) for X_ in (tot / 2 + .01, tot / 6, -tot / 6, -tot / 2 - .01)][::-1], .06, .024, .085, every=.08); I.part('garland', q)
    def hit(midi, side=0): m = fold(midi, lo, hi); M, L = B[m]; return M @ frame((0, L * (.02 + .16 * side) + (.18 * L if m % 12 in BLACKS else 0), .0045), (0, 0, 1), (0, -1, 0))
    I.anchor('hit', hit); I.anchor('reach', T(0, .52, 0)); I.meta['bar_for'] = lambda midi: f'n{fold(midi, lo, hi)}'; I.part('frame', g)

def chimes(I):
    """tubular bells E3 to F5 as sounding (52..77) on a frame; every tube hangs from its own point and can swing; struck on the cap at the top"""
    lo, hi = 52, 77; X, tot = rows(lo, hi, .0585); g = Geo(); ZT = 1.70; I.meta['range'] = (lo, hi); r = .019; B = {}
    for m in range(lo, hi + 1):
        blk = m % 12 in BLACKS; L = 1.31 * 2 ** (-(m - lo) / 48); y = -.075 if blk else .045; z = ZT + (.085 if blk else 0); q = Geo(); q.lathe([(r * .82, -L + .02), (r * .82, -L), (r, -L), (r, -.030)], 'bell', 26); q.lathe([(r, -.032), (r * 1.16, -.030), (r * 1.16, -.002), (r * 1.0, .002), (.0001, .002)], 'bell', 26); q.tube([(0, 0, 0), (0, 0, .045)], .0018, 'dark', 6); M = T(X[m], y, z); o = q.obj(f'{I.name}.n{m}', I.inner, I.coll); H0 = M @ T(0, 0, .045); o.data.transform(T(0, 0, -.045)); o.matrix_basis = H0; I.parts[f'n{m}'] = o; I.objs.append(o); I.rest[f'n{m}'] = H0; B[m] = M
    w = tot / 2 + .07
    for sg in (-1, 1): g.lathe([(.020, .05), (.024, .08), (.017, .12), (.017, 1.60), (.024, 1.66), (.020, 1.86), (.028, 1.88), (.016, 1.90)], 'gold', 26, T(sg * w, -.015, 0)); g.ball(.036, 'gold', T(sg * w, -.015, 1.935)); g.sheet(star(.075, .45), lambda x, y, dd, hill: .012 * hill, 'gold', step=.02, M=T(sg * w, -.015 + .006, 2.02) @ R(90, 'X') @ R(180, 'Y')); g.sheet(star(.075, .45), lambda x, y, dd, hill: .012 * hill, 'gold', step=.02, M=T(sg * w, -.015 - .006, 2.02) @ R(90, 'X')); g.box(.06, .62, .045, 'lacred', .015, c=(sg * w, -.015, .062)); [g.lathe([(.018, -.012), (.028, -.006), (.028, .006), (.018, .012)], 'rubber', 20, T(sg * w, -.015 + sy * .27, .028) @ R(90, 'Y'), True, True) for sy in (-1, 1)]
    for y, z in ((.045, ZT + .055), (-.075, ZT + .14)): g.box(2 * w, .032, .030, 'lacred', .008, c=(0, y, z)); g.tube([(-w, y + .017, z), (w, y + .017, z)], .003, 'gold', 8); g.tube([(-w, y - .017, z), (w, y - .017, z)], .003, 'gold', 8)
    [g.box(.034, .16, .034, 'lacred', .008, c=(sg * w, -.015, z)) for sg in (-1, 1) for z in (ZT + .055, ZT + .14)]; g.box(2 * w, .05, .05, 'lacred', .012, c=(0, -.015, .30)); g.box(2 * w - .06, .15, .012, 'felt', .004, c=(0, -.015, .331)); q = Geo(); swags(q, [(x, -.110, ZT + .165) for x in (-w, -w / 3, w / 3, w)], .07, .030, .12, every=.10); I.part('garland', q)
    def hit(midi, side=0): m = fold(midi, lo, hi); return B[m] @ frame((0, r * 1.16, -.015), (0, 1, .0), (0, 0, 1))
    I.anchor('hit', hit); I.anchor('reach', T(0, .50, 0)); I.meta['bar_for'] = lambda midi: f'n{fold(midi, lo, hi)}'; I.part('frame', g); I.anchor('damper', T(0, .19, .06) @ frame((0, 0, 0), (0, 0, 1), (0, -1, 0))); d = Geo(); d.slab(_round([(-.09, -.06), (.09, -.06), (.07, .07), (-.07, .07)], .02, 4), -.006, .004, 'gold', .003, M=T(0, .19, .055) @ R(180, 'Z')); d.tube([(0, .12, .05), (0, -.0, .28)], .006, 'gold', 8); I.part('damper', d)

def jingle(g, M, r):
    """a round sleigh bell with its slots"""
    g.ball(r, 'bell', M, 22, 14); g.lathe([(r * 1.0, -.10 * r), (r * 1.07, -.04 * r), (r * 1.07, .04 * r), (r * 1.0, .10 * r)], 'bell', 24, M)
    for k in range(2): a = np.linspace(-.95, .95, 13); g.strip(np.c_[np.sin(a) * r, a * 0, np.cos(a) * r], r * .10, np.c_[np.sin(a), a * 0, np.cos(a)], 'dark', M @ R(90 * k, 'Z'), lift=.012 * r)
    [g.ball(r * .16, 'dark', M @ R(90 * k, 'Z') @ T(math.sin(.95) * r * .93, 0, math.cos(.95) * r * .93), 10, 7) for k in range(4)]
def sleigh(I):
    """sleigh bells on a turned handle: held upright in one hand (`grip`), the other hand or the knee knocks on the `butt`. y runs from the butt up"""
    g = Geo(); g.lathe([(.0001, -.085), (.016, -.084), (.020, -.074), (.018, -.062), (.0125, -.050), (.0135, 0), (.0125, .045), (.018, .055), (.018, .062), (.0125, .070), (.0125, .30), (.016, .312), (.012, .326), (.0001, .331)], 'candyh', 26, R(-90, 'X')); q = Geo()
    for i in range(6):
        for j in range(4): a = 90 * j + 45 * (i % 2); jingle(q, T(0, .092 + .039 * i, 0) @ R(a, 'Y') @ T(0, 0, .0315), .0185)
    I.part('handle', g); I.part('bells', q); bw = Geo(); bow_tie(bw, T(0, .064, .0175), .07); I.part('ribbon', bw); I.anchor('grip', frame((0, 0, 0), (0, 0, 1), (0, 1, 0))); I.anchor('butt', frame((0, -.085, 0), (0, -1, 0), (0, 0, 1))); I.anchor('hit', lambda what=0, side=0: frame((0, -.085, 0), (0, -1, 0), (0, 0, 1))); I.meta['grip_radius'] = .0135 * I.scale
define('candyh', '#b5121b', .25, coat=1, pattern='candy', light='#fbf6ee', pitch=.05, turn=1.)

def bassdrum(I):
    """a concert bass drum on a cradle, its struck head to the player's side"""
    g = Geo(); r, h, zc = .43, .42, .66; M = T(0, h / 2, zc) @ frame((0, 0, 0), (0, math.cos(.10), math.sin(.10)), (0, 0, 1)); g.lathe([(r - .008, -h), (r, -h + .004), (r, -.004), (r - .008, 0)], 'shellg', 80, M)
    for z0, sg in ((0, 1), (-h, -1)): q = M @ T(0, 0, z0) @ (Matrix() if sg > 0 else R(180, 'X')); g.lathe([(r + .003, -.014), (r + .003, -.001), (r - .002, 0), (.0001, 0)], 'headw', 80, q); a = np.linspace(0, 2 * math.pi, 121)[:-1]; g.tube(np.c_[(r + .012) * np.cos(a), (r + .012) * np.sin(a), a * 0 - .012], .016, 'candybig', 12, True, up=(0, 0, 1), M=q, squash=1.3)
    n = 10
    for i in range(n):                                                  # rope lacing with leather ears
        a0, a1, a2 = (2 * math.pi * (i + k) / n for k in (0, .5, 1)); rr = r + .014; P_ = lambda a, z: (rr * math.cos(a), rr * math.sin(a), z); mid = lambda a, b: [(rr * math.cos(a + (b - a) * t), rr * math.sin(a + (b - a) * t), None) for t in np.linspace(0, 1, 9)]
        for a, b, za, zb in ((a0, a1, -.020, -h + .020), (a1, a2, -h + .020, -.020)): t = np.linspace(0, 1, 10); g.tube(np.c_[rr * np.cos(a + (b - a) * t), rr * np.sin(a + (b - a) * t), za + (zb - za) * t], .0055, 'cream', 8, M=M); e = a + (b - a) * (.30 if za > zb else .70); g.box(.012, .050, .055, 'brownleather', .008, M @ R(math.degrees(e), 'Z') @ T(rr + .003, 0, -h * .32))
    q = Geo(); FM = M @ T(0, 0, -h) @ R(180, 'X'); put_flake(q, .24, 'emblem', FM, lift=.001); a = np.linspace(0, 2 * math.pi, 73); q.strip(np.c_[.32 * np.cos(a), .32 * np.sin(a), a * 0], .010, (0, 0, 1), 'emblem', FM, lift=.0008); I.part('emblem', q)
    for sg in (-1, 1):
        g.tube(spline([(sg * .20, sg * 0 + .17, .030), (sg * .36, .17, .20), (sg * .40, .12, .40), (sg * .41, .02, .55)], 20), .016, 'walnut', 12); g.tube(spline([(sg * .20, -.17, .030), (sg * .36, -.17, .20), (sg * .40, -.12, .40), (sg * .41, -.02, .55)], 20), .016, 'walnut', 12); g.box(.05, .46, .045, 'walnut', .014, c=(sg * .22, 0, .055)); [g.lathe([(.016, -.012), (.027, -.006), (.027, .006), (.016, .012)], 'rubber', 20, T(sg * .22, y, .028) @ R(90, 'Y'), True, True) for y in (-.19, .19)]
    g.box(.48, .05, .045, 'walnut', .014, c=(0, 0, .075)); I.part('drum', g); I.anchor('hit', lambda what='bassdrum', side=0: M @ T(.06 + .05 * side, -.07, 0)); I.anchor('damp', M @ T(-.20, .02, 0)); I.anchor('reach', T(-.10, .72, 0)); I.meta['r'] = r * I.scale
define('brownleather', '#6b3d1f', .6, fuzz=.3, size=300.)

def cymbals(I):
    """variant 0: a big suspended cymbal for rolls; variant 1: a clash pair (parts 'left' and 'right', each with its own strap at `grip`)"""
    if I.variant % 2 == 0:
        g = Geo(); r, z = .235, 1.0; M = T(0, 0, z); stand(g, 0, 0, z - .05, .28, .012); g.cyl(.0045, .09, 'chrome', 10, M=T(0, 0, z - .055)); g.lathe([(.013, -.026), (.014, -.022), (.013, -.004), (.0045, -.003)], 'felt', 16, M); g.lathe([(.0045, 0), (.013, .001), (.013, .009), (.0045, .011)], 'felt', 16, M); wing(g, M @ T(0, 0, .011), 1.2); q = Geo(); zf = cymbal(q, M, r, .25, .10); I.part('cymbal', q, M); I.part('stand', g)
        I.anchor('hit', lambda what='cymbal', side=0: cym_frame(M, zf, r, math.radians(90 - 82 * side), r * .90) if side else cym_frame(M, zf, r, math.pi / 2, r * .90)); I.anchor('reach', T(0, .50, 0)); I.meta['r'] = r * I.scale; b = Geo(); bow_tie(b, T(0, -.014, z - .12) @ R(90, 'X'), .11); I.part('ribbon', b); return
    for nm, sg in (('left', 1), ('right', -1)):
        M = T(sg * .012, 0, 0) @ R(90 * sg, 'Y'); q = Geo(); r = .215; zf = cymbal(q, T(0, 0, r * .25 * .42 + r * .10), r, .25, .10); top = r * .25 * .42 + r * .10; a = np.linspace(0, 1, 20); q.tube(np.c_[.030 * np.sin(a * 2 * math.pi), a * 0, top + .002 + .062 * np.sin(a * math.pi)], .006, 'brownleather', 8, squash=.35, up=(0, 1, 0)); q.lathe([(.034, 0), (.036, .004), (.030, .009), (.004, .010)], 'felt', 24, T(0, 0, top)); q.ball(.012, 'gold', T(0, 0, .010), 14, 9); o = q.obj(f'{I.name}.{nm}', I.inner, I.coll); o.matrix_basis = M; I.parts[nm] = o; I.objs.append(o); I.rest[nm] = M; I.anchor('grip_' + nm, M @ frame((0, 0, top + .040), (0, 0, 1), (0, 1, 0)))
    I.anchor('grip', lambda side='left': (I.anchors['grip_' + side].copy())); I.anchor('hit', lambda what='cymbals', side=0: frame((0, r * .8, 0), (1, 0, 0), (0, 1, 0))); I.meta['r'] = r * I.scale

# ================================================================ things in the hand
def _hand(I, path, r, m, grip_y, tip, seg=16): g = Geo(); g.tube(path, r, m, seg); I.anchor('grip', frame((0, grip_y, 0), (0, 0, 1), (0, 1, 0))); I.anchor('tip', frame(tip, (0, 0, -1), (0, 1, 0))); I.anchor('butt', frame(path[0], (0, -1, 0), (0, 0, 1))); return g
def stick(I):
    """a drum stick: the grip at the origin, y to the tip. `tip` is the point under the bead that meets the head"""
    y = A([-.115, -.113, -.108, .10, .17, .215, .240, .252, .262, .272, .281, .284]); r = A([.003, .0062, .0074, .0074, .0062, .0046, .0036, .0034, .0052, .0056, .0036, .0008]); g = _hand(I, np.c_[y * 0, y, y * 0], r, 'hickory', 0, (0, .269, -.0055)); g.tube([(0, -.075, 0), (0, .035, 0)], .0078, 'candy', 16) if I.variant % 2 == 0 else None; I.part('stick', g); I.meta['grip_radius'] = .0078 * I.scale
def _mallet(I, L, r0, shaft, head, grip): 
    y = np.linspace(-grip, L, 24); g = _hand(I, np.c_[y * 0, y, y * 0], np.interp(y, [-grip, 0, L], [r0 * 1.1, r0, r0 * .72]), shaft, 0, (0, L, -head)); g.ball(r0 * 1.35, shaft, T(0, -grip, 0), 14, 9); I.meta['grip_radius'] = r0 * I.scale; return g
def mallet_timpani(I): g = _mallet(I, .265, .0062, 'hickory', .021, .10); g.lathe([(.0001, -.0165), (.012, -.0165), (.019, -.011), (.021, 0), (.019, .011), (.012, .0165), (.0001, .0165)], 'feltwhite', 28, T(0, .265, 0) @ R(90, 'X')); g.lathe([(.0001, .0185), (.008, .018), (.009, .016)][::-1], 'gold', 16, T(0, .265, 0) @ R(-90, 'X')); I.part('mallet', g)
def mallet_glock(I): g = _mallet(I, .255, .0042, 'hickory', .0105, .09); g.ball(.0105, 'gumred' if I.variant % 2 == 0 else 'gumgreen', T(0, .255, 0), 22, 14); I.part('mallet', g)
def mallet_bassdrum(I): g = _mallet(I, .30, .0095, 'hickory', .048, .11); g.lathe([(.0001, -.036), (.026, -.036), (.043, -.024), (.048, 0), (.043, .024), (.026, .036), (.0001, .036)], 'plush', 32, T(0, .30, 0) @ R(90, 'X')); I.part('mallet', g)
def hammer_chime(I):
    g = _mallet(I, .215, .0085, 'hickory', .040, .085); g.lathe([(.0001, -.040), (.017, -.040), (.0205, -.036), (.0205, -.022), (.016, -.018), (.016, .018), (.0205, .022), (.0205, .036), (.017, .040), (.0001, .040)], 'brownleather', 26, T(0, .215, 0)); [g.lathe([(.0165, -.002), (.0175, 0), (.0165, .002)], 'gold', 24, T(0, .215, z)) for z in (-.0165, .0165)]; I.part('mallet', g)
def pick(I):
    """a plectrum: held at the origin, the point at +y"""
    o = spline([(0, .0165), (-.006, .008), (-.0125, -.006), (-.0085, -.0115), (0, -.0125), (.0085, -.0115), (.0125, -.006), (.006, .008)], 60, True); g = Geo(); g.slab(o, -.0006, .0006, ('gumred', 'pearl', 'gumgreen')[I.variant % 3], .0005); I.part('pick', g); I.anchor('grip', frame((0, -.004, 0), (0, 0, 1), (0, 1, 0))); I.anchor('tip', frame((0, .0165, 0), (0, 1, 0), (0, 0, 1)))
define('starglow', '#ffe08a', .2, glow=2.2, ecol='#ffd060', flash=10.)
def baton(I):
    """Santa's baton: a cork pear, a white shaft, a small star at the end that can glow"""
    g = Geo(); g.lathe([(.0001, -.052), (.0075, -.050), (.0118, -.040), (.0125, -.028), (.0098, -.010), (.0068, .006), (.0044, .016)], 'cork', 26, R(-90, 'X')); g.lathe([(.0046, .014), (.0058, .017), (.0046, .021)], 'gold', 20, R(-90, 'X')); g.tube([(0, .012, 0), (0, .10, 0), (0, .36, 0)], A((.0031, .0028, .0014)), 'white', 12); I.part('baton', g); q = Geo(); P = star(.0115, .46); [q.sheet(P, lambda x, y, dd, hill: .0035 * hill ** .7, 'starglow', step=.002, M=T(0, .366, 0) @ m) for m in (Matrix(), R(180, 'Y'))]; I.part('star', q); I.anchor('grip', frame((0, -.012, 0), (0, 0, 1), (0, 1, 0))); I.anchor('tip', frame((0, .3775, 0), (0, 1, 0), (0, 0, 1))); I.meta['grip_radius'] = .0115 * I.scale

# ================================================================ stage gear
define('tolexred', '#8e1019', .55, fuzz=.5, size=520., bdist=.0008); define('tolexgreen', '#0e4a2c', .55, fuzz=.5, size=520., bdist=.0008); define('tolexcream', '#ead9b6', .55, fuzz=.5, size=520., bdist=.0008); define('grille', '#e8d3a0', .8, dark='#7a5a2c', weave=95.); define('grilledark', '#3c3530', .85, dark='#120f0e', weave=95.); define('panel', '#e7c566', .3, .9); define('glass', '#ffb878', .05, coat=1, alpha=.22, blend=1, glow=.22, ecol='#ff6a1c', flash=1.); define('filament', '#ff8a30', .4, glow=3.2, ecol='#ff5a12', flash=7.); define('lamp', '#ff3a22', .2, glow=5., ecol='#ff2a10', flash=6.)
def _cab(g, M, w, d, h, m, cloth='grille', speakers=4, hw='gold'):
    """a speaker cabinet: its front to -y, its foot at z = 0 of M"""
    g.box(w, d, h, m, .016, M @ T(0, 0, h / 2)); f = M @ T(0, -d / 2, h / 2) @ R(90, 'X'); g.slab(rrect(w - .060, h - .060, .014), -.004, .0022, cloth, .002, 0, M=f); a = rrect(w - .058, h - .058, .014); g.tube(np.c_[a, np.full(len(a), .002)], .0045, 'cream', 8, True, M=f)
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1): g.box(.040, .040, .040, hw, .013, M @ T(sx * (w / 2 - .0165), sy * (d / 2 - .0165), h / 2 + sz * (h / 2 - .0165)))
    [g.cyl(.017, .014, 'rubber', 14, M=M @ T(sx * (w / 2 - .06), sy * (d / 2 - .06), -.013)) for sx in (-1, 1) for sy in (-1, 1)]; [g.box(.012, .13, .06, hw, .005, M @ T(sx * (w / 2), 0, h * .62)) for sx in (-1, 1)]; return f
def amp(I, snow=True):
    """variant 0: a red head on a 4x12, 1: a cream combo, 2: a green bass head on an 8x10. Glowing tubes behind a window (part 'tubes'), snow settled on top"""
    v = I.variant % 3; g = Geo(); tb = Geo(); m = ('tolexred', 'tolexcream', 'tolexgreen')[v]; w, d = ((.74, .34), (.62, .27), (.66, .38))[v]; hc = (.72, 0, 1.02)[v]; hh = (.27, .50, .25)[v]; z = .027
    if hc: f = _cab(g, T(0, 0, z), w, d, hc, m, 'grille' if v == 0 else 'grilledark'); put_flake(g, .045, 'gold', f @ T(0, 0, .0030), lift=.0008); z += hc + .012
    dh = d * (.80 if hc else 1); wh = w * (.94 if hc else 1); g.box(wh, dh, hh, m, .018, T(0, 0, z + hh / 2)); fr = T(0, -dh / 2, z) @ R(90, 'X')
    for sx in (-1, 1): [g.box(.036, .036, .036, 'gold', .012, T(sx * (wh / 2 - .0145), sy * (dh / 2 - .0145), z + hh - .0145)) for sy in (-1, 1)]
    if hc or v == 1:
        wy = hh * (.62 if hc else .80); wz = hh * .44 if hc else .115; W_ = wh - .09; g.slab(rrect(W_, wz, .016), -.0015, .0012, 'dark', .001, 0, M=fr @ T(0, wy, 0)); a = rrect(W_ + .004, wz + .004, .017); g.tube(np.c_[a, np.full(len(a), .002)], .0045, 'gold', 8, True, M=fr @ T(0, wy, 0)); n = 4 if hc else 3; hb = wz * .80
        for i in range(n):                                              # tubes stand in the window, half sunk in the box
            x = (i - (n - 1) / 2) * W_ / (n + .3); r = min(.021, wz * .24); q = fr @ T(x, wy - hb / 2, .004) @ R(-90, 'X'); g.cyl(r * .95, hb * .16, 'satin', 20, M=q @ T(0, 0, -.001)); tb.lathe(np.maximum(spline([(r * .78, hb * .16), (r * .98, hb * .28), (r, hb * .52), (r * .97, hb * .76), (r * .62, hb * .90), (r * .22, hb * .96), (0, hb)], 26), 1e-5), 'glass', 30, q); a = np.linspace(0, 1, 60); tb.tube(np.c_[r * .30 * np.cos(a * 34), r * .30 * np.sin(a * 34), hb * (.24 + .46 * a)], .0013, 'filament', 6, M=q); [tb.tube([(sg * r * .52, 0, hb * .18), (sg * r * .52, 0, hb * .74), (sg * r * .2, 0, hb * .80)], .0012, 'steel', 6, M=q) for sg in (-1, 1)]; g.cyl(r * .60, hb * .02, 'satin', 16, M=q @ T(0, 0, hb * .78))
        for i in range(6 if hc else 5): xx = (i - (2.5 if hc else 2)) * W_ / (5.4 if hc else 4.5); g.tube(fr_pts(fr, [(xx, wy - wz / 2, .0045 + .020), (xx, wy + wz / 2, .0045 + .020)]), .0022, 'gold', 8)
        py = hh * (.20 if hc else .565); g.slab(rrect(W_, .050, .006), 0, .003, 'panel', .001, 0, M=fr @ T(0, py, 0)); nk = 7 if hc else 5
        for i in range(nk): knob(g, fr @ T(-W_ * .36 + i * W_ * .64 / (nk - 1), py, .003), .0125, .016, 'satin')
        g.lathe([(.007, 0), (.007, .006), (.0055, .007)], 'gold', 18, fr @ T(W_ * .44, py, .003)); tb.ball(.0062, 'lamp', fr @ T(W_ * .44, py, .010), 16, 10); g.box(.012, .020, .006, 'satin', .002, fr @ T(-W_ * .455, py, .005))
    if not hc: f = fr @ T(0, hh * .275, 0); g.slab(rrect(wh - .06, hh * .455, .014), -.004, .0022, 'grille', .002, 0, M=f); a = rrect(wh - .058, hh * .455 + .002, .014); g.tube(np.c_[a, np.full(len(a), .002)], .0045, 'gold', 8, True, M=f); put_flake(g, .035, 'gold', f @ T(0, 0, .003), lift=.0008)
    zt = z + hh; g.tube(spline([(-.105, 0, zt - .004), (-.100, 0, zt + .044), (-.070, 0, zt + .064), (0, 0, zt + .070), (.070, 0, zt + .064), (.100, 0, zt + .044), (.105, 0, zt - .004)], 40), A([.0055] * 7 + [.0095] * 26 + [.0055] * 7), 'brownleather', 12, squash=1.2)
    if snow: s_ = Geo(); snowcap(s_, rrect(wh - .02, dh - .02, .03, 6) * A((1, 1)), zt - .004, .040, step=.018, over=.012, seed=v + 1.3); I.part('snow', s_)
    if hc and snow: s_ = Geo(); o = rrect(.05, dh * .8, .02, 5); [snowcap(s_, rrect((w - wh) / 2 + .012, d * .8, .012, 5) + A((sg * (w / 2 - (w - wh) / 4 - .002), 0)), z - .014, .016, step=.01, over=.004, seed=sg) for sg in (-1, 1)]; I.part('snow2', s_)
    I.part('box', g); I.part('tubes', tb); I.anchor('front', T(0, -d / 2, z * .5)); I.meta['size'] = tuple(q * I.scale for q in (w, d, z + hh))
def fr_pts(M, p): return [tuple(M @ Vector(q)) for q in p]
def mic(I, height=1.45):
    """a round-headed studio microphone on a boomless stand; `head`: where the mouth should be, 9 cm in front (at +y, the singer's side)"""
    g = Geo(); z = height / I.scale; hw = 'gold'; g.lathe([(.0001, 0), (.135, 0), (.140, .006), (.135, .016), (.04, .026), (.018, .036), (.013, .045)], 'lacred' if I.variant % 2 == 0 else 'iron', 48); a = np.linspace(0, 2 * math.pi, 65)[:-1]; g.tube(np.c_[.139 * np.cos(a), .139 * np.sin(a), a * 0 + .008], .003, hw, 8, True); g.cyl(.011, z * .5, hw, 18, M=T(0, 0, .03)); g.cyl(.0075, z - .10 - .1, hw, 16, M=T(0, 0, .06)); g.cyl(.016, .035, 'satin', 20, .005, T(0, 0, z * .5))
    M = T(0, 0, z - .055) @ R(-24, 'X'); g.tube([(0, -.005, z - .145), (0, -.002, z - .10)], .010, hw, 12); q = Geo(); q.lathe([(.010, -.090), (.0165, -.082), (.0195, -.02), (.024, .010), (.0265, .016)], 'satin', 30, M, True); q.lathe([(.0262, .012), (.0285, .015), (.0285, .021), (.0262, .024)], hw, 30, M); 
    q.ball(.0282, 'mesh', M @ T(0, 0, .040), 40, 26); q.lathe([(.0285, -.0035), (.0297, -.002), (.0297, .002), (.0285, .0035)], hw, 40, M @ T(0, 0, .040)); g.lathe([(.0205, -.055), (.0235, -.052), (.0235, -.040), (.0205, -.037)], hw, 26, M); I.part('stand', g); I.part('head', q); hp = M @ Vector((0, 0, .040)); d = unit((0, 1, .25)); I.anchor('head', frame(A(tuple(hp)) + d * .118, -d, (0, 0, 1)))
    b = Geo(); garland(b, [(math.cos(t * 5) * .017, math.sin(t * 5) * .017, .10 + (z * .5 - .16) * t / (2 * math.pi)) for t in np.linspace(0, 2 * math.pi, 60)], .017, every=.09, dens=.8); bow_tie(b, T(0, -.018, z * .5 + .02) @ R(90, 'X'), .085); I.part('garland', b)
define('mesh', '#c9ced6', .35, 1., dark='#5c626c', weave=210., wdir='Z')
def music_stand(I):
    """a conductor's desk in brass filigree with two pages (`page`), for a player at +y"""
    g = Geo(); z = 1.02; hw = 'brass'; stand(g, 0, 0, z - .02, .25, .010, hw=hw); D = T(0, .015, z + .02) @ R(24, 'X'); o = _round([(-.24, -.02), (.24, -.02), (.25, .22), (.15, .30), (0, .335), (-.15, .30), (-.25, .22)], .04, 6); F = D @ R(90, 'X') @ R(180, 'Y'); hs = [_round([(sg * a, .035), (sg * b, .035), (sg * b, c1), (sg * a, c0)], .015, 5) for sg in (-1, 1) for a, b, c0, c1 in ((.030, .110, .275, .262), (.130, .215, .255, .195))]; [g.sheet(o, lambda x, y, *_, s_=s_: np.full(len(x), s_ * .003), hw, hs, .012, F, flip=s_ < 0, wall=.006 if s_ > 0 else 0) for s_ in (1, -1)]; o_ = ccw(o); g.grid(np.stack([np.c_[o_, np.full(len(o_), q)] for q in (-.003, .003)]), hw, True, M=F); g.tube(np.c_[o_, np.zeros(len(o_))], .0055, hw, 8, True, M=F); g.box(.46, .045, .006, hw, .002, D @ T(0, .022, .000)); g.box(.46, .005, .016, hw, .002, D @ T(0, .044, .006)); g.box(.03, .03, .05, hw, .008, T(0, 0, z + .02)); put_flake(g, .04, 'gold', F @ T(0, .275, .004), lift=.001)
    for i, x in enumerate((.108, -.108)): sheet_music(g, D @ T(x, .006, .150) @ R(-90, 'X') @ R(180, 'Z') @ R(0, 'Z'), .205, .275, I.variant * 2 + i, 7)
    I.part('stand', g); I.anchor('page', D @ T(0, .006, .150) @ R(-90, 'X') @ R(180, 'Z'))
def podium(I):
    """the conductor's platform: a round box with a red carpet, piped with candy cane and hung with garlands; one step at -y, behind a conductor who faces +y; the place for the feet is `stand`"""
    g = Geo(); r, h = .72, .20; g.lathe([(r - .02, 0), (r, .010), (r, h - .030), (r + .014, h - .024), (r + .014, h - .006), (r - .004, h)], 'lacwhite', 96); g.lathe([(r - .004, h), (r - .03, h + .0015)], 'gold', 96); g.lathe([(r - .030, h + .0010), (r - .034, h + .0055), (r - .05, h + .007), (.0001, h + .007)], 'velvet', 96); a = np.linspace(0, 2 * math.pi, 181)[:-1]; c = lambda rr, z: np.c_[rr * np.cos(a), rr * np.sin(a), a * 0 + z]; g.tube(c(r + .012, h - .015), .0135, 'candybig', 12, True); g.tube(c(r + .004, .012), .010, 'gold', 10, True); put_flake(g, .36, 'gold', T(0, 0, h + .0072), lift=.0006)
    sr = r + .24; b = np.linspace(-.42, .42, 25); o = np.vstack([np.c_[sr * np.sin(b), -sr * np.cos(b)], np.c_[(r + .01) * np.sin(b[::-1]), -(r + .01) * np.cos(b[::-1])]]); g.slab(o, 0, h * .5, 'lacwhite', .008); o2 = np.vstack([np.c_[(sr - .015) * np.sin(b * .95), -(sr - .015) * np.cos(b * .95)], np.c_[(r + .012) * np.sin(b[::-1] * .95), -(r + .012) * np.cos(b[::-1] * .95)]]); g.slab(o2, h * .5 - .002, h * .5 + .006, 'velvet', .003, 0); g.tube(np.c_[(sr - .001) * np.sin(b), -(sr - .001) * np.cos(b), b * 0 + h * .5 - .008], .008, 'candybig', 10)
    I.part('podium', g); q = Geo(); t = np.linspace(-math.pi / 2 + .50, 1.5 * math.pi - .50, 361); p = np.c_[(r + .030) * np.cos(t), (r + .030) * np.sin(t), t * 0 + h - .045]; swags(q, list(range(0, 361, 40)), .062, .028, .10, path=p, every=.09); I.part('garland', q); I.anchor('stand', T(0, 0, h + .007)); I.meta['height'] = (h + .007) * I.scale
def stool(I):
    """a round stool with a red cushion, for the cellists"""
    g = Geo(); z = .47; cushion(g, .168, z, .055); a = np.linspace(0, 2 * math.pi, 65)[:-1]; g.tube(np.c_[.167 * np.cos(a), .167 * np.sin(a), a * 0 + z - .050], .006, 'gold', 8, True); g.lathe([(.0001, z - .080), (.155, z - .080), (.160, z - .068), (.155, z - .054)], 'walnut', 48)
    for i in range(4): b = math.radians(45 + 90 * i); d = A((math.cos(b), math.sin(b))); g.tube([(*(d * (.115 + .055 * (1 - q)) ), q * (z - .075) + .003) for q in np.linspace(0, 1, 14)], .013 + .004 * np.sin(np.linspace(0, 9, 14)), 'walnut', 14)
    g.tube(np.c_[.150 * np.cos(a), .150 * np.sin(a), a * 0 + .16], .007, 'walnut', 8, True); I.part('stool', g); I.anchor('bench', T(0, 0, z)); I.anchor('reach', T(0, 0, 0))
def strike(hit, tool, lift=14., turn=0.):
    """where a stick or mallet goes so that its tip touches a `hit` anchor: lift = degrees the grip end stands above the head, turn = degrees round the normal"""
    p = tool.at('tip').translation; return hit @ R(turn, 'Z') @ R(-lift, 'X') @ T(*(-p))
def strap(path, normals, width=.055, kind=0, name='strap', parent=None):
    """a guitar strap along world points, facing along the normals (outwards); returns the object. kind 0 red with snowflakes, 1 green"""
    g = Geo(); p = resample(A(path, float), 60); n = resample(A(normals, float), 60); n /= np.linalg.norm(n, axis=1)[:, None]; g.strip(p, width, n, ('ribbon', 'strapgreen')[kind % 2], lift=.001, thick=.003); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; w = np.cross(t, n); [g.tube(p + w * sg * width * .42 + n * .0042, .0011, 'cream', 6) for sg in (-1, 1)]
    for i in range(4, 57, 4): put_flake(g, width * .27, 'cream', frame(p[i], n[i], t[i]), lift=.0048)
    return g.obj(name, parent)
define('strapgreen', '#0f5a35', .45, sheen=.5)

#--REST--
HELD = {'egtr', 'bassgtr', 'nylon', 'violin', 'viola', 'cello', 'dbass'} | {'bow_' + k for k in BOWED} | {'sleigh', 'stick', 'mallet_timpani', 'mallet_glock', 'mallet_bassdrum', 'hammer_chime', 'pick', 'baton'}
BUILD = dict(egtr=egtr, bassgtr=bassgtr, nylon=nylon, **{k: bowed for k in BOWED}, **{'bow_' + k: bow for k in BOWED}, piano=piano, organ=organ, drumkit=drumkit, timpani=timpani, glock=glock, chimes=chimes, sleigh=sleigh, bassdrum=bassdrum, cymbals=cymbals,
             stick=stick, mallet_timpani=mallet_timpani, mallet_glock=mallet_glock, mallet_bassdrum=mallet_bassdrum, hammer_chime=hammer_chime, pick=pick, baton=baton, podium=podium, mic=mic, amp=amp, music_stand=music_stand, stool=stool)
KINDS = {k: n for k, n in dict(egtr=4, bassgtr=2, nylon=1, violin=1, viola=1, cello=2, dbass=2, piano=3, organ=1, drumkit=3, timpani=1, glock=2, chimes=1, sleigh=1, bassdrum=1, cymbals=2, stick=2, mallet_timpani=1, mallet_glock=2, mallet_bassdrum=1, hammer_chime=1, pick=3, baton=1, podium=1, mic=2, amp=3, music_stand=1, stool=1).items()}      # kind -> variants
def build(kind, variant=0, scale=1., **kw): I = Instrument(kind, variant, scale); BUILD[kind](I, **kw); return I
def samples(I):
    if 'key' in I.anchors:
        lo, hi = I.meta['range']; out = [(f'key {m}', I.at('key', m), (1, .2, 0)) for m in range(lo, hi + 1)]
        if I.kind == 'organ': return out + [(f'key2 {m}', I.at('key', m, manual=2), (1, .2, 0)) for m in range(lo, hi + 1)] + [(f'pedal {m}', I.at('pedal', m), (0, 1, .3)) for m in range(24, 56)] + [('bench', I.at('bench'), (1, 0, 1))]
        return out + [(k, I.at(k), (0, 1, .3)) for k in ('pedal', 'sostenuto', 'una_corda')] + [('bench', I.at('bench'), (1, 0, 1))]
    if 'hit' in I.anchors:
        w = I.meta['pieces'] if I.kind == 'drumkit' else range(*(I.meta['range'][0], I.meta['range'][1] + 1)) if 'range' in I.meta else [I.kind]; out = [(f'hit {q}', I.at('hit', q), (1, .2, 0)) for q in w]
        return out + ([(f'foot {q}', I.at('foot', q), (0, 1, .3)) for q in ('kick', 'kick2', 'hat')] if 'foot' in I.anchors else []) + [(k, I.at(k), (1, 0, 1)) for k in ('reach', 'bench', 'grip', 'butt') if k in I.anchors and I.kind != 'cymbals']
    if 'strings' not in I.meta: return [(k, I.at(k), (1, 0, 1)) for k in I.anchors if k not in ('stick_dir',)]
    n = I.meta['strings']; out = []
    if 'stop' in I.anchors:
        for k in range(1, 5): out += [(f'stop {k} {f}', I.at('stop', k, f), (1, .2, 0)) for f in (0, 1, 2, 3, 4, 5, 7, 9, 12, 16)] + [('bow', I.at('bow_contact', k), (0, 1, .3))]
        return out + [(k, I.at(k), (1, 0, 1)) for k in ('chin', 'endpin', 'shoulder', 'chest', 'knee_l', 'knee_r') if k in I.anchors] + [('thumb', I.at('thumb', f), (1, 1, 0)) for f in (1, 5)]
    for k in range(1, n + 1):
        for f in (0, 1, 2, 3, 5, 7, 9, 12, 15, 17, 19): out.append((f'fret {k} {f}', I.at('fret', k, f), (1, .2, 0)))
        out += [('pluck', I.at('pluck', k), (0, 1, .3)), ('mute', I.at('mute', k), (.2, .5, 1))]
    return out + [(k, I.at(k), (1, 0, 1)) for k in ('strap_a', 'strap_b', 'lap')] + [('thumb', I.at('thumb', f), (1, 1, 0)) for f in (1, 5, 12)]
