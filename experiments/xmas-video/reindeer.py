"""The reindeer: an original family of upright reindeer on the shared rig (base.py). The head, hooves, tail and antlers are our own
sculpture (reindeer_head.py); hands, arms and body are the shared base in fur and knitwear.

    import reindeer
    c = reindeer.build('rudolph')          # or 'dancer' 'cupid' 'prancer' 'dasher' 'blitzen' 'vixen' 'donner' 'comet'
    c = reindeer.reindeer(3)               # by the variant number of cast.json
    reindeer.build_all()                   # saves build/xmas-anim/assets/<name>.blend
    reindeer.detail(c, 1)                  # lighter coats for the distance: 0 near, 1 middle, 2 wide shots; c.mouth_line(1..2) for the drawn smile
    reindeer.set_glow(c, .8)               # per frame: the light in Rudolph's nose, 0 = asleep, .15 rest, 1 = full note
Everything else is base.Character: set_mouth, set_lids, look, brow, curl, rot, sit, meta.  Extra shape keys: ears_back, ears_down.
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
import bpy
from mathutils import Matrix, Vector
import base as B
import reindeer_head as H
ss, lin = B.smoothstep, B.lin
NB = 13380

# ---------------------------------------------------------------- materials

def pelt(name='pelt', gain=.9, mouth=False):
    """short fur drawn in the shader: the colour comes from the 'col' attribute"""
    m, nt, p = B._mat(name); g = B.G(nt); r = g.attr('rest'); c = g.attr('col', 'Color'); n = g.noise(r, 420., 3., .7); n2 = g.noise(r, 30., 2.)
    c = g.mix(1., c, g.ramp(n, (.3, (.86 * gain,) * 3), (.7, (1.10 * gain,) * 3)), 'MULTIPLY'); c = g.mix(1., c, g.ramp(n2, (.3, (.88,) * 3), (.7, (1.08,) * 3)), 'MULTIPLY')
    g.set(p, Base_Color=c, Roughness=.72, Sheen_Weight=.35, Sheen_Roughness=.4, Specular_IOR_Level=.25, Normal=g.bump(n, .0012, .7)); return m


def fur_col(name='fur', vary=.09, root=.90, tip=1.13):
    m, nt, p = B._mat(name); g = B.G(nt); t, rn, c = g.attr('tip', 'Fac'), g.attr('rnd', 'Fac'), g.attr('col', 'Color')
    c = g.mix(1., c, g.mix(g.m('POWER', t, .8), (root,) * 3, (tip,) * 3), 'MULTIPLY'); c = g.mix(1., c, g.mix(rn, (1 - vary,) * 3, (1 + vary * .7,) * 3), 'MULTIPLY')
    bf = g('ShaderNodeNewGeometry').node; f = g.m('MULTIPLY_ADD', bf.outputs['Backfacing'], -2., 1.); N = g('ShaderNodeVectorMath', bf.outputs['Normal'], g('ShaderNodeCombineXYZ', f, f, f), operation='MULTIPLY')      # a blade seen from behind is lit like the coat it lies in
    g.set(p, Normal=N, Base_Color=c, Roughness=.75, Specular_IOR_Level=.12, Sheen_Weight=.30, Sheen_Roughness=.45); return m


def toy_eye(iris=(.050, .020, .008), iris2=(.46, .20, .05), pupil=.56, size=.56, white=(.86, .83, .78), name='eye'):
    """a big friendly eye: dark above, glowing below, a wide pupil, and two catch-lights that stay put while the eye turns"""
    m, nt, p = B._mat(name); g = B.G(nt); e = g('ShaderNodeSeparateXYZ', g.attr('eye')).node.outputs; x, z, t = e[0], e[1], e[2]; r = g.m('DIVIDE', t, size * .5); ss_ = lambda v, a, b, lo=0., hi=1.: g('ShaderNodeMapRange', v, a, b, lo, hi, interpolation_type='SMOOTHSTEP')
    low = ss_(z, .25, -.62); c = g.mix(low, iris, iris2); ring = ss_(r, .80, 1.); c = g.mix(g.m('MULTIPLY', ring, .9), c, tuple(v * .10 for v in iris)); c = g.mix(ss_(r, pupil - .10, pupil + .10, 1., 0.), c, (.004, .003, .004)); w = g.mix(ss_(t, .25, .50, 0., .5), white, tuple(a * b for a, b in zip(white, (.92, .66, .58)))); c = g.mix(ss_(r, .96, 1.05), c, w)
    R = g('ShaderNodeTexCoord', out=6); C = g('ShaderNodeVectorTransform', R, vector_type='VECTOR', convert_from='WORLD', convert_to='CAMERA'); dot = lambda v: g('ShaderNodeVectorMath', C, tuple(np.array(v) / np.linalg.norm(v)), operation='DOT_PRODUCT', out=1)
    hl = g.m('ADD', g('ShaderNodeMapRange', dot((-.40, .66, -.64)), .930, .943, 0., 1.), g('ShaderNodeMapRange', dot((.40, -.52, -.755)), .983, .990, 0., .55)); g.set(p, Base_Color=c, Roughness=.22, Coat_Weight=1., Coat_Roughness=.03, Emission_Color=(1., .97, .93), Emission_Strength=g.m('MULTIPLY', hl, 1.9)); return m


def horn(name, base, tip, rough=.5):
    """antlers: velvety brown at the root, polished and pale at the points, with fine grooves"""
    m, nt, p = B._mat(name); g = B.G(nt); r = g.attr('rest'); h = g.attr('up', 'Fac'); s = g('ShaderNodeMapping', r, inp={3: (260., 260., 26.)}); n = g.noise(s, 1., 4., .6); n2 = g.noise(r, 26., 3.)
    c = g.mix(g.m('MULTIPLY_ADD', g.m('ADD', h, g.m('MULTIPLY_ADD', n2, .5, -.25)), 1.15, -.05, True), base, tip); c = g.mix(1., c, g.ramp(n, (.32, (.50,) * 3), (.62, (1.05,) * 3)), 'MULTIPLY')
    g.set(p, Base_Color=c, Roughness=rough, Coat_Weight=.15, Coat_Roughness=.35, Normal=g.bump(n, .0010, .6)); return m


def hoof_mat(name='hoof', color=(.022, .016, .013)):
    m, nt, p = B._mat(name); g = B.G(nt); r = g.attr('rest'); s = g('ShaderNodeMapping', r, inp={3: (30., 30., 520.)}); n = g.noise(s, 1., 2.); n2 = g.noise(r, 60., 2.)
    g.set(p, Base_Color=g.mix(g.m('MULTIPLY', n2, .9, clamp=True), color, tuple(v * 2.6 + .004 for v in color)), Roughness=g.m('MULTIPLY_ADD', n, .20, .46), Coat_Weight=.12, Coat_Roughness=.4, Specular_IOR_Level=.3, Normal=g.bump(n, .0006, .5)); return m


def nose_mat(name, color, glow=False):
    """damp leather; with glow=True lit from within by the object's property 'glow'"""
    m, nt, p = B._mat(name); g = B.G(nt); r = g.attr('rest'); v = g('ShaderNodeTexVoronoi', inp={'Vector': r, 'Scale': 330.}, feature='DISTANCE_TO_EDGE'); bump = g.bump(g('ShaderNodeMapRange', v, 0., .16, 0., 1.), .0004, .12)
    if not glow: g.set(p, Base_Color=color, Roughness=.32, Coat_Weight=.8, Coat_Roughness=.12, Normal=bump); return m
    a = nt.nodes.new('ShaderNodeAttribute'); a.attribute_type = 'OBJECT'; a.attribute_name = 'glow'; gl = a.outputs['Fac']; f = g('ShaderNodeLayerWeight', .35, out=1); core = g.m('POWER', g.m('SUBTRACT', 1., f), 1.6); inn = g.attr('deep', 'Fac')
    e = g.mix(core, (.80, .002, .002), (1., .012, .004)); e = g.mix(g.m('MULTIPLY', g.m('POWER', core, 3.), g.m('MULTIPLY', gl, .5)), e, (1., .10, .02)); st = g.m('MULTIPLY', g.m('MULTIPLY_ADD', gl, .29, .02), g.m('MULTIPLY_ADD', core, .75, .25)); st = g.m('MULTIPLY', st, g.m('SUBTRACT', 1., g.m('MULTIPLY', inn, .85)))
    g.set(p, Base_Color=color, Roughness=.30, Coat_Weight=.9, Coat_Roughness=.10, Subsurface_Weight=.4, Subsurface_Radius=(1., .1, .05), Subsurface_Scale=.012, Emission_Color=e, Emission_Strength=st, Normal=bump); return m


def fairisle(name, ground, bands, scale=1., kind='knit'):
    """knitwear with rows of stranded colour. bands: [(height in metres of the band's lowest stitch, picture)], a picture is a list of strings (top row
    first), one letter a stitch: ' ' the ground, 'a' 'b' 'c' ... from the dict in the last item of `bands`. Height is the garment's own V (z, or along the sleeve)"""
    from PIL import Image
    pics, cols = bands[:-1], bands[-1]; st = .0055 * scale; W = 48; h = int(2.0 / st); im = np.zeros((h, W, 3)); im[:] = ground
    for z, pic in pics:
        for i, row in enumerate(pic[::-1]):
            for j in range(W): ch = row[j % len(row)]; im[(int(round(z / st)) + i) % h, j] = cols[ch] if ch != ' ' else ground
    srgb = np.where(im <= .0031308, im * 12.92, 1.055 * np.maximum(im, 1e-9) ** (1 / 2.4) - .055); path = os.path.join(B.CACHE, f'fair_{name}.png'); os.makedirs(B.CACHE, exist_ok=True); Image.fromarray((np.clip(srgb[::-1], 0, 1) * 255).astype(np.uint8)).save(path)
    img = bpy.data.images.load(path); img.pack(); m, nt, p = B._mat(name); g = B.G(nt); uv = g('ShaderNodeUVMap', uv_map='UVMap'); t = nt.nodes.new('ShaderNodeTexImage'); t.image = img; t.interpolation = 'Closest'; nt.links.new(g('ShaderNodeVectorMath', uv, (1 / (W * st), 1 / (h * st), 1.), operation='MULTIPLY'), t.inputs[0])
    k = nt.nodes.new('ShaderNodeTexImage'); k.image = B.knit_image(kind); s = 1 / (.044 * scale); nt.links.new(g('ShaderNodeVectorMath', uv, (s, s, s), operation='MULTIPLY'), k.inputs[0]); hh = k.outputs[0]; col = t.outputs[0]
    c = g.mix(g('ShaderNodeMapRange', hh, .05, .75, 0., 1.), g.mix(1., col, (.32, .30, .32), 'MULTIPLY'), col); g.set(p, Base_Color=c, Roughness=.9, Sheen_Weight=.35, Sheen_Roughness=.4, Specular_IOR_Level=.2, Normal=g.bump(hh, .0035 * scale, 1.)); return m


SNOW = ['   a   ', ' a a a ', '  aaa  ', ' aaaaa ', '  aaa  ', ' a a a ', '   a   ']
SNOW = [r + ' ' for r in SNOW]
ZIG = ['b   ', 'bb b', ' bbb', '  b ']; DOTS = ['a ', '  ', ' a']; LINE = ['b']
TREES = ['   a    ', '   a    ', '  aaa   ', '  aaa   ', ' aaaaa  ', ' aaaaa  ', 'aaaaaaa ', '   b    ']
DEER = None

# ---------------------------------------------------------------- the animal

PAL = dict(coat=(.34, .155, .062), dark=(.130, .055, .026), pale=(.80, .62, .43), sock=None, belly=None, ruff=None, mask=1., stripe=.45, ring=.35, blaze=0., star=0., grey=0., spots=0., blush=.55, lid=None, line=(.060, .024, .015), tips=None)
SHAPE = dict(gender=1, age=.5, smooth={'torso': 6, 'limbs': 4, 'hands': 3})
PROP = dict(height=1.46, head=1., hand=1.52, finger_len=.76, finger_thick=1.3, arm_len=1.08, torso_len=1.02, shoulder_w=.74, neck_len=.8, leg_len=.39, foot=1.25)


def paws(P, W, i, unit, z0, r=.0182, palm=.84, wide=1.08, thick=.036, taper=.93):
    """chubby hands, drawn anew round the same bones (which move along): a short round palm, sausage fingers of radius r with round ends. P: body points in metres; changes i['H'], i['T']"""
    b = B.base(); ix = i['idx']; H_, T_ = i['H'], i['T']; P = P.copy(); toP = lambda q: (q - [0, 0, z0]) * unit; un = lambda q: q / unit + [0, 0, z0]; nrm = lambda v: v / np.linalg.norm(v)
    for x in 'LR':
        sub = B._desc(b, 'wrist.' + x); w0 = toP(H_[ix['wrist.' + x]]); k = {f: toP(H_[ix[f'finger{f}-1.{x}']]) for f in range(1, 6)}; y = k[3] - w0; L = np.linalg.norm(y); y = y / L; n = np.cross(k[2] - w0, k[5] - w0) * (-1 if x == 'L' else 1); n = nrm(n - y * (n @ y)); a = np.cross(y, n); Fr = np.stack([a, y, n])
        def fold(q): v = (q - w0) @ Fr.T; t = v[:, 1]; g = ss(-.02, .35 * L, t); v = np.stack([v[:, 0] * (1 + (wide - 1) * g), np.where(t < 0, t, np.where(t < L, t * palm, t - (1 - palm) * L)), v[:, 2]], 1); return w0 + v @ Fr
        ha = B._sumw(b, W, 'wrist.' + x).clip(0, 1); P = P + (fold(P) - P) * ha[:, None]
        for A in (H_, T_): A[sub] = un(fold(toP(A[sub])))
        H_[ix['wrist.' + x]] = un(w0); fin = np.zeros(len(P))
        for f in range(1, 6):
            J = [toP(H_[ix[f'finger{f}-{j}.{x}']]) for j in (1, 2, 3)] + [toP(T_[ix[f'finger{f}-3.{x}']])]; w = B._sumw(b, W, f'finger{f}-1.{x}').clip(0, 1); fin += w; m = np.nonzero(w > .02)[0]; q = P[m]; rr = r * {1: 1.22, 2: 1.03, 3: 1.06, 4: 1.02, 5: .90}[f]; d3 = nrm(J[3] - J[2]); end = max(0, ((q[w[m] > .6] - J[3]) @ d3).max()); J[3] = J[3] + d3 * (end - rr * taper)      # the last centre: a round end where the finger ended
            best, C, u = np.full(len(q), 9.), np.zeros_like(q), np.zeros(len(q)); d0 = nrm(J[1] - J[0]); ch = [J[0] - d0 * .06] + J
            for j, (p0, p1) in enumerate(zip(ch[:-1], ch[1:])): t = np.clip((q - p0) @ (p1 - p0) / ((p1 - p0) @ (p1 - p0)), 0, 1); c = p0 + t[:, None] * (p1 - p0); d = np.linalg.norm(q - c, axis=1); o = d < best; best[o], C[o], u[o] = d[o], c[o], j + t[o]
            R_ = rr * (1 + (taper - 1) * ss(1., 4., u)); g = (ss(.35, .95, w[m]) * ss(.75, 1.35, u))[:, None]; P[m] = q + (C + (q - C) / np.maximum(best, 1e-5)[:, None] * R_[:, None] - q) * g
        k = {f: toP(H_[ix[f'finger{f}-1.{x}']]) for f in range(1, 6)}; La = palm * L; o = w0 + y * La * .56; ax = Fr.T                       # the palm: a cushion, thick in the middle, with a ball for the thumb
        d = lambda Q: H.smin(H.smin(H.ell(Q, o, (.54 * np.linalg.norm(k[2] - k[5]) + 1.05 * r, .60 * La, thick), ax), H.cap(Q, w0 - y * .02, w0 + y * .04, thick * 1.08, thick), .03), H.cap(Q, w0 + y * .035 + (k[1] - w0) * .25, k[1], r * 1.3, r * 1.25), .02)
        m = (ha * (1 - ss(.15, .75, fin)))[:, None]; A = B._smoother(b.A[:len(P), :len(P)]); e = 1e-4 * np.eye(3)
        for q in range(8):
            for _ in range(2): P = P + .5 * m * (A @ P - P)
            v = d(P); g = np.stack([d(P + e[j]) - v for j in range(3)], 1) / 1e-4; g /= np.maximum(.3, np.linalg.norm(g, axis=1))[:, None]; P = P - m * g * np.clip(v, -.03, .03)[:, None]
        j = (ha * ss(.02, .4, fin) * (1 - ss(.75, 1., fin)))[:, None]                 # the webs between
        for _ in range(3): P = P + .5 * j * (A @ P - P)
    return P


def plush(height, unit=.95, belly=(.215, .200, .200), chest=(.135, .125, .200), hip=.125, up=.40, arm=(.064, .050), leg=(.090, .068), lean=0., paw=None):
    """a sculpt for make_body: trunk, arms and legs are drawn on to a soft toy's body (a bean with sausage limbs round the same joints), so nothing of the
    human anatomy is left. Metres; the hands stay. `unit`: metres per unit of the base (sets the length of the arms), hip = how high the middle of the belly is above the hip joint"""
    def f(X, i):
        b = B.base(); nb = b.nbody; W, H_, ix = i['W'], i['H'], i['idx']; X = X.copy(); z0 = X[:nb, 2].min(); P = (X[:nb] - [0, 0, z0]) * unit; J = lambda n: (H_[ix[n]] - [0, 0, z0]) * unit; hz = J('upperleg01.L')[2]; sh = J('upperarm01.L'); cb, cc = np.array([0, .004, hz + hip]), np.array([0, .012 + lean, sh[2] - .075])
        def d(Q):
            Y = np.c_[np.abs(Q[:, 0]), Q[:, 1:]]; v = H.smin(H.ell(Y, cb, belly), H.ell(Y, cc, chest), .16); s_, e, w, a, k = J('upperarm01.L'), J('lowerarm01.L'), J('wrist.L'), J('upperleg01.L'), J('foot.L'); m = arm[0] + (arm[1] - arm[0]) * .55; s_ = s_ + np.array([-.012, 0, -.010]); q = np.minimum(H.cap(Y, s_, e, arm[0], m), H.cap(Y, e, w, m, arm[1])); v = H.smin(v, q, .070); return H.smin(v, H.cap(Y, a + np.array([.0, 0, .0]), k, leg[0], leg[1]), .060)
        hd = B._sumw(b, W[:nb], 'neck02').clip(0, 1); ha = B._sumw(b, W[:nb], 'wrist.L', 'wrist.R').clip(0, 1); m = ((1 - hd) * (1 - ha) ** 1.5)[:, None]; A = B._smoother(b.A[:nb, :nb]); e = 1e-4 * np.eye(3)
        for r in range(14):
            for _ in range(3 if r < 12 else 1): P = P + .6 * m * (A @ P - P)
            for _ in range(2): v = d(P); g = np.stack([d(P + e[k]) - v for k in range(3)], 1) / 1e-4; g /= np.maximum(.3, np.linalg.norm(g, axis=1))[:, None]; P = P - m * g * np.clip(v, -.05, .05)[:, None]
        P = paws(P, W[:nb], i, unit, z0, **(paw or {}))
        top = B._sumw(b, W[:nb], 'head') > .5; X[:nb] = P / unit + [0, 0, z0]; X[:nb][top, 2] = np.minimum(X[:nb][top, 2], z0 + (height - .02) / unit); X[np.nonzero(top)[0][np.argmax(X[:nb][top, 2])], 2] = z0 + height / unit; return X
    return f


class Deer:
    """collects everything while one reindeer is built"""
    def __init__(s, name, prop=None, toy=None, head=None, pal=None, head_size=2.3, eyes=None, neck_r=(.050, .100), pitch=0., fwd=.0, nose=None, teeth=None, glow=False, lash=0.):
        """prop: of make_body; toy: of plush(); head: of H.Head; head_size: metres per unit of the head's own drawing (it is .24 high); the crown is at prop height"""
        s.name = name; s.pal = {**PAL, **(pal or {})}; p = s.pal; mixc = lambda a, b, t: tuple((1 - t) * u + t * v for u, v in zip(a, b)); p['sock'] = p['sock'] or mixc(p['coat'], p['dark'], .55); p['belly'] = p['belly'] or p['pale']; p['ruff'] = p['ruff'] or p['pale']; p['lid'] = p['lid'] or mixc(p['coat'], p['pale'], .8 * p['ring'])      # closed lids belong to the face
        s.toy = {**dict(arm=(.064, .050), leg=(.092, .072), unit=.95), **(toy or {})}; pr = {**PROP, **(prop or {})}; s.pelt = pelt(); s.furm = fur_col(); c = s.c = B.make_body(name, dict(SHAPE, sculpt=plush(pr['height'], **s.toy)), pr, skin=s.pelt, nails=False, style='draft')
        for o in list(c.extras): bpy.data.objects.remove(o)      # the human eyes, teeth and tongue
        c.extras = []; s.S = head_size
        for x in 'LR':                               # the redrawn fingers are shorter than the ones base measured
            for k in range(1, 6): a = c.j(f'finger{k}-3.{x}'); d = c.j(f'finger{k}-3.{x}', True) - a; c.meta['fingers'][x][k - 1][2] = float(((c.P[:NB][c.bone_w(f'finger{k}-3.{x}')[:NB] > .5] - a) @ (d / np.linalg.norm(d))).max())
        h = c.j('head'); s.O = np.array([0, fwd, pr['height'] - .138 * head_size]); s.R = H.rot(pitch); lo = np.array([0, .010, c.j('neck01')[2] - .070]); mid = np.array([0, .012 + .5 * fwd, h[2]]); r0, r1 = neck_r
        s.h = H.Head([(np.array([0, .012, -.020]), r0), (s.loc(mid)[0], r0 * .5 + r1 / s.S * .5), (s.loc(lo)[0], r1 / s.S)], **(head or {})); s.h.build(); s.nteeth = teeth; s.lash = lash
        s._graft(); s._rig(); s._face(eyes or {}, nose or {}, glow); s._body_colour()

    def loc(s, P): return (np.atleast_2d(P) - s.O) @ s.R / s.S
    def wld(s, P): return (np.atleast_2d(P) @ s.R.T) * s.S + s.O

    # -- the head joins the base points, so that clothes, fur and shape keys treat it like skin
    def graft(s, P, W, K):
        c = s.c; n0 = len(c.P); c.P = np.concatenate([c.P, P]); c.W = np.concatenate([c.W, W.astype(np.float32)]); c.N = np.concatenate([c.N, np.zeros((len(c.P) - len(c.N), 3))])
        for k in set(c.K) | set(K): old = c.K.get(k, np.zeros((n0, 3))); c.K[k] = np.concatenate([old, K.get(k, np.zeros((len(P), 3)))])
        return n0

    def shell(s, n0, P, F): n = len(P); r = B.Shell(P, F, sp.csr_matrix((np.ones(n), (np.arange(n), np.arange(n) + n0)), (n, len(s.c.P)))); return r

    def head_w(s, L, jaw=None):
        """bone weights of points given in head space: neck chain, skull, jaw"""
        c, i = s.c, B.base().idx; P = s.wld(L); names = ['spine01', 'neck01', 'neck02', 'neck03', 'head']; z = [c.j('neck01')[2] - .02, c.j('neck01')[2] + .02, c.j('neck02')[2] + .02, c.j('neck03')[2] + .02, c.j('head')[2] + .035]
        on = np.maximum(ss(.030, .004, s.h.skull(np.c_[np.abs(L[:, 0]), L[:, 1:]])), ss(-.055, -.080, L[:, 1])); W = np.zeros((len(P), c.W.shape[1])); q = np.clip(np.interp(P[:, 2], z, range(5)), 0, 4); q = q + (4 - q) * on; f = np.floor(q).astype(int).clip(0, 3)      # everything that belongs to the big head turns with it
        a = ss(0, 1, q - f); k = np.arange(len(P)); idx = np.array([i[n] for n in names]); W[k, idx[f]] = 1 - a; W[k, idx[f + 1]] += a
        if jaw is not None: W *= (1 - jaw)[:, None]; W[:, i['jaw']] += jaw
        return W

    def _graft(s):
        c, h = s.c, s.h; hw = c.bone_w('head')[:NB]; nk = c.bone_w('neck01')[:NB]
        for k in c.K: c.K[k][:] = 0                       # nothing of the human face is left
        hw = hw + 0 * nk; c.gone |= (c.bone_w('neck02')[:NB] > .3) | (c.P[:NB, 2] > c.j('neck02')[2] + .01); keys = list(B.KEYS)
        K = {k: (h.key(k, h.P, h.low) @ s.R.T) * s.S for k in keys}; K.update({'shut' + x: (h.cover(x, h.P) @ s.R.T) * s.S for x in 'LR'}); P = s.wld(h.P); s.n0 = s.graft(P, s.head_w(h.P, h.w), K); s.head = s.shell(s.n0, P, h.F); N = B.normals(P, h.F); c.N[s.n0:] = N; s.tree = cKDTree(P[:h.bag0]); s.HN = N
        s.hcol = s.colour(h.P); dl = cKDTree(h.curve).query(h.P)[0]; f = ss(.0030, .0008, dl); s.hcol = s.hcol * (1 - .80 * f)[:, None] + np.array([.03, .008, .008]) * (.80 * f)[:, None]
        e = np.min([np.linalg.norm(h.P - h.eye[x], axis=1) for x in 'LR'], 0) / h.er; f = ss(1.20, 1.12, e); s.hcol = s.hcol * (1 - .08 * f)[:, None]
        bag = np.array([min(f_) >= 0 and any(v >= h.bag0 for v in f_) for f_ in h.F]); s.headskin = [f_ for f_, b in zip(h.F, bag) if not b]
        o = B.make_object(c, 'head', P, h.F, s.head.B, mat=[s.pelt, B.simple('mouth', (.16, .016, .018), .45)], face_mat=bag.astype(int), attrs={'col': np.maximum(0, s.hcol)}); s.headobj = o

    def _rig(s):
        """eyes, lids and jaw take their places in the new head"""
        c, h, b = s.c, s.h, B.base(); er = h.er * s.S; J = {'jaw': (s.wld(h.hinge)[0], s.wld(h.tip + [0, .02, -.030])[0])}; Z = {}
        for x in 'LR':
            e = s.wld(h.eye[x])[0]; a, f, u = (s.R @ v for v in h.axis(x)); fw = np.array([0, -1., 0]); J['eye.' + x] = (e, e + fw * er); Z['eye.' + x] = np.array([0, 0, 1.])
            for q, t, sg in (('orbicularis03.', h.k['lid'], -1), ('orbicularis04.', h.k['lid_low'], 1)): t = math.radians(t); J[q + x] = (e, e + (math.cos(t) * f + math.sin(t) * u) * er * 1.1); Z[q + x] = sg * u
        m = s.wld([[0, h.yf + .01, h.mz0]])[0]; J['oris05'] = (m, m + [0, -.004, 0])
        o = c.arm; bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.mode_set(mode='EDIT')
        for n, (a, t) in J.items():
            e = o.data.edit_bones[n]; e.head, e.tail = Vector(a), Vector(t); c.H[b.idx[n]], c.T[b.idx[n]] = a, t; e.align_roll(Vector(Z.get(n, np.array([0, 0, -1.]) if n == 'jaw' else np.array([0, 0, 1.]))))
        bpy.ops.object.mode_set(mode='OBJECT'); U, L = h.k['lid'], h.k['lid_low']; meet = L + .30 * (U - L); M = c.meta
        M['lid_open'] = [U, L]; M['lid_close'] = [U - meet + 3., meet - L + .5]; M['eye_radius'] = er; M['jaw_open'] = float(h.k['jaw_open']); M['chin'] = s.wld(h.tip + [0, .035, -.034])[0].tolist(); M['nose'] = s.wld(h.nosep + [0, -.02, 0])[0].tolist(); M['height'] = float(s.wld(h.P)[:, 2].max()); M['face'] = s.wld([[0, -.10, -.02]])[0].tolist(); M['kind'] = 'reindeer'; M['snout'] = 1; low = float(c.P[:NB][(c.D.torso_mask(c.W)[:NB] > .6) & (c.P[:NB, 1] > -.05), 2].min()); M['seat'] = M['leg'][1] + M['ankle_z'] - (M['hip_z'] - low) + .015; M['head_width'] = float(np.ptp(s.wld(h.P)[:, 0])); c.eye_r = er

    def _face(s, eyes, nose, glow):
        c, h = s.c, s.h; b = B.base(); i = b.idx; onebone = lambda n, bone: np.eye(len(b.order), dtype=np.float32)[np.full(n, i[bone])]; I = np.eye(3)
        # eyeballs
        na, nr = 48, 30; Ps, Fs, Ws, U, n0 = [], [], [], [], 0; r = h.er * s.S; th = math.pi * np.linspace(0, 1, nr) ** 1.3; t, a = np.meshgrid(th, np.linspace(0, 2 * math.pi, na, endpoint=False), indexing='ij'); bul = 1 + .040 * np.exp(-(t / .46) ** 4)
        for x in 'LR':
            q = np.stack([np.sin(t) * np.cos(a), -np.cos(t) * bul, np.sin(t) * np.sin(a)], -1).reshape(-1, 3) * r * .985 + c.j('eye.' + x); Fs += [[n0 + v for v in (k * na + j, k * na + (j + 1) % na, (k + 1) * na + (j + 1) % na, (k + 1) * na + j)] for k in range(nr - 1) for j in range(na)]; n0 += len(q); Ps.append(q); Ws.append(onebone(len(q), 'eye.' + x)); U.append(np.stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), t / math.pi], -1).reshape(-1, 3))
        F = Fs; P = np.concatenate(Ps); F = H.fix_out(P[:n0 // 2], F[:len(F) // 2]); F = F + [[v + n0 // 2 for v in f] for f in F]
        c.eyes = B.make_object(c, 'eyes', P, F, W=np.concatenate(Ws), mat=toy_eye(**eyes), attrs={'eye': np.concatenate(U)})
        KB = {f'shut{x}': np.concatenate([(h.shut(x, (Ps[i] - c.j('eye.' + x)) @ s.R, 'ball') @ s.R.T - (Ps[i] - c.j('eye.' + x))) * (x == y) for i, y in enumerate('LR')]) for x in 'LR'}; s.keys_on(c.eyes, P, KB)      # behind closed lids the eyeball gives way
        # lids: rigid shells on the eyeballs that turn with the lid bones; the lower ones rise in a smile
        Ps, Fs, Ws, Cs, Cf, Rm, Nc, Es, Os, n0, Ks = [], [], [], [], [], [], [], [], [], 0, {'squintL': [], 'squintR': [], 'smile': [], 'shutL': [], 'shutR': [], 'happyL': [], 'happyR': []}; 
        for x in 'LR':
            ax, f, u = h.axis(x)
            for up in (True, False):
                P, F, ed, row, al, ph = h.lid(x, up); W = onebone(len(P), ('orbicularis03.' if up else 'orbicularis04.') + x); q = P - h.eye[x]; an = -math.radians(c.meta['lid_close'][0]) if up else math.radians(c.meta['lid_close'][1]); M_ = np.stack([ax, f, u]); Rt = M_.T @ np.array([[1, 0, 0], [0, math.cos(an), math.sin(an)], [0, -math.sin(an), math.cos(an)]]) @ M_      # q @ Rt = turned as the bone turns it
                sh, hp = (h.shut(x, q, ('upper' if up else 'lower', al, ph), w_) for w_ in (False, True)); w = np.hypot(sh @ ax, sh @ u) / h.er; az = np.linspace(-math.pi, math.pi, 73)[:-1]; rc = sum(.5 * s.colour(h.eye[x] + rr_ * h.er * (np.cos(az)[:, None] * ax + np.sin(az)[:, None] * u) + f * .35 * h.er, blush=0.) for rr_ in ((1.28, 1.34) if up else (1.35, 1.75))) * ((1., .98, .95) if up else (.97, .90, .84)); G = np.exp((np.cos(az[:, None] - az[None]) - 1) / .30); rc = G @ rc / G.sum(1, keepdims=True); m = ss(.30, 1.05, w)[:, None]; t_ = np.arctan2(sh @ u, sh @ ax); col = (1 - m) * rc[(az > .2) & (az < 2.94) if up else (az < -.2) & (az > -2.94)].mean(0) + m * np.stack([np.interp(t_, az, v, period=2 * math.pi) for v in rc.T], 1); cf_ = col; dk = .86 * np.clip(ed * 1.2 - .1, 0, 1)[:, None]; col = col * (1 - dk) + np.array(s.pal['line']) * .5 * dk; Nc.append(B.normals((sh if up else hp), F) @ Rt.T @ s.R.T); Ks['shut' + x].append((sh @ Rt.T - q) @ s.R.T * s.S); Ks['happy' + x].append(((hp - sh) @ Rt.T) @ s.R.T * s.S); [Ks[k].append(np.zeros_like(q)) for k in ('shutL', 'shutR', 'happyL', 'happyR') if k[-1] != x]
                for k in ('squintL', 'squintR', 'smile'):
                    an = 0 if up else (9. if k == 'smile' else 20. if k[-1] == x else 0); an = math.radians(an); rr = q @ np.stack([ax, f, u]).T; p2 = np.stack([rr[:, 0], rr[:, 1] * math.cos(an) - rr[:, 2] * math.sin(an), rr[:, 1] * math.sin(an) + rr[:, 2] * math.cos(an)], 1) @ np.stack([ax, f, u]); Ks[k].append((p2 - q) @ s.R.T * s.S)
                Ps.append(s.wld(P)); Fs += [[v + n0 for v in g] for g in F]; n0 += len(P); Ws.append(W); Cs.append(col); Cf.append(cf_); Rm.append(w); Es.append(ed); Os.append(np.linalg.norm(q, axis=1) > (1.075 if up else 1.068) * h.er)
        P = np.concatenate(Ps); K = {k: np.concatenate(v) for k, v in Ks.items()}; W = np.concatenate(Ws); m0 = s.graft(P, W, K); s.lids = s.shell(m0, P, Fs); s._widen(); s.lidobj = B.make_object(c, 'lids', P, Fs, s.lids.B, mat=pelt('lid', .95), attrs={'col': np.concatenate(Cs)}); lt = cKDTree(P); lc, edge = np.concatenate(Cf), np.concatenate(Es); out = np.concatenate(Os); Nc = np.concatenate(Nc); Rm = np.concatenate(Rm)
        r_ = B.Shell(P, [f for f in Fs if all(out[v] for v in f)], s.lids.B); s.fur('fur_lids', r_, 110000, lambda Q: s.S * (0.0034 + .0022 * ss(.80, 1.02, Rm[lt.query(Q)[1]])) * ss(.25, .02, edge[lt.query(Q)[1]]), .0016 * s.S, lambda Q, N: np.tile([0, .3, 1.], (len(Q), 1)), lambda Q, N: lc[lt.query(Q)[1]], lift=.42, clump=.05, vary=.15, soft=1., seed=9, stand=lambda Q: Nc[lt.query(Q)[1]])      # they stand right when the eye is closed
        Ps, Fs, Ws, n0 = [], [], [], 0
        KL = {k: [] for k in ('shutL', 'shutR', 'happyL', 'happyR')}
        for x in 'LR':
            P, F, C, al = h.lash_line(x, flick=s.lash); q, o = C - h.eye[x], P - C; sh, hp = (h.shut(x, q * (1.120 * h.er / np.linalg.norm(q, axis=1))[:, None], ('upper', al, np.full(len(al), -.012)), w_) for w_ in (False, True)); ax, f, u = h.axis(x); an = -math.radians(c.meta['lid_close'][0]); M_ = np.stack([ax, f, u]); Rt = M_.T @ np.array([[1, 0, 0], [0, math.cos(an), math.sin(an)], [0, -math.sin(an), math.cos(an)]]) @ M_
            for k in KL: KL[k].append((((sh + 1.45 * (o @ Rt)) @ Rt.T - q - o if k[:4] == 'shut' else (hp - sh) @ Rt.T) @ s.R.T * s.S) if k[-1] == x else np.zeros_like(P))
            Ps.append(s.wld(P)); Fs += [[v + n0 for v in g] for g in F]; n0 += len(P); Ws.append(onebone(len(P), 'orbicularis03.' + x))
        s.keys_on(B.make_object(c, 'lashline', np.concatenate(Ps), Fs, W=np.concatenate(Ws), mat=B.simple('lashline', tuple(.45 * v for v in s.pal['line']), .7)), np.concatenate(Ps), {k: np.concatenate(v) for k, v in KL.items()})
        # the nose
        q = {**dict(color=(.018, .012, .012)), **nose}; col = q.pop('color'); s.nose_r = (q.get('w', .020), q.get('d', .017), q.get('h', .017)); P, F = h.nose(**q); F = F.tolist(); n = len(P); deep = np.zeros(n); N = B.normals(P, F); xx = np.abs(P[:, 0]); cc = P.mean(0); low = np.zeros(n, bool); K = {k: np.tile(h.key(k, np.array([h.nosep]), low[:1]) * [0, 1, 1], (n, 1)) @ s.R.T * s.S for k in ('round', 'upper', 'nose_up')}      # it keeps its shape
        A = B._smoother(B._adj(B._edges(F), n)); av = A @ (A @ (A @ (A @ P))); deep = np.clip(((av - P) * N).sum(1) / .0011, 0, 1); m0 = s.graft(s.wld(P), onebone(n, 'head'), K); s.nose = s.shell(m0, s.wld(P), F); s._widen()
        s.noseobj = B.make_object(c, 'nose', s.wld(P), F, s.nose.B, mat=nose_mat('nose', col, glow), attrs={'deep': deep}); s.noseobj['glow'] = .15
        if glow:
            l = bpy.data.lights.new(c.name + '_noselight', 'POINT'); l.color = (1., .10, .04); l.shadow_soft_size = .02; l.energy = .0; l.specular_factor = 0.; lo = bpy.data.objects.new(c.name + '_noselight', l); bpy.context.scene.collection.objects.link(lo); lo.parent = c.arm; lo.parent_type = 'BONE'; lo.parent_bone = 'head'; pt = s.wld([h.nosep + [0, -.040, .010]])[0]; hb = c.arm.data.bones['head']; lo.matrix_parent_inverse = Matrix(); lo.location = (hb.matrix_local @ Matrix.Translation((0, hb.length, 0))).inverted() @ Vector(pt); lo['xmas_role'] = 'extra'; c.add(lo)
        # the drawn smile: one cord on the upper lip, one on the lower; closed they are one line, open they are the edge of the lips
        (P, F), (P2, _) = h.smile_line(), h.smile_line(2.); n = len(P); half = n // 2; low = np.arange(n) >= half; C = h.smile_line(0.)[0]
        jw = np.r_[np.zeros(half), h.line_w]; W = onebone(n, 'head') * (1 - jw)[:, None] + onebone(n, 'jaw') * jw[:, None]; X = s.wld(P); K = {k: (h.line_key(k) if k in h.D else h.key(k, C, low)) @ s.R.T * s.S for k in ('smile', 'wide', 'round', 'part', 'upper', 'sad', 'press')}; K['line'] = s.wld(P2) - X
        s.keys_on(B.make_object(c, 'mouthline', X, F, W=W, mat=B.simple('smileline', s.pal['line'], .6)), X, K)
        # teeth and tongue: a singing mouth shows no teeth and little of the tongue
        T = h.teeth(**(s.nteeth or {})); Ps, Fs, Ws, n0 = [], [], [], 0
        for P, F, jaw in T: Ps.append(s.wld(P)); Fs += [[v + n0 for v in g] for g in F]; n0 += len(P); Ws.append(onebone(len(P), 'jaw' if jaw else 'head'))
        X = np.concatenate(Ps); up = np.tile(np.array([[0, .006, .010]]) @ s.R.T * s.S, (len(X), 1)); s.keys_on(B.make_object(c, 'teeth', X, Fs, W=np.concatenate(Ws), mat=B.simple('teeth', (.80, .76, .66), rough=.25)), X, {k: up for k in ('part', 'round')}); P, F = h.tongue(); t = np.clip((P[:, 1] - h.yc) / (h.tip[1] - h.yc), 0, 1); W = onebone(len(P), 'jaw') * (.35 + .65 * t[:, None]) + onebone(len(P), 'head') * (.65 - .65 * t[:, None]); X = s.wld(P); up = np.tile(np.array([[0, .016, -.009]]) @ s.R.T * s.S, (len(X), 1)); s.keys_on(B.make_object(c, 'tongue', X, F, W=W, mat=B.simple('tongue', (.50, .10, .11), rough=.35)), X, {k: up for k in ('part', 'round')})

    def keys_on(s, o, X, K):
        """shape keys on an object that has none: displacements of its points X"""
        o.shape_key_add(name='Basis', from_mix=False)
        for k, d in K.items(): q = o.shape_key_add(name=k, from_mix=False); q.data.foreach_set('co', (X + d).astype(np.float32).ravel()); q.slider_min, q.slider_max, q.value = -1., 2., 0.
        return o

    def drive(s):
        """the closed shapes of the eyes follow the lid bones by themselves (set_lids needs to know nothing): shutL, shutR with the last part of the way, happyL, happyR when the face smiles as well"""
        c = s.c
        for o in c.extras:
            q = getattr(getattr(o, 'data', None), 'shape_keys', None)
            for b in (q.key_blocks if q else ()):
                if b.name[:-1] not in ('shut', 'happy') or b.name[-1] not in 'LR': continue
                d = b.driver_add('value').driver; d.type = 'SCRIPTED'; v = d.variables.new(); v.name = 'r'; v.type = 'TRANSFORMS'; t = v.targets[0]; t.id = c.arm; t.bone_target = 'orbicularis03.' + b.name[-1]; t.transform_type = 'ROT_X'; t.transform_space = 'LOCAL_SPACE'; full = math.radians(c.meta['lid_close'][0]); e = f'smoothstep({.45 * full:.4f}, {.99 * full:.4f}, abs(r))'
                if b.name[0] == 'h':
                    for n, k in (('m', 'smile'), ('q', 'squint' + b.name[-1])): v = d.variables.new(); v.name = n; v.type = 'SINGLE_PROP'; t = v.targets[0]; t.id_type = 'OBJECT'; t.id = c.body; t.data_path = f'data.shape_keys.key_blocks["{k}"].value'
                    e += ' * smoothstep(0.25, 0.75, max(m, q))'
                d.expression = e
        return s

    def _widen(s):
        """older shells learn about points added since"""
        n = len(s.c.P)
        for k in ('head', 'lids', 'nose', 'ears_'):
            q = getattr(s, k, None)
            if q is not None and q.B.shape[1] < n: q.B = sp.csr_matrix((q.B.data, q.B.indices, q.B.indptr), (q.B.shape[0], n))

    # -- colours
    def colour(s, L, body=False, blush=1.):
        """the coat's pattern on the head and neck, points in head space"""
        p, h = s.pal, s.h; mix = lambda c, col, m: c * (1 - m[:, None]) + np.array(col) * m[:, None]; x, y, z = np.abs(L[:, 0]), L[:, 1], L[:, 2]; n = len(L); c = np.tile(np.array(p['coat'], float), (n, 1)); wob = .0025 * (np.sin(L[:, 0] * 90 + 2 * np.sin(z * 70)) + np.sin(y * 80 + 1.7 * np.sin(x * 60))); X = np.c_[x, y, z]; fr = ss(.0, -.05, y); e = h.eye['L']
        c = mix(c, p['dark'], p['stripe'] * np.exp(-((x + wob) / (.012 + .055 * ss(.04, .13, z))) ** 2) * ss(.035, .085, z)); c = mix(c, p['dark'], .5 * p['stripe'] * ss(.0, .10, y) * ss(-.02, .10, z))
        ey = np.linalg.norm(X - e, axis=1) / h.er; c = mix(c, p['pale'], p['ring'] * ss(1.75, 1.20, ey + wob * 25) * fr);
        mz = ss(.016, .004, H.ell(X, h.mc + [0, .004, .001], h.mr * [1.10, 1., 1.05]) + wob) * ss(-.060, -.085, y); mz = np.maximum(mz, ss(h.tip[1] + .024, h.tip[1] + .014, y)); under = ss(h.k['muz_z'] - .010, h.k['muz_z'] - .030, z - .10 * np.maximum(0, x - .03) + wob) * ss(.05, -.02, y); c = mix(c, p['pale'], p['mask'] * np.maximum(mz, .95 * under))
        if p['blaze']: c = mix(c, p['pale'], p['blaze'] * ss(.017, .009, x + wob - .014 * ss(.02, .09, z)) * ss(.125, .095, z) * fr * ss(-.05, -.03, z))
        if p['spots']:                               # a fawn's spots over the brow and the back of the head
            q = np.array([(.030, .098), (.058, .086), (.013, .118), (.045, .116), (.074, .100)]); th = np.arctan2(y - .006, .4) * 0; d = np.minimum(np.hypot(x[:, None] - q[:, 0], z[:, None] - q[:, 1]), 9).min(1); c = mix(c, p['pale'], p['spots'] * ss(.0062, .0040, d + wob * .5))
        if p['star']: a_ = np.arctan2(x + wob * .3, z - .078); d = np.hypot(x, z - .078); c = mix(c, p['pale'], p['star'] * ss(1.12, .92, d / (.0195 * (1 - .52 * np.abs(((a_ * 5 / (2 * math.pi)) % 1) * 2 - 1) ** .8))) * fr)      # a star on the brow
        c = mix(c, p['ruff'], .95 * ss(-.105, -.13, z + .35 * np.maximum(0, y - .02) + wob)); b_ = np.exp(-((x - e[0] - .018) / .021) ** 2 - ((z - e[2] - (-1.30) * h.er) / .0135) ** 2) * fr; c = mix(c, (.92, .30, .22), blush * p['blush'] * b_)
        if p['grey']: c = mix(c, (.60, .57, .53), p['grey'] * np.clip(mz * .4 + .25 * ss(.0, -.12, z), 0, 1))
        return np.maximum(c, 0)

    def body_colour(s, P, N):
        c, p = s.c, s.pal; mix = lambda q, col, m: q * (1 - m[:, None]) + np.array(col) * m[:, None]; q = np.tile(np.array(p['coat'], float), (len(P), 1)); t = s.btree = getattr(s, 'btree', None) or cKDTree(c.P[:NB]); j = t.query(P)[1]; b = B.base()
        tors = c.D.torso_mask(c.W)[j]; fr = np.maximum(0, -N[:, 1]); q = mix(q, p['belly'], .95 * tors * ss(.35, .75, fr) * ss(.125, .095, np.abs(P[:, 0]) / 1.0)); hz = c.j('upperleg01.L')[2]; q = mix(q, p['ruff'], tors * ss(c.j('spine01')[2] - .02, c.j('spine01')[2] + .06, P[:, 2] + .04 * fr) * ss(.0, .5, fr + .2))
        for x in 'LR':
            w = c.bone_w('wrist.' + x)[j]; la = c.bone_w('lowerarm01.' + x)[j]; k = c.j('wrist.' + x); d = np.linalg.norm(P - k, axis=1); q = mix(q, p['sock'], np.clip(np.maximum(w, la * ss(.11, .02, d)) * .85, 0, 1)); pn = c.palm_n[x]; q = mix(q, tuple(.55 * a + .45 * e for a, e in zip(p['sock'], p['pale'])), .8 * w * ss(.1, .7, N @ pn))
            ll = c.bone_w('lowerleg01.' + x)[j]; q = mix(q, p['sock'], ll * ss(c.j('lowerleg01.' + x)[2] * .75, c.j('lowerleg01.' + x)[2] * .35, P[:, 2]) * .85)
        tp = ss(-.010, .004, s.tips.field[:NB][t.query(P, k=3)[1]].mean(1)); return mix(q, p['tips'] or tuple(.40 * v + a for v, a in zip(p['dark'], (.012, .006, .004))), tp)

    def _finger_ends(s, share=.21):
        """how far every body point lies inside the dark tip of its finger (metres, negative: before it)"""
        c = s.c; f = np.full(NB, -1.)
        for x in 'LR':
            for k in range(1, 6): J = [c.j(f'finger{k}-{j}.{x}') for j in (1, 2, 3)]; d = c.j(f'finger{k}-3.{x}', True) - J[2]; d /= np.linalg.norm(d); w = np.nonzero(c.bone_w(f'finger{k}-2.{x}')[:NB] > .5)[0]; a = (c.P[w] - J[2]) @ d; L = np.linalg.norm(J[1] - J[0]) + np.linalg.norm(J[2] - J[1]) + a.max(); f[w] = a - (a.max() - share * L)
        import types; s.tips = types.SimpleNamespace(field=f)

    def _body_colour(s):
        s._finger_ends()
        c = s.c; me = c.body.data; q = s.body_colour(c.P[:NB], c.N[:NB]); a = me.attributes.new('col', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.c_[q, np.ones(NB)].astype(np.float32).ravel())

    # -- fur: every blade has its own length and colour
    def fur(s, name, shell, density, length, width, flow, color, lift=.25, curl=.18, vary=.35, clump=.35, soft=.8, seed=0, bend=.5, stand=None, sink=.0006):
        """density (per square metre), length and width may be functions of the root points; stand: other normals than the shell's"""
        c = s.c; rng = np.random.RandomState(seed); T = np.array([(f[0], f[i], f[i + 1]) for f in shell.F for i in range(1, len(f) - 1)]); X = shell.P; N = shell.normals(); A = np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1) / 2; ce = X[T].mean(1)
        rho = density(ce) if callable(density) else np.full(len(T), float(density)); w_ = A * rho; n = int(w_.sum()); t = np.searchsorted(np.cumsum(w_), rng.rand(n) * w_.sum()).clip(0, len(T) - 1); t = T[t]; u, v = rng.rand(2, n); k = u + v > 1; u[k], v[k] = 1 - u[k], 1 - v[k]; w = np.stack([1 - u - v, u, v], 1); P = (X[t] * w[..., None]).sum(1)
        L = length(P) if callable(length) else np.full(n, float(length)); k = L > .0012; t, w, P, L = t[k], w[k], P[k], L[k]; n = len(P); Nn = (N[t] * w[..., None]).sum(1); Nn = Nn if stand is None else stand(P); Nn /= np.linalg.norm(Nn, axis=1)[:, None]; col = color(P, Nn)
        f = flow(P, Nn); f = f - Nn * (f * Nn).sum(1)[:, None]; f = f / np.maximum(.2, np.linalg.norm(f, axis=1))[:, None]; cc = rng.randint(0, n, max(4, n // 12)); i = cKDTree(P[cc]).query(P)[1]; g = P[cc][i] - P; g -= Nn * (g * Nn).sum(1)[:, None]; f = f + clump * g / (.7 * L[:, None]); jit = rng.randn(len(cc), 3)[i] * .16
        L = L * (1 - vary + 2 * vary * rng.rand(n)); d0 = lift * Nn + (1 - lift) * f + jit + rng.randn(n, 3) * .07; d0 /= np.linalg.norm(d0, axis=1)[:, None]; d1 = d0 + f * bend + curl * rng.randn(n, 3) * .6 - .10 * Nn; d1 /= np.linalg.norm(d1, axis=1)[:, None]
        sd = np.cross(d0, Nn + rng.randn(n, 3) * .45); sd /= np.maximum(1e-6, np.linalg.norm(sd, axis=1))[:, None]; wd = ((width(P) if callable(width) else width) * (.7 + .6 * rng.rand(n)))[:, None] / 2; a = P - Nn * sink; mid = a + d0 * (L * .5)[:, None]; tip = mid + d1 * (L * .5)[:, None]
        bn = np.cross(sd, d0); bn *= np.sign((bn * Nn).sum(1))[:, None]; NN = np.repeat(soft * Nn + (1 - soft) * bn, 5, 0); NN += np.stack([-sd, sd, sd, -sd, 0 * sd], 1).reshape(-1, 3) * .22; NN /= np.linalg.norm(NN, axis=1)[:, None]
        rp = np.repeat(np.arange(n), 5); M = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(n), 3), t.ravel())), (n, len(X))); BB = M @ shell.B; rnd = rng.rand(n); mv = np.zeros(n, bool)
        brow = np.zeros(n, bool)                     # only blades that take part in an expression carry shape keys, those of the brows apart from those of the mouth and cheeks: a tenth of the memory
        for k, d in c.K.items():
            q = np.abs(np.asarray(BB @ d)).max(1) > 1.4e-3
            if k[:4] == 'brow': brow |= q
            else: mv |= q
        lod = [(0, np.arange(n), 1., 1.)]
        if n > 9000:                                 # two lighter coats for the distance, clear of eyes and mouth: a tenth of the hairs, then a few tufts for the outline
            L_ = s.loc(P); face = np.minimum((cKDTree(s.h.curve).query(L_)[0] - .010) * 100, (np.min([np.linalg.norm(L_ - s.h.eye[q], axis=1) for q in 'LR'], 0) / s.h.er - 1.42) * 9); ok = np.nonzero((face > 0) & ((col.mean(1) < 1.45 * np.median(col.mean(1))) | (name != 'fur_body')))[0]; r_ = rng.permutation(ok); lod = [(0, np.sort(rng.permutation(n)[:int(.50 * n)]), 1.38, 1.02)]; lod += [(1, r_[:int(.085 * n)], 2.9, 1.05), (2, r_[:int(.014 * n)], 5.5, 1.10)]
        for lv, sub_, fat, far in lod:
            for sel, nm, keys in ((sub_[(mv & ~brow)[sub_]], name, lambda k: k[:4] != 'brow'), (sub_[(mv & brow)[sub_]], name + '_both', lambda k: True), (sub_[(brow & ~mv)[sub_]], name + '_brow', lambda k: k[:4] == 'brow'), (sub_[~(mv | brow)[sub_]], name + '_still', None)):
                m = len(sel)
                if not m: continue
                a_, d, S_, w_ = a[sel], np.stack([mid[sel] - a[sel], tip[sel] - a[sel]]) * far, sd[sel], wd[sel] * fat; V = np.stack([a_ - S_ * w_, a_ + S_ * w_, a_ + d[0] + S_ * w_ * .85, a_ + d[0] - S_ * w_ * .85, a_ + d[1]], 1).reshape(-1, 3); v = (sel[:, None] * 5 + np.arange(5)).ravel(); o = np.arange(m)[:, None] * 5; F = [q for r in np.hstack([o + [0, 1, 2, 3], o + [3, 2, 4]]).tolist() for q in (r[:4], r[4:])]
                K0 = c.K; c.K = {k: d for k, d in K0.items() if keys and keys(k)}; ob = B.make_object(c, nm + (f'_far{lv}' if lv else ''), V, F, B=BB[rp[v]], mat=s.furm, keys=keys is not None, vert_normals=NN[v], attrs={'tip': np.tile([0, 0, .55, .55, 1.], m), 'rnd': np.repeat(rnd[sel], 5), 'col': np.repeat(np.maximum(col[sel], 0), 5, 0)}); c.K = K0; ob['blades'] = m; ob.data.attributes.remove(ob.data.attributes['rest'])
                if len(lod) > 1: ob['detail'] = lv; ob.vertex_groups.new(name='none'); q = ob.modifiers.new('detail', 'MASK'); q.vertex_group = 'none'; ob.modifiers.move(len(ob.modifiers) - 1, 0); q.show_render = q.show_viewport = lv != 0      # an empty mask takes the coat away whatever hide() does
        return

    def head_flow(s, P, N=None):
        """from the nose backwards over the face, down at the sides and the neck"""
        h = s.h; L = s.loc(P); d = L - (h.nosep + [0, .03, .012]); d /= np.linalg.norm(d, axis=1)[:, None]; t = ss(-.07, .01, L[:, 1])[:, None]; d = d * (1 - t) + t * np.array([0, .6, -.6]); d[:, 2] -= .55 * ss(.055, .105, np.abs(L[:, 0])); dn = ss(-.095, -.125, L[:, 2])[:, None]; d = d * (1 - dn) + dn * np.array([0, .05, -1.])
        for q in 'LR': v = L - h.eye[q]; e = np.linalg.norm(v, axis=1)[:, None]; w = ss(1.75, 1.15, e / h.er); d = d * (1 - w) + w * v / e      # away from the eyes, so that no hair hangs before them
        return d @ s.R.T

    def head_fur(s, short=.0024, face=.0042, cheek=.0120, top=.0055, ruff=.016, density=105000, width=.0015, bare=None):
        """lengths in head units (times head_size = metres): a plush pile, longest at the cheeks"""
        h, k = s.h, s.S
        def length(P):
            L = s.loc(P); x, y, z = np.abs(L[:, 0]), L[:, 1], L[:, 2]; mz = ss(.012, .0, H.ell(np.c_[x, y, z], h.mc, h.mr * 1.05)); l = np.full(len(P), face); l = l + (cheek - face) * ss(.075, .110, x) * ss(.025, -.015, z); l = l + (top - face) * ss(.08, .12, z); l = l * (1 - mz) + short * mz; l = l + (ruff - l) * ss(-.100, -.125, z)
            e = np.min([np.linalg.norm(L - h.eye[q], axis=1) for q in 'LR'], 0) / h.er; l = l * (.30 * ss(1.06, 1.16, e) + .70 * ss(1.14, 1.50, e)); chin = ss(h.tip[1] + .075, h.tip[1] + .050, y) * ss(.0, -.012, z - h.mz0); l = l + (np.minimum(l, .5 * face) - l) * chin; d = cKDTree(h.curve).query(L)[0]; l = l * ss(.0036, .0095, d); l = l * ss(-.0010, .0060, H.ell(L, h.nosep, s.nose_r)); l = l if bare is None else l * (1 - bare(L)); return l * k
        r = B.Shell(s.head.P, s.headskin, s.head.B); r._n = 1
        return s.fur('fur_head', r, density, length, width * k, s.head_flow, lambda P, N: s.colour(s.loc(P)), lift=.34, curl=.26, clump=.10, vary=.22, soft=.92)

    def body_fur(s, covered=(), density=62000, length=.011, width=.0028, ruff=.022, hide=()):
        """arms, legs and trunk where no garment lies"""
        c = s.c; fl = B.limb_flow(c); f = np.full(NB, -1.)
        for g in list(covered) + list(hide): f = np.maximum(f, g.field[:NB])
        F = [B.base().F[i] for i in B.base().faces['body']]; g_ = c.gone; F = [q for q in F if not all(g_[v] for v in q)]; r = B.Shell(c.P[:NB], F, sp.identity(len(c.P), format='csr')[:NB]); t = cKDTree(c.P[:NB]); hands = c.bone_w('wrist.L')[:NB] + c.bone_w('wrist.R')[:NB]; up = c.j('spine01')[2]; tors = c.D.torso_mask(c.W)[:NB]
        def length_(P): j = t.query(P, k=3)[1]; h = hands[j].mean(1); wd = np.min([np.where(P[:, 0] * sg > 0, np.linalg.norm(P - c.j('wrist.' + x), axis=1), 9) for x, sg in (('L', 1), ('R', -1))], 0); h = np.maximum(h, ss(.13, .01, wd)); l = length * (1 - .76 * h); l = l + (ruff - l) * (tors[j].mean(1) * ss(up - .06, up + .07, P[:, 2]) * ss(.05, -.05, P[:, 1])); return l * ss(.010, .000, f[j].mean(1))
        def dens(P): j = t.query(P)[1]; return density * (1 + .8 * hands[j]) * (f[j] < .014)
        return s.fur('fur_body', r, dens, length_, lambda P: width * (1 - .3 * hands[t.query(P)[1]]), lambda P, N: fl(P), s.body_colour, lift=.34, curl=.26, clump=.10, vary=.22, soft=.92, seed=1, sink=.0026)

    # -- ears, antlers, hooves, tail, hair
    def ears(s, inner=None, tuft=1., dens=120000, **k):
        c = s.c; Ps, Fs, C, In, n0 = [], [], [], [], 0; kL = {q: v for q, v in k.items() if q != 'right'}; kR = {**kL, **k.get('right', {})}; inner = inner or tuple(.6 * a + .4 * b for a, b in zip(s.pal['pale'], (.80, .34, .26))); Tt, roots = [], []
        for x in 'LR':
            P, F, ins, t = H.ear(x, **(kL if x == 'L' else kR)); Ps.append(P); Fs += [[v + n0 for v in f] for f in F]; n0 += len(P); In.append(ins); Tt.append(t); roots.append(np.tile(P[t < .02].mean(0), (len(P), 1)))
        P = np.concatenate(Ps); ins, t, R0 = np.concatenate(In), np.concatenate(Tt), np.concatenate(roots); sg = np.sign(P[:, 0])[:, None]; d = P - R0; th = t[:, None] ** 1.2
        K = {'ears_back': (np.array([0, .75, .05]) * np.linalg.norm(d, axis=1)[:, None] * th - sg * [.35, 0, 0] * np.linalg.norm(d, axis=1)[:, None] * th) @ s.R.T * s.S, 'ears_down': (np.array([0, .05, -.8]) * np.linalg.norm(d, axis=1)[:, None] * th - sg * [.30, 0, 0] * np.linalg.norm(d, axis=1)[:, None] * th) @ s.R.T * s.S}
        co = np.tile(np.array(s.pal['coat']) * .75 + np.array(s.pal['dark']) * .25, (len(P), 1)); m = ss(.25, .7, ins)[:, None]; co = co * (1 - m) + np.array(inner) * (.55 + .45 * t[:, None]) * m; tp = .6 * ss(.80, .97, t)[:, None]; co = co * (1 - tp) + np.array(s.pal['dark']) * tp; w = s.head_w(P); w[:] = 0; w[:, B.base().idx['head']] = 1; m0 = s.graft(s.wld(P), w, K); s.ears_ = s.shell(m0, s.wld(P), Fs); s._widen(); sh = s.ears_; B.make_object(c, 'ears', sh.P, sh.F, sh.B, mat=s.pelt, attrs={'col': co}); tr = cKDTree(sh.P)
        rt = s.wld(R0); f = lambda Q, N: (sh.P - rt)[tr.query(Q)[1]]; tt = lambda Q: t[tr.query(Q)[1]]; ii = lambda Q: ins[tr.query(Q)[1]]; rim = lambda v: np.exp(-((v - .15) / .16) ** 2)
        s.fur('fur_ears', sh, dens, lambda Q: s.S * (.0042 + .0030 * tuft * rim(ii(Q)) + .0085 * tuft * ss(.55, .1, tt(Q)) * ss(.3, .7, ii(Q))) * (.75 + .25 * ss(.0, .15, tt(Q))), .0012 * s.S, f, lambda Q, N: co[tr.query(Q)[1]], lift=.30, clump=.08, vary=.2, soft=.9, seed=4); return s

    def antlers(s, spec, base=(.050, .014, .122), color=((.36, .20, .105), (.74, .57, .38)), right=None, rough=.75):
        """spec: dict for reindeer_head.antler(); beam and palm points are relative to `base`. right: another spec for an uneven pair"""
        c = s.c; Ps, Fs, U, n0 = [], [], [], 0; s.antler_spec = spec; s.antler_base = np.array(base)
        for sg in (1, -1):
            q = dict(spec if sg > 0 or right is None else right); q['beam'] = [np.array(p, float) + base for p in [(0, 0, -.012)] + list(q['beam'])]; P, F, z = H.antler(sg=sg, **q); Ps.append(P); Fs.append(F + n0); n0 += len(P); U.append(z)
        P = s.wld(np.concatenate(Ps)); W = np.zeros((len(P), len(B.base().order)), np.float32); W[:, B.base().idx['head']] = 1; s.antobj = B.make_object(c, 'antlers', P, np.concatenate(Fs), W=W, mat=horn('horn', *color, rough=rough), attrs={'up': np.concatenate(U)}); c.meta['top'] = float(P[:, 2].max()); c.meta['antler_width'] = float(np.ptp(P[:, 0])); return s

    def on_head(s, x, z=None, y=None, front=True):
        """the point of the head's skin seen from the front at (x, z), or from above at (x, y): point, normal"""
        HP = s.h.P[:s.h.bag0]; HN = s._hn = getattr(s, '_hn', None) if getattr(s, '_hn', None) is not None else B.normals(s.h.P, s.h.F)[:s.h.bag0]
        if z is not None: k = HN[:, 1] < -.1 if front else HN[:, 1] > .1; q, ax = (x, z), [0, 2]
        else: k = HN[:, 2] > .1; q, ax = (x, y), [0, 1]
        i = np.nonzero(k)[0]; j = i[np.argmin(((HP[i][:, ax] - q) ** 2).sum(1))]; return HP[j], HN[j]

    def over_head(s, path, off):
        """points lying on the head: (x, y) seen from above for all but the last, which is (x, z) seen from the front; off = height over the skin"""
        q = [s.on_head(x, y=v) for x, v in path[:-1]] + [s.on_head(path[-1][0], path[-1][1])]; return [p + n * o for (p, n), o in zip(q, off)]

    def clumps(s, name, curves, color, k=.005, fur=.0050, soft=.010, tip=None, density=100000, jaw=False):
        """thick rounded locks or brows on the head, softly furred: curves as in H.clumps, head space. They follow the skin's expressions within `soft`"""
        c = s.c; P, F, A, T = H.clumps(curves, k); F = F.tolist(); HP = s.h.P[:s.h.bag0]; col0 = np.array(color, float); n = len(curves[0][0]); u = np.tile(np.linspace(0, 1, 11), len(curves)); ta = cKDTree(A)
        near = cKDTree(HP); root = near.query(np.array([q[0][0] for q in curves]))[1]; lk = ta.query(P)[1] // 11; K = {}
        for key in c.K: K[key] = np.asarray(c.K[key][s.n0:s.n0 + len(s.h.P)])[root][lk] if soft else np.zeros((len(P), 3))      # each lock moves as a whole with its root
        W = np.zeros((len(P), len(B.base().order)), np.float32); W[:, B.base().idx['head']] = 1; jw = (s.h.w[:s.h.bag0][root][lk] if jaw else np.zeros(len(P)))[:, None]; W *= 1 - jw; W[:, B.base().idx['jaw']] = jw[:, 0]; m0 = s.graft(s.wld(P), W, K); s._widen(); sh = s.shell(m0, s.wld(P), F); t2 = np.array(tip if tip is not None else col0 * 1.25); cf = lambda Q, N: col0 + (t2 - col0) * (u[ta.query(s.loc(Q))[1]] ** 1.5)[:, None]
        B.make_object(c, name, sh.P, F, sh.B, mat=s.pelt, attrs={'col': cf(sh.P, None)})
        if fur: s.fur('fur_' + name, sh, density, fur * s.S, .0016 * s.S, lambda Q, N: (T[ta.query(s.loc(Q))[1]]) @ s.R.T, cf, lift=.30, curl=.22, clump=.15, vary=.25, soft=.85, seed=len(name))
        return s

    def brows(s, color=None, r=.0052, half=.0165, up=1.60, arch=.0045, tilt=.0, out=.10):
        """a soft short dash over each eye"""
        h = s.h; C = []
        for x, sg in (('L', 1), ('R', -1)):
            e = h.eye[x]; q = []
            for t in np.linspace(-1, 1, 5): p, n = s.on_head(e[0] + sg * (out * h.er + half * t), e[2] + up * h.er + arch * (1 - t * t) + tilt * t); q.append(p + n * r * .35)
            C.append((q, r, r * .62))
        return s.clumps('brows', C, color or tuple(v * .8 for v in s.pal['dark']), fur=.0040)

    def collar(s, g, mat, r=.150, z=.012, tilt=.16, w=.080, thick=.055, name='roll'):
        """a thick rolled collar on a garment, lying in a slightly tilted ring under the chin"""
        c = s.c; l = g.loops['neck'].resample(64); a0 = c.j('neck01'); a = np.arctan2(l.P[:, 1] - l.P[:, 1].mean(), l.P[:, 0]); l.P = np.stack([r * np.cos(a), .004 + r * np.sin(a), a0[2] + z + tilt * r * np.sin(a)], 1); l.N = np.stack([np.cos(a), np.sin(a), 0 * a + .25], 1); l.N /= np.linalg.norm(l.N, axis=1)[:, None]; b = B.base(); W = np.zeros((64, len(b.order))); W[:, b.idx['neck01']] = .6; W[:, b.idx['spine01']] = .4; l.W = W; return B.trim(c, name, l, w, thick, mat, 'tube')

    def hooves(s, size=1., color=(.022, .016, .013), fluff=.032, tuft=None):
        """two-toed hooves on the foot bones and a fluffy fetlock above; hoof caps on the fingers"""
        c = s.c; b = B.base(); hm = hoof_mat('hoof', color); k = c.scale * size * c.p['foot'] / 1.1; tuft = tuft or s.pal['sock']; Pf, Ff, Wf, Ph, Fh, Wh, nf, nh = [], [], [], [], [], [], 0, 0; ids = np.arange(NB)
        for x in 'LR':
            an, kn = c.j('foot.' + x), c.j('lowerleg01.' + x); w = c.bone_w('foot.' + x)[:NB]; q = c.P[:NB][w > .5]; fr = q[q[:, 1] < np.percentile(q[:, 1], 30)].mean(0) - an; ang = math.atan2(fr[0], -fr[1]) * .8; Rz = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1.]]); o = np.array([an[0], an[1], 0]); to = lambda L: (L * k) @ Rz.T + o; fro = lambda P: (P - o) @ Rz / k; za = an[2] / k
            def hoof(L):
                X = np.concatenate([np.abs(L[:, :1]), L[:, 1:]], 1); d = ell2(X, (.0360, -.046, .024), (.040, .072, .062), H.rot(0, 0, 5)); d = H.smin(d, H.cap(X, (.036, -.030, .045), (.032, -.012, .075), .034, .030), .02); d = np.maximum(d, -X[:, 2]); d = H.smax(d, X[:, 2] - .078 - .30 * (X[:, 1] + .05), .004); d = H.smax(d, -(X[:, 0] - .0028 - .06 * np.maximum(0, -X[:, 1] - .06)), .004); return d
            ell2 = H.ell; P, F = H.nets(hoof, (-.10, -.16, -.008), (.10, .09, .12), .0036); Ph.append(to(P)); Fh.append(F + nh); nh += len(P)
            a1 = fro(kn[None])[0]; up = a1 - np.array([0, 0, za]); up /= np.linalg.norm(up); top = np.array([0, 0, za]) + up * .10; rs = s.toy['leg'][1] * .97 / k
            pas = lambda L: H.smin(H.smin(H.cap(L, (0, .006, za * .80), top, max(.047, rs), rs), H.ell(L, (0, -.016, .070), (.066, .062, .034)), .03), H.ell(L, (0, .022, .058), (.046, .036, .040)), .03)
            P, F = H.nets(pas, (-.10, -.12, .01), (.10, .12, top[2] + .07), .006); P = to(P); Pf.append(P); Ff.append(F + nf); nf += len(P)
            i = b.idx; W = np.zeros((len(P), len(b.order)), np.float32); m = ss(an[2] - .01, an[2] + .05, P[:, 2]); W[:, i['foot.' + x]] = 1 - m; W[:, i['lowerleg02.' + x]] = m; Wf.append(W); W = np.zeros((len(Ph[-1]), len(b.order)), np.float32); W[:, i['foot.' + x]] = 1; Wh.append(W); c.gone |= (w > .3) & (c.P[:NB, 2] < an[2] + .02)
        P = np.concatenate(Pf); F = np.concatenate(Ff).tolist(); m0 = s.graft(P, np.concatenate(Wf), {}); s._widen(); sh = s.shell(m0, P, F); col = np.tile(np.array(tuft, float), (len(P), 1)); B.make_object(c, 'fetlocks', P, F, sh.B, mat=s.pelt, attrs={'col': col}); B.make_object(c, 'hooves', np.concatenate(Ph), np.concatenate(Fh), W=np.concatenate(Wh), mat=hm); az = c.j('foot.L')[2]
        s.fur('fur_fetlocks', sh, 42000, lambda Q: k * (.010 + (fluff - .010) * ss(az + .10, az - .01, Q[:, 2])), .0030, lambda Q, N: np.stack([N[:, 0] * .35, N[:, 1] * .35, np.full(len(Q), -1.)], 1), lambda Q, N: np.tile(np.array(tuft, float), (len(Q), 1)), lift=.12, seed=6); c._cut_body(); return s

    def tail(s, size=1., up=.55, over=.0, length=.028, z=.065):
        """a short scut with a pale underside, on the pelvis; over = how far it stands off (through trousers)"""
        c = s.c; k = c.scale * size; hz = c.j('upperleg01.L')[2] + z * c.scale; P = c.P[:NB]; y = P[(np.abs(P[:, 2] - hz) < .05) & (np.abs(P[:, 0]) < .09) & ~c.gone[:NB], 1].max() + over; o = np.array([0, y - .008, hz]); d = np.array([0, 1 - up * .5, up]); d /= np.linalg.norm(d); f = lambda L: H.smin(H.cap(L, (0, -.02, 0), d * .055, .024, .034), H.ell(L, d * .085, (.034, .034, .040)), .03)
        P, F = H.nets(f, (-.07, -.07, -.06), (.07, .16, .17), .006); P = P * k + o; W = np.zeros((len(P), len(B.base().order)), np.float32); W[:, B.base().idx['spine05']] = 1; m0 = s.graft(P, W, {}); s._widen(); sh = s.shell(m0, P, F.tolist()); pc, dc = np.array(s.pal['pale']), np.array(s.pal['dark']); cf = lambda Q, N: dc + (pc - dc) * ss(-.25, .35, N[:, 1] - N[:, 2] * .8)[:, None]; B.make_object(c, 'tail', P, F.tolist(), sh.B, mat=s.pelt, attrs={'col': cf(P, sh.normals())})
        s.fur('fur_tail', sh, 70000, length * k, .0026, lambda Q, N: np.tile(d + [0, .1, 0], (len(Q), 1)), cf, lift=.30, seed=7); return s


def detail(c, level):
    """how much fur: 0 the full coat (portraits, nearer than about 2.5 m), 1 a tenth of the hairs, 2 the furry skin with a few tufts on the outline. Works on built and loaded characters"""
    lv = {o['detail'] for o in c.extras if 'detail' in o}; level = min(level, max(lv, default=0))
    for o in c.extras:
        if 'detail' in o: m = o.modifiers['detail']; m.show_render = m.show_viewport = o['detail'] != level


def set_glow(c, v, light=1.):
    """Rudolph's nose at strength v (0..1, more is allowed); call after posing, once a frame"""
    for o in c.extras:
        if o.name.split('.')[0].endswith('_nose') and 'glow' in o: o['glow'] = float(v); o.update_tag()
        elif o.type == 'LIGHT': o.data.energy = float(light * .45 * max(0., v) ** 1.3)


# ---------------------------------------------------------------- clothes and trinkets

def cv(P): return np.array(P, float)


class trunk:
    """the body part of a garment without its sleeves, for skirt(over=)"""
    def __init__(s, c, g): w = np.asarray(g.B @ (c.bone_w('upperarm01.L') + c.bone_w('upperarm01.R'))).ravel(); s.P = g.P[w < .2]


def scarf(s, mat, thick=.021, width=.036, turns=1.55, drop=(.30, .22), side=1, back=False, tilt=.024, fringe=None, r=1.0, z=.0, over=None, low=.0):
    """a knitted scarf wound round the neck, with two ends hanging in front (or thrown over the shoulder)"""
    c = s.c; b = B.base(); a0 = c.j('neck01') + [0, .004, z]; a0[0] = 0; X = np.concatenate([g.P for g in over or []] + [c.P[:NB][~c.gone]]); m = 84; T = np.linspace(0, 1, m); an = -math.pi / 2 + side * (T * turns * 2 * math.pi + .35); q = X[np.abs(X[:, 2] - a0[2] + .3 * width) < .02] - a0; q = q[np.abs(q[:, 0]) < .2]; Rr = np.array([(q[:, :2] @ np.array([math.cos(t), math.sin(t)])).max() for t in an]); Rr = np.clip(np.convolve(np.pad(Rr, 6, mode='edge'), np.ones(13) / 13, 'valid'), .08, .150) * r
    lay = .55 * thick + thick * 1.1 * np.minimum(1, T * turns); rad = Rr + lay; C = np.stack([a0[0] + rad * np.cos(an), a0[1] + rad * np.sin(an), a0[2] + tilt * np.sin(an) * 1.6 + .030 * (T - .5) + .006 * np.sin(an * 2.3) + .004 * np.sin(an * 5.1)], 1); Nn = np.stack([np.cos(an), np.sin(an), np.full(m, .25)], 1); Ps, Fs, Us, n0 = [], [], [], 0; Bc = []
    tr = cKDTree(c.P[:NB]); pr = [(math.cos(a) * thick * .55 * (1 + .12 * math.cos(2 * a)), math.sin(a) * width) for a in np.linspace(0, 2 * math.pi, 14, endpoint=False)]
    def sweep(C, Nn, taper0=0, closed=False, w=1., k_=1.):
        nonlocal n0
        T_ = np.gradient(C, axis=0); T_ /= np.linalg.norm(T_, axis=1)[:, None]; N = Nn - T_ * (Nn * T_).sum(1)[:, None]; N /= np.linalg.norm(N, axis=1)[:, None]; bb = np.cross(T_, N); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; k = len(pr); n = len(C); P = np.stack([C + N * x * k_ + bb * y * w for x, y in pr], 1).reshape(-1, 3); F = [[i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j] for i in range(n - 1) for j in range(k)]; vol = np.einsum('ij,ij->', B.normals(P, F), P - np.repeat(C, k, 0)); wv = np.r_[0, np.cumsum(np.linalg.norm(np.roll(np.array(pr), -1, 0) - np.array(pr), axis=1))]; uv = []
        for i in range(n - 1):
            for j in range(k): g = [(wv[j], L[i]), (wv[j + 1], L[i]), (wv[j + 1], L[i + 1]), (wv[j], L[i + 1])]; uv += g if vol > 0 else g[::-1]
        F = F if vol > 0 else [f[::-1] for f in F]; caps = [list(range(k))[::-1] if vol > 0 else list(range(k)), list(range((n - 1) * k, n * k)) if vol > 0 else list(range((n - 1) * k, n * k))[::-1]]; F += caps; uv += [(0, 0)] * (2 * k); Ps.append(P); Fs.extend([[v + n0 for v in f] for f in F]); Us.extend(uv); n0 += len(P); return P
    sweep(C, Nn)
    G = over or []; GX = np.concatenate([g.P for g in G] + [c.P[:NB]]); GN = np.concatenate([g.normals() for g in G] + [c.N[:NB]]); gt = cKDTree(GX)
    for e, (dl, sx) in enumerate(zip(drop, (.030, -.012))):
        if dl <= 0: continue
        sgn = 1 if back else -1; x0 = side * sx * c.scale + (side * .055 if back else 0); n = 26; t = np.linspace(0, 1, n); y0 = a0[1] + sgn * (np.median(Rr) + thick * .9); st = np.array([x0, y0, a0[2] - .004]); D = []; p = st.copy(); D.append(p.copy())
        for i in range(1, n):
            p = p + np.array([side * .10 * (1 if e == 0 else -.4), 0, -1.]) * dl / (n - 1); cand = GX[(np.abs(GX[:, 0] - p[0]) < .03) & (np.abs(GX[:, 2] - p[2]) < .025) & (np.sign(GX[:, 1] - a0[1]) * sgn > -.5)]
            if len(cand): yy = cand[:, 1].max() if back else cand[:, 1].min(); tgt = yy + sgn * thick * (.75 + .9 * (e == 1)); p[1] = p[1] + np.clip(tgt - p[1], -.012, .012) if i > 2 else p[1]
            D.append(p.copy())
        D = np.array(D); 
        for _ in range(3): D[1:-1] = .5 * D[1:-1] + .25 * (D[2:] + D[:-2])
        Nn2 = np.tile([side * .18 * (1 if e == 0 else -1), sgn, .15], (n, 1)); sweep(D, Nn2, w=.96, k_=.62)
        # fringe
        rng = np.random.RandomState(e); end, bx = D[-1], np.array([1., 0, 0])
        for q_ in np.linspace(-.8, .8, 8): u = np.linspace(0, 1, 5)[:, None]; Cx = end + bx * q_ * width * .96 + np.array([rng.randn() * .006 + q_ * .006, sgn * -.002, -.038]) * u; k = 6; P = np.stack([Cx + .0032 * (1 - .3 * u) * (math.cos(a) * bx + math.sin(a) * np.array([0, 1., 0])) for a in np.linspace(0, 2 * math.pi, k, endpoint=False)], 1).reshape(-1, 3); F = [[i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j] for i in range(4) for j in range(k)] + [list(range(4 * k, 5 * k))]; F = H.fix_out(P, F); Ps.append(P); Fs.extend([[v + n0 for v in f] for f in F]); Us.extend([(0, .3)] * sum(map(len, F))); n0 += len(P)
    P = np.concatenate(Ps); W = np.asarray(B.nearest_B(c, P, 8, only=np.r_[c.D.torso_mask(c.W)[:NB] + c.bone_w('neck01')[:NB] > .5, np.zeros(len(c.P) - NB, bool)]) @ c.W); W[:, [b.idx['breast.L'], b.idx['breast.R']]] *= 0; up = ss(a0[2] - .05, a0[2] + .0, P[:, 2]); nk = np.zeros_like(W); nk[:, b.idx['neck01']] = .75; nk[:, b.idx['spine01']] = .25; W = W * (1 - up)[:, None] + nk * up[:, None]; W /= W.sum(1, keepdims=True); return B.make_object(c, 'scarf', P, Fs, W=W, mat=mat, uv=np.array(Us))


def bell_mesh(o, r, up=(0, 0, 1)):
    """a jingle bell: a sphere with a rolled waist, a slot with two round ends, and a loop on top"""
    o, up = cv(o), cv(up) / np.linalg.norm(up); e = np.cross(up, [.2, -.9, .3]); e /= np.linalg.norm(e); f = np.cross(up, e)
    def d(L): q = np.linalg.norm(L, axis=1) - 1; q = H.smin(q, np.maximum(np.hypot(np.hypot(L[:, 0], L[:, 1]) - 1.0, L[:, 2]) - .10, -9), .08); sl = np.maximum(np.minimum(np.abs(L[:, 0]) - .09, np.linalg.norm(np.stack([L[:, 0], np.abs(L[:, 1]) - .62, L[:, 2] + .72], 1), axis=1) - .20), L[:, 2] + .12); q = np.maximum(q, -np.maximum(sl, .80 - np.linalg.norm(L, axis=1))); lp = np.hypot(np.hypot(L[:, 0], L[:, 2] - 1.12) - .2, L[:, 1]) - .075; return np.minimum(q, lp)
    P, F = H.nets(d, (-1.2, -1.2, -1.15), (1.2, 1.2, 1.45), .10); return o + r * (P[:, :1] * e + P[:, 1:2] * f + P[:, 2:] * up), F.tolist()


def gold(name='gold', c=(.80, .47, .11)): return B.simple(name, c, .24, metal=1.)


def bells(s, name, pts, r=.013, bone=None, mat=None, ups=None):
    c = s.c; Ps, Fs, n0, k0 = [], [], 0, []
    for i, p in enumerate(pts): P, F = bell_mesh(p, r if np.isscalar(r) else r[i], (0, 0, 1) if ups is None else ups[i]); Ps.append(P); Fs += [[v + n0 for v in f] for f in F]; n0 += len(P); k0 += [i] * len(P)
    P = np.concatenate(Ps); b = B.base()
    if bone: W = np.eye(len(b.order), dtype=np.float32)[np.full(len(P), b.idx[bone])]
    else: W = np.asarray(B.nearest_B(c, cv(pts), 4) @ c.W)[np.array(k0)]
    return B.make_object(c, name, P, Fs, W=W, mat=mat or gold())


def put(s, name, P, F, bone, mat, uv=None): b = B.base(); return B.make_object(s.c, name, np.asarray(P), F, W=np.eye(len(b.order), dtype=np.float32)[np.full(len(P), b.idx[bone])], mat=mat, uv=uv)


def tube(C, r, m=10, closed=False):
    """a round tube along points C (r a number or one per point)"""
    C = cv(C); n = len(C); T = np.gradient(C, axis=0) if not closed else np.roll(C, -1, 0) - np.roll(C, 1, 0); T /= np.linalg.norm(T, axis=1)[:, None]; N = [np.cross(T[0], [.3, .2, .9])]
    for i in range(1, n): v = N[-1] - T[i] * (N[-1] @ T[i]); N.append(v / np.linalg.norm(v))
    N[0] = N[0] / np.linalg.norm(N[0]); N = np.array(N); Bn = np.cross(T, N); a = np.linspace(0, 2 * math.pi, m, endpoint=False); r = np.broadcast_to(r, (n,)); P = np.stack([C + r[:, None] * (math.cos(q) * N + math.sin(q) * Bn) for q in a], 1).reshape(-1, 3); F = [[i * m + j, i * m + (j + 1) % m, ((i + 1) % n) * m + (j + 1) % m, ((i + 1) % n) * m + j] for i in range(n if closed else n - 1) for j in range(m)]
    if not closed: F += [list(range(m))[::-1], list(range((n - 1) * m, n * m))]
    return P, H.fix_out(P, F)


def ribs(s, g, mat, names=None, w=.018, thick=.006):
    """ribbed cuffs, hem and collar for a knitted garment"""
    for l in names or g.loops: B.trim(s.c, f'rib_{l}', g.loops[l], w, thick, mat, 'band', along=w * .6)


def buttons(s, g, xs, zs, r, mat, name='buttons'):
    """flat buttons on the front of a garment at (x, z)"""
    Ps, Fs, n0, pts = [], [], 0, []; N = g.normals(); fr = np.nonzero(N[:, 1] < -.2)[0]
    for x in xs:
        for z in zs: i = fr[np.argmin(np.hypot(g.P[fr, 0] - x, g.P[fr, 2] - z))]; pts.append((g.P[i], N[i]))
    for p, n in pts:
        e = np.cross(n, [0, 0, 1.]); e /= np.linalg.norm(e); f = np.cross(n, e); a = np.linspace(0, 2 * math.pi, 18, endpoint=False); P = np.concatenate([p + n * h * r + r * q * (np.cos(a)[:, None] * e + np.sin(a)[:, None] * f) for q, h in ((1, -.2), (1, .25), (.88, .42), (.72, .30), (.0, .26))]); F = [[i * 18 + j, i * 18 + (j + 1) % 18, (i + 1) * 18 + (j + 1) % 18, (i + 1) * 18 + j] for i in range(4) for j in range(18)]; Ps.append(P); Fs += [[v + n0 for v in f_] for f_ in H.fix_out(P, F)]; n0 += len(P)
    P = np.concatenate(Ps); W = np.repeat(np.asarray(B.nearest_B(s.c, cv([p for p, _ in pts]), 4) @ s.c.W), 90, 0); return B.make_object(s.c, name, P, Fs, W=W, mat=mat)


def bowtie(s, mat, size=.05, z=.0, y=None):
    c = s.c; a = c.j('neck01'); o = np.array([0, y if y is not None else s.head.P[np.abs(s.head.P[:, 2] - a[2] - z) < .012][:, 1].min() - .016, a[2] + z]); f = lambda L: H.smin(np.minimum(H.ell(np.c_[np.abs(L[:, 0]), L[:, 1:]], (.62, .02, 0), (.46, .16, .36 )), H.ell(np.c_[np.abs(L[:, 0]), L[:, 1:]], (.80, .02, 0), (.24, .15, .50))), H.ell(L, (0, -.05, 0), (.17, .17, .20)), .10) + .02 * np.sin(np.abs(L[:, 2]) * 22) * (np.abs(L[:, 0]) > .15)
    P, F = H.nets(f, (-1.15, -.4, -.6), (1.15, .4, .6), .035); return put(s, 'bowtie', P * size + o, F.tolist(), 'neck01', mat)


# ---------------------------------------------------------------- the cast

RED, CREAM, GREEN = (.42, .022, .022), (.74, .64, .47), (.018, .13, .060)


def rudolph(name='rudolph'):
    """lead guitar: small, round and cheeky. A glowing red button of a nose, a curl on the forehead, fairy lights in one antler, waistcoat and scarf"""
    s = Deer(name, dict(height=1.46), head_size=2.3, nose=dict(color=(.55, .012, .012), w=.0205, h=.0190, d=.0185), eyes=dict(iris=(.045, .075, .012), iris2=(.52, .56, .08), pupil=.52), pal=dict(spots=.8), teeth=dict(n=2, size=1.15), glow=True)
    c = s.c; hz = c.j('upperleg01.L')[2]; s.ears(length=.112, width=.040, up=.26, droop=.30, right=dict(up=.10, droop=.55))
    L = dict(beam=[(.016, .004, .026), (.038, .004, .060), (.040, -.004, .104)], tines=[(.36, [(.026, -.002, .008), (.042, -.004, .032)], .0095, .0085), (.60, [(-.016, -.010, .016), (-.022, -.014, .036)], .0090, .0080)], r0=.0135, r1=.0092, k=.008); Rr = dict(beam=[(.016, .004, .024), (.036, .004, .056), (.040, .0, .084)], tines=[(.42, [(.024, -.002, .008), (.038, -.004, .028)], .0095, .0085)], r0=.0135, r1=.0095, k=.008); s.antlers(L, right=Rr)
    s.head_fur(); s.brows(tilt=.002)
    q0 = s.on_head(.0, y=-.036)[0]; f = lambda *p: [q0 + np.array(v) for v in p]
    s.clumps('quiff', [(f((-.012, .012, -.014), (-.014, .004, .014), (-.002, -.016, .036), (.024, -.032, .040), (.044, -.034, .026)), .0220, .0035, 1.), (f((-.016, .014, -.014), (-.030, .006, .006), (-.040, -.010, .018), (-.042, -.026, .016)), .0170, .0035, 1.), (f((.008, .018, -.014), (.022, .014, .008), (.042, .004, .018), (.058, -.002, .008)), .0170, .0035, 1.)], (.24, .098, .038), k=.007, tip=(.42, .20, .080), fur=.0052)
    vest = B.garment(c, 'waistcoat', [('shoulder', -.010), ('hem', .035), ('neck', -.012)], .014, B.cloth('denim', (.020, .105, .150), 'felt'), loosen=8, folds=.0, hem=.007, extra_field=lambda P: np.where(P[:, 1] < .0, np.abs(P[:, 0]) - .040 - .05 * ss(hz + .22, hz + .40, P[:, 2]) - .05 * ss(hz + .16, hz + .03, P[:, 2]), .5))
    buttons(s, vest, (-.066, .066), (hz + .14, hz + .21), .0135, B.simple('brass', (.72, .42, .10), .3, metal=1.))
    s.hooves(size=1.0); s.tail(over=.012, size=1.15, up=.8); c.hide_covered(vest); s.body_fur([vest], hide=[s.tips])
    scarf(s, B.cloth('scarf', (.66, .30, .030), 'rib', color2=(.80, .68, .46), stripes=.036, scale=1.6), thick=.040, width=.050, side=-1, drop=(.25, .18), over=[vest], z=-.012, r=1.06)
    fairy(s, L); return s


def fairy(s, L, t0=.20):
    """a string of tiny lights round the left antler"""
    from scipy.interpolate import CubicSpline
    bm = cv([(0, 0, -.012)] + L['beam']) + s.antler_base; q = CubicSpline(np.linspace(0, 1, len(bm)), bm); t = np.linspace(t0, .96, 90); C = q(t); T_ = q(t, 1); T_ /= np.linalg.norm(T_, axis=1)[:, None]; e = np.cross(T_, [0, 1., 0]); e /= np.linalg.norm(e, axis=1)[:, None]; f = np.cross(T_, e); a = t * 6.283 * 3.1; rr = L['r0'] + (L['r1'] - L['r0']) * t + .0022; W = C + rr[:, None] * (np.cos(a)[:, None] * e + np.sin(a)[:, None] * f); P, F = tube(s.wld(W), .0021, 6); put(s, 'fairywire', P, F, 'head', B.simple('wire', (.02, .06, .03), .5))
    for n, col in enumerate(((1., .34, .03), (.05, .75, .20), (.08, .28, 1.))):
        Ps, Fs, n0 = [], [], 0
        for i in range(5 + n * 9, 90, 27): o = s.wld([W[i]])[0]; d = s.wld([W[i] + (W[i] - C[i])])[0] - o; d /= np.linalg.norm(d); P, F = H.nets(lambda L: H.ell(L, (0, 0, 0), (.70, .70, 1.)), (-1.1,) * 3, (1.1,) * 3, .20); e1 = np.cross(d, [.1, .3, .9]); e1 /= np.linalg.norm(e1); P = o + d * .010 + .0135 * (P[:, :1] * e1 + P[:, 1:2] * np.cross(d, e1) + P[:, 2:] * d); Ps.append(P); Fs += [[v + n0 for v in f_] for f_ in F.tolist()]; n0 += len(P)
        put(s, f'fairylight{n}', np.concatenate(Ps), Fs, 'head', B.simple(f'light{n}', col, .3, emit=1.1))


def spectacles(s, r=1.09, wire=.0024, mat=None):
    """big round glasses standing before the eyes; r in eye radii"""
    h, er = s.h, s.h.er; mat = mat or gold('rim', (.62, .40, .14)); a = np.linspace(0, 2 * math.pi, 48, endpoint=False); Ps, Fs, G, n0 = [], [], [], 0
    def add(C, rr, closed=False):
        nonlocal n0
        P, F = tube(s.wld(cv(C)), rr * s.S, 8, closed); Ps.append(P); Fs.extend([[v + n0 for v in f] for f in F]); n0 += len(P)
    def clear(C, off):                                # never closer to the head than `off`
        for _ in range(4): d = h.sdf(C); g = np.stack([h.sdf(C + 1e-3 * np.eye(3)[k]) - d for k in range(3)], 1) / 1e-3; C = C + g * np.maximum(0, off - d)[:, None]
        return C
    in_ = []
    for x, sg in (('L', 1), ('R', -1)):
        o = h.eye[x] + [sg * .004, 0, 0]; f = np.array([sg * math.sin(math.radians(5)), -math.cos(math.radians(5)), -.08]); f /= np.linalg.norm(f); e = np.cross(f, [0, 0, 1.]); e /= np.linalg.norm(e); u = np.cross(e, f); u *= np.sign(u[2]); c = o + f * er * 1.66 + [0, 0, .30 * er]; C = c + r * er * (np.cos(a)[:, None] * e + np.sin(a)[:, None] * u); add(C, wire, True); G.append(c + r * er * .98 * (np.cos(a)[:, None] * e + np.sin(a)[:, None] * u)); q = np.argsort(-sg * C[:, 0]); in_.append(C[np.argmin(np.abs(C[:, 0]) + .3 * np.abs(C[:, 2] - c[2] - .3 * er))])
        t = np.linspace(0, 1, 18)[:, None]; p0 = C[np.argmax(sg * C[:, 0])]; p1 = np.array([sg * .112, .012, .050]); add(clear(p0 * (1 - t) + p1 * t + np.array([sg * .012, 0, 0]) * np.sin(np.pi * t), .0045 * ss(0, .3, t[:, 0])), wire)
    t = np.linspace(0, 1, 12)[:, None]; add(clear(in_[0] * (1 - t) + in_[1] * t + np.array([0, 0, .008]) * np.sin(np.pi * t), .004), wire); put(s, 'spectacles', np.concatenate(Ps), Fs, 'head', mat)
    m, nt, p = B._mat('lens'); B.G(nt).set(p, Base_Color=(1., 1., 1.), Roughness=.04, Alpha=.025, Specular_IOR_Level=.3); m.surface_render_method = 'BLENDED'; put(s, 'lenses', s.wld(np.concatenate(G)), [list(range(48)), list(range(48, 96))], 'head', m)


def beanie(s, mat, rib, pom, z=.088, slope=.30, thick=.010):
    """a knitted cap between the antlers with a bobble. Give head_fur(bare=cap_mask(z, slope))"""
    c = s.c; g = s.head.copy(); g.F = [list(f) for f in s.headskin]; L = s.loc(g.P); g.clip(L[:, 2] - z - slope * -(L[:, 1] + .02)); P0 = s.loc(g.P); g.mark[:] = 0; B.drape(g, thick * s.S, 10); L = s.loc(g.P); top = ss(z + .02, .16, L[:, 2]); g.P = g.P + (np.array([0, .012, .030]) * top[:, None]) @ s.R.T * s.S; g.uv = B.cyl_uv(c, g); g.name = 'cap'; B.make_object(c, 'cap', g.P, g.F, g.B, mat=mat, uv=g.uv)
    l = max(g.boundary(), key=len); lo = B.Loop(g.P[l], g.normals()[l], g.B[l]); B.trim(c, 'cap_rib', lo, .017 * s.S, .008 * s.S, rib, 'tube', along=.004 * s.S); o = s.wld([[0, .020, .186 + thick]])[0]; P, F = H.nets(lambda X: np.linalg.norm(X, axis=1) - .024, (-.04,) * 3, (.04,) * 3, .006); W = np.zeros((len(P), len(B.base().order))); W[:, B.base().idx['head']] = 1; m0 = s.graft(P * s.S + o, W, {}); s._widen(); sh = s.shell(m0, P * s.S + o, F.tolist()); B.make_object(c, 'pom', sh.P, sh.F, sh.B, mat=B.simple('pomcore', pom, .9)); s.fur('fur_pom', sh, 160000, .020 * s.S, .0020, lambda Q, N: N * .2 + [0, 0, .02], lambda Q, N: np.tile(cv(pom), (len(Q), 1)), lift=.9, curl=.5, clump=.1)


def cap_mask(z=.088, slope=.30): return lambda L: ss(-.004, .004, L[:, 2] - z - slope * -(L[:, 1] + .02))


def goggles(s, strap, frame, glass, z=.094):
    """aviator goggles pushed up on the forehead"""
    c = s.c; n = s.R @ np.array([0, -.16, 1.]); n /= np.linalg.norm(n); sh = s.head.copy(); sh.F = [list(f) for f in s.headskin]; o = s.wld([[0, -.05, z]])[0]; lo = B.ring(c, sh, plane=(o, n)); lo.N = lo.P - lo.P.mean(0); lo.N -= n * (lo.N @ n)[:, None]; lo.N /= np.linalg.norm(lo.N, axis=1)[:, None]; B.trim(c, 'strap', lo, .011 * s.S, .004 * s.S, strap, 'band', lift=.002 * s.S)
    T_, Ps, Fs, G, GF, n0, g0 = cKDTree(s.h.P[:s.h.bag0]), [], [], [], [], 0, 0; HN = B.normals(s.h.P, s.h.F)
    for sg in (1, -1):
        p, nn = s.on_head(sg * .036, z + .002); p = p - nn * .005; nn = nn + np.array([0, -.25, 0]); nn /= np.linalg.norm(nn); e = np.cross([0, 0, 1.], nn); e /= np.linalg.norm(e); f = np.cross(nn, e); a = np.linspace(0, 2 * math.pi, 32, endpoint=False); sup = lambda r: r * np.stack([np.cos(a) * 1.18, np.sin(a) * .92], 1)
        pr = [(.026, -.012), (.0285, .004), (.0285, .013), (.0265, .0165), (.0235, .0165), (.0225, .012)]; P = np.concatenate([p + sup(r) @ np.stack([e, f]) + nn * h for r, h in pr]); F = [[i * 32 + j_, i * 32 + (j_ + 1) % 32, (i + 1) * 32 + (j_ + 1) % 32, (i + 1) * 32 + j_] for i in range(5) for j_ in range(32)]; N = B.normals(P, F)
        if N[40] @ (P[40] - p) < 0: F = [q[::-1] for q in F]
        Ps.append(P); Fs += [[v + n0 for v in q] for q in F]; n0 += len(P); q = [(.0228, .0125), (.017, .0165), (.009, .0185), (.0, .019)]; P = np.concatenate([p + sup(r) @ np.stack([e, f]) + nn * h for r, h in q]); F = [[i * 32 + j_, i * 32 + (j_ + 1) % 32, (i + 1) * 32 + (j_ + 1) % 32, (i + 1) * 32 + j_] for i in range(3) for j_ in range(32)]; G.append(P); F = F if B.normals(P, F)[70] @ nn > 0 else [q_[::-1] for q_ in F]; GF += [[v + g0 for v in q_] for q_ in F]; g0 += len(P)
    put(s, 'goggles', s.wld(np.concatenate(Ps)), Fs, 'head', frame); put(s, 'goggle_glass', s.wld(np.concatenate(G)), GF, 'head', glass)


def holly(s, at, size=.020, berries=3, seed=0):
    """a sprig of holly on the head (head space)"""
    rng = np.random.RandomState(seed); Ps, Fs, n0 = [], [], 0; a = np.linspace(0, 1, 13)
    for k in range(4):
        th = k * 1.57 + .5; d = np.array([math.cos(th), -.35, math.sin(th)]); d /= np.linalg.norm(d); w = np.cross(d, [0, -1., .1]); w /= np.linalg.norm(w); nn = np.cross(w, d); nn *= -np.sign(nn[1]) or 1; hw = .38 * np.sin(np.pi * a) ** .7 * (1 + .35 * np.cos(a * 2 * np.pi * 3.5)); P = []
        for q in (-1, -.5, 0, .5, 1): P.append(cv(at) + size * (a[:, None] * 1.9 * d + (q * hw)[:, None] * w + (.16 * q * q + .25 * np.sin(a * 3) + .05)[:, None] * nn))
        P = np.concatenate(P); F = [[i * 13 + j, i * 13 + j + 1, (i + 1) * 13 + j + 1, (i + 1) * 13 + j] for i in range(4) for j in range(12)]; Ps.append(P); Fs += [[v + n0 for v in f] for f in F]; n0 += len(P)
    put(s, 'holly', s.wld(np.concatenate(Ps)), Fs, 'head', B.simple('hollyleaf', (.012, .10, .025), .28, coat=.5)); Ps, Fs, n0 = [], [], 0
    for k in range(berries): P, F = H.nets(lambda X: np.linalg.norm(X, axis=1) - 1, (-1.4,) * 3, (1.4,) * 3, .3); P = P * size * .30 + at + size * np.array([.36 * math.cos(k * 2.1), -.35, .36 * math.sin(k * 2.1)]); Ps.append(P); Fs += [[v + n0 for v in f] for f in F.tolist()]; n0 += len(P)
    put(s, 'berries', s.wld(np.concatenate(Ps)), Fs, 'head', B.simple('berry', (.55, .012, .012), .2, coat=.8))


def grid(xs, ys, z, seed=0, j=.004): rng = np.random.RandomState(seed); q = np.array([(x, y, z) for x in xs for y in ys]); return q + rng.randn(*q.shape) * j


def blitzen(name='blitzen'):
    """drums: big, gentle and a little sleepy, cocoa-dark, in a snowflake jumper; mitten antlers and long soft ears"""
    s = Deer(name, dict(height=1.58, hand=1.56, arm_len=1.09, leg_len=.37), toy=dict(unit=1.02, belly=(.285, .265, .235), chest=(.175, .160, .230), arm=(.076, .064), leg=(.105, .084)), head_size=2.50, neck_r=(.056, .125),
             head=dict(cran_w=1.03, cran_h=.97, cheeks=1.05, cheek_low=.3, muz_w=.056, muz_h=.037, muz_out=.040, eye_r=.0375, eye_x=.0600, lid=37., lid_low=-42., lid_tilt=-5., smile=1.1, mouth=.043, fluff=1.05),
             eyes=dict(iris=(.055, .022, .008), iris2=(.62, .27, .05), pupil=.58), nose=dict(color=(.030, .018, .017), w=.0245, h=.0165, d=.018, tri=.22), teeth=dict(n=2, size=.95),
             pal=dict(coat=(.150, .082, .052), dark=(.062, .034, .025), pale=(.70, .56, .43), ring=.55, blaze=.0, stripe=.7, blush=.45, sock=(.085, .046, .032)))
    c = s.c; hz = c.j('upperleg01.L')[2]; s.ears(length=.126, width=.037, up=.02, droop=.60, tuft=1.3)
    s.antlers(dict(beam=[(.022, .006, .016), (.048, .006, .042), (.060, .002, .074)], tines=[(.20, [(-.004, -.026, .012), (-.008, -.036, .030)], .0110, .0095), (.62, [(.024, .0, .010), (.038, .0, .030)], .0110, .0095), (.80, [(-.018, -.002, .016), (-.024, -.004, .034)], .0110, .0095)], r0=.0165, r1=.0115, k=.012, palm=[(.72, (.0, .0, .0), (.026, .0105, .026), (0, 25, 0))]), color=((.24, .135, .080), (.66, .50, .34)), base=(.050, .014, .120))
    s.head_fur(cheek=.0130, face=.0046, top=.0065); s.brows(r=.0062, half=.0170, tilt=-.0045, arch=.0050, up=1.62, color=(.050, .028, .021))
    s.clumps('fringe', [(s.over_head(p, o), r, .0035, 1.) for p, o, r in ((((.006, .010), (.004, -.030), (-.006, -.060), (-.018, .098)), (-.004, .013, .013, .006), .0165), (((.014, .014), (.026, -.022), (.034, -.050), (.040, .096)), (-.004, .012, .012, .006), .0150), (((-.010, .016), (-.026, -.018), (-.040, -.040), (-.052, .096)), (-.004, .012, .012, .006), .0145))], (.085, .046, .032), k=.006, tip=(.19, .105, .066), fur=.0052)
    z0 = hz - .02; pic = [' a   a ', '  a a  ', 'aa a aa', '  aaa  ', 'aa a aa', '  a a  ', ' a   a ', '       ']; pic = [r_ + ' ' for r_ in pic]; band = ['b b ', ' b b']; m = fairisle('flakes', (.46, .030, .032), [(z0 + .035, band), (z0 + .115, pic), (z0 + .235, band), (z0 + .315, pic), (z0 + .435, band), (.10, band), (.18, pic), (.30, band), dict(a=(.82, .74, .60), b=(.82, .74, .60))], scale=1.9)
    sw = B.garment(c, 'jumper', [('wrist', -.045), ('hem', .010), ('neck', .010)], .018, m, loosen=9, folds=.0022, hem=.008); rib = B.cloth('rib', (.82, .72, .56), 'rib', scale=1.8); ribs(s, sw, rib, w=.030, thick=.013)
    s.collar(sw, rib); s.hooves(size=1.10); s.tail(over=.020, size=1.25, up=.8); c.hide_covered(sw); s.body_fur([sw], hide=[s.tips]); return s


# The seven others: one table for build, face, ears, antlers and coat (everybody's outline is different), and a costume of their own each, after the first drafts' (build/xmas-anim/before/chars-draft1)
def tines(*k, beam=((.016, .004, .026), (.038, .004, .060), (.040, -.004, .100)), r0=.0140, r1=.0095, **w): return dict(beam=list(beam), tines=list(k), r0=r0, r1=r1, **{'k': .009, **w})


OUT_, IN_, FRONT = (.40, [(.026, -.002, .008), (.042, -.004, .032)], .0098, .0085), (.62, [(-.016, -.010, .016), (-.022, -.014, .036)], .0092, .0082), (.18, [(-.004, -.026, .012), (-.008, -.036, .032)], .0100, .0088)
HEART = [' aa aa  ', 'aaaaaaa ', 'aaaaaaa ', ' aaaaa  ', '  aaa   ', '   a    ']; FIR = ['   a    ', '  aaa   ', '  aaa   ', ' aaaaa  ', ' aaaaa  ', 'aaaaaaa ', '   b    ', '        ']; CHECK = ['b b ', ' b b']; BARS = ['a'] * 5
FAMILY = dict(
    dancer=dict(height=1.50, size=2.24, prop=dict(shoulder_w=.70), toy=dict(belly=(.175, .165, .185), chest=(.118, .110, .195), arm=(.056, .044), leg=(.080, .062)), pal=dict(coat=(.40, .355, .33), dark=(.17, .14, .145), pale=(.86, .81, .77), stripe=.3, blush=.65), eyes=dict(iris=(.075, .050, .15), iris2=(.52, .40, .74)), lash=.0085,
                nose=dict(color=(.13, .050, .060), w=.0175, h=.0135, d=.0160, tri=.25), head=dict(cran_w=.94, cran_h=1.03, cheeks=.95, muz_w=.044, muz_h=.034, muz_out=.043, eye_r=.0405, eye_x=.0570, lid=47., lid_tilt=9., mouth=.036),
                ears=dict(length=.128, width=.030, up=.12, droop=.42), antlers=tines((.22, [(-.002, -.022, .012), (-.004, -.030, .030)], .0085, .0072), beam=((.026, .004, .030), (.050, .004, .074), (.034, .0, .118), (.018, -.002, .140)), r0=.0125, r1=.0072),
                brow=dict(r=.0042, half=.0140, arch=.0065, up=1.66), hair='sweep'),
    cupid=dict(height=1.45, size=2.42, prop=dict(shoulder_w=.72, leg_len=.35), toy=dict(belly=(.232, .222, .205), chest=(.135, .128, .195)), pal=dict(coat=(.54, .285, .095), dark=(.24, .105, .035), pale=(.90, .75, .53), spots=.9, stripe=.25, blush=.75), eyes=dict(iris=(.060, .026, .010), iris2=(.58, .30, .08), pupil=.58), lash=0.,
               nose=dict(color=(.20, .050, .044), w=.0165, h=.0140, d=.0155), head=dict(cran_w=1.05, cran_h=1.02, cheeks=1.10, cheek_low=.2, muz_w=.046, muz_h=.033, muz_out=.035, eye_r=.0425, eye_x=.0620, eye_z=-.008, lid=54., lid_tilt=0., smile=1.15, mouth=.037),
               ears=dict(length=.128, width=.045, up=-.04, droop=.50), antlers=dict(beam=[(.006, .002, .022), (.010, .0, .042)], tines=[], r0=.0175, r1=.0155, k=.01), brow=dict(r=.0050, half=.0125, arch=.0060, up=1.62), hair='curl'),
    prancer=dict(height=1.60, size=2.36, prop=dict(leg_len=.42, shoulder_w=.80), toy=dict(belly=(.190, .180, .195), chest=(.150, .135, .215), arm=(.062, .048), leg=(.084, .064)), pal=dict(coat=(.130, .064, .036), dark=(.052, .027, .018), pale=(.82, .75, .63), blaze=1., ring=.45), eyes=dict(iris=(.060, .035, .010), iris2=(.60, .40, .11)), lash=0.,
                 nose=dict(color=(.024, .015, .016), w=.0225, h=.0165, d=.0185, tri=.22), head=dict(cran_w=.95, cran_h=1.05, cheeks=.94, muz_w=.049, muz_h=.037, muz_out=.049, eye_r=.0375, eye_x=.0575, lid=39., lid_tilt=8., smile=.9),
                 ears=dict(length=.112, width=.030, up=.62, droop=.12), antlers=tines(FRONT, OUT_, (.60, [(.026, .0, .012), (.038, -.002, .036)], .0092, .0080), (.76, [(-.014, -.008, .018), (-.018, -.010, .038)], .0088, .0078), beam=((.024, .008, .034), (.054, .008, .086), (.052, -.004, .150)), r0=.0145, r1=.0090), brow=dict(r=.0055, half=.0175, arch=.0030, tilt=.0030), hair='mane'),
    dasher=dict(height=1.53, size=2.28, prop=dict(shoulder_w=.80), toy=dict(belly=(.195, .185, .195), chest=(.150, .135, .205), arm=(.068, .052), leg=(.092, .070)), pal=dict(coat=(.42, .150, .055), dark=(.140, .050, .026), pale=(.80, .60, .40), stripe=.8), eyes=dict(iris=(.014, .055, .12), iris2=(.18, .52, .76)), lash=0.,
                nose=dict(color=(.045, .020, .018), w=.0215, h=.0160, d=.0180, tri=.15), head=dict(cran_w=.98, cran_h=.95, cran_d=1.06, cheeks=.98, muz_w=.054, muz_h=.036, muz_out=.043, eye_r=.0385, lid=43., lid_tilt=11., chin=1.12, mouth=.043, smile=1.15),
                ears=dict(length=.116, width=.033, up=.18, back=.95, droop=.10), antlers=tines((.40, [(.022, .004, .016), (.034, .010, .038)], .0098, .0085), (.70, [(-.012, .0, .020), (-.016, .004, .040)], .0092, .0080), beam=((.012, .024, .018), (.026, .062, .044), (.034, .088, .086))), brow=dict(r=.0058, half=.0165, arch=.0020, tilt=.0050, up=1.50), hair='crest'),
    vixen=dict(height=1.48, size=2.30, prop=dict(shoulder_w=.70), toy=dict(belly=(.188, .178, .190), chest=(.122, .115, .195), arm=(.057, .045), leg=(.082, .063)), pal=dict(coat=(.60, .205, .045), dark=(.20, .062, .025), pale=(.92, .80, .67), stripe=.3, blush=.6, sock=(.15, .050, .024)), eyes=dict(iris=(.14, .060, .008), iris2=(.95, .56, .09)), lash=.0100,
               nose=dict(color=(.080, .028, .025), w=.0175, h=.0135, d=.0160, tri=.25), head=dict(cran_w=1.0, cran_h=.97, cheeks=1.02, fluff=1.45, muz_w=.043, muz_h=.033, muz_out=.044, eye_r=.0405, eye_x=.0600, lid=44., lid_tilt=13., mouth=.037, smile=1.2),
               ears=dict(length=.140, width=.040, up=1.10, droop=.04, back=.10), antlers=tines((.45, [(.020, .0, .012), (.030, .0, .032)], .0086, .0072), beam=((.020, .010, .022), (.052, .014, .046), (.066, .006, .090)), r0=.0120, r1=.0078), brow=dict(r=.0042, half=.0145, arch=.0070, tilt=.0025, up=1.66), hair='wave'),
    donner=dict(height=1.58, size=2.52, big=True, toy=dict(belly=(.300, .275, .240), chest=(.185, .165, .230), arm=(.078, .064), leg=(.108, .086)), pal=dict(coat=(.27, .235, .21), dark=(.135, .110, .098), pale=(.80, .77, .73), grey=.5), eyes=dict(iris=(.022, .050, .085), iris2=(.36, .55, .72)), lash=0.,
                nose=dict(color=(.050, .036, .036), w=.0260, h=.0180, d=.0190, tri=.15), head=dict(cran_w=1.07, cran_h=.95, cheeks=1.10, cheek_low=.7, muz_w=.060, muz_h=.039, muz_out=.042, eye_r=.0365, eye_x=.0610, lid=36., lid_tilt=-7., mouth=.046),
                ears=dict(length=.112, width=.040, up=-.22, droop=.55, tuft=1.7), brow=dict(r=.0088, half=.0200, arch=.0030, tilt=-.0045, up=1.85, color=(.55, .53, .50)), hair='elder',
                antlers=tines(FRONT, (.60, [(.030, .0, .004), (.048, -.002, .022)], .0125, .0105), (.78, [(.024, -.002, .020), (.034, -.003, .044)], .0125, .0105), (.90, [(-.006, -.002, .024), (-.010, -.004, .044)], .0120, .0100), beam=((.030, .006, .012), (.064, .006, .034), (.084, .002, .070)), r0=.0180, r1=.0130, k=.013, palm=[(.80, (.004, .0, .002), (.034, .0115, .030), (0, 30, 0))])),
    comet=dict(height=1.50, size=2.40, big=True, toy=dict(belly=(.262, .245, .220), chest=(.165, .150, .215), arm=(.072, .058), leg=(.100, .080)), pal=dict(coat=(.58, .44, .28), dark=(.25, .160, .095), pale=(.93, .88, .78), star=0., stripe=.5, ring=.75), eyes=dict(iris=(.050, .028, .014), iris2=(.46, .30, .15), pupil=.60), lash=0.,
               nose=dict(color=(.075, .038, .030), w=.0225, h=.0165, d=.0180, tri=.1), head=dict(cran_w=1.05, cran_h=.97, cheeks=1.08, muz_w=.055, muz_h=.036, muz_out=.036, eye_r=.0395, eye_x=.0605, lid=46., lid_tilt=-3., mouth=.044, smile=1.25),
               ears=dict(length=.120, width=.040, up=-.45, droop=.40, base=(.096, .020, .050)), antlers=tines((.55, [(.022, .0, .010), (.034, .0, .030)], .0112, .0098), beam=((.020, .004, .022), (.044, .004, .046), (.052, .0, .080)), r0=.0160, r1=.0115), brow=dict(r=.0060, half=.0160, arch=.0050, up=1.55), hair=None))


def hair(s, kind):
    """a few thick rounded locks, another shape for everybody"""
    o = lambda *c: s.over_head(*c); dark = tuple(.62 * v for v in s.pal['coat']); up = lambda q, *p: [s.on_head(q[0], y=q[1])[0] + np.array(v) for v in p]
    if kind == 'sweep': C = [(o(((-.026, .012), (-.010, -.030), (.020, -.058), (.050, .094)), (-.004, .014, .016, .009)), .0165, .0035, 1.), (o(((-.022, .024), (.012, -.012), (.044, -.030), (.072, .078)), (-.004, .012, .013, .008)), .0145, .0035, 1.), (o(((-.024, .004), (-.030, -.034), (-.034, -.052), (-.026, .104)), (-.004, .010, .011, .006)), .0115, .0035, 1.)]
    elif kind == 'curl': C = [(up((0, -.030), (0, .006, -.012), (.004, -.006, .020), (.020, -.026, .028), (.024, -.042, .010), (.010, -.040, -.002)), .0165, .0050, 1.), (up((-.012, -.018), (0, .008, -.012), (-.010, .0, .014), (-.026, -.010, .014)), .0125, .0040, 1.)]
    elif kind == 'mane': C = [(o(((x0, .018), (x0 * 1.6 + .006, -.018), (x0 * 2.2 + .014, -.044), (x1, .112)), (-.004, .012, .013, .007)), .0130, .0035, 1.) for x0, x1 in ((.008, .044), (-.010, -.040))] + [(up((0, y0), (0, -.006, -.012), (0, .008, .020), (0, .030, .026), (0, .048, .014)), .0140, .0040, 1.) for y0 in (.012, .046)]
    elif kind == 'crest': C = [(up((x0, y0), (0, -.008, -.012), (x0 * .3, .010, .020 + q), (x0 * .6, .040, .030 + q), (x0 * .8, .062, .024 + q)), .0150, .0035, 1.) for x0, y0, q in ((0, -.004, .006), (.018, .010, 0), (-.018, .010, 0), (0, .038, 0))]
    elif kind == 'wave': C = [(o(((.012, .012), (-.012, -.026), (-.044, -.044), (-.074, .070)), (-.004, .016, .018, .010)), .0180, .0040, 1.), (o(((.018, .026), (-.016, .004), (-.058, -.014), (-.092, .056)), (-.004, .014, .015, .008)), .0155, .0040, 1.), (o(((.014, .004), (.018, -.034), (.022, -.054), (.034, .100)), (-.004, .011, .012, .006)), .0120, .0035, 1.)]
    elif kind == 'elder': C = [(o(((x0, .010), (x0 * 1.5, -.030), (x0 * 1.9, -.050), (x1, .112)), (-.004, .011, .012, .006)), .0135, .0040, 1.) for x0, x1 in ((.012, .032), (-.014, -.038))]
    else: return
    s.clumps('locks', C, dark if kind != 'elder' else (.44, .42, .39), k=.006, tip=s.pal['coat'] if kind != 'elder' else (.70, .68, .64), fur=.0050)


def member(name):
    f = FAMILY[name]; big = f.get('big'); u = f['height'] / 1.537; prop = {**dict(height=f['height']), **(dict(hand=1.56, arm_len=1.09, leg_len=.37) if big else {}), **f.get('prop', {})}
    s = Deer(name, prop, toy=dict(unit=u, **f['toy']), head_size=f['size'], head=f['head'], pal=f['pal'], eyes=f['eyes'], nose=f['nose'], lash=f['lash'], neck_r=(.054, .118) if big else (.050, .100)); s.ears(**f['ears']); s.antlers(f['antlers']); s.brows(**f['brow']); hair(s, f['hair'])
    globals()['wear_' + name](s, s.c.j('upperleg01.L')[2], s.pal); return s


def finish(s, *covered, size=1., over=.018, tail=1.15): s.hooves(size=size); s.tail(over=over, size=tail, up=.8); s.c.hide_covered(*covered); s.body_fur(list(covered), hide=[s.tips])


def neck_ring(s, r, z=.0, tilt=.16, n=9, span=1.15):
    """points round the front of a rolled collar of radius r"""
    a0 = s.c.j('neck01'); a = -math.pi / 2 + np.linspace(-span, span, n); return np.stack([r * np.cos(a), .004 + r * np.sin(a), a0[2] + z + tilt * r * np.sin(a)], 1)


def wear_dancer(s, hz, p):
    """viola and violin: plum velvet with a swinging skirt and golden hems, a collar with little bells"""
    c = s.c; s.head_fur(ruff=.0070); pl, go = B.cloth('velvet', (.20, .022, .095), 'velvet'), B.cloth('sash', (.66, .42, .15), 'velvet'); top = B.garment(c, 'bodice', [('wrist', -.045), ('hem', .02), ('neck', .010)], .012, pl, loosen=9, hem=.007)
    sk = B.skirt(c, 'skirt', hz + .135, hz - .115, .34, .016, waves=.014, n_waves=9, mat=B.cloth('skirt', (.26, .032, .12), 'velvet'), over=trunk(c, top)); B.trim(c, 'sash', B.ring(c, sk, z=hz + .125), .026, .010, go, 'tube', lift=.001); B.trim(c, 'hemband', sk.loops['hem'], .018, .009, go, 'tube')
    for x in 'LR': B.trim(c, 'cuff' + x, top.loops['wrist.' + x], .024, .010, go, 'tube')
    s.collar(top, go, r=.130, w=.040, thick=.034, z=.004); bells(s, 'bells', neck_ring(s, .158, -.022, n=5, span=.80), .0180, 'neck01'); finish(s, top, size=.92, over=.030, tail=1.)


def wear_cupid(s, hz, p):
    """cello: a cream jumper full of hearts"""
    c = s.c; s.head_fur(cheek=.0135, top=.0070); red = (.55, .030, .055); z0 = hz - .02; m = fairisle('hearts', (.80, .66, .48), [(z0 + .030, CHECK), (z0 + .100, HEART), (z0 + .215, CHECK), (z0 + .285, HEART), (z0 + .40, CHECK), (.09, CHECK), (.16, HEART), (.27, CHECK), dict(a=red, b=red)], scale=1.9)
    sw = B.garment(c, 'jumper', [('wrist', -.045), ('hem', .010), ('neck', .010)], .018, m, loosen=9, folds=.002, hem=.008); rib = B.cloth('rib', red, 'rib', scale=1.8); ribs(s, sw, rib, w=.030, thick=.013); s.collar(sw, rib, r=.132); finish(s, sw, tail=1.25)


def wear_prancer(s, hz, p):
    """double bass: a white shirt, a burgundy waistcoat with golden buttons, a green bow tie"""
    c = s.c; s.head_fur(ruff=.0060); wh = B.cloth('shirt', (.78, .75, .69), 'cotton'); sh = B.garment(c, 'shirt', [('wrist', -.035), ('hem', .085), ('neck', .012)], .011, wh, loosen=9, folds=.0025, hem=.006); v = B.garment(c, 'waistcoat', [('shoulder', -.008), ('hem', .0), ('vneck', (.22, .085))], .014, B.cloth('waistcoat', (.30, .014, .034), 'velvet'), loosen=9, over=[sh], hem=.007)
    buttons(s, v, (0,), np.linspace(hz + .05, hz + .20, 3), .0165, gold())
    for x in 'LR': B.trim(c, 'cuff' + x, sh.loops['wrist.' + x], .030, .010, wh, 'band', along=.008)
    s.collar(sh, wh, r=.124, w=.044, thick=.030, z=.004); q = np.array([0, -.168, c.j('neck01')[2] - .050]); bowtie(s, B.cloth('bow', (.014, .11, .070), 'velvet'), .088, z=q[2] - c.j('neck01')[2], y=q[1]); finish(s, sh, size=1.05)


def wear_dasher(s, hz, p):
    """double bass and bass guitar: a striped jersey, goggles on the forehead"""
    c = s.c; s.head_fur(); z0 = hz - .02; m = fairisle('jersey', (.018, .15, .070), [q for i in range(6) for q in ((z0 + .055 + .115 * i, BARS), (.085 + .115 * i, BARS))][:9] + [dict(a=(.80, .70, .52))], scale=1.9); sw = B.garment(c, 'jersey', [('elbow', .10), ('hem', .010), ('neck', .010)], .016, m, loosen=9, folds=.002, hem=.008); rib = B.cloth('rib', (.62, .11, .030), 'rib', scale=1.8); ribs(s, sw, rib, w=.026, thick=.012); s.collar(sw, rib, r=.128, w=.056, thick=.040)
    goggles(s, B.leather('strap', (.075, .036, .018), .6, .1), B.simple('brass', (.66, .40, .13), .30, metal=1.), B.simple('gglass', (.03, .13, .15), .06, coat=1.)); finish(s, sw, size=1.04)


def wear_vixen(s, hz, p):
    """organ: emerald velvet trimmed with white fur, holly at one antler"""
    c = s.c; s.head_fur(cheek=.0160, ruff=.0070); em = B.cloth('velvet', (.010, .165, .085), 'velvet'); top = B.garment(c, 'bodice', [('wrist', -.05), ('hem', .02), ('neck', .010)], .012, em, loosen=9, hem=.007); sk = B.skirt(c, 'skirt', hz + .135, hz - .090, .24, .016, waves=.010, n_waves=8, mat=em, over=trunk(c, top)); wf = B.fur_mat('white', (.78, .76, .73), (.94, .93, .91)); un = B.simple('under', (.76, .74, .71), .9);
    ro = s.collar(top, un, r=.134, w=.050, thick=.044, z=.000)
    for nm, l, w in (('cuffL', top.loops['wrist.L'], .034), ('cuffR', top.loops['wrist.R'], .034), ('hem', sk.loops['hem'], .036)): t = B.trim(c, nm, l, w, .024, un, 'tube'); B.fur(c, 'fur_' + nm, t, 32000, .017, .0044, lift=.75, mat=wf, curl=.6)
    B.fur(c, 'fur_roll', ro, 32000, .017, .0044, lift=.75, mat=wf, curl=.6); B.trim(c, 'belt', B.ring(c, sk, z=hz + .125), .020, .008, gold('beltgold', (.70, .42, .12)), 'band', lift=.001); holly(s, (.050, -.040, .122), .026); finish(s, top, size=.92, over=.030, tail=1.35)


def wear_donner(s, hz, p):
    """tubular bells and timpani, the elder: a navy jumper with fir trees, round spectacles, a white beard"""
    c = s.c; s.head_fur(cheek=.0170, face=.0050, ruff=.020); red, z0 = (.50, .035, .032), hz - .02; m = fairisle('firs', (.028, .055, .125), [(z0 + .035, ZIG), (z0 + .100, FIR), (z0 + .225, ZIG), (z0 + .300, FIR), (z0 + .425, ZIG), (.09, ZIG), (.17, FIR), (.30, ZIG), dict(a=(.78, .74, .64), b=red)], scale=1.9)
    sw = B.garment(c, 'jumper', [('wrist', -.045), ('hem', .010), ('neck', .010)], .018, m, loosen=9, folds=.002, hem=.008); rib = B.cloth('rib', red, 'rib', scale=1.8); ribs(s, sw, rib, w=.030, thick=.013); s.collar(sw, rib); spectacles(s); h = s.h
    ch = lambda x, y, dz: h.P[:h.bag0][np.argmin(((h.P[:h.bag0] - [x, y, h.mz0 - .034 + dz]) ** 2).sum(1))]; C = [([ch(x, h.tip[1] + .036 + .3 * abs(x), 0) + [0, .006, .008], ch(x, h.tip[1] + .036, 0) + [x * .25, -.010, -.016], ch(x, h.tip[1] + .036, 0) + [x * .45, -.012, -.036 + .5 * abs(x)], ch(x, h.tip[1] + .036, 0) + [x * .30, -.022, -.056 + .7 * abs(x)]], .0155, .0040, 1.) for x in (-.034, -.017, 0, .017, .034)]
    s.clumps('beard', C, (.62, .60, .56), k=.007, tip=(.84, .82, .78), fur=.0055, jaw=True); finish(s, sw, size=1.12)


def wear_comet(s, hz, p):
    """bass singer and timpani: a red bobble hat, a navy duffel jacket with wooden toggles, a striped scarf"""
    c = s.c; red = (.52, .030, .028); beanie(s, B.cloth('cap', red, 'knit', scale=2.), B.cloth('caprib', CREAM, 'rib', scale=1.8), (.84, .77, .64)); s.head_fur(cheek=.0140, bare=cap_mask())
    nv = B.cloth('duffel', (.020, .050, .125), 'wool'); j = B.garment(c, 'jacket', [('wrist', -.035), ('hem', -.035), ('neck', .008)], .024, nv, loosen=9, folds=.003, hem=.010); hn = B.simple('horn', (.42, .22, .08), .4, coat=.3); buttons(s, j, (-.034, .034), np.linspace(hz + .06, hz + .24, 3), .0120, hn)
    for x in 'LR': B.trim(c, 'cuff' + x, j.loops['wrist.' + x], .034, .013, nv, 'tube')
    B.trim(c, 'hemroll', j.loops['hem'], .034, .013, nv, 'tube'); finish(s, j, size=1.1, over=.028); scarf(s, B.cloth('scarf', red, 'knit', color2=CREAM, stripes=.050, scale=1.8), thick=.040, width=.050, side=1, drop=(.24, .17), over=[j], z=-.004, r=1.06)


CAST = dict(rudolph=rudolph, blitzen=blitzen, **{n: member for n in FAMILY})      # every one's costume: the function wear_<name>
ORDER = ['dancer', 'cupid', 'prancer', 'dasher', 'blitzen', 'vixen', 'donner', 'comet']       # cast.json's variants


def build(name): c = CAST[name](name).drive().c; c.meta['colour'] = 0; return c


def reindeer(variant): return build(ORDER[variant % len(ORDER)])


def build_all(names=None):
    """build and save every reindeer, each from an empty file; run as `reindeer.py [names]`"""
    for n in names or CAST: bpy.ops.wm.read_factory_settings(use_empty=True); c = build(n); print(n, c.save())


if __name__ == '__main__': build_all(sys.argv[1:] or None)
