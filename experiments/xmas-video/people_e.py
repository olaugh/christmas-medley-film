"""Four singers of the elves' choir in the cute style: figgy (the grandmother), sorrel (the sailor), wren (the boy), alder (the old bass).
people.make() finds them in BUILD. Written like people.pip() / juniper() / santa(); sizes on heads are in head heights H from the middle of the head."""
import math
import numpy as np
import scipy.sparse as sp
import base as B, cute as K
from people import *
from people import _once
from people_d import paler, off_ears


def S(c, *q):
    """points of a lock: (azimuth, elevation, lift over the skin) each"""
    return K.spot(c, *np.array(q, float).T)


CTONE['chestnut'] = ((.225, .086, .041), (.36, .034, .020), .66, (.15, .030, .022), (.026, .0060, .0045))      # between cocoa and espresso, so that a smile under a moustache still reads from far away


def seal(c, sk, z, mat, h=.008, inwards=.034):
    """closes the slit between a bodice and the top of its skirt, behind belt or apron band"""
    return B.trim(c, 'seal', B.ring(c, sk, z=z), h, .010, mat, [(.2, -1), (.2, 1), (-inwards / .010, 1), (-inwards / .010, -1)])


def bands(c, g, mat, w=.013, thick=.007, which=('wrist.L', 'wrist.R')):
    for l in which: B.trim(c, 'rib_' + l, g.loops[l], w, thick, mat, 'band', along=w * .62)


def turnups(c, tr, mat, w=.015, thick=.007):
    """turned-up trouser legs that stay stiff on the lower leg"""
    for x in 'LR':
        l = tr.loops['ankle.' + x]; l.W = np.zeros((len(l.P), len(B.base().order)), np.float32); l.W[:, B.base().idx['lowerleg02.' + x]] = 1; B.trim(c, 'turnup' + x, l, w, thick, mat, 'band', along=w * .6)


def ear_ring(c, x, r=.034, wire=.0075, t=.16):
    """a gold ring through the lower edge of the ear"""
    f = c.head.f; sg = 1 if x == 'L' else -1; up, bk = math.radians(f['ear_up']), math.radians(f['ear_back']); D = np.array([math.cos(up) * math.cos(bk), math.cos(up) * math.sin(bk), math.sin(up)]); at = np.array([f['w'] / 2 * .90, f['ear_y'], f['ear_z']]) + D * f['ear_len'] * t; i = c.hmesh.ear[x][0]; q = c.hmesh.P[i] * [sg, 1, 1]; q = q[np.abs((q - at) @ D) < .012]; low = q[q[:, 2].argmin()]
    a = np.linspace(0, 2 * math.pi, 26, endpoint=False); P = low + np.stack([.30 * r * np.sin(a), -r * np.sin(a), r * np.cos(a) - r * .72], 1); k = Kit(c, 'earring'); k.add(*tube(c.put(P * [sg, 1, 1]), wire * c.HH, 8, True), GOLD(), 'head'); return k.done()


def curl_lock(c, az, el, r, turns, lift, start=0., hand=1, squash=1.):
    """the middle line of a rolled curl lying on the head: a spiral from outside in, its middle standing out"""
    u = K.ball_dir(az, el); q = u * c.head.radius(u[None])[0]; N = c.head.normal(q[None])[0]; X = K.unit(np.cross([0, 0, 1.], N)); Y = np.cross(N, X); t = np.linspace(0, 1, 26); a = start + hand * 2 * math.pi * turns * t; R = r * (1 - .80 * t ** .9); return c.put(q + (np.cos(a) * R)[:, None] * X + (np.sin(a) * R * squash)[:, None] * Y + (lift + .45 * r * t)[:, None] * N)


def horn_glasses(c, mat, a=.160, b=.152, wire=.0125, z=None, out=.044, power=.62):
    """big soft square spectacles round the big eyes, standing clear of eyes, lashes and closed lids; no lenses, so that nothing veils the eyes"""
    H = c.HH; h = c.head; f = h.f; z = f['eye_z'] - .003 if z is None else z; e, _, Fw, _ = h.eyes['L']; r = f['eye_r']; x0 = f['eye_x'] + .004; t = np.linspace(0, 2 * math.pi, 64, endpoint=False); k = Kit(c, 'glasses'); y0 = e[1] - r * 1.04 - out; ends = {}
    u, v = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** power * a, np.sign(np.sin(t)) * np.abs(np.sin(t)) ** power * b
    for sg in (1, -1):
        o = np.maximum(0, u + a * .35); L = np.stack([sg * (x0 + u), y0 + .55 * o ** 2 / a * .55 + .10 * v, z + v + .035 * np.maximum(0, u) * (v > 0)], 1); k.add(*tube(c.put(L), wire * H * (1 + .22 * np.maximum(0, np.sin(t))), 12, True), mat, 'head'); i, j = np.argmin(np.abs(t - math.pi * .86)), np.argmin(np.abs(t - math.pi * .16)); ends[sg] = L[i], L[j]
        p = ends[sg][1]; side = [c.put(p), *(K.spot(c, sg * q, el, l) for q, el, l in ((58, 4, .040), (70, 4, .032), (82, 3, .026), (93, 0, .012)))]; k.add(*tube(spline(side, 26), wire * .85 * H, 10), mat, 'head')
    p, q = ends[1][0], ends[-1][0]; m = (p + q) / 2 + [0, -.012, .012]; k.add(*tube(spline(c.put(np.array([p, m, q])), 16), wire * H, 10), mat, 'head'); return k.done()


def long_pearls(c, shells, r, x, z, n):
    """a string of pearls hanging over the chest, from under the collar down to z"""
    f = Front(*shells); m = B.simple('pearl', (.84, .77, .68), .18, coat=1.); k = Kit(c, 'pearls'); top = c.j('upperarm01.L')[2] + .012; a = np.linspace(-1, 1, 400); C = np.stack([x * np.sin(a * 1.5), z + (top - z) * (1 - np.cos(a * 1.5)) ** .9], 1); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    for q in np.linspace(0, d[-1], n): h = f.at(np.interp(q, d, C[:, 0]), np.interp(q, d, C[:, 1])); k.add(*ball(h[0] + h[1] * r * .8, r, 12), m, over=h[2])
    return k.done()


def figgy():
    """the grandmother of the choir: plump and small, silver-lilac hair wound up into a bun with two knitting needles in it, rolled curls round the face, big horn
    spectacles, plum frock with a lace collar and pearls, apron with a red pocket, felt slippers"""
    hc = (.47, .425, .475); c = kid('figgy', dict(height=1.03, belly_w=.170, belly_d=.152, chest=.80, hip=.215, shoulder_x=.096, arm_r=.040), {**K.HEADS['pear'], **dict(w=1.05, cheek=.308, cheek_z=-.210, eye_x=.202, eye_r=.146, nose=.050, nose_z=-.156, mouth_w=.150, mouth_curve=.068, ear_len=.26, ear_up=14., ear_z=-.075, brow_z=.196, apple=.018, blush=1.12)}, 'rosy', 'blue', scalp=tuple(v * .72 for v in hc)); H = c.HH; hz = c.hz
    m = K.soft_hair('hair', hc, (.78, .735, .77), lines=6, rough=.66, spec=.14, sheen=.35); plum = B.cloth('dress', (.22, .020, .115), 'wool'); lace = B.cloth('lace', (.84, .78, .67), 'cotton'); w = hz + .060
    t = B.garment(c, 'dress', [('wrist', -.014), ('hem', w - hz - .02), ('neck', .004)], .012, plum, loosen=2, folds=.002, push=puffed(c, 'arm', .013, .72, .24)); sk = skirt(c, 'dress_skirt', w, hz - .080, .42, .015, waves=.007, mat=plum, over=t, legs=.25); points_collar(c, 'collar', t.loops['neck'], lace, (t,), .056, 13, zig=.42, thick=.006); B.trim(c, 'neckband', t.loops['neck'], .012, .008, lace, 'band', along=.004); bands(c, t, lace); B.trim(c, 'hemlace', sk.loops['hem'], .010, .006, lace, 'band', along=.004)
    ap = patch(c, 'apron', -.098, .098, hz - .056, w - .002, lace, (sk,), .004, .004, lambda u, v: 1 - .22 * v, round_=.30); seal(c, sk, w - .010, plum); B.trim(c, 'apronband', B.ring(c, sk, z=w - .010), .012, .006, lace, 'band', lift=.004); patch(c, 'pocket', .014, .066, hz - .032, hz + .022, B.cloth('pocket', (.55, .020, .028), 'cotton'), (ap,), .004, .002, round_=.35)
    sz = c.j('upperarm01.L')[2]; ap2 = patch(c, 'bib', -.078, .078, w - .004, sz - .070, lace, (t, sk), .005, .004, lambda u, v: 1 - .10 * v, round_=.30); fr = Front(t, sk, ap2); yb = c.meta['back']
    for sg in (1, -1): a = Front(t).at(sg * .064, sz - .080)[0]; ribbon(c, f'strap{sg}', [a, a + [sg * .008, .01, .03], [sg * .066, c.j('neck01')[1] - .01, sz + .05], [sg * .052, yb, sz - .03], [sg * .026, yb, w + .05], [sg * .020, yb, w]], .020, lace, (t,), thick=.004)
    h = fr.at(.0, sz - .112); k = Kit(c, 'sprig'); holly(k, h[0] + h[1] * .004, h[1], .040, over=ap2); k.done(); long_pearls(c, (t, ap2), .0088, .086, sz - .058, 19); ti = tights(c, B.cloth('tights', (.58, .50, .40), 'rib', scale=.7)); bt = K.boots(c, 'slippers', B.cloth('slipper', (.48, .030, .045), 'felt'), LEATHER(), shaft=.006, toe=.98); [K.fluff(c, 'fluff' + x, bt.loops['ankle.' + x], .015, along=-.002, down=dict(mat=WHITEFUR(), count=1500, length=.007, width=.0016, curl=1., lift=.55)) for x in 'LR']
    # hair: everything is drawn up to the bun; rolled curls lie round the forehead, and a closed row of them at the nape
    line = {0: 45, 25: 42, 45: 33, 62: 18, 76: 5, 90: 6, 104: -18, 118: -38, 140: -48, 180: -50}; K.hair_shell(c, 'hair', line, m, .062, grooves=21, depth=.50, centre=(180, 74), scallop=2., edge=4.); c.paint(off_ears(c, scalp_shade(c, line)))
    L, R = [], []
    for az, el, r, st, hd in ((0, 47, .066, 2.2, 1), (27, 43, .066, 2.0, -1), (-28, 43, .066, 1.1, 1), (52, 31, .066, 1.6, -1), (-52, 31, .066, 1.5, 1), (69, 12, .060, 1.6, -1), (-69, 12, .060, 1.5, 1), (110, -17, .058, 1.6, -1), (-110, -17, .058, 1.5, 1), (128, -30, .058, 1.6, -1), (-128, -30, .058, 1.5, 1), (149, -36, .058, 1.6, -1), (-149, -36, .058, 1.5, 1), (169, -38, .058, 1.6, -1), (-169, -38, .058, 1.5, 1)): L.append(curl_lock(c, az, el, r, 1.35, .036, st, hd)); R.append(.046)
    K.clumps(c, 'curls', L, np.array(R) * H, m, flat=.80, root=.62, belly=.30, tip=2.6, n=44, rows='head')
    u = K.ball_dir(180, 74); at = K.spot(c, 180, 74, .112); M = frame(u); q = np.linspace(0, 1, 70); a = 2 * math.pi * 2.6 * q; r = .162 * (1 - q) ** .62 + .004; P, F = ball(at, .146 * H, 26, (1., 1., .82), M=M); s = head_piece(c, 'bun_core', P, F, m); K.clumps(c, 'bun', [at + (np.stack([np.cos(a) * r, np.sin(a) * r, -.060 + .175 * q ** .8], 1) * H) @ M.T], .060 * H, m, flat=.95, root=.7, belly=.2, tip=3.5, n=110, up=u)
    k = Kit(c, 'needles')
    for sg, mt in ((1, B.simple('needle1', (.60, .020, .026), .3, coat=.6)), (-1, B.simple('needle2', (.02, .30, .28), .3, coat=.6))):
        d = K.unit(np.array([sg * .82, -.10, .50])); p0, p1 = at + u * .035 * H - d * .17 * H, at + u * .035 * H + d * .27 * H; k.add(*tube(np.array([p0 + (p1 - p0) * q for q in np.linspace(0, 1, 8)]), np.linspace(.006, .010, 8) * H, 10), mt, 'head'); k.add(*ball(p1, .027 * H, 18), mt, 'head')
    k.done(); horn_glasses(c, B.simple('horn', (.23, .045, .020), .22, coat=1.)); K.brows(c, K.soft_hair('brow', tuple(v * .62 for v in hc), hc, lines=4, rough=.7, spec=.1), .024, .080, z=.205, tilt=9., arch=.022, flat=.6); K.lash_line(c, CLASH(), .060, flicks=2); return finish(c, t, bt, ti)


def short_beard(c, mat, line, length=30., thick=.050, r=.070, sideburn=False):
    """a young man's soft full beard: a close row of fat locks from the sideburns round the chin. line: {azimuth: elevation} of its upper edge"""
    a_, e_ = np.array(sorted(line.items()), float).T; Q = []; rim = lambda az, el, l: (K.spot(c, az, el, l) - c.D.C) / c.k; top = lambda a: float(np.interp(abs(a), a_, e_))
    for a in (-96, -80, -65, -50, -36, -22, -7, 8, 22, 36, 50, 65, 80, 96):
        e = top(a); g = 1 + .16 * math.cos(math.radians(a)) ** 6; w = .92 if a % 4 else 1.; Q.append(([rim(a, e + 1, -.040), rim(a * .985, e - length * .42 * g, thick * .55), rim(a * .95, e - length * .80 * g, thick * .85), rim(a * .88, e - length * 1.12 * g * w, thick * .75)], r * .92, r * (1.18 if abs(a) > 75 else 1.), r * .62))
    if sideburn: Q += [([rim(sg * 83, 25, -.050), rim(sg * 84, 11, -.010), rim(sg * 83, -4, .014), rim(sg * 80, -20, .028)], .034, .064, .055) for sg in (1, -1)]          # up to the ear
    K.sculpted(c, 'beard', Q, mat, blend=.050, blobs=[((0, -.12, -.40), (.34, .28, .12))], cut=[((0, -.66, c.head.f['mouth_z'] + .010), (.215, .42, .118))], step=.0115)


def moustache(c, mat, pts, r, name='moustache', **kw):
    """two soft wings; pts: (x, z, lift) from the middle outwards"""
    K.moustache(c, mat, pts, r, name, **{**dict(follow=.6), **kw})


def sorrel():
    """the young sailor: chestnut beard and one curl under a mustard fisherman's cap, navy pea coat with gold buttons, striped scarf, a ring in one ear"""
    hc = (.20, .052, .016); c = kid('sorrel', dict(height=1.15, belly_w=.128, belly_d=.114, chest=.80, shoulder_x=.096, hip=.240), {**K.HEADS['egg'], **dict(w=1.0, eye_r=.150, eye_x=.196, mouth_z=-.305, mouth_w=.106, mouth_curve=.072, line=.030, line_open=.018, tache=1, open=.88, nose=.060, nose_z=-.150, ear_len=.29, ear_up=20., brow_z=.196)}, 'honey', 'grey', scalp=hc); H = c.HH; hz = c.hz
    m = K.soft_hair('hair', hc, (.30, .090, .029), lines=5, rough=.66, spec=.14, sheen=.3); navy = B.cloth('coat', (.014, .036, .135), 'wool'); edge = B.cloth('edge', (.008, .018, .070), 'wool'); must = B.cloth('beanie', (.62, .31, .028), 'rib', scale=1.7)
    tr = legs(c, B.cloth('trousers', (.17, .115, .070), 'wool'), 'ankle', -.028, up=.06, offset=.012, folds=.003, push=puffed(c, 'leg', .008, .5, .3)); t = B.garment(c, 'coat', [('wrist', -.014), ('hem', .012), ('neck', .006)], .017, navy, loosen=2, folds=.003, over=tr); z = np.linspace(hz + .070, hz + .172, 3); buttons(c, 'buttons', np.r_[z, z], (t,), GOLD(), .0125, x=[.038] * 3 + [-.038] * 3, holes=False); placket(c, t, edge, hz + .018, hz + .21, .005); bands(c, t, navy, .016, .008); B.trim(c, 'hem', t.loops['hem'], .010, .006, edge, 'band', along=.006); turnups(c, tr, B.cloth('turnup', (.23, .165, .105), 'wool'))
    for sg in (1, -1): patch(c, f'flap{sg}', sg * .074 - .026, sg * .074 + .026, hz + .040, hz + .062, edge, (t,), .005, .002, round_=.4)
    bt = K.boots(c, 'boots', B.leather('boot', (.115, .045, .018)), B.leather('sole', (.035, .022, .016)), shaft=.032); scarf(c, (t,), B.cloth('scarf', RED, 'knit', CREAM, stripes=.020, scale=1.4), .029, (.135, .095), x=.030, width=.060); k = Kit(c, 'hatbutton')
    h = K.soft_hat(c, c.sk, must, [(0, .05, .46, .44), (.0, .09, .60, .335), (.02, .14, .69, .20), (.025, .17, .715, .085), (.026, .18, .72, .03)], z=.262, tilt=15, gap=.056); B.trim(c, 'brim', h.brim, .058 * H, .030 * H, B.cloth('brim', (.70, .37, .04), 'rib', scale=1.7), 'band', along=.040 * H); k.add(*ball(h.tip[0] - [0, 0, .004], .036 * H, 20, (1, 1, .62)), must, 'head'); k.done()
    line = {0: 40, 25: 38, 45: 30, 62: 14, 76: 3, 90: 8, 101: 3, 108: -20, 118: -36, 138: -44, 180: -46}; K.hair_shell(c, 'hair', line, m, .045, grooves=17, depth=.42, centre=(0, 82), scallop=3., edge=5.); bearded_skin(c, {**line, 76: -6, 90: -16, 101: -20})
    L = [S(c, (-6, 48, .0), (-14, 41, .050), (-25, 35, .060), (-34, 33, .034)), S(c, (24, 47, .0), (34, 39, .040), (45, 31, .046), (54, 25, .022)), S(c, (8, 48, .01), (7, 41, .055), (1, 34, .066), (-8, 31, .052), (-9, 36, .050)), S(c, (-36, 46, .0), (-45, 37, .034), (-54, 28, .040), (-61, 21, .020))]; R = [.084, .080, .052, .080]
    for sg in (1, -1): L += [S(c, (sg * 64, 32, .02), (sg * 70, 14, .046), (sg * 74, -3, .046), (sg * 70, -17, .030)), S(c, (sg * 111, 34, -.02), (sg * 114, 15, .004), (sg * 118, -8, .044), (sg * 117, -27, .052), (sg * 106, -41, .036))]; R += [.076, .100]
    L += [S(c, (a, 34, -.02), (a + e * .1, 16, .004), (a + e * .35, -12, .034), (a + e * .7, -35, .046), (a + e, -48 - d, .046)) for a, e, d in ((138, -8, 0), (-160, 7, 1), (180, 5, 4), (160, -6, 2), (-138, 9, 3))]; R += [.128, .130, .138, .126, .132]; K.clumps(c, 'locks', L, np.array(R) * H, m, flat=[.50, .50, .62, .50] + [.50, .42] * 2 + [.38] * 5, root=.75, tip=2.2)          # the back starts under the hat
    short_beard(c, m, {0: -51, 14: -50, 26: -43, 40: -33, 56: -23, 70: -12, 84: -7, 96: -24}, sideburn=True); moustache(c, m, ((-.004, -.237, .012), (.062, -.246, .036), (.130, -.253, .042), (.194, -.230, .036), (.244, -.182, .028)), .053)
    ear_ring(c, 'L'); K.brows(c, K.soft_hair('brow', tuple(v * .62 for v in hc), hc, lines=4, rough=.7, spec=.12), .032, .100, tilt=5., arch=.020, flat=.62); K.lash_line(c, CLASH(), .055); return finish(c, t, tr, bt)


def wren():
    """the boy of the tenors: slight, a big mop of blue-black hair swept over the forehead with a cowlick that will not lie down, patterned blue jumper, red braces, red shoes"""
    hc = (.013, .013, .021); c = kid('wren', dict(height=1.08, belly_w=.116, belly_d=.108, chest=.78, shoulder_x=.086, hip=.236, arm_r=.034, leg_r=.052), {**K.HEADS['heart'], **dict(w=1.06, cheek=.252, chin=.160, eye_r=.166, nose=.038, nose_z=-.158, mouth_w=.136, mouth_z=-.284, ear_len=.31, ear_up=26., brow_z=.182, gap=.35)}, 'honey', 'brown', scalp=hc); H = c.HH; hz = c.hz
    m = K.soft_hair('hair', hc, (.052, .056, .092), lines=5, rough=.52, spec=.26, sheen=.12); blue = (.022, .085, .25); cl = dict(a=blue, b=(.34, .58, .74), c=(.80, .80, .78), d=(.012, .034, .12)); rib = B.cloth('rib', blue, 'rib'); red = B.leather('braces', (.50, .022, .022))
    tr = legs(c, B.cloth('trousers', (.25, .25, .285), 'corduroy'), 'ankle', -.034, up=.060, offset=.012, folds=.003, push=puffed(c, 'leg', .008, .5, .3)); t = B.garment(c, 'jumper', [('wrist', -.012), ('hem', .038), ('neck', .004)], .012, pattern_knit('isle', ISLE, cl, c.j('neck01')[2] - .160, 1.12), loosen=8, folds=.002); bands(c, t, rib, .015, .008); B.trim(c, 'rib_neck', t.loops['neck'], .017, .011, rib, 'band', along=.006); turnups(c, tr, B.cloth('turnup', (.40, .40, .44), 'corduroy')); w = hz + .055; B.trim(c, 'waistband', B.ring(c, tr, z=w - .006), .012, .006, B.cloth('wb', (.17, .17, .20), 'corduroy'), 'band', lift=.002)
    fr = Front(t, tr); sz = c.j('upperarm01.L')[2]; yb = c.meta['back']
    for sg in (1, -1): a = fr.at(sg * .054, w - .008)[0]; ribbon(c, f'brace{sg}', [a, a + [0, 0, .09], [sg * .058, c.j('neck01')[1] - .01, sz + .05], [sg * .050, yb, sz - .04], [sg * .026, yb, w + .04], [sg * .022, yb, w - .008]], .020, red, (t, tr), thick=.0045)
    buttons(c, 'studs', [w - .006] * 2, (t, tr), GOLD(), .0115, x=[.054, -.054], holes=False); bt = K.boots(c, 'shoes', B.leather('shoe', (.42, .026, .022), .30), B.leather('sole', CREAM), shaft=.016, curl=.55, toe=.94)
    line = {-180: -44, -138: -42, -114: -30, -98: -8, -86: 4, -74: 4, -60: 16, -40: 32, -15: 41, 10: 45, 28: 45, 44: 35, 60: 18, 74: 4, 86: 4, 98: -8, 114: -30, 138: -42, 180: -44}; K.hair_shell(c, 'hair', line, m, .062, grooves=19, depth=.42, centre=(150, 76), scallop=4., edge=5.); c.paint(off_ears(c, scalp_shade(c, line, 3.)))
    # the fringe falls from a parting on his left over to his right, the longest lock first
    L = [S(c, (30, 62, .03), (6, 52, .075), (-24, 43, .085), (-50, 29, .040)), S(c, (32, 58, .03), (16, 47, .070), (-6, 40, .080), (-27, 35, .040)), S(c, (34, 55, .02), (27, 44, .060), (13, 35, .068), (-3, 32, .036)), S(c, (28, 66, .03), (-10, 58, .070), (-44, 42, .075), (-66, 18, .040)), S(c, (36, 58, .02), (46, 46, .055), (54, 33, .055), (60, 19, .026))]; R = [.105, .095, .078, .110, .090]
    for sg in (1, -1): L += [S(c, (sg * 62, 38, .03), (sg * 72, 18, .058), (sg * 75, 1, .054), (sg * 69, -13, .024)), S(c, (sg * 78, 24, .02), (sg * 83, 9, .046), (sg * 85, -5, .044), (sg * 82, -17, .022)), S(c, (sg * 104, 20, .01), (sg * 114, -4, .050), (sg * 114, -23, .054), (sg * 103, -36, .030))]; R += [.082, .062, .118]
    L += [S(c, (a, 34, .0), (a + e * .3, 2, .050), (a + e * .7, -26, .062), (a + e, -46, .040)) for a, e in ((141, -10), (-166, 12), (170, 12), (-141, 10))]; R += [.150, .150, .140, .145]; K.clumps(c, 'locks', L, np.array(R) * H, m, flat=[.52] * 5 + [.50, .50, .42] * 2 + [.40] * 4, root=.75, tip=1.8)
    p = K.spot(c, 150, 74, .03); q = lambda *v: p + np.array(v) * H; K.clumps(c, 'cowlick', [[q(.02, -.10, -.02), q(.03, -.07, .070), q(.07, .02, .125), q(.15, .07, .120)], [q(-.02, -.08, -.02), q(-.03, -.03, .055), q(-.05, .06, .090), q(-.09, .14, .070)], [q(.05, -.04, -.03), q(.09, .01, .035), q(.16, .07, .050), q(.22, .09, .010)]], np.array([.080, .076, .070]) * H, m, flat=.50, root=.85, belly=.35, tip=1.6)
    K.brows(c, m, .024, .092, tilt=6., arch=.022); K.lash_line(c, CLASH(), .060); return finish(c, tr, t, bt)


def bearded_skin(c, line, soft=5.):
    """the skin under hair and beard in the hair's colour: the scalp, the sides down to the beard and the chin (a wide mouth pushes chin skin out over the beard's edge), but not the ears"""
    f = scalp_shade(c, line, soft); z = c.head.f['mouth_z'] - .092; ins = np.zeros(len(c.P)); ins[c.first:c.hand0] = c.hmesh.inside
    def g(P): u = (P - c.D.C) / c.k; chin = smoothstep(z, z - .028, u[:, 2]) * (u[:, 1] < .1) * (np.linalg.norm(u, axis=1) < .72); return np.maximum(f(P), chin) * (ins[c._skin_id] < .05)
    c.paint(off_ears(c, g))


def curled_beard(c, mat):
    """a great soft beard of fat comma-shaped curls: three rows like roof tiles, their ends turned left and right by turns, open round the mouth, closed along the jaw to the nape"""
    mz = c.head.f['mouth_z']; Q = []; C0, R0 = np.array([0, -.13, -.43]), np.array([.575, .375, .325]); rim = lambda az, el, l=0.: (K.spot(c, az, el, l) - c.D.C) / c.k
    def on(x, z, lift): a, b = (x - C0[0]) / R0[0], (z - C0[2]) / R0[2]; k = math.hypot(a, b); m = min(1., .97 / max(k, 1e-6)); n = np.array([a * m, -math.sqrt(max(0., 1 - (k * m) ** 2)), b * m]); p = C0 + n * R0; p[0], p[2] = (p[0], p[2]) if k <= .97 else (x, z); n = n / R0; return p + n / np.linalg.norm(n) * lift
    rows = (((.0, -.482, 1), (.145, -.472, 1), (-.145, -.472, -1), (.292, -.418, 1), (-.292, -.418, -1), (.415, -.315, 1), (-.415, -.315, -1), (.500, -.200, 1), (-.500, -.200, -1)), ((.075, -.555, -1), (-.075, -.555, 1), (.225, -.530, -1), (-.225, -.530, 1), (.365, -.460, -1), (-.365, -.460, 1), (.480, -.350, -1), (-.480, -.350, 1)), ((.0, -.655, 1), (.150, -.640, 1), (-.150, -.640, -1), (.290, -.590, 1), (-.290, -.590, -1)))
    for i, r in enumerate(rows):
        l = (.012, .000, -.010)[i]; g = (1., 1.12, 1.05)[i]
        for x, z, h in r: Q.append(([on(x, z + .020, l - .060), on(x + .020 * h, z - .055 * g, l - .010), on(x + .006 * h, z - .130 * g, l + .006), on(x - .050 * h, z - .165 * g, l + .004)], .060, .094, .058))
    for sg in (1, -1): Q.append(([(sg * .50, -.03, -.12), (sg * .555, -.03, -.24), (sg * .545, -.05, -.37), (sg * .46, -.08, -.46)], .075, .110, .06)); Q.append(([(sg * .49, .10, -.14), (sg * .53, .13, -.27), (sg * .49, .11, -.40), (sg * .39, .04, -.49)], .085, .110, .06)); Q.append(([rim(sg * 86, 26, -.050), rim(sg * 81, 10, .004), rim(sg * 77, -6, .018), rim(sg * 78, -20, .020)], .036, .074, .07)); Q.append(([rim(sg * 90, 20, -.050), rim(sg * 88, 6, -.010), rim(sg * 87, -8, .006), rim(sg * 85, -24, .018)], .034, .064, .06)); Q.append(([(sg * .42, .24, -.18), (sg * .45, .27, -.30), (sg * .39, .26, -.42), (sg * .28, .20, -.48)], .085, .110, .06))
    return K.sculpted(c, 'beard', Q, mat, blend=.034, blobs=[(C0 + [0, .012, 0], R0 * [.93, .95, .88]), ((0, .06, -.38), (.46, .30, .20))], cut=[((0, -.66, mz + .026), (.268, .42, .158))], step=.0125)


def rim_loop(c, shell, line, lift):
    """the edge of a hair_shell()-like cap as a Loop for trim()"""
    a = np.arange(0, 360, 5.); el = np.interp(np.where(a > 180, 360 - a, a), *np.array(sorted(line.items()), float).T); w = np.hanning(9); w /= w.sum(); el = np.convolve(np.r_[el[-4:], el, el[:4]], w, 'valid'); u = K.ball_dir(a, el); q = u * c.head.radius(u)[:, None]; N = c.head.normal(q); W = np.zeros((len(a), len(B.base().order)), np.float32); W[:, B.base().idx['head']] = 1; return B.Loop(c.put(q + N * lift), N, sp.csr_matrix((len(a), len(c.P))), W)


def alder():
    """the old bass: broad and round, dark skin, a high bald forehead under a little wine-red velvet cap with a gold band and a tassel, a great pepper-and-salt beard in
    curls, bushy brows, a ring in one ear, a pine-green coat with brown fur and wooden toggles, a wide belt"""
    hc = (.135, .128, .130); c = kid('alder', dict(height=1.13, head=.392, belly_w=.180, belly_d=.164, belly_front=.010, chest=.84, shoulder_x=.108, hip=.222, hip_x=.060, arm_r=.043, leg_r=.060, shin_r=.048), {**K.HEADS['wide'], **dict(w=1.13, eye_x=.226, eye_r=.152, eye_z=-.010, nose=.066, nose_w=1.30, nose_z=-.140, mouth_z=-.317, mouth_w=.112, mouth_curve=.072, line=.030, line_open=.018, tache=1, open=.74, muzzle=.034, apple=.020, ear_len=.29, ear_w=.18, ear_up=12., brow_z=.215, blush=.86)}, 'chestnut', 'amber', scalp=tuple(v * 1.5 for v in hc)); paler(c, (.41, .172, .086), 1.12, .35); H = c.HH; hz = c.hz
    m = K.soft_hair('hair', hc, (.42, .405, .400), lines=6, rough=.78, spec=.10, sheen=.35); pine = B.cloth('coat', (.012, .100, .048), 'wool'); fur = B.fur_mat('brownfur', (.075, .038, .020), (.27, .155, .085)); wool = K.wool_mat((.20, .105, .055), 'brownwool'); dn = lambda n, l=.009: dict(mat=fur, count=n, length=l, width=.0019, curl=1., lift=.55); w = hz + .066
    tr = legs(c, B.cloth('trousers', (.100, .062, .045), 'corduroy'), 'ankle', -.050, up=.06, offset=.012, folds=.003); t = B.garment(c, 'coat', [('wrist', -.020), ('hem', w - hz - .022), ('neck', .004)], .016, pine, loosen=2, folds=.003); sk = skirt(c, 'coattails', w, hz - .062, .34, .019, waves=.005, mat=pine, over=t, legs=.30); K.fluff(c, 'collar', t.loops['neck'], .026, wool, along=.010, down=dn(3000)); [K.fluff(c, 'cuff' + x, t.loops['wrist.' + x], .019, wool, along=.008, down=dn(1800)) for x in 'LR']; K.fluff(c, 'hem', sk.loops['hem'], .022, wool, along=.004, down=dn(5500))
    seal(c, sk, w - .012, pine); be = B.trim(c, 'belt', B.ring(c, sk, z=w - .020), .024, .008, LEATHER((.065, .030, .014), 'belt'), 'band', lift=.003); buckle(c, 'buckle', 0, w - .020, .076, .066, .0062, (be, sk), GOLD()); placket(c, t, B.cloth('edge', (.006, .042, .021), 'wool'), w, hz + .22, .005); bt = K.boots(c, 'boots', B.leather('boot', (.060, .030, .017)), B.leather('sole', (.035, .022, .016)), shaft=.048, toe=1.04)
    k = Kit(c, 'toggles'); wood = B.simple('wood', (.42, .20, .075), .4, coat=.4); cord = LEATHER((.065, .030, .014), 'belt'); f = Front(t)
    for z in (w + .048, w + .100):
        p, n, _ = f.at(0, z); a = f.at(.044, z)[0]; b_ = f.at(-.044, z)[0]; k.add(*tube(spline([b_ + n * .001, p + n * .006, a + n * .001], 14), .0038, 8), cord, over=t); q = np.linspace(-1, 1, 11); k.add(*tube(np.stack([p + n * .011 + np.array([v * .021, 0, 0]) for v in q]), .0085 * np.sqrt(np.clip(1.02 - q ** 6, .05, 1)), 12), wood, over=t); [k.add(*ball(e + n * .002, .0075, 12, (1, .6, 1)), cord, over=t) for e in (a, b_)]
    k.done()
    line = {0: 64, 50: 62, 62: 46, 72: 20, 82: 10, 97: 9, 106: -16, 112: -34, 135: -46, 180: -50}; K.hair_shell(c, 'hair', line, m, .045, grooves=22, depth=.5, scallop=3., edge=4.); bearded_skin(c, {**line, 78: 8, 82: -14, 97: -36, 106: -43, 112: -46, 135: -50}, 3.)
    L = [S(c, (a, 46, -.02), (a + e * .1, 27, .0), (a + e * .35, -4, .044), (a + e * .7, -33, .070), (a + e, -51 - d, .075)) for a, e, d in ((114, -7, 0), (135, -8, 2), (158, -6, 0), (180, 6, 3), (-158, 8, 1), (-135, 6, 3), (-114, 9, 0))]; K.clumps(c, 'locks', L, np.array([.106, .134, .134, .142, .134, .136, .106]) * H, m, flat=.42, root=.75, tip=1.8)
    curled_beard(c, m); moustache(c, m, ((-.004, -.246, .012), (.072, -.256, .042), (.152, -.264, .048), (.238, -.238, .042), (.304, -.180, .034)), .060)
    cl = {0: 46, 60: 41, 90: 36, 135: 31, 180: 29}; velvet = B.cloth('cap', (.27, .012, .030), 'velvet'); gold = B.cloth('capband', (.62, .34, .05), 'knit', scale=.8); K.hair_shell(c, 'cap', cl, velvet, .060, grooves=0, depth=0., scallop=0., shape=lambda u: .095 * smoothstep(.55, 1., u[:, 2]), edge=14.); B.trim(c, 'capband', rim_loop(c, None, cl, .036), .044 * H, .030 * H, gold, 'band', along=.012 * H)
    q = lambda az, el, l: K.spot(c, az, el, l); top = q(0, 90, .152); k = Kit(c, 'tassel'); g2 = B.cloth('tassel', (.70, .40, .07), 'velvet'); k.add(*ball(top, .034 * H, 20, (1, 1, .7)), g2, 'head'); path = [top + [0, 0, .010 * H], q(40, 78, .172), q(48, 63, .148), q(52, 48, .100), q(54, 39, .098)]; k.add(*tube(spline(path, 30), .0095 * H, 8), g2, 'head'); e = path[-1] - [0, 0, .012 * H]; k.add(*ball(e, .030 * H, 18), g2, 'head'); k.add(*lathe([(.001, -.150 * H), (.036 * H, -.152 * H), (.040 * H, -.140 * H), (.030 * H, -.045 * H), (.015 * H, 0)], 18, None, e), g2, 'head')
    for i, a in enumerate(np.arange(0, 360, 45) + 22.5): u = K.ball_dir(a, 61); star(k, q(a, 61, .145), u, .046 * H, GOLD())
    k.done(); ear_ring(c, 'R', .040, .0085); K.brows(c, m, .042, .108, tilt=5., arch=.026, flat=.75); K.lash_line(c, CLASH(), .050); return finish(c, t, tr, bt)


BUILD = dict(figgy=figgy, sorrel=sorrel, wren=wren, alder=alder)
