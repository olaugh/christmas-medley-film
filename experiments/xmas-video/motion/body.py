"""The rest of the body: where somebody stands or sits, weight, breath, beat, head and eyes, face, idle hands, and the last step that turns wrists into arms."""
import numpy as np
from . import ik, style
from .ik import nrm, mv, tr, rotvec, basis, mat
from .tracks import ease, path, smooth, window, noise, rng, RATE
SPINE = ('spine04', 'spine03', 'spine02', 'spine01'); NECK = (('neck01', .16), ('neck02', .16), ('neck03', .18), ('head', .50))
X, Y, Z = np.eye(3)


class Body:
    """all frames of one character's trunk; the fields are plain arrays that planners add to before `build`"""
    def __init__(s, rig, T, pulse, name):
        n = len(T); s.rig, s.T, s.n, s.pulse, s.name = rig, T, n, pulse, name; s.sit = np.zeros(n); s.seat = np.full(n, rig.meta['seat']); s.shift = np.zeros((n, 3)); s.hip = np.zeros((n, 3)); s.spine = np.zeros((n, 3)); s.neck = np.zeros((n, 3)); s.play = np.zeros(n); s.move = np.ones(n); s.looks = []; s.feet = None; s.breaths = []; s.nod = np.zeros(n)
        s.shrug = np.zeros((n, 2)); s.hang = 0.; s.hold = 0.; s.hold_v = np.zeros(3); s.spread = 0.; s.heave = 1.; s.bow = 1.; s.nod_scale = 1.; s.vary = None; s.calm = 1.; s.near = 0.; s.planted = 0.; s.close = 0.
    def groove(s, amount=1., loud=None):
        """weight, beat and breath, quieter when not playing"""
        st = style.of('body'); H = s.rig.H; T = s.T; r = rng(s.name, 'g'); a = amount * s.move * (.35 + .65 * s.play) * (1 if loud is None else .55 + .75 * loud); stand = 1 - s.sit; late = int(r.integers(0, 3)); bob = np.roll(s.pulse.bob(), late); sw = s.pulse.sway(2., r.random() * .12) + .5 * noise(T, 5.3, s.name, 'w'); sw = smooth(sw, .10)
        mark, lean = bob, sw
        if s.vary is not None: bob, mark, sw, lean = s.differ(bob, sw, late)       # sw: the weight on the feet; lean: what hip, chest and neck do with it
        s.shift[:, 2] -= st.bob * H * a * bob * (.25 + .75 * stand); s.shift[:, 0] += st.sway * H * sw * a * (.35 + .65 * stand); s.hip[:, 1] += np.radians(1.6) * lean * a * stand; s.spine[:, 1] += np.radians(-2.2) * lean * a; s.spine[:, 0] += np.radians(st.lean * .5) * a * (bob - .4) * .8; s.nod += np.radians(st.nod) * a * mark * s.nod_scale
        s.spine[:, 2] += np.radians(st.noise * 1.4) * noise(T, 3.7, s.name, 't'); s.spine[:, 0] += np.radians(st.noise * .7) * noise(T, 4.9, s.name, 'l'); s.neck[:, 1] += np.radians(st.noise * 1.6) * noise(T, 2.9, s.name, 'r') + np.radians(2.) * lean * a
        ph = np.cumsum(1 / (3.9 + .5 * noise(T, 7., s.name, 'b')) / RATE); br = .5 - .5 * np.cos(2 * np.pi * (ph + r.random()))
        for t0, up, dn in s.breaths: w = window(T, [(t0, t0 + .02)], up, dn); br = br * (1 - w) + 1.5 * w
        s.breath = br; s.spine[:, 0] -= np.radians(st.breath) * br; s.shrug += np.radians(1.6) * (s.heave * br)[:, None]
    def differ(s, bob, sw, late):
        """no two bars alike (vary.py): every beat is marked more or less, the weight stays longer on one foot, and in every bar the chest, a shoulder and the head sit a little elsewhere; more of it toward the end of a run of repeats"""
        s.planted = np.maximum(s.planted, s.close); v, T, st = s.vary, s.T, style.of('differ'); pu = s.pulse; k = np.floor(np.where(pu.f > .5, pu.barphase, pu.phase) + .5).astype(int) + 9; u = rng(s.name, 'beat').random(k.max() + 1); u = smooth(np.roll(u[k], late), .03); live = s.move * (.25 + .75 * s.play) * s.calm; chin = np.maximum(np.asarray(s.hold, float), s.near); R = np.radians         # changes where the bob is at rest, half way between two beats
        c, h, w = (live * (1 - .7 * chin) * (1 - .6 * s.planted) * smooth(v.bar(q), .06) for q in ('chest', 'head', 'shoulder')); g = live * v.grow
        s.spine[:, 2] += R(st.twist) * c; s.spine[:, 0] += R(st.chest) * (.6 * c + .5 * v.long('chest') * live * (1 - .7 * chin) * (1 - .8 * s.planted)) + R(st.grow) * g * (1 - .7 * chin); s.spine[:, 1] += R(st.side) * (.5 * w + .6 * v.long('side') * live * (1 - .7 * chin) * (1 - .8 * s.planted))
        s.shrug += R(st.shoulder) * np.stack([w * (1 - .8 * chin), -.7 * w + .3 * c], 1); s.neck += R(st.head) * (np.stack([.4 * h, .7 * h - .4 * w, .8 * h - .3 * c], 1).T * (1 - chin)).T        # chin on a violin, or its neck beside the head (s.near): that shoulder and the head stay, player and instrument move as one
        big = 1 + .25 * g; nod = st.nod[0] + (st.nod[1] - st.nod[0]) * u; new = sw * (1 + st.sway * v.long('sway')) + st.weight * v.long('weight') * live * (1 - .8 * s.sit)          # s.planted: a double bass stands on the floor, its player keeps the distance; s.calm: 0 while an instrument is put away or taken up
        new = new + (sw - new) * s.planted; g0 = (st.beat[0] + (st.beat[1] - st.beat[0]) * u) * big; return bob * (g0 + (1 - g0) * s.planted), bob * (nod * big * (1 - chin) + chin * np.minimum(nod, 1.)), new, sw * chin + new * (1 - chin)
    def build(s, plan=None):
        """root, spine and shoulders; the feet are planted by `legs`"""
        r = s.rig; P = s.P = ik.Pose(r, s.n); st = style.of('body'); hz = r.meta['hip_z']; P.loc = s.shift.copy()
        sit_z = s.seat - r.meta['seat'] + r.meta['ankle_z'] + r.meta['leg'][1]                # the hip joint's height when the thighs are level on a seat of that height
        P.loc[:, 2] += s.sit * (sit_z - hz) - (1 - s.sit) * st.knee * r.H * .5; P.set('root', np.broadcast_to(ik.EYE, (s.n, 3, 3)).copy()); P.turn('root', rotvec(s.hip))
        from scipy.ndimage import minimum_filter1d                       # short legs: the hips come down as far as the farther foot asks, so that both stay on the floor
        leg = sum(r.meta['leg']); low = np.zeros(s.n)
        for x in 'LR': h = P.fk(f'upperleg01.{x}')[:, :3, 3]; f = s.footing(x, plan)[0]; d = np.linalg.norm(f[:, :2] - h[:, :2], axis=1); low = np.minimum(low, f[:, 2] + np.sqrt(np.maximum((st.stretch * leg) ** 2 - d * d, .1 * leg * leg)) - h[:, 2])
        P.loc[:, 2] += smooth(minimum_filter1d(low * (1 - s.sit), 13), .07); P._w = {}                  # who sits is carried by the seat
        for b in SPINE: P.turn(b, rotvec(s.spine / 4))
        for k, x in enumerate('LR'): P.rot(f'clavicle.{x}', s.shrug[:, k])
        return P
    def head(s, world, eyes_at, head_at=None, guard=None):
        """turn neck, head and eyes. world: the character's place (n,4,4); eyes_at (n,3): the point looked at (world); head_at: where the head turns, if that is slower; s.neck adds to it"""
        P, r = s.P, s.rig; n = s.n; iw = ik.inv(world); p = ik.apply(iw, eyes_at); M1 = r.M[r.i['spine01']]; C = P.fk('spine01')[:, :3, :3] @ M1[:3, :3].T; c = ik.apply(P.fk('spine01'), np.broadcast_to(np.linalg.inv(M1)[:3, :3] @ (.5 * (r.head('eye.L') + r.head('eye.R')) - r.head('spine01')), (n, 3)))
        d = nrm((p if head_at is None else ik.apply(iw, head_at)) - c); yaw = np.arctan2(d[:, 0], -d[:, 1]); yaw = yaw * (1 - ease((np.abs(yaw) - np.radians(105)) / np.radians(70))); pit = np.arcsin(np.clip(-d[:, 2], -1, 1)); lim = np.radians(58); yh = smooth(lim * np.tanh(.72 * yaw / lim), .07); ph = smooth(np.clip(.55 * pit, np.radians(-16), np.radians(26) * s.bow), .07); o = np.zeros(n)
        total = rotvec(np.stack([o, o, yh], 1)) @ rotvec(np.stack([ph + s.nod + s.neck[:, 0], o, o], 1)) @ rotvec(np.stack([o, s.neck[:, 1], o], 1)) @ rotvec(np.stack([o, o, s.neck[:, 2]], 1)); v = ik.logvec(total) - ik.logvec(C) * .75; h = np.broadcast_to(np.asarray(s.hold, float), (n,))[:, None]; v = v * (1 - h) + h * (s.hold_v + .12 * v * [1, 1, .6])      # the head comes back level over a leaning trunk; on a chin rest it stays
        v = guard(v) if guard else v                                    # and it keeps off the instrument in hand (rest.guard)
        for b, k in NECK: P.turn(b, rotvec(v * k))
        for x in 'LR':
            B = P.base('eye.' + x); q = ik.apply(ik.inv(B), p); a = np.arctan2(-q[:, 0], q[:, 1]); e = np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1])); m = np.radians(23); P.rot('eye.' + x, m * .8 * np.tanh(e / (m * .8)), 0, m * np.tanh(a / m))      # rolled further, big eyes look sly or cross: only the iris at the lid is left
    def footing(s, x, plan=None):
        """where foot x stands (armature space): place (n,3) and turn (n,3,3)"""
        r = s.rig; H = r.H; k = 'LR'.index(x); sg = 1 - 2 * k; M0 = r.M[r.i[f'foot.{x}']]; b0 = M0[:3, 3].copy(); g = rng(s.name, 'feet'); front = 'LR'[int(g.integers(0, 2))]; yaw = [np.radians(12 + 5 * g.random()) for _ in range(k + 1)][-1] * sg; stand = b0 + [sg * .022 * H, (-.012 if x == front else .018) * H, 0]; hip = r.head(f'upperleg01.{x}'); sp = np.radians(max(4., s.spread)); sitp = np.array([sg * (abs(hip[0]) + r.meta['leg'][0] * np.sin(sp)), hip[1] - r.meta['leg'][0] * np.cos(sp) * .97, b0[2]])
        p = stand * (1 - s.sit[:, None]) + sitp * s.sit[:, None]; p = p + np.outer(np.maximum(0, s.seat - r.meta['seat']) * s.sit * s.hang, Z); R = np.broadcast_to(rotvec(Z * yaw) @ M0[:3, :3], (s.n, 3, 3))
        if plan is not None and plan[k] is not None: w, Pm = plan[k]; p = p * (1 - w[:, None]) + Pm[:, :3, 3] * w[:, None]; R = ik.slerp(R, Pm[:, :3, :3], w)
        return p, R, sp, sg
    def legs(s, plan=None):
        """feet planted (armature space): standing with a little turn-out, or in front of a seat; plan: [(weight (n,), places (n,4,4))] for L, R when they move"""
        P, r = s.P, s.rig; H = r.H; out = {}
        for k, (x, sg) in enumerate((('L', 1), ('R', -1))):
            p, R, sp, sg = s.footing(x, plan)
            out[x] = ik.limb(P, x, p, R, np.array([sg * (.22 + np.tan(sp) * .8), -1., .25]), leg=True, twist=.3, up_twist=.3)
        return out


def idle_hands(rig, P, name, T, sit=None):
    """hands that hang (or lie on the thighs when sitting): {side: (wrist matrices in armature space, angles, elbow direction)}"""
    from .hands import NAT
    out = {}; C = P.fk('spine02') @ np.linalg.inv(rig.M[rig.i['spine02']]); n = P.n; a = rig.arm
    for x, sg in (('L', 1), ('R', -1)):
        S = rig.head(f'upperarm01.{x}'); pm = np.linalg.inv(rig.palm[x]); w = S + a * np.array([sg * .24, -.16, -.93]); R = basis(np.array([-sg * .10, -.18, -1.]), np.array([-sg * .92, .38, 0.])); M = np.broadcast_to(mat(R, np.zeros(3)) @ pm, (n, 4, 4)).copy(); M[:, :3, 3] = w + a * .02 * np.stack([noise(T, 3.1, name, x, k) for k in range(3)], 1); M = C @ M
        if sit is not None and sit.any():
            hip = P.fk(f'upperleg01.{x}')[:, :3, 3]; t = hip + np.array([sg * .012 * rig.H, -rig.meta['leg'][0] * .66, .055 * rig.H]); R2 = basis(np.array([-sg * .25, -1., -.12]), np.array([-sg * .1, .1, -1.])); M2 = np.broadcast_to(mat(R2, np.zeros(3)) @ pm, (n, 4, 4)).copy(); M2[:, :3, 3] += t; M = ik.mixm(M, M2, sit)
        Q = np.broadcast_to(NAT * np.array([1, .55, .5, .6]), (n, 5, 4)) * (1 + .12 * noise(T, 4., name, x, 'f'))[:, None, None]; out[x] = (M, Q.copy(), np.array([sg * .55, .75, -.25]))
    return out
