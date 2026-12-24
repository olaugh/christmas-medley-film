"""The singers, the conductor, and everybody's face: mouth, lids, brows, smile and gaze.   PLAY kinds: voice, baton.   look() and face() are called by plan.Player.bake for every character.
    M = Mouth(character)              M.vowel['a'] = (open, wide, round, smile), the designed poses for this kind of face; M.size(*pose) = how wide and how far open the drawn mouth then is
    p.gaze.append((t0, t1, what, w))  an act's wish to look somewhere: 'conductor', 'left', 'right' (hands), 'contact', 'down', 'audience', 'char:NAME', or a world point (3,) or (n, 3); w = importance"""
import numpy as np
from . import ik, style, body as bd, hands, blinks, vary
from .ik import nrm, mv, tr, rotvec, basis, mat, apply
from .tracks import ease, path, smooth, window, join, noise, rng, RATE, through
X, Y, Z = np.eye(3)


# ---------------------------------------------------------------- the mouth
class Mouth:
    """vowel: the designed poses of this kind of face, as (open, wide, round, smile) of set_mouth. shape() and size(): the drawn line of the mouth (the edge of the lips) for any controls, from its shape keys and the jaw, without drawing anything"""
    def __init__(s, char):
        s.char = char; s.line = next((o for o in char.extras if o and 'mouthline' in o.name and o.data.shape_keys), None); s.ok = s.line is not None; s.snout = char.meta.get('kind') == 'reindeer'; s.vowel = {k: np.array(v, float) for k, v in style.TABLE['voice']['snout' if s.snout else 'poses'][0].items()}
        if s.ok:
            o = s.line; k = o.data.shape_keys.key_blocks; n = len(o.data.vertices); g = lambda q: (lambda a: (q.data.foreach_get('co', a), a.reshape(-1, 3).astype(float))[1])(np.empty(3 * n, 'f')); s.P = g(k[0]); s.K = {q.name: g(q) - s.P for q in k if q.name not in (k[0].name, 'line')}; s.blocks = k; W = np.array(o.matrix_world); s.P = s.P @ W[:3, :3].T + W[:3, 3]; s.K = {a: d @ W[:3, :3].T for a, d in s.K.items()}
            i = o.vertex_groups.find('jaw'); s.w = np.array([next((q.weight for q in v.groups if q.group == i), 0.) for v in o.data.vertices]); b = char.arm.data.bones['jaw']; s.J = np.array(b.matrix_local); s.iJ = np.linalg.inv(s.J)
    def shape(s, open=0., wide=0., round=0., smile=0.):
        """the line's points (armature space) for these controls of set_mouth, which stays the only one to know what they mean"""
        c = s.char; c.set_mouth(open, wide, round, smile); P = s.P + sum(s.blocks[k].value * d for k, d in s.K.items()); pb = c.arm.pose.bones['jaw']; R = np.eye(4); q = pb.rotation_quaternion if pb.rotation_mode == 'QUATERNION' else pb.rotation_euler.to_quaternion(); R[:3, :3] = np.array(q.to_matrix()); Q = apply((s.J @ R @ s.iJ)[None], P); return P + (Q - P) * s.w[:, None]
    def size(s, *controls):
        """outer width and the clear gap in the middle, seen from the front (metres), and how far the corners stand above the middle of the gap, over the width"""
        P = s.shape(*controls); x = P[:, 0] - .5 * (P[:, 0].max() + P[:, 0].min()); W = np.ptp(P[:, 0]); z = np.sort(P[np.abs(x) < .09 * W, 2]); d = np.diff(z); i = int(d.argmax()); return W, float(d[i]), float((P[np.abs(x) > .46 * W, 2].mean() - .5 * (z[i] + z[i + 1])) / W)


from . import acts
from .acts import Act, hand_size
def spot(show, x, y, up):
    """a point `up` metres over the floor or riser at x, y (world)"""
    import stage_plan as SP
    z = SP.floor_z(x, y); return np.array([x, y, (z or 0.) + up])
def face_of(show, name, t=0.):
    """about where somebody's face is (world), from the cast alone, so that it does not matter who else is loaded"""
    st = style.TABLE['gaze']['faces'][0]; c = next(c for c in show.C['characters'] if c['name'] == name); r = next((r for r in show.C['roles'] if r['char'] == name and r['t0'] - 2 <= t <= r['t1'] + 2), None); p = (r['place'] if r else c['home'])['pos']; q = spot(show, *p, st[c['kind']] - (.25 if r and r['instrument'] in ('piano', 'organ', 'drumkit', 'cello', 'violin', 'viola') else 0.)); q[2] += show.podium_z if name == 'santa' else 0.; return q


# ---------------------------------------------------------------- arms beside a round body
class Round(Act):
    """for hands that hold nothing big: where the belly, coat, beard and head are, so that hands and elbows stay outside"""
    def forearm(s, x, w, pole):
        """direction from the elbow to the wrist when the wrist is at w (n, 3)"""
        S = s.sub().fk(f'upperarm01.{x}')[:, :3, 3]; l1, l2 = s.rig.meta['arm']; d = w - S; D = np.clip(np.linalg.norm(d, axis=1), .1 * l1, .998 * (l1 + l2)); u = nrm(d); pole = np.broadcast_to(pole, u.shape); pp = nrm(pole - u * (pole * u).sum(1, keepdims=True)); c = (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D); return nrm(u * (D - l1 * c)[:, None] - pp * (l1 * np.sqrt(np.maximum(0, 1 - c * c)))[:, None])
    def relax(s, x, M, H, pole, k):
        """turn a free hand about its own middle by the share k towards the line of the forearm, so that the wrist need not bend"""
        W = M @ H; f = smooth(s.forearm(x, W[:, :3, 3], pole), .04); y = mv(W[:, :3, :3], np.broadcast_to(s.rig.palm[x][:3, 1], (len(M), 3))); return mat(rotvec(ik.logvec(ik.swing(y, f)) * k) @ M[:, :3, :3], M[:, :3, 3])
    def around(s, P, room):
        """how far points stand outside the head, beard, belly and coat (less `room`), and the way out"""
        from scipy.ndimage import map_coordinates, maximum_filter, gaussian_filter
        rig = s.rig
        if not hasattr(s, 'prof'):
            f = np.vstack([s.p.cloud['head'], s.p.cloud['torso']]); s.zz = zz = np.linspace(f[:, 2].min(), f[:, 2].max(), 24); s.axis = c = np.array([0., rig.head('spine01')[1]]); a = np.arctan2(f[:, 0] - c[0], -(f[:, 1] - c[1])); r = np.hypot(f[:, 0] - c[0], f[:, 1] - c[1]); G = np.zeros((24, 25)); np.maximum.at(G, (np.clip(np.searchsorted(zz, f[:, 2]), 0, 23), np.clip(np.rint((a + np.pi) / (2 * np.pi) * 24).astype(int), 0, 24)), r); G[:, 0] = G[:, 24] = np.maximum(G[:, 0], G[:, 24]); s.prof = gaussian_filter(maximum_filter(G, (3, 3)), .7); s.iC = ik.inv(s.sub().fk('spine01') @ np.linalg.inv(rig.M[rig.i['spine01']]))
        L = apply(s.iC, P); a = np.arctan2(L[:, 0] - s.axis[0], -(L[:, 1] - s.axis[1])); r = np.hypot(L[:, 0] - s.axis[0], L[:, 1] - s.axis[1]); R = map_coordinates(s.prof, [np.clip((L[:, 2] - s.zz[0]) / (s.zz[1] - s.zz[0]), 0, 23), (a + np.pi) / (2 * np.pi) * 24], order=1, mode='nearest'); return r - R - room, np.stack([np.sin(a), -np.cos(a), 0 * a], 1), L
    def clear(s, P):
        """keep a hand in front of the head, beard and belly: pushed out along the way it already stands from the body's axis"""
        d, u, L = s.around(P, .055 * s.rig.H); k = .02 * s.rig.H; return apply(ik.inv(s.iC), L + u * smooth(k * np.log1p(np.exp(np.clip(-d / k, -30, 30))), .03)[:, None])
    def elbow(s, E): d = s.around(E, style.of('conductor').elbow_room * s.rig.H)[0]; return (np.maximum(0, -d) / (.02 * s.rig.H)) ** 2
    def front(s, z):
        """how far forward the clothes are at the height z (armature space, y)"""
        f = s.p.cloud['torso']; y0 = s.rig.head('spine03')[1]; m = (np.abs(f[:, 0]) < .08 * s.rig.H) & (np.abs(f[:, 2] - z) < .05 * s.rig.H) & (f[:, 1] < y0); return float(np.percentile(f[m, 1], 4)) if m.sum() > 5 else s.rig.meta['belly_front']


# ---------------------------------------------------------------- singers
class Voice(Round):
    """A phrase first, its syllables second. breath -> chest and head lift -> the line -> release, and only there a smile.
    Four curves make the mouth, each with its own keys and softness: opening, width, roundness, smile (-1 = corners at rest, see Character.set_mouth). The poses are few and designed (style 'voice' poses / snout).
    What the phrase does to chest, head, brows, lids, gaze, weight and hands depends on the section (s.quiet, s.drive, s.joy: 0..1 over time) and on who sings (style 'choir')."""
    def __init__(s, p, q):
        super().__init__(p, q); s.st = style.of('voice'); s.g = rng(p.name, 'voice'); s.M = p.mouthfit = getattr(p, 'mouthfit', None) or Mouth(p.char); N = sorted(q.notes, key=lambda n: n['t']); s.N = [n for i, n in enumerate(N) if not i or n['t'] - N[i - 1]['t'] > .02]; s.lines, s.phrases = [], []; who = style.TABLE['choir']; s.me = who[p.name][0] if p.name in who else list(who.values())[int(s.g.integers(0, len(who)))][0]; s.k = list(who).index(p.name) if p.name in who else 0
        for i, n in enumerate(s.N):                                       # a line: notes without a rest between them; a phrase: from one breath to the next; a word: from one near-closure to the next; a slur: a new note, the same vowel
            q0 = s.N[i - 1] if i else None; slow = n['end'] - n['t'] > 1.3; new = not s.lines or n['t'] - q0['end'] > s.st.rest; n['slur'] = not new and not n['cons'] and n['vowel'] == q0['then'] and not (q0['cons'] == 'j' and n['vowel'] == 'a') and not slow; n['word'] = new or not n['slur'] and (n['cons'] in ('g', 'n', 'm', 'd', '') or slow and n['end'] - n['t'] > 1.9)
            if new: s.lines.append([])
            if new or n['word'] and n['t'] - s.phrases[-1][0]['t'] > s.st.phrase or n['end'] - n['t'] > 3.: s.phrases.append([])
            s.lines[-1].append(n); s.phrases[-1].append(n)
        for n in s.N: h = n['end'] - n['t']; n['weight'] = float(np.interp(h, [.10, .28, .60, 1.], [.35, .72, .95, 1.])) if n['vowel'] != 'u' else float(np.interp(h, [.10, .28, .5], [.6, .92, 1.]))       # weak and fast syllables are passed through half way; the small round oo needs nearly all of its pose to be seen
        s.moods()
    def moods(s):
        """how quiet, how driven, how joyful the music is where this voice sings, from section and loudness"""
        T = s.T; t, v = [], []
        for n in s.N: g = float(np.clip((n['vel'] - 48) / 62, 0, 1)); x = dict(joy=(0, 0, 1), end=(0, 0, 1), carol=(0, 1, 0), tag=(0, .75, .25)).get(n['sec'], (1 - g, .55 * g, .25 * g)); t += [n['t'], n['end']]; v += [x, x]
        s.quiet, s.drive, s.joy = smooth(np.stack([np.interp(T, t, np.array(v)[:, k]) for k in range(3)], 1), .45).T; s.grow = 1 - s.quiet
    def toward(s, t, deg, up):
        """a point 9 m away at the bearing deg (0 = to the front of the stage, below 0 = to the left of the picture seen from the front), `up` metres over the singer's eyes: the hall and the sky over it, not the lens"""
        p = s.p; q = p.pos[int(t * RATE)]; a = np.radians(deg); return q + np.array([9 * np.sin(a), -9 * np.cos(a), .80 * p.rig.H + up])
    def bearing(s, name):
        q = {c['name']: c['home']['pos'] for c in s.p.show.C['characters']}; d = np.array(q[name]) - q[s.p.name]; return float(np.clip(np.degrees(np.arctan2(d[0], -d[1])), -42, 42))
    def late(s, x): return np.interp(s.T - s.me['late'], s.T, x)            # everybody in their own time: body and brows. In the mouth only closures and releases differ (mouth()), never the vowel on the beat
    def body(s):
        T, st, me, p, B, g = s.T, s.st, s.me, s.p, s.p.body, s.g; own = window(T, [(s.q.a, s.q.b)], .5); sing = window(T, [(L[0]['t'], L[-1]['end']) for L in s.lines], .6, .9); B.play = np.maximum(B.play, sing); s.mouth(); H = p.rig.H; Q, D, J = s.quiet, s.drive, s.joy; R = np.radians
        chest, lift, arc, turn, lids, up, inner, frown = (np.zeros(len(T)) for _ in range(8)); side = np.zeros(len(T)); ph = s.phrases; tilt = [(-9., 0.)]
        for i, L in enumerate(ph):
            a, e = L[0]['t'], L[-1]['end']; room = a - (ph[i - 1][-1]['end'] if i else -9.); q, d, j = (float(np.interp(a + .3, T, x)) for x in (Q, D, J)); full = room > st.rest; b = min(st.breath * (.85 + .35 * g.random()) * (1.25 if q > .6 else 1.), .85 * room) if full else st.catch * (.9 + .4 * g.random()); take = full or (i + me['breath']) % 2 == 0 or q > .5; k = 1. if full else .55 if take else 0.
            x = k * np.where(T < a - .03, ease((T - a + b) / (b - .03)), 1 - .85 * ease((T - a) / max(1., .85 * (e - a)))) * (T < e + .9) * (1 - ease((T - e) / .8)); chest = np.maximum(chest, x); lift = np.maximum(lift, k * window(T, [(a - .05, a)], b, .7)); arc += window(T, [(a + .35 * (e - a), a + .6 * (e - a))], .35 * (e - a) + .01, .4 * (e - a) + .01)
            s0 = me['side'] * (1 if i % 2 == 0 or g.random() < .35 else -1); m = me['tilt'] * (st.tilt_quiet * q + st.tilt_drive * d + st.tilt_joy * j) * (.8 + .4 * g.random()); w = .5 if q > .5 else .28; tilt += [(a - w, tilt[-1][1]), (a + w + me['late'], s0 * m), (max(a + w + .1, e - w), s0 * m * .75)]
            p.gaze.append((a - b - .25 + .2 * g.random(), a + .30 + .5 * g.random(), 'conductor', 2.6)); role = (i + s.k) % 4; t = a + .55 + .30 * ((3 * s.k + i) % 5); room_ = e - .15 - t; y0 = p.yaw[int(a * RATE)]     # in the line everybody has a look of their own, at their own moment: two stay with the conductor, the others look to the listeners, to a friend, or into the distance
            if room_ > .7:
                if role == 1 or role == 3 and q < .45 or role == 2 and me['mate'] is None: p.gaze.append((t, t + min(room_, 1.6 + 1.2 * g.random()), s.toward(a, st.house[0] + st.house[1] * g.random(), .2), 2.4))
                elif role == 2: p.gaze.append((t, t + min(room_, 1.1 + .5 * g.random()), s.toward(a, s.bearing(me['mate']), -.7), 2.4))       # past the friend's face, not down at it: from the back row that would close the eyes and hide the mouth
                elif role == 3:
                    n_ = min(room_, st.dream * (.75 + .25 * g.random())); p.gaze.append((t, t + n_, s.toward(a, st.far[0] + st.far[1] * me['side'], 1.1), 2.4))
                    if me['closed'] and n_ > 1.5: lids = np.maximum(lids, .97 * window(T, [(t + .45, t + .45 + min(st.closed, n_ - 1.1))], .36, .42))
            if me['hands'] == 'folder' and i % 3 == me['breath']: t = a + (e - a) * (.40 + .2 * g.random()); p.gaze.append((t, t + .55, p.pos[int(a * RATE)] + np.array([np.sin(p.yaw[int(a * RATE)]) * 1.1, -np.cos(p.yaw[int(a * RATE)]) * 1.1, .55 * H]), 2.5))      # over the folder's edge, not into it: a steep look hides the face and seems sulky
            if full and i + 1 < len(ph) or i + 1 == len(ph) or ph[i + 1][0]['t'] - e > st.rest: p.blinks = getattr(p, 'blinks', []) + [e + .30 + .35 * g.random()]
            elif g.random() < .4: p.blinks = getattr(p, 'blinks', []) + [a - .16 + .1 * g.random()]
        hit = np.zeros(len(T))
        for n in s.N:                                                      # accents: a small nod and a give in the knees, brows up with it; not everybody on every one
            d = float(np.interp(n['t'], T, D + J)); big = n['weight'] > .9 and n['word'] or n['end'] - n['t'] > .9
            if d > .3 and big and g.random() < me['accent']: x = T - n['t'] - me['late']; hit = np.maximum(hit, d * (.7 + .5 * g.random()) * np.where(x < 0, ease((x + .13) / .13), np.exp(-np.clip(x, 0, None) / .20)))
            if n['end'] - n['t'] > .9: up += .35 * (D + J) * window(T, [(n['t'] + .1, n['end'] - .2)], .2, .4)
        pu = p.show.pulse; bars = np.where(Q > .5, 2., 2.); ph0 = me['phase']; sw = np.sin(2 * np.pi * (pu.barphase / 2 + ph0)); beat = pu.bob(); beat = s.late(beat); sw = smooth(sw, .12); quick = np.sin(np.pi * (pu.phase * (1 - pu.f) + pu.barphase * pu.f + round(2 * ph0)))        # quick: from side to side, one side a beat
        S = me['sway'] * sing; B.shift[:, 0] += H * S * sw * (st.sway_quiet * Q + st.sway_drive * D + st.sway_joy * J); B.hip[:, 1] += R(1.4) * S * sw * (Q + D + J); B.spine[:, 1] -= R(2.4) * S * sw * (.8 * Q + .7 * D + 1.1 * J); B.shift[:, 2] -= H * sing * me['bounce'] * (st.bounce_drive * D + st.bounce_joy * J) * beat; B.shift[:, 2] -= .006 * H * hit
        chest, lift, arc, hit = (s.late(x) for x in (chest, lift, arc, hit)); B.spine[:, 0] += R(-st.chest * chest + st.lean * s.grow * sing + 1.6 * hit); B.shrug += R(st.shoulder * chest + 1.5 * lift)[:, None]; B.shift[:, 2] -= .011 * H * sing * np.minimum(1., .6 + .4 * me['sway'] + .3 * J); B.heave = 1 - .8 * own
        t2 = smooth(path(T, tilt + [(T[-1] + 9, 0.)]), .10); s.tilt = t2; B.neck[:, 0] += R(-st.head_breath * lift - st.head_arc * arc * (.7 + .3 * J) + st.tuck * Q * sing + st.nod * hit); B.neck[:, 1] += R(t2 + me['side'] * st.rock * me['bounce'] * quick * sing * smooth(J + .45 * D, .2)); B.neck[:, 2] += R(-.35 * t2)
        B.neck += R(st.drift) * np.stack([noise(T, 2.3, p.name, 'vx') * .7, noise(T, 3.1, p.name, 'vy'), noise(T, 2.7, p.name, 'vz')], 1) * own[:, None]; gr = me['bounce'] * (st.groove_quiet * Q + st.groove_drive * D + st.groove_joy * J); gw = window(T, [(s.q.a, s.q.b)], 1.2); p.groove = np.broadcast_to(p.groove, T.shape) * (1 - gw) + gr * gw
        k = window(T, [(L[0]['t'] - .5, L[-1]['end']) for L in s.lines], .5, 1.1); lids = np.maximum(lids, me['lid'] * (Q + .35 * D) - .04 * J - .5 * me['lid'] * np.clip(lift, 0, 1) * Q); up = np.clip(st.brow_quiet * Q + st.brow_drive * D + st.brow_joy * J + .5 * lift + .35 * hit + up + .10 * noise(T, 3.3, p.name, 'vb') + .15 * arc, 0, 1) * me['brow']; inner = np.clip(me['inner'] * (Q + .3 * D) * (.7 + .5 * arc), 0, 1); frown = st.frown * D * (1 - .7 * lift) * me['frown']
        p.act_face = dict(w=k, lids=s.late(lids), up=up, inner=inner, frown=frown, squint=(st.eyes_quiet * Q + st.eyes_drive * D + st.eyes_joy * J) * (.6 + .5 * me['warm']) * k, quiet=s.quiet)
    def mouth(s):
        T, st, p, g, me = s.T, s.st, s.p, s.g, s.me; V = s.M.vowel; O, S = [(-9., 0.)], [(-9., np.zeros(2))]; done = -9.; amp = lambda n: (st.amp_quiet + (1 - st.amp_quiet) * np.clip((n['vel'] - 40) / 60, 0, 1)); s.check = []
        def add(K, t, v): K.append((max(t, K[-1][0] + .004), v))
        def pose(v, n, before):
            """opening and (width, roundness) of a vowel in this syllable: a weak one goes only part of the way from the shape before it"""
            c, k = V[v], n['weight']; o = c[0] * (amp(n) if v in 'aoe' else .5 + .5 * amp(n)) * (.45 + .55 * k); own = np.clip(c[1:3] + (np.array([min(0., me['wid']), me['rnd']]) if c[1] > .5 or c[2] > .5 else np.array([max(0., me['wid']), max(0., me['rnd'])])), 0, 1); return o * me['size'], before + (own - before) * k
        def close_(n, h0):
            """before the note n: how long the mouth takes to close, and how long before the note it is closed. Everybody closes a little differently; opened on the note they all are"""
            h = n['end'] - n['t']; return min(.5 * h0, st.fall + .05 * np.interp(h, [.28, 1.3], [0, 1])), .030 + me['early'] + (.012 if n['cons'] == 'm' else 0.)
        for L in s.lines:
            a, e = L[0]['t'], L[-1]['end']; room = a - done; up = min(st.breath, .8 * room); slow = L[0]['end'] - a > 1.3; o0, s0 = pose(L[0]['vowel'], L[0], np.zeros(2)); half = .5 * s0; inh = st.inhale * (.75 if slow else 1.); add(O, a - up, 0.); add(O, a - .16 - .2 * up, inh); add(O, a - .11, inh); add(S, a - up, np.zeros(2)); add(S, a - .30 * up - .10, half); o_, s_ = inh, half
            for i, n in enumerate(L):
                t, h = n['t'], n['end'] - n['t']; nx = L[i + 1] if i + 1 < len(L) else None; o0, s0 = pose(n['vowel'], n, s_); o1, s1 = pose(n['then'], n, s0); slow = h > 1.3; c = n['cons']; quick = np.interp(h, [.28, 1.3], [0, 1])
                rise = .035 + me['rise'] + .085 * quick; fall, lead = close_(n, L[i - 1]['end'] - L[i - 1]['t'] if i else .3); same = i > 0 and not c and n['vowel'] == L[i - 1]['then']; form = .10 + .10 * quick        # the lips form the vowel before it sounds, the jaw opens with it
                if n['slur']: add(O, t - .05, o_); add(O, t + .06, o0); add(S, t - .06, s_); add(S, t + .05, s0)
                else:
                    dip = 0. if c == 'm' else (max(st.same, me['between']) if same else me['between'] if n['word'] else max(st.within, me['between'])) * min(o_, o0) if i or c else o_ * .5; tc = t - lead; add(O, tc - fall, o_); add(O, tc, dip); add(O, tc + (.022 if c == 'm' else .004), dip); add(O, t + rise, o0); mid = s_ + (s0 - s_) * .5; lip = dict(r=np.array([0., .55]), j=np.array([.45, 0.])).get(c)
                    add(S, t - form - .07, s_)
                    if lip is not None and i: add(S, t - .06, mid * .4 + lip * .6 * n['weight'])
                    add(S, t + (.0 if lip is None else .03), s0)
                stop = (nx['t'] - sum(close_(nx, h)) - .004 if nx and not nx['slur'] else nx['t'] - .06 if nx else e - .03)
                if n['then'] != n['vowel']:
                    if h > st.back: add(O, t + .30 * h, o0); add(O, t + .62 * h, o1); add(O, t + .72 * h, o1); add(O, stop, o0); add(S, t + .28 * h, s0); add(S, t + .60 * h, s1); add(S, t + .74 * h, s1); add(S, stop, s0); o_, s_ = o0, s0
                    elif h > st.through: add(O, t + .25 * h, o0); add(O, t + .80 * h, o1); add(O, stop, o1 * .92); add(S, t + .20 * h, s0); add(S, t + .72 * h, s1); add(S, stop, s1); o_, s_ = o1 * .92, s1
                    else: add(O, t + .48 * h, o0); add(O, t + .82 * h, o1); add(O, stop, o1); add(S, t + .42 * h, s0); add(S, t + .78 * h, s1); add(S, stop, s1); o_, s_ = o1, s1
                else: ease_ = 1 - .14 * np.interp(h, [.5, 1.5], [0, 1]); add(O, stop, o0 * ease_); add(S, stop, s0); o_, s_ = o0 * ease_, s0
                s.check.append((t + min(.10, .3 * h), n['vowel'], n['weight']))
            close = (st.close_quiet if L[-1]['end'] - L[-1]['t'] > 3 or s.quiet[int(e * RATE)] > .4 else st.close) * (.9 + .3 * g.random()); e_ = e + me['off'] * (1. if s.quiet[int(e * RATE)] > .4 else .6); add(O, e_ - .02, o_); add(O, e_ - .02 + close, 0.); add(S, e_, s_); add(S, e_ + close + .10, np.zeros(2)); done = e
        n = len(T); O.append((T[-1] + 9, 0.)); S.append((T[-1] + 9, np.zeros(2))); w = window(T, [(L[0]['t'] - min(st.breath, .8 * (L[0]['t'] - (s.lines[k - 1][-1]['end'] if k else -9.))) - .04, L[-1]['end'] + .16) for k, L in enumerate(s.lines)], .32, st.smile_after); M = np.zeros((n, 5)); M[:, 0] = smooth(path(T, O), st.soft_open); M[:, 1:3] = smooth(path(T, S), st.soft_shape)
        rest = (st.corners_quiet * s.quiet + st.corners_drive * s.drive + st.corners_joy * s.joy) / np.maximum(.2, s.quiet + s.drive + s.joy); rest = rest - st.warm * me['warm'] * (1 + s.joy); rest = rest + (1 - rest) * .75 * np.clip(M[:, 2], 0, 1); M[:, 3] = -rest * w * (st.snout_corners if s.M.snout else 1.); M[:, 4] = w; p.mouth = getattr(p, 'mouth', 0) + M
    def hands(s):
        """'folded' before the belly (they rise to the chest on a tender line and open towards a climax), 'folder': an open choir folder; 'heart': one hand on the chest that opens to the listeners now and then, 'sides': hanging and swinging with the beat"""
        p, rig, P, st, me, T, i = s.p, s.rig, s.p.P, s.st, s.me, s.T, s.i; n = len(i); arm = rig.arm; C = s.frame('spine03'); sh = .5 * (rig.head('upperarm01.L') + rig.head('upperarm01.R')); r = rig.rad['L', 3]; L = hand_size(rig); J, Q, D = s.joy[i], s.quiet[i], s.drive[i]; sing = window(T, [(a[0]['t'] - .3, a[-1]['end']) for a in s.lines], .8, 1.)[i]; big = s.late(window(T, [(a['t'] + .1, a['end'] - .2) for a in s.N if a['vel'] > 88 and a['end'] - a['t'] > .9], .35, .5))[i]
        flat = np.radians(np.array([[8, 5, 10, 12], [2, 16, 20, 10], [0, 20, 24, 12], [-2, 24, 26, 14], [-4, 26, 28, 14]], float)); under = np.radians(np.array([[4, 0, 8, 8], [0, 8, 12, 8], [0, 9, 14, 8], [0, 10, 14, 8], [0, 12, 14, 8]], float)); open_ = np.radians(np.array([[-10, 0, 8, 8], [5, 8, 12, 8], [1, 11, 15, 9], [-3, 14, 18, 10], [-7, 17, 20, 11]], float))
        def lay(x, at, y, z):
            """a hand whose palm's middle is at `at` ((3,) or (n, 3)), fingers along y, palm towards z; it rides on the chest and is never quite still"""
            M = np.broadcast_to(mat(basis(np.array(y, float), np.array(z, float)), np.zeros(3)) @ np.linalg.inv(rig.palm[x]), (n, 4, 4)).copy(); M[:, :3, 3] += np.asarray(at) + r * .25 * np.stack([noise(s.t, 2.9, 'choir', p.name, j) for j in range(3)], 1); return C @ M
        def put(x, W, Q_, out): s.set(x, W, Q_ * (1 + .05 * noise(s.t, 3.7, p.name, x))[:, None, None], s.swivel(x, W, mv(C[:, :3, :3], np.array(out, float)), avoid=s.elbow))
        still = lambda q: np.broadcast_to(q, (n, 5, 4)).copy(); zz = lambda k: sh[2] - k * arm; lo, hi = zz(me['low']), zz(me['high']); up = smooth(np.clip(.9 * Q * me['heart'] + .55 * big * (D + J), 0, 1) * sing, .25); yl, yh = s.front(lo), s.front(hi); base = np.stack([0 * up, yl + (yh - yl) * up - .30 * L * up * (1 - up), lo + (hi - lo) * up], 1); beat = s.late(p.show.pulse.bob())[i] * J * sing * me['bounce']; base[:, 2] += .035 * arm * beat
        if s.me['hands'] == 'folded': part = .20 * L * smooth(big * J, .15); put('L', lay('L', base + np.stack([.30 * L + part, 0 * part - .9 * r, 0 * part], 1), [-1., -.12, -.12], [.10, 1., .25]), still(under), [.8, .35, -.6]); put('R', lay('R', base + np.stack([-.42 * L - part, 0 * part - 4.1 * r, .10 * L + 0 * part], 1), [1., -.05, -.22], [.05, 1., -.1]), still(flat), [-.8, .35, -.6])
        elif s.me['hands'] == 'folder':                                    # below the chin, never before the face; it lies lower between the lines, and eyes go down to it now and then (body)
            w, h = st.folder[0] * rig.H, st.folder[1] * rig.H; z = zz(.50) + .06 * arm * smooth(sing, .1) + .05 * arm * up + .5 * (base[:, 2] - lo - (hi - lo) * up); y = s.front(zz(.55)) - .62 * h - 2.2 * r; a = np.radians(st.folder[2] + 10 * (1 - sing)); o = 0 * z; N = np.stack([o, np.cos(a), np.sin(a)], 1); U = np.stack([o, -np.sin(a), np.cos(a)], 1); O = np.stack([o, y + o, z], 1); F = mat(np.stack([np.broadcast_to(-X, (n, 3)), U, N], 2), O); key = s.key + '.folder'; p.show.prop(key, 'folder', w, h); s.carry(key, C @ F); under_ = np.radians(np.array([[-6, 0, 14, 10], [4, 10, 12, 8], [1, 10, 12, 8], [-2, 10, 12, 8], [-5, 12, 12, 8]], float))
            for x, sg in (('L', 1), ('R', -1)): pm = np.linalg.inv(rig.palm[x]); q = mat(basis(np.array([sg * .55, .84, 0.]), np.array([0, 0, 1.])), np.array([-sg * (.5 * w - .10 * L), -.22 * h, -.006 - 1.0 * r + (.5 * w - .10 * L) * .158])) @ pm; put(x, C @ F @ q, still(under_), [sg * .8, .35, -.6])
        elif s.me['hands'] == 'heart':
            zc = zz(me['high']); W = lay('R', [.10 * L, s.front(zc) - 1.1 * r, zc], [1., -.10, .42], [.10, 1., .05]); w = np.zeros(len(T)); g = rng(p.name, 'give')
            for k, a in enumerate(s.phrases):                                # it opens on some lines, never on a quiet one
                j = float(np.interp(a[0]['t'], T, s.joy + .7 * s.drive))
                if j > .5 and (k + me['breath']) % 2 == 0: w = np.maximum(w, window(T, [(a[0]['t'] + .3, a[-1]['end'] - .5)], .6, .7))
            w = s.late(w)[i]; z = zz(.40); G = lay('R', np.stack([-.13 * rig.H + 0 * w, s.front(z) - .16 * arm + 0 * w, z + .05 * arm * beat + .05 * arm * big], 1), [-.10, -.62, .78], [.62, -.05, .42]); W = ik.mixm(W, G, w); q = still(flat); q += (open_ - q) * w[:, None, None]; put('R', W, q, [-.8, .35, -.6])
        else:
            for x, sg in (('L', 1), ('R', -1)): m = s.p.H[x][0]; v = np.sin(np.pi * p.show.pulse.phase * (1 - p.show.pulse.f) + np.pi * p.show.pulse.barphase * p.show.pulse.f)[i]; v = sg * smooth(v, .06) * sing * (st.swing * J + .5 * st.swing * D); m[i, 1, 3] -= arm * v; wing = J * smooth(sing, .3) * (.65 + .35 * beat); m[i, 2, 3] += arm * (.35 * np.abs(v) + .10 * up + .16 * wing); m[i, 0, 3] += sg * arm * (.06 * up + .22 * wing)        # joyful: the arms come away from the body and bounce
    def measure(s):
        """at each syllable: does the mouth stand in the pose of its own vowel? The distance to that pose, less the distance to the nearest other one (below 0 = its own is nearest), for the syllables that are not passed through"""
        F = s.p.facec; V = {v: s.M.vowel[v][:3] for v in 'aeiou'}; t, e = [], []
        for x, v, w in s.check:
            if w < .7: continue
            q = F[int(round(x * RATE)), :3]; d = {k: float(np.linalg.norm((q - c) * [.6, 1, 1])) for k, c in V.items()}; t.append(x); e.append(d[v] - min(c for k, c in d.items() if k != v))
        return dict(vowel=(np.array(t), np.array(e)))


# ---------------------------------------------------------------- the conductor
def per_bar(S): return 1 if S['bpm'] > 130 else 2 if S['meter'][1] == 8 else S['meter'][0]         # e:cast-guide 4 1 2 4 1 4: fast three goes in one, six eighths in two
class Baton(Round):
    """right hand: the pattern, one low turn (ictus) on every beat that is shown. Left hand: at rest before the belly; cues, swells, the hold and its cut-off"""
    def __init__(s, p, q):
        super().__init__(p, q); s.st = style.of('conductor'); s.vary(); I = p.show; s.inst = I.tool(s.key, 'baton', 0, max(.9, hand_size(s.rig) / .100)); s.score()
    def vary(s):
        """no bar is beaten like the one before (OWNER 20:10): larger or smaller, nearer or farther, the elbow in or out; one value a bar and a slow drift, the same cause for hand, elbow and baton"""
        v = vary.of(s.p); s.big, s.open, s.fwd = (np.clip(.65 * v.bar(k) + .4 * v.long(k), -1.1, 1.1) for k in ('big', 'open', 'fwd')); s.v = v; s.vs = style.of('conductor_vary')
    def score(s):
        """what there is to conduct, read from the parts: beats, entrances, swells, holds"""
        P, C, T = s.p.show.P, s.p.show.C, s.T; st = s.st; B = P['beats']; s.beats = []; S = P['sections']; bt = np.array([b['t'] for b in B]); allp = [(k, n) for k, L in P['parts'].items() for n in L]
        s.final = max(n['t'] for _, n in allp); s.final = float(bt[np.argmin(np.abs(bt - s.final))]); s.off = float(np.median([n['end'] for k, n in allp if n['t'] > s.final - .03 and n['end'] - n['t'] > .15])); s.holds = []
        for b in B:                                                       # a hold: nearly everybody strikes one long note together and nothing moves
            d = np.median(np.diff(bt)[max(0, b['i'] - 2):b['i'] + 2]); L = [(k, n) for k, n in allp if abs(n['t'] - b['t']) < .09 and n['end'] - n['t'] > st.hold_beats * d]
            if len({k for k, _ in L}) >= st.hold_parts and (not s.holds or b['t'] > s.holds[-1][1]): s.holds.append((b['t'], float(np.median([n['end'] for _, n in L])), d))
        for i, b in enumerate(B):
            q = S[next(k for k, x in enumerate(S) if x['name'] == b['section'])]; k = per_bar(q); j = b['beat'] - B[0]['beat'] if k > 1 else 0
            if k == 1 and not b['down'] or any(a + .01 < b['t'] < e - .6 * d for a, e, d in s.holds) or b['t'] > s.final + .05: continue
            t = s.final if abs(b['t'] - s.final) < .1 else b['t']; s.beats.append((t, k, int(j) % k, b['section']))
        G = []; E = {}
        for r in C['roles']:
            for a, b in r['spans']: E.setdefault(r['char'], []).append((a, b, r['part']))
        for c, L in E.items():
            L.sort(); last = -99.
            for a, b, part in L:
                if a - last > st.cue_rest: G.append((a, c, part))
                last = max(last, b)
        s.cues = []
        for a, c, part in sorted(G):
            if s.cues and a - s.cues[-1]['t'] < .45: s.cues[-1]['who'].append((part, c))
            else: s.cues.append(dict(t=a, who=[(part, c)]))
        keep = []
        for q in s.cues:
            q['n'] = len(q['who']); F = {c: face_of(s.p.show, c, q['t']) for _, c in q['who']}; lead = next((c for k in st.lead_parts for part, c in q['who'] if part == k), q['who'][0][1]); q['at'] = np.mean(list(F.values()), 0) if q['n'] > 4 else F[lead]; q['who'] = [c for _, c in q['who']]
            if q['t'] < .8 or q['n'] == 1 and q['t'] - max([x['t'] for x in keep if q['who'][0] in x['who']], default=-99) < st.cue_again: continue
            if keep and q['t'] - keep[-1]['t'] < st.cue_gap:
                if q['n'] > keep[-1]['n']: keep[-1] = q
                continue
            keep.append(q)
        s.cues = keep; s.swell = np.full(len(T), np.nan); z = {}          # written swells, all parts together
        for k, n in allp:
            if n.get('swell') and k != 'dbass' and round(n['t'], 1) not in z: z[round(n['t'], 1)] = 1; m = (T >= n['t'] - .5) & (T <= n['end'] + .3); s.swell[m] = np.interp(T[m] + st.lead, [x[0] for x in n['swell']], [x[1] for x in n['swell']])
        for n in P['parts'].get('cymbal', []):
            m = (T >= n['t']) & (T <= n['end']) & np.isnan(s.swell)
            if n['end'] - n['t'] > 2.5 and not any(a - .1 < n['end'] and n['t'] < e for a, e, _ in s.holds): s.swell[m] = .2 + .8 * ((T[m] - n['t']) / (n['end'] - n['t'])) ** 1.4
    def body(s):
        B, T, st, p = s.p.body, s.T, s.st, s.p; p.groove = .45; B.heave = .5; live = window(T, [(0., s.off + 1.4)], .4, 2.4); B.play = np.maximum(B.play, live); s.live = live; L = smooth(np.interp(T + st.lead, T, p.show.loud), .3); s.size = st.small + (1 - st.small) * L; t0 = s.beats[0][0]
        yaw = np.zeros(p.n)
        for q in s.cues:
            d = q['at'] - p.stints[0].pos; a = np.degrees(ik.wrap(np.arctan2(d[0], -d[1]) - p.stints[0].yaw)); q['side'] = float(a); w = window(T, [(q['t'] - .12, q['t'] + .35)], .55, .9); yaw = yaw * (1 - w) + w * np.clip(a * st.turn, -26, 26); p.gaze.append((q['t'] - st.cue_look, q['t'] + .45, q['at'], 3.)); B.spine[:, 0] += np.radians(1.5) * w
        B.spine[:, 2] += np.radians(smooth(yaw, .12)); g = rng(p.name, 'watch'); t = 1.; C = p.show.C
        while t < s.off:                                                   # between the cues he looks round those who are playing
            who = [r['char'] for r in C['roles'] if any(a - .3 < t < b for a, b in r['spans'])]
            if who: c = who[int(g.integers(0, len(who)))]; p.gaze.append((t, t + 2.6, face_of(p.show, c, t) + np.array([0, 0, -.1]), .6))
            t += 1.4 + 2. * g.random()
        soft = np.clip(1 - 1.7 * L, 0, 1) * live; B.spine[:, 0] += np.radians(st.stoop) * soft; dip = np.where(np.isnan(s.swell), 0, 1 - np.nan_to_num(s.swell)); B.spine[:, 0] += np.radians(5.) * smooth(dip, .15); B.shift[:, 2] -= .012 * p.rig.H * smooth(dip, .15)
        for a, e, d in s.holds: w = window(T, [(a + .5, e - .3)], .7, .35); B.spine[:, 0] -= np.radians(4.) * w; B.shift[:, 2] += .002 * p.rig.H * w
        for t in (s.final,): x = T - t; B.shift[:, 2] -= .016 * p.rig.H * np.exp(-np.clip(x, 0, None) / .25) * ease((x + .14) / .14); B.shift[:, 2] += .003 * p.rig.H * window(T, [(t - .42, t - .36)], .3, .22)
        B.breaths += [(q['t'] - .2, .5, 1.2) for q in s.cues if q['n'] > 1]
    def stroke(s):
        """the middle of the right hand from the right shoulder, in forearms F: x out to his right (+), y forward (+), z up"""
        st, T = s.st, s.T; a1, F = s.rig.meta['arm']; low = -a1 / F + st.plane; X_ = {4: st.four, 2: st.two, 1: st.one}; b = s.beats; n = len(T); q = np.zeros((n, 3)); size = lambda t: float(np.interp(t, T, s.size)); s.low = []
        def point(i):
            t, k, j, _ = b[i]; x, z, h, out = X_[k][j]; z_ = size(t - .3) * (1. if t < s.final - .01 else 1.15); 
            if t > s.final - .01: return t, np.array([st.x0 + x * z_, out * z_ + st.y0, low + z * z_]), h * z_
            a = s.vs; f = lambda c: float(np.interp(t + (.25 if j == 0 else 0.), T, c)); g = rng(s.p.name, 'beat', i).normal(0, .5, 3).clip(-1, 1); z_ *= 1 + a.size * f(s.big) + a.beat * g[0]; return t, np.array([st.x0 + x * z_ + a.side * (f(s.open) + .35 * g[1]), out * z_ + st.y0 + a.reach * f(s.fwd), low + z * z_ + a.plane * (f(s.fwd) - .4 * f(s.big))]), h * z_ * (1 + a.beat * g[2])
        pts = [point(i) for i in range(len(b))]; first = pts[0]
        for i in range(len(b)):
            t0, p0, _ = pts[i]; t1, p1, h = pts[i + 1] if i + 1 < len(b) else (t0 + 1.1, p0 + [0, 0, .5], .75); m = (T >= t0) & (T < t1) if i + 1 < len(b) else T >= t0; D = t1 - t0; hold = next(((a, e, d) for a, e, d in s.holds if abs(a - t0) < .02), None); top = max(p0[2], p1[2]) * .35 + min(p0[2], p1[2]) * .65 + h; x = T[m] - t0
            if i + 1 == len(b): u = np.clip(x / .55, 0, 1); q[m] = p0 + (np.array([st.x0 + .10, st.y0, low + .55]) - p0) * (1 - (1 - u) ** 2)[:, None]; continue
            up = min(st.rise * D, .62) if not hold else .75; f = np.clip(x / up, 0, 1); g = np.clip((x - (D - (1 - st.rise) * min(D, 1.1))) / ((1 - st.rise) * min(D, 1.1)), 0, 1); rest = top if not hold else low + st.hold_right; apex = max(top, rest)
            z = np.where(x < up, p0[2] + (rest - p0[2]) * (1 - (1 - f) ** 2), 0.); on = x >= up; c = ease((x - (D - .95 * (1 - st.rise) * min(D, 1.1) - .34)) / .34) if hold else np.zeros(len(x)); z = np.where(on, rest + (apex - rest) * c, z); z = np.where(g > 0, apex + (p1[2] - apex) * g ** 2, z); e = ease(x / (.80 * D)); w = p0 + (p1 - p0) * e[:, None]; own = 1 + s.vs.loop * float(np.interp(t0 + .5 * D, T, s.open)); w[:, 0] += st.loop * own * np.sin(np.pi * np.clip(x / D, 0, 1)) * (1 if p1[0] >= p0[0] else -1) * .5 * min(1., h); w[:, 1] -= st.back * (2 - own) * np.sin(np.pi * np.clip(x / D, 0, 1)) * h; w[:, 2] = z; q[m] = w
        m = T < b[0][0]; q[m] = pts[0][1]; q = smooth(q, st.round); idle = np.array([.10, .30, low - .12 - .25]); s.q3 = q; return q
    def hands(s):
        p, rig, st, T = s.p, s.rig, s.st, s.T; n = p.n; a1, F = rig.meta['arm']; q = s.stroke(); C = p.P.fk('spine02') @ np.linalg.inv(rig.M[rig.i['spine02']]); up = C[:, :3, :3]; half = ik.slerp(np.broadcast_to(np.eye(3), up.shape), up, .6); down = 1 - s.live; s.grip(); wing = np.array([-.8, .30, -.65]) + s.vs.elbow * smooth(s.open, .1)[:, None] * np.array([-.5, .1, .9])
        SR, SL = (apply(p.P.fk('spine01') @ np.linalg.inv(rig.M[rig.i['spine01']]), np.broadcast_to(rig.head(f'upperarm01.{x}'), (n, 3))) for x in 'RL'); v = q * F; pos = SR + mv(half, np.stack([-v[:, 0], -v[:, 1], v[:, 2]], 1)); pos = s.clear(pos)
        vz = np.gradient(smooth(q[:, 2], .02)) * RATE; lag = smooth(np.roll(vz, 2), .02); pitch = np.radians(st.point + s.vs.point * s.big + np.clip(-st.flick * lag, -34, 30)); yaw = np.radians(st.inward + s.vs.point * s.open + 10 * np.clip(q[:, 0] - st.x0, -.6, .6) * -1)
        def aim(yaw, pitch): d = np.stack([np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)], 1); return mat(ik.basis(mv(half, d), np.broadcast_to([0., 0, 1.], (n, 3))), pos)       # the baton: Y to the tip, Z up
        s.pos = pos; stick = aim(yaw, pitch); f = mv(tr(half), s.forearm('R', (stick @ s.H0)[:, :3, 3], mv(half, wing))); fy, fp = np.arctan2(f[:, 0], -f[:, 1]) * np.hypot(f[:, 0], f[:, 1]), np.arcsin(np.clip(f[:, 2], -1, 1)); stick = aim(yaw + st.follow * smooth(fy, .04), pitch + .7 * st.follow * smooth(fp, .04)); H = stick @ s.H0; f = s.forearm('R', H[:, :3, 3], mv(half, wing)); h = nrm(mv(H[:, :3, :3], np.broadcast_to(rig.palm['R'][:3, 1], (n, 3)))); a = np.degrees(np.arccos(np.clip((h * f).sum(1), -1, 1))); k = smooth(np.maximum(0, a - s.vs.bend) / np.maximum(1., a), .05); s.eased = a; stick = mat(rotvec(ik.logvec(ik.swing(h, f)) * k[:, None]) @ stick[:, :3, :3], stick[:, :3, 3])      # it goes part of the way with the forearm, so that the wrist need not bend
        W = stick @ s.H0; idle = p.H['R'][0]; W = ik.mixm(W, idle, down); W[:, :3, 3] = np.where(down[:, None] > 0, W[:, :3, 3], W[:, :3, 3]); Q = np.broadcast_to(s.Q0, (n, 5, 4)).copy(); pole = mv(half, wing); s.set('R', W, Q, s.swivel('R', W, np.broadcast_to(pole, (n, 3)), sm=.10, avoid=s.elbow)); s.carry(s.key, W @ inv_(s.H0)); s.left(SL, half, F); p.extra['tip_r'] = apply(p.world @ W @ inv_(s.H0), np.broadcast_to(np.array(s.inst.at('tip'))[:3, 3], (n, 3)))
        g = np.zeros(n); [np.maximum(g, .7 * np.exp(-np.clip(T - b[0], 0, None) / .22) * (T >= b[0]), out=g) for b in s.beats if b[2] == 0]; p.parts[s.key, 'flash', 'star'] = g.astype('f4')
    def grip(s):
        """the handle between thumb, first and middle finger, its end in the palm"""
        rig, I = s.rig, s.inst; k = I.scale; r = np.array([rig.rad['R', f] for f in range(1, 6)]); L = hand_size(rig); prof = lambda y: np.interp(y, [-.05, -.040, -.028, -.010, .006, .016], [.004, .0118, .0125, .0098, .0068, .0044]) * k; at = lambda y, ang, f: np.array([np.sin(np.radians(ang)), 0, np.cos(np.radians(ang))]) * (prof(y) + r[f] * .97) + [0, y * k, 0]
        goal = np.array([[at(.004, -95, 0), at(.012, 100, 1), at(-.012, 118, 2), at(-.034, 135, 3), at(-.046, 150, 4)]]); w = np.array([[1., 1., .9, .45, .15]]); nat = hands.NAT.copy(); nat[0] = np.radians([5, 10, 25, 25]); nat[1:, 1:] = np.radians([[38, 50, 28], [48, 58, 32], [54, 62, 34], [54, 60, 32]])
        cap = hands.capsule([0, -.046 * k, 0], [0, .30 * k, 0], .0085 * k); R0 = basis(np.array([-.50, .82, -.25]), np.array([.15, -.10, -.95])); t0 = np.array([-.006, -.045 * k - .30 * L, .5 * L * .55]); F = hands.fit(rig, 'R', goal, w, R0, t0, nat=nat, field=cap, pull=(.12, .06)); s.H0 = F.M[0]; s.Q0 = F.Q[0]; s.g_err = F.err[0]; s.p.report[s.key + ' grip mm'] = np.round(1e3 * F.err[0], 1).tolist() + [round(1e3 * float(F.depth[0]), 1)]
    def left(s, S, half, F):
        """positions from the left shoulder in F: x out to his left, y forward, z up; then how the palm is turned and how far the hand is open"""
        p, rig, st, T = s.p, s.rig, s.st, s.T; n = p.n; a1 = rig.meta['arm'][0]; low = -a1 / F; pm = np.linalg.inv(rig.palm['L']); zr = low + .02
        front = -s.front(rig.head('upperarm01.L')[2] + zr * F) + rig.head('upperarm01.L')[1]
        rest = (np.array([-.35, front / F + .22, zr]), (np.array([-.90, -.45, .05]), np.array([.1, .55, -.85])), .55); pose = lambda x, y, z, yv, zv, o: (np.array([x, y, z]), (np.array(yv, float), np.array(zv, float)), o)
        P3 = rest[0] + s.vs.left * np.stack([.8 * s.v.long('left x') + .4 * s.open, np.abs(s.v.long('left y')), .7 * s.v.long('left z') + .5 * s.big], 1); R3 = np.broadcast_to(basis(*rest[1]), (n, 3, 3)).copy(); O = np.full(n, rest[2])
        def blend(w, pp, o=None): nonlocal P3, R3, O; x, r, op = pp; x = np.broadcast_to(x, (n, 3)); P3 = P3 * (1 - w[:, None]) + x * w[:, None]; R3 = ik.slerp(R3, np.broadcast_to(basis(*r), (n, 3, 3)), w); O = O * (1 - w) + (op if o is None else o) * w
        L = s.size; both = []; k0 = np.arange(1, len(s.v.bars) - 5, 4)          # in some phrases of four bars, where the music is strong, the left hand beats along, smaller; the next phrase it rests again
        for k in k0:
            a, e = s.v.bars[k], s.v.bars[k + 4]; m = (T >= a) & (T < e)
            if m.any() and L[m].mean() > s.vs.both_loud and rng(p.name, 'both', int(k)).random() < s.vs.both and e < s.final - 1 and not (both and a - both[-1][1] < .5): both.append((a, e))
        s.both = both; q = s.q3; share = s.vs.both_size; blend(window(T, [(a + .1, e - .5) for a, e in both], .9, .9), (np.stack([.62 + share * (q[:, 0] - st.x0), .86 + share * (q[:, 1] - st.y0), low + .24 + share * (q[:, 2] - low - st.plane)], 1), (np.array([-.18, -.96, .16]), np.array([-.50, -.05, -.86])), .62))
        sw = ~np.isnan(s.swell); lv = smooth(np.where(sw, np.nan_to_num(s.swell), 0.), .08); w = window(T, [(T[i[0]] + .2, T[i[-1]] - .25) for i in np.split(np.nonzero(sw)[0], np.nonzero(np.diff(np.nonzero(sw)[0]) > 1)[0] + 1) if len(i)], .7, .5) if sw.any() else np.zeros(n)
        x = np.stack([.25 + .30 * lv, .72 + .20 * lv, low + .15 + 1.05 * lv], 1); blend(w, (x, (np.array([-.25, -.85, .45]), np.array([-.50, -.30, .80])), 0.), .45 + .5 * lv)         # palm up, lifting and sinking with the sound
        for q in s.cues:                                                   # a small lift one beat before, then the open hand towards whoever comes in
            a = np.radians(np.clip(q['side'], -25, 70)); t = q['t']; k = .55 + .45 * float(np.interp(t, T, s.size)); far = q['side'] < -30 and q['n'] < 5
            if far: continue                                              # somebody on his right: the baton and the eyes give it
            beat = min(.75, np.min([t - b[0] for b in s.beats if b[0] < t - .25] or [.6])); u = nrm(np.array([np.sin(a), np.cos(a), 0.])); up = window(T, [(t - .62 * beat, t - .55 * beat)], .8 * beat, .5 * beat); w = window(T, [(t, t + .30)], .5 * beat, .75)
            blend(up, (np.array([.35, .60, low + .55 + .75 * k]) + .12 * u, (np.array([-.1, -.75, .65]), np.array([-.55, -.55, -.5])), .75)); blend(w, (np.array([.30, .20, low + .30 + .60 * k]) + u * [.80 * k, .95 * k, 0], (np.array([np.sin(a), -np.cos(a), .12]), np.array([-.75, -.05, .55])), .95))
        for a, e, d in s.holds:                                            # one hand keeps the chord, gathers, closes, and stays closed
            blend(window(T, [(a + .1, e + .75)], .55, .8), (np.stack([.72 + 0 * T, .72 + 0 * T, low + 1.20 + st.hold_rise * np.clip((T - a) / (e - a), 0, 1) - st.drop * ease((T - e + .46) / .46) + .015 * noise(T, .9, 'hold')], 1), (np.array([-.15, -.60, .78]), np.array([-.35, -.70, -.35])), 1.), 1. - ease((T - e + .34) / .30))
        e = s.off; blend(window(T, [(s.final - .10, e + 1.0)], .45, 1.2), (np.stack([.60 + 0 * T, .78 + 0 * T, low + .95 - .55 * np.exp(-((T - s.final) / .12) ** 2) - st.drop * ease((T - e + .20) / .20)], 1), (np.array([-.15, -.70, .65]), np.array([-.45, -.70, -.2])), 1.), 1. - ease((T - e + .24) / .22))
        P3, R3, O = smooth(P3, .05), R3, smooth(O, .03); pos = S + mv(half, np.stack([P3[:, 0], -P3[:, 1], P3[:, 2]], 1) * F); pos = s.clear(pos); W = s.relax('L', mat(half @ R3, pos), pm, mv(half, np.array([.8, .30, -.65])), st.follow) @ pm; W = ik.mixm(W, p.H['L'][0], 1 - s.live); s.P3 = P3
        shut, flat = np.radians(np.array([[8, 28, 38, 45], [0, 78, 88, 55], [0, 80, 90, 55], [0, 80, 90, 55], [0, 78, 88, 52]], float)), np.radians(np.array([[-14, -4, 6, 6], [5, 6, 10, 6], [1, 9, 13, 8], [-3, 12, 16, 9], [-8, 14, 18, 10]], float)); sg = np.array(rig.meta['spread_sign']['L'], float); g = np.ones((5, 4)); half_ = hands.NAT
        o = O[:, None, None]; Q = np.where(o > .5, half_ + (flat - half_) * (2 * o - 1), shut + (half_ - shut) * 2 * o); s.set('L', W, Q, s.swivel('L', W, np.broadcast_to(mv(half, np.array([.8, .30, -.65])), (n, 3)), sm=.10, avoid=s.elbow))
    def measure(s):
        """when the hand really turns at the bottom, against the beat; how far it falls; the fingers on the handle"""
        P = s.p.P; w = apply(P.fk('wrist.R'), np.zeros((s.p.n, 3))) ; k = apply(P.fk('wrist.R') @ inv_(s.H0), np.zeros((s.p.n, 3))); z = k[:, 2] - P.fk('upperarm01.R')[:, 2, 3]; T = s.T; e, t, h = [], [], []; F = s.rig.meta['arm'][1]
        for b in s.beats:
            m = np.nonzero(np.abs(T - b[0]) < .13)[0]; i = m[np.argmin(z[m])]; e.append(abs(T[i] - b[0])); t.append(b[0]); a = np.nonzero((T > b[0] - .9 if b[1] == 1 else T > b[0] - .55) & (T <= b[0]))[0]; h.append((z[a].max() - z[i]) / F if len(a) else 0.)
        s.p.report[s.key + ' drops F'] = {k: np.round(np.percentile([x for x, b in zip(h, s.beats) if b[1] == k] or [0], [10, 50, 90]), 2).tolist() for k in (1, 2, 4)}; o = dict(ictus=(np.array(t), np.array(e)), drop=(np.array(t), np.array(h))); return o
def inv_(M): return np.linalg.inv(M)


# ---------------------------------------------------------------- everybody: where they look, and the face
OWN = dict(egtr='left', bassgtr='left', nylon='left', violin='contact', viola='contact', cello='left', dbass='left', piano='right', organ='right', drumkit='right', timpani='right', glock='right', chimes='conductor', sleigh='conductor', bassdrum='conductor', cymbals='conductor', voice='conductor', baton='ahead')
def look(p, acting):
    """p.look_at (what the eyes rest on) and p.head_at (what the head turns to, later and slower), world, every frame"""
    show, T, n, B = p.show, p.T, p.n, p.body; st = style.of('gaze'); g = rng(p.name, 'gaze'); P = p.P; rig = p.rig; M1 = rig.M[rig.i['spine01']]; eye = .5 * (rig.head('eye.L') + rig.head('eye.R')); c = apply(p.world, apply(P.fk('spine01'), np.broadcast_to(np.linalg.inv(M1)[:3, :3] @ (eye - rig.head('spine01')), (n, 3)))); con = face_of(show, 'santa'); cache = {}
    def at(w):
        if not isinstance(w, str): w = np.asarray(w, float); return np.broadcast_to(w, (n, 3))
        if w not in cache:
            if w in ('left', 'right'): v = apply(p.world, smooth(apply(p.H[w[0].upper()][0], np.broadcast_to(rig.palm[w[0].upper()][:3, 3], (n, 3))), .15))
            elif w == 'contact': v = p.contact.copy(); bad = np.isnan(v).any(1); v[bad] = at('left')[bad]; v = smooth(v, .12)
            elif w == 'conductor': v = np.broadcast_to(con, (n, 3))
            elif w == 'audience': v = np.broadcast_to(np.array([p.pos[0, 0] * .6, -14., 1.7]), (n, 3))
            elif w.startswith('char:'): v = np.broadcast_to(face_of(show, w[5:]), (n, 3))
            else: v = c + np.stack([np.sin(p.yaw) * 5, -np.cos(p.yaw) * 5, 0 * p.yaw - (.9 if w == 'down' else .1)], 1)
            cache[w] = v
        return cache[w]
    own = []; t = -1.; f0 = lambda q, c2: abs(ik.wrap(np.arctan2(*(np.array(c2['home']['pos']) - q)[:2] * [1, -1]) - p.stints[0].yaw)); near = sorted((c2 for c2 in show.C['characters'] if c2['name'] != p.name and f0(p.info['home']['pos'], c2) < np.radians(st.aside)), key=lambda c2: np.hypot(*(np.array(c2['home']['pos']) - p.info['home']['pos'])))[:2]; near = [c2['name'] for c2 in near] or ['santa']
    while t < T[-1]:                                                      # left alone: the instrument, glances at the conductor and the neighbours, now and then the audience
        q = next((q for q in p.stints if q.a <= t < q.b), p.stints[-1]); on = any(a - .2 < t < b for a, b in q.spans); base = OWN.get(q.kind, 'conductor'); r = g.random()
        if p.name == 'santa': w, d = 'ahead', 3.
        elif q.kind == 'voice' and on: w, d = ('conductor', st.dwell_far * (.7 + .8 * g.random())) if r < .55 or (own and own[-1][2] != 'conductor') else ('audience', 1.4 + 1.2 * g.random())
        elif on: w, d = (base, st.dwell * (.7 + .8 * g.random())) if (own and own[-1][2] != base) or r < .35 else ('conductor', .8 + .7 * g.random()) if r < .78 else ('char:' + near[int(g.integers(0, len(near)))], .8 + .6 * g.random()) if r < .9 else ('audience', 1. + .6 * g.random())
        else: w, d = ('conductor', 2.5 + 2 * g.random()) if r < .5 else ('char:' + near[int(g.integers(0, len(near)))], 1.4 + g.random()) if r < .72 else ('audience', 1.5 + 1.5 * g.random()) if r < .88 else ('down', 1.2)
        own.append((t, t + d, w, .5)); t += d
    if p.name != 'santa':
        for q in p.stints:                                                # eyes up for every entrance
            for a, b in q.spans: own += [(a - st.before, a - .08, 'conductor', 2.), (b - 1.2, b + .4, 'conductor', 2.)]          # and for the end of what they play
    e9 = max(x['end'] for L in show.P['parts'].values() for x in L); v = style.TABLE['ending'].get(p.name, [[None] * 9])[0]
    if v[6]: own.append((e9 + v[7], e9 + v[8], 'char:' + v[6], 3.)); p.blinks = getattr(p, 'blinks', []) + [e9 + v[7] + .05]          # after the last chord: a glance at a neighbour, each at their own time, with a blink
    ev = sorted(own + [(a, b, w, k) for a, b, w, k in p.gaze], key=lambda x: x[3]); W = np.full(n, -1); K = [x[2] for x in ev]
    for i, (a, b, _, _) in enumerate(ev): W[(T >= a) & (T < b)] = i
    i = np.nonzero(np.diff(W))[0] + 1; seg = np.split(np.arange(n), i); lo = int(.42 * RATE)
    for j, q in enumerate(seg):                                           # no looks shorter than an eye can rest
        if len(q) < lo and j: W[q] = W[q[0] - 1]
    def polar(q): d = nrm(q - c); return np.stack([ik.wrap(np.arctan2(d[:, 0], -d[:, 1]) - p.yaw), np.arcsin(np.clip(d[:, 2], -1, 1)), np.linalg.norm(q - c, axis=1)], 1)     # seen from the body: a look never travels round the back
    i = np.r_[0, np.nonzero(np.diff(W))[0] + 1, n]; E = polar(at(K[W[0]])); D = E.copy(); p.shifts = []
    for a in i[1:-1]:
        t = T[a]; m = slice(a, n); new = polar(at(K[W[a]]))[m]; ang = float(np.degrees(np.linalg.norm(new[0, :2] - D[a, :2]))); E[m] += (new - E[m]) * ease((T[m] - t) / st.eyes)[:, None]; D[m] += (new - D[m]) * ease((T[m] - t - st.lag) / (st.turn + st.turn_deg * ang))[:, None]; p.shifts.append((t, ang))
    def back(A, r): y = A[:, 0] + p.yaw; return c + np.stack([np.sin(y) * np.cos(A[:, 1]), -np.cos(y) * np.cos(A[:, 1]), np.sin(A[:, 1])], 1) * r
    p.look_at = back(E, np.maximum(.15, E[:, 2:3])); p.head_at = back(D, 4.)


def face(p, acting):
    """p.facec: mouth open, wide, round, smile; lids L, R; brows raise, frown, sad; cheeks (blinks.py)"""
    n, T, B, show = p.n, p.T, p.body, p.show; F = p.facec = np.zeros((n, 9)); st = style.of('face'); r = rng(p.name, 'blink'); own = .8 + .4 * r.random(); S = show.P['sections']; major = smooth(np.array([q['key']['mode'] == 'major' for q in S], float)[show.pulse.sec], .8); loud = show.loud * B.play
    end = max(n_['end'] for L in show.P['parts'].values() for n_ in L); last = style.TABLE['ending'].get(p.name, ((.5, 1.5, .3, .7, 1.5, 2., None, 0, 0), ''))[0]; glad = last[3] * window(T, [(end + .25 + .3 * r.random(), end + last[4])], .7, last[5]); smile = st.smile * own + st.smile_more * (.45 * major + .35 * loud * major + .5 * glad) + st.wander * noise(T, 6., p.name, 'smile'); hard = B.play * loud * (1 - major); smile = np.clip(smile - .16 * hard, .12, 1.); grin = np.zeros(n); R = rng(p.name, 'grin')
    for q in S:                                                           # an open, happy mouth now and then: when a bright section opens, and at the end
        if q['key']['mode'] == 'major' and q['tune'] and R.random() < .6: a = q['t0'] + .4 + 1.5 * R.random(); grin = np.maximum(grin, window(T, [(a, a + .25 + .45 * R.random())], .35, .6))
    grin = np.maximum(grin, last[2] / st.grin * window(T, [(end + last[0] + .35, end + last[1] - .30)], .35, .45) * (last[1] > 0)); sing = getattr(p, 'mouth', None)          # style 'ending': nobody the same
    if sing is not None and not any(q.kind == 'voice' for q in p.stints):          # the drummer's laugh while a hit rings
        a = sing[:, 0] > .02; t0 = T[np.maximum.accumulate(np.where(a & ~np.r_[False, a[:-1]], np.arange(n), 0))]; sing = sing.copy(); sing[:, :2] *= (1 - ease((T - t0 - st.brief) / .5))[:, None]
    w = 1 - sing[:, 4] if sing is not None else np.ones(n); F[:, 0] = st.grin * grin * w; F[:, 1] = .35 * grin * w; F[:, 3] = smile * w
    if sing is not None: F[:, :4] += sing[:, :4]
    A = getattr(p, 'act_face', None)                                      # blinks: at the end, by blinks.py
    e = np.arcsin(np.clip(p.P.R['eye.L'][:, 2, 1], -1, 1)); dn_ = smooth(np.clip(-e / np.radians(24), -.25, 1.), .05); low = dn_ * st.lid_low
    base = np.minimum(low, st.lid_most); base = base + (np.minimum((0. if p.char.meta.get('kind') == 'reindeer' else .10) * dn_ + A['lids'], np.maximum(A['lids'], .46)) - base) * A['w'] if A else base; base = np.clip(base, -.08, .97); F[:, 4:6] = base[:, None]; h = np.zeros(n)
    for t, up, dn in B.breaths: h = np.maximum(h, window(T, [(t, t + .1)], up, .6) * (.4 + .6 * rng(p.name, 'brow', round(t, 2)).random()))
    F[:, 6] = np.clip(st.brow * (.5 + .5 * noise(T, 4.3, p.name, 'brow')) + st.brow_breath * h + .3 * grin + .25 * glad + st.brow_down * np.maximum(dn_, 0), 0, 1); F[:, 7] = np.clip(st.frown * hard * own + st.frown_drift * noise(T, 5., p.name, 'frown'), 0, 1); F[:, 8] = np.clip(.18 * (1 - major) * (1 - loud) * own, 0, 1)
    if A:                                                                 # singers: brows with the phrase
        for k, q in ((6, 'up'), (7, 'frown'), (8, 'inner')): F[:, k] += (A[q] - F[:, k]) * A['w']
    blinks.add(p)
    if A: p.facec[:, 9] = np.maximum(p.facec[:, 9], np.clip(A['squint'], 0, 1))      # singers: the smile that the mouth has no time for is in cheeks and lower lids


acts.PLAY.update(voice=Voice, baton=Baton); acts.look, acts.face = look, face
