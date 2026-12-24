"""Northern lights that follow the music, gently.

    aurora.build()                 # curtains, once a process (after stage.load())
    aurora.apply(t)                # a pure function of t: moves and colours the curtains, tints the snow and the haze
    aurora.set_plan(plan(perf, audio))       # done by itself from build/xmas-anim/perf.json and audio.npz; synthetic arrays when they are missing

What follows what:  brightness and height <- loudness, smoothed over about 1.5 s;  speed of the drift <- the same, integrated (so it never jumps);
colours <- the section (a slow cross-fade over the change) and the harmony of the bar (a small turn of the hue);  a faint ripple running outwards <- the few strongest accents.
Everything is in one table, FOLLOW, to make it calmer or livelier. Cameras need clip_end >= 2500."""
import bpy, numpy as np, os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_geo as G, stage_mat as M
from stage_geo import noise2, smooth, unit, TAU

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../build/xmas-anim'))
FOLLOW = dict(smooth_s=.9,          # sigma of the loudness smoothing, s
              bright=(.40, 1.0),    # brightness at silence and at the loudest
              height=(.78, 1.12), drift=(.45, 1.25), hue_harmony=.035, hue_smooth_s=1.1, section_fade_s=5., ripple=.30, ripple_gap_s=4., snow=(.03, .15), strength=.40)
# colours of the lower edge and of the top (hue, saturation, value) by section name; an unknown section takes the default
SECTION_HSV = {'rest': ((.440, .86, 1.), (.640, .80, .80)), 'carol': ((.490, .84, 1.), (.745, .78, .95)), 'green': ((.385, .84, 1.), (.560, .72, .72)), 'joy': ((.365, .74, .95), (.835, .60, .74)), 'tag': ((.480, .84, 1.), (.745, .78, .95)), 'end': ((.365, .74, 1.), (.855, .60, .80))}
DEFAULT_HSV = ((.420, .85, 1.), (.700, .78, .85))
FIFTHS = {n: i for i, ns in enumerate((('C',), ('G',), ('D',), ('A',), ('E',), ('B', 'Cb'), ('F#', 'Gb'), ('C#', 'Db'), ('G#', 'Ab'), ('D#', 'Eb'), ('A#', 'Bb'), ('F',))) for n in ns}


def hsv(h, s, v):
    h = np.asarray(h, float)[..., None] % 1; k = (np.array([5., 3., 1.]) + h * 6) % 6; c = np.asarray(v, float)[..., None] * (1 - np.asarray(s, float)[..., None] * np.clip(np.minimum(k, 4 - k), 0, 1)); return np.where(c > .04045, ((c + .055) / 1.055)**2.4, c / 12.92)


def _gauss(x, sig):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(x, sig, axis=0, mode='nearest') if sig > .01 else x


def plan(perf, audio, fps=30):
    """score and audio -> the arrays that apply() reads"""
    F = FOLLOW; dur = float(perf['duration']); n = int(dur * fps) + 1; t = np.arange(n) / fps; at = np.asarray(audio['t'] if 't' in audio else np.arange(len(audio['loud'])) / float(audio.get('fps', 30)))
    loud = _gauss(np.interp(t, at, np.asarray(audio['loud'], float)), F['smooth_s'] * fps); lo, hi = np.percentile(loud, 4), np.percentile(loud, 98); loud = np.clip((loud - lo) / max(hi - lo, .05), 0, 1.05)
    # section colours, hue turned by the bar's harmony
    H = np.zeros((n, 6)); H[:] = [*DEFAULT_HSV[0], *DEFAULT_HSV[1]]
    for s in perf['sections']: H[t >= s['t0']] = np.ravel(SECTION_HSV.get(s['name'], DEFAULT_HSV))
    H = _gauss(H, F['section_fade_s'] / 2.6 * fps); turn = np.zeros(n)
    for h in perf.get('harmony') or []:
        key = next((s['key'] for s in perf['sections'] if s['t0'] - 1e-6 <= h['t'] < s['t1']), None); tonic = FIFTHS.get((key or {}).get('tonic', 'C'), 0); d = (FIFTHS.get(h['root'], tonic) - tonic + 6) % 12 - 6      # steps round the circle of fifths from the key: brighter side positive
        turn[(t >= h['t']) & (t < h['end'])] = -(d / 4. + (.5 if h.get('mode') == 'major' else -.2) * (.0 if (key or {}).get('mode') == 'major' else 1.))
    turn = np.clip(_gauss(turn, F['hue_smooth_s'] * fps), -1.2, 1.2) * F['hue_harmony']
    low, top = hsv(H[:, 0] + turn, H[:, 1], H[:, 2]), hsv(H[:, 3] + turn * 1.3, H[:, 4], H[:, 5])
    # the strongest accents, at least ripple_gap_s apart
    on = np.asarray(audio['onset'], float) * .5 + np.asarray(audio.get('onset_low', audio['onset']), float) * .5 if 'onset' in audio else np.zeros(len(at)); rip = []
    for i in np.argsort(-on):
        if on[i] < .45 or len(rip) >= 60: break
        if all(abs(at[i] - a) > F['ripple_gap_s'] for a, _ in rip): rip.append((float(at[i]), float(on[i])))
    rip = np.array(sorted(rip)).reshape(-1, 2)
    return dict(fps=fps, loud=loud, phase=np.cumsum(F['drift'][0] + (F['drift'][1] - F['drift'][0]) * loud) / fps, low=low, top=top, ripples=rip)


def synthetic(dur=60., fps=30):
    """made-up arrays of the same shape, for tests: quiet, swelling, loud, quiet"""
    t = np.arange(int(dur * fps)) / fps; loud = .15 + .8 * smooth(.25, .55, t / dur) * (1 - smooth(.85, 1., t / dur)); on = np.zeros(len(t)); on[::int(6 * fps)] = .8
    return dict(duration=dur, sections=[dict(name=n, t0=dur * i / 4, t1=dur * (i + 1) / 4, key=dict(tonic='E', mode='minor')) for i, n in enumerate(('rest', 'carol', 'green', 'joy'))], harmony=[dict(t=i * 3., end=i * 3. + 3, root='EACB'[i % 4], mode='major' if i % 4 == 2 else 'minor') for i in range(int(dur / 3))]), dict(t=t, loud=loud, onset=on)


_P = None


def set_plan(p): global _P; _P = p


def get_plan():
    global _P
    if _P is None:
        a, b = os.path.join(OUT, 'perf.json'), os.path.join(OUT, 'audio.npz')
        if os.path.exists(a) and os.path.exists(b):
            with np.load(b) as z: _P = plan(json.load(open(a)), {k: z[k] for k in z.files})
        else: print('aurora: no perf.json / audio.npz yet, using synthetic arrays'); _P = plan(*synthetic())
    return _P


def at(t):
    """the plan at time t: loud 0..1, phase, low rgb, top rgb"""
    P = get_plan(); n = len(P['loud']); x = min(max(t * P['fps'], 0.), n - 1.); i = min(int(x), n - 2); f = x - i; L = lambda k: P[k][i] * (1 - f) + P[k][i + 1] * f
    return float(L('loud')), float(L('phase')) + (t * P['fps'] - x) / P['fps'] * FOLLOW['drift'][0], L('low'), L('top')


# ---- the curtains: centre azimuth (0 = +Y), span, radius, elevation of the lower edge, height, gain, folds, seed
CURTAINS = [
    dict(az=-.10, span=2.35, r=760., el=.125, h=300., gain=1.00, fold=92., seed=3),
    dict(az=.46, span=1.75, r=900., el=.195, h=430., gain=.62, fold=100., seed=11),
    dict(az=-.62, span=1.50, r=980., el=.270, h=560., gain=.42, fold=110., seed=19),
    dict(az=3.00, span=2.10, r=800., el=.180, h=330., gain=.62, fold=92., seed=27),
    dict(az=2.45, span=1.50, r=960., el=.265, h=520., gain=.36, fold=80., seed=35)]
NU, NV = 1300, 24
V = np.concatenate([[0, .012, .03, .055, .085], np.linspace(.12, 1, NV - 5)])


def curtain(c, t, loud, phase, low, top, ripples):
    """vertices (NU, NV, 3) and colours (NU, NV, 3)"""
    s = c['seed']; u = np.linspace(-.5, .5, NU); a = c['az'] + c['span'] * u; R = c['r']; p = phase * .055
    w = lambda f, amp, k, sp: amp * noise2(u * c['span'] * f + p * sp, p * .8 + 7.3 * k, s + k)
    rad = R + c['fold'] * (w(2.2, 1.7, 0, .35) + w(6., .75, 1, .8)); lat = c['fold'] * (w(3.1, 1.3, 2, -.5) + w(8., 1.0, 3, 1.0) + w(19., .34, 4, 1.4))       # the plan of the curtain: a meander, so that it folds over itself
    # seen from the stage the curtain never turns back on itself (that would give hard vertical edges): where it would, it is pressed together, and glows brighter like a pleat
    x = rad * np.sin(a) + lat * np.cos(a); y = rad * np.cos(a) - lat * np.sin(a); rr = np.hypot(x, y); az = c['az'] + np.unwrap(np.arctan2(x, y) - c['az']); g = np.gradient(az, u) / c['span']; g = .30 + .5 * (g - .3 + np.sqrt((g - .3)**2 + .5)); az2 = np.cumsum(g) * (u[1] - u[0]) * c['span']; az = az2 - az2.mean() + az.mean(); x, y = rr * np.sin(az), rr * np.cos(az); pleat = np.clip(1.25 / g, .55, 1.8)**.8
    z0 = R * math.tan(c['el']) + 46. * w(1.9, 1., 5, .3) + 20. * w(5., 1., 6, .6) + 6. * w(13., 1., 7, 1.); hh = c['h'] * (FOLLOW['height'][0] + (FOLLOW['height'][1] - FOLLOW['height'][0]) * loud)
    # rays: fine vertical streaks that wander; slow bright patches along the curtain
    q = u * c['span']; ray = .5 + .5 * (1.0 * noise2(q * 26 + p * 2.6, p * 2.2, s + 21) + .42 * noise2(q * 74 - p * 3.4, p * 3.5, s + 22) + .26 * noise2(q * 190 + p * 4., p * 5., s + 23)); ray = np.clip(ray, 0, 1)
    patch = smooth(-.55, .75, noise2(q * 1.5 - p * .9, p * .9, s + 31) + .45 * noise2(q * 4. + p, p * 1.2, s + 32) + .30 * (loud - .4)); end = smooth(.5, .34, np.abs(u))
    rp = np.zeros(NU)
    for t0, st in ripples:
        d = t - t0
        if 0 <= d < 5.: rp += st * np.exp(-((np.abs(q - (c['az'] > 1.6) * 0.) - .28 * d) / (.07 + .05 * d))**2) * smooth(0, .25, d) * math.exp(-d / 1.6)
    amp = c['gain'] * end * pleat * (.10 + .90 * patch) * (1 + FOLLOW['ripple'] * rp); v = V[None]
    I = smooth(0, .09, v) * np.exp(-v * (2.0 + 4.0 * (1 - ray[:, None]))) * (.30 + .85 * ray[:, None]**1.5) * smooth(1., .55, v) * amp[:, None]
    edge = np.exp(-((v - .075) / .045)**2) * .38 * amp[:, None] * (.4 + .6 * ray[:, None])          # the sharper lower border
    m = smooth(.06, .52, v + .10 * (ray[:, None] - .5))[..., None]; col = (low * (1 - m) + top * m) * I[..., None] + (low * .7 + np.array([.55, .9, .75]) * .3) * edge[..., None]
    zz = z0[:, None] + v * hh * (.80 + .35 * ray[:, None]); lean = v * 40.
    return np.stack([np.broadcast_to(x[:, None] * (1 + lean / R), zz.shape), np.broadcast_to(y[:, None] * (1 + lean / R), zz.shape), zz], -1), col


def _mat():
    m, n = M.material('XS_aurora')
    if not n: return m
    e = n.new('ShaderNodeEmission', None, Color=n.attr('aur'), Strength=1.).outputs[0]; tr = n.new('ShaderNodeBsdfTransparent').outputs[0]
    M.out(n, n.new('ShaderNodeAddShader', None, _0=e, _1=tr).outputs[0]); m.surface_render_method = 'BLENDED'; m.use_backface_culling = False; m.show_transparent_back = True; return m


def build():
    if bpy.data.objects.get('XS_aurora0'): return
    M.ensure_props(); col = bpy.data.collections.get('XS_sky') or bpy.data.collections.new('XS_sky')
    if col.name not in bpy.context.scene.collection.children: bpy.context.scene.collection.children.link(col)
    for i in range(len(CURTAINS)):
        g = G.Geo(); g.add(np.zeros((NU * NV, 3)) + np.arange(NU * NV)[:, None] * 1e-3, G.grid_faces(NU, NV)); me = g.mesh(f'XS_aurora{i}', [_mat()]); me.color_attributes.new('aur', 'FLOAT_COLOR', 'POINT')
        o = bpy.data.objects.new(f'XS_aurora{i}', me); o.visible_shadow = False; col.objects.link(o)


def apply(t):
    loud, phase, low, top = at(t); F = FOLLOW; b = (F['bright'][0] + (F['bright'][1] - F['bright'][0]) * loud**1.2) * F['strength']; rip = [r for r in get_plan()['ripples'] if 0 <= t - r[0] < 5.]; O = bpy.data.objects
    for i, c in enumerate(CURTAINS):
        o = O.get(f'XS_aurora{i}')
        if not o: continue
        v, col = curtain(c, t, loud, phase, low, top, rip); me = o.data; me.vertices.foreach_set('co', v.astype(np.float32).ravel()); a = np.ones((NU * NV, 4), np.float32); a[:, :3] = col.reshape(-1, 3) * b; me.color_attributes['aur'].data.foreach_set('color', a.ravel()); me.update()
    # what the sky does to the snow and the air
    mean = low * .72 + top * .28; g = F['snow'][0] + (F['snow'][1] - F['snow'][0]) * loud; s = bpy.context.scene
    for n, k, p in (('XS_aurora_sun', 1., (60., 260., 230.)), ('XS_aurora_south', .45, (-40., -260., 200.))):
        o = O.get(n)
        if o:
            from mathutils import Vector
            o.data.color = [float(x) for x in np.clip(mean / mean.max(), 0, 1)]; o.data.energy = g * k; o.rotation_euler = Vector(p).to_track_quat('Z', 'Y').to_euler()
    s['xs_haze'] = [*(np.array([.0105, .0205, .0500]) + mean * .012 * (.35 + .65 * loud)).tolist(), 1.]; s['xs_glow'] = [*(mean * b).tolist(), 1.]; s.update_tag()


def strip(path, every=2.):
    """a picture of the plan, for checking without rendering: loudness, the two colours, ripples"""
    from PIL import Image, ImageDraw
    P = get_plan(); n = len(P['loud']); W, H = 1600, 260; im = Image.new('RGB', (W, H), (8, 10, 20)); d = ImageDraw.Draw(im); i = (np.arange(W) / W * n).astype(int); s = lambda c: tuple(int(255 * max(0, min(1, x))**(1 / 2.2)) for x in c)
    for x, k in enumerate(i): d.line([(x, 150), (x, 195)], fill=s(P['top'][k])); d.line([(x, 200), (x, 255)], fill=s(P['low'][k])); d.point((x, 140 - P['loud'][k] * 120), fill=(255, 255, 255)); d.point((x, 141 - P['loud'][k] * 120), fill=(255, 255, 255))
    for t, st in P['ripples']: x = t * P['fps'] / n * W; d.line([(x, 146), (x, 146 - 30 * st)], fill=(255, 170, 60))
    im.save(path)


if __name__ == '__main__':
    import time
    p = os.path.join(OUT, 'stage/checks/aurora_plan.png'); os.makedirs(os.path.dirname(p), exist_ok=True); strip(p); P = get_plan(); print('ripples', len(P['ripples']), 'loud', P['loud'].min().round(2), P['loud'].max().round(2)); a = time.time(); [curtain(c, 20., .5, 10., P['low'][0], P['top'][0], []) for c in CURTAINS]; print('curtains', round(time.time() - a, 3), 's a frame')
