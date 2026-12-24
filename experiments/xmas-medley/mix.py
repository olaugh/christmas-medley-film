"""Mixes the medley: python mix.py [out.wav]. Each stem gets a loudness for each section (dB, relative to the whole), then the hall, then gentle glue and a peak limiter."""
from medley import *
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import resample_poly
#            rest  carol-quiet  carol-full  green1 green2  joy  tag  end ; None = as it falls
SEG = [('rest', 0), ('carol', 0), ('carol', 11.67), ('green', 0), ('green', 9), ('joy', 0), ('tag', 0), ('end', 0)]
LEVEL = dict(solo=(-20, None, None, None, -22, None, None, None), piano=(-22, -20, -25, None, -25, -24, None, -22), strings=(-22, -19, -17.5, None, -17, -16.5, -17, -16), organ=(None, None, -23, None, -24, -21, -21, -19), choir=(-29, None, -19.5, -26, -19, -18, -18.5, -17),
    bells=(-31, -26, -24, -33, -30, -24, -23, -21), perc=(-25, -24, -21, None, -23, -20, -20, -18), guitar=(None, None, None, -19, None, None, None, None), rhythm=(None, None, -16.5, None, -26, -16.5, -16.5, -17), mid=(None, None, None, None, None, -24, None, -24), high=(None, None, None, None, None, -23.5, None, -24), lead=(None, None, -19, None, None, -18, -18.5, -19), bass=(None, None, -19, None, -28, -19, -19, -20), drums=(None, None, -15.8, None, -25, -15, -14.2, None))
SEND = dict(solo=.45, piano=.3, strings=.4, organ=.5, choir=.55, bells=.35, perc=.3, guitar=.35, rhythm=.03, lead=.12, mid=.1, high=.3, bass=0, drums=.07)
FIXED = dict(perc=(-9.4, -3.9, -7.7, None, -7.4, -7.5, -8.1, -4.7), bells=(6, 2.6, .6, -2.8, None, .6, -3.5, 3.6))       # draft 1's gains: with fewer timpani the rest must not be turned up to fill their place
N = round(DUR * SR); edges = [round(at(s, 0, 0) * SR + b * T0[s][1] * T0[s][2] * SR) if s != 'carol' or b == 0 else round(at('carol', 11, 2) * SR) for s, b in SEG] + [N]
PAN = dict(mid=-.6, high=.6)       # Joy's two extra guitars, one on each side
VOX = os.environ.get('VOX', 'words'); GONE = ('band-mid', 'band-high') if os.environ.get('PLAIN') else ()
def ride():
    """the whole mix's fader: the opening grows out of almost nothing; the end hits a little harder than what leads to it"""
    K = [(0, -13), (at('rest', 4, 3), -9), (at('rest', 8, 3), -4), (at('rest', 11), -1), (at('rest', 13), 0), (at('tag', 0), 0), (at('tag', 3), -.8), (at('end', 0) - .03, -1.5), (at('end', 0) - .005, 1), (at('end', 0, 2), .3), (at('end', 0, 5), -1), (at('end', 0, 6) - .03, -1), (at('end', 0, 6) - .005, 1.8), (DUR + 9, 1.8)]
    return 10 ** (np.interp(np.arange(N) / SR, [a for a, _ in K], [b for _, b in K]) / 20)
def boom():
    """a deep drop under the last two hits: a sine falling from 95 to 41 Hz (the low E)"""
    x = np.zeros((2, N))
    for t_, a, d in ((at('end', 0), .26, .55), (at('end', 0, 6), .36, .8)):
        t = np.arange(int(3 * SR)) / SR; f = 41.2 + 54 * np.exp(-t / .07); q = a * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / d) * np.minimum(1, t / .003); i = round(t_ * SR); x[:, i:i + len(q)] += q[:N - i]
    return x
def stem(k):
    f = W / f'band-{k}.f32'
    if f.exists(): x = resample_poly(np.fromfile(f, np.float32).reshape(-1, 2).T.astype(float), 147, 160, axis=1)[:, round(.012 * SR):]; assert abs(x.shape[1] / SR - (DUR - 5 + 4)) < .1, (k, x.shape); return np.pad(x, ((0, 0), (0, max(0, N - x.shape[1]))))[:, :N]
    f = W / f'band-{k}.wav'
    if f.exists():      # the riff editor renders at 48 kHz (these files' headers say 44.1)
        x = resample_poly(wavfile.read(f)[1].T.astype(float), 147, 160, axis=1)[:, round(.012 * SR):]; assert abs(x.shape[1] / SR - (DUR - 5 + 4)) < .1, x.shape
    else: x = np.load(W / f'stem-{k}.npy').astype(float)
    return np.pad(x, ((0, 0), (0, max(0, N - x.shape[1]))))[:, :N]
def tone(x, lo=None, hi=None): return sosfilt(butter(2, lo, 'high', fs=SR, output='sos'), x) if lo else x
def one(k):
    x = stem('choir-words' if k == 'choir' and VOX == 'words' else k); x = x * np.array([[np.cos((PAN[k] + 1) * np.pi / 4)], [np.sin((PAN[k] + 1) * np.pi / 4)]]) * 1.41 if k in PAN else x; x = tone(x, dict(mid=110, high=200, rhythm=75, lead=140, strings=55, choir=120, piano=45, organ=32, bells=150, guitar=70).get(k)); g = np.full(len(edges) - 1, np.nan); rep = []
    for i, t in enumerate(LEVEL[k]):
        if t is None: continue
        q = x[:, edges[i]:edges[i + 1]]
        if abs(q).max() < 1e-4: continue
        l = loud(q); g[i] = FIXED[k][i] if k in FIXED else t - l; rep.append(round(float(g[i]), 1))
    ok = np.flatnonzero(~np.isnan(g)); g = g[[ok[np.argmin(abs(ok - i))] for i in range(len(g))]]       # a silent section takes its neighbour's gain, for the tails
    a = np.interp(np.arange(N), np.concatenate([[e - 900, e + 900] for e in edges[1:-1]]), np.concatenate([[g[i], g[i + 1]] for i in range(len(g) - 1)])); x = x * 10 ** (a / 20); return k, x, rep
def mix(ks=LEVEL):
    H = hall(2.8); dry = np.zeros((2, N)); send = np.zeros((2, N)); S = {}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as ex:
        for k, x, r in ex.map(one, ks): S[k] = x; dry += x; send += SEND[k] * x; print(f'{k:8} gains {r}')
    y = ride() * (dry + sosfilt(butter(2, 110, 'high', fs=SR, output='sos'), wet(send, H))) + boom(); return y, S
def master(y, lufs=-13.5):
    most = 0
    e = np.sqrt(uniform_filter1d((y ** 2).sum(0), int(.03 * SR))); y = y * 10 ** ((lufs - loud(y)) / 20); e = 20 * np.log10(np.sqrt(uniform_filter1d((y ** 2).mean(0), int(.05 * SR))) + 1e-9); red = uniform_filter1d(np.maximum(0, e + 15) * .33, int(.08 * SR)); y = y * 10 ** (-red / 20)
    for _ in range(2): y *= 10 ** ((lufs - loud(y)) / 20); pk = abs(y).max(0); w = int(.004 * SR); g = uniform_filter1d(minimum_filter1d(np.minimum(1, .89 / np.maximum(pk, 1e-9)), 2 * w + 1), w); y = y * g; most = max(most, -20 * np.log10(g.min())); busy = 100 * (g < .708).mean()
    print('glue most %.1f dB, limiter most %.1f dB, over 3 dB for %.2f %% of the time' % (red.max(), most, busy)); return y
if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else str(W / 'medley.wav'); y, S = mix(); y = master(y); f = int(2.5 * SR); y[:, -f:] *= np.linspace(1, 0, f) ** 2; assert np.isfinite(y).all(); wavfile.write(out, SR, np.round(y.T * 32767).astype(np.int16))
    print('loudness %.1f peak %.2f length %.1f' % (loud(y), abs(y).max(), DUR)); print('sections', [round(float(loud(y[:, a:b])), 1) for a, b in zip(edges, edges[1:])])
    F = (31, 63, 125, 250, 500, 1000, 2000, 4000, 8000); f_ = lambda x: [round(float(10 * np.log10((sosfilt(butter(2, (c / 1.41, c * 1.41), 'band', fs=SR, output='sos'), x) ** 2).mean() + 1e-12)), 1) for c in F]
    for n, i in (('rest', 0), ('carol', 2), ('joy', 5)): q = y[:, edges[i]:edges[i + 1]]; print(n, 'octaves 31 Hz up', f_(q), 'left-right %.1f dB' % (10 * np.log10((q[0] ** 2).mean() / (q[1] ** 2).mean())), 'correlation %.2f' % np.corrcoef(q)[0, 1])
