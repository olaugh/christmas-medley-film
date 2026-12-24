"""Materials of stage.py. Time-varying values reach the shaders as scene custom properties (xs_t, xs_beat, xs_haze, xs_glow ...), read by
Attribute nodes of type VIEW_LAYER: setting them costs nothing and recompiles nothing."""
import bpy, numpy as np, os

CACHE = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../build/xmas-anim/stage'))
PROPS = dict(xs_t=0., xs_beat=0., xs_spark=.3, xs_warm=1., xs_star=0., xs_haze=[.010, .020, .050, 1.], xs_glow=[.02, .10, .06, 1.], xs_lights=1.)


def ensure_props(scene=None):
    s = scene or bpy.context.scene
    for k, v in PROPS.items():
        if k not in s: s[k] = v


class N:
    """a small builder for shader nodes; arguments may be sockets or constants"""
    def __init__(self, tree): self.t = tree
    def new(self, type_, props=None, **inp):
        n = self.t.nodes.new(type_)
        for k, v in (props or {}).items(): setattr(n, k, v)
        for k, v in inp.items(): self.set(n, int(k[1:]) if k[0] == '_' and k[1:].isdigit() else k.replace('_', ' '), v)
        return n
    def set(self, n, key, v):
        s = n.inputs[key]
        if isinstance(v, bpy.types.NodeSocket): self.t.links.new(v, s)
        elif isinstance(v, bpy.types.Node): self.t.links.new(v.outputs[0], s)
        else:
            if s.type == 'RGBA' and len(v) == 3: v = (*v, 1)
            s.default_value = v
    def math(self, op, a, b=0., c=0., clamp=False): return self.new('ShaderNodeMath', dict(operation=op, use_clamp=clamp), _0=a, _1=b, _2=c).outputs[0]
    def mul(self, a, b): return self.math('MULTIPLY', a, b)
    def add(self, a, b): return self.math('ADD', a, b)
    def vec(self, op, a, b=(0, 0, 0), s=1.):
        n = self.new('ShaderNodeVectorMath', dict(operation=op), _0=a, _1=b)
        if op == 'SCALE': self.set(n, 'Scale', s)
        return n.outputs['Value' if op in ('DOT_PRODUCT', 'LENGTH', 'DISTANCE') else 'Vector']
    def mix(self, f, a, b, mode='MIX'):
        n = self.new('ShaderNodeMix', dict(data_type='RGBA', blend_type=mode)); self.set(n, 0, f); self.set(n, 6, a); self.set(n, 7, b); return n.outputs[2]
    def mixf(self, f, a, b): return self.new('ShaderNodeMix', None, _0=f, _2=a, _3=b).outputs[0]
    def rng(self, x, a, b, c=0., d=1., smooth=True):
        n = self.new('ShaderNodeMapRange', dict(interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR'))
        for i, v in enumerate((x, a, b, c, d)): self.set(n, i, v)
        return n.outputs[0]
    def noise(self, vec=None, scale=5., detail=3., rough=.55, dim='3D', w=None, out=0):
        n = self.new('ShaderNodeTexNoise', dict(noise_dimensions=dim), Scale=scale, Detail=detail, Roughness=rough)
        if vec is not None: self.set(n, 'Vector', vec)
        if w is not None: self.set(n, 'W', w)
        return n.outputs[out]
    def ramp(self, f, stops):
        n = self.new('ShaderNodeValToRGB', None, _0=f); e = n.color_ramp.elements
        while len(e) < len(stops): e.new(.5)
        for q, (p, c) in zip(e, stops): q.position = p; q.color = (*c[:3], 1)
        return n.outputs[0]
    def prop(self, name, out='Fac'): return self.new('ShaderNodeAttribute', dict(attribute_type='VIEW_LAYER', attribute_name=name)).outputs[out]
    def attr(self, name, out='Color'): return self.new('ShaderNodeAttribute', dict(attribute_name=name)).outputs[out]
    def geo(self, out): return self.new('ShaderNodeNewGeometry').outputs[out]
    def obj(self, out='Object'): return self.new('ShaderNodeTexCoord').outputs[out]
    def objinfo(self, out='Random'): return self.new('ShaderNodeObjectInfo').outputs[out]
    def sep(self, v): return self.new('ShaderNodeSeparateXYZ', None, _0=v).outputs
    def comb(self, x=0., y=0., z=0.): return self.new('ShaderNodeCombineXYZ', None, _0=x, _1=y, _2=z).outputs[0]
    def bump(self, h, strength=.3, dist=.02, normal=None):
        n = self.new('ShaderNodeBump', None, Strength=strength, Distance=dist, Height=h)
        if normal is not None: self.set(n, 'Normal', normal)
        return n.outputs[0]


def material(name):
    m = bpy.data.materials.get(name)
    if m: return m, None
    m = bpy.data.materials.new(name)
    if m.node_tree is None: m.use_nodes = True
    m.node_tree.nodes.clear(); return m, N(m.node_tree)


def bsdf(n, base, rough=.5, metal=0., normal=None, emit=None, estr=0., **kw):
    p = n.new('ShaderNodeBsdfPrincipled'); n.set(p, 'Base Color', base); n.set(p, 'Roughness', rough); n.set(p, 'Metallic', metal)
    if normal is not None: n.set(p, 'Normal', normal)
    if emit is not None: n.set(p, 'Emission Color', emit); n.set(p, 'Emission Strength', estr)
    for k, v in kw.items(): n.set(p, k.replace('_', ' '), v)
    return p.outputs[0]


def haze(n, sh, k=1 / 420., maxf=.93):
    d = n.new('ShaderNodeCameraData').outputs['View Distance']
    f = n.math('MULTIPLY', n.math('SUBTRACT', 1., n.math('EXPONENT', n.math('MULTIPLY', d, -k))), maxf)
    e = n.new('ShaderNodeEmission', None, Color=n.prop('xs_haze', 'Color'), Strength=1.)
    return n.new('ShaderNodeMixShader', None, _0=f, _1=sh, _2=e).outputs[0]


def out(n, sh): n.new('ShaderNodeOutputMaterial', None, Surface=sh)


def snow(name='XS_snow', far=False, ground=False):
    m, n = material(name)
    if not n: return m
    p = n.geo('Position'); big = n.noise(p, .7, 3.); fine = n.noise(p, 38., 3., .65)
    col = n.mix(big, (.72, .80, .95), (.90, .94, 1.))
    if far:
        out(n, haze(n, bsdf(n, col, .8))); return m
    h = n.add(n.mul(fine, .35), n.mul(n.noise(p, 7., 3.), 1.0))
    nor = n.bump(h, .35 if ground else .22, .03)
    # glints: a few random facets that light up when they face the camera
    v = n.new('ShaderNodeTexVoronoi', None, Scale=170. if ground else 230., Vector=p)
    d = n.new('ShaderNodeCameraData').outputs['View Distance']
    g = n.vec('DOT_PRODUCT', n.vec('NORMALIZE', n.vec('SUBTRACT', v.outputs['Color'], (.5, .5, .5))), n.geo('Incoming'))
    spark = n.mul(n.mul(n.rng(g, .985, 1.), n.rng(v.outputs['Distance'], .42, .15)), n.rng(d, 14., 3.))
    s = bsdf(n, col, .55, normal=nor, emit=(.75, .87, 1.), estr=n.mul(spark, 1.6), Subsurface_Weight=.25, Subsurface_Scale=.04, Subsurface_Radius=(.5, .7, 1.), Specular_IOR_Level=.35)
    out(n, haze(n, s, 1 / 520.)); return m


def fir(name='XS_fir', far=False):
    m, n = material(name)
    if not n: return m
    r = n.objinfo('Random'); o = n.obj('Object'); s = n.sep(o)
    radial = n.new('ShaderNodeVectorTransform', dict(vector_type='NORMAL', convert_from='OBJECT', convert_to='WORLD'), _0=n.comb(s[0], s[1], .35)).outputs[0]
    nor = n.vec('NORMALIZE', n.vec('ADD', n.geo('Normal'), n.vec('SCALE', n.vec('NORMALIZE', radial), s=1.1)))
    tip = n.attr('tint', 'Alpha'); c0 = n.mix(r, (.006, .030, .020), (.012, .038, .014)); c1 = n.mix(r, (.030, .105, .062), (.050, .125, .045))
    c = n.mix(tip, c0, c1); c = n.mix(n.mul(n.noise(o, 1.3), .6), c, (.02, .07, .06))
    # deep inside the tree is darker
    depth = n.rng(n.vec('LENGTH', n.comb(s[0], s[1], 0.)), 0., .8, .35, 1.)
    c = n.mix(1., c, n.comb(depth, depth, depth), 'MULTIPLY')
    if far: c = n.mix(1., c, (.75, .85, 1.), 'MULTIPLY')
    b = bsdf(n, c, .62, normal=nor, Specular_IOR_Level=.3)
    out(n, haze(n, b) if far else b); return m


def simple(name, col, rough=.5, metal=0., vary=.0, bump=0., bscale=30., tint=False, **kw):
    m, n = material(name)
    if not n: return m
    c = n.attr('tint') if tint else col
    if vary: c = n.mix(n.mul(n.noise(n.obj(), 6.), vary), c, (.01, .01, .012))
    nor = n.bump(n.noise(n.obj(), bscale, 4.), bump, .01) if bump else None
    out(n, bsdf(n, c, rough, metal, nor, **kw)); return m


def bulb(name='XS_bulb', strength=3.6, twinkle=.35, beat=.35):
    """string lights: colour from tint.rgb, phase from tint.a. A slow twinkle, a faint lift on the beat, and sparkle: now and then a bulb flashes white and
    dies away; how many do so follows the music (xs_spark, 0..1), and the whole string is a little brighter when it is loud (xs_warm)"""
    m, n = material(name)
    if not n: return m
    a = n.attr('tint', 'Alpha'); t = n.prop('xs_t'); ph = n.add(n.mul(a, 62.8), n.mul(n.objinfo('Random'), 40.))
    tw = n.math('SINE', n.add(n.mul(t, n.add(1.1, n.mul(a, 1.7))), ph)); tw = n.add(1., n.mul(tw, twinkle))
    sel = n.math('GREATER_THAN', n.math('FRACT', n.mul(a, 7.13)), .5)          # half of the bulbs answer the beat
    w = n.add(n.mul(t, n.add(1.05, n.mul(a, .5))), n.add(n.mul(a, 97.3), n.mul(n.objinfo('Random'), 31.))); u = n.math('FRACT', w)          # every bulb has turns of its own, about .7 s long
    rnd = n.new('ShaderNodeTexWhiteNoise', dict(noise_dimensions='2D'), Vector=n.comb(n.add(n.mul(a, 811.), n.mul(n.objinfo('Random'), 57.)), n.math('FLOOR', w), 0.)).outputs['Value']; d = n.math('SUBTRACT', 1., n.mul(n.prop('xs_spark'), .20))
    sp = n.mul(n.rng(rnd, d, n.add(d, .05)), n.mul(n.rng(u, 0., .07), n.math('POWER', n.math('SUBTRACT', 1., u), 4.))); tw = n.mul(n.add(tw, n.mul(sp, 5.)), n.prop('xs_warm'))
    s = n.mul(n.mul(n.add(tw, n.mul(n.mul(n.prop('xs_beat'), sel), beat)), strength), n.prop('xs_lights'))
    fres = n.new('ShaderNodeLayerWeight', None, Blend=.35).outputs['Facing']; c = n.attr('tint')
    core = n.mix(n.rng(fres, .75, .1), n.mix(1., c, c, 'MULTIPLY'), n.mix(.06, c, (1., .93, .82)))
    core = n.mix(n.mul(sp, .75), core, (1., .95, .88))
    out(n, n.new('ShaderNodeEmission', None, Color=core, Strength=s).outputs[0]); return m


def glow(name, col, strength):
    m, n = material(name)
    if not n: return m
    out(n, n.new('ShaderNodeEmission', None, Color=col, Strength=n.mul(n.prop('xs_lights'), strength)).outputs[0]); return m


def star(name='XS_star'):
    """the trees' stars: a steady warm glow that blazes when a section starts (xs_star)"""
    m, n = material(name)
    if not n: return m
    e = n.prop('xs_star'); out(n, n.new('ShaderNodeEmission', None, Color=n.mix(e, (1., .66, .24), (1., .86, .58)), Strength=n.mul(n.prop('xs_lights'), n.add(5., n.mul(e, 22.)))).outputs[0]); return m


def starburst(name='XS_burst'):
    """the light round a blazing star: camera-facing cards, additive: a soft glow, four long rays and four short ones"""
    m, n = material(name)
    if not n: return m
    q = n.sep(n.vec('SUBTRACT', n.obj('UV'), (.5, .5, 0))); x, y = (n.math('ABSOLUTE', q[i]) for i in (0, 1)); r = n.math('SQRT', n.add(n.mul(q[0], q[0]), n.mul(q[1], q[1]))); rim = n.rng(r, .5, .12)
    u, v = (n.math('ABSOLUTE', n.mul(n.math(op, q[0], q[1]), .7071)) for op in ('ADD', 'SUBTRACT'))
    ray = lambda a, b, thin, far: n.mul(n.math('EXPONENT', n.mul(a, -thin)), n.math('EXPONENT', n.mul(b, -far)))
    f = n.add(n.mul(n.math('EXPONENT', n.mul(r, -13.)), .9), n.mul(n.add(n.add(ray(x, y, 190., 7.), ray(y, x, 190., 7.)), n.mul(n.add(ray(u, v, 230., 15.), ray(v, u, 230., 15.)), .5)), 1.4))
    e = n.new('ShaderNodeEmission', None, Color=(1., .74, .40), Strength=n.mul(n.mul(n.mul(f, rim), n.prop('xs_star')), n.mul(n.prop('xs_lights'), 1.6))).outputs[0]; tr = n.new('ShaderNodeBsdfTransparent').outputs[0]
    out(n, n.new('ShaderNodeAddShader', None, _0=e, _1=tr).outputs[0]); m.surface_render_method = 'BLENDED'; return m


def bauble(name='XS_bauble'):
    m, n = material(name)
    if not n: return m
    c = n.attr('tint'); fr = n.new('ShaderNodeFresnel', None, IOR=1.6).outputs[0]
    # a fake warm reflection, so the balls read as glass without ray tracing
    r = n.new('ShaderNodeTexCoord').outputs['Reflection']; spots = n.rng(n.noise(r, 5.5, 0.), .62, .74)
    e = n.mix(n.rng(n.sep(r)[2], -.2, .7), (.42, .19, .06), (.05, .10, .22)); e = n.mix(spots, e, (3.2, 1.7, .7)); e = n.mix(.55, e, n.mix(1., e, c, 'MULTIPLY'))
    out(n, bsdf(n, c, .16, .55, emit=e, estr=n.add(.22, n.mul(fr, .8)), Coat_Weight=.6, Coat_Roughness=.05)); return m


def planks(name, w=.17, base=((.115, .050, .020), (.27, .135, .058)), snowy=0., axis=0, rough=.42, polar=False):
    m, n = material(name)
    if not n: return m
    p = n.obj(); s = n.sep(p)
    x, y = (s[1], s[0]) if axis == 1 else (s[0], s[2]) if axis == 2 else (s[0], s[1])
    if polar: x = s[2]; y = n.mul(n.math('ARCTAN2', s[0], n.add(s[1], 3.2)), polar)
    row = n.math('FLOOR', n.math('DIVIDE', y, w)); fr = n.math('FRACT', n.math('DIVIDE', y, w))
    wn = n.new('ShaderNodeTexWhiteNoise', dict(noise_dimensions='1D'), W=row).outputs[0]
    L = 2.6; xx = n.add(n.math('DIVIDE', x, L), n.mul(wn, 7.)); col = n.math('FLOOR', xx); fx = n.math('FRACT', xx)
    wn2 = n.new('ShaderNodeTexWhiteNoise', dict(noise_dimensions='2D'), Vector=n.comb(row, col)).outputs[0]
    grain = n.noise(n.comb(n.mul(x, 1.6), n.mul(y, 26.), n.mul(wn2, 30.)), 1., 5., .62)
    c = n.mix(n.add(n.mul(wn2, .55), n.mul(grain, .55)), *base)
    e = n.math('MINIMUM', n.math('MINIMUM', fr, n.math('SUBTRACT', 1., fr)), n.mul(n.math('MINIMUM', fx, n.math('SUBTRACT', 1., fx)), L / w))
    gap = n.rng(e, .0, .05); c = n.mix(gap, (.012, .006, .003), c)
    h = n.add(n.mul(gap, 1.), n.mul(grain, .25)); ro = n.mixf(grain, rough - .06, rough + .16)
    if snowy:
        q = n.geo('Position'); r = n.vec('DISTANCE', n.vec('MULTIPLY', q, (1, 1, 0)), (0, -3.2, 0))
        f = n.add(n.noise(q, 1.1, 5., .62), n.rng(r, 6.6, 9.6, -.30, .28)); sn = n.mul(n.rng(f, .60 - .1 * snowy, .78), .92)
        c = n.mix(sn, c, (.74, .81, .95)); ro = n.mixf(sn, ro, .75); h = n.add(h, n.mul(sn, .8))
    out(n, bsdf(n, c, ro, normal=n.bump(h, .5, .012), Coat_Weight=.12, Coat_Roughness=.25)); return m


def papers():
    """wrapping papers: 512 px tiles drawn here with PIL (our own patterns), a gift-wrap metre is about 3.3 tiles"""
    from PIL import Image, ImageDraw
    os.makedirs(CACHE, exist_ok=True); S = 1024
    def star(d, x, y, r, col, k=5, q=.42, rot=0.):
        a = np.arange(2 * k) * np.pi / k + rot - np.pi / 2; rr = np.where(np.arange(2 * k) % 2 == 0, r, r * q); d.polygon([(x + c * np.cos(b), y + c * np.sin(b)) for c, b in zip(rr, a)], fill=col)
    def flake(d, x, y, r, col, w):
        for i in range(6):
            a = i * np.pi / 3; ex, ey = np.cos(a), np.sin(a); d.line([(x, y), (x + r * ex, y + r * ey)], fill=col, width=w)
            for q in (.45, .72):
                for s in (-1, 1):
                    b = a + s * np.pi / 3.2; l = r * .3 * (1.3 - q); d.line([(x + r * q * ex, y + r * q * ey), (x + r * q * ex + l * np.cos(b), y + r * q * ey + l * np.sin(b))], fill=col, width=w)
    def wrap(fn):       # draw with wrap-around
        def g(d, x, y, r, *a, **k):
            for dx in (-S, 0, S):
                for dy in (-S, 0, S):
                    if -r <= x + dx <= S + r and -r <= y + dy <= S + r: fn(d, x + dx, y + dy, r, *a, **k)
        return g
    star, flake = wrap(star), wrap(flake); dot = wrap(lambda d, x, y, r, col: d.ellipse([x - r, y - r, x + r, y + r], fill=col))
    def tree(d, x, y, r, col, trunk):
        d.rectangle([x - r * .1, y + r * .6, x + r * .1, y + r * .95], fill=trunk)
        for k, (w, a, b) in enumerate(((.75, -.05, .7), (.58, -.5, .2), (.4, -.95, -.3))): d.polygon([(x, y + r * a - r * .1), (x - r * w, y + r * b), (x + r * w, y + r * b)], fill=col)
    tree = wrap(tree)
    R, G, W, Au, Na, Cr, Te = (150, 14, 22), (14, 74, 44), (244, 240, 230), (222, 168, 70), (20, 34, 84), (240, 226, 200), (22, 92, 104)
    def stripes(bg, fg, k=4, thin=None):
        def f(d):
            for i in range(2 * k + 2):
                x0 = (i - k) * S / k
                d.polygon([(x0, 0), (x0 + S / k * .45, 0), (x0 + S / k * .45 + S, S), (x0 + S, S)], fill=fg)
                if thin: a = x0 + S / k * .66; d.polygon([(a, 0), (a + S / k * .08, 0), (a + S / k * .08 + S, S), (a + S, S)], fill=thin)
        return bg, f
    def dots(bg, fg, r=62): return bg, lambda d: [dot(d, (i + .5 * (j % 2)) * S / 4, (j + .5) * S / 4, r, fg) for i in range(4) for j in range(4)]
    def stars(bg, fg, fg2): return bg, lambda d: [(star(d, (i + .5 * (j % 2)) * S / 3 + 90, (j + .5) * S / 4, 84 if (i + j) % 2 else 58, fg if (i + j) % 2 else fg2, rot=.3 * i)) for i in range(3) for j in range(4)]
    def flakes(bg, fg): return bg, lambda d: [(flake(d, (i + .5 * (j % 2)) * S / 3 + 90, (j + .5) * S / 4, 118 if (i + j) % 2 else 74, fg, 13), dot(d, (i + .5 * (j % 2)) * S / 3 + 260, (j + .5) * S / 4, 13, fg)) for i in range(3) for j in range(4)]
    def trees(bg, fg, tr): return bg, lambda d: [(tree(d, (i + .5 * (j % 2)) * S / 3 + 90, (j + .5) * S / 3, 120, fg, tr), dot(d, (i + .5 * (j % 2)) * S / 3 + 262, (j + .5) * S / 3, 15, tr)) for i in range(3) for j in range(3)]
    def plaid(bg, a, b, c):
        def f(d):
            im = np.zeros((S, S, 3), float) + bg; u = np.arange(S) / S * 2 % 1
            for lo, hi, col, al in ((.1, .4, a, .55), (.55, .62, b, .8), (.72, .79, b, .8), (.9, .93, c, .9)):
                k = (u > lo) & (u < hi); im[:, k] = im[:, k] * (1 - al * .6) + np.array(col) * al * .6; im[k] = im[k] * (1 - al * .6) + np.array(col) * al * .6
            return Image.fromarray(im.clip(0, 255).astype(np.uint8))
        return bg, f
    P = dict(redstripe=stripes(R, W), candy=stripes(W, R, 3, G), greendot=dots(G, W, 44), golddot=dots(Cr, Au, 60), navystar=stars(Na, Au, W), redstar=stars(R, Au, Cr), blueflake=flakes((44, 92, 148), W),
             whiteflake=flakes(W, (70, 118, 170)), greentree=trees(Cr, G, R), tealtree=trees(Te, W, Au), redplaid=plaid(R, G, W, Au), greenplaid=plaid(G, R, Au, W))
    mats = []
    for k, (bg, f) in P.items():
        m, n = material('XS_paper_' + k); mats.append(m)
        if not n: continue
        path = os.path.join(CACHE, 'paper_' + k + '.png')
        if not os.path.exists(path):
            im = Image.new('RGB', (S, S), bg); r = f(ImageDraw.Draw(im)); im = r if isinstance(r, Image.Image) else im; im.resize((512, 512), Image.LANCZOS).save(path)
        im = bpy.data.images.load(path, check_existing=True); im.pack() if not im.packed_file else None
        t = n.new('ShaderNodeTexImage', dict(image=im), Vector=n.obj('UV')).outputs[0]
        cre = n.noise(n.obj('Object'), 5., 2.)
        out(n, bsdf(n, n.mix(1., t, (.85, .85, .85), 'MULTIPLY'), .42 if k not in ('navystar', 'redstar') else .3, normal=n.bump(cre, .12, .02), Coat_Weight=.25, Coat_Roughness=.3))
    return mats


def smoke(name='XS_smoke'):
    m, n = material(name)
    if not n: return m
    uv = n.obj('UV'); d = n.vec('DISTANCE', uv, (.5, .5, 0)); a = n.attr('tint', 'Alpha')
    f = n.mul(n.mul(n.rng(d, .5, .05), n.rng(n.noise(n.vec('ADD', uv, n.geo('Position')), 2.6, 3.), .25, .75)), a)
    e = n.new('ShaderNodeEmission', None, Color=(.11, .13, .20), Strength=1.).outputs[0]; tr = n.new('ShaderNodeBsdfTransparent').outputs[0]
    out(n, n.new('ShaderNodeMixShader', None, _0=f, _1=tr, _2=e).outputs[0]); m.surface_render_method = 'BLENDED'; return m


def halo(name='XS_halo'):
    """soft light in the misty air round lanterns: camera-facing cards, additive"""
    m, n = material(name)
    if not n: return m
    d = n.vec('DISTANCE', n.obj('UV'), (.5, .5, 0)); f = n.math('POWER', n.rng(d, .5, 0., smooth=False), 3.)
    e = n.new('ShaderNodeEmission', None, Color=n.attr('tint'), Strength=n.mul(f, n.prop('xs_lights'))).outputs[0]; tr = n.new('ShaderNodeBsdfTransparent').outputs[0]
    out(n, n.new('ShaderNodeAddShader', None, _0=e, _1=tr).outputs[0]); m.surface_render_method = 'BLENDED'; return m
