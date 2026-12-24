/* pf_orch.c - see pf_orch.h. Struck things are sums of decaying modes at the frequencies physics gives them; organ pipes and
 * singers are sums of harmonics with their own small unsteadiness. */
#include "pf_orch.h"
#include <math.h>
#define TAU 6.283185307179586

static double rnd(unsigned *s) { *s = *s * 1664525u + 1013904223u; return (*s >> 8) / 16777216.; }
static double rs(unsigned *s) { return 2 * rnd(s) - 1; }
static double mn(double a, double b) { return a < b ? a : b; }
/* what a mallet in contact for tc seconds (a half-sine push) leaves of a mode at f */
static double mallet(double f, double tc) { double x = 2 * f * tc, d = 1 - x * x; return fabs(d) < 1e-3 ? .785 : fabs(cos(TAU / 2 * f * tc) / d); }

/* one decaying mode; the force builds up over tc, so it starts without a click. bend: extra pitch at the start, dying with rate br */
static void mode(double f, double a, double t60, double tc, double ph, double pan, double bend, double br, float *L, float *R, long at, long n, double sr)
{
    if (f > .45 * sr || a < 1e-7) return;
    double r = exp(-6.908 / (t60 * sr)), c = cos(TAU * f / sr) * r, s = sin(TAU * f / sr) * r, x = cos(ph), y = sin(ph), gl = a * sqrt(.5 * (1 - pan)), gr = a * sqrt(.5 * (1 + pan));
    long m = (long)(1.15 * t60 * sr), k, u = (long)(tc * sr) + 1; if (at + m > n) m = n - at;
    double b = bend, bd = exp(-br * 64 / sr);
    for (k = 0; k < m; k++) {
        if (bend != 0 && k % 64 == 0) { double w = TAU * f * (1 + b) / sr; c = cos(w) * r; s = sin(w) * r; b *= bd; }
        double z = x * c - y * s, e = k < u ? .5 - .5 * cos(TAU / 2 * k / u) : 1; y = x * s + y * c; x = z;
        if (at + k >= 0) { L[at + k] += (float)(gl * e * y); R[at + k] += (float)(gr * e * y); }
    }
}
/* band of noise that dies away: the knock of a mallet */
static void knock(double f, double q, double a, double t60, unsigned *s, float *L, float *R, long at, long n, double sr)
{
    double w = TAU * f / sr, r = exp(-w / (2 * q)), c = 2 * r * cos(w), y1 = 0, y2 = 0, d = exp(-6.908 / (t60 * sr)), e = a * (1 - r) * 2; long k, m = (long)(t60 * 1.2 * sr);
    for (k = 0; k < m && at + k < n; k++) { double y = c * y1 - r * r * y2 + e * rs(s); y2 = y1; y1 = y; e *= d; if (at + k >= 0) { L[at + k] += (float)y; R[at + k] += (float)y; } }
}

/* A tubular bell is a free tube: its modes go as the squares of 3, 5, 7, 9 ... The ear takes 9, 11 and 13 (close to 2 : 3 : 4) for
 * harmonics and hears a strike note an octave under the first of them. Every mode is a slightly split pair, hence the slow waver. */
static void chime(double f0, double vel, unsigned *s, float *L, float *R, long at, long n, double sr)
{
    static const double A[12] = {.10, .28, .55, 1, .95, .72, .5, .36, .25, .17, .11, .07}; int i, j;
    for (i = 0; i < 12; i++) {
        double q = 2 * i + 3, f = 2 * f0 * q * q / 81 / sqrt(1 + 2.2e-4 * q * q) * sqrt(1 + 2.2e-4 * 81), T = 11 / (1 + pow(f / 1500, 1.15)), split = .12 + .5 * rnd(s);
        for (j = 0; j < 2; j++) mode(f + (j ? split : 0), .085 * vel * A[i] * mallet(f, .00045 / (.55 + .6 * vel)) * (j ? .45 : 1), T * (j ? 1.15 : 1), .0006, TAU * rnd(s), .25 * rs(s), 0, 0, L, R, at, n, sr);
    }
    knock(1900, 1.2, .10 * vel, .05, s, L, R, at, n, sr);
}
static void glock(double f0, double vel, unsigned *s, float *L, float *R, long at, long n, double sr)
{
    static const double Q[5] = {1, 2.756, 5.404, 8.933, 13.34}, A[5] = {1, .34, .2, .1, .05}; int i;
    for (i = 0; i < 5; i++) { double f = f0 * Q[i]; mode(f, .2 * vel * A[i] * mallet(f, .00009 / (.5 + .6 * vel)), 3.4 / (1 + pow(f / 3200, 1.3)), .0002, TAU * rnd(s), .1 * rs(s), 0, 0, L, R, at, n, sr); }
    mode(f0 * 1.0007, .05 * vel, 3 / (1 + f0 / 3200), .0002, 0, 0, 0, 0, L, R, at, n, sr);
    knock(5200, 1, .09 * vel, .012, s, L, R, at, n, sr);
}
/* One shake of a stick of 25 small bells: the set is always the same, which jingles and how often is not */
static void sleigh(double vel, unsigned *s, float *L, float *R, long at, long n, double sr)
{
    unsigned set = 4711; int b, i, k;
    for (b = 0; b < 25; b++) {
        double base = 2300 * pow(2, 1.15 * rnd(&set)), pan = .7 * rs(&set), F[4], G[4];
        for (i = 0; i < 4; i++) { F[i] = base * (i ? 1 + .47 * i + .25 * rnd(&set) : 1); G[i] = (.4 + rnd(&set)) / (1 + .5 * i); }
        for (k = 0; k < 4; k++) {
            double t = k * .021 + .016 * rnd(s) + (k > 1 ? .02 : 0), a = .02 * vel * pow(rnd(s), 1.6) / (1 + .9 * k);
            for (i = 0; i < 4; i++) mode(F[i], a * G[i], .32 / (1 + F[i] / 7000), .0002, TAU * rnd(s), pan, 0, 0, L, R, at + (long)(t * sr), n, sr);
        }
    }
}
/* A kettledrum's air pulls the modes that move sideways towards 2 : 3 : 4 : 5, which is why it has a pitch; the ones that pump the
 * kettle's air die at once and are the thump. A hard stroke starts a little sharp. */
static void timpani(double f0, double vel, unsigned *s, float *L, float *R, long at, long n, double sr)
{
    static const double Q[9] = {1, 1.504, 1.983, 2.44, 2.89, 3.33, .85, 1.72, 2.62}, A[9] = {1, .62, .4, .24, .14, .08, .8, .45, .3}, T[9] = {2.8, 2.6, 2.1, 1.7, 1.3, 1, .35, .22, .18}; int i;
    double tc = .0055 - .0032 * vel, bend = .012 * vel * vel;
    for (i = 0; i < 9; i++) mode(f0 * Q[i], .42 * vel * A[i] * mallet(f0 * Q[i], tc), T[i] * pow(110 / f0, .3), .0015, TAU * .25 * rs(s), .12 * rs(s), bend, 9, L, R, at, n, sr);
    knock(230, .8, .5 * vel * vel, .06, s, L, R, at, n, sr); knock(1400, .7, .10 * vel * vel, .02, s, L, R, at, n, sr);
}
static void bassdrum(double vel, unsigned *s, float *L, float *R, long at, long n, double sr)
{
    static const double Q[9] = {1, 1.58, 2.1, 2.24, 2.9, 3.3, 3.62, 4.4, 5.2}; int i;
    for (i = 0; i < 9; i++) mode(41 * Q[i], .5 * vel / (1 + .55 * i) * mallet(41 * Q[i], .009 - .005 * vel), 2.3 / (1 + .35 * i), .003, TAU * .2 * rs(s), .15 * rs(s), .05 * vel, 7, L, R, at, n, sr);
    knock(120, .7, .8 * vel * vel, .09, s, L, R, at, n, sr); knock(900, .6, .05 * vel * vel, .03, s, L, R, at, n, sr);
}
/* A roll on a hanging cymbal: hundreds of modes fed by the sticks; the louder it gets, the more energy climbs into the high ones */
static void swell(double vel, double hold, unsigned *s, float *L, float *R, long at, long n, double sr)
{
    int i; long k, h = (long)(hold * sr);
    for (i = 0; i < 420; i++) {
        double u = (i + rnd(s)) / 420, f = 260 * pow(52, u), T = 5.5 / (1 + pow(f / 2600, .9)), r = exp(-6.908 / (T * sr)), w = TAU * f / sr, c = r * cos(w), q = r * sin(w), x = 0, y = 0, pan = .8 * rs(s), gl = sqrt(.5 * (1 - pan)), gr = sqrt(.5 * (1 + pan)), p = 1.6 + 2.6 * u, e = 0, g = .009 * vel * sqrt(1 - r) * (f < 700 ? .5 : 1) * pow(3000 / (f + 1500), .35) * 9;
        long m = h + (long)(1.1 * T * sr);
        for (k = 0; k < m && at + k < n; k++) {
            if (k % 256 == 0) { double t = (double)k / h; e = k < h ? g * pow(t, p) * (.75 + .25 * sin(TAU * 13.5 * k / sr + (i & 1) * 3.1)) : 0; }
            double z = x * c - y * q + (e > 0 ? e * rs(s) : 0); y = x * q + y * c; x = z;
            if (at + k >= 0) { L[at + k] += (float)(gl * y); R[at + k] += (float)(gr * y); }
        }
    }
}
/* A principal chorus: 8', 4', 2 2/3', 2' and a mixture, and from vel .8 a reed. Every pipe is tuned by hand, speaks with a breath of its
 * own noise, and rides on the same slightly unsteady wind. */
static void organ(double f0, double vel, double hold, unsigned *s, float *L, float *R, long at, long n, double sr)
{
    static const double M[8] = {1, 2, 3, 4, 6, 8, 1, .5}, G[8] = {1, .7, .3, .42, .2, .2, .55, .5}; int i, h; long k;
    for (i = 0; i < 8; i++) {
        int reed = i == 6; double g = G[i] * (i > 3 && i < 6 ? mn(1, 1.4 * vel) : 1), pf = f0 * M[i] * pow(2, rs(s) * 2.2 / 1200), pan = .55 * rs(s), gl, gr, w1 = 1.1 + rnd(s), w2 = 2.9 + rnd(s), p1 = TAU * rnd(s);
        if ((reed && vel < .8) || (i == 7 && f0 > 140)) continue;
        while (pf > 4200) pf /= 2;                                /* mixtures break back */
        gl = sqrt(.5 * (1 - pan)); gr = sqrt(.5 * (1 + pan));
        double on = .018 + 5. / pf + .012 * rnd(s), off = .05 + 5. / pf, lag = .012 * rnd(s); long m = (long)((hold + off * 7) * sr), a0 = at + (long)(lag * sr);
        for (h = 1; h <= (reed ? 26 : 9) && h * pf < 11000; h++) {
            double a = .05 * g * (reed ? 1 / (1 + .16 * h) * (1 / (1 + pow(h * pf / 3000, 2))) : pow(h, h & 1 ? -1.35 : -1.6)), ph = TAU * rnd(s), e = 0, x = 0, y = 0, c = 1, si = 0, w = TAU * pf * h / sr, up = 1 - exp(-(1 + .25 * h) / (on * sr)), dn = exp(-1 / (off * sr)), dw = 0;
            for (k = 0; k < m && a0 + k < n; k++) {
                if (k % 64 == 0) { double t = k / sr; dw = w * (1 + 3.5e-4 * (sin(w1 * t * TAU + p1) + .6 * sin(w2 * t * TAU))); x = cos(ph); y = sin(ph); c = cos(dw); si = sin(dw); ph = fmod(ph + 64 * dw, TAU); }
                e = k < hold * sr ? e + up * (1 - e) : e * dn; { double z = x * c - y * si; y = x * si + y * c; x = z; }
                if (a0 + k >= 0) { double v = a * e * y; L[a0 + k] += (float)(gl * v); R[a0 + k] += (float)(gr * v); }
            }
        }
        if (!reed) knock(mn(pf * 3, 6000), 5, .05 * g, .07, s, L, R, a0, n, sr);
    }
}
/* A section of singers on one note. Each has a voice (formants), a vibrato and a moment of coming in of their own. */
static void choir(double midi, double vel, double hold, int oo, unsigned *s, float *L, float *R, long at, long n, double sr)
{
    static const double Fm[2][5] = {{650, 1080, 2500, 2900, 3350}, {330, 720, 2400, 2850, 3300}}, Ff[2][5] = {{820, 1220, 2850, 3600, 4500}, {370, 800, 2750, 3500, 4400}}, A[2][5] = {{1, .55, .22, .24, .1}, {1, .22, .045, .05, .02}}, B[5] = {95, 110, 160, 190, 240};
    int men = midi < 59, v, h, i; long k;
    for (v = 0; v < 7; v++) {
        double f0 = 440 * pow(2, (midi - 69 + .09 * rs(s)) / 12), size = 1 + .06 * rs(s), rate = 4.9 + 1.1 * rnd(s), dep = (.18 + .22 * rnd(s)) / 12 * .693, vp = TAU * rnd(s), pan = .85 * rs(s), gl = sqrt(.5 * (1 - pan)), gr = sqrt(.5 * (1 + pan));
        double lag = .07 * rnd(s), on = .07 + .09 * rnd(s) + .1 * (1 - vel), off = .09 + .06 * rnd(s), ph = rnd(s), e = 0, j = 0, jt = 0, am = 1, amt = 1, y1[5] = {0}, y2[5] = {0}, amp[64] = {0}, step[64] = {0};
        int H = (int)mn(60, 5600 / f0); long m = (long)((hold + 7 * off) * sr), a0 = at + (long)(lag * sr); double up = 1 - exp(-1 / (on * sr)), dn = exp(-1 / (off * sr)), dph = 0, tilt = 1.75 - .55 * vel;
        for (k = 0; k < m && a0 + k < n; k++) {
            if (k % 64 == 0) {
                double t = k / sr, vib = dep * mn(1, t / .5) * sin(TAU * rate * t + vp); if (k % 2048 == 0) { jt = .006 * rs(s); amt = 1 + .16 * rs(s); } j += .03 * (jt - j); am += .03 * (amt - am);
                double f = f0 * (1 + vib + j - .012 * exp(-t / .06)); dph = f / sr;
                for (h = 1; h <= H; h++) {
                    double x = 0, g = pow(h, -tilt); for (i = 0; i < 5; i++) { double F = (men ? Fm : Ff)[oo][i] * size, d = (h * f - F) / B[i]; x += A[oo][i] / sqrt(1 + d * d); }
                    step[h] = (g * (x + .015) * am - amp[h]) / 64; if (k == 0) { amp[h] = g * x; step[h] = 0; }
                }
            }
            e = k < hold * sr ? e + up * (1 - e) : e * dn; ph += dph; if (ph >= 1) ph -= 1;
            /* harmonics by the angle-sum recurrence */
            double c = cos(TAU * ph), si = sin(TAU * ph), cr = 1, sn = 0, y = 0;
            for (h = 1; h <= H; h++) { double z = cr * c - sn * si; sn = cr * si + sn * c; cr = z; amp[h] += step[h]; y += amp[h] * (h & 1 ? sn : cr); }
            { double ns = rs(s) * .012; for (i = 1; i < 4; i++) { double F = (men ? Fm : Ff)[oo][i] * size, r = 1 - 3.14 * 1.6 * B[i] / sr, z = 2 * r * cos(TAU * F / sr) * y1[i] - r * r * y2[i] + ns; y2[i] = y1[i]; y1[i] = z; y += .06 * z; } }
            y *= .075 * e * (.25 + .75 * vel); if (a0 + k >= 0) { L[a0 + k] += (float)(gl * y); R[a0 + k] += (float)(gr * y); }
        }
    }
}
/* ---- sung syllables. Vowels: five resonances, their levels (round numbers near published averages for tenors and sopranos) */
typedef struct { double f[5], a[5]; } shape;
static shape vowel(int v, int men)
{
    static const double F[2][5][5] = {{{780, 1200, 2850, 3700, 4700}, {460, 1950, 2800, 3650, 4700}, {320, 2250, 2950, 3800, 4800}, {480, 860, 2800, 3700, 4700}, {350, 760, 2700, 3650, 4700}},
                                      {{650, 1080, 2600, 2900, 3300}, {430, 1700, 2550, 3000, 3500}, {300, 1950, 2750, 3150, 3550}, {430, 820, 2550, 2850, 3250}, {330, 680, 2450, 2850, 3300}}};
    static const double A[5][5] = {{1, .55, .2, .2, .08}, {1, .5, .3, .18, .06}, {1, .5, .32, .18, .06}, {1, .4, .1, .11, .04}, {1, .22, .05, .06, .02}};
    shape s; int i; for (i = 0; i < 5; i++) { s.f[i] = F[men][v][i]; s.a[i] = A[v][i]; } return s;
}
static int which(const char *set, int c) { int i; for (i = 0; set[i]; i++) if (set[i] == c) return i; return -1; }
void pf_orch_sing(const pf_sung *q, float *L, float *R, long at, long n, double sr)
{
    /*                              l     n     m     g     d     r     j     h     s  */
    static const double LEN[9] = {.070, .080, .080, .055, .050, .050, .090, .060, .110}, SHUT[9] = {.38, .30, .28, .10, .10, .26, .60, .03, 0};
    static const double LF[9][3] = {{350, 1150, 2700}, {270, 1450, 2400}, {260, 950, 2200}, {300, 1900, 2300}, {300, 1750, 2600}, {420, 1300, 1750}, {290, 2150, 2900}, {0}, {0}}, LA[9][3] = {{1, .16, .08}, {1, .05, .04}, {1, .04, .02}, {1, .1, .05}, {1, .1, .05}, {1, .25, .12}, {1, .25, .2}, {0}, {0}};
    static const double B[5] = {90, 110, 160, 200, 250};
    const int con = q->cons ? which("lnmgdrjhs", q->cons) : -1, va = which("aeiou", q->vowel), vb = q->then ? which("aeiou", q->then) : va, men = q->midi < 59; const double pre = con < 0 ? 0 : LEN[con]; int v, h, i; long k;
    for (v = 0; v < q->voices; v++) {
        unsigned who = (q->part * 131u + v) * 2654435761u + 777u, s = (q->seed * 31u + v) * 2654435761u + 12345u; rnd(&who); rnd(&s);
        /* the singer: always the same */
        const double size = 1 + .055 * rs(&who), rate = 4.8 + 1.2 * rnd(&who), dep = (.14 + .26 * rnd(&who)) / 12 * .693, habit = 9 * q->loose * (rs(&who) + rs(&who)) * .7, early = .022 * rs(&who), x0 = q->voices > 1 ? 2. * v / (q->voices - 1) - 1 : 0, breath = .6 + .8 * rnd(&who);
        const double pan = fmax(-.97, fmin(.97, q->pan + q->width * (x0 + .15 * rs(&who)))), gl = sqrt(.5 * (1 - pan)), gr = sqrt(.5 * (1 + pan));
        /* this note */
        const double f0 = 440 * pow(2, (q->midi - 69 + .01 * (habit + 7 * q->loose * rs(&s))) / 12), lag = .012 + early + .016 * rs(&s), vp = TAU * rnd(&s), reach = q->from > 0 && fabs(q->from - q->midi) < 9 ? (con < 0 ? 1 : .35) * (q->from - q->midi) : 0, sc = rnd(&s), scoop = .01 * q->loose * (25 + 95 * sc * sc) * (con < 0 && reach == 0 ? 1 : .7);
        const double on = con < 0 ? .06 + .05 * rnd(&s) + .06 * (1 - q->vel) : .022 + .014 * rnd(&s), off = .05 + .045 * rnd(&s), move = .5 + .25 * rnd(&s), sway = .10 * rs(&s), swr = .25 + .3 * rnd(&s), tilt = 1.75 - .6 * q->vel; const int H = (int)mn(60, 5800 / f0);
        double ph = rnd(&s), e = 0, j = 0, jt = 0, am = 1, amt = 1, amp[64] = {0}, step[64] = {0}, dph = 0, ref = 0, n1 = 0, n2 = 0, b1 = 0, b2 = 0, hiss = 0, hf = 1000, hq = 3;
        const shape a = vowel(va, men), b = vowel(vb, men), ah = vowel(0, men); shape lo = a; if (con >= 0 && con < 7) for (i = 0; i < 5; i++) { lo.f[i] = i < 3 ? LF[con][i] : a.f[i]; lo.a[i] = i < 3 ? LA[con][i] : .02; }
        for (h = 1; h <= H; h++) { double x = 0; for (i = 0; i < 5; i++) { double F = ah.f[i] * size, d; if (i == 0 && F < f0) F = f0; d = (h * f0 - F) / B[i]; x += ah.a[i] / sqrt(1 + d * d); } x *= pow(h, -tilt); ref += x * x; }
        const long m = (long)((pre + q->hold + 8 * off) * sr), a0 = at + (long)((lag - pre) * sr);
        for (k = 0; k < m && a0 + k < n; k++) {
            const double t = k / sr - pre;
            if (k % 64 == 0) {
                double vib = dep * mn(1, fmax(0, t - .08) / .45) * sin(TAU * rate * t + vp), near = t < 0 ? 0 : 1 - exp(-t / .03), u = fmax(0, mn(1, t / q->hold)), w = va == vb ? 0 : q->evolve == 1 ? u * u * (3 - 2 * u) * (.75 + .5 * move) + sway * sin(TAU * (swr * t + move)) * mn(1, t) : q->evolve == 2 ? sin(TAU / 2 * pow(u, .7 + .8 * (move - .4))) + sway * sin(TAU * swr * t) : (t / q->hold - move) / .25, got = 0, f, z[64];
                if (k % 2048 == 0) { jt = .0065 * q->loose * rs(&s); amt = 1 + .2 * rs(&s); } j += .03 * (jt - j); am += .03 * (amt - am);
                f = f0 * (1 + vib + j) * pow(2, (reach * exp(-fmax(0, t + .5 * pre) / .045) - scoop * exp(-fmax(0, t + pre) / .075)) / 12); dph = f / sr;
                for (h = 1; h <= H; h++) {
                    double x = 0; w = fmax(0, mn(1, w)); for (i = 0; i < 5; i++) { double Fv = a.f[i] + w * (b.f[i] - a.f[i]), Av = a.a[i] + w * (b.a[i] - a.a[i]), F = (lo.f[i] + near * (Fv - lo.f[i])) * size, d; if (i == 0 && F < f) F = f; d = (h * f - F) / B[i]; x += (lo.a[i] + near * (Av - lo.a[i])) / sqrt(1 + d * d); }
                    z[h] = pow(h, -tilt) * (x + .012); got += z[h] * z[h];
                }
                got = pow(ref / (got + 1e-9), .35) * am * (1 + .14 * sin(TAU / 2 * fmax(0, mn(1, t / q->hold))) * (q->hold > 1));       /* ee and oo nearly as loud as ah */
                for (h = 1; h <= H; h++) { step[h] = (z[h] * got - amp[h]) / 64; if (k == 0) { amp[h] = z[h] * got; step[h] = 0; } }
            }
            { double to = t >= q->hold ? 0 : t >= 0 ? 1 : con < 0 ? 0 : SHUT[con], tc = t >= q->hold ? off : t >= 0 ? on : .012; e += (to - e) * (1 - exp(-1 / (tc * sr))); }
            ph += dph; if (ph >= 1) ph -= 1;
            double c = cos(TAU * ph), si = sin(TAU * ph), cr = 1, sn = 0, y = 0; for (h = 1; h <= H; h++) { double x = cr * c - sn * si; sn = cr * si + sn * c; cr = x; amp[h] += step[h]; y += amp[h] * (h & 1 ? sn : cr); }
            y *= e;
            /* the noise of s, h and the burst of g and d; a breath under every vowel */
            hiss = 0; if (con == 8 && t < .02) { hf = 6300; hq = 1.4; hiss = .55 * mn(1, (t + pre) / .035) * mn(1, fmax(0, (.02 - t) / .035)); } else if (con == 7 && t < .05) { hf = a.f[1]; hq = 1.5; hiss = .30 * mn(1, (t + pre) / .03) * fmax(0, mn(1, (.05 - t) / .05)); } else if ((con == 3 || con == 4) && t > -.012) { hf = con == 3 ? 1900 : 3600; hq = 2; hiss = .55 * exp(-(t + .012) / .010); }
            { double r = exp(-TAU / 2 * hf / hq / sr), g = (1 - r) * 3, x = 2 * r * cos(TAU * hf / sr) * n1 - r * r * n2 + g * rs(&s); n2 = n1; n1 = x; y += hiss * x * (.5 + .5 * q->vel); }
            { double r = exp(-TAU / 2 * 700 / sr), F = a.f[1] * size, x = 2 * r * cos(TAU * F / sr) * b1 - r * r * b2 + .05 * rs(&s); b2 = b1; b1 = x; y += .022 * breath * e * x; }
            y *= .075 * (.25 + .75 * q->vel); if (a0 + k >= 0) { L[a0 + k] += (float)(gl * y); R[a0 + k] += (float)(gr * y); }
        }
    }
}
void pf_orch_note(int kind, double midi, double vel, double hold, unsigned seed, float *L, float *R, long at, long n, double sr)
{
    unsigned s = seed * 2654435761u + 12345u; double f = 440 * pow(2, (midi - 69) / 12); rnd(&s);
    switch (kind) {
    case PF_CHIME: chime(f, vel, &s, L, R, at, n, sr); break;
    case PF_GLOCK: glock(f, vel, &s, L, R, at, n, sr); break;
    case PF_SLEIGH: sleigh(vel, &s, L, R, at, n, sr); break;
    case PF_TIMPANI: timpani(f, vel, &s, L, R, at, n, sr); break;
    case PF_BASSDRUM: bassdrum(vel, &s, L, R, at, n, sr); break;
    case PF_SWELL: swell(vel, hold, &s, L, R, at, n, sr); break;
    case PF_ORGAN: organ(f, vel, hold, &s, L, R, at, n, sr); break;
    case PF_CHOIR_AH: case PF_CHOIR_OO: choir(midi, vel, hold, kind == PF_CHOIR_OO, &s, L, R, at, n, sr); break;
    }
}
