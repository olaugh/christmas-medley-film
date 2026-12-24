// extract_perform.mjs - what the band really plays: runs the riff editor's own reader and perform.js on .rock files and prints the notes as JSON.
// node extract_perform.mjs perform.mjs rock.js song.rock:g1=rhythm,g2=lead,bass=bass,drums=drums [song2.rock:...]
import fs from 'node:fs'; import { pathToFileURL } from 'node:url';
const [, , perf, rock, ...jobs] = process.argv, P = await import(pathToFileURL(perf)), notes = [];
// the editor's reader (it clamps and drops what the editor would): taken from rock.js, which can't be imported outside a browser
let read = null; try {
  const src = fs.readFileSync(rock, 'utf8'), one = (re) => { const m = re.exec(src); if (!m) throw Error('no ' + re); return m[0].replace(/^export /, ''); };
  read = new Function('P', 'const S = null;' + [/^const blank = .*$/m, /^const extras = .*$/m, /^const own = .*$/m, /^export function read\(text\) \{[\s\S]*?^\}/m].map(one).join('\n') + '\nreturn read;')(P); read(fs.readFileSync(jobs[0].split(':')[0], 'utf8'));
} catch (e) { read = null; notes.push('the editor\'s reader could not be reused (' + e.message + '): plain parsing instead'); }
const plain = (t) => { const s = JSON.parse(t); for (const r of s.riffs) for (const p of ['g1', 'g2', 'bass', ...P.EXTRA]) if (r[p] !== undefined) r[p] = P.parsePart(r[p]); return s; };
const WHAT = [['crash1'], ['crash2'], ['ride'], ['ride', 'bell'], ['hat', 'open'], ['hat', 'closed'], ['hat', 'foot'], ['tom1'], ['tom2'], ['floor'], ['snare'], ['kick']];
const out = { notes, files: [] };
for (const job of jobs) {
  const i = job.lastIndexOf(':'), file = job.slice(0, i), map = Object.fromEntries(job.slice(i + 1).split(',').map((x) => x.split('='))), song = (read || plain)(fs.readFileSync(file, 'utf8')), pf = P.perform(song, { mode: 'song', once: true, limit: 1500 }), F = { file, dur: pf.dur, parts: {}, riffs: pf.list.map((e) => ({ name: song.riffs[e.riff].name, t: e.t, len: e.len, bars: song.riffs[e.riff].bars, beats: song.riffs[e.riff].beats, sub: song.riffs[e.riff].sub, key: song.riffs[e.riff].key ?? song.key ?? null, steady: e.a === e.z })), tuning: { guitar: P.opensOf(song, 'g1'), guitar2: P.opensOf(song, 'g2'), bass: P.opensOf(song, 'bass') }, human: song.feel.human };
  for (const [p, name] of Object.entries(map)) {
    if (!pf.parts[p]) continue; const tk = pf.parts[p][0], L = [];
    if (p === 'drums') {      // a hit and its written step: the nearest one that has this drum
      const inv = {}; [5, 6, 7, 8, 3, 2, 4, 9, 10, 11, 1, 0].forEach((v, k) => (inv[v] = k));
      const W = {}; for (const e of pf.list) { const r = song.riffs[e.riff], n = P.steps(r); for (let k = 0; k < 12; k++) for (let s = 0; s < n; s++) if (((r.drums[k] || '')[s] || '.') !== '.') (W[k] ||= []).push([e.t + P.secs(e, s / r.sub), r.drums[k][s]]); }
      const at = {}; for (const [t, d, v] of tk.notes) { const k = inv[d], c = (W[k] || []).reduce((a, x, j) => (j >= (at[k] || 0) && (a < 0 || Math.abs(x[0] - t + .02) < Math.abs(W[k][a][0] - t + .02)) ? j : a), -1), w = c >= 0 ? W[k][c] : [t - .02, 'x']; at[k] = c + 1; L.push({ t, end: t, wt: w[0], what: WHAT[k][0], ...(WHAT[k][1] ? { how: WHAT[k][1] } : {}), num: k, force: v, ...(w[1] === 'X' ? { accent: true } : {}), ...(w[1] === 'o' ? { ghost: true } : {}) }); }
      F.parts[name] = L; continue; }
    // a performed row has no link to its cell. On one string the order is that of the tab, so they pair off exactly
    const src = [], shad = (r) => (p === 'bass' && r.follow ? P.shadow(r.g1 || {}, song.tuning, P.capoOf(song, 'g1')) : r[p] || {}); pf.list.forEach((e) => { const r = song.riffs[e.riff], c = shad(r), n = P.steps(r); for (const s of Object.keys(c).map(Number).sort((a, b) => a - b)) if (s < n) src.push({ s, r, e, c: c[s], t0: e.t + P.secs(e, s / r.sub) }); });
    let lastDown = false, lastT = -9; src.forEach((x, i) => { if (!Object.keys(x.c.n).length) return; const nx = src[i + 1], fast = x.t0 - lastT < .135 || (nx && nx.t0 - x.t0 < .135), tap = x.c.a.includes('t'); x.down = tap || (fast ? !(lastDown && x.t0 - lastT < .135) : true); if (!tap) { lastT = x.t0; lastDown = x.down; } });       // the picking rule of perform.js
    const rows = {}, cells = {}; for (const n of tk.notes) (rows[n[2]] ||= []).push(n); src.forEach((x, i) => { for (const s in x.c.n) (cells[s] ||= []).push([x, i]); });
    for (const s in cells) { const R = rows[s] || []; if (R.length !== cells[s].length) throw Error(`${file} ${p} string ${s}: ${R.length} played, ${cells[s].length} written`);
      let legato = null; cells[s].forEach(([x, i], j) => {
        const n = R[j], a = x.c.a, nx = src[i + 1], same = nx && nx.c.n[s] !== undefined, open = P.opensOf(song, p)[s - 1], o = { t: n[0], end: n[1], wt: x.t0, midi: open + x.c.n[s], string: +s, fret: x.c.n[s], force: n[4], down: !!x.down };
        if (Math.abs(n[0] - .02 - x.t0) > .15) throw Error(`${file} ${p} string ${s}: a note ${n[0]} is far from its step ${x.t0}`);
        if (a.includes('p')) o.pm = true; if (a.includes('x')) o.dead = true; if (a.includes('!')) o.accent = true; if (a.includes('r')) o.ring = true; if (a.includes('n')) o.harmonic = true; if (a.includes('t')) o.tap = true;
        if (legato) o.from = legato; legato = null; if (a.includes('s') && same) { o.slide = nx.c.n[s]; legato = 'slide'; } else if (a.includes('h') && same) legato = nx.c.n[s] > x.c.n[s] ? 'hammer' : 'pull';
        if (n[12]) { const C = []; for (let k = 0; k < n[12]; k++) C.push([tk.curves[2 * (n[11] + k)], tk.curves[2 * (n[11] + k) + 1]]); if (/[bBd]/.test(a)) o.bend = C.filter((_, k) => k % 6 === 0 || k < 4).map(([u, v]) => [+u.toFixed(3), +v.toFixed(3)]);
          else if (o.slide === undefined) { const pk = []; for (let k = 2; k < C.length - 1; k++) if (C[k][1] > C[k - 1][1] && C[k][1] >= C[k + 1][1] && C[k][1] > .03) pk.push(C[k][0]); o.vib = +Math.max(...C.map((c) => c[1])).toFixed(3); o.vib_t = +(C[1] || [0])[0].toFixed(3); if (pk.length > 1) o.vib_rate = +((pk.length - 1) / (pk[pk.length - 1] - pk[0])).toFixed(2); } }
        L.push(o); }); }
    F.parts[name] = L.sort((a, b) => a.t - b.t);
  }
  out.files.push(F);
}
process.stdout.write(JSON.stringify(out));
