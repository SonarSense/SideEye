/* Run in the main folder with:  node --test
   No build step and no packages: the physics is taken out of the <script id="engine">
   block of sideeye.html, exactly the text the page and its workers run. */
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

const here = new URL('.', import.meta.url);
const html = readFileSync(new URL('../sideeye.html', here), 'utf8');
const source = html.match(/<script id="engine">([\s\S]*?)<\/script>/)[1];
const S = new Function(source + '\nreturn SideEye;')();
const old = JSON.parse(readFileSync(new URL('python_reference.json', here), 'utf8'));

const near = (got, want, tol, what) => assert.ok(Math.abs(got - want) <= tol, `${what || 'value'}: got ${got}, expected ${want} +- ${tol}`);
const setup = o => S.sanitize({tex: 0, sv: -90, ...o});
const obj = S.newObject;
/* one noise-free line at the ping closest to x; values of one side (1 = starboard) */
function line(p, x, quality, side = 1) {
  const e = S.makeEngine(p, quality), row = Math.round(x / e.d.step / e.d.stride - 0.5);
  const all = e.rows(row, row + 1, {plain: true});
  return {e, d: e.d, x: e.xOfRow(row), v: all.slice(side > 0 ? e.nb : 0, side > 0 ? 2 * e.nb : e.nb), r: i => (i + 0.5) * e.bin};
}
const total = (l, a, b) => { let s = 0; l.v.forEach((v, i) => { if (l.r(i) >= a && l.r(i) < b) s += v * l.e.bin; }); return s; };

/* ---- water ---- */

test('absorption: Francois-Garrison agrees with the published table', () => {
  /* ICES Cooperative Research Report 326 (2015), table 3.6: 4 deg C, 35 psu, 300 dbar, pH 8 */
  const table = {18: 3.15, 38: 10.33, 70: 20.23, 120: 29.86, 200: 42.93, 333: 72.42};
  for (const f in table) near(S.absorption(+f, 4, 35, 8, 297), table[f], 0.02, f + ' kHz');
});

test('absorption: agrees with Ainslie and McColm (1998) within 10 %', () => {
  const am = (f, T, s, pH, z) => {
    const f1 = 0.78 * Math.sqrt(s / 35) * Math.exp(T / 26), f2 = 42 * Math.exp(T / 17), q = f * f;
    return 0.106 * f1 * q / (f1 * f1 + q) * Math.exp((pH - 8) / 0.56)
      + 0.52 * (1 + T / 43) * (s / 35) * f2 * q / (f2 * f2 + q) * Math.exp(-z / 6000)
      + 0.00049 * q * Math.exp(-(T / 27 + z / 17000));
  };
  for (const f of [50, 100, 200, 450, 900]) for (const T of [2, 10, 20]) {
    const a = S.absorption(f, T, 35, 8, 0), b = am(f, T, 35, 8, 0);
    assert.ok(Math.abs(a / b - 1) < 0.1, `${f} kHz ${T} C: ${a} and ${b}`);
  }
});

test('absorption: fresh water equals measurements in pure water', () => {
  /* Pinkerton (1947): amplitude absorption / f^2 = 25.2e-15 and 19.1e-15 s^2/m at 20 and 30 deg C */
  for (const [T, want] of [[20, 25.2], [30, 19.1]]) {
    const np = S.absorption(1000, T, 0, 7, 0) / 8.686 / 1000 / 1e12 * 1e15;
    near(np, want, 0.02 * want, T + ' deg C');
  }
});

test('speed of sound', () => {
  near(S.soundSpeed(20, 0, 0), 1482.3, 1.5, 'pure water, 20 deg C');
  near(S.soundSpeed(10, 35, 0), 1489.8, 1, 'sea water, 10 deg C');
});

/* ---- range and shadows ---- */

test('travel time: first bottom echo at the depth, objects at their distance', () => {
  const p = setup({depth: 12, range: 40, prf: 5, vb: 90, tilt: 45, objs: [obj('sphere', 30, 20, {size: 1, lift: 5})]});
  const l = line(p, 30), flat = l.v.findIndex((v, i) => l.r(i) > 1 && v > 1e-3 * l.d.flat(13, 'sand'));
  near(l.r(flat), 12, l.d.delta + l.e.bin, 'first bottom echo');
  const bare = line(setup({...p, tex: 0, objs: []}), 30);
  const hit = l.v.findIndex((v, i) => l.r(i) > 1 && Math.abs(v - bare.v[i]) > 0.02 * bare.v[i]);
  near(l.r(hit), Math.hypot(20, 6.5) - 0.5, l.d.delta + l.e.bin, 'first echo of the sphere');
  near(2 * 750 / l.d.c, 2 * 750 / S.soundSpeed(12, 35, 12), 1e-9, 'same sound speed everywhere');
});

test('shadow length on a flat bottom gives the height', () => {
  for (const [size, y] of [[1, 12], [2, 15], [3, 20]]) {
    const p = setup({depth: 10, range: 45, prf: 10, objs: [obj('box', 30, y, {size})]}), l = line(p, 30);
    let a = -1, b = -1;
    for (let i = 0; i < l.v.length; i++) if (l.r(i) > y && l.v[i] < 0.02 * l.d.flat(l.r(i), 'sand')) { if (a < 0) a = i; b = i; }
    /* far end: ray over the far upper edge of the box */
    const end = Math.hypot(10, (y + size / 2) * 10 / (10 - size)), top = Math.hypot(10 - size, y + size / 2);
    near(l.r(b), end, 2 * l.d.delta, `end of the shadow, ${size} m box`);
    near(l.r(a), top, 2 * (l.d.delta + l.e.bin), `start of the shadow, ${size} m box`);
    near(S.heightFromShadow(10, l.r(a), l.r(b)), size, 0.12, 'height from the picture');
    const g = S.objectShadow(p, p.objs[0], 30);
    near(g.height, size, 0.03, 'height from the geometry');
    near(g.to, end, 0.05, 'end from the geometry');
  }
});

test('a lifted object lets go of its shadow', () => {
  const at = lift => S.objectShadow(setup({}), obj('sphere', 30, 12, {size: 1, lift}), 30);
  assert.ok(at(3).from - at(3).first > at(0).from - at(0).first + 3);
});

test('the back of a mound lies in shadow, the front does not', () => {
  const p = setup({shape: 'mound', shapeH: 7, shapeY: 14, depth: 11, range: 40}), q = S.profile(p, p.len / 2, 1, 40, 400);
  const lit = y => q.seen[q.y.findIndex(v => v >= y)];
  assert.equal(lit(12), 1); assert.equal(lit(24), 0);
});

/* ---- beam ---- */

test('beam width along the track', () => {
  const lambda = 0.0033, ap = 0.3;
  const half = (f) => { let a = 0; while (f(a) > 0.5) a += 1e-6; return 2 * a; };
  near(half(a => S.beamAlong(a, lambda, ap)), 0.886 * lambda / ap, 1e-4, 'one way');
  near(half(a => S.beamAlong(a, lambda, ap) ** 2), 0.638 * lambda / ap, 1e-4, 'two way');
  near(S.beamElevation((35 + 25) * Math.PI / 180, 35, 50), 0.5, 1e-9, 'edge of the vertical beam');
  /* and in the picture: brightness of a small ball over the pings that see it */
  const p = setup({f: 200, ap: 0.3, prf: 20, v: 1, range: 70, len: 20, depth: 10, water: 'fresh', objs: [obj('sphere', 10, 50, {size: 0.4, lift: 5})]});
  const e = S.makeEngine(p, {minK: 41, maxK: 41}), r = Math.hypot(50, 4.8), bin = Math.floor((r - 0.2) / e.bin), prof = [], a = e.d.nRows;
  const all = e.rows(0, a, {plain: true});
  for (let i = 0; i < a; i++) { let s = 0; for (let k = -8; k < 14; k++) s += all[(i * 2 + 1) * e.nb + bin + k]; prof.push(s); }
  const base = Math.min(...prof), top = Math.max(...prof), above = prof.filter(v => v - base > (top - base) / 2).length * e.d.step * e.d.stride;
  near(above, e.d.footprint(r), 0.25 * e.d.footprint(r), 'width of the ball in the picture');
});

test('objects appear at their own place along the track, near and far', () => {
  for (const y of [8, 45]) {
    const p = setup({f: 150, ap: 0.2, range: 60, prf: 10, len: 40, water: 'fresh', objs: [obj('sphere', 20, y, {size: 0.5, lift: 4})]});
    const e = S.makeEngine(p), all = e.rows(0, e.d.nRows, {plain: true}), r = Math.hypot(y, 10 - 4.25) - 0.25, bin = Math.floor(r / e.bin);
    const v = [], x = [];
    for (let i = 0; i < e.d.nRows; i++) { let s = 0; for (let k = -2; k < 6; k++) s += all[(i * 2 + 1) * e.nb + bin + k]; v.push(s); x.push(e.xOfRow(i)); }
    const base = [...v].sort((a, b) => a - b)[v.length >> 2];
    let s = 0, c = 0;
    v.forEach((q, i) => { const w = Math.max(0, q - 2 * base); s += w; c += w * x[i]; });
    near(c / s, 20, 0.5 * e.d.step, `centre at ${y} m`);
  }
  near(old.smearShift, (old.smearWidth - 1) / 2, 1e-9, 'the old version moved it by half the smear');
});

/* ---- energy ---- */

test('bottom echo equals the closed sonar equation, whatever the grid', () => {
  for (const q of [{}, {maxBins: 300}, {maxBins: 1500}, {minK: 11, maxK: 11}, {maxRows: 100}])
    for (const o of [{}, {f: 100, prf: 4}, {cyc: 5}, {cyc: 100, bed: 'rock'}]) {
      const l = line(setup({range: 40, ...o}), 30, q);
      for (const r of [13, 20, 30, 38]) {
        const i = Math.floor(r / l.e.bin);
        near(S.db(l.v[i] / l.d.flat(l.r(i), o.bed || 'sand')), 0, 0.15, `dB at ${r} m, ${JSON.stringify({...q, ...o})}`);
      }
    }
});

test('a sphere returns the energy of a rigid ball, whatever the grid', () => {
  const m = {mu: 10 ** -1.3, r2: 0.5, s: 0.2}, a = 0.5;
  /* r2 a^2/4 for the glint plus Lambert's law summed over the lit half */
  const want = m.r2 * a * a / 4 + m.mu * 2 * Math.PI * a * a / 3;
  for (const q of [{}, {maxBins: 300}, {maxBins: 1500}, {minK: 21, maxK: 21}]) {
    const p = setup({f: 100, ap: 0.1, water: 'fresh', range: 60, depth: 30, prf: 5, tilt: 40, vb: 60, len: 40, cyc: 10, objs: [obj('sphere', 20, 18, {size: 2 * a, lift: 15})]});
    const l = line(p, 20.05, q), r = Math.hypot(18, 14.5);
    const e = total(l, r - 1.2, r + 1.5) / l.d.delta;
    const full = S.undb(l.d.sl - 2 * l.d.alpha * r) / r ** 4 * l.d.beam2(Math.asin(14.5 / r)) * want;
    near(S.db(e / full), 0, 0.3, JSON.stringify(q));
  }
});

test('a longer pulse brings a stronger bottom, less noise and coarser detail', () => {
  const a = line(setup({cyc: 20}), 30), b = line(setup({cyc: 40}), 30), i = x => Math.floor(20 / x.e.bin);
  near(S.db(b.v[i(b)] / a.v[i(a)]), 3.01, 0.1, 'bottom');
  near(b.d.noise - a.d.noise, -3.01, 0.01, 'noise');
  near(b.d.delta / a.d.delta, 2, 1e-9, 'range resolution');
});

test('grain: mean stays, spread is that of a coherent sonar', () => {
  const p = setup({cyc: 30, range: 30}), e = S.makeEngine(p), a = e.rows(0, 80), b = e.rows(0, 80, {plain: true}), q = [];
  for (let i = 0; i < a.length; i++) if (b[i] > 1e4 * e.d.noiseLin && (i % e.nb) * e.bin > 12) q.push(a[i] / b[i]);
  const mean = q.reduce((s, v) => s + v, 0) / q.length, sd = Math.sqrt(q.reduce((s, v) => s + (v - mean) ** 2, 0) / q.length);
  near(mean, 1, 0.03, 'mean'); near(sd, 1 / Math.sqrt(Math.max(1, e.bin / e.d.delta)), 0.06, 'spread');
});

test('texture belongs to the ground: neighbours agree, distant pings do not', () => {
  const p = S.sanitize({tex: 3, prf: 10}), e = S.makeEngine(p), get = i => Array.from(e.rows(i, i + 1, {plain: true}).slice(e.nb + 450, 2 * e.nb)).map((v, k) => Math.log(v / e.d.flat((k + 450.5) * e.bin, 'sand')));
  const corr = (a, b) => {
    const m = v => v.reduce((s, x) => s + x, 0) / v.length, ma = m(a), mb = m(b);
    let ab = 0, aa = 0, bb = 0;
    a.forEach((v, i) => { ab += (v - ma) * (b[i] - mb); aa += (v - ma) ** 2; bb += (b[i] - mb) ** 2; });
    return ab / Math.sqrt(aa * bb);
  };
  assert.ok(corr(get(100), get(101)) > 0.8, 'next ping'); assert.ok(corr(get(100), get(220)) < 0.5, 'ping 18 m on');
});

/* ---- ghosts ---- */

test('ghost echo: one ping interval too short, and gone at a slower rate', () => {
  const o = {f: 100, water: 'fresh', depth: 30, range: 30, len: 30, tilt: 30, objs: [obj('box', 15, 52, {size: 4})]};
  const p = setup({...o, prf: 20}), l = line(p, 15), ru = l.d.c / 40;
  assert.ok(ru > 30, 'the picture itself fits between two pings');
  const g = S.objectShadow(p, p.objs[0], 15);
  /* no echo of this ping can arrive before 30 m, so everything here is a ghost */
  const bare = line(setup({...p, objs: []}), 15), i0 = Math.floor(1 / l.e.bin);
  const i = l.v.findIndex((v, k) => k > i0 && v > 1.5 * bare.v[k]);
  near(l.r(i), g.first - ru, 0.3 + l.d.delta, 'place of the ghost');
  const slow = line(setup({...o, prf: 5}), 15);
  assert.ok(total(slow, 2, 28) < 1e-3 * total(l, 2, 28), 'gone at 5 pings per second');
});

test('range longer than the ping interval: the picture starts over', () => {
  const p = setup({prf: 30, range: 40, water: 'fresh'}), l = line(p, 30), ru = l.d.ru;
  assert.ok(ru < 25);
  assert.ok(l.v[Math.floor((ru + 0.05) / l.e.bin) + 1] > 1e18, 'next transmitted pulse');
  const r = ru + 12, one = line(setup({prf: 5, range: 40, water: 'fresh'}), 30);
  assert.ok(l.v[Math.floor(r / l.e.bin)] > 0.8 * one.v[Math.floor(12 / one.e.bin)], 'next bottom echo');
});

/* ---- scene ---- */

test('a pipe shines side on and fades end on', () => {
  const peak = yaw => Math.max(...line(setup({range: 40, objs: [obj('pipe', 30, 18, {size: 10, thick: 0.6, yaw})]}), 30).v.slice(400));
  assert.ok(S.db(peak(0) / peak(90)) > 6, `${S.db(peak(0) / peak(90))} dB`);
});

test('port and starboard mirror each other', () => {
  const a = line(setup({objs: [obj('box', 30, 14)]}), 30, {}, 1), b = line(setup({objs: [obj('box', 30, -14)]}), 30, {}, -1);
  a.v.forEach((v, i) => near(b.v[i], v, 1e-3 * v + 1e-9, 'bin ' + i));
});

test('the bottom shapes keep their place when the range changes', () => {
  for (const shape of S.ENUM.shape) for (const y of [-20, 5, 15, 40])
    assert.equal(S.depthAt(setup({shape, range: 20}), 31, y), S.depthAt(setup({shape, range: 150}), 31, y), shape);
});

test('damaged links give a valid set-up', () => {
  const p = S.sanitize({f: 'x', depth: 1e9, range: -5, bed: '<b>', prf: NaN, objs: [{type: 'whale'}, {type: 'box', x: 'a', y: null, size: 99}, null, ...Array(40).fill({type: 'sphere'})]});
  assert.equal(p.f, 450); assert.equal(p.depth, S.NUM.depth[2]); assert.equal(p.range, S.NUM.range[1]); assert.equal(p.bed, 'sand');
  assert.equal(p.objs.length, S.MAX_OBJ); assert.equal(p.objs[0].size, 5);
  S.makeEngine(p, {maxRows: 20, maxBins: 100}).rows(0, 2).forEach(v => assert.ok(Number.isFinite(v)));
});

test('extreme settings stay finite', () => {
  const lims = Object.keys(S.NUM);
  for (let k = 0; k < 100; k++) {
    const p = {objs: S.OBJ_TYPES.map((t, i) => obj(t, 5 * i, (i % 2 ? -4 : 4) * i, {lift: k % 4}))};
    lims.forEach((n, i) => { p[n] = S.NUM[n][1 + ((k * 7919 + i * 104729) >> 3) % 2]; });
    p.shape = S.ENUM.shape[k % 11]; p.kind = S.ENUM.kind[k % 5]; p.pulse = S.ENUM.pulse[(k >> 1) % 2]; p.layers = S.ENUM.layers[k % 3]; p.rule = S.ENUM.rule[k % 4]; p.bmodel = S.ENUM.bmodel[(k >> 3) % 2]; p.bed = S.BED_KEYS[(k >> 2) % 4]; p.water = S.ENUM.water[k % 2];
    const e = S.makeEngine(S.sanitize(p), {maxRows: 20, maxBins: 120, rough: 0.4});
    const v = e.block(0, Math.min(2, e.d.nRows)), w = e.now(0);
    assert.ok(!v.img || v.img.every(Number.isFinite), JSON.stringify(p));
    assert.ok(w.img.every(Number.isFinite), JSON.stringify(p));
  }
});

/* ---- old version and the file itself ---- */

test('geometry equals the Python version where that one is right', () => {
  for (const s of old.scenes) {
    const p = setup({f: old.freq, ap: old.aperture, cyc: old.cycles, tilt: old.tilt, vb: old.beam, depth: old.depth, range: old.range, temp: old.temp, prf: 10, objs: [obj(s.type, 30, s.y, {size: s.size, lift: s.lift})]});
    const l = line(p, 30), g = S.objectShadow(p, p.objs[0], l.x), step = old.rangeStep;
    near(l.d.c, old.soundSpeed, 1e-6, 'sound speed'); near(l.d.delta, step, 1e-6, 'range resolution');
    /* the old picture spreads every echo over one more step to each side */
    near(g.first, s.firstEcho, 2 * step, s.type + ': first echo');
    const foot = Math.hypot(s.y - s.size / 2, old.depth);          // the bottom right in front of the box returns until here
    near(s.type === 'box' ? Math.max(g.top, foot) : g.from, s.shadowFrom, 3 * step, s.type + ': start of the shadow');
    near(g.to, s.shadowTo, 2 * step, s.type + ': end of the shadow');
  }
});

test('the page is one file and asks for nothing from outside', () => {
  assert.ok(!/(src|href)\s*=\s*["']?(https?:)?\/\//i.test(html));
  assert.ok(!/https?:\/\/|@import|\bfetch\(|XMLHttpRequest|importScripts/i.test(html));
  assert.ok(!/\burl\(/.test(html));
});
