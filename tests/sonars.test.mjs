/* The other sonar types against closed solutions. Run with:  node --test */
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

const html = readFileSync(new URL('../sideeye.html', new URL('.', import.meta.url)), 'utf8');
const S = new Function(html.match(/<script id="engine">([\s\S]*?)<\/script>/)[1] + '\nreturn SideEye;')();
const RAD = Math.PI / 180, db = S.db;
const near = (got, want, tol, what) => assert.ok(Math.abs(got - want) <= tol, `${what || 'value'}: got ${got}, expected ${want} +- ${tol}`);
const obj = S.newObject;
/* a clean set-up: smooth bottom, clear water, nothing in it */
const setup = (kind, shape, o) => S.sanitize({...S.setUp(kind, shape), tex: 0, sv: -90, objs: [], ...o});
const plain = {plain: true};
const slope = deg => ({shapeH: Math.abs(Math.tan(deg * RAD) * 25) || 0.1, shapeA: deg >= 0 ? 180 : 0});   // positive: shallower to starboard

/* ---- depth of one beam ---- */

test('echo sounder: depth of a flat bottom, for every pulse and rule', () => {
  for (const rule of ['lead', 'centre', 'peak']) for (const o of [{cyc: 5}, {cyc: 24}, {pulse: 'chirp', chB: 30}]) {
    const e = S.makeEngine(setup('single', 'flat', {bw: 6, depth: 20, range: 30, rule, ...o}));
    near(e.block(50, 51, plain).snd[3], 20, 1.5 * e.bin + e.d.delta / 2, rule + ' ' + JSON.stringify(o));
  }
});

test('wide or leaning beam over a slope reports the nearest point inside the beam', () => {
  /* closed solution: r = H cos s / cos(nearest - s), nearest = slope angle or edge of the beam */
  for (const rule of ['lead', 'fixed']) for (const [bw, ma, deg] of [[12, 0, 0], [12, 0, 4], [12, 0, 20], [30, 0, 10], [30, 0, 30], [10, 30, 0], [10, 30, 15], [10, 30, -15], [20, -20, 10]]) {
    const p = setup('single', deg ? 'slope' : 'flat', {bshape: 'cone', bw, ma, depth: 20, range: 40, cyc: 10, rule, thr: 30, blank: 3, wind: 0, ...slope(deg)});
    const e = S.makeEngine(p), r = e.block(60, 61, plain).snd[0];
    near(r, S.slopeRange(20, bw, ma, deg), 2.2 * e.bin, `${rule}: beam ${bw}, lean ${ma}, slope ${deg}`);
  }
  /* the formula itself: drop a perpendicular, or meet the plane along the edge of the beam */
  near(S.slopeRange(10, 40, 0, 15), 10 * Math.cos(15 * RAD), 1e-9);
  near(S.slopeRange(10, 10, 0, 30), 10 / (Math.cos(5 * RAD) + Math.tan(30 * RAD) * Math.sin(5 * RAD)), 1e-9);
});

test('a wide beam reads too shallow on a slope, a narrow one does not', () => {
  const err = bw => { const p = setup('single', 'slope', {bw, depth: 20, range: 40, shapeH: 10, shapeA: 90, rule: 'lead'}), e = S.makeEngine(p), o = e.block(100, 101, plain).snd; return o[3] - S.depthAt(p, o[1], o[2]); };
  assert.ok(err(40) < -0.8, `40 degrees: ${err(40)}`); assert.ok(Math.abs(err(3)) < 0.25, `3 degrees: ${err(3)}`);
});

test('swinging beam: error at the end of the sweep follows the same formula, centre rule removes it', () => {
  const run = rule => {
    const p = setup('swing', 'flat', {mount: 'along', swM: 'steady', bw: 16, bshape: 'cone', cyc: 40, f: 500, bmodel: 'phys', swA: 55, swT: 4, prf: 12, v: 0.6, range: 20, rule}), e = S.makeEngine(p);
    return Array.from({length: e.d.nRows / 6 | 0}, (_, k) => { const i = 6 * k, a = Math.abs(S.swingAngle(p, e.xOfRow(i) / p.v)); return [a, e.block(i, i + 1, plain).snd[3], S.slopeRange(10, 16, a, 0) * Math.cos(a * RAD)]; });
  };
  for (const [a, z, want] of run('lead')) near(z, want, 0.12, `${a.toFixed(0)} degrees`);
  for (const [a, z] of run('centre')) near(z, 10, 0.35, `centre, ${a.toFixed(0)} degrees`);
});

test('leaning shaft: direction of the beam against a rotation about the shaft', () => {
  /* Rodrigues: turn the vector "down" about the shaft, whose lower end points aft */
  const turned = (lean, t) => {
    const k = [-Math.sin(lean * RAD), 0, Math.cos(lean * RAD)], v = [0, 0, 1], c = Math.cos(t * RAD), s = Math.sin(t * RAD), kv = k[2];
    const x = [v[1] * k[2] - v[2] * k[1], v[2] * k[0] - v[0] * k[2], v[0] * k[1] - v[1] * k[0]];     // v x k: positive turn to starboard
    return v.map((q, i) => q * c - x[i] * s + k[i] * kv * (1 - c));
  };
  for (const shA of [15, 30, 45]) for (const t of [-80, -45, 0, 10, 45, 60]) {
    const p = S.sanitize({kind: 'swing', mount: 'lean', shA}), got = S.beamAxis(p, t), want = turned(shA, t);
    const flip = Math.sign(want[1] || 1) === Math.sign(t || 1) ? 1 : -1;                              // starboard is positive by definition here
    near(got[0], want[0], 1e-12, 'ahead'); near(got[1], flip * want[1], 1e-12, 'sideways'); near(got[2], want[2], 1e-12, 'down');
    assert.ok(t === 0 || Math.sign(got[1]) === Math.sign(t));
    near(Math.acos(got[2]) / RAD, 2 * Math.asin(Math.sin(shA * RAD) * Math.sin(Math.abs(t) / 2 * RAD)) / RAD, 1e-5, 'off the vertical');
  }
  for (const [swA, off, side, aft] of [[45, 22.1, 0.38, 0.14], [60, 29.0, 0.49, 0.25]]) {
    const q = S.swingEdge(S.sanitize({kind: 'swing', mount: 'lean', shA: 30, swA}));
    near(q.off, off, 0.06, 'off'); near(Math.tan(q.side * RAD), side, 0.006, 'side'); near(q.aft, aft, 0.006, 'aft');
  }
});

test('leaning shaft: soundings of a narrow beam lie on the arc, a wide beam reads too shallow by the formula', () => {
  for (const bw of [2, 16]) {
    const p = setup('swing', 'flat', {depth: 6, range: 10, swA: 60, bw, bshape: 'cone', rule: bw === 2 ? 'centre' : 'lead'}), e = S.makeEngine(p);
    let far = 0;
    for (let i = 0; i < 40; i++) {
      const x = e.xOfRow(i), t = p.swA * Math.sin(Math.PI * x / p.v / p.swT), q = S.beamAxis(p, t), off = Math.acos(q[2]) / RAD, [r, X, Y, Z] = e.block(i, i + 1, plain).snd;
      far = Math.max(far, off);
      if (bw === 2) { near(Z, 6, 0.06, 'depth'); near(X, x + 6 * q[0] / q[2], 0.05, 'along'); near(Y, 6 * q[1] / q[2], 0.06, 'across'); }
      else near(r, S.slopeRange(6, 16, off, 0), 0.06, `range at ${off.toFixed(0)} degrees`);
    }
    assert.ok(far > 27, 'the sweep reaches its end');
  }
});

test('swinging beam: links made before the leaning shaft existed keep their meaning', () => {
  const p = S.sanitize({kind: 'swing', swA: 50, swT: 2.5});
  assert.deepEqual([p.mount, p.swM, p.imm], ['along', 'steady', 0]);
  near(S.beamAxis(p, 50)[1], Math.sin(50 * RAD), 1e-12);
  near(S.swingAngle(p, 0.625), 25, 1e-9);
});

/* ---- strength ---- */

test('bottom echo of the echo sounder equals the integral of the sonar equation', () => {
  /* flat bottom: rings of area 2 pi r dr, seen at angle acos(H / r), summed over one pulse length */
  for (const o of [{bw: 12, cyc: 10}, {bw: 30, cyc: 10}, {bw: 6, f: 50, cyc: 200}, {bw: 12, f: 50, cyc: 100, bmodel: 'simple'}, {bw: 25, bed: 'mud'}, {bw: 25, bed: 'rock'}]) {
    const p = setup('single', 'flat', {depth: 20, range: 32, rays: 96, ...o}), e = S.makeEngine(p), d = e.d, img = e.block(10, 11, plain).img, law = d.lawOf(p.bed);
    for (const add of [0.3, 0.4]) {
      const r0 = 20 + Math.max(add * d.delta, 3 * e.bin), i = Math.round(r0 / e.bin - 0.5), rc = (i + 0.5) * e.bin, W = Math.max(d.delta, e.bin);
      let sum = 0;
      const N = 4000;
      for (let k = 0; k < N; k++) { const r = rc - W / 2 + W * (k + 0.5) / N; if (r <= 20) continue; const c = 20 / r; sum += 2 * Math.PI * r * W / N * law(c * c) * d.disc(Math.acos(c)) ** 2 / r ** 4 * S.undb(-2 * d.alpha * r); }
      near(db(img[i] / (S.undb(d.sl) * sum * d.delta / W)), 0, 0.5, JSON.stringify(o) + ` at +${add} pulse`);
    }
  }
});

test('long pulse and narrow beam: level = SL - 2 TL + S + 10 log(two way solid angle x r^2)', () => {
  const p = setup('single', 'flat', {bw: 5, f: 50, cyc: 200, depth: 40, range: 60, bmodel: 'simple', bed: 'rock'}), e = S.makeEngine(p), img = e.block(5, 6, plain).img, d = e.d;
  const S0 = d.lawOf('rock')(1), want = p.sl - 40 * Math.log10(40) - 2 * d.alpha * 40 + db(S0) + db(d.omega2 * 1600);
  near(db(Math.max(...img.slice(Math.round(38 / e.bin)))), want, 1.2, 'peak');
  /* two way solid angle of a disc: 0.52 (lambda / a)^2 / pi, about 5.78 / (k a)^2 (Urick) */
  const ka = 1.61634 / Math.sin(2.5 * RAD);
  near(d.omega2 * ka * ka, 5.78, 0.15, 'solid angle');
});

test('target strength of a sphere is the same in every sonar', () => {
  const a = 0.5, want = S.HARD.r2 * a * a / 4 + S.HARD.mu * 2 * Math.PI * a * a / 3;
  for (const kind of ['single', 'swing', 'forward', 'multi']) {
    const at = kind === 'forward' ? [20, 0, 20] : [10, 0, 20];
    const p = setup(kind, 'flat', {f: 200, depth: 40, range: 60, bw: 20, tilt: 45, vb: 60, water: 'fresh', bed: 'mud', prf: 2, len: 20, v: 1, bx: 3, bt: 6, swT: 20, swA: 5, pulse: 'tone', cyc: 40, at: 0, objs: [obj('sphere', at[0], 0.001, {size: 2 * a, lift: 40 - at[2] - a})]});
    const e = S.makeEngine(p), i = kind === 'forward' ? 0 : Math.round(10 / e.d.step - 0.5), w = kind === 'multi' ? {img: e.pingFan(i, plain)} : e.now(i, plain), R = Math.hypot(at[0] - e.xOfRow(i), at[2]);
    let best = 0;
    for (let b = 0; b < w.img.length / e.nb; b++) { let s = 0; for (let k = 0; k < e.nb; k++) if (Math.abs((k + 0.5) * e.bin - R + a / 2) < 2 * a) s += w.img[b * e.nb + k] * e.bin; best = Math.max(best, s); }
    let pattern = 1;
    if (kind === 'swing') pattern = e.d.disc(Math.acos(((at[0] - e.xOfRow(i)) * w.axis[0] + at[2] * w.axis[2]) / R)) ** 2;
    if (kind === 'forward') pattern = e.d.beam2(Math.asin(at[2] / R));
    near(db(best / e.d.delta) - (e.d.sl - 40 * Math.log10(R) - 2 * e.d.alpha * R + db(pattern)), db(want), 0.8, kind);
  }
});

test('fish: Love (1971) and Foote (1987) by length', () => {
  /* Love, Fishery Bulletin 69 (4), eqs. 10 and 12; 30 cm fish at 200 kHz in water of 1500 m/s */
  const L = 0.3, lam = 0.0075;
  near(S.fishStrength('love', L, lam, 0, 0, 1, 0), 19.4 * Math.log10(L) + 0.6 * Math.log10(lam) - 24.9, 1e-9, 'from above');
  near(S.fishStrength('love', L, lam, 0, 1, 0, 0), 22.8 * Math.log10(L) - 2.8 * Math.log10(lam) - 22.9, 1e-9, 'from the side');
  near(S.fishStrength('foote', L, lam, 0, 0, 1, 0), 20 * Math.log10(30) - 67.4, 1e-9, 'closed bladder');
  near(S.fishStrength('herring', L, lam, 0, 0, 1, 0), 20 * Math.log10(30) - 71.9, 1e-9, 'herring');
  /* and the echo in the picture has this strength */
  const p = setup('single', 'flat', {bw: 10, depth: 30, range: 34, len: 40, v: 1, prf: 5, objs: [obj('fish', 20.1, 0, {size: L, lift: 15})]}), e = S.makeEngine(p), i = Math.round(20.1 / e.d.step - 0.5), d = e.d, img = e.block(i, i + 1, plain).img;
  let s = 0; for (let k = 0; k < e.nb; k++) if (Math.abs((k + 0.5) * e.bin - 15) < 1) s += img[k] * e.bin;
  near(db(s / d.delta) - (d.sl - 40 * Math.log10(15) - 2 * d.alpha * 15), S.fishStrength('love', L, d.lambda, 0, 0, 1, 0), 0.3, 'in the echogram');
});

test('a fish passing below draws an arch: r^2 = depth^2 + distance^2', () => {
  const p = setup('single', 'flat', {bw: 40, depth: 20, range: 24, len: 40, v: 1, prf: 5, objs: [obj('fish', 20, 0, {size: 0.5, lift: 10})]}), e = S.makeEngine(p);
  for (const x of [17, 18.5, 20, 22]) {
    const i = Math.round(x / e.d.step - 0.5), img = e.block(i, i + 1, plain).img; let m = 0, k = 0;
    for (let j = Math.round(6 / e.bin); j < 18 / e.bin; j++) if (img[j] > m) { m = img[j]; k = j; }
    near((k + 0.5) * e.bin, Math.hypot(10, e.xOfRow(i) - 20), e.d.delta + e.bin, `boat at ${x} m`);
  }
});

/* ---- beams and pulses ---- */

test('disc transducer: half power width, first zero and side lobe', () => {
  const b = S.discBeam('disc', 10);
  near(b(5 * RAD), 0.5, 1e-3, 'half power at half the width');
  const s0 = Math.sin(5 * RAD) / 1.61634;
  assert.ok(b(Math.asin(3.8317 * s0)) < 1e-6, 'first zero at k a sin = 3.83');
  near(db(b(Math.asin(5.1356 * s0))), -17.57, 0.05, 'first side lobe');
  for (const shape of ['gauss', 'cone']) near(S.discBeam(shape, 10)(4.999 * RAD), shape === 'cone' ? 1 : 0.5, 1e-3, shape);
});

test('chirp: detail c / 2B, not the length of the sweep; tone: c T / 2', () => {
  const a = S.derive(setup('single', 'flat', {pulse: 'chirp', chT: 2, chB: 25})), b = S.derive(setup('single', 'flat', {pulse: 'tone', cyc: 40}));
  near(a.delta, a.c / 2 / 25000, 1e-9, 'chirp'); near(b.delta, b.c * 40 / 200000 / 2, 1e-9, 'tone');
  near(a.pulseGain, 50, 1e-9, 'compression B T');
  /* numerical matched filter of a linear sweep: half power width of the output */
  const B = 25000, T = 0.002, n = 4000, dt = T / n, ph = t => Math.PI * B / T * (t - T / 2) ** 2;
  const out = lag => { let re = 0, im = 0; for (let i = 0; i < n; i++) { const t = (i + 0.5) * dt, u = t + lag; if (u < 0 || u > T) continue; const q = ph(t) - ph(u); re += Math.cos(q); im += Math.sin(q); } return (re * re + im * im) / n / n; };
  let lag = 0; while (out(lag) > 0.5) lag += 1e-8;
  let x = 0; while (S.pulseShape('chirp', x) > 0.5 * S.pulseShape('chirp', 0)) x += 1e-4;
  near(2 * x * a.delta, 2 * lag * a.c / 2, 0.02 * a.delta, 'width of the echo');
  let area = 0; for (let i = -2000; i < 2000; i++) area += S.pulseShape('chirp', (i + 0.5) / 1000) / 1000;
  near(area, 1, 1e-3, 'energy');
});

test('two fish closer than the pulse melt together, a chirp of the same length parts them', () => {
  const fish = [obj('fish', 20, 0, {size: 0.4, lift: 5}), obj('fish', 20, 0, {size: 0.4, lift: 5.12})];
  const dip = o => { const p = setup('single', 'flat', {bw: 8, depth: 12, range: 14, len: 40, v: 1, prf: 5, objs: fish, ...o}), e = S.makeEngine(p), i = Math.round(20 / e.d.step - 0.5), g = e.block(i, i + 1, plain).img, at = r => g[Math.round(r / e.bin - 0.5)]; return at(6.94) / Math.min(at(7), at(6.88)); };
  assert.ok(dip({pulse: 'tone', cyc: 80}) > 0.8, 'tone of 0.4 ms'); assert.ok(dip({pulse: 'chirp', chT: 0.4, chB: 40}) < 0.1, 'chirp of 0.4 ms');
});

test('pinging too fast draws the bottom too shallow by c / (2 x rate)', () => {
  const p = setup('single', 'flat', {depth: 20, range: 30, prf: 50}), e = S.makeEngine(S.sanitize({...p, prf: 40})), img = e.block(5, 6, plain).img;
  let m = 0, k = 0; for (let i = Math.round(0.3 / e.bin); i < e.d.ru / e.bin; i++) if (img[i] > m) { m = img[i]; k = i; }
  near((k + 0.5) * e.bin, 20 - e.d.ru, 0.15);
});

/* ---- multibeam ---- */

test('multibeam: depths on an even and on a sloping plane', () => {
  for (const deg of [0, 10, 25]) {
    const p = setup('multi', deg ? 'slope' : 'flat', {depth: 20, range: 70, ...slope(deg)}), e = S.makeEngine(p), o = e.block(40, 41, plain).snd;
    for (let b = 4; b < p.nb - 4; b += 4) if (o[4 * b] < 45) near(o[4 * b + 3], S.depthAt(p, o[4 * b + 1], o[4 * b + 2]), 0.012 * o[4 * b] , `${deg} degrees, beam ${b}`);
  }
});

test('multibeam: width of one beam, equal angles or equal distances', () => {
  const p = setup('multi', 'flat', {depth: 30, range: 60, nb: 256, swath: 40, bx: 2, objs: [obj('sphere', 10, 0, {size: 0.3, lift: 14})], len: 20}), e = S.makeEngine(p), i = Math.round(10 / e.d.step - 0.5), f = e.pingFan(i, plain), r = 15.7, prof = [];
  for (let b = 0; b < 256; b++) { let s = 0; for (let k = -6; k <= 6; k++) s += f[b * e.nb + Math.round(r / e.bin) + k]; prof.push(s); }
  const top = Math.max(...prof), wide = prof.filter(v => v > top / 2).length * 40 / 255;
  near(wide, 2, 0.35, 'half power width in degrees');
  const q = S.makeEngine(setup('multi', 'flat', {space: 'width'})).beams.map(b => Math.tan(b.th));
  near(q[1] - q[0], q[64] - q[63], 1e-9, 'equal distances');
});

/* ---- bent sound ---- */

test('refraction: an even gradient bends rays into circles', () => {
  const g = -0.5, c0 = 1500, k = [[0, c0], [200, c0 + 200 * g]];
  for (const th of [0.3, 1, 1.4]) for (const z of [20, 60, 150]) {
    /* circle of radius c0 / (|g| sin th) around the depth where the speed would be zero */
    const R = c0 / (Math.abs(g) * Math.sin(th)), zc = -c0 / g, r = S.WATER.ray(k, th, z);
    near(r.x, Math.sqrt(R * R - (z - zc) ** 2) - Math.sqrt(R * R - zc * zc), 1e-6 * R, 'distance');
    let t = 0; const N = 20000;
    for (let i = 0; i < N; i++) { const c = c0 + g * z * (i + 0.5) / N, s = Math.sin(th) * c / c0; t += z / N / c / Math.sqrt(1 - s * s); }
    near(r.t, t, 1e-9, 'time');
  }
  assert.equal(S.WATER.ray([[0, 1450], [100, 1550]], 1.35, 90), null, 'a flat ray turns back up');
});

test('refraction: the table inverts the rays, and none is needed in even water', () => {
  const p = setup('multi', 'flat', {depth: 40, layers: 'step', svC: -30, svD: 10, svT: 4}), c0 = S.derive(p).c, b = S.makeBend(p, c0);
  for (const th of [0.05, 0.4, 0.9, 1.2]) for (const z of [5, 12, 25, 40]) {
    const r = S.WATER.ray(b.knots, th, z);
    assert.ok(b.at(r.x, z)); near(b.r, r.t * c0, 2e-3 * r.t * c0 + 0.005, 'range'); near(b.th, th, 3e-3, 'launch angle'); near(b.arrive, r.th, 5e-3, 'arrival');
  }
  assert.equal(S.makeBend(setup('multi', 'flat', {}), 1500), null);
});

test('refraction: a flat bottom curls up under warm-over-cold water, by the amount of the ray formula', () => {
  const p = setup('multi', 'flat', {depth: 20, range: 60, layers: 'gradient', svC: -30, bx: 1}), e = S.makeEngine(p), o = e.block(30, 31, plain).snd, k = S.WATER.knots(p, e.d.c);
  for (let b = 8; b < p.nb - 8; b += 8) { const th = Math.abs(e.beams[b].th), want = S.WATER.ray(k, th, 20).t * e.d.c * Math.cos(th); near(o[4 * b + 3], want, 0.1, `beam at ${(th / RAD).toFixed(0)} degrees`); }
  const mid = o[4 * 64 + 3], edge = o[4 * 8 + 3]; assert.ok(mid > 20.05 && edge < mid - 0.2, `${mid} ${edge}`);
});

/* ---- forward-looking ---- */

test('forward-looking: range and bearing of an object; height does not show', () => {
  for (const [x, y, z] of [[15, 4, 5.5], [15, -6, 5.5]]) {
    const p = setup('forward', 'flat', {depth: 6, range: 24, at: 0, len: 40, bed: 'mud', objs: [obj('sphere', x, y, {size: 0.4, lift: 6 - z - 0.2})]}), e = S.makeEngine(p), w = e.now(0, plain), bare = S.makeEngine(S.sanitize({...p, objs: []})).now(0, plain);
    let m = 0, at = 0; w.img.forEach((v, i) => { if (v - bare.img[i] > m) { m = v - bare.img[i]; at = i; } });
    const r = (at % e.nb + 0.5) * e.bin, a = e.bearings[at / e.nb | 0], X = x - e.xOfRow(0);
    near(r, Math.hypot(X, y, z) - 0.2, 0.15, 'range'); near(a, Math.asin(y / Math.hypot(X, y, z)), 0.8 * RAD, 'angle to the array');
  }
  /* two places at the same range and bearing but different heights give the same spot */
  const spot = (x, lift) => { const p = setup('forward', 'flat', {depth: 6, range: 24, at: 0, len: 40, bed: 'mud', vb: 60, tilt: 25, objs: [obj('sphere', x, 0, {size: 0.4, lift})]}), e = S.makeEngine(p), w = e.now(0, plain), q = S.makeEngine(S.sanitize({...p, objs: []})).now(0, plain); let m = 0, at = 0; w.img.forEach((v, i) => { if (v - q.img[i] > m) { m = v - q.img[i]; at = i; } }); return [at / e.nb | 0, at % e.nb]; };
  const lowZ = 5.8, highZ = 2.3, x0 = S.makeEngine(setup('forward', 'flat', {len: 40})).xOfRow(0), hi = x0 + Math.sqrt((15 - x0) ** 2 + lowZ ** 2 - highZ ** 2), A = spot(15, 0), B = spot(hi, lowZ - highZ);
  assert.ok(Math.abs(A[0] - B[0]) <= 1 && Math.abs(A[1] - B[1]) <= 4, `${A} ${B}`);
});

test('forward-looking and side-scan agree on the strength of the bare bottom', () => {
  const o = {f: 300, depth: 10, range: 40, tilt: 30, vb: 50, pulse: 'tone', cyc: 40, water: 'fresh', bmodel: 'simple'};
  const a = S.makeEngine(setup('side', 'flat', o)), b = S.makeEngine(setup('forward', 'flat', {...o, bx: 2, at: 0})), A = a.rows(100, 101, plain), B = b.now(0, plain).img, mid = b.d.beams / 2 | 0;
  for (const r of [14, 20, 30]) {
    const ia = Math.round(r / a.bin - 0.5), ib = Math.round(r / b.bin - 0.5);
    let s = 0; for (let k = -3; k <= 3; k++) s += B[mid * b.nb + ib + k] / 7;
    /* one listens with the 2 degree beam once (sinc^2, 1.13 x width), the other with its own beam twice */
    near(db(s / A[a.nb + ia]) - db(2 * RAD / 0.886 * 0.903 / a.d.theta2), 0, 0.3, `${r} m`);
  }
});

/* ---- bottom models ---- */

test('roughness model: Kirchhoff part against its integral, both limits', () => {
  /* sigma = |R|^2 / (8 pi sin^2 cos^2) x integral of exp(-q u^(2 al)) J0(u) u du, straight down: closed form */
  const phys = S.BEDS.sand.phys, m = S.roughBed(phys, 50, 1500), al = phys[5] / 2 - 1;
  const top = m(1).kirchhoff, off = m(Math.sin(80 * RAD)).kirchhoff;
  assert.ok(top > off && off > 0);
  const gamma = x => { let g = 1; while (x < 9) { g /= x; x++; } return g * Math.sqrt(2 * Math.PI / x) * (x / Math.E) ** x * (1 + 1 / (12 * x) + 1 / (288 * x * x)); };
  const [rho, nu, , , w, g] = phys, k = 2 * Math.PI * 50000 / 1500, R0 = ((rho * nu - 1) / (rho * nu + 1)) ** 2;
  const ch2 = 2 * Math.PI * w * 1e-8 / 0.01 ** g * 2 ** (-2 * al) * gamma(1 - al) / (al * gamma(1 + al)), qc = ch2 * 2 ** (1 - 2 * al) * k ** (2 * (1 - al));
  near(db(top), db(R0 * gamma(1 / al) / (2 * al) * qc ** (-1 / al) / (8 * Math.PI)), 0.1, 'straight down');
  /* against the integral at 80 degrees grazing */
  const s = Math.sin(80 * RAD), c = Math.cos(80 * RAD), q = s * s * c ** (-2 * al) * qc; let I = 0;
  const J0 = x => { let v = 0; const N = 200; for (let i = 0; i < N; i++) v += Math.cos(x * Math.sin(Math.PI * (i + 0.5) / N)) / N; return v; };
  for (let u = 0.0025; q * u ** (2 * al) < 30 && u < 60; u += 0.005) I += Math.exp(-q * u ** (2 * al)) * J0(u) * u * 0.005;
  near(db(off), db(R0 * I / (8 * Math.PI * s * s * c * c)), 1, 'at 80 degrees');
});

test('roughness model: sizes and trends as measured', () => {
  const at = (bed, f, deg) => db(S.roughBed(S.BEDS[bed].phys, f, 1500, Math.sin(deg * RAD)).total);
  assert.ok(at('sand', 100, 30) > -30 && at('sand', 100, 30) < -18, 'sand, 100 kHz, 30 degrees: ' + at('sand', 100, 30));
  assert.ok(at('sand', 100, 20) > at('mud', 100, 20) + 3, 'sand above mud');
  const rise = (at('sand', 80, 20) - at('sand', 20, 20)) / 2; assert.ok(rise > 0.5 && rise < 3, `dB per octave: ${rise}`);
  assert.ok(at('sand', 50, 90) > at('sand', 50, 45) + 8, 'strong straight down');
});

/* ---- places ---- */

test('every place gives finite depths, smooth enough slopes and water below the boat', () => {
  for (const kind of S.ENUM.kind) for (const shape of S.ENUM.shape) {
    const p = S.sanitize(S.setUp(kind, shape)), g = S.makeGround(p, 0.1);
    assert.equal(p.shape, shape);
    for (let x = 0; x <= p.len; x += p.len / 12) { for (let y = -30; y <= 30; y += 5) { const q = g.at(x, y); assert.ok([q.d, q.gx, q.gy, q.b].every(Number.isFinite), `${shape} ${x} ${y}`); } assert.ok(S.depthAt(p, x, 0) > 0.5, `${kind} ${shape} at ${x}`); }
  }
});

test('slopes of the places match their depths', () => {
  for (const shape of S.ENUM.shape) {
    const p = S.sanitize({...S.setUp('multi', shape), tex: 0}), g = S.makeGround(p, 0.05), e = 0.05; let bad = 0;
    for (let i = 0; i < 200; i++) { const x = 5 + i * 0.23, y = -12 + (i * 7.3) % 24, q = {...g.at(x, y)}, gx = (S.depthAt(p, x + e, y) - S.depthAt(p, x - e, y)) / 2 / e, gy = (S.depthAt(p, x, y + e) - S.depthAt(p, x, y - e)) / 2 / e; if (Math.hypot(q.gx - gx, q.gy - gy) > 0.25) bad++; }
    assert.ok(bad < 16, `${shape}: ${bad} of 200`);                       // edges of rocks and walls may differ
  }
});

test('sonar equation terms add up to the echo of the engine', () => {
  const p = setup('side', 'flat', {range: 40}), e = S.makeEngine(p), i = Math.round(25 / e.bin - 0.5), r = (i + 0.5) * e.bin, inc = Math.acos(p.depth / r), t = S.terms(p, e.d, r, inc, 'sand', e.d.beam2(Math.asin(p.depth / r)));
  near(t.EL, db(e.rows(100, 101, plain)[e.nb + i]), 0.15, 'echo level'); near(t.SNR, t.EL - t.noise, 1e-9); near(t.noise, t.NL + t.BW - t.DI, 1e-9);
});
