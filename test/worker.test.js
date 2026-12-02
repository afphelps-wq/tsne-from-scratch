// Runs src/worker.js inside Node by standing in for the two Web Worker
// globals it touches: self.onmessage (page -> worker) and self.postMessage
// (worker -> page). The data is a small synthetic set in the same layout as
// data/pca50.bin.

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import {
  runTSNE, squaredDistances, toRows, trustworthiness, mulberry32, randn,
  computeP, symmetrize, step, initY, computeQ, klDivergence, knnIndices,
} from '../src/tsne.js';
import { perCellPreservation } from '../src/preservation.js';

// worker.js keeps a MessageChannel open so it can yield between slices of
// work. In Node an open port keeps the process alive, so remember each one
// and close it when the tests are done.
const channels = [];
const NodeMessageChannel = globalThis.MessageChannel;
globalThis.MessageChannel = class extends NodeMessageChannel {
  constructor() { super(); channels.push(this); }
};
after(() => {
  for (const { port1, port2 } of channels) { port1.close(); port2.close(); }
  globalThis.MessageChannel = NodeMessageChannel;
});

// Every message the worker posts lands in inbox, in order.
const inbox = [];
let cursor = 0;       // first message the current test has not looked at yet
let notify = null;
Object.defineProperty(globalThis, 'self', {
  configurable: true,
  writable: true,
  value: {
    onmessage: null,
    postMessage(msg) {
      inbox.push(msg);
      if (notify) { const wake = notify; notify = null; wake(); }
    },
  },
});

await import('../src/worker.js');

const send = (msg) => self.onmessage({ data: msg });
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Read messages in order until one matches; returns every message read.
async function readUntil(match) {
  const seen = [];
  for (;;) {
    while (cursor < inbox.length) {
      const msg = inbox[cursor++];
      seen.push(msg);
      if (match(msg)) return seen;
    }
    await new Promise((resolve) => { notify = resolve; });
  }
}
const isPhase = (phase) => (m) => m.type === 'status' && m.phase === phase;
const isFrameFrom = (iter) => (m) => m.type === 'frame' && m.iter >= iter;
const isError = (m) => m.type === 'error';

// 90 points in 6-D, three well-separated groups, stored the way the data
// contract stores pca50.bin: flat float32, row after row.
const N = 90, D = 6;
const flat = new Float32Array(N * D);
{
  const rng = mulberry32(3);
  for (let i = 0; i < N; i++) {
    for (let k = 0; k < D; k++) flat[i * D + k] = (k < 2 ? 8 * (i % 3) : 0) + randn(rng);
  }
}
const X = Array.from({ length: N }, (_, i) => Float64Array.from(flat.subarray(i * D, (i + 1) * D)));
const sendData = () => send({ type: 'data', n: N, d: D, values: flat });

const startMsg = (runId, overrides = {}) => ({
  type: 'start', runId, perplexity: 10, iterations: 60, seed: 7, ...overrides,
});
const FOREVER = 1e9;   // an iteration count no test waits for


test('start before any data is an error, not a crash', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(100));
  const seen = await readUntil(isError);
  assert.equal(seen.at(-1).runId, 100);
  assert.match(seen.at(-1).message, /No data/);
});

test('a full run reports every phase and ends exactly where runTSNE ends', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  sendData();
  send(startMsg(1));
  const seen = await readUntil(isPhase('done'));

  assert.ok(seen.every((m) => m.runId === 1));

  // Phases, in order, ignoring repeats of the same phase.
  const phases = seen.filter((m) => m.type === 'status').map((m) => m.phase);
  assert.deepEqual(phases.filter((p, i) => p !== phases[i - 1]),
    ['neighbors', 'optimizing', 'scoring', 'done']);

  // Neighbor progress climbs from 0 toward 1.
  const progress = seen.filter(isPhase('neighbors')).map((m) => m.progress);
  assert.equal(progress[0], 0);
  assert.ok(progress.length > 1 && progress.every((p, i) => i === 0 || (p > progress[i - 1] && p <= 1)));

  // One frame for the starting cloud, then one per iteration.
  const frames = seen.filter((m) => m.type === 'frame');
  assert.deepEqual(frames.map((f) => f.iter), Array.from({ length: 61 }, (_, i) => i));
  for (const f of frames) {
    assert.ok(f.positions instanceof Float32Array);
    assert.equal(f.positions.length, 2 * N);
    assert.equal(f.kl === null, f.iter < 25);   // no KL before the first computation
  }

  // Same numbers as the reference driver in tsne.js, to the last bit.
  const reference = runTSNE(X, { perplexity: 10, iterations: 60, seed: 7 });
  const last = frames.at(-1);
  assert.deepEqual(last.positions, new Float32Array(reference.Y));
  assert.equal(last.kl, reference.kl);

  const metrics = seen.filter((m) => m.type === 'metrics');
  assert.equal(metrics.length, 1);
  assert.equal(metrics[0].k, 10);
  assert.equal(metrics[0].trustworthiness,
    trustworthiness(squaredDistances(X), squaredDistances(toRows(reference.Y)), 10));
});

test('a learning rate, when given, is the one tsne.js uses', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(10, { learningRate: 20 }));
  const seen = await readUntil(isPhase('done'));
  const last = seen.findLast((m) => m.type === 'frame').positions;

  assert.deepEqual(last, new Float32Array(runTSNE(X, { perplexity: 10, iterations: 60, seed: 7, learningRate: 20 }).Y));
  // ...and it really is a different run from the automatic learning rate.
  assert.notDeepEqual(last, new Float32Array(runTSNE(X, { perplexity: 10, iterations: 60, seed: 7 }).Y));
});

test('pause holds a run in place, resume continues it, stop ends it', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(2, { iterations: FOREVER }));
  await readUntil(isFrameFrom(5));

  send({ type: 'pause' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 2, phase: 'paused', progress: null });
  const whilePaused = inbox.length;
  await sleep(60);
  assert.equal(inbox.length, whilePaused, 'no frames while paused');

  const pausedAt = inbox.findLast((m) => m.type === 'frame').iter;
  cursor = inbox.length;
  send({ type: 'resume' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 2, phase: 'optimizing', progress: null });
  const resumed = await readUntil(isFrameFrom(pausedAt + 5));
  assert.equal(resumed.find((m) => m.type === 'frame').iter, pausedAt + 1, 'continues from where it paused');

  send({ type: 'stop' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 2, phase: 'stopped', progress: null });
  const whenStopped = inbox.length;
  await sleep(60);
  assert.equal(inbox.length, whenStopped, 'nothing after stop');
});

test('a new start replaces the run in progress and reuses its neighbors', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(3, { iterations: FOREVER }));
  await readUntil(isFrameFrom(5));

  cursor = inbox.length;
  send(startMsg(4, { seed: 8 }));                    // same perplexity, new seed
  const seen = await readUntil(isPhase('done'));

  assert.ok(seen.every((m) => m.runId === 4), 'run 3 goes quiet the moment run 4 is requested');
  assert.ok(!seen.some(isPhase('neighbors')), 'same perplexity: P is reused');
  const reference = runTSNE(X, { perplexity: 10, iterations: 60, seed: 8 });
  assert.deepEqual(seen.findLast((m) => m.type === 'frame').positions, new Float32Array(reference.Y));
});

test('three starts in a row: only the last one runs', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(20, { iterations: FOREVER }));
  send(startMsg(21, { perplexity: 12, iterations: FOREVER }));
  send(startMsg(22, { perplexity: 14, iterations: 30 }));
  const seen = await readUntil(isPhase('done'));

  assert.ok(seen.every((m) => m.runId === 22), 'runs 20 and 21 never post anything');
  assert.deepEqual(seen.findLast((m) => m.type === 'frame').positions,
    new Float32Array(runTSNE(X, { perplexity: 14, iterations: 30, seed: 7 }).Y));
});

test('a paused run can be replaced', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(5, { iterations: FOREVER }));
  await readUntil(isFrameFrom(5));
  send({ type: 'pause' });

  cursor = inbox.length;
  send(startMsg(6, { perplexity: 12, iterations: 30 }));
  const seen = await readUntil(isPhase('done'));
  assert.ok(seen.every((m) => m.runId === 6));
  assert.ok(seen.some(isPhase('neighbors')), 'new perplexity: P is rebuilt');
});

test('bad settings and bad data come back as error messages', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(7, { perplexity: 40 }));             // limit is N / 3 = 30
  let seen = await readUntil(isError);
  assert.equal(seen.at(-1).runId, 7);
  assert.match(seen.at(-1).message, /perplexity must be between 1 and N\/3/);

  send(startMsg(8, { learningRate: -1 }));
  seen = await readUntil(isError);
  assert.match(seen.at(-1).message, /learningRate must be a positive number/);

  send({ type: 'data', n: N + 1, d: D, values: flat });   // too few numbers for 91 rows
  send(startMsg(9));
  seen = await readUntil(isError);
  assert.equal(seen.at(-1).runId, 9);
  assert.match(seen.at(-1).message, /expected 91 x 6 = 546 numbers, got 540/);

  // Good data again, and the worker is usable.
  sendData();
  send(startMsg(11, { iterations: 30 }));
  seen = await readUntil(isPhase('done'));
  assert.equal(seen.findLast((m) => m.type === 'frame').iter, 30);
});


/**********************************************
 *        Starting layout: init 'pca'         *
 **********************************************/

const mean = (values) => values.reduce((sum, v) => sum + v, 0) / values.length;
const std = (values) => { const m = mean(values); return Math.sqrt(mean(values.map((v) => (v - m) ** 2))); };
const argMax = (values) => values.indexOf(Math.max(...values));
const argMin = (values) => values.indexOf(Math.min(...values));
const pc1 = X.map((row) => row[0]);
const pc2 = X.map((row) => row[1]);

test("init 'pca' starts from PC1 and PC2 at initY's scale, holds that picture, then optimizes as usual", { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(30, { init: 'pca', iterations: 30 }));
  let seen = await readUntil((m) => m.type === 'frame');
  const first = seen.at(-1);
  assert.equal(first.iter, 0);
  assert.equal(first.kl, null);
  assert.deepEqual(seen.filter((m) => m.type === 'status').at(-1),
    { type: 'status', runId: 30, phase: 'initial', progress: null });

  const xs = Array.from({ length: N }, (_, i) => first.positions[2 * i]);
  const ys = Array.from({ length: N }, (_, i) => first.positions[2 * i + 1]);

  // x is PC1 and y is PC2: the same cells at the ends, and the same order in between.
  assert.equal(argMax(xs), argMax(pc1), 'the cell with the largest PC1 has the largest x');
  assert.equal(argMin(xs), argMin(pc1));
  assert.equal(argMax(ys), argMax(pc2));
  const byPc1 = Array.from({ length: N }, (_, i) => i).sort((a, b) => pc1[a] - pc1[b]);
  assert.ok(byPc1.every((cell, rank) => rank === 0 || xs[cell] >= xs[byPc1[rank - 1]]), 'x keeps the order of PC1');

  // Centered, x has standard deviation 1e-4 (within 1%), and y was shrunk by
  // the same factor, so the picture keeps the shape PCA gave it.
  assert.ok(Math.abs(mean(xs)) < 1e-8 && Math.abs(mean(ys)) < 1e-8, 'centered on 0');
  assert.ok(Math.abs(std(xs) / 1e-4 - 1) < 0.01, `x standard deviation is ${std(xs)}, not 1e-4`);
  assert.ok(Math.abs((std(ys) / std(xs)) / (std(pc2) / std(pc1)) - 1) < 1e-4, 'one scale factor for both axes');

  // The picture is held: a moment later there is still no frame after it.
  await sleep(200);
  assert.ok(!inbox.slice(cursor).some((m) => m.type === 'frame'), 'no iteration runs while the PCA picture is held');

  // Then the run goes on as usual: 'optimizing' after 'initial', one frame per iteration.
  seen = seen.concat(await readUntil(isPhase('done')));
  assert.ok(seen.every((m) => m.runId === 30));
  const phases = seen.filter((m) => m.type === 'status' && m.phase !== 'neighbors').map((m) => m.phase);
  assert.deepEqual(phases.filter((p, i) => p !== phases[i - 1]), ['initial', 'optimizing', 'scoring', 'done']);
  const frames = seen.filter((m) => m.type === 'frame');
  assert.deepEqual(frames.map((f) => f.iter), Array.from({ length: 31 }, (_, i) => i));

  // Same result as stepping tsne.js by hand from the same starting layout,
  // built here from its definition. (The worker's starting numbers can differ
  // from these in the last bit, so compare with a tolerance far below
  // anything visible.)
  const scale = 1e-4 / std(pc1);
  const state = {
    Y: Float64Array.from({ length: 2 * N }, (_, k) => (k % 2 === 0 ? pc1[k >> 1] - mean(pc1) : pc2[k >> 1] - mean(pc2)) * scale),
    update: new Float64Array(2 * N),
    gains: new Float64Array(2 * N).fill(1),
    iter: 0,
  };
  const P = symmetrize(computeP(X, 10));
  for (let t = 0; t < 30; t++) step(P, state);
  const last = frames.at(-1).positions;
  const span = Math.max(...state.Y) - Math.min(...state.Y);
  const worst = Math.max(...Array.from(last, (value, k) => Math.abs(value - state.Y[k])));
  assert.ok(worst <= 1e-5 * span, `largest difference from the hand-stepped run is ${worst}, on a layout ${span} wide`);

  // ...and it is not the random start's result.
  assert.notDeepEqual(last, new Float32Array(runTSNE(X, { perplexity: 10, iterations: 30, seed: 7 }).Y));
});

test('pause, resume and restart work while the PCA picture is held', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(31, { init: 'pca', iterations: FOREVER }));
  await readUntil((m) => m.type === 'frame');

  send({ type: 'pause' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 31, phase: 'paused', progress: null });
  const whilePaused = inbox.length;
  await sleep(150);
  assert.equal(inbox.length, whilePaused, 'nothing is sent while paused');

  send({ type: 'resume' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 31, phase: 'initial', progress: null },
    'resume reports the phase it went back to');

  // A new start during the hold replaces the run, and a random start right
  // after a PCA one is exactly the run it always was.
  cursor = inbox.length;
  send(startMsg(32, { init: 'random', iterations: 30 }));
  const seen = await readUntil(isPhase('done'));
  assert.ok(seen.every((m) => m.runId === 32), 'run 31 goes quiet the moment run 32 is requested');
  assert.ok(!seen.some(isPhase('initial')), "no 'initial' phase for a random start");
  assert.deepEqual(seen.findLast((m) => m.type === 'frame').positions,
    new Float32Array(runTSNE(X, { perplexity: 10, iterations: 30, seed: 7 }).Y));
});

test("an unknown init, or data that 'pca' cannot use, comes back as an error message", { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(33, { init: 'banana' }));
  let seen = await readUntil(isError);
  assert.equal(seen.at(-1).runId, 33);
  assert.match(seen.at(-1).message, /init must be 'random' or 'pca', got "banana"/);

  // One column: there is no PC2 to put on the y axis.
  send({ type: 'data', n: N, d: 1, values: flat.slice(0, N) });
  send(startMsg(34, { init: 'pca' }));
  seen = await readUntil(isError);
  assert.equal(seen.at(-1).runId, 34);
  assert.match(seen.at(-1).message, /init 'pca' needs at least 2 columns/);

  // A first column that never changes cannot be scaled to a standard deviation of 1e-4.
  const constantFirst = flat.slice();
  for (let i = 0; i < N; i++) constantFirst[i * D] = 5;
  send({ type: 'data', n: N, d: D, values: constantFirst });
  send(startMsg(35, { init: 'pca' }));
  seen = await readUntil(isError);
  assert.equal(seen.at(-1).runId, 35);
  assert.match(seen.at(-1).message, /init 'pca' needs a first column that is not the same for every row/);

  // Good data again, and the worker is usable.
  sendData();
  send(startMsg(36, { init: 'pca', iterations: 1 }));
  seen = await readUntil(isPhase('done'));
  assert.equal(seen.findLast((m) => m.type === 'frame').iter, 1);
});


/**********************************************
 *     Late exaggeration (lateExaggeration)   *
 **********************************************/

// Every frame of one finished run, starting cloud first.
async function framesOf(msg) {
  cursor = inbox.length;
  send(msg);
  return (await readUntil(isPhase('done'))).filter((m) => m.type === 'frame');
}

test('lateExaggeration 1, or left out, is exactly the run it always was, also past iteration 250', { timeout: 30000 }, async () => {
  // 300 iterations, so the run crosses iteration 250, where early exaggeration ends.
  const reference = runTSNE(X, { perplexity: 10, iterations: 300, seed: 7 });

  for (const [runId, overrides] of [[40, {}], [41, { lateExaggeration: 1 }]]) {
    const last = (await framesOf(startMsg(runId, { iterations: 300, ...overrides }))).at(-1);
    assert.equal(last.iter, 300);
    assert.deepEqual(last.positions, new Float32Array(reference.Y));
    assert.equal(last.kl, reference.kl);
  }
});

test('lateExaggeration 4 leaves the first 250 iterations alone, then is plain t-SNE on 4 x P', { timeout: 30000 }, async () => {
  // 500 iterations: 250 early ones, then 250 for the setting to act on.
  const plain = await framesOf(startMsg(42, { iterations: 500 }));
  const tight = await framesOf(startMsg(43, { iterations: 500, lateExaggeration: 4 }));

  // Frame k is the layout after k iterations. Iterations 1..250 are the early
  // phase in both runs; iteration 251 is the first one the setting can change.
  for (let k = 0; k <= 250; k++) assert.deepEqual(tight[k].positions, plain[k].positions, `frame ${k}`);
  assert.notDeepEqual(tight[251].positions, plain[251].positions);

  // What "exaggeration 4" means, done by hand without the option: 250
  // ordinary steps, then ordinary late steps (exaggeration 1, momentum 0.8)
  // with every p multiplied by 4. Multiplying by 4 is exact in floating
  // point, so the two runs agree to the last bit.
  const P = symmetrize(computeP(X, 10));
  const P4 = P.map((row) => row.map((p) => 4 * p));
  const state = { Y: initY(N, 7), update: new Float64Array(2 * N), gains: new Float64Array(2 * N).fill(1), iter: 0 };
  while (state.iter < 250) step(P, state);
  while (state.iter < 500) step(P4, state);
  assert.deepEqual(tight.at(-1).positions, new Float32Array(state.Y));

  // KL is still measured against plain P, not 4 x P. The exaggerated layout
  // is no longer minimizing that, so its KL ends up higher. (Compared after
  // 250 late iterations: in the first few dozen, both runs are still settling
  // from early exaggeration and either can be ahead.)
  const { num, Z } = computeQ(state.Y);
  assert.equal(tight.at(-1).kl, klDivergence(P, num, Z));
  assert.ok(tight.at(-1).kl > plain.at(-1).kl, `KL ${tight.at(-1).kl} should be above the plain run's ${plain.at(-1).kl}`);
});

test('a lateExaggeration outside 1 to 30 comes back as an error message', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  for (const [runId, value] of [[44, 0], [45, 50], [46, NaN], [47, '4']]) {
    send(startMsg(runId, { lateExaggeration: value }));
    const seen = await readUntil(isError);
    assert.equal(seen.at(-1).runId, runId);
    assert.match(seen.at(-1).message, /lateExaggeration must be a number from 1 to 30/);
  }

  // The ends of the range are allowed.
  for (const [runId, value] of [[48, 1], [49, 30]]) {
    const last = (await framesOf(startMsg(runId, { iterations: 5, lateExaggeration: value }))).at(-1);
    assert.equal(last.iter, 5);
  }
});

test('lateExaggeration 4 pulls three blobs tighter than standard t-SNE does', { timeout: 30000 }, async () => {
  // 60 points in 5-D: three Gaussian blobs of 20, their centers 6 apart in
  // the first two columns. Point i belongs to blob i % 3.
  const POINTS = 60, COLUMNS = 5, BLOBS = 3;
  const centers = [[0, 0], [6, 0], [3, 5.2]];
  const blobs = new Float32Array(POINTS * COLUMNS);
  const rng = mulberry32(11);
  for (let i = 0; i < POINTS; i++) {
    for (let k = 0; k < COLUMNS; k++) blobs[i * COLUMNS + k] = (k < 2 ? centers[i % BLOBS][k] : 0) + randn(rng);
  }

  // How spread out each blob is in a layout, and how far apart the blobs are:
  //   within  = average distance from a point to the middle of its own blob
  //   between = average distance between the middles of two blobs
  function spread(positions) {
    const middle = Array.from({ length: BLOBS }, () => [0, 0]);
    for (let i = 0; i < POINTS; i++) {
      middle[i % BLOBS][0] += positions[2 * i] / (POINTS / BLOBS);
      middle[i % BLOBS][1] += positions[2 * i + 1] / (POINTS / BLOBS);
    }
    let within = 0;
    for (let i = 0; i < POINTS; i++) {
      within += Math.hypot(positions[2 * i] - middle[i % BLOBS][0], positions[2 * i + 1] - middle[i % BLOBS][1]) / POINTS;
    }
    let between = 0;
    for (const [a, b] of [[0, 1], [0, 2], [1, 2]]) {
      between += Math.hypot(middle[a][0] - middle[b][0], middle[a][1] - middle[b][1]) / 3;
    }
    return { within, between, ratio: within / between };
  }

  // Perplexity 3 on blobs of 20: as on the real data, a point's neighborhood
  // is much smaller than its cluster, so standard t-SNE draws each blob as a
  // wide cloud. (With a perplexity near the blob size it already shrinks each
  // blob to a dot, and there is nothing left for exaggeration to tighten.)
  send({ type: 'data', n: POINTS, d: COLUMNS, values: blobs });
  const settings = { perplexity: 3, iterations: 500, seed: 7 };
  const plain = spread((await framesOf(startMsg(50, { ...settings, lateExaggeration: 1 }))).at(-1).positions);
  const tight = spread((await framesOf(startMsg(51, { ...settings, lateExaggeration: 4 }))).at(-1).positions);
  sendData();   // put the usual data back

  assert.ok(tight.within < plain.within,
    `each blob should be smaller: within-blob spread ${tight.within} against ${plain.within}`);
  assert.ok(tight.ratio < plain.ratio,
    `and smaller compared with the gaps between blobs: within / between ${tight.ratio} against ${plain.ratio}`);
});


/**********************************************
 *   Per-cell neighbor preservation (score)   *
 **********************************************/

test("scoring also posts each cell's neighbor preservation, or nothing while perCellPreservation throws", { timeout: 30000 }, async () => {
  // What the worker should send, worked out here from the same pieces.
  // perCellPreservation started life as a stub that throws ('TODO: implement').
  // This test holds either way: with the stub the worker must post nothing,
  // and once the function is written it must post exactly what it returns.
  const reference = runTSNE(X, { perplexity: 10, iterations: 60, seed: 7 });
  const knnHigh = knnIndices(squaredDistances(X), 10);
  const knnLow = knnIndices(squaredDistances(toRows(reference.Y)), 10);
  let expected = null;
  try { expected = perCellPreservation(knnHigh, knnLow); } catch { /* still the stub */ }

  cursor = inbox.length;
  send(startMsg(60));
  const seen = await readUntil(isPhase('done'));
  const posted = seen.filter((m) => m.type === 'preservation');

  if (expected === null) {
    assert.equal(posted.length, 0, 'nothing is posted while perCellPreservation throws');
  } else {
    assert.equal(posted.length, 1);
    const [message] = posted;
    assert.equal(message.runId, 60);
    assert.equal(message.k, 10);
    assert.ok(message.values instanceof Float32Array);
    assert.deepEqual(message.values, Float32Array.from(expected));
    assert.ok(Math.abs(message.mean - mean(Array.from(expected))) < 1e-12, `mean ${message.mean}`);
    assert.ok(seen.findIndex((m) => m.type === 'metrics') < seen.indexOf(message), "it comes after 'metrics'");
  }

  // Either way the run is scored and finishes as it always did.
  assert.equal(seen.filter((m) => m.type === 'metrics').length, 1);
  assert.deepEqual(seen.at(-1), { type: 'status', runId: 60, phase: 'done', progress: null });
  assert.deepEqual(seen.findLast((m) => m.type === 'frame').positions, new Float32Array(reference.Y));
});
