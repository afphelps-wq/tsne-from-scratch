// Runs src/umapWorker.js inside Node by standing in for the two Web Worker
// globals it touches, the same way test/worker.test.js does for the t-SNE
// worker: self.onmessage (page -> worker) and self.postMessage (worker -> page).
// This is also the test of src/runControl.js, the shared pause / stop / cancel
// logic, which the worker is built on.

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { runUMAP, smoothKnnDist } from '../src/umap.js';
import { squaredDistances, toRows, trustworthiness, mulberry32, randn } from '../src/tsne.js';
import { scoreEmbedding } from '../src/metrics.js';

// smoothKnnDist is a stub for the author to write (src/umap.js). A run cannot
// get past its 'graph' phase without it, so the tests that need a whole run
// are marked `todo`: they run and fail, and node --test reports a failing
// todo test without counting it as a failure. Once the function is written
// and they pass, delete TODO from each of them.
const TODO = { todo: 'smoothKnnDist is still a stub in src/umap.js' };

// Is it still the stub? Only used to skip the one test that checks what the
// page shows WHILE it is a stub, which stops being true the day it is written.
const STUBBED = (() => {
  try { smoothKnnDist(new Float64Array([0, 1, 0, 1]), 2); return false; } catch (err) { return err.message === 'TODO: implement'; }
})();

// runControl.js keeps a MessageChannel open so it can yield between slices of
// work. In Node an open port keeps the process alive, so remember each one
// and close it when the tests are done.
const channels = [];
const NodeMessageChannel = globalThis.MessageChannel;
globalThis.MessageChannel = class extends NodeMessageChannel {
  constructor() { super(); channels.push(this); }
};
after(() => {
  send({ type: 'stop' });     // whatever a failed test left running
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

await import('../src/umapWorker.js');

const send = (msg) => self.onmessage({ data: msg });
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Read messages in order until one matches; returns every message read. An
// error message the test was not waiting for fails the test at once, instead
// of leaving it to wait for a 'done' that will never come.
async function readUntil(match) {
  const seen = [];
  for (;;) {
    while (cursor < inbox.length) {
      const msg = inbox[cursor++];
      seen.push(msg);
      if (match(msg)) return seen;
      if (msg.type === 'error') throw new Error(`the worker reported: ${msg.message}`);
    }
    await new Promise((resolve) => { notify = resolve; });
  }
}
const isPhase = (phase) => (m) => m.type === 'status' && m.phase === phase;
const isFrameFrom = (iter) => (m) => m.type === 'frame' && m.iter >= iter;
const isError = (m) => m.type === 'error';
const isEnd = (m) => isError(m) || isPhase('done')(m);

// 300 points in 6-D, three well-separated groups, stored the way the data
// contract stores pca50.bin: flat float32, row after row. 300 rows is five
// slices of 64 in the neighbor search.
const N = 300, D = 6;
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
  type: 'start', runId, nNeighbors: 10, minDist: 0.1, nEpochs: 40, seed: 7, ...overrides,
});
const FOREVER = 1e9;   // an epoch count no test waits for


/**********************************************
 *   Works whether or not smoothKnnDist is    *
 *   written: everything up to the graph      *
 **********************************************/

test('start before any data is an error, not a crash', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(100));
  const seen = await readUntil(isError);
  assert.equal(seen.at(-1).runId, 100);
  assert.match(seen.at(-1).message, /No data/);
});

test('the neighbor search reports progress from 0 to 1, in slices of 64 rows', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  sendData();
  send(startMsg(1));
  const seen = await readUntil((m) => isPhase('graph')(m));
  assert.ok(seen.every((m) => m.runId === 1));
  assert.ok(seen.every((m) => m.type === 'status'), 'nothing but status messages before the graph');
  assert.deepEqual(seen.map((m) => m.phase).filter((p, i, all) => p !== all[i - 1]), ['neighbors', 'graph']);
  assert.deepEqual(seen.filter(isPhase('neighbors')).map((m) => m.progress), [0, 64 / N, 128 / N, 192 / N, 256 / N, 1]);
  await readUntil(isEnd);     // let the run end, one way or the other
});

test('while smoothKnnDist is a stub, a run ends with a banner that says so', { timeout: 30000, skip: !STUBBED && 'smoothKnnDist has been written' }, async () => {
  cursor = inbox.length;
  send(startMsg(2));
  const seen = await readUntil(isEnd);
  assert.equal(seen.at(-1).type, 'error');
  assert.equal(seen.at(-1).runId, 2);
  assert.match(seen.at(-1).message, /^smoothKnnDist is not implemented yet/);
  assert.ok(!seen.some((m) => m.type === 'frame'), 'no frame is sent: there is no layout to show');
});

test('pause holds the neighbor search in place, resume continues it with the phase it was in', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(3, { nNeighbors: 11 }));            // a new n_neighbors: the search runs again
  await readUntil((m) => isPhase('neighbors')(m) && m.progress > 0);
  send({ type: 'pause' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 3, phase: 'paused', progress: null });
  const whilePaused = inbox.length;
  await sleep(60);
  assert.equal(inbox.length, whilePaused, 'nothing is sent while paused');

  const before = inbox.findLast((m) => m.type === 'status' && m.phase === 'neighbors').progress;
  cursor = inbox.length;
  send({ type: 'resume' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 3, phase: 'neighbors', progress: before }, 'resume repeats the status it paused in');
  const seen = await readUntil(isEnd);
  assert.ok(seen.some(isPhase('graph')), 'and the run carries on');
});

test('stop ends a run for good', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(4, { nNeighbors: 12 }));
  await readUntil((m) => isPhase('neighbors')(m) && m.progress > 0);
  send({ type: 'stop' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 4, phase: 'stopped', progress: null });
  const whenStopped = inbox.length;
  await sleep(60);
  assert.equal(inbox.length, whenStopped, 'nothing after stop');
});

test('three starts in a row: only the last one runs', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(20, { nNeighbors: 13 }));
  send(startMsg(21, { nNeighbors: 14 }));
  send(startMsg(22, { nNeighbors: 15 }));
  const seen = await readUntil(isEnd);
  assert.ok(seen.every((m) => m.runId === 22), 'runs 20 and 21 never post anything');
  assert.ok(seen.some(isPhase('neighbors')));
});

test('bad settings and bad data come back as error messages', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  const cases = [
    [{ nNeighbors: 1 }, /n_neighbors must be an integer from 2 to N \(300\), got 1/],
    [{ nNeighbors: 301 }, /n_neighbors must be an integer from 2 to N/],
    [{ nNeighbors: 7.5 }, /n_neighbors must be an integer/],
    [{ minDist: -0.1 }, /min_dist must be a number from 0 to spread \(1\), got -0.1/],
    [{ minDist: 1.5 }, /min_dist must be a number from 0 to spread/],
    [{ nEpochs: 0 }, /n_epochs must be a positive integer/],
    [{ seed: 1.5 }, /seed must be an integer/],
    [{ spread: 0 }, /spread must be a positive number/],
    [{ negativeSampleRate: 0 }, /negative_sample_rate must be a positive integer/],
    [{ learningRate: -1 }, /learning_rate must be a positive number/],
  ];
  let runId = 30;
  for (const [overrides, pattern] of cases) {
    send(startMsg(++runId, overrides));
    const seen = await readUntil(isError);
    assert.equal(seen.at(-1).runId, runId);
    assert.match(seen.at(-1).message, pattern);
    assert.equal(seen.length, 1, 'settings are checked before any work starts');
  }

  send({ type: 'data', n: N + 1, d: D, values: flat });   // too few numbers for 301 rows
  send(startMsg(50));
  let seen = await readUntil(isError);
  assert.equal(seen.at(-1).runId, 50);
  assert.match(seen.at(-1).message, /expected 301 x 6 = 1806 numbers, got 1800/);

  const broken = flat.slice();
  broken[5] = NaN;
  send({ type: 'data', n: N, d: D, values: broken });
  send(startMsg(51));
  seen = await readUntil(isError);
  assert.match(seen.at(-1).message, /not a finite number/);

  // Good data again, and the worker is usable.
  sendData();
  send(startMsg(52));
  seen = await readUntil(isEnd);
  assert.ok(seen.some(isPhase('graph')));
});


/**********************************************
 *     Whole runs: need smoothKnnDist         *
 **********************************************/

test('a full run reports every phase in order and ends exactly where runUMAP ends', { ...TODO, timeout: 30000 }, async () => {
  cursor = inbox.length;
  sendData();
  send(startMsg(60));
  const seen = await readUntil(isPhase('done'));
  assert.ok(seen.every((m) => m.runId === 60));

  // Phases, in order, ignoring repeats of the same phase.
  const phases = seen.filter((m) => m.type === 'status').map((m) => m.phase);
  assert.deepEqual(phases.filter((p, i) => p !== phases[i - 1]),
    ['neighbors', 'graph', 'init', 'optimizing', 'scoring', 'done']);
  assert.ok(!seen.some((m) => m.type === 'status' && m.note !== undefined), 'the spectral start converged: nothing to note');

  // One frame for the starting layout, then one per epoch.
  const frames = seen.filter((m) => m.type === 'frame');
  assert.deepEqual(frames.map((f) => f.iter), Array.from({ length: 41 }, (_, i) => i));
  for (const f of frames) {
    assert.ok(f.positions instanceof Float32Array);
    assert.equal(f.positions.length, 2 * N);
  }
  // The starting layout fills the box from 0 to 10 (rescaleToBox).
  assert.ok(Math.abs(Math.max(...frames[0].positions) - 10) < 1e-5 && Math.abs(Math.min(...frames[0].positions)) < 1e-5);

  // Same numbers as the one-call driver in umap.js, to the last bit.
  const reference = runUMAP(X, { nNeighbors: 10, minDist: 0.1, nEpochs: 40, seed: 7 });
  assert.equal(reference.init, 'spectral');
  assert.deepEqual(frames.at(-1).positions, new Float32Array(reference.Y));

  const metrics = seen.filter((m) => m.type === 'metrics');
  assert.equal(metrics.length, 1);
  assert.equal(metrics[0].k, 10);
  assert.equal(metrics[0].trustworthiness,
    trustworthiness(squaredDistances(X), squaredDistances(toRows(reference.Y)), 10));

  // ...and the per-cell neighbor preservation, from the same shared scoring.
  const preservation = seen.filter((m) => m.type === 'preservation');
  assert.equal(preservation.length, 1);
  const expected = scoreEmbedding(X, reference.Y);
  assert.deepEqual(preservation[0].values, new Float32Array(expected.preservation));
  assert.equal(preservation[0].mean, expected.meanPreservation);
  assert.equal(preservation[0].k, 10);
});

test('pause holds the layout in place, resume continues it, stop ends it', { ...TODO, timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(61, { nEpochs: FOREVER }));
  await readUntil(isFrameFrom(5));

  send({ type: 'pause' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 61, phase: 'paused', progress: null });
  const whilePaused = inbox.length;
  await sleep(60);
  assert.equal(inbox.length, whilePaused, 'no frames while paused');

  const pausedAt = inbox.findLast((m) => m.type === 'frame').iter;
  cursor = inbox.length;
  send({ type: 'resume' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 61, phase: 'optimizing', progress: null });
  const resumed = await readUntil(isFrameFrom(pausedAt + 5));
  assert.equal(resumed.find((m) => m.type === 'frame').iter, pausedAt + 1, 'continues from where it paused');

  send({ type: 'stop' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 61, phase: 'stopped', progress: null });
  const whenStopped = inbox.length;
  await sleep(60);
  assert.equal(inbox.length, whenStopped, 'nothing after stop');
});

test('a new start replaces the run in progress and reuses its neighbors', { ...TODO, timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(62, { nEpochs: FOREVER }));
  await readUntil(isFrameFrom(5));

  cursor = inbox.length;
  send(startMsg(63, { minDist: 0.5, seed: 8 }));   // same n_neighbors, new min_dist and seed
  let seen = await readUntil(isPhase('done'));
  assert.ok(seen.every((m) => m.runId === 63), 'run 62 goes quiet the moment run 63 is requested');
  assert.ok(!seen.some(isPhase('neighbors')), 'same n_neighbors: the neighbor lists are reused');
  const reference = runUMAP(X, { nNeighbors: 10, minDist: 0.5, nEpochs: 40, seed: 8 });
  assert.deepEqual(seen.findLast((m) => m.type === 'frame').positions, new Float32Array(reference.Y));

  send(startMsg(64, { nNeighbors: 20 }));
  seen = await readUntil(isPhase('done'));
  assert.ok(seen.some(isPhase('neighbors')), 'a new n_neighbors: the search runs again');
  assert.deepEqual(seen.findLast((m) => m.type === 'frame').positions,
    new Float32Array(runUMAP(X, { nNeighbors: 20, minDist: 0.1, nEpochs: 40, seed: 7 }).Y));
});

test('options left out of start take the defaults of umap-learn', { ...TODO, timeout: 60000 }, async () => {
  cursor = inbox.length;
  send({ type: 'start', runId: 65 });
  const seen = await readUntil(isPhase('done'));
  const frames = seen.filter((m) => m.type === 'frame');
  assert.equal(frames.at(-1).iter, 500);
  assert.deepEqual(frames.at(-1).positions, new Float32Array(runUMAP(X).Y));
});
