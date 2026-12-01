// Runs src/worker.js inside Node by standing in for the two Web Worker
// globals it touches: self.onmessage (page -> worker) and self.postMessage
// (worker -> page). The data is a small synthetic set in the same layout as
// data/pca50.bin.

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import {
  runTSNE, squaredDistances, toRows, trustworthiness, mulberry32, randn,
} from '../src/tsne.js';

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
