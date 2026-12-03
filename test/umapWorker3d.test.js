// src/umapWorker.js with dims: 3, run inside Node the same way as
// test/umapWorker.test.js (whose stand-ins for the Web Worker globals are
// copied here). dims 2 is covered, unchanged, by that file.

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { runUMAP } from '../src/umap.js';
import { mulberry32, randn } from '../src/tsne.js';
import { scoreEmbedding } from '../src/metrics.js';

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



test('dims 3: frames of 3N numbers marked dims 3, the layout runUMAP makes, and scores in 3D', { timeout: 60000 }, async () => {
  cursor = inbox.length;
  sendData();
  send(startMsg(1, { dims: 3 }));
  const seen = await readUntil(isEnd);
  const frames = seen.filter((m) => m.type === 'frame');
  assert.deepEqual(frames.map((f) => f.iter), Array.from({ length: 41 }, (_, i) => i));
  for (const f of frames) {
    assert.equal(f.dims, 3);
    assert.equal(f.positions.length, 3 * N);
  }
  const reference = runUMAP(X, { nNeighbors: 10, minDist: 0.1, nEpochs: 40, seed: 7, nComponents: 3 });
  assert.deepEqual(frames.at(-1).positions, new Float32Array(reference.Y));
  const metrics = seen.find((m) => m.type === 'metrics');
  assert.equal(metrics.trustworthiness, scoreEmbedding(X, reference.Y, 10, 3).trustworthiness);
});

test('dims 2 (or left out) posts dims 2; anything else is an error message', { timeout: 60000 }, async () => {
  cursor = inbox.length;
  send(startMsg(2, { nEpochs: 3 }));
  const seen = await readUntil(isEnd);
  assert.ok(seen.filter((m) => m.type === 'frame').every((f) => f.dims === 2 && f.positions.length === 2 * N));
  for (const [runId, dims] of [[3, 4], [4, '3']]) {
    cursor = inbox.length;
    send(startMsg(runId, { dims }));
    let error = null;
    try { await readUntil(isPhase('done')); } catch (e) { error = e; }
    assert.match(error && error.message, /dims must be 2 or 3/);
  }
});
