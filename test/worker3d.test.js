// src/worker.js with dims: 3, run inside Node the same way as
// test/worker.test.js (the stand-ins for the Web Worker globals are copied
// from there). dims 2 is covered, unchanged, by that file.

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { mulberry32, randn, computeP, symmetrize } from '../src/tsne.js';
import * as nd from '../src/tsneND.js';
import { scoreEmbedding } from '../src/metrics.js';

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



test('dims 3: frames of 3N numbers marked dims 3, the numbers of tsneND.js, and scores in 3D', { timeout: 60000 }, async () => {
  cursor = inbox.length;
  sendData();
  send(startMsg(1, { dims: 3 }));
  const seen = await readUntil(isPhase('done'));
  const frames = seen.filter((m) => m.type === 'frame');
  assert.deepEqual(frames.map((f) => f.iter), Array.from({ length: 61 }, (_, i) => i));
  for (const f of frames) {
    assert.equal(f.dims, 3);
    assert.equal(f.positions.length, 3 * N);
  }
  // The same numbers as stepping tsneND.js by hand.
  const P = symmetrize(computeP(X, 10));
  const state = nd.newState(nd.initY(N, 7, 3), 3);
  for (let t = 0; t < 60; t++) nd.step(P, state, {});
  assert.deepEqual(frames.at(-1).positions, new Float32Array(state.Y));
  const { num, Z } = nd.computeQ(state.Y, 3, state.num);
  assert.equal(frames.at(-1).kl, nd.klDivergence(P, num, Z));
  // Scored on all three coordinates.
  const metrics = seen.find((m) => m.type === 'metrics');
  assert.equal(metrics.trustworthiness, scoreEmbedding(X, state.Y, 10, 3).trustworthiness);
});

test("dims 3 with init 'pca' starts from PC1 to PC3", { timeout: 60000 }, async () => {
  cursor = inbox.length;
  sendData();
  send(startMsg(2, { dims: 3, init: 'pca' }));
  const seen = await readUntil(isFrameFrom(0));
  const first = seen.filter((m) => m.type === 'frame')[0];
  assert.equal(first.dims, 3);
  assert.deepEqual(first.positions, new Float32Array(nd.pcaStart(X, 3, 1e-4)));
  send({ type: 'stop' });
  await readUntil(isPhase('stopped'));
});

test('dims 2 (or left out) posts dims 2; dims other than 2 or 3 is an error message', { timeout: 60000 }, async () => {
  cursor = inbox.length;
  sendData();
  send(startMsg(3, { iterations: 3 }));
  let seen = await readUntil(isPhase('done'));
  assert.ok(seen.filter((m) => m.type === 'frame').every((f) => f.dims === 2 && f.positions.length === 2 * N));
  for (const [runId, dims] of [[4, 4], [5, '3'], [6, 1]]) {
    cursor = inbox.length;
    send(startMsg(runId, { dims }));
    seen = await readUntil(isError);
    assert.match(seen.at(-1).message, /dims must be 2 or 3/);
  }
});
