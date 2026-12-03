// src/zifaWorker.js with dims: 3 (K = 3), run inside Node with the stand-ins
// and the synthetic data of test/zifaWorker.test.js (copied here). dims 2 is
// covered, unchanged, by that file.

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { normalizeCounts, runZIFA, updateLambda, dropoutProbability } from '../src/zifa.js';
import { squaredDistances, toRows, trustworthiness, mulberry32, randn } from '../src/tsne.js';
import { scoreEmbedding } from '../src/metrics.js';

// updateLambda and dropoutProbability were once stubs (functions that throw
// 'TODO: implement'). The worker still runs if either ever is again (it holds
// lambda fixed and says so), and the tests here pass either way; these two
// flags only choose which wording of the status notes to expect.
const stubbed = (call) => { try { call(); return false; } catch (err) { return err.message === 'TODO: implement'; } };
const LAMBDA_STUBBED = stubbed(() => updateLambda({ sumEx2Zero: 1 }, { values: Float64Array.from([1, 2]) }, 0.1));
const DROPOUT_STUBBED = stubbed(() => dropoutProbability(1, 0.1));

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

await import('../src/zifaWorker.js');

const send = (msg) => self.onmessage({ data: msg });
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Read messages in order until one matches; returns every message read. An
// error message the test was not waiting for fails the test at once.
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

// 200 cells, 40 genes, three cell types. Gene j is "on" in type j % 3; a
// count is a Poisson draw, so low rates give plenty of zeros. The matrix is
// built directly in the CSR layout of counts2000.bin.
const N = 200, GENES = 40, D = 5;
const counts = (() => {
  const rng = mulberry32(11);
  const poisson = (rate) => { let k = 0, p = Math.exp(-rate), sum = p; const u = rng(); while (u > sum) { k += 1; p *= rate / k; sum += p; } return k; };
  const indptr = [0], indices = [], data = [];
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < GENES; j++) {
      const count = poisson(j % 3 === i % 3 ? 6 : 0.4);
      if (count > 0) { indices.push(j); data.push(count); }
    }
    indptr.push(indices.length);
  }
  return { nRows: N, nCols: GENES, nnz: indices.length, indptr: Uint32Array.from(indptr), indices: Uint16Array.from(indices), data: Uint16Array.from(data) };
})();
const librarySize = Array.from({ length: N }, (_, i) => {
  let total = 0;
  for (let at = counts.indptr[i]; at < counts.indptr[i + 1]; at++) total += counts.data[at];
  return total + 500;                       // the other genes of the cell, not in this matrix
});
// The "pca50" the result is scored against: the same three types in 5-D.
const flat = new Float32Array(N * D);
{
  const rng = mulberry32(12);
  for (let i = 0; i < N; i++) for (let k = 0; k < D; k++) flat[i * D + k] = (k === i % 3 ? 8 : 0) + randn(rng);
}
const X = Array.from({ length: N }, (_, i) => Float64Array.from(flat.subarray(i * D, (i + 1) * D)));
const sendData = (overrides = {}) => send({
  type: 'data', n: N, d: D, values: flat, counts2000: counts, genes2000: { genes: [], librarySize, hvgRank: [] }, ...overrides,
});

const startMsg = (runId, overrides = {}) => ({ type: 'start', runId, genes: 30, maxIter: 12, tol: 0, seed: 7, ...overrides });

test('dims 3: K = 3, frames of 3N marked dims 3 equal to runZIFA with K = 3, and the score in 3D', { timeout: 60000 }, async () => {
  cursor = inbox.length;
  sendData();
  send(startMsg(1, { dims: 3 }));
  const seen = await readUntil((m) => m.type === 'status' && m.phase === 'done');
  const frames = seen.filter((m) => m.type === 'frame');
  assert.ok(frames.length > 1);
  for (const f of frames) {
    assert.equal(f.dims, 3);
    assert.equal(f.positions.length, 3 * N);
  }
  const reference = runZIFA(normalizeCounts(counts, librarySize, 30), 3, { maxIter: 12, tol: 0, seed: 7 });
  assert.deepEqual(frames.at(-1).positions, new Float32Array(reference.Z));
  const metrics = seen.find((m) => m.type === 'metrics');
  assert.equal(metrics.trustworthiness, scoreEmbedding(X, reference.Z, 10, 3).trustworthiness);
});

test('dims and the older k: k must match dims; dims 4 is refused', { timeout: 60000 }, async () => {
  for (const [runId, overrides, message] of [
    [2, { dims: 4 }, /dims must be 2 or 3, got 4/],
    [3, { dims: 3, k: 2 }, /k must be 3 so that the latent space can be drawn, got 2/],
    [4, { k: 3 }, /k must be 2 so that the latent space can be drawn, got 3/],
  ]) {
    cursor = inbox.length;
    send(startMsg(runId, overrides));
    const seen = await readUntil((m) => m.type === 'error' || (m.type === 'status' && m.phase === 'done'));
    assert.equal(seen.at(-1).type, 'error');
    assert.match(seen.at(-1).message, message);
  }
  cursor = inbox.length;
  send(startMsg(5, { dims: 3, k: 3, maxIter: 2 }));
  const seen = await readUntil((m) => m.type === 'error' || (m.type === 'status' && m.phase === 'done'));
  assert.equal(seen.at(-1).phase, 'done');
});
