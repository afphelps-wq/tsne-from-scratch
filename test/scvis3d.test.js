// scvis with a 3-dimensional latent space: src/scvis.js's latentDim option,
// and src/scvisWorker.js with dims: 3. The worker runs inside Node with the
// stand-ins of test/scvisWorker.test.js (copied here), which says:
//   - globalThis.tf is the npm package. In the browser the worker imports
//     TensorFlow.js from the CDN, which Node cannot do.
//   - every run asks for backend 'cpu' (there is no WebGL in Node).

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import {
  LATENT_DIM, useTensorFlow, splitHoldOut, createModel, disposeModel, encode, trainStep, embedAll,
  tsneLossOnBatch, batchP, scaleInput,
} from '../src/scvis.js';
import { mulberry32, randn, symmetrize, computeP } from '../src/tsne.js';
import * as nd from '../src/tsneND.js';
import { scoreEmbedding } from '../src/metrics.js';

// Without the dev dependency there is nothing to test with: skip, and say why.
const tf = await import('@tensorflow/tfjs').catch(() => null);
const NEEDS_TF = tf ? {} : { skip: '@tensorflow/tfjs is not installed: run npm install' };
if (tf) {
  await tf.setBackend('cpu');
  await tf.ready();
  useTensorFlow(tf);
  globalThis.tf = tf;         // what the worker's tensorFlow() looks for before the CDN
}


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

await import('../src/scvisWorker.js');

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

// 120 cells in 6-D, three well-separated groups, in the layout of pca50.bin.
const N = 120, D = 6;
const flat = new Float32Array(N * D);
{
  const rng = mulberry32(3);
  for (let i = 0; i < N; i++) {
    for (let k = 0; k < D; k++) flat[i * D + k] = (k < 2 ? 8 * (i % 3) : 0) + randn(rng);
  }
}
const X = Array.from({ length: N }, (_, i) => Float64Array.from(flat.subarray(i * D, (i + 1) * D)));
const sendData = () => send({ type: 'data', n: N, d: D, values: flat });

// Small and quick: minibatches of 40 cells (3 steps per epoch), 4 epochs.
const startMsg = (runId, overrides = {}) => ({
  type: 'start', runId, epochs: 4, batchSize: 40, perplexity: 5, tsneWeight: 6, seed: 7, backend: 'cpu', ...overrides,
});
const FOREVER = 1e9;   // an epoch count no test waits for



// The model on its own (no worker), on 3 blobs.
function blobs(N, D, seed) {
  const rng = mulberry32(seed);
  return Array.from({ length: N }, (_, i) => Float64Array.from({ length: D }, (_, c) => (c === i % 3 ? 6 : 0) + randn(rng)));
}
const flatten = (rows) => scaleInput(Float32Array.from(rows.flatMap((row) => Array.from(row)))).scaled;
const noise = (count, rng) => Float32Array.from({ length: count }, () => randn(rng));

test('latentDim 2 (or left out) builds the very same model; anything but 2 or 3 is refused', NEEDS_TF, () => {
  assert.equal(LATENT_DIM, 2);
  const a = createModel({ inputDim: 8, seed: 3 });
  const b = createModel({ inputDim: 8, seed: 3, latentDim: 2 });
  assert.equal(a.latentDim, 2);
  assert.deepEqual(a.variables.map((v) => Array.from(v.dataSync())), b.variables.map((v) => Array.from(v.dataSync())));
  disposeModel(a); disposeModel(b);
  for (const bad of [1, 4, '3']) assert.throws(() => createModel({ inputDim: 8, seed: 3, latentDim: bad }), /latent dimension must be 2 or 3/);
});

test('latentDim 3: three means and variances per cell, a picture of 3N numbers, the loss falling, nothing leaked', { ...NEEDS_TF, timeout: 120000 }, () => {
  const N = 96, D = 8;
  const X = flatten(blobs(N, D, 5));
  const before = tf.memory().numTensors;
  const model = createModel({ inputDim: D, seed: 4, latentDim: 3 });
  const shapes = tf.tidy(() => { const { zMean, zLogVar } = encode(model, tf.tensor2d(X, [N, D])); return [zMean.shape, zLogVar.shape]; });
  assert.deepEqual(shapes, [[N, 3], [N, 3]]);
  const rng = mulberry32(6);
  const losses = [];
  trainStep(model, { x: X, noise: noise(3 * N, rng), P: null }, { tsneWeight: 0, klWeight: 0.1 });   // Adam's accumulators appear on the first step
  const afterFirst = tf.memory().numTensors;
  for (let step = 0; step < 150; step++) losses.push(trainStep(model, { x: X, noise: noise(3 * N, rng), P: null }, { tsneWeight: 0, klWeight: 0.1 }).loss);
  assert.equal(tf.memory().numTensors, afterFirst, 'numTensors grew during training');
  const mean = (values) => values.reduce((s, v) => s + v, 0) / values.length;
  assert.ok(mean(losses.slice(-20)) < mean(losses.slice(0, 20)) - 1, `loss ${mean(losses.slice(0, 20))} -> ${mean(losses.slice(-20))}`);
  const positions = embedAll(model, X, 40);
  assert.equal(positions.length, 3 * N);
  assert.ok(positions.every(Number.isFinite));
  assert.equal(tf.memory().numTensors, afterFirst, 'embedAll left tensors behind');
  disposeModel(model);
  assert.equal(tf.memory().numTensors, before);
});

test('the t-SNE term on 3 latent columns is the KL of 3D t-SNE (src/tsneND.js) on the same points', NEEDS_TF, () => {
  const rows = blobs(20, 5, 7);
  const P = symmetrize(computeP(rows, 5));
  const Z = Float64Array.from({ length: 60 }, (_, k) => Math.sin(k));
  const { num, Z: sum } = nd.computeQ(Z, 3);
  const expected = nd.klDivergence(P, num, sum);
  const got = tf.tidy(() => tsneLossOnBatch(tf.tensor2d(Float32Array.from(P.flatMap((row) => Array.from(row))), [20, 20]), tf.tensor2d(Float32Array.from(Z), [20, 3])).dataSync()[0]);
  assert.ok(Math.abs(got - expected) < 1e-4 * Math.max(1, expected), `${got} vs ${expected}`);
  // batchP is the same whatever the latent size: it is computed on the data.
  assert.equal(batchP(rows, 5).length, 400);
});

test('the worker with dims 3: frames of 3N marked dims 3, and the score taken in 3D', { ...NEEDS_TF, timeout: 120000 }, async () => {
  cursor = inbox.length;
  sendData();
  send(startMsg(1, { dims: 3 }));
  const seen = await readUntil(isPhase('done'));
  const frames = seen.filter((m) => m.type === 'frame');
  assert.deepEqual(frames.map((f) => f.iter), [0, 1, 2, 3, 4]);
  for (const f of frames) {
    assert.equal(f.dims, 3);
    assert.equal(f.positions.length, 3 * N);
    assert.ok(f.positions.every(Number.isFinite));
  }
  const metrics = seen.find((m) => m.type === 'metrics');
  assert.equal(metrics.trustworthiness, scoreEmbedding(X, Float64Array.from(frames.at(-1).positions), 10, 3).trustworthiness);
});

test('the worker with dims 3 and holdOut: "Map new cells" hides, then rings, the held-out cells', { ...NEEDS_TF, timeout: 120000 }, async () => {
  cursor = inbox.length;
  send(startMsg(2, { dims: 3, holdOut: true }));
  const seen = await readUntil(isPhase('done'));
  const styles = seen.filter((m) => m.type === 'styles').map((m) => m.styles);
  const { held } = splitHoldOut(N, 0.1, 7);
  assert.equal(styles.length, 2);
  for (const cell of held) {
    assert.equal(styles[0][cell], 2, 'hidden while training');
    assert.equal(styles[1][cell], 1, 'a ring once mapped');
  }
  assert.ok(seen.filter((m) => m.type === 'frame').every((f) => f.dims === 3));
});

test('the worker: dims left out posts dims 2; dims 4 is an error message', { ...NEEDS_TF, timeout: 120000 }, async () => {
  cursor = inbox.length;
  send(startMsg(3, { epochs: 1 }));
  const seen = await readUntil(isPhase('done'));
  assert.ok(seen.filter((m) => m.type === 'frame').every((f) => f.dims === 2 && f.positions.length === 2 * N));
  cursor = inbox.length;
  send(startMsg(4, { dims: 4 }));
  let error = null;
  try { await readUntil(isPhase('done')); } catch (e) { error = e; }
  assert.match(error && error.message, /dims must be 2 or 3/);
});
