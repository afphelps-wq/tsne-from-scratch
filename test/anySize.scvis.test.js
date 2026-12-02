// The scvis worker (src/scvisWorker.js) on data of other sizes than PBMC3k:
// 30 cells in 5 columns (so the networks' input is 5 wide, not 50, and the
// minibatch is the whole data), with and without cells held out, and 5,000
// cells in 50 columns (timed, not asserted). The options are the ones
// src/main.js would send, with the CPU backend (there is no WebGL in Node).
//
// tsneLossOnBatch in src/scvis.js is a function for the author to write.
// While it is a stub the worker trains without the t-SNE term and says so;
// these tests pass either way.

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { findAlgorithm } from '../src/algorithms.js';
import { useTensorFlow, isTsneLossWritten } from '../src/scvis.js';
import { sliderLimit } from '../src/limits.js';
import { installWorkerHarness, blobs, defaultOptions, summarize, phaseSeconds } from '../testing/workerHarness.js';

// Without the dev dependency there is nothing to test with: skip, and say why.
const tf = await import('@tensorflow/tfjs').catch(() => null);
const NEEDS_TF = tf ? {} : { skip: '@tensorflow/tfjs is not installed: run npm install' };
if (tf) {
  await tf.setBackend('cpu');
  await tf.ready();
  useTensorFlow(tf);
  globalThis.tf = tf;         // what the worker looks for before it tries the CDN
}
const TERM_WRITTEN = tf ? isTsneLossWritten() : false;

const worker = installWorkerHarness();
await import('../src/scvisWorker.js');
after(() => worker.close());

const entry = findAlgorithm('scvis');
const TINY = { n: 30, d: 5, genes: 0, nnz: 0 };
const optionsFor = (shape, changes = {}) => ({ ...defaultOptions(entry, shape), backend: 'cpu', ...changes });

test('30 cells x 5 columns: the minibatch and the perplexity are cut to the data, and the run finishes with scores', { ...NEEDS_TF, timeout: 300000 }, async () => {
  const { values } = blobs(TINY.n, TINY.d);
  const options = optionsFor(TINY, { epochs: 40 });
  assert.equal(options.batchSize, 30, 'a minibatch cannot hold more cells than there are');
  assert.equal(options.perplexity, 8, 'the slider stops at floor((27 - 1) / 3)');
  worker.send({ type: 'data', n: TINY.n, d: TINY.d, values });
  worker.send({ type: 'start', runId: 1, ...options });
  const run = summarize(await worker.runToEnd(1));
  assert.equal(run.error, null, run.error && run.error.message);
  assert.deepEqual(run.phases, ['building', 'training', 'scoring', 'done']);

  const last = run.frames[run.frames.length - 1];
  assert.equal(last.iter, 40);
  assert.ok(last.positions instanceof Float32Array);
  assert.equal(last.positions.length, 2 * TINY.n, 'a position for every cell: the networks took 5 numbers per cell');
  assert.ok(last.positions.every(Number.isFinite));
  assert.ok(Number.isFinite(last.elbo));
  assert.equal(run.metrics.k, 10);
  assert.ok(run.metrics.trustworthiness > 0.5, `trustworthiness ${run.metrics.trustworthiness}`);
  assert.equal(run.preservation.values.length, TINY.n);
  // Whether the t-SNE term took part is said in a note either way.
  assert.equal(run.notes.some((note) => /t-SNE term off/.test(note)), !TERM_WRITTEN);
});

test('with cells held out, 27 train: the perplexity limit still holds', { ...NEEDS_TF, timeout: 300000 }, async () => {
  worker.send({ type: 'start', runId: 2, ...optionsFor(TINY, { epochs: 10, holdOut: true }) });
  const run = summarize(await worker.runToEnd(2));
  assert.equal(run.error, null, run.error && run.error.message);
  assert.equal(run.last.phase, 'done');
  assert.equal(run.frames[run.frames.length - 1].positions.length, 2 * TINY.n, 'the held-out cells are placed too');
});

test('one step past the perplexity limit is refused once the t-SNE term is in use', { ...NEEDS_TF, timeout: 300000 }, async () => {
  const limit = sliderLimit(entry.sliders.find((slider) => slider.id === 'perplexity'), TINY).max;
  worker.send({ type: 'start', runId: 3, ...optionsFor(TINY, { epochs: 5, holdOut: true, perplexity: limit + 1 }) });
  const run = summarize(await worker.runToEnd(3));
  if (TERM_WRITTEN) {
    assert.match(run.error.message, /perplexity must be between 1 and a third of the minibatch \(9\.0\), got 9/);
  } else {
    assert.equal(run.error, null, 'without the t-SNE term the perplexity is not used, so nothing is refused');
  }
});

test('2 columns of input work as well as 50', { ...NEEDS_TF, timeout: 300000 }, async () => {
  const shape = { n: 60, d: 2, genes: 0, nnz: 0 };
  const { values } = blobs(shape.n, shape.d, 2);
  worker.send({ type: 'data', n: shape.n, d: shape.d, values });
  worker.send({ type: 'start', runId: 4, ...optionsFor(shape, { epochs: 10 }) });
  const run = summarize(await worker.runToEnd(4));
  assert.equal(run.error, null, run.error && run.error.message);
  assert.equal(run.frames[run.frames.length - 1].positions.length, 2 * shape.n);
});

test('timing: 5,000 cells x 50 columns, 2 epochs', { ...NEEDS_TF, timeout: 900000 }, async () => {
  const shape = { n: 5000, d: 50, genes: 0, nnz: 0 };
  const { values } = blobs(shape.n, shape.d, 8, 5);
  const options = optionsFor(shape, { epochs: 2 });
  assert.equal(options.batchSize, 512);
  assert.equal(options.perplexity, 10);
  worker.send({ type: 'data', n: shape.n, d: shape.d, values });
  worker.send({ type: 'start', runId: 5, ...options });
  const messages = await worker.runToEnd(5);
  const run = summarize(messages);
  assert.equal(run.error, null, run.error && run.error.message);
  assert.equal(run.frames[run.frames.length - 1].iter, 2);
  console.log(`scvis worker, 5,000 x 50, CPU backend, ${TERM_WRITTEN ? 'with' : 'without'} the t-SNE term: ${phaseSeconds(messages, worker.timeOf)} (2 of the usual 150 epochs)`);
});
