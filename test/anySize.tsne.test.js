// The t-SNE worker (src/worker.js) on data of other sizes than PBMC3k: 30
// cells in 5 columns, where the perplexity slider has to stop early, and
// 5,000 cells in 50 columns, the largest the page keeps (timed, not asserted).
// The options are the ones src/main.js would send: the registry's defaults,
// cut down by src/limits.js.

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { findAlgorithm } from '../src/algorithms.js';
import { sliderLimit } from '../src/limits.js';
import { installWorkerHarness, blobs, defaultOptions, summarize, phaseSeconds } from '../testing/workerHarness.js';

const worker = installWorkerHarness();
await import('../src/worker.js');
after(() => worker.close());

const entry = findAlgorithm('t-sne');
const TINY = { n: 30, d: 5, genes: 0, nnz: 0 };

test('30 cells x 5 columns: the default options, cut to the data, give a full run with scores', { timeout: 60000 }, async () => {
  const { values } = blobs(TINY.n, TINY.d);
  const options = defaultOptions(entry, TINY);
  assert.equal(options.perplexity, 9, 'the slider stops at floor(29 / 3)');
  worker.send({ type: 'data', n: TINY.n, d: TINY.d, values });
  worker.send({ type: 'start', runId: 1, ...options });
  const run = summarize(await worker.runToEnd(1));
  assert.equal(run.error, null);
  assert.deepEqual(run.phases, ['neighbors', 'optimizing', 'scoring', 'done']);

  // Frames 0 .. 1000, each one position pair per cell.
  assert.equal(run.frames.length, 1001);
  const last = run.frames[run.frames.length - 1];
  assert.equal(last.iter, options.iterations);
  assert.ok(last.positions instanceof Float32Array);
  assert.equal(last.positions.length, 2 * TINY.n);
  assert.ok(last.positions.every(Number.isFinite));
  assert.ok(Number.isFinite(last.kl) && last.kl >= 0);

  // Scores at k = 10: three well-separated groups of 10 are easy.
  assert.equal(run.metrics.k, 10);
  assert.ok(run.metrics.trustworthiness > 0.9, `trustworthiness ${run.metrics.trustworthiness}`);
  assert.equal(run.preservation.k, 10);
  assert.equal(run.preservation.values.length, TINY.n);
});

test('one step past the limit is refused by the worker: the limit is not too cautious', { timeout: 60000 }, async () => {
  const limit = sliderLimit(entry.sliders.find((slider) => slider.id === 'perplexity'), TINY).max;
  worker.send({ type: 'start', runId: 2, ...defaultOptions(entry, TINY), perplexity: limit + 1 });
  const run = summarize(await worker.runToEnd(2));
  assert.match(run.error.message, /perplexity must be between 1 and N\/3 \(10\.0\), got 10/);
});

test('2 columns are enough, also to start from PCA', { timeout: 60000 }, async () => {
  const shape = { n: 40, d: 2, genes: 0, nnz: 0 };
  const { values } = blobs(shape.n, shape.d, 2);
  worker.send({ type: 'data', n: shape.n, d: shape.d, values });
  worker.send({ type: 'start', runId: 3, ...defaultOptions(entry, shape), init: 'pca', iterations: 300 });
  const run = summarize(await worker.runToEnd(3));
  assert.equal(run.error, null);
  assert.deepEqual(run.phases, ['neighbors', 'initial', 'optimizing', 'scoring', 'done']);
  assert.equal(run.frames[run.frames.length - 1].iter, 300);
  assert.ok(run.metrics.trustworthiness > 0.8);
});

test('20 cells: scored with k = 9, the most the formula allows', { timeout: 60000 }, async () => {
  const shape = { n: 20, d: 4, genes: 0, nnz: 0 };
  const { values } = blobs(shape.n, shape.d, 2);
  worker.send({ type: 'data', n: shape.n, d: shape.d, values });
  worker.send({ type: 'start', runId: 4, ...defaultOptions(entry, shape), iterations: 200 });
  const run = summarize(await worker.runToEnd(4));
  assert.equal(run.error, null);
  assert.equal(run.metrics.k, 9);
  assert.equal(run.preservation.k, 9);
});

test('timing: 5,000 cells x 50 columns, 20 iterations', { timeout: 900000 }, async () => {
  const shape = { n: 5000, d: 50, genes: 0, nnz: 0 };
  const { values } = blobs(shape.n, shape.d, 8, 5);
  const options = { ...defaultOptions(entry, shape), iterations: 20 };
  assert.equal(options.perplexity, 30, 'no limit applies at this size');
  worker.send({ type: 'data', n: shape.n, d: shape.d, values });
  worker.send({ type: 'start', runId: 5, ...options });
  const messages = await worker.runToEnd(5);
  const run = summarize(messages);
  assert.equal(run.error, null);
  assert.equal(run.frames[run.frames.length - 1].iter, 20);
  assert.equal(run.metrics.k, 10);
  const first = worker.timeOf(run.frames[0]), last = worker.timeOf(run.frames[run.frames.length - 1]);
  console.log(`t-SNE worker, 5,000 x 50: ${phaseSeconds(messages, worker.timeOf)}; ${((last - first) / 20).toFixed(0)} ms per iteration (a full run is 1,000)`);
});
