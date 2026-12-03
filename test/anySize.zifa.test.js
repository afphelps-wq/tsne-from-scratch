// The ZIFA worker (src/zifaWorker.js) on data of other sizes than PBMC3k: 30
// cells with counts of 40 genes (fewer than the 500 it normally takes), and
// 5,000 cells with 500 genes (timed, not asserted). The options are the ones
// src/main.js would send.
//
// updateLambda in src/zifa.js is a function for the author to write. While
// it is a stub lambda stays at its starting value and the worker says so;
// these tests pass either way.

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { findAlgorithm } from '../src/algorithms.js';
import { installWorkerHarness, blobs, sparseCounts, defaultOptions, summarize, phaseSeconds } from '../testing/workerHarness.js';

const worker = installWorkerHarness();
await import('../src/zifaWorker.js');
after(() => worker.close());

const entry = findAlgorithm('zifa');

// The 'data' message for n cells: the PCA columns (for scoring) and the counts.
function dataFor(n, d, genes) {
  const { values, labels } = blobs(n, d);
  const { counts, genes: geneInfo } = sparseCounts(n, genes, labels);
  return { message: { type: 'data', n, d, values, counts2000: counts, genes2000: geneInfo }, shape: { n, d, genes, nnz: counts.nnz } };
}

test('30 cells with 40 genes: ZIFA takes the 40 there are, and the run finishes with scores', { timeout: 120000 }, async () => {
  const { message, shape } = dataFor(30, 5, 40);
  const options = defaultOptions(entry, shape);
  assert.equal(options.genes, 40, 'not the usual 500: the data has 40');
  assert.equal(options.dims, 2, 'K: the View choice, 2D by default');
  worker.send(message);
  worker.send({ type: 'start', runId: 1, ...options });
  const run = summarize(await worker.runToEnd(1));
  assert.equal(run.error, null, run.error && run.error.message);
  assert.deepEqual(run.phases, ['loading counts', 'normalizing', 'initializing', 'EM', 'scoring', 'done']);

  const last = run.frames[run.frames.length - 1];
  assert.ok(last.iter >= 1 && last.iter <= options.maxIter);
  assert.ok(last.positions instanceof Float32Array);
  assert.equal(last.positions.length, 2 * 30);
  assert.ok(last.positions.every(Number.isFinite));
  // EM never makes the fit worse.
  for (let i = 1; i < run.frames.length; i++) assert.ok(run.frames[i].logLikelihood >= run.frames[i - 1].logLikelihood - 1e-6, `iteration ${i}`);
  assert.equal(run.metrics.k, 10);
  assert.ok(run.metrics.trustworthiness > 0.5, `trustworthiness ${run.metrics.trustworthiness}`);
  assert.equal(run.preservation.values.length, 30);
});

test('asked for the usual 500 genes on that data, the worker refuses: the limit is needed', { timeout: 60000 }, async () => {
  worker.send({ type: 'start', runId: 2, ...entry.settings, maxIter: 10 });
  const run = summarize(await worker.runToEnd(2));
  assert.match(run.error.message, /genes must be an integer from 3 to 40, got 500/);
});

test('timing: 5,000 cells x 500 genes, 10 EM iterations', { timeout: 900000 }, async () => {
  const { message, shape } = dataFor(5000, 50, 500);
  const options = { ...defaultOptions(entry, shape), maxIter: 10 };
  assert.equal(options.genes, 500);
  worker.send(message);
  worker.send({ type: 'start', runId: 3, ...options });
  const messages = await worker.runToEnd(3);
  const run = summarize(messages);
  assert.equal(run.error, null, run.error && run.error.message);
  const frames = run.frames;
  const perIteration = frames.length > 1 ? (worker.timeOf(frames[frames.length - 1]) - worker.timeOf(frames[0])) / (frames.length - 1) : 0;
  console.log(`ZIFA worker, 5,000 cells x 500 genes (${shape.nnz.toLocaleString('en-US')} counts above 0): ${phaseSeconds(messages, worker.timeOf)}; ${perIteration.toFixed(0)} ms per EM iteration (${frames.length - 1} run, at most 100 in a full run)`);
});
