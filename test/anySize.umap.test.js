// The UMAP worker (src/umapWorker.js) on data of other sizes than PBMC3k: 30
// cells in 5 columns, data in two far-apart pieces (the case its spectral
// start may not settle on), and 5,000 cells in 50 columns (timed, not
// asserted). The options are the ones src/main.js would send.
//
// smoothKnnDist in src/umap.js is a function for the author to write. While
// it is a stub the worker cannot build its graph, so the runs below are
// marked todo; the one test that runs either way checks what the page is told.

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { findAlgorithm } from '../src/algorithms.js';
import { smoothKnnDist } from '../src/umap.js';
import { installWorkerHarness, blobs, defaultOptions, summarize, phaseSeconds } from '../testing/workerHarness.js';

const STUBBED = (() => {
  try { smoothKnnDist(new Float64Array([0, 1, 0, 1]), 2); return false; } catch (error) { return error.message === 'TODO: implement'; }
})();
const TODO = { todo: STUBBED ? 'smoothKnnDist is still a stub in src/umap.js' : false };

const worker = installWorkerHarness();
await import('../src/umapWorker.js');
after(() => worker.close());

const entry = findAlgorithm('umap');
const TINY = { n: 30, d: 5, genes: 0, nnz: 0 };
// Read a run to its end; a todo test must fail, not hang, when the worker reports an error.
async function finished(runId) {
  const run = summarize(await worker.runToEnd(runId));
  if (run.error) throw new Error(`the worker reported: ${run.error.message}`);
  return run;
}

test('30 cells: the worker is sent options it accepts, and says so if it cannot run', { timeout: 60000 }, async () => {
  const { values } = blobs(TINY.n, TINY.d);
  const options = defaultOptions(entry, TINY);
  assert.equal(options.nNeighbors, 15, 'the default fits under the limit of 29');
  worker.send({ type: 'data', n: TINY.n, d: TINY.d, values });
  worker.send({ type: 'start', runId: 1, ...options });
  const run = summarize(await worker.runToEnd(1));
  if (STUBBED) {
    assert.match(run.error.message, /^smoothKnnDist is not implemented yet/, 'the only complaint is the missing function, not the options');
  } else {
    assert.equal(run.error, null);
    assert.equal(run.last.phase, 'done');
  }
});

test('30 cells x 5 columns: a full run with scores, also at the most neighbors the data allows', { ...TODO, timeout: 120000 }, async () => {
  const { values } = blobs(TINY.n, TINY.d);
  worker.send({ type: 'data', n: TINY.n, d: TINY.d, values });
  for (const [runId, nNeighbors] of [[2, 15], [3, 29]]) {
    worker.send({ type: 'start', runId, ...defaultOptions(entry, TINY), nNeighbors });
    const run = await finished(runId);
    assert.deepEqual(run.phases.filter((phase) => phase !== 'neighbors'), ['graph', 'init', 'optimizing', 'scoring', 'done'], `n_neighbors ${nNeighbors}`);
    const last = run.frames[run.frames.length - 1];
    assert.equal(last.iter, 500);
    assert.equal(last.positions.length, 2 * TINY.n);
    assert.ok(last.positions.every(Number.isFinite));
    assert.equal(run.metrics.k, 10);
    assert.ok(run.metrics.trustworthiness > 0.8, `n_neighbors ${nNeighbors}: trustworthiness ${run.metrics.trustworthiness}`);
  }
});

test('data in two separate pieces still gets a picture, from the spectral start or from PCA', { ...TODO, timeout: 120000 }, async () => {
  // Two groups 1,000 units apart with 5 neighbors each: the neighbor graph has
  // no edge between them.
  const n = 30, d = 3;
  const values = new Float32Array(n * d);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) values[i * d + j] = (i < 15 ? 0 : 1000) + Math.sin(i * 7 + j * 3);
  worker.send({ type: 'data', n, d, values });
  worker.send({ type: 'start', runId: 4, ...defaultOptions(entry, { n, d, genes: 0, nnz: 0 }), nNeighbors: 5 });
  const run = await finished(4);
  assert.equal(run.last.phase, 'done');
  assert.ok(run.frames[run.frames.length - 1].positions.every(Number.isFinite));
  // If the spectral start gave up, the worker says where the layout started instead.
  for (const note of run.notes) assert.match(note, /spectral start did not converge.*first two principal components/);
  console.log(`UMAP on two separate pieces: ${run.notes.length > 0 ? 'started from PCA (the spectral start did not converge)' : 'the spectral start converged'}; trustworthiness ${run.metrics.trustworthiness.toFixed(3)}`);
});

test('timing: 5,000 cells x 50 columns, 30 epochs', { ...TODO, timeout: 900000 }, async () => {
  const shape = { n: 5000, d: 50, genes: 0, nnz: 0 };
  const { values } = blobs(shape.n, shape.d, 8, 5);
  worker.send({ type: 'data', n: shape.n, d: shape.d, values });
  worker.send({ type: 'start', runId: 5, ...defaultOptions(entry, shape), nEpochs: 30 });
  const messages = await worker.runToEnd(5);
  const run = summarize(messages);
  if (run.error) throw new Error(`the worker reported: ${run.error.message}`);
  assert.equal(run.frames[run.frames.length - 1].iter, 30);
  console.log(`UMAP worker, 5,000 x 50: ${phaseSeconds(messages, worker.timeOf)} (30 of the usual 500 epochs)`);
});
