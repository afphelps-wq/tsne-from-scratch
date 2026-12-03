// src/limits.js: what a dataset's size allows. Slider limits, limited
// settings, the scores' neighborhood size, and the memory guard, each for the
// built-in data (where nothing may change) and for small and large uploads.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ALGORITHMS, findAlgorithm } from '../src/algorithms.js';
import {
  datasetShape, scoringK, sliderLimit, limitSettings,
  MEMORY_BUDGET, memoryBudget, estimateMemory, memoryProblem, largestFit, fitsAlongside,
} from '../src/limits.js';
import { defaultOptions } from '../testing/workerHarness.js';

const MB = 1024 * 1024;
const PBMC3K = { n: 2638, d: 50, genes: 2000, nnz: 502846 };
const TINY = { n: 30, d: 5, genes: 40, nnz: 300 };
const LARGE = { n: 5000, d: 50, genes: 2000, nnz: 1500000 };
const slider = (tabId, id) => findAlgorithm(tabId).sliders.find((entry) => entry.id === id);

test('datasetShape reads the four numbers the limits depend on', () => {
  const base = { n: 300, d: 20, counts: null };
  assert.deepEqual(datasetShape(base), { n: 300, d: 20, genes: 0, nnz: 0 });
  assert.deepEqual(datasetShape({ ...base, counts: { nCols: 1500, nnz: 90000 } }), { n: 300, d: 20, genes: 1500, nnz: 90000 });
});

test('scoringK: 10 neighbors, fewer only for data of under 22 cells', () => {
  assert.equal(scoringK(2638), 10);
  assert.equal(scoringK(5000), 10);
  assert.equal(scoringK(30), 10);
  assert.equal(scoringK(22), 10);
  assert.equal(scoringK(21), 9);
  assert.equal(scoringK(20), 9);
  assert.equal(scoringK(8), 3);
  assert.equal(scoringK(3), 0, 'too few cells for any neighborhood');
  assert.equal(scoringK(100, 5), 5, 'never more than asked for');
  // The rule the trustworthiness formula needs: k < n / 2.
  for (let n = 4; n < 60; n++) assert.ok(scoringK(n) < n / 2 && scoringK(n) >= 1, `n = ${n}`);
});

test('with PBMC3k no slider is cut short and no setting is changed', () => {
  for (const entry of ALGORITHMS) {
    for (const control of entry.sliders) {
      assert.deepEqual(sliderLimit(control, PBMC3K), { max: control.max, clamped: false, text: '' }, `${entry.id}, ${control.id}`);
    }
    assert.deepEqual(limitSettings(entry, PBMC3K), entry.settings, `${entry.id}: settings`);
    assert.deepEqual(Object.keys(limitSettings(entry, PBMC3K)), Object.keys(entry.settings), `${entry.id}: same settings in the same order`);
  }
});

test('t-SNE perplexity stops at floor((n - 1) / 3), and says so', () => {
  const perplexity = slider('t-sne', 'perplexity');
  assert.deepEqual(sliderLimit(perplexity, TINY), { max: 9, clamped: true, text: 'max 9 for 30 cells' });
  assert.deepEqual(sliderLimit(perplexity, { ...TINY, n: 100 }), { max: 33, clamped: true, text: 'max 33 for 100 cells' });
  assert.equal(sliderLimit(perplexity, { ...TINY, n: 151 }).max, 50);
  assert.equal(sliderLimit(perplexity, { ...TINY, n: 151 }).clamped, false, '150 / 3 = 50: the whole slider');
  assert.equal(sliderLimit(perplexity, { ...TINY, n: 150 }).max, 49);
  // Always strictly below n / 3, which is what worker.js checks.
  for (const n of [30, 31, 32, 33, 46, 100, 150]) assert.ok(sliderLimit(perplexity, { ...TINY, n }).max < n / 3, `n = ${n}`);
  // Never below the slider's own minimum.
  assert.equal(sliderLimit(perplexity, { ...TINY, n: 10 }).max, perplexity.min);
});

test('UMAP neighbors stop at n - 1', () => {
  const neighbors = slider('umap', 'nNeighbors');
  assert.deepEqual(sliderLimit(neighbors, TINY), { max: 29, clamped: true, text: 'max 29 for 30 cells' });
  assert.equal(sliderLimit(neighbors, { ...TINY, n: 51 }).clamped, false);
  assert.equal(sliderLimit(neighbors, { ...TINY, n: 50 }).max, 49);
});

test('scvis: the minibatch is at most the cells there are, and perplexity a third of what trains', () => {
  const scvis = findAlgorithm('scvis');
  assert.equal(limitSettings(scvis, TINY).batchSize, 30);
  assert.equal(limitSettings(scvis, { ...TINY, n: 400 }).batchSize, 400);
  assert.equal(limitSettings(scvis, LARGE).batchSize, 512);
  // 30 cells: "Map new cells" may set 3 aside, 27 train, and (27 - 1) / 3 = 8.67.
  const perplexity = slider('scvis', 'perplexity');
  assert.deepEqual(sliderLimit(perplexity, TINY), { max: 8, clamped: true, text: 'max 8 for 30 cells' });
  assert.equal(sliderLimit(perplexity, { ...TINY, n: 300 }).max, 50, '270 train, 269 / 3 = 89: the whole slider');
  // The limit holds with and without cells held out: perplexity < batch / 3 either way.
  for (const n of [30, 40, 60, 100, 150, 170]) {
    const max = sliderLimit(perplexity, { ...TINY, n }).max;
    const smallestBatch = Math.min(512, n - Math.round(0.1 * n));
    assert.ok(max < smallestBatch / 3, `n = ${n}: ${max} against a batch of ${smallestBatch}`);
  }
});

test('ZIFA uses at most the genes the data has', () => {
  const zifa = findAlgorithm('zifa');
  assert.equal(limitSettings(zifa, TINY).genes, 40);
  assert.equal(limitSettings(zifa, { ...TINY, genes: 499 }).genes, 499);
  assert.equal(limitSettings(zifa, LARGE).genes, 500);
  // K is the View choice (dims), 2 unless 3D is chosen: the latent space is the picture.
  assert.equal(defaultOptions(zifa, TINY).dims, 2, 'K stays 2 by default: the latent space is the picture');
});

test('sliderLimit lands on a step and leaves sliders without a limit alone', () => {
  assert.deepEqual(sliderLimit({ min: 10, max: 500, step: 5, limit: () => 123 }, TINY), { max: 120, clamped: true, text: 'max 120 for 30 cells' });
  assert.equal(sliderLimit({ min: 0, max: 0.99, step: 0.01, limit: () => 0.5 }, TINY).max, 0.5);
  assert.equal(sliderLimit({ min: 1, max: 30, step: 0.5, limit: () => 7.4 }, TINY).max, 7);
  assert.deepEqual(sliderLimit({ min: 5, max: 50, step: 1 }, TINY), { max: 50, clamped: false, text: '' });
  assert.equal(sliderLimit({ min: 5, max: 50, step: 1, limit: ({ n }) => n }, { n: 12345, d: 2, genes: 0, nnz: 0 }).text, '');
  assert.equal(sliderLimit({ min: 5, max: 5000, step: 1, limit: () => 1200 }, { n: 3601, d: 2, genes: 0, nnz: 0 }).text, 'max 1,200 for 3,601 cells');
});

test('the options a tab starts with on tiny data are ones its worker accepts', () => {
  const tsne = defaultOptions(findAlgorithm('t-sne'), TINY);
  assert.equal(tsne.perplexity, 9, 'the default 30, cut to the limit');
  assert.equal('learningRate' in tsne, false, '"Auto" is ticked: left to the algorithm');
  assert.equal(defaultOptions(findAlgorithm('umap'), TINY).nNeighbors, 15, 'the default fits: 15 < 29');
  const scvis = defaultOptions(findAlgorithm('scvis'), TINY);
  assert.deepEqual([scvis.batchSize, scvis.perplexity], [30, 8]);
  assert.equal(defaultOptions(findAlgorithm('zifa'), TINY).genes, 40);
  // With PBMC3k: what the page has always sent, plus dims: 2 (the View
  // choice), which is the worker's own default: the same run.
  assert.deepEqual(defaultOptions(findAlgorithm('t-sne'), PBMC3K), { iterations: 1000, seed: 42, perplexity: 30, lateExaggeration: 1, init: 'random', dims: 2 });
});

test('the memory budget is 600 MB, or 300 MB on a device with 4 GB or less', () => {
  assert.deepEqual(MEMORY_BUDGET, { standard: 600 * MB, lowMemory: 300 * MB, lowMemoryGB: 4 });
  assert.equal(memoryBudget(8), 600 * MB);
  assert.equal(memoryBudget(4), 300 * MB);
  assert.equal(memoryBudget(2), 300 * MB);
  assert.equal(memoryBudget(undefined), 600 * MB, 'a browser that does not report its memory');
});

test('largestFit: the most cells whose runs fit a budget', () => {
  assert.equal(largestFit(MEMORY_BUDGET.standard), 6200);
  assert.equal(largestFit(MEMORY_BUDGET.lowMemory), 4400);
  // It does fit, and the next hundred does not.
  const tsne = findAlgorithm('t-sne');
  for (const budget of [MEMORY_BUDGET.standard, MEMORY_BUDGET.lowMemory]) {
    const n = largestFit(budget);
    assert.equal(memoryProblem(tsne, { n, d: 50, genes: 0, nnz: 0 }, {}, budget), null);
    assert.notEqual(memoryProblem(tsne, { n: n + 100, d: 50, genes: 0, nnz: 0 }, {}, budget), null);
  }
});

test('estimateMemory: the data, plus the larger of the algorithm and the scoring', () => {
  // t-SNE at 2,638 cells: two n x n tables of doubles, and the data.
  const tsne = estimateMemory(findAlgorithm('t-sne'), PBMC3K, {});
  assert.equal(tsne.bytes, 2 * 2638 * 2638 * 8 + 2638 * 50 * 8);
  assert.ok(Math.abs(tsne.bytes / MB - 107) < 1, `about 107 MB, got ${(tsne.bytes / MB).toFixed(1)}`);
  // For the others the scoring's two tables are the largest part, so every tab needs about the same.
  for (const entry of ALGORITHMS) {
    const estimate = estimateMemory(entry, PBMC3K, defaultOptions(entry, PBMC3K));
    assert.equal(estimate.bytes, tsne.bytes, `${entry.id}`);
    assert.ok(estimate.what.length > 0);
  }
  assert.match(estimateMemory(findAlgorithm('umap'), PBMC3K, { nNeighbors: 15 }).what, /^the two 2,638 x 2,638 tables of distances that score the picture$/);
  assert.match(estimateMemory(findAlgorithm('t-sne'), PBMC3K, {}).what, /2,638 x 2,638/);
  // An entry without a `memory` function is charged for the scoring alone.
  assert.equal(estimateMemory({ label: 'X' }, TINY).bytes, 2 * 30 * 30 * 8 + 30 * 5 * 8);
  // An algorithm that needs more than the scoring is charged for itself.
  const hungry = { label: 'Hungry', memory: ({ n }) => ({ bytes: 100 * n * n, what: 'a very large table' }) };
  assert.deepEqual(estimateMemory(hungry, TINY), { bytes: 100 * 900 + 30 * 5 * 8, what: 'a very large table' });
});

test('every run fits at the sizes the page allows: PBMC3k always, 5,000 cells with the standard budget', () => {
  for (const entry of ALGORITHMS) {
    const options = defaultOptions(entry, PBMC3K);
    assert.equal(memoryProblem(entry, PBMC3K, options, MEMORY_BUDGET.standard), null, `${entry.id} on PBMC3k`);
    assert.equal(memoryProblem(entry, PBMC3K, options, MEMORY_BUDGET.lowMemory), null, `${entry.id} on PBMC3k, low-memory device`);
    assert.equal(memoryProblem(entry, LARGE, defaultOptions(entry, LARGE), MEMORY_BUDGET.standard), null, `${entry.id} on 5,000 cells`);
    // 3,000 cells, the cap a low-memory device starts with, fits its budget.
    assert.equal(memoryProblem(entry, { ...LARGE, n: 3000 }, defaultOptions(entry, LARGE), MEMORY_BUDGET.lowMemory), null, `${entry.id} on 3,000 cells, low-memory device`);
  }
});

// How many of the four algorithms' runs the Compare tab lets go at once: they
// are admitted in tab order, each only if it fits beside the ones admitted.
function admittedAtOnce(shape, budget) {
  let busy = 0, admitted = 0;
  for (const entry of ALGORITHMS) {
    const { bytes } = estimateMemory(entry, shape, defaultOptions(entry, shape));
    if (!fitsAlongside(bytes, busy, budget)) continue;
    busy += bytes;
    admitted += 1;
  }
  return admitted;
}

test('fitsAlongside: a run starts beside others only while they all fit the budget together', () => {
  assert.equal(fitsAlongside(100 * MB, 0, 600 * MB), true);
  assert.equal(fitsAlongside(100 * MB, 500 * MB, 600 * MB), true, 'exactly the budget');
  assert.equal(fitsAlongside(100 * MB, 501 * MB, 600 * MB), false);
  // With nothing else going it starts, whatever its size: whether a run fits
  // by itself is memoryProblem's question, asked before this one.
  assert.equal(fitsAlongside(900 * MB, 0, 600 * MB), true);
});

test('on the Compare tab: PBMC3k runs all four at once, 5,000 cells take turns, and a low-memory device runs two', () => {
  // About 16 n^2 bytes a run: 111 MB at 2,638 cells, 400 MB at 5,000.
  assert.equal(admittedAtOnce(PBMC3K, MEMORY_BUDGET.standard), 4);
  assert.equal(admittedAtOnce(LARGE, MEMORY_BUDGET.standard), 1);
  assert.equal(admittedAtOnce(PBMC3K, MEMORY_BUDGET.lowMemory), 2);
  // Whatever the size, the first always starts, so the queue cannot stand still.
  for (const n of [30, 1000, 3000, 5000, 6200]) {
    assert.ok(admittedAtOnce({ ...LARGE, n }, MEMORY_BUDGET.standard) >= 1, `${n} cells`);
  }
});

test('estimateMemory in 3D: the per-cell arrays are 1.5 times as large; a 2D estimate is what it was', () => {
  for (const entry of ALGORITHMS) {
    for (const shape of [PBMC3K, LARGE, TINY]) {
      const options = defaultOptions(entry, shape);
      const two = estimateMemory(entry, shape, options);
      assert.deepEqual(estimateMemory(entry, shape, { ...options, dims: 2 }), two, `${entry.id}: dims 2 is the default`);
      const { dims, ...withoutDims } = options;
      assert.deepEqual(estimateMemory(entry, shape, withoutDims), two, `${entry.id}: dims left out is 2D`);
      const three = estimateMemory(entry, shape, { ...options, dims: 3 });
      assert.equal(three.bytes - two.bytes, 4 * shape.n * 8, `${entry.id} on ${shape.n} cells`);
      assert.equal(three.what, two.what);
    }
  }
  // Still about 16 n^2: every 3D run fits where its 2D run fits, at the sizes the page allows.
  for (const entry of ALGORITHMS) {
    assert.equal(memoryProblem(entry, LARGE, { ...defaultOptions(entry, LARGE), dims: 3 }, MEMORY_BUDGET.standard), null, `${entry.id} in 3D on 5,000 cells`);
  }
});

test('a run that would not fit is refused, with the size, the budget and what to do', () => {
  const tsne = findAlgorithm('t-sne');
  const refusal = memoryProblem(tsne, LARGE, defaultOptions(tsne, LARGE), MEMORY_BUDGET.lowMemory);
  assert.equal(refusal, 't-SNE on 5,000 cells would need about 383 MB (mostly the two 5,000 x 5,000 tables of distances that score the picture), more than the 300 MB this page allows itself on a device with this much memory. Load the data again with a lower limit on the number of cells: 4,400 or fewer would fit.');
  // What it suggests does fit.
  assert.equal(memoryProblem(tsne, { ...LARGE, n: 4400 }, {}, MEMORY_BUDGET.lowMemory), null);

  const zifa = findAlgorithm('zifa');
  const huge = { n: 9000, d: 50, genes: 2000, nnz: 3000000 };
  const message = memoryProblem(zifa, huge, defaultOptions(zifa, huge), MEMORY_BUDGET.standard);
  assert.match(message, /^ZIFA on 9,000 cells would need about 1,239 MB \(mostly the two 9,000 x 9,000 tables of distances that score the picture\), more than the 600 MB this page allows itself\. Load the data again with a lower limit on the number of cells: 6,200 or fewer would fit\.$/);
  assert.equal(memoryProblem(zifa, { ...huge, n: 6200 }, {}, MEMORY_BUDGET.standard), null);
});

test('the registry\'s limit, limits and memory fields are well formed', () => {
  for (const entry of ALGORITHMS) {
    for (const control of entry.sliders) {
      if (!('limit' in control)) continue;
      assert.equal(typeof control.limit, 'function', `${entry.id}, ${control.id}: limit`);
      for (const shape of [TINY, PBMC3K, LARGE]) assert.ok(Number.isFinite(control.limit(shape)), `${entry.id}, ${control.id}: limit(${shape.n})`);
      assert.ok(control.limit(LARGE) >= control.limit(TINY), `${entry.id}, ${control.id}: more cells never allow less`);
    }
    for (const [name, limit] of Object.entries(entry.limits || {})) {
      assert.ok(name in entry.settings, `${entry.id}: limits names "${name}", which is not a setting`);
      assert.ok(Number.isFinite(limit(TINY)), `${entry.id}: limits.${name}`);
    }
    assert.equal(typeof entry.memory, 'function', `${entry.id}: memory`);
    const { bytes, what } = entry.memory(LARGE, defaultOptions(entry, LARGE));
    assert.ok(Number.isFinite(bytes) && bytes > 0, `${entry.id}: memory bytes`);
    assert.ok(typeof what === 'string' && what.length > 3, `${entry.id}: memory what`);
  }
});
