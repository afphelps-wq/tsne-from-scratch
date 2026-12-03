// Web Worker: runs ZIFA (src/zifa.js) off the main thread and streams the
// latent positions to the page after every EM iteration.
//
// Same message protocol as src/worker.js; the shared part (pause, resume,
// stop, cancelling by runId, checkpoints) is in src/runControl.js. What is
// specific to this worker:
//
//   page -> worker
//     { type: 'data', n, d, values, counts2000, genes2000 }
//         values: Float32Array(n * d), data/pca50.bin: only used to score the result.
//         counts2000: { nRows, nCols, nnz, indptr, indices, data }, the raw
//           counts as parseCsr in data.js returns them.
//         genes2000: { genes, librarySize, hvgRank }.
//     { type: 'start', runId, maxIter, genes, k, tol, seed, dims }
//         Anything left out takes DEFAULTS in zifa.js (500 genes, K = 2).
//         dims: 2 (the default) or 3, the number of latent dimensions K:
//         the latent space is drawn as it is, so it is the picture's size.
//         k is the older name for the same number; if it is given it must
//         equal dims.
//
//   worker -> page
//     { type: 'status', runId, phase, progress, note }
//         phase: 'loading counts' | 'normalizing' | 'initializing' | 'EM' | 'scoring' | 'done'
//                (or 'paused' | 'stopped')
//         progress: iterations done / maxIter during 'EM', otherwise null
//         note: sent with 'EM' if updateLambda in zifa.js is ever a stub again
//           ("lambda fixed: update not written yet"), and with 'scoring',
//           where it says what the trustworthiness is measured against.
//     { type: 'frame', runId, iter, positions, dims, logLikelihood, lambda }
//         dims: 2 or 3, as asked for on 'start' (= K). positions holds dims
//         numbers per cell, interleaved [x0, y0, (z0), x1, ...] (see
//         "Frames" in data/README.md).
//         iter: M-steps done. Frame 0 is the starting parameters' picture.
//         positions: Float32Array(dims * n) = E[z_i] for every cell, transferred.
//         logLikelihood: log p(Y | the parameters of this frame). It never decreases.
//         lambda: the dropout parameter of this frame.
//     { type: 'metrics', runId, trustworthiness, k }
//     { type: 'preservation', runId, values, mean, k }
//         Trustworthiness and per-cell neighbor preservation at k = 10
//         against the pca50 distances (src/metrics.js): the same
//         high-dimensional yardstick as the other tabs, so the numbers can be
//         compared, even though ZIFA itself is fitted to the counts.
//     { type: 'error', runId, message }
//
// Memory: the normalized matrix is sparse (1.4 MB for 500 genes) and the EM
// state is O(N K + G K^2). Scoring holds two N x N matrices of doubles, as in
// worker.js.

import { scoreAndReport } from './metrics.js';
import {
  DEFAULTS, normalizeCounts, initParams, dropoutProbability,
  createEStep, beginEStep, eStepRows, finishEStep, mStep, hasConverged,
} from './zifa.js';
import { createRunControl, readMatrix } from './runControl.js';

const CELLS_PER_SLICE = 64;   // cells of the E-step between checkpoints
const LAMBDA_FIXED_NOTE = 'lambda fixed: update not written yet.';
const TRUST_NOTE = 'Trustworthiness is measured against the 50 principal components, like the other tabs, although ZIFA is fitted to the counts.';

// Survives between runs. X is pca50 as rows (for scoring). Y is the
// normalized sparse matrix for one choice of `genes`, kept so that a restart
// with the same choice skips the first two phases.
const cache = { X: null, counts: null, librarySize: null, genes: null, Y: null };

createRunControl({
  setData(message) {
    cache.X = null; cache.counts = null; cache.librarySize = null; cache.genes = null; cache.Y = null;
    cache.X = readMatrix(message);
    const counts = message.counts2000;
    const genes = message.genes2000;
    if (!counts || !counts.indptr || !counts.indices || !counts.data) throw new Error('the count matrix (counts2000) was not sent to the worker');
    if (!genes || !genes.librarySize) throw new Error('the library sizes (genes2000) were not sent to the worker');
    cache.counts = counts;
    cache.librarySize = genes.librarySize;
  },
  run,
});

// One whole run. Returns early, saying nothing, whenever a checkpoint reports
// that the run has been cancelled.
async function run(options, control) {
  if (!cache.X) throw new Error('No data has been sent to the worker yet.');
  const X = cache.X;
  const N = X.length;
  const settings = checkSettings(options, cache.counts.nCols);

  // Phases 'loading counts' and 'normalizing' (skipped if the same genes are cached).
  const Y = await normalized(control, N, settings.genes);
  if (!Y) return;

  // Phase 'initializing': factor analysis for A, mu, sigma^2; a curve fit for lambda.
  control.status('initializing');
  if (!(await control.checkpoint())) return;
  let params = initParams(Y, settings.k, settings.seed);     // one call, about 0.2 s: the only long slice

  // Phase 'EM'.
  control.status('EM', 0);
  const work = createEStep(Y, settings.k);
  const logLikelihoods = [];
  let lambdaNote = null;                    // set once, if updateLambda turns out to be a stub
  let stats = null;
  for (let iteration = 0; ; iteration++) {
    // E-step, in slices of cells with a checkpoint between them.
    beginEStep(work, params);
    for (let from = 0; from < N; from += CELLS_PER_SLICE) {
      eStepRows(work, from, Math.min(N, from + CELLS_PER_SLICE));
      if (!(await control.checkpoint())) return;
    }
    stats = finishEStep(work);
    logLikelihoods.push(stats.logLikelihood);

    // One frame per EM iteration: E[z] is the picture (K = dims coordinates per cell).
    const positions = new Float32Array(stats.Ez);
    control.post({ type: 'frame', iter: iteration, positions, dims: settings.k, logLikelihood: stats.logLikelihood, lambda: params.lambda }, [positions.buffer]);

    if (hasConverged(logLikelihoods, settings.tol) || iteration === settings.maxIter) break;
    params = mStep(stats, Y);
    if (!params.lambdaUpdated && lambdaNote === null) {
      lambdaNote = LAMBDA_FIXED_NOTE;       // the visible note the stub's fallback owes the user
      control.status('EM', iteration / settings.maxIter, lambdaNote);
    } else {
      control.status('EM', (iteration + 1) / settings.maxIter);
    }
    if (!(await control.checkpoint())) return;
  }

  await score(control, X, stats.Ez, [lambdaNote, dropoutNote(Y, params.lambda), TRUST_NOTE], settings.k);
}

// The options of a 'start' message with the defaults filled in, checked.
// Throws a RangeError that names the option and the value it got.
function checkSettings(options, availableGenes) {
  const settings = {};
  for (const name of Object.keys(DEFAULTS)) {
    settings[name] = options[name] === undefined ? DEFAULTS[name] : options[name];
  }
  // dims is the picture's size and K, the number of latent dimensions; `k`
  // is the older name of K. dims left out: K is k (2 by default), so a k
  // other than 2 is still refused with the message it always got.
  const dims = options.dims === undefined ? 2 : options.dims;
  if (dims !== 2 && dims !== 3) throw new RangeError(`dims must be 2 or 3, got ${JSON.stringify(dims)}`);
  if (options.k === undefined) settings.k = dims;
  const { genes, k, maxIter, tol, seed } = settings;
  if (!(Number.isInteger(genes) && genes >= 3 && genes <= availableGenes)) {
    throw new RangeError(`genes must be an integer from 3 to ${availableGenes}, got ${genes}`);
  }
  if (k !== dims) throw new RangeError(`k must be ${dims} so that the latent space can be drawn, got ${k}`);
  if (!(Number.isInteger(maxIter) && maxIter > 0)) throw new RangeError(`maxIter must be a positive integer, got ${maxIter}`);
  if (!(Number.isFinite(tol) && tol >= 0)) throw new RangeError(`tol must be a number that is not negative, got ${tol}`);
  if (!Number.isInteger(seed)) throw new RangeError(`seed must be an integer, got ${seed}`);
  return settings;
}

// Phases 'loading counts' and 'normalizing': check the count matrix against
// the cells this worker was given, then Y = log2(1 + counts per 10,000) for
// the first `genes` columns. Returns null if the run was cancelled.
async function normalized(control, N, genes) {
  if (cache.Y && cache.genes === genes) return cache.Y;
  cache.Y = null;
  cache.genes = null;

  control.status('loading counts');
  if (!(await control.checkpoint())) return null;
  const counts = cache.counts;
  if (counts.nRows !== N) throw new Error(`the count matrix has ${counts.nRows} cells, but pca50 has ${N}`);
  if (cache.librarySize.length !== N) throw new Error(`expected ${N} library sizes, got ${cache.librarySize.length}`);

  control.status('normalizing');
  if (!(await control.checkpoint())) return null;
  cache.Y = normalizeCounts(counts, cache.librarySize, genes);
  cache.genes = genes;
  return cache.Y;
}

// What the fitted lambda means, in a sentence: the dropout probability
// (dropoutProbability in zifa.js, paper Eq. 3) of a gene at the median
// non-zero expression level. If that function is ever a stub again the
// sentence is simply left out: nothing else needs it.
function dropoutNote(Y, lambda) {
  try {
    const sorted = Float64Array.from(Y.values).sort();
    const median = sorted[sorted.length >> 1];
    const probability = dropoutProbability(median, lambda);
    if (!(probability >= 0 && probability <= 1)) return null;   // not a probability: say nothing rather than something wrong
    return `Fitted lambda ${lambda.toFixed(3)}: a gene whose true log2 expression is ${median.toFixed(1)} (the median measured value) is read as 0 about ${(100 * probability).toFixed(0)}% of the time.`;
  } catch (err) {
    if (err.message !== 'TODO: implement') throw err;
    return null;
  }
}

// The scores of the finished picture with the same functions (the shared
// scoreAndReport of src/metrics.js), the same high-dimensional data (pca50)
// and the same k as every other tab. `notes` are the lines to show with them
// (nulls are skipped).
async function score(control, X, Z, notes, dims = 2) {
  control.status('scoring', null, notes.filter(Boolean).join(' '));
  if (!(await control.checkpoint())) return;
  await scoreAndReport(X, Z, {
    dims,
    checkpoint: () => control.checkpoint(),
    post: (message, transfer) => control.post(message, transfer),
  });
}
