// Web Worker: runs UMAP (src/umap.js) off the main thread and streams
// positions to the page.
//
// Same message protocol as src/worker.js; the shared part (pause, resume,
// stop, cancelling by runId, checkpoints) is in src/runControl.js. What is
// specific to this worker:
//
//   page -> worker
//     { type: 'data', n, d, values }
//         values: Float32Array(n * d), the contents of data/pca50.bin. Sent once.
//     { type: 'start', runId, nNeighbors, minDist, nEpochs, seed,
//       spread, negativeSampleRate, learningRate, dims }
//         Anything left out takes umap-learn's default (DEFAULTS in umap.js).
//         dims: 2 (the default) or 3, the layout's n_components.
//
//   worker -> page
//     { type: 'status', runId, phase, progress, note }
//         phase: 'neighbors' | 'graph' | 'init' | 'optimizing' | 'scoring' | 'done'
//                (or 'paused' | 'stopped')
//         progress: 0..1 during 'neighbors', otherwise null
//         note: sent with 'init' if the spectral start did not converge and
//               the layout starts from PCA instead
//     { type: 'frame', runId, iter, positions, dims }
//         dims: 2 or 3, as asked for on 'start'. positions holds dims
//         numbers per cell, interleaved [x0, y0, (z0), x1, ...] (see
//         "Frames" in data/README.md).
//         iter: epochs done. Frame 0 is the starting layout, then one frame
//         per epoch. positions: Float32Array(dims * n), transferred.
//     { type: 'metrics', runId, trustworthiness, k }
//     { type: 'preservation', runId, values, mean, k }
//         The same two scores, on the same full data and at the same k, as
//         the t-SNE tab (src/metrics.js), so the numbers can be compared.
//     { type: 'error', runId, message }
//         If smoothKnnDist in umap.js is ever a stub again (a function that
//         throws 'TODO: implement'), every run ends here with
//         "smoothKnnDist is not implemented yet": UMAP cannot build its
//         graph without it, so there is nothing to fall back to.
//
// Memory: the neighbor search holds one N x N matrix of doubles (56 MB at
// N = 2,638), released row by row as it goes; scoring holds two (high-D and
// 2D distances). They are never alive at the same time, so the peak is two,
// the same rule as worker.js. Between runs only the neighbor lists are kept
// (N x k numbers), so a restart with the same n_neighbors skips the search.

import { squaredDistances } from './tsne.js';
import { scoreAndReport } from './metrics.js';
import {
  DEFAULTS, knnRows, smoothKnnDist, fuzzyGraph, findAB,
  spectralInit, pcaInit, rescaleToBox, makeOptimizerState, optimizeEpoch,
} from './umap.js';
import { createRunControl, readMatrix } from './runControl.js';

const ROWS_PER_SLICE = 64;  // neighbor rows found between checkpoints

// Survives between runs. X is small (N x D). knn is the neighbor lists for
// one value of n_neighbors: N x k indices and distances.
const cache = { X: null, nNeighbors: null, knn: null };

createRunControl({
  // The page sends the cells once. A problem with them is remembered by
  // runControl and reported by the next 'start'.
  setData(message) {
    cache.X = null; cache.nNeighbors = null; cache.knn = null;
    cache.X = readMatrix(message);
  },
  run,
});

// One whole run. Returns early, saying nothing, whenever a checkpoint reports
// that the run has been cancelled.
async function run(options, control) {
  if (!cache.X) throw new Error('No data has been sent to the worker yet.');
  const X = cache.X;
  const N = X.length;
  const settings = checkSettings(options, N);

  // Phase 'neighbors': each cell's nearest neighbors (skipped if cached).
  const knn = await neighbors(control, X, settings.nNeighbors);
  if (!knn) return;

  // Phase 'graph': per-cell scales, edge weights, and the (a, b) curve.
  // A few tens of milliseconds in all, so one slice.
  control.status('graph');
  if (!(await control.checkpoint())) return;
  const { rho, sigma } = cellScales(knn.distances, settings.nNeighbors, N);
  const graph = fuzzyGraph(knn, rho, sigma, { nEpochs: settings.nEpochs });
  const { a, b } = findAB(settings.spread, settings.minDist);

  // Phase 'init': the starting layout.
  control.status('init');
  if (!(await control.checkpoint())) return;
  const dims = settings.dims;
  const spectral = spectralInit(graph, N, settings.seed, dims);
  let Y = spectral.Y;
  if (!spectral.converged) {
    Y = pcaInit(X, settings.seed, dims);
    // Said in the status panel: the picture will start from a different
    // place than the reader of the UMAP paper would expect.
    control.status('init', null,
      `The spectral start did not converge in ${spectral.steps} steps, so the layout starts from the first ${dims === 3 ? 'three' : 'two'} principal components instead.`);
  }
  rescaleToBox(Y, dims);

  // Phase 'optimizing': one epoch per slice, one frame per epoch.
  const state = makeOptimizerState(graph, Y, { a, b, ...settings, nComponents: dims });
  control.status('optimizing');
  postFrame(control, state);                // the starting layout
  if (!(await control.checkpoint())) return;
  while (state.epoch < settings.nEpochs) {
    optimizeEpoch(state);
    postFrame(control, state);
    if (!(await control.checkpoint())) return;
  }

  await score(control, X, Y, dims);
}

// The options of a 'start' message with the defaults filled in, checked.
// Throws a RangeError that names the option and the value it got.
function checkSettings(options, N) {
  const settings = {};
  for (const name of Object.keys(DEFAULTS)) {
    settings[name] = options[name] === undefined ? DEFAULTS[name] : options[name];
  }
  const { nNeighbors, minDist, spread, nEpochs, negativeSampleRate, learningRate, seed } = settings;
  if (!(Number.isInteger(nNeighbors) && nNeighbors >= 2 && nNeighbors <= N)) {
    throw new RangeError(`n_neighbors must be an integer from 2 to N (${N}), got ${nNeighbors}`);
  }
  if (!(Number.isFinite(spread) && spread > 0)) throw new RangeError(`spread must be a positive number, got ${spread}`);
  // umap-learn's own rule: min_dist may not be larger than spread.
  if (!(Number.isFinite(minDist) && minDist >= 0 && minDist <= spread)) {
    throw new RangeError(`min_dist must be a number from 0 to spread (${spread}), got ${minDist}`);
  }
  if (!(Number.isInteger(nEpochs) && nEpochs > 0)) throw new RangeError(`n_epochs must be a positive integer, got ${nEpochs}`);
  if (!(Number.isInteger(negativeSampleRate) && negativeSampleRate > 0)) {
    throw new RangeError(`negative_sample_rate must be a positive integer, got ${negativeSampleRate}`);
  }
  if (!(Number.isFinite(learningRate) && learningRate > 0)) {
    throw new RangeError(`learning_rate must be a positive number, got ${learningRate}`);
  }
  if (!Number.isInteger(seed)) throw new RangeError(`seed must be an integer, got ${seed}`);
  settings.dims = options.dims === undefined ? 2 : options.dims;
  if (settings.dims !== 2 && settings.dims !== 3) throw new RangeError(`dims must be 2 or 3, got ${JSON.stringify(settings.dims)}`);
  return settings;
}

// knnGraph from umap.js, cut into slices of ROWS_PER_SLICE rows with a
// checkpoint and a progress report after each. Returns null if the run was
// cancelled.
async function neighbors(control, X, nNeighbors) {
  if (cache.knn && cache.nNeighbors === nNeighbors) return cache.knn;
  cache.knn = null;                         // let the old lists go before building their replacement
  cache.nNeighbors = null;

  const N = X.length;
  control.status('neighbors', 0);
  if (!(await control.checkpoint())) return null;
  const Dsq = squaredDistances(X);          // one call, about 0.2 s at N = 2,638: the only long slice
  const indices = new Int32Array(N * nNeighbors);
  const distances = new Float64Array(N * nNeighbors);

  for (let from = 0; from < N; from += ROWS_PER_SLICE) {
    const to = Math.min(N, from + ROWS_PER_SLICE);
    knnRows(Dsq, nNeighbors, from, to, indices, distances);   // also frees those rows of Dsq
    control.status('neighbors', to / N);
    if (!(await control.checkpoint())) return null;           // Dsq goes out of scope here
  }

  cache.knn = { indices, distances };
  cache.nNeighbors = nNeighbors;
  return cache.knn;
}

// smoothKnnDist, with the two things that can go wrong in a function the
// author is still writing turned into messages the page can show.
function cellScales(distances, nNeighbors, N) {
  let scales;
  try {
    scales = smoothKnnDist(distances, nNeighbors);
  } catch (err) {
    if (err.message !== 'TODO: implement') throw err;
    // The banner the page shows if the function is a stub.
    throw new Error('smoothKnnDist is not implemented yet (src/umap.js). UMAP needs it to build its neighbor graph, so this tab cannot run until it is written.');
  }
  const usable = (values) => values && values.length === N && Array.prototype.every.call(values, Number.isFinite);
  if (!scales || !usable(scales.rho) || !usable(scales.sigma)) {
    throw new Error(`smoothKnnDist should return { rho, sigma } with ${N} finite numbers each.`);
  }
  return scales;
}

// state.Y is live (optimizeEpoch keeps changing it) and holds doubles; WebGL 1
// wants 32-bit floats. new Float32Array(Y) copies and converts in one pass,
// and transferring the copy's buffer hands it to the page without a second copy.
function postFrame(control, state) {
  const positions = new Float32Array(state.Y);
  control.post({ type: 'frame', iter: state.epoch, positions, dims: state.dims }, [positions.buffer]);
}

// The scores of the finished picture, exactly as worker.js scores t-SNE: the
// shared scoreAndReport of src/metrics.js, on the full data, at k = 10.
async function score(control, X, Y, dims = 2) {
  control.status('scoring');
  if (!(await control.checkpoint())) return;
  await scoreAndReport(X, Y, {
    dims,
    checkpoint: () => control.checkpoint(),
    post: (message, transfer) => control.post(message, transfer),
  });
}
