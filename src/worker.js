// Web Worker: runs t-SNE off the main thread and streams positions to the page.
//
// It drives the exported pieces of tsne.js (findBeta, symmetrize, step, ...)
// itself instead of calling computeP or runTSNE. Each of those is one long
// synchronous call, and a worker cannot receive a message while a call is
// running, so pause / stop / restart would wait in the queue until the run
// was over. Here the same work is cut into short slices with a checkpoint
// between them. The arithmetic is unchanged: test/worker.test.js checks that
// the final positions are identical to runTSNE's.
//
// Messages (everything the worker sends carries the runId it belongs to, so
// the page can drop messages from a run it has already replaced):
//
//   page -> worker
//     { type: 'data', n, d, values }
//         values: Float32Array(n * d), the contents of data/pca50.bin. Sent once.
//     { type: 'start', runId, perplexity, iterations, seed, learningRate, init, lateExaggeration, dims }
//         learningRate is optional: leave it out for tsne.js's automatic choice.
//         init is optional and says where the points start:
//           'random' (the default): tsne.js's small random cloud, made from seed
//           'pca': the data's first two columns (PC1 and PC2), shrunk to the
//                  same size as that cloud. seed is not used.
//         lateExaggeration is optional: a number from 1 to 30, 1 by default.
//         It is how strongly P stays exaggerated after early exaggeration
//         ends (iteration 250). 1 is standard t-SNE; larger values pull each
//         cluster tighter. See lateStepOptions.
//         dims is optional: 2 (the default) or 3, the picture's number of
//         dimensions. 2 runs tsne.js exactly as before; 3 runs the same
//         method through src/tsneND.js, and init 'pca' then uses PC1 to PC3.
//     { type: 'pause' }   { type: 'resume' }   { type: 'stop' }
//
//   worker -> page
//     { type: 'status', runId, phase, progress }
//         phase: 'neighbors' | 'initial' | 'optimizing' | 'paused' | 'scoring' | 'done' | 'stopped'
//         'initial' is sent only for init: 'pca', while the starting picture
//         is held on screen (PCA_HOLD_MS) before optimizing starts
//         progress: 0..1 during 'neighbors', otherwise null
//     { type: 'frame', runId, iter, kl, positions, dims }
//         positions: Float32Array(dims * n) = [x0, y0, x1, y1, ...], transferred
//         dims: 2 or 3, as asked for on 'start'. positions holds dims
//         numbers per cell, interleaved [x0, y0, (z0), x1, ...] (see
//         "Frames" in data/README.md).
//         kl: null until the first KL computation (iteration 25). Always
//         measured against plain P, whatever the exaggeration.
//     { type: 'metrics', runId, trustworthiness, k }
//     { type: 'preservation', runId, values, mean, k }
//         values: Float32Array(n), for every cell the share of its k nearest
//         neighbors in the data that are still its k nearest in the finished
//         picture; mean: their average. Sent once per run, after 'metrics'.
//         Both scores come from src/metrics.js, which every worker uses.
//     { type: 'error', runId, message }
//
// Memory: one N x N matrix of doubles is 56 MB at N = 2,638. tsne.js needs
// two to optimize (P and its kernel matrix) and two to score (high-D and 2D
// distances), so the rule here is never more than two alive at once: a new
// run waits for the old one to let go of its pair, P is dropped before
// scoring, and nothing N x N is kept once a run is scored.

import {
  squaredDistances, findBeta, symmetrize,
  initY, step, computeQ, klDivergence,
} from './tsne.js';
import { scoreAndReport } from './metrics.js';
import * as nd from './tsneND.js';

const KL_EVERY = 25;        // KL is a full extra pass over all pairs: compute it rarely
const ROWS_PER_SLICE = 32;  // neighbor rows solved between checkpoints (about 25 ms)
const INIT_STD = 1e-4;      // spread of the starting layout: initY in tsne.js uses 1e-4 x randn
const PCA_HOLD_MS = 1000;   // how long the PCA starting picture stays up before optimizing starts
const HOLD_SLICE_MS = 50;   // that wait is cut into slices this long, with a checkpoint after each
// step() in tsne.js exaggerates P (x 12) while iter < 250, then switches to
// its late momentum. These two are step()'s exaggerationIters and
// momentumLate defaults, so they must match tsne.js.
const EXAGGERATION_ITERS = 250;
const LATE_MOMENTUM = 0.8;
const MAX_LATE_EXAGGERATION = 30;   // largest lateExaggeration a 'start' may ask for


/**********************************************
 *      Run control: cancel, pause, yield     *
 **********************************************/

let activeRun = null;   // runId being worked on; a run with any other id has been cancelled
let paused = false;
let unpause = null;     // resolves the promise a paused run is waiting on
let lastStatus = null;  // re-sent on resume so the page shows the right phase again
let previous = Promise.resolve();   // settles once the last run has let go of its memory

// One zero-delay turn of the event loop, so queued messages get handled.
// setTimeout(fn, 0) is clamped to 4 ms once it nests; a MessageChannel is not.
const channel = new MessageChannel();
let wake = null;
channel.port1.onmessage = () => { const resume = wake; wake = null; if (resume) resume(); };
const tick = () => new Promise((resolve) => { wake = resolve; channel.port2.postMessage(0); });

// Called between slices of work. Lets pending messages run, waits here while
// paused, and reports whether this run is still the one the page wants.
async function checkpoint(runId) {
  await tick();
  while (paused && runId === activeRun) {
    await new Promise((resolve) => { unpause = resolve; });
  }
  return runId === activeRun;
}

function releasePause() {
  paused = false;
  if (unpause) { const resume = unpause; unpause = null; resume(); }
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Wait about `ms` milliseconds while a picture stays on screen. The wait is
// cut into short slices with a checkpoint after each, so pause, stop and
// restart work during it just as they do between iterations. Time spent
// paused does not count. Returns false if the run was cancelled.
async function hold(runId, ms) {
  for (let waited = 0; waited < ms; waited += HOLD_SLICE_MS) {
    await sleep(Math.min(HOLD_SLICE_MS, ms - waited));
    if (!(await checkpoint(runId))) return false;
  }
  return true;
}

function status(runId, phase, progress = null) {
  if (phase !== 'paused') lastStatus = { phase, progress };
  self.postMessage({ type: 'status', runId, phase, progress });
}

self.onmessage = ({ data: msg }) => {
  switch (msg.type) {
    case 'data':
      setData(msg);
      break;
    case 'start':
      start(msg);
      break;
    case 'pause':
      if (activeRun !== null && !paused) {
        paused = true;                    // the run stops at its next checkpoint
        status(activeRun, 'paused');
      }
      break;
    case 'resume':
      if (activeRun !== null && paused) {
        releasePause();
        status(activeRun, lastStatus.phase, lastStatus.progress);
      }
      break;
    case 'stop':
      if (activeRun !== null) {
        const runId = activeRun;
        activeRun = null;                 // the run sees this at its next checkpoint and returns
        releasePause();
        status(runId, 'stopped');
      }
      break;
  }
};

function start(msg) {
  activeRun = msg.runId;                  // cancels whatever was running
  releasePause();
  let earlier = previous;
  previous = (async () => {
    await earlier;                        // the old run has returned, so its matrices are free
    earlier = null;                       // don't keep a chain of every past run
    if (msg.runId !== activeRun) return;  // replaced again while waiting
    try {
      await execute(msg);
    } catch (err) {
      if (msg.runId !== activeRun) return;
      activeRun = null;
      self.postMessage({ type: 'error', runId: msg.runId, message: err.message });
    }
  })();
}


/**********************************************
 *                 One run                    *
 **********************************************/

// Survives between runs. X is small (N x D). P is one N x N matrix, kept while
// a run is going so a restart with the same perplexity skips the neighbor
// search, and dropped before scoring to keep the memory peak down.
const cache = { X: null, problem: null, perplexity: null, P: null };

// The page sends the cells once. Cut the flat array into the N rows that
// tsne.js indexes as X[i][k]. A problem with the data is remembered and
// reported by the next 'start', which is the message the page is waiting on.
function setData({ n, d, values }) {
  activeRun = null;                       // a run on the old data, if any, stops at its next checkpoint
  releasePause();
  cache.X = null; cache.problem = null; cache.perplexity = null; cache.P = null;

  const whole = (v) => Number.isInteger(v) && v > 0;
  if (!whole(n) || !whole(d)) {
    cache.problem = `n and d must be positive integers, got ${n} and ${d}`;
  } else if (!(values instanceof Float32Array) || values.length !== n * d) {
    cache.problem = `expected ${n} x ${d} = ${n * d} numbers, got ${values ? values.length : 0}`;
  } else if (!values.every(Number.isFinite)) {
    cache.problem = 'the data contains a value that is not a finite number';
  } else {
    cache.X = Array.from({ length: n }, (_, i) => Float64Array.from(values.subarray(i * d, (i + 1) * d)));
  }
}

async function execute({
  runId, perplexity, iterations, seed, learningRate, init = 'random', lateExaggeration = 1, dims = 2,
}) {
  if (!cache.X) throw new Error(cache.problem || 'No data has been sent to the worker yet.');
  const X = cache.X;
  checkSettings(X.length, perplexity, iterations, seed, learningRate, init, lateExaggeration);
  nd.checkDims(dims);

  // step() works out its own learning rate unless it is given one.
  const stepOptions = learningRate === undefined ? {} : { learningRate };
  const lateOptions = lateStepOptions(stepOptions, lateExaggeration);
  // Where the points start. Built before the neighbor search, so a problem
  // with the PCA layout is reported at once and not a few seconds later.
  // dims 2: tsne.js's own functions, the code path this worker has always taken.
  const startY = dims === 2
    ? (init === 'pca' ? pcaY(X) : initY(X.length, seed))
    : (init === 'pca' ? nd.pcaStart(X, dims, INIT_STD) : nd.initY(X.length, seed, dims));
  const Y = await embed(runId, X, perplexity, iterations, startY, stepOptions, lateOptions, init, dims);
  if (!Y) return;                         // cancelled

  await score(runId, X, Y, dims);
}

// Its own function so that no variable still points at P once it returns:
// score() can then really free P before it builds its own N x N matrices.
async function embed(runId, X, perplexity, iterations, startY, stepOptions, lateOptions, init, dims) {
  const P = await affinities(runId, X, perplexity);
  if (!P) return null;
  return optimize(runId, P, startY, iterations, stepOptions, lateOptions, init, dims);
}

function checkSettings(n, perplexity, iterations, seed, learningRate, init, lateExaggeration) {
  if (!(Number.isInteger(iterations) && iterations > 0)) {
    throw new RangeError(`iterations must be a positive integer, got ${iterations}`);
  }
  if (!Number.isInteger(seed)) throw new RangeError(`seed must be an integer, got ${seed}`);
  if (learningRate !== undefined && !(Number.isFinite(learningRate) && learningRate > 0)) {
    throw new RangeError(`learningRate must be a positive number, got ${learningRate}`);
  }
  if (init !== 'random' && init !== 'pca') {
    throw new RangeError(`init must be 'random' or 'pca', got ${JSON.stringify(init)}`);
  }
  if (!(Number.isFinite(lateExaggeration) && lateExaggeration >= 1 && lateExaggeration <= MAX_LATE_EXAGGERATION)) {
    throw new RangeError(`lateExaggeration must be a number from 1 to ${MAX_LATE_EXAGGERATION}, got ${lateExaggeration}`);
  }
  // Same rule as computeP in tsne.js, which this worker steps around (see top).
  if (!(perplexity > 1 && perplexity < n / 3)) {
    throw new RangeError(`perplexity must be between 1 and N/3 (${(n / 3).toFixed(1)}), got ${perplexity}`);
  }
}

// The high-D side: symmetrize(computeP(X, perplexity)), with progress, a
// checkpoint every few rows, and each distance row freed as soon as it has
// been used. Returns null if the run was cancelled.
async function affinities(runId, X, perplexity) {
  if (cache.P && cache.perplexity === perplexity) return cache.P;
  cache.P = null;                         // let the old P go before building its replacement
  cache.perplexity = null;

  const N = X.length;
  status(runId, 'neighbors', 0);
  const Dsq = squaredDistances(X);
  const target = Math.log2(perplexity);
  const Pcond = new Array(N);

  for (let i = 0; i < N; i++) {
    Pcond[i] = findBeta(Dsq[i], i, target).p;
    Dsq[i] = null;                        // only row i needed it
    if ((i + 1) % ROWS_PER_SLICE === 0) {
      status(runId, 'neighbors', (i + 1) / N);
      if (!(await checkpoint(runId))) return null;
    }
  }

  const P = symmetrize(Pcond);
  cache.P = P;
  cache.perplexity = perplexity;
  return P;
}

// The options step() is given from iteration EXAGGERATION_ITERS on, once
// early exaggeration is over.
//
// With lateExaggeration 1 they are the very same options as before, and
// step() does what it always did: drop the exaggeration to 1.
//
// Above 1, some exaggeration has to stay on, and tsne.js is not to be edited.
// step() multiplies P by `exaggeration`, and uses momentumEarly, for as long
// as iter < exaggerationIters. So exaggerationIters: Infinity makes that
// phase last for the rest of the run, `exaggeration` sets how strong it is,
// and momentumEarly: LATE_MOMENTUM gives these iterations the momentum they
// would have had anyway.
//
// More exaggeration means more attraction between neighbors, so each cluster
// is pulled tighter. Böhm, Berens & Kobak (2022, JMLR) describe the whole
// range: UMAP looks like t-SNE with moderate exaggeration (about 4), and
// Laplacian eigenmaps are the limit of very large exaggeration.
//
// The KL the worker reports is still measured against plain P. With
// exaggeration above 1 the layout is no longer minimizing plain KL, so KL
// rising after iteration 250 is expected. It is not a bug.
function lateStepOptions(stepOptions, lateExaggeration) {
  if (lateExaggeration === 1) return stepOptions;
  return {
    ...stepOptions,
    exaggeration: lateExaggeration,
    exaggerationIters: Infinity,
    momentumEarly: LATE_MOMENTUM,
  };
}

// The starting layout for init: 'pca'. The data is already PCA coordinates,
// so its first two columns are PC1 and PC2: use them as x and y. Center each
// axis, then shrink both by the same factor so that x (PC1) has standard
// deviation INIT_STD. That is the size of initY's random cloud, and it is
// what scikit-learn does for init='pca'. One factor for both axes keeps the
// shape of the PCA picture.
function pcaY(X) {
  const N = X.length;
  if (X[0].length < 2) throw new RangeError(`init 'pca' needs at least 2 columns, and the data has ${X[0].length}`);

  let meanX = 0, meanY = 0;
  for (let i = 0; i < N; i++) { meanX += X[i][0]; meanY += X[i][1]; }
  meanX /= N; meanY /= N;

  let sumSquares = 0;                     // of PC1 around its mean
  for (let i = 0; i < N; i++) sumSquares += (X[i][0] - meanX) ** 2;
  const std = Math.sqrt(sumSquares / N);  // divided by N, not N - 1, as numpy's std does
  if (!(std > 0)) throw new RangeError("init 'pca' needs a first column that is not the same for every row");

  const scale = INIT_STD / std;
  const Y = new Float64Array(2 * N);
  for (let i = 0; i < N; i++) {
    Y[2 * i] = (X[i][0] - meanX) * scale;
    Y[2 * i + 1] = (X[i][1] - meanY) * scale;
  }
  return Y;
}

// The low-D side: the loop from runTSNE, one iteration per slice, starting
// from startY. Iterations before EXAGGERATION_ITERS use stepOptions and the
// rest use lateOptions (see lateStepOptions). Returns the final positions, or
// null if the run was cancelled. dims 2 steps with tsne.js, dims 3 with
// tsneND.js; everything else (exaggeration, momentum, KL) is the same.
async function optimize(runId, P, startY, iterations, stepOptions, lateOptions, init, dims = 2) {
  const N = startY.length / dims;
  const state = {
    Y: startY,
    update: new Float64Array(dims * N),
    gains: new Float64Array(dims * N).fill(1),
    iter: 0,
    dims,
  };
  const stepOnce = dims === 2 ? step : nd.step;
  const similarities = dims === 2 ? (Y, num) => computeQ(Y, num) : (Y, num) => nd.computeQ(Y, dims, num);
  let kl = null;

  if (init === 'pca') {
    // Leave the PCA picture up for a moment, so the viewer sees where the
    // points start before t-SNE pulls them apart.
    status(runId, 'initial');
    postFrame(runId, state, kl);          // the PCA picture
    if (!(await hold(runId, PCA_HOLD_MS))) return null;
    status(runId, 'optimizing');
  } else {
    status(runId, 'optimizing');
    postFrame(runId, state, kl);          // the starting cloud
  }

  while (state.iter < iterations) {
    stepOnce(P, state, state.iter < EXAGGERATION_ITERS ? stepOptions : lateOptions);

    if (state.iter % KL_EVERY === 0 || state.iter === iterations) {
      const { num, Z } = similarities(state.Y, state.num);
      kl = klDivergence(P, num, Z);       // plain P: the real cost, not the exaggerated one
    }

    postFrame(runId, state, kl);
    if (!(await checkpoint(runId))) return null;
  }
  return state.Y;                         // state.num, the other N x N matrix, is released here
}

// state.Y is live (step keeps changing it) and holds doubles; WebGL 1 wants
// 32-bit floats. new Float32Array(Y) copies and converts in one pass, and
// transferring the copy's buffer hands it to the page without a second copy.
function postFrame(runId, state, kl) {
  const positions = new Float32Array(state.Y);
  self.postMessage({ type: 'frame', runId, iter: state.iter, kl, positions, dims: state.dims }, [positions.buffer]);
}

// The scores of the finished picture: trustworthiness and per-cell neighbor
// preservation, computed by src/metrics.js exactly as for every other tab.
// Trustworthiness sorts every row of the high-D distances, about 2 s at
// N = 2,638, and tsne.js offers it only as one call, so scoring runs once
// here and never per frame. Messages that arrive during that call are
// handled as soon as it returns.
async function score(runId, X, Y, dims = 2) {
  cache.P = null;                         // nothing below needs P; free it first
  cache.perplexity = null;

  status(runId, 'scoring');
  if (!(await checkpoint(runId))) return;

  const finished = await scoreAndReport(X, Y, {
    dims,
    checkpoint: () => checkpoint(runId),
    post: (message, transfer = []) => self.postMessage({ ...message, runId }, transfer),
  });
  if (!finished) return;                  // cancelled while scoring

  activeRun = null;
  status(runId, 'done');
}
