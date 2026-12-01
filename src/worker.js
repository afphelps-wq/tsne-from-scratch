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
//     { type: 'start', runId, perplexity, iterations, seed, learningRate }
//         learningRate is optional: leave it out for tsne.js's automatic choice.
//     { type: 'pause' }   { type: 'resume' }   { type: 'stop' }
//
//   worker -> page
//     { type: 'status', runId, phase, progress }
//         phase: 'neighbors' | 'optimizing' | 'paused' | 'scoring' | 'done' | 'stopped'
//         progress: 0..1 during 'neighbors', otherwise null
//     { type: 'frame', runId, iter, kl, positions }
//         positions: Float32Array(2n) = [x0, y0, x1, y1, ...], transferred
//         kl: null until the first KL computation (iteration 25)
//     { type: 'metrics', runId, trustworthiness, k }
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
  toRows, trustworthiness,
} from './tsne.js';

const KL_EVERY = 25;        // KL is a full extra pass over all pairs: compute it rarely
const ROWS_PER_SLICE = 32;  // neighbor rows solved between checkpoints (about 25 ms)
const TRUST_K = 10;         // neighborhood size for the final trustworthiness score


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

async function execute({ runId, perplexity, iterations, seed, learningRate }) {
  if (!cache.X) throw new Error(cache.problem || 'No data has been sent to the worker yet.');
  const X = cache.X;
  checkSettings(X.length, perplexity, iterations, seed, learningRate);

  // step() works out its own learning rate unless it is given one.
  const stepOptions = learningRate === undefined ? {} : { learningRate };
  const Y = await embed(runId, X, perplexity, iterations, seed, stepOptions);
  if (!Y) return;                         // cancelled

  await score(runId, X, Y);
}

// Its own function so that no variable still points at P once it returns:
// score() can then really free P before it builds its own N x N matrices.
async function embed(runId, X, perplexity, iterations, seed, stepOptions) {
  const P = await affinities(runId, X, perplexity);
  if (!P) return null;
  return optimize(runId, P, X.length, iterations, seed, stepOptions);
}

function checkSettings(n, perplexity, iterations, seed, learningRate) {
  if (!(Number.isInteger(iterations) && iterations > 0)) {
    throw new RangeError(`iterations must be a positive integer, got ${iterations}`);
  }
  if (!Number.isInteger(seed)) throw new RangeError(`seed must be an integer, got ${seed}`);
  if (learningRate !== undefined && !(Number.isFinite(learningRate) && learningRate > 0)) {
    throw new RangeError(`learningRate must be a positive number, got ${learningRate}`);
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

// The low-D side: the loop from runTSNE, one iteration per slice. Returns the
// final positions, or null if the run was cancelled.
async function optimize(runId, P, N, iterations, seed, stepOptions) {
  const state = {
    Y: initY(N, seed),
    update: new Float64Array(2 * N),
    gains: new Float64Array(2 * N).fill(1),
    iter: 0,
  };
  let kl = null;

  status(runId, 'optimizing');
  postFrame(runId, state, kl);            // the starting cloud

  while (state.iter < iterations) {
    step(P, state, stepOptions);

    if (state.iter % KL_EVERY === 0 || state.iter === iterations) {
      const { num, Z } = computeQ(state.Y, state.num);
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
  self.postMessage({ type: 'frame', runId, iter: state.iter, kl, positions }, [positions.buffer]);
}

// Trustworthiness of the finished picture. It sorts every row of the high-D
// distances, about 2 s at N = 2,638, and tsne.js offers it only as one call,
// so it runs once here and never per frame. Messages that arrive during that
// call are handled as soon as it returns.
async function score(runId, X, Y) {
  cache.P = null;                         // nothing below needs P; free it first
  cache.perplexity = null;

  status(runId, 'scoring');
  if (!(await checkpoint(runId))) return;

  if (TRUST_K < X.length / 2) {           // the formula's own limit on k
    const Dhigh = squaredDistances(X);
    const Dlow = squaredDistances(toRows(Y));
    if (!(await checkpoint(runId))) return;
    const value = trustworthiness(Dhigh, Dlow, TRUST_K);
    self.postMessage({ type: 'metrics', runId, trustworthiness: value, k: TRUST_K });
    if (!(await checkpoint(runId))) return;
  }

  activeRun = null;
  status(runId, 'done');
}
