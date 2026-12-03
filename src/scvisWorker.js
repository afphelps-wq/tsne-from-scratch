// Web Worker: trains scvis (src/scvis.js) off the main thread and streams the
// encoder's picture to the page after every epoch.
//
// Same message protocol as src/worker.js; the shared part (pause, resume,
// stop, cancelling by runId, checkpoints) is in src/runControl.js. What is
// specific to this worker:
//
//   page -> worker
//     { type: 'data', n, d, values }
//         values: Float32Array(n * d), the contents of data/pca50.bin. Sent once.
//     { type: 'start', runId, epochs, tsneWeight, perplexity, holdOut, seed,
//       batchSize, learningRate, l2, backend, dims }
//         Anything left out takes the paper's value (DEFAULTS in scvis.js).
//         holdOut: true sets a seeded random 10% of the cells aside. They are
//           not trained on; when training ends the encoder places them
//           ("Map new cells").
//         backend: 'webgl' (the default) or 'cpu': which TensorFlow.js
//           backend to ask for. If WebGL cannot start in this worker (it
//           needs OffscreenCanvas), the CPU backend is used instead.
//         dims: 2 (the default) or 3, the size of the latent space, which
//           is the picture.
//
//   worker -> page
//     { type: 'status', runId, phase, progress, note }
//         phase: 'building' | 'training' | 'scoring' | 'done' (or 'paused' | 'stopped')
//         progress: epochs done / epochs during 'training', otherwise null
//         note: sent with 'training'. Says which TensorFlow.js backend is
//           active and, if tsneLossOnBatch in scvis.js is ever a stub again,
//           "t-SNE term off: tsneLossOnBatch not written yet".
//     { type: 'styles', runId, styles }
//         styles: Uint8Array(n), one renderer STYLE per cell, transferred.
//         Only sent with holdOut: once when training starts (held-out cells
//         hidden) and once when it ends (held-out cells drawn as rings).
//     { type: 'frame', runId, iter, positions, dims, elbo, tsne }
//         dims: 2 or 3, as asked for on 'start'. positions holds dims
//         numbers per cell, interleaved [x0, y0, (z0), x1, ...] (see
//         "Frames" in data/README.md).
//         iter: epochs done. Frame 0 is the untrained network's picture.
//         positions: Float32Array(dims * n), the encoder's means for ALL cells,
//           held-out ones included (hidden until the end by 'styles').
//         elbo: mean ELBO per cell over the epoch's minibatches (null in frame 0).
//         tsne: mean t-SNE KL over them (null in frame 0 and when the term is off).
//     { type: 'metrics', runId, trustworthiness, k }
//     { type: 'preservation', runId, values, mean, k }
//         The same functions (src/metrics.js), data and k as the other tabs.
//         All cells count, held-out ones included.
//     { type: 'error', runId, message }
//
// TensorFlow.js is loaded here and nowhere else, the first time a run starts,
// so the other tabs never download it (1.1 MB).
//
// Memory: the model is 31,000 numbers. A training step holds a handful of
// B x B float32 tensors for the t-SNE term (1 MB each at B = 512), all freed
// by the step. Scoring holds two N x N matrices of doubles, as in worker.js.

import { mulberry32, randn } from './tsne.js';
import { scoreAndReport } from './metrics.js';
import {
  DEFAULTS, useTensorFlow, isTsneLossWritten, batchP, createModel, disposeModel,
  trainStep, klWeight, embedAll, scaleInput, splitHoldOut, shuffleInPlace,
} from './scvis.js';
import { createRunControl, readMatrix } from './runControl.js';

// The one runtime dependency of the page, pinned to an exact version. The
// "fesm" file is the library as a single ES module, which a module worker
// can import directly.
const TF_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.fesm.min.js';
const HOLD_OUT_FRACTION = 0.1;  // share of the cells set aside by holdOut
// Values of the renderer's per-point style buffer (STYLE in src/renderer.js;
// not imported, because the renderer is page code and this is a worker).
const STYLE_DOT = 0, STYLE_RING = 1, STYLE_HIDDEN = 2;

// Survives between runs: the cells in the two layouts the run needs.
//   X      N rows of doubles, as tsne.js wants them (for P and for scoring)
//   scaled Float32Array(N * D), divided by the largest |value| (for the networks)
const cache = { X: null, scaled: null };

createRunControl({
  setData(message) {
    cache.X = null; cache.scaled = null;
    cache.X = readMatrix(message);
    cache.scaled = scaleInput(message.values).scaled;
  },
  run,
});

// TensorFlow.js itself, loaded once per worker. The Node tests put the npm
// package on the global beforehand (a worker in Node cannot import from a
// URL); in the browser it comes from the CDN.
let library = null;
async function tensorFlow() {
  if (library) return library;
  if (globalThis.tf) {
    library = globalThis.tf;
  } else {
    try {
      library = await import(TF_URL);
    } catch (err) {
      // Offline, or the CDN is blocked: say that, not the browser's
      // "Failed to fetch dynamically imported module". Nothing is cached, so
      // Restart tries the download again.
      throw new Error(`Could not load TensorFlow.js from cdn.jsdelivr.net, which the scvis tab needs (${err.message}). The other tabs do not use it.`);
    }
  }
  return library;
}

// Start the backend that was asked for, or fall back to the CPU one. Returns
// the name of the backend that is running.
async function startBackend(tf, wanted) {
  for (const name of wanted === 'cpu' ? ['cpu'] : [wanted, 'cpu']) {
    try {
      if (await tf.setBackend(name)) {      // false: this backend cannot start here
        await tf.ready();
        return name;
      }
    } catch {
      // setBackend can also throw (no WebGL context at all): try the next one.
    }
  }
  throw new Error('TensorFlow.js could not start a backend in this browser.');
}

// One whole run. Returns early, saying nothing, whenever a checkpoint reports
// that the run has been cancelled.
async function run(options, control) {
  if (!cache.X) throw new Error('No data has been sent to the worker yet.');
  const X = cache.X;
  const N = X.length;
  const D = X[0].length;
  const settings = checkSettings(options, N);

  // Phase 'building': the library (a download, the first time), the backend,
  // and the networks.
  control.status('building');
  if (!(await control.checkpoint())) return;
  const tf = await tensorFlow();
  const backend = await startBackend(tf, settings.backend);
  if (!(await control.checkpoint())) return;    // cancelled while the library was loading
  useTensorFlow(tf);

  // Is the t-SNE term there to use? If tsneLossOnBatch is a stub, train a
  // plain variational autoencoder and say so.
  const tsneWritten = isTsneLossWritten();
  const tsneWeight = tsneWritten ? settings.tsneWeight : 0;
  let note = `TensorFlow.js backend: ${backend}.`;
  if (backend !== settings.backend) note = `TensorFlow.js backend: ${backend} (${settings.backend} could not start in this worker, so training is slower).`;
  if (!tsneWritten) note += ' t-SNE term off: tsneLossOnBatch not written yet.';

  // Who trains and who is held out.
  const { train, held } = splitHoldOut(N, settings.holdOut ? HOLD_OUT_FRACTION : 0, settings.seed);
  const B = Math.min(settings.batchSize, train.length);     // cells per minibatch
  if (tsneWeight > 0 && !(settings.perplexity > 1 && settings.perplexity < B / 3)) {
    throw new RangeError(`perplexity must be between 1 and a third of the minibatch (${(B / 3).toFixed(1)}), got ${settings.perplexity}`);
  }

  const model = createModel({ inputDim: D, seed: settings.seed, learningRate: settings.learningRate, latentDim: settings.dims });
  try {
    const Y = await trainModel(control, model, { X, train, held, B, tsneWeight, note, settings });
    if (!Y) return;                             // cancelled
    await score(control, X, Y, settings.dims);
  } finally {
    disposeModel(model);                        // also when cancelled or failed: tensors are not garbage collected
  }
}

// Phase 'training'. Returns the final positions as doubles (for scoring), or
// null if the run was cancelled.
async function trainModel(control, model, { X, train, held, B, tsneWeight, note, settings }) {
  const N = X.length;
  const D = model.inputDim;
  const scaled = cache.scaled;
  const { epochs, perplexity, l2, seed } = settings;

  // Its own random stream (the seed with its bits scrambled), so shuffles and
  // noise do not replay the numbers the weights were drawn from.
  const rng = mulberry32((seed ^ 0x9e3779b9) >>> 0);
  const order = train.slice();                  // the training cells, reshuffled every epoch
  // One minibatch's buffers, allocated once and refilled every step.
  const dims = model.latentDim;
  const batch = { x: new Float32Array(B * D), noise: new Float32Array(B * dims), P: null };
  const batchRows = new Array(B);               // the same cells as rows of doubles, for batchP

  control.status('training', 0, note);
  if (held.length > 0) postStyles(control, N, held, STYLE_HIDDEN);   // "new" cells are not shown until they are mapped
  let positions = embedAll(model, scaled);      // frame 0: what the untrained network draws
  control.post({ type: 'frame', iter: 0, positions, dims, elbo: null, tsne: null }, [positions.buffer]);
  if (!(await control.checkpoint())) return null;

  let iteration = 0;                            // training steps so far, over all epochs
  let final = null;
  for (let epoch = 1; epoch <= epochs; epoch++) {
    shuffleInPlace(order, rng);
    let elboSum = 0, tsneSum = 0, steps = 0;

    // Consecutive slices of the shuffled list. The cells left over at the
    // end (fewer than B) sit this epoch out, as in the reference code; the
    // next shuffle gives them another chance.
    for (let from = 0; from + B <= order.length; from += B) {
      for (let r = 0; r < B; r++) {
        const cell = order[from + r];
        batch.x.set(scaled.subarray(cell * D, (cell + 1) * D), r * D);   // row r of the minibatch
        batchRows[r] = X[cell];
      }
      for (let t = 0; t < batch.noise.length; t++) batch.noise[t] = randn(rng);   // the noise of the reparameterization trick
      // The same P as the t-SNE tab, on these B cells (skipped when the term is off).
      batch.P = tsneWeight > 0 ? batchP(batchRows, perplexity) : null;

      iteration += 1;
      const result = trainStep(model, batch, { tsneWeight, l2, klWeight: klWeight(iteration, D) });
      if (!Number.isFinite(result.loss)) {
        throw new Error(`Training diverged in epoch ${epoch}: the loss became ${result.loss}. Try a smaller t-SNE weight.`);
      }
      elboSum += result.elbo;
      if (result.tsne !== null) tsneSum += result.tsne;
      steps += 1;
      if (!(await control.checkpoint())) return null;       // between steps: pause and stop answer within one step
    }

    // One frame per epoch: the encoder's means for every cell.
    positions = embedAll(model, scaled);
    if (epoch === epochs) final = Float64Array.from(positions);   // kept for scoring: the frame's buffer is about to be transferred
    control.post({
      type: 'frame', iter: epoch, positions, dims,
      elbo: steps > 0 ? elboSum / steps : null,
      tsne: steps > 0 && tsneWeight > 0 ? tsneSum / steps : null,
    }, [positions.buffer]);
    control.status('training', epoch / epochs);
    if (!(await control.checkpoint())) return null;
  }

  // "Map new cells": the held-out cells were placed by the encoder in every
  // frame (it never needed to train on them); now show them, as rings.
  if (held.length > 0) postStyles(control, N, held, STYLE_RING);
  return final;
}

// Send the per-point styles: `style` for the held-out cells, a dot for the rest.
function postStyles(control, N, held, style) {
  const styles = new Uint8Array(N).fill(STYLE_DOT);
  for (let h = 0; h < held.length; h++) styles[held[h]] = style;
  control.post({ type: 'styles', styles }, [styles.buffer]);
}

// The options of a 'start' message with the defaults filled in, checked.
// Throws a RangeError that names the option and the value it got.
function checkSettings(options, N) {
  const settings = { holdOut: false, backend: 'webgl', dims: 2 };
  for (const name of Object.keys(DEFAULTS)) settings[name] = DEFAULTS[name];
  for (const name of Object.keys(settings)) if (options[name] !== undefined) settings[name] = options[name];

  const { epochs, tsneWeight, perplexity, batchSize, learningRate, l2, seed, holdOut, backend } = settings;
  if (!(Number.isInteger(epochs) && epochs > 0)) throw new RangeError(`epochs must be a positive integer, got ${epochs}`);
  if (!(Number.isFinite(tsneWeight) && tsneWeight >= 0)) throw new RangeError(`the t-SNE weight must be a number that is not negative, got ${tsneWeight}`);
  if (!(Number.isFinite(perplexity) && perplexity > 1)) throw new RangeError(`perplexity must be a number above 1, got ${perplexity}`);
  if (!(Number.isInteger(batchSize) && batchSize >= 2)) throw new RangeError(`the minibatch size must be an integer of at least 2, got ${batchSize}`);
  if (!(Number.isFinite(learningRate) && learningRate > 0)) throw new RangeError(`the learning rate must be a positive number, got ${learningRate}`);
  if (!(Number.isFinite(l2) && l2 >= 0)) throw new RangeError(`the L2 penalty must be a number that is not negative, got ${l2}`);
  if (!Number.isInteger(seed)) throw new RangeError(`seed must be an integer, got ${seed}`);
  if (typeof holdOut !== 'boolean') throw new RangeError(`holdOut must be true or false, got ${JSON.stringify(holdOut)}`);
  if (backend !== 'webgl' && backend !== 'cpu') throw new RangeError(`backend must be 'webgl' or 'cpu', got ${JSON.stringify(backend)}`);
  if (settings.dims !== 2 && settings.dims !== 3) throw new RangeError(`dims must be 2 or 3, got ${JSON.stringify(settings.dims)}`);
  if (N < 4) throw new RangeError(`scvis needs at least 4 cells, got ${N}`);
  return settings;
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
