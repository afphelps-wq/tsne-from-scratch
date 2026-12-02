// Tests for src/scvis.js on TensorFlow.js's CPU backend (the plain npm
// package: run `npm install` once). The CPU backend is slow but exact and
// deterministic, which is what a test wants; the page uses WebGL.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULTS, ENCODER_LAYERS, DECODER_LAYERS, LATENT_DIM,
  useTensorFlow, batchP, tsneLossOnBatch, createModel, disposeModel, encode, decode,
  studentLogLikelihood, elbo, klWeight, trainStep, embedAll,
  scaleInput, splitHoldOut, shuffled, shuffleInPlace, isTsneLossWritten,
} from '../src/scvis.js';
import {
  computeP, symmetrize, computeQ, klDivergence, gradient, mulberry32, randn,
} from '../src/tsne.js';

// Without the dev dependency there is nothing to test with: skip, and say why.
const tf = await import('@tensorflow/tfjs').catch(() => null);
const NEEDS_TF = tf ? {} : { skip: '@tensorflow/tfjs is not installed: run npm install' };
if (tf) {
  await tf.setBackend('cpu');
  await tf.ready();
  useTensorFlow(tf);
}

// tsneLossOnBatch is a stub for the author to write (src/scvis.js), so the
// tests that call it are marked `todo`: they run and fail, and node --test
// reports a failing todo test without counting it as a failure. Once the
// function is written and they pass, delete TODO from each of them.
const TODO = { ...NEEDS_TF, todo: 'tsneLossOnBatch is still a stub in src/scvis.js' };

// Is it still the stub? Only used to skip the one test that checks what
// happens WHILE it is a stub.
const STUBBED = tf ? !isTsneLossWritten() : false;

const close = (a, b, tolerance, what = '') => assert.ok(Math.abs(a - b) <= tolerance, `${what} ${a} is not within ${tolerance} of ${b}`);

// N cells in D dimensions in three well-separated blobs; cell i is in blob i % 3.
function blobs(N, D, seed) {
  const rng = mulberry32(seed);
  return Array.from({ length: N }, (_, i) =>
    Float64Array.from({ length: D }, (_, column) => (column === i % 3 ? 6 : 0) + randn(rng)));
}
// The same cells as the flat float32 layout of data/pca50.bin, scaled for the networks.
const flatten = (rows) => scaleInput(Float32Array.from(rows.flatMap((row) => Array.from(row)))).scaled;
// Standard normal numbers for the reparameterization trick.
function noiseFor(B, rng) {
  return Float32Array.from({ length: B * LATENT_DIM }, () => randn(rng));
}


/**********************************************
 *                   batchP                   *
 **********************************************/

test('batchP is the P of the t-SNE tab, computed on the minibatch', () => {
  const B = 60;
  const X = blobs(B, 8, 1);
  const P = batchP(X, 10);
  assert.ok(P instanceof Float32Array);
  assert.equal(P.length, B * B);

  const reference = symmetrize(computeP(X, 10));    // tsne.js, start to finish
  let sum = 0;
  for (let i = 0; i < B; i++) {
    assert.equal(P[i * B + i], 0, `diagonal entry ${i}`);
    for (let j = 0; j < B; j++) {
      assert.equal(P[i * B + j], Math.fround(reference[i][j]), `entry (${i}, ${j})`);   // the same number, as float32
      assert.equal(P[i * B + j], P[j * B + i], 'symmetric');
      sum += P[i * B + j];
    }
  }
  close(sum, 1, 1e-5, 'sum of all entries');
});

test('batchP rejects a perplexity the minibatch is too small for', () => {
  const X = blobs(30, 4, 2);
  assert.throws(() => batchP(X, 10), /perplexity must be between 1 and B\/3 \(10\.0\) for a minibatch of 30 cells, got 10/);
  assert.throws(() => batchP(X, 1), /perplexity must be between 1/);
  assert.equal(batchP(X, 9).length, 900);
});


/**********************************************
 *      tsneLossOnBatch (YOU WRITE)           *
 **********************************************/

// A 20-point example: P from 20 cells in three blobs, and a 2D layout that is
// neither perfect nor random (the first two columns plus noise).
function tsneExample() {
  const B = 20;
  const X = blobs(B, 6, 3);
  const rows = symmetrize(computeP(X, 5));
  const rng = mulberry32(4);
  const Y = Float64Array.from({ length: 2 * B }, (_, at) => 0.4 * X[at >> 1][at % 2] + 0.5 * randn(rng));
  return { B, rows, P: batchP(X, 5), Y };
}

test('tsneLossOnBatch matches klDivergence from tsne.js on a 20-point example (within 1e-5)', TODO, () => {
  const { B, rows, P, Y } = tsneExample();
  const { num, Z } = computeQ(Y);
  const expected = klDivergence(rows, num, Z);
  const value = tf.tidy(() => {
    const loss = tsneLossOnBatch(tf.tensor2d(P, [B, B]), tf.tensor2d(Float32Array.from(Y), [B, 2]));
    assert.equal(loss.size, 1, 'a scalar');
    return loss.dataSync()[0];
  });
  assert.ok(expected > 0.1, 'the example has a real cost to match');
  close(value, expected, 1e-5, 'KL(P || Q)');
});

test('tsneLossOnBatch has the right gradient: finite differences, and the formula in tsne.js', TODO, () => {
  const { B, rows, P, Y } = tsneExample();
  const Ptensor = tf.tensor2d(P, [B, B]);
  const grad = tf.tidy(() => tf.grad((z) => tsneLossOnBatch(Ptensor, z))(tf.tensor2d(Float32Array.from(Y), [B, 2])).dataSync());
  Ptensor.dispose();
  assert.equal(grad.length, 2 * B);

  // The cost as tsne.js computes it, in doubles, to difference numerically.
  const cost = (layout) => { const { num, Z } = computeQ(layout); return klDivergence(rows, num, Z); };
  const h = 1e-5;
  for (const at of [0, 1, 7, 18, 2 * B - 1]) {
    const up = Y.slice(), down = Y.slice();
    up[at] += h; down[at] -= h;
    const numeric = (cost(up) - cost(down)) / (2 * h);
    close(grad[at], numeric, 1e-4 * (1 + Math.abs(numeric)), `d KL / d y[${at}]`);
  }
  // And every component against the closed form 4 sum_j (p - q) w (y_i - y_j).
  const { num, Z } = computeQ(Y);
  const exact = gradient(rows, num, Z, Y);
  for (let at = 0; at < 2 * B; at++) close(grad[at], exact[at], 1e-4 * (1 + Math.abs(exact[at])), `gradient[${at}]`);
});

test('tsneLossOnBatch is 0 when Q equals P, and ignores entries of P that are 0', TODO, () => {
  // Three points at the corners of an equilateral triangle: every q_ij is 1/6.
  const z = tf.tensor2d([0, 0, 1, 0, 0.5, Math.sqrt(3) / 2], [3, 2]);
  const sixth = 1 / 6;
  const uniform = tf.tensor2d([0, sixth, sixth, sixth, 0, sixth, sixth, sixth, 0], [3, 3]);
  // All of P on one pair: the other entries are exactly 0 and must add nothing (not NaN).
  const onePair = tf.tensor2d([0, 0.5, 0, 0.5, 0, 0, 0, 0, 0], [3, 3]);
  const [same, sparse] = tf.tidy(() => [tsneLossOnBatch(uniform, z).dataSync()[0], tsneLossOnBatch(onePair, z).dataSync()[0]]);
  tf.dispose([z, uniform, onePair]);
  close(same, 0, 1e-6, 'KL(P || P)');
  close(sparse, Math.log(0.5 / sixth), 1e-5, 'KL with a sparse P');   // 2 x 0.5 x log(0.5 / (1/6)) = log 3
});

test('while tsneLossOnBatch is a stub, isTsneLossWritten() says so', { ...NEEDS_TF, skip: NEEDS_TF.skip || (!STUBBED && 'tsneLossOnBatch has been written') }, () => {
  assert.equal(isTsneLossWritten(), false);
  assert.throws(() => tsneLossOnBatch(null, null), /TODO: implement/);
});


/**********************************************
 *                 The model                  *
 **********************************************/

test('createModel builds the paper\'s layer sizes, and the same seed gives the same weights', NEEDS_TF, () => {
  assert.deepEqual(ENCODER_LAYERS, [128, 64, 32]);
  assert.deepEqual(DECODER_LAYERS, [32, 32, 32, 64, 128]);
  assert.equal(LATENT_DIM, 2);

  const D = 50;
  const model = createModel({ inputDim: D, seed: 7 });
  const shapes = (layers) => layers.map(({ W, b }) => [W.shape, b.shape]);
  assert.deepEqual(shapes(model.encoder), [[[50, 128], [128]], [[128, 64], [64]], [[64, 32], [32]]]);
  assert.deepEqual(shapes([model.zMean, model.zLogVar]), [[[32, 2], [2]], [[32, 2], [2]]]);
  assert.deepEqual(shapes(model.decoder), [[[2, 32], [32]], [[32, 32], [32]], [[32, 32], [32]], [[32, 64], [64]], [[64, 128], [128]]]);
  assert.deepEqual(shapes([model.xLoc, model.xVar]), [[[128, 50], [50]], [[128, 50], [50]]]);
  assert.deepEqual(model.dof.shape, [50]);
  assert.equal(model.variables.length, 2 * 12 + 1, '12 layers of W and b, plus the degrees of freedom');
  assert.equal(model.weights.length, 12, 'the L2 penalty covers the 12 weight matrices');

  // Starting values: truncated normal with std sqrt(2 / fan_in), biases 0.1, dof 1.
  const first = model.encoder[0].W.dataSync();
  const std = Math.sqrt(2 / 50);
  assert.ok(first.every((w) => Math.abs(w) <= 2 * std + 1e-6), 'no weight beyond 2 standard deviations');
  const spread = Math.sqrt(first.reduce((sum, w) => sum + w * w, 0) / first.length);
  assert.ok(spread > 0.7 * std && spread < std, `spread ${spread} for a truncated normal of std ${std}`);
  assert.ok(model.encoder[0].b.dataSync().every((b) => Math.abs(b - 0.1) < 1e-7));
  assert.ok(model.dof.dataSync().every((nu) => nu === 1));

  const again = createModel({ inputDim: D, seed: 7 });
  const other = createModel({ inputDim: D, seed: 8 });
  model.variables.forEach((variable, at) => assert.deepEqual(again.variables[at].dataSync(), variable.dataSync(), `variable ${at}`));
  assert.notDeepEqual(other.encoder[0].W.dataSync(), first);
  for (const each of [model, again, other]) disposeModel(each);
});

test('encode and decode return the shapes and ranges the rest relies on', NEEDS_TF, () => {
  const D = 12, B = 9;
  const model = createModel({ inputDim: D, seed: 1 });
  tf.tidy(() => {
    const x = tf.tensor2d(flatten(blobs(B, D, 5)), [B, D]);
    const { zMean, zLogVar } = encode(model, x);
    assert.deepEqual(zMean.shape, [B, 2]);
    assert.deepEqual(zLogVar.shape, [B, 2]);
    assert.ok(zLogVar.dataSync().every((v) => v >= Math.log(1e-6) - 1e-4 && v <= Math.log(1e10) + 1e-4));

    const { loc, variance } = decode(model, zMean);
    assert.deepEqual(loc.shape, [B, D]);
    assert.deepEqual(variance.shape, [B, D]);
    assert.ok(variance.dataSync().every((v) => v >= 1e-6 && v <= 1e10), 'a variance is positive and bounded');
  });
  disposeModel(model);
});

test('studentLogLikelihood is the log of the Student-t density, summed over dimensions', NEEDS_TF, () => {
  // Closed forms of the normalizing constant Gamma((nu+1)/2) / (Gamma(nu/2) sqrt(nu pi)):
  //   nu = 1 (Cauchy): 1 / pi        nu = 2: 1 / (2 sqrt 2)        nu = 3: 2 / (pi sqrt 3)
  const constants = { 1: 1 / Math.PI, 2: 1 / (2 * Math.SQRT2), 3: 2 / (Math.PI * Math.sqrt(3)) };
  const density = (x, mu, variance, nu) =>
    Math.log(constants[nu]) - 0.5 * Math.log(variance) - ((nu + 1) / 2) * Math.log(1 + (x - mu) ** 2 / (nu * variance));

  const xs = [0.3, -1.2, 2.5], mus = [0.1, 0.4, -0.3], variances = [0.5, 2, 0.01], nus = [1, 2, 3];
  const expected = xs.reduce((sum, x, d) => sum + density(x, mus[d], variances[d], nus[d]), 0);
  const value = tf.tidy(() => studentLogLikelihood(
    tf.tensor2d([xs, xs]), tf.tensor2d([mus, mus]), tf.tensor2d([variances, variances]), tf.tensor1d(nus),
  ).dataSync());
  assert.equal(value.length, 2, 'one value per cell');
  close(value[0], expected, 1e-4 * Math.abs(expected), 'log p');
  assert.equal(value[1], value[0]);

  // The whole allowed range of nu, against a density integrated numerically:
  // a probability density must integrate to 1.
  for (const nu of [0.1, 0.5, 5, 10]) {
    const grid = Float32Array.from({ length: 4001 }, (_, i) => -40 + i * 0.02);
    const logs = tf.tidy(() => studentLogLikelihood(
      tf.tensor2d(grid, [grid.length, 1]), tf.zeros([grid.length, 1]), tf.ones([grid.length, 1]), tf.tensor1d([nu]),
    ).dataSync());
    let inside = 0;
    for (const value of logs) inside += Math.exp(value) * 0.02;
    // The mass beyond +-40 is known in closed form only asymptotically; for
    // nu >= 5 it is negligible, so the grid must hold everything.
    if (nu >= 5) close(inside, 1, 2e-3, `nu = ${nu}: integral of the density`);
    else assert.ok(inside > 0.2 && inside < 1, `nu = ${nu}: integral ${inside} (heavy tails reach past the grid)`);
  }
});

test('elbo = log-likelihood - KL, one value per cell, and KL matches its closed form', NEEDS_TF, () => {
  const D = 10, B = 8;
  const model = createModel({ inputDim: D, seed: 3 });
  tf.tidy(() => {
    const x = tf.tensor2d(flatten(blobs(B, D, 6)), [B, D]);
    const noise = tf.tensor2d(noiseFor(B, mulberry32(1)), [B, 2]);
    const parts = elbo(model, x, noise);
    for (const name of ['elbo', 'logLikelihood', 'kl']) assert.deepEqual(parts[name].shape, [B], name);
    assert.deepEqual(parts.zMean.shape, [B, 2]);

    const value = parts.elbo.dataSync(), logLikelihood = parts.logLikelihood.dataSync(), kl = parts.kl.dataSync();
    const mean = parts.zMean.dataSync(), logVar = parts.zLogVar.dataSync();
    for (let n = 0; n < B; n++) {
      close(value[n], logLikelihood[n] - kl[n], 1e-4, `cell ${n}: elbo`);
      // KL[N(m, s^2) || N(0, 1)] = (m^2 + s^2 - log s^2 - 1) / 2, summed over the 2 latent dimensions.
      let expected = 0;
      for (let d = 0; d < 2; d++) expected += 0.5 * (mean[2 * n + d] ** 2 + Math.exp(logVar[2 * n + d]) - logVar[2 * n + d] - 1);
      close(kl[n], expected, 1e-5, `cell ${n}: KL`);
      assert.ok(kl[n] >= -1e-6, 'a KL divergence is never negative');
    }
  });
  disposeModel(model);
});

test('klWeight is the reference code\'s schedule: D / iteration, never below 0.1', () => {
  assert.equal(klWeight(1, 50), 50);
  assert.equal(klWeight(50, 50), 1);
  assert.equal(klWeight(250, 50), 0.2);
  assert.equal(klWeight(500, 50), 0.1);
  assert.equal(klWeight(100000, 50), 0.1);
});


/**********************************************
 *                  Training                  *
 **********************************************/

// Train a fresh model on three blobs for `steps` steps, without the t-SNE
// term (so this runs while tsneLossOnBatch is a stub), and return every
// step's result plus the final picture.
function trainBlobs({ seed, steps, klWeight: weight = 1 }) {
  const N = 96, D = 8;
  const X = flatten(blobs(N, D, 11));
  const model = createModel({ inputDim: D, seed });
  const rng = mulberry32(seed + 1000);
  const history = [];
  for (let step = 0; step < steps; step++) {
    history.push(trainStep(model, { x: X, noise: noiseFor(N, rng), P: null }, { tsneWeight: 0, klWeight: weight }));
  }
  const positions = embedAll(model, X);
  disposeModel(model);
  return { history, positions };
}

test('the loss decreases over 200 steps on 3 synthetic blobs', { ...NEEDS_TF, timeout: 120000 }, () => {
  const { history, positions } = trainBlobs({ seed: 5, steps: 200 });
  assert.ok(history.every((step) => Number.isFinite(step.loss) && Number.isFinite(step.elbo)), 'every step is finite');
  assert.ok(history.every((step) => step.tsne === null), 'no t-SNE term was asked for');
  const mean = (steps, pick) => steps.reduce((sum, step) => sum + pick(step), 0) / steps.length;
  const firstLoss = mean(history.slice(0, 20), (step) => step.loss), lastLoss = mean(history.slice(-20), (step) => step.loss);
  const firstElbo = mean(history.slice(0, 20), (step) => step.elbo), lastElbo = mean(history.slice(-20), (step) => step.elbo);
  assert.ok(lastLoss < firstLoss - 1, `the loss went from ${firstLoss.toFixed(2)} to ${lastLoss.toFixed(2)}`);
  assert.ok(lastElbo > firstElbo + 1, `the ELBO went from ${firstElbo.toFixed(2)} to ${lastElbo.toFixed(2)}`);
  assert.equal(positions.length, 2 * 96);
  assert.ok(positions.every(Number.isFinite));
});

test('with the KL schedule the three blobs come apart in the picture', { ...NEEDS_TF, timeout: 120000 }, () => {
  // klWeight 0.1 is where the schedule settles; at that weight the latent
  // does not collapse and the blobs must be told apart.
  const { positions } = trainBlobs({ seed: 5, steps: 300, klWeight: 0.1 });
  const N = 96;
  let pure = 0;
  for (let i = 0; i < N; i++) {
    let nearest = -1, best = Infinity;
    for (let j = 0; j < N; j++) {
      if (j === i) continue;
      const d = (positions[2 * i] - positions[2 * j]) ** 2 + (positions[2 * i + 1] - positions[2 * j + 1]) ** 2;
      if (d < best) { best = d; nearest = j; }
    }
    if (nearest % 3 === i % 3) pure += 1;
  }
  assert.ok(pure / N > 0.9, `${pure} of ${N} cells have a nearest neighbor from their own blob`);
});

test('the same seed gives exactly the same training run on the CPU backend', { ...NEEDS_TF, timeout: 120000 }, () => {
  const first = trainBlobs({ seed: 9, steps: 15 });
  const again = trainBlobs({ seed: 9, steps: 15 });
  const other = trainBlobs({ seed: 10, steps: 15 });
  assert.deepEqual(again.history, first.history);
  assert.deepEqual(again.positions, first.positions);
  assert.notDeepEqual(other.positions, first.positions);
});

test('trainStep and embedAll do not leak tensors: the count is flat over 50 steps', { ...NEEDS_TF, timeout: 120000 }, () => {
  const N = 64, D = 8;
  const X = flatten(blobs(N, D, 12));
  const before = tf.memory().numTensors;
  const model = createModel({ inputDim: D, seed: 2 });
  const rng = mulberry32(3);
  const step = () => trainStep(model, { x: X, noise: noiseFor(N, rng), P: null }, { tsneWeight: 0 });

  step();                       // the first step lets Adam create its per-variable accumulators
  const afterFirst = tf.memory().numTensors;
  for (let i = 0; i < 50; i++) step();
  assert.equal(tf.memory().numTensors, afterFirst, 'numTensors grew during training');

  embedAll(model, X, 10);       // several passes
  assert.equal(tf.memory().numTensors, afterFirst, 'embedAll left tensors behind');

  disposeModel(model);
  assert.equal(tf.memory().numTensors, before, 'disposeModel releases everything the model owned');
});

test('trainStep with a t-SNE term reports it, lowers it, and still does not leak', { ...TODO, timeout: 120000 }, () => {
  const N = 90, D = 8;
  const rows = blobs(N, D, 13);
  const X = flatten(rows);
  const P = batchP(rows, 10);
  const model = createModel({ inputDim: D, seed: 4 });
  const rng = mulberry32(5);
  const step = () => trainStep(model, { x: X, noise: noiseFor(N, rng), P }, { tsneWeight: D, klWeight: 0.1 });

  const first = step();
  assert.ok(Number.isFinite(first.tsne) && first.tsne > 0, 'the KL of the t-SNE term is reported');
  const afterFirst = tf.memory().numTensors;
  let last = first;
  for (let i = 0; i < 60; i++) last = step();
  assert.equal(tf.memory().numTensors, afterFirst, 'numTensors grew during training');
  assert.ok(last.tsne < first.tsne, `the t-SNE term went from ${first.tsne} to ${last.tsne}`);
  disposeModel(model);
});

test('embedAll returns the encoder means for every cell, whatever the batch size', NEEDS_TF, () => {
  const N = 37, D = 6;
  const X = flatten(blobs(N, D, 14));
  const model = createModel({ inputDim: D, seed: 6 });
  const whole = embedAll(model, X);
  assert.ok(whole instanceof Float32Array);
  assert.equal(whole.length, 2 * N);
  const direct = tf.tidy(() => encode(model, tf.tensor2d(X, [N, D])).zMean.dataSync());
  assert.deepEqual(whole, direct);
  for (const batchSize of [1, 10, 36, 37, 1000]) assert.deepEqual(embedAll(model, X, batchSize), whole, `batch size ${batchSize}`);
  disposeModel(model);
});


/**********************************************
 *              Data handling                 *
 **********************************************/

test('scaleInput divides by the largest absolute value, and keeps the original', () => {
  const values = Float32Array.from([1, -8, 2, 4]);
  const { scaled, scale } = scaleInput(values);
  assert.equal(scale, 8);
  assert.deepEqual(Array.from(scaled), [0.125, -1, 0.25, 0.5]);
  assert.deepEqual(Array.from(values), [1, -8, 2, 4], 'the input array is not changed');
  assert.throws(() => scaleInput(new Float32Array(4)), /all zeros/);
});

test('splitHoldOut sets a seeded 10% aside: every cell once, the same split for the same seed', () => {
  const N = 2638;
  const { train, held } = splitHoldOut(N, 0.1, 42);
  assert.ok(train instanceof Int32Array && held instanceof Int32Array);
  assert.equal(held.length, 264);
  assert.equal(train.length, N - 264);
  const all = [...train, ...held].sort((a, b) => a - b);
  assert.deepEqual(all, Array.from({ length: N }, (_, i) => i), 'every cell is in exactly one of the two');
  assert.ok(held.every((cell, at) => at === 0 || cell > held[at - 1]), 'sorted');

  assert.deepEqual(splitHoldOut(N, 0.1, 42).held, held);
  assert.notDeepEqual(splitHoldOut(N, 0.1, 43).held, held);
  assert.equal(splitHoldOut(N, 0, 42).held.length, 0);
  assert.equal(splitHoldOut(N, 0, 42).train.length, N);
  assert.throws(() => splitHoldOut(N, 1, 42), /held-out fraction/);
});

test('shuffled and shuffleInPlace give seeded permutations', () => {
  const order = shuffled(100, mulberry32(1));
  assert.deepEqual(Array.from(order).sort((a, b) => a - b), Array.from({ length: 100 }, (_, i) => i));
  assert.deepEqual(shuffled(100, mulberry32(1)), order);
  assert.notDeepEqual(shuffled(100, mulberry32(2)), order);
  const again = order.slice();
  assert.equal(shuffleInPlace(again, mulberry32(3)), again, 'in place');
  assert.notDeepEqual(again, order);
  assert.deepEqual(Array.from(again).sort((a, b) => a - b), Array.from({ length: 100 }, (_, i) => i));
});

test('the defaults are the paper\'s', () => {
  assert.equal(DEFAULTS.batchSize, 512);
  assert.equal(DEFAULTS.learningRate, 0.01);
  assert.equal(DEFAULTS.perplexity, 10);
  assert.equal(DEFAULTS.l2, 0.001);
  assert.equal(DEFAULTS.tsneWeight, 50, 'alpha = the number of input dimensions');
});
