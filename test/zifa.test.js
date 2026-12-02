// Tests for src/zifa.js. The equations cited are those of the paper's
// Additional file 1 (Pierson & Yau 2015, Supplementary Methods).
//
// Where the code takes a shortcut (it never forms the paper's (K + G) x
// (K + G) Gaussian, and never visits a zero entry), the test does it the
// paper's long way on a tiny example and compares.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  DEFAULTS, normalizeCounts, initParams, factorAnalysis, dropoutProbability, updateLambda,
  createEStep, beginEStep, eStepRows, finishEStep, eStep, zeroEntryMoments,
  mStep, logLikelihood, runZIFA, hasConverged,
} from '../src/zifa.js';
import { parseCsr } from '../src/data.js';
import { mulberry32, randn } from '../src/tsne.js';

// dropoutProbability and updateLambda are stubs for the author to write
// (src/zifa.js), so the tests that need them are marked `todo`: they run and
// fail, and node --test reports a failing todo test without counting it as a
// failure. Once a function is written and its tests pass, delete its TODO
// from each of them.
const TODO_DROPOUT = { todo: 'dropoutProbability is still a stub in src/zifa.js' };
const TODO_LAMBDA = { todo: 'updateLambda is still a stub in src/zifa.js' };

// Is updateLambda still the stub? Only used to skip the one test that checks
// what happens WHILE it is.
const LAMBDA_STUBBED = (() => {
  try { updateLambda({ sumEx2Zero: 1 }, { values: Float64Array.from([1, 2]) }, 0.1); return false; } catch (err) { return err.message === 'TODO: implement'; }
})();

const close = (a, b, tolerance, what = '') => assert.ok(Math.abs(a - b) <= tolerance, `${what} ${a} is not within ${tolerance} of ${b}`);
const dataFile = (name) => new URL(`../data/${name}`, import.meta.url);


/**********************************************
 *                  Helpers                   *
 **********************************************/

// A dense matrix (rows of numbers) as the sparse layout normalizeCounts
// returns: only the non-zero entries are stored.
function toSparse(rows) {
  const indptr = [0], indices = [], values = [];
  for (const row of rows) {
    row.forEach((value, j) => { if (value !== 0) { indices.push(j); values.push(value); } });
    indptr.push(indices.length);
  }
  return { n: rows.length, g: rows[0].length, indptr: Int32Array.from(indptr), indices: Int32Array.from(indices), values: Float64Array.from(values) };
}

// Draw data from the ZIFA model itself (paper Eq. 1-4) with known parameters.
function simulate({ N, G, K, lambda, seed }) {
  const rng = mulberry32(seed);
  const A = Float64Array.from({ length: G * K }, () => randn(rng));
  const mu = Float64Array.from({ length: G }, () => 3 + 0.5 * randn(rng));
  const sigma2 = Float64Array.from({ length: G }, () => (0.3 + 0.3 * rng()) ** 2);
  const Z = new Float64Array(N * K);
  const rows = [];
  for (let i = 0; i < N; i++) {
    for (let k = 0; k < K; k++) Z[i * K + k] = randn(rng);                    // Eq. 1
    const row = new Array(G);
    for (let j = 0; j < G; j++) {
      let x = mu[j] + Math.sqrt(sigma2[j]) * randn(rng);                      // Eq. 2
      for (let k = 0; k < K; k++) x += A[j * K + k] * Z[i * K + k];
      const dropped = rng() < Math.exp(-lambda * x * x);                      // Eq. 3: h = 1 with probability exp(-lambda x^2)
      row[j] = dropped ? 0 : x;                                               // Eq. 4
    }
    rows.push(row);
  }
  return { rows, Y: toSparse(rows), Z, params: { g: G, k: K, A, mu, sigma2, lambda } };
}

// How well does one 2D point cloud match another after the best rotation,
// reflection, uniform scaling and shift? 1 = exactly, 0 = not at all. For 2D
// clouds the sum of the singular values of the 2 x 2 cross-covariance M has
// the closed form sqrt(|M|_F^2 + 2 |det M|), so no SVD is needed.
function procrustesR2(P, Q) {
  const n = P.length / 2;
  const meanP = [0, 0], meanQ = [0, 0];
  for (let i = 0; i < n; i++) for (const d of [0, 1]) { meanP[d] += P[2 * i + d] / n; meanQ[d] += Q[2 * i + d] / n; }
  let m00 = 0, m01 = 0, m10 = 0, m11 = 0, pp = 0, qq = 0;
  for (let i = 0; i < n; i++) {
    const px = P[2 * i] - meanP[0], py = P[2 * i + 1] - meanP[1];
    const qx = Q[2 * i] - meanQ[0], qy = Q[2 * i + 1] - meanQ[1];
    m00 += px * qx; m01 += px * qy; m10 += py * qx; m11 += py * qy;
    pp += px * px + py * py; qq += qx * qx + qy * qy;
  }
  return (m00 * m00 + m01 * m01 + m10 * m10 + m11 * m11 + 2 * Math.abs(m00 * m11 - m01 * m10)) / (pp * qq);
}

// --- small dense linear algebra, for doing things the paper's way ---
const zeros = (rows, cols) => Array.from({ length: rows }, () => new Array(cols).fill(0));
const multiply = (X, Y) => X.map((row) => Y[0].map((_, j) => row.reduce((sum, value, k) => sum + value * Y[k][j], 0)));
const transpose = (X) => X[0].map((_, j) => X.map((row) => row[j]));
const pick = (X, rows, cols) => rows.map((i) => cols.map((j) => X[i][j]));
function inverse(X) {                      // Gauss-Jordan with partial pivoting
  const n = X.length;
  const M = X.map((row, i) => [...row, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
  for (let c = 0; c < n; c++) {
    let pivot = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[pivot][c])) pivot = r;
    [M[c], M[pivot]] = [M[pivot], M[c]];
    const scale = M[c][c];
    for (let j = 0; j < 2 * n; j++) M[c][j] /= scale;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const factor = M[r][c];
      for (let j = 0; j < 2 * n; j++) M[r][j] -= factor * M[c][j];
    }
  }
  return M.map((row) => row.slice(n));
}

// The E-step for ONE cell exactly as the paper writes it (Eq. 12-17): the
// joint Gaussian of (z, x) from the prior, conditioned on the non-zero
// entries, then multiplied by exp(-lambda x_0^2). Returns the mean and
// covariance of (z, x_0), and which genes the x_0 entries are.
function paperPosterior(params, row) {
  const { g: G, k: K, A, mu, sigma2, lambda } = params;
  const a = (j, k) => A[j * K + k];
  const size = K + G;
  // Eq. 12: prior mean (0, mu). Eq. 13: prior covariance [[I, A^T], [A, A A^T + W]].
  const priorMean = [...new Array(K).fill(0), ...mu];
  const prior = zeros(size, size);
  for (let k = 0; k < K; k++) prior[k][k] = 1;
  for (let j = 0; j < G; j++) {
    for (let k = 0; k < K; k++) { prior[K + j][k] = a(j, k); prior[k][K + j] = a(j, k); }
    for (let l = 0; l < G; l++) {
      let dot = 0;
      for (let k = 0; k < K; k++) dot += a(j, k) * a(l, k);
      prior[K + j][K + l] = dot + (j === l ? sigma2[j] : 0);
    }
  }
  const zeroGenes = [], plusGenes = [];
  row.forEach((y, j) => (y === 0 ? zeroGenes : plusGenes).push(j));
  const keep = [...Array.from({ length: K }, (_, k) => k), ...zeroGenes.map((j) => K + j)];   // z, then x_0
  const plus = plusGenes.map((j) => K + j);

  // Eq. 14-15: condition on x_+ = y_+.
  let condMean = keep.map((i) => [priorMean[i]]);
  let cond = pick(prior, keep, keep);
  if (plus.length > 0) {
    const gain = multiply(pick(prior, keep, plus), inverse(pick(prior, plus, plus)));
    const residual = plusGenes.map((j) => [row[j] - mu[j]]);
    condMean = condMean.map((value, i) => [value[0] + multiply([gain[i]], residual)[0][0]]);
    const correction = multiply(gain, pick(prior, plus, keep));
    cond = cond.map((r, i) => r.map((value, j) => value - correction[i][j]));
  }
  // Eq. 17: covariance (Sigma_c^-1 + 2 lambda I_x)^-1. Eq. 16: mean = that x Sigma_c^-1 mu_c.
  const condInverse = inverse(cond);
  const precision = condInverse.map((r, i) => r.map((value, j) => value + (i === j && i >= K ? 2 * lambda : 0)));
  const covariance = inverse(precision);
  const mean = multiply(covariance, multiply(condInverse, condMean)).map((r) => r[0]);
  return { mean, covariance, zeroGenes };
}

// A small example with every kind of cell: some zeros, no zeros, all zeros.
function tinyExample() {
  const K = 2, G = 6;
  const rng = mulberry32(5);
  const params = {
    g: G, k: K,
    A: Float64Array.from({ length: G * K }, () => 0.8 * randn(rng)),
    mu: Float64Array.from({ length: G }, () => 1.5 + rng()),
    sigma2: Float64Array.from({ length: G }, () => 0.2 + rng()),
    lambda: 0.15,
  };
  const rows = [
    [2.1, 0, 1.4, 0, 0, 3.0],
    [0, 0, 0, 0, 0, 0],                    // every gene a zero
    [1.2, 2.2, 0.7, 2.9, 1.1, 0.4],        // no zeros
    [0, 1.9, 0, 0, 2.5, 0],
    [3.3, 0, 0, 0, 0, 0],
  ];
  return { K, G, params, rows, Y: toSparse(rows) };
}


/**********************************************
 *              normalizeCounts               *
 **********************************************/

test('normalizeCounts: log2(1 + counts per 10,000) for the first G genes, zeros not stored', () => {
  // 3 cells x 4 genes; library sizes are over ALL genes, so they are given.
  const counts = {
    nRows: 3, nCols: 4,
    indptr: Uint32Array.from([0, 2, 2, 5]),
    indices: Uint16Array.from([0, 3, 0, 1, 2]),
    data: Uint16Array.from([5, 1, 2, 7, 4]),
  };
  const librarySize = [1000, 500, 2000];
  const Y = normalizeCounts(counts, librarySize, 3);     // gene 3 is cut off
  assert.equal(Y.n, 3);
  assert.equal(Y.g, 3);
  assert.deepEqual(Array.from(Y.indptr), [0, 1, 1, 4]);
  assert.deepEqual(Array.from(Y.indices), [0, 0, 1, 2]);
  const expected = [[5, 1000], [2, 2000], [7, 2000], [4, 2000]].map(([count, total]) => Math.log2(1 + (count / total) * 1e4));
  Y.values.forEach((value, at) => close(value, expected[at], 1e-12, `entry ${at}`));
  assert.ok(Y.values instanceof Float64Array && Y.indptr instanceof Int32Array);

  assert.equal(normalizeCounts(counts, librarySize, 4).values.length, 5, 'all four genes: every entry kept');
  assert.throws(() => normalizeCounts(counts, librarySize, 5), /genes must be an integer from 1 to 4, got 5/);
  assert.throws(() => normalizeCounts(counts, [1000, 500], 3), /expected 3 library sizes, got 2/);
});

// The committed data, as the ZIFA tab uses it.
function realData(genes = 500) {
  const file = readFileSync(dataFile('counts2000.bin'));
  const counts = parseCsr(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
  const { librarySize } = JSON.parse(readFileSync(dataFile('genes2000.json'), 'utf8'));
  return normalizeCounts(counts, librarySize, genes);
}

test('normalizeCounts on the committed counts: 2,638 cells, 500 genes, 178,045 non-zero entries', () => {
  const Y = realData();
  assert.equal(Y.n, 2638);
  assert.equal(Y.g, 500);
  assert.equal(Y.values.length, 178045);       // the number data/README.md gives for the first 500 columns
  assert.ok(Y.values.every((value) => value > 0), 'a stored value is never 0');
  assert.ok(Y.indices.every((gene) => gene < 500));
});


/**********************************************
 *                 initParams                 *
 **********************************************/

test('initParams: a factor analysis fit (its fixed-point property holds), and a positive lambda', () => {
  const { Y, rows } = simulate({ N: 300, G: 40, K: 2, lambda: 0.1, seed: 1 });
  const params = initParams(Y, 2, 42);
  assert.equal(params.g, 40);
  assert.equal(params.k, 2);
  assert.equal(params.A.length, 80);
  assert.equal(params.mu.length, 40);
  assert.equal(params.sigma2.length, 40);
  assert.ok(params.A.every(Number.isFinite) && params.sigma2.every((v) => v > 0));
  assert.ok(params.lambda > 0 && Number.isFinite(params.lambda));

  for (let j = 0; j < 40; j++) {
    const column = rows.map((row) => row[j]);
    const mean = column.reduce((sum, v) => sum + v, 0) / 300;
    const variance = column.reduce((sum, v) => sum + (v - mean) ** 2, 0) / 300;
    close(params.mu[j], mean, 1e-9, `mu[${j}]: the mean over all cells, zeros counted as 0`);
    // At a maximum-likelihood factor analysis fit, the model reproduces every
    // gene's variance exactly: sum_k a_jk^2 + sigma_j^2 = var_j. The EM stops
    // a little short of the exact maximum (when its likelihood gains less
    // than 0.01), hence the 1%.
    const modelled = params.A[2 * j] ** 2 + params.A[2 * j + 1] ** 2 + params.sigma2[j];
    close(modelled, variance, 1e-2 * variance, `gene ${j}: a_j . a_j + sigma_j^2`);
  }

  assert.deepEqual(initParams(Y, 2, 42), params, 'the same seed gives the same start');
  assert.throws(() => initParams(Y, 40, 42), /K must be an integer from 1 to G - 1 \(39\)/);
});

test('initParams: the starting lambda is the curve fit of zero fraction against mean expression', () => {
  // Zero fractions that follow exp(-lambda m^2) exactly must give lambda back.
  // 200 cells, 30 genes: gene j is non-zero in the first count_j cells, always with value m_j.
  const lambda = 0.08, N = 200, G = 30;
  const means = Array.from({ length: G }, (_, j) => 1 + j * 0.1);
  const counts = means.map((m) => Math.round(N * (1 - Math.exp(-lambda * m * m))));
  const rows = Array.from({ length: N }, (_, i) => means.map((m, j) => (i < counts[j] ? m : 0)));
  const fitted = initParams(toSparse(rows), 2, 1).lambda;
  close(fitted, lambda, 0.002, 'lambda');     // off only by the rounding of the counts to whole cells
});

test('initParams on the real counts starts where the reference code starts', () => {
  const params = initParams(realData(), 2, 42);
  // ZIFA.initializeParams (github.com/epierson9/ZIFA) on the same Y gives
  // lambda = 0.019855 and noise variances from 0.00712 to 4.926.
  close(params.lambda, 0.019855, 2e-4, 'starting lambda');
  close(Math.min(...params.sigma2), 0.00712, 1e-4, 'smallest sigma^2');
  close(Math.max(...params.sigma2), 4.926, 0.02, 'largest sigma^2');
});

// log N(y_i | mu, A A^T + Psi) summed over the cells, the textbook way: the
// G x G covariance matrix, its inverse and its determinant.
function factorAnalysisLogLikelihood(rows, { A, mu, sigma2 }, K) {
  const G = mu.length, N = rows.length;
  const C = zeros(G, G);
  for (let j = 0; j < G; j++) {
    for (let l = 0; l < G; l++) {
      for (let k = 0; k < K; k++) C[j][l] += A[j * K + k] * A[l * K + k];
    }
    C[j][j] += sigma2[j];
  }
  // log det by Cholesky: C = L L^T, log det = 2 sum log L_jj.
  const L = zeros(G, G);
  let logDet = 0;
  for (let j = 0; j < G; j++) {
    for (let l = 0; l <= j; l++) {
      let sum = C[j][l];
      for (let p = 0; p < l; p++) sum -= L[j][p] * L[l][p];
      L[j][l] = j === l ? Math.sqrt(sum) : sum / L[l][l];
    }
    logDet += 2 * Math.log(L[j][j]);
  }
  const Cinv = inverse(C);
  let quadratic = 0;
  for (const row of rows) {
    const centered = row.map((y, j) => y - mu[j]);
    for (let j = 0; j < G; j++) for (let l = 0; l < G; l++) quadratic += centered[j] * Cinv[j][l] * centered[l];
  }
  return -0.5 * N * (G * Math.log(2 * Math.PI) + logDet) - 0.5 * quadratic;
}

test('factorAnalysis climbs from its start to a fixed point, and reports the Gaussian log-likelihood', () => {
  const G = 25, K = 2, N = 200;
  const { Y, rows } = simulate({ N, G, K, lambda: 0.1, seed: 2 });
  const sums = { count: new Float64Array(G), sumY: new Float64Array(G), sumY2: new Float64Array(G) };
  for (let at = 0; at < Y.values.length; at++) {
    sums.count[Y.indices[at]] += 1; sums.sumY[Y.indices[at]] += Y.values[at]; sums.sumY2[Y.indices[at]] += Y.values[at] ** 2;
  }
  const rng = mulberry32(3);
  const start = {
    g: G, k: K,
    A: Float64Array.from({ length: G * K }, () => 0.3 * randn(rng)),
    mu: sums.sumY.map((total) => total / N),
    sigma2: new Float64Array(G).fill(1),
  };
  const fitted = factorAnalysis(Y, start, sums);
  assert.ok(fitted.iterations > 1 && fitted.iterations < 1000, `${fitted.iterations} iterations`);

  // The likelihood it reports is the likelihood of the parameters it returns...
  const dense = factorAnalysisLogLikelihood(rows, fitted, K);
  close(fitted.logLikelihood, dense, 1e-8 * Math.abs(dense), 'log-likelihood');
  // ...which is higher than the start's...
  assert.ok(dense > factorAnalysisLogLikelihood(rows, start, K) + 1, 'the fit is better than the start');
  // ...and a fixed point: refitting from the answer stops at once, no higher.
  const again = factorAnalysis(Y, { g: G, k: K, ...fitted }, sums);
  assert.ok(again.iterations <= 1, `${again.iterations} more iterations`);
  assert.ok(Math.abs(again.logLikelihood - fitted.logLikelihood) < 0.01);
});


/**********************************************
 *      dropoutProbability (YOU WRITE)        *
 **********************************************/

test('dropoutProbability is exp(-lambda x^2): 1 at x = 0, falling as |x| grows', TODO_DROPOUT, () => {
  assert.equal(dropoutProbability(0, 0.3), 1);
  close(dropoutProbability(2, 0.1), Math.exp(-0.4), 1e-15);
  close(dropoutProbability(-2, 0.1), Math.exp(-0.4), 1e-15, 'x and -x drop out alike');
  close(dropoutProbability(1.5, 0.05), Math.exp(-0.05 * 2.25), 1e-15);
  assert.ok(dropoutProbability(1, 0.2) > dropoutProbability(2, 0.2) && dropoutProbability(2, 0.2) > dropoutProbability(3, 0.2));
  assert.ok(dropoutProbability(2, 0.1) > dropoutProbability(2, 0.5), 'a larger lambda drops less');
});

test('dropoutProbability predicts the zero fraction of data simulated from the model', TODO_DROPOUT, () => {
  // One gene, no latent structure: x ~ Normal(2, 0.5^2), dropped with exp(-lambda x^2).
  const rng = mulberry32(8);
  const lambda = 0.2, draws = 40000;
  let zeros = 0, expected = 0;
  for (let i = 0; i < draws; i++) {
    const x = 2 + 0.5 * randn(rng);
    expected += dropoutProbability(x, lambda) / draws;
    if (rng() < Math.exp(-lambda * x * x)) zeros += 1;
  }
  close(zeros / draws, expected, 0.01, 'fraction of zeros');
});


/**********************************************
 *                  The E-step                *
 **********************************************/

test("eStep gives the paper's posterior (Eq. 14-17, evaluated with explicit matrix inverses)", () => {
  const { K, G, params, rows, Y } = tinyExample();
  const stats = eStep(params, Y);
  const sums = { Z: new Array(K).fill(0), ZZ: new Array(K * K).fill(0), X: new Array(G).fill(0), X2: new Array(G).fill(0), XZ: new Array(G * K).fill(0), zeroX2: 0 };

  rows.forEach((row, i) => {
    const { mean, covariance, zeroGenes } = paperPosterior(params, row);
    const Ez = mean.slice(0, K);
    const Ezz = [];
    for (let k = 0; k < K; k++) for (let l = 0; l < K; l++) Ezz.push(covariance[k][l] + Ez[k] * Ez[l]);

    // E[z] for the cell.
    for (let k = 0; k < K; k++) close(stats.Ez[i * K + k], Ez[k], 1e-10, `cell ${i}: E[z][${k}]`);

    // Each zero entry's moments, read off the paper's joint Gaussian, against
    // the closed forms of step 3.
    zeroGenes.forEach((j, at) => {
      const moments = zeroEntryMoments(params, Ez, Ezz, j);
      const x = mean[K + at];
      close(moments.x, x, 1e-10, `cell ${i}, gene ${j}: E[x]`);
      close(moments.x2, x * x + covariance[K + at][K + at], 1e-10, `cell ${i}, gene ${j}: E[x^2]`);
      for (let k = 0; k < K; k++) close(moments.xz[k], x * Ez[k] + covariance[K + at][k], 1e-10, `cell ${i}, gene ${j}: E[x z][${k}]`);
      sums.X[j] += x; sums.X2[j] += x * x + covariance[K + at][K + at]; sums.zeroX2 += x * x + covariance[K + at][K + at];
      for (let k = 0; k < K; k++) sums.XZ[j * K + k] += x * Ez[k] + covariance[K + at][k];
    });
    // The observed entries enter the M-step's sums as themselves.
    row.forEach((y, j) => {
      if (y === 0) return;
      sums.X[j] += y; sums.X2[j] += y * y;
      for (let k = 0; k < K; k++) sums.XZ[j * K + k] += y * Ez[k];
    });
    for (let k = 0; k < K; k++) sums.Z[k] += Ez[k];
    for (let t = 0; t < K * K; t++) sums.ZZ[t] += Ezz[t];
  });

  // The sums the E-step hands to the M-step, which it builds without ever
  // visiting a zero entry, against the same sums built entry by entry.
  sums.Z.forEach((value, k) => close(stats.sumZ[k], value, 1e-10, `sumZ[${k}]`));
  sums.ZZ.forEach((value, t) => close(stats.sumZZ[t], value, 1e-10, `sumZZ[${t}]`));
  sums.X.forEach((value, j) => close(stats.sumX[j], value, 1e-10, `sumX[${j}]`));
  sums.X2.forEach((value, j) => close(stats.sumX2[j], value, 1e-10, `sumX2[${j}]`));
  sums.XZ.forEach((value, t) => close(stats.sumXZ[t], value, 1e-10, `sumXZ[${t}]`));
  close(stats.sumEx2Zero, sums.zeroX2, 1e-10, 'sumEx2Zero');
});

test('the E-step in slices of cells gives exactly the E-step in one call', () => {
  const { Y, params } = simulate({ N: 150, G: 30, K: 2, lambda: 0.1, seed: 3 });
  const whole = eStep(params, Y);
  const work = createEStep(Y, 2);
  for (let repeat = 0; repeat < 2; repeat++) {       // twice: the buffers are reused cleanly
    beginEStep(work, params);
    for (let from = 0; from < 150; from += 64) eStepRows(work, from, Math.min(150, from + 64));
    const sliced = finishEStep(work);
    for (const name of ['Ez', 'sumZ', 'sumZZ', 'sumX', 'sumXZ', 'sumX2']) assert.deepEqual(sliced[name], whole[name], name);
    assert.equal(sliced.sumEx2Zero, whole.sumEx2Zero);
    assert.equal(sliced.logLikelihood, whole.logLikelihood);
  }
  assert.equal(whole.Ez.length, 300);
  assert.equal(whole.params, params, 'the statistics remember which parameters they were taken under');
});

test('the one-dimensional integral behind the E-step: a Gaussian times exp(-lambda x^2)', () => {
  // integral of Normal(x | m, s2) exp(-lambda x^2) dx = sqrt(d) exp(-lambda d m^2), d = 1 / (1 + 2 lambda s2),
  // and under that weight x has mean d m and variance d s2. Checked on a grid.
  const m = 1.3, s2 = 0.7, lambda = 0.25, step = 1e-3;
  let total = 0, first = 0, second = 0;
  for (let x = -15; x <= 15; x += step) {
    const weight = Math.exp(-((x - m) ** 2) / (2 * s2)) / Math.sqrt(2 * Math.PI * s2) * Math.exp(-lambda * x * x) * step;
    total += weight; first += weight * x; second += weight * x * x;
  }
  const d = 1 / (1 + 2 * lambda * s2);
  close(total, Math.sqrt(d) * Math.exp(-lambda * d * m * m), 1e-9, 'the integral');
  close(first / total, d * m, 1e-9, 'the mean of x');
  close(second / total - (first / total) ** 2, d * s2, 1e-9, 'the variance of x');
});

test('logLikelihood is log p(Y | parameters): it matches a numerical integral over the latent plane', () => {
  const { K, params, rows, Y } = tinyExample();
  const { A, mu, sigma2, lambda } = params;
  // log p(y_i) = log of the integral over z of p(z) x prod_j p(y_ij | z), on a grid.
  // For a zero entry p(y = 0 | z) is the one-dimensional integral of the test above.
  const cellLogLik = (row) => {
    const step = 0.02;
    let total = 0;
    for (let z0 = -7; z0 <= 7; z0 += step) {
      for (let z1 = -7; z1 <= 7; z1 += step) {
        let logDensity = -0.5 * (z0 * z0 + z1 * z1) - Math.log(2 * Math.PI);
        for (let j = 0; j < row.length; j++) {
          const m = A[j * K] * z0 + A[j * K + 1] * z1 + mu[j];
          if (row[j] === 0) {
            const d = 1 / (1 + 2 * lambda * sigma2[j]);
            logDensity += 0.5 * Math.log(d) - lambda * d * m * m;
          } else {
            logDensity += -0.5 * Math.log(2 * Math.PI * sigma2[j]) - ((row[j] - m) ** 2) / (2 * sigma2[j]) + Math.log(1 - Math.exp(-lambda * row[j] ** 2));
          }
        }
        total += Math.exp(logDensity) * step * step;
      }
    }
    return Math.log(total);
  };
  const expected = rows.reduce((sum, row) => sum + cellLogLik(row), 0);
  close(logLikelihood(params, Y), expected, 1e-6 * Math.abs(expected), 'log-likelihood');
  assert.equal(eStep(params, Y).logLikelihood, logLikelihood(params, Y));
});


/**********************************************
 *                  The M-step                *
 **********************************************/

test("mStep solves the paper's equations for A and mu (Eq. 18-19) and sigma^2 (Eq. 23)", () => {
  const { K, G, params, rows, Y } = tinyExample();
  const stats = eStep(params, Y);
  const next = mStep(stats, Y);
  const N = rows.length;
  assert.equal(next.A.length, G * K);
  assert.ok(next.sigma2.every((v) => v > 0));

  // Eq. 18-19 are the normal equations of a regression per gene:
  //   (sum E[z z^T]) a_j + (sum E[z]) mu_j = sum E[x_j z]      and      (sum E[z]) . a_j + N mu_j = sum E[x_j].
  for (let j = 0; j < G; j++) {
    for (let k = 0; k < K; k++) {
      let left = stats.sumZ[k] * next.mu[j];
      for (let l = 0; l < K; l++) left += stats.sumZZ[k * K + l] * next.A[j * K + l];
      close(left, stats.sumXZ[j * K + k], 1e-9, `gene ${j}: the equation for a_j${k}`);
    }
    let left = N * next.mu[j];
    for (let k = 0; k < K; k++) left += stats.sumZ[k] * next.A[j * K + k];
    close(left, stats.sumX[j], 1e-9, `gene ${j}: the equation for mu_j`);
  }

  // Eq. 23, summed entry by entry with the paper's posterior:
  //   sigma_j^2 = (1/N) sum_i E[(x_ij - m_ij)^2],   m_ij = a_j . z_i + mu_j with the NEW a_j, mu_j.
  const sigma2 = new Array(G).fill(0);
  rows.forEach((row) => {
    const { mean, covariance, zeroGenes } = paperPosterior(params, row);
    const Ez = mean.slice(0, K);
    const Ezz = [];
    for (let k = 0; k < K; k++) for (let l = 0; l < K; l++) Ezz.push(covariance[k][l] + Ez[k] * Ez[l]);
    for (let j = 0; j < G; j++) {
      const a = [next.A[j * K], next.A[j * K + 1]], m = next.mu[j];
      const Em = a[0] * Ez[0] + a[1] * Ez[1] + m;                                   // E[m_ij]
      let Em2 = m * m + 2 * m * (a[0] * Ez[0] + a[1] * Ez[1]);                      // E[m_ij^2]
      for (let k = 0; k < K; k++) for (let l = 0; l < K; l++) Em2 += a[k] * Ezz[k * K + l] * a[l];
      if (row[j] !== 0) {
        sigma2[j] += (row[j] ** 2 - 2 * row[j] * Em + Em2) / N;
      } else {
        const at = zeroGenes.indexOf(j);
        const x = mean[K + at];
        const Ex2 = x * x + covariance[K + at][K + at];
        let Exm = m * x;                                                            // E[x_ij m_ij]
        for (let k = 0; k < K; k++) Exm += a[k] * (x * Ez[k] + covariance[K + at][k]);
        sigma2[j] += (Ex2 - 2 * Exm + Em2) / N;
      }
    }
  });
  sigma2.forEach((value, j) => close(next.sigma2[j], value, 1e-9, `sigma^2 of gene ${j}`));
});

test('while updateLambda is a stub, mStep keeps lambda and says so', { skip: !LAMBDA_STUBBED && 'updateLambda has been written' }, () => {
  const { params, Y } = tinyExample();
  const next = mStep(eStep(params, Y), Y);
  assert.equal(next.lambda, params.lambda);
  assert.equal(next.lambdaUpdated, false);
});


/**********************************************
 *        updateLambda (YOU WRITE)            *
 **********************************************/

// The objective updateLambda maximizes: the lambda terms of the expected
// complete-data log-likelihood.
function lambdaObjective(lambda, sumEx2Zero, values) {
  let q = -lambda * sumEx2Zero;
  for (const y of values) q += Math.log(-Math.expm1(-lambda * y * y));
  return q;
}

test('updateLambda returns the maximum of its objective', TODO_LAMBDA, () => {
  const rng = mulberry32(9);
  for (const [sumEx2Zero, count] of [[40, 200], [500, 300], [3, 50]]) {
    const values = Float64Array.from({ length: count }, () => 0.5 + 3 * rng());
    for (const start of [0.001, 0.05, 2]) {              // wherever it starts from
      const found = updateLambda({ sumEx2Zero }, { values }, start);
      assert.ok(found > 0 && Number.isFinite(found));
      const best = lambdaObjective(found, sumEx2Zero, values);
      // Nothing nearby is better, and nothing on a coarse scan of 1e-6 .. 1e3 is better either.
      for (const factor of [0.99, 0.999, 1.001, 1.01]) assert.ok(lambdaObjective(found * factor, sumEx2Zero, values) <= best + 1e-9, `lambda x ${factor} is better`);
      for (let exponent = -6; exponent <= 3; exponent += 0.05) assert.ok(lambdaObjective(10 ** exponent, sumEx2Zero, values) <= best + 1e-9, `lambda = 1e${exponent.toFixed(2)} is better`);
    }
  }
});

test('with updateLambda, mStep moves lambda and the likelihood still never falls', TODO_LAMBDA, () => {
  const { Y } = simulate({ N: 200, G: 30, K: 2, lambda: 0.1, seed: 4 });
  let params = { ...initParams(Y, 2, 1), lambda: 0.5 };   // start lambda far from the truth
  let previous = -Infinity;
  for (let iteration = 0; iteration < 15; iteration++) {
    const stats = eStep(params, Y);
    assert.ok(stats.logLikelihood >= previous - 1e-8 * Math.abs(stats.logLikelihood), `iteration ${iteration}: the likelihood fell`);
    previous = stats.logLikelihood;
    params = mStep(stats, Y);
    assert.equal(params.lambdaUpdated, true);
  }
  assert.ok(Math.abs(params.lambda - 0.1) < Math.abs(0.5 - 0.1), `lambda moved toward the truth: ${params.lambda}`);
});


/**********************************************
 *                   runZIFA                  *
 **********************************************/

test('the likelihood never decreases across EM iterations', () => {
  for (const seed of [1, 2]) {
    const { Y } = simulate({ N: 300, G: 40, K: 2, lambda: 0.1, seed });
    const { logLikelihoods, iterations } = runZIFA(Y, 2, { maxIter: 60 });
    assert.equal(logLikelihoods.length, iterations + 1);
    for (let t = 1; t < logLikelihoods.length; t++) {
      const slack = 1e-8 * Math.abs(logLikelihoods[t]);
      assert.ok(logLikelihoods[t] >= logLikelihoods[t - 1] - slack, `seed ${seed}, iteration ${t}: ${logLikelihoods[t - 1]} -> ${logLikelihoods[t]}`);
    }
    assert.ok(logLikelihoods.at(-1) > logLikelihoods[0], 'and it does rise');
  }
});

test('parameter recovery: the latent positions come back up to a rotation (Procrustes R^2 > 0.9)', () => {
  const { Y, Z } = simulate({ N: 300, G: 40, K: 2, lambda: 0.1, seed: 1 });
  const run = runZIFA(Y, 2, { maxIter: 100 });
  assert.equal(run.Z.length, 600);
  assert.ok(run.Z.every(Number.isFinite));
  const r2 = procrustesR2(run.Z, Z);
  assert.ok(r2 > 0.9, `Procrustes R^2 between the recovered and the true latent positions: ${r2.toFixed(4)}`);
});

test('parameter recovery: lambda comes back within 20%', TODO_LAMBDA, () => {
  const { Y, params } = simulate({ N: 300, G: 40, K: 2, lambda: 0.1, seed: 1 });
  const run = runZIFA(Y, 2, { maxIter: 200 });
  assert.equal(run.lambdaUpdated, true);
  assert.ok(Math.abs(run.params.lambda - params.lambda) / params.lambda < 0.2, `lambda ${run.params.lambda.toFixed(4)}, simulated with ${params.lambda}`);
});

test('runZIFA: same seed same result, onIteration sees every E-step and can stop the run', () => {
  const { Y } = simulate({ N: 120, G: 20, K: 2, lambda: 0.1, seed: 6 });
  const first = runZIFA(Y, 2, { maxIter: 12, tol: 0 });
  assert.equal(first.iterations, 12, 'tol 0: runs to maxIter');
  assert.equal(first.converged, false);
  assert.deepEqual(runZIFA(Y, 2, { maxIter: 12, tol: 0 }).Z, first.Z);

  const seen = [];
  runZIFA(Y, 2, { maxIter: 5, tol: 0, onIteration: (Ez, iteration, value) => { seen.push([iteration, Ez.length, Number.isFinite(value)]); } });
  assert.deepEqual(seen, [0, 1, 2, 3, 4, 5].map((iteration) => [iteration, 240, true]));
  let calls = 0;
  const stopped = runZIFA(Y, 2, { maxIter: 50, onIteration: () => ++calls < 3 });
  assert.equal(calls, 3);
  assert.equal(stopped.iterations, 2);

  const settled = runZIFA(Y, 2, { maxIter: 2000, tol: 1e-4 });
  assert.equal(settled.converged, true);
  assert.ok(settled.iterations < 2000);
});

test('hasConverged: the last gain is below tol times the size of the log-likelihood', () => {
  assert.equal(hasConverged([], 1e-6), false);
  assert.equal(hasConverged([-1000], 1e-6), false);
  assert.equal(hasConverged([-1000, -999], 1e-6), false);
  assert.equal(hasConverged([-1000, -999, -998.9995], 1e-6), true);    // gained 0.0005 < 1e-6 x 998.9995
  assert.equal(hasConverged([-1000, -1000], 0), false, 'tol 0 never stops');
  assert.equal(DEFAULTS.k, 2);
  assert.equal(DEFAULTS.genes, 500);
});


/**********************************************
 *     The real data, and the reference       *
 **********************************************/

const reference = JSON.parse(readFileSync(dataFile('reference_v2.json'), 'utf8'));
const atTestCells = (Z) => Float64Array.from(reference.indices.flatMap((i) => [Z[2 * i], Z[2 * i + 1]]));

test('on the real counts, 20 EM iterations land near the reference latent (Procrustes R^2 > 0.8)', { skip: !reference.zifa && 'reference_v2.json has no zifa entry' }, (t) => {
  // 20 iterations because that is where the reference stopped: block_ZIFA
  // caps EM at 20, well short of convergence, so more iterations here would
  // (correctly) move on from its answer.
  const Y = realData(reference.zifa.genes);
  const started = performance.now();
  const run = runZIFA(Y, 2, { maxIter: 20, tol: 0 });
  const seconds = (performance.now() - started) / 1000;
  const r2 = procrustesR2(atTestCells(run.Z), Float64Array.from(reference.zifa.latent.flat()));
  t.diagnostic(`ZIFA, N = 2,638, G = 500, K = 2: ${(seconds / 21 * 1000).toFixed(1)} ms per EM iteration (21 E-steps, 20 M-steps, ${seconds.toFixed(2)} s with the start); Procrustes R^2 vs the reference latent ${r2.toFixed(4)}`);
  assert.ok(r2 > 0.8, `Procrustes R^2 ${r2.toFixed(4)}`);
  for (let i = 1; i < run.logLikelihoods.length; i++) {
    assert.ok(run.logLikelihoods[i] >= run.logLikelihoods[i - 1] - 1e-8 * Math.abs(run.logLikelihoods[i]), `iteration ${i}: the likelihood fell`);
  }
});

test('with updateLambda, 20 iterations reproduce the reference: its latent (R^2 > 0.99) and its lambda (within 1%)', { ...TODO_LAMBDA, skip: !reference.zifa && 'reference_v2.json has no zifa entry' }, () => {
  const run = runZIFA(realData(reference.zifa.genes), 2, { maxIter: 20, tol: 0 });
  assert.equal(run.lambdaUpdated, true);
  const r2 = procrustesR2(atTestCells(run.Z), Float64Array.from(reference.zifa.latent.flat()));
  assert.ok(r2 > 0.99, `Procrustes R^2 ${r2.toFixed(4)}`);
  assert.ok(Math.abs(run.params.lambda - reference.zifa.decay_coef) / reference.zifa.decay_coef < 0.01,
    `lambda ${run.params.lambda.toFixed(5)}, the reference has ${reference.zifa.decay_coef.toFixed(5)}`);
});

test('time per EM iteration at N = 2,638, G = 500 (printed, not asserted)', (t) => {
  const Y = realData();
  const params = initParams(Y, 2, 42);
  const work = createEStep(Y, 2);
  let current = params;
  const started = performance.now();
  let eSeconds = 0;
  const ROUNDS = 30;
  for (let round = 0; round < ROUNDS; round++) {
    const before = performance.now();
    const stats = eStep(current, Y, work);
    eSeconds += (performance.now() - before) / 1000;
    current = mStep(stats, Y);
  }
  const seconds = (performance.now() - started) / 1000;
  t.diagnostic(`ZIFA: ${(1000 * seconds / ROUNDS).toFixed(2)} ms per EM iteration (E-step ${(1000 * eSeconds / ROUNDS).toFixed(2)} ms, M-step ${(1000 * (seconds - eSeconds) / ROUNDS).toFixed(2)} ms${LAMBDA_STUBBED ? ', lambda update not written' : ''})`);
  assert.ok(current.A.every(Number.isFinite));
});
