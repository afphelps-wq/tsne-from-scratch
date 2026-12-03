// ZIFA with K = 3 latent dimensions: the 3D picture of the ZIFA tab. The
// model (Pierson & Yau 2015) has K as a parameter, and every K x K system in
// src/zifa.js is solved by a Cholesky factorization written for any K; these
// tests run it with K = 3 on data simulated from the model itself.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { initParams, runZIFA, eStep } from '../src/zifa.js';
import { mulberry32, randn } from '../src/tsne.js';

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

// How well does one point cloud match another after the best rotation,
// reflection, uniform scaling and shift? 1 = exactly, 0 = not at all.
// R^2 = (sum of the singular values of M)^2 / (|P|^2 |Q|^2), M = P^T Q the
// cross-covariance of the centered clouds (Gower & Dijksterhuis 2004,
// "Procrustes Problems", ch. 4). The singular values are the square roots
// of the eigenvalues of M^T M, found here with Jacobi rotations.
function procrustesR2(P, Q, d) {
  const n = P.length / d;
  const meanP = new Array(d).fill(0), meanQ = new Array(d).fill(0);
  for (let i = 0; i < n; i++) for (let c = 0; c < d; c++) { meanP[c] += P[d * i + c] / n; meanQ[c] += Q[d * i + c] / n; }
  const M = Array.from({ length: d }, () => new Array(d).fill(0));
  let pp = 0, qq = 0;
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < d; a++) {
      const p = P[d * i + a] - meanP[a];
      pp += p * p;
      qq += (Q[d * i + a] - meanQ[a]) ** 2;
      for (let b = 0; b < d; b++) M[a][b] += p * (Q[d * i + b] - meanQ[b]);
    }
  }
  const S = Array.from({ length: d }, (_, a) => Array.from({ length: d }, (_, b) => M.reduce((sum, row) => sum + row[a] * row[b], 0)));
  for (let sweep = 0; sweep < 50; sweep++) {                // cyclic Jacobi on the symmetric S = M^T M
    for (let a = 0; a < d; a++) for (let b = a + 1; b < d; b++) {
      if (Math.abs(S[a][b]) < 1e-300) continue;
      const theta = (S[b][b] - S[a][a]) / (2 * S[a][b]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < d; k++) { const x = S[k][a], y = S[k][b]; S[k][a] = c * x - s * y; S[k][b] = s * x + c * y; }
      for (let k = 0; k < d; k++) { const x = S[a][k], y = S[b][k]; S[a][k] = c * x - s * y; S[b][k] = s * x + c * y; }
    }
  }
  let nuclear = 0;
  for (let a = 0; a < d; a++) nuclear += Math.sqrt(Math.max(0, S[a][a]));
  return (nuclear * nuclear) / (pp * qq);
}

test('the Procrustes score: 1 for a rotated, scaled, shifted copy, low for an unrelated cloud', () => {
  const rng = mulberry32(2);
  const P = Float64Array.from({ length: 300 }, () => randn(rng));
  const angle = 0.7, c = Math.cos(angle), s = Math.sin(angle);
  const Q = new Float64Array(300);
  for (let i = 0; i < 100; i++) {
    const [x, y, z] = [P[3 * i], P[3 * i + 1], P[3 * i + 2]];
    Q[3 * i] = 2 * (c * x - s * y) + 5; Q[3 * i + 1] = 2 * (s * x + c * y) - 1; Q[3 * i + 2] = -2 * z + 3;   // rotation, a reflection, scale, shift
  }
  assert.ok(Math.abs(procrustesR2(P, Q, 3) - 1) < 1e-9);
  const R = Float64Array.from({ length: 300 }, () => randn(rng));
  assert.ok(procrustesR2(P, R, 3) < 0.2);
});

test('K = 3: the latent positions come back up to a rotation (Procrustes R^2 > 0.9), and lambda too', () => {
  const { Y, Z, params } = simulate({ N: 400, G: 60, K: 3, lambda: 0.1, seed: 1 });
  const run = runZIFA(Y, 3, { maxIter: 200 });
  assert.equal(run.Z.length, 1200);
  assert.ok(run.Z.every(Number.isFinite));
  const r2 = procrustesR2(run.Z, Z, 3);
  assert.ok(r2 > 0.9, `Procrustes R^2 between the recovered and the true latent positions: ${r2.toFixed(4)}`);
  assert.ok(Math.abs(run.params.lambda - params.lambda) / params.lambda < 0.2, `lambda ${run.params.lambda.toFixed(4)}, simulated with ${params.lambda}`);
  // EM never lowers the likelihood, in 3D as in 2D.
  for (let t = 1; t < run.logLikelihoods.length; t++) {
    assert.ok(run.logLikelihoods[t] >= run.logLikelihoods[t - 1] - 1e-6 * Math.abs(run.logLikelihoods[t - 1]), `iteration ${t}`);
  }
});

test('K = 3: the start has three loadings per gene and the E-step three coordinates per cell', () => {
  const { Y } = simulate({ N: 80, G: 20, K: 3, lambda: 0.1, seed: 4 });
  const params = initParams(Y, 3, 42);
  assert.equal(params.k, 3);
  assert.equal(params.A.length, 60);
  assert.ok(params.A.every(Number.isFinite) && params.lambda > 0);
  const stats = eStep(params, Y);
  assert.equal(stats.Ez.length, 240);
  assert.ok(stats.Ez.every(Number.isFinite) && Number.isFinite(stats.logLikelihood));
  // The three latent axes carry different information: not all the same column.
  const column = (c) => Array.from({ length: 80 }, (_, i) => stats.Ez[3 * i + c]);
  assert.notDeepEqual(column(0), column(1));
  assert.notDeepEqual(column(1), column(2));
});
