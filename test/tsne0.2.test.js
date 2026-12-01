import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  squaredDistances, computeP, symmetrize, computeQ, gradient, klDivergence,
  initY, knnIndices, trustworthiness, toRows, mulberry32, randn,
} from '../src/tsne.js';
import {
  entropyStats, findBetaNewton, computeP2, fusedGradient, stressConstants, cellStress,
  gridKnn, highDRanks, liveTrustworthiness, makeState, step2, runTSNE2,
} from '../src/tsne0.2.js';

function randomMatrix(N, D, seed) {
  const rand = mulberry32(seed);
  return Array.from({ length: N }, () => Array.from({ length: D }, () => rand()));
}
function clusters(N, D, K, seed, sep = 4) {
  const rng = mulberry32(seed);
  return Array.from({ length: N }, (_, i) =>
    Array.from({ length: D }, (_, d) => (d === i % K ? sep : 0) + randn(rng)));
}

// ---------------------------------------------------------------- high-D side

test('entropyStats matches the brute-force entropy and its slope', () => {
  const Dsq = squaredDistances(randomMatrix(50, 6, 1));
  for (const beta of [0.3, 1, 5]) {
    const { H, dH } = entropyStats(Dsq[3], 3, beta);
    // brute force H in bits
    let S = 0; const w = Dsq[3].map((d, j) => (j === 3 ? 0 : Math.exp(-beta * d)));
    for (const v of w) S += v;
    let Hb = 0; for (const v of w) if (v > 0) Hb -= (v / S) * Math.log2(v / S);
    assert.ok(Math.abs(H - Hb) < 1e-10, `H ${H} vs ${Hb}`);
    // finite-difference slope in ln(beta)
    const h = 1e-6;
    const fd = (entropyStats(Dsq[3], 3, beta * Math.exp(h)).H - entropyStats(Dsq[3], 3, beta * Math.exp(-h)).H) / (2 * h);
    assert.ok(Math.abs(dH - fd) < 1e-5, `dH ${dH} vs fd ${fd}`);
  }
});

test('computeP2: every row hits log2(perplexity), fewer passes than bisection', () => {
  const N = 200, perplexity = 30;
  const X = randomMatrix(N, 10, 42);
  const { Pcond, stats } = computeP2(squaredDistances(X), perplexity);
  const target = Math.log2(perplexity);
  for (let i = 0; i < N; i++) {
    let H = 0, sum = 0;
    for (let j = 0; j < N; j++) { const p = Pcond[i][j]; sum += p; if (p > 0) H -= p * Math.log2(p); }
    assert.ok(Math.abs(H - target) < 1e-4, `row ${i}: entropy ${H}`);
    assert.ok(Math.abs(sum - 1) < 1e-12, `row ${i} sums to ${sum}`);
    assert.equal(Pcond[i][i], 0);
  }
  assert.equal(stats.unconverged, 0);
  assert.ok(stats.meanEvals < 10, `meanEvals ${stats.meanEvals}`);
});

test('computeP2 agrees with computeP from tsne.js', () => {
  const X = randomMatrix(120, 8, 7);
  const A = computeP(X, 20), B = computeP2(squaredDistances(X), 20).Pcond;
  let maxDiff = 0;
  for (let i = 0; i < 120; i++) for (let j = 0; j < 120; j++) maxDiff = Math.max(maxDiff, Math.abs(A[i][j] - B[i][j]));
  // Both searches stop once the entropy is within 1e-5 bits, from different
  // sides, so the betas (and p) differ by about that much.
  assert.ok(maxDiff < 1e-5, `max |P - P2| = ${maxDiff}`);
});

test('warm start costs fewer passes than cold start', () => {
  const Dsq = squaredDistances(clusters(300, 10, 4, 3));
  const warm = computeP2(Dsq, 25, { warmStart: true }).stats.meanEvals;
  const cold = computeP2(Dsq, 25, { warmStart: false }).stats.meanEvals;
  assert.ok(warm < cold, `warm ${warm} vs cold ${cold}`);
});

test('findBetaNewton survives a row with no spread', () => {
  const dRow = new Float64Array([0, 1, 1, 1, 1, 1]);          // all neighbors equidistant
  const r = findBetaNewton(dRow, 0, Math.log2(2));
  assert.ok(Number.isFinite(r.beta));
  assert.equal(r.converged, false);                            // H is stuck at log2(5)
});

// ---------------------------------------------------------------- low-D side

test('fusedGradient equals computeQ + gradient from tsne.js', () => {
  const N = 80, X = clusters(N, 6, 3, 5);
  const P = symmetrize(computeP(X, 15));
  const Y = initY(N, 9); for (let k = 0; k < 2 * N; k++) Y[k] *= 1e4;   // O(1) spread
  for (const ex of [1, 12]) {
    const { num, Z } = computeQ(Y);
    const Gref = gradient(P, num, Z, Y, ex);
    const { G, Z: Z2 } = fusedGradient(P, Y, ex);
    assert.ok(Math.abs(Z - Z2) / Z < 1e-12);
    for (let k = 0; k < 2 * N; k++) assert.ok(Math.abs(G[k] - Gref[k]) <= 1e-12 * (1 + Math.abs(Gref[k])), `k=${k}: ${G[k]} vs ${Gref[k]}`);
  }
});

test('fusedGradient is the true gradient of KL (finite differences)', () => {
  const N = 30, X = clusters(N, 5, 3, 11);
  const P = symmetrize(computeP(X, 6));
  const Y = initY(N, 2); for (let k = 0; k < 2 * N; k++) Y[k] *= 1e4;
  const consts = stressConstants(P);
  const klAt = (Yv) => cellStress(P, Yv, consts).kl;
  const { G } = fusedGradient(P, Y, 1);
  const h = 1e-6;
  for (const k of [0, 7, 2 * N - 1]) {
    const Yp = Y.slice(), Ym = Y.slice();
    Yp[k] += h; Ym[k] -= h;
    const fd = (klAt(Yp) - klAt(Ym)) / (2 * h);
    assert.ok(Math.abs(G[k] - fd) < 1e-6 * (1 + Math.abs(fd)), `k=${k}: G ${G[k]} vs fd ${fd}`);
  }
});

test('cellStress sums to the KL from tsne.js', () => {
  const N = 70, X = clusters(N, 6, 3, 13);
  const P = symmetrize(computeP(X, 12));
  const Y = initY(N, 4); for (let k = 0; k < 2 * N; k++) Y[k] *= 1e4;
  const { num, Z } = computeQ(Y);
  const ref = klDivergence(P, num, Z);
  const { stress, kl } = cellStress(P, Y, stressConstants(P));
  assert.ok(Math.abs(kl - ref) < 1e-10 * (1 + ref), `${kl} vs ${ref}`);
  let s = 0; for (const v of stress) s += v;
  assert.ok(Math.abs(s - kl) < 1e-12 * (1 + kl));
});

// ------------------------------------------------------------- live metrics

test('gridKnn returns exactly what knnIndices returns', () => {
  const rand = mulberry32(21);
  // random cloud and a clustered layout (what a real embedding looks like)
  const flat = new Float64Array(2 * 300); for (let k = 0; k < flat.length; k++) flat[k] = rand() * 40 - 20;
  const rng = mulberry32(22);
  const clustered = new Float64Array(2 * 300);
  for (let i = 0; i < 300; i++) { const c = i % 4; clustered[2 * i] = (c % 2) * 30 + randn(rng); clustered[2 * i + 1] = Math.floor(c / 2) * 30 + randn(rng); }
  for (const Y of [flat, clustered]) {
    for (const k of [1, 5, 12]) {
      const ref = knnIndices(squaredDistances(toRows(Y)), k);
      const got = gridKnn(Y, k);
      for (let i = 0; i < 300; i++) assert.deepEqual(Array.from(got[i]), Array.from(ref[i]), `row ${i}, k=${k}`);
    }
  }
});

test('liveTrustworthiness equals trustworthiness from tsne.js', () => {
  const N = 150, X = randomMatrix(N, 7, 31);
  const Dh = squaredDistances(X);
  const rank = highDRanks(Dh);
  const Y = new Float64Array(2 * N); const rand = mulberry32(32); for (let k = 0; k < 2 * N; k++) Y[k] = rand();
  for (const k of [3, 10, 30]) {
    const ref = trustworthiness(Dh, squaredDistances(toRows(Y)), k);
    const { trust, knnPreserved } = liveTrustworthiness(Y, rank, k);
    assert.ok(Math.abs(trust - ref) < 1e-12, `k=${k}: ${trust} vs ${ref}`);
    assert.ok(knnPreserved >= 0 && knnPreserved <= 1);
  }
  // identity layout: perfect score
  const Yid = new Float64Array(2 * N); for (let i = 0; i < N; i++) { Yid[2 * i] = X[i][0]; Yid[2 * i + 1] = X[i][1]; }
  const rankId = highDRanks(squaredDistances(toRows(Yid)));
  assert.equal(liveTrustworthiness(Yid, rankId, 10).trust, 1);
});

test('highDRanks and gridKnn break ties exactly like knnIndices (duplicate cells)', () => {
  const N = 90, X = randomMatrix(N, 4, 33);
  for (const i of [5, 6, 7, 40]) X[i] = X[4].slice();          // five identical cells in high-D
  const Dh = squaredDistances(X);
  const rank = highDRanks(Dh);
  const order = knnIndices(Dh, N - 1);
  for (let i = 0; i < N; i++) for (let r = 0; r < N - 1; r++) assert.equal(rank[i * N + order[i][r]], r + 1, `row ${i}`);

  const Y = new Float64Array(2 * N); const rand = mulberry32(34); for (let k = 0; k < 2 * N; k++) Y[k] = rand();
  for (const i of [10, 11, 12]) { Y[2 * i] = Y[18]; Y[2 * i + 1] = Y[19]; }   // four coincident points in 2D
  const ref = knnIndices(squaredDistances(toRows(Y)), 6), got = gridKnn(Y, 6);
  for (let i = 0; i < N; i++) assert.deepEqual(Array.from(got[i]), Array.from(ref[i]), `row ${i}`);
  const exact = trustworthiness(Dh, squaredDistances(toRows(Y)), 6);
  assert.ok(Math.abs(liveTrustworthiness(Y, rank, 6).trust - exact) < 1e-12);
});

// --------------------------------------------------------------- optimizer

test('step2: exaggeration ends on a plateau, anneals, then runs late phase', () => {
  const N = 300, X = clusters(N, 10, 4, 41);
  const P = symmetrize(computeP(X, 25));
  const state = makeState(P, initY(N, 1));
  const phases = new Set();
  for (let t = 0; t < 400; t++) { step2(P, state, {}); phases.add(state.phase); }
  assert.deepEqual([...phases].sort(), ['anneal', 'early', 'late']);
  assert.ok(state.exaggerationEndedAt >= 50 && state.exaggerationEndedAt <= 250, `ended at ${state.exaggerationEndedAt}`);
  assert.equal(state.ex, 1);
  assert.ok(!Array.from(state.Y).some(Number.isNaN));
});

test('runTSNE2 progressive: both stages report, clusters separate, metrics sane', () => {
  const N = 400, K = 4, X = clusters(N, 10, K, 51, 3);
  const stages = [], lastFrame = {};
  const res = runTSNE2(X, {
    perplexity: 20, iterations: 300, landmarks: 150, landmarkIters: 150, every: 10,
    onFrame: (f) => { stages.push(f.stage); lastFrame[f.stage] = { ...f, Y: f.Y.slice() }; },
  });
  assert.ok(stages.includes('landmarks') && stages.includes('full'));
  assert.equal(lastFrame.landmarks.Y.length, 2 * 150);
  assert.equal(lastFrame.landmarks.indices.length, 150);
  assert.equal(lastFrame.full.indices, null);
  assert.equal(res.Y.length, 2 * N);
  assert.ok(!Array.from(res.Y).some(Number.isNaN));
  assert.ok(res.trust > 0.9, `trust ${res.trust}`);
  assert.ok(res.kl > 0 && res.kl < 3, `kl ${res.kl}`);
  assert.equal(res.stress.length, N);
  assert.ok(res.betaStats.unconverged === 0);
  // 1-NN purity in the final layout should be close to the purity the data
  // itself has in high-D (the clusters overlap, so even that is below 1).
  const knn = gridKnn(res.Y, 1);
  let pure = 0; for (let i = 0; i < N; i++) if (knn[i][0] % K === i % K) pure++;
  const knnHigh = knnIndices(squaredDistances(X), 1);
  let pureHigh = 0; for (let i = 0; i < N; i++) if (knnHigh[i][0] % K === i % K) pureHigh++;
  assert.ok(pure / N > pureHigh / N - 0.03, `2D purity ${pure / N} vs high-D ${pureHigh / N}`);
  for (const key of ['distances', 'landmarkP', 'landmarkOpt', 'fullP', 'ranks', 'fullOpt']) assert.ok(res.timings[key] >= 0, key);
});

test('runTSNE2: onFrame returning false stops early; non-progressive path works', () => {
  const X = clusters(120, 6, 3, 61);
  let calls = 0;
  const r = runTSNE2(X, { perplexity: 10, iterations: 500, progressive: false, every: 5, onFrame: () => (++calls < 4) });
  assert.equal(calls, 4);
  assert.equal(r.iter, 20);
  assert.equal(r.landmarks, null);
});
