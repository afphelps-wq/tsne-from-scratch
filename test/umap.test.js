// Tests for src/umap.js, function by function in pipeline order, then the
// whole pipeline. The answer keys from umap-learn are in
// data/reference_v2.json (see data/README.md).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  DEFAULTS, knnGraph, knnRows, smoothKnnDist, fuzzyGraph, findAB,
  spectralInit, pcaInit, rescaleToBox, makeOptimizerState, optimizeEpoch, runUMAP,
} from '../src/umap.js';
import { squaredDistances, toRows, trustworthiness, knnIndices, mulberry32, randn } from '../src/tsne.js';

// smoothKnnDist is a stub for the author to write (src/umap.js), so the tests
// that call it, directly or through runUMAP, are marked `todo`: they run and
// fail, and node --test reports a failing todo test without counting it as a
// failure. Once the function is written and they pass, delete TODO from each
// of them.
const TODO = { todo: 'smoothKnnDist is still a stub in src/umap.js' };

const dataFile = (name) => new URL(`../data/${name}`, import.meta.url);
const reference = JSON.parse(readFileSync(dataFile('reference_v2.json'), 'utf8'));

// data/pca50.bin as the N rows of doubles the page's workers compute with.
function loadPca() {
  const file = readFileSync(dataFile('pca50.bin'));
  const flat = new Float32Array(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
  const N = 2638, D = 50;
  return Array.from({ length: N }, (_, i) => Float64Array.from(flat.subarray(i * D, (i + 1) * D)));
}
const PCA = loadPca();
const SUBSET = reference.indices.map((i) => PCA[i]);   // the 600 test cells

function randomMatrix(N, D, seed) {
  const rand = mulberry32(seed);
  return Array.from({ length: N }, () => Array.from({ length: D }, () => rand()));
}

// N points in D dimensions in `groups` well-separated blobs; point i is in blob i % groups.
function blobs(N, D, groups, seed, separation = 10) {
  const rng = mulberry32(seed);
  return Array.from({ length: N }, (_, i) =>
    Array.from({ length: D }, (_, column) => (column === i % groups ? separation : 0) + randn(rng)));
}

const close = (a, b, tolerance, what = '') => assert.ok(Math.abs(a - b) <= tolerance, `${what} ${a} is not within ${tolerance} of ${b}`);

// An unweighted graph from a list of [i, j] pairs, in fuzzyGraph's output form.
function graphOf(n, pairs) {
  const sorted = pairs.map(([i, j]) => (i < j ? [i, j] : [j, i])).sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  return {
    n,
    rows: Int32Array.from(sorted, (pair) => pair[0]),
    cols: Int32Array.from(sorted, (pair) => pair[1]),
    weights: new Float64Array(sorted.length).fill(1),
  };
}

// Stand-in scales for tests of the steps AFTER smoothKnnDist, so that those
// tests do not depend on the stub: rho is its definition (the nearest positive
// distance), sigma is simply 1 for every cell. Not what UMAP uses, but a
// valid input for everything downstream.
function standInScales(knn, N, k) {
  const rho = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    for (let c = 0; c < k && rho[i] === 0; c++) if (knn.distances[i * k + c] > 0) rho[i] = knn.distances[i * k + c];
  }
  return { rho, sigma: new Float64Array(N).fill(1) };
}


/**********************************************
 *                 knnGraph                   *
 **********************************************/

test('knnGraph: each row is the cell itself, then its nearest others, with real (not squared) distances', () => {
  const N = 60, k = 7;
  const X = randomMatrix(N, 5, 1);
  const { indices, distances } = knnGraph(X, k);
  assert.ok(indices instanceof Int32Array && distances instanceof Float64Array);
  assert.equal(indices.length, N * k);
  assert.equal(distances.length, N * k);

  const Dsq = squaredDistances(X);
  const others = knnIndices(Dsq, k - 1);            // tsne.js: nearest first, self excluded
  for (let i = 0; i < N; i++) {
    assert.equal(indices[i * k], i, `row ${i} does not start with itself`);
    assert.equal(distances[i * k], 0);
    for (let c = 1; c < k; c++) {
      assert.equal(indices[i * k + c], others[i][c - 1], `row ${i}, neighbor ${c}`);
      close(distances[i * k + c], Math.sqrt(Dsq[i][indices[i * k + c]]), 1e-15, `row ${i}, neighbor ${c}: distance`);
      assert.ok(distances[i * k + c] >= distances[i * k + c - 1], `row ${i} is not sorted`);
    }
  }
});

test('knnGraph matches the exact neighbors in reference_v2.json on the full data', () => {
  const { k, knn_indices: wantIndices, knn_dists: wantDistances, mean_distance: wantMean } = reference.smooth_knn;
  const { indices, distances } = knnGraph(PCA, k);
  for (let i = 0; i < wantIndices.length; i++) {
    assert.deepEqual(Array.from(indices.subarray(i * k, (i + 1) * k)), wantIndices[i], `cell ${i}`);
    for (let c = 0; c < k; c++) close(distances[i * k + c], wantDistances[i][c], 1e-12, `cell ${i}, neighbor ${c}`);
  }
  let sum = 0;
  for (const d of distances) sum += d;
  close(sum / distances.length, wantMean, 1e-10, 'mean neighbor distance');
});

test('knnGraph breaks ties by index, so identical cells come out in a fixed order', () => {
  const X = [[0, 0], [1, 0], [0, 0], [1, 0], [5, 5]];   // 0 = 2 and 1 = 3
  const { indices, distances } = knnGraph(X, 3);
  assert.deepEqual(Array.from(indices.subarray(0, 3)), [0, 2, 1]);    // both at distance 0: lower index first
  assert.deepEqual(Array.from(indices.subarray(6, 9)), [0, 2, 1]);    // row 2 lists cell 0 before itself
  assert.deepEqual(Array.from(distances.subarray(0, 3)), [0, 0, 1]);
  assert.deepEqual(Array.from(indices.subarray(3, 6)), [1, 3, 0]);
});

test('knnRows fills only the rows asked for, and hands each used row of the matrix back', () => {
  const N = 20, k = 4;
  const X = randomMatrix(N, 3, 2);
  const whole = knnGraph(X, k);
  const Dsq = squaredDistances(X);
  const indices = new Int32Array(N * k).fill(-1);
  const distances = new Float64Array(N * k).fill(-1);
  knnRows(Dsq, k, 5, 9, indices, distances);
  for (let i = 0; i < N; i++) {
    const done = i >= 5 && i < 9;
    assert.equal(Dsq[i] === null, done, `row ${i} of the matrix`);
    assert.equal(indices[i * k] === -1, !done, `row ${i} of the output`);
  }
  assert.deepEqual(indices.subarray(5 * k, 9 * k), whole.indices.subarray(5 * k, 9 * k));
  assert.deepEqual(distances.subarray(5 * k, 9 * k), whole.distances.subarray(5 * k, 9 * k));
});

test('knnGraph rejects a k that is not an integer from 2 to N', () => {
  const X = randomMatrix(10, 2, 3);
  for (const k of [1, 0, 11, 2.5, '5']) assert.throws(() => knnGraph(X, k), /n_neighbors must be an integer from 2 to N \(10\)/);
  assert.equal(knnGraph(X, 10).indices.length, 100);    // k = N is allowed: every cell, itself included
});


/**********************************************
 *        smoothKnnDist (YOU WRITE)           *
 **********************************************/

test("smoothKnnDist matches umap-learn's rho and sigma for the first 5 cells (relative error < 1e-6)", TODO, () => {
  const { k, rho: wantRho, sigma: wantSigma } = reference.smooth_knn;
  const { distances } = knnGraph(PCA, k);
  const { rho, sigma } = smoothKnnDist(distances, k);
  assert.equal(rho.length, PCA.length);
  assert.equal(sigma.length, PCA.length);
  for (let i = 0; i < wantRho.length; i++) {
    assert.ok(Math.abs(rho[i] - wantRho[i]) / wantRho[i] < 1e-6, `rho[${i}] = ${rho[i]}, umap-learn has ${wantRho[i]}`);
    assert.ok(Math.abs(sigma[i] - wantSigma[i]) / wantSigma[i] < 1e-6, `sigma[${i}] = ${sigma[i]}, umap-learn has ${wantSigma[i]}`);
  }
});

test('smoothKnnDist: rho is the nearest non-zero distance, and each row of weights sums to log2(k)', TODO, () => {
  const N = 300, k = 12;
  const { distances } = knnGraph(blobs(N, 8, 3, 4), k);
  const { rho, sigma } = smoothKnnDist(distances, k);
  for (let i = 0; i < N; i++) {
    const row = distances.subarray(i * k, (i + 1) * k);
    assert.equal(rho[i], row.find((d) => d > 0), `rho[${i}]`);
    assert.ok(sigma[i] > 0, `sigma[${i}] must be positive`);
    // The defining equation (paper Section 3.1), over the k - 1 real neighbors.
    let sum = 0;
    for (let c = 1; c < k; c++) sum += Math.exp(-Math.max(0, row[c] - rho[i]) / sigma[i]);
    close(sum, Math.log2(k), 1e-4, `row ${i}: sum of weights`);
  }
});

test('smoothKnnDist: the bandwidth multiplies the target, and sigma never falls below 0.001 x the mean distance', TODO, () => {
  const N = 200, k = 10;
  const { distances } = knnGraph(randomMatrix(N, 6, 5), k);
  const wide = smoothKnnDist(distances, k, 64, 1.2);
  for (let i = 0; i < N; i++) {
    let sum = 0;
    for (let c = 1; c < k; c++) sum += Math.exp(-Math.max(0, distances[i * k + c] - wide.rho[i]) / wide.sigma[i]);
    close(sum, 1.2 * Math.log2(k), 1e-4, `row ${i}`);
  }

  // Every neighbor at exactly the same distance: all weights are 1 whatever
  // sigma is, the sum (k - 1) can never come down to log2(k), and the search
  // drives sigma toward 0. The minimum-sigma rule catches it.
  const same = new Float64Array(4 * 5);
  for (let i = 0; i < 4; i++) for (let c = 1; c < 5; c++) same[i * 5 + c] = 2;   // rows of [0, 2, 2, 2, 2]
  const { rho, sigma } = smoothKnnDist(same, 5);
  for (let i = 0; i < 4; i++) {
    assert.equal(rho[i], 2);
    close(sigma[i], 1e-3 * (8 / 5), 1e-12, `sigma[${i}]`);   // 0.001 x the row's mean distance
  }
});


/**********************************************
 *                 fuzzyGraph                 *
 **********************************************/

test('fuzzyGraph: a 3-cell example worked by hand', () => {
  // Each row: the cell itself, then its two neighbors.
  const knn = {
    indices: Int32Array.from([0, 1, 2, 1, 0, 2, 2, 1, 0]),
    distances: Float64Array.from([0, 1, 3, 0, 1, 2, 0, 2, 3]),
  };
  const rho = Float64Array.from([1, 1, 2]);
  const sigma = Float64Array.from([1, 2, 1]);
  // Directed weights exp(-max(0, d - rho) / sigma):
  //   0 -> 1: d - rho = 0 -> 1          1 -> 0: 0 -> 1            2 -> 1: 0 -> 1
  //   0 -> 2: (3 - 1) / 1 -> e^-2       1 -> 2: (2 - 1) / 2 -> e^-0.5   2 -> 0: (3 - 2) / 1 -> e^-1
  // Fuzzy union a + b - ab of the two directions of each pair:
  const e1 = Math.exp(-1), e2 = Math.exp(-2), eHalf = Math.exp(-0.5);
  const want = [
    [0, 1, 1 + 1 - 1 * 1],
    [0, 2, e2 + e1 - e2 * e1],
    [1, 2, eHalf + 1 - eHalf * 1],
  ];
  const graph = fuzzyGraph(knn, rho, sigma, { nEpochs: 1e9 });   // 1e9 epochs: nothing is pruned
  assert.equal(graph.n, 3);
  assert.ok(graph.rows instanceof Int32Array && graph.cols instanceof Int32Array && graph.weights instanceof Float64Array);
  assert.deepEqual(Array.from(graph.rows), want.map((edge) => edge[0]));
  assert.deepEqual(Array.from(graph.cols), want.map((edge) => edge[1]));
  want.forEach((edge, e) => close(graph.weights[e], edge[2], 1e-15, `edge ${e}`));
});

test('fuzzyGraph equals A + A^T - A o A^T computed densely, each undirected edge once', () => {
  const N = 50, k = 6;
  const knn = knnGraph(randomMatrix(N, 4, 6), k);
  const rand = mulberry32(7);
  const rho = Float64Array.from({ length: N }, (_, i) => knn.distances[i * k + 1]);
  const sigma = Float64Array.from({ length: N }, () => 0.05 + 0.3 * rand());

  // The dense way: the directed matrix A, then the union, entry by entry.
  const A = Array.from({ length: N }, () => new Float64Array(N));
  for (let i = 0; i < N; i++) {
    for (let c = 1; c < k; c++) {
      A[i][knn.indices[i * k + c]] = Math.exp(-Math.max(0, knn.distances[i * k + c] - rho[i]) / sigma[i]);
    }
  }
  const graph = fuzzyGraph(knn, rho, sigma, { nEpochs: 1e12 });
  let e = 0;
  for (let i = 0; i < N; i++) {
    for (let j = i + 1; j < N; j++) {
      const union = A[i][j] + A[j][i] - A[i][j] * A[j][i];
      if (union === 0) continue;
      assert.equal(graph.rows[e], i);
      assert.equal(graph.cols[e], j);
      close(graph.weights[e], union, 1e-15, `edge (${i}, ${j})`);
      e++;
    }
  }
  assert.equal(e, graph.weights.length, 'no extra edges');
  assert.ok(graph.weights.every((w) => w > 0 && w <= 1));
  // More than N (k - 1) / 2 edges means some pairs were one-directional.
  assert.ok(graph.weights.length > (N * (k - 1)) / 2 && graph.weights.length <= N * (k - 1));
});

test('fuzzyGraph drops edges weaker than max(w) / nEpochs, as umap-learn does', () => {
  const N = 80, k = 8;
  const knn = knnGraph(randomMatrix(N, 3, 8), k);
  const rho = Float64Array.from({ length: N }, (_, i) => knn.distances[i * k + 1]);
  const sigma = new Float64Array(N).fill(0.02);       // narrow: many weak edges
  const all = fuzzyGraph(knn, rho, sigma, { nEpochs: 1e15 });
  const max = Math.max(...all.weights);
  assert.equal(max, 1, "every cell's nearest neighbor has weight 1");
  for (const nEpochs of [10, 100, 500]) {
    const pruned = fuzzyGraph(knn, rho, sigma, { nEpochs });
    const survivors = Array.from(all.weights).filter((w) => w >= max / nEpochs);
    assert.ok(survivors.length < all.weights.length, 'the example must have something to prune');
    assert.deepEqual(Array.from(pruned.weights), survivors, `nEpochs = ${nEpochs}`);
    assert.equal(pruned.rows.length, survivors.length);
  }
  assert.equal(fuzzyGraph(knn, rho, sigma).weights.length, fuzzyGraph(knn, rho, sigma, { nEpochs: DEFAULTS.nEpochs }).weights.length);
});

test('fuzzyGraph: a sigma of 0 gives weight 1 instead of dividing by zero', () => {
  const knn = { indices: Int32Array.from([0, 1, 1, 0]), distances: Float64Array.from([0, 3, 0, 3]) };
  const graph = fuzzyGraph(knn, Float64Array.from([1, 1]), Float64Array.from([0, 0]));
  assert.deepEqual(Array.from(graph.weights), [1]);
});


/**********************************************
 *                   findAB                   *
 **********************************************/

test("findAB matches umap-learn's find_ab_params for spread 1, min_dist 0.1", () => {
  const { a, b } = findAB(1.0, 0.1);
  close(a, reference.ab.a, 1e-3, 'a');             // a ~ 1.577
  close(b, reference.ab.b, 1e-3, 'b');             // b ~ 0.895
  close(a, 1.577, 1e-3, 'a');
  close(b, 0.895, 1e-3, 'b');
  assert.deepEqual(findAB(), { a, b }, 'the defaults are spread 1, min_dist 0.1');
});

test('findAB is a least-squares minimum: nudging a or b makes the fit worse', () => {
  // The same 300 sample points and target curve as the function itself.
  const error = (a, b, spread, minDist) => {
    let sum = 0;
    for (let i = 0; i < 300; i++) {
      const x = (3 * spread * i) / 299;
      const target = x < minDist ? 1 : Math.exp(-(x - minDist) / spread);
      sum += (1 / (1 + a * x ** (2 * b)) - target) ** 2;
    }
    return sum;
  };
  for (const [spread, minDist] of [[1, 0.1], [1, 0], [1, 0.5], [1, 0.99], [2, 0.3]]) {
    const { a, b } = findAB(spread, minDist);
    assert.ok(a > 0 && b > 0, `spread ${spread}, min_dist ${minDist}: a and b must be positive`);
    const best = error(a, b, spread, minDist);
    assert.ok(best < error(1, 1, spread, minDist), 'better than the starting point a = b = 1');
    for (const [da, db] of [[1e-3, 0], [-1e-3, 0], [0, 1e-3], [0, -1e-3]]) {
      assert.ok(error(a + da, b + db, spread, minDist) > best, `spread ${spread}, min_dist ${minDist}: not a minimum`);
    }
  }
});

test('findAB: a larger min_dist gives a flatter top (smaller a, larger b)', () => {
  const tight = findAB(1, 0.05), loose = findAB(1, 0.8);
  assert.ok(loose.a < tight.a && loose.b > tight.b);
  assert.throws(() => findAB(0, 0.1), /spread must be positive/);
  assert.throws(() => findAB(1, -0.1), /min_dist must be from 0/);
  assert.throws(() => findAB(1, 3), /min_dist must be from 0/);
});


/**********************************************
 *        spectralInit and the fallback       *
 **********************************************/

// All pairs inside each group of consecutive vertices.
function cliques(sizes) {
  const pairs = [];
  let start = 0;
  for (const size of sizes) {
    for (let i = start; i < start + size; i++) for (let j = i + 1; j < start + size; j++) pairs.push([i, j]);
    start += size;
  }
  return graphOf(start, pairs);
}

test('spectralInit: on two disconnected cliques, the first eigenvector separates them', () => {
  const graph = cliques([6, 9]);                    // vertices 0-5 and 6-14, no edge between
  const { Y, converged } = spectralInit(graph, 15, 42);
  assert.equal(converged, true);
  assert.equal(Y.length, 30);
  const x = Array.from({ length: 15 }, (_, i) => Y[2 * i]);   // first eigenvector = the x coordinate
  const first = x.slice(0, 6), second = x.slice(6);
  assert.ok(first.every((v) => Math.sign(v) === Math.sign(first[0])), 'one sign inside the first clique');
  assert.ok(second.every((v) => Math.sign(v) === Math.sign(second[0])), 'one sign inside the second clique');
  assert.notEqual(Math.sign(first[0]), Math.sign(second[0]), 'opposite signs in the two cliques');
  // ...and it is constant inside each clique (up to the 1e-4 jitter), so the
  // gap between the cliques dwarfs the spread inside either.
  const spread = (values) => Math.max(...values) - Math.min(...values);
  assert.ok(spread(first) < 0.01 && spread(second) < 0.01);
  assert.ok(Math.abs(first[0] - second[0]) > 5);
});

test('spectralInit: the two columns are eigenvectors of the normalized Laplacian with the smallest non-zero eigenvalues', () => {
  // A ring of 40 vertices. Its normalized Laplacian has eigenvalues
  // 1 - cos(2 pi m / 40): 0 once (the trivial one), then 1 - cos(2 pi / 40)
  // twice (a cosine and a sine wave around the ring).
  const n = 40;
  const graph = graphOf(n, Array.from({ length: n }, (_, i) => [i, (i + 1) % n]));
  const { Y, converged } = spectralInit(graph, n, 3);
  assert.equal(converged, true);
  const wanted = 1 - Math.cos((2 * Math.PI) / n);
  for (const axis of [0, 1]) {
    const y = Array.from({ length: n }, (_, i) => Y[2 * i + axis]);
    // L y = y - (y[i - 1] + y[i + 1]) / 2 on a ring (every degree is 2).
    const Ly = y.map((_, i) => y[i] - (y[(i + n - 1) % n] + y[(i + 1) % n]) / 2);
    const yy = y.reduce((sum, v) => sum + v * v, 0);
    const eigenvalue = y.reduce((sum, v, i) => sum + v * Ly[i], 0) / yy;      // Rayleigh quotient
    close(eigenvalue, wanted, 1e-5, `column ${axis}: eigenvalue`);
    const residual = Math.sqrt(Ly.reduce((sum, v, i) => sum + (v - eigenvalue * y[i]) ** 2, 0) / yy);
    assert.ok(residual < 1e-3, `column ${axis}: |L y - lambda y| / |y| = ${residual}`);
    close(y.reduce((sum, v) => sum + v, 0) / Math.sqrt(yy), 0, 1e-3, `column ${axis}: not orthogonal to the trivial eigenvector`);
  }
  // A cosine and a sine wave: the ring is drawn as a circle.
  const radius = Array.from({ length: n }, (_, i) => Math.hypot(Y[2 * i], Y[2 * i + 1]));
  assert.ok(Math.max(...radius) / Math.min(...radius) < 1.01, 'the ring should come out round');
});

test('spectralInit scales the layout to a largest |coordinate| of 10, and is reproducible from its seed', () => {
  const graph = cliques([5, 7, 9]);
  graph.rows = Int32Array.from([...graph.rows, 0, 5]);      // join the cliques into one piece,
  graph.cols = Int32Array.from([...graph.cols, 5, 12]);     // with two weak bridges
  graph.weights = Float64Array.from([...graph.weights, 0.1, 0.1]);
  const first = spectralInit(graph, 21, 9);
  assert.equal(first.converged, true);
  assert.ok(first.Y.every(Number.isFinite));
  close(Math.max(...first.Y.map(Math.abs)), 10, 1e-3, 'largest |coordinate|');
  assert.deepEqual(spectralInit(graph, 21, 9).Y, first.Y, 'same seed, same layout');
  assert.notDeepEqual(spectralInit(graph, 21, 10).Y, first.Y, 'the jitter depends on the seed');
});

test('spectralInit says so when it does not converge within its budget', () => {
  // A path of 3,000 vertices: its smallest eigenvalues are about (pi / 3000)^2
  // apart, far too close together for 300 Lanczos steps to tell apart.
  const n = 3000;
  const graph = graphOf(n, Array.from({ length: n - 1 }, (_, i) => [i, i + 1]));
  const result = spectralInit(graph, n, 1);
  assert.equal(result.converged, false);
  assert.equal(result.steps, 2 * 300, 'both searches used their whole budget of 300 steps');
  assert.ok(result.residual > 1e-4);
  assert.ok(result.Y.every(Number.isFinite), 'still returns a usable, finite estimate');
});

test('pcaInit takes the first two columns, with the same scale and jitter as the spectral start', () => {
  const X = [[3, -1, 99], [-6, 2, 99], [1.5, 0.5, 99]];
  const Y = pcaInit(X, 4);
  const scale = 10 / 6;                             // the largest |value| in the two columns is 6
  X.forEach((row, i) => {
    close(Y[2 * i], row[0] * scale, 1e-3, `x of cell ${i}`);
    close(Y[2 * i + 1], row[1] * scale, 1e-3, `y of cell ${i}`);
  });
  assert.deepEqual(pcaInit(X, 4), Y);
  assert.throws(() => pcaInit([[1], [2]], 4), /needs at least 2 columns/);
});

test('rescaleToBox stretches each axis to run from 0 to 10', () => {
  const Y = Float64Array.from([-2, 100, 0, 300, 2, 200]);
  assert.equal(rescaleToBox(Y), Y, 'in place');
  assert.deepEqual(Array.from(Y), [0, 0, 5, 10, 10, 5]);
  assert.deepEqual(Array.from(rescaleToBox(Float64Array.from([7, 1, 7, 3]))), [0, 0, 0, 10], 'a constant axis becomes 0');
});


/**********************************************
 *               optimizeEpoch                *
 **********************************************/

const A = 1.5, B = 0.9;     // a, b for the hand-checked steps (any positive values do)

// One edge between two points; no negative samples unless a test adds them.
function twoPointState(Y, overrides = {}) {
  const state = makeOptimizerState(graphOf(2, [[0, 1]]), Float64Array.from(Y), { a: A, b: B, nEpochs: 10, seed: 1, ...overrides });
  state.epoch = 1;                                  // at epoch 0 nothing is due yet (first due date = one period)
  state.epochOfNextNegativeSample[0] = 1;           // "paid up": zero negative samples this epoch
  return state;
}

// The attractive coefficient of the paper's Section 3.2: -2ab d^(2(b-1)) / (1 + a d^(2b)).
const attract = (d2) => (-2 * A * B * d2 ** (B - 1)) / (1 + A * d2 ** B);
// The repulsive one: 2b / ((0.001 + d^2)(1 + a d^(2b))).
const repel = (d2) => (2 * B) / ((0.001 + d2) * (1 + A * d2 ** B));
const clip = (v) => Math.max(-4, Math.min(4, v));

test('optimizeEpoch: the attractive step is the formula, applied in both directions with move_other', () => {
  const state = twoPointState([0, 0, 0.3, 0.4]);
  const alpha = 1 - 1 / 10;                         // learningRate x (1 - epoch / nEpochs)
  // By hand. Direction 1: point 0 is "current", point 1 the other end.
  let p = [0, 0], q = [0.3, 0.4];
  for (const [current, other] of [[p, q], [q, p]]) {
    const dx = current[0] - other[0], dy = current[1] - other[1];
    const c = attract(dx * dx + dy * dy);
    const gx = clip(c * dx), gy = clip(c * dy);
    current[0] += gx * alpha; current[1] += gy * alpha;
    other[0] -= gx * alpha; other[1] -= gy * alpha;
  }
  optimizeEpoch(state);
  [...p, ...q].forEach((want, at) => close(state.Y[at], want, 1e-15, `Y[${at}]`));
  assert.equal(state.epoch, 2);
  assert.ok(Math.hypot(state.Y[2] - state.Y[0], state.Y[3] - state.Y[1]) < 0.5, 'the two ends moved toward each other');
  close(state.Y[0] + state.Y[2], 0.3, 1e-15, 'the midpoint does not move: x');
  close(state.Y[1] + state.Y[3], 0.4, 1e-15, 'the midpoint does not move: y');
});

test('optimizeEpoch: the repulsive step is the formula, and moves only the current point', () => {
  const state = twoPointState([0, 0, 0.3, 0.4]);
  // One and a half periods behind: floor(1.5) = exactly one negative sample is owed.
  state.epochOfNextNegativeSample[0] = 1 - 1.5 * state.epochsPerNegativeSample[0];
  // Every random pick is cell 1: for point 0 that is a real push; for point 1
  // it is the cell itself, which must be skipped.
  state.rng = () => 0.75;                           // floor(0.75 x 2) = 1
  const alpha = 0.9;
  let p = [0, 0], q = [0.3, 0.4];
  {
    // Direction 1: attraction of p toward q, then p pushed away from q.
    let dx = p[0] - q[0], dy = p[1] - q[1];
    let c = attract(dx * dx + dy * dy);
    let gx = clip(c * dx), gy = clip(c * dy);
    p[0] += gx * alpha; p[1] += gy * alpha; q[0] -= gx * alpha; q[1] -= gy * alpha;
    dx = p[0] - q[0]; dy = p[1] - q[1];             // from the positions just updated
    c = repel(dx * dx + dy * dy);
    gx = clip(c * dx); gy = clip(c * dy);
    p[0] += gx * alpha; p[1] += gy * alpha;         // q stays where it is
    // Direction 2: attraction of q toward p; its negative sample is q itself: skipped.
    dx = q[0] - p[0]; dy = q[1] - p[1];
    c = attract(dx * dx + dy * dy);
    gx = clip(c * dx); gy = clip(c * dy);
    q[0] += gx * alpha; q[1] += gy * alpha; p[0] -= gx * alpha; p[1] -= gy * alpha;
  }
  optimizeEpoch(state);
  [...p, ...q].forEach((want, at) => close(state.Y[at], want, 1e-15, `Y[${at}]`));
});

test('optimizeEpoch clips every gradient component to [-4, 4]', () => {
  // Two points 0.03 apart: the repulsive gradient is about 28. Unclipped, one
  // push would move point 0 by 28 x alpha = 25; clipped, by 4 x alpha = 3.6.
  const state = twoPointState([0, 0, 0.03, 0]);
  state.epochOfNextNegativeSample[0] = 1 - 3.5 * state.epochsPerNegativeSample[0];   // floor(3.5) = three negative samples owed
  state.rng = () => 0.75;                           // always cell 1
  assert.ok(repel(0.03 ** 2) * 0.03 > 20, 'the example must need clipping');
  optimizeEpoch(state);
  const alpha = 0.9;
  const moved = Math.abs(state.Y[0]);               // point 0 started at x = 0
  // The first push is clipped to exactly 4 alpha; after it the points are far
  // apart and every later step is small.
  assert.ok(moved > 0.8 * 4 * alpha && moved < 1.2 * 4 * alpha, `point 0 moved ${moved}, expected about ${4 * alpha}`);
  assert.equal(state.Y[1], 0, 'no y movement: the points differ only in x');
  assert.ok(state.Y.every(Number.isFinite));
});

test('optimizeEpoch: an edge of weight w is used every max(w) / w epochs, with negativeSampleRate samples per use', () => {
  // Two separate edges: weight 1 (used every epoch) and 0.25 (every 4th).
  const graph = graphOf(4, [[0, 1], [2, 3]]);
  graph.weights[1] = 0.25;
  const Y = Float64Array.from([0, 0, 1, 0, 5, 5, 6, 5]);
  const state = makeOptimizerState(graph, Y, { a: A, b: B, nEpochs: 40, negativeSampleRate: 5, seed: 2 });
  assert.deepEqual(Array.from(state.epochsPerSample), [1, 4]);
  assert.deepEqual(Array.from(state.epochsPerNegativeSample), [0.2, 0.8]);

  let draws = 0;                                    // every random number drawn is one negative sample
  const rng = state.rng;
  state.rng = () => { draws++; return rng(); };
  const moved = [];                                 // epochs in which the weak edge's ends moved
  for (let epoch = 0; epoch < 20; epoch++) {
    const before = state.Y.slice(4);
    optimizeEpoch(state);
    if (state.Y.slice(4).some((v, at) => v !== before[at])) moved.push(epoch);
  }
  assert.deepEqual(moved, [4, 8, 12, 16], 'first use after one full period, then every 4 epochs');
  // Strong edge: epochs 1..19 = 19 uses. Weak edge: 4 uses. Each use draws
  // about 5 samples for each of its two ends.
  const uses = 19 + 4;
  assert.ok(Math.abs(draws - 2 * 5 * uses) <= 2 * 5 * 2, `${draws} negative samples for ${uses} uses`);
});

test('optimizeEpoch: the step size falls linearly to zero, and the same seed gives the same layout', () => {
  const N = 120, k = 10;
  const X = blobs(N, 6, 3, 11);
  const knn = knnGraph(X, k);
  const { rho, sigma } = standInScales(knn, N, k);
  const graph = fuzzyGraph(knn, rho, sigma, { nEpochs: 50 });
  const run = (seed) => {
    const state = makeOptimizerState(graph, rescaleToBox(pcaInit(X, 5)), { a: A, b: B, nEpochs: 50, seed });
    const movement = [];                            // total distance moved in each epoch
    while (state.epoch < 50) {
      const before = state.Y.slice();
      optimizeEpoch(state);
      movement.push(state.Y.reduce((sum, v, at) => sum + Math.abs(v - before[at]), 0));
    }
    return { Y: state.Y, movement };
  };
  const first = run(3);
  assert.deepEqual(run(3).Y, first.Y);
  assert.notDeepEqual(run(4).Y, first.Y);
  assert.equal(first.movement[0], 0, 'epoch 0: no edge is due yet');
  const early = first.movement.slice(1, 6).reduce((a, b) => a + b);
  const late = first.movement.slice(45, 50).reduce((a, b) => a + b);
  assert.ok(late < early / 5, `the last epochs (${late}) should move far less than the first (${early})`);
});

test('the layout steps after smoothKnnDist separate three blobs (stand-in scales, so this runs while it is a stub)', () => {
  const N = 150, k = 10, groups = 3;
  const X = blobs(N, 10, groups, 21);
  const knn = knnGraph(X, k);
  const { rho, sigma } = standInScales(knn, N, k);
  const graph = fuzzyGraph(knn, rho, sigma, { nEpochs: 200 });
  const { a, b } = findAB(1, 0.1);
  const init = spectralInit(graph, N, 42);
  assert.equal(init.converged, true);
  const state = makeOptimizerState(graph, rescaleToBox(init.Y), { a, b, nEpochs: 200, seed: 42 });
  while (state.epoch < 200) optimizeEpoch(state);
  assert.ok(state.Y.every(Number.isFinite));
  // Every point's nearest neighbor in the picture is from its own blob.
  const nearest = knnIndices(squaredDistances(toRows(state.Y)), 1);
  const pure = nearest.filter((row, i) => row[0] % groups === i % groups).length;
  assert.ok(pure / N > 0.98, `1-nearest-neighbor purity ${pure / N}`);
  assert.ok(trustworthiness(squaredDistances(X), squaredDistances(toRows(state.Y)), 10) > 0.9);
});


/**********************************************
 *                  runUMAP                   *
 **********************************************/

test('runUMAP: the same seed gives exactly the same layout, another seed a different one', TODO, () => {
  const X = blobs(200, 8, 4, 31);
  const first = runUMAP(X, { nEpochs: 100, seed: 5 });
  assert.equal(first.Y.length, 400);
  assert.ok(first.Y.every(Number.isFinite));
  assert.deepEqual(runUMAP(X, { nEpochs: 100, seed: 5 }).Y, first.Y);
  assert.notDeepEqual(runUMAP(X, { nEpochs: 100, seed: 6 }).Y, first.Y);
  for (const phase of ['neighbors', 'graph', 'init', 'optimize']) assert.ok(first.timings[phase] >= 0, phase);
});

test('runUMAP: onEpoch sees every epoch, and returning false stops the run', TODO, () => {
  const X = blobs(120, 6, 3, 32);
  const seen = [];
  runUMAP(X, { nEpochs: 30, onEpoch: (Y, epoch) => { seen.push(epoch); } });
  assert.deepEqual(seen, Array.from({ length: 30 }, (_, i) => i + 1));
  let calls = 0;
  runUMAP(X, { nEpochs: 30, onEpoch: () => ++calls < 4 });
  assert.equal(calls, 4);
});

test("runUMAP on the 600 test cells: trustworthiness within 0.02 of umap-learn's", TODO, () => {
  const { Y, init, graph } = runUMAP(SUBSET);       // every default: 15 neighbors, min_dist 0.1, 500 epochs, seed 42
  assert.equal(init, 'spectral');
  assert.ok(graph.weights.length > 6500 && graph.weights.length < 7500, `${graph.weights.length} edges (umap-learn keeps 6,998)`);
  const trust = trustworthiness(squaredDistances(SUBSET), squaredDistances(toRows(Y)), reference.k);
  const want = reference.umap.subset_trustworthiness;
  assert.ok(Math.abs(trust - want) < 0.02, `trustworthiness ${trust.toFixed(4)}, umap-learn ${want.toFixed(4)}`);
});

test('runUMAP on all 2,638 cells: time per phase (printed, not asserted)', TODO, (t) => {
  const { Y, timings, init } = runUMAP(PCA);
  const total = Object.values(timings).reduce((sum, ms) => sum + ms, 0);
  const trust = trustworthiness(squaredDistances(PCA), squaredDistances(toRows(Y)), reference.k);
  t.diagnostic(`UMAP, N = 2,638, 500 epochs: ${Object.entries(timings).map(([phase, ms]) => `${phase} ${ms.toFixed(0)} ms`).join(', ')}; total ${(total / 1000).toFixed(2)} s`);
  t.diagnostic(`init: ${init}; trustworthiness (k = 10): ${trust.toFixed(4)} (umap-learn: ${reference.umap.full_trustworthiness.toFixed(4)})`);
  assert.ok(Y.every(Number.isFinite));
});
