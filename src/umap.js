/**
 * umap.js: UMAP from scratch.
 *
 * Paper: McInnes, Healy & Melville 2018, "UMAP: Uniform Manifold
 * Approximation and Projection for Dimension Reduction", arXiv:1802.03426
 * (v3). Cited below as "the paper". Most formulas in its Sections 3.1 and
 * 3.2 are not numbered, so they are cited by section; the numbered ones are
 * Eq. 1 (Section 4.1) and Eq. 13-17 (Appendix C). The algorithms are its
 * Algorithms 1-5 (Section 4.1).
 *
 * Reference implementation: umap-learn (umap/umap_.py, umap/layouts.py,
 * umap/spectral.py), read at version 0.6.0. Its default path is the
 * "compatibility" layout, which is the 0.5.x algorithm; every default and
 * every small rule here (the 0.001 in the repulsive force, the clipping at 4,
 * the pruning of weak edges, the rescaling of the start layout) is that code's.
 *
 * The idea in one paragraph. t-SNE turns distances into probabilities over
 * ALL pairs of cells and matches them in 2D. UMAP instead builds a graph:
 * each cell is joined to its k nearest neighbors, and each join gets a weight
 * between 0 and 1 ("how sure are we that this edge exists"). The 2D layout
 * then pulls the two ends of every edge together and pushes randomly picked
 * pairs apart. Only edges and a few random pairs are ever touched, which is
 * why one pass costs O(N k) instead of t-SNE's O(N^2).
 *
 * The pipeline, in the order of the functions below (Algorithm 1):
 *
 *   knnGraph        each cell's k nearest neighbors, exactly
 *   smoothKnnDist   a personal distance scale (rho, sigma) for each cell
 *   fuzzyGraph      edge weights, made symmetric, weak edges dropped
 *   findAB          the shape of the 2D similarity curve, from min_dist
 *   spectralInit    a starting layout from the graph's eigenvectors
 *   optimizeEpoch   one pass of pulling edges together and pushing samples apart
 *   runUMAP         all of it, for tests and Node
 *
 * Layout conventions shared with tsne.js: X is an array of N rows; Y is one
 * flat Float64Array [x0, y0, x1, y1, ...]; all randomness comes from
 * mulberry32 and randn in tsne.js, so the same seed gives the same result.
 */

import { squaredDistances, mulberry32, randn } from './tsne.js';

// The defaults of umap-learn's UMAP() for the options the page exposes, plus
// the seed. n_epochs = 500 is umap-learn's choice for N <= 10,000.
export const DEFAULTS = {
  nNeighbors: 15,
  minDist: 0.1,
  spread: 1,
  nEpochs: 500,
  negativeSampleRate: 5,
  learningRate: 1,
  seed: 42,
};

const SMOOTH_K_TOLERANCE = 1e-5;  // umap-learn: stop the sigma search when the sum is this close to its target
const MIN_K_DIST_SCALE = 1e-3;    // umap-learn: sigma is never smaller than this x the mean neighbor distance
const GAMMA = 1;                  // umap-learn's repulsion_strength: weight of the repulsive force
const EPSILON = 0.001;            // "a small number to prevent division by zero (0.001 in the current implementation)", paper Section 3.2
const CLIP = 4;                   // umap-learn: every gradient component is clamped to [-4, 4]
const INIT_MAX_COORD = 10;        // umap-learn noisy_scale_coords: the start layout is scaled so its largest |coordinate| is 10
const INIT_NOISE = 1e-4;          // ...and then jittered by normal noise of this standard deviation
const LANCZOS_MAX_STEPS = 300;    // the fixed iteration budget of spectralInit
const LANCZOS_TOLERANCE = 1e-4;   // residual at which an eigenvector counts as found (umap-learn asks eigsh for 1e-4)
const LANCZOS_CHECK_EVERY = 10;   // test for convergence every this many steps


/**********************************************
 *        1. k nearest neighbors, exact       *
 **********************************************/

// knnGraph(X, k)
// What it is for: finds, for every cell, the k cells most like it. Everything
//   else UMAP does is built on these lists, and nothing else in UMAP looks at
//   the 50 input numbers again.
// Input:  X = N rows (arrays of D numbers).
//         k = neighbors per cell, an integer with 2 <= k <= N. As in
//             umap-learn, a cell's list starts with the cell itself at
//             distance 0, so k = 15 means "itself and its 14 nearest others".
// Output: { indices: Int32Array(N * k), distances: Float64Array(N * k) }
//         Row i is entries [i * k, (i + 1) * k): the neighbors' row numbers,
//         nearest first, and their Euclidean distances. Real distances, NOT
//         squared: UMAP subtracts and divides them (d - rho) / sigma, which is
//         not the same thing on squared distances.
// Cost:   time O(N^2 D) for the distances + O(N^2) to pick the nearest;
//         memory O(N k) for the result, plus one N x N matrix of doubles
//         (56 MB at N = 2,638) that is handed back to the garbage collector
//         row by row as the rows are used, so it is gone by the time this
//         returns. squaredDistances in tsne.js only comes as "all pairs at
//         once"; never building the matrix would need a per-row version of it.
//
// Why exact brute force is fine here: N^2 D = 2,638^2 x 50 = 350 million
//   multiply-adds, well under a second. umap-learn itself computes all pairs
//   exactly below 4,096 points. The approximate method the paper prefers,
//   nearest neighbor descent (Section 3.1, its reference [18]), earns its
//   keep when N is in the hundreds of thousands: brute force grows with N^2
//   (100,000 cells = 10^10 distances and an 80 GB matrix), NN-descent
//   empirically with about N^1.14.
export function knnGraph(X, k) {
  const N = X.length;
  checkNeighbors(k, N);
  const indices = new Int32Array(N * k);
  const distances = new Float64Array(N * k);
  const Dsq = squaredDistances(X);              // the one N x N matrix; knnRows frees its rows as it goes
  knnRows(Dsq, k, 0, N, indices, distances);
  return { indices, distances };
}

// The same check in every entry point that takes k.
function checkNeighbors(k, N) {
  if (!(Number.isInteger(k) && k >= 2 && k <= N)) {
    throw new RangeError(`n_neighbors must be an integer from 2 to N (${N}), got ${k}`);
  }
}

// knnRows(Dsq, k, from, to, indices, distances)
// What it is for: the row-by-row half of knnGraph, exported so the worker can
//   do a slice of rows, check for messages, and do the next slice.
// Input:  Dsq = N x N squared distances (squaredDistances in tsne.js).
//         k = neighbors per row; from, to = do rows from <= i < to.
//         indices (Int32Array(N * k)), distances (Float64Array(N * k)) = the
//         output arrays of knnGraph; rows from..to-1 of them are filled in.
// Does:   for each row keeps the k smallest entries in sorted order, by
//         insertion: the current best k live in the output arrays themselves,
//         and a candidate is only inserted if it beats the k-th best. Most
//         candidates fail that one comparison, so a row costs O(N + k^2)
//         rather than a full sort's O(N log N). Ties go to the lower index
//         (the earlier candidate stays in front), which makes the result
//         deterministic and equal to sorting by (distance, index).
//         Then it sets Dsq[i] = null: that row is no longer needed by anyone,
//         and dropping it here is what keeps the N x N matrix from living
//         through the whole search.
// Output: nothing (fills indices and distances; empties rows of Dsq).
// Cost:   time O((to - from) x (N + k^2)); no memory of its own.
export function knnRows(Dsq, k, from, to, indices, distances) {
  for (let i = from; i < to; i++) {
    const row = Dsq[i];
    const N = row.length;
    const base = i * k;                         // row i's slots in the output arrays
    let count = 0;                              // how many of the k slots are filled

    for (let j = 0; j < N; j++) {
      const d = row[j];                         // squared; j === i gives 0, so a cell lists itself first
      // Full, and this candidate is not closer than the k-th best: skip.
      // "Not closer" includes equal, so of two equal candidates the earlier wins.
      if (count === k && !(d < distances[base + k - 1])) continue;

      // Shift the entries that are farther than d one slot to the right
      // (the last one falls off the end when the row is full), then drop
      // the candidate into the gap.
      let at = count < k ? count : k - 1;
      while (at > 0 && distances[base + at - 1] > d) {
        distances[base + at] = distances[base + at - 1];
        indices[base + at] = indices[base + at - 1];
        at--;
      }
      distances[base + at] = d;
      indices[base + at] = j;
      if (count < k) count++;
    }

    // Square roots for the k survivors only, not for all N candidates.
    for (let m = 0; m < k; m++) distances[base + m] = Math.sqrt(distances[base + m]);
    Dsq[i] = null;                              // only row i needed it
  }
}


/**********************************************
 *   2. Each cell's own distance scale        *
 **********************************************/

// smoothKnnDist(dists, k, nIter = 64, bandwidth = 1)
// (Originally marked "YOU WRITE" for the author. Implemented by Claude on
// 2026-12-02 at the author's request, to get the UMAP tab running.)
// What it is for: gives every cell its own ruler. Cells in a crowded region
//   have neighbors at distance 2; cells in a sparse region have neighbors at
//   distance 20. UMAP wants both to count as "about as well connected", so
//   each cell i measures its neighbors on a personal scale with two numbers:
//
//     rho_i   = the distance to its nearest neighbor that is not at distance
//               0. Subtracting it means every cell's nearest neighbor is at
//               "distance 0" on the personal scale, so every cell is joined
//               to at least one other cell with full weight 1. (This is
//               "local connectivity 1"; paper Section 3.1 and Algorithm 2.)
//
//     sigma_i = the width that makes the cell's neighbor weights add up to a
//               fixed total:
//
//                 sum over neighbors j of  exp( -max(0, d_ij - rho_i) / sigma_i )  =  log2(k) x bandwidth
//
//               (paper Section 3.1, the unnumbered equation that defines
//               sigma_i; Algorithm 3, SmoothKNNDist.)
//
// Compared with findBeta in tsne.js: the same idea and the same search.
//   Both give each cell its own width by binary search until a sum over the
//   cell's neighbors hits a target that is the same for every cell. The
//   differences:
//                    findBeta (t-SNE)                    smoothKnnDist (UMAP)
//     searches for   beta = 1 / (2 sigma^2)              sigma itself
//     kernel         exp(-beta d^2), Gaussian,           exp(-(d - rho) / sigma), exponential,
//                    on squared distances                on distances shifted by rho
//     sum over       all N - 1 other cells               only the k nearest neighbors
//     target         entropy of the row = log2(perplexity)   plain sum of the row = log2(k)
//     direction      larger beta -> SMALLER entropy      larger sigma -> LARGER sum
//     normalized?    yes, each row is divided by its sum   no: the weights are used as they are
//
// Input:  dists = Float64Array(N * k), the `distances` of knnGraph: row i is
//                 entries [i * k, (i + 1) * k), nearest first, and entry 0 of
//                 each row is the cell itself (distance 0).
//         k     = neighbors per row (so N = dists.length / k).
//         nIter = most binary-search steps per cell (64).
//         bandwidth = multiplies the target (1).
// Output: { rho: Float64Array(N), sigma: Float64Array(N) }
// Cost:   time O(N x nIter x k), memory O(N).
//
// The search follows umap-learn's smooth_knn_dist (umap_.py) step for step,
// which is what lets the test compare against it to a relative error of 1e-6:
//   - rho_i is the smallest distance in the row that is greater than 0. (If a
//     row has no positive distance at all, rho_i stays 0.)
//   - The sum skips entry 0 of the row (the cell itself) and runs over
//     entries 1 .. k - 1. A term whose d_ij - rho_i is <= 0 counts as exactly 1.
//   - Start with lo = 0, hi = Infinity, sigma = 1. Each step: if the sum is
//     within SMOOTH_K_TOLERANCE (1e-5) of the target, stop. If the sum is
//     too big, sigma is too wide: hi = sigma, sigma = (lo + hi) / 2. If it is
//     too small: lo = sigma, and sigma doubles while hi is still Infinity,
//     otherwise sigma = (lo + hi) / 2.
//   - The minimum-sigma rule, applied after the search: if rho_i > 0, sigma_i
//     must be at least MIN_K_DIST_SCALE (1e-3) x the mean of row i's
//     distances (all k of them, the 0 included); if rho_i is 0, at least
//     MIN_K_DIST_SCALE x the mean of ALL the distances in dists. This stops
//     a cell whose neighbors are all at (almost) the same distance from
//     getting a sigma of nearly 0.
export function smoothKnnDist(dists, k, nIter = 64, bandwidth = 1) {
  if (!(Number.isInteger(k) && k >= 2) || dists.length % k !== 0) {
    throw new RangeError(`dists must hold whole rows of k = ${k} distances, got ${dists.length} numbers`);
  }
  const N = dists.length / k;
  const target = Math.log2(k) * bandwidth;      // what every cell's weights must add up to
  const rho = new Float64Array(N);
  const sigma = new Float64Array(N);

  // The mean of ALL the distances: the minimum-sigma rule needs it for a cell
  // whose rho is 0. One pass, before the per-cell loop.
  let total = 0;
  for (let t = 0; t < dists.length; t++) total += dists[t];
  const meanAll = total / dists.length;

  for (let i = 0; i < N; i++) {
    const base = i * k;                         // row i is dists[base .. base + k)

    // rho_i: the smallest distance in the row that is above 0, i.e. the
    // distance to the nearest neighbor that is not a copy of the cell itself.
    // The row's sum is collected in the same pass, for the rule at the end.
    let nearest = 0;
    let rowSum = 0;
    for (let c = 0; c < k; c++) {
      const d = dists[base + c];
      rowSum += d;
      if (d > 0 && (nearest === 0 || d < nearest)) nearest = d;
    }
    rho[i] = nearest;

    // Binary search for sigma_i. `lo` and `hi` bracket the answer; `mid` is
    // the current guess. The sum grows with sigma (a wider curve gives every
    // neighbor more weight), so a sum that is too big means sigma is too big.
    let lo = 0;
    let hi = Infinity;                          // no upper bound known yet
    let mid = 1;                                // umap-learn's first guess
    for (let iteration = 0; iteration < nIter; iteration++) {
      let sum = 0;
      for (let c = 1; c < k; c++) {             // entry 0 is the cell itself: not a neighbor
        const shifted = dists[base + c] - nearest;          // distance on the cell's own scale
        sum += shifted > 0 ? Math.exp(-shifted / mid) : 1;  // at or inside rho: full weight 1
      }
      if (Math.abs(sum - target) < SMOOTH_K_TOLERANCE) break;   // close enough: found

      if (sum > target) {
        hi = mid;                               // too wide: the answer is below mid
        mid = (lo + hi) / 2;
      } else {
        lo = mid;                               // too narrow: the answer is above mid
        mid = hi === Infinity ? mid * 2 : (lo + hi) / 2;    // no ceiling yet: double; otherwise bisect
      }
    }

    // The minimum-sigma rule: never narrower than 0.001 x a typical distance
    // (the row's own mean, or the global mean for a cell whose rho is 0).
    // Without it, a cell whose neighbors are all at the same distance, whose
    // sum can never come down to the target, would end with sigma near 0.
    const floor = MIN_K_DIST_SCALE * (nearest > 0 ? rowSum / k : meanAll);
    sigma[i] = mid < floor ? floor : mid;
  }
  return { rho, sigma };
}


/**********************************************
 *     3. The weighted, symmetric graph       *
 **********************************************/

// fuzzyGraph(knn, rho, sigma, { nEpochs = 500 })
// What it is for: turns the neighbor lists into the graph UMAP lays out. Each
//   "i lists j as a neighbor" becomes a weight between 0 and 1, read as the
//   probability that the edge from i to j exists. Then the two directions of
//   a pair are merged into one undirected edge.
// Formulas:
//   directed weight   w(i -> j) = exp( -max(0, d_ij - rho_i) / sigma_i )
//       paper Section 3.1 (unnumbered) and Eq. 15; Algorithm 2.
//   fuzzy union       w_ij = a + b - a b,  with a = w(i -> j), b = w(j -> i)
//       paper Section 3.1, B = A + A^T - A o A^T, and Eq. 16. It is the
//       probability that at least one of the two directed edges exists. A
//       direction that is missing (j lists i but i does not list j) counts as 0.
//   pruning           edges with w < max(w) / nEpochs are removed
//       umap-learn, simplicial_set_embedding: an edge is sampled about
//       nEpochs x w / max(w) times in a run, so such an edge would be sampled
//       less than once.
// Input:  knn   = { indices, distances } from knnGraph (N * k each).
//         rho, sigma = Float64Array(N) each, from smoothKnnDist.
//         nEpochs = the number of epochs the layout will run for.
// Output: { n, rows: Int32Array(E), cols: Int32Array(E), weights: Float64Array(E) }
//         One entry per undirected edge, in COO form, with rows[e] < cols[e],
//         sorted by row and then by column. (umap-learn stores the symmetric
//         matrix, so it holds every edge twice; storing each once halves the
//         memory, and optimizeEpoch applies each edge in both directions.)
// Cost:   time O(N k log(N k)), for one sort of the N k directed entries;
//         memory O(N k).
export function fuzzyGraph(knn, rho, sigma, { nEpochs = DEFAULTS.nEpochs } = {}) {
  const N = rho.length;
  const k = knn.indices.length / N;
  const { indices, distances } = knn;

  // Pass 1: every directed entry i -> j gets a weight and a key that is the
  // same for i -> j and j -> i: (smaller index) * N + (larger index). N * N
  // can be above 2^31 for large N, so keys are doubles (exact up to 2^53).
  const key = new Float64Array(N * k);
  const directed = new Float64Array(N * k);
  let count = 0;                                // entries kept so far (a cell's entry for itself is skipped)
  for (let i = 0; i < N; i++) {
    for (let c = 0; c < k; c++) {
      const j = indices[i * k + c];
      if (j === i) continue;                    // umap-learn gives a cell's edge to itself weight 0
      const shifted = distances[i * k + c] - rho[i];
      // At or inside rho: full weight 1. (sigma 0 cannot divide: also 1, as umap-learn.)
      directed[count] = shifted <= 0 || sigma[i] === 0 ? 1 : Math.exp(-shifted / sigma[i]);
      key[count] = i < j ? i * N + j : j * N + i;
      count++;
    }
  }

  // Sort the entries by key, so the two directions of a pair end up next to
  // each other and the result comes out ordered by row, then column.
  const order = new Int32Array(count);
  for (let t = 0; t < count; t++) order[t] = t;
  order.sort((p, q) => key[p] - key[q]);

  // Pass 2: merge neighbors with the same key (at most two: i -> j and j -> i).
  const rows = new Int32Array(count);           // sized for "no pair is mutual", trimmed below
  const cols = new Int32Array(count);
  const weights = new Float64Array(count);
  let E = 0;
  let largest = 0;
  for (let t = 0; t < count; t++) {
    const at = order[t];
    let w = directed[at];
    if (t + 1 < count && key[order[t + 1]] === key[at]) {
      const other = directed[order[t + 1]];
      w = w + other - w * other;                // fuzzy union: a + b - a b (Eq. 16)
      t++;                                      // the partner has been used
    }
    rows[E] = Math.floor(key[at] / N);          // undo the key: smaller index,
    cols[E] = key[at] - rows[E] * N;            // larger index
    weights[E] = w;
    if (w > largest) largest = w;
    E++;
  }

  // Pass 3: drop the edges too weak to ever be sampled, closing the gaps.
  const threshold = largest / nEpochs;
  let kept = 0;
  for (let e = 0; e < E; e++) {
    if (weights[e] < threshold) continue;
    rows[kept] = rows[e];
    cols[kept] = cols[e];
    weights[kept] = weights[e];
    kept++;
  }
  return { n: N, rows: rows.slice(0, kept), cols: cols.slice(0, kept), weights: weights.slice(0, kept) };
}


/**********************************************
 *     4. The 2D similarity curve (a, b)      *
 **********************************************/

// findAB(spread, minDist)
// What it is for: chooses how "close" behaves in the 2D picture. In 2D, UMAP
//   scores two points at distance d with the smooth curve
//
//       Phi(d) = 1 / (1 + a d^(2b))                  (paper Definition 11 and Eq. 17)
//
//   (a = b = 1 is exactly t-SNE's Student-t curve). a and b are not set by
//   hand. The user picks min_dist, "points may sit this close before they
//   count as on top of each other", which describes this target curve:
//
//       Psi(d) = 1                                   if d <= min_dist
//                exp( -(d - min_dist) / spread )     otherwise      (Definition 11; spread is umap-learn's)
//
//   Psi has a corner, so it cannot be used for gradient descent. a and b are
//   fitted so that Phi follows Psi as closely as a smooth curve can.
// Method: nonlinear least squares by Levenberg-Marquardt, written out for two
//   parameters. With residuals r_i = Phi(x_i) - Psi(x_i) and J the 300 x 2
//   matrix of their derivatives, each step solves
//       (J^T J + mu diag(J^T J)) step = -J^T r
//   (Levenberg 1944; Marquardt 1963, Eq. 10 with his diagonal scaling). mu
//   small makes it a Gauss-Newton step (fast near the answer), mu large a
//   short gradient step (safe far from it). A step that lowers the sum of
//   squares is accepted and mu shrinks; one that does not is undone and mu
//   grows. Same sample points as umap-learn's find_ab_params: 300 values of
//   d from 0 to 3 x spread, and the same starting point, a = b = 1.
// Input:  spread > 0 (1 by default), 0 <= minDist < 3 x spread.
// Output: { a, b }. For spread 1, min_dist 0.1: a = 1.5769, b = 0.8951.
// Cost:   time O(300 x iterations), a few dozen iterations; memory O(300).
export function findAB(spread = DEFAULTS.spread, minDist = DEFAULTS.minDist) {
  if (!(spread > 0)) throw new RangeError(`spread must be positive, got ${spread}`);
  if (!(minDist >= 0 && minDist < 3 * spread)) {
    throw new RangeError(`min_dist must be from 0 to below 3 x spread (${3 * spread}), got ${minDist}`);
  }
  const SAMPLES = 300;
  const xs = new Float64Array(SAMPLES);         // the distances the two curves are compared at
  const target = new Float64Array(SAMPLES);     // Psi at those distances
  const logX = new Float64Array(SAMPLES);       // ln(x), needed by the derivative with respect to b
  for (let i = 0; i < SAMPLES; i++) {
    const x = (3 * spread * i) / (SAMPLES - 1); // linspace(0, 3 spread, 300)
    xs[i] = x;
    target[i] = x < minDist ? 1 : Math.exp(-(x - minDist) / spread);
    logX[i] = x > 0 ? Math.log(x) : 0;          // at x = 0 the term it multiplies is 0 anyway
  }

  // Sum of squared residuals at (a, b).
  const cost = (a, b) => {
    let sum = 0;
    for (let i = 0; i < SAMPLES; i++) {
      const r = 1 / (1 + a * Math.pow(xs[i], 2 * b)) - target[i];
      sum += r * r;
    }
    return sum;
  };

  let a = 1, b = 1;
  let mu = 1e-3;                                // damping: Marquardt's usual starting value
  let current = cost(a, b);
  for (let iter = 0; iter < 200; iter++) {
    // J^T J (2 x 2, symmetric: jaa, jab, jbb) and J^T r (ga, gb) in one pass.
    let jaa = 0, jab = 0, jbb = 0, ga = 0, gb = 0;
    for (let i = 0; i < SAMPLES; i++) {
      const u = Math.pow(xs[i], 2 * b);         // x^(2b)
      const phi = 1 / (1 + a * u);
      const r = phi - target[i];
      const da = -u * phi * phi;                // d Phi / d a = -x^(2b) / (1 + a x^(2b))^2
      const db = -2 * a * u * logX[i] * phi * phi;   // d Phi / d b = -2 a ln(x) x^(2b) / (1 + a x^(2b))^2
      jaa += da * da; jab += da * db; jbb += db * db;
      ga += da * r; gb += db * r;
    }

    // Try steps with growing damping until one lowers the cost.
    let improved = false;
    for (let attempt = 0; attempt < 30 && !improved; attempt++) {
      const maa = jaa * (1 + mu), mbb = jbb * (1 + mu);   // J^T J + mu diag(J^T J)
      const det = maa * mbb - jab * jab;
      if (det > 0) {
        const stepA = (-ga * mbb + gb * jab) / det;       // the 2 x 2 system solved by Cramer's rule
        const stepB = (-gb * maa + ga * jab) / det;
        const nextA = a + stepA, nextB = b + stepB;
        const next = nextA > 0 && nextB > 0 ? cost(nextA, nextB) : Infinity;   // a, b must stay positive
        if (next < current) {
          const gain = current - next;
          a = nextA; b = nextB; current = next;
          mu = Math.max(mu / 10, 1e-12);                  // it worked: trust Gauss-Newton more
          improved = true;
          if (gain < 1e-15 * (1 + current)) return { a, b };   // the cost has stopped falling: done
          continue;
        }
      }
      mu *= 10;                                           // it did not: shorter, safer step
    }
    if (!improved) break;                                 // no step helps at any damping: this is the minimum
  }
  return { a, b };
}


/**********************************************
 *       5. A starting layout                 *
 **********************************************/

// spectralInit(graph, N, seed)
// What it is for: a good first guess for the 2D layout, so the optimizer
//   starts from a picture that already has the clusters in roughly the right
//   places (a random start can leave pieces of one cluster stranded on
//   opposite sides). The guess is the classic "spectral embedding": use the
//   graph's two smoothest non-constant vibration modes as x and y.
// Formulas: with A the weighted adjacency matrix and D the diagonal matrix of
//   its row sums, the symmetric normalized Laplacian is
//       L = I - D^(-1/2) A D^(-1/2)
//   (paper Algorithm 4, SpectralEmbedding, and Section 3.2; umap-learn
//   spectral.py). Its smallest eigenvalue is 0, with the known eigenvector
//   sqrt(degree): that one says nothing and is skipped. x and y are the
//   eigenvectors of the next two smallest eigenvalues ("evec[1..d+1]").
// Method: the smallest eigenvalues of L are the largest of
//   S = D^(-1/2) A D^(-1/2), so this looks for the largest eigenvectors of S
//   with the Lanczos iteration (largestEigenvector below), one eigenvector at
//   a time. Each search is kept orthogonal to the eigenvectors already known:
//   first only the trivial sqrt(degree), then also the x just found. That
//   "deflation" is what makes the second search find y and not x again, and
//   it is why this does not ask one Lanczos run for both: a single run can
//   only ever produce ONE vector from a repeated eigenvalue (a ring, or any
//   graph with a symmetry, has them), so it would silently skip to the wrong
//   eigenvector. A graph in several pieces is covered by the same code: each
//   extra piece adds another eigenvalue 0 whose eigenvector, found first, is
//   constant on each piece with different signs, so the pieces start apart.
// Then, like umap-learn (noisy_scale_coords): scale so the largest
//   |coordinate| is 10, and add normal noise of standard deviation 0.0001 so
//   that no two points start at exactly the same spot.
// Input:  graph = { rows, cols, weights } from fuzzyGraph; N = number of
//         cells; seed = integer for the start vectors and the noise;
//         nComponents = 2 (x, y) or 3 (x, y, z): how many eigenvectors,
//         the smallest non-trivial ones, in order. (umap-learn: n_components
//         + 1 eigenvectors, the first, trivial one dropped.)
// Output: { Y: Float64Array(nComponents * N), converged, steps, residual }
//         With nComponents = 2, exactly what it was before 3D existed: the
//         same searches, drawing the same random numbers.
//         converged false means an eigenvector was not found within its
//         budget of LANCZOS_MAX_STEPS steps; Y is then only the best estimate
//         so far, and the caller should start from pcaInit instead (runUMAP
//         and the worker do). steps = Lanczos steps used in all; residual =
//         the larger of the two eigenvectors' final residuals.
// Cost:   a search of m steps costs O(m E + m^2 N) time (products + keeping
//         the basis orthogonal). Memory O(M N) for the basis, M = the step
//         budget: 300 x N doubles = 6 MB at N = 2,638, allocated once and
//         used by both searches. Typically m is 30 to 100 here.
export function spectralInit(graph, N, seed, nComponents = 2) {
  const { rows, cols, weights } = graph;
  const E = weights.length;
  const DIM = checkComponents(nComponents);     // eigenvectors wanted

  // 1 / sqrt(degree) for every vertex, and the entries of S for every edge.
  const invSqrtDegree = new Float64Array(N);
  for (let e = 0; e < E; e++) {
    invSqrtDegree[rows[e]] += weights[e];       // first holds the degree...
    invSqrtDegree[cols[e]] += weights[e];
  }
  // The eigenvectors known so far, unit length, one after another: slot 0 is
  // the trivial sqrt(degree); slots 1 and 2 are filled in as x and y are found.
  const known = new Float64Array((1 + DIM) * N);
  let norm = 0;
  for (let i = 0; i < N; i++) {
    const degree = invSqrtDegree[i];
    known[i] = Math.sqrt(degree);
    norm += degree;
    invSqrtDegree[i] = degree > 0 ? 1 / Math.sqrt(degree) : 0;   // ...then 1 / sqrt of it (0 for a cell with no edges)
  }
  norm = Math.sqrt(norm);
  if (norm > 0) for (let i = 0; i < N; i++) known[i] /= norm;
  const S = new Float64Array(E);                // S_ij = w_ij / sqrt(degree_i degree_j)
  for (let e = 0; e < E; e++) S[e] = weights[e] * invSqrtDegree[rows[e]] * invSqrtDegree[cols[e]];

  // Scratch for the Lanczos runs, allocated once and reused by both.
  const budget = Math.min(LANCZOS_MAX_STEPS, Math.max(1, N - 1));
  const work = {
    Q: new Float64Array((budget + 1) * N),      // the basis: vector m is Q[m * N .. (m + 1) * N)
    alpha: new Float64Array(budget),            // diagonal of the tridiagonal matrix T
    beta: new Float64Array(budget),             // its off-diagonal: beta[m] links basis vectors m and m + 1
    v: new Float64Array(N),                     // the vector being built
    diag: new Float64Array(budget),             // copies of alpha and beta for tridiagonalEigen, which overwrites them
    off: new Float64Array(budget),
    lastRow: new Float64Array(budget),          // last component of every eigenvector of T
    Z: new Float64Array(budget * budget),       // all eigenvectors of T, for the final answer
  };

  const rng = mulberry32(seed);
  let converged = true;
  let steps = 0;
  let residual = 0;
  for (let c = 0; c < DIM; c++) {
    const found = largestEigenvector(rows, cols, S, N, known, 1 + c, rng, work);
    steps += found.steps;
    if (found.residual > residual) residual = found.residual;
    if (!found.converged) converged = false;
  }

  const Y = new Float64Array(DIM * N);
  for (let c = 0; c < DIM; c++) {
    const from = (1 + c) * N;                   // c = 0: largest eigenvalue of S = smallest non-trivial of L
    for (let i = 0; i < N; i++) Y[DIM * i + c] = known[from + i];
  }
  scaleAndJitter(Y, rng);
  return { Y, converged, steps, residual };
}

// largestEigenvector(rows, cols, S, N, known, count, rng, work)
// What it is for: the eigenvector of the largest eigenvalue of the sparse
//   symmetric matrix S, among the vectors orthogonal to the `count`
//   eigenvectors already known. One call of this is one coordinate of the
//   spectral start.
// Method: the Lanczos iteration (Lanczos 1950). Repeatedly multiply a vector
//   by S (a sparse product over the edge list, O(E)) and keep the results as
//   an orthonormal basis Q. In that basis S becomes a small tridiagonal
//   matrix T (diagonal alpha, off-diagonal beta) whose largest eigenvalue
//   and eigenvector s approximate S's: the eigenvector of S is Q s. Two
//   standard safeguards:
//     - Full reorthogonalization: every new basis vector is made orthogonal
//       to ALL earlier ones (twice), not just the last two. In exact
//       arithmetic the last two suffice; in floating point the basis slowly
//       loses orthogonality and copies of converged eigenvectors appear
//       (Paige 1976). At a few hundred steps the full version costs little.
//     - Deflation: the known eigenvectors are projected out of the start
//       vector and of every new vector, so they cannot be found again.
//   Every LANCZOS_CHECK_EVERY steps the tridiagonal problem is solved and the
//   run stops once the residual is under LANCZOS_TOLERANCE. The residual
//   needs no extra work: for an eigenpair (theta, s) of T, the vector Q s
//   misses being an eigenvector of S by exactly |beta_m x (last entry of s)|.
// Input:  rows, cols, S = the matrix as an edge list: S[e] is the entry for
//         the pair (rows[e], cols[e]) and, by symmetry, (cols[e], rows[e]).
//         known = Float64Array holding unit vectors of length N one after
//         another; the first `count` are deflated. The result is written
//         into slot `count`, so the next call deflates it too.
//         rng = random stream for the start vector. work = scratch buffers
//         (see spectralInit), reused across calls.
// Output: { converged, steps, residual }; the eigenvector is in
//         known[count * N .. (count + 1) * N), unit length (all zeros if no
//         direction is left, as in a graph with fewer cells than coordinates).
// Cost:   m steps: time O(m E + m^2 (N + count)), plus O(m^3) once at the end
//         for T's eigenvectors. No allocation.
function largestEigenvector(rows, cols, S, N, known, count, rng, work) {
  const { Q, alpha, beta, v, diag, off, lastRow, Z } = work;
  const E = S.length;
  const out = count * N;                        // where the answer goes in `known`
  known.fill(0, out, out + N);
  // After deflation only N - count dimensions are left to search.
  const maxSteps = Math.min(alpha.length, N - count);

  // Start vector: random, with the known directions removed, unit length.
  for (let i = 0; i < N; i++) v[i] = randn(rng);
  for (let p = 0; p < count; p++) removeDirection(v, known, p * N, N);
  let length = Math.sqrt(dotRange(v, 0, v, 0, N));
  if (maxSteps < 1 || !(length > 1e-10)) return { converged: true, steps: 0, residual: 0 };   // nothing left to find
  for (let i = 0; i < N; i++) Q[i] = v[i] / length;

  let steps = 0;
  let converged = false;
  let residual = Infinity;
  while (steps < maxSteps) {
    const m = steps;
    const qm = m * N;                           // where basis vector m starts in Q

    // v = S q_m: one sparse matrix-vector product over the edge list. Each
    // undirected edge contributes to both of its ends.
    v.fill(0);
    for (let e = 0; e < E; e++) {
      const i = rows[e], j = cols[e], s = S[e];
      v[i] += s * Q[qm + j];
      v[j] += s * Q[qm + i];
    }
    alpha[m] = dotRange(v, 0, Q, qm, N);        // T's diagonal entry: q_m^T S q_m

    // Make v orthogonal to the known eigenvectors and to every basis vector
    // so far, twice. (The first pass includes the classic three-term
    // recurrence, v -= alpha q_m + beta q_(m-1); the second mops up rounding.)
    for (let pass = 0; pass < 2; pass++) {
      for (let p = 0; p < count; p++) removeDirection(v, known, p * N, N);
      for (let p = 0; p <= m; p++) removeDirection(v, Q, p * N, N);
    }

    length = Math.sqrt(dotRange(v, 0, v, 0, N));
    beta[m] = length;
    steps = m + 1;

    // Nothing left: the basis already spans everything S can reach from the
    // start vector, so T's eigenvectors are exact. (Happens on small or very
    // regular graphs.)
    const exhausted = length < 1e-10;
    if (!exhausted && steps < maxSteps) for (let i = 0; i < N; i++) Q[steps * N + i] = v[i] / length;

    if (exhausted || steps % LANCZOS_CHECK_EVERY === 0 || steps === maxSteps) {
      // Eigenvalues of the steps x steps matrix T, tracking only the last
      // component of each eigenvector: all the convergence test needs, and
      // it keeps this check O(steps^2).
      diag.set(alpha.subarray(0, steps));
      off.set(beta.subarray(0, steps));
      lastRow.fill(0, 0, steps);
      lastRow[steps - 1] = 1;                   // the last row of the identity
      tridiagonalEigen(diag, off, steps, lastRow, 1);
      residual = exhausted ? 0 : Math.abs(length * lastRow[indexOfLargest(diag, steps)]);
      if (residual < LANCZOS_TOLERANCE) { converged = true; break; }
    }
  }

  // The eigenvector itself: solve T once more, this time with all of its
  // eigenvectors (steps x steps), take the one of the largest eigenvalue,
  // and combine the basis vectors with it: eigenvector of S = Q s.
  Z.fill(0, 0, steps * steps);
  for (let p = 0; p < steps; p++) Z[p * steps + p] = 1;   // identity
  diag.set(alpha.subarray(0, steps));
  off.set(beta.subarray(0, steps));
  tridiagonalEigen(diag, off, steps, Z, steps);
  const column = indexOfLargest(diag, steps);
  for (let p = 0; p < steps; p++) {
    const coefficient = Z[p * steps + column];
    const qp = p * N;
    for (let i = 0; i < N; i++) known[out + i] += coefficient * Q[qp + i];
  }
  // Unit length, so that it can be deflated by the next search.
  length = Math.sqrt(dotRange(known, out, known, out, N));
  if (length > 0) for (let i = 0; i < N; i++) known[out + i] /= length;
  return { converged, steps, residual };
}

// pcaInit(X, seed, nComponents)
// What it is for: the fallback start when spectralInit does not converge.
//   The data is already PCA coordinates, so its first nComponents columns
//   are PC1, PC2 (and PC3): use them as x, y (and z), scaled and jittered the
//   same way as the spectral start (umap-learn does the same for init='pca').
// Input:  X = N rows with at least nComponents columns; seed = integer for
//         the noise; nComponents = 2 or 3.
// Output: Float64Array(nComponents * N).
// Cost:   O(N * nComponents) time and memory.
export function pcaInit(X, seed, nComponents = 2) {
  const N = X.length;
  const dims = checkComponents(nComponents);
  if (X[0].length < dims) throw new RangeError(`a PCA start needs at least ${dims} columns, and the data has ${X[0].length}`);
  const Y = new Float64Array(dims * N);
  for (let i = 0; i < N; i++) for (let c = 0; c < dims; c++) Y[dims * i + c] = X[i][c];
  scaleAndJitter(Y, mulberry32(seed));
  return Y;
}

// checkComponents(nComponents)
// What it is for: the numbers of dimensions this page can draw: 2 or 3.
//   (umap-learn takes any n_components; a picture cannot.)
// Output: nComponents, or throws a RangeError. O(1).
export function checkComponents(nComponents) {
  if (nComponents !== 2 && nComponents !== 3) {
    throw new RangeError(`n_components must be 2 or 3, got ${JSON.stringify(nComponents)}`);
  }
  return nComponents;
}

// umap-learn's noisy_scale_coords: one scale factor for the whole layout so
// that its largest |coordinate| is INIT_MAX_COORD, then a little normal noise.
// O(N).
function scaleAndJitter(Y, rng) {
  let largest = 0;
  for (let t = 0; t < Y.length; t++) if (Math.abs(Y[t]) > largest) largest = Math.abs(Y[t]);
  const expansion = largest > 0 ? INIT_MAX_COORD / largest : 1;
  for (let t = 0; t < Y.length; t++) Y[t] = Y[t] * expansion + INIT_NOISE * randn(rng);
}

// rescaleToBox(Y)
// What it is for: the last thing umap-learn does to a start layout before
//   optimizing (simplicial_set_embedding, compatibility layout):
//       y = 10 x (y - min) / (max - min),   for every column separately
//   so every start, spectral or PCA, fills the square (or cube) from 0 to
//   10. The optimizer's forces are tuned for distances of that size.
// Input:  Y = Float64Array(dims * N), changed in place; dims = 2 or 3.
// Output: the same Y.
// Cost:   O(N * dims) time, no memory.
export function rescaleToBox(Y, dims = 2) {
  for (let axis = 0; axis < dims; axis++) {
    let low = Infinity, high = -Infinity;
    for (let t = axis; t < Y.length; t += dims) {
      if (Y[t] < low) low = Y[t];
      if (Y[t] > high) high = Y[t];
    }
    const scale = high > low ? 10 / (high - low) : 0;   // a column that is one value collapses to 0
    for (let t = axis; t < Y.length; t += dims) Y[t] = (Y[t] - low) * scale;
  }
  return Y;
}

// Dot product of two length-n stretches of (possibly the same) arrays.
function dotRange(u, uAt, w, wAt, n) {
  let sum = 0;
  for (let i = 0; i < n; i++) sum += u[uAt + i] * w[wAt + i];
  return sum;
}

// v -= (v . q) q, where q is the unit vector stored at basis[at .. at + n).
// One Gram-Schmidt step: afterwards v has no component along q.
function removeDirection(v, basis, at, n) {
  const along = dotRange(v, 0, basis, at, n);
  for (let i = 0; i < n; i++) v[i] -= along * basis[at + i];
}

// Position of the largest of the first n entries of `values`. O(n).
function indexOfLargest(values, n) {
  let best = 0;
  for (let p = 1; p < n; p++) if (values[p] > values[best]) best = p;
  return best;
}

// tridiagonalEigen(d, e, n, Z, zRows)
// What it is for: all eigenvalues, and as much of the eigenvectors as asked
//   for, of a symmetric tridiagonal matrix: the small matrix T that the
//   Lanczos iteration reduces the big problem to.
// Method: the implicit QL algorithm with Wilkinson shifts (Bowdler, Martin,
//   Reinsch & Wilkinson 1968, the "tql2" routine of EISPACK). It chases the
//   off-diagonal entries to zero with plane rotations; what is left on the
//   diagonal are the eigenvalues. Applying the same rotations to the columns
//   of Z turns Z into (rows of) the eigenvector matrix.
// Input:  d = diagonal, n entries. Overwritten with the eigenvalues, unsorted.
//         e = off-diagonal: e[i] links d[i] and d[i + 1] (n - 1 entries used;
//             e needs room for n). Destroyed.
//         Z = zRows x n numbers, row-major. Give the identity (zRows = n) to
//             get every eigenvector: column j is the eigenvector of d[j]. Give
//             just the identity's last row (zRows = 1) to get only the last
//             component of every eigenvector, at 1/n of the cost.
// Output: nothing (d and Z are overwritten).
// Cost:   time O(n^2) for the eigenvalues + O(zRows x n^2) for Z: O(n^3)
//         with all eigenvectors, O(n^2) with one row. No memory of its own.
function tridiagonalEigen(d, e, n, Z, zRows) {
  e[n - 1] = 0;                                 // there is nothing below the last diagonal entry
  for (let l = 0; l < n; l++) {
    let sweeps = 0;
    for (;;) {
      // Find the first negligible off-diagonal entry at or after l: the
      // matrix splits there, and d[l..m] is a smaller problem of its own.
      let m = l;
      for (; m < n - 1; m++) {
        const scale = Math.abs(d[m]) + Math.abs(d[m + 1]);
        if (Math.abs(e[m]) <= Number.EPSILON * scale) break;
      }
      if (m === l) break;                       // d[l] has separated: it is an eigenvalue
      if (++sweeps > 60) throw new Error('tridiagonalEigen: the QL iteration did not converge');

      // Wilkinson's shift: the eigenvalue of the leading 2 x 2 block that is
      // nearer to d[l]. It makes e[l] shrink cubically.
      let g = (d[l + 1] - d[l]) / (2 * e[l]);
      let r = Math.hypot(g, 1);
      g = d[m] - d[l] + e[l] / (g + (g >= 0 ? r : -r));
      let s = 1, c = 1, p = 0;
      let i = m - 1;
      for (; i >= l; i--) {
        // One plane rotation, chosen to push the bulge one row up.
        let f = s * e[i];
        const b = c * e[i];
        r = Math.hypot(f, g);
        e[i + 1] = r;
        if (r === 0) {                          // the bulge vanished early: recover and restart this l
          d[i + 1] -= p;
          e[m] = 0;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - p;
        r = (d[i] - g) * s + 2 * c * b;
        p = s * r;
        d[i + 1] = g + p;
        g = c * r - b;
        // The same rotation applied to columns i and i + 1 of Z.
        for (let row = 0; row < zRows; row++) {
          const at = row * n + i;
          f = Z[at + 1];
          Z[at + 1] = s * Z[at] + c * f;
          Z[at] = c * Z[at] - s * f;
        }
      }
      if (r === 0 && i >= l) continue;
      d[l] -= p;
      e[l] = g;
      e[m] = 0;
    }
  }
}


/**********************************************
 *     6. The layout: stochastic gradient     *
 **********************************************/

// makeOptimizerState(graph, Y, options)
// What it is for: everything optimizeEpoch needs, allocated once, so that an
//   epoch itself allocates nothing.
// The sampling schedule (umap-learn make_epochs_per_sample and
//   optimize_layout_euclidean): Algorithm 5 of the paper says "sample each
//   edge with probability equal to its weight". umap-learn gets the same
//   average without random numbers: the strongest edge is used every epoch,
//   and an edge of weight w every max(w) / w epochs. Each edge carries the
//   epoch at which it is next due; when that epoch arrives it is used and
//   the due date moves on by its period. Negative samples have their own
//   period, negativeSampleRate times shorter, so on average every use of an
//   edge comes with negativeSampleRate of them.
// Input:  graph = { n, rows, cols, weights } from fuzzyGraph.
//         Y     = Float64Array(dims * N) start layout (rescaleToBox already
//                 applied). The optimizer moves it in place.
//         options = { a, b, nEpochs, negativeSampleRate, learningRate, seed,
//                     nComponents }; nComponents = dims, 2 or 3.
// Output: the state object described by its fields below.
// Cost:   O(E) time and memory (four doubles per edge).
export function makeOptimizerState(graph, Y, {
  a, b,
  nEpochs = DEFAULTS.nEpochs,
  negativeSampleRate = DEFAULTS.negativeSampleRate,
  learningRate = DEFAULTS.learningRate,
  seed = DEFAULTS.seed,
  nComponents = 2,
} = {}) {
  checkComponents(nComponents);
  const E = graph.weights.length;
  let largest = 0;
  for (let e = 0; e < E; e++) if (graph.weights[e] > largest) largest = graph.weights[e];

  const epochsPerSample = new Float64Array(E);          // an edge's period: max(w) / w, at least 1
  const epochsPerNegativeSample = new Float64Array(E);  // the period of its negative samples
  for (let e = 0; e < E; e++) {
    epochsPerSample[e] = largest / graph.weights[e];
    epochsPerNegativeSample[e] = epochsPerSample[e] / negativeSampleRate;
  }
  return {
    Y,
    n: graph.n,
    head: graph.rows,                                   // one end of each edge
    tail: graph.cols,                                   // the other end
    epochsPerSample,
    epochOfNextSample: epochsPerSample.slice(),         // first due after one period (as umap-learn)
    epochsPerNegativeSample,
    epochOfNextNegativeSample: epochsPerNegativeSample.slice(),
    a, b,
    nEpochs,
    learningRate,
    // Its own random stream (the seed with its bits scrambled), so the
    // negative samples do not replay the numbers spectralInit drew.
    rng: mulberry32((seed ^ 0x9e3779b9) >>> 0),
    epoch: 0,                                           // epochs done so far
    dims: nComponents,                                  // coordinates per cell in Y
  };
}

// optimizeEpoch(state)
// What it is for: one pass of the layout. Every edge that is due this epoch
//   pulls its two ends together, and each end is pushed away from a few
//   randomly picked cells. Repeated nEpochs times with a shrinking step, this
//   is stochastic gradient descent on the cross entropy between the graph
//   and the 2D picture (paper Eq. 1 and Eq. 13; Algorithm 5).
// It follows umap-learn's _optimize_layout_euclidean_single_epoch line for
//   line. With d = |y_i - y_j| and Phi(d) = 1 / (1 + a d^(2b)) (Eq. 17):
//
//   attraction, along an edge (i, j): move y_i by alpha x the gradient of log Phi
//       grad = [ -2 a b d^(2(b-1)) / (1 + a d^(2b)) ] (y_i - y_j)
//     and y_j by the opposite ("move_other"). (Paper Section 3.2; the
//     denominator printed there, 1 + d^2, is the a = b = 1 case.)
//
//   repulsion, from a random cell c: move y_i by alpha x the gradient of log(1 - Phi)
//       grad = [ 2 gamma b / ((0.001 + d^2)(1 + a d^(2b))) ] (y_i - y_c)
//     Only y_i moves. (Paper Section 3.2; 0.001 is its epsilon, gamma is
//     umap-learn's repulsion_strength, 1.)
//
//   Every component of a gradient is clipped to [-4, 4] before it is used,
//   so that two points that land almost on top of each other are not thrown
//   off the picture.
//
//   Step size: alpha = learningRate x (1 - epoch / nEpochs), epoch = 0, 1, ...
//   (Algorithm 5: "alpha <- 1.0 - e / n-epochs". umap-learn's 0.5.x loop is
//   one epoch late with this, using the full step for the first two epochs;
//   this follows the paper.)
//
//   Each undirected edge is stored once and applied in both directions, i
//   pulled toward j with i's negative samples, then j toward i with j's.
//   umap-learn stores both directions as separate entries with identical
//   schedules, so the updates are the same ones in a different order.
// Input:  state from makeOptimizerState. Changed in place: Y, the two
//         "next due" arrays, the random stream and state.epoch (+ 1).
// Output: nothing.
// Cost:   time O(sum of w / max(w) over edges x (1 + negativeSampleRate)):
//         about 19,000 attractive and 96,000 repulsive updates per epoch at
//         N = 2,638, one Math.pow each. No allocation.
export function optimizeEpoch(state) {
  if (state.dims === 3) { optimizeEpoch3(state); return; }   // 2D below is the code it always was
  const {
    Y, n: N, head, tail,
    epochsPerSample, epochOfNextSample, epochsPerNegativeSample, epochOfNextNegativeSample,
    a, b, rng,
  } = state;
  const E = head.length;
  const epoch = state.epoch;
  const alpha = state.learningRate * (1 - epoch / state.nEpochs);   // shrinks linearly to 0
  const attractScale = -2 * a * b;              // constant factors, hoisted out of the loop
  const repelScale = 2 * GAMMA * b;

  for (let e = 0; e < E; e++) {
    if (epochOfNextSample[e] > epoch) continue; // this edge is not due yet

    // How many negative samples each end has earned since they were last
    // drawn: (time passed) / (their period), rounded down.
    const negatives = Math.floor((epoch - epochOfNextNegativeSample[e]) / epochsPerNegativeSample[e]);

    for (let direction = 0; direction < 2; direction++) {
      const i = 2 * (direction === 0 ? head[e] : tail[e]);   // offset of the "current" point's x in Y
      const j = 2 * (direction === 0 ? tail[e] : head[e]);   // offset of the other end's x

      // --- attraction along the edge ---
      let dx = Y[i] - Y[j];
      let dy = Y[i + 1] - Y[j + 1];
      let d2 = dx * dx + dy * dy;               // squared distance: d^2
      if (d2 > 0) {
        const powB = Math.pow(d2, b);           // d^(2b), the one pow of this update
        // -2ab d^(2(b-1)) / (1 + a d^(2b)), with d^(2(b-1)) written as d^(2b) / d^2.
        const coefficient = (attractScale * powB) / (d2 * (a * powB + 1));
        let gx = coefficient * dx;              // gradient of log Phi, x component
        let gy = coefficient * dy;
        if (gx > CLIP) gx = CLIP; else if (gx < -CLIP) gx = -CLIP;   // clip to [-4, 4]
        if (gy > CLIP) gy = CLIP; else if (gy < -CLIP) gy = -CLIP;
        Y[i] += gx * alpha;                     // the current point moves toward the other end,
        Y[i + 1] += gy * alpha;
        Y[j] -= gx * alpha;                     // and the other end moves toward it (move_other)
        Y[j + 1] -= gy * alpha;
      }                                         // d = 0: already together, nothing to pull

      // --- repulsion from randomly picked cells ---
      for (let s = 0; s < negatives; s++) {
        const c = 2 * Math.floor(rng() * N);    // a uniformly random cell (paper Section 4.1: uniform is a good approximation)
        dx = Y[i] - Y[c];                       // Y[i] is read again: the attraction above, and earlier
        dy = Y[i + 1] - Y[c + 1];               // samples, have already moved it
        d2 = dx * dx + dy * dy;
        if (!(d2 > 0)) continue;                // the cell picked itself, or sits exactly on it: no direction to push in
        // 2 gamma b / ((0.001 + d^2)(1 + a d^(2b)))
        const coefficient = repelScale / ((EPSILON + d2) * (a * Math.pow(d2, b) + 1));
        let gx = coefficient * dx;              // gradient of log(1 - Phi), x component
        let gy = coefficient * dy;
        if (gx > CLIP) gx = CLIP; else if (gx < -CLIP) gx = -CLIP;
        if (gy > CLIP) gy = CLIP; else if (gy < -CLIP) gy = -CLIP;
        Y[i] += gx * alpha;                     // only the current point moves
        Y[i + 1] += gy * alpha;
      }
    }

    epochOfNextSample[e] += epochsPerSample[e];                         // due again one period later
    epochOfNextNegativeSample[e] += negatives * epochsPerNegativeSample[e];   // the samples just drawn are paid for
  }
  state.epoch = epoch + 1;
}

// optimizeEpoch3(state)
// What it is for: optimizeEpoch for a 3D layout. The same updates, edge for
//   edge and sample for sample, with a third coordinate in every distance and
//   every move: the forces depend on the distance only, so nothing else
//   changes (umap-learn's loop is the same for any n_components). The a, b
//   curve, the schedule of samples, the negative sampling and the clip to
//   [-4, 4] per component are untouched. It draws the same random numbers in
//   the same order as the 2D version.
// Input:  state from makeOptimizerState with nComponents 3. Changed in place.
// Output: nothing.
// Cost:   as optimizeEpoch, plus a third coordinate per update.
function optimizeEpoch3(state) {
  const {
    Y, n: N, head, tail,
    epochsPerSample, epochOfNextSample, epochsPerNegativeSample, epochOfNextNegativeSample,
    a, b, rng,
  } = state;
  const E = head.length;
  const epoch = state.epoch;
  const alpha = state.learningRate * (1 - epoch / state.nEpochs);
  const attractScale = -2 * a * b;
  const repelScale = 2 * GAMMA * b;
  const clip = (g) => (g > CLIP ? CLIP : g < -CLIP ? -CLIP : g);

  for (let e = 0; e < E; e++) {
    if (epochOfNextSample[e] > epoch) continue;
    const negatives = Math.floor((epoch - epochOfNextNegativeSample[e]) / epochsPerNegativeSample[e]);

    for (let direction = 0; direction < 2; direction++) {
      const i = 3 * (direction === 0 ? head[e] : tail[e]);
      const j = 3 * (direction === 0 ? tail[e] : head[e]);

      // --- attraction along the edge ---
      let dx = Y[i] - Y[j], dy = Y[i + 1] - Y[j + 1], dz = Y[i + 2] - Y[j + 2];
      let d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > 0) {
        const powB = Math.pow(d2, b);
        const coefficient = (attractScale * powB) / (d2 * (a * powB + 1));
        const gx = clip(coefficient * dx), gy = clip(coefficient * dy), gz = clip(coefficient * dz);
        Y[i] += gx * alpha; Y[i + 1] += gy * alpha; Y[i + 2] += gz * alpha;
        Y[j] -= gx * alpha; Y[j + 1] -= gy * alpha; Y[j + 2] -= gz * alpha;
      }

      // --- repulsion from randomly picked cells ---
      for (let s = 0; s < negatives; s++) {
        const c = 3 * Math.floor(rng() * N);
        dx = Y[i] - Y[c]; dy = Y[i + 1] - Y[c + 1]; dz = Y[i + 2] - Y[c + 2];
        d2 = dx * dx + dy * dy + dz * dz;
        if (!(d2 > 0)) continue;
        const coefficient = repelScale / ((EPSILON + d2) * (a * Math.pow(d2, b) + 1));
        Y[i] += clip(coefficient * dx) * alpha;
        Y[i + 1] += clip(coefficient * dy) * alpha;
        Y[i + 2] += clip(coefficient * dz) * alpha;
      }
    }

    epochOfNextSample[e] += epochsPerSample[e];
    epochOfNextNegativeSample[e] += negatives * epochsPerNegativeSample[e];
  }
  state.epoch = epoch + 1;
}


/**********************************************
 *           7. The whole pipeline            *
 **********************************************/

// runUMAP(X, options)
// What it is for: UMAP from the data to the finished layout in one call, for
//   tests and for Node. (The page uses src/umapWorker.js, which runs the same
//   steps in slices so that pause and stop work.)
// Input:  X = N rows of D numbers.
//         options = { nNeighbors = 15, minDist = 0.1, spread = 1,
//                     nEpochs = 500, negativeSampleRate = 5, learningRate = 1,
//                     seed = 42, nComponents = 2, onEpoch = null }
//         onEpoch(Y, epoch) = optional callback after every epoch. Y is the
//                     live array: copy it if you keep it. Return false to stop.
// Output: { Y, graph, a, b, init, timings }
//         Y       = Float64Array(nComponents * N), the layout
//         graph   = the fuzzy graph that was laid out
//         init    = 'spectral', or 'pca' if the spectral start did not converge
//         timings = milliseconds per phase: neighbors, graph, init, optimize
// Cost:   time O(N^2 D) for the neighbors + O(nEpochs x N k) for the layout;
//         memory one transient N x N matrix (see knnGraph), then O(N k).
export function runUMAP(X, {
  nNeighbors = DEFAULTS.nNeighbors,
  minDist = DEFAULTS.minDist,
  spread = DEFAULTS.spread,
  nEpochs = DEFAULTS.nEpochs,
  negativeSampleRate = DEFAULTS.negativeSampleRate,
  learningRate = DEFAULTS.learningRate,
  seed = DEFAULTS.seed,
  nComponents = 2,
  onEpoch = null,
} = {}) {
  const N = X.length;
  const timings = {};
  let mark = performance.now();
  const lap = (name) => { const now = performance.now(); timings[name] = now - mark; mark = now; };

  const knn = knnGraph(X, nNeighbors);                          // Algorithm 2, first line
  lap('neighbors');

  const { rho, sigma } = smoothKnnDist(knn.distances, nNeighbors);   // Algorithm 3
  const graph = fuzzyGraph(knn, rho, sigma, { nEpochs });       // Algorithm 2 + the union of Algorithm 1
  const { a, b } = findAB(spread, minDist);                     // Definition 11
  lap('graph');

  const spectral = spectralInit(graph, N, seed, nComponents);   // Algorithm 4
  const init = spectral.converged ? 'spectral' : 'pca';
  const Y = rescaleToBox(spectral.converged ? spectral.Y : pcaInit(X, seed, nComponents), nComponents);
  lap('init');

  const state = makeOptimizerState(graph, Y, { a, b, nEpochs, negativeSampleRate, learningRate, seed, nComponents });
  while (state.epoch < nEpochs) {                               // Algorithm 5
    optimizeEpoch(state);
    if (onEpoch && onEpoch(Y, state.epoch) === false) break;    // caller asked to stop
  }
  lap('optimize');

  return { Y, graph, a, b, init, timings };
}
