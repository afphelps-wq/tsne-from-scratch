// t-SNE for a picture of any number of dimensions (2 or 3 on this page).
//
// src/tsne.js is the hand-written t-SNE of this project and is not to be
// edited; it lays the cells out in 2D, two numbers per cell. This file holds
// the pieces of it that depend on that "2": the starting layout, the
// low-dimensional similarities Q, the gradient and one optimization step,
// with every loop over (x, y) turned into a loop over `dims` coordinates.
// Everything on the high-dimensional side (distances, the perplexity search,
// P) and the KL divergence do not depend on the picture's layout, and are
// imported from tsne.js unchanged.
//
// Formulas: van der Maaten & Hinton 2008, "Visualizing Data using t-SNE",
// JMLR 9:2579-2605. Low-dimensional similarities with a Student-t kernel of
// one degree of freedom (section 3.3, eq. 4):
//     q_ij = (1 + |y_i - y_j|^2)^-1 / sum_{k != l} (1 + |y_k - y_l|^2)^-1
// and the gradient of KL(P || Q) (eq. 5):
//     dC/dy_i = 4 sum_j (p_ij - q_ij) (y_i - y_j) (1 + |y_i - y_j|^2)^-1
// where |.| is the Euclidean distance in as many dimensions as y has. Nothing
// in either formula is specific to 2D. The optimizer (momentum, gains, early
// exaggeration) is tsne.js's step(), coordinate by coordinate.
//
// The same numbers as tsne.js for dims = 2: every sum adds its terms in the
// order tsne.js adds them (x before y, i before j), and starts from 0 where
// tsne.js starts from its first term, which is exact in floating point
// (0 + a === a). test/tsneND.test.js checks that 200 iterations on 300
// cells give bit-identical positions.
//
// Layout of a picture: Float64Array(dims * N), interleaved
// [x0, y0, (z0), x1, y1, (z1), ...], as in every 'frame' message (see
// "Frames" in data/README.md).

import { mulberry32, randn, klDivergence } from './tsne.js';

export { klDivergence };   // depends only on P, num and Z, not on the picture's layout

// The two picture sizes this page draws. Anything else is refused with a
// message: a 1D or 4D picture could be computed, but nothing could show it.
export const SUPPORTED_DIMS = [2, 3];

// checkDims(dims)
// What it is for: one place that says which numbers of dimensions are
//   allowed, with an error a page can show.
// Output: dims, or throws a RangeError. O(1).
export function checkDims(dims) {
  if (!SUPPORTED_DIMS.includes(dims)) {
    throw new RangeError(`dims must be 2 or 3, got ${JSON.stringify(dims)}`);
  }
  return dims;
}


/**********************************************
 *            The starting layout             *
 **********************************************/

// initY(N, seed, dims)
// What it is for: where the cells start: a tiny random cloud, as in tsne.js
//   (and in van der Maaten & Hinton 2008, section 3.4: "sampling ... from an
//   isotropic Gaussian with small variance 10^-4", which tsne.js reads as a
//   standard deviation of 1e-4).
// Input:  N = cells; seed = integer; dims = 2 or 3.
// Output: Float64Array(dims * N). For dims = 2, exactly tsne.js's initY(N, seed):
//         one generator, one randn per coordinate, in the same order.
// Cost:   O(N * dims) time and memory.
export function initY(N, seed, dims = 2) {
  const rng = mulberry32(seed);
  const Y = new Float64Array(dims * N);
  for (let k = 0; k < dims * N; k++) Y[k] = 1e-4 * randn(rng);
  return Y;
}

// pcaStart(X, dims, std)
// What it is for: the starting layout for "Start from: PCA" in any number of
//   dimensions. The data is already PCA coordinates, so its first `dims`
//   columns are PC1, PC2 (and PC3). Each axis is centered, and all of them
//   are shrunk by ONE factor so that PC1 has standard deviation `std` (the
//   size of initY's cloud). That is scikit-learn's init='pca', and the worker's
//   2D version (pcaY in src/worker.js) with a third column.
// Input:  X = N rows of D numbers, D >= dims; dims = 2 or 3; std = target
//         standard deviation of PC1 (1e-4).
// Output: Float64Array(dims * N). Throws a RangeError if the data has fewer
//         than dims columns or PC1 does not vary.
// Cost:   O(N * dims).
export function pcaStart(X, dims, std) {
  const N = X.length;
  if (X[0].length < dims) {
    throw new RangeError(`init 'pca' in ${dims}D needs at least ${dims} columns, and the data has ${X[0].length}`);
  }
  const mean = new Float64Array(dims);
  for (let i = 0; i < N; i++) for (let c = 0; c < dims; c++) mean[c] += X[i][c];
  for (let c = 0; c < dims; c++) mean[c] /= N;

  let sumSquares = 0;                     // of PC1 around its mean
  for (let i = 0; i < N; i++) sumSquares += (X[i][0] - mean[0]) ** 2;
  const spread = Math.sqrt(sumSquares / N);   // divided by N, as numpy's std
  if (!(spread > 0)) throw new RangeError("init 'pca' needs a first column that is not the same for every row");

  const scale = std / spread;
  const Y = new Float64Array(dims * N);
  for (let i = 0; i < N; i++) for (let c = 0; c < dims; c++) Y[dims * i + c] = (X[i][c] - mean[c]) * scale;
  return Y;
}


/**********************************************
 *           Low-dimensional side             *
 **********************************************/

// computeQ(Y, dims, num)
// What it is for: the unnormalized Student-t similarities of every pair of
//   cells in the picture, w_ij = 1 / (1 + |y_i - y_j|^2), and their sum Z
//   over all ordered pairs (i != j). q_ij = w_ij / Z.
// Input:  Y = Float64Array(dims * N); dims = 2 or 3; num = N Float64Arrays
//         of N to fill (made if left out; the diagonal is never written).
// Output: { num, Z }. num is symmetric.
// Cost:   O(N^2 * dims) time; num is N x N doubles (56 MB at N = 2,638).
export function computeQ(Y, dims, num) {
  const N = Y.length / dims;
  if (!num) num = Array.from({ length: N }, () => new Float64Array(N));
  if (dims === 3) return computeQ3(Y, N, num);
  let sumUpper = 0;                       // over j > i only; the other half is the same
  for (let i = 0; i < N; i++) {
    const at = dims * i;
    const rowI = num[i];
    for (let j = i + 1; j < N; j++) {
      const bt = dims * j;
      let d2 = 0;                         // 0 + dx^2 + dy^2 (+ dz^2): the same sum as tsne.js for 2D
      for (let c = 0; c < dims; c++) {
        const d = Y[at + c] - Y[bt + c];
        d2 += d * d;
      }
      const w = 1 / (1 + d2);
      rowI[j] = w;
      num[j][i] = w;
      sumUpper += w;
    }
  }
  return { num, Z: 2 * sumUpper };
}

// computeQ3: computeQ for dims = 3 with the coordinate loop written out. The
// same sums in the same order (0 + a === a, so dropping the leading 0 changes
// nothing). With computeQ3 and gradient3 a 3D iteration on 2,638 cells takes
// 17 ms in Node on an Apple M3, as long as a 2D one in tsne.js; with the
// generic loops it took 33 ms. Same O(N^2) cost; the innermost loop of the
// whole method simply no longer runs a three-step loop of its own.
function computeQ3(Y, N, num) {
  let sumUpper = 0;
  for (let i = 0; i < N; i++) {
    const at = 3 * i;
    const xi = Y[at], yi = Y[at + 1], zi = Y[at + 2];
    const rowI = num[i];
    for (let j = i + 1; j < N; j++) {
      const bt = 3 * j;
      const dx = xi - Y[bt], dy = yi - Y[bt + 1], dz = zi - Y[bt + 2];
      const w = 1 / (1 + (dx * dx + dy * dy + dz * dz));
      rowI[j] = w;
      num[j][i] = w;
      sumUpper += w;
    }
  }
  return { num, Z: 2 * sumUpper };
}

// gradient(P, num, Z, Y, dims, exaggeration, G)
// What it is for: dC/dy for every coordinate of every cell (eq. 5 above),
//   with P multiplied by `exaggeration` (early exaggeration, section 3.4).
// Input:  P = N x N symmetric affinities (rows of Float64Array); num, Z from
//         computeQ(Y, dims); Y = Float64Array(dims * N); dims = 2 or 3;
//         exaggeration >= 1; G = Float64Array(dims * N) to fill (made if
//         left out, zeroed if given).
// Output: G.
// Cost:   O(N^2 * dims) time, no allocation when G is given.
export function gradient(P, num, Z, Y, dims, exaggeration = 1, G) {
  const N = Y.length / dims;
  if (!G) G = new Float64Array(dims * N);
  else G.fill(0);
  const invZ = 1 / Z;
  if (dims === 3) return gradient3(P, num, invZ, Y, N, exaggeration, G);
  for (let i = 0; i < N; i++) {
    const at = dims * i;
    const Pi = P[i];
    const numI = num[i];
    for (let j = i + 1; j < N; j++) {
      const bt = dims * j;
      const w = numI[j];
      const q = w * invZ;
      const mult = 4 * (exaggeration * Pi[j] - q) * w;
      for (let c = 0; c < dims; c++) {
        const f = mult * (Y[at + c] - Y[bt + c]);
        G[at + c] += f;                   // the pull on i ...
        G[bt + c] -= f;                   // ... and the equal, opposite pull on j
      }
    }
  }
  return G;
}

// gradient3: gradient for dims = 3 with the coordinate loop written out, and
// i's three sums kept in local variables until its row is done (each still
// adds its terms in the same order). Same result, same cost, faster.
function gradient3(P, num, invZ, Y, N, exaggeration, G) {
  for (let i = 0; i < N; i++) {
    const at = 3 * i;
    const xi = Y[at], yi = Y[at + 1], zi = Y[at + 2];
    const Pi = P[i];
    const numI = num[i];
    let gx = G[at], gy = G[at + 1], gz = G[at + 2];   // what the rows before i have already added
    for (let j = i + 1; j < N; j++) {
      const bt = 3 * j;
      const w = numI[j];
      const mult = 4 * (exaggeration * Pi[j] - w * invZ) * w;
      const fx = mult * (xi - Y[bt]), fy = mult * (yi - Y[bt + 1]), fz = mult * (zi - Y[bt + 2]);
      gx += fx; gy += fy; gz += fz;
      G[bt] -= fx; G[bt + 1] -= fy; G[bt + 2] -= fz;
    }
    G[at] = gx; G[at + 1] = gy; G[at + 2] = gz;
  }
  return G;
}

// step(P, state, opts)
// What it is for: one iteration of gradient descent with momentum and
//   per-coordinate gains (Jacobs 1988, as in tsne.js and in van der Maaten's
//   reference implementation), then re-centering the picture on 0.
// Input:  P = N x N affinities.
//         state = { Y, update, gains, iter, dims, num?, G? }: Y, update and
//           gains are Float64Array(dims * N); dims = 2 or 3 (2 if left out);
//           num and G are scratch space made on the first call.
//         opts = { learningRate, exaggeration, exaggerationIters,
//           momentumEarly, momentumLate, minGain }, with tsne.js's defaults.
// Output: nothing; updates state in place and adds 1 to state.iter.
// Cost:   O(N^2 * dims) time; num (N x N) and G (dims * N) allocated once.
export function step(P, state, opts = {}) {
  const dims = state.dims ?? 2;
  const N = state.Y.length / dims;
  const {
    learningRate = Math.max(N / 12 / 4, 50),
    exaggeration = 12, exaggerationIters = 250,
    momentumEarly = 0.5, momentumLate = 0.8,
    minGain = 0.01,
  } = opts;

  if (!state.num) state.num = Array.from({ length: N }, () => new Float64Array(N));
  if (!state.G) state.G = new Float64Array(dims * N);
  if (!state.mean || state.mean.length !== dims) state.mean = new Float64Array(dims);
  const { Y, update, gains, mean } = state;

  const early = state.iter < exaggerationIters;
  const ex = early ? exaggeration : 1;
  const momentum = early ? momentumEarly : momentumLate;

  const { num, Z } = computeQ(Y, dims, state.num);
  const G = gradient(P, num, Z, Y, dims, ex, state.G);

  mean.fill(0);
  for (let k = 0; k < dims * N; k++) {
    // A gain grows while the gradient keeps the sign opposite to the last
    // update (the step is still going the right way), and shrinks otherwise.
    if ((G[k] > 0) !== (update[k] > 0)) gains[k] += 0.2;
    else gains[k] *= 0.8;
    if (gains[k] < minGain) gains[k] = minGain;   // never freeze a coordinate
    update[k] = momentum * update[k] - learningRate * gains[k] * G[k];
    Y[k] += update[k];
    mean[k % dims] += Y[k];               // per axis, in the same order as tsne.js's meanX / meanY
  }
  for (let c = 0; c < dims; c++) mean[c] /= N;
  for (let i = 0; i < N; i++) for (let c = 0; c < dims; c++) Y[dims * i + c] -= mean[c];

  state.iter += 1;
}

// newState(Y, dims)
// What it is for: the optimizer's state for a starting layout, as runTSNE in
//   tsne.js builds it: no momentum yet, every gain 1.
// Output: { Y, update, gains, iter: 0, dims }. O(N * dims).
export function newState(Y, dims) {
  return { Y, update: new Float64Array(Y.length), gains: new Float64Array(Y.length).fill(1), iter: 0, dims };
}
