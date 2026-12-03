// Shared scoring: every worker scores its finished picture with this file,
// so that the numbers on the Compare tab are computed the same way for every
// algorithm. Two scores, both at k = 10 and both against the same
// high-dimensional data (the 50 principal components):
//
//   trustworthiness   "does the picture invent neighbors?" One number for the
//                     whole picture. The function is tsne.js's, unchanged.
//   kNN preservation  "does the picture keep neighbors?" One number PER CELL:
//                     the share of a cell's 10 nearest neighbors in the data
//                     that are still among its 10 nearest in the picture.
//
// The two are complements. Trustworthiness looks from the picture back at the
// data (are my 2D neighbors real?) and can be high for a picture that tears
// real neighborhoods apart; preservation looks from the data at the picture
// (did my real neighbors come along?).
//
// What a worker sends when it has scored (after the last frame):
//     { type: 'metrics', runId, trustworthiness, k }
//     { type: 'preservation', runId, values, mean, k }
//         values: Float32Array(N), one preservation per cell, transferred
//         mean: their average

import { squaredDistances, trustworthiness } from './tsne.js';
import { scoringK } from './limits.js';

// toRowsND(Y, dims)
// What it is for: squaredDistances (tsne.js) wants one row per point, and a
//   picture arrives flat: [x0, y0, (z0), x1, ...], dims numbers per cell.
//   The same as toRows in tsne.js for dims = 2 (same rows, same numbers), for
//   any number of dimensions.
// Input:  Y = a flat array of dims * N numbers; dims = numbers per point, 1 or more.
// Output: N plain arrays of dims numbers.
//         Throws a RangeError if Y's length is not a multiple of dims.
// Cost:   O(N * dims) time and memory.
export function toRowsND(Y, dims = 2) {
  if (!(Number.isInteger(dims) && dims >= 1)) throw new RangeError(`dims must be a whole number of 1 or more, got ${dims}`);
  if (Y.length % dims !== 0) throw new RangeError(`a picture of ${Y.length} numbers cannot have ${dims} per cell`);
  const N = Y.length / dims;
  const rows = new Array(N);
  for (let i = 0; i < N; i++) {
    const row = new Array(dims);
    for (let c = 0; c < dims; c++) row[c] = Y[dims * i + c];
    rows[i] = row;
  }
  return rows;
}

export const SCORE_K = 10;    // neighborhood size of both scores, on every tab (fewer only for data of under 22 cells: scoringK)

// nearestNeighbors(Dsq, k)
// What it is for: each point's k nearest other points, read off a matrix of
//   pairwise distances. The same answer as knnIndices in tsne.js (the test
//   checks that, ties included), found without sorting: knnIndices sorts all
//   N - 1 candidates of every row, O(N^2 log N) in all, about 0.4 s at
//   N = 2,638; keeping only a running top k is O(N^2) and takes a few
//   milliseconds.
// Method: for each row, the best k so far are kept in order in the output
//   row itself; a candidate that does not beat the current k-th best is
//   rejected with one comparison, otherwise it is inserted in place. Ties go
//   to the lower index, as in knnIndices.
// Input:  Dsq = N rows of N distances (squared is fine: squaring never
//           changes which point is closer). Not modified.
//         k   = neighbors to keep, an integer with 1 <= k < N.
// Output: N Int32Arrays of length k. knn[i][0] is i's nearest neighbor; i
//         itself is never included.
// Cost:   O(N^2 + N k^2) time, O(N k) memory.
export function nearestNeighbors(Dsq, k) {
  const N = Dsq.length;
  if (!(Number.isInteger(k) && k >= 1 && k < N)) {
    throw new RangeError(`k must be an integer with 1 <= k < N (${N}), got ${k}`);
  }
  const knn = new Array(N);
  const best = new Float64Array(k);             // scratch: the distances of the current row's top k, ascending
  for (let i = 0; i < N; i++) {
    const row = Dsq[i];
    const nearest = new Int32Array(k);
    let count = 0;                              // how many of the k slots are filled
    for (let j = 0; j < N; j++) {
      if (j === i) continue;                    // a point is not its own neighbor
      const d = row[j];
      // Full, and not closer than the k-th best: skip. "Not closer" includes
      // equal, so of two equally distant candidates the lower index stays.
      if (count === k && !(d < best[k - 1])) continue;
      let at = count < k ? count : k - 1;
      while (at > 0 && best[at - 1] > d) {      // shift the farther ones right; the last falls off when full
        best[at] = best[at - 1];
        nearest[at] = nearest[at - 1];
        at--;
      }
      best[at] = d;
      nearest[at] = j;
      if (count < k) count++;
    }
    knn[i] = nearest;
  }
  return knn;
}

// knnPreservation(knnHigh, knnLow)
// What it is for: for every cell, how many of its nearest neighbors in the
//   original data are still its nearest neighbors in the 2D picture.
// Formula: value_i = |knnHigh[i] intersect knnLow[i]| / k. Only membership
//   counts, not the order inside a list. 0 = all of cell i's neighbors were
//   lost, 1 = all of them were kept. (Averaged over cells this is the "kNN
//   recall" of Kobak & Berens 2019, Nat. Commun. 10:5416, Methods.)
// Input:  knnHigh = N Int32Arrays of length k: each cell's k nearest
//           neighbors in the original (high-D) data, as nearestNeighbors or
//           knnIndices return them.
//         knnLow  = the same lists for the 2D picture. Same N, same k.
// Output: Float64Array(N).
// Cost:   O(N k) time with one scratch array of N marks (no sets, no
//         allocation per cell); O(N) memory.
export function knnPreservation(knnHigh, knnLow) {
  const N = knnHigh.length;
  if (knnLow.length !== N) throw new RangeError(`knnHigh has ${N} rows but knnLow has ${knnLow.length}`);
  const values = new Float64Array(N);
  if (N === 0) return values;
  const k = knnHigh[0].length;
  // stamp[j] === i + 1 means "j is one of cell i's high-D neighbors". Marking
  // with the cell's own number means the array never has to be cleared
  // between cells.
  const stamp = new Int32Array(N);
  for (let i = 0; i < N; i++) {
    const high = knnHigh[i], low = knnLow[i];
    if (high.length !== k || low.length !== k) throw new RangeError(`row ${i}: every neighbor list must have ${k} entries`);
    for (let m = 0; m < k; m++) stamp[high[m]] = i + 1;
    let kept = 0;
    for (let m = 0; m < k; m++) if (stamp[low[m]] === i + 1) kept++;
    values[i] = kept / k;
  }
  return values;
}

// scoreEmbedding(X, Y, k)
// What it is for: both scores of a finished picture in one call, for tests
//   and for Node. (Workers use scoreAndReport, the same steps with
//   checkpoints between them.)
// Input:  X = N rows of D numbers, the original data; Y = a flat array of
//         dims * N numbers, [x0, y0, (z0), x1, ...], the picture;
//         k = 10, or what scoringK allows for very small data;
//         dims = coordinates per cell in Y (2 or 3). Both scores only use
//         distances, so they mean the same thing for any dims.
// Output: { trustworthiness, preservation: Float64Array(N), meanPreservation, k }
// Cost:   time O(N^2 D) for the distances + O(N^2 log N) for
//         trustworthiness's ranking (about 2 s at N = 2,638); memory two
//         N x N matrices of doubles.
export function scoreEmbedding(X, Y, k = scoringK(X.length, SCORE_K), dims = 2) {
  const Dhigh = squaredDistances(X);
  const Dlow = squaredDistances(toRowsND(Y, dims));
  const preservation = knnPreservation(nearestNeighbors(Dhigh, k), nearestNeighbors(Dlow, k));
  return {
    trustworthiness: trustworthiness(Dhigh, Dlow, k),
    preservation,
    meanPreservation: mean(preservation),
    k,
  };
}

// scoreAndReport(X, Y, { checkpoint, post, k, dims })
// What it is for: the scoring phase of every worker: compute the two scores
//   and send the two messages described at the top of this file, yielding to
//   the message queue between the slow steps so that pause and stop are
//   answered.
// Input:  X = N rows of D numbers; Y = flat picture, dims * N numbers;
//         dims = 2 (default) or 3.
//         checkpoint = async () => boolean: lets queued messages run; false
//           means the run was cancelled.
//         post = (message, transferList) => void: sends a message to the page
//           (the worker adds its runId).
//         k = neighborhood size: 10, or fewer for data of under 22 cells
//           (scoringK in src/limits.js).
// Output: a promise of true if scoring finished, false if it was cancelled.
//         If k is too large for N (the trustworthiness formula needs
//         k < N / 2) or there are too few cells for any k, nothing is
//         scored and true is returned.
// Cost:   as scoreEmbedding. The two N x N matrices are released on return.
export async function scoreAndReport(X, Y, { checkpoint, post, k = scoringK(X.length, SCORE_K), dims = 2 }) {
  if (!(k >= 1 && k < X.length / 2)) return true;   // the formula's own limit on k
  const Dhigh = squaredDistances(X);
  const Dlow = squaredDistances(toRowsND(Y, dims));
  if (!(await checkpoint())) return false;

  // It sorts every row of the high-D distances, about 2 s at N = 2,638, and
  // tsne.js offers it only as one call: messages that arrive during it are
  // handled as soon as it returns.
  post({ type: 'metrics', trustworthiness: trustworthiness(Dhigh, Dlow, k), k });
  if (!(await checkpoint())) return false;

  const preservation = knnPreservation(nearestNeighbors(Dhigh, k), nearestNeighbors(Dlow, k));
  const values = new Float32Array(preservation);          // a 32-bit copy to hand over to the page
  post({ type: 'preservation', values, mean: mean(preservation), k }, [values.buffer]);
  return checkpoint();
}

// The average of a list of numbers (0 for an empty list). O(N).
function mean(values) {
  let sum = 0;
  for (let i = 0; i < values.length; i++) sum += values[i];
  return values.length > 0 ? sum / values.length : 0;
}
