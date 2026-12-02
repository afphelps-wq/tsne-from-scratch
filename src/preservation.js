// Per-cell neighbor preservation: for every cell, how many of its nearest
// neighbors in the original data are still its nearest neighbors in the 2D
// picture. The worker computes it once a run is finished (score() in
// worker.js) and the page can color the cells by it.

// perCellPreservation(knnHigh, knnLow)
// (Originally left as a stub for the author. Implemented by Claude on
// 2026-12-02 at the author's request.)
// Input:  knnHigh = N Int32Arrays of length k, as knnIndices in tsne.js
//                   returns them: knnHigh[i] holds the indices of point i's
//                   k nearest neighbors in the original (high-D) data.
//         knnLow  = the same lists for the 2D picture. Same N, same k.
// Does:   For each point i, counts the indices that appear in both
//         knnHigh[i] and knnLow[i] (the neighbors the picture kept), and
//         divides that count by k. Only membership matters, not the order
//         inside a list.
// Output: Float64Array(N). Value i = |knnHigh[i] ∩ knnLow[i]| / k, so
//         0 = all of i's neighbors were lost and 1 = all of them were kept.
//         Throws a RangeError if the two inputs do not hold the same number
//         of lists, or if a list does not have k entries (k = the length of
//         the first list, at least 1).
// How:    one array of N marks, shared by all points. For point i, its
//         neighbors in the data are marked with i + 1; then each of its
//         neighbors in the picture is looked up, and counted if its mark is
//         i + 1. Marking with a number that is different for every point
//         means the array never has to be cleared in between.
//         (A list is assumed to name a point at most once, which is what
//         knnIndices produces.)
// Cost:   O(N x k) time: every entry of both inputs is read once.
//         Memory: the result, plus 4 bytes per point for the marks.
export function perCellPreservation(knnHigh, knnLow) {
  const N = knnHigh.length;
  if (knnLow.length !== N) {
    throw new RangeError(`expected neighbor lists for the same number of points, got ${N} and ${knnLow.length}`);
  }
  const kept = new Float64Array(N);
  if (N === 0) return kept;

  const k = knnHigh[0].length;
  if (k < 1) throw new RangeError('every point needs at least 1 neighbor (k >= 1)');

  const mark = new Int32Array(N);       // mark[j] === i + 1: j is one of i's neighbors in the data
  for (let i = 0; i < N; i++) {
    const inData = knnHigh[i], inPicture = knnLow[i];
    if (inData.length !== k || inPicture.length !== k) {
      throw new RangeError(`point ${i}: expected ${k} neighbors in both lists, got ${inData.length} and ${inPicture.length}`);
    }
    for (let a = 0; a < k; a++) mark[inData[a]] = i + 1;
    let shared = 0;
    for (let a = 0; a < k; a++) if (mark[inPicture[a]] === i + 1) shared += 1;
    kept[i] = shared / k;
  }
  return kept;
}
