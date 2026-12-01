// Per-cell neighbor preservation: for every cell, how many of its nearest
// neighbors in the original data are still its nearest neighbors in the 2D
// picture. The worker computes it once a run is finished (score() in
// worker.js) and the page can color the cells by it.

// perCellPreservation(knnHigh, knnLow)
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
export function perCellPreservation(knnHigh, knnLow) {
  throw new Error('TODO: implement');
}
