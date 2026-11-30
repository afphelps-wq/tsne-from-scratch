/**
 * Compute the conditional affinities p_{j|i} for t-SNE.
 *
 * For each point i, binary-search a Gaussian precision (beta = 1 / 2 sigma_i^2)
 * so that the entropy of row i equals log2(perplexity).
 *
 * @param {number[][]} X - N points, each a D-dimensional array.
 * @param {number} perplexity - target perplexity (e.g. 30).
 * @returns {Float64Array[]} P - N rows; P[i][j] = p_{j|i}, P[i][i] = 0, each row sums to 1.
 */
export function computeP(X, perplexity) {
  // TODO(Anabella): implement computeP.
  throw new Error('computeP not implemented yet');
}
