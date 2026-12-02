/**
 * zifa.js: Zero-Inflated Factor Analysis (ZIFA) from scratch.
 *
 * Paper: Pierson & Yau 2015, "ZIFA: Dimensionality reduction for
 * zero-inflated single-cell gene expression analysis", Genome Biology 16:241.
 * The algebra is in its Additional file 1, "Supplementary Methods"; equation
 * numbers below are that file's (Eq. 1-36), cited as "the paper". The authors'
 * code (github.com/epierson9/ZIFA, ZIFA.py) is cited as "the reference code".
 *
 * The idea in one paragraph. In single-cell data most entries are zero, and
 * many of those zeros are not "this gene is off" but "this gene's molecules
 * were missed" (a dropout). t-SNE, UMAP and PCA take every zero at face
 * value. ZIFA is factor analysis (a linear model, PCA's probabilistic cousin)
 * with one addition: a zero may be a dropout, and the less a gene is
 * expressed the more likely its zero is one. The model, for cell i and gene j
 * (paper Eq. 1-4):
 *
 *     z_i  ~ Normal(0, I_K)                        where the cell sits in the K-dimensional picture
 *     x_ij = a_j . z_i + mu_j + noise,  noise ~ Normal(0, sigma_j^2)    its true expression of gene j
 *     y_ij = 0     with probability exp(-lambda x_ij^2)                  dropout: likelier for small x
 *            x_ij  otherwise                                             what was measured
 *
 * Fitting it means finding A (G x K), mu, sigma^2 (one per gene) and lambda
 * (one for the whole data set) that make the measured Y most probable. That
 * is done by EM (paper Algorithm 1): the E-step works out, with the current
 * parameters, where each cell probably is (z) and what its zeros probably
 * were (x); the M-step re-estimates the parameters as if those guesses were
 * data. Each round provably does not lower the likelihood. The picture is
 * E[z_i] for every cell, so K = 2 can be drawn directly.
 *
 * The functions, in the order EM uses them:
 *
 *   normalizeCounts     raw counts -> Y = log2(1 + counts per 10,000), sparse
 *   initParams          starting A, mu, sigma^2 (plain factor analysis) and lambda (from the zero fractions)
 *   dropoutProbability  exp(-lambda x^2)
 *   eStep               E[z], E[z z^T] per cell; sums of E[x], E[x^2], E[x z] over the zeros
 *   mStep               closed-form A, mu, sigma^2; then updateLambda
 *   updateLambda        the one parameter with no closed form
 *   logLikelihood       log p(Y | parameters), exactly: the number EM must not lower
 *   runZIFA             all of it, for tests and Node
 *
 * How this differs from the reference code, and why it is fast. The paper
 * treats (z_i, x_i0) as one big Gaussian of dimension K + (number of zeros)
 * and spends its Section 1.3 on avoiding a D x D matrix inversion per cell.
 * Here each unobserved x_ij is integrated out by hand first (it enters only
 * through one-dimensional Gaussian integrals), which leaves a K x K problem
 * per cell and gives the same moments as the paper's Eq. 16-17 (the test
 * checks this against those equations evaluated by brute force). And because
 * a zero contributes the same thing in every cell, the zeros of a cell are
 * handled as "all genes, minus this cell's non-zero ones": the E-step costs
 * O(nnz K^2), nnz = the number of non-zero entries, not O(N G K^2).
 *
 * Layout conventions: every matrix is a flat typed array, row-major. A[j * K
 * + k] is gene j's loading on latent dimension k. Y is sparse (CSR, see
 * normalizeCounts): cell i owns entries indptr[i] .. indptr[i + 1] - 1.
 */

import { mulberry32, randn } from './tsne.js';

export const DEFAULTS = {
  genes: 500,       // the page fits the 500 most variable genes: the first 500 columns of counts2000.bin
  k: 2,             // latent dimensions: 2, so the latent space is the picture
  maxIter: 100,     // the reference code's cap on EM iterations
  tol: 1e-6,        // stop when the log-likelihood improves by less than this fraction of itself
  seed: 42,
};

const MIN_VARIANCE = 1e-6;    // a floor under every sigma_j^2 (not in the paper): a gene that is fitted
                              // perfectly would otherwise get variance 0 and a density of infinity
const INITIAL_LAMBDA = 0.05;  // where the reference code starts its fit of lambda (curve_fit(..., p0=.05))
const FA_MAX_ITER = 1000;      // cap on the EM iterations of the factor analysis that initParams runs
const FA_TOLERANCE = 1e-2;     // ...which stops when its log-likelihood gains less than this (scikit-learn's FactorAnalysis: tol = 0.01)
const LOG_2PI = Math.log(2 * Math.PI);


/**********************************************
 *       1. From counts to the input Y        *
 **********************************************/

// normalizeCounts(counts, librarySize, genes)
// What it is for: turns raw molecule counts into the numbers ZIFA models.
//   Two cells sequenced to different depths have different counts for the
//   same biology, so each count is first divided by its cell's total
//   ("library size") and scaled to counts per 10,000 (CP10k). The log then
//   pulls in the long tail of highly expressed genes, which is what makes a
//   Gaussian a reasonable model for the non-zero values (paper, Methods: "the
//   data ... log read count").
// Formula: y_ij = log2(1 + count_ij / librarySize_i x 10,000). A count of 0
//   gives exactly 0, and is simply not stored: in this file "zero" always
//   means "not present in the sparse matrix".
// Input:  counts = { nRows, nCols, indptr, indices, data } from parseCsr in
//           data.js (cells are rows; column indices ascend within a row).
//         librarySize = one total per cell, over ALL genes (genes2000.json).
//         genes = keep the first this-many columns. The columns are sorted
//           most variable first, so this is "the top G genes".
// Output: Y = { n, g, indptr: Int32Array(n + 1), indices: Int32Array(nnz),
//           values: Float64Array(nnz) }, the same CSR layout restricted to
//           the first g columns.
// Cost:   O(nnz of the input) time, O(nnz of the output) memory (1.4 MB for
//         500 genes; the dense matrix would be 10.5 MB).
export function normalizeCounts(counts, librarySize, genes = DEFAULTS.genes) {
  const N = counts.nRows;
  if (!(Number.isInteger(genes) && genes >= 1 && genes <= counts.nCols)) {
    throw new RangeError(`genes must be an integer from 1 to ${counts.nCols}, got ${genes}`);
  }
  if (!librarySize || librarySize.length !== N) throw new RangeError(`expected ${N} library sizes, got ${librarySize ? librarySize.length : 0}`);

  // Pass 1: how many entries survive, so the arrays can be allocated exactly.
  let kept = 0;
  for (let at = 0; at < counts.indices.length; at++) if (counts.indices[at] < genes) kept++;

  const indptr = new Int32Array(N + 1);
  const indices = new Int32Array(kept);
  const values = new Float64Array(kept);
  let out = 0;
  for (let i = 0; i < N; i++) {
    const perTenThousand = 1e4 / librarySize[i];      // one division per cell, not per entry
    for (let at = counts.indptr[i]; at < counts.indptr[i + 1]; at++) {
      const gene = counts.indices[at];
      if (gene >= genes) break;                       // columns ascend: the rest of the row is past the cut
      indices[out] = gene;
      values[out] = Math.log2(1 + counts.data[at] * perTenThousand);
      out++;
    }
    indptr[i + 1] = out;
  }
  return { n: N, g: genes, indptr, indices, values };
}


/**********************************************
 *           2. Starting parameters           *
 **********************************************/

// initParams(Y, K, seed)
// What it is for: a sensible place for EM to start. EM only ever climbs, so
//   it ends on the hilltop nearest to where it began.
// Method (paper Section 1.5: "We initialize A, mu, and W using standard
//   factor analysis: we fit a factor analysis model to Y ... To initialize
//   lambda, for each gene j, we compute the mean of non-zero samples mu and
//   the fraction of samples that are zero, p0; we then fit a decaying squared
//   exponential curve to the pairs (mu, p0)"):
//   A, mu, sigma^2 = an ordinary factor analysis of Y in which a zero is just
//               the value 0. Fitted here in two stages:
//               1. A closed-form first guess, probabilistic PCA (Tipping &
//                  Bishop 1999, Eq. 7-8): with u_1..u_K the top eigenvectors
//                  of the genes' covariance matrix, l_1..l_K their
//                  eigenvalues and s2 the average of the others,
//                  a_.k = u_k sqrt(l_k - s2), and each gene's noise is what
//                  its variance has left over. The eigenvectors come from
//                  orthogonal iteration (multiply K vectors by the covariance
//                  matrix, re-orthonormalize, repeat), which never forms the
//                  G x G matrix: a product with it is two passes over the
//                  sparse Y.
//               2. Factor analysis's own EM from there (factorAnalysis
//                  below) until its likelihood stops rising. This matters:
//                  PCA lets the genes with the largest variance define the
//                  picture, factor analysis discounts each gene by its own
//                  noise, and the two starts lead ZIFA to visibly different
//                  pictures within the 20 iterations the reference code runs.
//   lambda    = least-squares fit of exp(-lambda m_j^2) to p0_j over the
//               genes, m_j = mean of gene j's non-zero values, p0_j = its
//               fraction of zeros, by Gauss-Newton from 0.05.
// Input:  Y = sparse matrix from normalizeCounts; K = latent dimensions,
//         1 <= K < G; seed = integer for the orthogonal iteration's random start.
// Output: params = { g, k, A: Float64Array(G * K), mu: Float64Array(G),
//           sigma2: Float64Array(G), lambda }.
// Cost:   time O(iterations x K x nnz): at most 200 orthogonal iterations and
//         1,000 of factor analysis, each one or two passes over the non-zero
//         entries (about 0.2 s in all at N = 2,638, G = 500); memory O(G K^2 + N K).
export function initParams(Y, K = DEFAULTS.k, seed = DEFAULTS.seed) {
  const { n: N, g: G, indices, values } = Y;
  if (!(Number.isInteger(K) && K >= 1 && K < G)) throw new RangeError(`K must be an integer from 1 to G - 1 (${G - 1}), got ${K}`);

  // Per-gene sums in one pass over the non-zero entries.
  const sumY = new Float64Array(G);         // sum of y
  const sumY2 = new Float64Array(G);        // sum of y^2
  const count = new Float64Array(G);        // how many cells have a non-zero value
  for (let at = 0; at < values.length; at++) {
    const j = indices[at], y = values[at];
    sumY[j] += y;
    sumY2[j] += y * y;
    count[j] += 1;
  }
  let totalVariance = 0;
  const mu = new Float64Array(G);           // the mean over all cells, zeros counted as 0
  const variance = new Float64Array(G);
  const nonZeroMean = new Float64Array(G);  // m_j, for the lambda fit
  for (let j = 0; j < G; j++) {
    nonZeroMean[j] = count[j] > 0 ? sumY[j] / count[j] : 0;
    mu[j] = sumY[j] / N;
    variance[j] = Math.max(sumY2[j] / N - mu[j] * mu[j], 0);   // E[y^2] - E[y]^2
    totalVariance += variance[j];
  }

  // Stage 1. Orthogonal iteration for the top K eigenvectors of the
  // covariance matrix S = (Y - 1 mu^T)^T (Y - 1 mu^T) / N. V holds K vectors
  // of length G.
  const rng = mulberry32(seed);
  const V = new Float64Array(K * G);        // vector k is V[k * G .. (k + 1) * G)
  for (let t = 0; t < V.length; t++) V[t] = randn(rng);
  orthonormalize(V, K, G);
  const W = new Float64Array(K * G);        // S V
  const scores = new Float64Array(N);       // scratch: the centered data times one vector
  const eigenvalues = new Float64Array(K);
  for (let iteration = 0; iteration < 200; iteration++) {
    let change = 0;
    for (let k = 0; k < K; k++) {
      covarianceTimes(Y, mu, V, k * G, W, k * G, scores);
      // Rayleigh quotient v^T S v: the current estimate of eigenvalue k.
      let quotient = 0;
      for (let j = 0; j < G; j++) quotient += V[k * G + j] * W[k * G + j];
      change = Math.max(change, Math.abs(quotient - eigenvalues[k]));
      eigenvalues[k] = quotient;
    }
    V.set(W);
    orthonormalize(V, K, G);
    if (change < 1e-10 * totalVariance) break;            // the eigenvalues have stopped moving
  }

  // Probabilistic PCA: loadings from the eigenvectors, noise from the rest.
  let top = 0;
  for (let k = 0; k < K; k++) top += eigenvalues[k];
  const average = Math.max((totalVariance - top) / (G - K), 0);   // mean of the eigenvalues not kept
  const start = { g: G, k: K, A: new Float64Array(G * K), mu, sigma2: new Float64Array(G), lambda: 0 };
  for (let j = 0; j < G; j++) {
    let explained = 0;
    for (let k = 0; k < K; k++) {
      const loading = V[k * G + j] * Math.sqrt(Math.max(eigenvalues[k] - average, 0));
      start.A[j * K + k] = loading;
      explained += loading * loading;
    }
    // Never less than a tenth of the gene's variance: a start that says a
    // gene has almost no noise makes the first E-step trust it far too much.
    start.sigma2[j] = Math.max(variance[j] - explained, 0.1 * variance[j], MIN_VARIANCE);
  }

  // Stage 2: factor analysis proper, from that start.
  const fitted = factorAnalysis(Y, start, { count, sumY, sumY2 });
  return { g: G, k: K, A: fitted.A, mu: fitted.mu, sigma2: fitted.sigma2, lambda: fitInitialLambda(nonZeroMean, count, N) };
}

// factorAnalysis(Y, start, sums)
// What it is for: fits ordinary factor analysis, y_i = A z_i + mu + noise
//   with z_i ~ Normal(0, I) and a noise variance of its own for every gene,
//   to Y with its zeros taken at face value. It is ZIFA without the dropout
//   model, and what the paper starts ZIFA from.
// Method: EM (Rubin & Thayer 1982). Without dropouts the posterior
//   covariance of z is the same for every cell,
//       C = (I + sum_j a_j a_j^T / sigma_j^2)^-1,    E[z_i] = C sum_j a_j (y_ij - mu_j) / sigma_j^2,
//   and the M-step is the same per-gene regression as ZIFA's (solveGenes),
//   with every x_ij simply equal to y_ij. A zero y_ij adds nothing to the
//   sums over cells, so one iteration is two passes over the non-zero
//   entries. Stops when the log-likelihood,
//       log p(Y) = -N/2 (G log 2 pi + sum_j log sigma_j^2 - log det C)
//                  - 1/2 sum_i [ (y_i - mu)^T Psi^-1 (y_i - mu) - t_i^T C t_i ],   t_i = A^T Psi^-1 (y_i - mu),
//   gains less than FA_TOLERANCE, the stopping rule of scikit-learn's
//   FactorAnalysis, which is what the reference code calls.
// Input:  Y = sparse matrix; start = { g, k, A, mu, sigma2 } to begin from;
//         sums = { count, sumY, sumY2 }: per gene, over its non-zero cells.
// Output: { A, mu, sigma2, iterations, logLikelihood } (new arrays).
// Cost:   O(nnz K + N K^2 + G K^2) time per iteration; O(G K + N K) memory,
//         allocated once.
export function factorAnalysis(Y, start, sums) {
  const { n: N, g: G, indptr, indices, values } = Y;
  const K = start.k;
  const { sumY, sumY2 } = sums;
  let { A, mu, sigma2 } = start;

  const precision = new Float64Array(K * K);    // I + A^T Psi^-1 A, then its Cholesky factor
  const C = new Float64Array(K * K);            // its inverse: Cov[z]
  const column = new Float64Array(K);           // scratch for the inverse
  const offset = new Float64Array(K);           // A^T Psi^-1 mu: the part of t_i that is the same for every cell
  const t = new Float64Array(K);                // t_i
  const mean = new Float64Array(K);             // E[z_i]
  const scaledA = new Float64Array(G * K);      // a_j / sigma_j^2
  const sumZ = new Float64Array(K);
  const sumZZ = new Float64Array(K * K);
  const sumYZ = new Float64Array(G * K);        // per gene: sum over cells of y_ij E[z_i]
  let previous = -Infinity;
  let logLikelihood = -Infinity;
  let iterations = 0;

  for (; iterations < FA_MAX_ITER; iterations++) {
    // The cell-independent part of the E-step.
    precision.fill(0);
    for (let k = 0; k < K; k++) precision[k * K + k] = 1;
    offset.fill(0);
    let logNoise = 0;                           // sum_j log sigma_j^2
    let fit = 0;                                // sum_i (y_i - mu)^T Psi^-1 (y_i - mu), from per-gene sums
    for (let j = 0; j < G; j++) {
      const inverse = 1 / sigma2[j];
      logNoise += Math.log(sigma2[j]);
      fit += (sumY2[j] - 2 * mu[j] * sumY[j] + N * mu[j] * mu[j]) * inverse;
      for (let k = 0; k < K; k++) {
        const scaled = A[j * K + k] * inverse;
        scaledA[j * K + k] = scaled;
        offset[k] += scaled * mu[j];
        for (let l = 0; l < K; l++) precision[k * K + l] += scaled * A[j * K + l];
      }
    }
    const logDet = choleskyInPlace(precision, K);   // log det of the precision = -log det C
    for (let k = 0; k < K; k++) {
      column.fill(0);
      column[k] = 1;
      choleskySolve(precision, K, column);
      for (let l = 0; l < K; l++) C[l * K + k] = column[l];
    }

    // The cells: E[z_i] = C t_i, and the sums the M-step needs.
    sumZ.fill(0);
    sumZZ.fill(0);
    sumYZ.fill(0);
    let explained = 0;                          // sum_i t_i^T C t_i
    for (let i = 0; i < N; i++) {
      for (let k = 0; k < K; k++) t[k] = -offset[k];
      for (let at = indptr[i]; at < indptr[i + 1]; at++) {
        const j = indices[at], y = values[at];
        for (let k = 0; k < K; k++) t[k] += y * scaledA[j * K + k];
      }
      for (let k = 0; k < K; k++) {
        let value = 0;
        for (let l = 0; l < K; l++) value += C[k * K + l] * t[l];
        mean[k] = value;
        explained += t[k] * value;
        sumZ[k] += value;
      }
      for (let k = 0; k < K; k++) for (let l = 0; l < K; l++) sumZZ[k * K + l] += mean[k] * mean[l];
      for (let at = indptr[i]; at < indptr[i + 1]; at++) {
        const j = indices[at], y = values[at];
        for (let k = 0; k < K; k++) sumYZ[j * K + k] += y * mean[k];
      }
    }
    for (let k = 0; k < K * K; k++) sumZZ[k] += N * C[k];   // E[z z^T] = C + E[z] E[z]^T, summed over cells

    // The likelihood of the parameters this E-step used; stop if the last
    // M-step no longer improved it.
    logLikelihood = -0.5 * N * (G * LOG_2PI + logNoise + logDet) - 0.5 * (fit - explained);
    if (logLikelihood - previous < FA_TOLERANCE) break;
    previous = logLikelihood;

    // M-step: every x_ij is the measured y_ij.
    ({ A, mu, sigma2 } = solveGenes(N, G, K, sumZ, sumZZ, sumY, sumYZ, sumY2));
  }
  return { A, mu, sigma2, iterations, logLikelihood };
}

// W[wAt..] = S V[vAt..], where S is the covariance matrix of the genes. Two
// passes over the sparse Y instead of a G x G matrix: first the cells'
// scores s = (Y - 1 mu^T) v, then (Y - 1 mu^T)^T s / N. `scores` is scratch
// of length N. O(nnz + N + G).
function covarianceTimes(Y, mu, V, vAt, W, wAt, scores) {
  const { n: N, g: G, indptr, indices, values } = Y;
  let offset = 0;                           // mu . v, subtracted from every cell's score
  for (let j = 0; j < G; j++) offset += mu[j] * V[vAt + j];
  let scoreSum = 0;
  for (let i = 0; i < N; i++) {
    let s = -offset;
    for (let at = indptr[i]; at < indptr[i + 1]; at++) s += values[at] * V[vAt + indices[at]];
    scores[i] = s;
    scoreSum += s;
  }
  for (let j = 0; j < G; j++) W[wAt + j] = -mu[j] * scoreSum;   // the -1 mu^T part of the transpose
  for (let i = 0; i < N; i++) {
    const s = scores[i];
    for (let at = indptr[i]; at < indptr[i + 1]; at++) W[wAt + indices[at]] += values[at] * s;
  }
  for (let j = 0; j < G; j++) W[wAt + j] /= N;
}

// Modified Gram-Schmidt on K vectors of length G stored one after another:
// afterwards they are unit length and mutually orthogonal. O(K^2 G).
function orthonormalize(V, K, G) {
  for (let k = 0; k < K; k++) {
    for (let earlier = 0; earlier < k; earlier++) {
      let along = 0;
      for (let j = 0; j < G; j++) along += V[k * G + j] * V[earlier * G + j];
      for (let j = 0; j < G; j++) V[k * G + j] -= along * V[earlier * G + j];
    }
    let norm = 0;
    for (let j = 0; j < G; j++) norm += V[k * G + j] * V[k * G + j];
    norm = Math.sqrt(norm) || 1;
    for (let j = 0; j < G; j++) V[k * G + j] /= norm;
  }
}

// The starting lambda: the value that makes exp(-lambda m_j^2) closest, in
// squared error summed over genes, to each gene's observed fraction of zeros
// (paper Section 1.5). This is the model's dropout curve (Eq. 3) evaluated at
// a gene's typical expression; the formula is written out here, and not taken
// from dropoutProbability, because its derivative is needed alongside it.
// One-dimensional Gauss-Newton with step halving, from 0.05.
// O(G) per step.
function fitInitialLambda(nonZeroMean, count, N) {
  const G = count.length;
  const error = (lambda) => {
    let sum = 0;
    for (let j = 0; j < G; j++) {
      if (count[j] === 0) continue;                       // a gene that is all zeros has no mean to fit
      const residual = Math.exp(-lambda * nonZeroMean[j] * nonZeroMean[j]) - (1 - count[j] / N);
      sum += residual * residual;
    }
    return sum;
  };
  let lambda = INITIAL_LAMBDA;
  let current = error(lambda);
  for (let iteration = 0; iteration < 100; iteration++) {
    let gradient = 0, curvature = 0;                      // J^T r and J^T J for the one parameter
    for (let j = 0; j < G; j++) {
      if (count[j] === 0) continue;
      const m2 = nonZeroMean[j] * nonZeroMean[j];
      const fitted = Math.exp(-lambda * m2);
      const slope = -m2 * fitted;                         // d/d lambda of exp(-lambda m^2)
      gradient += slope * (fitted - (1 - count[j] / N));
      curvature += slope * slope;
    }
    if (!(curvature > 0)) break;
    let step = -gradient / curvature;                     // the Gauss-Newton step
    let improved = false;
    for (let halving = 0; halving < 30; halving++, step /= 2) {
      const next = lambda + step;
      if (!(next > 0)) continue;                          // lambda must stay positive
      const value = error(next);
      if (value < current) {
        improved = current - value > 1e-14 * (1 + current);
        lambda = next;
        current = value;
        break;
      }
    }
    if (!improved) break;
  }
  return lambda;
}


/**********************************************
 *            3. The dropout model            *
 **********************************************/

// dropoutProbability(x, lambda)
// (Originally marked "YOU WRITE" for the author. Implemented by Claude on
// 2026-12-02 at the author's request.)
// What it is for: the one assumption that makes ZIFA different from factor
//   analysis. If a gene's true (log) expression in a cell is x, how likely is
//   it that the measurement comes out as 0 anyway?
// Formula (paper Eq. 3): p0 = exp(-lambda x^2).
//   At x = 0 it is 1 (nothing there: a zero for certain); it falls toward 0
//   as |x| grows (a strongly expressed gene is rarely missed); lambda sets
//   how fast. The paper's Fig. 1b shows real data sets following this curve.
// Input:  x = a latent expression value (any real number); lambda > 0.
// Output: a probability, a number from 0 to 1.
// Cost:   O(1).
// Used by: the worker, to say in the status panel what the fitted lambda
//   means for a typical gene. The EM steps below do not call it (they need
//   lambda only through the combinations 1 / (1 + 2 lambda sigma^2) and
//   log(1 - exp(-lambda y^2))).
export function dropoutProbability(x, lambda) {
  return Math.exp(-lambda * x * x);       // Eq. 3. x * x, so +x and -x drop out alike
}


/**********************************************
 *                4. The E-step               *
 **********************************************/

// The E-step is cut into three calls so that the worker can do a slice of
// cells, look at its messages, and do the next slice:
//
//   const work = createEStep(Y, K);      // buffers, allocated once per run
//   beginEStep(work, params);            // per-gene constants for these parameters
//   eStepRows(work, 0, 64); eStepRows(work, 64, 128); ...   // the cells, in order
//   const stats = finishEStep(work);     // the sums the M-step needs
//
// eStep(params, Y) below is exactly that sequence in one call.
//
// The math. Fix a cell i; write "+" for its non-zero genes and "0" for its
// zero genes. Its posterior is (paper Eq. 9-11)
//
//   p(z, x_0 | y) is proportional to p(z)  x  prod over + of Normal(y_j | a_j.z + mu_j, sigma_j^2)
//                                          x  prod over 0 of Normal(x_j | a_j.z + mu_j, sigma_j^2) exp(-lambda x_j^2)
//
// Step 1: integrate each unobserved x_j out. A Gaussian in x_j times
// exp(-lambda x_j^2) is again a Gaussian in x_j; completing the square, with
// m = a_j.z + mu_j and d_j = 1 / (1 + 2 lambda sigma_j^2):
//
//   x_j | z  ~  Normal( d_j m ,  d_j sigma_j^2 )                              (A)
//   integral over x_j  =  sqrt(d_j) exp( -lambda d_j m^2 )                    (B)
//
// Step 2: what is left is a Gaussian in z alone. Collecting the quadratic and
// linear terms in z from the prior, from the + genes, and from (B):
//
//   precision  Lambda = I + sum over + of a_j a_j^T / sigma_j^2 + sum over 0 of 2 lambda d_j a_j a_j^T
//   linear     b      = sum over + of a_j (y_j - mu_j) / sigma_j^2 - sum over 0 of 2 lambda d_j mu_j a_j
//   E[z] = Lambda^-1 b,    Cov[z] = Lambda^-1,    E[z z^T] = Lambda^-1 + E[z] E[z]^T
//
// Step 3: the zeros' moments follow from (A) by averaging over z:
//
//   E[x_j]   = d_j (a_j . E[z] + mu_j)
//   E[x_j z] = d_j (E[z z^T] a_j + mu_j E[z])
//   E[x_j^2] = d_j sigma_j^2 + d_j^2 (a_j^T E[z z^T] a_j + 2 mu_j a_j . E[z] + mu_j^2)
//
// These are the marginals of the paper's joint Gaussian, Eq. 16-17 (mean
// (Sigma_c^-1 + 2 lambda I_x)^-1 Sigma_c^-1 mu_c, covariance (Sigma_c^-1 +
// 2 lambda I_x)^-1); test/zifa.test.js evaluates those two equations with
// explicit matrix inverses and compares.
//
// The sparse trick. A zero gene's contribution to Lambda and b does not
// depend on the cell. So Lambda_0 and b_0, "every gene is a zero", are built
// once per E-step, and each cell only corrects them for its own non-zero
// genes. The same goes for the sums over zeros that the M-step needs: a sum
// over the cells where gene j is zero is the sum over all cells minus the sum
// over the cells where it is not. Nothing is ever computed per zero entry.

// createEStep(Y, K)
// What it is for: allocates every buffer the E-step uses, once, and works out
//   the few per-gene sums that depend only on the data.
// Input:  Y = sparse matrix from normalizeCounts; K = latent dimensions.
// Output: the `work` object for beginEStep / eStepRows / finishEStep.
// Cost:   O(nnz) time; memory O(N K + G K^2): at N = 2,638, G = 500, K = 2
//         about 60 KB.
export function createEStep(Y, K = DEFAULTS.k) {
  const { n: N, g: G, indices, values } = Y;
  // Data-only sums per gene, over the cells where it is non-zero.
  const count = new Float64Array(G);        // how many such cells
  const sumY = new Float64Array(G);         // sum of y_ij
  const sumY2 = new Float64Array(G);        // sum of y_ij^2
  for (let at = 0; at < values.length; at++) {
    const j = indices[at], y = values[at];
    count[j] += 1;
    sumY[j] += y;
    sumY2[j] += y * y;
  }
  return {
    Y, N, G, K, count, sumY, sumY2,
    params: null,                           // the parameters of the E-step in progress
    // Per-gene constants for the current parameters (beginEStep):
    invSigma2: new Float64Array(G),         // 1 / sigma_j^2
    shrink: new Float64Array(G),            // d_j = 1 / (1 + 2 lambda sigma_j^2)
    zeroWeight: new Float64Array(G),        // 2 lambda d_j: a zero gene's weight in Lambda
    extraWeight: new Float64Array(G),       // 1 / sigma_j^2 - 2 lambda d_j: what changes when gene j is non-zero
    zeroTerm: new Float64Array(G),          // a zero gene's part of the log-likelihood that does not involve z
    observedTerm: new Float64Array(G),      // what an observed entry of gene j adds to the log-likelihood before its own y is looked at
    baseLambda: new Float64Array(K * K),    // Lambda_0: every gene a zero
    baseB: new Float64Array(K),             // b_0
    baseLogLik: 0,                          // sum of zeroTerm over all genes
    // Results, filled cell by cell (eStepRows):
    Ez: new Float64Array(N * K),            // E[z_i], row i at [i * K, (i + 1) * K)
    sumZ: new Float64Array(K),              // sum over cells of E[z_i]
    sumZZ: new Float64Array(K * K),         // sum over cells of E[z_i z_i^T]
    nzZ: new Float64Array(G * K),           // per gene: sum of E[z_i] over the cells where it is non-zero
    nzZZ: new Float64Array(G * K * K),      // per gene: sum of E[z_i z_i^T] over those cells
    nzYZ: new Float64Array(G * K),          // per gene: sum of y_ij E[z_i] over those cells
    logLikelihood: 0,
    // Scratch for one cell:
    L: new Float64Array(K * K),             // Lambda, then its Cholesky factor
    b: new Float64Array(K),                 // b, then intermediate solves
    mean: new Float64Array(K),              // E[z]
    cov: new Float64Array(K * K),           // Lambda^-1, then E[z z^T]
    column: new Float64Array(K),            // one column of the inverse being solved for
  };
}

// beginEStep(work, params)
// What it is for: the part of the E-step that is the same for every cell: the
//   per-gene constants, and Lambda_0 and b_0 ("every gene is a zero").
// Input:  work from createEStep; params = { A, mu, sigma2, lambda }.
// Output: nothing (fills work, and clears the sums of the previous E-step).
// Cost:   O(G K^2).
export function beginEStep(work, params) {
  const { G, K, invSigma2, shrink, zeroWeight, extraWeight, zeroTerm, observedTerm, baseLambda, baseB } = work;
  const { A, mu, sigma2, lambda } = params;
  work.params = params;

  baseLambda.fill(0);
  for (let k = 0; k < K; k++) baseLambda[k * K + k] = 1;      // the prior's precision: I
  baseB.fill(0);
  let baseLogLik = 0;
  for (let j = 0; j < G; j++) {
    const d = 1 / (1 + 2 * lambda * sigma2[j]);               // d_j
    const weight = 2 * lambda * d;                            // 2 lambda d_j
    invSigma2[j] = 1 / sigma2[j];
    shrink[j] = d;
    zeroWeight[j] = weight;
    extraWeight[j] = invSigma2[j] - weight;
    // From (B): log of sqrt(d_j) exp(-lambda d_j m^2), the part without z
    // (m = a_j.z + mu_j; the z-dependent parts are in Lambda_0 and b_0).
    zeroTerm[j] = 0.5 * Math.log(d) - lambda * d * mu[j] * mu[j];
    baseLogLik += zeroTerm[j];
    // An observed entry swaps that term for the normalizer of its Gaussian,
    // -log(2 pi sigma_j^2) / 2. Both are per-gene constants, so the swap is
    // worked out here once and not once per entry in the hot loop.
    observedTerm[j] = -0.5 * (LOG_2PI + Math.log(sigma2[j])) - zeroTerm[j];
    for (let k = 0; k < K; k++) {
      const scaled = weight * A[j * K + k];
      baseB[k] -= scaled * mu[j];                             // b_0 = -sum_j 2 lambda d_j mu_j a_j
      for (let l = 0; l < K; l++) baseLambda[k * K + l] += scaled * A[j * K + l];   // Lambda_0 += 2 lambda d_j a_j a_j^T
    }
  }
  work.baseLogLik = baseLogLik;

  work.sumZ.fill(0);
  work.sumZZ.fill(0);
  work.nzZ.fill(0);
  work.nzZZ.fill(0);
  work.nzYZ.fill(0);
  work.logLikelihood = 0;
}

// eStepRows(work, from, to)
// What it is for: the hot loop. For each cell from <= i < to: its posterior
//   over z (steps 1 and 2 above), its share of the log-likelihood, and its
//   contributions to the sums the M-step needs.
// Input:  work after beginEStep; from, to = a range of cells. Every cell must
//         be visited exactly once between beginEStep and finishEStep.
// Output: nothing (fills work.Ez for these cells and adds to the sums).
// Cost:   per cell O(nnz_i K^2 + K^3), nnz_i = its non-zero genes (67 on
//         average at G = 500). No allocation.
export function eStepRows(work, from, to) {
  const {
    Y, K, invSigma2, zeroWeight, extraWeight, observedTerm, baseLambda, baseB,
    Ez, sumZ, sumZZ, nzZ, nzZZ, nzYZ, L, b, mean, cov, column,
  } = work;
  const { indptr, indices, values } = Y;
  const { A, mu, lambda } = work.params;
  const K2 = K * K;
  // The running total is continued from the cells already done, not started
  // at 0 for this slice and added on at the end: that way the additions
  // happen in the same order however the cells are sliced, and the sum is
  // the same to the last bit.
  let logLikelihood = work.logLikelihood;

  for (let i = from; i < to; i++) {
    const start = indptr[i], end = indptr[i + 1];

    // Lambda and b for this cell: start from "every gene is a zero"...
    L.set(baseLambda);
    b.set(baseB);
    let cellLogLik = work.baseLogLik;
    // ...and correct for the genes that are not.
    for (let at = start; at < end; at++) {
      const j = indices[at], y = values[at];
      const residual = y - mu[j];
      const extra = extraWeight[j];                           // 1 / sigma_j^2 instead of 2 lambda d_j
      // Linear term: a_j (y - mu_j) / sigma_j^2 replaces -2 lambda d_j mu_j a_j.
      const linear = residual * invSigma2[j] + zeroWeight[j] * mu[j];
      for (let k = 0; k < K; k++) {
        const ak = A[j * K + k];
        b[k] += linear * ak;
        const scaled = extra * ak;
        for (let l = 0; l < K; l++) L[k * K + l] += scaled * A[j * K + l];   // Lambda += extra a_j a_j^T
      }
      // Log-likelihood of an observed value, the part without z:
      //   log Normal(y | mu_j, sigma_j^2) + log(1 - exp(-lambda y^2))
      // in place of the zero-gene term (observedTerm holds the constants of
      // that swap). The last term is "it was not dropped", 1 minus the
      // dropout probability of Eq. 3; -expm1(-t) is 1 - exp(-t) without the
      // cancellation for small t.
      cellLogLik += observedTerm[j] - 0.5 * residual * residual * invSigma2[j] + Math.log(-Math.expm1(-lambda * y * y));
    }

    // E[z] = Lambda^-1 b and Cov[z] = Lambda^-1, by Cholesky: Lambda = L L^T
    // with L lower triangular. Lambda is symmetric positive definite (the
    // identity plus non-negative terms), so this cannot fail.
    const logDet = choleskyInPlace(L, K);                     // also returns log det Lambda
    mean.set(b);
    choleskySolve(L, K, mean);                                // mean = Lambda^-1 b
    for (let k = 0; k < K; k++) {                             // the inverse, one column at a time
      column.fill(0);
      column[k] = 1;
      choleskySolve(L, K, column);
      for (let l = 0; l < K; l++) cov[l * K + k] = column[l];
    }

    // The Gaussian integral over z: integral of exp(-z^T Lambda z / 2 + b^T z)
    // against the prior's normalizer is det(Lambda)^(-1/2) exp(b^T Lambda^-1 b / 2).
    let quadratic = 0;
    for (let k = 0; k < K; k++) quadratic += b[k] * mean[k];
    logLikelihood += cellLogLik - 0.5 * logDet + 0.5 * quadratic;

    // E[z z^T] = Cov[z] + E[z] E[z]^T, written over cov.
    for (let k = 0; k < K; k++) {
      Ez[i * K + k] = mean[k];
      sumZ[k] += mean[k];
      for (let l = 0; l < K; l++) cov[k * K + l] += mean[k] * mean[l];
    }
    for (let t = 0; t < K2; t++) sumZZ[t] += cov[t];

    // This cell's part of the per-gene sums over "cells where gene j is
    // non-zero" (finishEStep turns them into sums over the zeros).
    for (let at = start; at < end; at++) {
      const j = indices[at], y = values[at];
      for (let k = 0; k < K; k++) {
        nzZ[j * K + k] += mean[k];
        nzYZ[j * K + k] += y * mean[k];
      }
      const base = j * K2;
      for (let t = 0; t < K2; t++) nzZZ[base + t] += cov[t];
    }
  }
  work.logLikelihood = logLikelihood;
}

// finishEStep(work)
// What it is for: turns what the cell loop accumulated into the sufficient
//   statistics of the M-step: for every gene, the sums over ALL cells of
//   "x_ij" things, where x_ij is the measured y_ij if it is non-zero and its
//   expectation (step 3 above) if it is a zero.
// Formulas: for gene j, with Z0 = sum of E[z_i] and ZZ0 = sum of E[z_i z_i^T]
//   over the cells where gene j is ZERO (the all-cells sums minus the
//   non-zero-cells sums), and n0 the number of such cells:
//     sum over zeros of E[x_ij]     = d_j (a_j . Z0 + mu_j n0)
//     sum over zeros of E[x_ij z_i] = d_j (ZZ0 a_j + mu_j Z0)
//     sum over zeros of E[x_ij^2]   = n0 d_j sigma_j^2 + d_j^2 (a_j^T ZZ0 a_j + 2 mu_j a_j . Z0 + n0 mu_j^2)
// Input:  work after every cell has been through eStepRows.
// Output: stats = {
//           params,                 the parameters these expectations were taken under
//           n, g, k,
//           Ez: Float64Array(N * K) E[z_i] for every cell: the picture
//           sumZ: Float64Array(K),  sumZZ: Float64Array(K * K)     sums over cells of E[z], E[z z^T]
//           sumX: Float64Array(G)       per gene: sum over cells of E[x_ij]      (y_ij where observed)
//           sumXZ: Float64Array(G * K)  per gene: sum over cells of E[x_ij z_i]  (y_ij E[z_i] where observed)
//           sumX2: Float64Array(G)      per gene: sum over cells of E[x_ij^2]    (y_ij^2 where observed)
//           sumEx2Zero              the sum of E[x_ij^2] over the zero entries only (updateLambda needs it)
//           logLikelihood           log p(Y | params)
//         }
//         The arrays are freshly allocated, so stats stays valid when work is reused.
// Cost:   O(G K^2) time and memory.
export function finishEStep(work) {
  const { N, G, K, count, sumY, sumY2, shrink, sumZ, sumZZ, nzZ, nzZZ, nzYZ } = work;
  const { A, mu, sigma2 } = work.params;
  const K2 = K * K;
  const sumX = new Float64Array(G);
  const sumXZ = new Float64Array(G * K);
  const sumX2 = new Float64Array(G);
  let sumEx2Zero = 0;

  for (let j = 0; j < G; j++) {
    const d = shrink[j];
    const n0 = N - count[j];                                  // cells where gene j is a zero
    let aZ0 = 0;                                              // a_j . Z0
    let aZZ0a = 0;                                            // a_j^T ZZ0 a_j
    for (let k = 0; k < K; k++) {
      const ak = A[j * K + k];
      const z0 = sumZ[k] - nzZ[j * K + k];                    // Z0[k]: all cells minus the non-zero ones
      aZ0 += ak * z0;
      let row = 0;                                            // (ZZ0 a_j)[k]
      for (let l = 0; l < K; l++) row += (sumZZ[k * K + l] - nzZZ[j * K2 + k * K + l]) * A[j * K + l];
      aZZ0a += ak * row;
      // E[x z] over the zeros, plus y E[z] over the observed.
      sumXZ[j * K + k] = d * (row + mu[j] * z0) + nzYZ[j * K + k];
    }
    const zeroX2 = n0 * d * sigma2[j] + d * d * (aZZ0a + 2 * mu[j] * aZ0 + n0 * mu[j] * mu[j]);
    sumX[j] = d * (aZ0 + mu[j] * n0) + sumY[j];
    sumX2[j] = zeroX2 + sumY2[j];
    sumEx2Zero += zeroX2;
  }

  return {
    params: work.params, n: N, g: G, k: K,
    Ez: work.Ez.slice(), sumZ: sumZ.slice(), sumZZ: sumZZ.slice(),
    sumX, sumXZ, sumX2, sumEx2Zero,
    logLikelihood: work.logLikelihood,
  };
}

// eStep(params, Y, work)
// What it is for: the whole E-step in one call (paper Algorithm 1, line 3):
//   "given A, mu, sigma^2, lambda, compute ... E[Z], E[Z Z^T], E[X_0],
//   E[X_0^2], E[X_0 Z]". See the three functions above for the math.
// Input:  params = { A, mu, sigma2, lambda }; Y = sparse matrix;
//         work = optional buffers from createEStep, to reuse across iterations.
// Output: stats, as described at finishEStep.
// Cost:   time O(nnz K^2 + N K^3 + G K^2): about 1 ms at N = 2,638, G = 500,
//         K = 2. Memory O(N K + G K^2).
export function eStep(params, Y, work = createEStep(Y, params.k)) {
  beginEStep(work, params);
  eStepRows(work, 0, Y.n);
  return finishEStep(work);
}

// zeroEntryMoments(params, Ez, Ezz, j)
// What it is for: step 3 of the E-step for ONE zero entry: the expected true
//   expression of gene j in a cell where it was measured as 0, given that
//   cell's E[z] and E[z z^T]. The E-step itself never calls this (it sums
//   these over cells without visiting the entries); it is here to make the
//   formulas checkable one entry at a time, and for anyone who wants the
//   imputed value of a particular zero.
// Input:  params; Ez = array of K numbers; Ezz = K * K numbers, row-major;
//         j = gene index.
// Output: { x: E[x_ij], x2: E[x_ij^2], xz: Float64Array(K) = E[x_ij z_i] }.
// Cost:   O(K^2).
export function zeroEntryMoments(params, Ez, Ezz, j) {
  const { k: K, A, mu, sigma2, lambda } = params;
  const d = 1 / (1 + 2 * lambda * sigma2[j]);                 // d_j
  const xz = new Float64Array(K);
  let aEz = 0, aEzza = 0;
  for (let k = 0; k < K; k++) {
    const ak = A[j * K + k];
    aEz += ak * Ez[k];
    let row = 0;                                              // (E[z z^T] a_j)[k]
    for (let l = 0; l < K; l++) row += Ezz[k * K + l] * A[j * K + l];
    aEzza += ak * row;
    xz[k] = d * (row + mu[j] * Ez[k]);
  }
  return {
    x: d * (aEz + mu[j]),
    x2: d * sigma2[j] + d * d * (aEzza + 2 * mu[j] * aEz + mu[j] * mu[j]),
    xz,
  };
}

// Cholesky factorization of a K x K symmetric positive definite matrix, in
// place: on return the lower triangle of M holds L with M = L L^T (the upper
// triangle is left as it was and is not read again). Returns log det M =
// 2 sum_k log L_kk. O(K^3).
function choleskyInPlace(M, K) {
  let logDet = 0;
  for (let k = 0; k < K; k++) {
    for (let l = 0; l <= k; l++) {
      let sum = M[k * K + l];
      for (let p = 0; p < l; p++) sum -= M[k * K + p] * M[l * K + p];
      if (l < k) {
        M[k * K + l] = sum / M[l * K + l];
      } else {
        if (!(sum > 0)) throw new Error('ZIFA: a posterior precision matrix is not positive definite (the parameters have diverged).');
        M[k * K + k] = Math.sqrt(sum);
        logDet += Math.log(sum);                              // log(L_kk^2)
      }
    }
  }
  return logDet;
}

// Solves (L L^T) x = v given the Cholesky factor L, overwriting v with x:
// forward substitution with L, then back substitution with L^T. O(K^2).
function choleskySolve(L, K, v) {
  for (let k = 0; k < K; k++) {
    let sum = v[k];
    for (let p = 0; p < k; p++) sum -= L[k * K + p] * v[p];
    v[k] = sum / L[k * K + k];
  }
  for (let k = K - 1; k >= 0; k--) {
    let sum = v[k];
    for (let p = k + 1; p < K; p++) sum -= L[p * K + k] * v[p];
    v[k] = sum / L[k * K + k];
  }
}


/**********************************************
 *                5. The M-step               *
 **********************************************/

// updateLambda(stats, Y, lambda)
// (Originally marked "YOU WRITE" for the author. Implemented by Claude on
// 2026-12-02 at the author's request, so that ZIFA fits its dropout rate.)
// What it is for: the M-step for lambda, the one parameter of ZIFA that has
//   no closed-form update (paper Section 1.2.3: "All updates are analytic
//   except for lambda which we optimize numerically").
// The objective: the terms of the expected complete-data log-likelihood that
//   contain lambda (paper Section 1.2.1, the expression after Eq. 8, with
//   x_ij^2 replaced by its expectation). To be MAXIMIZED over lambda > 0:
//
//     Q(lambda) =  - lambda x T                                   the zeros: each was dropped, log exp(-lambda x^2)
//                  + sum over non-zero entries of log(1 - exp(-lambda y_ij^2))     the rest: each was NOT dropped
//
//   where T = stats.sumEx2Zero, the sum over all zero entries of E[x_ij^2],
//   and the y_ij are Y.values. The two terms pull in opposite directions: a
//   large lambda explains the zeros, a small one explains why the non-zero
//   values survived. Its derivative is
//
//     Q'(lambda) = - T + sum over non-zero entries of  y^2 exp(-lambda y^2) / (1 - exp(-lambda y^2))
//
//   Q is concave (Q'' < 0 everywhere), so it has exactly one maximum, where
//   Q' = 0; Q' is positive to the left of it and negative to the right. That
//   makes this a one-dimensional root-finding problem for Q'.
// Method: Newton's method on Q', kept honest by a bracket. Each step
//   evaluates Q' and Q'' in one pass over the non-zero entries,
//
//     Q''(lambda) = - sum over non-zero entries of  y^4 exp(-lambda y^2) / (1 - exp(-lambda y^2))^2
//
//   and moves to lambda - Q' / Q''. The sign of Q' says which side of the
//   maximum the current lambda is on, so every evaluation tightens a bracket
//   [lo, hi] around it. Q' is convex as well as decreasing, which makes
//   Newton cautious from the left (it never overshoots) but wild from the
//   right (a step can land below 0); a step that leaves the bracket is
//   replaced by its midpoint, or by doubling while no upper end is known yet.
//   Starting from the previous iteration's lambda, EM needs 2 to 6 steps.
//   (1 - exp(-t) loses digits for small t, hence -Math.expm1(-t).)
// Input:  stats  = from eStep; only stats.sumEx2Zero is needed.
//         Y      = the sparse data; only Y.values (the non-zero y_ij).
//         lambda = the current value: the starting point.
// Output: the maximizing lambda. Kept within [1e-8, 1e8]: the lower end is
//         the reference code's bound; the upper end is only reached by data
//         with no zeros at all (T = 0), where "never drop anything" has no
//         largest value.
// Cost:   O(nnz) per step, a handful of steps; no allocation.
// If this is ever a stub again (a function that throws 'TODO: implement'),
// mStep keeps lambda at its current value (so it stays at initParams's
// estimate for the whole run) and the worker says "lambda fixed: update not
// written yet". EM still works then: it maximizes over A, mu and sigma^2
// only, and the likelihood still never decreases.
export function updateLambda(stats, Y, lambda) {
  const MIN_LAMBDA = 1e-8, MAX_LAMBDA = 1e8;
  const zeroTotal = stats.sumEx2Zero;           // T: the sum of E[x^2] over the zero entries
  const values = Y.values;
  // With no non-zero entry there is nothing to hold lambda down: Q = -lambda T
  // is largest at the smallest lambda allowed.
  if (values.length === 0) return MIN_LAMBDA;

  let lo = MIN_LAMBDA;                          // Q' > 0 here: the maximum is to the right
  let hi = Infinity;                            // Q' < 0 here, once such a point has been seen
  let current = Math.min(Math.max(lambda, MIN_LAMBDA), MAX_LAMBDA);
  if (!Number.isFinite(current)) current = INITIAL_LAMBDA;

  for (let step = 0; step < 100; step++) {
    // Q' and Q'' at `current`, in one pass over the non-zero entries.
    let slope = -zeroTotal;
    let curvature = 0;
    for (let t = 0; t < values.length; t++) {
      const y2 = values[t] * values[t];
      const kept = -Math.expm1(-current * y2);  // 1 - exp(-lambda y^2): the chance this entry was NOT dropped
      const ratio = (1 - kept) / kept;          // exp(-lambda y^2) / (1 - exp(-lambda y^2))
      slope += y2 * ratio;
      curvature -= y2 * y2 * ratio / kept;
    }

    if (slope > 0) lo = current; else hi = current;         // which side of the maximum this point is on

    let next = current - slope / curvature;                 // the Newton step (curvature < 0, so no division by 0 or wrong direction)
    if (!(next > lo && next < hi)) {                        // it left the bracket (or is NaN):
      next = hi === Infinity ? current * 2 : (lo + hi) / 2;  // double while unbounded, otherwise bisect
    }
    if (next >= MAX_LAMBDA) return MAX_LAMBDA;              // T = 0: no maximum to find
    // Converged: the step no longer changes lambda in its 12th digit.
    if (Math.abs(next - current) <= 1e-12 * current) return next;
    current = next;
  }
  return current;
}

// solveGenes(N, G, K, sumZ, sumZZ, sumX, sumXZ, sumX2)
// What it is for: the closed-form part of the M-step: A, mu and sigma^2 from
//   the sums over cells (the formulas are in mStep's header). Shared by ZIFA's
//   M-step and by the plain factor analysis that initParams runs, which
//   differ only in what the sums are made of.
// Input:  N, G, K; sumZ (K) and sumZZ (K * K) = sums over cells of E[z] and
//         E[z z^T]; per gene j, sumX[j], sumXZ[j * K ..] and sumX2[j] = sums
//         over cells of E[x_ij], E[x_ij z_i] and E[x_ij^2].
// Output: { A: Float64Array(G * K), mu: Float64Array(G), sigma2: Float64Array(G) }.
// Cost:   O(K^3 + G K^2) time, O(G K) memory.
function solveGenes(N, G, K, sumZ, sumZZ, sumX, sumXZ, sumX2) {
  const S = K + 1;                                            // size of the per-gene system

  // The shared matrix, then its Cholesky factor. It is positive definite: it
  // is the sum over cells of E[(z, 1)(z, 1)^T].
  const B = new Float64Array(S * S);
  for (let k = 0; k < K; k++) {
    for (let l = 0; l < K; l++) B[k * S + l] = sumZZ[k * K + l];
    B[k * S + K] = sumZ[k];
    B[K * S + k] = sumZ[k];
  }
  B[K * S + K] = N;
  choleskyInPlace(B, S);

  const A = new Float64Array(G * K);
  const mu = new Float64Array(G);
  const sigma2 = new Float64Array(G);
  const solution = new Float64Array(S);                       // scratch: (a_j, mu_j)
  for (let j = 0; j < G; j++) {
    for (let k = 0; k < K; k++) solution[k] = sumXZ[j * K + k];
    solution[K] = sumX[j];
    choleskySolve(B, S, solution);                            // Eq. 20-22 for gene j
    let aSumXZ = 0, aSumZ = 0, aSumZZa = 0;
    for (let k = 0; k < K; k++) {
      const ak = solution[k];
      A[j * K + k] = ak;
      aSumXZ += ak * sumXZ[j * K + k];
      aSumZ += ak * sumZ[k];
      for (let l = 0; l < K; l++) aSumZZa += ak * sumZZ[k * K + l] * solution[l];
    }
    const m = solution[K];
    mu[j] = m;
    // Eq. 23, expanded as in mStep's header.
    const variance = (sumX2[j] - 2 * (aSumXZ + m * sumX[j]) + aSumZZa + 2 * m * aSumZ + N * m * m) / N;
    sigma2[j] = Math.max(variance, MIN_VARIANCE);
  }
  return { A, mu, sigma2 };
}

// mStep(stats, Y)
// What it is for: re-estimates the parameters, treating the E-step's
//   expectations as if they were data (paper Algorithm 1, line 4, and
//   Section 1.2.3). With the zeros filled in by their expectations, this is
//   the M-step of ordinary factor analysis, one small linear regression per
//   gene: gene j's values regressed on the cells' latent positions.
// Formulas:
//   A and mu (paper Eq. 18-19, in the matrix form of Eq. 20-22). For every
//   gene j, the K loadings a_j and the mean mu_j solve the (K + 1) x (K + 1)
//   system
//       [ sum E[z z^T]   sum E[z] ] [ a_j  ]   [ sum E[x_j z] ]
//       [ sum E[z]^T        N     ] [ mu_j ] = [ sum E[x_j]   ]
//   (sums over cells). The matrix is the same for every gene, so it is
//   factorized once and each gene costs one back-substitution.
//   sigma_j^2 (paper Eq. 23), with m_ij = a_j . z_i + mu_j from the NEW a_j, mu_j:
//       sigma_j^2 = (1/N) sum over cells of E[(x_ij - m_ij)^2]
//                 = (1/N) ( sum E[x^2] - 2 (a_j . sum E[x z] + mu_j sum E[x])
//                           + a_j^T (sum E[z z^T]) a_j + 2 mu_j a_j . sum E[z] + N mu_j^2 )
//   lambda: updateLambda (above). If that is a stub, lambda is kept.
// Input:  stats = from eStep (it carries the old parameters); Y = the data.
// Output: params = { g, k, A, mu, sigma2, lambda, lambdaUpdated }: new
//         arrays; lambdaUpdated is false only if updateLambda is a stub.
// Cost:   O(K^3 + G K^2) time plus whatever updateLambda takes; O(G K) memory.
export function mStep(stats, Y) {
  const { n: N, g: G, k: K, sumZ, sumZZ, sumX, sumXZ, sumX2 } = stats;
  const { A, mu, sigma2 } = solveGenes(N, G, K, sumZ, sumZZ, sumX, sumXZ, sumX2);

  // lambda last, as in the paper. The stub is not an error: keep the old value.
  let lambda = stats.params.lambda;
  let lambdaUpdated = true;
  try {
    lambda = updateLambda(stats, Y, lambda);
  } catch (err) {
    if (err.message !== 'TODO: implement') throw err;
    lambdaUpdated = false;
  }
  if (!(Number.isFinite(lambda) && lambda > 0)) throw new Error(`updateLambda should return a positive number, got ${lambda}`);
  return { g: G, k: K, A, mu, sigma2, lambda, lambdaUpdated };
}


/**********************************************
 *     6. The likelihood, and the whole run   *
 **********************************************/

// logLikelihood(params, Y)
// What it is for: one number that says how well the parameters explain the
//   data: log p(Y | A, mu, sigma^2, lambda), with the latent z and the
//   unobserved x integrated out exactly. It is what EM climbs: no iteration
//   may lower it, which makes it both the convergence readout and the best
//   test of the E- and M-steps (a sign error anywhere shows up as a drop).
// Formula: with Lambda_i and b_i as in the E-step,
//   log p(y_i) = sum over + of [ log Normal(y_j | mu_j, sigma_j^2 "without z") + log(1 - exp(-lambda y_j^2)) ]
//              + sum over 0 of [ log(d_j) / 2 - lambda d_j mu_j^2 ]
//              - log det(Lambda_i) / 2 + b_i^T Lambda_i^-1 b_i / 2
//   (the first two lines are what the factors contribute when z = 0; the
//   last is the Gaussian integral over z). The E-step computes exactly this
//   on its way, so this function is the E-step with everything else dropped.
// Input:  params = { A, mu, sigma2, lambda }; Y = sparse matrix.
// Output: a number (large and negative: about -1.5 per entry of Y).
// Cost:   the same as eStep.
export function logLikelihood(params, Y) {
  return eStep(params, Y).logLikelihood;
}

// runZIFA(Y, K, options)
// What it is for: ZIFA from the normalized data to the latent positions in
//   one call, for tests and for Node. (The page uses src/zifaWorker.js, which
//   runs the same steps in slices so that pause and stop work.)
// Input:  Y = sparse matrix from normalizeCounts; K = latent dimensions.
//         options = { maxIter = 100, tol = 1e-6, seed = 42, onIteration = null }
//         onIteration(Ez, iteration, logLikelihood) = optional callback after
//           every E-step. Return false to stop.
// Output: { Z, params, logLikelihoods, iterations, converged, lambdaUpdated }
//         Z = Float64Array(N * K): E[z_i] under the final parameters.
//         logLikelihoods[t] = log p(Y | parameters after t M-steps); it has
//           iterations + 1 entries and never decreases.
//         converged = true if the last improvement was below tol x |log-likelihood|.
//         lambdaUpdated = false only if updateLambda is a stub (lambda is
//           then initParams's estimate).
// Cost:   (iterations + 1) E-steps and `iterations` M-steps.
export function runZIFA(Y, K = DEFAULTS.k, {
  maxIter = DEFAULTS.maxIter, tol = DEFAULTS.tol, seed = DEFAULTS.seed, onIteration = null,
} = {}) {
  let params = initParams(Y, K, seed);
  const work = createEStep(Y, K);
  const logLikelihoods = [];
  let lambdaUpdated = true;
  let converged = false;
  let stats;
  for (let iteration = 0; ; iteration++) {
    stats = eStep(params, Y, work);                           // expectations, and the likelihood, under `params`
    logLikelihoods.push(stats.logLikelihood);
    if (onIteration && onIteration(stats.Ez, iteration, stats.logLikelihood) === false) break;
    converged = hasConverged(logLikelihoods, tol);
    if (converged || iteration === maxIter) break;
    params = mStep(stats, Y);
    lambdaUpdated = params.lambdaUpdated;
  }
  return { Z: stats.Ez, params, logLikelihoods, iterations: logLikelihoods.length - 1, converged, lambdaUpdated };
}

// hasConverged(logLikelihoods, tol)
// What it is for: EM's stopping rule: the last M-step improved the
//   log-likelihood by less than tol times its size. (The reference code
//   instead stops when no parameter moved by more than 1%; the likelihood is
//   the quantity EM is guaranteed to improve, so it is the steadier signal.)
// Input:  the log-likelihoods so far, oldest first; tol > 0.
// Output: true or false. Fewer than two values: false.
export function hasConverged(logLikelihoods, tol = DEFAULTS.tol) {
  const count = logLikelihoods.length;
  if (count < 2) return false;
  const latest = logLikelihoods[count - 1];
  return latest - logLikelihoods[count - 2] < tol * Math.abs(latest);
}
