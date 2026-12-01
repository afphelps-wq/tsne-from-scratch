/**
 * tsne0.2.js: second pass at the t-SNE engine.
 *
 * Same algorithm as tsne.js (van der Maaten & Hinton 2008), same flat Y
 * layout [x0, y0, x1, y1, ...], same shared helpers. What changed is every
 * hot loop, after profiling tsne.js at N = 2000:
 *
 *   1. fusedGradient      one pass over pairs, no N x N num matrix. The old
 *                         computeQ + gradient pair spent most of its time
 *                         writing and re-reading that matrix. ~4x faster.
 *   2. findBetaNewton     Newton's method on ln(beta) using a closed-form
 *                         entropy and its derivative. ~5 passes per row
 *                         instead of ~20 for bisection. ~5x faster computeP.
 *   3. warm start         rows are solved in a nearest-neighbor chain, so
 *                         each row starts Newton from its neighbor's beta.
 *   4. plateau            early exaggeration ends when the exaggerated cost
 *                         stops falling (not at a fixed iteration), then
 *                         anneals 12 -> 1 instead of stepping. No "pop".
 *   5. cellStress         every cell's own share of the KL cost, so the UI
 *                         can color the cells that the picture misplaces.
 *   6. liveTrustworthiness  trustworthiness on every frame, using a 2D grid
 *                         kNN that is O(N k) instead of O(N^2 log N).
 *   7. progressive        embed ~500 landmark cells first (shows structure in
 *                         well under a second), place every other cell at the
 *                         P-weighted mean of its landmarks, then refine all.
 *
 * Shared pieces are imported from tsne.js, not copied, so there is one
 * definition of each: squaredDistances, symmetrize, mulberry32, randn, initY,
 * knnIndices. The exact (slow) trustworthiness in tsne.js is the reference
 * the live version is tested against.
 */

import {
  squaredDistances, symmetrize, mulberry32, randn, initY, knnIndices,
} from './tsne.js';


/********************************
 *   High-Dimensional Side      *
 *******************************/

// entropyStats(dRow, i, beta)
// One pass over row i at a given beta that returns the entropy AND its
// derivative, without ever forming the probabilities.
//
// With d'_j = d_j - dMin (same stability shift as tsne.js), w_j = exp(-beta d'_j),
// S = sum w_j and p_j = w_j / S:
//
//   H (nats) = -sum p ln p = -sum p (-beta d' - ln S) = beta * m1 + ln S
//   where m1 = sum p d'   (the p-weighted mean shifted distance)
//
// Differentiating (dS/dbeta = -S m1, dm1/dbeta = m1^2 - m2):
//
//   dH/dbeta = -beta * (m2 - m1^2) = -beta * Var_p(d')
//   dH/d(ln beta) = beta * dH/dbeta = -beta^2 * Var_p(d')
//
// So the two moments m1, m2 that fall out of the same loop give us both H
// and the slope Newton needs. Everything is divided by ln 2 to be in bits,
// matching log2(perplexity).
export function entropyStats(dRow, i, beta) {
  const N = dRow.length;                      // number of cells

  let dMin = Infinity;                        // same shift trick as rowProbabilities
  for (let j = 0; j < N; j++) if (j !== i && dRow[j] < dMin) dMin = dRow[j];

  let S = 0, m1 = 0, m2 = 0;                  // sum w, sum w d', sum w d'^2
  for (let j = 0; j < N; j++) {
    if (j === i) continue;                    // p_{i|i} = 0
    const d = dRow[j] - dMin;
    const w = Math.exp(-beta * d);
    S += w;
    m1 += w * d;
    m2 += w * d * d;
  }
  m1 /= S;                                    // now p-weighted means
  m2 /= S;

  const H = (beta * m1 + Math.log(S)) / Math.LN2;              // bits
  const dH = -(beta * beta * (m2 - m1 * m1)) / Math.LN2;       // dH / d(ln beta), bits
  return { H, dH };
}

// normalizedRow(dRow, i, beta)
// The probabilities for a row once beta is known: one exp pass, one divide.
// Separate from entropyStats so the search loop never pays for the array.
export function normalizedRow(dRow, i, beta) {
  const N = dRow.length;
  const p = new Float64Array(N);              // p[i] stays 0

  let dMin = Infinity;
  for (let j = 0; j < N; j++) if (j !== i && dRow[j] < dMin) dMin = dRow[j];

  let S = 0;
  for (let j = 0; j < N; j++) {
    if (j === i) continue;
    const w = Math.exp(-beta * (dRow[j] - dMin));
    p[j] = w;
    S += w;
  }
  for (let j = 0; j < N; j++) p[j] /= S;      // row sums to 1
  return p;
}

// findBetaNewton(dRow, i, target, beta0)
// Solve H(beta) = target with Newton's method in ln(beta).
//
// Why ln(beta): H is a smooth, monotone-decreasing, S-shaped function of
// ln(beta) (it goes from log2(N-1) at tiny beta to 0 at huge beta), which is
// exactly the shape Newton likes. In raw beta it is badly skewed.
//
// Safeguard: we keep a bracket [lo, hi] in ln(beta) with H(lo) > target >
// H(hi). If a Newton step is not finite or lands outside the bracket (this
// happens in the flat tails where the slope is ~0) we fall back to a
// doubling step (no bracket yet) or a bisection step (bracket known). So the
// worst case is the old bisection; the typical case is 4-6 passes.
//
// beta0 is the starting guess. computeP2 passes the previous row's beta
// (warm start). The first row starts at 1 like tsne.js.
export function findBetaNewton(dRow, i, target, beta0 = 1, tol = 1e-5, maxIter = 50) {
  let lnb = Math.log(beta0);
  let lo = -Infinity;                         // ln(beta) known to give H > target
  let hi = Infinity;                          // ln(beta) known to give H < target
  let H = NaN, evals = 0, converged = false;

  for (let iter = 0; iter < maxIter; iter++) {
    const s = entropyStats(dRow, i, Math.exp(lnb));
    evals++;
    H = s.H;
    const diff = H - target;
    if (Math.abs(diff) < tol) { converged = true; break; }   // found!

    // H falls as beta grows: too much entropy means beta must go UP.
    if (diff > 0) lo = lnb; else hi = lnb;

    // Newton step in ln(beta). s.dH < 0 whenever the row has any spread.
    let next = lnb - diff / s.dH;
    const ok = s.dH < 0 && Number.isFinite(next) && next > lo && next < hi;

    if (!ok) {
      // Fallback. +1 / -1 in ln(beta) is a factor of e, like doubling.
      if (hi === Infinity) next = lnb + 1;              // need bigger beta
      else if (lo === -Infinity) next = lnb - 1;        // need smaller beta
      else next = 0.5 * (lo + hi);                      // bisect the bracket
    }
    lnb = next;
  }
  return { beta: Math.exp(lnb), H, evals, converged };
}

// neighborChain(Dsq)
// The order in which computeP2 solves rows, chosen so that consecutive rows
// are close in high-D. Greedy: start at row 0, always jump to the nearest
// row not yet visited. Neighbors share local density, so a neighbor's beta
// is a far better Newton start than beta = 1. The chain occasionally has to
// jump across a gap when it exhausts a cluster; Newton just takes a couple
// more passes there. O(N^2), about the cost of one gradient step.
export function neighborChain(Dsq) {
  const N = Dsq.length;
  const order = new Int32Array(N);
  const visited = new Uint8Array(N);

  let cur = 0;
  for (let t = 0; t < N; t++) {
    order[t] = cur;
    visited[cur] = 1;
    if (t === N - 1) break;

    const row = Dsq[cur];
    let best = -1, bestD = Infinity;
    for (let j = 0; j < N; j++) {
      if (!visited[j] && row[j] < bestD) { bestD = row[j]; best = j; }
    }
    cur = best;
  }
  return order;
}

// computeP2(Dsq, perplexity, opts)
// Input:  Dsq = N x N squared distances (squaredDistances(X)). Takes the
//               matrix rather than X because runTSNE2 reuses the same matrix
//               for landmarks, placement and the trustworthiness ranks.
//         perplexity = target perplexity, 1 < perplexity < N / 3.
//         opts.warmStart = false to solve rows in index order from beta = 1
//               (only useful for measuring what the warm start buys).
// Output: { Pcond, betas, stats }
//         Pcond = N rows, Pcond[i][j] = p_{j|i}, each row sums to 1 (feed to
//                 symmetrize, exactly like computeP in tsne.js)
//         betas = the beta found for each row (sigma_i = sqrt(1 / 2 beta_i))
//         stats = { meanEvals, unconverged } for the log / UI
export function computeP2(Dsq, perplexity, { tol = 1e-5, maxIter = 50, warmStart = true } = {}) {
  const N = Dsq.length;                       // number of cells

  if (!(perplexity > 1 && perplexity < N / 3)) {
    throw new RangeError(`perplexity must be between 1 and N/3 (${(N / 3).toFixed(1)}), got ${perplexity}`);
  }

  const target = Math.log2(perplexity);       // bits, same for every row
  const order = warmStart ? neighborChain(Dsq) : Int32Array.from({ length: N }, (_, i) => i);

  const Pcond = new Array(N);
  const betas = new Float64Array(N);
  let totalEvals = 0, unconverged = 0;
  let prevBeta = 1;                           // the warm start for the first row

  for (let t = 0; t < N; t++) {
    const i = order[t];
    const { beta, evals, converged } = findBetaNewton(Dsq[i], i, target, prevBeta, tol, maxIter);
    betas[i] = beta;
    prevBeta = beta;                          // next row in the chain starts here
    totalEvals += evals;
    if (!converged) unconverged++;
    Pcond[i] = normalizedRow(Dsq[i], i, beta);
  }

  return { Pcond, betas, stats: { meanEvals: totalEvals / N, unconverged } };
}


/**********************************************
 *           Low-dimensional side             *
 **********************************************/

// Buffers the gradient reuses every step so nothing is allocated per iteration.
export function makeGradientBuffers(N) {
  return {
    attr: new Float64Array(2 * N),            // sum_j p_ij w_ij (y_i - y_j)
    rep: new Float64Array(2 * N),             // sum_j w_ij^2 (y_i - y_j)
    G: new Float64Array(2 * N),               // the gradient
  };
}

// fusedGradient(P, Y, exaggeration, buf)
// The gradient of KL(P || Q) in ONE pass over pairs, with no N x N matrix.
//
// The textbook gradient is
//   dC/dy_i = 4 sum_j (p_ij - q_ij) w_ij (y_i - y_j),   w = 1 / (1 + d^2),  q = w / Z
// Split it:
//   dC/dy_i = 4 [ sum_j p_ij w_ij (y_i - y_j)  -  (1/Z) sum_j w_ij^2 (y_i - y_j) ]
//                \_____ attraction _____/         \______ repulsion ______/
// Attraction does not need Z. Repulsion needs Z only as a final scale. So we
// accumulate both sums and Z in the same loop, and combine at the end. That
// is why num[][] from tsne.js is gone: it only existed to carry w between
// computeQ and gradient.
//
// Each unordered pair is visited once (j > i); the force on j is the exact
// opposite of the force on i, so it is written with a minus sign.
// Output: { G, Z }. G[2i], G[2i+1] is the gradient for cell i.
export function fusedGradient(P, Y, exaggeration = 1, buf) {
  const N = Y.length / 2;                     // 2 numbers per point
  if (!buf) buf = makeGradientBuffers(N);
  const { attr, rep, G } = buf;
  attr.fill(0);
  rep.fill(0);

  let sumW = 0;                               // sum over j > i only

  for (let i = 0; i < N; i++) {
    const xi = Y[2 * i];
    const yi = Y[2 * i + 1];
    const Pi = P[i];                          // cache row i

    // Row i's own totals live in locals and are written once after the loop.
    let ax = 0, ay = 0, rx = 0, ry = 0;

    for (let j = i + 1; j < N; j++) {
      const dx = xi - Y[2 * j];               // x gap
      const dy = yi - Y[2 * j + 1];           // y gap
      const w = 1 / (1 + dx * dx + dy * dy);  // Student-t kernel (1 degree of freedom)
      sumW += w;

      const a = exaggeration * Pi[j] * w;     // attraction strength
      const r = w * w;                        // repulsion strength (before / Z)
      const axj = a * dx, ayj = a * dy;
      const rxj = r * dx, ryj = r * dy;

      ax += axj; ay += ayj;
      rx += rxj; ry += ryj;

      attr[2 * j] -= axj; attr[2 * j + 1] -= ayj;   // j feels the opposite pull
      rep[2 * j] -= rxj;  rep[2 * j + 1] -= ryj;    // and the opposite push
    }

    attr[2 * i] += ax; attr[2 * i + 1] += ay;
    rep[2 * i] += rx;  rep[2 * i + 1] += ry;
  }

  const Z = 2 * sumW;                         // both halves are equal
  const invZ = 1 / Z;
  for (let k = 0; k < 2 * N; k++) G[k] = 4 * (attr[k] - rep[k] * invZ);

  return { G, Z };
}

// stressConstants(P)
// The parts of each cell's KL share that do not depend on Y, computed once
// per P:   plp[i] = sum_j p_ij ln p_ij     mass[i] = sum_j p_ij
// (After symmetrize the rows do NOT all have the same mass, so it is stored.)
export function stressConstants(P) {
  const N = P.length;
  const plp = new Float64Array(N);
  const mass = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const Pi = P[i];
    let s = 0, m = 0;
    for (let j = 0; j < N; j++) {
      const p = Pi[j];
      if (p > 0) { s += p * Math.log(p); m += p; }
    }
    plp[i] = s;
    mass[i] = m;
  }
  return { plp, mass };
}

// cellStress(P, Y, consts, out)
// Per-cell share of the KL cost, so the UI can color the cells t-SNE is
// misplacing. For cell i:
//   stress[i] = sum_j p_ij ln(p_ij / q_ij)
//             = sum_j p_ij ln p_ij  -  sum_j p_ij ln w_ij  +  (sum_j p_ij) ln Z
//             =      plp[i]        -   (accumulated here)  +   mass[i] ln Z
// and KL = sum_i stress[i]. A cell whose high-D neighbors are far from it in
// 2D has large p and small q for those pairs, so a large stress. Cells with
// stress near their row's share of the total are "honestly" placed.
//
// This costs one ln per pair, which is about as much as a whole gradient
// step, so runTSNE2 calls it on a cadence (stressEvery), not every step.
//
// Also returns crossTerm = -sum_ij p_ij ln w_ij and lnZ, because the cost
// that EARLY EXAGGERATION actually minimizes is
//   C_ex = exaggeration * crossTerm + lnZ   (+ a constant)
// (its gradient is 4 sum (ex p - q) w (y_i - y_j), the exaggerated gradient).
// step2 watches C_ex to decide when exaggeration has done its job.
export function cellStress(P, Y, { plp, mass }, out) {
  const N = Y.length / 2;
  if (!out) out = new Float64Array(N);
  out.fill(0);                                // accumulates sum_j p ln w for each i

  let sumW = 0;
  for (let i = 0; i < N; i++) {
    const xi = Y[2 * i];
    const yi = Y[2 * i + 1];
    const Pi = P[i];
    const outI = out[i];                      // local copy, written back below
    let acc = outI;

    for (let j = i + 1; j < N; j++) {
      const dx = xi - Y[2 * j];
      const dy = yi - Y[2 * j + 1];
      const d2 = dx * dx + dy * dy;
      sumW += 1 / (1 + d2);
      const p = Pi[j];
      if (p > 0) {
        const plw = -p * Math.log1p(d2);      // p ln w, with w = 1 / (1 + d2)
        acc += plw;                           // pair counts for i ...
        out[j] += plw;                        // ... and for j (P, Q symmetric)
      }
    }
    out[i] = acc;
  }

  const lnZ = Math.log(2 * sumW);
  let kl = 0, crossTerm = 0;
  for (let i = 0; i < N; i++) {
    crossTerm -= out[i];                      // -sum_j p ln w, summed over i
    out[i] = plp[i] - out[i] + mass[i] * lnZ; // finish stress[i]
    kl += out[i];
  }
  return { stress: out, kl, crossTerm, lnZ };
}


/**********************************************
 *      Live neighborhood metrics (2D)        *
 **********************************************/

// gridKnn(Y, k, out)
// k nearest neighbors of every point in the 2D layout, in roughly O(N k)
// instead of sorting every row (O(N^2 log N)) like knnIndices.
//
// How: bucket the points into a square grid with ~2 points per cell. For
// each point, scan cells in growing "rings" (Chebyshev distance 0, 1, 2 ...)
// around its own cell, keeping the k closest seen so far. Any point in an
// unvisited ring r+1 or beyond is at least r * cellSize away, so once the
// current k-th best is closer than that we can stop.
//
// Ties are broken by index, same rule as knnIndices, so on identical input
// both functions return identical arrays.
// Output: N Int32Arrays of length k, nearest first.
export function gridKnn(Y, k, out) {
  const N = Y.length / 2;
  if (!(Number.isInteger(k) && k >= 1 && k < N)) {
    throw new RangeError(`k must be an integer with 1 <= k < N (${N}), got ${k}`);
  }
  if (!out) out = Array.from({ length: N }, () => new Int32Array(k));

  // --- 1. Bounding box and grid geometry ---
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < N; i++) {
    const x = Y[2 * i], y = Y[2 * i + 1];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
  }
  const side = Math.max(1, Math.ceil(Math.sqrt(N / 2)));    // cells per axis
  const span = Math.max(maxX - minX, maxY - minY) || 1;     // 0 if all points coincide
  const cellSize = span / side;

  // --- 2. Counting sort of the points into cells ---
  const cellOf = new Int32Array(N);
  const start = new Int32Array(side * side + 1);            // start[c] .. start[c+1]
  for (let i = 0; i < N; i++) {
    const cx = Math.min(side - 1, Math.floor((Y[2 * i] - minX) / cellSize));
    const cy = Math.min(side - 1, Math.floor((Y[2 * i + 1] - minY) / cellSize));
    const c = cy * side + cx;
    cellOf[i] = c;
    start[c + 1]++;
  }
  for (let c = 0; c < side * side; c++) start[c + 1] += start[c];
  const items = new Int32Array(N);
  const cursor = start.slice(0, side * side);
  for (let i = 0; i < N; i++) items[cursor[cellOf[i]]++] = i;

  // --- 3. Ring search per point ---
  const bestD = new Float64Array(k);          // sorted ascending
  const bestJ = new Int32Array(k);

  for (let i = 0; i < N; i++) {
    const xi = Y[2 * i], yi = Y[2 * i + 1];
    const cx = cellOf[i] % side, cy = (cellOf[i] / side) | 0;
    let found = 0;

    // Insert candidate j at distance d2 into the sorted top-k.
    const consider = (j) => {
      const dx = xi - Y[2 * j], dy = yi - Y[2 * j + 1];
      const d2 = dx * dx + dy * dy;
      if (found === k && !(d2 < bestD[k - 1] || (d2 === bestD[k - 1] && j < bestJ[k - 1]))) return;
      let m = found < k ? found : k - 1;      // slot to fill, shifting larger ones right
      while (m > 0 && (d2 < bestD[m - 1] || (d2 === bestD[m - 1] && j < bestJ[m - 1]))) {
        bestD[m] = bestD[m - 1]; bestJ[m] = bestJ[m - 1]; m--;
      }
      bestD[m] = d2; bestJ[m] = j;
      if (found < k) found++;
    };

    const visitCell = (gx, gy) => {
      if (gx < 0 || gy < 0 || gx >= side || gy >= side) return;
      const c = gy * side + gx;
      for (let t = start[c]; t < start[c + 1]; t++) {
        const j = items[t];
        if (j !== i) consider(j);
      }
    };

    for (let r = 0; r <= side; r++) {
      // Cells with Chebyshev distance exactly r from (cx, cy).
      if (r === 0) {
        visitCell(cx, cy);
      } else {
        for (let gx = cx - r; gx <= cx + r; gx++) { visitCell(gx, cy - r); visitCell(gx, cy + r); }  // top + bottom rows
        for (let gy = cy - r + 1; gy <= cy + r - 1; gy++) { visitCell(cx - r, gy); visitCell(cx + r, gy); }  // left + right columns
      }
      // Everything unvisited is at least r * cellSize away.
      const reach = r * cellSize;
      if (found === k && bestD[k - 1] <= reach * reach) break;
    }
    out[i].set(bestJ);
  }
  return out;
}

// highDRanks(Dsq)
// rank[i * N + j] = position (1 = nearest) of j in i's high-D distance
// order; rank of i itself is 0. Built once per dataset, then every live
// trustworthiness call is a lookup. Uint16 when N allows, so N = 2,638 costs
// 14 MB instead of 28.
//
// Speed: sorting index arrays with a comparator (what knnIndices does) is
// ~10x slower than the engine's native numeric sort. So each row's distances
// are sorted natively, and every j finds its rank by binary search in the
// sorted copy. Ties (duplicate cells) get consecutive ranks in index order,
// the same rule as knnIndices, so both agree exactly.
export function highDRanks(Dsq) {
  const N = Dsq.length;
  const rank = N < 65535 ? new Uint16Array(N * N) : new Int32Array(N * N);
  const sorted = new Float64Array(N);         // reused per row
  const tieSeen = new Map();                  // distance value -> how many tied j seen so far

  for (let i = 0; i < N; i++) {
    const row = Dsq[i], base = i * N;
    sorted.set(row);
    sorted[i] = Infinity;                     // self sorts last and is never looked up
    sorted.sort();                            // native ascending numeric sort
    tieSeen.clear();

    for (let j = 0; j < N; j++) {
      if (j === i) continue;
      const d = row[j];
      // Lower bound: first position whose value is >= d.
      let lo = 0, hi = N - 1;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (sorted[mid] < d) lo = mid + 1; else hi = mid;
      }
      let r = lo + 1;                         // 1-based rank
      if (lo + 1 < N && sorted[lo + 1] === d) {
        // Part of a tie group: earlier indices take the earlier positions.
        const seen = tieSeen.get(d) || 0;
        r += seen;
        tieSeen.set(d, seen + 1);
      }
      rank[base + j] = r;
    }
  }
  return rank;
}

// liveTrustworthiness(Y, rank, k, knnBuf)
// Same formula as trustworthiness() in tsne.js, but the high-D ranks are a
// precomputed table and the 2D neighbors come from gridKnn, so it is cheap
// enough to run on every frame.
//   T = 1 - [2 / (N k (2N - 3k - 1))] * sum over 2D neighbors j of i that are
//       not in i's high-D top k of (rank(i, j) - k)
// Also returns knnPreserved: the fraction of 2D neighbors that ARE true
// high-D top-k neighbors. Trustworthiness punishes fake neighbors; this
// one rewards kept ones. Both are free once the 2D kNN is known.
export function liveTrustworthiness(Y, rank, k, knnBuf) {
  const N = Y.length / 2;
  if (!(Number.isInteger(k) && k >= 1 && k < N / 2)) {
    throw new RangeError(`k must be an integer with 1 <= k < N/2 (${(N / 2).toFixed(1)}), got ${k}`);
  }
  const knn = gridKnn(Y, k, knnBuf);

  let penalty = 0, kept = 0;
  for (let i = 0; i < N; i++) {
    const nb = knn[i], base = i * N;
    for (let m = 0; m < k; m++) {
      const r = rank[base + nb[m]];
      if (r > k) penalty += r - k; else kept++;
    }
  }
  return {
    trust: 1 - (2 / (N * k * (2 * N - 3 * k - 1))) * penalty,
    knnPreserved: kept / (N * k),
    knn,
  };
}


/**********************************************
 *               The optimizer                *
 **********************************************/

// makeState(P, Y)
// Everything step2 needs between iterations, allocated once.
export function makeState(P, Y) {
  const N = Y.length / 2;
  return {
    Y,                                        // live positions
    update: new Float64Array(2 * N),          // last step (momentum)
    gains: new Float64Array(2 * N).fill(1),   // per-coordinate step multipliers
    iter: 0,
    // Exaggeration schedule.
    phase: 'early',                           // 'early' -> 'anneal' -> 'late'
    ex: null,                                 // exaggeration used by the last step
    annealStart: -1,                          // iteration the anneal began
    exaggerationEndedAt: null,                // same, for the UI / log
    costPrev: null,                           // last C_ex seen by the plateau test
    strikes: 0,                               // consecutive flat plateau checks
    // Reused buffers and per-P constants.
    buf: makeGradientBuffers(N),
    consts: stressConstants(P),
    stress: new Float64Array(N),
    kl: null,                                 // last KL computed (null until then)
    Z: null,                                  // last Z (free from the gradient)
  };
}

// step2(P, state, opts)
// One gradient step with momentum and gains, like step() in tsne.js, plus
// the plateau-driven exaggeration schedule:
//
//   early   P x exaggeration, momentum 0.5. Every plateauEvery iterations
//           (after exaggerationMinIters) compute C_ex = ex * crossTerm + lnZ,
//           the cost the exaggerated gradient is actually descending. When it
//           has fallen by less than plateauTol (relative) plateauPatience
//           checks in a row, or we reach exaggerationMaxIters, start the anneal.
//   anneal  exaggeration slides linearly from `exaggeration` down to 1 over
//           annealIters iterations. A step change (12 -> 1 in one iteration)
//           makes the picture visibly jump; a ramp does not.
//   late    plain P, momentum 0.8. Standard t-SNE.
//
// Learning rate defaults to N / 12 (Belkina et al. 2019), floored at 50.
export function step2(P, state, opts = {}) {
  const N = state.Y.length / 2;
  const {
    learningRate = Math.max(N / 12, 50),
    exaggeration = 12,
    annealIters = 50,
    exaggerationMinIters = 50, exaggerationMaxIters = 250,
    plateauEvery = 10, plateauTol = 1e-3, plateauPatience = 2,
    momentumEarly = 0.5, momentumLate = 0.8,
    minGain = 0.01,
  } = opts;
  const { Y, update, gains, buf } = state;

  // 1. Where are we in the exaggeration schedule?
  if (exaggeration <= 1) state.phase = 'late';          // exaggeration disabled

  if (state.phase === 'early') {
    let endNow = state.iter >= exaggerationMaxIters;
    if (!endNow && state.iter >= exaggerationMinIters && state.iter % plateauEvery === 0) {
      const { kl, crossTerm, lnZ } = cellStress(P, Y, state.consts, state.stress);
      state.kl = kl;
      const cost = exaggeration * crossTerm + lnZ;        // C_ex, see cellStress
      if (state.costPrev !== null && (state.costPrev - cost) < plateauTol * Math.abs(state.costPrev)) {
        state.strikes += 1;                                 // flat: one more strike
      } else {
        state.strikes = 0;                                  // still falling: reset
      }
      state.costPrev = cost;
      endNow = state.strikes >= plateauPatience;
    }
    if (endNow) {
      state.phase = 'anneal';
      state.annealStart = state.iter;
      state.exaggerationEndedAt = state.iter;
    }
  }

  let ex = 1;
  if (state.phase === 'early') {
    ex = exaggeration;
  } else if (state.phase === 'anneal') {
    const t = (state.iter - state.annealStart) / annealIters;   // 0 -> 1
    ex = exaggeration + (1 - exaggeration) * Math.min(t, 1);
    if (t >= 1) state.phase = 'late';
  }
  state.ex = ex;
  const momentum = state.phase === 'late' ? momentumLate : momentumEarly;

  // 2. Gradient, one fused pass. Z comes out for free.
  const { G, Z } = fusedGradient(P, Y, ex, buf);
  state.Z = Z;

  // 3. Update every coordinate.
  let meanX = 0, meanY = 0;
  for (let k = 0; k < 2 * N; k++) {
    // Gains: we move by -G, so the last step agrees with this gradient when
    // their signs DIFFER. Agree -> right direction but slow -> grow.
    // Same sign -> we overshot -> shrink. Skipped on the very first step,
    // when update is 0 and has no sign to compare.
    if (update[k] !== 0) {
      if ((G[k] > 0) !== (update[k] > 0)) gains[k] += 0.2;
      else gains[k] *= 0.8;
      if (gains[k] < minGain) gains[k] = minGain;   // never freeze a coordinate
    }

    // Momentum: keep part of the last step, add a new downhill step.
    update[k] = momentum * update[k] - learningRate * gains[k] * G[k];
    Y[k] += update[k];
    if (k % 2 === 0) meanX += Y[k]; else meanY += Y[k];
  }

  // 4. Re-center: cost depends only on distances, so shifting is free
  //    and keeps the picture on screen.
  meanX /= N; meanY /= N;
  for (let i = 0; i < N; i++) { Y[2 * i] -= meanX; Y[2 * i + 1] -= meanY; }

  // 5. Count it.
  state.iter += 1;
}


/**********************************************
 *          Progressive embedding             *
 **********************************************/

// chooseLandmarks(N, L, seed)
// L distinct cell indices, uniformly at random (seeded Fisher-Yates), sorted.
// Uniform sampling keeps cluster proportions, so big clusters get more
// landmarks and small ones still get a few.
export function chooseLandmarks(N, L, seed) {
  const rng = mulberry32(seed);
  const idx = Int32Array.from({ length: N }, (_, i) => i);
  for (let i = 0; i < L; i++) {
    const j = i + Math.floor(rng() * (N - i));           // pick from the unshuffled tail
    const t = idx[i]; idx[i] = idx[j]; idx[j] = t;
  }
  return idx.slice(0, L).sort();
}

// subMatrix(Dsq, idx)
// The L x L block of Dsq for the chosen landmarks.
export function subMatrix(Dsq, idx) {
  const L = idx.length;
  const out = Array.from({ length: L }, () => new Float64Array(L));
  for (let a = 0; a < L; a++) {
    const row = Dsq[idx[a]], outRow = out[a];
    for (let b = 0; b < L; b++) outRow[b] = row[idx[b]];
  }
  return out;
}

// placeByLandmarks(Pcond, landmarks, YL, N, seed)
// Starting positions for ALL N cells from the finished landmark layout YL.
// Each landmark keeps its position. Every other cell i goes to the weighted
// mean of the landmark positions, weighted by p_{l|i}: how strongly cell i
// "picks" landmark l in high-D. Cells whose Gaussian is too narrow to reach
// any landmark (all weights underflow to 0) sit on their nearest landmark.
// A tiny seeded jitter (0.1% of the layout radius) keeps coincident cells
// from starting on exactly the same spot.
export function placeByLandmarks(Pcond, landmarks, YL, N, seed, Dsq) {
  const L = landmarks.length;
  const Y = new Float64Array(2 * N);
  const isLandmark = new Uint8Array(N);

  let rms = 0;                                            // layout radius, for the jitter
  for (let a = 0; a < L; a++) {
    const i = landmarks[a];
    isLandmark[i] = 1;
    Y[2 * i] = YL[2 * a];
    Y[2 * i + 1] = YL[2 * a + 1];
    rms += YL[2 * a] ** 2 + YL[2 * a + 1] ** 2;
  }
  rms = Math.sqrt(rms / L);
  const rng = mulberry32(seed + 1);

  for (let i = 0; i < N; i++) {
    if (isLandmark[i]) continue;
    const row = Pcond[i];
    let wsum = 0, x = 0, y = 0;
    for (let a = 0; a < L; a++) {
      const w = row[landmarks[a]];
      wsum += w;
      x += w * YL[2 * a];
      y += w * YL[2 * a + 1];
    }
    if (wsum > 0) {
      x /= wsum; y /= wsum;
    } else {
      // No landmark inside this cell's Gaussian: use the nearest one.
      const d = Dsq[i];
      let best = 0;
      for (let a = 1; a < L; a++) if (d[landmarks[a]] < d[landmarks[best]]) best = a;
      x = YL[2 * best]; y = YL[2 * best + 1];
    }
    Y[2 * i] = x + 1e-3 * rms * randn(rng);
    Y[2 * i + 1] = y + 1e-3 * rms * randn(rng);
  }
  return Y;
}

// ============================================================================
// runTSNE2(X, options)
// Input:  X = N rows (arrays or Float64Arrays), one per cell
//         options = {
//           perplexity = 30, iterations = 1000, seed = 42,
//           onFrame = null, every = 5,         frame callback and its cadence
//           stressEvery = 25,                  per-cell stress / KL cadence (0 = off)
//           trustEvery = 25, trustK = 10,      live trustworthiness cadence (0 = off)
//           progressive = true,                landmark stage on / off
//           landmarks = 500,                   how many landmark cells
//           landmarkIters = 250,               steps for the landmark stage
//           landmarkExaggeration = 12,         landmarks start from a random cloud
//           fullExaggeration = 4,              the full set starts from a real layout,
//                                              so it needs a gentler push
//           ...anything else is passed straight to step2()
//         }
//         onFrame(frame) = optional callback. frame = {
//           stage: 'landmarks' | 'full',
//           Y:       live positions (COPY them, step2 keeps changing the array),
//           indices: which cells Y describes (landmark ids) or null for all N,
//           iter, phase, exaggeration, kl, stress, trust, knnPreserved
//         }
//         Return false from it to stop early.
// Output: { Y, kl, stress, trust, iter, landmarks, betaStats, timings }
//
// Stages:
//   0. squaredDistances once.
//   1. landmarks: P for ~500 random cells, optimized from a random cloud with
//      full exaggeration. Cheap (500^2), so the viewer sees structure fast.
//   2. full P for all N cells (Newton + warm start), then every cell is placed
//      from the landmark layout, then all N are optimized with a gentle
//      exaggeration until done.
// ============================================================================
export function runTSNE2(X, {
  perplexity = 30,
  iterations = 1000,
  seed = 42,
  onFrame = null,
  every = 5,
  stressEvery = 25,
  trustEvery = 25,
  trustK = 10,
  progressive = true,
  landmarks: landmarkCount = 500,
  landmarkIters = 250,
  landmarkExaggeration = 12,
  fullExaggeration = 4,
  ...stepOpts
} = {}) {
  const N = X.length;
  const now = () => performance.now();
  const timings = {};
  let stopped = false;

  // Runs one optimization stage; shared by the landmark and the full stage.
  function optimize(P, state, iters, exaggeration, stage, indices, rank) {
    const opts = { ...stepOpts, exaggeration };
    const n = state.Y.length / 2;
    const k = Math.min(trustK, Math.floor((n - 1) / 2));
    let trust = null, knnPreserved = null, knnBuf = null;

    for (let t = 0; t < iters; t++) {
      step2(P, state, opts);
      const last = state.iter === iters;

      if (stressEvery > 0 && (state.iter % stressEvery === 0 || last)) {
        state.kl = cellStress(P, state.Y, state.consts, state.stress).kl;
      }
      if (rank && trustEvery > 0 && k >= 1 && (state.iter % trustEvery === 0 || last)) {
        const m = liveTrustworthiness(state.Y, rank, k, knnBuf);
        trust = m.trust; knnPreserved = m.knnPreserved; knnBuf = m.knn;
      }
      if (onFrame && (state.iter % every === 0 || last)) {
        const go = onFrame({
          stage, Y: state.Y, indices, iter: state.iter,
          phase: state.phase, exaggeration: state.ex,
          kl: state.kl, stress: state.stress, trust, knnPreserved,
        });
        if (go === false) { stopped = true; break; }
      }
    }
    return { trust };
  }

  // --- Stage 0: distances, once. ---
  let t0 = now();
  const Dsq = squaredDistances(X);
  timings.distances = now() - t0;

  // --- Stage 1: landmarks. Skipped for small N or when turned off. ---
  let landmarkIdx = null, YL = null, PcondFull = null;
  const L = Math.min(landmarkCount, N);
  const landmarkPerplexity = Math.min(perplexity, (L - 1) / 3);   // must stay < L / 3
  const doLandmarks = progressive && L < N && landmarkPerplexity > 1;

  if (doLandmarks) {
    t0 = now();
    landmarkIdx = chooseLandmarks(N, L, seed);
    const DsqL = subMatrix(Dsq, landmarkIdx);
    const PL = symmetrize(computeP2(DsqL, landmarkPerplexity).Pcond);
    const rankL = trustEvery > 0 ? highDRanks(DsqL) : null;
    timings.landmarkP = now() - t0;

    t0 = now();
    const stateL = makeState(PL, initY(L, seed));
    optimize(PL, stateL, landmarkIters, landmarkExaggeration, 'landmarks', landmarkIdx, rankL);
    YL = stateL.Y;
    timings.landmarkOpt = now() - t0;
    if (stopped) return { Y: YL, kl: stateL.kl, stress: stateL.stress, trust: null, iter: stateL.iter, landmarks: landmarkIdx, betaStats: null, timings };
  }

  // --- Stage 2a: the full P. ---
  t0 = now();
  const { Pcond, stats: betaStats } = computeP2(Dsq, perplexity);
  PcondFull = Pcond;
  const P = symmetrize(PcondFull);
  timings.fullP = now() - t0;

  // --- Stage 2b: starting positions. ---
  const Y = doLandmarks
    ? placeByLandmarks(PcondFull, landmarkIdx, YL, N, seed, Dsq)
    : initY(N, seed);
  PcondFull = null;                                       // let the GC have it

  t0 = now();
  const rank = trustEvery > 0 ? highDRanks(Dsq) : null;
  timings.ranks = now() - t0;

  // --- Stage 2c: optimize everything. ---
  t0 = now();
  const state = makeState(P, Y);
  const exaggeration = doLandmarks ? fullExaggeration : (stepOpts.exaggeration ?? 12);
  const { trust } = optimize(P, state, iterations, exaggeration, 'full', null, rank);
  timings.fullOpt = now() - t0;

  return {
    Y: state.Y, kl: state.kl, stress: state.stress, trust,
    iter: state.iter, landmarks: landmarkIdx, betaStats, timings,
  };
}
