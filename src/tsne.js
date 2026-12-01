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

/********************************
 *   High-Dimensional Side      *
 *******************************/

//Measures how different every pair of cells is, based on gene expression
//Two cells with similar expression get smaller value
export function squaredDistances(X) {
  const N = X.length; //N cells
  const D = X[0].length; //D attributes
  const Dsq = Array.from({ length: N }, () => new Float64Array(N));
  for (let i = 0; i < N; i++) {
    const xi = X[i];
    for (let j = i + 1; j < N; j++) {
      const xj = X[j];
      let sum = 0;
      for (let k = 0; k < D; k++) {
        const diff = xi[k] - xj[k];
        sum += diff * diff;
      }
      Dsq[i][j] = sum;
      Dsq[j][i] = sum; //mirror calculations
    }
  }
  return Dsq; //Array of N Float64Array rows 
  //Dsq[i][j] == Dsq[j][i]
}

//For one cell, converts distance between each other cell into a 
//probability for how likely each cell is to be this cell's neighbor
//probabilites add up to 1 
export function rowProbabilities(dRow, i, beta) {
  const N = dRow.length; //Number of cells
  const p = new Float64Array(N); //p[i] = 0 
  // --- Stability trick ---
  // exp(-beta * d) underflows to exactly 0 when beta * d is above ~745.
  // If EVERY neighbor underflows, the sum is 0 and we divide 0 / 0 = NaN.
  // Fix: subtract the smallest distance first, so the closest neighbor gets
  // exp(0) = 1 and the sum can never be 0. Every w gets multiplied by the
  // same constant exp(beta * dMin), so it cancels when we divide by the sum.
  // Min over j != i (not "min nonzero") so a duplicate cell with d = 0
  // can't make an exponent positive and overflow to Infinity.

  let dMin = Infinity; //bigger than any real distance
  for (let j = 0; j < N; j++) if (j !== i && dRow[j] < dMin) dMin = dRow[j]; //skip self, keep the smallest

  // --- Unnormalized weights(height of Gaussian curve) ---
  let sumW = 0; //total of all weights for normalizing
  for (let j = 0; j < N; j++) {
    if (j == i) continue; //=0 
    const w = Math.exp(-beta * (dRow[j] - dMin));
    p[j] = w; //store raw weight for now
    sumW += w; //add to running total
  }
  // --- Normalize and Compute entropy ---
  let H = 0;
  //entropy accumulator, in bits 

  for (let j = 0; j < N; j++) {
    p[j] /= sumW;  //scales so row sums to 1 

    if (p[j] > 0) {
      H -= p[j] * Math.log2(p[j]); //log2 so H is in bits
    }
  }
  //findBeta compares H to log2(perplexity) and adjusts beta until they match 

  return { p, H }; // p is NxN matrix, H is entropy 
}

//Changes how far each cell will search for neighbors (beta)
//Every cell ends up with roughly the same number of neighbors 
//normalizes sparse regions vs crowded ones
export function findBeta(dRow, i, target, tol = 1e-5, maxIter = 50) {
  let beta = 1; //first guess for beta = 1

  let lo = 0; //beta is non-negative

  let hi = Infinity; //no upper bound known yet 

  let { p, H } = rowProbabilities(dRow, i, beta);

  for (let iter = 0; iter < maxIter; iter++) {
    const diff = H - target;

    if (Math.abs(diff) < tol) break; //found!

    if (diff > 0) {
      //H is too High: curve too WIDE (too many effective neighbors)
      //beta too small
      lo = beta;
      // if hi == infinity, double beta to search upward, otherwise bisect toward hi
      beta = hi === Infinity ? beta * 2 : (beta + hi) / 2;
    } else {
      //H too LOW: cuve too NARROW (too few effective neighbors)
      //beta too big
      hi = beta;
      beta = (beta + lo) / 2; //bisect toward lo
    }
    // Recompute p and H for the new beta, then loop to test it. 
    ({ p, H } = rowProbabilities(dRow, i, beta))
  }
  return { beta, p } //p belongs to the final beta
}


//Builds the full neighbor map for every cell, which other cells are 
//its close nighbors and how strongly. This becomes the target the 2D picture
//tries to match
export function computeP(X, perplexity) {
  const N = X.length; //number of cells

  //check perplexity is within range
  if (!(perplexity > 1 && perplexity < N / 3)) {
    throw new RangeError(`perplexity must be between 1 and N/3 (${(N / 3).toFixed(1)}), got ${perplexity}`);
  }

  // Step 1: all pairwise squared distances are computed once. 
  const Dsq = squaredDistances(X);

  //Step 2: the target entropy of each row. log2 becuase H is in bits. 
  // The same target for every row but each row gets its own beta (sigma)
  const target = Math.log2(perplexity);

  //Step 3: one row of probabilities per cell
  const Pcond = new Array(N) // will hold N FLoat64Arrays

  for (let i = 0; i < N; i++) {
    //for each cell, binary search the cell's beta. 
    //Dense regions end up with bigger beta (narrow curve)
    //Sparse regions end up witha small beta (wider curve)
    const { p } = findBeta(Dsq[i], i, target);
    Pcond[i] = p;
    // p already sums to 1 and has p[i] = 0
  }
  return Pcond; //not symmetric yet
}

//Makes the neighbor map two-way. Also scales the whole map so all 
//scores add up to 1
export function symmetrize(Pcond) {
  const N = Pcond.length; // number of cells
  const P = Array.from({ length: N }, () => new Float64Array(N));

  const scale = 1 / (2 * N);
  for (let i = 0; i < N; i++) {
    for (let j = i + 1; j < N; j++) {
      //average i picks j and j picks i then rescale
      const pij = (Pcond[i][j] + Pcond[j][i]) * scale;
      P[i][j] = pij;
      P[j][i] = pij;
      // mirror
    }
  }
  //Pcond sums to N so the total is (N+N)/ (2N) = 1
  return P;
}


/**********************************************
 *     Randomness and starting positions      *
 **********************************************/


//seeded uniform random number generator given a starting number
//same seed gives same sequence, reproducible
export function mulberry32(seed) {
  let a = seed >>> 0; //seed is an unsigned 32-bit integer

  return function rng() {
    //Advance the state so it cycles through all 2^32 values before repeating
    a = (a + 0x6D2B79F5) | 0;

    let t = a; //a is the saved state
    //scramble 1: mix high bits into low bits then multipy by an odd number
    t = Math.imul(t ^ (t >>> 15), t | 1);
    //scramble 2: same idea with different shift amounts
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    //final mix and make it an unsigned int 0 ...2^32-1
    //Divide by 2^32 maps it to [0,1)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

//Turns the generator's evenly spread random numbers into 
//bell-curve random numbers,
//values near 0 are common, large values are rare
export function randn(rng) { //random number generator
  const u1 = 1 - rng();

  const u2 = rng();

  const radius = Math.sqrt(-2 * Math.log(u1));

  const angle = 2 * Math.PI * u2;
  return radius * Math.cos(angle); //Box-Muller             
}

//sets each coordinate to 1e-4 * randn
//Places each cell aat a random starting spot on the 2D plot
//all bunched tighly in the center. t-SNE spreads them out step-by step
export function initY(N, seed) {
  const rng = mulberry32(seed);//one generator 

  const Y = new Float64Array(2 * N)  //(x, y) per cell

  for (let k = 0; k < 2 * N; k++) {
    Y[k] = 1e-4 * randn(rng);
  }
  return Y;
}


/**********************************************
 *           Low-dimensional side             *
 **********************************************/


//Measures which cells are near each otehr in the current
//2D picture using the same idea of computeP
export function computeQ(Y, num) {
  const N = Y.length / 2; // 2 numbers per point

  //reuse calleres buffer or create NxN of zeros
  //don't want to allocate a new matrix each call
  if (!num) num = Array.from({ length: N }, () => new Float64Array(N));

  let sumUpper = 0; //sum over j>i only

  for (let i = 0; i < N; i++) {
    const xi = Y[2 * i]

    const yi = Y[2 * i + 1];

    const rowI = num[i]; //cash row i

    for (let j = i + 1; j < N; j++) {
      //only j>i, mirror below
      const dx = xi - Y[2 * j]; //x gap
      const dy = yi - Y[2 * j + 1]; //y gap

      const d2 = dx * dx + dy * dy;
      const w = 1 / (1 + d2); // Student-t kernel (1 degree of freedom)

      rowI[j] = w;
      //mirror
      num[j][i] = w;

      sumUpper += w;
    }
  }
  const Z = 2 * sumUpper // both halves are equal 
  return { num, Z }; //array and sum 
}

//Works out which direction each cell should move:
//toward cells that are true neighbors
//in the real data but too far apart on the plot, and
//away from cells that are too close on the plot but not true neightbors
export function gradient(P, num, Z, Y, exaggeration = 1, G) {
  const N = Y.length / 2; //2 numbers per point

  if (!G) G = new Float64Array(2 * N);
  //fresh buffer if none given
  else G.fill(0);
  //reused buffer must clear last iteration's values

  const invZ = 1 / Z;

  for (let i = 0; i < N; i++) {
    const xi = Y[2 * i];

    const yi = Y[2 * i + 1];

    const Pi = P[i];

    const numI = num[i];

    for (let j = i + 1; j < N; j++) {
      const w = numI[j];

      const q = w * invZ;

      // positive = attract, negative = repel
      const mult = 4 * (exaggeration * Pi[j] - q) * w;
      // if p>q the pair are neightbors in high-D but too far apart in 2D so they attract 
      //if p<q they're too close, so they repel
      const fx = mult * (xi - Y[2 * j]);
      const fy = mult * (yi - Y[2 * j + 1]);

      G[2 * i] += fx;
      G[2 * i + 1] += fy;

      G[2 * j] -= fx;
      G[2 * j + 1] -= fy; //mirror

    }
  }
  return G;
}

//A single score for how the 2D picture matches with the real
//data's neighbor map. 
export function klDivergence(P, num, Z) {
  const N = P.length; //number of cells

  let C = 0; //running cost

  for (let i = 0; i < N; i++) {
    const Pi = P[i]; //cache rows i
    const numI = num[i];

    for (let j = i + 1; j < N; j++) { //P and Q are symmetric
      const p = Pi[j];
      if (p === 0) continue; //avoid NaN

      const q = numI[j] / Z;  // q_ij
      C += p * Math.log(p / q); //this pair's contribution

    }
  }
  return 2 * C;
  //add the mirrored (j, i) half
}

//Moves every cell a small amount in the direection gradient
//suggests, repeated about 1000 times
export function step(P, state, opts = {}) {
  const N = state.Y.length / 2;
  const {
    learningRate = Math.max(N / 12 / 4, 50),
    exaggeration = 12, exaggerationIters = 250,
    momentumEarly = 0.5, momentumLate = 0.8,
    minGain = 0.01,
  } = opts;

  if (!state.num) state.num = Array.from({ length: N }, () => new Float64Array(N));
  if (!state.G) state.G = new Float64Array(2 * N);
  const { Y, update, gains } = state;

  // 1. Phase: early = P x 12 (clusters form as tight blobs) + low momentum.
  const early = state.iter < exaggerationIters;
  const ex = early ? exaggeration : 1;
  const momentum = early ? momentumEarly : momentumLate;

  // 2. Gradient, written into the reused buffers.
  const { num, Z } = computeQ(Y, state.num);
  const G = gradient(P, num, Z, Y, ex, state.G);

  // 3. Update every coordinate.
  let meanX = 0, meanY = 0;
  for (let k = 0; k < 2 * N; k++) {
    // Gains: we move by -G, so the last step agrees with this gradient when
    // their signs DIFFER. Agree -> right direction but slow -> grow.
    // Same sign -> we overshot -> shrink.
    if ((G[k] > 0) !== (update[k] > 0)) gains[k] += 0.2;
    else gains[k] *= 0.8;
    if (gains[k] < minGain) gains[k] = minGain;   // never freeze a coordinate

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

// ============================================================================
// runTSNE(X, options)
// Input:  X = N rows (Float64Arrays), one per cell
//         options = { perplexity = 30, iterations = 1000, seed = 42,
//                     onStep = null, every = 5, klEvery = 25,
//                     ...anything else is passed straight to step()
//                     (learningRate, exaggeration, exaggerationIters, ...) }
//         onStep(Y, iter, kl) = optional callback. The worker uses it to post
//                     positions to the page. Return false from it to stop early
//                     (e.g. the user hit Restart with a new perplexity).
// Output: { Y, kl, iter } = final positions, last KL computed, iterations run
// ============================================================================
export function runTSNE(X, {
  perplexity = 30,
  iterations = 1000,
  seed = 42,
  onStep = null,
  every = 5,          // call onStep every 5 iterations: smooth animation, cheap messaging
  klEvery = 25,       // KL costs a full pass over all pairs, so compute it rarely
  ...stepOpts         // collects every other option into one object for step()
} = {}) {
  const N = X.length;

  // High-D side, once per run: the target similarities. ~3 s at N = 2,638,
  // so the UI should show "computing neighbors..." before this line.
  const P = symmetrize(computeP(X, perplexity));

  // Optimizer state: tiny random cloud, no momentum yet, all gains 1.
  const state = {
    Y: initY(N, seed),
    update: new Float64Array(2 * N),
    gains: new Float64Array(2 * N).fill(1),
    iter: 0,
  };

  let kl = null;      // stays null until the first KL computation

  for (let t = 0; t < iterations; t++) {
    step(P, state, stepOpts);                     // move every point once

    // Refresh KL every klEvery iterations, and always on the last one.
    // Reuse state.num so this doesn't allocate a new N x N matrix.
    if (state.iter % klEvery === 0 || state.iter === iterations) {
      const { num, Z } = computeQ(state.Y, state.num);
      kl = klDivergence(P, num, Z);               // plain P: the real cost, not 12 x P
    }

    // Report progress. state.Y is the live array: the worker should COPY it
    // (or post a copy) because step() will keep changing it.
    if (onStep && (state.iter % every === 0 || state.iter === iterations)) {
      if (onStep(state.Y, state.iter, kl) === false) break;   // caller asked to stop
    }
  }

  return { Y: state.Y, kl, iter: state.iter };
}


/**********************************************
 *          Evaluation metrics                *
 **********************************************/

// Y is the flat [x0, y0, x1, y1, ...] array the optimizer works on.
// squaredDistances wants one row per point, so unpack it: [[x0, y0], ...].
export function toRows(Y) {
  const N = Y.length / 2;
  const rows = new Array(N);
  for (let i = 0; i < N; i++) rows[i] = [Y[2 * i], Y[2 * i + 1]];
  return rows;
}

// knnIndices(Dsq, k)
// Input:  Dsq = any N x N distance matrix (squared is fine: squaring is
//               monotone, so it never changes which point is closer).
//         k   = how many neighbors to keep, 1 <= k < N.
// Output: N Int32Arrays of length k. knn[i][0] is i's nearest neighbor,
//         knn[i][k - 1] its k-th nearest. i itself is never included.
export function knnIndices(Dsq, k) {
  const N = Dsq.length;
  if (!(Number.isInteger(k) && k >= 1 && k < N)) {
    throw new RangeError(`k must be an integer with 1 <= k < N (${N}), got ${k}`);
  }

  const knn = new Array(N);
  const order = new Int32Array(N - 1);   // scratch: the other N - 1 indices

  for (let i = 0; i < N; i++) {
    const row = Dsq[i];

    // Every index except i.
    let m = 0;
    for (let j = 0; j < N; j++) if (j !== i) order[m++] = j;

    // Nearest first. Ties fall back to index order so the result is
    // deterministic (the spec notes ties are where sklearn can differ).
    order.sort((a, b) => (row[a] - row[b]) || (a - b));

    knn[i] = order.slice(0, k);            // slice on a typed array copies
  }
  return knn;
}

// trustworthiness(Dhigh, Dlow, k = 10)
// Input:  Dhigh = N x N squared distances in the original data.
//         Dlow  = N x N squared distances in the 2D embedding.
//         k     = neighborhood size, 1 <= k < N / 2 (the formula needs it).
// Does:   "Does the 2D picture invent fake neighbors?"
//         For each point i, every other point gets a high-D rank
//         (1 = nearest, N - 1 = farthest). Each of i's k nearest 2D
//         neighbors j that is NOT in i's high-D top k adds rank(i, j) - k:
//         a neighbor that was truly far away costs more than one that just
//         missed the cutoff.
// Output: T in [0, 1]. 1 = every 2D neighbor is a real high-D neighbor.
//         Same formula as sklearn.manifold.trustworthiness.
export function trustworthiness(Dhigh, Dlow, k = 10) {
  const N = Dhigh.length;
  if (Dlow.length !== N) {
    throw new RangeError(`Dhigh is ${N} x ${N} but Dlow is ${Dlow.length} x ${Dlow.length}`);
  }
  if (!(Number.isInteger(k) && k >= 1 && k < N / 2)) {
    throw new RangeError(`k must be an integer with 1 <= k < N/2 (${(N / 2).toFixed(1)}), got ${k}`);
  }

  // Full high-D ordering of every row (k = N - 1 keeps all other points),
  // and only the top k in 2D.
  const highOrder = knnIndices(Dhigh, N - 1);
  const lowKnn = knnIndices(Dlow, k);

  const rank = new Int32Array(N);         // scratch: rank[j] for the current i
  let penalty = 0;

  for (let i = 0; i < N; i++) {
    // Invert the ordering: rank[j] = 1-based position of j in i's high-D list.
    const order = highOrder[i];
    for (let r = 0; r < N - 1; r++) rank[order[r]] = r + 1;

    // Charge each 2D neighbor that is not a real top-k neighbor.
    const nb = lowKnn[i];
    for (let m = 0; m < k; m++) {
      const r = rank[nb[m]];
      if (r > k) penalty += r - k;
    }
  }

  // The fraction scales the worst possible total penalty to exactly 1.
  return 1 - (2 / (N * k * (2 * N - 3 * k - 1))) * penalty;
}
