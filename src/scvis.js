/**
 * scvis.js: scvis from scratch, on TensorFlow.js.
 *
 * Paper: Ding, Condon & Shah 2018, "Interpretable dimensionality reduction of
 * single cell transcriptome data with deep generative models", Nature
 * Communications 9:2002. Cited below as "the paper"; equation numbers are its
 * Methods' (Eq. 1-8). Its supplementary file holds figures only, so where the
 * paper is silent the authors' code is the source (github.com/shahcompbio/scvis,
 * lib/scvis/vae.py, model.py, tf_helper.py), cited as "the reference code".
 *
 * The idea in one paragraph. t-SNE and UMAP move dots: the result is a list of
 * positions and nothing else. scvis instead trains two small neural networks.
 * The ENCODER reads a cell's 50 numbers and outputs where the cell goes in 2D
 * (a mean, and how unsure it is: a variance). The DECODER reads a 2D position
 * and tries to reproduce the cell's 50 numbers. Training both together (a
 * "variational autoencoder") forces the 2D position to carry as much about
 * the cell as two numbers can. Because the picture is produced by a function,
 * a cell the model has never seen can be placed afterwards by simply running
 * the encoder on it. A plain autoencoder fills the 2D plane evenly, with no
 * gaps between cell types, so scvis adds t-SNE's cost on each minibatch to
 * pull neighbors together and push clusters apart.
 *
 * What is the paper's, what is the reference code's, what is this repo's
 *   paper (Results, "Experimental setting and implementation"; Methods):
 *     - encoder hidden layers 128, 64, 32; decoder hidden layers 32, 32, 32,
 *       64, 128; ELU activations; 2D latent
 *     - Student's t likelihood with a learned degrees of freedom (Eq. 1)
 *     - objective: -ELBO + alpha x t-SNE term (Eq. 8), alpha = the number of
 *       input dimensions, perplexity 10
 *     - Adam, learning rate 0.01, minibatches of 512 cells, L2 penalty 0.001
 *       on the weights
 *   reference code (the paper does not say):
 *     - the input is divided by its largest absolute value
 *     - weights start as truncated normal with standard deviation
 *       sqrt(2 / fan_in), biases at 0.1, degrees of freedom at 1
 *     - the decoder's variance is softplus(...), limited to [1e-6, 1e10]; the
 *       degrees of freedom are one per input dimension, limited to [0.1, 10]
 *     - one sample of z per cell per step; a minibatch is a slice of a fresh
 *       shuffle each epoch, and the leftover cells of an epoch are skipped
 *     - Adam's epsilon is 0.001
 *     - the KL term of the ELBO is weighted by max(0.1, D / iteration)
 *       (klWeight below). This one is not a detail: with the weight left at
 *       1, as Eq. 4 is printed, the 2D latent collapses to a single point on
 *       this data when the t-SNE term is off (trustworthiness 0.62 after 50
 *       epochs, against 0.78 and rising with the schedule)
 *   this repo (decided by the task this file was written for; each is noted
 *   again where it happens):
 *     - the t-SNE term is the SYMMETRIZED t-SNE cost of the t-SNE tab
 *       (symmetrize + klDivergence from tsne.js), not the paper's
 *       non-symmetrized Eq. 6-7, so that it can be checked against tsne.js
 *     - it is computed on the encoder's MEANS, not on the sampled z
 *     - the encoder outputs a log-variance (the reference code: softplus)
 *     - every random number (weights, shuffles, the noise in z) comes from
 *       mulberry32 / randn in tsne.js, never from tf.random*, so a seed
 *       reproduces a run
 *   left out, on purpose: three more things the reference code does that
 *   are in neither the paper's equations nor its text, and that training
 *   here did not need. It ramps alpha up over the first D iterations, weights
 *   each cell's likelihood by its column sum of P, and applies dropout to
 *   the encoder's last weight matrix.
 *
 * TensorFlow.js is not imported here: the caller hands it in once with
 * useTensorFlow(tf). The page's worker loads it from the CDN (so only the
 * scvis tab pays for the download) and the Node tests load the npm package;
 * this file works with either.
 */

import { squaredDistances, findBeta, symmetrize, mulberry32, randn } from './tsne.js';

// The paper's settings (see the list above), and the seed.
export const DEFAULTS = {
  epochs: 150,              // how long the page trains by default (the paper: 500 epochs)
  tsneWeight: 50,           // alpha of Eq. 8: "set to the dimensionality of the input", 50 principal components here
  perplexity: 10,           // "The perplexity parameter is set to ten for scvis"
  batchSize: 512,           // "we ... set the mini-batch size to 512 (cells)"
  learningRate: 0.01,       // "Adam ... with a learning rate of 0.01"
  l2: 0.001,                // "an L2 regularizer of 0.001 on the weights"
  seed: 42,
};
export const ENCODER_LAYERS = [128, 64, 32];          // "three hidden layers ... with 128, 64, and 32 hidden units"
export const DECODER_LAYERS = [32, 32, 32, 64, 128];  // "five hidden layers with 32, 32, 32, 64, and 128 units"
export const LATENT_DIM = 2;   // the default latentDim (createModel): 2, as in the paper; 3 for a 3D picture

// checkLatentDim(latentDim)
// What it is for: the sizes of picture this page can draw: 2 or 3.
// Output: latentDim, or throws a RangeError. O(1).
export function checkLatentDim(latentDim) {
  if (latentDim !== 2 && latentDim !== 3) throw new RangeError(`the latent dimension must be 2 or 3, got ${JSON.stringify(latentDim)}`);
  return latentDim;
}

// The reference code's constants.
const ADAM_EPSILON = 0.001;       // model.py: AdamOptimizer(..., epsilon=0.001)
const MIN_VARIANCE = 1e-6;        // vae.py EPS: no variance below this
const MAX_VARIANCE = 1e10;        // vae.py MAX_SIGMA_SQUARE: none above this
const MIN_DOF = 0.1, MAX_DOF = 10;   // model.py: dof clipped to [0.1, 10]
const INITIAL_BIAS = 0.1;         // tf_helper.py bias_variable
const LOG_PI = Math.log(Math.PI);

let tf = null;    // the TensorFlow.js library, set by useTensorFlow

// useTensorFlow(library)
// What it is for: tells this file which TensorFlow.js to compute with. Call
//   it once, before anything else here.
// Input:  library = the TensorFlow.js namespace: `import * as tf from
//   '@tensorflow/tfjs'` in Node, the CDN build in the worker.
// Output: nothing.
export function useTensorFlow(library) {
  tf = library;
}


/**********************************************
 *     1. The t-SNE target for a minibatch    *
 **********************************************/

// batchP(Xbatch, perplexity)
// What it is for: the "who is whose neighbor" table that the t-SNE term
//   compares the 2D picture against, for the cells of one minibatch.
//   This is the same P as the t-SNE tab's: the same three functions from
//   tsne.js (squaredDistances, findBeta, symmetrize), with the same meaning
//   of perplexity. The only difference is that it is computed on the 512
//   cells of a minibatch instead of on all cells, so "neighbor" means
//   "neighbor among these 512". It is plain JavaScript; TensorFlow.js is not
//   involved, because P is data for the network, not something it learns.
// Formulas: p_j|i = exp(-|x_i - x_j|^2 / 2 sigma_i^2) / sum_k (same)   (paper Eq. 5)
//   with sigma_i found by findBeta so that row i has the given perplexity,
//   then p_ij = (p_j|i + p_i|j) / 2B (the symmetrized form the paper
//   describes under Eq. 7 as what t-SNE itself uses).
// Input:  Xbatch = B rows of D numbers (arrays or Float64Arrays).
//         perplexity = effective number of neighbors, 1 < perplexity < B / 3
//         (the same rule as computeP in tsne.js).
// Output: Float32Array(B * B), row-major: P[i * B + j] = p_ij. Symmetric,
//         zero on the diagonal, all entries sum to 1. Float32 because that is
//         what TensorFlow.js tensors hold.
// Cost:   time O(B^2 D) for the distances + O(B^2 x search steps) for the
//         widths, about 80 ms for B = 512; memory O(B^2), four B x B
//         matrices alive at the peak (8 MB), all but the result freed on return.
export function batchP(Xbatch, perplexity) {
  const B = Xbatch.length;
  if (!(perplexity > 1 && perplexity < B / 3)) {
    throw new RangeError(`perplexity must be between 1 and B/3 (${(B / 3).toFixed(1)}) for a minibatch of ${B} cells, got ${perplexity}`);
  }
  const Dsq = squaredDistances(Xbatch);
  const target = Math.log2(perplexity);           // findBeta measures entropy in bits
  const Pcond = new Array(B);
  for (let i = 0; i < B; i++) {
    Pcond[i] = findBeta(Dsq[i], i, target).p;     // row i of p_j|i
    Dsq[i] = null;                                // only row i needed it
  }
  const rows = symmetrize(Pcond);
  const P = new Float32Array(B * B);
  for (let i = 0; i < B; i++) P.set(rows[i], i * B);   // flatten, converting to float32
  return P;
}


/**********************************************
 *   2. The t-SNE term, as a tensor program   *
 **********************************************/

// tsneLossOnBatch(P, zMean)
// (Originally marked "YOU WRITE" for the author. Implemented by Claude on
// 2026-12-02 at the author's request, to give the scvis tab its t-SNE term.)
// What it is for: scores how well the minibatch's 2D positions keep the
//   neighborhoods in P, as one number that TensorFlow.js can differentiate.
//   It is exactly the t-SNE cost of the t-SNE tab, KL(P || Q), but written
//   with tensor operations instead of loops, because the positions are no
//   longer free variables: they are the output of the encoder, and the
//   gradient has to flow back through them into the encoder's weights.
//   TensorFlow.js records every tf operation applied to zMean and works out
//   that gradient itself; a plain JavaScript loop over .dataSync() values
//   would compute the right number and teach the encoder nothing.
// Formulas (the symmetrized cost; van der Maaten & Hinton 2008, Eq. 2 and 4):
//       w_ij = 1 / (1 + |z_i - z_j|^2)        Student-t kernel, i != j
//       q_ij = w_ij / sum over all pairs k != l of w_kl
//       KL   = sum over i != j of p_ij log(p_ij / q_ij)
//   (The paper's own t-SNE term, Eq. 6-7, is the non-symmetrized version of
//   this: each row normalized by itself. This repo uses the symmetrized one
//   so the result can be checked against tsne.js.)
// Mirror computeQ and klDivergence in tsne.js, line for line:
//       tsne.js (loops over pairs j > i)             here (whole matrices at once)
//   computeQ:
//       dx = xi - Y[2j]; dy = yi - Y[2j + 1]         all pairwise differences of the rows of zMean
//       d2 = dx * dx + dy * dy                       a B x B tensor of squared distances
//       w = 1 / (1 + d2)                             the same, elementwise, on the B x B tensor
//       num[i][i] stays 0                            the diagonal must be zeroed (multiply by 1 - identity)
//       Z = 2 * sumUpper                             the sum of the whole B x B tensor (both halves)
//   klDivergence:
//       if (p === 0) continue                        entries with p = 0 must add 0, not 0 x log(0) = NaN:
//                                                    select them away with tf.where, do not multiply them away
//       q = numI[j] / Z                              w / Z, elementwise
//       C += p * Math.log(p / q)                     P x log(P / Q), elementwise, then summed
//       return 2 * C                                 the sum over the full matrix already counts both halves
// Input:  P     = tf.Tensor2D [B, B], float32: batchP(...) as a tensor.
//                 Symmetric, zero diagonal, sums to 1. A constant: no
//                 gradient is needed with respect to it.
//         zMean = tf.Tensor2D [B, 2]: the encoder's means for the same B cells.
// Output: tf.Scalar, the KL divergence (>= 0). Must be built from tf
//         operations on zMean only (no dataSync, no JavaScript loops over
//         values), so that its gradient with respect to zMean exists.
// Cost:   O(B^2) time and memory: a handful of B x B float32 tensors
//         (1 MB each at B = 512), freed by the tf.tidy of the caller.
// If this is ever a stub again (a function that throws 'TODO: implement'),
// the worker trains with the t-SNE weight set to 0 (a plain variational
// autoencoder) and says so in the status panel.
export function tsneLossOnBatch(P, zMean) {
  const B = zMean.shape[0];

  // computeQ: dx = xi - Y[2j]; dy = yi - Y[2j + 1]; d2 = dx * dx + dy * dy
  // For all pairs at once: |z_i - z_j|^2 = |z_i|^2 + |z_j|^2 - 2 z_i . z_j.
  const squaredNorms = tf.sum(tf.square(zMean), 1, true);             // [B, 1]: |z_i|^2
  const dots = tf.matMul(zMean, zMean, false, true);                  // [B, B]: z_i . z_j
  // [B, 1] + [1, B] broadcasts to [B, B]. Rounding can leave a tiny negative
  // number where the true distance is 0; relu clamps it.
  const d2 = tf.relu(tf.sub(tf.add(squaredNorms, tf.transpose(squaredNorms)), tf.mul(dots, 2)));

  // computeQ: w = 1 / (1 + d2), and num[i][i] stays 0
  const offDiagonal = tf.sub(1, tf.eye(B));                           // 0 on the diagonal, 1 everywhere else
  const w = tf.mul(tf.div(1, tf.add(d2, 1)), offDiagonal);

  // computeQ: Z = 2 * sumUpper  (the sum of the whole matrix: both halves)
  const Z = tf.sum(w);

  // klDivergence: q = numI[j] / Z
  const Q = tf.div(w, Z);

  // klDivergence: if (p === 0) continue;
  // An entry with p = 0 must add exactly 0. Computing p x log(p / q) there
  // would be 0 x log(0) = NaN, and one NaN poisons the whole sum and every
  // gradient. So those entries are swapped for the harmless ratio 1 / 1
  // BEFORE the log (log 1 = 0), and selected away again after it. Z above
  // still includes every pair, as it does in computeQ.
  const positive = tf.greater(P, 0);
  const ones = tf.onesLike(P);
  const ratio = tf.div(tf.where(positive, P, ones), tf.where(positive, Q, ones));   // p / q, or 1 where p = 0

  // klDivergence: C += p * Math.log(p / q);  return 2 * C
  // The sum over the full matrix already counts each pair twice.
  return tf.sum(tf.where(positive, tf.mul(P, tf.log(ratio)), tf.zerosLike(P)));
}


/**********************************************
 *              3. The model                  *
 **********************************************/

// createModel({ inputDim, seed, learningRate, latentDim })
// What it is for: builds the two networks with their starting weights, and
//   the optimizer that will train them.
// Shapes (D = inputDim, L = latentDim, 2 by default or 3):
//   encoder  x [B, D] -> 128 -> 64 -> 32 (ELU after each) -> zMean [B, L] and zLogVar [B, L]
//   decoder  z [B, L] -> 32 -> 32 -> 32 -> 64 -> 128 (ELU after each) -> xLoc [B, D] and xVar [B, D]
//   (The paper uses L = 2; nothing in its model or objective depends on it.)
//   dof      [D]: the Student-t degrees of freedom, one per input dimension, learned
// Starting values (reference code, tf_helper.py): each weight matrix is
//   normal with standard deviation sqrt(2 / fan_in), redrawn if beyond 2
//   standard deviations (TensorFlow's truncated_normal); biases 0.1; dof 1.
//   Drawn with mulberry32(seed), in a fixed order, so the same seed gives the
//   same network on every machine and every backend.
// Input:  inputDim = D; seed = integer; learningRate = Adam's step size;
//         latentDim = L, 2 or 3. With L = 2 the weights are exactly those
//         of before latentDim existed: the same draws in the same order.
// Output: the model: { inputDim, latentDim, encoder, zMean, zLogVar, decoder,
//         xLoc, xVar, dof, variables, weights, optimizer }. Each layer is { W, b }
//         of tf.Variables. `variables` lists every trainable tensor and
//         `weights` only the matrices (what the L2 penalty applies to).
//         Free it with disposeModel when done.
// Cost:   about 31,000 numbers for D = 50 (124 KB as float32).
export function createModel({ inputDim, seed = DEFAULTS.seed, learningRate = DEFAULTS.learningRate, latentDim = LATENT_DIM }) {
  checkLatentDim(latentDim);
  const rng = mulberry32(seed);
  const variables = [];
  const weights = [];

  // One fully connected layer: a [fanIn, fanOut] matrix and a [fanOut] bias.
  const dense = (fanIn, fanOut) => {
    const values = new Float32Array(fanIn * fanOut);
    const std = Math.sqrt(2 / fanIn);
    for (let t = 0; t < values.length; t++) {
      let draw = randn(rng);
      while (Math.abs(draw) > 2) draw = randn(rng);     // truncated normal: redraw the tails
      values[t] = std * draw;
    }
    // tf.variable() makes a variable that shares the starting tensor's data
    // but is a tensor of its own, so the starting tensor has to be released
    // or it stays behind forever. tf.tidy does that: it disposes every
    // tensor made inside it except the value returned, and never a variable.
    const W = tf.tidy(() => tf.variable(tf.tensor2d(values, [fanIn, fanOut])));
    const b = tf.tidy(() => tf.variable(tf.fill([fanOut], INITIAL_BIAS)));
    variables.push(W, b);
    weights.push(W);
    return { W, b };
  };
  // A stack of layers: sizes [a, b, c] with input width `from` gives from->a, a->b, b->c.
  const stack = (from, sizes) => sizes.map((size, at) => dense(at === 0 ? from : sizes[at - 1], size));

  const encoder = stack(inputDim, ENCODER_LAYERS);
  const zMean = dense(ENCODER_LAYERS.at(-1), latentDim);
  const zLogVar = dense(ENCODER_LAYERS.at(-1), latentDim);
  const decoder = stack(latentDim, DECODER_LAYERS);
  const xLoc = dense(DECODER_LAYERS.at(-1), inputDim);
  const xVar = dense(DECODER_LAYERS.at(-1), inputDim);
  const dof = tf.tidy(() => tf.variable(tf.ones([inputDim])));
  variables.push(dof);

  // Adam (Kingma & Ba 2015) with the paper's learning rate. beta1 and beta2
  // are Adam's usual 0.9 and 0.999; epsilon is the reference code's.
  const optimizer = tf.train.adam(learningRate, 0.9, 0.999, ADAM_EPSILON);
  return { inputDim, latentDim, encoder, zMean, zLogVar, decoder, xLoc, xVar, dof, variables, weights, optimizer };
}

// disposeModel(model)
// What it is for: TensorFlow.js tensors are not garbage collected (on WebGL
//   they are GPU textures), so a model that is no longer needed has to be
//   released by hand: every variable, and the optimizer's own per-variable
//   tensors.
export function disposeModel(model) {
  for (const variable of model.variables) variable.dispose();
  model.optimizer.dispose();
}

// h -> ELU(h W + b), layer after layer. ELU(v) = v for v > 0, e^v - 1
// otherwise (Clevert et al. 2016): the paper's activation.
function hidden(layers, input) {
  let h = input;
  for (const { W, b } of layers) h = tf.elu(tf.add(tf.matMul(h, W), b));
  return h;
}

// h W + b with no activation: the last step of each network's outputs.
function linear({ W, b }, h) {
  return tf.add(tf.matMul(h, W), b);
}

// encode(model, x)
// What it is for: the encoder half: where does each cell go in 2D, and how
//   sure is the model about it? This is q(z | x) of the paper's Methods, a
//   normal distribution with a diagonal covariance.
// Input:  x = tf.Tensor2D [B, D].
// Output: { zMean, zLogVar }, each tf.Tensor2D [B, L]. zLogVar is the log of
//         the variance, limited to [log 1e-6, log 1e10] so that exp() of it
//         cannot underflow to 0 or overflow.
// Cost:   O(B x (D x 128 + 128 x 64 + 64 x 32)) multiply-adds.
export function encode(model, x) {
  const h = hidden(model.encoder, x);
  return {
    zMean: linear(model.zMean, h),
    zLogVar: tf.clipByValue(linear(model.zLogVar, h), Math.log(MIN_VARIANCE), Math.log(MAX_VARIANCE)),
  };
}

// decode(model, z)
// What it is for: the decoder half: given a 2D position, what 50 numbers
//   should a cell there have? The answer is a distribution per number, the
//   Student's t of paper Eq. 1, described by a location and a variance.
// Input:  z = tf.Tensor2D [B, L].
// Output: { loc, variance }, each tf.Tensor2D [B, D]. variance =
//         softplus(...) limited to [1e-6, 1e10], as in the reference code;
//         softplus(v) = log(1 + e^v) is a smooth way to make a number positive.
// Cost:   O(B x (2 x 32 + 32 x 32 x 2 + 32 x 64 + 64 x 128 + 128 x D x 2)) multiply-adds.
export function decode(model, z) {
  const h = hidden(model.decoder, z);
  return {
    loc: linear(model.xLoc, h),
    variance: tf.clipByValue(tf.softplus(linear(model.xVar, h)), MIN_VARIANCE, MAX_VARIANCE),
  };
}

// logGamma(x)
// What it is for: log of the gamma function, which the Student-t density
//   needs and TensorFlow.js 4.22 does not provide (there is no tf.lgamma, and
//   so no gradient for one either). Built from tf.log and arithmetic only, so
//   TensorFlow.js can differentiate it, which matters because the degrees of
//   freedom it is applied to are learned.
// Method: Stirling's series is accurate for large arguments, so shift the
//   argument up by 6 with the recurrence Gamma(x + 1) = x Gamma(x):
//       log Gamma(x) = log Gamma(x + 6) - log( x (x+1) (x+2) (x+3) (x+4) (x+5) )
//       log Gamma(y) ~ (y - 1/2) log y - y + log(2 pi)/2 + 1/(12 y) - 1/(360 y^3) + 1/(1260 y^5)
//   (Abramowitz & Stegun 6.1.15 and 6.1.41). For x >= 0.05, the smallest
//   argument used here, y >= 6.05 and the first omitted term is below 2e-9.
// Input:  x = tensor of positive numbers.
// Output: tensor of the same shape.
// Cost:   about 25 elementwise operations on a tensor the size of x (here D numbers).
function logGamma(x) {
  let product = x;                                 // x (x+1) ... (x+5)
  for (let shift = 1; shift < 6; shift++) product = tf.mul(product, tf.add(x, shift));
  const y = tf.add(x, 6);
  const inverse = tf.div(1, y);                    // 1 / y
  const inverse2 = tf.square(inverse);             // 1 / y^2
  // 1/(12y) - 1/(360y^3) + 1/(1260y^5), in Horner form.
  const tail = tf.mul(inverse, tf.add(1 / 12, tf.mul(inverse2, tf.add(-1 / 360, tf.mul(inverse2, 1 / 1260)))));
  const stirling = tf.add(tf.sub(tf.mul(tf.sub(y, 0.5), tf.log(y)), y), tf.add(0.5 * Math.log(2 * Math.PI), tail));
  return tf.sub(stirling, tf.log(product));
}

// studentLogLikelihood(x, loc, variance, dof)
// What it is for: how well does the decoder's answer explain the cell's real
//   numbers? One log-probability per cell, the log of paper Eq. 1. A
//   Student's t has heavier tails than a normal distribution, so a few
//   numbers the decoder gets badly wrong (outliers, dropouts) cost less than
//   they would under a normal, and do not dominate the training.
// Formula, per input dimension d, then summed over d:
//   log p = log Gamma((nu + 1) / 2) - log Gamma(nu / 2) - log(pi nu) / 2 - log(sigma^2) / 2
//           - ((nu + 1) / 2) log(1 + (x - mu)^2 / (nu sigma^2))
// Input:  x, loc, variance = tf.Tensor2D [B, D]; dof = tf.Tensor1D [D]
//         (already limited to [0.1, 10]).
// Output: tf.Tensor1D [B]: log p(x_n | z_n) for each cell.
// Cost:   O(B D).
export function studentLogLikelihood(x, loc, variance, dof) {
  const halfDofPlus = tf.mul(tf.add(dof, 1), 0.5);                         // (nu + 1) / 2
  // The part that depends only on nu: one number per dimension.
  const constant = tf.sub(tf.sub(logGamma(halfDofPlus), logGamma(tf.mul(dof, 0.5))), tf.mul(tf.add(tf.log(dof), LOG_PI), 0.5));
  const scaled = tf.div(tf.square(tf.sub(x, loc)), tf.mul(variance, dof)); // (x - mu)^2 / (nu sigma^2)
  const perDimension = tf.sub(tf.sub(constant, tf.mul(tf.log(variance), 0.5)), tf.mul(halfDofPlus, tf.log1p(scaled)));
  return tf.sum(perDimension, 1);
}

// elbo(model, x, noise)
// What it is for: the variational autoencoder's own objective, the "evidence
//   lower bound", for each cell of a minibatch: how well the cell is
//   reconstructed, minus a penalty for 2D positions that stray from a
//   standard normal cloud.
// Formulas (paper Eq. 4 with L = 1 sample):
//   z_n     = zMean_n + sqrt(zVar_n) x noise_n         the "reparameterization trick": the
//             randomness is an input, so the gradient can flow through zMean and zVar
//   ELBO_n  = log p(x_n | z_n) - KL[ q(z_n | x_n) || N(0, I) ]
//   KL      = (1/2) sum over the L latent dimensions of (zMean^2 + zVar - log zVar - 1)
//             (the closed form for two normal distributions; Kingma & Welling 2014, Appendix B)
// Input:  x     = tf.Tensor2D [B, D], the minibatch.
//         noise = tf.Tensor2D [B, L] of standard normal numbers.
// Output: { elbo, logLikelihood, kl } = tf.Tensor1D [B] each, one value per
//         cell, and { zMean, zLogVar } = tf.Tensor2D [B, L], the encoder's
//         outputs (the t-SNE term and embedAll use zMean).
//         Call inside tf.tidy: this creates many intermediate tensors.
// Cost:   one pass through both networks, O(B x 31,000) multiply-adds.
export function elbo(model, x, noise) {
  const { zMean, zLogVar } = encode(model, x);
  const zVar = tf.exp(zLogVar);
  const z = tf.add(zMean, tf.mul(tf.sqrt(zVar), noise));          // a sample from q(z | x)
  const { loc, variance } = decode(model, z);
  const dof = tf.clipByValue(model.dof, MIN_DOF, MAX_DOF);
  const logLikelihood = studentLogLikelihood(x, loc, variance, dof);
  const kl = tf.mul(tf.sum(tf.sub(tf.sub(tf.add(tf.square(zMean), zVar), zLogVar), 1), 1), 0.5);
  return { elbo: tf.sub(logLikelihood, kl), logLikelihood, kl, zMean, zLogVar };
}

// klWeight(iteration, inputDim)
// What it is for: how much the KL part of the ELBO counts at a given training
//   step. The reference code (model.py) multiplies the KL term by
//       max(0.1, D / iteration),     iteration = 1, 2, 3, ...
//   so it is far above 1 for the first steps, passes 1 at step D, and settles
//   at 0.1 from step 10 D on. The paper's Eq. 4 has no such factor, but it is
//   what keeps the latent alive: the KL term rewards every cell for sitting
//   at the origin, and at full weight that reward beats what two numbers can
//   add to the reconstruction, so the encoder learns to output (0, 0) for
//   everyone ("posterior collapse"). A weight below 1 is the usual remedy
//   (the beta-VAE of Higgins et al. 2017).
// Input:  iteration = 1-based count of training steps so far; inputDim = D.
// Output: the weight, a number >= 0.1.
export function klWeight(iteration, inputDim) {
  return Math.max(0.1, inputDim / iteration);
}

// trainStep(model, batch, options)
// What it is for: one step of training on one minibatch: compute the
//   objective, let TensorFlow.js differentiate it with respect to every
//   weight, and let Adam nudge the weights downhill.
// Objective, minimized (paper Eq. 8, divided by the minibatch size B so the
//   learning rate does not depend on B):
//   loss = -(1/B) sum_n [ log p(x_n | z_n) - klWeight x KL_n ]
//          +  tsneWeight x KL(P || Q)  +  l2 x sum over weight matrices of |W|^2 / 2
//   - The first term is the autoencoder: the ELBO of Eq. 4, with its KL part
//     weighted (see klWeight above; 1 gives the ELBO exactly as printed).
//   - The second is the t-SNE term on the encoder's means (tsneLossOnBatch).
//     The symmetrized KL is already an average over cells (P sums to 1 over
//     the whole minibatch), which is why it is not divided by B again.
//   - The third is the L2 penalty; |W|^2 / 2 is TensorFlow's l2_loss, which
//     the reference code uses.
// Input:  batch = { x: Float32Array(B * D), the cells, row-major;
//                   noise: Float32Array(B * L), standard normal numbers (L = model.latentDim);
//                   P: Float32Array(B * B) from batchP, or null }
//         options = { tsneWeight, l2, klWeight }. With tsneWeight 0 or P
//         null the t-SNE term is skipped entirely (tsneLossOnBatch is not called).
// Output: { loss, elbo, tsne } as plain numbers: the objective, the mean
//         ELBO per cell (the real one, KL at full weight, whatever klWeight
//         is, so the readout means the same thing all run long), and the
//         t-SNE KL (null when skipped).
// Memory: every tensor made here is released before returning (tf.tidy for
//         the intermediates, explicit dispose for the three inputs and the
//         three results), so tf.memory().numTensors is the same before and
//         after. test/scvis.test.js checks that over 50 steps.
// Cost:   a forward and a backward pass: about 100 ms for B = 512 on the CPU
//         backend, plus O(B^2) for the t-SNE term.
export function trainStep(model, batch, { tsneWeight = DEFAULTS.tsneWeight, l2 = DEFAULTS.l2, klWeight = 1 } = {}) {
  const L = model.latentDim ?? LATENT_DIM;
  const B = batch.noise.length / L;
  const x = tf.tensor2d(batch.x, [B, model.inputDim]);
  const noise = tf.tensor2d(batch.noise, [B, L]);
  const useTsne = tsneWeight > 0 && batch.P !== null && batch.P !== undefined;
  const P = useTsne ? tf.tensor2d(batch.P, [B, B]) : null;
  const kept = {};    // the two parts of the loss, saved from inside the tidy below

  let lossTensor = null;
  try {
    // minimize() runs the function inside its own tidy, records the
    // operations, computes the gradient of the returned scalar with respect
    // to model.variables, and applies one Adam update. `true` makes it
    // return the loss instead of disposing it.
    lossTensor = model.optimizer.minimize(() => {
      const parts = elbo(model, x, noise);
      const meanElbo = tf.mean(parts.elbo);
      // The autoencoder's part of the loss: -(log-likelihood - klWeight x KL), averaged over the cells.
      let loss = tf.neg(tf.mean(tf.sub(parts.logLikelihood, tf.mul(parts.kl, klWeight))));
      if (useTsne) {
        const tsne = tsneLossOnBatch(P, parts.zMean);
        loss = tf.add(loss, tf.mul(tsne, tsneWeight));
        kept.tsne = tf.keep(tf.clone(tsne));       // keep(): survive the tidy; dispose by hand below
      }
      if (l2 > 0) {
        let penalty = tf.scalar(0);
        for (const W of model.weights) penalty = tf.add(penalty, tf.sum(tf.square(W)));
        loss = tf.add(loss, tf.mul(penalty, l2 / 2));
      }
      kept.elbo = tf.keep(tf.clone(meanElbo));
      return loss;
    }, true, model.variables);

    return {
      loss: lossTensor.dataSync()[0],              // dataSync: copy the number out of the backend (off the GPU on WebGL)
      elbo: kept.elbo.dataSync()[0],
      tsne: kept.tsne ? kept.tsne.dataSync()[0] : null,
    };
  } finally {
    // Runs on success and on an exception alike: nothing is leaked.
    x.dispose();
    noise.dispose();
    if (P) P.dispose();
    if (lossTensor) lossTensor.dispose();
    if (kept.elbo) kept.elbo.dispose();
    if (kept.tsne) kept.tsne.dispose();
  }
}

// embedAll(model, X, batchSize)
// What it is for: the picture. Runs the encoder on every cell and returns the
//   means: each cell's most likely 2D position. No noise is added, so the
//   same model always draws the same picture. This is also how a new cell is
//   mapped after training: the encoder never needs to have seen it.
// Input:  X = Float32Array(N * D), row-major, scaled the same way as the
//             training data.
//         batchSize = cells per pass (1024): a limit on the size of the
//             intermediate tensors, not something the result depends on.
// Output: Float32Array(L * N) = [x0, y0, (z0), x1, ...], the frame layout
//         the renderer draws (L = model.latentDim).
// Cost:   time O(N x 17,000) multiply-adds; memory O(batchSize x 128) at a
//         time, all released (tf.tidy) before the next pass.
export function embedAll(model, X, batchSize = 1024) {
  const N = X.length / model.inputDim;
  const L = model.latentDim ?? LATENT_DIM;
  const positions = new Float32Array(L * N);
  for (let from = 0; from < N; from += batchSize) {
    const to = Math.min(N, from + batchSize);
    const means = tf.tidy(() => {
      // subarray: a view of the rows from..to, no copy on the JavaScript side.
      const x = tf.tensor2d(X.subarray(from * model.inputDim, to * model.inputDim), [to - from, model.inputDim]);
      return encode(model, x).zMean;
    });
    positions.set(means.dataSync(), L * from);
    means.dispose();
  }
  return positions;
}


/**********************************************
 *     4. Data handling around the model      *
 **********************************************/

// scaleInput(values)
// What it is for: the reference code's one preprocessing step (run.py):
//   divide the whole matrix by its largest absolute value, so every input is
//   between -1 and 1. Networks train poorly on inputs in the tens, which is
//   what principal-component scores are. One global factor, not one per
//   column, so the columns keep their relative sizes (PC1 stays the widest).
// Input:  values = Float32Array(N * D).
// Output: { scaled: Float32Array(N * D), a new array; scale: the divisor }.
//         New cells must be divided by the same `scale` before embedAll.
// Cost:   O(N D) time and memory.
export function scaleInput(values) {
  let scale = 0;
  for (let t = 0; t < values.length; t++) {
    const size = Math.abs(values[t]);
    if (size > scale) scale = size;
  }
  if (!(scale > 0)) throw new RangeError('the data is all zeros: there is nothing to learn from');
  const scaled = new Float32Array(values.length);
  for (let t = 0; t < values.length; t++) scaled[t] = values[t] / scale;
  return { scaled, scale };
}

// splitHoldOut(N, fraction, seed)
// What it is for: "Map new cells". Sets a random part of the cells aside
//   before training. The model never sees them; afterwards the encoder places
//   them, which shows that the picture is a function and not a lookup table.
// Method: a seeded Fisher-Yates shuffle of 0..N-1; the first
//   round(fraction x N) are held out, the rest train.
// Input:  N = number of cells; fraction = share to hold out, 0 <= fraction < 1;
//         seed = integer.
// Output: { train: Int32Array, held: Int32Array }, both sorted ascending,
//         together every index from 0 to N - 1 exactly once.
// Cost:   O(N) time and memory.
export function splitHoldOut(N, fraction, seed) {
  if (!(fraction >= 0 && fraction < 1)) throw new RangeError(`the held-out fraction must be from 0 to below 1, got ${fraction}`);
  const order = shuffled(N, mulberry32(seed));
  const heldCount = Math.round(fraction * N);
  return { held: order.slice(0, heldCount).sort(), train: order.slice(heldCount).sort() };
}

// shuffled(N, rng)
// The numbers 0 .. N - 1 in a random order (Fisher-Yates: walk down from the
// end, swapping each slot with a random earlier one). O(N).
export function shuffled(N, rng) {
  const order = new Int32Array(N);
  for (let i = 0; i < N; i++) order[i] = i;
  shuffleInPlace(order, rng);
  return order;
}

// The same shuffle on an existing array, so an epoch can reshuffle its index
// list without allocating a new one. O(length).
export function shuffleInPlace(order, rng) {
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const swap = order[i];
    order[i] = order[j];
    order[j] = swap;
  }
  return order;
}

// isTsneLossWritten()
// What it is for: lets a caller find out, without training anything, whether
//   tsneLossOnBatch is still the stub. The worker asks once per run and turns
//   the t-SNE term off (with a note in the status panel) if it is.
// Output: true if the function returned a scalar for a 2-cell example; false
//   if it threw 'TODO: implement'. Any other failure is thrown on: a
//   half-written function should be heard about, not silently switched off.
// Cost:   a few tiny tensors, all released.
export function isTsneLossWritten() {
  try {
    tf.tidy(() => {
      const P = tf.tensor2d([0, 0.5, 0.5, 0], [2, 2]);
      const z = tf.tensor2d([0, 0, 1, 0], [2, 2]);
      const result = tsneLossOnBatch(P, z);
      if (!result || result.size !== 1) throw new Error('tsneLossOnBatch should return a scalar tensor.');
    });
    return true;
  } catch (err) {
    if (err.message === 'TODO: implement') return false;
    throw err;
  }
}
