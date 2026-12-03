// What a dataset's size allows: how far a slider may go, how large a fixed
// setting may be, how many neighbors the scores can use, and whether a tab's
// run fits in memory.
//
// The registry (src/algorithms.js) says, per tab, which controls depend on
// the data and how; this file turns that into numbers for one dataset, and
// src/main.js applies them. With the built-in PBMC3k data (2,638 cells, 50
// columns) nothing is clamped and every run fits, so nothing changes there.
//
// Pure functions, no DOM: tested in Node (test/limits.test.js).

// datasetShape(ds)
// What it is for: the few numbers about a Dataset (src/dataset.js) that the
//   limits depend on.
// Output: { n, d, genes, nnz }: cells, columns of the PCA matrix, columns of
//   the count matrix and its stored entries (0 and 0 without counts, or
//   while the built-in dataset's counts have not been fetched yet).
export function datasetShape(ds) {
  return { n: ds.n, d: ds.d, genes: ds.counts ? ds.counts.nCols : 0, nnz: ds.counts ? ds.counts.nnz : 0 };
}

// scoringK(n, most)
// What it is for: the neighborhood size of the two scores (trustworthiness
//   and neighbors kept; src/metrics.js). They use `most` = 10 neighbors, but
//   the trustworthiness formula is only defined for k below n / 2 (Venna &
//   Kaski 2001: its normalizing factor, 2 / (n k (2n - 3k - 1)), must be
//   positive), so a very small dataset uses fewer.
// Output: min(most, floor(n / 2) - 1). 10 for every dataset of 22 cells or
//   more. Can be 0 or negative for n < 4: then nothing can be scored.
export function scoringK(n, most = 10) {
  return Math.min(most, Math.floor(n / 2) - 1);
}

// sliderLimit(slider, shape)
// What it is for: how far a slider may go for this data. A registry slider
//   can carry `limit`: a function of the data's shape that returns the
//   largest value the algorithm accepts (t-SNE's perplexity must stay below
//   a third of the number of cells, for example).
// Input:  slider = a registry slider: { min, max, step, limit? };
//         shape  = datasetShape(dataset).
// Output: { max, clamped, text }
//         max     = the largest value the slider may take: the smaller of
//                   its own max and its limit, moved down onto a step, and
//                   never below its min;
//         clamped = true if that is below the slider's own max;
//         text    = what to say under the slider when it is clamped:
//                   "max 9 for 30 cells"; '' otherwise.
// Cost:   O(1).
export function sliderLimit(slider, shape) {
  if (typeof slider.limit !== 'function') return { max: slider.max, clamped: false, text: '' };
  const allowed = Math.min(slider.max, slider.limit(shape));
  // Onto a step: min + a whole number of steps (the 1e-9 forgives rounding in the division).
  const steps = Math.max(0, Math.floor((allowed - slider.min) / slider.step + 1e-9));
  const max = Number((slider.min + steps * slider.step).toFixed(10));
  const clamped = max < slider.max;
  return { max, clamped, text: clamped ? `max ${max.toLocaleString('en-US')} for ${shape.n.toLocaleString('en-US')} cells` : '' };
}

// limitSettings(entry, shape)
// What it is for: a tab's fixed settings, cut down to what this data allows.
//   A registry entry can carry `limits`: for a setting's name, a function of
//   the shape that returns the largest value it may have (scvis's minibatch
//   cannot be larger than the number of cells; ZIFA cannot use more genes
//   than the data has).
// Output: a copy of entry.settings with each limited setting replaced by the
//   smaller of its value and its limit.
// Cost:   O(settings).
export function limitSettings(entry, shape) {
  const settings = { ...entry.settings };
  for (const [name, limit] of Object.entries(entry.limits || {})) {
    settings[name] = Math.min(settings[name], limit(shape));
  }
  return settings;
}


/**********************************************
 *                  Memory                    *
 **********************************************/

const MB = 1024 * 1024;
const DOUBLE = 8;       // bytes of a float64

// How much memory one run may need. A browser tab that asks for much more
// than this gets slow or is killed, so the page refuses first and says why.
// A device that reports 4 GB of memory or less (navigator.deviceMemory) gets half.
export const MEMORY_BUDGET = { standard: 600 * MB, lowMemory: 300 * MB, lowMemoryGB: 4 };

// memoryBudget(deviceMemory)
// Input:  navigator.deviceMemory in GB, or undefined where the browser does
//         not report it (then the standard budget applies).
// Output: bytes.
export function memoryBudget(deviceMemory) {
  return typeof deviceMemory === 'number' && deviceMemory <= MEMORY_BUDGET.lowMemoryGB ? MEMORY_BUDGET.lowMemory : MEMORY_BUDGET.standard;
}

// estimateMemory(entry, shape, options)
// What it is for: a run's peak memory, from the sizes of its largest arrays.
// What is counted:
//   - the data as the worker holds it: n x d doubles;
//   - the larger of two things that are never alive together:
//       the algorithm's own working arrays, as its registry entry's
//       `memory(shape, options)` gives them, and
//       the scoring that follows every run: two n x n tables of squared
//       distances (src/metrics.js).
//   Scoring is the larger one for every tab but t-SNE, whose two n x n
//   tables are the same size. So in practice the answer is about 16 n^2
//   bytes: 111 MB at 2,638 cells, 400 MB at 5,000.
//   - for a 3D picture (options.dims 3), what its per-cell arrays add over
//     a 2D one: the positions, and the arrays an optimizer keeps per
//     coordinate (update, gains, gradient), PICTURE_ARRAYS doubles per
//     coordinate per cell. They are 1.5 times as large in 3D: n x 4 doubles
//     more. A 2D estimate is unchanged.
// It is an estimate: small arrays and the engine's overhead are left out.
// Input:  entry = a registry entry; shape = datasetShape(dataset);
//         options = the options the run would be started with (dims: 2 or
//         3, the View choice; 2 if left out).
// Output: { bytes, what }: the total, and a few words for the largest part.
// Cost:   O(1).
const PICTURE_ARRAYS = 4;   // positions, update, gains, gradient: one double per coordinate per cell each
export function estimateMemory(entry, shape, options = {}) {
  const { n, d } = shape;
  const own = typeof entry.memory === 'function' ? entry.memory(shape, options) : { bytes: 0, what: '' };
  const scoring = { bytes: 2 * n * n * DOUBLE, what: `the two ${n.toLocaleString('en-US')} x ${n.toLocaleString('en-US')} tables of distances that score the picture` };
  const largest = own.bytes > scoring.bytes ? own : scoring;
  const extraDims = Math.max(0, (options.dims ?? 2) - 2);
  return { bytes: n * d * DOUBLE + largest.bytes + extraDims * PICTURE_ARRAYS * n * DOUBLE, what: largest.what };
}

// fitsAlongside(bytes, busyBytes, budget)
// What it is for: on the Compare tab several runs go at once, and each holds
//   its large tables while it does. This says whether one more may start
//   now, so that together they stay inside the budget a single run is held
//   to; one that may not waits until a run ends and frees its share.
// Input:  bytes     = what the run that wants to start needs (estimateMemory);
//         busyBytes = the sum for the runs that are going, or paused
//                     part-way (a paused run keeps its tables);
//         budget    = memoryBudget().
// Output: true if it may start. With nothing else going the answer is
//         always true: whether a run fits by itself is memoryProblem's question.
// Cost:   O(1).
// For scale: a run needs about 16 n^2 bytes. On PBMC3k (2,638 cells) that
//   is 111 MB, so all four fit in 600 MB at once; at the 5,000 cells an
//   upload may keep it is 400 MB, and they take turns.
export function fitsAlongside(bytes, busyBytes, budget) {
  return busyBytes === 0 || busyBytes + bytes <= budget;
}

// largestFit(budget)
// What it is for: the most cells whose runs fit in a memory budget, rounded
//   down to a hundred. Nearly all of a run's need is the 16 n^2 bytes of two
//   n x n tables, so this is sqrt(budget / 16).
// Output: 6,200 for the standard 600 MB; 4,400 for 300 MB.
export function largestFit(budget) {
  return Math.floor(Math.sqrt(budget / (2 * DOUBLE)) / 100) * 100;
}

// memoryProblem(entry, shape, options, budget)
// What it is for: the message the page shows INSTEAD of starting a run that
//   would not fit, or null if it fits.
// Output: null, or for example
//   "t-SNE on 9,000 cells would need about 1,236 MB (mostly two tables of
//    9,000 x 9,000 numbers), more than the 600 MB this page allows itself.
//    Load the data again with a lower limit on the number of cells: 6,200
//    or fewer would fit."
// Cost:   O(1).
export function memoryProblem(entry, shape, options, budget) {
  const { bytes, what } = estimateMemory(entry, shape, options);
  if (bytes <= budget) return null;
  const fits = largestFit(budget);
  const megabytes = (value) => `${Math.round(value / MB).toLocaleString('en-US')} MB`;
  return `${entry.label} on ${shape.n.toLocaleString('en-US')} cells would need about ${megabytes(bytes)} (mostly ${what}), more than the ${megabytes(budget)} this page allows itself${budget < MEMORY_BUDGET.standard ? ' on a device with this much memory' : ''}. Load the data again with a lower limit on the number of cells: ${fits.toLocaleString('en-US')} or fewer would fit.`;
}
