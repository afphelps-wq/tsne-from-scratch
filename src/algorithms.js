// The registry: one entry per tab, declared as data. src/main.js builds the
// tab bar, the controls, the status panel and the 'start' message from these
// entries and knows nothing about any particular algorithm.
//
// To add an algorithm: write its worker (same message protocol as
// src/worker.js, described at the top of that file) and add one entry here.
//
// Fields of an entry
//   id        the URL hash of the tab (index.html#t-sne) and the key of its
//             state in main.js. Lower-case letters, digits and hyphens only.
//   label     the text on the tab.
//   worker    path of the worker script, relative to index.html. It is loaded
//             as a module worker the first time the tab is opened.
//   needs     the data sets the worker is sent, by their names in src/data.js.
//             They are downloaded the first time the tab is opened, not before.
//             'pca50' arrives in the worker's 'data' message as { n, d, values };
//             any other name arrives as a property of that name. The names
//             are those of the built-in files; for any other dataset they
//             stand for the same parts of it (dataMessage in src/dataset.js).
//   requires  (optional) what a dataset must have for this tab to run on it:
//             a list of the names in REQUIREMENTS below. A tab whose
//             requirement the current dataset does not meet stays in the tab
//             bar, but cannot be opened, and the page says why.
//   intro     one plain-language sentence or two, shown above the plot.
//   introAny  (optional) the same, worded for any data. `intro` may speak of
//             blood cells and of 50 numbers per cell, which is true of the
//             built-in data only; with uploaded data the page shows this
//             instead (or `intro`, if an entry has none because its intro
//             says nothing about the data).
//   sliders   one line per slider. `id` is also the name of the option sent to
//             the worker. A slider marked `auto: true` gets an "Auto" checkbox;
//             while it is ticked the option is left out, so the algorithm picks
//             the value itself. `hints` (optional) is the line of text under
//             the slider, chosen by its value: the last entry whose `from` the
//             value has reached.
//   choices   (optional) one entry per either/or choice, drawn as a row of
//             buttons with one pressed in. `id` is the option's name; `default`
//             is the value of the option that starts selected.
//   toggles   (optional) one entry per on/off option, drawn as a checkbox.
//             `id` is the option's name (sent as true or false), `default`
//             whether it starts ticked, `hint` (optional) a line under it.
//   settings  fixed options sent with every 'start', before the sliders',
//             choices' and toggles' values (so a control of the same name
//             would win).
//   phases    the text shown for each phase the worker reports while a run is
//             going, in the order they happen. The pause button is enabled
//             during these. The phases every worker shares ('paused', 'done',
//             'stopped') are in SHARED_PHASES below.
//   readouts  the numbers in the status panel, left to right. Each one shows
//             a field of a worker message:
//               from    'frame' or 'metrics': which message type carries it
//               field   the property of that message to show
//               digits  decimal places (leave out for a whole number)
//               outOf   (optional) the name of a setting or option; the
//                       readout then reads "12 / 1000"
//               withK   (optional) true to append " (k = 10)" from the
//                       message's k
//             A message whose field is null or missing leaves the readout
//             as it is.
//   chart     (optional) a line chart of one 'frame' field against iteration,
//             drawn under the readouts by src/klChart.js:
//               field     the frame property to plot
//               every     the worker computes a new value every this many
//                         iterations, and repeats the last one in between, so
//                         only these frames (and the last) add a point
//               length    the name of the setting that is the right end of
//                         the X axis
//               marker    optional { iter, label }: a dashed vertical line
//               label     text read by screen readers for the chart
//   ringLabel (optional) what a cell drawn as a ring means, for the legend.
//             A worker can restyle cells with a 'styles' message (one
//             renderer STYLE per cell: dot, ring or hidden).

// The text for the phases every worker can report, whatever the algorithm.
export const SHARED_PHASES = {
  paused: 'Paused',
  done: 'Done',
  stopped: 'Stopped',
};

export const ALGORITHMS = [
  {
    id: 't-sne',
    label: 't-SNE',
    worker: 'src/worker.js',
    needs: ['pca50'],
    intro: 'Each dot is one blood cell, described by 50 numbers. t-SNE moves the dots around in 2D until cells with similar numbers sit close together.',
    introAny: 'Each dot is one cell of your data, described by up to 50 numbers. t-SNE moves the dots around in 2D until cells with similar numbers sit close together.',
    sliders: [
      { id: 'perplexity', label: 'Perplexity', min: 5, max: 50, step: 1, default: 30 },
      { id: 'learningRate', label: 'Learning rate', min: 10, max: 500, step: 5, default: 55, auto: true },
      {
        id: 'lateExaggeration', label: 'Cluster tightness (exaggeration)', min: 1, max: 30, step: 0.5, default: 1,
        // The texts name three values worth knowing: 1, 4 and 30. Only 1
        // itself is standard t-SNE, so the second text takes over at the next
        // step up, and the third from 11, which is where a value becomes
        // nearer to 30 than to 4 (as a ratio). With this slider above 1, the
        // KL readout and chart go up after iteration 250. That is expected:
        // see lateStepOptions in worker.js.
        hints: [
          { from: 1, text: '1 = standard t-SNE' },
          { from: 1.5, text: 'about 4 = UMAP-like' },
          { from: 11, text: '30+ = very tight clusters' },
        ],
      },
    ],
    choices: [
      {
        id: 'init',
        label: 'Start from',
        default: 'random',
        options: [
          { value: 'random', label: 'Random' },
          { value: 'pca', label: 'PCA' },
        ],
      },
    ],
    settings: { iterations: 1000, seed: 42 },
    phases: {
      neighbors: 'Computing neighbors...',
      initial: 'Starting layout (PCA)',
      optimizing: 'Optimizing the layout...',
      scoring: 'Scoring the result...',
    },
    readouts: [
      { id: 'iteration', label: 'Iteration', from: 'frame', field: 'iter', outOf: 'iterations' },
      { id: 'kl', label: 'KL divergence', from: 'frame', field: 'kl', digits: 3 },
      { id: 'trust', label: 'Trustworthiness', from: 'metrics', field: 'trustworthiness', digits: 3, withK: true },
    ],
    chart: {
      field: 'kl',
      every: 25,                  // KL_EVERY in worker.js: must match
      length: 'iterations',
      // The iteration at which step() in tsne.js drops exaggeration from 12
      // to 1. It is step()'s exaggerationIters default, so it must match tsne.js.
      marker: { iter: 250, label: 'early exaggeration ends' },
      label: 'Line chart of KL divergence at each iteration of the current run',
    },
  },
  {
    id: 'umap',
    label: 'UMAP',
    worker: 'src/umapWorker.js',
    needs: ['pca50'],
    intro: 'Where t-SNE compares every cell with every other cell, UMAP first joins each cell to its nearest neighbors and then lays out that graph: joined cells pull together, and a few randomly picked cells push each other apart.',
    sliders: [
      // The option names are umap-learn's n_neighbors and min_dist in this
      // repo's camelCase; the labels keep umap-learn's spelling so they can
      // be looked up.
      { id: 'nNeighbors', label: 'Neighbors (n_neighbors)', min: 5, max: 50, step: 1, default: 15 },
      { id: 'minDist', label: 'Minimum distance (min_dist)', min: 0, max: 0.99, step: 0.01, default: 0.1 },
    ],
    // The other defaults of umap-learn, fixed. nEpochs = 500 is its choice
    // for data sets of up to 10,000 points.
    settings: { nEpochs: 500, seed: 42, spread: 1, negativeSampleRate: 5, learningRate: 1 },
    phases: {
      neighbors: 'Computing neighbors...',
      graph: 'Building the neighbor graph...',
      init: 'Finding a starting layout...',
      optimizing: 'Optimizing the layout...',
      scoring: 'Scoring the result...',
    },
    readouts: [
      { id: 'epoch', label: 'Epoch', from: 'frame', field: 'iter', outOf: 'nEpochs' },
      { id: 'trust', label: 'Trustworthiness', from: 'metrics', field: 'trustworthiness', digits: 3, withK: true },
    ],
  },
  {
    id: 'scvis',
    label: 'scvis',
    worker: 'src/scvisWorker.js',
    needs: ['pca50'],
    intro: 'scvis trains a small neural network to squeeze each cell\'s 50 numbers into 2 and expand them back again, with t-SNE\'s cost added so that neighbors stay together. The picture is then a function, not a list of positions, so cells the network has never seen can be placed afterwards.',
    introAny: 'scvis trains a small neural network to squeeze each cell\'s numbers into 2 and expand them back again, with t-SNE\'s cost added so that neighbors stay together. The picture is then a function, not a list of positions, so cells the network has never seen can be placed afterwards.',
    sliders: [
      // The paper trains for 500 epochs; one epoch here is 5 steps of 512 cells.
      { id: 'epochs', label: 'Training epochs', min: 10, max: 500, step: 10, default: 150 },
      {
        id: 'tsneWeight', label: 't-SNE weight', min: 0, max: 100, step: 5, default: 50,
        hints: [
          { from: 0, text: '0 = no t-SNE term: a plain autoencoder' },
          { from: 5, text: '50 = the paper\'s choice: the number of input dimensions' },
        ],
      },
      { id: 'perplexity', label: 'Perplexity', min: 5, max: 50, step: 1, default: 10 },
    ],
    toggles: [
      {
        id: 'holdOut',
        label: 'Map new cells',
        default: false,
        hint: 'Sets a random 10% of the cells aside. They are not trained on; when training ends the network places them, drawn as rings.',
      },
    ],
    // The paper's minibatch size, learning rate and L2 penalty. backend is
    // the TensorFlow.js backend to ask for; the worker falls back to 'cpu'.
    settings: { seed: 42, batchSize: 512, learningRate: 0.01, l2: 0.001, backend: 'webgl' },
    phases: {
      building: 'Loading TensorFlow.js and building the model...',
      training: 'Training the networks...',
      scoring: 'Scoring the result...',
    },
    readouts: [
      { id: 'epoch', label: 'Epoch', from: 'frame', field: 'iter', outOf: 'epochs' },
      { id: 'elbo', label: 'ELBO', from: 'frame', field: 'elbo', digits: 1 },
      { id: 'tsne', label: 't-SNE term', from: 'frame', field: 'tsne', digits: 3 },
      { id: 'trust', label: 'Trustworthiness', from: 'metrics', field: 'trustworthiness', digits: 3, withK: true },
    ],
    ringLabel: 'Held out of training, placed by the network afterwards',
  },
  {
    id: 'zifa',
    label: 'ZIFA',
    worker: 'src/zifaWorker.js',
    // The raw counts and the library sizes to normalize them with; pca50 only
    // to score the result against the same data as the other tabs.
    needs: ['counts2000', 'genes2000', 'pca50'],
    requires: ['counts'],
    intro: 'Most measurements in single-cell data are zero, and many of those zeros are molecules that were missed, not genes that were off. ZIFA is a linear model, like PCA, that allows for this: it works from the raw counts of 500 genes and treats each zero as a possible dropout, the more likely the less the gene is expressed.',
    introAny: 'Most measurements in single-cell data are zero, and many of those zeros are molecules that were missed, not genes that were off. ZIFA is a linear model, like PCA, that allows for this: it works from the raw counts of the most variable genes (up to 500) and treats each zero as a possible dropout, the more likely the less the gene is expressed.',
    sliders: [
      // The reference code stops after 100 iterations (20 in its block
      // version) or when the parameters settle; this one when the
      // log-likelihood does.
      { id: 'maxIter', label: 'EM iterations (at most)', min: 10, max: 300, step: 10, default: 100 },
    ],
    // genes: the first 500 columns of counts2000.bin, the 500 most variable
    // genes. k = 2 so that the latent space is the picture.
    settings: { genes: 500, k: 2, tol: 1e-6, seed: 42 },
    phases: {
      'loading counts': 'Loading the count matrix...',
      normalizing: 'Normalizing the counts...',
      initializing: 'Fitting a starting model...',
      EM: 'Running EM...',
      scoring: 'Scoring the result...',
    },
    readouts: [
      { id: 'iteration', label: 'Iteration', from: 'frame', field: 'iter', outOf: 'maxIter' },
      { id: 'logLikelihood', label: 'Log-likelihood', from: 'frame', field: 'logLikelihood', digits: 0 },
      { id: 'lambda', label: 'lambda', from: 'frame', field: 'lambda', digits: 4 },
      { id: 'trust', label: 'Trustworthiness', from: 'metrics', field: 'trustworthiness', digits: 3, withK: true },
    ],
  },
];

// What a tab may ask of a dataset in `requires`, and how the page finishes the
// sentence "<tab label> ..." when a dataset does not have it. Whether a
// dataset has each one is answered by capabilities() in src/dataset.js.
export const REQUIREMENTS = {
  counts: 'needs raw counts: upload a 10x folder or a counts CSV',
};

// unmetRequirement(entry, has)
// What it is for: says why a tab cannot run on a dataset, or that it can.
// Input:  entry = a registry entry; has = what the dataset can offer, as
//         capabilities(dataset) in src/dataset.js returns it: { counts: true }.
// Output: null if the tab can run; otherwise a sentence for the page, such as
//         "ZIFA needs raw counts: upload a 10x folder or a counts CSV."
// Cost:   O(number of requirements).
export function unmetRequirement(entry, has) {
  for (const name of entry.requires || []) {
    if (!has[name]) return `${entry.label} ${REQUIREMENTS[name]}.`;
  }
  return null;
}

// findAlgorithm(id)
// What it is for: looks up a tab's registry entry by the id in the URL hash.
// Input:  id = a string such as 't-sne'.
// Output: the entry, or undefined if there is no tab of that name.
// Cost:   O(number of tabs).
export function findAlgorithm(id) {
  return ALGORITHMS.find((entry) => entry.id === id);
}
