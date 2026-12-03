// Shared by the worker tests in test/anySize.*.test.js: a stand-in for the
// two things a Web Worker's script expects (self.onmessage and
// self.postMessage), synthetic data of any size, and the options the page
// would start a run with.
//
// This file is in testing/ and not in test/ on purpose: `node --test` runs
// every .js file under a folder called test as a test file, and this is not one.
//
// How a test file uses it (one worker per test file: each test file is its
// own process, and a worker script installs itself on the one global `self`):
//
//   const worker = installWorkerHarness();
//   await import('../src/umapWorker.js');
//   worker.send({ type: 'data', n, d, values });
//   worker.send({ type: 'start', runId: 1, ...options });
//   const messages = await worker.runToEnd(1);
//   worker.close();     // in after()

import { choiceValue } from '../src/algorithms.js';
import { mulberry32, randn } from '../src/tsne.js';
import { sliderLimit, limitSettings } from '../src/limits.js';

// installWorkerHarness()
// What it is for: installs globalThis.self for a worker script to attach
//   to, and collects everything the worker posts.
// Output: { send(message), readUntil(match), runToEnd(runId), timeOf(message), inbox, close() }
//   send      delivers a message to the worker (calls self.onmessage).
//   readUntil reads the posted messages in order until one matches, and
//             returns all that were read.
//   runToEnd  reads until the run with that id ends: 'done', 'stopped' or an
//             'error' message (which is returned, not thrown).
//   timeOf    when a message arrived (performance.now()), for timings.
//   close     closes the message ports src/runControl.js keeps open, which
//             would otherwise keep the Node process alive.
export function installWorkerHarness() {
  const channels = [];
  const NodeMessageChannel = globalThis.MessageChannel;
  globalThis.MessageChannel = class extends NodeMessageChannel {
    constructor() { super(); channels.push(this); }
  };

  const inbox = [];
  const arrived = new WeakMap();   // message -> when it was posted
  let cursor = 0;             // the first message not read yet
  let notify = null;
  Object.defineProperty(globalThis, 'self', {
    configurable: true,
    writable: true,
    value: {
      onmessage: null,
      postMessage(message) {
        inbox.push(message);
        arrived.set(message, performance.now());
        if (notify) { const wake = notify; notify = null; wake(); }
      },
    },
  });

  const send = (message) => globalThis.self.onmessage({ data: message });
  async function readUntil(match) {
    const seen = [];
    for (;;) {
      while (cursor < inbox.length) {
        const message = inbox[cursor++];
        seen.push(message);
        if (match(message)) return seen;
      }
      await new Promise((resolve) => { notify = resolve; });
    }
  }
  const runToEnd = (runId) => readUntil((message) => message.runId === runId
    && (message.type === 'error' || (message.type === 'status' && (message.phase === 'done' || message.phase === 'stopped'))));
  function close() {
    send({ type: 'stop' });
    for (const { port1, port2 } of channels) { port1.close(); port2.close(); }
    globalThis.MessageChannel = NodeMessageChannel;
  }
  return { send, readUntil, runToEnd, timeOf: (message) => arrived.get(message), inbox, close };
}

// phaseSeconds(messages, timeOf, startedAt)
// What it is for: how long each phase of a run took, from the times its
//   status messages arrived.
// Output: "neighbors 9.81 s, optimizing 5.02 s, scoring 14.30 s".
export function phaseSeconds(messages, timeOf) {
  const marks = [];
  for (const message of messages) {
    if (message.type !== 'status') continue;
    if (marks.length === 0 || marks[marks.length - 1].phase !== message.phase) marks.push({ phase: message.phase, at: timeOf(message) });
  }
  return marks.slice(0, -1).map((mark, i) => `${mark.phase} ${((marks[i + 1].at - mark.at) / 1000).toFixed(2)} s`).join(', ');
}

// blobs(n, d, groups, seed)
// What it is for: n points in d dimensions in well-separated groups: group g
//   is centered 8 units out along axis g (mod d), with unit noise.
// Output: { values: Float32Array(n * d) row after row, labels: Int32Array(n) }.
export function blobs(n, d, groups = 3, seed = 1) {
  const rng = mulberry32(seed);
  const values = new Float32Array(n * d);
  const labels = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    labels[i] = i % groups;
    for (let j = 0; j < d; j++) values[i * d + j] = (j === labels[i] % d ? 8 : 0) + randn(rng);
  }
  return { values, labels };
}

// sparseCounts(n, genes, labels, seed)
// What it is for: a count matrix in the layout of data/counts2000.bin (CSR,
//   cells as rows) for n cells, where each group of cells has its own block
//   of more active genes, and the library sizes that go with it.
// Output: { counts: { nRows, nCols, nnz, indptr, indices, data },
//           genes: { genes, librarySize, hvgRank } }.
export function sparseCounts(n, genes, labels, seed = 2) {
  const rng = mulberry32(seed);
  const indptr = new Uint32Array(n + 1);
  const indices = [], data = [];
  const librarySize = new Array(n);
  const groups = 1 + Math.max(...labels);
  for (let i = 0; i < n; i++) {
    let total = 0;
    for (let j = 0; j < genes; j++) {
      const active = j % groups === labels[i];             // this cell's group expresses every `groups`-th gene strongly
      if (rng() >= (active ? 0.6 : 0.12)) continue;
      const count = 1 + Math.floor(rng() * (active ? 12 : 3));
      indices.push(j);
      data.push(count);
      total += count;
    }
    if (total === 0) { indices.push(0); data.push(1); total = 1; }   // every cell needs a positive library size
    indptr[i + 1] = indices.length;
    librarySize[i] = total * 4;                             // as if the other genes of the genome held three times as much
  }
  return {
    counts: { nRows: n, nCols: genes, nnz: indices.length, indptr, indices: Uint16Array.from(indices), data: Uint16Array.from(data) },
    genes: { genes: Array.from({ length: genes }, (_, j) => `G${j}`), librarySize, hvgRank: Array.from({ length: genes }, (_, j) => j) },
  };
}

// defaultOptions(entry, shape)
// What it is for: the options of the 'start' message src/main.js would send
//   for a registry entry when the visitor touches nothing, on data of this
//   shape: the entry's settings cut down by its `limits`, and every control
//   at its default, a slider's default cut down by its `limit`.
// Input:  entry = a registry entry (src/algorithms.js);
//         shape = { n, d, genes, nnz } (datasetShape in src/limits.js).
// Output: the options, without runId.
export function defaultOptions(entry, shape) {
  const options = limitSettings(entry, shape);
  for (const slider of entry.sliders) {
    if (slider.auto) continue;                              // "Auto" is ticked: the option is left out
    options[slider.id] = Math.min(slider.default, sliderLimit(slider, shape).max);
  }
  for (const choice of entry.choices || []) options[choice.id] = choiceValue(choice, choice.default);
  for (const toggle of entry.toggles || []) options[toggle.id] = toggle.default;
  return options;
}

// What a list of worker messages holds, by type.
export function summarize(messages) {
  const of = (type) => messages.filter((message) => message.type === type);
  const statuses = of('status');
  return {
    phases: statuses.map((message) => message.phase).filter((phase, at, all) => phase !== all[at - 1]),
    notes: statuses.map((message) => message.note).filter(Boolean),
    frames: of('frame'),
    metrics: of('metrics')[0] || null,
    preservation: of('preservation')[0] || null,
    error: of('error')[0] || null,
    last: messages[messages.length - 1],
  };
}
