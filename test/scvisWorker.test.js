// Runs src/scvisWorker.js inside Node, the same way test/worker.test.js runs
// the t-SNE worker: self.onmessage and self.postMessage are stand-ins. Two
// more stand-ins are specific to this worker:
//   - globalThis.tf is the npm package. In the browser the worker imports
//     TensorFlow.js from the CDN, which Node cannot do.
//   - every run asks for backend 'cpu' (there is no WebGL in Node).

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { isTsneLossWritten, useTensorFlow, splitHoldOut } from '../src/scvis.js';
import { squaredDistances, toRows, trustworthiness, mulberry32, randn } from '../src/tsne.js';
import { scoreEmbedding } from '../src/metrics.js';

// Without the dev dependency there is nothing to test with: skip, and say why.
const tf = await import('@tensorflow/tfjs').catch(() => null);
const NEEDS_TF = tf ? {} : { skip: '@tensorflow/tfjs is not installed: run npm install' };
if (tf) {
  await tf.setBackend('cpu');
  await tf.ready();
  useTensorFlow(tf);
  globalThis.tf = tf;         // what the worker's tensorFlow() looks for before the CDN
}

// tsneLossOnBatch is a stub for the author to write (src/scvis.js). The
// worker trains without the t-SNE term while it is, so most tests here run
// either way; the ones that need the term are marked `todo`. Once the
// function is written and they pass, delete TODO from each of them.
const TODO = { ...NEEDS_TF, todo: 'tsneLossOnBatch is still a stub in src/scvis.js' };
const STUBBED = tf ? !isTsneLossWritten() : false;

// runControl.js keeps a MessageChannel open so it can yield between slices of
// work. In Node an open port keeps the process alive, so remember each one
// and close it when the tests are done.
const channels = [];
const NodeMessageChannel = globalThis.MessageChannel;
globalThis.MessageChannel = class extends NodeMessageChannel {
  constructor() { super(); channels.push(this); }
};
after(() => {
  send({ type: 'stop' });     // whatever a failed test left running
  for (const { port1, port2 } of channels) { port1.close(); port2.close(); }
  globalThis.MessageChannel = NodeMessageChannel;
});

// Every message the worker posts lands in inbox, in order.
const inbox = [];
let cursor = 0;       // first message the current test has not looked at yet
let notify = null;
Object.defineProperty(globalThis, 'self', {
  configurable: true,
  writable: true,
  value: {
    onmessage: null,
    postMessage(msg) {
      inbox.push(msg);
      if (notify) { const wake = notify; notify = null; wake(); }
    },
  },
});

await import('../src/scvisWorker.js');

const send = (msg) => self.onmessage({ data: msg });
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Read messages in order until one matches; returns every message read. An
// error message the test was not waiting for fails the test at once.
async function readUntil(match) {
  const seen = [];
  for (;;) {
    while (cursor < inbox.length) {
      const msg = inbox[cursor++];
      seen.push(msg);
      if (match(msg)) return seen;
      if (msg.type === 'error') throw new Error(`the worker reported: ${msg.message}`);
    }
    await new Promise((resolve) => { notify = resolve; });
  }
}
const isPhase = (phase) => (m) => m.type === 'status' && m.phase === phase;
const isFrameFrom = (iter) => (m) => m.type === 'frame' && m.iter >= iter;
const isError = (m) => m.type === 'error';

// 120 cells in 6-D, three well-separated groups, in the layout of pca50.bin.
const N = 120, D = 6;
const flat = new Float32Array(N * D);
{
  const rng = mulberry32(3);
  for (let i = 0; i < N; i++) {
    for (let k = 0; k < D; k++) flat[i * D + k] = (k < 2 ? 8 * (i % 3) : 0) + randn(rng);
  }
}
const X = Array.from({ length: N }, (_, i) => Float64Array.from(flat.subarray(i * D, (i + 1) * D)));
const sendData = () => send({ type: 'data', n: N, d: D, values: flat });

// Small and quick: minibatches of 40 cells (3 steps per epoch), 4 epochs.
const startMsg = (runId, overrides = {}) => ({
  type: 'start', runId, epochs: 4, batchSize: 40, perplexity: 5, tsneWeight: 6, seed: 7, backend: 'cpu', ...overrides,
});
const FOREVER = 1e9;   // an epoch count no test waits for


test('start before any data is an error, not a crash', { ...NEEDS_TF, timeout: 60000 }, async () => {
  cursor = inbox.length;
  send(startMsg(100));
  const seen = await readUntil(isError);
  assert.equal(seen.at(-1).runId, 100);
  assert.match(seen.at(-1).message, /No data/);
});

// This test has to come before any run that succeeds: once the worker has
// TensorFlow.js it keeps it.
test('if TensorFlow.js cannot be loaded, the run ends with a message that says so, and a later run can try again', { ...NEEDS_TF, timeout: 60000 }, async () => {
  cursor = inbox.length;
  sendData();
  delete globalThis.tf;                               // as in a browser: the worker must import it from the CDN,
  send(startMsg(200));                                // which Node cannot do, like a browser that is offline
  const seen = await readUntil(isError);
  globalThis.tf = tf;
  assert.equal(seen.at(-1).runId, 200);
  assert.match(seen.at(-1).message, /^Could not load TensorFlow\.js from cdn\.jsdelivr\.net, which the scvis tab needs/);
  assert.deepEqual(seen.filter((m) => m.type === 'status').map((m) => m.phase), ['building'], 'it failed while building, before any training');

  send(startMsg(201, { epochs: 1 }));                 // "Restart", with the library reachable again
  const retry = await readUntil(isPhase('done'));
  assert.equal(retry.findLast((m) => m.type === 'frame').iter, 1);
});

test('a full run reports every phase, one frame per epoch with its losses, and a score', { ...NEEDS_TF, timeout: 120000 }, async () => {
  cursor = inbox.length;
  const tensorsBefore = tf.memory().numTensors;
  sendData();
  send(startMsg(1));
  const seen = await readUntil(isPhase('done'));
  assert.ok(seen.every((m) => m.runId === 1));

  // Phases, in order, ignoring repeats of the same phase.
  const phases = seen.filter((m) => m.type === 'status').map((m) => m.phase);
  assert.deepEqual(phases.filter((p, i) => p !== phases[i - 1]), ['building', 'training', 'scoring', 'done']);

  // The status panel is told which backend is running, and whether the t-SNE term is on.
  const notes = seen.filter((m) => m.type === 'status' && m.note !== undefined).map((m) => m.note);
  assert.equal(notes.length, 1, 'one note per run, sent when training starts');
  assert.match(notes[0], /^TensorFlow\.js backend: cpu\./);
  assert.equal(notes[0].includes('t-SNE term off: tsneLossOnBatch not written yet'), STUBBED);

  // Progress climbs to 1 over the epochs.
  const progress = seen.filter(isPhase('training')).map((m) => m.progress);
  assert.deepEqual(progress, [0, 0.25, 0.5, 0.75, 1]);

  // Frame 0 is the untrained network; then one frame per epoch.
  const frames = seen.filter((m) => m.type === 'frame');
  assert.deepEqual(frames.map((f) => f.iter), [0, 1, 2, 3, 4]);
  for (const f of frames) {
    assert.ok(f.positions instanceof Float32Array);
    assert.equal(f.positions.length, 2 * N);
    assert.ok(f.positions.every(Number.isFinite));
    assert.equal(f.elbo === null, f.iter === 0, 'an ELBO for every trained epoch');
    if (f.iter > 0) assert.ok(Number.isFinite(f.elbo));
    // The t-SNE term: a number once tsneLossOnBatch is written, null while it is a stub.
    assert.equal(f.tsne === null, f.iter === 0 || STUBBED);
  }
  assert.notDeepEqual(frames.at(-1).positions, frames[0].positions, 'training moved the picture');
  assert.ok(!seen.some((m) => m.type === 'styles'), 'no styles without holdOut');

  // The score is the same function as every other tab's, on the last frame.
  const metrics = seen.filter((m) => m.type === 'metrics');
  assert.equal(metrics.length, 1);
  assert.equal(metrics[0].k, 10);
  assert.equal(metrics[0].trustworthiness,
    trustworthiness(squaredDistances(X), squaredDistances(toRows(Float64Array.from(frames.at(-1).positions))), 10));
  // ...and so is the per-cell neighbor preservation (src/metrics.js).
  const preservation = seen.filter((m) => m.type === 'preservation');
  assert.equal(preservation.length, 1);
  const expected = scoreEmbedding(X, Float64Array.from(frames.at(-1).positions));
  assert.deepEqual(preservation[0].values, new Float32Array(expected.preservation));
  assert.equal(preservation[0].mean, expected.meanPreservation);

  assert.equal(tf.memory().numTensors, tensorsBefore, 'the run released every tensor it made');
});

test('the same seed gives exactly the same run; another seed does not', { ...NEEDS_TF, timeout: 120000 }, async () => {
  const lastFrame = async (runId, overrides) => {
    cursor = inbox.length;
    send(startMsg(runId, overrides));
    return (await readUntil(isPhase('done'))).findLast((m) => m.type === 'frame');
  };
  const first = await lastFrame(10, {});
  const again = await lastFrame(11, {});
  const other = await lastFrame(12, { seed: 8 });
  assert.deepEqual(again.positions, first.positions);
  assert.equal(again.elbo, first.elbo);
  assert.notDeepEqual(other.positions, first.positions);
});

test('holdOut hides a seeded 10% during training, then shows them as rings', { ...NEEDS_TF, timeout: 120000 }, async () => {
  cursor = inbox.length;
  send(startMsg(20, { holdOut: true }));
  const seen = await readUntil(isPhase('done'));

  const styles = seen.filter((m) => m.type === 'styles');
  assert.equal(styles.length, 2);
  const [during, afterwards] = styles.map((m) => m.styles);
  assert.ok(during instanceof Uint8Array && during.length === N);

  const { held } = splitHoldOut(N, 0.1, 7);         // the same split the worker makes from the seed
  assert.equal(held.length, 12);
  for (let cell = 0; cell < N; cell++) {
    const isHeld = held.includes(cell);
    assert.equal(during[cell], isHeld ? 2 : 0, `cell ${cell} during training (2 = hidden)`);
    assert.equal(afterwards[cell], isHeld ? 1 : 0, `cell ${cell} afterwards (1 = ring)`);
  }

  // The order of events: hidden before the first frame, rings after the last.
  const order = seen.filter((m) => m.type === 'styles' || m.type === 'frame').map((m) => m.type);
  assert.equal(order[0], 'styles');
  assert.equal(order.at(-1), 'styles');
  assert.equal(order.filter((type) => type === 'frame').length, 5);

  // Every frame still carries a position for every cell, held out or not.
  assert.ok(seen.filter((m) => m.type === 'frame').every((f) => f.positions.length === 2 * N && f.positions.every(Number.isFinite)));

  // Held-out cells really were left out: with 108 training cells there are 2
  // full minibatches of 40 per epoch, not 3, so the run differs from one
  // without holdOut.
  cursor = inbox.length;
  send(startMsg(21));
  const plain = await readUntil(isPhase('done'));
  assert.notDeepEqual(plain.findLast((m) => m.type === 'frame').positions, seen.findLast((m) => m.type === 'frame').positions);
});

test('pause holds training in place, resume continues it, stop ends it', { ...NEEDS_TF, timeout: 120000 }, async () => {
  cursor = inbox.length;
  const tensorsBefore = tf.memory().numTensors;
  send(startMsg(30, { epochs: FOREVER }));
  await readUntil(isFrameFrom(2));

  send({ type: 'pause' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 30, phase: 'paused', progress: null });
  await sleep(100);                                 // a step in flight finishes; then nothing
  const whilePaused = inbox.length;
  await sleep(200);
  assert.equal(inbox.length, whilePaused, 'no frames while paused');

  const pausedAt = inbox.findLast((m) => m.type === 'frame').iter;
  cursor = inbox.length;
  send({ type: 'resume' });
  assert.equal(inbox.at(-1).phase, 'training', 'resume repeats the phase it paused in');
  const resumed = await readUntil(isFrameFrom(pausedAt + 2));
  assert.equal(resumed.find((m) => m.type === 'frame').iter, pausedAt + 1, 'continues from where it paused');

  send({ type: 'stop' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 30, phase: 'stopped', progress: null });
  await sleep(300);                                 // the step in flight notices and returns
  const whenStopped = inbox.length;
  await sleep(200);
  assert.equal(inbox.length, whenStopped, 'nothing after stop');
  assert.equal(tf.memory().numTensors, tensorsBefore, 'a stopped run releases its model too');
});

test('a new start replaces the run in progress', { ...NEEDS_TF, timeout: 120000 }, async () => {
  cursor = inbox.length;
  send(startMsg(40, { epochs: FOREVER }));
  await readUntil(isFrameFrom(1));
  cursor = inbox.length;
  send(startMsg(41));
  const seen = await readUntil(isPhase('done'));
  // Run 40 may still post the one frame it was in the middle of; after run
  // 41's first message it is silent.
  const firstOfNew = seen.findIndex((m) => m.runId === 41);
  assert.ok(seen.slice(firstOfNew).every((m) => m.runId === 41), 'run 40 goes quiet once run 41 starts');
  assert.equal(seen.findLast((m) => m.type === 'frame').iter, 4);
});

test('bad settings and bad data come back as error messages', { ...NEEDS_TF, timeout: 120000 }, async () => {
  cursor = inbox.length;
  const cases = [
    [{ epochs: 0 }, /epochs must be a positive integer, got 0/],
    [{ epochs: 2.5 }, /epochs must be a positive integer/],
    [{ tsneWeight: -1 }, /t-SNE weight must be a number that is not negative, got -1/],
    [{ perplexity: 1 }, /perplexity must be a number above 1/],
    [{ batchSize: 1 }, /minibatch size must be an integer of at least 2/],
    [{ learningRate: 0 }, /learning rate must be a positive number/],
    [{ l2: -0.1 }, /L2 penalty must be a number that is not negative/],
    [{ seed: 1.5 }, /seed must be an integer/],
    [{ holdOut: 'yes' }, /holdOut must be true or false, got "yes"/],
    [{ backend: 'wasm' }, /backend must be 'webgl' or 'cpu', got "wasm"/],
  ];
  let runId = 50;
  for (const [overrides, pattern] of cases) {
    send(startMsg(++runId, overrides));
    const seen = await readUntil(isError);
    assert.equal(seen.at(-1).runId, runId);
    assert.match(seen.at(-1).message, pattern);
  }

  send({ type: 'data', n: N + 1, d: D, values: flat });   // too few numbers for 121 rows
  send(startMsg(70));
  let seen = await readUntil(isError);
  assert.match(seen.at(-1).message, /expected 121 x 6 = 726 numbers, got 720/);

  // Good data again, and the worker is usable.
  sendData();
  send(startMsg(71, { epochs: 1 }));
  seen = await readUntil(isPhase('done'));
  assert.equal(seen.findLast((m) => m.type === 'frame').iter, 1);
});

test('a t-SNE weight of 0 trains a plain autoencoder and reports no t-SNE term', { ...NEEDS_TF, timeout: 120000 }, async () => {
  cursor = inbox.length;
  send(startMsg(80, { tsneWeight: 0, perplexity: 39 }));   // a perplexity too large for the minibatch does not matter when the term is off
  const seen = await readUntil(isPhase('done'));
  assert.ok(seen.filter((m) => m.type === 'frame').every((f) => f.tsne === null));
});


/**********************************************
 *     With the t-SNE term: need              *
 *     tsneLossOnBatch                        *
 **********************************************/

test('with tsneLossOnBatch written, frames carry the t-SNE term and the note no longer says it is off', { ...TODO, timeout: 120000 }, async () => {
  assert.equal(STUBBED, false, 'tsneLossOnBatch is still a stub');
  cursor = inbox.length;
  send(startMsg(90, { epochs: 6 }));
  const seen = await readUntil(isPhase('done'));
  const frames = seen.filter((m) => m.type === 'frame' && m.iter > 0);
  assert.ok(frames.every((f) => Number.isFinite(f.tsne) && f.tsne > 0));
  assert.ok(frames.at(-1).tsne < frames[0].tsne, 'training lowers the t-SNE term');
  const note = seen.find((m) => m.type === 'status' && m.note !== undefined).note;
  assert.ok(!note.includes('t-SNE term off'));
});

test('a perplexity too large for the minibatch is an error once the t-SNE term is on', { ...TODO, timeout: 120000 }, async () => {
  assert.equal(STUBBED, false, 'tsneLossOnBatch is still a stub');
  cursor = inbox.length;
  send(startMsg(91, { perplexity: 20 }));                 // the limit is 40 / 3 = 13.3
  const seen = await readUntil(isError);
  assert.match(seen.at(-1).message, /perplexity must be between 1 and a third of the minibatch \(13\.3\), got 20/);
});
