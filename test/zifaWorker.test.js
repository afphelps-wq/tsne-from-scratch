// Runs src/zifaWorker.js inside Node, the same way test/worker.test.js runs
// the t-SNE worker: self.onmessage and self.postMessage are stand-ins. The
// data is a small synthetic count matrix in the layouts the page sends
// (parseCsr's object for the counts, pca50's flat floats for the scoring).

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { normalizeCounts, runZIFA, updateLambda, dropoutProbability } from '../src/zifa.js';
import { squaredDistances, toRows, trustworthiness, mulberry32, randn } from '../src/tsne.js';
import { scoreEmbedding } from '../src/metrics.js';

// updateLambda and dropoutProbability were once stubs (functions that throw
// 'TODO: implement'). The worker still runs if either ever is again (it holds
// lambda fixed and says so), and the tests here pass either way; these two
// flags only choose which wording of the status notes to expect.
const stubbed = (call) => { try { call(); return false; } catch (err) { return err.message === 'TODO: implement'; } };
const LAMBDA_STUBBED = stubbed(() => updateLambda({ sumEx2Zero: 1 }, { values: Float64Array.from([1, 2]) }, 0.1));
const DROPOUT_STUBBED = stubbed(() => dropoutProbability(1, 0.1));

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

await import('../src/zifaWorker.js');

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

// 200 cells, 40 genes, three cell types. Gene j is "on" in type j % 3; a
// count is a Poisson draw, so low rates give plenty of zeros. The matrix is
// built directly in the CSR layout of counts2000.bin.
const N = 200, GENES = 40, D = 5;
const counts = (() => {
  const rng = mulberry32(11);
  const poisson = (rate) => { let k = 0, p = Math.exp(-rate), sum = p; const u = rng(); while (u > sum) { k += 1; p *= rate / k; sum += p; } return k; };
  const indptr = [0], indices = [], data = [];
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < GENES; j++) {
      const count = poisson(j % 3 === i % 3 ? 6 : 0.4);
      if (count > 0) { indices.push(j); data.push(count); }
    }
    indptr.push(indices.length);
  }
  return { nRows: N, nCols: GENES, nnz: indices.length, indptr: Uint32Array.from(indptr), indices: Uint16Array.from(indices), data: Uint16Array.from(data) };
})();
const librarySize = Array.from({ length: N }, (_, i) => {
  let total = 0;
  for (let at = counts.indptr[i]; at < counts.indptr[i + 1]; at++) total += counts.data[at];
  return total + 500;                       // the other genes of the cell, not in this matrix
});
// The "pca50" the result is scored against: the same three types in 5-D.
const flat = new Float32Array(N * D);
{
  const rng = mulberry32(12);
  for (let i = 0; i < N; i++) for (let k = 0; k < D; k++) flat[i * D + k] = (k === i % 3 ? 8 : 0) + randn(rng);
}
const X = Array.from({ length: N }, (_, i) => Float64Array.from(flat.subarray(i * D, (i + 1) * D)));
const sendData = (overrides = {}) => send({
  type: 'data', n: N, d: D, values: flat, counts2000: counts, genes2000: { genes: [], librarySize, hvgRank: [] }, ...overrides,
});

const startMsg = (runId, overrides = {}) => ({ type: 'start', runId, genes: 30, maxIter: 12, tol: 0, seed: 7, ...overrides });
const FOREVER = 1e9;   // an iteration count no test waits for


test('start before any data is an error, not a crash', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(100));
  const seen = await readUntil(isError);
  assert.equal(seen.at(-1).runId, 100);
  assert.match(seen.at(-1).message, /No data/);
});

test('a full run reports every phase and ends exactly where runZIFA ends', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  sendData();
  send(startMsg(1));
  const seen = await readUntil(isPhase('done'));
  assert.ok(seen.every((m) => m.runId === 1));

  // Phases, in order, ignoring repeats of the same phase.
  const phases = seen.filter((m) => m.type === 'status').map((m) => m.phase);
  assert.deepEqual(phases.filter((p, i) => p !== phases[i - 1]),
    ['loading counts', 'normalizing', 'initializing', 'EM', 'scoring', 'done']);

  // Frame 0 is the starting parameters; then one frame per EM iteration.
  const frames = seen.filter((m) => m.type === 'frame');
  assert.deepEqual(frames.map((f) => f.iter), Array.from({ length: 13 }, (_, i) => i));
  for (const f of frames) {
    assert.ok(f.positions instanceof Float32Array);
    assert.equal(f.positions.length, 2 * N);
    assert.ok(Number.isFinite(f.logLikelihood) && f.lambda > 0);
  }
  // The readout EM promises: the log-likelihood never goes down.
  for (let i = 1; i < frames.length; i++) {
    assert.ok(frames[i].logLikelihood >= frames[i - 1].logLikelihood - 1e-8 * Math.abs(frames[i].logLikelihood), `frame ${i}`);
  }

  // Same numbers as the one-call driver in zifa.js, to the last bit.
  const Y = normalizeCounts(counts, librarySize, 30);
  const reference = runZIFA(Y, 2, { maxIter: 12, tol: 0, seed: 7 });
  assert.deepEqual(frames.at(-1).positions, new Float32Array(reference.Z));
  assert.equal(frames.at(-1).logLikelihood, reference.logLikelihoods.at(-1));
  assert.equal(frames.at(-1).lambda, reference.params.lambda);
  assert.equal(frames.some((f, i) => i > 0 && f.lambda !== frames[0].lambda), !LAMBDA_STUBBED, 'lambda moves exactly when updateLambda is written');

  // Scored against the principal components, with the function every tab uses.
  const metrics = seen.filter((m) => m.type === 'metrics');
  assert.equal(metrics.length, 1);
  assert.equal(metrics[0].k, 10);
  assert.equal(metrics[0].trustworthiness,
    trustworthiness(squaredDistances(X), squaredDistances(toRows(reference.Z)), 10));
  // ...and the per-cell neighbor preservation, from the same shared scoring.
  const preservation = seen.filter((m) => m.type === 'preservation');
  assert.equal(preservation.length, 1);
  const expected = scoreEmbedding(X, reference.Z);
  assert.deepEqual(preservation[0].values, new Float32Array(expected.preservation));
  assert.equal(preservation[0].mean, expected.meanPreservation);
});

test('the status notes say what the user needs to know', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(2));
  const seen = await readUntil(isPhase('done'));
  const noted = seen.filter((m) => m.type === 'status' && m.note !== undefined);

  // While updateLambda is a stub: said once, as soon as the first M-step has run.
  const duringEM = noted.filter((m) => m.phase === 'EM');
  assert.equal(duringEM.length, LAMBDA_STUBBED ? 1 : 0);
  if (LAMBDA_STUBBED) assert.equal(duringEM[0].note, 'lambda fixed: update not written yet.');

  // With the score: what it was measured against, since ZIFA's input is not pca50.
  const atScoring = noted.filter((m) => m.phase === 'scoring');
  assert.equal(atScoring.length, 1);
  assert.match(atScoring[0].note, /Trustworthiness is measured against the 50 principal components/);
  assert.equal(atScoring[0].note.includes('lambda fixed: update not written yet.'), LAMBDA_STUBBED);
  // What the fitted lambda means, once dropoutProbability can say.
  assert.equal(/is read as 0 about \d+% of the time/.test(atScoring[0].note), !DROPOUT_STUBBED);
});

test('pause holds EM in place, resume continues it, stop ends it', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(3, { maxIter: FOREVER }));
  await readUntil(isFrameFrom(5));

  send({ type: 'pause' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 3, phase: 'paused', progress: null });
  const whilePaused = inbox.length;
  await sleep(60);
  assert.equal(inbox.length, whilePaused, 'no frames while paused');

  const pausedAt = inbox.findLast((m) => m.type === 'frame').iter;
  cursor = inbox.length;
  send({ type: 'resume' });
  assert.equal(inbox.at(-1).phase, 'EM', 'resume repeats the phase it paused in');
  const resumed = await readUntil(isFrameFrom(pausedAt + 5));
  assert.equal(resumed.find((m) => m.type === 'frame').iter, pausedAt + 1, 'continues from where it paused');

  send({ type: 'stop' });
  assert.deepEqual(inbox.at(-1), { type: 'status', runId: 3, phase: 'stopped', progress: null });
  const whenStopped = inbox.length;
  await sleep(60);
  assert.equal(inbox.length, whenStopped, 'nothing after stop');
});

test('a new start replaces the run in progress and reuses the normalized counts', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(4, { maxIter: FOREVER }));
  await readUntil(isFrameFrom(3));

  cursor = inbox.length;
  send(startMsg(5, { maxIter: 6 }));               // the same genes
  let seen = await readUntil(isPhase('done'));
  assert.ok(seen.every((m) => m.runId === 5), 'run 4 goes quiet the moment run 5 is requested');
  assert.ok(!seen.some(isPhase('loading counts')) && !seen.some(isPhase('normalizing')), 'the same genes: the normalized matrix is reused');
  assert.equal(seen.findLast((m) => m.type === 'frame').iter, 6);

  send(startMsg(6, { genes: 40, maxIter: 3 }));
  seen = await readUntil(isPhase('done'));
  assert.ok(seen.some(isPhase('normalizing')), 'another number of genes: normalized again');
});

test('EM stops early once the log-likelihood has settled', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  send(startMsg(7, { maxIter: 5000, tol: 1e-4 }));
  const seen = await readUntil(isPhase('done'));
  const last = seen.findLast((m) => m.type === 'frame').iter;
  assert.ok(last > 1 && last < 5000, `stopped after ${last} iterations`);
});

test('bad settings and bad data come back as error messages', { timeout: 30000 }, async () => {
  cursor = inbox.length;
  const cases = [
    [{ genes: 41 }, /genes must be an integer from 3 to 40, got 41/],
    [{ genes: 2 }, /genes must be an integer from 3 to 40/],
    [{ k: 3 }, /k must be 2 so that the latent space can be drawn, got 3/],
    [{ maxIter: 0 }, /maxIter must be a positive integer/],
    [{ tol: -1 }, /tol must be a number that is not negative/],
    [{ seed: 0.5 }, /seed must be an integer/],
  ];
  let runId = 20;
  for (const [overrides, pattern] of cases) {
    send(startMsg(++runId, overrides));
    const seen = await readUntil(isError);
    assert.equal(seen.at(-1).runId, runId);
    assert.match(seen.at(-1).message, pattern);
  }

  sendData({ counts2000: undefined });              // the counts did not arrive
  send(startMsg(40));
  let seen = await readUntil(isError);
  assert.match(seen.at(-1).message, /the count matrix \(counts2000\) was not sent/);

  sendData({ genes2000: { genes: [], librarySize: librarySize.slice(1), hvgRank: [] } });   // one library size short
  send(startMsg(41));
  seen = await readUntil(isError);
  assert.match(seen.at(-1).message, /expected 200 library sizes, got 199/);

  sendData({ n: N - 1, values: flat.slice(0, (N - 1) * D) });   // one cell fewer in pca50 than in the counts
  send(startMsg(42));
  seen = await readUntil(isError);
  assert.match(seen.at(-1).message, /the count matrix has 200 cells, but pca50 has 199/);

  // Good data again, and the worker is usable.
  sendData();
  send(startMsg(43, { maxIter: 2 }));
  seen = await readUntil(isPhase('done'));
  assert.equal(seen.findLast((m) => m.type === 'frame').iter, 2);
});
