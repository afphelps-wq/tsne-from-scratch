// Tests for src/metrics.js, the scoring every worker shares. (The tests of
// trustworthiness itself, which lives in tsne.js, are in test/metrics.test.js.)

import { test, after } from 'node:test';
import assert from 'node:assert/strict';
import { SCORE_K, nearestNeighbors, knnPreservation, scoreEmbedding, scoreAndReport } from '../src/metrics.js';
import { squaredDistances, knnIndices, toRows, trustworthiness, mulberry32, randn } from '../src/tsne.js';

function randomMatrix(N, D, seed) {
  const rand = mulberry32(seed);
  return Array.from({ length: N }, () => Array.from({ length: D }, () => rand()));
}
const lists = (rows) => rows.map((row) => Int32Array.from(row));


/**********************************************
 *               knnPreservation              *
 **********************************************/

// Five points on a number line, once "in the data" and once "in the picture":
//
//   point            A   B   C   D   E
//   index            0   1   2   3   4
//   in the data      0   1   2   6   7
//   in the picture   0   1   5   6   2      (C moved next to D, E came over to A and B)
//
// Each point's two nearest others (ties to the lower index):
//
//          in the data     in the picture     kept
//   A      B, C            B, E               B        1 of 2
//   B      A, C            A, E               A        1 of 2
//   C      B, A            D, E               none     0 of 2
//   D      E, C            C, E               E, C     2 of 2
//   E      D, C            B, A               none     0 of 2
const DATA = [[0], [1], [2], [6], [7]];
const PICTURE = [[0], [1], [5], [6], [2]];
const KEPT = [0.5, 0.5, 0, 1, 0];

test('knnPreservation: a five-point example worked by hand', () => {
  const knnHigh = nearestNeighbors(squaredDistances(DATA), 2);
  const knnLow = nearestNeighbors(squaredDistances(PICTURE), 2);
  assert.deepEqual(knnHigh.map((row) => Array.from(row)), [[1, 2], [0, 2], [1, 0], [4, 2], [3, 2]]);
  assert.deepEqual(knnLow.map((row) => Array.from(row)), [[1, 4], [0, 4], [3, 4], [2, 4], [1, 0]]);
  const values = knnPreservation(knnHigh, knnLow);
  assert.ok(values instanceof Float64Array);
  assert.deepEqual(Array.from(values), KEPT);
});

test('knnPreservation: the four-point example written for perCellPreservation, at k = 1, 2 and 3', () => {
  // The example of the "Color by neighbor preservation" pull request (#7),
  // whose function perCellPreservation is this one under an earlier name.
  // Four points on a number line, once in the data and once in the picture:
  //
  //   point          A  B  C  D
  //   in the data    0  1  4  9
  //   in the picture 0  2  9  5      (C moved out to the end, D came into the middle)
  //
  // Each point's other three points, nearest first:
  //          in the data     in the picture
  //   A      B, C, D         B, D, C
  //   B      A, C, D         A, D, C
  //   C      B, A, D         D, B, A
  //   D      C, B, A         B, C, A
  const [A, B, C, D] = [0, 1, 2, 3];
  const inData = [[B, C, D], [A, C, D], [B, A, D], [C, B, A]];
  const inPicture = [[B, D, C], [A, D, C], [D, B, A], [B, C, A]];
  const firstK = (nearest, k) => lists(nearest.map((list) => list.slice(0, k)));
  for (const k of [1, 2, 3]) {
    assert.deepEqual(nearestNeighbors(squaredDistances([[0], [1], [4], [9]]), k), firstK(inData, k));
    assert.deepEqual(nearestNeighbors(squaredDistances([[0], [2], [9], [5]]), k), firstK(inPicture, k));
  }
  // k = 1: A and B kept their nearest neighbor; C and D did not.
  assert.deepEqual(knnPreservation(firstK(inData, 1), firstK(inPicture, 1)), Float64Array.of(1, 1, 0, 0));
  // k = 2: A, B and C kept one of two; D kept both, in the other order.
  assert.deepEqual(knnPreservation(firstK(inData, 2), firstK(inPicture, 2)), Float64Array.of(0.5, 0.5, 0.5, 1));
  // k = 3: with four points every other point is a neighbor, so all are kept.
  assert.deepEqual(knnPreservation(firstK(inData, 3), firstK(inPicture, 3)), Float64Array.of(1, 1, 1, 1));
});

test('knnPreservation: 1 when nothing moved, 0 when no neighbor survived, and order inside a list does not matter', () => {
  const knn = nearestNeighbors(squaredDistances(randomMatrix(30, 4, 1)), 5);
  assert.deepEqual(Array.from(knnPreservation(knn, knn)), new Array(30).fill(1));

  const high = lists([[1, 2], [0, 2], [0, 1], [4, 5], [3, 5], [3, 4]]);
  const none = lists([[3, 4], [3, 4], [3, 4], [0, 1], [0, 1], [0, 1]]);
  assert.deepEqual(Array.from(knnPreservation(high, none)), [0, 0, 0, 0, 0, 0]);

  const reversed = high.map((row) => Int32Array.from(row).reverse());
  assert.deepEqual(Array.from(knnPreservation(high, reversed)), [1, 1, 1, 1, 1, 1]);
  assert.deepEqual(Array.from(knnPreservation(lists([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]), lists([[3, 1, 2], [0, 3, 2], [3, 0, 1], [2, 1, 0]]))), [1, 1, 1, 1]);
});

test('knnPreservation counts the overlap, checked against sets on random neighbor lists', () => {
  const N = 200, k = 10;
  const knnHigh = nearestNeighbors(squaredDistances(randomMatrix(N, 8, 2)), k);
  const knnLow = nearestNeighbors(squaredDistances(randomMatrix(N, 2, 3)), k);   // an unrelated layout
  const values = knnPreservation(knnHigh, knnLow);
  for (let i = 0; i < N; i++) {
    const high = new Set(knnHigh[i]);
    const kept = Array.from(knnLow[i]).filter((j) => high.has(j)).length;
    assert.equal(values[i], kept / k, `cell ${i}`);
    assert.ok(values[i] >= 0 && values[i] <= 1);
  }
  // Two unrelated layouts share about k / (N - 1) of their neighbors by chance.
  const mean = values.reduce((sum, v) => sum + v, 0) / N;
  assert.ok(mean < 0.2, `chance-level preservation, got ${mean}`);
});

test('knnPreservation refuses lists that do not match', () => {
  const three = lists([[1, 2], [0, 2], [0, 1]]);
  assert.throws(() => knnPreservation(three, three.slice(0, 2)), /knnHigh has 3 rows but knnLow has 2/);
  assert.throws(() => knnPreservation(three, lists([[1], [0], [0]])), /every neighbor list must have 2 entries/);
  assert.equal(knnPreservation([], []).length, 0);
});


/**********************************************
 *              nearestNeighbors              *
 **********************************************/

test('nearestNeighbors returns exactly what knnIndices in tsne.js returns, ties included', () => {
  const X = randomMatrix(120, 5, 4);
  for (const i of [7, 8, 9, 60]) X[i] = X[6].slice();        // five identical points: ties at distance 0
  const Dsq = squaredDistances(X);
  for (const k of [1, 3, 10, 119]) {
    const fast = nearestNeighbors(Dsq, k), slow = knnIndices(Dsq, k);
    for (let i = 0; i < 120; i++) assert.deepEqual(fast[i], slow[i], `row ${i}, k = ${k}`);
  }
  // A layout with exact ties in 2D too (points on a grid).
  const grid = Array.from({ length: 49 }, (_, i) => [i % 7, Math.floor(i / 7)]);
  const Dgrid = squaredDistances(grid);
  const fast = nearestNeighbors(Dgrid, 6), slow = knnIndices(Dgrid, 6);
  for (let i = 0; i < 49; i++) assert.deepEqual(fast[i], slow[i], `grid row ${i}`);
});

test('nearestNeighbors leaves the matrix alone and rejects a bad k', () => {
  const Dsq = squaredDistances(randomMatrix(10, 2, 5));
  const copy = Dsq.map((row) => row.slice());
  nearestNeighbors(Dsq, 3);
  assert.deepEqual(Dsq, copy);
  for (const k of [0, 10, 2.5]) assert.throws(() => nearestNeighbors(Dsq, k), /k must be an integer with 1 <= k < N \(10\)/);
});


/**********************************************
 *       scoreEmbedding, scoreAndReport       *
 **********************************************/

// 150 points in three blobs, and a 2D layout of them (their first two columns plus noise).
function example() {
  const rng = mulberry32(6);
  const X = Array.from({ length: 150 }, (_, i) => Array.from({ length: 6 }, (_, k) => (k === i % 3 ? 6 : 0) + randn(rng)));
  const Y = Float64Array.from({ length: 300 }, (_, at) => X[at >> 1][at % 2] + 0.3 * randn(rng));
  return { X, Y };
}

test('scoreEmbedding: the trustworthiness of tsne.js and the preservation of this file, at k = 10', () => {
  const { X, Y } = example();
  const Dhigh = squaredDistances(X), Dlow = squaredDistances(toRows(Y));
  const score = scoreEmbedding(X, Y);
  assert.equal(SCORE_K, 10);
  assert.equal(score.k, 10);
  assert.equal(score.trustworthiness, trustworthiness(Dhigh, Dlow, 10));
  assert.deepEqual(score.preservation, knnPreservation(knnIndices(Dhigh, 10), knnIndices(Dlow, 10)));
  const mean = score.preservation.reduce((sum, v) => sum + v, 0) / 150;
  assert.equal(score.meanPreservation, mean);
  assert.ok(mean > 0.2 && mean < 1, `a layout that keeps some neighbors and loses some: ${mean}`);
  assert.equal(scoreEmbedding(X, Y, 5).k, 5);
});

test('scoreAndReport posts metrics, then preservation, with a checkpoint before each slow step', async () => {
  const { X, Y } = example();
  const events = [];
  const finished = await scoreAndReport(X, Y, {
    checkpoint: async () => { events.push('checkpoint'); return true; },
    post: (message, transfer) => { events.push(message.type); events.push({ message, transfer }); },
  });
  assert.equal(finished, true);
  assert.deepEqual(events.filter((e) => typeof e === 'string'), ['checkpoint', 'metrics', 'checkpoint', 'preservation', 'checkpoint']);

  const [metrics, preservation] = events.filter((e) => typeof e === 'object');
  const expected = scoreEmbedding(X, Y);
  assert.deepEqual(metrics.message, { type: 'metrics', trustworthiness: expected.trustworthiness, k: 10 });
  assert.ok(preservation.message.values instanceof Float32Array);
  assert.deepEqual(preservation.message.values, new Float32Array(expected.preservation));
  assert.equal(preservation.message.mean, expected.meanPreservation);
  assert.equal(preservation.message.k, 10);
  assert.deepEqual(preservation.transfer, [preservation.message.values.buffer], 'the values are handed over, not copied');
});

test('scoreAndReport stops at the first checkpoint that says the run was cancelled', async () => {
  const { X, Y } = example();
  for (const allowed of [0, 1, 2]) {
    const posted = [];
    let checkpoints = 0;
    const finished = await scoreAndReport(X, Y, {
      checkpoint: async () => checkpoints++ < allowed,
      post: (message) => posted.push(message.type),
    });
    assert.equal(finished, false);
    assert.deepEqual(posted, ['metrics', 'preservation'].slice(0, allowed), `cancelled at checkpoint ${allowed + 1}`);
  }
});

test('scoreAndReport scores nothing when k is too large for the data', async () => {
  const X = randomMatrix(20, 3, 7);                 // the formula needs k < N / 2 = 10
  const posted = [];
  const finished = await scoreAndReport(X, new Float64Array(40), { checkpoint: async () => true, post: (m) => posted.push(m), k: 10 });
  assert.equal(finished, true);
  assert.deepEqual(posted, []);
});

test('left to itself, scoreAndReport uses the largest k the data allows, up to 10', async () => {
  // 20 cells: k = min(10, 20 / 2 - 1) = 9 (scoringK in src/limits.js).
  const Y = Float64Array.from({ length: 40 }, (_, at) => Math.sin(at));
  const posted = [];
  await scoreAndReport(randomMatrix(20, 3, 7), Y, { checkpoint: async () => true, post: (m) => posted.push(m) });
  assert.deepEqual(posted.map((message) => [message.type, message.k]), [['metrics', 9], ['preservation', 9]]);
  assert.ok(posted[0].trustworthiness > 0 && posted[0].trustworthiness <= 1);
  assert.equal(scoreEmbedding(randomMatrix(20, 3, 7), Y).k, 9);
  // 22 cells and more: the usual 10.
  const more = [];
  await scoreAndReport(randomMatrix(22, 3, 7), new Float64Array(44).map((_, at) => Math.cos(at)), { checkpoint: async () => true, post: (m) => more.push(m) });
  assert.equal(more[0].k, 10);
  // Three cells: no k is small enough, so nothing is scored.
  const none = [];
  assert.equal(await scoreAndReport(randomMatrix(3, 3, 7), new Float64Array(6), { checkpoint: async () => true, post: (m) => none.push(m) }), true);
  assert.deepEqual(none, []);
});


/**********************************************
 *   The t-SNE worker uses it too             *
 **********************************************/

// worker.js, run the way test/worker.test.js runs it. That file pins the
// messages the t-SNE tab has always had; this adds the one that is new.
const channels = [];
const NodeMessageChannel = globalThis.MessageChannel;
globalThis.MessageChannel = class extends NodeMessageChannel {
  constructor() { super(); channels.push(this); }
};
after(() => {
  for (const { port1, port2 } of channels) { port1.close(); port2.close(); }
  globalThis.MessageChannel = NodeMessageChannel;
});

test('the t-SNE worker reports per-cell neighbor preservation after its trustworthiness', { timeout: 30000 }, async () => {
  const inbox = [];
  let notify = null;
  Object.defineProperty(globalThis, 'self', {
    configurable: true, writable: true,
    value: { onmessage: null, postMessage(msg) { inbox.push(msg); if (notify) { const wake = notify; notify = null; wake(); } } },
  });
  await import('../src/worker.js');

  const N = 90, D = 6;
  const flat = new Float32Array(N * D);
  const rng = mulberry32(3);
  for (let i = 0; i < N; i++) for (let k = 0; k < D; k++) flat[i * D + k] = (k < 2 ? 8 * (i % 3) : 0) + randn(rng);
  const X = Array.from({ length: N }, (_, i) => Float64Array.from(flat.subarray(i * D, (i + 1) * D)));

  self.onmessage({ data: { type: 'data', n: N, d: D, values: flat } });
  self.onmessage({ data: { type: 'start', runId: 1, perplexity: 10, iterations: 60, seed: 7 } });
  while (!inbox.some((m) => m.type === 'status' && m.phase === 'done')) await new Promise((resolve) => { notify = resolve; });

  const order = inbox.filter((m) => m.type === 'metrics' || m.type === 'preservation' || (m.type === 'status' && m.phase === 'done')).map((m) => m.type);
  assert.deepEqual(order, ['metrics', 'preservation', 'status']);
  const message = inbox.find((m) => m.type === 'preservation');
  assert.equal(message.runId, 1);
  assert.equal(message.k, 10);
  assert.ok(message.values instanceof Float32Array && message.values.length === N);

  // The same numbers as scoring the last frame directly.
  const last = inbox.findLast((m) => m.type === 'frame').positions;
  const Dlow = squaredDistances(toRows(Float64Array.from(last)));
  const expected = knnPreservation(nearestNeighbors(squaredDistances(X), 10), nearestNeighbors(Dlow, 10));
  // The worker scored its doubles and the frame holds their float32 copies,
  // which can swap two neighbors at an almost exact tie: allow a few cells.
  const different = Array.from(message.values).filter((value, i) => Math.abs(value - expected[i]) > 1e-6).length;
  assert.ok(different <= 3, `${different} cells differ`);
  assert.ok(Math.abs(message.mean - expected.reduce((sum, v) => sum + v, 0) / N) < 0.01);
  // `mean` is the average of `values` (which are float32 copies of what was averaged).
  assert.ok(Math.abs(message.mean - message.values.reduce((sum, v) => sum + v, 0) / N) < 1e-6);
  assert.ok(message.values.every((value) => value >= 0 && value <= 1));
});
