import { test } from 'node:test';
import assert from 'node:assert/strict';
import { perCellPreservation } from '../src/preservation.js';
import { squaredDistances, knnIndices, mulberry32 } from '../src/tsne.js';

// perCellPreservation began as a stub for the author to write
// (src/preservation.js), and these tests were marked `todo` until it was
// written. It is written now, so they are ordinary tests.

// A 4-point example small enough to check by hand. The points sit on a number
// line, once "in the data" and once "in the picture":
//
//   point          A  B  C  D
//   index          0  1  2  3
//   in the data    0  1  4  9
//   in the picture 0  2  9  5      (C moved out to the end, D came into the middle)
//
// Each point's other three points, nearest first, with the distances:
//
//          in the data              in the picture
//   A      B 1, C 4, D 9            B 2, D 5, C 9
//   B      A 1, C 3, D 8            A 2, D 3, C 7
//   C      B 3, A 4, D 5            D 4, B 7, A 9
//   D      C 5, B 8, A 9            B 3, C 4, A 5
const A = 0, B = 1, C = 2, D = 3;
const DATA = [[0], [1], [4], [9]];
const PICTURE = [[0], [2], [9], [5]];
const NEAREST_IN_DATA = [[B, C, D], [A, C, D], [B, A, D], [C, B, A]];
const NEAREST_IN_PICTURE = [[B, D, C], [A, D, C], [D, B, A], [B, C, A]];

// The first k neighbors of every point, in the form knnIndices returns.
const firstK = (lists, k) => lists.map((list) => Int32Array.from(list.slice(0, k)));

function randomMatrix(N, columns, seed) {
  const rand = mulberry32(seed);
  return Array.from({ length: N }, () => Array.from({ length: columns }, () => rand()));
}

test('the 4-point example: its neighbor lists are the ones knnIndices finds', () => {
  for (const k of [1, 2, 3]) {
    assert.deepEqual(knnIndices(squaredDistances(DATA), k), firstK(NEAREST_IN_DATA, k));
    assert.deepEqual(knnIndices(squaredDistances(PICTURE), k), firstK(NEAREST_IN_PICTURE, k));
  }
});

test('perCellPreservation, k = 1: 1 where the nearest neighbor is the same point, else 0', () => {
  // Nearest in the data:    A -> B, B -> A, C -> B, D -> C
  // Nearest in the picture: A -> B, B -> A, C -> D, D -> B
  // A and B kept theirs. C and D did not.
  const kept = perCellPreservation(firstK(NEAREST_IN_DATA, 1), firstK(NEAREST_IN_PICTURE, 1));
  assert.deepEqual(kept, Float64Array.of(1, 1, 0, 0));
});

test('perCellPreservation, k = 2: the share of the two nearest that were kept, in any order', () => {
  // A: {B, C} and {B, D} share B         -> 1 of 2
  // B: {A, C} and {A, D} share A         -> 1 of 2
  // C: {B, A} and {D, B} share B         -> 1 of 2
  // D: {C, B} and {B, C} share both      -> 2 of 2, although the order differs
  const kept = perCellPreservation(firstK(NEAREST_IN_DATA, 2), firstK(NEAREST_IN_PICTURE, 2));
  assert.deepEqual(kept, Float64Array.of(0.5, 0.5, 0.5, 1));
});

test('perCellPreservation, k = 3: with 4 points every other point is a neighbor, so all are kept', () => {
  const kept = perCellPreservation(firstK(NEAREST_IN_DATA, 3), firstK(NEAREST_IN_PICTURE, 3));
  assert.deepEqual(kept, Float64Array.of(1, 1, 1, 1));
});

test('perCellPreservation: its mean over cells is the knnPreservation average, shared neighbors / (N x k)', () => {
  const N = 40, k = 5;
  const Dhigh = squaredDistances(randomMatrix(N, 6, 1));
  const Dlow = squaredDistances(randomMatrix(N, 2, 2));    // an unrelated 2D layout

  // knnPreservation straight from its definition, without knnIndices: for each
  // point, sort the others by distance in each space, keep the first k of
  // each, and count the points that are in both.
  let shared = 0;
  for (let i = 0; i < N; i++) {
    const others = [...Array(N).keys()].filter((j) => j !== i);
    const nearest = (Dsq) => [...others].sort((a, b) => Dsq[i][a] - Dsq[i][b]).slice(0, k);
    const inData = new Set(nearest(Dhigh));
    shared += nearest(Dlow).filter((j) => inData.has(j)).length;
  }
  const expected = shared / (N * k);

  const kept = perCellPreservation(knnIndices(Dhigh, k), knnIndices(Dlow, k));
  assert.ok(kept instanceof Float64Array);
  assert.equal(kept.length, N);
  assert.ok(kept.every((value) => value >= 0 && value <= 1));
  const mean = kept.reduce((sum, value) => sum + value, 0) / N;
  assert.ok(Math.abs(mean - expected) < 1e-12, `${mean} vs ${expected}`);
});

test('perCellPreservation: plain arrays work too, the inputs are not changed, and one point after another does not mix up', () => {
  // Point 0's neighbors in the data are 1 and 2; point 1's are 0 and 2. In
  // the picture point 1 has 0 and 3: if marks left by point 0 (on 1 and 2)
  // were still read for point 1, it would count 2 too. It must count only 0.
  const knnHigh = [[1, 2], [0, 2], [0, 1], [2, 1]];
  const knnLow = [[2, 1], [0, 3], [3, 1], [0, 1]];
  const before = JSON.stringify([knnHigh, knnLow]);
  assert.deepEqual(perCellPreservation(knnHigh, knnLow), Float64Array.of(1, 0.5, 0.5, 0.5));
  assert.equal(JSON.stringify([knnHigh, knnLow]), before);
});

test('perCellPreservation: no points give an empty result, and lists that do not match are refused', () => {
  assert.deepEqual(perCellPreservation([], []), new Float64Array(0));
  const two = [Int32Array.of(1), Int32Array.of(0)];
  assert.throws(() => perCellPreservation(two, [Int32Array.of(1)]), /same number of points, got 2 and 1/);
  assert.throws(() => perCellPreservation(two, [Int32Array.of(1), Int32Array.of(0, 1)]), /point 1: expected 1 neighbors in both lists, got 1 and 2/);
  assert.throws(() => perCellPreservation([new Int32Array(0)], [new Int32Array(0)]), /at least 1 neighbor/);
});
