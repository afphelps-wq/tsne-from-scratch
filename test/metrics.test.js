import { test } from 'node:test';
import assert from 'node:assert/strict';
import { squaredDistances, knnIndices, trustworthiness, toRows, mulberry32 } from '../src/tsne.js';

function randomMatrix(N, D, seed) {
  const rand = mulberry32(seed);
  return Array.from({ length: N }, () => Array.from({ length: D }, () => rand()));
}

test('knnIndices: sorted nearest-first, excludes self, correct shape', () => {
  const X = randomMatrix(40, 5, 1);
  const Dsq = squaredDistances(X);
  const k = 7;
  const knn = knnIndices(Dsq, k);
  assert.equal(knn.length, 40);
  for (let i = 0; i < 40; i++) {
    assert.ok(knn[i] instanceof Int32Array);
    assert.equal(knn[i].length, k);
    assert.ok(!Array.from(knn[i]).includes(i), `row ${i} contains itself`);
    for (let m = 1; m < k; m++) {
      assert.ok(Dsq[i][knn[i][m - 1]] <= Dsq[i][knn[i][m]], `row ${i} not sorted`);
    }
    // k-th neighbor is no farther than any point left out
    const kth = Dsq[i][knn[i][k - 1]];
    const kept = new Set(knn[i]);
    for (let j = 0; j < 40; j++) if (j !== i && !kept.has(j)) assert.ok(Dsq[i][j] >= kth);
  }
});

test('knnIndices rejects bad k', () => {
  const Dsq = squaredDistances(randomMatrix(10, 2, 2));
  assert.throws(() => knnIndices(Dsq, 0), RangeError);
  assert.throws(() => knnIndices(Dsq, 10), RangeError);
  assert.throws(() => knnIndices(Dsq, 2.5), RangeError);
});

test('trustworthiness: identical spaces score exactly 1', () => {
  const X = randomMatrix(60, 8, 3);
  const Dsq = squaredDistances(X);
  assert.equal(trustworthiness(Dsq, Dsq, 10), 1);
});

test('trustworthiness: matches a brute-force evaluation of the definition', () => {
  const N = 50, k = 6;
  const Dhigh = squaredDistances(randomMatrix(N, 10, 4));
  const Y = randomMatrix(N, 2, 5);                   // unrelated 2D layout
  const Dlow = squaredDistances(Y);

  let penalty = 0;
  for (let i = 0; i < N; i++) {
    const others = [...Array(N).keys()].filter(j => j !== i);
    const byHigh = [...others].sort((a, b) => Dhigh[i][a] - Dhigh[i][b]);
    const byLow = [...others].sort((a, b) => Dlow[i][a] - Dlow[i][b]).slice(0, k);
    for (const j of byLow) {
      const r = byHigh.indexOf(j) + 1;
      if (r > k) penalty += r - k;
    }
  }
  const expected = 1 - (2 / (N * k * (2 * N - 3 * k - 1))) * penalty;
  const got = trustworthiness(Dhigh, Dlow, k);
  assert.ok(Math.abs(got - expected) < 1e-12, `${got} vs ${expected}`);
  assert.ok(got >= 0 && got <= 1);
});

test('trustworthiness: rejects k >= N/2 and mismatched sizes', () => {
  const D = squaredDistances(randomMatrix(20, 3, 6));
  assert.throws(() => trustworthiness(D, D, 10), RangeError);
  assert.throws(() => trustworthiness(D, squaredDistances(randomMatrix(19, 3, 6)), 3), RangeError);
});

test('toRows unpacks the flat Y layout', () => {
  assert.deepEqual(toRows(new Float64Array([1, 2, 3, 4])), [[1, 2], [3, 4]]);
});
