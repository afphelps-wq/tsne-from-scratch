import { test } from 'node:test';
import assert from 'node:assert/strict';
import { computeP } from '../src/tsne.js';

// Small seeded PRNG (mulberry32) so the test data is the same every run.
function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

test('each row of P has entropy within 1e-4 of log2(30)', () => {
  const rand = mulberry32(42);
  const N = 200, D = 10, perplexity = 30;
  const X = Array.from({ length: N }, () => Array.from({ length: D }, () => rand()));

  const P = computeP(X, perplexity);
  assert.equal(P.length, N);

  const target = Math.log2(perplexity);
  for (let i = 0; i < N; i++) {
    let H = 0;
    for (let j = 0; j < N; j++) {
      const p = P[i][j];
      if (p > 0) H -= p * Math.log2(p);
    }
    assert.ok(Math.abs(H - target) < 1e-4, `row ${i}: entropy ${H}, expected ${target}`);
  }
});
