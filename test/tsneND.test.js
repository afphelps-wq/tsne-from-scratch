// src/tsneND.js: t-SNE in 2 or 3 dimensions. With 2 it must be tsne.js to the
// last bit; with 3 its gradient must be the derivative of its cost, and its
// pictures as good as scikit-learn's 3D t-SNE on the same cells.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as tsne from '../src/tsne.js';
import * as nd from '../src/tsneND.js';
import { scoreEmbedding } from '../src/metrics.js';

const dataFile = (name) => new URL(`../data/${name}`, import.meta.url);
const pca50 = new Float32Array(readFileSync(dataFile('pca50.bin')).buffer.slice(0));
const row = (i) => Float64Array.from(pca50.subarray(i * 50, (i + 1) * 50));

test('dims 2: initY, computeQ, gradient and 200 steps on 300 cells are bit-identical to tsne.js', () => {
  const X = Array.from({ length: 300 }, (_, i) => row(i * 8));   // spread over the file: several cell types
  const P = tsne.symmetrize(tsne.computeP(X, 30));

  const Y0 = tsne.initY(300, 42);
  assert.deepEqual(nd.initY(300, 42, 2), Y0);
  assert.deepEqual(nd.initY(300, 42), Y0, 'dims defaults to 2');

  const q2 = tsne.computeQ(Y0);
  const qn = nd.computeQ(Y0, 2);
  assert.equal(qn.Z, q2.Z);
  assert.deepEqual(qn.num, q2.num);
  assert.deepEqual(nd.gradient(P, qn.num, qn.Z, Y0, 2, 12), tsne.gradient(P, q2.num, q2.Z, Y0, 12));

  const a = { Y: tsne.initY(300, 42), update: new Float64Array(600), gains: new Float64Array(600).fill(1), iter: 0 };
  const b = nd.newState(nd.initY(300, 42, 2), 2);
  for (let t = 0; t < 200; t++) {           // through the end of early exaggeration (250 is later: see below)
    tsne.step(P, a, {});
    nd.step(P, b, {});
  }
  assert.deepEqual(b.Y, a.Y);
  assert.deepEqual(b.gains, a.gains);
  // ... and on past iteration 250, with the late options the worker uses.
  for (let t = 0; t < 60; t++) {
    const options = a.iter < 250 ? {} : { exaggeration: 4, exaggerationIters: Infinity, momentumEarly: 0.8 };
    tsne.step(P, a, options);
    nd.step(P, b, options);
  }
  assert.deepEqual(b.Y, a.Y);
});

test('dims 3: the gradient is the derivative of the KL divergence (finite differences)', () => {
  const rand = tsne.mulberry32(5);
  const N = 12;
  const X = Array.from({ length: N }, () => Array.from({ length: 4 }, () => tsne.randn(rand)));
  const P = tsne.symmetrize(tsne.computeP(X, 3));
  const Y = Float64Array.from({ length: 3 * N }, () => tsne.randn(rand));
  const cost = (Y) => { const { num, Z } = nd.computeQ(Y, 3); return nd.klDivergence(P, num, Z); };
  const { num, Z } = nd.computeQ(Y, 3);
  const G = nd.gradient(P, num, Z, Y, 3, 1);
  const h = 1e-6;
  for (let k = 0; k < 3 * N; k++) {
    const up = Float64Array.from(Y); up[k] += h;
    const down = Float64Array.from(Y); down[k] -= h;
    const numeric = (cost(up) - cost(down)) / (2 * h);
    assert.ok(Math.abs(numeric - G[k]) < 1e-5 * Math.max(1, Math.abs(G[k])), `coordinate ${k}: ${numeric} vs ${G[k]}`);
  }
});

test('dims 3: the shapes, the start, and the KL falling while the picture spreads out', () => {
  const X = Array.from({ length: 150 }, (_, i) => row(i * 17));
  const P = tsne.symmetrize(tsne.computeP(X, 20));
  const state = nd.newState(nd.initY(150, 7, 3), 3);
  assert.equal(state.Y.length, 450);
  const kl = () => { const { num, Z } = nd.computeQ(state.Y, 3, state.num); return nd.klDivergence(P, num, Z); };
  for (let t = 0; t < 300; t++) nd.step(P, state, {});
  const at300 = kl();
  for (let t = 0; t < 300; t++) nd.step(P, state, {});
  const at600 = kl();
  assert.ok(at600 < at300, `KL ${at300} -> ${at600}`);
  // Every axis is used: the picture is not flat.
  for (let c = 0; c < 3; c++) {
    let sum = 0;
    for (let i = 0; i < 150; i++) sum += state.Y[3 * i + c] ** 2;
    assert.ok(Math.sqrt(sum / 150) > 1, `axis ${c} spread`);
  }
  // Re-centered on 0 after every step.
  for (let c = 0; c < 3; c++) {
    let mean = 0;
    for (let i = 0; i < 150; i++) mean += state.Y[3 * i + c];
    assert.ok(Math.abs(mean / 150) < 1e-9);
  }
});

test('the PCA start: PC1 to PC3, centered, one scale so PC1 has the given spread', () => {
  const X = [[1, 10, 100, 5], [3, 20, 300, 5], [5, 60, 200, 5]];
  const Y = nd.pcaStart(X, 3, 1e-4);
  const std1 = Math.sqrt(((1 - 3) ** 2 + 0 + (5 - 3) ** 2) / 3);
  const scale = 1e-4 / std1;
  const expected = [[-2, -20, -100], [0, -10, 100], [2, 30, 0]].flat().map((v) => v * scale);
  expected.forEach((v, k) => assert.ok(Math.abs(Y[k] - v) < 1e-18, `${k}`));
  assert.throws(() => nd.pcaStart([[1, 2], [3, 4]], 3, 1e-4), /needs at least 3 columns/);
  assert.throws(() => nd.pcaStart([[1, 2, 3], [1, 4, 5]], 3, 1e-4), /first column that is not the same/);
});

test('dims other than 2 or 3 are refused with a message', () => {
  assert.equal(nd.checkDims(2), 2);
  assert.equal(nd.checkDims(3), 3);
  for (const bad of [1, 4, '3', 2.5, null, undefined]) assert.throws(() => nd.checkDims(bad), /dims must be 2 or 3/);
});

test("3D t-SNE on the 600 reference cells is as trustworthy as scikit-learn's (within 0.02)", { timeout: 300000 }, () => {
  const reference = JSON.parse(readFileSync(dataFile('reference_3d.json'), 'utf8'));
  const { indices } = JSON.parse(readFileSync(dataFile('test_reference.json'), 'utf8'));
  const X = indices.map(row);
  const P = tsne.symmetrize(tsne.computeP(X, 30));
  const state = nd.newState(nd.pcaStart(X, 3, 1e-4), 3);   // init='pca', as the reference run
  for (let t = 0; t < 1000; t++) nd.step(P, state, {});
  const { num, Z } = nd.computeQ(state.Y, 3, state.num);
  const kl = nd.klDivergence(P, num, Z);
  const { trustworthiness } = scoreEmbedding(X, state.Y, 10, 3);
  console.log(`3D t-SNE on 600 cells: trustworthiness ${trustworthiness.toFixed(4)} (scikit-learn ${reference.tsne.trustworthiness.toFixed(4)}), KL ${kl.toFixed(4)} (scikit-learn ${reference.tsne.kl.toFixed(4)})`);
  assert.ok(Math.abs(trustworthiness - reference.tsne.trustworthiness) <= 0.02, `${trustworthiness} vs ${reference.tsne.trustworthiness}`);
});
