// UMAP in 3D (src/umap.js with nComponents = 3). With 2 components it must
// be the layout it always was; with 3 it must be as good as umap-learn's.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  runUMAP, spectralInit, pcaInit, rescaleToBox, checkComponents,
  knnGraph, smoothKnnDist, fuzzyGraph, makeOptimizerState, optimizeEpoch,
} from '../src/umap.js';
import { scoreEmbedding } from '../src/metrics.js';

const dataFile = (name) => new URL(`../data/${name}`, import.meta.url);
const pca50 = new Float32Array(readFileSync(dataFile('pca50.bin')).buffer.slice(0));
const row = (i) => Float64Array.from(pca50.subarray(i * 50, (i + 1) * 50));
const X300 = Array.from({ length: 300 }, (_, i) => row(i * 8));

// The 2D start and box exactly as umap.js computed them before nComponents
// existed, copied here so that the new code can be compared with them on any
// machine. (A recorded fingerprint of a whole run would not do: Math.pow and
// Math.exp may differ in the last bit between platforms, and CI is not this
// Mac.) The 2D optimizer loop itself is the old code, unchanged: its test is
// that a state made without the new field steps exactly like dims: 2.
function oldPcaInitCoordinates(X) {
  const Y = new Float64Array(2 * X.length);
  for (let i = 0; i < X.length; i++) { Y[2 * i] = X[i][0]; Y[2 * i + 1] = X[i][1]; }
  return Y;
}
function oldRescaleToBox(Y) {
  for (let axis = 0; axis < 2; axis++) {
    let low = Infinity, high = -Infinity;
    for (let t = axis; t < Y.length; t += 2) { if (Y[t] < low) low = Y[t]; if (Y[t] > high) high = Y[t]; }
    const scale = high > low ? 10 / (high - low) : 0;
    for (let t = axis; t < Y.length; t += 2) Y[t] = (Y[t] - low) * scale;
  }
  return Y;
}

test('2 components: the layout umap.js always made', () => {
  // Left out, or 2: the same run, bit for bit.
  const left = runUMAP(X300, { nEpochs: 120, seed: 42 });
  const two = runUMAP(X300, { nEpochs: 120, seed: 42, nComponents: 2 });
  assert.equal(left.init, 'spectral');
  assert.deepEqual(two.Y, left.Y);

  // The PCA start takes PC1 and PC2, as before (the jitter is added on top).
  const pca = pcaInit(X300, 7, 2);
  const plain = oldPcaInitCoordinates(X300);
  let largest = 0;
  for (const v of plain) largest = Math.max(largest, Math.abs(v));
  for (let k = 0; k < plain.length; k++) assert.ok(Math.abs(pca[k] - plain[k] * (10 / largest)) < 1e-3, `coordinate ${k}`);

  // The box: exactly the old formula.
  const Y = Float64Array.from({ length: 600 }, (_, k) => Math.sin(k) * 7 + (k % 2) * 3);
  assert.deepEqual(rescaleToBox(Float64Array.from(Y), 2), oldRescaleToBox(Float64Array.from(Y)));
  assert.deepEqual(rescaleToBox(Float64Array.from(Y)), oldRescaleToBox(Float64Array.from(Y)), 'dims defaults to 2');

  // A state without `dims` (as made before 3D) steps exactly like dims: 2.
  const knn = knnGraph(X300, 15);
  const { rho, sigma } = smoothKnnDist(knn.distances, 15);
  const graph = fuzzyGraph(knn, rho, sigma);
  const start = rescaleToBox(spectralInit(graph, 300, 42, 2).Y, 2);
  const a = makeOptimizerState(graph, Float64Array.from(start), { a: 1.58, b: 0.9 });
  const b = makeOptimizerState(graph, Float64Array.from(start), { a: 1.58, b: 0.9, nComponents: 2 });
  delete a.dims;
  for (let e = 0; e < 30; e++) { optimizeEpoch(a); optimizeEpoch(b); }
  assert.deepEqual(b.Y, a.Y);
});

test('3 components: the spectral start is the next eigenvector added to the 2D one', () => {
  const knn = knnGraph(X300, 15);
  const { rho, sigma } = smoothKnnDist(knn.distances, 15);
  const graph = fuzzyGraph(knn, rho, sigma);
  const two = spectralInit(graph, 300, 42, 2);
  const three = spectralInit(graph, 300, 42, 3);
  assert.ok(two.converged && three.converged);
  assert.equal(three.Y.length, 900);
  // x and y are the same eigenvectors (up to the scaling and the tiny noise).
  for (let c = 0; c < 2; c++) {
    const a = Array.from({ length: 300 }, (_, i) => two.Y[2 * i + c]);
    const b = Array.from({ length: 300 }, (_, i) => three.Y[3 * i + c]);
    const dot = a.reduce((s, v, i) => s + v * b[i], 0);
    const norm = Math.sqrt(a.reduce((s, v) => s + v * v, 0) * b.reduce((s, v) => s + v * v, 0));
    assert.ok(Math.abs(dot / norm) > 0.999, `axis ${c}: correlation ${dot / norm}`);
  }
  // z is a different direction: nearly uncorrelated with x and y.
  for (let c = 0; c < 2; c++) {
    let dot = 0, zz = 0, cc = 0;
    for (let i = 0; i < 300; i++) { dot += three.Y[3 * i + 2] * three.Y[3 * i + c]; zz += three.Y[3 * i + 2] ** 2; cc += three.Y[3 * i + c] ** 2; }
    assert.ok(Math.abs(dot / Math.sqrt(zz * cc)) < 0.2, `z against axis ${c}`);
  }
});

test('the PCA fallback and the box in 3D: PC1 to PC3, each axis from 0 to 10', () => {
  const Y = rescaleToBox(pcaInit(X300, 7, 3), 3);
  assert.equal(Y.length, 900);
  for (let c = 0; c < 3; c++) {
    let low = Infinity, high = -Infinity;
    for (let i = 0; i < 300; i++) { low = Math.min(low, Y[3 * i + c]); high = Math.max(high, Y[3 * i + c]); }
    assert.ok(Math.abs(low) < 1e-12 && Math.abs(high - 10) < 1e-12, `axis ${c}: ${low}..${high}`);
  }
  assert.throws(() => pcaInit([[1, 2], [3, 4]], 7, 3), /needs at least 3 columns/);
  for (const bad of [1, 4, '3', undefined]) assert.throws(() => checkComponents(bad), /n_components must be 2 or 3/);
  assert.throws(() => runUMAP(X300, { nComponents: 4, nEpochs: 1 }), /n_components must be 2 or 3/);
});

test("3D UMAP on the 600 reference cells is as trustworthy as umap-learn's (within 0.02)", { timeout: 300000 }, () => {
  const reference = JSON.parse(readFileSync(dataFile('reference_3d.json'), 'utf8'));
  const { indices } = JSON.parse(readFileSync(dataFile('test_reference.json'), 'utf8'));
  const X = indices.map(row);
  const { Y, init } = runUMAP(X, { nComponents: 3, seed: 0 });
  assert.equal(Y.length, 1800);
  const { trustworthiness } = scoreEmbedding(X, Y, 10, 3);
  console.log(`3D UMAP on 600 cells: trustworthiness ${trustworthiness.toFixed(4)} (umap-learn ${reference.umap.trustworthiness.toFixed(4)}), start: ${init}`);
  assert.ok(Math.abs(trustworthiness - reference.umap.trustworthiness) <= 0.02, `${trustworthiness} vs ${reference.umap.trustworthiness}`);
});
