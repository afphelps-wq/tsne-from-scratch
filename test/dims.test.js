// Frames, scores and state for any number of dimensions (2 or 3): the
// plumbing that lets a later step add 3D pictures without touching the 2D path.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { toRows, squaredDistances, knnIndices, trustworthiness, mulberry32, randn } from '../src/tsne.js';
import { toRowsND, scoreEmbedding, scoreAndReport, nearestNeighbors, knnPreservation } from '../src/metrics.js';
import { assertFlat2D, createRenderer } from '../src/renderer.js';
import { summarize } from '../src/petBridge.js';

// A seeded cloud of N points in D dimensions, as rows.
function cloud(N, D, seed) {
  const rand = mulberry32(seed);
  return Array.from({ length: N }, () => Array.from({ length: D }, () => randn(rand)));
}
const flat = (rows) => Float64Array.from(rows.flat());

test('toRowsND: the same rows as toRows for 2D, and dims numbers per row otherwise', () => {
  const Y = Float64Array.from([1, 2, 3, 4, 5, 6]);
  assert.deepEqual(toRowsND(Y, 2), toRows(Y));
  assert.deepEqual(toRowsND(Y), toRows(Y), 'dims defaults to 2');
  assert.deepEqual(toRowsND(Y, 3), [[1, 2, 3], [4, 5, 6]]);
  assert.deepEqual(toRowsND(Y, 1), [[1], [2], [3], [4], [5], [6]]);
  assert.deepEqual(toRowsND(new Float32Array(0), 3), []);
  assert.throws(() => toRowsND(Float64Array.from([1, 2, 3, 4]), 3), /4 numbers cannot have 3 per cell/);
  assert.throws(() => toRowsND(Y, 0), RangeError);
  assert.throws(() => toRowsND(Y, 2.5), RangeError);
});

test('a 3D picture whose z is 0 scores exactly as its 2D projection', () => {
  const X = cloud(80, 6, 1);
  const picture2 = cloud(80, 2, 2);
  const picture3 = picture2.map(([x, y]) => [x, y, 0]);
  const two = scoreEmbedding(X, flat(picture2), 10);
  const three = scoreEmbedding(X, flat(picture3), 10, 3);
  assert.equal(three.trustworthiness, two.trustworthiness);
  assert.deepEqual(three.preservation, two.preservation);
  assert.equal(three.meanPreservation, two.meanPreservation);
  assert.equal(three.k, 10);
});

test('a hand-made 3D case: a third coordinate that separates what 2D mixes up scores higher', () => {
  // Two groups of 10 cells, far apart in the data. In 2D they lie on top of
  // each other; in 3D the third coordinate pulls them apart, as in the data.
  const X = [];
  const flat2 = [], flat3 = [];
  const rand = mulberry32(7);
  for (let i = 0; i < 20; i++) {
    const group = i < 10 ? 0 : 1;
    X.push([group * 100 + randn(rand), randn(rand), randn(rand)]);
    const x = randn(rand), y = randn(rand);
    flat2.push(x, y);
    flat3.push(x, y, group * 50);
  }
  const two = scoreEmbedding(X, Float64Array.from(flat2), 3);
  const three = scoreEmbedding(X, Float64Array.from(flat3), 3, 3);
  assert.ok(three.trustworthiness > two.trustworthiness, `${three.trustworthiness} > ${two.trustworthiness}`);
  assert.ok(three.meanPreservation > two.meanPreservation, `${three.meanPreservation} > ${two.meanPreservation}`);
  // The 3D scores are the ones computed straight from 3D distances.
  const Dhigh = squaredDistances(X), Dlow = squaredDistances(toRowsND(Float64Array.from(flat3), 3));
  assert.equal(three.trustworthiness, trustworthiness(Dhigh, Dlow, 3));
  assert.deepEqual(three.preservation, knnPreservation(knnIndices(Dhigh, 3), knnIndices(Dlow, 3)));
  assert.deepEqual(three.preservation, knnPreservation(nearestNeighbors(Dhigh, 3), nearestNeighbors(Dlow, 3)));
});

test('scoreAndReport takes dims, and with 2 (the default) posts exactly what it did before', async () => {
  const X = cloud(40, 5, 3);
  const Y2 = flat(cloud(40, 2, 4));
  const run = async (Y, options) => {
    const posted = [];
    await scoreAndReport(X, Y, { checkpoint: async () => true, post: (message) => posted.push(message), k: 5, ...options });
    return posted;
  };
  assert.deepEqual(await run(Y2, {}), await run(Y2, { dims: 2 }));
  const Y3 = flat(cloud(40, 3, 5));
  const three = await run(Y3, { dims: 3 });
  const expected = scoreEmbedding(X, Y3, 5, 3);
  assert.equal(three[0].trustworthiness, expected.trustworthiness);
  assert.deepEqual(three[1].values, new Float32Array(expected.preservation));
});

test('the 2D renderer refuses a 3D frame with a message that says where it belongs', () => {
  assert.doesNotThrow(() => assertFlat2D(2, 'here'));
  assert.throws(() => assertFlat2D(3, 'renderer.js setPositions'), (error) => error instanceof TypeError
    && /renderer\.js setPositions/.test(error.message) && /3 coordinates per point/.test(error.message) && /renderer3d\.js/.test(error.message));
  assert.throws(() => assertFlat2D(undefined, 'x'), TypeError);

  // Through the renderer itself, with a stand-in WebGL context that accepts
  // any call (as in test/rendererStyles.test.js).
  const gl = new Proxy({}, {
    get(target, name) {
      if (typeof name !== 'string') return undefined;
      if (name === name.toUpperCase()) return name;
      if (name === 'getParameter') return () => [1, 64];
      if (/^get(Shader|Program)Parameter$/.test(name)) return () => true;
      if (/^get(Attrib|Uniform)Location$/.test(name)) return (program, location) => location;
      return () => ({});
    },
  });
  const names = ['window', 'getComputedStyle', 'document', 'requestAnimationFrame'];
  const saved = Object.fromEntries(names.map((name) => [name, globalThis[name]]));
  globalThis.window = { devicePixelRatio: 1 };
  globalThis.getComputedStyle = () => ({ getPropertyValue: () => '#ffffff' });
  globalThis.document = { createElement: () => ({ getContext: () => ({ fillRect() {}, getImageData: () => ({ data: [255, 255, 255, 255] }) }) }) };
  globalThis.requestAnimationFrame = () => 0;
  try {
    const renderer = createRenderer({ getContext: () => gl, clientWidth: 100, clientHeight: 100, width: 0, height: 0 });
    assert.doesNotThrow(() => renderer.setPositions(new Float32Array(6)));
    assert.doesNotThrow(() => renderer.setPositions(new Float32Array(6), 2));
    assert.doesNotThrow(() => renderer.fitToData());
    assert.throws(() => renderer.setPositions(new Float32Array(9), 3), /setPositions: this is the 2D renderer, and it was given 3 coordinates per point/);
    assert.doesNotThrow(() => renderer.fitToData(), 'the refused frame never replaced the 2D one');
  } finally {
    for (const name of names) globalThis[name] = saved[name];
  }
});

test("Ellie's snapshot says how many dimensions the picture has, and still holds no position", () => {
  const dataset = {
    name: 'tiny', source: 'upload', n: 4, d: 3, pca: new Float32Array(12), counts: null, loadCounts: null, notes: [],
    labelColumns: [{ name: 'Type', codes: Int32Array.from([0, 0, 1, 1]), categories: ['A', 'B'], colors: ['#000000', '#ffffff'] }],
    activeLabel: 0,
  };
  const base = { id: 't-sne', label: 't-SNE', runId: 1, phase: 'done', options: {}, metrics: null, preservation: null, runtimeMs: 1 };
  const two = summarize({ dataset, tab: { ...base, frame: { type: 'frame', iter: 1, positions: new Float32Array(8), dims: 2 }, positions: Float32Array.from([0, 0, 2, 0, 10, 10, 10, 12]), dims: 2 } });
  assert.equal(two.tab.dims, 2);
  assert.deepEqual(two.tab.frame, { iter: 1 }, 'the frame summary does not repeat dims');
  assert.deepEqual(two.tab.clusters[0], { name: 'A', count: 2, cx: 1, cy: 0, spread: 1 }, '2D clusters as before: no cz');
  assert.equal(summarize({ dataset, tab: { ...base, positions: null } }).tab.dims, 2, 'dims left out: 2');

  const three = summarize({ dataset, tab: { ...base, positions: Float32Array.from([0, 0, 0, 2, 0, 0, 10, 10, 4, 10, 12, 4]), dims: 3 } });
  assert.equal(three.tab.dims, 3);
  assert.deepEqual(three.tab.clusters, [
    { name: 'A', count: 2, cx: 1, cy: 0, cz: 0, spread: 1 },
    { name: 'B', count: 2, cx: 10, cy: 11, cz: 4, spread: 1 },
  ]);
  // A 3D picture read as 2D (or the reverse) does not match the cell count: no clusters, rather than wrong ones.
  assert.deepEqual(summarize({ dataset, tab: { ...base, positions: new Float32Array(12), dims: 2 } }).tab.clusters, []);
  const json = JSON.stringify(three);
  assert.ok(!json.includes('positions'));
});
