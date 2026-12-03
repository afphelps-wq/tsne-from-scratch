// The 3D plot's box, gridlines and label placement (src/grid3d.js), and the
// grid as renderer3d.js draws it (against the recording stand-in context of
// test/renderer3d.test.js, rebuilt small here).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  niceStep, niceTicks, formatTick, dataBox, boxSphere, farSides, sideValue,
  gridLineVertices, boxEdgeVertices, gridVertexCapacity, labelEdges, readableAngle, GRID_VERTEX_FLOATS,
} from '../src/grid3d.js';

const close = (a, b, tolerance = 1e-9) => assert.ok(Math.abs(a - b) <= tolerance, `${a} is not within ${tolerance} of ${b}`);

test('niceStep: 1, 2 or 5 times a power of ten', () => {
  assert.equal(niceStep(35, 5), 5);       // 7 -> 5
  assert.equal(niceStep(10, 5), 2);
  assert.equal(niceStep(1, 5), 0.2);
  assert.equal(niceStep(100, 5), 20);
  assert.equal(niceStep(0.07, 5), 0.01);  // 0.014 -> 0.01
  assert.equal(niceStep(0, 5), 1, 'no span: a step of 1, never 0 or NaN');
  assert.equal(niceStep(NaN, 5), 1);
});

test('niceTicks: round values inside the range, inclusive, with the decimals the labels need', () => {
  assert.deepEqual(niceTicks(-20, 15, 5), { values: [-20, -15, -10, -5, 0, 5, 10, 15], step: 5, decimals: 0 });
  assert.deepEqual(niceTicks(-18.3, 16.9, 5).values, [-15, -10, -5, 0, 5, 10, 15]);
  const small = niceTicks(0.1, 0.9, 5);
  assert.equal(small.decimals, 1);
  assert.deepEqual(small.values, [0.2, 0.4, 0.6, 0.8], 'no 0.6000000000000001');
  assert.ok(niceTicks(-1e-12, 1, 5).values.every((v) => !Object.is(v, -0)), 'never a "-0" label');
});

test('formatTick uses a real minus sign', () => {
  assert.equal(formatTick(-5, 0), '−5');
  assert.equal(formatTick(2.5, 1), '2.5');
  assert.equal(formatTick(0, 0), '0');
});

test('dataBox: min and max per axis, padded; flat axes widened; null for no or non-finite points', () => {
  const xyz = Float32Array.from([0, 0, 0, 10, -4, 2, 5, 6, 1]);
  const box = dataBox(xyz, 3, 0.1);
  assert.deepEqual(box.min.map((v) => +v.toFixed(6)), [-1, -5, -0.2]);
  assert.deepEqual(box.max.map((v) => +v.toFixed(6)), [11, 7, 2.2]);
  const flat = dataBox(Float32Array.from([0, 3, 0, 20, 3, 0]), 2, 0);
  close(flat.max[1] - flat.min[1], 2, 1e-6);   // 10% of the longest side (20)
  close(flat.max[2] - flat.min[2], 2, 1e-6);
  close((flat.max[1] + flat.min[1]) / 2, 3, 1e-6);
  assert.equal(dataBox(null, 0), null);
  assert.equal(dataBox(Float32Array.from([0, NaN, 0]), 1), null);
  assert.equal(dataBox(Float32Array.from([0, Infinity, 0]), 1), null);
});

test('boxSphere: the center and half the diagonal', () => {
  const s = boxSphere({ min: [0, 0, 0], max: [2, 4, 4] });
  assert.deepEqual(s, { x: 1, y: 2, z: 2, radius: 3 });
});

test('farSides: the wall away from the eye on each axis', () => {
  const box = { min: [-1, -1, -1], max: [1, 1, 1] };
  assert.deepEqual(farSides(box, [5, 2, -3]), [0, 0, 1]);
  assert.deepEqual(farSides(box, [-5, -2, 3]), [1, 1, 0]);
});

test('gridLineVertices: one line per tick on each of the two walls that tick crosses, lying in the far wall', () => {
  const box = { min: [0, 0, 0], max: [10, 20, 30] };
  const ticks = [[0, 5, 10], [0, 10, 20], [0, 10, 20, 30]];
  const far = [1, 0, 1];
  const out = new Float32Array(gridVertexCapacity(ticks) * GRID_VERTEX_FLOATS);
  const n = gridLineVertices(out, box, ticks, far, 1);
  assert.equal(n, 2 * 2 * (3 + 3 + 4), 'each tick list is used on two walls');
  for (let v = 0; v < n; v += 2) {
    const a = out.subarray(v * 4, v * 4 + 4), b = out.subarray(v * 4 + 4, v * 4 + 8);
    // Both ends share two coordinates, one of which is a far wall's plane.
    const same = [0, 1, 2].filter((k) => a[k] === b[k]);
    assert.equal(same.length, 2, 'a line runs along exactly one axis');
    assert.ok(same.some((k) => a[k] === sideValue(box, k, far[k])), 'and lies on a far wall');
    assert.equal(a[3], 0, 'along starts at 0');
    close(b[3], Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]), 1e-4);   // dash 1: along = length
  }
});

test('boxEdgeVertices: the nine edges of the three far walls, none twice, all solid', () => {
  const box = { min: [0, 0, 0], max: [1, 1, 1] };
  const out = new Float32Array(18 * GRID_VERTEX_FLOATS);
  const n = boxEdgeVertices(out, box, [1, 0, 1]);
  assert.equal(n, 18);
  const keys = new Set();
  for (let v = 0; v < n; v += 2) {
    const a = [...out.subarray(v * 4, v * 4 + 3)], b = [...out.subarray(v * 4 + 4, v * 4 + 7)];
    keys.add(JSON.stringify([a, b].sort()));
    assert.equal(out[v * 4 + 3], 0); assert.equal(out[v * 4 + 7], 0);
    // An edge of a far wall: at least one coordinate is held at a far side.
    assert.ok([0, 1, 2].some((k) => a[k] === b[k] && a[k] === sideValue(box, k, [1, 0, 1][k])));
  }
  assert.equal(keys.size, 9);
});

test('labelEdges: x and z on the near edges of the floor; y on the leftmost upright edge that is not the back corner', () => {
  const box = { min: [0, 0, 0], max: [1, 1, 1] };
  const far = [0, 0, 0];          // eye at high x, y, z: the far walls are the min ones, the floor is y = 0
  const screenX = (x, y, z) => x - z;      // pretend: more z is further left
  const [ex, ey, ez] = labelEdges(box, far, screenX);
  assert.deepEqual(ex, [0, 0, 1], 'x labels: floor (y = 0), near z (1)');
  assert.deepEqual(ez, [1, 0, 0], 'z labels: floor, near x (1)');
  // Candidates (not the back corner x = 0, z = 0): (0, 1) at -1, (1, 0) at 1, (1, 1) at 0. Leftmost: (0, 1).
  assert.deepEqual(ey, [0, 0, 1]);
});

test('readableAngle keeps text upright', () => {
  close(readableAngle(0, 0, 1, 0), 0);
  close(readableAngle(1, 0, 0, 0), 0, 1e-12);
  close(readableAngle(0, 0, 0, 1), Math.PI / 2);
  close(readableAngle(0, 1, 0, 0), Math.PI / 2);
  close(readableAngle(0, 0, -1, 1), -Math.PI / 4);
});
