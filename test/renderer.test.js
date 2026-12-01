// The renderer's view math is plain arithmetic with no WebGL in it, so it can
// be tested in Node. (The drawing itself is checked in a browser with
// renderer-demo.html.)

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boundingBox, fitView, canvasToData, zoomViewAt, panView, findNearest } from '../src/renderer.js';
import { mulberry32 } from '../src/tsne.js';

const close = (a, b, tolerance = 1e-9) => assert.ok(Math.abs(a - b) <= tolerance, `${a} is not within ${tolerance} of ${b}`);

// Where a data point lands on the canvas: the inverse of canvasToData, written out separately.
const dataToCanvas = (view, x, y, width, height) => ({
  x: width / 2 + (x - view.centerX) * view.pixelsPerUnit,
  y: height / 2 - (y - view.centerY) * view.pixelsPerUnit,
});

test('boundingBox finds the extent, and refuses empty or non-finite input', () => {
  assert.deepEqual(boundingBox(new Float32Array([1, 5, -2, 7, 4, -3])), { minX: -2, maxX: 4, minY: -3, maxY: 7 });
  assert.equal(boundingBox(new Float32Array(0)), null);
  assert.equal(boundingBox(null), null);
  assert.equal(boundingBox(new Float32Array([NaN, NaN])), null);
  assert.equal(boundingBox(new Float32Array([0, 0, Infinity, 1])), null);
});

test('fitView centers the box, leaves 5% on every side and keeps the aspect ratio', () => {
  const box = { minX: -50, maxX: 50, minY: -30, maxY: 30 };   // 100 wide, 60 tall

  // Square canvas: width is the tight axis. 100 units fill 90% of 640 pixels.
  let view = fitView(box, 640, 640, 0.05);
  assert.deepEqual([view.centerX, view.centerY], [0, 0]);
  close(view.pixelsPerUnit, 576 / 100);
  close(dataToCanvas(view, -50, 0, 640, 640).x, 32);          // left edge of the box is 5% (32 px) in
  close(dataToCanvas(view, 50, 0, 640, 640).x, 608);
  assert.ok(60 * view.pixelsPerUnit < 576, 'the other axis has room to spare');

  // Wide, short canvas: now height is the tight axis.
  view = fitView(box, 1000, 200, 0.05);
  close(view.pixelsPerUnit, 180 / 60);
  close(dataToCanvas(view, 0, 30, 1000, 200).y, 10);          // top edge is 5% (10 px) down

  // A box off to one side is centered.
  view = fitView({ minX: 10, maxX: 20, minY: 100, maxY: 105 }, 300, 300, 0.05);
  assert.deepEqual([view.centerX, view.centerY], [15, 102.5]);

  // Degenerate boxes still give a usable, finite view.
  assert.equal(fitView({ minX: 3, maxX: 3, minY: 4, maxY: 4 }, 300, 300, 0.05).pixelsPerUnit, 1);
  close(fitView({ minX: 0, maxX: 0, minY: 0, maxY: 10 }, 300, 300, 0.05).pixelsPerUnit, 27);
});

test('zoomViewAt keeps the data point under the cursor under the cursor', () => {
  const rng = mulberry32(9);
  let worst = 0;
  for (let trial = 0; trial < 2000; trial++) {
    const width = 100 + rng() * 1500, height = 100 + rng() * 1500;
    const view = { centerX: (rng() - 0.5) * 200, centerY: (rng() - 0.5) * 200, pixelsPerUnit: 10 ** (rng() * 6 - 2) };
    const x = rng() * width, y = rng() * height;                 // the cursor
    const factor = 10 ** (rng() * 2 - 1);                         // 0.1x to 10x

    const before = canvasToData(view, x, y, width, height);
    const zoomed = zoomViewAt(view, x, y, width, height, factor);

    close(zoomed.pixelsPerUnit, view.pixelsPerUnit * factor, view.pixelsPerUnit * factor * 1e-12);
    // Where is that same data point drawn now? It must still be at the cursor.
    const after = dataToCanvas(zoomed, before.x, before.y, width, height);
    worst = Math.max(worst, Math.hypot(after.x - x, after.y - y));
  }
  assert.ok(worst < 1e-6, `the anchored point drifted ${worst} pixels`);
});

test('zoomViewAt at the center changes only the scale; away from it, the center moves toward the cursor', () => {
  const view = { centerX: 5, centerY: -2, pixelsPerUnit: 4 };
  assert.deepEqual(zoomViewAt(view, 200, 150, 400, 300, 2), { centerX: 5, centerY: -2, pixelsPerUnit: 8 });

  // Cursor at the right edge, zooming in 2x: the cursor's data x is 5 + 200/4 = 55,
  // and it must stay at the right edge, so the new center is 55 - 200/8 = 30.
  const zoomed = zoomViewAt(view, 400, 150, 400, 300, 2);
  assert.deepEqual(zoomed, { centerX: 30, centerY: -2, pixelsPerUnit: 8 });
});

test('zooming in and back out by the same amount returns to the start', () => {
  const view = { centerX: 1.5, centerY: 2.5, pixelsPerUnit: 3 };
  const back = zoomViewAt(zoomViewAt(view, 37, 211, 640, 480, 3.7), 37, 211, 640, 480, 1 / 3.7);
  close(back.centerX, view.centerX);
  close(back.centerY, view.centerY);
  close(back.pixelsPerUnit, view.pixelsPerUnit);
});

test('panView moves the picture with the pointer', () => {
  const view = { centerX: 0, centerY: 0, pixelsPerUnit: 4 };
  const before = canvasToData(view, 100, 100, 400, 400);
  const panned = panView(view, 40, -20);                          // drag 40 px right, 20 px up
  assert.deepEqual(panned, { centerX: -10, centerY: -5, pixelsPerUnit: 4 });
  // The data point that was under (100, 100) is now under (140, 80).
  assert.deepEqual(dataToCanvas(panned, before.x, before.y, 400, 400), { x: 140, y: 80 });
});

test('findNearest returns the closest point, or null beyond the radius', () => {
  //                             0      1      2       3
  const xy = new Float32Array([0, 0, 10, 0, 10, 10, -5, 2]);
  assert.equal(findNearest(xy, 9, 1, 8), 1);
  assert.equal(findNearest(xy, 9, 9, 8), 2);
  assert.equal(findNearest(xy, -4, 2, 8), 3);
  assert.equal(findNearest(xy, 100, 100, 8), null);               // nothing within 8
  assert.equal(findNearest(xy, 0, -8, 8), 0);                     // exactly on the radius counts
  assert.equal(findNearest(xy, 0, -8.01, 8), null);
  assert.equal(findNearest(xy, 5, 0, 8), 0);                      // a tie goes to the lower index
  assert.equal(findNearest(null, 0, 0, 8), null);
  assert.equal(findNearest(new Float32Array(0), 0, 0, 8), null);
});

test('findNearest agrees with sorting every distance, on random points', () => {
  const rng = mulberry32(4);
  const N = 2638;
  const xy = Float32Array.from({ length: 2 * N }, () => rng() * 100 - 50);
  for (let trial = 0; trial < 200; trial++) {
    const x = rng() * 120 - 60, y = rng() * 120 - 60, radius = rng() * 3;
    const ranked = Array.from({ length: N }, (_, i) => [Math.hypot(xy[2 * i] - x, xy[2 * i + 1] - y), i])
      .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const expected = ranked[0][0] <= radius ? ranked[0][1] : null;
    assert.equal(findNearest(xy, x, y, radius), expected);
  }
});
