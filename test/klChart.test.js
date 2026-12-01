// The KL chart's math (data -> pixel coordinates) is plain arithmetic with no
// canvas in it, so it can be tested in Node. Importing src/klChart.js here
// also checks that the module loads without a DOM. (The drawing itself is
// checked in a browser, on the page.)

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { plotArea, axisTop, toPixel, config } from '../src/klChart.js';

const close = (a, b, tolerance = 1e-9) => assert.ok(Math.abs(a - b) <= tolerance, `${a} is not within ${tolerance} of ${b}`);

// A 400 x 120 canvas with room for labels on every side: the plot area is
// 300 wide and 80 tall, with its top-left corner at (40, 20).
const margin = { top: 20, right: 60, bottom: 20, left: 40 };
const area = plotArea(400, 120, margin);

test('plotArea is the canvas minus its margins, and never collapses', () => {
  assert.deepEqual(area, { left: 40, top: 20, width: 300, height: 80 });
  // A canvas smaller than its margins still gives a 1 x 1 area, not a negative one.
  assert.deepEqual(plotArea(50, 10, margin), { left: 40, top: 20, width: 1, height: 1 });
});

test('axisTop is the largest KL plus headroom, and 1 when there is nothing to show', () => {
  const points = [{ iter: 25, kl: 4 }, { iter: 50, kl: 5 }, { iter: 75, kl: 2 }];
  close(axisTop(points, 1.1), 5.5);
  close(axisTop(points.slice(0, 1), 1.1), 4.4);
  assert.equal(axisTop([], 1.1), 1);
  assert.equal(axisTop([{ iter: 25, kl: 0 }], 1.1), 1, 'all zeros: still a usable axis');
  assert.ok(config.headroom > 1, 'the default headroom leaves space above the line');
});

test('toPixel puts the corners of the data on the corners of the plot area', () => {
  assert.deepEqual(toPixel(0, 0, 1000, 5, area), { x: 40, y: 100 });        // origin: bottom left
  assert.deepEqual(toPixel(1000, 0, 1000, 5, area), { x: 340, y: 100 });    // last iteration: bottom right
  assert.deepEqual(toPixel(0, 5, 1000, 5, area), { x: 40, y: 20 });         // top of the Y axis: top left
  assert.deepEqual(toPixel(1000, 5, 1000, 5, area), { x: 340, y: 20 });     // top right
});

test('toPixel is linear in between: iteration 250 of 1000 is a quarter of the way across', () => {
  const p = toPixel(250, 2.5, 1000, 5, area);
  close(p.x, 40 + 300 / 4);
  close(p.y, 20 + 80 / 2);
});

test('later iterations are further right, and a larger KL is higher up', () => {
  const earlier = toPixel(100, 3, 1000, 5, area);
  const later = toPixel(125, 3, 1000, 5, area);
  const higher = toPixel(100, 4, 1000, 5, area);
  assert.ok(later.x > earlier.x);
  assert.equal(later.y, earlier.y);
  assert.ok(higher.y < earlier.y, 'canvas y grows downward');
  assert.equal(higher.x, earlier.x);
});

test('with headroom, the largest KL in a series lands below the top edge and inside the area', () => {
  const points = [{ iter: 25, kl: 4.2 }, { iter: 50, kl: 3.1 }, { iter: 1000, kl: 1.2 }];
  const maxKl = axisTop(points, config.headroom);
  for (const { iter, kl } of points) {
    const { x, y } = toPixel(iter, kl, 1000, maxKl, area);
    assert.ok(x >= area.left && x <= area.left + area.width);
    assert.ok(y > area.top && y <= area.top + area.height);
  }
});
