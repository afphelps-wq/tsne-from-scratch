// The Compare tab's arithmetic (colors and number formatting) has no DOM in
// it, so it is tested here. Importing src/compare.js in Node also checks that
// the module loads without a browser. (The view itself, with its WebGL
// panels and linked hover, is checked in a browser.)

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { formatRuntime, parseHexColor, rampColor, preservationColors } from '../src/compare.js';

const close = (a, b, tolerance = 1e-12) => assert.ok(Math.abs(a - b) <= tolerance, `${a} is not within ${tolerance} of ${b}`);

test('formatRuntime: tenths of a second below a minute, minutes and seconds above', () => {
  assert.equal(formatRuntime(0), '0.0 s');
  assert.equal(formatRuntime(840), '0.8 s');
  assert.equal(formatRuntime(24130), '24.1 s');
  assert.equal(formatRuntime(59940), '59.9 s');
  assert.equal(formatRuntime(59960), '1 min 0 s', 'never "60.0 s"');
  assert.equal(formatRuntime(66200), '1 min 6 s');
  assert.equal(formatRuntime(125600), '2 min 6 s');
});

test('parseHexColor turns #rrggbb into three numbers from 0 to 1', () => {
  assert.deepEqual(parseHexColor('#000000'), [0, 0, 0]);
  assert.deepEqual(parseHexColor('#ffffff'), [1, 1, 1]);
  assert.deepEqual(parseHexColor(' #FF8000 '), [1, 128 / 255, 0]);
  assert.throws(() => parseHexColor('red'), /"red" is not a #rrggbb color/);
  assert.throws(() => parseHexColor('#fff'), /not a #rrggbb color/);
});

test('rampColor: the stops at their own values, straight-line mixes in between, clamped outside 0..1', () => {
  const stops = [[0, 0, 0], [1, 0, 0], [1, 1, 0]];     // values 0, 0.5 and 1
  assert.deepEqual(rampColor(0, stops), [0, 0, 0]);
  assert.deepEqual(rampColor(0.5, stops), [1, 0, 0]);
  assert.deepEqual(rampColor(1, stops), [1, 1, 0]);
  assert.deepEqual(rampColor(0.25, stops), [0.5, 0, 0]);
  rampColor(0.9, stops).forEach((channel, at) => close(channel, [1, 0.8, 0][at]));
  assert.deepEqual(rampColor(-3, stops), [0, 0, 0]);
  assert.deepEqual(rampColor(7, stops), [1, 1, 0]);
  assert.deepEqual(rampColor(0.5, [[0, 0, 0], [1, 1, 1]]), [0.5, 0.5, 0.5], 'two stops are enough');
});

test('preservationColors: one r, g, b per cell, in the layout renderer.setColors takes', () => {
  const stops = [[0, 0, 0], [1, 1, 1]];
  const colors = preservationColors(Float32Array.from([0, 1, 0.5]), stops);
  assert.ok(colors instanceof Float32Array);
  assert.deepEqual(Array.from(colors), [0, 0, 0, 1, 1, 1, 0.5, 0.5, 0.5]);
  assert.equal(preservationColors(new Float32Array(0), stops).length, 0);
});

test('the scale in style.css is one hue running from light to dark, and visible against the plot', () => {
  const css = readFileSync(new URL('../style.css', import.meta.url), 'utf8');
  const list = css.match(/--preservation-ramp:\s*([^;]+);/)[1];
  const stops = list.split(',').map(parseHexColor);
  assert.ok(stops.length >= 2);

  // Relative luminance (WCAG 2): how light a color is, 0 = black, 1 = white.
  const linear = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  const luminance = ([r, g, b]) => 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b);
  const lightness = stops.map(luminance);
  // A sequential scale must get steadily darker: more neighbors kept, more ink.
  for (let i = 1; i < lightness.length; i++) assert.ok(lightness[i] < lightness[i - 1], `stop ${i} is not darker than stop ${i - 1}`);
  // The lightest stop (0 neighbors kept) must still show on the white plot: contrast of at least 2:1.
  const plot = parseHexColor(css.match(/--plot-background:\s*(#[0-9a-f]{6})/i)[1]);
  const contrast = (luminance(plot) + 0.05) / (lightness[0] + 0.05);
  assert.ok(contrast >= 2, `the lightest stop has contrast ${contrast.toFixed(2)} against the plot`);
  // One hue: blue is the strongest channel of every stop.
  assert.ok(stops.every(([r, g, b]) => b > r && b > g));
});
