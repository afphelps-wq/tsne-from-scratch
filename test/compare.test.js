// The Compare tab's arithmetic (colors and number formatting) has no DOM in
// it, so it is tested here. Importing src/compare.js in Node also checks that
// the module loads without a browser. (The view itself, with its WebGL
// panels and linked hover, is checked in a browser.)

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { formatRuntime, parseHexColor, rampColor, preservationColors, panelState, runSummary, HELD_TEXT } from '../src/compare.js';
import { ALGORITHMS, SHARED_PHASES } from '../src/algorithms.js';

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

/**********************************************
 *   What a panel shows for its tab's run     *
 **********************************************/

// A t-SNE run part-way through its iterations, as main.js describes it.
const RUNNING = {
  label: 't-SNE', unavailable: null, error: null, held: false, connected: true,
  phase: 'optimizing', statusText: 'Optimizing the layout...', progress: '420 / 1000', hasPicture: true,
};
const NBSP = ' ';

test('panelState: a run that is counting up shows its picture and, over it, only the count', () => {
  assert.deepEqual(panelState(RUNNING), {
    kind: 'running', picture: true, message: 'Optimizing the layout...', action: '', status: `420${NBSP}/${NBSP}1000`,
  });
  // The count is held together by no-break spaces: it must not wrap inside.
  assert.equal(panelState(RUNNING).status.includes(' '), false);
  assert.equal(panelState({ ...RUNNING, progress: '0 / 150' }).status, `0${NBSP}/${NBSP}150`);
});

test('panelState: a run that is not counting says what it is doing', () => {
  // Scoring: the count stands at its end, which would say nothing.
  const scoring = panelState({ ...RUNNING, phase: 'scoring', statusText: 'Scoring the result...', progress: '1000 / 1000' });
  assert.equal(scoring.kind, 'running');
  assert.equal(scoring.status, 'Scoring the result...');
  // Before the first frame there is no picture: the box says it, with no button.
  const neighbors = panelState({ ...RUNNING, phase: 'neighbors', statusText: 'Computing neighbors...', progress: '', hasPicture: false });
  assert.deepEqual(neighbors, { kind: 'running', picture: false, message: 'Computing neighbors...', action: '', status: 'Computing neighbors...' });
  // Still fetching its data: connected, no phase from the worker yet.
  const loading = panelState({ ...RUNNING, phase: 'idle', statusText: 'Loading data...', progress: '', hasPicture: false });
  assert.equal(loading.kind, 'running');
  assert.equal(loading.message, 'Loading data...');
  assert.equal(loading.action, '');
});

test('panelState: finished, paused, waiting for memory, not run, failed, and not possible', () => {
  assert.deepEqual(panelState({ ...RUNNING, phase: 'done', statusText: 'Done', progress: '1000 / 1000' }),
    { kind: 'finished', picture: true, message: '', action: '', status: '' });
  assert.deepEqual(panelState({ ...RUNNING, phase: 'paused', statusText: 'Paused' }),
    { kind: 'paused', picture: true, message: 'Paused', action: '', status: `Paused 420${NBSP}/${NBSP}1000` });
  assert.equal(panelState({ ...RUNNING, phase: 'paused', statusText: 'Paused', progress: '' }).status, 'Paused');
  // Held back for memory: with no picture the box says why in full; over an
  // earlier run's picture, the short form.
  assert.deepEqual(panelState({ ...RUNNING, held: true, phase: 'idle', progress: '', hasPicture: false }),
    { kind: 'waiting', picture: false, message: HELD_TEXT, action: '', status: 'Waiting for memory' });
  assert.equal(panelState({ ...RUNNING, held: true, phase: 'done' }).picture, true);
  assert.equal(panelState({ ...RUNNING, held: true, phase: 'done' }).status, 'Waiting for memory');
  // Never started on this data: a button that runs it here.
  assert.deepEqual(panelState({ ...RUNNING, connected: false, phase: 'idle', progress: '', hasPicture: false }),
    { kind: 'notRun', picture: false, message: 'Not run yet.', action: 'Run t-SNE', status: '' });
  // Failed: no picture even if frames had arrived, and the button opens its tab.
  assert.deepEqual(panelState({ ...RUNNING, error: 'out of memory', phase: 'error' }),
    { kind: 'failed', picture: false, message: 'Stopped by an error: out of memory', action: 'Open t-SNE', status: '' });
  // The data cannot run it: its reason, and nothing to press. This wins over everything else.
  assert.deepEqual(panelState({ ...RUNNING, unavailable: 'ZIFA needs raw counts.', error: 'x', held: true }),
    { kind: 'unavailable', picture: false, message: 'ZIFA needs raw counts.', action: '', status: '' });
});

test('panelState: every phase of every algorithm in the registry gets a kind and something to say', () => {
  for (const entry of ALGORITHMS) {
    for (const [phase, statusText] of Object.entries({ ...entry.phases, ...SHARED_PHASES })) {
      const state = panelState({ ...RUNNING, label: entry.label, phase, statusText, progress: '3 / 9' });
      const expected = phase === 'done' ? 'finished' : phase === 'paused' ? 'paused' : 'running';
      assert.equal(state.kind, expected, `${entry.id}, ${phase}`);
      assert.equal(state.status === '', phase === 'done', `${entry.id}, ${phase}: only a finished run has nothing over its picture`);
    }
  }
});

test('runSummary: where the runs stand, in one sentence', () => {
  assert.equal(runSummary(['notRun', 'notRun', 'notRun', 'notRun']), '4 not run yet.');
  assert.equal(runSummary(['running', 'finished', 'running', 'finished']), '2 running, 2 finished.');
  assert.equal(runSummary(['finished', 'finished', 'finished', 'finished']), '4 finished.');
  assert.equal(runSummary(['running', 'paused', 'waiting', 'finished', 'failed', 'notRun', 'unavailable']),
    '1 running, 1 paused, 1 waiting for memory, 1 finished, 1 stopped by an error, 1 not run yet, 1 not possible with this data.');
  assert.equal(runSummary([]), '');
  // Every kind panelState can return has words here.
  for (const kind of ['unavailable', 'failed', 'notRun', 'waiting', 'finished', 'paused', 'running']) {
    assert.match(runSummary([kind]), /^1 [a-z ]+\.$/, kind);
  }
});

