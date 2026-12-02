// The decision and the words of "Color by neighbor preservation"
// (src/coloring.js): pure functions, no DOM.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { coloringOf, keptText, preservationTitle, WAITING_NOTE, NOT_SCORED_NOTE } from '../src/coloring.js';
import { ALGORITHMS, SHARED_PHASES } from '../src/algorithms.js';

const SCORES = { values: Float32Array.from([0.4, 1, 0]), mean: 0.4667, k: 10 };

test('coloringOf: unticked, the cells show their labels and nothing is said, scored or not', () => {
  for (const preservation of [null, SCORES]) {
    for (const phase of ['idle', 'starting', 'optimizing', 'paused', 'done', 'error']) {
      assert.deepEqual(coloringOf({ wanted: false, preservation, phase }), { byPreservation: false, note: '' });
    }
  }
});

test('coloringOf: ticked, a scored run is colored by its scores', () => {
  // The scores arrive during the scoring phase, just before 'done': from that
  // moment on, whatever the phase.
  for (const phase of ['scoring', 'done', 'paused']) {
    assert.deepEqual(coloringOf({ wanted: true, preservation: SCORES, phase }), { byPreservation: true, note: '' });
  }
});

test('coloringOf: ticked, a run without scores keeps its label colors and says why', () => {
  // Every phase a tab of the registry can be in, and the page's own.
  const phases = new Set(['idle', 'starting', 'error', ...Object.keys(SHARED_PHASES)]);
  for (const entry of ALGORITHMS) for (const phase of Object.keys(entry.phases)) phases.add(phase);
  assert.ok(phases.has('done') && phases.has('paused') && phases.has('scoring'));
  for (const phase of phases) {
    const { byPreservation, note } = coloringOf({ wanted: true, preservation: null, phase });
    assert.equal(byPreservation, false, phase);
    // Only a run that has finished can be said to have no scores for good.
    assert.equal(note, phase === 'done' ? NOT_SCORED_NOTE : WAITING_NOTE, phase);
  }
  assert.notEqual(WAITING_NOTE, NOT_SCORED_NOTE);
});

test('keptText: the share of neighbors a cell kept, as a count out of k', () => {
  assert.equal(keptText(0.4, 10), '4 of 10 neighbors kept');
  assert.equal(keptText(0, 10), '0 of 10 neighbors kept');
  assert.equal(keptText(1, 10), '10 of 10 neighbors kept');
  // The page gets the values as 32-bit floats: 0.7 arrives as 0.699999988...
  assert.equal(keptText(Float32Array.of(0.7)[0], 10), '7 of 10 neighbors kept');
  assert.equal(keptText(Float32Array.of(2 / 3)[0], 9), '6 of 9 neighbors kept');
});

test('preservationTitle: the mean with three decimals, as the readout and the Compare table print it', () => {
  assert.equal(preservationTitle(0.2084), 'Neighbors kept (mean 0.208)');
  assert.equal(preservationTitle(1), 'Neighbors kept (mean 1.000)');
  // The readout's own format, from the registry: same digits.
  for (const entry of ALGORITHMS) {
    const kept = entry.readouts.find((readout) => readout.id === 'kept');
    assert.equal(kept.digits, 3, entry.id);
    assert.equal(preservationTitle(0.2084), `${kept.label} (mean ${(0.2084).toFixed(kept.digits)})`);
  }
});

test('index.html has what main.js looks up for it, and the two checkboxes ask the same question', () => {
  const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
  for (const name of ['preservation-legend', 'plot-color-toggle', 'plot-color-hint', 'legend-wait', 'compare-color-toggle', 'ramp-legend']) {
    assert.equal(html.split(`${name}`).length > 1, true, `index.html has no .${name}`);
  }
  const labels = [...html.matchAll(/<input class="toggle-input (?:plot|compare)-color-toggle"[^>]*>([^<]+)<\/label>/g)].map((match) => match[1]);
  assert.deepEqual(labels, ['Color by neighbor preservation', 'Color by neighbor preservation']);
  // Both scales are drawn from the same custom property.
  const css = readFileSync(new URL('../style.css', import.meta.url), 'utf8');
  assert.equal(html.split('class="ramp-legend-bar"').length - 1, 2, 'one bar in each scale');
  assert.match(css, /\.ramp-legend-bar\s*\{[^}]*var\(--preservation-ramp\)/);
});
