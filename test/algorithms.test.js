// The registry in src/algorithms.js is data that src/main.js trusts: a tab
// with a missing field or a slider whose default is outside its range would
// only show up as a broken page. These tests check every entry, so adding an
// algorithm is safe as soon as they pass.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { ALGORITHMS, SHARED_PHASES, findAlgorithm } from '../src/algorithms.js';
import { DATA_NAMES } from '../src/data.js';

const isText = (value) => typeof value === 'string' && value.trim().length > 0;
const repoFile = (path) => new URL(`../${path}`, import.meta.url);

test('the registry is a non-empty list, and t-SNE is its first tab', () => {
  assert.ok(Array.isArray(ALGORITHMS) && ALGORITHMS.length > 0);
  assert.equal(ALGORITHMS[0].id, 't-sne', 't-SNE is the tab shown when the URL has no hash');
});

test("index.html starts with the first tab's intro, word for word", () => {
  // The intro is in the HTML so the page does not jump when main.js fills it
  // in. That makes two copies of the text; this keeps them the same.
  const html = readFileSync(repoFile('index.html'), 'utf8');
  assert.ok(html.includes(`<p class="page-intro">${ALGORITHMS[0].intro}</p>`),
    'the .page-intro paragraph in index.html differs from ALGORITHMS[0].intro');
});

test('ids are unique and safe to use as a URL hash', () => {
  const ids = ALGORITHMS.map((entry) => entry.id);
  assert.equal(new Set(ids).size, ids.length, `duplicate id in ${ids}`);
  for (const id of ids) {
    // Lower-case words joined by single hyphens: nothing a URL would escape.
    assert.match(id, /^[a-z0-9]+(-[a-z0-9]+)*$/, `"${id}" is not URL-safe`);
    assert.equal(encodeURIComponent(id), id);
    assert.equal(findAlgorithm(id).id, id);
  }
  assert.equal(findAlgorithm('no-such-tab'), undefined);
});

test('every entry has the required fields', () => {
  for (const entry of ALGORITHMS) {
    const where = `entry "${entry.id}"`;
    assert.ok(isText(entry.label), `${where}: label`);
    assert.ok(isText(entry.intro), `${where}: intro`);
    if ('introAny' in entry) {
      assert.ok(isText(entry.introAny), `${where}: introAny`);
      // The wording for any data must not promise what only PBMC3k has.
      assert.ok(!/blood|by 50 numbers|'s 50 numbers|counts of 500 genes/.test(entry.introAny), `${where}: introAny still speaks of the built-in data`);
    }
    assert.ok(isText(entry.worker) && entry.worker.endsWith('.js'), `${where}: worker`);
    assert.ok(existsSync(repoFile(entry.worker)), `${where}: worker file ${entry.worker} does not exist`);

    assert.ok(Array.isArray(entry.needs) && entry.needs.length > 0, `${where}: needs`);
    for (const name of entry.needs) {
      assert.ok(DATA_NAMES.includes(name), `${where}: needs "${name}", which src/data.js cannot load`);
    }

    assert.ok(Array.isArray(entry.sliders), `${where}: sliders`);
    assert.ok(entry.settings && typeof entry.settings === 'object', `${where}: settings`);
    assert.ok(Number.isInteger(entry.settings.seed), `${where}: settings.seed (runs must be reproducible)`);

    const phases = Object.entries(entry.phases || {});
    assert.ok(phases.length > 0, `${where}: phases`);
    for (const [phase, text] of phases) {
      assert.ok(isText(text), `${where}: phase "${phase}" has no text`);
      assert.ok(!(phase in SHARED_PHASES), `${where}: phase "${phase}" is already a shared phase`);
    }
  }
  for (const text of Object.values(SHARED_PHASES)) assert.ok(isText(text));
});

test('slider defaults are within min and max, and land on a step', () => {
  for (const entry of ALGORITHMS) {
    const ids = entry.sliders.map((slider) => slider.id);
    assert.equal(new Set(ids).size, ids.length, `entry "${entry.id}": duplicate slider id`);

    for (const slider of entry.sliders) {
      const where = `entry "${entry.id}", slider "${slider.id}"`;
      assert.ok(isText(slider.id) && isText(slider.label), `${where}: id and label`);
      for (const key of ['min', 'max', 'step', 'default']) {
        assert.ok(Number.isFinite(slider[key]), `${where}: ${key} must be a number`);
      }
      assert.ok(slider.min < slider.max, `${where}: min must be below max`);
      assert.ok(slider.step > 0, `${where}: step must be positive`);
      assert.ok(slider.default >= slider.min && slider.default <= slider.max,
        `${where}: default ${slider.default} is outside ${slider.min}..${slider.max}`);
      // A range input can only hold min + a whole number of steps; a default
      // in between would be silently moved by the browser.
      const steps = (slider.default - slider.min) / slider.step;
      assert.ok(Math.abs(steps - Math.round(steps)) < 1e-9, `${where}: default is not min + a whole number of steps`);

      if (slider.hints) {
        assert.ok(slider.hints.length > 0 && slider.hints.every((hint) => Number.isFinite(hint.from) && isText(hint.text)), `${where}: hints`);
        assert.ok(slider.hints.every((hint, i) => i === 0 || hint.from > slider.hints[i - 1].from), `${where}: hints must be in rising order`);
        assert.ok(slider.hints[0].from <= slider.min, `${where}: no hint for the smallest value`);
      }
    }
  }
});

test('choices offer at least two options, and the default is one of them', () => {
  for (const entry of ALGORITHMS) {
    const taken = new Set(entry.sliders.map((slider) => slider.id));
    for (const choice of entry.choices || []) {
      const where = `entry "${entry.id}", choice "${choice.id}"`;
      assert.ok(isText(choice.id) && isText(choice.label), `${where}: id and label`);
      assert.ok(!taken.has(choice.id), `${where}: id is already used by another control`);
      taken.add(choice.id);
      assert.ok(Array.isArray(choice.options) && choice.options.length >= 2, `${where}: options`);
      assert.ok(choice.options.every((option) => isText(option.value) && isText(option.label)), `${where}: option value and label`);
      assert.ok(choice.options.some((option) => option.value === choice.default), `${where}: default is not one of the options`);
    }
  }
});

test('toggles have a label, start ticked or unticked, and do not reuse a control id', () => {
  for (const entry of ALGORITHMS) {
    const taken = new Set([...entry.sliders.map((slider) => slider.id), ...(entry.choices || []).map((choice) => choice.id)]);
    for (const toggle of entry.toggles || []) {
      const where = `entry "${entry.id}", toggle "${toggle.id}"`;
      assert.ok(isText(toggle.id) && isText(toggle.label), `${where}: id and label`);
      assert.equal(typeof toggle.default, 'boolean', `${where}: default must be true or false`);
      if ('hint' in toggle) assert.ok(isText(toggle.hint), `${where}: hint`);
      assert.ok(!taken.has(toggle.id), `${where}: id is already used by another control`);
      taken.add(toggle.id);
    }
    if ('ringLabel' in entry) assert.ok(isText(entry.ringLabel), `entry "${entry.id}": ringLabel`);
  }
});

test('readouts and the chart name things that exist', () => {
  for (const entry of ALGORITHMS) {
    // What "outOf" and "length" may point at: a fixed setting or a control.
    const optionNames = new Set([
      ...Object.keys(entry.settings),
      ...entry.sliders.map((slider) => slider.id),
      ...(entry.choices || []).map((choice) => choice.id),
      ...(entry.toggles || []).map((toggle) => toggle.id),
    ]);

    assert.ok(Array.isArray(entry.readouts) && entry.readouts.length > 0, `entry "${entry.id}": readouts`);
    const ids = entry.readouts.map((readout) => readout.id);
    assert.equal(new Set(ids).size, ids.length, `entry "${entry.id}": duplicate readout id`);
    for (const readout of entry.readouts) {
      const where = `entry "${entry.id}", readout "${readout.id}"`;
      assert.ok(isText(readout.id) && isText(readout.label) && isText(readout.field), `${where}: id, label and field`);
      assert.ok(['frame', 'metrics', 'preservation'].includes(readout.from), `${where}: from must be 'frame', 'metrics' or 'preservation'`);
      if ('digits' in readout) assert.ok(Number.isInteger(readout.digits) && readout.digits >= 0, `${where}: digits`);
      if ('outOf' in readout) assert.ok(optionNames.has(readout.outOf), `${where}: outOf "${readout.outOf}" is not a setting or control`);
    }

    // The two scores of src/metrics.js, last and in the same words on every tab.
    assert.deepEqual(entry.readouts.slice(-2).map(({ id, label, from, field }) => ({ id, label, from, field })), [
      { id: 'trust', label: 'Trustworthiness', from: 'metrics', field: 'trustworthiness' },
      { id: 'kept', label: 'Neighbors kept', from: 'preservation', field: 'mean' },
    ], `entry "${entry.id}": the two scores`);

    if (entry.chart) {
      const where = `entry "${entry.id}", chart`;
      assert.ok(isText(entry.chart.field) && isText(entry.chart.label), `${where}: field and label`);
      assert.ok(Number.isInteger(entry.chart.every) && entry.chart.every > 0, `${where}: every`);
      assert.ok(Number.isFinite(entry.settings[entry.chart.length]), `${where}: length must name a numeric setting`);
      if (entry.chart.marker) {
        assert.ok(Number.isFinite(entry.chart.marker.iter) && isText(entry.chart.marker.label), `${where}: marker`);
      }
    }
  }
});
