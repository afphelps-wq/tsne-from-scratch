// Page entry point: loads the data, builds the controls and the legend,
// starts t-SNE in the worker and draws every frame it sends back.
//
// How this file treats looks: all styling is in style.css. This file only
// adds and removes classes, with one exception for values that are data
// rather than design. Each legend swatch's color (from data/meta.json) and
// the tooltip's position (from the mouse) are handed to CSS as custom
// properties: --swatch-color, --tooltip-x, --tooltip-y.

import { createRenderer } from './renderer.js';
import { createKlChart } from './klChart.js';

/**********************************************
 *                 Settings                   *
 **********************************************/

// One line per slider: change a number here, or add a line to add a control.
// `id` is also the name of the option sent to the worker. A slider marked
// `auto: true` gets an "Auto" checkbox; while it is ticked the option is left
// out, so tsne.js picks the value itself.
const SLIDERS = [
  { id: 'perplexity', label: 'Perplexity', min: 5, max: 50, step: 1, default: 30 },
  { id: 'learningRate', label: 'Learning rate', min: 10, max: 500, step: 5, default: 55, auto: true },
  { id: 'lateExaggeration', label: 'Cluster tightness (exaggeration)', min: 1, max: 30, step: 0.5, default: 1 },
];

// The line of text under a slider, chosen by the slider's value: the last
// entry whose `from` the value has reached. Keyed by slider id; a slider with
// no entry here gets no hint.
//
// The lateExaggeration texts name three values worth knowing: 1, 4 and 30.
// Only 1 itself is standard t-SNE, so the second text takes over at the next
// step up, and the third from 11, which is where a value becomes nearer to 30
// than to 4 (as a ratio). With this slider above 1, the KL readout and chart
// go up after iteration 250. That is expected: see lateStepOptions in worker.js.
const SLIDER_HINTS = {
  lateExaggeration: [
    { from: 1, text: '1 = standard t-SNE' },
    { from: 1.5, text: 'about 4 = UMAP-like' },
    { from: 11, text: '30+ = very tight clusters' },
  ],
};

// One entry per either/or choice, drawn as a row of buttons with one pressed
// in. As with SLIDERS, `id` is the name of the option sent to the worker;
// `default` is the value of the option that starts selected.
const CHOICES = [
  {
    id: 'init',
    label: 'Start from',
    default: 'random',
    options: [
      { value: 'random', label: 'Random' },
      { value: 'pca', label: 'PCA' },
    ],
  },
];

const ITERATIONS = 1000;
// The iteration at which step() in tsne.js drops exaggeration from 12 to 1.
// It is step()'s exaggerationIters default, so it must match tsne.js.
const EXAGGERATION_ITERS = 250;
const KL_EVERY = 25;            // the worker sends a new KL value this often; must match worker.js
const SEED = 42;
const RESTART_DELAY_MS = 300;   // wait this long after the last slider movement before restarting

// The text shown for each phase the worker reports.
const STATUS_TEXT = {
  neighbors: 'Computing neighbors...',
  initial: 'Starting layout (PCA)',
  optimizing: 'Optimizing the layout...',
  paused: 'Paused',
  scoring: 'Scoring the result...',
  done: 'Done',
  stopped: 'Stopped',
};
const RUNNING_PHASES = ['neighbors', 'initial', 'optimizing', 'scoring'];

// The dashed vertical line on the KL chart, and the text beside it.
const KL_CHART_MARKER = { iter: EXAGGERATION_ITERS, label: 'early exaggeration ends' };

/**********************************************
 *      Every DOM lookup, in one place        *
 **********************************************/

const dom = {
  canvas: document.querySelector('.plot-canvas'),
  errorBanner: document.querySelector('.error-banner'),
  statusText: document.querySelector('.status-text'),
  iteration: document.querySelector('.iteration-value'),
  kl: document.querySelector('.kl-value'),
  trust: document.querySelector('.trust-value'),
  klChart: document.querySelector('.kl-chart'),
  sliderList: document.querySelector('.slider-list'),
  choiceList: document.querySelector('.choice-list'),
  pauseButton: document.querySelector('.pause-button'),
  restartButton: document.querySelector('.restart-button'),
  legendList: document.querySelector('.legend-list'),
  tooltip: document.querySelector('.tooltip'),
};

/**********************************************
 *                   State                    *
 **********************************************/

let renderer = null;
let klChart = null;           // the KL-over-time chart in the status panel
let worker = null;
let meta = null;              // contents of data/meta.json
let runId = 0;                // id of the run the page currently wants
let phase = 'idle';           // last phase the worker reported
let restartTimer = null;      // pending debounced restart
const sliders = {};           // id -> { input, output, autoBox, hint } for the generated controls
const choices = {};           // id -> the radio inputs of a generated choice, one per option

init().catch(showError);

async function init() {
  renderer = createRenderer(dom.canvas);            // throws if WebGL is unavailable
  renderer.enableInteraction({ onHover: showTooltip });
  klChart = createKlChart(dom.klChart, { iterations: ITERATIONS, marker: KL_CHART_MARKER });
  window.addEventListener('resize', () => { renderer.resize(); klChart.resize(); });
  new ResizeObserver(() => renderer.resize()).observe(dom.canvas);   // layout changes without a window resize
  new ResizeObserver(() => klChart.resize()).observe(dom.klChart);

  buildSliders();
  buildChoices();

  const [loadedMeta, values] = await Promise.all([loadMeta(), loadValues()]);
  meta = loadedMeta;
  if (values.length !== meta.n * meta.d) {
    throw new Error(`data/pca50.bin holds ${values.length} numbers, but meta.json says ${meta.n} x ${meta.d}.`);
  }
  renderer.setColors(pointColors(meta));
  buildLegend(meta);

  worker = new Worker('src/worker.js', { type: 'module' });   // module: worker.js imports tsne.js
  worker.onmessage = onWorkerMessage;
  worker.onerror = (event) => showError(new Error(event.message || 'The background worker could not start.'));
  worker.postMessage({ type: 'data', n: meta.n, d: meta.d, values });

  dom.restartButton.addEventListener('click', start);
  dom.pauseButton.addEventListener('click', () => {
    worker.postMessage({ type: phase === 'paused' ? 'resume' : 'pause' });
  });
  dom.restartButton.disabled = false;

  start();
}


/**********************************************
 *                  Loading                   *
 **********************************************/

// Paths are relative to index.html, so the page works from any folder,
// including https://<user>.github.io/<repo>/.
async function loadValues() {
  const response = await fetch('data/pca50.bin');
  if (!response.ok) throw new Error(`Could not load data/pca50.bin (HTTP ${response.status}).`);
  return new Float32Array(await response.arrayBuffer());   // N x D numbers, row after row
}

// Fetch meta.json and check it against the data contract (data/README.md).
async function loadMeta() {
  const response = await fetch('data/meta.json');
  if (!response.ok) throw new Error(`Could not load data/meta.json (HTTP ${response.status}).`);
  const m = await response.json();

  const whole = (v) => Number.isInteger(v) && v > 0;
  if (!whole(m.n) || !whole(m.d)) throw new Error('meta.json: n and d must be positive integers.');
  if (!Array.isArray(m.labels) || m.labels.length !== m.n) throw new Error(`meta.json: expected ${m.n} labels.`);
  if (!Array.isArray(m.labelNames) || !Array.isArray(m.colors) || m.colors.length !== m.labelNames.length) {
    throw new Error('meta.json: labelNames and colors must be lists of the same length.');
  }
  if (!m.labels.every((code) => Number.isInteger(code) && code >= 0 && code < m.labelNames.length)) {
    throw new Error('meta.json: every label must be a code into labelNames.');
  }
  if (!m.colors.every((color) => /^#[0-9a-f]{6}$/i.test(color))) {
    throw new Error('meta.json: every color must look like #rrggbb.');
  }
  return m;
}

// r, g, b (0..1) for every cell, looked up from its label's "#rrggbb" color.
function pointColors({ n, labels, colors }) {
  const palette = colors.map((hex) => [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16) / 255));
  const rgb = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) rgb.set(palette[labels[i]], 3 * i);
  return rgb;
}


/**********************************************
 *            Talking to the worker           *
 **********************************************/

// Sending 'start' is also how a run in progress is cancelled: the worker
// drops the old run, and the new runId makes this page ignore any of the old
// run's messages that are still on their way.
function start() {
  clearTimeout(restartTimer);
  if (!worker) return;            // a slider was moved before the data finished loading
  runId += 1;
  hideError();
  dom.iteration.textContent = '–';
  dom.kl.textContent = '–';
  dom.trust.textContent = '–';
  klChart.reset();                // a new run: an empty chart
  renderer.setAutoFit(true);      // a new run: follow the data until the user takes over
  worker.postMessage({
    type: 'start', runId, iterations: ITERATIONS, seed: SEED, ...sliderValues(), ...choiceValues(),
  });
}

// A control changed. Restart, but not on every pixel of a slider drag: wait
// until the controls have been still for RESTART_DELAY_MS.
function restartSoon() {
  clearTimeout(restartTimer);
  restartTimer = setTimeout(start, RESTART_DELAY_MS);
}

function onWorkerMessage({ data: message }) {
  if (message.runId !== runId) return;              // left over from a replaced run
  switch (message.type) {
    case 'status':
      showPhase(message.phase);
      break;
    case 'frame':
      renderer.setPositions(message.positions);
      if (renderer.getView().autoFit) renderer.fitToData();
      renderer.draw();
      dom.iteration.textContent = `${message.iter} / ${ITERATIONS}`;
      if (message.kl !== null) {
        dom.kl.textContent = message.kl.toFixed(3);
        // The worker repeats the last KL on the frames in between, so only
        // these frames carry a new value: one chart point for each.
        if (message.iter % KL_EVERY === 0 || message.iter === ITERATIONS) klChart.add(message.iter, message.kl);
      }
      break;
    case 'metrics':
      dom.trust.textContent = `${message.trustworthiness.toFixed(3)} (k = ${message.k})`;
      break;
    case 'error':
      showError(new Error(message.message));
      break;
  }
}


/**********************************************
 *                 Controls                   *
 **********************************************/

// Build one slider (with its hint and its "Auto" checkbox, if it has them)
// per SLIDERS entry.
function buildSliders() {
  for (const config of SLIDERS) {
    const inputId = `slider-${config.id}`;

    const label = element('label', 'slider-label', config.label);
    label.htmlFor = inputId;
    const output = element('output', 'slider-value');
    output.htmlFor = inputId;

    const input = element('input', 'slider-input');
    Object.assign(input, { id: inputId, type: 'range', min: config.min, max: config.max, step: config.step });
    input.value = config.default;     // after min and max, or the browser clamps it to 0..100
    input.addEventListener('input', () => { showSliderValue(config.id); restartSoon(); });

    const header = element('div', 'slider-header');
    header.append(label, output);
    const row = element('div', 'slider');
    row.append(header, input);

    let hint = null;
    if (SLIDER_HINTS[config.id]) {
      hint = element('p', 'slider-hint');
      hint.id = `${inputId}-hint`;
      input.setAttribute('aria-describedby', hint.id);   // read out along with the slider
      row.append(hint);
    }

    let autoBox = null;
    if (config.auto) {
      autoBox = element('input', 'slider-auto-input');
      Object.assign(autoBox, { type: 'checkbox', checked: true });
      autoBox.addEventListener('change', () => { showSliderValue(config.id); restartSoon(); });
      const autoLabel = element('label', 'slider-auto');
      autoLabel.append(autoBox, 'Auto');
      row.append(autoLabel);
    }

    sliders[config.id] = { input, output, autoBox, hint };
    dom.sliderList.append(row);
    showSliderValue(config.id);
  }
}

function showSliderValue(id) {
  const { input, output, autoBox, hint } = sliders[id];
  const isAuto = Boolean(autoBox && autoBox.checked);
  input.disabled = isAuto;
  output.textContent = isAuto ? 'auto' : input.value;
  if (hint) hint.textContent = hintFor(SLIDER_HINTS[id], Number(input.value));
}

// The text of the last hint whose `from` the value has reached.
function hintFor(hints, value) {
  let text = '';
  for (const hint of hints) {
    if (value >= hint.from) text = hint.text;
  }
  return text;
}

// { perplexity: 30 }, plus learningRate: 55 only when its "Auto" box is unticked.
function sliderValues() {
  const values = {};
  for (const [id, { input, autoBox }] of Object.entries(sliders)) {
    if (!(autoBox && autoBox.checked)) values[id] = Number(input.value);
  }
  return values;
}

// Build one segmented control per CHOICES entry: a group of radio buttons,
// one per option. style.css hides the round buttons and draws their labels
// as the segments, so the keyboard and screen readers still get real radios.
function buildChoices() {
  for (const config of CHOICES) {
    const labelId = `choice-${config.id}-label`;
    const label = element('span', 'choice-label', config.label);
    label.id = labelId;

    const options = element('div', 'choice-options');
    choices[config.id] = config.options.map((option) => {
      const input = element('input', 'choice-input');
      Object.assign(input, {
        id: `choice-${config.id}-${option.value}`,
        type: 'radio',
        name: `choice-${config.id}`,     // radios that share a name: picking one unpicks the others
        value: option.value,
        checked: option.value === config.default,
      });
      input.addEventListener('change', restartSoon);
      const optionLabel = element('label', 'choice-option', option.label);
      optionLabel.htmlFor = input.id;
      options.append(input, optionLabel);
      return input;
    });

    const group = element('div', 'choice');
    group.setAttribute('role', 'radiogroup');
    group.setAttribute('aria-labelledby', labelId);
    group.append(label, options);
    dom.choiceList.append(group);
  }
}

// { init: 'pca' }: the value of the selected option of every choice.
function choiceValues() {
  const values = {};
  for (const [id, inputs] of Object.entries(choices)) {
    values[id] = inputs.find((input) => input.checked).value;
  }
  return values;
}


/**********************************************
 *                Page updates                *
 **********************************************/

function showPhase(next) {
  phase = next;
  dom.statusText.textContent = STATUS_TEXT[next] || next;
  dom.pauseButton.disabled = !(RUNNING_PHASES.includes(next) || next === 'paused');
  dom.pauseButton.textContent = next === 'paused' ? 'Resume' : 'Pause';
}

// Errors go in the banner at the top of the page, where they can be seen.
function showError(error) {
  phase = 'error';
  dom.errorBanner.textContent = error.message;
  dom.errorBanner.classList.remove('is-hidden');
  dom.statusText.textContent = 'Stopped by an error';
  dom.pauseButton.disabled = true;
  dom.pauseButton.textContent = 'Pause';
}

function hideError() {
  dom.errorBanner.classList.add('is-hidden');
}

function buildLegend({ labelNames, colors }) {
  dom.legendList.replaceChildren(...labelNames.map((name, code) => {
    const item = element('li', 'legend-item');
    item.style.setProperty('--swatch-color', colors[code]);    // data, not design (see the top of this file)
    item.append(element('span', 'legend-swatch'), element('span', 'legend-name', name));
    return item;
  }));
}

// Called by the renderer at most once per frame: the point under the mouse
// (or null) and where the mouse is.
function showTooltip(index, clientX, clientY) {
  if (index === null || !meta) {
    dom.tooltip.classList.add('is-hidden');
    return;
  }
  dom.tooltip.textContent = meta.labelNames[meta.labels[index]];
  dom.tooltip.style.setProperty('--tooltip-x', `${clientX}px`);
  dom.tooltip.style.setProperty('--tooltip-y', `${clientY}px`);
  dom.tooltip.classList.toggle('is-flipped', clientX > window.innerWidth / 2);   // keep it inside the window
  dom.tooltip.classList.remove('is-hidden');
}

// A new element with a class and, optionally, text.
function element(tag, className, text = '') {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}
