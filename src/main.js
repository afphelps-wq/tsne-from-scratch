// Page entry point: a tab bar with one tab per algorithm, and one shared plot.
//
// Which tabs exist, and everything that is specific to one algorithm (its
// worker, the data it needs, its sliders, its status texts, its readouts), is
// declared in src/algorithms.js. This file turns those entries into a page
// and knows nothing about any particular algorithm.
//
// What the tabs work on: one Dataset (src/dataset.js), `currentDataset`. It
// starts as the built-in PBMC3k cells. Every tab's worker gets its 'data'
// message from it, and the colors, the legend and the tooltip come from its
// active label column. setDataset() swaps it for another one: every tab is
// then reset and is sent the new data the next time it is opened.
//
// The other way to color the cells: "Color by neighbor preservation", a
// checkbox in the legend panel (and the same one on the Compare tab; the
// two are kept in step). Each worker scores its finished picture and posts,
// per cell, the share of its nearest neighbors the picture kept. With the
// box ticked, a tab whose current run has been scored shows those numbers
// on a color scale, with the scale as its legend; a tab whose run is still
// going keeps the label colors until its scores arrive (showColoring).
//
// How the tabs share the page
//   - One WebGL renderer and one canvas. Each tab keeps its last frame, its
//     camera (pan and zoom), its readouts and its controls; showing a tab
//     re-uploads its positions and colors (about 50 KB), so a switch is instant.
//   - One Worker per tab, created the first time the tab is opened and sent
//     only the parts of the dataset its registry entry lists in `needs`. Leaving a tab
//     for another algorithm's sends its worker 'pause'; coming back sends
//     'resume'. So among the algorithm tabs only the one on screen uses the
//     CPU, and a tab you return to carries on where it stopped.
//   - The URL hash is the tab's id (index.html#t-sne), so a tab can be linked
//     to and the browser's back button steps through the tabs visited.
//   - After the algorithms' tabs comes one that is not an algorithm:
//     "Compare" (src/compare.js). It shows every tab's picture side by side,
//     and while it is on screen EVERY tab counts as on screen: a run that
//     was going when the visitor came here goes on, one that was paused
//     because its tab was hidden resumes, and "Run all" (or a panel's own
//     button) starts the ones that have not run. Each panel shows its tab's
//     latest frame as it arrives. Compare has no worker and no state of its
//     own: this file hands it what each tab holds (compareEntry). Opening an
//     algorithm's tab from here pauses the others again.
//     Several runs at once need several times the memory: on this tab a run
//     only starts if it fits beside the ones already going (fitsAlongside in
//     src/limits.js); otherwise it waits for one of them to end (pump).
//
// When a worker is terminated: only when it has failed. A worker that threw
// an uncaught error may be in any state, so the next Restart terminates it and
// builds a fresh one. Otherwise a worker lives as long as the page:
//   - Restart sends 'start' to the same worker. Every worker cancels its old
//     run itself when a new one arrives, and can keep what is still valid
//     (t-SNE keeps its neighbor matrix when the perplexity has not changed,
//     which saves about 3 s).
//   - Hiding a tab (behind another algorithm's) pauses its worker but does
//     not terminate it, so the run can resume. The cost is memory: a paused t-SNE run holds its two N x N
//     matrices (112 MB at N = 2,638) until it is resumed and finishes. A
//     finished run holds nothing that large. That is acceptable for the
//     handful of tabs this page has; if it stops being, terminate the workers
//     of hidden tabs in leave() and start their runs again in comeBack().
//
// How this file treats looks: all styling is in style.css. This file only
// adds and removes classes, with one exception for values that are data
// rather than design. Each legend swatch's color (from the dataset) and
// the tooltip's position (from the mouse) are handed to CSS as custom
// properties: --swatch-color, --tooltip-x, --tooltip-y.

import { createRenderer, STYLE } from './renderer.js';
import { createRenderer3D } from './renderer3d.js';
import { createKlChart } from './klChart.js';
import { ALGORITHMS, SHARED_PHASES, unmetRequirement, choiceValue } from './algorithms.js';
import {
  builtinDataset, checkDataset, capabilities, ensureCounts, dataMessage,
  labelColors, setActiveLabel as chooseLabel, activeColumn, cellText, describeDataset,
} from './dataset.js';
import {
  datasetShape, sliderLimit, limitSettings, scoringK, memoryBudget, memoryProblem, estimateMemory, fitsAlongside,
} from './limits.js';
import { createCompare, preservationColors, readRamp, panelState, runSummary } from './compare.js';
import { coloringOf, keptText, preservationTitle } from './coloring.js';
import { createPetBridge, petWanted, summarize, wakeEllie, downloadsText, PET_HELP_URL } from './petBridge.js';

/**********************************************
 *                 Settings                   *
 **********************************************/

// Everything about an algorithm (sliders, iterations, seed, status texts) is
// in src/algorithms.js. Only what belongs to the page as a whole is here.
const RESTART_DELAY_MS = 300;   // wait this long after the last slider movement before restarting
const BLANK = '–';              // a readout with nothing to show yet
const NO_POINTS = new Float32Array(0);   // what the plot shows for a tab that has no frame yet

// The buttons of the dataset bar, left to right. `showFor` says for which
// datasets a button is there; `run` is what pressing it does.
const DATASET_ACTIONS = [
  { id: 'upload', label: 'Use your own data', showFor: () => true, run: openUpload },
  { id: 'builtin', label: 'Back to PBMC3k', showFor: (ds) => ds.source !== 'builtin', run: backToBuiltin },
];

// The "Color by" option that is not a label column: every cell the same color.
const NO_LABEL_OPTION = { value: -1, text: 'One color (no labels)' };

// The one tab that is not an algorithm. Its id is its URL hash, like theirs.
const COMPARE = {
  id: 'compare',
  label: 'Compare',
  intro: 'Every tab\'s picture, side by side: runs go on here, all at once, and each picture moves as its run does. A finished picture is scored the same way for every algorithm, against the same numbers per cell, so the rows of the table can be compared. Hover a cell to find it in every picture.',
};

/**********************************************
 *      Every DOM lookup, in one place        *
 **********************************************/

const dom = {
  datasetTitle: document.querySelector('.dataset-title'),
  datasetDetail: document.querySelector('.dataset-detail'),
  datasetActions: document.querySelector('.dataset-actions'),
  topReadoutName: document.querySelector('.top-readout-name'),     // the top bar's copy of the dataset's name
  topReadoutCells: document.querySelector('.top-readout-cells'),   // ... and of its number of cells
  tabBar: document.querySelector('.tab-bar'),
  tabNote: document.querySelector('.tab-note'),
  tabPanel: document.querySelector('.tab-panel'),
  intro: document.querySelector('.page-intro'),
  layout: document.querySelector('.layout'),
  compareView: document.querySelector('.compare-view'),
  compareGrid: document.querySelector('.compare-grid'),
  compareRunAll: document.querySelector('.compare-run-all'),       // starts every algorithm that has not run on this data
  compareSummary: document.querySelector('.compare-summary'),     // where the runs stand, in a sentence
  compareColorToggle: document.querySelector('.compare-color-toggle'),
  compareLegendList: document.querySelector('.compare-legend-list'),
  rampLegend: document.querySelector('.ramp-legend'),
  metricsBody: document.querySelector('.metrics-body'),
  metricsCaption: document.querySelector('.metrics-caption'),
  scoringK: document.querySelectorAll('.scoring-k'),     // every place the Compare tab prints the scores' neighborhood size
  plotHintWhat: document.querySelector('.plot-hint-what'),
  plotHint2d: document.querySelector('.plot-hint-2d'),     // how to move a 2D picture
  plotHint3d: document.querySelector('.plot-hint-3d'),     // how to move a 3D one
  autoRotate: document.querySelector('.auto-rotate'),       // the "Auto-rotate" row, shown for a 3D picture
  autoRotateInput: document.querySelector('.auto-rotate-input'),
  compareLinkToggle: document.querySelector('.compare-link-toggle'),   // "Link 3D cameras" on the Compare tab
  canvas: document.querySelector('.plot-canvas'),
  errorBanner: document.querySelector('.error-banner'),
  statusText: document.querySelector('.status-text'),
  statusNote: document.querySelector('.status-note'),
  readouts: document.querySelector('.readouts'),
  chart: document.querySelector('.kl-chart'),
  sliderList: document.querySelector('.slider-list'),
  choiceList: document.querySelector('.choice-list'),
  toggleList: document.querySelector('.toggle-list'),
  pauseButton: document.querySelector('.pause-button'),
  restartButton: document.querySelector('.restart-button'),
  legendTitle: document.querySelector('.legend-title'),
  legendList: document.querySelector('.legend-list'),
  colorBy: document.querySelector('.color-by'),
  colorBySelect: document.querySelector('.color-by-select'),
  datasetNotes: document.querySelector('.dataset-notes'),
  datasetNotesList: document.querySelector('.dataset-notes-list'),
  preservationLegend: document.querySelector('.preservation-legend'),   // the color scale, in place of the list
  plotColorToggle: document.querySelector('.plot-color-toggle'),        // "Color by neighbor preservation"
  plotColorHint: document.querySelector('.plot-color-hint'),            // what ticking it shows
  legendWait: document.querySelector('.legend-wait'),                   // in the hint's place: why ticking it has changed nothing yet
  legendRing: document.querySelector('.legend-ring'),
  legendRingText: document.querySelector('.legend-ring-text'),
  tooltip: document.querySelector('.tooltip'),
  // The upload dialog's elements, handed to src/upload.js as they are.
  upload: {
    dialog: document.querySelector('.upload-dialog'),
    closeButton: document.querySelector('.upload-close'),
    dropZone: document.querySelector('.drop-zone'),
    fileInput: document.querySelector('.file-input'),
    folderInput: document.querySelector('.folder-input'),
    sampleButton: document.querySelector('.sample-button'),
    sampleList: document.querySelector('.sample-list'),
    recognized: document.querySelector('.recognized-list'),
    problems: document.querySelector('.upload-problems'),
    previewSection: document.querySelector('.upload-preview'),
    previewSummary: document.querySelector('.preview-summary'),
    tableControls: document.querySelector('.table-controls'),
    previewTable: document.querySelector('.preview-table'),
    roleList: document.querySelector('.role-list'),
    labelSection: document.querySelector('.upload-labels'),
    labelChoices: document.querySelector('.label-choices'),
    sizeSection: document.querySelector('.upload-size'),
    sizeText: document.querySelector('.size-text'),
    sizeControls: document.querySelector('.size-controls'),
    error: document.querySelector('.upload-error'),
    progressList: document.querySelector('.progress-list'),
    loadButton: document.querySelector('.load-button'),
    cancelButton: document.querySelector('.cancel-button'),
  },
};

/**********************************************
 *                   State                    *
 **********************************************/

let renderer = null;
let rendererDims = 2;         // what the renderer on the plot draws: 2 (renderer.js) or 3 (renderer3d.js)
let canvasObserver = null;    // the ResizeObserver on the plot canvas (moved to a fresh canvas when the renderer is swapped)
let autoRotate = false;       // the "Auto-rotate" box: one answer for every tab's 3D picture
let pet = null;               // the link to Ellie, the elephant pet (src/petBridge.js); quiet when the pet is not running
let currentDataset = null;    // the Dataset (src/dataset.js) every tab works on; null until PBMC3k has loaded
let cellColors = null;        // Float32Array(3N): r, g, b of every cell, from the dataset's active label column
let byPreservation = false;   // is "Color by neighbor preservation" ticked? One answer for the plot and the Compare tab
let ramp = null;              // the preservation color scale as [r, g, b] stops, read from style.css on first use
let labelTitle = dom.legendTitle.textContent;     // the legend's heading while the cells show their labels
let active = null;            // the algorithm tab on screen, or null while the Compare tab is
const tabs = new Map();       // algorithm id -> that tab's state, in registry order
const tabButtons = [];        // every button of the tab bar, left to right (the algorithms', then Compare's)
let compare = null;           // the Compare view (src/compare.js)
let compareButton = null;     // its button in the tab bar
let comparing = false;        // is the Compare tab on screen?
let upload = null;            // the upload panel (src/upload.js), made the first time it is opened
const datasetButtons = new Map();   // id of a DATASET_ACTIONS entry -> its button

// Everything one tab remembers while another is on screen.
function newTab(config) {
  return {
    config,                   // its entry in src/algorithms.js
    button: null,             // its button in the tab bar
    opened: false,            // shown at least once? From then on its controls exist
    connected: false,         // has it asked for the current dataset's data? (false again after setDataset)
    unavailable: null,        // why the current dataset cannot run this tab (a sentence), or null
    worker: null,
    broken: false,            // the worker threw an uncaught error: Restart replaces it
    dataMessage: null,        // the 'data' message its worker is sent (kept for a replacement worker)
    runId: 0,                 // id of the run this tab currently wants
    options: {},              // the options of that run: settings + slider and choice values
    phase: 'idle',            // last phase the worker reported
    statusText: 'Loading data...',
    note: null,               // a line the worker has to say about this run (status messages' `note`), or null
    error: null,              // text for the error banner, or null
    positions: null,          // the last frame: Float32Array(dims * N)
    dims: 2,                  // coordinates per cell in `positions` (the last frame's dims: 2 or 3)
    colors: null,             // Float32Array(3N): the current run's neighbor-preservation colors, made when first shown; null for the shared label colors
    styles: null,             // Uint8Array(N) of renderer STYLE values from the worker, or null: every cell a dot
    views: {},                // dims -> the camera when the tab was last on screen with pictures of that many dimensions (renderer.getView())
    chart: null,              // its line chart (src/klChart.js), if the entry has one
    chartBacklog: [],         // chart points that arrived while the tab was hidden
    sliders: {},              // id -> { input, output, autoBox, hints, hint, config, limitNote, wanted } for the generated controls
    choices: {},              // id -> the radio inputs of a generated choice, one per option
    toggles: {},              // id -> the checkbox of a generated toggle
    sliderRows: [],           // the generated DOM, swapped into the panels when the tab is shown.
    choiceGroups: [],         //   The nodes themselves hold the values, so nothing is copied
    toggleRows: [],           //   back and forth on a switch.
    readoutRows: [],
    readoutValues: {},        // readout id -> its <dd>
    restartTimer: null,       // pending debounced restart
    startWhenShown: false,    // a run was asked for while the tab was hidden (or while it had to wait: `held`)
    resumeWhenShown: false,   // leaving the tab paused its run
    held: false,              // on the Compare tab: its run is waiting for another to end and free its memory
    memoryBytes: 0,           // what the current run was estimated to need when it started (estimateMemory)
    // For the Compare tab:
    clockStart: null,         // when the current run last started or resumed computing (performance.now()), or null
    elapsedMs: 0,             // time the current run has spent computing so far, pauses not counted
    lastMetrics: null,        // the current run's 'metrics' message, once it has arrived
    lastPreservation: null,   // the current run's 'preservation' message
    lastFrame: null,          // the current run's latest 'frame' message, for Ellie (pet/)
  };
}

init().catch(showPageError);

async function init() {
  if (ALGORITHMS.length === 0) throw new Error('src/algorithms.js lists no algorithms.');
  renderer = makeRenderer(2);                        // throws if WebGL is unavailable
  window.addEventListener('resize', () => { renderer.resize(); resizeChart(); });
  canvasObserver = new ResizeObserver(() => renderer.resize());
  canvasObserver.observe(dom.canvas);                 // layout changes without a window resize
  // Auto-rotate is never turned on for a visitor who asks for less motion
  // (renderer3d.js checks too): the box says so rather than doing nothing.
  const reducedMotion = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
  if (reducedMotion && reducedMotion.matches) {
    dom.autoRotateInput.disabled = true;
    dom.autoRotate.title = 'Off: this device asks for reduced motion.';
  }
  dom.autoRotateInput.addEventListener('change', () => {
    autoRotate = dom.autoRotateInput.checked;
    if (rendererDims === 3) renderer.setAutoRotate(autoRotate);
  });
  new ResizeObserver(resizeChart).observe(dom.chart);

  buildDatasetBar();
  buildTabBar();
  acceptDroppedFiles();
  installTestHook();
  let storage = null;
  try { storage = window.localStorage; } catch { /* blocked */ }
  const ellie = setUpEllieButton(storage);
  const petEvents = { onSettings: (s) => ellie?.settings(s), onClose: () => ellie?.settings(null) };
  pet = createPetBridge(petSnapshot, petWanted(window.location, storage) ? petEvents : { ...petEvents, enabled: false });
  compare = createCompare({
    view: dom.compareView,
    grid: dom.compareGrid,
    tableBody: dom.metricsBody,
    colorToggle: dom.compareColorToggle,
    cellLegend: dom.compareLegendList,
    rampLegend: dom.rampLegend,
    algorithms: ALGORITHMS.map(({ id, label }) => ({ id, label })),
    onRun: runFromPanel,                             // a panel's button: run that algorithm here
    onHover: showTooltip,
    linkToggle: dom.compareLinkToggle,
  });
  dom.compareRunAll.addEventListener('click', runAll);
  // "Color by neighbor preservation": the legend panel's checkbox and the
  // Compare tab's are one setting. (compare.js listens to its own checkbox
  // as well, to redraw its panels.)
  dom.plotColorToggle.addEventListener('change', () => setColorMode(dom.plotColorToggle.checked));
  dom.compareColorToggle.addEventListener('change', () => setColorMode(dom.compareColorToggle.checked));
  dom.restartButton.addEventListener('click', () => restart(active));
  dom.pauseButton.addEventListener('click', () => {
    active.worker.postMessage({ type: active.phase === 'paused' ? 'resume' : 'pause' });
  });

  window.addEventListener('hashchange', () => {
    activate(tabFromHash());
    revealTab();
  });
  const first = tabFromHash();
  activate(first);                                   // the tab's controls appear at once, before any download

  // PBMC3k. Its counts wait until the ZIFA tab is opened, unless that is the
  // tab the visitor landed on: then they are fetched side by side with the rest.
  const landedOnCounts = first !== COMPARE && (first.config.requires || []).includes('counts');
  try {
    const builtin = await builtinDataset({ withCounts: landedOnCounts });
    if (currentDataset === null) setDataset(builtin);   // unless the visitor's own data arrived first
  } catch (error) {
    if (currentDataset !== null) return;                 // their data is on screen: PBMC3k not loading does not matter
    for (const tab of tabs.values()) fail(tab, error);   // no data: no tab can run, and each one says why
    if (comparing) refreshCompare();
  }
}


/**********************************************
 *                   Tabs                     *
 **********************************************/

// One button per registry entry, then the Compare tab's. The markup follows
// the WAI-ARIA tabs pattern: a tablist of tabs, exactly one of them
// aria-selected, all of them controlling the one tab panel.
function buildTabBar() {
  for (const config of ALGORITHMS) {
    const tab = newTab(config);
    tab.button = tabButton(config, () => activate(tab));
    tabs.set(config.id, tab);
  }
  compareButton = tabButton(COMPARE, showCompare);

  // Arrow keys, Home and End move the focus along the tab bar. They do not
  // open the tab they land on (Enter or Space does, as on any button),
  // because opening a tab for the first time starts a download and a
  // computation: stepping past three tabs should not start three.
  dom.tabBar.addEventListener('keydown', (event) => {
    const at = tabButtons.indexOf(document.activeElement);
    if (at < 0) return;
    const last = tabButtons.length - 1;
    const target = {
      ArrowRight: at === last ? 0 : at + 1,          // wraps around at the ends
      ArrowLeft: at === 0 ? last : at - 1,
      Home: 0,
      End: last,
    }[event.key];
    if (target === undefined) return;
    event.preventDefault();                          // Home and End would scroll the page
    tabButtons[target].focus();
  });
}

// One button of the tab bar, for { id, label }. `open` shows its tab.
function tabButton({ id, label }, open) {
  const button = element('button', 'tab', label);
  button.type = 'button';
  button.id = `tab-${id}`;
  button.setAttribute('role', 'tab');
  button.setAttribute('aria-selected', 'false');
  button.setAttribute('aria-controls', dom.tabPanel.id);
  button.tabIndex = -1;                              // only the selected tab is a Tab-key stop
  // Changing the hash is what switches tabs (see the hashchange listener in
  // init), so a click, a link and the back button all take the same path.
  // open() is called as well for the one case that changes no hash: the
  // first tab clicked while the URL has no hash yet still equals itself.
  // A tab the current dataset cannot run (aria-disabled) does nothing.
  button.addEventListener('click', () => {
    if (button.getAttribute('aria-disabled') === 'true') return;
    location.hash = id;
    open();
  });
  tabButtons.push(button);
  dom.tabBar.append(button);
  return button;
}

// Mark one button of the tab bar as the selected tab.
function selectTabButton(selected) {
  for (const button of tabButtons) {
    button.setAttribute('aria-selected', String(button === selected));
    button.tabIndex = button === selected ? 0 : -1;
  }
  dom.tabPanel.setAttribute('aria-labelledby', selected.id);
}

// A link elsewhere on the page can name a tab (the Results section's
// "Compare all four" is index.html#compare). The tab is opened by the
// hashchange above; this brings the playground into view if the link was
// followed from a part of the page where the tab bar cannot be seen.
function revealTab() {
  const id = location.hash.slice(1);
  if (id !== COMPARE.id && !tabs.has(id)) return;    // a section link: the browser scrolls to it by itself
  const { top, bottom } = dom.tabBar.getBoundingClientRect();
  if (bottom < 0 || top > window.innerHeight) dom.tabBar.scrollIntoView({ block: 'start' });
}

// The tab the URL names (an algorithm's state, or COMPARE); the first tab
// the dataset can run when it names one that it cannot; and the tab already
// on screen when the hash is empty or names something that is not a tab.
function tabFromHash() {
  const id = location.hash.slice(1);
  if (id === COMPARE.id) return COMPARE;
  const named = tabs.get(id);
  if (named) return named.unavailable ? firstAvailableTab() : named;
  // Not a tab's name: the page's own section links (#playground and the
  // like) change the hash too. They must not switch tabs, so the tab on
  // screen stays; on a first visit that is the first tab.
  if (comparing) return COMPARE;
  return active || firstAvailableTab();
}

// The first tab the current dataset can run. (There always is one: t-SNE
// asks for nothing a dataset could lack.)
function firstAvailableTab() {
  for (const tab of tabs.values()) if (!tab.unavailable) return tab;
  return tabs.values().next().value;
}

// Put a tab on screen. The tab that was there is paused and remembered.
function activate(tab) {
  if (tab === COMPARE) { showCompare(); return; }
  if (tab === active || tab.unavailable) return;
  if (comparing) {
    comparing = false;                               // coming back from the Compare tab:
    compare.hide();                                  // its view goes, the one-plot layout returns
    dom.layout.classList.remove('is-hidden');
    showTooltip(null);
    // The Compare tab let every run go on. Among the algorithm tabs only the
    // one on screen computes: the others wait, as if their tab had been left.
    for (const other of tabs.values()) if (other !== tab) park(other);
  } else if (active) {
    leave(active);
  }
  active = tab;

  if (!tab.opened) {
    tab.opened = true;
    buildControls(tab);                              // before any download, so the controls appear at once
    buildReadouts(tab);
  }
  applyLimits(tab);                                  // sliders stop where this dataset's size says they must
  show(tab);
  pet?.notify('tab');
  if (!tab.connected) connect(tab);                  // its first time with this dataset
  else comeBack(tab);
}

// A tab is going out of view behind another algorithm's: remember its camera
// and stop its work.
function leave(tab) {
  tab.views[rendererDims] = renderer.getView();      // the renderer's own kind of view (2D or 3D)
  park(tab);
}

// A tab's run has to wait, because its tab is no longer on screen: pause it,
// to be resumed when the tab is shown again (comeBack).
function park(tab) {
  if (tab.restartTimer !== null) {                   // a slider was moved a moment ago:
    clearTimeout(tab.restartTimer);                  // do not start that run behind the user's back,
    tab.restartTimer = null;
    tab.startWhenShown = true;                       // start it when they return
  }
  if (tab.worker && isRunning(tab)) {
    tab.worker.postMessage({ type: 'pause' });       // the run stops at its next checkpoint
    tab.resumeWhenShown = true;
  }
  // A run the user paused themselves is not "running": it stays paused.
}

// May this tab's run compute right now? Its own tab is on screen, or the
// Compare tab is, which shows every tab's picture.
function onScreen(tab) {
  return comparing || tab === active;
}

// A tab that has been open before is back on screen (by itself, or as a
// panel of the Compare tab): carry on.
function comeBack(tab) {
  if (tab.startWhenShown) {
    start(tab);
  } else if (tab.resumeWhenShown) {
    tab.resumeWhenShown = false;
    tab.worker.postMessage({ type: 'resume' });
  }
}

// Put the Compare tab on screen. The algorithm tab that was there keeps its
// camera for when it is next shown, and its run is NOT paused: here every
// tab counts as on screen, so the runs that were waiting for theirs carry on.
function showCompare() {
  if (comparing) return;
  if (active) {
    active.views[rendererDims] = renderer.getView();
    active = null;
  }
  comparing = true;
  selectTabButton(compareButton);
  dom.intro.textContent = COMPARE.intro;
  dom.errorBanner.classList.add('is-hidden');        // a tab's error belongs to that tab; its panel here says so
  dom.layout.classList.add('is-hidden');
  showTooltip(null);
  for (const tab of tabs.values()) comeBack(tab);    // resume what leaving a tab paused; start what was waiting to start
  refreshCompare();
  pet?.notify('tab');
}

// Hand the Compare view what every tab has to show right now, and bring the
// "Run all" button and the summary line up to date.
function refreshCompare() {
  const entries = [...tabs.values()].map(compareEntry);
  compare.show({ cellColors, entries });
  dom.compareRunAll.disabled = !currentDataset || !entries.some((entry) => entry.kind === 'notRun');
  dom.compareSummary.textContent = currentDataset ? runSummary(entries.map((entry) => entry.kind)) : '';
}

// The Ellie button in the top bar (src/petBridge.js wakeEllie): starts Ellie
// through ellie://wake if she is installed, or walks her back in if she is
// already connected, and says which happened in a popover under the button.
// While she is connected the popover also holds her switches (for now, "Let
// Ellie see Downloads"), which she sends on connect and after every change.
// Returns { settings(s) } for the bridge to report what Ellie sent.
function setUpEllieButton(storage) {
  const button = document.querySelector('.ellie-button');
  const status = document.querySelector('.ellie-status');
  if (!button || !status) return null;
  let hideTimer = null;
  let message = [];            // the popover's first line, as nodes or strings
  let settings = null;         // Ellie's switches, or null while she is not connected

  // The Downloads switch: built once, shown only while Ellie is connected.
  const settingsBox = document.createElement('div');
  settingsBox.className = 'ellie-settings';
  const label = document.createElement('label');
  label.className = 'ellie-switch';
  const box = document.createElement('input');
  box.type = 'checkbox';
  box.addEventListener('change', () => {
    pet?.set('seeDownloads', box.checked);
    note.textContent = 'Asking Ellie…';
  });
  label.append(box, ' Let Ellie see Downloads');
  const note = document.createElement('p');
  note.className = 'ellie-note';
  settingsBox.append(label, note);

  function render() {
    status.replaceChildren(...message);
    if (settings) {
      box.checked = Boolean(settings.seeDownloads);
      note.textContent = downloadsText(settings);
      status.append(settingsBox);
    }
  }

  const show = (lines, ms) => {
    clearTimeout(hideTimer);
    message = lines.map((line) => (typeof line === 'string' ? Object.assign(document.createElement('p'), { textContent: line }) : line));
    render();
    status.hidden = false;
    // With the switches showing, it stays open until a click elsewhere.
    if (ms && !settings) hideTimer = setTimeout(() => { status.hidden = true; }, ms);
  };

  document.addEventListener('click', (event) => {
    if (!status.hidden && !event.target.closest('.ellie')) status.hidden = true;
  });

  button.addEventListener('click', async () => {
    if (button.getAttribute('aria-busy') === 'true') return;
    if (!status.hidden && settings) { status.hidden = true; return; }    // a second click closes it
    button.setAttribute('aria-busy', 'true');
    show(['Waking Ellie…'], 0);
    const outcome = await wakeEllie({
      bridge: pet,
      storage,
      openUrl: (url) => { window.location.href = url; },   // an external app link: the page stays put
    });
    button.removeAttribute('aria-busy');
    if (outcome === 'missing') {
      const line = document.createElement('p');
      const link = document.createElement('a');
      link.href = PET_HELP_URL;
      link.target = '_blank';
      link.rel = 'noopener';
      link.textContent = 'How to get her';
      line.append('Ellie didn\'t answer. She\'s a Mac app you install first. ', link);
      show([line], 12000);
    } else {
      show(['Ellie\'s here. Look at the bottom of your screen.'], 4000);
    }
  });

  return {
    settings(next) {
      settings = next;
      if (!status.hidden) render();
    },
  };
}

// What Ellie (the elephant pet) is told (src/petBridge.js): the dataset, the algorithm tab
// on screen with its latest numbers, and every other tab's finished run.
function petSnapshot() {
  return summarize({
    dataset: currentDataset,
    tab: active && {
      id: active.config.id,
      label: active.config.label,
      runId: active.runId,
      phase: active.phase,
      options: active.options,
      frame: active.lastFrame,
      metrics: active.lastMetrics,
      preservation: active.lastPreservation,
      positions: active.positions,
      dims: active.dims,
      runtimeMs: active.elapsedMs + (active.clockStart === null ? 0 : performance.now() - active.clockStart),
    },
    compare: [...tabs.values()].filter((tab) => tab !== active).map((tab) => ({ id: tab.config.id, label: tab.config.label, result: finishedRun(tab) })),
  });
}

// A tab's run if it has finished, in the shape summarize() reads; null otherwise.
function finishedRun(tab) {
  if (tab.phase !== 'done' || !tab.positions) return null;
  return {
    positions: tab.positions,
    dims: tab.dims,
    trustworthiness: tab.lastMetrics ? tab.lastMetrics.trustworthiness : null,
    k: tab.lastMetrics ? tab.lastMetrics.k : null,
    preservation: tab.lastPreservation,
    runtimeMs: tab.elapsedMs,
  };
}

// compareEntry(tab)
// What it is for: one tab as its panel of the Compare tab needs it (the
//   shape is documented at createCompare in src/compare.js): the latest
//   frame of its current run, what that run is doing, and its scores as far
//   as they have arrived. Nothing is copied: the arrays are the run's own.
function compareEntry(tab) {
  const state = panelState({
    label: tab.config.label,
    unavailable: tab.unavailable,
    error: tab.error,
    held: tab.held,
    connected: tab.connected,
    phase: tab.phase,
    statusText: tab.statusText,
    progress: progressText(tab),
    hasPicture: tab.positions !== null,
  });
  return {
    ...state,                                        // kind, message, action, status
    runId: tab.runId,
    positions: state.picture ? tab.positions : null,
    dims: tab.dims,
    styles: tab.styles,
    trustworthiness: tab.lastMetrics ? tab.lastMetrics.trustworthiness : null,
    k: tab.lastMetrics ? tab.lastMetrics.k : null,
    preservation: tab.lastPreservation,              // { values, mean, k }, or null
    runtimeMs: tab.phase === 'done' ? tab.elapsedMs : null,   // time spent computing, pauses not counted
  };
}

// How far a tab's run is, as its first readout says it ("420 / 1000"): every
// entry of the registry starts its readouts with the iteration or the epoch.
// '' before the first frame.
function progressText(tab) {
  const first = tab.readoutValues[tab.config.readouts[0].id];
  return first && first.textContent !== BLANK ? first.textContent : '';
}

// One panel's own state changed in a way that only its picture's corner
// shows (a frame arrived): the cheap path. Anything else: refreshCompare().
function showFrameInCompare(tab) {
  const at = [...tabs.values()].indexOf(tab);
  if (!compare.frame(at, tab.runId, tab.positions, compareEntry(tab).status, tab.dims)) refreshCompare();
}

// A panel's button was pressed. A run that failed is looked at on its own
// tab (the whole message is there, and Restart); anything else runs here.
function runFromPanel(id) {
  const tab = tabs.get(id);
  if (tab.error) location.hash = id;
  else runHere(tab);
}

// "Run all": every algorithm that has not run on this data yet, side by side.
function runAll() {
  for (const tab of tabs.values()) runHere(tab);
}

// Start a tab's first run on this dataset without opening the tab: what
// activate() does for a tab, minus putting it on screen. (Its controls are
// built so that the run takes their values: the defaults, or whatever the
// visitor set there earlier.)
function runHere(tab) {
  if (!currentDataset || tab.unavailable || tab.connected || tab.error) return;
  if (!tab.opened) {
    tab.opened = true;
    buildControls(tab);
    buildReadouts(tab);
  }
  applyLimits(tab);
  connect(tab);                                      // fetches what the tab needs, then start()
  refreshCompare();                                  // "Loading data..." in its panel meanwhile
}

// The memory the runs other than `tab`'s hold right now: the estimates of
// those that are going, or paused part-way (a paused run keeps its tables).
function busyBytes(tab) {
  let bytes = 0;
  for (const other of tabs.values()) {
    if (other !== tab && other.worker && (isRunning(other) || other.phase === 'paused')) bytes += other.memoryBytes;
  }
  return bytes;
}

// A run has ended and its memory is free: on the Compare tab, start the runs
// that were waiting for that (start() asks again whether there is room).
function pump() {
  if (!comparing) return;
  for (const tab of tabs.values()) if (tab.held) start(tab);
}

// A tab is opened for the first time with the current dataset: get the parts
// of the dataset it needs (and only those), and hand them to its worker.
async function connect(tab) {
  const ds = currentDataset;
  if (!ds) return;                                   // PBMC3k is still downloading: setDataset() connects the tab on screen
  tab.connected = true;                              // now, not after the await: leaving and returning must not connect twice
  try {
    // Only the built-in dataset has anything left to download here: its
    // counts, the first time a tab that needs them is opened.
    if (tab.config.needs.some((name) => name !== 'pca50')) await ensureCounts(ds);
    if (ds !== currentDataset) return;               // replaced while that download ran: this tab starts over when next opened
    tab.dataMessage = dataMessage(ds, tab.config.needs);
    if (tab.worker) tab.worker.postMessage(tab.dataMessage);   // a worker from an earlier dataset: new data resets it
    else startWorker(tab);
    start(tab);                                      // waits by itself if the user has moved to another algorithm's tab
  } catch (error) {
    if (ds === currentDataset) fail(tab, error);
  }
}

function startWorker(tab) {
  tab.worker = new Worker(tab.config.worker, { type: 'module' });   // module: the workers import tsne.js
  tab.broken = false;
  tab.worker.onmessage = ({ data: message }) => onWorkerMessage(tab, message);
  tab.worker.onerror = (event) => {
    tab.broken = true;                               // see "When a worker is terminated" at the top
    fail(tab, new Error(event.message || 'The background worker could not start.'));
  };
  // Not transferred: the page keeps its copy, because other tabs' workers are
  // sent the same arrays. Each worker gets its own clone (0.5 MB for pca50).
  tab.worker.postMessage(tab.dataMessage);
  if (tab === active) showStatus(tab);               // the Restart button can be used from here on
}


/**********************************************
 *                The dataset                 *
 **********************************************/

// Make `ds` the dataset every tab works on. Every tab forgets what it had
// (run, picture, readouts, camera) and gets the new data the next time it is
// opened; the tab on screen gets it now. The Compare tab starts empty.
function setDataset(ds) {
  checkDataset(ds);                                  // throws a readable Error before anything is changed
  const replacing = currentDataset !== null;
  currentDataset = ds;
  // Every tab starts over with new data. So does a tab that failed before
  // there was any (the built-in data did not download): its error is not
  // about this dataset.
  for (const tab of tabs.values()) if (replacing || tab.error) resetTab(tab);
  for (const tab of tabs.values()) applyLimits(tab);
  showDataset();
  showAvailability();
  showLabels();
  pet?.notify('dataset');

  if (comparing) return;                             // showLabels() has redrawn the Compare tab, now empty
  if (active && active.unavailable) {
    // The tab on screen cannot run on this dataset: move to the first that can.
    const tab = firstAvailableTab();
    active = null;                                   // nothing to pause or remember: resetTab() did that
    location.hash = tab.config.id;
    activate(tab);
  } else if (active) {
    if (replacing) show(active);                     // empty plot, blank readouts, "Loading data..."
    connect(active);
  }
}

// Put one tab back to how it was before it was ever opened with data, keeping
// its controls and their values. Its worker is kept too (unless it had
// failed): the next 'data' message makes it drop what it holds.
function resetTab(tab) {
  clearTimeout(tab.restartTimer);
  tab.restartTimer = null;
  if (tab.worker && tab.broken) {
    tab.worker.terminate();                          // may be in any state: the next connect() builds a fresh one
    tab.worker = null;
    tab.broken = false;
  } else if (tab.worker) {
    tab.worker.postMessage({ type: 'stop' });        // its run, if any, ends at the next checkpoint
  }
  tab.runId += 1;                                    // whatever that run still sends is ignored (onWorkerMessage)
  tab.connected = false;
  tab.dataMessage = null;
  tab.phase = 'idle';
  tab.statusText = 'Loading data...';
  tab.note = null;
  tab.error = null;
  tab.positions = null;
  tab.dims = 2;
  tab.colors = null;
  tab.styles = null;
  tab.views = {};
  tab.chart = null;                                  // showChart() makes an empty one when the tab is next shown
  tab.chartBacklog.length = 0;
  for (const value of Object.values(tab.readoutValues)) value.textContent = BLANK;
  tab.startWhenShown = false;
  tab.resumeWhenShown = false;
  tab.held = false;
  tab.memoryBytes = 0;
  tab.clockStart = null;
  tab.elapsedMs = 0;
  tab.lastMetrics = null;
  tab.lastPreservation = null;                       // with positions gone too, the Compare tab has nothing of this tab's to show
  tab.lastFrame = null;
}

// Which tabs can the current dataset run? One that cannot stays in the tab
// bar, marked disabled, and the line under the bar says why.
function showAvailability() {
  const has = capabilities(currentDataset);
  const reasons = [];
  for (const tab of tabs.values()) {
    tab.unavailable = unmetRequirement(tab.config, has);
    if (tab.unavailable) {
      reasons.push(tab.unavailable);
      tab.button.setAttribute('aria-disabled', 'true');             // still focusable, so the reason can be reached and read out
      tab.button.setAttribute('aria-describedby', dom.tabNote.id);
    } else {
      tab.button.removeAttribute('aria-disabled');
      tab.button.removeAttribute('aria-describedby');
    }
  }
  dom.tabNote.textContent = reasons.join(' ');
  dom.tabNote.classList.toggle('is-hidden', reasons.length === 0);
}

// Color the cells by the dataset's active label column, everywhere: the plot,
// the legends, and the Compare tab's panels.
function showLabels() {
  cellColors = labelColors(currentDataset);
  buildLegend(currentDataset);
  if (comparing) {
    refreshCompare();
  } else if (active) {
    showColoring(active);
    renderer.draw();
  }
}

// "Color by neighbor preservation" was ticked or unticked, on a tab or on
// the Compare tab: both checkboxes show it, and the plot follows. (The
// Compare tab redraws itself: compare.js listens to its checkbox.)
function setColorMode(on) {
  byPreservation = on;
  dom.plotColorToggle.checked = on;
  dom.compareColorToggle.checked = on;
  if (active) {
    showColoring(active);
    renderer.draw();
  }
}

// showColoring(tab)
// What it is for: everything on the page that depends on how the cells of
//   the tab on screen are colored: the plot's colors, which legend is shown
//   (the label column's list, or the preservation scale with the run's
//   mean), the line that says why a ticked box has changed nothing yet, and
//   the plot's name for screen readers. (The hint under the plot stays as it
//   is: a longer one would wrap onto another line and move the page.)
// When it runs: whenever any of what it reads changes: the tab on screen
//   (show), the checkbox (setColorMode), the label column (showLabels), the
//   tab's scores (a 'preservation' message; a new run, which has none) and
//   its phase (setPhase).
// Cost:   O(N) the first time a run's scores are shown (their colors are
//         then kept in tab.colors), and for the upload of N colors to the
//         renderer every time.
function showColoring(tab) {
  const { byPreservation: shown, note } = coloringOf({ wanted: byPreservation, preservation: tab.lastPreservation, phase: tab.phase });
  if (!shown) {
    tab.colors = null;
  } else if (!tab.colors) {
    if (!ramp) ramp = readRamp(dom.layout);
    tab.colors = preservationColors(tab.lastPreservation.values, ramp);
  }
  if (cellColors) renderer.setColors(tab.colors || cellColors);

  dom.legendTitle.textContent = shown ? preservationTitle(tab.lastPreservation.mean) : labelTitle;
  // Swapped, not hidden: each pair shares one place (.legend-swap in
  // index.html), so the panel keeps its height and the page stays still.
  dom.legendList.classList.toggle('is-swapped-out', shown);
  dom.preservationLegend.classList.toggle('is-swapped-out', !shown);
  dom.legendWait.textContent = note;
  dom.plotColorHint.classList.toggle('is-swapped-out', note !== '');
  dom.legendWait.classList.toggle('is-swapped-out', note === '');
  dom.canvas.setAttribute('aria-label', plotLabel(tab));
  // The 3D grid's axis titles name the algorithm ("t-SNE 1" ...); renderer.js has no grid.
  if (typeof renderer?.setAxisTitles === 'function') renderer.setAxisTitles([1, 2, 3].map((k) => `${tab.config.label} ${k}`));
}

// Color the cells by another label column of the current dataset (-1: by
// none). Only colors change: no tab runs again.
function setActiveLabel(index) {
  chooseLabel(currentDataset, index);                // throws if there is no such column
  dom.colorBySelect.value = String(index);
  showLabels();
  if (active) dom.canvas.setAttribute('aria-label', plotLabel(active));
  pet?.notify('label');
}

// One button per entry of DATASET_ACTIONS. Which of them are visible is
// decided by showDataset(), once there is a dataset to ask.
function buildDatasetBar() {
  for (const action of DATASET_ACTIONS) {
    const button = element('button', 'button dataset-action', action.label);
    button.type = 'button';
    button.addEventListener('click', () => action.run().catch(showPageError));
    if (!action.showFor({ source: 'builtin' })) button.classList.add('is-hidden');   // until data says otherwise: PBMC3k
    datasetButtons.set(action.id, button);
    dom.datasetActions.append(button);
  }
  dom.colorBySelect.addEventListener('change', () => setActiveLabel(Number(dom.colorBySelect.value)));
}

// Everything on the page that names or describes the current dataset: the
// dataset bar, the "Color by" choice and the "About this dataset" box.
function showDataset() {
  const ds = currentDataset;
  const { title, detail } = describeDataset(ds);
  dom.datasetTitle.textContent = title;
  dom.datasetDetail.textContent = detail;
  dom.topReadoutName.textContent = ds.name;
  dom.topReadoutCells.textContent = ds.n.toLocaleString('en-US');
  for (const action of DATASET_ACTIONS) datasetButtons.get(action.id).classList.toggle('is-hidden', !action.showFor(ds));

  // "Color by": every label column, and "one color". The built-in data has
  // one column and no choice to make, so it has no such control.
  const uploaded = ds.source !== 'builtin';
  dom.colorBy.classList.toggle('is-hidden', !uploaded);
  dom.colorBySelect.replaceChildren(
    ...ds.labelColumns.map((column, index) => new Option(column.name, String(index))),
    new Option(NO_LABEL_OPTION.text, String(NO_LABEL_OPTION.value)),
  );
  dom.colorBySelect.value = String(ds.activeLabel);

  // The Compare tab: whose scores these are, and over how many neighbors.
  dom.metricsCaption.textContent = `Scores of the pictures above, for ${title} ${detail}`;
  const k = scoringK(ds.n);
  for (const node of dom.scoringK) node.textContent = String(k);
  // What hovering a dot shows (cellText in src/dataset.js).
  dom.plotHintWhat.textContent = uploaded ? (ds.cellIds ? 'its name and label' : 'its label') : 'its cell type';

  // What was done to the data on its way in.
  dom.datasetNotes.classList.toggle('is-hidden', ds.notes.length === 0);
  dom.datasetNotes.open = false;
  dom.datasetNotesList.replaceChildren(...ds.notes.map((note) => element('li', 'dataset-note', note)));
}

// "Use your own data": open the upload panel. Its code (the parsers, the
// preview, the form) is only downloaded now, the first time it is wanted.
async function openUpload(files = []) {
  if (!upload) {
    const { createUpload } = await import('./upload.js');
    upload = createUpload(dom.upload, { onDataset: setDataset, deviceMemory: navigator.deviceMemory });
  }
  upload.openWith(files);
}

// Files dropped anywhere on the page: open the upload panel with them,
// instead of letting the browser leave the page to show the file. (A
// dropped folder is opened by the panel's own drop zone, which can read
// folders: here only the files themselves are passed on.)
function acceptDroppedFiles() {
  const hasFiles = (event) => Array.from(event.dataTransfer ? event.dataTransfer.types : []).includes('Files');
  window.addEventListener('dragover', (event) => { if (hasFiles(event)) event.preventDefault(); });
  window.addEventListener('drop', (event) => {
    if (!hasFiles(event) || event.defaultPrevented) return;
    event.preventDefault();
    const files = Array.from(event.dataTransfer.files).filter((file) => file.size > 0 || file.type !== '');
    openUpload(files).catch(showPageError);
  });
}

// "Back to PBMC3k". Its files are already in memory (src/data.js caches
// them), so this is immediate unless they never loaded.
async function backToBuiltin() {
  setDataset(await builtinDataset());
}


/**********************************************
 *            Talking to the worker           *
 **********************************************/

// Sending 'start' is also how a run in progress is cancelled: the worker
// drops the old run, and the new runId makes this page ignore any of the old
// run's messages that are still on their way.
//
// A run only starts while its tab is on screen (its own tab, or the Compare
// tab, where every tab is a panel). On the Compare tab it also has to fit in
// memory beside the runs already going; one that does not is `held` and
// started by pump() when a run ends.
function start(tab) {
  clearTimeout(tab.restartTimer);
  tab.restartTimer = null;
  if (!tab.worker) return;            // a slider was moved before the data finished loading
  if (!onScreen(tab)) {               // never compute behind the user's back:
    tab.startWhenShown = true;        // comeBack() starts it when the tab is shown again
    return;
  }
  const shape = datasetShape(currentDataset);
  const options = { ...limitSettings(tab.config, shape), ...sliderValues(tab), ...choiceValues(tab), ...toggleValues(tab) };
  const budget = memoryBudget(navigator.deviceMemory);
  const tooLarge = memoryProblem(tab.config, shape, options, budget);
  const bytes = estimateMemory(tab.config, shape, options).bytes;
  tab.held = comparing && !tooLarge && !fitsAlongside(bytes, busyBytes(tab), budget);
  if (tab.held) {
    tab.startWhenShown = true;        // asked again by pump(), or when its own tab is opened
    refreshCompare();
    return;
  }
  tab.startWhenShown = false;
  tab.resumeWhenShown = false;
  tab.runId += 1;
  tab.options = options;
  // Refuse a run that would not fit in memory, before it takes the tab down.
  if (tooLarge) { fail(tab, new Error(tooLarge)); return; }
  tab.memoryBytes = bytes;
  // Until the worker reports its first phase the run counts as running, so
  // that leaving the tab in that moment still pauses it.
  tab.phase = 'starting';
  tab.elapsedMs = 0;                  // the runtime clock of this run starts now
  tab.clockStart = performance.now();
  tab.lastMetrics = null;
  tab.lastPreservation = null;        // a new run has no scores: showColoring (below) puts the label colors back
  tab.lastFrame = null;
  tab.note = null;                    // notes are about one run
  tab.error = null;
  for (const readout of tab.config.readouts) tab.readoutValues[readout.id].textContent = BLANK;
  tab.chartBacklog.length = 0;
  tab.styles = null;                  // a new run: every cell a plain dot again
  if (tab === active) {
    // The one-plot layout shows this tab: its status, chart, plot and legend.
    showStatus(tab);
    showError(tab);
    if (tab.chart) tab.chart.reset();   // a new run: an empty chart
    renderer.setStyles(null);
    showLegendRing(tab);
    showColoring(tab);
    renderer.setAutoFit(true);        // a new run: follow the data until the user takes over
  } else {
    // Started from the Compare tab. Every tab's chart draws on the one
    // canvas of the layout, so a tab that is not shown there must not paint:
    // showChart() makes it a new, empty chart when it is next shown. The same
    // for its camera: no saved view means "fit the new picture".
    tab.chart = null;
    tab.views = {};
    tab.colors = null;
  }
  tab.worker.postMessage({ type: 'start', runId: tab.runId, ...tab.options });
  if (comparing) refreshCompare();
}

// The Restart button. The same worker is reused unless it has failed.
// After an error the worker is replaced as well: what failed in it may be
// cached there (a module that could not be downloaded is not fetched again
// by the same worker), and a fresh one costs a fraction of a second.
function restart(tab) {
  if (tab.broken || (tab.phase === 'error' && tab.worker)) {
    tab.worker.terminate();
    startWorker(tab);
  }
  start(tab);
}

// A control changed. Restart, but not on every pixel of a slider drag: wait
// until the controls have been still for RESTART_DELAY_MS.
function restartSoon(tab) {
  clearTimeout(tab.restartTimer);
  tab.restartTimer = setTimeout(() => start(tab), RESTART_DELAY_MS);
}

// Messages update the tab they belong to, on screen or not: a hidden tab's
// last few frames are kept, and shown when the tab is.
function onWorkerMessage(tab, message) {
  if (message.runId !== tab.runId) return;          // left over from a replaced run
  switch (message.type) {
    case 'status':
      if (message.note !== undefined) tab.note = message.note;   // kept until the next run starts
      setPhase(tab, message.phase);
      break;
    case 'frame':
      tab.positions = message.positions;
      tab.dims = message.dims ?? 2;                  // a worker from before dims was added sends none: 2
      tab.lastFrame = message;
      setReadouts(tab, 'frame', message);
      if (tab === active) pet?.notify('frame');
      addChartPoint(tab, message);
      if (tab === active && rendererDims !== tab.dims) {
        // The run on screen draws another number of dimensions than the
        // last one (the View choice changed): swap renderers and redraw.
        tab.views[rendererDims] = renderer.getView();
        show(tab);
      } else if (tab === active) {
        renderer.setPositions(message.positions, tab.dims);
        if (renderer.getView().autoFit) renderer.fitToData();
        renderer.draw();
      } else if (comparing) {
        showFrameInCompare(tab);                     // its panel moves with the run
      }
      break;
    case 'styles':
      // How each cell is to be drawn from now on (dot, ring or hidden).
      tab.styles = message.styles;
      if (tab === active) {
        renderer.setStyles(tab.styles);
        renderer.draw();
        showLegendRing(tab);
      } else if (comparing) {
        refreshCompare();
      }
      break;
    case 'metrics':
      tab.lastMetrics = message;
      setReadouts(tab, 'metrics', message);
      if (comparing) refreshCompare();              // the score appears in its panel and in the table as it arrives
      if (tab === active) pet?.notify('metrics');
      break;
    case 'preservation':
      // Per-cell neighbor preservation (src/metrics.js): its mean goes in a
      // readout, and the values are kept to color the cells by, here and on
      // the Compare tab.
      tab.lastPreservation = { values: message.values, mean: message.mean, k: message.k };
      tab.colors = null;                            // colors made from an earlier run's scores, if any
      setReadouts(tab, 'preservation', message);
      if (tab === active) {
        showColoring(tab);
        renderer.draw();
      } else if (comparing) {
        refreshCompare();
      }
      if (tab === active) pet?.notify('metrics');
      break;
    case 'error':
      fail(tab, new Error(message.message));
      break;
  }
}

// Is a run of this tab doing work right now (as opposed to idle, paused by
// the user, finished or failed)?
function isRunning(tab) {
  return tab.phase === 'starting' || tab.phase in tab.config.phases;
}


/**********************************************
 *                 Controls                   *
 **********************************************/

// Build a tab's sliders, choices and toggles from its registry entry. The
// nodes are kept in the tab and swapped into the controls panel by show().
function buildControls(tab) {
  buildSliders(tab);
  buildChoices(tab);
  buildToggles(tab);
}

// One slider (with its hint and its "Auto" checkbox, if it has them) per
// entry of the tab's `sliders` list.
function buildSliders(tab) {
  for (const config of tab.config.sliders) {
    const inputId = `slider-${tab.config.id}-${config.id}`;   // the tab's id keeps ids unique across tabs

    const label = element('label', 'slider-label', config.label);
    label.htmlFor = inputId;
    const output = element('output', 'slider-value');
    output.htmlFor = inputId;

    const input = element('input', 'slider-input');
    Object.assign(input, { id: inputId, type: 'range', min: config.min, max: config.max, step: config.step });
    input.value = config.default;     // after min and max, or the browser clamps it to 0..100
    input.addEventListener('input', () => {
      tab.sliders[config.id].wanted = Number(input.value);     // what the visitor chose, kept if a small dataset forces less
      showSliderValue(tab, config.id);
      restartSoon(tab);
    });

    const header = element('div', 'slider-header');
    header.append(label, output);
    const row = element('div', 'slider');
    row.append(header, input);

    let hint = null;
    if (config.hints) {
      hint = element('p', 'slider-hint');
      hint.id = `${inputId}-hint`;
      input.setAttribute('aria-describedby', hint.id);   // read out along with the slider
      row.append(hint);
    }

    // A slider whose range depends on the data gets a line that says so
    // when the data cuts it short ("max 9 for 30 cells"); see applyLimits.
    let limitNote = null;
    if (config.limit) {
      limitNote = element('p', 'slider-hint slider-limit is-hidden');
      limitNote.id = `${inputId}-limit`;
      input.setAttribute('aria-describedby', [input.getAttribute('aria-describedby'), limitNote.id].filter(Boolean).join(' '));
      row.append(limitNote);
    }

    let autoBox = null;
    if (config.auto) {
      autoBox = element('input', 'slider-auto-input');
      Object.assign(autoBox, { type: 'checkbox', checked: true });
      autoBox.addEventListener('change', () => { showSliderValue(tab, config.id); restartSoon(tab); });
      const autoLabel = element('label', 'slider-auto');
      autoLabel.append(autoBox, 'Auto');
      row.append(autoLabel);
    }

    tab.sliders[config.id] = { input, output, autoBox, hints: config.hints, hint, config, limitNote, wanted: config.default };
    tab.sliderRows.push(row);
    showSliderValue(tab, config.id);
  }
}

// Stop each data-dependent slider of a tab where the current dataset says it
// must (sliderLimit in src/limits.js), and say so under it. The value the
// visitor chose is remembered and comes back with a dataset that allows it.
function applyLimits(tab) {
  if (!currentDataset || !tab.opened) return;
  const shape = datasetShape(currentDataset);
  for (const [id, slider] of Object.entries(tab.sliders)) {
    if (!slider.limitNote) continue;
    const { max, clamped, text } = sliderLimit(slider.config, shape);
    slider.input.max = max;
    slider.input.value = Math.min(slider.wanted, max);
    slider.limitNote.textContent = text;
    slider.limitNote.classList.toggle('is-hidden', !clamped);
    showSliderValue(tab, id);
  }
}

function showSliderValue(tab, id) {
  const { input, output, autoBox, hints, hint } = tab.sliders[id];
  const isAuto = Boolean(autoBox && autoBox.checked);
  input.disabled = isAuto;
  output.textContent = isAuto ? 'auto' : input.value;
  if (hint) hint.textContent = hintFor(hints, Number(input.value));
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
function sliderValues(tab) {
  const values = {};
  for (const [id, { input, autoBox }] of Object.entries(tab.sliders)) {
    if (!(autoBox && autoBox.checked)) values[id] = Number(input.value);
  }
  return values;
}

// One segmented control per entry of the tab's `choices` list: a group of
// radio buttons, one per option. style.css hides the round buttons and draws
// their labels as the segments, so the keyboard and screen readers still get
// real radios.
function buildChoices(tab) {
  for (const config of tab.config.choices || []) {
    const name = `choice-${tab.config.id}-${config.id}`;
    const labelId = `${name}-label`;
    const label = element('span', 'choice-label', config.label);
    label.id = labelId;

    const options = element('div', 'choice-options');
    tab.choices[config.id] = config.options.map((option) => {
      const input = element('input', 'choice-input');
      Object.assign(input, {
        id: `${name}-${option.value}`,
        type: 'radio',
        name,                             // radios that share a name: picking one unpicks the others
        value: option.value,
        checked: option.value === config.default,
      });
      input.addEventListener('change', () => restartSoon(tab));
      const optionLabel = element('label', 'choice-option', option.label);
      optionLabel.htmlFor = input.id;
      options.append(input, optionLabel);
      return input;
    });

    const group = element('div', 'choice');
    group.setAttribute('role', 'radiogroup');
    group.setAttribute('aria-labelledby', labelId);
    group.append(label, options);
    tab.choiceGroups.push(group);
  }
}

// { init: 'pca' }: the value of the selected option of every choice.
// A choice marked `number: true` in the registry (the View choice) is sent
// as a number (choiceValue in src/algorithms.js).
function choiceValues(tab) {
  const values = {};
  for (const [id, inputs] of Object.entries(tab.choices)) {
    const config = tab.config.choices.find((choice) => choice.id === id);
    values[id] = choiceValue(config, inputs.find((input) => input.checked).value);
  }
  return values;
}


// One checkbox per entry of the tab's `toggles` list, with a line of text
// under it that says what ticking it does.
function buildToggles(tab) {
  for (const config of tab.config.toggles || []) {
    const inputId = `toggle-${tab.config.id}-${config.id}`;
    const input = element('input', 'toggle-input');
    Object.assign(input, { id: inputId, type: 'checkbox', checked: config.default });
    input.addEventListener('change', () => restartSoon(tab));
    const label = element('label', 'toggle-label');
    label.append(input, config.label);      // the checkbox inside its label: clicking the text ticks it

    const row = element('div', 'toggle');
    row.append(label);
    if (config.hint) {
      const hint = element('p', 'toggle-hint', config.hint);
      hint.id = `${inputId}-hint`;
      input.setAttribute('aria-describedby', hint.id);   // read out along with the checkbox
      row.append(hint);
    }
    tab.toggles[config.id] = input;
    tab.toggleRows.push(row);
  }
}

// { holdOut: true }: whether each toggle is ticked.
function toggleValues(tab) {
  const values = {};
  for (const [id, input] of Object.entries(tab.toggles)) values[id] = input.checked;
  return values;
}


/**********************************************
 *          Readouts and the chart            *
 **********************************************/

// One label and value per entry of the tab's `readouts` list.
function buildReadouts(tab) {
  for (const config of tab.config.readouts) {
    const row = element('div', 'readout');
    const value = element('dd', 'readout-value', BLANK);
    row.append(element('dt', 'readout-label', config.label), value);
    tab.readoutRows.push(row);
    tab.readoutValues[config.id] = value;
  }
}

// Show the fields of one worker message in the readouts that ask for them.
// `from` is the message type: 'frame', 'metrics' or 'preservation'.
function setReadouts(tab, from, message) {
  for (const config of tab.config.readouts) {
    if (config.from !== from) continue;
    const value = message[config.field];
    if (value === null || value === undefined) continue;   // nothing new: leave the readout as it is
    let text = config.digits === undefined ? String(value) : value.toFixed(config.digits);
    if (config.outOf) text += ` / ${tab.options[config.outOf]}`;   // "12 / 1000"
    if (config.withK) text += ` (k = ${message.k})`;               // "0.898 (k = 10)"
    tab.readoutValues[config.id].textContent = text;
  }
}

// The worker repeats its last chart value on the frames in between two
// computations, so only every `every`-th frame (and the last) carries a new
// one: one chart point for each.
function addChartPoint(tab, message) {
  const config = tab.config.chart;
  if (!config) return;
  const value = message[config.field];
  if (value === null || value === undefined) return;
  if (message.iter % config.every !== 0 && message.iter !== tab.options[config.length]) return;
  // Every tab's chart draws on the same canvas, so a hidden tab must not
  // paint: keep its points and add them when the tab is shown.
  if (tab === active) tab.chart.add(message.iter, value);
  else tab.chartBacklog.push([message.iter, value]);
}

// Put a tab's chart on the shared chart canvas, or hide the canvas if the
// tab has none.
function showChart(tab) {
  const config = tab.config.chart;
  dom.chart.classList.toggle('is-hidden', !config);
  if (!config) return;
  dom.chart.setAttribute('aria-label', config.label);
  if (!tab.chart) {
    tab.chart = createKlChart(dom.chart, { iterations: tab.config.settings[config.length], marker: config.marker });
  }
  tab.chart.resize();                 // repaints with this tab's points
  for (const [iter, value] of tab.chartBacklog) tab.chart.add(iter, value);
  tab.chartBacklog.length = 0;
}

function resizeChart() {
  if (active && active.chart) active.chart.resize();
}


/**********************************************
 *                Page updates                *
 **********************************************/

// Fill every panel from one tab: its registry entry and its remembered state.
function show(tab) {
  selectTabButton(tab.button);
  dom.intro.textContent = introFor(tab);

  dom.readouts.replaceChildren(...tab.readoutRows);
  dom.sliderList.replaceChildren(...tab.sliderRows);
  dom.choiceList.replaceChildren(...tab.choiceGroups);
  dom.toggleList.replaceChildren(...tab.toggleRows);
  showStatus(tab);
  showError(tab);
  showChart(tab);

  // The shared plot: the renderer for this tab's number of dimensions, its
  // colors (and the legend that explains them), styles, last positions and camera.
  usePlotRenderer(tab.dims);
  showColoring(tab);
  renderer.setStyles(tab.styles);
  showLegendRing(tab);
  renderer.setPositions(tab.positions || NO_POINTS, tab.dims);
  const saved = tab.views[tab.dims];                 // the camera for pictures of this many dimensions
  if (saved) renderer.setView(saved);
  else renderer.setAutoFit(true);
  if (renderer.getView().autoFit) renderer.fitToData();
  renderer.draw();
}

// installTestHook()
// What it is for: the end-to-end tests (e2e/three-d.spec.js) need to know
//   where a cell is drawn in a 3D picture (to hover it) and how a Compare
//   panel's camera is turned (to see linked cameras). A 3D picture has no
//   other way to tell. Installed only when the address has ?test in it; for
//   everyone else it does nothing at all.
// What it adds: window.__cellscapeTest = {
//   plotDims()             2 or 3: what the plot's renderer draws
//   plotView()             the plot's camera (renderer.getView())
//   frontmostPoint()       the index of the drawn point nearest the camera
//                          (nothing can be drawn over it), or null
//   plotPoint(index)       { x, y } in page coordinates where it is drawn, or null
//   compareView(id)        a Compare panel's camera (getView()), or null }
function installTestHook() {
  if (!new URLSearchParams(window.location.search).has('test')) return;
  window.__cellscapeTest = {
    plotDims: () => rendererDims,
    plotView: () => renderer.getView(),
    frontmostPoint: () => {
      if (rendererDims !== 3 || !active || !active.positions) return null;
      let best = null, bestDepth = Infinity;
      for (let i = 0; i < active.positions.length / 3; i++) {
        const at = renderer.screenPoint(i);
        if (at && at.depth < bestDepth) { bestDepth = at.depth; best = i; }
      }
      return best;
    },
    plotPoint: (index) => {
      const at = rendererDims === 3 ? renderer.screenPoint(index) : null;
      if (!at) return null;
      const rect = dom.canvas.getBoundingClientRect();
      return { x: rect.left + dom.canvas.clientLeft + at.x, y: rect.top + dom.canvas.clientTop + at.y };
    },
    compareView: (id) => compare.viewOf(id),
  };
}

// makeRenderer(dims)
// What it is for: the renderer for a picture of `dims` dimensions on the
//   plot canvas (dom.canvas): renderer.js for 2, renderer3d.js for 3, with
//   hover wired to the tooltip and, in 3D, the Auto-rotate setting.
// Output: the renderer (both have the same calls; see renderer3d.js).
function makeRenderer(dims) {
  const made = dims === 3 ? createRenderer3D(dom.canvas) : createRenderer(dom.canvas);
  made.enableInteraction({ onHover: hoverPlot });
  if (dims === 3) made.setAutoRotate(autoRotate);
  rendererDims = dims;
  showPlotMode(dims);
  return made;
}

// usePlotRenderer(dims)
// What it is for: makes sure the plot's renderer draws `dims` dimensions.
//   A canvas keeps the first kind of context it was given, and renderer.js
//   has no destroy() for its event listeners, so the swap uses a FRESH
//   canvas element with the same class, role and name, put where the old one
//   was; the old one (and with it renderer.js's listeners) is let go.
// Output: true if the renderer was swapped. Costs a new WebGL context (a few
//   milliseconds) when it is; nothing otherwise.
function usePlotRenderer(dims) {
  if (dims === rendererDims) return false;
  if (typeof renderer.destroy === 'function') renderer.destroy();   // renderer3d.js frees its GPU memory and listeners
  const fresh = dom.canvas.cloneNode(false);          // the same attributes, no context yet
  canvasObserver.unobserve(dom.canvas);
  dom.canvas.replaceWith(fresh);
  dom.canvas = fresh;
  canvasObserver.observe(fresh);
  renderer = makeRenderer(dims);
  return true;
}

// The parts of the plot panel that depend on whether the picture is 2D or
// 3D: the hint under it, the Auto-rotate box, and whether the canvas takes
// the keyboard focus (a 3D picture turns with the arrow keys).
function showPlotMode(dims) {
  const three = dims === 3;
  dom.plotHint2d.classList.toggle('is-hidden', three);
  dom.plotHint3d.classList.toggle('is-hidden', !three);
  dom.autoRotate.classList.toggle('is-hidden', !three);
  if (three) dom.canvas.tabIndex = 0;
  else dom.canvas.removeAttribute('tabindex');
}

function setPhase(tab, next) {
  const changed = tab.phase !== next;                // some phases report again and again, with their progress
  tab.phase = next;
  tab.statusText = tab.config.phases[next] || SHARED_PHASES[next] || next;
  // The runtime clock runs while the worker computes and stops while it is
  // paused (by the user, or because its tab is hidden), so the Compare tab's
  // "runtime" is time spent computing, however often the run was interrupted.
  if (next === 'paused' || next === 'stopped' || next === 'done') stopClock(tab);
  else if (tab.clockStart === null) tab.clockStart = performance.now();   // computing again after a pause
  if (tab === active) {
    showStatus(tab);
    if (byPreservation) showColoring(tab);          // its waiting line depends on the phase
  } else if (comparing && changed) {
    refreshCompare();                                // its panel says what the run is doing; 'done' brings its runtime
  }
  if (next === 'done' || next === 'stopped') pump();   // its memory is free: a run that was waiting for it may start
  if (tab === active && changed) pet?.notify(next === 'done' ? 'done' : 'phase');   // workers repeat their phase; the pet hears changes only
}

function stopClock(tab) {
  if (tab.clockStart === null) return;
  tab.elapsedMs += performance.now() - tab.clockStart;
  tab.clockStart = null;
}

// The status line, the worker's note and the two buttons, from the tab's phase.
function showStatus(tab) {
  dom.statusText.textContent = tab.statusText;
  dom.statusNote.textContent = tab.note || '';
  dom.statusNote.classList.toggle('is-hidden', !tab.note);
  dom.pauseButton.disabled = !(tab.phase in tab.config.phases || tab.phase === 'paused');
  dom.pauseButton.textContent = tab.phase === 'paused' ? 'Resume' : 'Pause';
  dom.restartButton.disabled = !tab.worker;
}

// A tab's run cannot go on. Remember why; the banner shows it while that tab
// is on screen.
function fail(tab, error) {
  stopClock(tab);
  tab.phase = 'error';
  tab.error = error.message;
  tab.statusText = 'Stopped by an error';
  tab.held = false;
  if (tab === active) { showStatus(tab); showError(tab); }
  if (comparing) refreshCompare();                   // its panel says so, and offers to open the tab
  pump();                                            // whatever it held is free
}

// Errors go in the banner at the top of the panel, where they can be seen.
function showError(tab) {
  dom.errorBanner.textContent = tab.error || '';
  dom.errorBanner.classList.toggle('is-hidden', tab.error === null);
}

// Something failed before any tab could be shown (no WebGL, for example).
function showPageError(error) {
  dom.errorBanner.textContent = error.message;
  dom.errorBanner.classList.remove('is-hidden');
  dom.statusText.textContent = 'Stopped by an error';
}

// The tab's intro: the registry's text, or its wording for any data when the
// data is not the built-in set the text was written about.
function introFor(tab) {
  const uploaded = currentDataset !== null && currentDataset.source !== 'builtin';
  return uploaded && tab.config.introAny ? tab.config.introAny : tab.config.intro;
}

// What a screen reader says the plot is.
function plotLabel(tab) {
  const column = currentDataset ? activeColumn(currentDataset) : null;
  let by = 'colored by cell type';                   // the built-in data, and before any data has arrived
  if (currentDataset && currentDataset.source !== 'builtin') by = column ? `colored by ${column.name}` : 'all in one color';
  if (showsPreservation(tab)) by = 'colored by neighbor preservation';
  if (tab.dims === 3) return `Animated 3D ${tab.config.label} plot of the cells, ${by}. Drag or use the arrow keys to rotate it, plus and minus to zoom, 0 to fit.`;
  return `Animated ${tab.config.label} plot of the cells, ${by}`;
}

// Is the plot of this tab colored by neighbor preservation right now?
function showsPreservation(tab) {
  return coloringOf({ wanted: byPreservation, preservation: tab.lastPreservation, phase: tab.phase }).byPreservation;
}

// The categories of the active label column and their colors, in the legend
// of the one-plot layout and in the Compare tab's. A dataset colored by no
// label column has an empty legend.
function buildLegend(ds) {
  const column = activeColumn(ds);
  const title = column ? column.name : 'No labels';
  labelTitle = title;                                // showColoring puts another heading in its place while the plot shows neighbor preservation
  dom.legendTitle.textContent = title;               // the heading of the one-plot legend
  dom.compareLegendList.setAttribute('aria-label', title);   // the Compare tab's legend has no heading: it is named this way
  for (const list of [dom.legendList, dom.compareLegendList]) {
    list.replaceChildren(...(column ? column.categories : []).map((name, code) => {
      const item = element('li', 'legend-item');
      item.style.setProperty('--swatch-color', column.colors[code]);   // data, not design (see the top of this file)
      item.append(element('span', 'legend-swatch'), element('span', 'legend-name', name));
      return item;
    }));
  }
}

// The legend's line for cells drawn as rings: shown while the tab on screen
// has any, with the text its registry entry gives for them (`ringLabel`).
function showLegendRing(tab) {
  const hasRings = Boolean(tab.styles && tab.config.ringLabel && tab.styles.includes(STYLE.RING));
  dom.legendRing.classList.toggle('is-hidden', !hasRings);
  dom.legendRingText.textContent = hasRings ? tab.config.ringLabel : '';
}

// The mouse is over a cell of the one plot (or over none). While the plot
// is colored by neighbor preservation the tooltip also says how many of its
// neighbors that cell kept.
function hoverPlot(index, clientX, clientY) {
  let detail = '';
  if (index !== null && active && showsPreservation(active)) {
    const { values, k } = active.lastPreservation;
    if (index < values.length) detail = keptText(values[index], k);
  }
  showTooltip(index, clientX, clientY, detail);
}

// Called by a renderer at most once per frame: the point under the mouse (or
// null) and where the mouse is. `detail` is an optional second fact about the
// cell (how many neighbors it kept, while that is what the colors show).
function showTooltip(index, clientX, clientY, detail = '') {
  if (index === null || !currentDataset || index >= currentDataset.n) {
    dom.tooltip.classList.add('is-hidden');
    return;
  }
  const cell = cellText(currentDataset, index);      // its category and, for data that has them, its name
  dom.tooltip.textContent = detail ? `${cell}: ${detail}` : cell;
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
