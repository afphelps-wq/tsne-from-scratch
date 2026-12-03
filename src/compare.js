// The Compare tab: every algorithm's picture side by side, live while its
// run is going and after, with the scores every worker computes the same way
// (src/metrics.js) once a run has finished.
//
//   const compare = createCompare({ view, grid, tableBody, colorToggle, cellLegend, rampLegend,
//                                   algorithms, onRun, onHover });
//   compare.show({ entries, cellColors });   // (re)draw everything from the page's state
//   compare.frame(at, runId, positions, status, dims);   // one panel's next frame, cheaply
//   compare.hide();
//
// While this tab is on screen the page lets every run go on at once (see
// "How the tabs share the page" in src/main.js), so up to four pictures move
// together. A panel's picture is its tab's latest frame, whatever the run's
// state; what the run is doing is written in a corner of the picture until
// it has finished.
//
// One WebGL canvas per algorithm, not one canvas cut into viewports. Why:
//   - Each panel is then an ordinary src/renderer.js renderer: its own
//     camera (zoom into one picture without moving the others), its own
//     fit-to-data, its own hit-testing for hover, all code that already
//     exists and is tested. One shared canvas would need scissored
//     viewports, a second set of coordinate conversions per panel, and hover
//     routing by hand.
//   - The panels are laid out by CSS grid, so they wrap to one column on a
//     phone with no layout arithmetic here. Viewports inside one canvas would
//     have to be re-laid-out in JavaScript on every resize.
//   The cost is one WebGL context per panel: four here, plus the main plot's,
//   against a limit of 16 in Chrome and Firefox; and each context holds its
//   own copy of the positions and colors, 53 KB a panel at N = 2,638. A
//   context is only created when its algorithm has a finished picture to show.
//
// Linked hover: the panel under the mouse finds the cell (its renderer's
// onHover) and every other panel is told to emphasize the same index
// (renderer.setHighlight). The cells have the same index in every picture.
//
// How this file treats looks: as main.js does. All styling is in style.css;
// this file adds and removes classes. The colors of the neighbor-preservation
// scale are read from the custom property --preservation-ramp, so the plot
// and the legend bar (a CSS gradient of the same property) cannot disagree.

import { createRenderer } from './renderer.js';
import { createRenderer3D } from './renderer3d.js';
import { keptText } from './coloring.js';

const BLANK = '–';      // a table cell with nothing to show yet

// createCompare(parts)
// What it is for: builds the Compare view inside the elements main.js hands
//   it and returns the two functions that show and hide it.
// Input:  view        the view's root element (hidden while another tab is shown)
//         grid        where the panels go, one per algorithm
//         tableBody   the <tbody> of the scores table
//         colorToggle the "Color by neighbor preservation" checkbox
//         cellLegend  the legend of cell types (shown with cell-type colors)
//         rampLegend  the legend of the preservation scale (shown with the toggle on)
//         algorithms  [{ id, label }] in tab order
//         onRun(id)   called when a panel's button is pressed: main.js starts
//                     that algorithm here, or opens its tab if it has failed
//         onHover(index | null, clientX, clientY, detail)
//                     called with the cell under the mouse in any panel;
//                     detail is a line of text about it, or '' (for the tooltip)
// Output: { show({ entries, cellColors }), frame(at, runId, positions, status, dims), hide() }
//         entries = one per algorithm, in the same order, each the state of
//         that tab's current run:
//           { runId, positions, styles, status, trustworthiness, k,
//             preservation, runtimeMs, message, action }
//           runId     = which run the picture belongs to. A picture of
//                       another run than the one last shown is fitted to
//                       the panel again; the same run keeps the user's zoom.
//           dims      = coordinates per cell in positions (2 or 3)
//           positions = Float32Array(dims * N), the run's latest frame, or null
//                       when there is nothing to draw (not run yet, still
//                       loading, failed, or the data cannot run it)
//           styles    = Uint8Array(N) | null, as renderer.setStyles takes
//           status    = what the run is doing, in a few characters ("420 /
//                       1000", "Scoring the result..."), shown in a corner
//                       of the picture; '' once it has finished
//           trustworthiness, k  = the run's score once it has one, else null
//           preservation = { values: Float32Array(N), mean, k } | null
//           runtimeMs = time spent computing, once the run has finished, else null
//           message   = what to say in the panel while there is no picture
//           action    = the text of its button, or '' for no button
//         cellColors = Float32Array(3N): each cell's label color.
//         frame() is for the frames of a run whose picture a panel already
//         shows: it returns false, having done nothing, if the panel shows
//         no picture, another run's, or one with another number of
//         dimensions, and the caller then calls show().
// Cost:   show() re-uploads every panel's positions and colors: O(panels x N).
//         frame() uploads one panel's positions: O(N).
export function createCompare({ view, grid, tableBody, colorToggle, cellLegend, rampLegend, algorithms, onRun, onHover, linkToggle = null }) {
  const panels = algorithms.map((algorithm) => buildPanel(algorithm));
  const rows = algorithms.map((algorithm) => buildRow(algorithm));
  let ramp = null;        // the preservation color scale as [r, g, b] stops, read from CSS on first use
  let state = null;       // what show() was last given
  let orientation = null; // { yaw, pitch } the 3D panels last turned to together (Link 3D cameras), or null

  for (const panel of panels) grid.append(panel.section);
  tableBody.replaceChildren(...rows.map((row) => row.tr));
  colorToggle.addEventListener('change', () => { if (state) show(state); });

  // One panel: a title, a canvas for the picture, and a box that stands in
  // for the canvas while the algorithm has no finished picture.
  function buildPanel({ id, label }) {
    const title = element('h2', 'panel-title', label);
    title.id = `compare-title-${id}`;
    const canvas = element('canvas', 'compare-canvas');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', `${label} plot of the cells`);
    const message = element('p', 'compare-empty-text');
    const button = element('button', 'button compare-run');
    button.type = 'button';
    button.addEventListener('click', () => onRun(id));
    const empty = element('div', 'compare-empty');
    empty.append(message, button);
    // What the run is doing, in a corner of the picture, until it has finished.
    const status = element('p', 'compare-status is-hidden');
    const section = element('section', 'compare-panel');
    section.setAttribute('aria-labelledby', title.id);
    section.append(title, canvas, status, empty);
    // shown = the entry whose picture the panel shows, or null for none.
    return { id, label, section, title, canvas, status, empty, message, button, renderer: null, rendererDims: 0, observer: null, shown: null };
  }

  // One row of the scores table.
  function buildRow({ label }) {
    const tr = element('tr', 'metrics-row');
    const name = element('th', 'metrics-name', label);
    name.scope = 'row';
    const cells = ['trust', 'kept', 'runtime', 'view'].map(() => element('td', 'metrics-value', BLANK));
    tr.append(name, ...cells);
    return { tr, trust: cells[0], kept: cells[1], runtime: cells[2], view: cells[3] };
  }

  // rendererFor(panel, dims)
  // What it is for: the panel's renderer for a picture of `dims` dimensions:
  //   renderer.js for 2, renderer3d.js for 3. Made the first time the panel
  //   has something to draw (not before: a WebGL context is not free, and the
  //   canvas has to be on screen for the renderer to measure it), and made
  //   again, on a fresh canvas, when the panel's picture changes between 2D
  //   and 3D (a canvas keeps the first context it was given, and renderer.js
  //   has no destroy() for its listeners).
  // Output: the renderer. Cost: a new WebGL context when one is made.
  function rendererFor(panel, dims = 2) {
    if (panel.renderer && panel.rendererDims !== dims) {
      if (typeof panel.renderer.destroy === 'function') panel.renderer.destroy();
      const fresh = panel.canvas.cloneNode(false);
      panel.observer.disconnect();
      panel.canvas.replaceWith(fresh);
      panel.canvas = fresh;
      panel.renderer = null;
    }
    if (!panel.renderer) {
      const three = dims === 3;
      panel.renderer = three ? createRenderer3D(panel.canvas) : createRenderer(panel.canvas);
      panel.rendererDims = dims;
      panel.renderer.enableInteraction({
        onHover: (index, clientX, clientY) => hover(panel, index, clientX, clientY),
        onRotate: (turned) => turnTogether(panel, turned),     // used by renderer3d.js only
      });
      panel.canvas.setAttribute('aria-label', three
        ? `${panel.label} 3D plot of the cells. Drag or use the arrow keys to rotate it.`
        : `${panel.label} plot of the cells`);
      if (three) {
        panel.canvas.tabIndex = 0;                            // a 3D picture turns with the arrow keys
        panel.renderer.setAxisTitles([1, 2, 3].map((k) => `${panel.label} ${k}`));   // the grid's axis titles
        if (orientation && linked()) panel.renderer.setView({ ...panel.renderer.getView(), ...orientation });   // join the others' angle
      } else {
        panel.canvas.removeAttribute('tabindex');
      }
      panel.observer = new ResizeObserver(() => panel.renderer.resize());   // the grid reflows without a window resize
      panel.observer.observe(panel.canvas);
    }
    return panel.renderer;
  }

  // Are the 3D panels' cameras linked ("Link 3D cameras", on by default)?
  const linked = () => !linkToggle || linkToggle.checked;

  // turnTogether(panel, { yaw, pitch })
  // What it is for: "Link 3D cameras". The visitor turned one 3D panel; turn
  //   every other 3D panel to the same angle. Only the angle is shared: each
  //   picture has its own size and center (four algorithms, four scales), so
  //   each panel keeps its own target and distance. Called by renderer3d.js
  //   for the visitor's own moves only, never for setView, so the panels
  //   cannot set each other off in a loop.
  // Cost: one setView and one draw per other 3D panel.
  function turnTogether(source, turned) {
    if (!linked()) return;
    orientation = { yaw: turned.yaw, pitch: turned.pitch };
    for (const other of panels) {
      if (other === source || other.rendererDims !== 3 || !other.renderer || !other.shown) continue;
      other.renderer.setView({ ...other.renderer.getView(), ...orientation });
      other.renderer.draw();
    }
  }

  // The mouse is over cell `index` of `panel` (or over none): mark the same
  // cell in the other panels, and tell the page for its tooltip.
  function hover(panel, index, clientX, clientY) {
    for (const other of panels) {
      if (other !== panel && other.renderer) other.renderer.setHighlight(index);
    }
    let detail = '';
    const entry = panel.shown;
    if (index !== null && colorToggle.checked && entry && entry.preservation) {
      const { values, k } = entry.preservation;
      detail = `${keptText(values[index], k)} in ${panel.label}`;
    }
    onHover(index, clientX, clientY, detail);
  }

  function show(next) {
    state = next;
    view.classList.remove('is-hidden');           // first: a canvas must be on screen to be measured
    const byPreservation = colorToggle.checked;
    cellLegend.classList.toggle('is-hidden', byPreservation);
    rampLegend.classList.toggle('is-hidden', !byPreservation);
    if (byPreservation && !ramp) ramp = readRamp(view);

    panels.forEach((panel, at) => {
      const entry = next.entries[at];
      const pictured = entry.positions !== null;
      panel.canvas.classList.toggle('is-hidden', !pictured);
      panel.empty.classList.toggle('is-hidden', pictured);
      panel.message.textContent = pictured ? '' : entry.message;
      panel.button.textContent = pictured ? '' : entry.action;
      panel.button.classList.toggle('is-hidden', pictured || !entry.action);   // nothing to press: no button
      showStatus(panel, pictured ? entry.status : '');
      // The score for the panel's label strip: style.css prints data-trust after the name.
      panel.title.dataset.trust = entry.trustworthiness !== null ? entry.trustworthiness.toFixed(3) : '';

      const row = rows[at];
      row.trust.textContent = entry.trustworthiness !== null ? entry.trustworthiness.toFixed(3) : BLANK;
      row.kept.textContent = entry.preservation ? entry.preservation.mean.toFixed(3) : BLANK;
      row.runtime.textContent = entry.runtimeMs !== null ? formatRuntime(entry.runtimeMs) : BLANK;
      row.view.textContent = entry.positions !== null ? `${entry.dims ?? 2}D` : BLANK;   // the picture's: 2D or 3D

      const before = panel.shown;
      panel.shown = pictured ? entry : null;
      if (!pictured) return;
      const renderer = rendererFor(panel, entry.dims ?? 2);
      // Colors: the labels, or this picture's own neighbor preservation once
      // its run has been scored. (A run that is still going has no scores
      // and keeps the label colors, as on its own tab.)
      const colors = byPreservation && entry.preservation ? preservationColors(entry.preservation.values, ramp) : next.cellColors;
      renderer.setColors(colors);
      renderer.setStyles(entry.styles);
      renderer.setPositions(entry.positions, entry.dims ?? 2);
      if (!before || before.runId !== entry.runId) renderer.setAutoFit(true);   // another run's picture: fit it; the same run keeps the user's zoom
      renderer.resize();                          // measures the canvas, fits if asked to, and draws
    });
  }

  // The next frame of the run whose picture panel `at` already shows.
  function frame(at, runId, positions, status, dims = 2) {
    const panel = panels[at];
    if (!state || !panel.shown || panel.shown.runId !== runId || (panel.shown.dims ?? 2) !== dims) return false;
    panel.shown.positions = positions;            // so that a later show(state) draws this frame, not an older one
    panel.shown.status = status;
    showStatus(panel, status);
    panel.renderer.setPositions(positions, dims);
    if (panel.renderer.getView().autoFit) panel.renderer.fitToData();   // follow the picture until the user takes over
    panel.renderer.draw();
    return true;
  }

  // The line over a panel's picture: what its run is doing, or nothing.
  function showStatus(panel, text) {
    if (panel.status.textContent !== text) panel.status.textContent = text;
    panel.status.classList.toggle('is-hidden', text === '');
  }

  function hide() {
    view.classList.add('is-hidden');
    for (const panel of panels) if (panel.renderer) panel.renderer.setHighlight(null);
  }

  // The camera of one panel (getView of its renderer), or null: for tests.
  function viewOf(id) {
    const panel = panels.find((each) => each.id === id);
    return panel && panel.renderer ? panel.renderer.getView() : null;
  }

  return { show, frame, hide, viewOf };
}


/**********************************************
 *   Pure helpers (no DOM, tested in Node)    *
 **********************************************/

// What a panel says about a run that is held back because the runs already
// going leave it no memory (fitsAlongside in src/limits.js).
export const HELD_TEXT = 'Waiting for memory: starts when another run has finished.';

// panelState(run)
// What it is for: what one panel of the Compare tab shows for the state its
//   tab's run is in: a picture or the box that stands in for one, the words,
//   and the button. One function, so that every state is listed in one place
//   and can be checked without a browser.
// Input:  { label, unavailable, error, held, connected, phase, statusText,
//           progress, hasPicture }
//           label       = the algorithm's name ("t-SNE")
//           unavailable = why this dataset cannot run it (a sentence), or null
//           error       = the message of the error that stopped it, or null
//           held        = is it waiting for memory to start?
//           connected   = has it been started on this dataset at all?
//           phase       = the worker's last phase ('done', 'paused', ...)
//           statusText  = that phase in words ("Optimizing...")
//           progress    = how far it is ("420 / 1000"), or ''
//           hasPicture  = does the run have a frame to draw?
// Output: { kind, picture, message, action, status }
//           kind    = 'unavailable' | 'failed' | 'notRun' | 'waiting' |
//                     'finished' | 'paused' | 'running'
//           picture = show the latest frame (false: the stand-in box)
//           message = the box's text; action = its button's text, or ''
//           status  = the label in the picture's corner, or ''. It is kept
//                     short, because it lies over the picture: while the
//                     run is counting up, only the count ("420 / 1000");
//                     otherwise the phase in words ("Scoring the result...").
// Cost:   O(1).
export function panelState({ label, unavailable, error, held, connected, phase, statusText, progress, hasPicture }) {
  const box = (kind, message, action = '') => ({ kind, picture: false, message, action, status: '' });
  if (unavailable) return box('unavailable', unavailable);
  if (error) return box('failed', `Stopped by an error: ${error}`, `Open ${label}`);   // its tab has the whole message, and Restart
  if (held) return { kind: 'waiting', picture: hasPicture, message: HELD_TEXT, action: '', status: 'Waiting for memory' };
  if (!connected) return box('notRun', 'Not run yet.', `Run ${label}`);
  if (phase === 'done') return { kind: 'finished', picture: hasPicture, message: '', action: '', status: '' };

  const count = progress.replace(/ /g, '\u00a0');             // no-break spaces: "420 / 1000" is never split over two lines
  const parts = /^(\d+) \/ (\d+)$/.exec(progress);
  const counting = parts !== null && Number(parts[1]) < Number(parts[2]);   // at "1000 / 1000" the run is doing something else
  if (phase === 'paused') {
    return { kind: 'paused', picture: hasPicture, message: statusText, action: '', status: progress ? `${statusText} ${count}` : statusText };
  }
  return { kind: 'running', picture: hasPicture, message: statusText, action: '', status: counting ? count : statusText };
}

// runSummary(kinds)
// What it is for: one sentence over the panels that says where the runs
//   stand, for a reader who cannot watch four pictures at once.
// Input:  the `kind` of every panel (panelState), in any order.
// Output: "2 running, 1 finished, 1 not run yet." Kinds nobody is in are
//         left out; '' for no panels.
// Cost:   O(panels).
const SUMMARY_WORDS = [
  ['running', 'running'], ['paused', 'paused'], ['waiting', 'waiting for memory'], ['finished', 'finished'],
  ['failed', 'stopped by an error'], ['notRun', 'not run yet'], ['unavailable', 'not possible with this data'],
];
export function runSummary(kinds) {
  const parts = [];
  for (const [kind, words] of SUMMARY_WORDS) {
    const count = kinds.filter((each) => each === kind).length;
    if (count > 0) parts.push(`${count} ${words}`);
  }
  return parts.length > 0 ? `${parts.join(', ')}.` : '';
}

// formatRuntime(ms)
// What it is for: a run's duration as a person would say it.
// Input:  milliseconds.
// Output: "0.8 s", "24.1 s" below a minute; "1 min 6 s" from there on.
export function formatRuntime(ms) {
  const seconds = ms / 1000;
  if (seconds < 59.95) return `${seconds.toFixed(1)} s`;       // 59.95 would print as "60.0 s"
  const whole = Math.round(seconds);
  return `${Math.floor(whole / 60)} min ${whole % 60} s`;
}

// parseHexColor(hex)
// What it is for: "#rrggbb" as the three numbers from 0 to 1 that WebGL wants.
export function parseHexColor(hex) {
  const text = hex.trim();
  if (!/^#[0-9a-f]{6}$/i.test(text)) throw new Error(`"${hex}" is not a #rrggbb color`);
  return [1, 3, 5].map((at) => parseInt(text.slice(at, at + 2), 16) / 255);
}

// rampColor(value, stops)
// What it is for: the color of one value on a sequential scale: `stops` are
//   evenly spaced colors from value 0 (first) to value 1 (last), and a value
//   in between gets the straight-line mix of the two stops around it.
// Input:  value = a number, clamped to 0..1; stops = at least two [r, g, b].
// Output: [r, g, b], each 0..1.
// Cost:   O(1).
export function rampColor(value, stops) {
  const clamped = Math.min(1, Math.max(0, value));
  const position = clamped * (stops.length - 1);              // 0 .. last stop, fractional
  const below = Math.min(Math.floor(position), stops.length - 2);
  const share = position - below;                             // how far toward the next stop
  const from = stops[below], to = stops[below + 1];
  return [0, 1, 2].map((channel) => from[channel] + share * (to[channel] - from[channel]));
}

// preservationColors(values, stops)
// What it is for: the color buffer of a panel when "Color by neighbor
//   preservation" is on: one color per cell from its preservation.
// Input:  values = one number from 0 to 1 per cell; stops as for rampColor.
// Output: Float32Array(3N) = r, g, b per cell, what renderer.setColors takes.
// Cost:   O(N) time and memory.
export function preservationColors(values, stops) {
  const rgb = new Float32Array(3 * values.length);
  for (let i = 0; i < values.length; i++) rgb.set(rampColor(values[i], stops), 3 * i);
  return rgb;
}

// readRamp(node)
// What it is for: the preservation scale, from the CSS custom property
//   --preservation-ramp as `node` sees it: a comma-separated list of #rrggbb
//   colors, lowest value first. (main.js reads it too, for the one plot.)
// Output: the stops as [r, g, b] lists, each 0..1. Throws if there are fewer than two.
export function readRamp(node) {
  const text = getComputedStyle(node).getPropertyValue('--preservation-ramp');
  const stops = text.split(',').map((part) => part.trim()).filter(Boolean).map(parseHexColor);
  if (stops.length < 2) throw new Error('style.css: --preservation-ramp must list at least two colors.');
  return stops;
}

// A new element with a class and, optionally, text.
function element(tag, className, text = '') {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}
