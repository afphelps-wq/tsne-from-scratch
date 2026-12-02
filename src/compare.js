// The Compare tab: the latest finished picture of every algorithm side by
// side, with the scores every worker computes the same way (src/metrics.js).
//
//   const compare = createCompare({ view, grid, tableBody, colorToggle, cellLegend, rampLegend,
//                                   algorithms, onRun, onHover });
//   compare.show({ entries, cellColors });   // (re)draw everything from the page's state
//   compare.hide();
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
//         onRun(id)   called when a panel's button is pressed: open that tab
//         onHover(index | null, clientX, clientY, detail)
//                     called with the cell under the mouse in any panel;
//                     detail is a line of text about it, or '' (for the tooltip)
// Output: { show({ entries, cellColors }), hide() }
//         entries = one per algorithm, in the same order:
//           { result, message, action }
//           result  = null, or the tab's latest finished run:
//                     { positions: Float32Array(2N), styles: Uint8Array | null,
//                       trustworthiness, k,
//                       preservation: { values: Float32Array(N), mean, k } | null,
//                       runtimeMs }
//           message = what to say in the panel while there is no result
//           action  = the text of its button, or '' for no button
//         cellColors = Float32Array(3N): each cell's cell-type color.
// Cost:   show() re-uploads every panel's positions and colors: O(panels x N).
export function createCompare({ view, grid, tableBody, colorToggle, cellLegend, rampLegend, algorithms, onRun, onHover }) {
  const panels = algorithms.map((algorithm) => buildPanel(algorithm));
  const rows = algorithms.map((algorithm) => buildRow(algorithm));
  let ramp = null;        // the preservation color scale as [r, g, b] stops, read from CSS on first use
  let state = null;       // what show() was last given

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
    const section = element('section', 'compare-panel');
    section.setAttribute('aria-labelledby', title.id);
    section.append(title, canvas, empty);
    return { id, label, section, title, canvas, empty, message, button, renderer: null, shown: null };
  }

  // One row of the scores table.
  function buildRow({ label }) {
    const tr = element('tr', 'metrics-row');
    const name = element('th', 'metrics-name', label);
    name.scope = 'row';
    const cells = ['trust', 'kept', 'runtime'].map(() => element('td', 'metrics-value', BLANK));
    tr.append(name, ...cells);
    return { tr, trust: cells[0], kept: cells[1], runtime: cells[2] };
  }

  // The first time a panel has something to draw: give its canvas a renderer.
  // (Not before: a WebGL context is not free, and the canvas has to be on
  // screen for the renderer to measure it.)
  function rendererFor(panel) {
    if (!panel.renderer) {
      panel.renderer = createRenderer(panel.canvas);
      panel.renderer.enableInteraction({ onHover: (index, clientX, clientY) => hover(panel, index, clientX, clientY) });
      new ResizeObserver(() => panel.renderer.resize()).observe(panel.canvas);   // the grid reflows without a window resize
    }
    return panel.renderer;
  }

  // The mouse is over cell `index` of `panel` (or over none): mark the same
  // cell in the other panels, and tell the page for its tooltip.
  function hover(panel, index, clientX, clientY) {
    for (const other of panels) {
      if (other !== panel && other.renderer) other.renderer.setHighlight(index);
    }
    let detail = '';
    const result = panel.shown;
    if (index !== null && colorToggle.checked && result && result.preservation) {
      const { values, k } = result.preservation;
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
      const { result, message, action } = next.entries[at];
      panel.canvas.classList.toggle('is-hidden', !result);
      panel.empty.classList.toggle('is-hidden', Boolean(result));
      panel.message.textContent = result ? '' : message;
      panel.button.textContent = result ? '' : action;
      // The score for the panel's label strip: style.css prints data-trust after the name.
      panel.title.dataset.trust = result && result.trustworthiness !== null ? result.trustworthiness.toFixed(3) : '';
      panel.button.classList.toggle('is-hidden', !action);   // an algorithm the dataset cannot run: nothing to press

      const row = rows[at];
      row.trust.textContent = result && result.trustworthiness !== null ? result.trustworthiness.toFixed(3) : BLANK;
      row.kept.textContent = result && result.preservation ? result.preservation.mean.toFixed(3) : BLANK;
      row.runtime.textContent = result ? formatRuntime(result.runtimeMs) : BLANK;

      if (!result) { panel.shown = null; return; }
      const renderer = rendererFor(panel);
      // Colors: the cell types, or this picture's own neighbor preservation.
      // (A result scored without preservation keeps its cell-type colors.)
      const colors = byPreservation && result.preservation ? preservationColors(result.preservation.values, ramp) : next.cellColors;
      renderer.setColors(colors);
      renderer.setStyles(result.styles);
      renderer.setPositions(result.positions);
      if (panel.shown !== result) renderer.setAutoFit(true);    // a new picture: fit it; an old one keeps the user's zoom
      panel.shown = result;
      renderer.resize();                          // measures the canvas, fits if asked to, and draws
    });
  }

  function hide() {
    view.classList.add('is-hidden');
    for (const panel of panels) if (panel.renderer) panel.renderer.setHighlight(null);
  }

  return { show, hide };
}


/**********************************************
 *   Pure helpers (no DOM, tested in Node)    *
 **********************************************/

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
