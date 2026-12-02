// "Color by neighbor preservation": the decision and the words, with no DOM,
// so that they can be tested in Node (test/coloring.test.js).
//
// Every worker scores its finished picture and posts, for each cell, the
// share of its k nearest neighbors in the data that are still among its k
// nearest in the picture (knnPreservation in src/metrics.js). The page can
// color the cells by that number instead of by their label:
//   - on an algorithm's tab, in the one plot (src/main.js);
//   - on the Compare tab, in every panel (src/compare.js).
// One checkbox in each place, and one answer shared by both.
//
// The colors themselves are in src/compare.js (rampColor, preservationColors,
// readRamp: the scale is the CSS custom property --preservation-ramp).

// What the legend panel says while the checkbox is ticked but the tab on
// screen has nothing to color by yet.
export const WAITING_NOTE = "The colors change when this tab's run has finished and been scored.";
export const NOT_SCORED_NOTE = 'This run could not be scored (the data has too few cells), so the cells keep their colors.';

// coloringOf({ wanted, preservation, phase })
// What it is for: decides what the plot of one tab shows. Neighbor
//   preservation belongs to a finished, scored run: while a run is still
//   moving the dots there is nothing to color by, so the cells keep their
//   label colors until the scores arrive, and a line says why.
// Input:  wanted       = is "Color by neighbor preservation" ticked?
//         preservation = the tab's current run's scores ({ values, mean, k }),
//                        or null if that run has not been scored (yet).
//         phase        = the tab's phase ('done', 'optimizing', 'paused', ...).
// Output: { byPreservation: boolean, note: string }
//         byPreservation = color the cells by `preservation.values`.
//         note = '' or the sentence to show under the checkbox.
// Cost:   O(1).
export function coloringOf({ wanted, preservation, phase }) {
  if (!wanted) return { byPreservation: false, note: '' };
  if (preservation) return { byPreservation: true, note: '' };
  // A run that is 'done' has been through scoring: no scores then means the
  // data is too small for any (scoreAndReport in src/metrics.js).
  return { byPreservation: false, note: phase === 'done' ? NOT_SCORED_NOTE : WAITING_NOTE };
}

// keptText(value, k)
// What it is for: one cell's preservation in words, for the tooltip.
// Input:  value = the share of its neighbors the cell kept, 0 to 1 (a
//                 multiple of 1 / k, give or take 32-bit rounding);
//         k     = the number of neighbors compared.
// Output: "4 of 10 neighbors kept".
export function keptText(value, k) {
  return `${Math.round(value * k)} of ${k} neighbors kept`;
}

// preservationTitle(mean)
// What it is for: the legend's heading while the plot is colored by neighbor
//   preservation. The mean is printed as in the "Neighbors kept" readout and
//   in the Compare tab's table: three decimals.
// Output: "Neighbors kept (mean 0.208)".
export function preservationTitle(mean) {
  return `Neighbors kept (mean ${mean.toFixed(3)})`;
}
