// Colors for the label columns of uploaded data, and the rule for a column
// with more categories than there are colors.
//
// The built-in PBMC3k data does not use this file: its eight colors come from
// data/meta.json (they are scanpy's).
//
// Nothing here touches the DOM, so it is tested in Node (test/palette.test.js).

// LABEL_PALETTE: 20 colors, in the order they are handed out.
//
// How the list was made. Start from the blue the built-in data uses for its
// largest cell type. Then, 19 times, add the color that is farthest from every
// color already in the list, out of a grid of about 1,700 candidates. A
// candidate had to stand out from the white plot (WCAG contrast of at least
// 2:1), be neither very dark nor very pale (OKLCH lightness 0.44 to 0.77) and
// be clearly a color and not a gray (OKLCH chroma of at least 0.11).
// "Farthest" is the smallest of three distances, each divided by the
// threshold it has to meet: normal vision (OKLab Delta E x 100 of at least
// 15), and simulated protanopia and deuteranopia, the two common kinds of
// red-green color blindness (at least 8; simulation of Machado, Oliveira &
// Fernandes 2009, "A physiologically-based model for simulation of color
// vision deficiency", IEEE TVCG 15(6)).
//
// What that buys, and what it does not:
//   - Any two of the first 8 colors meet all three thresholds.
//   - From the 9th color on that stops being possible: there is not enough
//     room in color space, least of all for a red-green color-blind viewer.
//     The list degrades slowly instead: the worst pair among all 20 is at 0.71
//     of the thresholds.
//   - So color is never the only way to tell categories apart on this page:
//     the legend names every category and the tooltip names the cell's.
// Because the largest category takes the first color (foldCategories below),
// the groups a picture is mostly made of get the colors that are easiest to
// tell apart.
export const LABEL_PALETTE = [
  '#1f77b4', '#970b44', '#21cd36', '#f87ef0', '#6a08ba',
  '#e44919', '#ae44fe', '#4bc1ad', '#bc3294', '#2e944e',
  '#864900', '#2f32e9', '#957cdb', '#6b3c79', '#f19b83',
  '#56b2fd', '#90a250', '#a04e62', '#d273b0', '#6058c9',
];

// The category that the smallest categories are folded into, and its color.
// Every palette color was chosen to be far from this gray as well.
export const OTHER_NAME = 'Other';
export const OTHER_COLOR = '#8a8a8a';

// The color of every cell when a dataset has no label column at all.
export const NO_LABEL_COLOR = '#1f77b4';

// foldCategories(codes, categories, maxColors)
// What it is for: turns a label column as it was read from a file into one
//   the page can draw: categories ordered from largest to smallest, a color
//   for each, and never more colors than the palette has. With more
//   categories than colors, the largest (maxColors - 1) keep a color each and
//   every other cell goes into one gray category called "Other".
// Input:  codes      = one category number per cell: Int32Array(n) (any
//                      array-like of integers from 0 to categories.length - 1).
//         categories = the name of each category number.
//         maxColors  = the most categories to keep, "Other" included.
//                      Default: the 20 of LABEL_PALETTE. At least 2.
// Output: { codes: Int32Array(n), categories: string[], colors: string[],
//           folded: number }
//         codes point into the NEW categories list. Category 0 is the largest
//         (ties: the one that was listed first). Categories that no cell has
//         are dropped. folded = how many of the original categories went
//         into "Other" (0 if none had to). If one of the kept categories is
//         itself named "Other", the gray one is called "Other (combined)" so
//         the two can be told apart.
// Cost:   O(n + c log c) time for n cells and c categories; O(n + c) memory.
export function foldCategories(codes, categories, maxColors = LABEL_PALETTE.length) {
  if (!(Number.isInteger(maxColors) && maxColors >= 2 && maxColors <= LABEL_PALETTE.length)) {
    throw new RangeError(`maxColors must be a whole number from 2 to ${LABEL_PALETTE.length}, got ${maxColors}`);
  }
  const n = codes.length;
  const c = categories.length;

  // How many cells each category has.
  const sizes = new Int32Array(c);
  for (let i = 0; i < n; i++) {
    const code = codes[i];
    if (!(Number.isInteger(code) && code >= 0 && code < c)) {
      throw new RangeError(`label code ${code} of cell ${i} is not a category number from 0 to ${c - 1}`);
    }
    sizes[code] += 1;
  }

  // The categories that have cells, largest first. Array.prototype.sort is
  // stable, so categories of equal size keep the order they were listed in.
  const order = [];
  for (let code = 0; code < c; code++) if (sizes[code] > 0) order.push(code);
  order.sort((a, b) => sizes[b] - sizes[a]);

  // More categories than colors: the last color slot is given up for "Other".
  const kept = order.length > maxColors ? maxColors - 1 : order.length;
  const folded = order.length - kept;

  const newCode = new Int32Array(c).fill(kept);       // by default: the "Other" slot (only reached if folded > 0)
  const names = [];
  const colors = [];
  for (let rank = 0; rank < kept; rank++) {
    newCode[order[rank]] = rank;
    names.push(String(categories[order[rank]]));
    colors.push(LABEL_PALETTE[rank]);
  }
  if (folded > 0) {
    names.push(names.includes(OTHER_NAME) ? `${OTHER_NAME} (combined)` : OTHER_NAME);
    colors.push(OTHER_COLOR);
  }

  const out = new Int32Array(n);
  for (let i = 0; i < n; i++) out[i] = newCode[codes[i]];
  return { codes: out, categories: names, colors, folded };
}
