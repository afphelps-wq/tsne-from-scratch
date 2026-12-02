// A small line chart of KL divergence against iteration, drawn with plain
// Canvas 2D. No libraries.
//
//   const chart = createKlChart(canvas, { iterations, marker });
//       iterations: the right end of the X axis (the left end is 0)
//       marker: optional { iter, label }, a dashed vertical line with a label
//   chart.reset();          // a new run: forget every point
//   chart.add(iter, kl);    // one new KL value
//   chart.resize();         // call when the canvas changes size
//
// Every method repaints the chart. The Y axis runs from 0 to the largest KL
// added since the last reset, plus a little headroom so the line never
// touches the top.

// Appearance settings, all in one place. Sizes are in CSS pixels. The colors
// and the font are not here: they come from style.css (see readStyle).
export const config = {
  headroom: 1.1,                    // top of the Y axis = largest KL so far x this
  lineWidth: 2,                     // the KL line, unless style.css sets --chart-line-width
  dotRadius: 3,                     // the dot on the newest point
  gap: 4,                           // space between a mark and its text
  markerDash: [4, 4],               // the marker line: 4 pixels on, 4 off
  lineVariable: '--color-accent',   // CSS custom properties that hold the colors
  axisVariable: '--color-border',
  textVariable: '--color-text',
  mutedVariable: '--color-muted',
  markerVariable: '--chart-marker-color',     // the marker line; the muted color if it is not set
  lineWidthVariable: '--chart-line-width',    // the KL line's thickness in pixels
};

export function createKlChart(canvas, { iterations = 1000, marker = null } = {}) {
  const context = canvas.getContext('2d');
  const style = readStyle(canvas);    // read once: restyling means editing style.css and reloading
  const margin = measureMargins(context, style);

  const points = [];            // { iter, kl }, in the order they were added
  let cssWidth = 1, cssHeight = 1;    // canvas size in CSS pixels
  let pixelRatio = 1;                 // device pixels per CSS pixel (2 on Retina)
  let area = plotArea(cssWidth, cssHeight, margin);

  function reset() {
    points.length = 0;
    draw();
  }

  function add(iter, kl) {
    if (!Number.isFinite(kl)) return;   // a run that blew up has no place on the chart
    points.push({ iter, kl });
    draw();
  }

  // Match the drawing buffer to the canvas's size on screen, the same way
  // renderer.js does: width/height = CSS size x devicePixelRatio, or the
  // lines and text come out blurry on a Retina screen.
  function resize() {
    pixelRatio = window.devicePixelRatio || 1;
    cssWidth = Math.max(1, canvas.clientWidth);
    cssHeight = Math.max(1, canvas.clientHeight);
    const width = Math.round(cssWidth * pixelRatio);
    const height = Math.round(cssHeight * pixelRatio);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;     // setting these clears the canvas,
      canvas.height = height;
    }
    area = plotArea(cssWidth, cssHeight, margin);
    draw();                     // so repaint straight away
  }

  function draw() {
    const maxKl = axisTop(points, config.headroom);
    const at = (iter, kl) => toPixel(iter, kl, iterations, maxKl, area);
    const origin = at(0, 0);                  // bottom left corner of the plot area
    const corner = at(iterations, maxKl);     // top right corner

    // Draw in CSS pixels from here on: one unit = pixelRatio device pixels.
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    context.clearRect(0, 0, cssWidth, cssHeight);
    context.font = style.font;

    // Axes: the left and bottom edges of the plot area.
    context.strokeStyle = style.axis;
    context.lineWidth = 1;
    context.setLineDash([]);
    context.beginPath();
    context.moveTo(crisp(origin.x), corner.y);
    context.lineTo(crisp(origin.x), crisp(origin.y));
    context.lineTo(corner.x, crisp(origin.y));
    context.stroke();

    // Axis names and end values.
    context.fillStyle = style.muted;
    text('KL', origin.x - config.gap, corner.y - config.gap, 'right', 'bottom');
    text('0', origin.x - config.gap, origin.y, 'right', 'bottom');
    if (points.length > 0) text(maxKl.toFixed(1), origin.x - config.gap, corner.y, 'right', 'top');
    text('0', origin.x, origin.y + config.gap, 'left', 'top');
    text('iteration', (origin.x + corner.x) / 2, origin.y + config.gap, 'center', 'top');
    text(String(iterations), corner.x, origin.y + config.gap, 'right', 'top');

    // The marker: a dashed vertical line, with its label above the plot area.
    if (marker && marker.iter >= 0 && marker.iter <= iterations) {
      const x = at(marker.iter, 0).x;
      context.strokeStyle = style.marker;
      context.setLineDash(config.markerDash);
      context.beginPath();
      context.moveTo(crisp(x), corner.y);
      context.lineTo(crisp(x), origin.y);
      context.stroke();
      context.setLineDash([]);
      // Start the label at the line, unless that would run off the right edge.
      const label = style.uppercase ? marker.label.toUpperCase() : marker.label;   // measured as it will be drawn
      const labelX = Math.max(0, Math.min(x, cssWidth - context.measureText(label).width));
      text(marker.label, labelX, corner.y - config.gap, 'left', 'bottom');
    }

    if (points.length === 0) return;

    // The KL line, oldest point to newest.
    context.strokeStyle = style.line;
    context.lineWidth = style.lineWidth;
    context.lineJoin = 'round';
    context.beginPath();
    for (const { iter, kl } of points) {
      const { x, y } = at(iter, kl);
      context.lineTo(x, y);     // on an empty path, lineTo only moves there
    }
    context.stroke();

    // A dot on the newest point, and its value just to the right of it.
    const newest = points[points.length - 1];
    const end = at(newest.iter, newest.kl);
    context.fillStyle = style.line;
    context.beginPath();
    context.arc(end.x, end.y, config.dotRadius, 0, 2 * Math.PI);
    context.fill();
    context.fillStyle = style.text;
    text(newest.kl.toFixed(3), end.x + config.dotRadius + config.gap, end.y, 'left', 'middle');
  }

  function text(string, x, y, align, baseline) {
    context.textAlign = align;
    context.textBaseline = baseline;
    // Canvas text ignores CSS text-transform, so it is applied here.
    context.fillText(style.uppercase ? string.toUpperCase() : string, x, y);
  }

  resize();
  return { reset, add, resize };
}


/**********************************************
 *   Chart math (no canvas, tested in Node)   *
 **********************************************/

// The rectangle inside the axes: the canvas with a margin taken off each side
// for the labels. Sizes in CSS pixels, never smaller than 1 x 1.
export function plotArea(cssWidth, cssHeight, margin) {
  return {
    left: margin.left,
    top: margin.top,
    width: Math.max(1, cssWidth - margin.left - margin.right),
    height: Math.max(1, cssHeight - margin.top - margin.bottom),
  };
}

// The KL value at the top of the Y axis: the largest one in `points`, times
// `headroom`. With nothing to show yet it is 1, so toPixel never divides by 0.
export function axisTop(points, headroom) {
  let largest = 0;
  for (const { kl } of points) if (kl > largest) largest = kl;
  return largest > 0 ? largest * headroom : 1;
}

// Where the data point (iter, kl) lands on the canvas, in CSS pixels from the
// canvas's top-left corner. Iteration 0..maxIter spreads over the area's
// width and KL 0..maxKl over its height. Canvas y grows downward and KL grows
// upward, hence the "1 -".
export function toPixel(iter, kl, maxIter, maxKl, area) {
  return {
    x: area.left + (iter / maxIter) * area.width,
    y: area.top + (1 - kl / maxKl) * area.height,
  };
}


/**********************************************
 *              Canvas plumbing               *
 **********************************************/

// A 1-pixel line drawn at a whole-number coordinate straddles two pixels and
// comes out gray and blurry. Half a pixel over, it fills exactly one.
function crisp(value) {
  return Math.round(value) + 0.5;
}

// Colors, font, letter case and line thickness come from CSS, so restyling
// never means editing this file. Canvas 2D takes CSS color text as it is, so
// there is nothing to convert.
function readStyle(canvas) {
  const computed = getComputedStyle(canvas);
  const color = (variable) => computed.getPropertyValue(variable).trim() || computed.color;
  return {
    line: color(config.lineVariable),
    axis: color(config.axisVariable),
    text: color(config.textVariable),
    muted: color(config.mutedVariable),
    marker: computed.getPropertyValue(config.markerVariable).trim() || color(config.mutedVariable),
    lineWidth: parseFloat(computed.getPropertyValue(config.lineWidthVariable)) || config.lineWidth,
    uppercase: computed.textTransform === 'uppercase',   // text-transform on the canvas, applied when text is drawn
    font: `${computed.fontSize} ${computed.fontFamily}`,   // the canvas's own font, set in style.css
    fontSize: parseFloat(computed.fontSize),
  };
}

// Room around the plot area for the text that sits there: one line of text
// above (the marker's label) and below (the X axis), the widest Y-axis value
// on the left, and the newest point's value on the right.
function measureMargins(context, style) {
  context.font = style.font;
  const widthOf = (sample) => Math.ceil(context.measureText(sample).width);
  const lineOfText = Math.ceil(style.fontSize) + 2 * config.gap;
  return {
    top: lineOfText,
    bottom: lineOfText,
    left: widthOf('00.0') + config.gap,
    right: config.dotRadius + config.gap + widthOf('00.000'),
  };
}
