// The box, gridlines and axis labels around the 3D plot (src/renderer3d.js),
// in the style of MATLAB's and matplotlib's 3D scatter plots: the data sit
// inside an axis-aligned box; the three walls of the box FARTHEST from the
// camera are drawn, with dotted gridlines at round tick values; tick numbers
// run along the box's outer edges, with an axis title beside each.
//
// Everything here is plain arithmetic on numbers and typed arrays (no WebGL,
// no DOM), so it is tested in Node (test/grid3d.test.js). renderer3d.js turns
// the results into line vertices and a label layer.
//
// Coordinates: data x, y, z, with y up on screen (the orbit camera is a
// turntable, see camera3d.js). So the "floor" is a wall perpendicular to y,
// and the two "side" walls are perpendicular to x and to z.

/**********************************************
 *                  Ticks                     *
 **********************************************/

// A "round" spacing for about `target` ticks across a span: 1, 2 or 5 times
// a power of ten.
// Input: span > 0; target = how many intervals are wanted (5 gives 4 to 8 ticks).
// Output: the step, a positive number. O(1).
// Source: Heckbert, "Nice numbers for graph labels", Graphics Gems (1990):
//   round span / target to 1, 2, 5 or 10 times a power of ten (cut points 1.5, 3 and 7.5, so a span of 35 in 5 steps gets 5s, not 10s).
export function niceStep(span, target = 5) {
  if (!(span > 0) || !Number.isFinite(span)) return 1;
  const raw = span / Math.max(1, target);
  const magnitude = 10 ** Math.floor(Math.log10(raw));   // the power of ten at or below raw
  const fraction = raw / magnitude;                      // 1 <= fraction < 10
  const nice = fraction < 1.5 ? 1 : fraction < 3 ? 2 : fraction < 7.5 ? 5 : 10;
  return nice * magnitude;
}

// The round tick values from min to max (both inclusive, within a hair of
// rounding), spaced by niceStep.
// Input: min <= max; target as in niceStep.
// Output: { values: number[], step, decimals } where decimals is how many
//   digits after the point the labels need (0 for a step of 5, 1 for 0.5).
//   O(number of ticks), at most about 2 * target + 1.
export function niceTicks(min, max, target = 5) {
  const step = niceStep(max - min, target);
  const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const values = [];
  const slack = step * 1e-6;                                // so 15.000000001 still counts as <= 15
  for (let k = Math.ceil((min - slack) / step); k * step <= max + slack; k++) {
    const value = Number((k * step).toFixed(decimals));    // 0.30000000000000004 -> 0.3
    values.push(Object.is(value, -0) ? 0 : value);
  }
  return { values, step, decimals };
}

// The text of one tick label: fixed decimals, and a real minus sign (U+2212),
// as typeset axes use, rather than a hyphen.
export function formatTick(value, decimals) {
  const text = value.toFixed(decimals);
  return text.startsWith('-') ? `−${text.slice(1)}` : text;
}


/**********************************************
 *                  The box                   *
 **********************************************/

// The axis-aligned box around the points, grown by `padding` (a fraction of
// each side's length) so that no point sits exactly on a wall. A side whose
// points all have one value (a flat cloud) gets a length of 1, or 10% of the
// longest side if that is bigger, so the box never collapses.
// Input: xyz = Float32Array(3N) [x0, y0, z0, x1, ...]; count = points to use;
//   padding = 0.03 for 3%; out = { min: [3], max: [3] } to write into.
// Output: out, or null if there are no points or any coordinate is not
//   finite (the same rule as camera3d.js's boundingSphere). O(N), no allocation.
export function dataBox(xyz, count, padding = 0, out = { min: [0, 0, 0], max: [0, 0, 0] }) {
  if (!xyz || !(count >= 1)) return null;
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < count; i++) {
    const x = xyz[3 * i], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
    if (x < x0) x0 = x; if (x > x1) x1 = x;
    if (y < y0) y0 = y; if (y > y1) y1 = y;
    if (z < z0) z0 = z; if (z > z1) z1 = z;
    if (x !== x || y !== y || z !== z) return null;       // NaN fails every comparison above, so check it here
  }
  if (!Number.isFinite(x0 + x1 + y0 + y1 + z0 + z1)) return null;
  const mins = [x0, y0, z0], maxes = [x1, y1, z1];
  const longest = Math.max(x1 - x0, y1 - y0, z1 - z0);
  for (let a = 0; a < 3; a++) {
    let low = mins[a], high = maxes[a];
    const flat = Math.max(1, 0.1 * longest);
    if (high - low < 1e-9 * Math.max(1, longest)) { low -= flat / 2; high += flat / 2; }
    const grow = (high - low) * padding;
    out.min[a] = low - grow;
    out.max[a] = high + grow;
  }
  return out;
}

// The sphere around the box (center and half its diagonal), in the shape
// camera3d.js's fitCamera and clipPlanes take. With the grid on, the camera
// fits and clips to this instead of to the points, so the walls are never
// cut off. Output: out = { x, y, z, radius }. O(1).
export function boxSphere(box, out = {}) {
  const dx = box.max[0] - box.min[0], dy = box.max[1] - box.min[1], dz = box.max[2] - box.min[2];
  out.x = (box.min[0] + box.max[0]) / 2;
  out.y = (box.min[1] + box.max[1]) / 2;
  out.z = (box.min[2] + box.max[2]) / 2;
  out.radius = Math.hypot(dx, dy, dz) / 2;
  return out;
}

// Which wall of each pair is the far one, seen from `eye` (the camera's
// position in data space, from camera3d.js's eyePosition).
// Output: out = [fx, fy, fz]: 1 if the far wall is at the box's max on that
//   axis, 0 if at its min. An eye exactly level with the center counts as
//   the min side (so the far wall is the max). O(1).
export function farSides(box, eye, out = [0, 0, 0]) {
  for (let a = 0; a < 3; a++) {
    const center = (box.min[a] + box.max[a]) / 2;
    out[a] = eye[a] <= center ? 1 : 0;                     // eye on the low side: the far wall is the high one
  }
  return out;
}

// The coordinate of a side of the box: side 1 = max, side 0 = min.
export function sideValue(box, axis, side) {
  return side ? box.max[axis] : box.min[axis];
}


/**********************************************
 *         Line vertices for the walls        *
 **********************************************/

// Every vertex is 4 floats: x, y, z, and "along", the distance from the
// line's start in dash lengths, which the fragment shader uses to cut the
// gridlines into dots (fract(along) < duty: drawn). The box's edges get
// along = 0 at both ends and are drawn solid.
export const GRID_VERTEX_FLOATS = 4;

// The other two axes of a wall perpendicular to `axis`.
const OTHERS = [[1, 2], [0, 2], [0, 1]];

// Writes one line segment from a to b (each [x, y, z]) into out at vertex
// number `at`; along runs 0 .. length / dash (or stays 0 if dash is 0).
function segment(out, at, a, b, dash) {
  const length = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  const end = dash > 0 ? length / dash : 0;
  let k = at * GRID_VERTEX_FLOATS;
  out[k++] = a[0]; out[k++] = a[1]; out[k++] = a[2]; out[k++] = 0;
  out[k++] = b[0]; out[k++] = b[1]; out[k++] = b[2]; out[k++] = end;
  return at + 2;
}

// The gridlines on the three far walls: on the wall perpendicular to axis a
// (at its far side), one line across the wall at each tick of each of the
// other two axes.
// Input: out = Float32Array with room (see gridVertexCapacity); box; ticks =
//   [x values, y values, z values]; far = farSides(); dash = a dash length in
//   data units (0 = solid).
// Output: the number of vertices written (2 per line). O(number of ticks).
export function gridLineVertices(out, box, ticks, far, dash) {
  let at = 0;
  const a3 = [0, 0, 0], b3 = [0, 0, 0];
  for (let wall = 0; wall < 3; wall++) {
    const [p, q] = OTHERS[wall];
    const plane = sideValue(box, wall, far[wall]);
    for (const [across, along] of [[p, q], [q, p]]) {      // lines at ticks of `across`, running along `along`
      for (const value of ticks[across]) {
        a3[wall] = plane; b3[wall] = plane;
        a3[across] = value; b3[across] = value;
        a3[along] = box.min[along]; b3[along] = box.max[along];
        at = segment(out, at, a3, b3, dash);
      }
    }
  }
  return at;
}

// The outline of the three far walls: each wall's four edges. The three
// edges where two walls meet are listed by both; they are written once.
// Output: the number of vertices written (18: nine edges). O(1).
export function boxEdgeVertices(out, box, far) {
  let at = 0;
  const seen = new Set();
  const a3 = [0, 0, 0], b3 = [0, 0, 0];
  for (let wall = 0; wall < 3; wall++) {
    const [p, q] = OTHERS[wall];
    const plane = sideValue(box, wall, far[wall]);
    for (const [fixed, runs] of [[p, q], [q, p]]) {
      for (const side of [0, 1]) {
        // The edge runs along `runs`, with `wall` and `fixed` held at one value each.
        const key = `${runs}:${wall}=${far[wall]}:${fixed}=${side}`;
        const twin = `${runs}:${fixed}=${side}:${wall}=${far[wall]}`;
        if (seen.has(key) || seen.has(twin)) continue;
        seen.add(key);
        a3[wall] = plane; b3[wall] = plane;
        a3[fixed] = sideValue(box, fixed, side); b3[fixed] = a3[fixed];
        a3[runs] = box.min[runs]; b3[runs] = box.max[runs];
        at = segment(out, at, a3, b3, 0);
      }
    }
  }
  return at;
}

// How many vertices gridLineVertices and boxEdgeVertices can write for these
// ticks: room to allocate. O(1).
export function gridVertexCapacity(ticks) {
  const [nx, ny, nz] = ticks.map((values) => values.length);
  return 2 * 2 * (nx + ny + nz) + 18;                     // each tick list is used on two walls, 2 vertices a line
}


/**********************************************
 *             Where the labels go            *
 **********************************************/

// Which box edge each axis's tick labels run along, as MATLAB places them:
//   x and z (the horizontal axes): the edges of the floor (the far y wall)
//     on the NEAR side, so the numbers sit in front of the box, not behind it.
//   y (up): one of the three upright edges not at the back corner: the one
//     drawn farthest left on screen (screenX tells where), so the numbers
//     sit at the box's left, like a 2D plot's y axis.
// Input: box; far = farSides(); screenX(x, y, z) = the CSS-pixel x where a
//   data point is drawn.
// Output: [edgeX, edgeY, edgeZ]: for each axis a, the [x, y, z] of the
//   edge's start (its own coordinate a is box.min[a]; the label positions
//   swap in each tick value). O(1).
export function labelEdges(box, far, screenX) {
  const floorY = sideValue(box, 1, far[1]);
  const nearX = sideValue(box, 0, 1 - far[0]);
  const nearZ = sideValue(box, 2, 1 - far[2]);
  const edgeX = [box.min[0], floorY, nearZ];
  const edgeZ = [nearX, floorY, box.min[2]];
  const middleY = (box.min[1] + box.max[1]) / 2;
  let edgeY = null;
  let leftmost = Infinity;
  for (const sx of [0, 1]) {
    for (const sz of [0, 1]) {
      if (sx === far[0] && sz === far[2]) continue;        // the back corner: hidden behind the walls' meeting line
      const x = sideValue(box, 0, sx), z = sideValue(box, 2, sz);
      const at = screenX(x, middleY, z);
      if (at < leftmost) { leftmost = at; edgeY = [x, box.min[1], z]; }
    }
  }
  if (!edgeY) edgeY = [nearX, box.min[1], nearZ];
  return [edgeX, edgeY, edgeZ];
}

// The angle (radians) of a line on screen from (x0, y0) to (x1, y1), turned
// by half a turn if needed so that text drawn along it reads left to right
// (or bottom to top): always in (-pi/2, pi/2]. O(1).
export function readableAngle(x0, y0, x1, y1) {
  let angle = Math.atan2(y1 - y0, x1 - x0);
  if (angle > Math.PI / 2) angle -= Math.PI;
  if (angle <= -Math.PI / 2) angle += Math.PI;
  return angle;
}
