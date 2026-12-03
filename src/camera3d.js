// The math behind the 3D plot (src/renderer3d.js): 4 x 4 matrices and an
// orbit camera. Plain arithmetic, no WebGL, so all of it is tested in Node
// (test/camera3d.test.js).
//
// Matrices
//   A matrix is a Float32Array(16) in COLUMN-MAJOR order: the 16 numbers are
//   the first column top to bottom, then the second column, and so on. That
//   is the order WebGL wants, because WebGL 1's uniformMatrix4fv only accepts
//   transpose = false (WebGL 1.0 specification, section 5.14.10). So element
//   (row r, column c) is m[c * 4 + r], and a translation (tx, ty, tz) sits in
//   m[12], m[13], m[14].
//   Every function writes its answer into an `out` array the caller owns, so
//   drawing a frame allocates nothing.
//
// The orbit camera ("turntable")
//   The camera circles a point called the target, always looking at it:
//     target    the point in data space the camera looks at and turns around
//     distance  how far the camera is from the target, in data units
//     yaw       the angle around the vertical (y) axis, in radians. 0 = the
//               camera is on the +z side of the target, looking toward -z,
//               so x points right and y points up, like a 2D plot
//     pitch     the angle above (+) or below (-) the horizontal plane, in
//               radians, kept within +/- 89 degrees so the camera never looks
//               straight down: there "up" would be undefined and the picture
//               would spin
//   The y axis of the data always stays vertical on screen (a turntable, not
//   a trackball), which is easier to keep one's bearings in.
//
//   Where the camera sits (spherical coordinates around the target):
//     eye = target + distance * (cos(pitch) sin(yaw), sin(pitch), cos(pitch) cos(yaw))

export const DEGREES = Math.PI / 180;           // multiply degrees by this to get radians
export const MAX_PITCH = 89 * DEGREES;          // the camera never goes closer than 1 degree to straight up or down
export const FIELD_OF_VIEW = 40 * DEGREES;      // the camera's vertical field of view
// Limits that keep the arithmetic finite however long someone scrolls.
export const MIN_DISTANCE = 1e-9;
export const MAX_DISTANCE = 1e12;


/**********************************************
 *                  Matrices                  *
 **********************************************/

// The identity matrix: leaves every point where it is.
// Input: out = Float32Array(16). Output: out. Time O(1), no allocation.
export function identity(out) {
  out.fill(0);
  out[0] = out[5] = out[10] = out[15] = 1;
  return out;
}

// A perspective projection: turns camera-space coordinates (camera at the
// origin, looking down -z, y up) into clip coordinates, which WebGL divides
// by w to get the -1..1 cube it draws. Things twice as far away come out half
// as big, because w = the distance in front of the camera.
// Input: out = Float32Array(16); fovY = vertical field of view in radians;
//   aspect = width / height of the canvas; near, far = the distances in front
//   of the camera between which anything is drawn (0 < near < far).
// Output: out. Time O(1), no allocation.
// Source: the matrix of gluPerspective (OpenGL 2.1 reference pages), with
//   f = cot(fovY / 2):
//     | f/aspect  0       0                        0                    |
//     | 0         f       0                        0                    |
//     | 0         0       (far+near)/(near-far)    2 far near/(near-far)|
//     | 0         0      -1                        0                    |
export function perspective(out, fovY, aspect, near, far) {
  const f = 1 / Math.tan(fovY / 2);
  const depth = 1 / (near - far);
  out.fill(0);
  out[0] = f / aspect;                  // row 0, column 0
  out[5] = f;                           // row 1, column 1
  out[10] = (far + near) * depth;       // row 2, column 2
  out[11] = -1;                         // row 3, column 2: w = -z, the distance in front of the camera
  out[14] = 2 * far * near * depth;     // row 2, column 3
  return out;
}

// The view matrix of a camera at `eye` looking at `target`, with `up` giving
// which way is up on screen: it moves the world so the camera is at the
// origin looking down -z (what perspective() expects).
// Input: out = Float32Array(16); eye, target, up = arrays of 3 numbers. `up`
//   must not point along the line of sight (the orbit camera's pitch limit
//   makes sure of that).
// Output: out. Time O(1), no allocation.
// Source: gluLookAt (OpenGL 2.1 reference pages). With
//   f = normalize(target - eye)   the direction the camera looks
//   s = normalize(f x up)         the camera's right
//   u = s x f                     the camera's true up
// the matrix is
//     |  s.x  s.y  s.z  -s.eye |
//     |  u.x  u.y  u.z  -u.eye |
//     | -f.x -f.y -f.z   f.eye |
//     |  0    0    0     1     |
export function lookAt(out, eye, target, up) {
  let fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
  let length = Math.hypot(fx, fy, fz);
  fx /= length; fy /= length; fz /= length;
  // s = f x up (cross product), then normalized
  let sx = fy * up[2] - fz * up[1];
  let sy = fz * up[0] - fx * up[2];
  let sz = fx * up[1] - fy * up[0];
  length = Math.hypot(sx, sy, sz);
  sx /= length; sy /= length; sz /= length;
  // u = s x f: already unit length, since s and f are unit and at right angles
  const ux = sy * fz - sz * fy;
  const uy = sz * fx - sx * fz;
  const uz = sx * fy - sy * fx;
  out[0] = sx; out[1] = ux; out[2] = -fx; out[3] = 0;     // column 0
  out[4] = sy; out[5] = uy; out[6] = -fy; out[7] = 0;     // column 1
  out[8] = sz; out[9] = uz; out[10] = -fz; out[11] = 0;   // column 2
  out[12] = -(sx * eye[0] + sy * eye[1] + sz * eye[2]);   // column 3: the translation
  out[13] = -(ux * eye[0] + uy * eye[1] + uz * eye[2]);
  out[14] = fx * eye[0] + fy * eye[1] + fz * eye[2];
  out[15] = 1;
  return out;
}

// out = a x b: the transform that applies b first, then a.
// Input: out, a, b = Float32Array(16). out may be the same array as a or b.
// Output: out. Time O(1) (64 multiplications), no allocation.
// Source: the definition of the matrix product, (a b)[r][c] = sum over k of
//   a[r][k] b[k][c], written for column-major storage. a is read into local
//   variables first, and b one column at a time, so writing into a or b
//   cannot corrupt numbers not yet read.
export function multiply(out, a, b) {
  const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];       // column 0 of a
  const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];       // column 1
  const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];     // column 2
  const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];   // column 3
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];   // column c of b
    out[c * 4] = a00 * b0 + a10 * b1 + a20 * b2 + a30 * b3;
    out[c * 4 + 1] = a01 * b0 + a11 * b1 + a21 * b2 + a31 * b3;
    out[c * 4 + 2] = a02 * b0 + a12 * b1 + a22 * b2 + a32 * b3;
    out[c * 4 + 3] = a03 * b0 + a13 * b1 + a23 * b2 + a33 * b3;
  }
  return out;
}

// The inverse of m: the transform that undoes it (invert(m) x m = identity).
// Used to turn a screen position back into a ray through the data.
// Input: out, m = Float32Array(16); out may be m.
// Output: out, or null (out untouched) if m has no inverse (determinant 0).
// Time O(1), no allocation.
// Source: the inverse is the adjugate divided by the determinant (Cramer's
//   rule). Every 3 x 3 cofactor is built from twelve 2 x 2 determinants of
//   the top two rows (b00..b05) and the bottom two rows (b06..b11), the
//   Laplace expansion by complementary minors; the determinant is
//   b00 b11 - b01 b10 + b02 b09 + b03 b08 - b04 b07 + b05 b06.
//   The same arrangement is used by the gl-matrix library's mat4.invert.
export function invert(out, m) {
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];
  // 2 x 2 determinants from columns 0 and 1 ...
  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  // ... and from columns 2 and 3
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;
  const determinant = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!determinant || !Number.isFinite(determinant)) return null;
  const k = 1 / determinant;
  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * k;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * k;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * k;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * k;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * k;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * k;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * k;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * k;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * k;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * k;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * k;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * k;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * k;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * k;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * k;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * k;
  return out;
}

// Apply m to the point (x, y, z), treated as (x, y, z, 1).
// Input: out = an array of 4 numbers (Float32Array(4) or a plain array);
//   m = Float32Array(16); x, y, z = numbers.
// Output: out = [x', y', z', w'], NOT divided by w': for a projection matrix
//   these are clip coordinates, and x'/w', y'/w', z'/w' are the -1..1
//   coordinates WebGL draws. Time O(1), no allocation.
// Source: the matrix-vector product, column-major: out[r] = sum over c of m[c*4+r] v[c].
export function transformPoint(out, m, x, y, z) {
  const x2 = m[0] * x + m[4] * y + m[8] * z + m[12];
  const y2 = m[1] * x + m[5] * y + m[9] * z + m[13];
  const z2 = m[2] * x + m[6] * y + m[10] * z + m[14];
  const w2 = m[3] * x + m[7] * y + m[11] * z + m[15];
  out[0] = x2; out[1] = y2; out[2] = z2; out[3] = w2;
  return out;
}


/**********************************************
 *               The orbit camera             *
 **********************************************/

// A new camera. Every field is a plain number, so a camera can be copied with
// { ...camera } and saved as it is (it is what the renderer's getView returns,
// plus autoFit).
// Input: optional overrides of any field. Output: { targetX, targetY, targetZ,
// distance, yaw, pitch }, pitch clamped. Time O(1).
export function createCamera(fields = {}) {
  const camera = { targetX: 0, targetY: 0, targetZ: 0, distance: 1, yaw: 0, pitch: 0, ...fields };
  camera.pitch = clampPitch(camera.pitch);
  return camera;
}

// pitch kept within +/- 89 degrees (see the top of this file).
// Input: radians. Output: radians. Time O(1).
export function clampPitch(pitch) {
  return clamp(pitch, -MAX_PITCH, MAX_PITCH);
}

// Where the camera is, in data space.
// Input: out = array of 3 numbers; camera. Output: out = [x, y, z]. O(1), no allocation.
// Source: spherical coordinates around the target (formula at the top of this file).
export function eyePosition(out, camera) {
  const flat = Math.cos(camera.pitch);              // length of the eye's offset projected onto the floor (y = 0) plane
  out[0] = camera.targetX + camera.distance * flat * Math.sin(camera.yaw);
  out[1] = camera.targetY + camera.distance * Math.sin(camera.pitch);
  out[2] = camera.targetZ + camera.distance * flat * Math.cos(camera.yaw);
  return out;
}

// Scratch arrays for viewMatrix, so that it allocates nothing per frame.
const eyeScratch = new Float64Array(3);
const targetScratch = new Float64Array(3);
const WORLD_UP = Object.freeze([0, 1, 0]);          // data y is up on screen (a turntable)

// The view matrix of the camera: lookAt(eye, target, world up).
// Input: out = Float32Array(16); camera. Output: out. O(1), no allocation.
export function viewMatrix(out, camera) {
  eyePosition(eyeScratch, camera);
  targetScratch[0] = camera.targetX;
  targetScratch[1] = camera.targetY;
  targetScratch[2] = camera.targetZ;
  return lookAt(out, eyeScratch, targetScratch, WORLD_UP);
}

// Turn the camera around its target by (dYaw, dPitch) radians.
// Input: camera, two angles. Output: a new camera (the input is not changed),
// pitch clamped. O(1).
export function orbit(camera, dYaw, dPitch) {
  return { ...camera, yaw: camera.yaw + dYaw, pitch: clampPitch(camera.pitch + dPitch) };
}

// Move the camera toward (factor < 1) or away from (factor > 1) its target
// ("dolly"): the target stays put, so the picture zooms about its middle.
// Input: camera; factor > 0, the ratio new distance / old distance.
// Output: a new camera, distance clamped to [MIN_DISTANCE, MAX_DISTANCE]. O(1).
export function dolly(camera, factor) {
  return { ...camera, distance: clamp(camera.distance * factor, MIN_DISTANCE, MAX_DISTANCE) };
}

// Slide the target (and the camera with it) so the picture follows a drag of
// (dx, dy) CSS pixels: drag right and the data moves right, under the mouse.
// Input: camera; dx, dy in CSS pixels (y down, as on screen); cssHeight = the
//   canvas height in CSS pixels; fovY = vertical field of view in radians.
// Output: a new camera. O(1).
// Source: at the target's distance d, the view is 2 d tan(fovY / 2) data
//   units tall (the height of the view frustum at depth d), so one CSS pixel
//   there is that divided by cssHeight. The camera's right and up directions
//   are the derivatives of eyePosition with respect to yaw and pitch, made
//   unit length:
//     right = ( cos(yaw), 0, -sin(yaw) )
//     up    = ( -sin(pitch) sin(yaw), cos(pitch), -sin(pitch) cos(yaw) )
//   (the same vectors as rows 0 and 1 of the view matrix).
export function pan(camera, dx, dy, cssHeight, fovY) {
  const unitsPerPixel = (2 * camera.distance * Math.tan(fovY / 2)) / cssHeight;
  const right = -dx * unitsPerPixel;     // the target moves against the drag, so the data moves with it
  const up = dy * unitsPerPixel;         // screen y grows downward; dragging down moves the target up
  const sinYaw = Math.sin(camera.yaw), cosYaw = Math.cos(camera.yaw);
  const sinPitch = Math.sin(camera.pitch), cosPitch = Math.cos(camera.pitch);
  return {
    ...camera,
    targetX: camera.targetX + right * cosYaw - up * sinPitch * sinYaw,
    targetY: camera.targetY + up * cosPitch,
    targetZ: camera.targetZ - right * sinYaw - up * sinPitch * cosYaw,
  };
}


/**********************************************
 *          Fitting the camera to data        *
 **********************************************/

// A sphere around every point: its center is the centroid (the mean of the
// points) and its radius the distance to the farthest point. Not the
// smallest possible sphere (that needs Welzl's or Ritter's algorithm), but it
// is simple, exact to compute, and moves smoothly as t-SNE moves the points,
// so a camera that follows it does not jump.
// Input: xyz = Float32Array(3N) [x0, y0, z0, x1, ...]; count = how many points
//   to use (default all); out = an object to write into (default a new one).
// Output: out = { x, y, z, radius }, or null if there are no points or any
//   coordinate is not a finite number. Time O(N) (two passes), no allocation
//   when `out` is given.
export function boundingSphere(xyz, count = xyz ? Math.floor(xyz.length / 3) : 0, out = {}) {
  if (!xyz || count < 1) return null;
  let sumX = 0, sumY = 0, sumZ = 0;
  for (let i = 0; i < count; i++) {
    sumX += xyz[3 * i];
    sumY += xyz[3 * i + 1];
    sumZ += xyz[3 * i + 2];
  }
  const x = sumX / count, y = sumY / count, z = sumZ / count;
  let farthestSquared = 0;
  for (let i = 0; i < count; i++) {
    const dx = xyz[3 * i] - x, dy = xyz[3 * i + 1] - y, dz = xyz[3 * i + 2] - z;
    const squared = dx * dx + dy * dy + dz * dz;
    if (squared > farthestSquared) farthestSquared = squared;
  }
  const radius = Math.sqrt(farthestSquared);
  if (!Number.isFinite(x + y + z + radius)) return null;    // a NaN or Infinity anywhere
  out.x = x; out.y = y; out.z = z; out.radius = radius;
  return out;
}

// How far from a sphere's center the camera must be for the sphere to fill
// the view, leaving `padding` (a fraction of the canvas) empty on each side
// of the tighter axis.
// Input: radius > 0; fovY = vertical field of view in radians; aspect =
//   canvas width / height; padding = 0.05 for 5%.
// Output: the distance. O(1).
// Source: seen from distance d, a sphere of radius R fills a cone of half-angle
//   alpha = asin(R / d) (the lines from the eye that just touch the sphere).
//   On screen, a direction at angle alpha from the middle lands at
//   tan(alpha) / tan(half field of view) of the way to the edge. Setting that
//   to (1 - 2 padding) for the narrower of the two axes, whose half field of
//   view has tangent min(tan(fovY/2), aspect tan(fovY/2)), and solving:
//   tan(alpha) = (1 - 2 padding) min(...), d = R / sin(alpha).
export function fitDistance(radius, fovY, aspect, padding) {
  const halfTangent = Math.tan(fovY / 2) * Math.min(1, aspect);   // the tighter axis
  const alpha = Math.atan((1 - 2 * padding) * halfTangent);
  return radius / Math.sin(alpha);
}

// The camera that shows the whole sphere: target at its center, distance from
// fitDistance. The direction it looks from (yaw, pitch) is kept, so refitting
// never spins the picture.
// Input: camera; sphere = { x, y, z, radius } (from boundingSphere); aspect;
//   fovY; padding. A radius of 0 (one point, or all points in one place) is
//   treated as 1, like the 2D renderer's fallback scale.
// Output: a new camera. O(1).
export function fitCamera(camera, sphere, aspect, fovY, padding) {
  const radius = sphere.radius > 0 ? sphere.radius : 1;
  return {
    ...camera,
    targetX: sphere.x, targetY: sphere.y, targetZ: sphere.z,
    distance: clamp(fitDistance(radius, fovY, aspect, padding), MIN_DISTANCE, MAX_DISTANCE),
  };
}

// The near and far clipping distances for perspective(): as close together
// as possible around the data (so the depth buffer's precision is spent where
// the points are), but never cutting a point off. If the camera is inside
// the data, near is 1/10,000 of far: points closer than that are not drawn.
// Input: out = array of 2 numbers; centerDepth = how far the data's sphere
//   center is in front of the camera (negative = behind it); radius = the
//   sphere's radius. Output: out = [near, far], 0 < near < far. O(1).
// Source: a point of the sphere is between centerDepth - radius and
//   centerDepth + radius in front of the camera; 10% is added on both sides
//   for rounding and for the size of the points themselves.
export function clipPlanes(out, centerDepth, radius) {
  const reach = radius * 1.1 + 1e-6 * Math.max(1, Math.abs(centerDepth));   // never 0, even for one point
  const far = Math.max(centerDepth + reach, 1e-6);
  const near = Math.max(centerDepth - reach, far * 1e-4);
  out[0] = near;
  out[1] = far;
  return out;
}

function clamp(value, low, high) {
  return Math.min(Math.max(value, low), high);
}
