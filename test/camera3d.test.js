// The 3D plot's math (src/camera3d.js): matrices checked against matrices
// worked out by hand, round trips through invert, the orbit camera's moves,
// and fitting a known cloud of points.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  DEGREES, MAX_PITCH, FIELD_OF_VIEW,
  identity, perspective, lookAt, multiply, invert, transformPoint,
  createCamera, clampPitch, eyePosition, viewMatrix, orbit, dolly, pan,
  boundingSphere, fitDistance, fitCamera, clipPlanes,
} from '../src/camera3d.js';
import { mulberry32 } from '../src/tsne.js';

const close = (a, b, tolerance = 1e-5) => assert.ok(Math.abs(a - b) <= tolerance, `${a} is not within ${tolerance} of ${b}`);
const closeAll = (actual, expected, tolerance = 1e-5) => {
  assert.equal(actual.length, expected.length);
  for (let k = 0; k < expected.length; k++) close(actual[k], expected[k], tolerance);
};
const mat = () => new Float32Array(16);
// A matrix written the way it is printed (row by row), stored column-major.
const fromRows = (rows) => {
  const m = mat();
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) m[c * 4 + r] = rows[r][c];
  return m;
};
// Clip coordinates -> the -1..1 cube: divide by w.
const toNdc = (clip) => [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]];


/**********************************************
 *                  Matrices                  *
 **********************************************/

test('identity, and the column-major layout', () => {
  assert.deepEqual([...identity(mat())], [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  // A translation by (1, 2, 3): the numbers sit in m[12], m[13], m[14].
  const move = fromRows([[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]);
  assert.deepEqual([...move.subarray(12)], [1, 2, 3, 1]);
  assert.deepEqual(transformPoint([0, 0, 0, 0], move, 10, 20, 30), [11, 22, 33, 1]);
});

test('perspective matches the gluPerspective matrix worked out by hand', () => {
  // 90 degrees: f = cot(45) = 1. aspect 2, near 1, far 3:
  //   (far + near) / (near - far) = 4 / -2 = -2;  2 far near / (near - far) = 6 / -2 = -3
  const expected = fromRows([
    [0.5, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, -2, -3],
    [0, 0, -1, 0],
  ]);
  closeAll(perspective(mat(), 90 * DEGREES, 2, 1, 3), expected);

  // A point on the near plane lands at depth -1, on the far plane at +1.
  const m = perspective(mat(), 40 * DEGREES, 1.5, 2, 50);
  close(toNdc(transformPoint([], m, 0, 0, -2))[2], -1);
  close(toNdc(transformPoint([], m, 0, 0, -50))[2], 1);
  // w is the distance in front of the camera: twice as far, half the size on screen.
  const near = toNdc(transformPoint([], m, 1, 1, -10));
  const far = toNdc(transformPoint([], m, 1, 1, -20));
  close(far[0], near[0] / 2);
  close(far[1], near[1] / 2);
  // The top edge of the field of view lands on the top edge of the screen.
  close(toNdc(transformPoint([], m, 0, 10 * Math.tan(20 * DEGREES), -10))[1], 1);
});

test('lookAt matches gluLookAt for cameras worked out by hand', () => {
  // On the +z axis looking at the origin: just a move by -5 along z.
  closeAll(lookAt(mat(), [0, 0, 5], [0, 0, 0], [0, 1, 0]),
    fromRows([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -5], [0, 0, 0, 1]]));

  // On the +x axis looking at the origin: the camera's right is -z, its
  // forward is -x. So data +x points toward the camera (+z in camera space).
  const m = lookAt(mat(), [5, 0, 0], [0, 0, 0], [0, 1, 0]);
  closeAll(m, fromRows([[0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, -5], [0, 0, 0, 1]]));
  closeAll(transformPoint([], m, 5, 0, 0), [0, 0, 0, 1], 1e-6);       // the eye goes to the origin
  closeAll(transformPoint([], m, 0, 0, 0), [0, 0, -5, 1], 1e-6);      // the target straight ahead
  closeAll(transformPoint([], m, 0, 0, -1), [1, 0, -5, 1], 1e-6);     // -z in data is to the camera's right
});

test('multiply composes right to left and may write over its inputs', () => {
  const move = fromRows([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]);   // x + 1
  const scale = fromRows([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]]);  // x 2
  // scale x move: move first, then scale: (1 + 1) x 2 = 4
  assert.equal(transformPoint([], multiply(mat(), scale, move), 1, 0, 0)[0], 4);
  // move x scale: scale first: 1 x 2 + 1 = 3
  assert.equal(transformPoint([], multiply(mat(), move, scale), 1, 0, 0)[0], 3);
  closeAll(multiply(mat(), identity(mat()), scale), scale);

  // out may be a or b: same answer as into a fresh array.
  const expected = multiply(mat(), scale, move);
  const a = scale.slice();
  closeAll(multiply(a, a, move), expected);
  const b = move.slice();
  closeAll(multiply(b, scale, b), expected);
});

test('invert undoes a matrix: random matrices, a camera, and a projection round trip', () => {
  const random = mulberry32(7);
  for (let trial = 0; trial < 20; trial++) {
    const m = new Float64Array(16).map(() => random() * 4 - 2);
    const inverse = invert(new Float64Array(16), m);
    assert.ok(inverse, 'a random matrix is (almost surely) invertible');
    closeAll(multiply(new Float64Array(16), m, inverse), identity(new Float64Array(16)), 1e-9);
    closeAll(multiply(new Float64Array(16), inverse, m), identity(new Float64Array(16)), 1e-9);
  }

  // The inverse of a view matrix takes the camera's origin back to the eye.
  const view = lookAt(mat(), [3, 4, 5], [0, 1, 0], [0, 1, 0]);
  closeAll(transformPoint([], invert(mat(), view), 0, 0, 0), [3, 4, 5, 1]);

  // Project a point to the screen and back: the inverse of projection x view
  // turns its -1..1 coordinates back into the data point (after the divide by w).
  const viewProjection = multiply(mat(), perspective(mat(), FIELD_OF_VIEW, 1.3, 0.5, 40), view);
  const inverse = invert(mat(), viewProjection);
  for (const point of [[0, 1, 0], [1, 2, -3], [-2, 0.5, 1]]) {
    const ndc = toNdc(transformPoint([], viewProjection, ...point));
    const back = transformPoint([], inverse, ...ndc);
    closeAll(back.slice(0, 3).map((v) => v / back[3]), point, 1e-4);
  }

  // invert may write over its input.
  const m = view.slice();
  closeAll(invert(m, m), invert(mat(), view));
});

test('invert refuses a matrix with no inverse and leaves out alone', () => {
  const flat = fromRows([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]);   // squashes z to 0
  const out = mat().fill(7);
  assert.equal(invert(out, flat), null);
  assert.ok(out.every((v) => v === 7));
  assert.equal(invert(mat(), mat()), null);
});


/**********************************************
 *               The orbit camera             *
 **********************************************/

test('the camera sits on a sphere around its target', () => {
  const camera = createCamera({ targetX: 1, targetY: 2, targetZ: 3, distance: 10 });
  closeAll(eyePosition([], camera), [1, 2, 13]);                                    // yaw 0, pitch 0: on +z
  closeAll(eyePosition([], { ...camera, yaw: 90 * DEGREES }), [11, 2, 3]);          // a quarter turn: on +x
  closeAll(eyePosition([], { ...camera, pitch: 30 * DEGREES }), [1, 2 + 5, 3 + 10 * Math.cos(30 * DEGREES)]);
  // The view matrix puts the target straight ahead at the camera's distance, whatever the angles.
  for (const [yaw, pitch] of [[0, 0], [1, 0.5], [-2, -1.2], [3, 1.5]]) {
    const view = viewMatrix(mat(), { ...camera, yaw, pitch: clampPitch(pitch) });
    closeAll(transformPoint([], view, 1, 2, 3), [0, 0, -10, 1], 1e-5);
  }
});

test('pitch is clamped to +/- 89 degrees', () => {
  assert.equal(MAX_PITCH, 89 * DEGREES);
  assert.equal(clampPitch(2), MAX_PITCH);
  assert.equal(clampPitch(-2), -MAX_PITCH);
  assert.equal(clampPitch(0.3), 0.3);
  assert.equal(createCamera({ pitch: 10 }).pitch, MAX_PITCH);
  assert.equal(orbit(createCamera(), 0, -5).pitch, -MAX_PITCH);
  // Straight up is never reached, so the view matrix stays finite.
  assert.ok(viewMatrix(mat(), orbit(createCamera(), 0, 100)).every(Number.isFinite));
});

test('orbit and dolly return a new camera and leave the old one alone', () => {
  const camera = createCamera({ distance: 4, yaw: 0.1, pitch: 0.2 });
  const before = { ...camera };
  const turned = orbit(camera, 0.5, -0.1);
  close(turned.yaw, 0.6);
  close(turned.pitch, 0.1);
  assert.equal(turned.distance, 4);
  assert.equal(dolly(camera, 0.5).distance, 2);
  assert.equal(dolly(camera, 0).distance, 1e-9, 'never 0');
  assert.equal(dolly(camera, Infinity).distance, 1e12, 'never infinite');
  assert.deepEqual(camera, before);
});

test('pan moves the target so the data follows the drag, at any angle', () => {
  const cssHeight = 400, aspect = 1;
  const projection = perspective(mat(), FIELD_OF_VIEW, aspect, 0.1, 100);
  // Where a data point lands, in CSS pixels from the canvas center (y down).
  const onScreen = (camera, x, y, z) => {
    const matrix = multiply(mat(), projection, viewMatrix(mat(), camera));
    const ndc = toNdc(transformPoint([], matrix, x, y, z));
    return [ndc[0] * cssHeight / 2, -ndc[1] * cssHeight / 2];
  };
  for (const [yaw, pitch] of [[0, 0], [0.7, 0.3], [-2.5, -1.1]]) {
    const camera = createCamera({ targetX: 1, targetY: -1, targetZ: 2, distance: 8, yaw, pitch });
    const moved = pan(camera, 30, -12, cssHeight, FIELD_OF_VIEW);
    // The old target, seen by the moved camera, is where the drag ended.
    closeAll(onScreen(moved, 1, -1, 2), [30, -12], 1e-3);
    assert.equal(moved.distance, camera.distance);
    assert.equal(moved.yaw, camera.yaw);
  }
});


/**********************************************
 *          Fitting the camera to data        *
 **********************************************/

test('boundingSphere: the centroid and the farthest point', () => {
  // The 8 corners of a cube of side 2 centered on (10, 0, -5): radius sqrt(3).
  const cube = [];
  for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) cube.push(10 + x, y, -5 + z);
  const sphere = boundingSphere(Float32Array.from(cube));
  closeAll([sphere.x, sphere.y, sphere.z, sphere.radius], [10, 0, -5, Math.sqrt(3)]);

  // Not the smallest sphere: the centroid of a lopsided cloud is off-center.
  const lopsided = boundingSphere(Float32Array.from([0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0]));
  closeAll([lopsided.x, lopsided.radius], [1, 3]);

  // count uses only the first points; out is reused.
  const out = {};
  assert.equal(boundingSphere(Float32Array.from([1, 1, 1, 9, 9, 9]), 1, out), out);
  assert.deepEqual(out, { x: 1, y: 1, z: 1, radius: 0 });

  assert.equal(boundingSphere(new Float32Array(0)), null);
  assert.equal(boundingSphere(null), null);
  assert.equal(boundingSphere(Float32Array.from([0, 0, 0, NaN, 1, 1])), null);
  assert.equal(boundingSphere(Float32Array.from([0, 0, Infinity])), null);
});

test('fitDistance makes the sphere fill the tighter axis, minus 5% on each side', () => {
  const radius = 3;
  for (const aspect of [1, 2, 0.5]) {
    const d = fitDistance(radius, FIELD_OF_VIEW, aspect, 0.05);
    // The cone that just touches the sphere has half-angle asin(R / d); on the
    // tighter axis it should reach 90% of the way to the edge.
    const reach = Math.tan(Math.asin(radius / d)) / (Math.tan(FIELD_OF_VIEW / 2) * Math.min(1, aspect));
    close(reach, 0.9, 1e-9);
  }
  // Twice the radius, twice the distance.
  close(fitDistance(6, FIELD_OF_VIEW, 1, 0.05), 2 * fitDistance(3, FIELD_OF_VIEW, 1, 0.05), 1e-9);
});

test('a fitted camera shows the whole of a known cloud, filling 90% of the view', () => {
  // 2,000 points on the surface of a sphere of radius 5 around (1, 2, 3)
  // (seeded, so the test is the same every run).
  const random = mulberry32(42);
  const n = 2000;
  const cloud = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    // A uniform direction: z uniform in [-1, 1], angle uniform (Archimedes' hat-box theorem).
    const z = 2 * random() - 1, angle = 2 * Math.PI * random(), r = Math.sqrt(1 - z * z);
    cloud[3 * i] = 1 + 5 * r * Math.cos(angle);
    cloud[3 * i + 1] = 2 + 5 * r * Math.sin(angle);
    cloud[3 * i + 2] = 3 + 5 * z;
  }
  const sphere = boundingSphere(cloud);
  closeAll([sphere.x, sphere.y, sphere.z], [1, 2, 3], 0.25);
  close(sphere.radius, 5, 0.3);

  for (const aspect of [1, 1.6]) {
    for (const [yaw, pitch] of [[0, 0], [0.8, 0.4], [-2, -1]]) {
      const camera = fitCamera(createCamera({ yaw, pitch }), sphere, aspect, FIELD_OF_VIEW, 0.05);
      assert.equal(camera.yaw, yaw, 'the angle it looks from is kept');
      const centerDepth = camera.distance;
      const [near, far] = clipPlanes([], centerDepth, sphere.radius);
      const matrix = multiply(mat(), perspective(mat(), FIELD_OF_VIEW, aspect, near, far), viewMatrix(mat(), camera));
      let extent = 0;
      for (let i = 0; i < n; i++) {
        const [x, y, z] = toNdc(transformPoint([], matrix, cloud[3 * i], cloud[3 * i + 1], cloud[3 * i + 2]));
        assert.ok(z > -1 && z < 1, 'between the clipping planes');
        extent = Math.max(extent, Math.abs(y), Math.abs(x) * aspect);   // in units of the tighter (vertical) half-height
      }
      assert.ok(extent <= 0.9 + 1e-6, `inside the 5% padding (${extent})`);
      assert.ok(extent > 0.8, `and filling the view (${extent})`);
    }
  }
});

test('fitCamera falls back to radius 1 for a single point', () => {
  const camera = fitCamera(createCamera(), { x: 4, y: 5, z: 6, radius: 0 }, 1, FIELD_OF_VIEW, 0.05);
  assert.deepEqual([camera.targetX, camera.targetY, camera.targetZ], [4, 5, 6]);
  close(camera.distance, fitDistance(1, FIELD_OF_VIEW, 1, 0.05));
});

test('clipPlanes hugs the data, and stays valid inside it or behind the camera', () => {
  const [near, far] = clipPlanes([], 10, 2);
  close(near, 10 - 2.2, 1e-4);
  close(far, 10 + 2.2, 1e-4);
  // Inside the data: near is a small positive number, far is the back of the sphere.
  const [insideNear, insideFar] = clipPlanes([], 1, 5);
  close(insideFar, 6.5, 1e-4);
  close(insideNear, insideFar * 1e-4);
  // All of the data behind the camera: still 0 < near < far (nothing is drawn).
  const [behindNear, behindFar] = clipPlanes([], -20, 1);
  assert.ok(behindNear > 0 && behindNear < behindFar);
  // A single point: the planes do not collapse onto each other.
  const [pointNear, pointFar] = clipPlanes([], 7, 0);
  assert.ok(pointNear < 7 && 7 < pointFar);
});
