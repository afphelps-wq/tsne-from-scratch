// The 3D renderer (src/renderer3d.js).
//
// Two kinds of test, as in test/rendererStyles.test.js. The pure parts
// (point size by distance, projecting points to the screen, hover picking,
// the back-to-front sort) run as they are, on hand-made cases. The drawing
// needs WebGL, which Node does not have, so createRenderer3D is given a
// stand-in context that records the calls made on it: enough to check WHAT
// the renderer asks WebGL to do, though not the pixels (those were checked
// in a browser).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  createRenderer3D, config, STYLE,
  perspectivePointSize, projectPoints, findNearest3D, sortBackToFront,
} from '../src/renderer3d.js';
import {
  DEGREES, FIELD_OF_VIEW, createCamera, viewMatrix, perspective, multiply, fitDistance,
} from '../src/camera3d.js';

// These tests check the points, camera and gizmo on their own, so the grid
// (config.showGrid) is off here; the grid's own tests switch it on.
config.showGrid = false;

const close = (a, b, tolerance = 1e-5) => assert.ok(Math.abs(a - b) <= tolerance, `${a} is not within ${tolerance} of ${b}`);
const mat = () => new Float32Array(16);

// projection x view for a camera on a cssWidth x cssHeight canvas.
function cameraMatrix(camera, cssWidth, cssHeight, near = 0.5, far = 100) {
  return multiply(mat(), perspective(mat(), FIELD_OF_VIEW, cssWidth / cssHeight, near, far), viewMatrix(mat(), camera));
}
const SIZING = { base: 5, referenceDepth: 10, min: 1, max: 20 };


/**********************************************
 *          Point size by distance            *
 **********************************************/

test('perspectivePointSize: base size at the target, inversely proportional to depth, clamped', () => {
  assert.equal(perspectivePointSize(5, 10, 10, 1, 100), 5, 'at the reference depth: the base size');
  assert.equal(perspectivePointSize(5, 10, 20, 1, 100), 2.5, 'twice as far: half the size');
  assert.equal(perspectivePointSize(5, 10, 5, 1, 100), 10, 'half as far: twice the size');
  assert.equal(perspectivePointSize(5, 10, 1000, 1, 100), 1, 'never below the smallest point the GPU draws');
  assert.equal(perspectivePointSize(5, 10, 0.01, 1, 20), 20, 'never above the largest allowed');
  assert.equal(perspectivePointSize(5, 10, 0, 1, 20), 1, 'at or behind the camera: never drawn');
  assert.equal(perspectivePointSize(5, 10, -3, 1, 20), 1);
  assert.equal(perspectivePointSize(5, 10, NaN, 1, 20), 1);
});


/**********************************************
 *         Projecting to the screen           *
 **********************************************/

test('projectPoints puts points where the camera sees them, with depth and drawn radius', () => {
  // Camera 10 units in front of the origin on a 200 x 100 canvas.
  const camera = createCamera({ distance: 10 });
  const matrix = cameraMatrix(camera, 200, 100);
  const f = 1 / Math.tan(FIELD_OF_VIEW / 2);
  const xyz = Float32Array.from([
    0, 0, 0,        // the target: the middle of the canvas
    1, 0, 0,        // right of it
    0, 1, 0,        // above it
    0, 0, 5,        // in front of it, on the same line of sight
    0, 0, 20,       // behind the camera
    0, 0, -500,     // beyond the far plane
  ]);
  const out = new Float32Array(4 * 6).fill(-1);
  assert.equal(projectPoints(out, xyz, 6, matrix, 200, 100, SIZING), out);

  assert.deepEqual([...out.subarray(0, 4)].map((v) => Math.round(v * 1e4) / 1e4), [100, 50, 10, 2.5]);
  // x: clip x / w = (f / aspect) x / depth, then mapped from -1..1 to 0..200.
  close(out[4], ((f / 2 / 10 + 1) / 2) * 200, 1e-3);
  close(out[5], 50, 1e-4);
  // y: screen y grows downward, so a point above the target has a smaller y.
  close(out[9], ((1 - f / 10) / 2) * 100, 1e-3);
  // In front: same place on screen, nearer (depth 5), drawn twice as big.
  close(out[12], 100, 1e-4);
  close(out[13], 50, 1e-4);
  close(out[14], 5, 1e-4);
  close(out[15], 5, 1e-4);
  // Behind the camera and beyond the far plane: not on screen (NaN), radius 0, depth still written.
  for (const i of [4, 5]) {
    assert.ok(Number.isNaN(out[4 * i]) && Number.isNaN(out[4 * i + 1]), `point ${i} is off screen`);
    assert.equal(out[4 * i + 3], 0);
  }
  close(out[18], -10, 1e-4);

  // count limits the work: later entries are left alone.
  const partial = new Float32Array(8).fill(-1);
  projectPoints(partial, xyz, 1, matrix, 200, 100, SIZING);
  assert.deepEqual([...partial.subarray(4)], [-1, -1, -1, -1]);
});


/**********************************************
 *               Hover picking                *
 **********************************************/

// A `projected` array from rows of [screen x, screen y, depth, radius].
const rows = (...entries) => Float32Array.from(entries.flat());

test('two points on the same line of sight: the one in front wins, whatever the order', () => {
  // Real projection: the camera is on +z, so (0, 0, 5) is in front of (0, 0, 0).
  const matrix = cameraMatrix(createCamera({ distance: 10 }), 200, 200);
  for (const [xyz, front] of [
    [Float32Array.from([0, 0, 0, 0, 0, 5]), 1],
    [Float32Array.from([0, 0, 5, 0, 0, 0]), 0],
  ]) {
    const projected = projectPoints(new Float32Array(8), xyz, 2, matrix, 200, 200, SIZING);
    assert.equal(findNearest3D(projected, 2, 100, 100, 8), front);
    assert.equal(findNearest3D(projected, 2, 101, 99, 8), front, 'a little off center: still the front one');
  }
  // Hand-made: exactly the same screen position, depths 10 and 4.
  assert.equal(findNearest3D(rows([50, 50, 10, 3], [50, 50, 4, 3]), 2, 50, 50, 8), 1);
  assert.equal(findNearest3D(rows([50, 50, 4, 3], [50, 50, 10, 3]), 2, 50, 50, 8), 0);
});

test('what is drawn under the mouse wins over a nearer point beside it', () => {
  // Point 0 is far but exactly under the mouse; point 1 is near but its disc
  // (radius 2) ends before the mouse, 5 pixels away. Point 0 is what is seen there.
  const projected = rows([50, 50, 30, 2], [55, 50, 5, 2]);
  assert.equal(findNearest3D(projected, 2, 50, 50, 8), 0);
  // Point 1's disc grows to cover the mouse: it hides point 0 there, so it wins.
  assert.equal(findNearest3D(rows([50, 50, 30, 2], [55, 50, 5, 6]), 2, 50, 50, 8), 1);
});

test('no disc under the mouse: the nearest on screen within the radius, the nearer to the camera on a tie', () => {
  // Discs of radius 1, at 10, 7 and 6 pixels from the mouse at (0, 0), and one far away.
  const projected = rows([10, 0, 9, 1], [0, 7, 1, 1], [0, -6, 9, 1], [100, 100, 1, 1]);
  assert.equal(findNearest3D(projected, 4, 0, 0, 8), 2, '6 pixels beats 7, even though 7 is nearer the camera');
  assert.equal(findNearest3D(projected, 4, 0, 0, 12), 2, 'a bigger reach changes nothing');
  assert.equal(findNearest3D(projected, 4, 0, 0, 5), null, 'nothing within 5 pixels');
  assert.equal(findNearest3D(projected, 0, 0, 0, 8), null, 'no points');
  // Both 6 pixels away: the one nearer the camera wins, in either order.
  assert.equal(findNearest3D(rows([0, 6, 9, 1], [0, -6, 3, 1]), 2, 0, 0, 8), 1);
  assert.equal(findNearest3D(rows([0, -6, 3, 1], [0, 6, 9, 1]), 2, 0, 0, 8), 0);
});

test('picking skips hidden points and points that are not on screen', () => {
  const projected = rows([50, 50, 4, 3], [51, 50, 9, 3], [NaN, NaN, -2, 0]);
  assert.equal(findNearest3D(projected, 3, 50, 50, 8), 0);
  assert.equal(findNearest3D(projected, 3, 50, 50, 8, Uint8Array.from([STYLE.HIDDEN, STYLE.DOT, STYLE.DOT])), 1);
  assert.equal(findNearest3D(projected, 3, 50, 50, 8, Uint8Array.from([STYLE.HIDDEN, STYLE.HIDDEN, STYLE.DOT])), null);
  assert.equal(findNearest3D(projected, 3, 50, 50, 8, Uint8Array.from([STYLE.RING, STYLE.DOT, STYLE.DOT])), 0, 'a ring can be hovered');
});


/**********************************************
 *          The back-to-front sort            *
 **********************************************/

test('sortBackToFront lists points from the farthest to the nearest', () => {
  //                         depth: 5   9   1   7   9
  const projected = rows([0, 0, 5, 1], [0, 0, 9, 1], [0, 0, 1, 1], [0, 0, 7, 1], [0, 0, 9, 1]);
  const order = new Uint16Array(5);
  const bins = new Uint32Array(4096);
  assert.equal(sortBackToFront(order, projected, 5, 1, 9, bins), order);
  assert.deepEqual([...order], [1, 4, 3, 0, 2], 'equal depths keep index order');

  // Depths outside near..far (and NaN) go to the end slices instead of being lost.
  const wild = rows([0, 0, 50, 1], [0, 0, 5, 1], [0, 0, -3, 1], [0, 0, NaN, 1]);
  sortBackToFront(order, wild, 4, 1, 9, bins);
  assert.deepEqual([...order.subarray(0, 4)].sort(), [0, 1, 2, 3], 'every point appears once');
  assert.equal(order[3], 2, 'behind the camera: drawn last');

  // count < the array: only the first `count` entries are written.
  const big = new Uint32Array(6).fill(99);
  sortBackToFront(big, projected, 3, 1, 9, new Uint32Array(16));
  assert.deepEqual([...big], [1, 0, 2, 99, 99, 99]);
});

test('sortBackToFront on many points agrees with an ordinary sort, up to one depth slice', () => {
  const n = 3000;
  const projected = new Float32Array(4 * n);
  let seed = 3;
  for (let i = 0; i < n; i++) {
    seed = (seed * 16807) % 2147483647;
    projected[4 * i + 2] = 2 + 10 * (seed / 2147483647);   // depth in 2..12
  }
  const order = sortBackToFront(new Uint16Array(n), projected, n, 2, 12, new Uint32Array(4096));
  const slice = 10 / 4095;
  for (let k = 1; k < n; k++) {
    assert.ok(projected[4 * order[k] + 2] <= projected[4 * order[k - 1] + 2] + slice, `out of order at ${k}`);
  }
  assert.equal(new Set(order).size, n);
});


/**********************************************
 *   Drawing, against a recording stand-in    *
 **********************************************/

// A stand-in WebGL context, as in test/rendererStyles.test.js: every method
// call is appended to `calls` as [name, ...arguments]; constants are their
// own names; the methods whose results the renderer reads return something
// usable. Created objects are unique, so deletions can be matched to them.
function fakeWebGL() {
  const calls = [];
  let made = 0;
  const results = {
    getAttribLocation: (program, name) => name,            // an attribute's "slot" is its name: easy to read in assertions
    getUniformLocation: (program, name) => name,
    getParameter: (name) => (name === 'ALIASED_POINT_SIZE_RANGE' ? [1, 64] : 0),
    getExtension: (name) => (name === 'OES_element_index_uint' ? {} : null),
    getShaderParameter: () => true,
    getProgramParameter: () => true,
    createBuffer: () => ({ buffer: ++made }),
    createProgram: () => ({ program: ++made }),
    createShader: (type) => ({ shader: ++made, type }),
    createTexture: () => ({ texture: ++made }),
  };
  const gl = new Proxy({}, {
    get(target, name) {
      if (typeof name !== 'string') return undefined;
      if (name === name.toUpperCase()) return name;        // gl.ARRAY_BUFFER -> 'ARRAY_BUFFER'
      return (...args) => { calls.push([name, ...args]); return results[name] ? results[name](...args) : undefined; };
    },
  });
  return { gl, calls };
}

// Animation frames: callbacks wait here until flushFrames(time) runs the ones
// queued so far (not ones they queue themselves, or auto-rotation would never end).
const queued = new Map();
let frameIds = 0;
function flushFrames(time) {
  const now = [...queued.values()];
  queued.clear();
  for (const callback of now) callback(time);
}

// '#rrggbb' -> [r, g, b, 255], as a 2D canvas's getImageData would give; anything else is black.
function cssBytes(color) {
  const match = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(color);
  return match ? [parseInt(match[1], 16), parseInt(match[2], 16), parseInt(match[3], 16), 255] : [0, 0, 0, 255];
}

// The browser globals createRenderer3D touches, and a canvas that hands out
// the stand-in context and keeps its event listeners. Returns the renderer,
// the call log and the canvas (canvas.fire(type, fields) dispatches an event).
function fakeRenderer({ width = 400, height = 400, css = { '--plot-background': '#ffffff' }, reducedMotion = null } = {}) {
  const { gl, calls } = fakeWebGL();
  globalThis.window = { devicePixelRatio: 2 };
  if (reducedMotion !== null) {
    window.matchMedia = () => ({ matches: reducedMotion, addEventListener() {}, removeEventListener() {} });
  }
  globalThis.getComputedStyle = () => ({ getPropertyValue: (name) => css[name] || '' });
  globalThis.document = {
    createElement: () => ({
      getContext: () => {
        let style = '#000000';
        return {
          set fillStyle(value) { style = value; },
          get fillStyle() { return style; },
          fillRect() {},
          getImageData: () => ({ data: cssBytes(style) }),
        };
      },
    }),
  };
  queued.clear();
  globalThis.requestAnimationFrame = (callback) => { queued.set(++frameIds, callback); return frameIds; };
  globalThis.cancelAnimationFrame = (id) => { queued.delete(id); };

  const added = [], removed = [];
  const canvas = {
    getContext: (type, options) => { canvas.contextRequest = [type, options]; return gl; },
    clientWidth: width, clientHeight: height, width: 0, height: 0, clientLeft: 0, clientTop: 0,
    getBoundingClientRect: () => ({ left: 0, top: 0 }),
    setPointerCapture() {},
    addEventListener: (type, handler, options) => added.push({ type, handler, options }),
    removeEventListener: (type, handler) => {
      removed.push({ type, handler });
      const k = added.findIndex((entry) => entry.type === type && entry.handler === handler);
      if (k >= 0) added.splice(k, 1);
    },
    fire(type, fields = {}) {
      const event = {
        clientX: 0, clientY: 0, pointerId: 1, pointerType: 'mouse', button: 0, deltaMode: 0, deltaY: 0,
        shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, defaultPrevented: false,
        preventDefault() { event.defaultPrevented = true; },
        ...fields,
      };
      for (const entry of added.filter((e) => e.type === type)) entry.handler(event);
      return event;
    },
    listeners: added,
    removed,
  };
  const renderer = createRenderer3D(canvas);
  return { renderer, calls, canvas };
}

// The calls of one draw(), as [name, ...args] rows.
function drawCalls(renderer, calls) {
  calls.length = 0;
  renderer.draw();
  return calls.slice();
}
const named = (list, name) => list.filter((row) => row[0] === name);
const uniform = (list, name) => list.filter((row) => row[1] === name && row[0].startsWith('uniform')).map((row) => row.slice(2));
// Which capabilities (gl.enable) are on after these calls, starting from `on`.
function capabilities(list, on = new Set()) {
  for (const [name, capability] of list) {
    if (name === 'enable') on.add(capability);
    if (name === 'disable') on.delete(capability);
  }
  return on;
}

// Three points on the z axis, and a camera on +z looking at them: point 1 is
// nearest the camera, point 2 farthest.
const POSITIONS = Float32Array.from([0, 0, 0, 0, 0, 5, 0, 0, -5]);
const COLORS = new Float32Array(9).fill(0.5);
const FRONT_VIEW = { targetX: 0, targetY: 0, targetZ: 0, distance: 20, yaw: 0, pitch: 0, autoFit: false };

function readyRenderer(options) {
  const made = fakeRenderer(options);
  made.renderer.setColors(COLORS);
  made.renderer.setPositions(POSITIONS);
  made.renderer.setView(FRONT_VIEW);
  return made;
}

test('the context asked for: opaque, with a depth buffer, as WebGL 1', () => {
  const { canvas } = fakeRenderer();
  assert.deepEqual(canvas.contextRequest, ['webgl', { alpha: false, antialias: false, depth: true }]);
  assert.equal(canvas.width, 800, 'drawing buffer = CSS size x devicePixelRatio');
});

test('setPositions takes x, y, z per point: allocated once, then overwritten in place', () => {
  const { renderer, calls } = fakeRenderer();
  renderer.setColors(COLORS);
  calls.length = 0;
  renderer.setPositions(POSITIONS);
  assert.deepEqual(named(calls, 'bufferData').filter((row) => row[1] === 'ARRAY_BUFFER'), [['bufferData', 'ARRAY_BUFFER', POSITIONS, 'DYNAMIC_DRAW']]);
  // Room for the drawing order: 3 points x 2 bytes.
  assert.deepEqual(named(calls, 'bufferData').filter((row) => row[1] === 'ELEMENT_ARRAY_BUFFER'), [['bufferData', 'ELEMENT_ARRAY_BUFFER', 6, 'DYNAMIC_DRAW']]);

  calls.length = 0;
  const moved = POSITIONS.map((v) => v + 1);
  renderer.setPositions(moved);
  assert.deepEqual(named(calls, 'bufferSubData'), [['bufferSubData', 'ARRAY_BUFFER', 0, moved]]);
  assert.equal(named(calls, 'bufferData').length, 0, 'same size: nothing reallocated');

  const rowsOfDraw = drawCalls(renderer, calls);
  assert.ok(named(rowsOfDraw, 'vertexAttribPointer').some((row) => row[1] === 'a_position' && row[2] === 3), 'three floats per position');
  assert.deepEqual(named(rowsOfDraw, 'drawElements'), [['drawElements', 'POINTS', 3, 'UNSIGNED_SHORT', 0]]);
});

test('points are drawn from back to front, with the depth test on and blending for the soft edge', () => {
  const { renderer, calls } = readyRenderer();
  const list = drawCalls(renderer, calls);
  const upload = named(list, 'bufferSubData').find((row) => row[1] === 'ELEMENT_ARRAY_BUFFER');
  assert.deepEqual([...upload[3]], [2, 0, 1], 'farthest (z = -5) first, nearest (z = 5) last');

  const at = list.findIndex((row) => row[0] === 'drawElements');
  const during = capabilities(list.slice(0, at));
  assert.ok(during.has('DEPTH_TEST') && during.has('BLEND'));
  // The depth buffer is cleared each frame, with depth writes on (or the clear would skip it).
  const firstClear = list.findIndex((row) => row[0] === 'clear');
  assert.deepEqual(named(list.slice(0, firstClear), 'depthMask'), [['depthMask', true]]);
  assert.deepEqual(named(list, 'uniformMatrix4fv')[0].slice(1, 3), ['u_viewProjection', false], 'WebGL 1: transpose must be false');

  // Turn the camera half way round: now z = -5 is nearest, so it is drawn last.
  renderer.setView({ ...FRONT_VIEW, yaw: Math.PI });
  const turned = named(drawCalls(renderer, calls), 'bufferSubData').find((row) => row[1] === 'ELEMENT_ARRAY_BUFFER');
  assert.deepEqual([...turned[3]], [1, 0, 2]);
});

test('point size: the base size at the target, scaled by distance in the shader, within the GPU range', () => {
  const { renderer, calls } = readyRenderer();
  const list = drawCalls(renderer, calls);
  assert.deepEqual(uniform(list, 'u_pointSize'), [[config.pointSize * 2]], 'pointSize x devicePixelRatio');
  assert.deepEqual(uniform(list, 'u_referenceDepth'), [[20]], 'a point as far as the target is drawn at the base size');
  assert.deepEqual(uniform(list, 'u_sizeAttenuation'), [[1]]);
  // Never smaller than the GPU's smallest (1), never more than maxPointScale x the base (5 x 4 x 2 = 40 < 64).
  assert.deepEqual(uniform(list, 'u_pointSizeRange'), [[1, config.pointSize * config.maxPointScale * 2]]);
  assert.deepEqual(uniform(list, 'u_ringScale'), [[config.ringScale]]);
  assert.deepEqual(uniform(list, 'u_ringWidth'), [[config.ringWidth * 2]]);
});

test('depth cue: fog from the front to the back of the data, toward the background color', () => {
  const { renderer, calls } = readyRenderer({ css: { '--plot-background': '#336699' } });
  renderer.resize();
  const list = drawCalls(renderer, calls);
  // The bounding sphere: centroid (0, 0, 0), radius 5, seen from 20 away.
  assert.deepEqual(uniform(list, 'u_fogNear'), [[15]]);
  assert.deepEqual(uniform(list, 'u_fogFar'), [[25]]);
  assert.deepEqual(uniform(list, 'u_fogAmount'), [[config.fog]]);
  assert.deepEqual(uniform(list, 'u_fogColor'), [[0x33 / 255, 0x66 / 255, 0x99 / 255]]);
  assert.deepEqual(named(list, 'clearColor'), [['clearColor', 0x33 / 255, 0x66 / 255, 0x99 / 255, 1]], 'the background, from --plot-background');
});

test('without styles every point is a dot; with styles each reads its byte', () => {
  const { renderer, calls } = readyRenderer();
  let list = drawCalls(renderer, calls);
  assert.deepEqual(named(list, 'vertexAttrib1f'), [['vertexAttrib1f', 'a_style', STYLE.DOT]]);
  assert.ok(!named(list, 'vertexAttribPointer').some((row) => row[1] === 'a_style'));

  const styles = Uint8Array.from([STYLE.DOT, STYLE.RING, STYLE.HIDDEN]);
  calls.length = 0;
  renderer.setStyles(styles);
  assert.deepEqual(named(calls, 'bufferData'), [['bufferData', 'ARRAY_BUFFER', styles, 'STATIC_DRAW']], 'uploaded once, by setStyles');
  list = drawCalls(renderer, calls);
  assert.deepEqual(named(list, 'vertexAttribPointer').find((row) => row[1] === 'a_style'), ['vertexAttribPointer', 'a_style', 1, 'UNSIGNED_BYTE', false, 0, 0]);
  assert.equal(named(list, 'bufferData').length, 0, 'drawing does not upload anything');

  renderer.setStyles(Uint8Array.from([0, 1]));
  assert.deepEqual(named(drawCalls(renderer, calls), 'drawElements'), [['drawElements', 'POINTS', 2, 'UNSIGNED_SHORT', 0]], 'fewer styles than points: only those drawn');
  renderer.setStyles(null);
  assert.deepEqual(named(drawCalls(renderer, calls), 'vertexAttrib1f'), [['vertexAttrib1f', 'a_style', STYLE.DOT]]);
  assert.throws(() => renderer.setStyles([0, 1, 2]), /styles must be a Uint8Array/);
  assert.throws(() => renderer.setStyles(Uint8Array.from([7])), /a style must be 0 \(dot\), 1 \(ring\) or 2 \(hidden\)/);
});

test('setHighlight draws one point enlarged on top, unfogged, until it is cleared', () => {
  const { renderer, calls } = readyRenderer();
  renderer.setStyles(Uint8Array.from([STYLE.DOT, STYLE.RING, STYLE.DOT]));
  calls.length = 0;
  renderer.setHighlight(1);
  assert.equal(named(calls, 'drawElements').length, 0, 'not drawn at once:');
  flushFrames();                                             // one redraw at the next animation frame
  assert.equal(named(calls, 'drawElements').length, 1);
  const pointDraws = named(calls, 'drawArrays').filter((row) => row[1] === 'POINTS' && row[3] === 1);
  assert.deepEqual(pointDraws, [['drawArrays', 'POINTS', 1, 1]]);
  // The highlight: the hover size at any depth, a dot, no fog, and no depth test so nothing hides it.
  assert.deepEqual(uniform(calls, 'u_pointSize').map((v) => v[0]), [config.pointSize * 2, config.hoverPointSize * 2]);
  assert.deepEqual(uniform(calls, 'u_sizeAttenuation').map((v) => v[0]), [1, 0]);
  assert.deepEqual(uniform(calls, 'u_fogAmount').map((v) => v[0]), [config.fog, 0]);
  const at = calls.findIndex((row) => row[0] === 'drawArrays' && row[2] === 1 && row[3] === 1);
  assert.ok(!capabilities(calls.slice(0, at)).has('DEPTH_TEST'));
  assert.deepEqual(named(calls.slice(0, at), 'vertexAttrib1f').at(-1), ['vertexAttrib1f', 'a_style', STYLE.DOT]);

  calls.length = 0;
  renderer.setHighlight(1);                                  // the same point again: nothing to redraw
  flushFrames();
  assert.equal(calls.length, 0);

  renderer.setHighlight(null);
  flushFrames();
  assert.equal(named(calls, 'drawArrays').filter((row) => row[3] === 1).length, 0);
  calls.length = 0;
  renderer.setHighlight(99);                                 // no such point: ignored when drawing
  flushFrames();
  assert.equal(named(calls, 'drawArrays').filter((row) => row[3] === 1).length, 0);
});

test('the axes gizmo: three lines and three tips in a corner, colored from CSS or the fallbacks', () => {
  const { renderer, calls } = readyRenderer({ css: { '--plot-background': '#ffffff', '--axis-x-color': '#ff0000' } });
  calls.length = 0;
  renderer.resize();
  const upload = named(calls, 'bufferData').find((row) => row[2] instanceof Float32Array && row[2].length === 54);
  const vertices = upload[2];
  const colorOf = (vertex) => [...vertices.subarray(vertex * 6 + 3, vertex * 6 + 6)];
  assert.deepEqual(colorOf(0), [1, 0, 0], 'x: --axis-x-color');
  assert.deepEqual(colorOf(6), [1, 0, 0], "x's tip");
  const fallbackY = cssBytes(config.axisColors[1]).slice(0, 3).map((v) => Math.fround(v / 255));
  assert.deepEqual(colorOf(2), fallbackY, 'y: not set in CSS, so the fallback');
  assert.deepEqual(colorOf(8), cssBytes(config.axisColors[2]).slice(0, 3).map((v) => Math.fround(v / 255)));

  const list = drawCalls(renderer, calls);
  assert.deepEqual(named(list, 'drawArrays').filter((row) => row[1] !== 'POINTS' || row[3] !== 1),
    [['drawArrays', 'LINES', 0, 6], ['drawArrays', 'POINTS', 6, 3]]);
  const margin = config.axesMargin * 2, size = config.axesSize * 2;
  assert.ok(named(list, 'viewport').some((row) => row.slice(1).join() === [margin, margin, size, size].join()), 'its own square, bottom left');
  assert.deepEqual(named(list, 'viewport').at(-1), ['viewport', 0, 0, 800, 800], 'and the whole canvas back afterwards');

  config.showAxes = false;
  try {
    assert.equal(named(drawCalls(renderer, calls), 'drawArrays').length, 0);
  } finally {
    config.showAxes = true;
  }
});

test('every draw leaves the context as renderer.js expects it, so the two can share a canvas', () => {
  const { renderer, calls } = readyRenderer();
  renderer.setHighlight(0);
  flushFrames();
  const list = drawCalls(renderer, calls);
  const state = capabilities(list, new Set(['BLEND']));
  assert.ok(state.has('BLEND'), 'blending on');
  assert.ok(!state.has('DEPTH_TEST') && !state.has('SCISSOR_TEST'), 'depth test and scissor off');
  assert.deepEqual(named(list, 'blendFunc').at(-1), ['blendFunc', 'SRC_ALPHA', 'ONE_MINUS_SRC_ALPHA']);
  // No attribute array left enabled: replay the enables and disables.
  const enabled = new Set();
  for (const [name, slot] of list) {
    if (name === 'enableVertexAttribArray') enabled.add(slot);
    if (name === 'disableVertexAttribArray') enabled.delete(slot);
  }
  assert.deepEqual([...enabled], []);
});

test('getView and setView round trip, and getView returns a copy', () => {
  const { renderer } = fakeRenderer();
  const view = { targetX: 1, targetY: -2, targetZ: 3, distance: 7, yaw: 0.4, pitch: -0.3, autoFit: false };
  renderer.setView(view);
  assert.deepEqual(renderer.getView(), view);
  assert.deepEqual(Object.keys(renderer.getView()).sort(), ['autoFit', 'distance', 'pitch', 'targetX', 'targetY', 'targetZ', 'yaw']);
  const copy = renderer.getView();
  copy.distance = 1000;
  assert.equal(renderer.getView().distance, 7, 'changing the copy changes nothing');

  renderer.setView({ ...view, pitch: 3 });
  assert.equal(renderer.getView().pitch, 89 * DEGREES, 'pitch clamped');
  const { autoFit, ...camera } = view;
  renderer.setView(camera);
  assert.equal(renderer.getView().autoFit, false, 'no autoFit in the saved view: left as it was');

  // A 2D renderer's view cannot place a 3D camera: ignored, and autoFit turned on.
  renderer.setView({ centerX: 5, centerY: 5, pixelsPerUnit: 3, autoFit: false });
  assert.deepEqual(renderer.getView(), { ...camera, autoFit: true });
});

test('fitToData centers the bounding sphere and backs off to fit it, keeping the angle', () => {
  // The 8 corners of a cube of side 2 around (10, 0, -5): radius sqrt(3). A 400 x 200 canvas.
  const cube = [];
  for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) cube.push(10 + x, y, -5 + z);
  const { renderer } = fakeRenderer({ width: 400, height: 200 });
  renderer.setView({ targetX: 0, targetY: 0, targetZ: 0, distance: 1, yaw: 0.3, pitch: 0.2, autoFit: false });
  renderer.setPositions(Float32Array.from(cube));
  renderer.fitToData();
  const view = renderer.getView();
  for (const [actual, expected] of [[view.targetX, 10], [view.targetY, 0], [view.targetZ, -5]]) close(actual, expected);
  close(view.distance, fitDistance(Math.sqrt(3), FIELD_OF_VIEW, 2, config.fitPadding));
  assert.deepEqual([view.yaw, view.pitch], [0.3, 0.2]);

  // resize() refits while autoFit is on.
  renderer.setView({ ...view, targetX: 99, autoFit: true });
  renderer.resize();
  close(renderer.getView().targetX, 10);
  // No points: fitToData leaves the camera alone.
  const empty = fakeRenderer().renderer;
  const before = empty.getView();
  empty.fitToData();
  assert.deepEqual(empty.getView(), before);
});

test('the first camera looks from a little to the side and above', () => {
  const { renderer } = fakeRenderer();
  close(renderer.getView().yaw, config.initialYaw * DEGREES);
  close(renderer.getView().pitch, config.initialPitch * DEGREES);
  assert.equal(renderer.getView().autoFit, true);
});


/**********************************************
 *     Interaction, with stand-in events      *
 **********************************************/

test('hover finds the point in front under the mouse, once per frame', () => {
  const { renderer, canvas } = readyRenderer();
  const hovers = [];
  renderer.enableInteraction({ onHover: (index, x, y) => hovers.push([index, x, y]) });
  // Points 0 and 1 are both at the canvas center (200, 200); point 1 is nearer the camera.
  canvas.fire('pointermove', { clientX: 201, clientY: 200 });
  canvas.fire('pointermove', { clientX: 200, clientY: 200 });
  flushFrames();
  assert.deepEqual(hovers, [[1, 200, 200]], 'one lookup for two moves');
  canvas.fire('pointermove', { clientX: 300, clientY: 300 });
  flushFrames();
  assert.deepEqual(hovers.at(-1), [null, 300, 300], 'nothing there');
  canvas.fire('pointerleave', { clientX: 0, clientY: 0 });
  assert.deepEqual(hovers.at(-1), [null, 0, 0]);
});

test('drag rotates and keeps following the data; shift-drag and right-drag pan and take over', () => {
  const { renderer, canvas } = readyRenderer();
  renderer.setAutoFit(true);
  renderer.enableInteraction();
  canvas.fire('pointerdown', { clientX: 100, clientY: 100 });
  canvas.fire('pointermove', { clientX: 101, clientY: 100 });          // under 3 pixels: still a click
  assert.equal(renderer.getView().yaw, 0);
  canvas.fire('pointermove', { clientX: 140, clientY: 100 });
  canvas.fire('pointerup', {});
  close(renderer.getView().yaw, -40 * Math.PI / 400, 1e-12);         // half a turn per canvas height, rightward = yaw down
  assert.equal(renderer.getView().autoFit, true, 'rotating does not take the camera over');

  canvas.fire('pointerdown', { clientX: 100, clientY: 100, shiftKey: true });
  canvas.fire('pointermove', { clientX: 100, clientY: 140, shiftKey: true });
  canvas.fire('pointerup', {});
  let view = renderer.getView();
  assert.ok(view.targetY > 0, 'dragging down moves the target up (the data down)');
  assert.equal(view.autoFit, false);

  const panned = view.targetX;
  canvas.fire('pointerdown', { clientX: 100, clientY: 100, button: 2, pointerId: 2 });
  canvas.fire('pointermove', { clientX: 140, clientY: 100, pointerId: 2 });
  canvas.fire('pointerup', { pointerId: 2 });
  view = renderer.getView();
  assert.notEqual(view.targetX, panned, 'right-drag pans');
  assert.equal(canvas.fire('contextmenu').defaultPrevented, true, 'and opens no context menu');
});

test('wheel and pinch dolly toward the target; double-click refits', () => {
  const { renderer, canvas } = readyRenderer();
  renderer.enableInteraction();
  const event = canvas.fire('wheel', { deltaY: -100 });
  assert.equal(event.defaultPrevented, true, 'the page does not scroll');
  close(renderer.getView().distance, 20 * Math.exp(-0.2));
  assert.equal(renderer.getView().targetX, 0, 'the target stays put');

  // Two fingers spreading to twice the distance: half as far away.
  const before = renderer.getView().distance;
  canvas.fire('pointerdown', { pointerId: 5, pointerType: 'touch', clientX: 150, clientY: 200 });
  canvas.fire('pointerdown', { pointerId: 6, pointerType: 'touch', clientX: 250, clientY: 200 });
  canvas.fire('pointermove', { pointerId: 6, pointerType: 'touch', clientX: 350, clientY: 200 });
  close(renderer.getView().distance, before / 2);
  canvas.fire('pointerup', { pointerId: 5 });
  canvas.fire('pointerup', { pointerId: 6 });

  canvas.fire('dblclick');
  const view = renderer.getView();
  assert.equal(view.autoFit, true);
  close(view.distance, fitDistance(5, FIELD_OF_VIEW, 1, config.fitPadding));
});

test('keys: arrows rotate 5 degrees, + and - zoom, 0 refits; anything else is left alone', () => {
  const { renderer, canvas } = readyRenderer();
  renderer.enableInteraction();
  assert.equal(canvas.tabIndex, undefined, 'the renderer does not make the canvas focusable itself');
  const press = (key, fields = {}) => canvas.fire('keydown', { key, ...fields });

  assert.equal(press('ArrowLeft').defaultPrevented, true, 'the page does not scroll');
  close(renderer.getView().yaw, 5 * DEGREES, 1e-12);
  press('ArrowRight');
  press('ArrowRight');
  close(renderer.getView().yaw, -5 * DEGREES, 1e-12);
  press('ArrowDown');
  close(renderer.getView().pitch, 5 * DEGREES, 1e-12);
  press('ArrowUp');
  close(renderer.getView().pitch, 0, 1e-12);

  press('+');
  close(renderer.getView().distance, 20 / config.keyZoomFactor);
  assert.equal(renderer.getView().autoFit, false);
  press('-');
  press('-');
  close(renderer.getView().distance, 20 * config.keyZoomFactor);
  press('=');
  close(renderer.getView().distance, 20);

  const before = renderer.getView();
  assert.equal(press('0', { metaKey: true }).defaultPrevented, false, 'Cmd+0 is the browser\'s');
  assert.equal(press('ArrowLeft', { ctrlKey: true }).defaultPrevented, false);
  assert.equal(press('Tab').defaultPrevented, false, 'Tab still moves focus');
  assert.equal(press('a').defaultPrevented, false);
  assert.deepEqual(renderer.getView(), before);

  press('0');
  assert.equal(renderer.getView().autoFit, true);
});

test('auto-rotation: off at first, a slow turn when asked, never under reduced motion', () => {
  const { renderer } = readyRenderer();
  flushFrames(0);
  assert.equal(renderer.getView().yaw, 0, 'off by default');
  renderer.setAutoRotate(true);
  flushFrames(1000);                        // the first frame only notes the time
  flushFrames(1016);
  flushFrames(1032);                        // two 16 ms frames
  const perSecond = (2 * Math.PI) / config.autoRotateSeconds;
  close(renderer.getView().yaw, perSecond * 0.032, 1e-12);
  flushFrames(60000);                       // a long gap (a hidden tab) is cut to 100 ms
  close(renderer.getView().yaw, perSecond * 0.132, 1e-12);
  renderer.setAutoRotate(false);
  flushFrames(61000);
  flushFrames(62000);
  close(renderer.getView().yaw, perSecond * 0.132, 1e-12);

  const calm = readyRenderer({ reducedMotion: true }).renderer;
  calm.setAutoRotate(true);
  flushFrames(1000);
  flushFrames(2000);
  assert.equal(calm.getView().yaw, 0, 'prefers-reduced-motion: no turning');
});

test('destroy releases every buffer, program, shader and listener it made, and stops drawing', () => {
  const { renderer, calls, canvas } = fakeRenderer({ reducedMotion: false });
  renderer.enableInteraction({ onHover() {} });
  renderer.setColors(COLORS);
  renderer.setPositions(POSITIONS);
  renderer.setHighlight(0);                // a frame is queued
  const made = (kind) => calls.filter((row) => row[0] === `create${kind}`).length;
  const listenerCount = canvas.listeners.length;
  assert.ok(listenerCount >= 9, 'wheel, pointer events, contextmenu, dblclick, keydown');

  renderer.destroy();
  const deleted = (kind) => calls.filter((row) => row[0] === `delete${kind}`).length;
  assert.equal(deleted('Buffer'), made('Buffer'));
  assert.equal(deleted('Program'), made('Program'));
  assert.equal(deleted('Shader'), made('Shader'));
  assert.equal(canvas.listeners.length, 0, 'every listener removed');
  assert.equal(canvas.removed.length, listenerCount);
  assert.equal(queued.size, 0, 'the queued frame was cancelled');

  calls.length = 0;
  renderer.draw();
  renderer.setPositions(POSITIONS);
  renderer.resize();
  renderer.setAutoRotate(true);
  renderer.destroy();
  assert.equal(calls.length, 0, 'a destroyed renderer touches WebGL no more');
  assert.equal(queued.size, 0);
});

test('over its life, the renderer deletes exactly the objects it created', () => {
  // The same check by identity. Every object create* returned is passed to
  // some later call (attachShader, bindBuffer, useProgram ...), so the
  // objects seen as arguments are the ones created. The shaders are deleted
  // as soon as their program is linked (they live on inside it); the
  // buffers and programs by destroy().
  config.showGrid = true;                            // so the grid's buffers are used too
  const { renderer, calls } = fakeRenderer();
  renderer.setColors(COLORS);
  renderer.setStyles(Uint8Array.from([0, 1, 0]));   // so the style buffer is used too
  renderer.setPositions(POSITIONS);
  renderer.draw();
  renderer.destroy();
  config.showGrid = false;
  const isMade = (arg) => arg && typeof arg === 'object' && !ArrayBuffer.isView(arg)    // (a typed array has .buffer too)
    && ('buffer' in arg || 'program' in arg || 'shader' in arg || 'texture' in arg);
  const created = new Set(calls.filter((row) => !row[0].startsWith('delete')).flatMap((row) => row.slice(1).filter(isMade)));
  const deleted = calls.filter((row) => row[0].startsWith('delete')).map((row) => row[1]);
  assert.equal(deleted.length, new Set(deleted).size, 'nothing deleted twice');
  assert.deepEqual(new Set(deleted), created);
  assert.equal(created.size, 7 + 4 + 8 + 1, 'seven buffers, four programs, eight shaders, one texture');
});
