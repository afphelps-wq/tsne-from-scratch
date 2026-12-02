// The renderer's optional per-point style buffer (dot, ring, hidden).
//
// Two kinds of test. The pure parts (checkStyles, findNearest skipping hidden
// points) run as they are. The drawing itself needs WebGL, which Node does
// not have, so createRenderer is given a stand-in context that only records
// the calls made on it: enough to check WHAT the renderer asks WebGL to do
// with and without styles, though not what the pixels look like (that is
// checked in a browser).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRenderer, findNearest, checkStyles, STYLE, config } from '../src/renderer.js';

test('the three styles are the numbers the workers send', () => {
  assert.deepEqual(STYLE, { DOT: 0, RING: 1, HIDDEN: 2 });
  // The scvis worker cannot import page code, so it has its own copy of the
  // three numbers. Keep the two in step.
  const worker = readFileSync(new URL('../src/scvisWorker.js', import.meta.url), 'utf8');
  assert.ok(worker.includes('const STYLE_DOT = 0, STYLE_RING = 1, STYLE_HIDDEN = 2;'));
});

test('checkStyles accepts null or one valid byte per point, and says what is wrong otherwise', () => {
  assert.equal(checkStyles(null), null);
  assert.equal(checkStyles(undefined), null);
  const styles = Uint8Array.from([0, 1, 2, 0]);
  assert.equal(checkStyles(styles), styles, 'returned as it is, not copied');
  assert.throws(() => checkStyles([0, 1]), /styles must be a Uint8Array/);
  assert.throws(() => checkStyles(new Float32Array(2)), /styles must be a Uint8Array/);
  assert.throws(() => checkStyles(Uint8Array.from([0, 3])), /styles\[1\] is 3: a style must be 0 \(dot\), 1 \(ring\) or 2 \(hidden\)/);
});

test('findNearest never returns a hidden point, and is unchanged without styles', () => {
  //                             0      1      2
  const xy = new Float32Array([0, 0, 10, 0, 0.5, 0]);
  assert.equal(findNearest(xy, 0.1, 0, 8), 0);
  assert.equal(findNearest(xy, 0.1, 0, 8, null), 0, 'null styles: as before');
  assert.equal(findNearest(xy, 0.1, 0, 8, Uint8Array.from([0, 0, 0])), 0, 'all dots: as before');
  assert.equal(findNearest(xy, 0.1, 0, 8, Uint8Array.from([1, 0, 0])), 0, 'a ring can be hovered');
  assert.equal(findNearest(xy, 0.1, 0, 8, Uint8Array.from([2, 0, 0])), 2, 'hidden: the next nearest is found instead');
  assert.equal(findNearest(xy, 0.1, 0, 8, Uint8Array.from([2, 0, 2])), null, 'the only points in reach are hidden');
  assert.equal(findNearest(xy, 0.1, 0, 20, Uint8Array.from([2, 0, 2])), 1);
});


/**********************************************
 *   Drawing, against a recording stand-in    *
 **********************************************/

// A stand-in WebGL context: every method call is appended to `calls` as
// [name, ...arguments]; constants are their own names; the few methods the
// renderer reads a result from return something usable.
function fakeWebGL() {
  const calls = [];
  const results = {
    getAttribLocation: (program, name) => name,            // an attribute's "slot" is its name: easy to read in assertions
    getUniformLocation: (program, name) => name,
    getParameter: () => [1, 64],                           // ALIASED_POINT_SIZE_RANGE
    getShaderParameter: () => true,
    getProgramParameter: () => true,
    createBuffer: () => ({ buffer: calls.filter((call) => call[0] === 'createBuffer').length }),
    createProgram: () => ({}),
    createShader: () => ({}),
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

// Callbacks given to requestAnimationFrame, waiting for flushFrames().
const queued = [];
// Run every queued animation-frame callback, as the browser would at the next frame.
function flushFrames() {
  while (queued.length > 0) queued.shift()();
}

// The browser globals createRenderer touches, and a canvas that hands out the
// stand-in context. Returns the renderer and the call log.
function fakeRenderer() {
  const { gl, calls } = fakeWebGL();
  globalThis.window = { devicePixelRatio: 2 };
  globalThis.getComputedStyle = () => ({ getPropertyValue: () => '#ffffff' });
  globalThis.document = {
    createElement: () => ({ getContext: () => ({ fillRect() {}, getImageData: () => ({ data: [255, 255, 255, 255] }) }) }),
  };
  globalThis.requestAnimationFrame = (callback) => { queued.push(callback); return queued.length; };   // run by flushFrames()
  const canvas = { getContext: () => gl, clientWidth: 400, clientHeight: 400, width: 0, height: 0 };
  const renderer = createRenderer(canvas);
  return { renderer, calls };
}

// The calls of one draw(), as [name, ...args] rows.
function drawCalls(renderer, calls) {
  calls.length = 0;
  renderer.draw();
  return calls.slice();
}
const named = (rows, name) => rows.filter((row) => row[0] === name);

const POSITIONS = Float32Array.from([0, 0, 1, 1, 2, 0]);   // three points
const COLORS = new Float32Array(9).fill(0.5);

test('without styles, every point is drawn as a dot and the style buffer is never used', () => {
  const { renderer, calls } = fakeRenderer();
  renderer.setColors(COLORS);
  renderer.setPositions(POSITIONS);
  const rows = drawCalls(renderer, calls);

  // a_style is a constant 0 for the whole draw: no per-point buffer.
  assert.deepEqual(named(rows, 'disableVertexAttribArray'), [['disableVertexAttribArray', 'a_style']]);
  assert.deepEqual(named(rows, 'vertexAttrib1f'), [['vertexAttrib1f', 'a_style', STYLE.DOT]]);
  assert.ok(!named(rows, 'vertexAttribPointer').some((row) => row[1] === 'a_style'));
  assert.deepEqual(named(rows, 'drawArrays'), [['drawArrays', 'POINTS', 0, 3]]);
  // The point size is what it always was: pointSize x devicePixelRatio.
  assert.deepEqual(named(rows, 'uniform1f').find((row) => row[1] === 'u_pointSize'), ['uniform1f', 'u_pointSize', config.pointSize * 2]);

  // setStyles(null) is the same as never calling it.
  renderer.setStyles(null);
  assert.deepEqual(drawCalls(renderer, calls), rows);
});

test('with styles, each point reads its style from one byte of the style buffer', () => {
  const { renderer, calls } = fakeRenderer();
  renderer.setColors(COLORS);
  renderer.setPositions(POSITIONS);
  const styles = Uint8Array.from([STYLE.DOT, STYLE.RING, STYLE.HIDDEN]);
  calls.length = 0;
  renderer.setStyles(styles);
  assert.deepEqual(named(calls, 'bufferData'), [['bufferData', 'ARRAY_BUFFER', styles, 'STATIC_DRAW']], 'the bytes are uploaded once, by setStyles');

  const rows = drawCalls(renderer, calls);
  assert.deepEqual(named(rows, 'vertexAttribPointer').find((row) => row[1] === 'a_style'),
    ['vertexAttribPointer', 'a_style', 1, 'UNSIGNED_BYTE', false, 0, 0]);
  assert.ok(named(rows, 'enableVertexAttribArray').some((row) => row[1] === 'a_style'));
  assert.equal(named(rows, 'bufferData').length, 0, 'drawing does not upload anything');
  assert.deepEqual(named(rows, 'uniform1f').find((row) => row[1] === 'u_ringScale'), ['uniform1f', 'u_ringScale', config.ringScale]);
  assert.deepEqual(named(rows, 'uniform1f').find((row) => row[1] === 'u_ringWidth'), ['uniform1f', 'u_ringWidth', config.ringWidth * 2]);
  assert.deepEqual(named(rows, 'drawArrays'), [['drawArrays', 'POINTS', 0, 3]]);

  // Fewer styles than points: only the points that have one are drawn.
  renderer.setStyles(Uint8Array.from([0, 1]));
  assert.deepEqual(named(drawCalls(renderer, calls), 'drawArrays'), [['drawArrays', 'POINTS', 0, 2]]);

  // And back to no styles: the constant again.
  renderer.setStyles(null);
  assert.deepEqual(named(drawCalls(renderer, calls), 'vertexAttrib1f'), [['vertexAttrib1f', 'a_style', STYLE.DOT]]);
});

test('setStyles refuses anything that is not a valid style buffer', () => {
  const { renderer } = fakeRenderer();
  assert.throws(() => renderer.setStyles([0, 1, 2]), /styles must be a Uint8Array/);
  assert.throws(() => renderer.setStyles(Uint8Array.from([7])), /a style must be 0 \(dot\), 1 \(ring\) or 2 \(hidden\)/);
});

test('setHighlight draws one point enlarged on top, as a filled dot, until it is cleared', () => {
  const { renderer, calls } = fakeRenderer();
  renderer.setColors(COLORS);
  renderer.setPositions(POSITIONS);
  renderer.setStyles(Uint8Array.from([STYLE.DOT, STYLE.RING, STYLE.DOT]));

  calls.length = 0;
  renderer.setHighlight(1);
  assert.equal(named(calls, 'drawArrays').length, 0, 'not drawn at once:');
  flushFrames();                                             // one redraw at the next animation frame
  assert.deepEqual(named(calls, 'drawArrays'), [['drawArrays', 'POINTS', 0, 3], ['drawArrays', 'POINTS', 1, 1]]);
  // The second draw is the highlight: the hover size, and a dot whatever the point's own style.
  const sizes = named(calls, 'uniform1f').filter((row) => row[1] === 'u_pointSize').map((row) => row[2]);
  assert.deepEqual(sizes, [config.pointSize * 2, config.hoverPointSize * 2]);
  assert.deepEqual(named(calls, 'vertexAttrib1f').at(-1), ['vertexAttrib1f', 'a_style', STYLE.DOT]);

  calls.length = 0;
  renderer.setHighlight(1);                                  // the same point again: nothing to redraw
  flushFrames();
  assert.equal(calls.length, 0);

  renderer.setHighlight(null);
  flushFrames();
  assert.deepEqual(named(calls, 'drawArrays'), [['drawArrays', 'POINTS', 0, 3]]);

  calls.length = 0;
  renderer.setHighlight(99);                                 // no such point: ignored when drawing
  flushFrames();
  assert.deepEqual(named(calls, 'drawArrays'), [['drawArrays', 'POINTS', 0, 3]]);
});
