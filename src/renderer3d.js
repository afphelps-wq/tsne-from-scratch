// Draws N colored points in 3D with raw WebGL 1. No libraries.
//
// The same calls as the 2D renderer (src/renderer.js), so the page can use
// either one depending on how many dimensions the embedding has:
//
//   const renderer = createRenderer3D(canvas);  // throws an Error if WebGL is unavailable
//   renderer.setColors(rgb);      // Float32Array(3N): r, g, b (0..1) per point. Call once.
//   renderer.setStyles(styles);   // optional. Uint8Array(N) of STYLE values (dot, ring, hidden), or null
//   renderer.setPositions(xyz);   // Float32Array(3N): x, y, z per point, in any units. Per frame.
//   renderer.fitToData();         // move the camera so every point is visible
//   renderer.draw();              // paint one frame
//   renderer.resize();            // call when the canvas changes size
//
//   renderer.enableInteraction({ onHover, onRotate });   // rotate, zoom, pan, hover, keyboard
//       onHover(index | null, clientX, clientY) is called at most once per frame
//       onRotate({ yaw, pitch }) (optional) after every camera move the VISITOR
//       makes (drag, keys, wheel, pan), never after setView or auto-rotation:
//       what the Compare tab's linked cameras listen to
//   renderer.setAutoFit(bool);    // true while the embedding runs; the user's first pan or zoom sets it false
//   renderer.getView();           // { targetX, targetY, targetZ, distance, yaw, pitch, autoFit } (a copy)
//   renderer.setView(view);       // put the camera back where an earlier getView() found it
//   renderer.setHighlight(index); // draw one point enlarged, as if hovered (or null for none): for linked hover
//   renderer.setAutoRotate(bool); // a slow turn around the vertical axis. Off by default, and never on
//                                 // while the visitor asks for reduced motion
//   renderer.destroy();           // release the GPU memory and the event listeners; the renderer is dead after
//   renderer.setAxisTitles([x, y, z]);  // the three axis titles of the grid (default 'dim 1', 'dim 2', 'dim 3')
//   renderer.screenPoint(index);  // where point `index` is drawn: { x, y } in CSS pixels from the canvas's
//                                 // top-left corner and its depth (distance in front of the camera), or
//                                 // null if it is off the screen. For tests (the page's ?test hook)
//
// "The view" is an orbit camera (src/camera3d.js): it looks at a target
// point from `distance` away, from the direction given by yaw (around the
// vertical axis) and pitch (above or below the horizon), both in radians.
//
// Mouse, touch and keyboard (after enableInteraction):
//   drag                                     rotate (turntable: data y stays up)
//   wheel, trackpad pinch, two-finger pinch  zoom toward the target
//   shift-drag, right-drag, two-finger drag  pan
//   double-click                             fit the data again (and follow it)
//   with the canvas focused: arrow keys rotate 5 degrees, + and - zoom, 0 fits again.
//   The renderer never gives the canvas a tabindex and never moves focus:
//   the page decides whether the canvas is focusable (tabindex="0" and an
//   accessible name). Keys with Ctrl, Cmd or Alt are left to the browser, and
//   so is every key not listed (Tab still moves focus away).
//
// CSS custom properties it reads (when created and on every resize()):
//   --plot-background   the background, as in renderer.js (any alpha is ignored)
//   --axis-x-color, --axis-y-color, --axis-z-color
//                       the three lines of the orientation gizmo in the
//                       bottom-left corner. Not in style.css yet; until they
//                       are, config.axisColors is used. Suggested lines for
//                       the design-settings block of style.css:
//                         --axis-x-color: #d1453b;   /* the 3D plot's orientation gizmo: x red */
//                         --axis-y-color: #3a9a46;   /* y green */
//                         --axis-z-color: #2f6fd0;   /* z blue */
//   --plot-grid-color   the dotted gridlines on the box's far walls (config.gridColor if unset)
//   --plot-box-color    the solid outline of those walls (config.boxColor if unset)
//   --color-muted       the tick numbers and axis titles (config.labelColor if unset)
//   --font-mono         their typeface (config.labelFont if unset)
//
// The grid (config.showGrid, on by default), as in MATLAB's scatter3: the
// data sit in an axis-aligned box; the three walls farthest from the camera
// get dotted gridlines at round tick values, the outline of those walls is
// drawn, and the tick numbers and axis titles run along the box's outer
// edges. The walls switch sides as the picture turns, so the grid is always
// behind the data. The arithmetic is in src/grid3d.js; the labels are drawn
// with a 2D canvas into a texture laid over the plot (still no DOM around
// the canvas, so the Compare tab's panels get them too). With the grid on,
// the camera fits and clips to the box rather than to the points.
//
// Sharing a canvas with renderer.js: a canvas has one WebGL context for its
// whole life, made with the options of whoever asked first. This renderer
// only needs the defaults renderer.js already gets (a depth buffer), and at
// the end of every draw() it puts back the state renderer.js relies on
// (blending on, depth test off, no attribute arrays left enabled). But
// renderer.js has no destroy(), so its listeners would stay on the canvas:
// swapping renderers is cleaner with a fresh <canvas> element.

import { STYLE, checkStyles } from './renderer.js';
import {
  DEGREES, FIELD_OF_VIEW, createCamera, viewMatrix, perspective, multiply,
  orbit, dolly, pan, boundingSphere, fitCamera, clipPlanes, eyePosition, transformPoint,
} from './camera3d.js';
import {
  niceTicks, formatTick, dataBox, boxSphere, farSides, gridLineVertices, boxEdgeVertices,
  gridVertexCapacity, labelEdges, readableAngle, GRID_VERTEX_FLOATS,
} from './grid3d.js';

export { STYLE };

// Appearance settings, all in one place. Sizes are in CSS pixels, angles in degrees.
export const config = {
  pointSize: 5,                             // diameter of a point as far from the camera as the target is
  maxPointScale: 4,                         // a point close to the camera is drawn at most this many times pointSize
  ringScale: 1.8,                           // a ring's diameter, as a multiple of a dot's
  ringWidth: 1.5,                           // thickness of a ring's line
  hoverPointSize: 12,                       // diameter of the point under the mouse (not scaled by distance)
  hoverRadius: 8,                           // the mouse must be within this many pixels of a point to hover it
  fitPadding: 0.05,                         // fitToData leaves 5% of the canvas empty on every side
  fog: 0.55,                                // depth cue: the back of the cloud is mixed this far toward the background (0 = off)
  initialYaw: 30,                           // the first camera looks from a little to the side ...
  initialPitch: 20,                         // ... and a little above, so the depth shows at once
  keyRotateStep: 5,                         // degrees per arrow-key press
  keyZoomFactor: 1.25,                      // + and - change the distance by this ratio
  autoRotateSeconds: 60,                    // seconds per full turn when auto-rotating
  showAxes: true,                           // draw the orientation gizmo
  axesSize: 44,                             // the gizmo's square, in CSS pixels
  axesMargin: 8,                            // its distance from the bottom-left corner
  axesTipSize: 4,                           // the dot at the end of each axis line
  backgroundVariable: '--plot-background',  // CSS custom property that holds the background color
  axisColorVariables: ['--axis-x-color', '--axis-y-color', '--axis-z-color'],
  axisColors: ['#d1453b', '#3a9a46', '#2f6fd0'],   // used when those properties are not set: red, green, blue
  showGrid: true,                           // the box, gridlines and axis labels (see the top of this file)
  gridTicks: 5,                             // about this many intervals between ticks on each axis
  gridPadding: 0.04,                        // the box is 4% longer than the data on each axis, at each end
  gridFitPadding: 0.1,                      // with the grid on, fitToData leaves 10% empty on every side (room for the labels)
  gridDotSpacing: 4,                        // CSS pixels from one gridline dot to the next (at the target's depth)
  gridDotDuty: 0.45,                        // the drawn share of each dot's spacing
  gridColor: '#b9bcc2',                     // used when --plot-grid-color is not set
  boxColor: '#9a9da4',                      // used when --plot-box-color is not set
  labelColor: '#63666d',                    // used when --color-muted is not set
  labelFont: 'ui-monospace, Menlo, monospace',   // used when --font-mono is not set
  labelSize: 11,                            // tick numbers, CSS pixels
  titleSize: 12,                            // axis titles, CSS pixels
  labelOffset: 7,                           // gap between a box edge and its tick numbers, CSS pixels
  titleGap: 6,                              // gap between the tick numbers and the axis title, CSS pixels
  axisTitles: ['dim 1', 'dim 2', 'dim 3'],  // default titles; setAxisTitles changes them per renderer
  gridColorVariable: '--plot-grid-color',
  boxColorVariable: '--plot-box-color',
  labelColorVariable: '--color-muted',
  labelFontVariable: '--font-mono',
};

// Interaction feel (not appearance). The first three are renderer.js's.
const ZOOM_PER_WHEEL_PIXEL = 0.002;   // one mouse-wheel notch (about 100 pixels) zooms by e^0.2 = 1.22x
const PINCH_BOOST = 8;                // a trackpad pinch arrives as ctrl + wheel with much smaller numbers
const DRAG_START = 3;                 // pixels a press must move before it counts as a drag, not a click
const ROTATE_PER_HEIGHT = Math.PI;    // dragging the full height of the canvas turns the picture half a turn
const LONGEST_FRAME = 100;            // ms: auto-rotation never jumps more than this much time (after a hidden tab)
const SORT_BINS = 4096;               // depth slices for the back-to-front sort (see sortBackToFront)
const TWO_PI = 2 * Math.PI;

// Runs once per point. Moves the point from data space to clip space with
// the camera's matrix, sizes it by its distance, and fades it toward the
// background the farther back in the cloud it is (the depth cue).
const VERTEX_SHADER = `
  attribute vec3 a_position;           // this point's x, y, z in data units
  attribute vec3 a_color;              // this point's r, g, b
  attribute float a_style;             // 0 dot, 1 ring, 2 hidden (STYLE). A constant 0 when no styles are set
  uniform mat4 u_viewProjection;       // data space -> clip space (projection x view)
  uniform float u_pointSize;           // diameter in device pixels of a point at u_referenceDepth
  uniform float u_referenceDepth;      // the camera's distance to its target
  uniform float u_sizeAttenuation;     // 1: farther points are smaller; 0: every point is u_pointSize (the highlight)
  uniform vec2 u_pointSizeRange;       // smallest and largest diameter allowed, device pixels
  uniform float u_ringScale;           // a ring is this many times wider than a dot
  uniform float u_fogNear;             // depth (distance in front of the camera) of the front of the data
  uniform float u_fogFar;              // depth of the back of the data
  uniform float u_fogAmount;           // how far the backmost point is mixed toward u_fogColor
  uniform vec3 u_fogColor;             // the background color
  varying vec3 v_color;                // handed on to the fragment shader
  varying mediump float v_style;       // 0 for a dot, 1 for a ring
  varying mediump float v_size;        // this point's diameter in device pixels
  void main() {
    vec4 clip = u_viewProjection * vec4(a_position, 1.0);
    gl_Position = clip;
    // A hidden point is moved outside the visible volume, where WebGL
    // discards it before any pixel is drawn (as in renderer.js).
    if (a_style > 1.5) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    v_style = a_style > 0.5 ? 1.0 : 0.0;
    // Perspective: clip.w is the distance in front of the camera, and
    // apparent size is inversely proportional to it, so a point at the
    // target's depth is exactly u_pointSize and one twice as far is half
    // that. Same formula as perspectivePointSize() below, which picking uses.
    float scale = mix(1.0, u_referenceDepth / max(clip.w, 1e-6), u_sizeAttenuation);
    v_size = clamp(u_pointSize * (v_style > 0.5 ? u_ringScale : 1.0) * scale, u_pointSizeRange.x, u_pointSizeRange.y);
    gl_PointSize = v_size;
    // Depth cue (linear fog): 0 at the front of the data, u_fogAmount at the back.
    float fog = u_fogAmount * clamp((clip.w - u_fogNear) / max(u_fogFar - u_fogNear, 1e-6), 0.0, 1.0);
    v_color = mix(a_color, u_fogColor, fog);
  }
`;

// Runs once per pixel of each point's square: the same round point with a
// soft one-pixel edge as renderer.js (and the same ring).
const FRAGMENT_SHADER = `
  precision mediump float;
  uniform mediump float u_ringWidth;          // thickness of a ring's line in device pixels
  varying vec3 v_color;
  varying mediump float v_style;
  varying mediump float v_size;
  void main() {
    float r = length(gl_PointCoord - 0.5);    // 0 at the point's center, 0.5 at its edge
    if (r > 0.5) discard;                     // outside the circle: draw nothing
    float pixel = 1.0 / v_size;               // width of one device pixel in these units
    float alpha = 1.0 - smoothstep(0.5 - pixel, 0.5, r);   // 1 inside, fading to 0 over the last pixel
    if (v_style > 0.5) {
      float inner = 0.5 - u_ringWidth * pixel;              // where the line of the ring ends, going inward
      alpha *= smoothstep(inner - pixel, inner, r);         // 0 in the hole, fading up to 1 at the line
    }
    gl_FragColor = vec4(v_color, alpha);
  }
`;

// The orientation gizmo: three short colored lines from the origin along x,
// y and z, turned like the data, with a round dot at each tip.
const AXES_VERTEX_SHADER = `
  attribute vec3 a_axisPosition;       // a gizmo vertex: the origin, or the tip of a unit axis
  attribute vec3 a_axisColor;          // that axis's color
  uniform mat4 u_rotation;             // the camera's rotation only (no move, no perspective), scaled to fit
  uniform float u_tipSize;             // the tip dots' diameter, device pixels
  varying vec3 v_color;
  void main() {
    gl_Position = u_rotation * vec4(a_axisPosition, 1.0);
    gl_PointSize = u_tipSize;
    v_color = a_axisColor;
  }
`;
const AXES_FRAGMENT_SHADER = `
  precision mediump float;
  uniform float u_round;               // 1 while drawing the tip dots: cut them round
  varying vec3 v_color;
  void main() {
    if (u_round > 0.5 && length(gl_PointCoord - 0.5) > 0.5) discard;
    gl_FragColor = vec4(v_color, 1.0);
  }
`;
// The gizmo's 9 vertices, 6 floats each (x, y, z, r, g, b): three line
// segments (origin to tip), then the three tips again as dots. The colors
// (zero here) are filled in from CSS by resize().
const AXES_VERTICES = Float32Array.from([
  0, 0, 0, 0, 0, 0,   1, 0, 0, 0, 0, 0,    // x
  0, 0, 0, 0, 0, 0,   0, 1, 0, 0, 0, 0,    // y
  0, 0, 0, 0, 0, 0,   0, 0, 1, 0, 0, 0,    // z
  1, 0, 0, 0, 0, 0,   0, 1, 0, 0, 0, 0,   0, 0, 1, 0, 0, 0,   // the tips
]);
// The grid's lines: each vertex is x, y, z and "along" (src/grid3d.js), the
// distance from the line's start in dot spacings. A dotted line keeps the
// pixels where fract(along) is below the duty; a solid one (u_dashed 0)
// keeps them all. No fog and no depth test: the walls are behind every point.
const GRID_VERTEX_SHADER = `
  attribute vec4 a_gridVertex;         // x, y, z in data units; w = along
  uniform mat4 u_viewProjection;       // as for the points
  varying float v_along;
  void main() {
    gl_Position = u_viewProjection * vec4(a_gridVertex.xyz, 1.0);
    v_along = a_gridVertex.w;
  }
`;
const GRID_FRAGMENT_SHADER = `
  #ifdef GL_FRAGMENT_PRECISION_HIGH
  precision highp float;               // along reaches a few hundred: mediump would blur its fraction
  #else
  precision mediump float;
  #endif
  uniform vec3 u_gridColor;
  uniform float u_dashed;              // 1: dotted gridline; 0: solid edge
  uniform float u_duty;                // drawn share of each dot spacing
  varying float v_along;
  void main() {
    if (u_dashed > 0.5 && fract(v_along) > u_duty) discard;
    gl_FragColor = vec4(u_gridColor, 1.0);
  }
`;

// The labels: one rectangle over the whole canvas, showing the 2D canvas the
// tick numbers and titles were drawn on (as a texture, premultiplied alpha).
const LABEL_VERTEX_SHADER = `
  attribute vec2 a_corner;             // -1..1: a corner of the canvas in clip space
  varying vec2 v_uv;
  void main() {
    gl_Position = vec4(a_corner, 0.0, 1.0);
    // The 2D canvas's row 0 is its top, and is the texture's row 0 (t = 0),
    // while clip y = -1 is the bottom of the screen: so t runs top to bottom.
    v_uv = vec2(a_corner.x * 0.5 + 0.5, 0.5 - a_corner.y * 0.5);
  }
`;
const LABEL_FRAGMENT_SHADER = `
  precision mediump float;
  uniform sampler2D u_labels;
  varying vec2 v_uv;
  void main() {
    gl_FragColor = texture2D(u_labels, v_uv);
  }
`;
const LABEL_CORNERS = Float32Array.from([-1, -1, 1, -1, -1, 1, 1, 1]);   // a triangle strip over the canvas

const AXES_STRIDE = 6 * 4;            // bytes per gizmo vertex
const AXES_REACH = 0.72;              // an axis is this fraction of the gizmo's half-width long (room for the tip dot)

export function createRenderer3D(canvas) {
  // Ask the browser for a WebGL 1 context. alpha: false = the canvas itself
  // is opaque; depth: true = a depth buffer, so near points can hide far ones.
  const gl = canvas.getContext('webgl', { alpha: false, antialias: false, depth: true });
  if (!gl) {
    throw new Error('WebGL is not available in this browser, so the plot cannot be drawn.');
  }

  // Depth. Points are opaque, so the depth test alone could decide which
  // one is in front, but the soft edge is see-through: if a near point is
  // drawn first, its faint edge pixels still write depth and cut a notch,
  // the background's color, into a far point drawn later. Two cures were
  // measured:
  //   sorted     keep blending for the edge (exactly renderer.js's look) and
  //              draw the points from back to front (sortBackToFront, every
  //              frame), so each edge blends over what really lies behind it.
  //   coverage   no blending and no sort: the edge's alpha becomes the share
  //              of each pixel's multisamples covered (SAMPLE_ALPHA_TO_COVERAGE),
  //              which needs a context made with antialias: true.
  // Measured on an Apple M3 (Chromium, ANGLE on Metal), 600 x 600 CSS pixels
  // at devicePixelRatio 2, 5,000 points, median of 7 runs of 400 frames of
  // draw() plus a 1-pixel readPixels to wait for the GPU:
  //   sorted 0.45 to 0.8 ms per frame (the median moves that much between
  //   sessions), coverage 1.5 to 1.8 ms (the multisample resolve). Both run
  //   at the display's 60 frames per second while turning, and close-ups of
  //   the two look the same. Of the sorted time, projecting and sorting on
  //   the CPU take 0.06 ms.
  // Coverage only wins on far larger clouds (200,000 points: 3.6 ms against
  // 7.7), which this app never draws. And it depends on how the canvas's
  // context was first made: a canvas renderer.js drew on first has no
  // multisampling, and alpha to coverage then does nothing. So: sorted.

  const points = buildProgram(gl, VERTEX_SHADER, FRAGMENT_SHADER);
  // Look up where each shader input lives, so values can be sent to it later.
  const aPosition = gl.getAttribLocation(points, 'a_position');               // slot number of the a_position attribute
  const aColor = gl.getAttribLocation(points, 'a_color');                     // slot number of the a_color attribute
  const aStyle = gl.getAttribLocation(points, 'a_style');                     // slot number of the a_style attribute
  const uViewProjection = gl.getUniformLocation(points, 'u_viewProjection');  // handles for the uniforms, same names
  const uPointSize = gl.getUniformLocation(points, 'u_pointSize');
  const uReferenceDepth = gl.getUniformLocation(points, 'u_referenceDepth');
  const uSizeAttenuation = gl.getUniformLocation(points, 'u_sizeAttenuation');
  const uPointSizeRange = gl.getUniformLocation(points, 'u_pointSizeRange');
  const uRingScale = gl.getUniformLocation(points, 'u_ringScale');
  const uRingWidth = gl.getUniformLocation(points, 'u_ringWidth');
  const uFogNear = gl.getUniformLocation(points, 'u_fogNear');
  const uFogFar = gl.getUniformLocation(points, 'u_fogFar');
  const uFogAmount = gl.getUniformLocation(points, 'u_fogAmount');
  const uFogColor = gl.getUniformLocation(points, 'u_fogColor');

  const axes = buildProgram(gl, AXES_VERTEX_SHADER, AXES_FRAGMENT_SHADER);
  const aAxesPosition = gl.getAttribLocation(axes, 'a_axisPosition');
  const aAxesColor = gl.getAttribLocation(axes, 'a_axisColor');
  const uAxesRotation = gl.getUniformLocation(axes, 'u_rotation');
  const uAxesTipSize = gl.getUniformLocation(axes, 'u_tipSize');
  const uAxesRound = gl.getUniformLocation(axes, 'u_round');
  const grid = buildProgram(gl, GRID_VERTEX_SHADER, GRID_FRAGMENT_SHADER);
  const aGridVertex = gl.getAttribLocation(grid, 'a_gridVertex');
  const uGridViewProjection = gl.getUniformLocation(grid, 'u_viewProjection');
  const uGridColor = gl.getUniformLocation(grid, 'u_gridColor');
  const uGridDashed = gl.getUniformLocation(grid, 'u_dashed');
  const uGridDuty = gl.getUniformLocation(grid, 'u_duty');

  const labelProgram = buildProgram(gl, LABEL_VERTEX_SHADER, LABEL_FRAGMENT_SHADER);
  const aLabelCorner = gl.getAttribLocation(labelProgram, 'a_corner');
  const uLabels = gl.getUniformLocation(labelProgram, 'u_labels');
  const attributeSlots = [aPosition, aColor, aStyle, aAxesPosition, aAxesColor, aGridVertex, aLabelCorner];   // every attribute any program reads

  const positionBuffer = gl.createBuffer();   // a block of GPU memory for the positions
  const colorBuffer = gl.createBuffer();      // ... the colors
  const styleBuffer = gl.createBuffer();      // ... the styles (unused until setStyles)
  const orderBuffer = gl.createBuffer();      // ... the back-to-front drawing order
  const axesBuffer = gl.createBuffer();       // ... the gizmo's 9 vertices
  const gridBuffer = gl.createBuffer();       // ... the grid's lines (rebuilt every frame: a few hundred floats)
  const cornerBuffer = gl.createBuffer();     // ... the label rectangle's 4 corners
  gl.bindBuffer(gl.ARRAY_BUFFER, cornerBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, LABEL_CORNERS, gl.STATIC_DRAW);
  const labelTexture = gl.createTexture();    // the labels' 2D canvas, uploaded each frame the grid is drawn
  gl.bindTexture(gl.TEXTURE_2D, labelTexture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);    // one texel per device pixel: no filtering,
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);    // and no mipmaps (any canvas size works in WebGL 1)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  // The 2D canvas the labels are drawn on. A stand-in without text drawing
  // (Node's tests) gets no labels; the lines are drawn anyway.
  const labelCanvas = document.createElement('canvas');
  const labelContext = labelCanvas.getContext('2d');
  const canDrawText = Boolean(labelContext && typeof labelContext.fillText === 'function');
  // Largest and smallest point this GPU can draw, in device pixels.
  const [minPointSize, maxPointSize] = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE);
  // Drawing order indices are 16-bit (up to 65,536 points) unless this
  // extension allows 32-bit ones. Without it, larger clouds are drawn unsorted.
  const bigIndices = gl.getExtension('OES_element_index_uint');

  // Camera matrices and scratch space, made once and overwritten every frame.
  const view = new Float32Array(16);
  const projection = new Float32Array(16);
  const viewProjection = new Float32Array(16);
  const axesMatrix = new Float32Array(16);
  const planes = new Float64Array(2);                   // [near, far] from clipPlanes
  const axesVertices = AXES_VERTICES.slice();           // with the CSS colors filled in
  const sizing = { base: 0, referenceDepth: 1, min: 0, max: 0 };   // point sizes for picking, CSS pixels
  const sphere = { x: 0, y: 0, z: 0, radius: 0 };       // the data's bounding sphere (boundingSphere writes here)
  const box = { min: [0, 0, 0], max: [0, 0, 0] };       // the grid's box around the data (dataBox writes here)
  const boxBall = { x: 0, y: 0, z: 0, radius: 0 };      // the sphere around that box (boxSphere writes here)
  const eye = new Float64Array(3);                      // the camera's position in data space
  const far = [0, 0, 0];                                // which wall of each pair is drawn (farSides)
  const clip = new Float64Array(4);                     // scratch for toScreen
  let gridVertices = new Float32Array(0);               // the grid's line vertices (grown when more ticks are needed)
  let hasBox = false;                                   // did dataBox find finite points?
  let axisTitles = config.axisTitles.slice();
  let gridRgb = [0.73, 0.74, 0.76], boxRgb = [0.6, 0.62, 0.64];   // read from CSS by resize()
  let labelCss = config.labelColor, labelFontFamily = config.labelFont;
  const binCounts = new Uint32Array(SORT_BINS);         // the counting sort's tally
  let projected = new Float32Array(0);                  // 4 per point: screen x, y, depth, radius (projectPoints)
  let order = new Uint16Array(0);                       // the back-to-front drawing order

  let camera = createCamera({ yaw: config.initialYaw * DEGREES, pitch: config.initialPitch * DEGREES });
  let positions = null;         // the latest Float32Array given to setPositions
  let positionFloats = 0;       // how many floats the position buffer was allocated for
  let colorFloats = 0;          // how many floats are in the color buffer
  let styles = null;            // the latest Uint8Array given to setStyles, or null: every point a dot
  let sphereStale = true;       // positions changed since the bounding sphere was measured
  let hasSphere = false;        // did that measurement find finite points?
  let projectionStale = true;   // the camera, canvas or positions changed since projectPoints ran
  let projectedCount = 0;       // how many points `projected` holds
  let dataFront = 0, dataBack = 1;    // depth of the front and back of the data's sphere (updateMatrices), for the fog
  let cssWidth = 1, cssHeight = 1;    // canvas size in CSS pixels
  let pixelRatio = 1;                 // device pixels per CSS pixel (2 on Retina)
  let background = [0, 0, 0];         // [r, g, b], read from CSS by resize()
  let autoFit = true;           // should the camera keep following the data?
  let hovered = null;           // index of the point under the mouse, or null
  let highlighted = null;       // a point to emphasize that is NOT under this canvas's mouse (setHighlight), or null
  let mouse = null;             // { clientX, clientY } while the mouse is over the canvas
  let onHover = null;           // the page's callback, set by enableInteraction
  let onRotate = null;          // the page's camera callback (linked cameras), or null
  let interactive = false;      // has enableInteraction run?
  const pressed = new Map();    // pointers that are down (mouse button or fingers): id -> { x, y, dragging, rightButton }
  let hoverFrame = 0;           // the queued hover lookup's requestAnimationFrame id, or 0
  let drawFrame = 0;            // the queued redraw's requestAnimationFrame id, or 0
  let autoRotate = false;       // did the page ask for auto-rotation?
  let lastFrameTime = null;     // when the last auto-rotation step ran (ms), or null
  let destroyed = false;
  const listeners = [];         // [target, type, handler, options] for every listener added, so destroy() can remove them

  // Visitors who ask for reduced motion never get the auto-rotation.
  const reducedMotion = typeof window.matchMedia === 'function' ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
  if (reducedMotion && typeof reducedMotion.addEventListener === 'function') {
    listen(reducedMotion, 'change', requestDraw);    // the setting changed: the next frame starts or stops turning
  }

  function setColors(rgb) {
    if (destroyed) return;
    colorFloats = rgb.length;
    gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);            // select the color buffer
    gl.bufferData(gl.ARRAY_BUFFER, rgb, gl.STATIC_DRAW);    // copy the colors in; STATIC = set once, drawn many times
  }

  // As in renderer.js: null (the default) means every point is a dot and the
  // style buffer is not used at all.
  function setStyles(next) {
    if (destroyed) return;
    styles = checkStyles(next);
    if (styles) {
      gl.bindBuffer(gl.ARRAY_BUFFER, styleBuffer);              // select the style buffer
      gl.bufferData(gl.ARRAY_BUFFER, styles, gl.STATIC_DRAW);   // copy the styles in: one byte per point
    }
    if (mouse) queueHover();    // the point under the mouse may just have been hidden
  }

  // Input: Float32Array(3N), [x0, y0, z0, x1, ...]. Uploads it, and remakes
  // the per-point scratch arrays if N changed. O(N).
  function setPositions(xyz) {
    if (destroyed) return;
    positions = xyz;
    gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);          // select the position buffer
    if (xyz.length !== positionFloats) {
      gl.bufferData(gl.ARRAY_BUFFER, xyz, gl.DYNAMIC_DRAW);  // first time (or N changed): allocate and fill; DYNAMIC = updated often
      positionFloats = xyz.length;
      growScratch(Math.floor(xyz.length / 3));
    } else {
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, xyz);             // same size: overwrite the existing memory, no reallocation
    }
    sphereStale = true;
    projectionStale = true;
    if (mouse) queueHover();    // the points moved under a still mouse: look again
  }

  // The per-point arrays that picking and sorting reuse every frame. Made
  // again only when the number of points changes. Memory: 16 bytes per point
  // for `projected`, 2 (or 4 above 65,536 points) for `order`.
  function growScratch(n) {
    if (projected.length !== 4 * n) projected = new Float32Array(4 * n);
    const wide = n > 65536;
    if (order.length !== n || (order instanceof Uint32Array) !== wide) {
      order = wide ? new Uint32Array(n) : new Uint16Array(n);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, orderBuffer);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, order.byteLength, gl.DYNAMIC_DRAW);   // room for the order, filled per frame
    }
  }

  // How many points can be drawn: they need a position, a color, and a style if styles are in use.
  function drawableCount() {
    let count = Math.min(Math.floor(positionFloats / 3), Math.floor(colorFloats / 3));
    if (styles) count = Math.min(count, styles.length);
    return count;
  }

  // The data's bounding sphere, measured at most once per setPositions. null if there are no finite points.
  // With the grid on, this is the sphere around the grid's box instead (the
  // box holds every point, so the sphere does too, and the walls are never
  // clipped or left off screen).
  function dataSphere() {
    if (sphereStale) {
      const n = positions ? Math.floor(positions.length / 3) : 0;
      hasSphere = boundingSphere(positions, n, sphere) !== null;
      hasBox = hasSphere && dataBox(positions, n, config.gridPadding, box) !== null;
      if (hasBox) boxSphere(box, boxBall);
      sphereStale = false;
    }
    if (config.showGrid && hasBox) return boxBall;
    return hasSphere ? sphere : null;
  }

  function fitToData() {
    if (destroyed) return;
    const fit = dataSphere();
    const padding = config.showGrid && hasBox ? config.gridFitPadding : config.fitPadding;
    if (fit) camera = fitCamera(camera, fit, cssWidth / cssHeight, FIELD_OF_VIEW, padding);
    projectionStale = true;
  }

  // Match the drawing buffer to the canvas's size on screen, as renderer.js
  // does: width/height = CSS size x devicePixelRatio, so points are sharp on
  // a Retina screen. Also re-reads the colors from CSS.
  function resize() {
    if (destroyed) return;
    pixelRatio = window.devicePixelRatio || 1;
    cssWidth = Math.max(1, canvas.clientWidth);
    cssHeight = Math.max(1, canvas.clientHeight);
    const width = Math.round(cssWidth * pixelRatio);
    const height = Math.round(cssHeight * pixelRatio);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;     // setting these clears the canvas,
      canvas.height = height;
    }
    background = readCssColor(canvas, config.backgroundVariable, '');
    for (let axis = 0; axis < 3; axis++) {
      const rgb = readCssColor(canvas, config.axisColorVariables[axis], config.axisColors[axis]);
      // The line's two ends (vertices 2 axis and 2 axis + 1) and its tip dot (vertex 6 + axis).
      for (const vertex of [2 * axis, 2 * axis + 1, 6 + axis]) axesVertices.set(rgb, vertex * 6 + 3);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, axesBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, axesVertices, gl.STATIC_DRAW);
    gridRgb = readCssColor(canvas, config.gridColorVariable, config.gridColor);
    boxRgb = readCssColor(canvas, config.boxColorVariable, config.boxColor);
    const style = getComputedStyle(canvas);
    labelCss = style.getPropertyValue(config.labelColorVariable).trim() || config.labelColor;
    labelFontFamily = style.getPropertyValue(config.labelFontVariable).trim() || config.labelFont;
    projectionStale = true;
    if (autoFit) fitToData();   // the canvas changed shape, so the old fit is stale
    draw();                     // so repaint straight away
  }

  // The camera's matrices for this moment, and the depth range of the data
  // (for the clipping planes and the fog: dataFront, dataBack). O(1) once
  // the sphere is known, no allocation.
  function updateMatrices() {
    viewMatrix(view, camera);
    const data = dataSphere();
    // How far in front of the camera the data's center is: minus the z of
    // the center in camera space (the camera looks down -z).
    const centerDepth = data ? -(view[2] * data.x + view[6] * data.y + view[10] * data.z + view[14]) : camera.distance;
    const radius = data ? data.radius : camera.distance / 2;
    clipPlanes(planes, centerDepth, radius);
    perspective(projection, FIELD_OF_VIEW, cssWidth / cssHeight, planes[0], planes[1]);
    multiply(viewProjection, projection, view);
    dataFront = centerDepth - radius;
    dataBack = centerDepth + radius;
  }

  // Bring `projected` (screen position, depth and drawn radius of every
  // point) up to date, if anything changed since it was last filled. O(N).
  function ensureProjected(count) {
    if (!projectionStale && projectedCount === count) return;
    updateMatrices();
    sizing.base = config.pointSize;
    sizing.referenceDepth = camera.distance;
    sizing.min = minPointSize / pixelRatio;
    sizing.max = Math.min(maxPointSize, config.pointSize * config.maxPointScale * pixelRatio) / pixelRatio;
    projectPoints(projected, positions, count, viewProjection, cssWidth, cssHeight, sizing);
    projectedCount = count;
    projectionStale = false;
  }

  function draw() {
    if (destroyed) return;
    gl.viewport(0, 0, canvas.width, canvas.height);                  // draw into the whole canvas
    gl.clearColor(background[0], background[1], background[2], 1);   // choose the background color
    gl.depthMask(true);                                              // (clearing depth needs depth writes on)
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);             // fill the canvas with it; every depth = farthest
    const count = drawableCount();
    if (count > 0 && config.showGrid) drawGrid(count);
    if (count > 0) drawPoints(count);
    if (config.showAxes) drawAxes();
    restoreSharedState();
  }

  function drawPoints(count) {
    updateMatrices();
    gl.useProgram(points);                                           // use the points' pair of shaders
    gl.uniformMatrix4fv(uViewProjection, false, viewProjection);     // send u_viewProjection (WebGL 1: transpose must be false)
    gl.uniform1f(uPointSize, config.pointSize * pixelRatio);         // send u_pointSize
    gl.uniform1f(uReferenceDepth, camera.distance);
    gl.uniform1f(uSizeAttenuation, 1);
    gl.uniform2f(uPointSizeRange, minPointSize, clamp(config.pointSize * config.maxPointScale * pixelRatio, minPointSize, maxPointSize));
    gl.uniform1f(uRingScale, config.ringScale);
    gl.uniform1f(uRingWidth, config.ringWidth * pixelRatio);
    gl.uniform1f(uFogNear, dataFront);                               // the front of the data's sphere ...
    gl.uniform1f(uFogFar, dataBack);                                 // ... and its back
    gl.uniform1f(uFogAmount, config.fog);
    gl.uniform3f(uFogColor, background[0], background[1], background[2]);

    gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);                  // select the position buffer
    gl.enableVertexAttribArray(aPosition);                           // a_position reads from a buffer, one entry per point
    gl.vertexAttribPointer(aPosition, 3, gl.FLOAT, false, 0, 0);     // each a_position = the next 3 floats of that buffer
    gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);                     // select the color buffer
    gl.enableVertexAttribArray(aColor);                              // a_color reads from a buffer, one entry per point
    gl.vertexAttribPointer(aColor, 3, gl.FLOAT, false, 0, 0);        // each a_color = the next 3 floats of that buffer
    if (styles) {
      gl.bindBuffer(gl.ARRAY_BUFFER, styleBuffer);                   // select the style buffer
      gl.enableVertexAttribArray(aStyle);                            // a_style reads from a buffer, one entry per point
      gl.vertexAttribPointer(aStyle, 1, gl.UNSIGNED_BYTE, false, 0, 0);   // each a_style = the next byte, as the number 0, 1 or 2
    } else {
      gl.disableVertexAttribArray(aStyle);                           // a_style reads no buffer:
      gl.vertexAttrib1f(aStyle, STYLE.DOT);                          // it is the same constant, 0, for every point
    }

    gl.enable(gl.DEPTH_TEST);                                        // hide whatever is behind a point already drawn
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);              // result = point x alpha + what is behind x (1 - alpha)
    if (count > 65536 && !bigIndices) {
      gl.drawArrays(gl.POINTS, 0, count);                            // no 32-bit indices: unsorted (edges may notch)
    } else {
      ensureProjected(count);                                        // every point's depth ...
      sortBackToFront(order, projected, count, planes[0], planes[1], binCounts);   // ... farthest first
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, orderBuffer);
      gl.bufferSubData(gl.ELEMENT_ARRAY_BUFFER, 0, order);           // the whole array: only the first `count` are read
      gl.drawElements(gl.POINTS, count, order instanceof Uint32Array ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, 0);
    }

    // The point to emphasize: the one under this canvas's mouse, or else the
    // one another canvas asked for (linked hover). Drawn on top of everything
    // (no depth test), at a fixed size and with no fog, so it always shows.
    const emphasized = hovered !== null ? hovered : highlighted;
    if (emphasized !== null && emphasized < count) {
      gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.disableVertexAttribArray(aStyle);                           // the highlight is always a filled dot,
      gl.vertexAttrib1f(aStyle, STYLE.DOT);                          // whatever the point's own style
      gl.uniform1f(uPointSize, config.hoverPointSize * pixelRatio);  // bigger point size,
      gl.uniform1f(uSizeAttenuation, 0);                             // the same at any depth
      gl.uniform2f(uPointSizeRange, minPointSize, maxPointSize);
      gl.uniform1f(uFogAmount, 0);
      gl.drawArrays(gl.POINTS, emphasized, 1);                       // draw just that point again, on top
    }
  }

  // The box's far walls, their gridlines, and the labels (see the top of
  // this file). Drawn first, with no depth test and no depth writes, so every
  // point is drawn over them. O(ticks) for the lines; the labels cost one
  // texture upload the size of the canvas.
  function drawGrid(count) {
    if (!dataSphere() || !hasBox) return;
    updateMatrices();
    eyePosition(eye, camera);
    farSides(box, eye, far);
    const ticks = [0, 1, 2].map((axis) => niceTicks(box.min[axis], box.max[axis], config.gridTicks));
    const values = ticks.map((t) => t.values);
    const capacity = gridVertexCapacity(values) * GRID_VERTEX_FLOATS;
    if (gridVertices.length < capacity) gridVertices = new Float32Array(capacity);
    // One dot spacing in data units, at the target's depth: CSS pixels times
    // the data units one CSS pixel covers there (the visible height,
    // 2 d tan(fov / 2), over the canvas's height).
    const dot = config.gridDotSpacing * (2 * camera.distance * Math.tan(FIELD_OF_VIEW / 2)) / cssHeight;
    const lineVertices = gridLineVertices(gridVertices, box, values, far, dot);
    const edgeVertices = boxEdgeVertices(gridVertices.subarray(lineVertices * GRID_VERTEX_FLOATS), box, far);

    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.disable(gl.BLEND);
    gl.useProgram(grid);
    gl.uniformMatrix4fv(uGridViewProjection, false, viewProjection);
    gl.uniform1f(uGridDuty, config.gridDotDuty);
    gl.bindBuffer(gl.ARRAY_BUFFER, gridBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, gridVertices.subarray(0, (lineVertices + edgeVertices) * GRID_VERTEX_FLOATS), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(aGridVertex);
    gl.vertexAttribPointer(aGridVertex, 4, gl.FLOAT, false, 0, 0);
    gl.uniform3f(uGridColor, gridRgb[0], gridRgb[1], gridRgb[2]);
    gl.uniform1f(uGridDashed, 1);
    gl.drawArrays(gl.LINES, 0, lineVertices);                        // the dotted gridlines
    gl.uniform3f(uGridColor, boxRgb[0], boxRgb[1], boxRgb[2]);
    gl.uniform1f(uGridDashed, 0);
    gl.drawArrays(gl.LINES, lineVertices, edgeVertices);             // the walls' solid outline
    gl.disableVertexAttribArray(aGridVertex);

    if (canDrawText && drawLabelCanvas(ticks)) {
      gl.useProgram(labelProgram);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, labelTexture);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);        // blend with ONE below: needs premultiplied colors
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, labelCanvas);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.uniform1i(uLabels, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, cornerBuffer);
      gl.enableVertexAttribArray(aLabelCorner);
      gl.vertexAttribPointer(aLabelCorner, 2, gl.FLOAT, false, 0, 0);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);                  // result = label + what is behind x (1 - alpha)
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.disableVertexAttribArray(aLabelCorner);
    }
    gl.depthMask(true);
  }

  // Where data point (x, y, z) is drawn, in CSS pixels from the canvas's
  // top-left corner, into `out` ({ x, y }); false if it is behind the camera.
  function toScreen(out, x, y, z) {
    transformPoint(clip, viewProjection, x, y, z);
    if (!(clip[3] > 1e-9)) return false;
    out.x = (clip[0] / clip[3] + 1) * 0.5 * cssWidth;
    out.y = (1 - clip[1] / clip[3]) * 0.5 * cssHeight;
    return true;
  }

  // Draws the tick numbers and axis titles on the 2D label canvas (cleared
  // first, sized like the WebGL canvas). Each axis's labels run along the
  // edge labelEdges picks, pushed outward (away from the box's center on
  // screen) so they sit outside the box. Output: true if anything was drawn.
  function drawLabelCanvas(ticks) {
    if (labelCanvas.width !== canvas.width || labelCanvas.height !== canvas.height) {
      labelCanvas.width = canvas.width;
      labelCanvas.height = canvas.height;
    }
    const context = labelContext;
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, labelCanvas.width, labelCanvas.height);
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);    // draw in CSS pixels
    context.fillStyle = labelCss;

    const center = { x: 0, y: 0 }, a = { x: 0, y: 0 }, b = { x: 0, y: 0 }, at = { x: 0, y: 0 };
    if (!toScreen(center, (box.min[0] + box.max[0]) / 2, (box.min[1] + box.max[1]) / 2, (box.min[2] + box.max[2]) / 2)) return false;
    const edges = labelEdges(box, far, (x, y, z) => (toScreen(at, x, y, z) ? at.x : Infinity));
    const point = [0, 0, 0];
    let drew = false;
    for (let axis = 0; axis < 3; axis++) {
      const edge = edges[axis];
      point[0] = edge[0]; point[1] = edge[1]; point[2] = edge[2];
      point[axis] = box.min[axis];
      if (!toScreen(a, point[0], point[1], point[2])) continue;
      point[axis] = box.max[axis];
      if (!toScreen(b, point[0], point[1], point[2])) continue;
      const midX = (a.x + b.x) / 2, midY = (a.y + b.y) / 2;
      // Outward: from the box's center to the edge's middle. The upright
      // axis's numbers go straight sideways, like a 2D plot's y axis.
      let dx = midX - center.x, dy = midY - center.y;
      if (axis === 1) { dx = dx > 0 ? 1 : -1; dy = 0; }
      const length = Math.hypot(dx, dy) || 1;
      dx /= length; dy /= length;
      context.textAlign = dx > 0.38 ? 'left' : dx < -0.38 ? 'right' : 'center';
      context.textBaseline = dy > 0.38 ? 'top' : dy < -0.38 ? 'bottom' : 'middle';
      context.font = `${config.labelSize}px ${labelFontFamily}`;
      let reach = 0;                                     // how far the widest number sticks out along (dx, dy)
      for (const value of ticks[axis].values) {
        point[axis] = value;
        if (!toScreen(at, point[0], point[1], point[2])) continue;
        const text = formatTick(value, ticks[axis].decimals);
        context.fillText(text, at.x + dx * config.labelOffset, at.y + dy * config.labelOffset);
        const width = context.measureText(text).width;
        reach = Math.max(reach, Math.abs(dx) * width + Math.abs(dy) * config.labelSize);
        drew = true;
      }
      // The title, centered beyond the numbers and turned along the edge.
      const out = config.labelOffset + reach + config.titleGap + config.titleSize / 2;
      context.save();
      context.translate(midX + dx * out, midY + dy * out);
      context.rotate(readableAngle(a.x, a.y, b.x, b.y));
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      context.font = `${config.titleSize}px ${labelFontFamily}`;
      context.fillText(axisTitles[axis] || '', 0, 0);
      context.restore();
    }
    return drew;
  }

  // The gizmo in the bottom-left corner: the camera's rotation applied to
  // three unit axes, drawn in a small square viewport of its own.
  function drawAxes() {
    const size = Math.round(config.axesSize * pixelRatio);
    const margin = Math.round(config.axesMargin * pixelRatio);
    viewMatrix(view, camera);
    // Rotation part of the view matrix (its top-left 3 x 3), scaled to fit
    // the square. z is flipped and scaled the same so that, in the -1..1
    // depth range, an axis pointing at the viewer is nearer than one pointing
    // away (camera space looks down -z).
    axesMatrix.fill(0);
    for (let column = 0; column < 3; column++) {
      axesMatrix[column * 4] = AXES_REACH * view[column * 4];
      axesMatrix[column * 4 + 1] = AXES_REACH * view[column * 4 + 1];
      axesMatrix[column * 4 + 2] = -AXES_REACH * view[column * 4 + 2];
    }
    axesMatrix[15] = 1;

    gl.enable(gl.SCISSOR_TEST);                     // clear the depth of the gizmo's square only,
    gl.scissor(margin, margin, size, size);         // so the gizmo sorts its own lines but is never
    gl.clear(gl.DEPTH_BUFFER_BIT);                  // hidden by the points under it
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(margin, margin, size, size);        // WebGL's (0, 0) is the bottom-left corner
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);

    gl.useProgram(axes);
    gl.uniformMatrix4fv(uAxesRotation, false, axesMatrix);
    gl.bindBuffer(gl.ARRAY_BUFFER, axesBuffer);
    gl.enableVertexAttribArray(aAxesPosition);
    gl.vertexAttribPointer(aAxesPosition, 3, gl.FLOAT, false, AXES_STRIDE, 0);    // x, y, z of each vertex
    gl.enableVertexAttribArray(aAxesColor);
    gl.vertexAttribPointer(aAxesColor, 3, gl.FLOAT, false, AXES_STRIDE, 12);      // r, g, b: 12 bytes in
    gl.uniform1f(uAxesRound, 0);
    gl.drawArrays(gl.LINES, 0, 6);                  // the three lines (WebGL 1 draws them 1 device pixel wide)
    gl.uniform1f(uAxesRound, 1);
    gl.uniform1f(uAxesTipSize, clamp(config.axesTipSize * pixelRatio, minPointSize, maxPointSize));
    gl.drawArrays(gl.POINTS, 6, 3);                 // the three tip dots
    gl.viewport(0, 0, canvas.width, canvas.height);
  }

  // Leave the context the way renderer.js expects it (it sets blending once,
  // when created, and never touches depth), so the two can share a canvas.
  function restoreSharedState() {
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.SCISSOR_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    for (const slot of attributeSlots) {
      if (slot !== -1) gl.disableVertexAttribArray(slot);          // -1 = an input the compiler removed
    }
  }

  // Redraw on the next animation frame. Many requests in one frame cost one
  // draw. While auto-rotating, each frame turns the camera a little and asks
  // for the next one.
  function requestDraw() {
    if (drawFrame || destroyed) return;
    drawFrame = requestAnimationFrame(onFrame);
  }

  function onFrame(time) {
    drawFrame = 0;
    if (isAutoRotating()) {
      const now = typeof time === 'number' ? time : performance.now();
      if (lastFrameTime !== null) {
        const elapsed = Math.min(now - lastFrameTime, LONGEST_FRAME);
        camera.yaw = (camera.yaw + (TWO_PI * elapsed) / (config.autoRotateSeconds * 1000)) % TWO_PI;   // in place: no allocation per frame
        projectionStale = true;
        if (mouse) queueHover();
      }
      lastFrameTime = now;
      requestDraw();            // and the next frame
    } else {
      lastFrameTime = null;
    }
    draw();
  }

  // Turning only while: asked for, not reduced motion, and no pointer is
  // pressed (the user's own drag wins).
  function isAutoRotating() {
    return autoRotate && !(reducedMotion && reducedMotion.matches) && pressed.size === 0 && !destroyed;
  }

  function setAutoRotate(value) {
    autoRotate = Boolean(value);
    requestDraw();
  }

  function setAutoFit(value) {
    autoFit = Boolean(value);
  }

  function getView() {
    return { ...camera, autoFit };
  }

  // The other half of getView(): put the camera where a saved view says.
  // Does not repaint; call draw() when everything is set. A view without the
  // 3D fields (for example one saved by the 2D renderer) cannot place this
  // camera: it is ignored, and autoFit is turned on so the next fitToData()
  // shows the data.
  function setView(saved) {
    if (destroyed) return;
    const fields = ['targetX', 'targetY', 'targetZ', 'distance', 'yaw', 'pitch'];
    if (saved && fields.every((name) => Number.isFinite(saved[name])) && saved.distance > 0) {
      camera = createCamera({
        targetX: saved.targetX, targetY: saved.targetY, targetZ: saved.targetZ,
        distance: saved.distance, yaw: saved.yaw, pitch: saved.pitch,
      });
      if (saved.autoFit !== undefined) setAutoFit(saved.autoFit);
    } else {
      setAutoFit(true);
    }
    projectionStale = true;
    if (mouse) queueHover();    // a different point may be under the mouse now
  }

  // Every rotation, zoom and pan the user makes goes through here. Panning
  // and zooming take the camera over (autoFit off), as in renderer.js.
  // Rotating does not: the fit (a sphere) looks the same from every
  // direction, so the camera can go on following the data while it turns.
  function userMovedCamera(next, takesOver) {
    camera = next;
    if (takesOver) setAutoFit(false);
    projectionStale = true;
    if (mouse) queueHover();
    requestDraw();
    if (onRotate) onRotate({ yaw: camera.yaw, pitch: camera.pitch });   // only the visitor's own moves: setView never comes here
  }

  function refit() {
    setAutoFit(true);           // following the data again,
    fitToData();                // starting now
    if (mouse) queueHover();
    requestDraw();
  }

  // Where a mouse or touch position is inside the canvas's drawing area, in
  // CSS pixels from its top-left corner (as in renderer.js).
  function toCanvas(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    return { x: clientX - rect.left - canvas.clientLeft, y: clientY - rect.top - canvas.clientTop };
  }

  // Hover: schedule one lookup for the next animation frame, however many
  // mouse events arrive before then.
  function queueHover() {
    if (hoverFrame || destroyed) return;
    hoverFrame = requestAnimationFrame(lookUpHover);
  }

  // The point under the mouse, from the screen positions of this camera
  // (projected again only if something moved). O(N).
  function lookUpHover() {
    hoverFrame = 0;
    if (!mouse || destroyed) return;    // the mouse left before the frame came
    const { x, y } = toCanvas(mouse.clientX, mouse.clientY);
    const count = drawableCount();
    ensureProjected(count);
    setHovered(findNearest3D(projected, count, x, y, config.hoverRadius, styles));
    if (onHover) onHover(hovered, mouse.clientX, mouse.clientY);
  }

  function setHovered(index) {
    if (index === hovered) return;
    hovered = index;
    requestDraw();              // the highlight moved
  }

  // Linked hover, as in renderer.js: another canvas's hovered cell, or null.
  function setHighlight(index) {
    if (index === highlighted) return;
    highlighted = index;
    requestDraw();
  }

  function clearHover(event) {
    mouse = null;
    setHovered(null);
    if (onHover) onHover(null, event.clientX, event.clientY);
  }

  // addEventListener, remembered so destroy() can take it off again.
  function listen(target, type, handler, options) {
    target.addEventListener(type, handler, options);
    listeners.push([target, type, handler, options]);
  }

  // Rotate, zoom, pan, hover, double-click to refit, keyboard.
  // The canvas needs `touch-action: none` in CSS, or the browser scrolls and
  // zooms the page with the same finger movements instead.
  function enableInteraction(callbacks = {}) {
    if (destroyed) return;
    onHover = callbacks.onHover || null;
    onRotate = callbacks.onRotate || null;
    if (interactive) return;    // listeners already on: only the callback changes
    interactive = true;
    let pinchDistance = 0;      // distance between two fingers at the last event

    const inCanvas = (event) => toCanvas(event.clientX, event.clientY);

    listen(canvas, 'wheel', (event) => {
      event.preventDefault();   // don't scroll the page as well
      const pixels = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaY;   // some mice report lines, not pixels
      const speed = event.ctrlKey ? ZOOM_PER_WHEEL_PIXEL * PINCH_BOOST : ZOOM_PER_WHEEL_PIXEL;
      // Wheel up (negative deltaY) zooms in: the camera moves closer. exp()
      // makes equal scrolls equal ratios.
      userMovedCamera(dolly(camera, Math.exp(pixels * speed)), true);
    }, { passive: false });     // passive: false is what allows preventDefault here

    listen(canvas, 'pointerdown', (event) => {
      if (canvas.setPointerCapture) canvas.setPointerCapture(event.pointerId);   // keep receiving this pointer outside the canvas
      pressed.set(event.pointerId, { ...inCanvas(event), dragging: false, rightButton: event.button === 2 });
      if (pressed.size === 2) {
        const [a, b] = [...pressed.values()];
        pinchDistance = Math.hypot(a.x - b.x, a.y - b.y);
      }
    });

    listen(canvas, 'pointermove', (event) => {
      const before = pressed.get(event.pointerId);
      if (!before) {            // nothing pressed: a mouse moving over the plot
        if (event.pointerType !== 'touch') {
          mouse = { clientX: event.clientX, clientY: event.clientY };
          queueHover();
        }
        return;
      }

      const now = inCanvas(event);
      // Ignore the few pixels a hand moves during a click or a double-click.
      if (!before.dragging && pressed.size === 1 && Math.hypot(now.x - before.x, now.y - before.y) < DRAG_START) return;
      pressed.set(event.pointerId, { ...now, dragging: true, rightButton: before.rightButton });
      if (hovered !== null) clearHover(event);    // no tooltip while dragging
      const dx = now.x - before.x, dy = now.y - before.y;

      if (pressed.size === 1) {
        if (event.shiftKey || before.rightButton) {
          userMovedCamera(pan(camera, dx, dy, cssHeight, FIELD_OF_VIEW), true);
        } else {
          // Drag right: the camera goes left around the target, so the data
          // turns right, like grabbing it. Drag down: the camera rises.
          const perPixel = ROTATE_PER_HEIGHT / cssHeight;
          userMovedCamera(orbit(camera, -dx * perPixel, dy * perPixel), false);
        }
      } else if (pressed.size === 2) {
        // One finger moved. The point midway between the fingers moved half
        // as far: pan by that, then dolly by how much the fingers spread
        // apart (closer) or came together (farther).
        const [a, b] = [...pressed.values()];
        const distance = Math.hypot(a.x - b.x, a.y - b.y);
        let next = pan(camera, dx / 2, dy / 2, cssHeight, FIELD_OF_VIEW);
        if (pinchDistance > 0 && distance > 0) next = dolly(next, pinchDistance / distance);
        pinchDistance = distance;
        userMovedCamera(next, true);
      }
    });

    const release = (event) => {
      pressed.delete(event.pointerId);
      pinchDistance = 0;
      if (autoRotate) requestDraw();      // auto-rotation pauses while a pointer is down: resume it
    };
    listen(canvas, 'pointerup', release);
    listen(canvas, 'pointercancel', release);
    listen(canvas, 'pointerleave', (event) => {
      if (event.pointerType !== 'touch') clearHover(event);
    });
    // Right-drag pans, so the right button must not open the context menu here.
    listen(canvas, 'contextmenu', (event) => event.preventDefault());
    listen(canvas, 'dblclick', refit);

    // Keys work only while the canvas has focus: the browser sends keydown to
    // the focused element, so a canvas that is not focused never hears them.
    listen(canvas, 'keydown', (event) => {
      if (event.ctrlKey || event.metaKey || event.altKey) return;   // Ctrl/Cmd + and 0 are the browser's page zoom
      const step = config.keyRotateStep * DEGREES;
      switch (event.key) {
        case 'ArrowLeft': userMovedCamera(orbit(camera, step, 0), false); break;    // as if dragged left
        case 'ArrowRight': userMovedCamera(orbit(camera, -step, 0), false); break;
        case 'ArrowUp': userMovedCamera(orbit(camera, 0, -step), false); break;     // as if dragged up
        case 'ArrowDown': userMovedCamera(orbit(camera, 0, step), false); break;
        case '+': case '=': userMovedCamera(dolly(camera, 1 / config.keyZoomFactor), true); break;   // '=' is + without shift
        case '-': case '_': userMovedCamera(dolly(camera, config.keyZoomFactor), true); break;
        case '0': refit(); break;
        default: return;        // not ours: let the browser have it
      }
      event.preventDefault();   // the arrows would also scroll the page
    });
  }

  // Release everything this renderer made: its GPU buffers and programs, its
  // event listeners and any queued frame. The canvas and its context stay
  // (another renderer may use them). Every method is a no-op afterwards.
  function destroy() {
    if (destroyed) return;
    destroyed = true;
    if (drawFrame) cancelAnimationFrame(drawFrame);
    if (hoverFrame) cancelAnimationFrame(hoverFrame);
    drawFrame = hoverFrame = 0;
    for (const [target, type, handler, options] of listeners) target.removeEventListener(type, handler, options);
    listeners.length = 0;
    for (const buffer of [positionBuffer, colorBuffer, styleBuffer, orderBuffer, axesBuffer, gridBuffer, cornerBuffer]) gl.deleteBuffer(buffer);
    gl.deleteTexture(labelTexture);
    gl.deleteProgram(points);   // its shaders were flagged for deletion when it was built, so they go with it
    gl.deleteProgram(axes);
    gl.deleteProgram(grid);
    gl.deleteProgram(labelProgram);
    positions = styles = onHover = mouse = null;
    projected = new Float32Array(0);
    order = new Uint16Array(0);
    pressed.clear();
  }

  // Where one point is drawn with the current camera (see the list at the
  // top). Uses the same projection as hover, so a test that moves the mouse
  // there hovers that point. O(N) the first time after a camera move, O(1) after.
  function screenPoint(index) {
    if (destroyed) return null;
    const count = drawableCount();
    if (!(index >= 0 && index < count)) return null;
    ensureProjected(count);
    const x = projected[4 * index], y = projected[4 * index + 1];
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    return { x, y, depth: projected[4 * index + 2] };
  }

  // The grid's three axis titles, [x, y, z] (strings). Missing ones keep
  // their old text. Does not repaint; the next draw() shows them.
  function setAxisTitles(titles) {
    if (destroyed || !Array.isArray(titles)) return;
    for (let axis = 0; axis < 3; axis++) {
      if (typeof titles[axis] === 'string') axisTitles[axis] = titles[axis];
    }
    requestDraw();
  }

  resize();
  return {
    setColors, setStyles, setPositions, setHighlight, draw, fitToData, resize,
    enableInteraction, setAutoFit, getView, setView, setAutoRotate, destroy, screenPoint,
    setAxisTitles,
  };
}


/**********************************************
 *  Picking and sorting (no WebGL, tested in Node)
 **********************************************/

// The diameter a point is drawn at, at depth w (its distance in front of the
// camera). The vertex shader computes the same thing; picking uses this copy.
// Input: base = diameter at referenceDepth; w; min, max = the allowed range
//   (all sizes in the same units, pixels). Output: the diameter. O(1).
// Source: under a perspective projection, apparent size is inversely
//   proportional to depth (similar triangles: x_screen = f x / w).
export function perspectivePointSize(base, referenceDepth, w, min, max) {
  if (!(w > 0)) return min;     // behind the camera (or NaN): never drawn
  return Math.min(Math.max((base * referenceDepth) / w, min), max);
}

// Where every point lands on the canvas: run once per camera or position
// change and reused by hover picking and the back-to-front sort.
// Input: out = Float32Array(>= 4 count), written 4 per point:
//     [screen x, screen y]  CSS pixels from the canvas's top-left (y down);
//                           NaN if the point is behind the camera or outside
//                           the near/far planes (so it is never picked)
//     depth                 clip w: the distance in front of the camera
//     radius                its drawn radius in CSS pixels (perspectivePointSize / 2)
//   xyz = Float32Array(3N); count <= N; matrix = projection x view
//   (Float32Array(16)); cssWidth, cssHeight; sizing = { base, referenceDepth,
//   min, max } in CSS pixels.
// Output: out. Time O(count), no allocation.
// Source: clip = matrix x (x, y, z, 1) (camera3d.js transformPoint, written
//   out here to avoid a call per point); normalized device coordinates are
//   clip / w (-1..1), and the viewport maps -1..1 to 0..cssWidth and to
//   cssHeight..0 (screen y grows downward). A point is inside the near/far
//   planes when -w <= clip z <= w (the OpenGL clip volume).
export function projectPoints(out, xyz, count, matrix, cssWidth, cssHeight, sizing) {
  const m = matrix;
  for (let i = 0; i < count; i++) {
    const x = xyz[3 * i], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
    const clipX = m[0] * x + m[4] * y + m[8] * z + m[12];
    const clipY = m[1] * x + m[5] * y + m[9] * z + m[13];
    const clipZ = m[2] * x + m[6] * y + m[10] * z + m[14];
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    const k = 4 * i;
    out[k + 2] = w;
    if (!(w > 0) || clipZ < -w || clipZ > w) {     // behind the camera, or clipped by the near or far plane
      out[k] = out[k + 1] = NaN;
      out[k + 3] = 0;
      continue;
    }
    out[k] = ((clipX / w + 1) / 2) * cssWidth;
    out[k + 1] = ((1 - clipY / w) / 2) * cssHeight;
    out[k + 3] = perspectivePointSize(sizing.base, sizing.referenceDepth, w, sizing.min, sizing.max) / 2;
  }
  return out;
}

// Index of the point under canvas position (x, y), or null.
// What is under the mouse is what is drawn there: among the points whose
// drawn disc covers (x, y), the one nearest the camera (it hides the
// others). If no disc covers it, the point nearest on screen within
// maxDistance pixels, the nearer to the camera on a tie. Hidden points and
// points off the screen are skipped. A plain scan: at N = 5,000 a few
// microseconds, so no spatial index.
// Input: projected = projectPoints' output; count; x, y in CSS pixels;
//   maxDistance in CSS pixels (config.hoverRadius); styles = Uint8Array or null.
// Output: an index or null. Time O(count), no allocation.
export function findNearest3D(projected, count, x, y, maxDistance, styles = null) {
  let best = null;
  let bestSquared = Infinity;   // screen distance squared of the best so far
  let bestDepth = Infinity;
  let bestCovers = false;       // does the best so far's disc cover (x, y)?
  const reachSquared = maxDistance * maxDistance;
  for (let i = 0; i < count; i++) {
    if (styles && styles[i] === STYLE.HIDDEN) continue;
    const k = 4 * i;
    const dx = projected[k] - x, dy = projected[k + 1] - y;
    const squared = dx * dx + dy * dy;
    if (!(squared <= reachSquared)) continue;      // too far, or NaN (not on screen)
    const depth = projected[k + 2];
    const radius = projected[k + 3];
    const covers = squared <= radius * radius;
    let better;
    if (covers) better = !bestCovers || depth < bestDepth;            // in front of the best covering point
    else better = !bestCovers && (squared < bestSquared || (squared === bestSquared && depth < bestDepth));
    if (better) {
      best = i;
      bestSquared = squared;
      bestDepth = depth;
      bestCovers = covers;
    }
  }
  return best;
}

// The drawing order for 'sorted' mode: point indices from the farthest to
// the nearest, so each point's soft edge blends over what lies behind it.
// A counting sort on depth cut into binCounts.length slices between near and
// far: two passes over the points, no comparisons and no allocation, so it
// keeps up with every frame. Points in the same slice (1/4096 of the depth
// range apart at most) keep index order; points out of range go to the end
// slices.
// Input: order = Uint16Array or Uint32Array (>= count), written;
//   projected = projectPoints' output (depth at 4 i + 2); count; near, far;
//   binCounts = Uint32Array(slices), scratch.
// Output: order. Time O(count + slices), no allocation.
// Source: counting sort (Knuth, The Art of Computer Programming vol. 3,
//   section 5.2, "distribution counting").
export function sortBackToFront(order, projected, count, near, far, binCounts) {
  const bins = binCounts.length;
  const scale = (bins - 1) / Math.max(far - near, 1e-30);
  binCounts.fill(0);
  for (let i = 0; i < count; i++) binCounts[depthSlice(projected[4 * i + 2], far, scale, bins)]++;   // how many points in each slice
  let start = 0;
  for (let b = 0; b < bins; b++) {                                // each slice's first place in `order`
    const size = binCounts[b];
    binCounts[b] = start;
    start += size;
  }
  for (let i = 0; i < count; i++) order[binCounts[depthSlice(projected[4 * i + 2], far, scale, bins)]++] = i;   // drop each point into its slice
  return order;
}

// Which depth slice a depth falls in: 0 for `far` (and beyond), bins - 1 for
// near (and nearer, including behind the camera). NaN goes to 0. O(1).
function depthSlice(depth, far, scale, bins) {
  const slice = Math.floor((far - depth) * scale);
  return slice > 0 ? (slice < bins ? slice : bins - 1) : 0;
}

function clamp(value, low, high) {
  return Math.min(Math.max(value, low), high);
}


/**********************************************
 *               WebGL plumbing               *
 **********************************************/

// Compile two shaders and link them into one program. The shaders are
// flagged for deletion straight away: they live on inside the program and
// are freed with it (gl.deleteProgram in destroy()).
function buildProgram(gl, vertexSource, fragmentSource) {
  const program = gl.createProgram();                                  // an empty program
  const vertex = compile(gl, gl.VERTEX_SHADER, vertexSource);
  const fragment = compile(gl, gl.FRAGMENT_SHADER, fragmentSource);
  gl.attachShader(program, vertex);                                    // add the compiled vertex shader
  gl.attachShader(program, fragment);                                  // add the compiled fragment shader
  gl.linkProgram(program);                                             // connect the two (varyings, uniforms)
  gl.deleteShader(vertex);                                             // freed when the program is
  gl.deleteShader(fragment);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {              // did linking work?
    throw new Error(`WebGL could not link the shaders: ${gl.getProgramInfoLog(program)}`);   // the linker's error text
  }
  return program;
}

function compile(gl, type, source) {
  const shader = gl.createShader(type);                                // an empty shader of the given type
  gl.shaderSource(shader, source);                                     // give it the GLSL text
  gl.compileShader(shader);                                            // compile it for this GPU
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {             // did it compile?
    throw new Error(`WebGL could not compile a shader: ${gl.getShaderInfoLog(shader)}`);     // the compiler's error text
  }
  return shader;
}

// A color from a CSS custom property, as [r, g, b] in 0..1, the way
// renderer.js reads the background: a 1 x 1 2D canvas turns any CSS color
// text into numbers (the browser does the parsing). Alpha is ignored. If the
// property is not set, `fallback` is used ('' gives the 2D canvas's default,
// black, as renderer.js does).
function readCssColor(canvas, variable, fallback) {
  const cssColor = getComputedStyle(canvas).getPropertyValue(variable).trim() || fallback;
  const context = document.createElement('canvas').getContext('2d');
  if (cssColor) context.fillStyle = cssColor;
  context.fillRect(0, 0, 1, 1);
  const [r, g, b] = context.getImageData(0, 0, 1, 1).data;
  return [r / 255, g / 255, b / 255];
}
