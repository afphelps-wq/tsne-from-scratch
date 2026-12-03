// Draws N colored points with raw WebGL 1. No libraries.
//
//   const renderer = createRenderer(canvas);   // throws an Error if WebGL is unavailable
//   renderer.setColors(rgb);      // Float32Array(3N): r, g, b (0..1) per point. Call once.
//   renderer.setStyles(styles);   // optional. Uint8Array(N): how each point is drawn (see STYLE below),
//                                 // or null for "every point a filled dot", which is also the default
//   renderer.setPositions(xy);    // Float32Array(2N): x, y per point, in any units. Per frame.
//   renderer.fitToData();         // move the view so every point is visible
//   renderer.draw();              // paint one frame
//   renderer.resize();            // call when the window (so the canvas) changes size
//
//   renderer.enableInteraction({ onHover });   // wheel zoom, drag pan, pinch, hover
//       onHover(index | null, clientX, clientY) is called at most once per frame
//   renderer.setAutoFit(bool);    // true while t-SNE runs; the user's first pan or zoom sets it false
//   renderer.getView();           // { centerX, centerY, pixelsPerUnit, autoFit } (a copy, read-only)
//   renderer.setView(view);       // put the camera back where an earlier getView() found it
//   renderer.setHighlight(index); // draw one point enlarged, as if hovered (or null for none): for linked hover
//
// "The view" is three numbers: the data coordinates shown at the middle of
// the canvas (centerX, centerY) and how many CSS pixels one data unit covers
// (pixelsPerUnit). The same scale is used for x and y, so shapes are never
// stretched.

// How one point is drawn: the values of the optional style buffer (setStyles).
export const STYLE = {
  DOT: 0,       // a filled dot: what every point is when no styles are set
  RING: 1,      // an outline, drawn a little larger so the hole can be seen
  HIDDEN: 2,    // not drawn, and never the point under the mouse
};

// Appearance settings, all in one place. Sizes are in CSS pixels.
export const config = {
  pointSize: 5,                             // diameter of each point
  ringScale: 1.8,                           // a ring's diameter, as a multiple of pointSize
  ringWidth: 1.5,                           // thickness of a ring's line
  hoverPointSize: 12,                       // diameter of the point under the mouse
  hoverRadius: 8,                           // the mouse must be within this many pixels of a point to hover it
  fitPadding: 0.05,                         // fitToData leaves 5% of the canvas empty on every side
  backgroundVariable: '--plot-background',  // CSS custom property that holds the background color
};

// Interaction feel (not appearance).
const ZOOM_PER_WHEEL_PIXEL = 0.002;   // one mouse-wheel notch (about 100 pixels) zooms by e^0.2 = 1.22x
const PINCH_BOOST = 8;                // a trackpad pinch arrives as ctrl + wheel with much smaller numbers
const DRAG_START = 3;                 // pixels a press must move before it counts as a drag, not a click

// Runs once per point. Moves the point from data space to clip space, the
// -1..1 square WebGL draws into, and says how big to draw it.
const VERTEX_SHADER = `
  attribute vec2 a_position;           // this point's x, y in data units
  attribute vec3 a_color;              // this point's r, g, b
  attribute float a_style;             // 0 dot, 1 ring, 2 hidden (STYLE). A constant 0 when no styles are set
  uniform vec2 u_center;               // data coordinates at the middle of the canvas
  uniform vec2 u_scale;                // data units -> clip units, for x and for y
  uniform mediump float u_pointSize;   // point diameter in device pixels
  uniform mediump float u_ringScale;   // a ring is this many times wider than a dot
  varying vec3 v_color;                // handed on to the fragment shader
  varying mediump float v_style;       // 0 for a dot, 1 for a ring
  varying mediump float v_size;        // this point's diameter in device pixels
  void main() {
    gl_Position = vec4((a_position - u_center) * u_scale, 0.0, 1.0);
    // A hidden point is moved outside the visible volume (clip coordinates
    // beyond 1), where WebGL discards it before any pixel is drawn.
    if (a_style > 1.5) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    v_style = a_style > 0.5 ? 1.0 : 0.0;
    v_size = u_pointSize * (v_style > 0.5 ? u_ringScale : 1.0);
    gl_PointSize = v_size;
    v_color = a_color;
  }
`;

// Runs once per pixel of each point's square. Keeps the circle inside the
// square and fades its last pixel so the edge is smooth. For a ring it also
// cuts the middle out, with the same one-pixel fade on the inner edge.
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

export function createRenderer(canvas) {
  // Ask the browser for a WebGL 1 context. alpha: false = the canvas itself is opaque.
  const gl = canvas.getContext('webgl', { alpha: false, antialias: false });
  if (!gl) {
    throw new Error('WebGL is not available in this browser, so the plot cannot be drawn.');
  }

  const program = buildProgram(gl);
  // Look up where each shader input lives, so values can be sent to it later.
  const aPosition = gl.getAttribLocation(program, 'a_position');     // slot number of the a_position attribute
  const aColor = gl.getAttribLocation(program, 'a_color');           // slot number of the a_color attribute
  const aStyle = gl.getAttribLocation(program, 'a_style');           // slot number of the a_style attribute
  const uCenter = gl.getUniformLocation(program, 'u_center');        // handle for the u_center uniform
  const uScale = gl.getUniformLocation(program, 'u_scale');          // handle for the u_scale uniform
  const uPointSize = gl.getUniformLocation(program, 'u_pointSize');  // handle for the u_pointSize uniform
  const uRingScale = gl.getUniformLocation(program, 'u_ringScale');  // handle for the u_ringScale uniform
  const uRingWidth = gl.getUniformLocation(program, 'u_ringWidth');  // handle for the u_ringWidth uniform

  const positionBuffer = gl.createBuffer();   // a block of GPU memory for the positions
  const colorBuffer = gl.createBuffer();      // a block of GPU memory for the colors
  const styleBuffer = gl.createBuffer();      // a block of GPU memory for the styles (unused until setStyles)
  // Largest and smallest point this GPU can draw, in device pixels.
  const [minPointSize, maxPointSize] = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE);

  // Blend each point over what is already drawn using its alpha (for the soft edge).
  gl.enable(gl.BLEND);
  // result = point color x alpha + existing color x (1 - alpha).
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

  let positions = null;         // the latest Float32Array given to setPositions

  let positionDims = 2;        // coordinates per point in `positions`: always 2 here (assertFlat2D)
  let positionFloats = 0;       // how many floats the position buffer was allocated for
  let colorFloats = 0;          // how many floats are in the color buffer
  let styles = null;            // the latest Uint8Array given to setStyles, or null: every point a dot
  let view = { centerX: 0, centerY: 0, pixelsPerUnit: 1 };
  let cssWidth = 1, cssHeight = 1;    // canvas size in CSS pixels
  let pixelRatio = 1;                 // device pixels per CSS pixel (2 on Retina)
  let background = readBackground(canvas);   // [r, g, b] from the CSS variable
  let autoFit = true;           // should the view keep following the data?
  let hovered = null;           // index of the point under the mouse, or null
  let highlighted = null;       // a point to emphasize that is NOT under this canvas's mouse (setHighlight), or null
  let mouse = null;             // { clientX, clientY } while the mouse is over the canvas
  let onHover = null;           // the page's callback, set by enableInteraction
  let hoverQueued = false;      // is a hover lookup already scheduled for the next frame?
  let drawQueued = false;       // is a redraw already scheduled for the next frame?

  function setColors(rgb) {
    colorFloats = rgb.length;
    gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);            // select the color buffer
    gl.bufferData(gl.ARRAY_BUFFER, rgb, gl.STATIC_DRAW);    // copy the colors in; STATIC = set once, drawn many times
  }

  // Per-point styles are optional. With null (the default) the style buffer
  // is not used at all: draw() gives every point the constant style 0, which
  // draws exactly what this renderer drew before styles existed.
  function setStyles(next) {
    styles = checkStyles(next);
    if (styles) {
      gl.bindBuffer(gl.ARRAY_BUFFER, styleBuffer);           // select the style buffer
      gl.bufferData(gl.ARRAY_BUFFER, styles, gl.STATIC_DRAW);   // copy the styles in: one byte per point
    }
    if (mouse) queueHover();    // the point under the mouse may just have been hidden
  }

  // dims: coordinates per point in xy. This renderer draws 2D pictures only;
  // a 3D frame belongs to renderer3d.js, and handing one over here is a
  // mistake in the caller that must not turn into a garbled picture.
  function setPositions(xy, dims = 2) {
    assertFlat2D(dims, 'renderer.js setPositions');
    positions = xy;
    positionDims = dims;
    gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);         // select the position buffer
    if (xy.length !== positionFloats) {
      gl.bufferData(gl.ARRAY_BUFFER, xy, gl.DYNAMIC_DRAW);  // first time (or N changed): allocate and fill; DYNAMIC = updated often
      positionFloats = xy.length;
    } else {
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, xy);             // same size: overwrite the existing memory, no reallocation
    }
    if (mouse) queueHover();    // the points moved under a still mouse: look again
  }

  function fitToData() {
    assertFlat2D(positionDims, 'renderer.js fitToData');
    const box = boundingBox(positions);
    if (box) view = fitView(box, cssWidth, cssHeight, config.fitPadding);
  }

  // Match the drawing buffer to the canvas's size on screen. A canvas has two
  // sizes: its CSS size (layout) and its width/height (pixels actually drawn).
  // On a Retina screen one CSS pixel is 2 x 2 device pixels, so width/height
  // must be CSS size x devicePixelRatio or the points come out blurry.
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
    background = readBackground(canvas);
    if (autoFit) fitToData();   // the canvas changed shape, so the old fit is stale
    draw();                     // so repaint straight away
  }

  function draw() {
    gl.viewport(0, 0, canvas.width, canvas.height);              // draw into the whole canvas
    gl.clearColor(background[0], background[1], background[2], 1);   // choose the background color
    gl.clear(gl.COLOR_BUFFER_BIT);                               // fill the canvas with it

    let count = Math.min(positionFloats / 2, colorFloats / 3);   // points that have both a position and a color
    if (styles) count = Math.min(count, styles.length);          // ...and a style, if styles are in use
    if (count === 0) return;

    gl.useProgram(program);                                      // use our pair of shaders
    gl.uniform2f(uCenter, view.centerX, view.centerY);           // send u_center
    // Clip space is 2 units wide and the canvas is cssWidth pixels wide, so
    // one data unit = pixelsPerUnit pixels = pixelsPerUnit x 2 / cssWidth clip units.
    gl.uniform2f(uScale, (2 * view.pixelsPerUnit) / cssWidth, (2 * view.pixelsPerUnit) / cssHeight);   // send u_scale
    gl.uniform1f(uPointSize, clamp(config.pointSize * pixelRatio, minPointSize, maxPointSize));       // send u_pointSize
    gl.uniform1f(uRingScale, config.ringScale);                  // send u_ringScale
    gl.uniform1f(uRingWidth, config.ringWidth * pixelRatio);     // send u_ringWidth

    gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);              // select the position buffer
    gl.enableVertexAttribArray(aPosition);                       // a_position reads from a buffer, one entry per point
    gl.vertexAttribPointer(aPosition, 2, gl.FLOAT, false, 0, 0); // each a_position = the next 2 floats of that buffer

    gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);                 // select the color buffer
    gl.enableVertexAttribArray(aColor);                          // a_color reads from a buffer, one entry per point
    gl.vertexAttribPointer(aColor, 3, gl.FLOAT, false, 0, 0);    // each a_color = the next 3 floats of that buffer

    if (styles) {
      gl.bindBuffer(gl.ARRAY_BUFFER, styleBuffer);               // select the style buffer
      gl.enableVertexAttribArray(aStyle);                        // a_style reads from a buffer, one entry per point
      gl.vertexAttribPointer(aStyle, 1, gl.UNSIGNED_BYTE, false, 0, 0);   // each a_style = the next byte, as the number 0, 1 or 2
    } else {
      gl.disableVertexAttribArray(aStyle);                       // a_style reads no buffer:
      gl.vertexAttrib1f(aStyle, STYLE.DOT);                      // it is the same constant, 0, for every point
    }

    gl.drawArrays(gl.POINTS, 0, count);                          // draw `count` points, starting at point 0

    // The point to emphasize: the one under this canvas's mouse, or else the
    // one another canvas asked for (linked hover).
    const emphasized = hovered !== null ? hovered : highlighted;
    if (emphasized !== null && emphasized < count) {
      gl.disableVertexAttribArray(aStyle);                       // the highlight is always a filled dot,
      gl.vertexAttrib1f(aStyle, STYLE.DOT);                      // whatever the point's own style
      gl.uniform1f(uPointSize, clamp(config.hoverPointSize * pixelRatio, minPointSize, maxPointSize));   // bigger point size
      gl.drawArrays(gl.POINTS, emphasized, 1);                   // draw just that point again, on top
    }
  }

  // Redraw on the next animation frame. Many requests in one frame cost one draw.
  function requestDraw() {
    if (drawQueued) return;
    drawQueued = true;
    requestAnimationFrame(() => { drawQueued = false; draw(); });
  }

  function setAutoFit(value) {
    autoFit = Boolean(value);
  }

  function getView() {
    return { ...view, autoFit };
  }

  // The other half of getView(): put the camera where a saved view says. The
  // page keeps one view per tab, so each tab comes back with its own pan and
  // zoom. autoFit comes back too: a tab that was following its data goes on
  // following it. Does not repaint; call draw() when everything is set.
  function setView(saved) {
    view = { centerX: saved.centerX, centerY: saved.centerY, pixelsPerUnit: saved.pixelsPerUnit };
    if (saved.autoFit !== undefined) setAutoFit(saved.autoFit);
    if (mouse) queueHover();    // a different point may be under the mouse now
  }

  // Every pan and zoom the user makes goes through here.
  function userMovedView(nextView) {
    view = nextView;
    setAutoFit(false);          // the user has taken over the camera
    if (mouse) queueHover();    // a different point may be under the mouse now
    requestDraw();
  }

  // Where a mouse or touch position is inside the canvas's drawing area, in
  // CSS pixels from its top-left corner. getBoundingClientRect() measures
  // from the outside of the border; clientLeft/clientTop are the border widths.
  function toCanvas(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    return { x: clientX - rect.left - canvas.clientLeft, y: clientY - rect.top - canvas.clientTop };
  }

  // Hover: schedule one lookup for the next animation frame, however many
  // mouse events arrive before then.
  function queueHover() {
    if (hoverQueued) return;
    hoverQueued = true;
    requestAnimationFrame(() => {
      hoverQueued = false;
      if (!mouse) return;       // the mouse left before the frame came
      const { x, y } = toCanvas(mouse.clientX, mouse.clientY);
      const at = canvasToData(view, x, y, cssWidth, cssHeight);
      // 8 CSS pixels on screen is 8 / pixelsPerUnit in data units.
      assertFlat2D(positionDims, 'renderer.js hover');
      setHovered(findNearest(positions, at.x, at.y, config.hoverRadius / view.pixelsPerUnit, styles));
      if (onHover) onHover(hovered, mouse.clientX, mouse.clientY);
    });
  }

  function setHovered(index) {
    if (index === hovered) return;
    hovered = index;
    requestDraw();              // the highlight moved
  }

  // Linked hover: several canvases show the same cells, and hovering a cell
  // in one of them should mark it in all. The canvas under the mouse finds
  // the cell (its onHover callback) and the page passes the index to the
  // others with this. null clears it. This canvas's own hover, if it has one,
  // takes precedence.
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

  // Wheel zoom, drag pan, pinch zoom, hover, double-click to refit.
  // The canvas needs `touch-action: none` in CSS, or the browser scrolls and
  // zooms the page with the same finger movements instead.
  function enableInteraction(callbacks = {}) {
    onHover = callbacks.onHover || null;
    const pressed = new Map();    // pointers that are down (mouse button or fingers): id -> { x, y, dragging }
    let pinchDistance = 0;        // distance between two fingers at the last event

    const inCanvas = (event) => toCanvas(event.clientX, event.clientY);

    canvas.addEventListener('wheel', (event) => {
      event.preventDefault();     // don't scroll the page as well
      const { x, y } = inCanvas(event);
      const pixels = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaY;   // some mice report lines, not pixels
      const speed = event.ctrlKey ? ZOOM_PER_WHEEL_PIXEL * PINCH_BOOST : ZOOM_PER_WHEEL_PIXEL;
      // Wheel up (negative deltaY) zooms in. exp() makes equal scrolls equal ratios.
      userMovedView(zoomViewAt(view, x, y, cssWidth, cssHeight, Math.exp(-pixels * speed)));
    }, { passive: false });       // passive: false is what allows preventDefault here

    canvas.addEventListener('pointerdown', (event) => {
      canvas.setPointerCapture(event.pointerId);    // keep receiving this pointer even if it leaves the canvas
      pressed.set(event.pointerId, { ...inCanvas(event), dragging: false });
      if (pressed.size === 2) {
        const [a, b] = [...pressed.values()];
        pinchDistance = Math.hypot(a.x - b.x, a.y - b.y);
      }
    });

    canvas.addEventListener('pointermove', (event) => {
      const before = pressed.get(event.pointerId);
      if (!before) {              // nothing pressed: a mouse moving over the plot
        if (event.pointerType !== 'touch') {
          mouse = { clientX: event.clientX, clientY: event.clientY };
          queueHover();
        }
        return;
      }

      const now = inCanvas(event);
      // Ignore the few pixels a hand moves during a click or a double-click.
      if (!before.dragging && pressed.size === 1 && Math.hypot(now.x - before.x, now.y - before.y) < DRAG_START) return;
      pressed.set(event.pointerId, { ...now, dragging: true });
      if (hovered !== null) clearHover(event);    // no tooltip while dragging

      if (pressed.size === 1) {
        userMovedView(panView(view, now.x - before.x, now.y - before.y));
      } else if (pressed.size === 2) {
        // One finger moved. The point midway between the fingers moved half as
        // far: pan by that, then zoom about the midpoint by how much the
        // fingers spread apart or came together.
        const [a, b] = [...pressed.values()];
        const distance = Math.hypot(a.x - b.x, a.y - b.y);
        let next = panView(view, (now.x - before.x) / 2, (now.y - before.y) / 2);
        if (pinchDistance > 0 && distance > 0) {
          next = zoomViewAt(next, (a.x + b.x) / 2, (a.y + b.y) / 2, cssWidth, cssHeight, distance / pinchDistance);
        }
        pinchDistance = distance;
        userMovedView(next);
      }
    });

    const release = (event) => {
      pressed.delete(event.pointerId);
      pinchDistance = 0;
    };
    canvas.addEventListener('pointerup', release);
    canvas.addEventListener('pointercancel', release);
    canvas.addEventListener('pointerleave', (event) => {
      if (event.pointerType !== 'touch') clearHover(event);
    });

    canvas.addEventListener('dblclick', () => {
      fitToData();                // back to showing everything,
      setAutoFit(true);           // and following the data again
      requestDraw();
    });
  }

  resize();
  return { setColors, setStyles, setPositions, setHighlight, draw, fitToData, resize, enableInteraction, setAutoFit, getView, setView };
}


/**********************************************
 *     View math (no WebGL, tested in Node)   *
 **********************************************/

// assertFlat2D(dims, where)
// What it is for: boundingBox, findNearest and this renderer read positions
//   two numbers at a time. A 3D frame (three per point) read that way would
//   be drawn as garbage without any error, so every place that hands them
//   positions says how many numbers per point it holds, and anything but 2
//   stops here with a message that says where the mistake is.
// Output: nothing; throws a TypeError for dims !== 2. O(1).
export function assertFlat2D(dims, where) {
  if (dims !== 2) {
    throw new TypeError(`${where}: this is the 2D renderer, and it was given ${dims} coordinates per point. A 3D picture needs renderer3d.js.`);
  }
}

// { minX, maxX, minY, maxY } of a flat [x0, y0, x1, y1, ...] array, or null
// if there are no points or the extent is not a finite number.
export function boundingBox(xy) {
  if (!xy || xy.length < 2) return null;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (let k = 0; k < xy.length; k += 2) {
    const x = xy[k], y = xy[k + 1];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  return Number.isFinite(maxX - minX + maxY - minY) ? { minX, maxX, minY, maxY } : null;
}

// The view that shows a whole bounding box: centered, with `padding` (a
// fraction of the canvas) left empty on every side. One scale for both axes,
// chosen by whichever axis is the tighter fit, so the aspect ratio is kept.
export function fitView(box, cssWidth, cssHeight, padding) {
  const usableWidth = cssWidth * (1 - 2 * padding);
  const usableHeight = cssHeight * (1 - 2 * padding);
  const spanX = box.maxX - box.minX;
  const spanY = box.maxY - box.minY;
  // A span of 0 (all points in a line, or one point) puts no limit on the scale.
  const fitX = spanX > 0 ? usableWidth / spanX : Infinity;
  const fitY = spanY > 0 ? usableHeight / spanY : Infinity;
  const pixelsPerUnit = Math.min(fitX, fitY);
  return {
    centerX: (box.minX + box.maxX) / 2,
    centerY: (box.minY + box.maxY) / 2,
    pixelsPerUnit: Number.isFinite(pixelsPerUnit) ? pixelsPerUnit : 1,
  };
}

// Data coordinates of a canvas pixel. (x, y) are CSS pixels from the canvas's
// top-left corner. Screen y grows downward and data y grows upward, hence the minus.
export function canvasToData(view, x, y, cssWidth, cssHeight) {
  return {
    x: view.centerX + (x - cssWidth / 2) / view.pixelsPerUnit,
    y: view.centerY - (y - cssHeight / 2) / view.pixelsPerUnit,
  };
}

// Zoom by `factor` (2 = twice as big) keeping the data point under canvas
// pixel (x, y) exactly where it is: find that data point, change the scale,
// then choose the center that puts the same data point back under (x, y).
export function zoomViewAt(view, x, y, cssWidth, cssHeight, factor) {
  const anchor = canvasToData(view, x, y, cssWidth, cssHeight);
  const pixelsPerUnit = clamp(view.pixelsPerUnit * factor, MIN_PIXELS_PER_UNIT, MAX_PIXELS_PER_UNIT);
  return {
    centerX: anchor.x - (x - cssWidth / 2) / pixelsPerUnit,
    centerY: anchor.y + (y - cssHeight / 2) / pixelsPerUnit,
    pixelsPerUnit,
  };
}
// Limits that keep the arithmetic finite however long someone scrolls.
const MIN_PIXELS_PER_UNIT = 1e-9;
const MAX_PIXELS_PER_UNIT = 1e12;

// Slide the picture by (dx, dy) CSS pixels: the center moves the other way.
export function panView(view, dx, dy) {
  return {
    centerX: view.centerX - dx / view.pixelsPerUnit,
    centerY: view.centerY + dy / view.pixelsPerUnit,
    pixelsPerUnit: view.pixelsPerUnit,
  };
}

// Index of the point nearest to data position (x, y), or null if none is
// within maxDistance. A plain scan over all N points: at N = 2,638 that is a
// few microseconds, so no spatial index is needed. `styles` is optional (the
// per-point style buffer): a point whose style is HIDDEN is not on screen,
// so it is never the answer.
export function findNearest(xy, x, y, maxDistance, styles = null) {
  if (!xy) return null;
  let best = null;
  let bestSquared = maxDistance * maxDistance;    // compare squared distances: no sqrt per point
  for (let i = 0; 2 * i < xy.length; i++) {
    if (styles && styles[i] === STYLE.HIDDEN) continue;
    const dx = xy[2 * i] - x;
    const dy = xy[2 * i + 1] - y;
    const squared = dx * dx + dy * dy;
    if (squared <= bestSquared) {
      if (squared < bestSquared || best === null) best = i;   // on an exact tie the lower index wins
      bestSquared = squared;
    }
  }
  return best;
}

// What setStyles accepts: null (no styles: every point a dot), or one byte
// per point holding one of the STYLE values. Returns its argument, or throws
// a TypeError / RangeError that says what is wrong. O(N).
export function checkStyles(styles) {
  if (styles === null || styles === undefined) return null;
  if (!(styles instanceof Uint8Array)) throw new TypeError('styles must be a Uint8Array with one entry per point, or null');
  for (let i = 0; i < styles.length; i++) {
    if (styles[i] > STYLE.HIDDEN) throw new RangeError(`styles[${i}] is ${styles[i]}: a style must be 0 (dot), 1 (ring) or 2 (hidden)`);
  }
  return styles;
}

function clamp(value, low, high) {
  return Math.min(Math.max(value, low), high);
}


/**********************************************
 *               WebGL plumbing               *
 **********************************************/

// Compile the two shaders and link them into one program.
function buildProgram(gl) {
  const program = gl.createProgram();                                  // an empty program
  gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX_SHADER));     // add the compiled vertex shader
  gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER)); // add the compiled fragment shader
  gl.linkProgram(program);                                             // connect the two (varyings, uniforms)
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

// The plot background comes from CSS, so restyling never means editing this
// file. A 1 x 1 2D canvas turns any CSS color text ("#fff", "rgb(...)", a
// color name) into r, g, b numbers: the browser does the parsing.
function readBackground(canvas) {
  const cssColor = getComputedStyle(canvas).getPropertyValue(config.backgroundVariable).trim();
  const context = document.createElement('canvas').getContext('2d');
  if (cssColor) context.fillStyle = cssColor;
  context.fillRect(0, 0, 1, 1);
  const [r, g, b] = context.getImageData(0, 0, 1, 1).data;
  return [r / 255, g / 255, b / 255];
}
