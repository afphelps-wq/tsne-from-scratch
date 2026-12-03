// Where Ellie is: dragged somewhere and left there ("parked"), or walking
// along the bottom of the screen as usual.
//
// Ellie lives in a full-width, see-through window strip (main.js
// createPetWindow). Dragging her moves her along the strip (x, in the
// renderer) and moves the strip up or down the screen (lift: how far its
// bottom edge sits above the bottom of the work area). Both are saved in
// ellie-place.json in userData, so she is where you left her after a restart.

export const PLACE_FILE = 'ellie-place.json';
export const HOME = Object.freeze({ x: null, lift: 0, parked: false });

// windowY(area, height, lift) -> the strip's top edge for that lift, kept on
// the screen: lift 0 is the bottom of the work area (above the Dock), and the
// strip never goes above the top of the work area.
export function windowY(area, height, lift) {
  const bottom = area.y + area.height - height;
  const y = bottom - Math.max(0, Number(lift) || 0);
  return Math.round(Math.max(area.y, Math.min(bottom, y)));
}

// liftOf(area, height, y) -> the lift that puts the strip's top edge at y.
export function liftOf(area, height, y) {
  return Math.max(0, area.y + area.height - height - Math.round(y));
}

// loadPlace(fs, file) -> { x, lift, parked }; anything missing or broken is HOME.
export function loadPlace(fs, file) {
  try {
    const p = JSON.parse(fs.readFileSync(file, 'utf8'));
    return {
      x: Number.isFinite(p.x) ? p.x : null,
      lift: Number.isFinite(p.lift) && p.lift > 0 ? p.lift : 0,
      parked: p.parked === true,
    };
  } catch {
    return { ...HOME };
  }
}

export function savePlace(fs, file, place) {
  fs.writeFileSync(file, JSON.stringify({ x: place.x, lift: place.lift, parked: place.parked }, null, 2) + '\n');
}
