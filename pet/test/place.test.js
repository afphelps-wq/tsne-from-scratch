// Where Ellie is left after a drag (lib/place.js).

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { windowY, liftOf, loadPlace, savePlace } from '../lib/place.js';

const AREA = { x: 0, y: 25, width: 1440, height: 875 };   // menu bar above, Dock below
const H = 380;

test('windowY keeps the strip on the screen; liftOf undoes it', () => {
  assert.equal(windowY(AREA, H, 0), 25 + 875 - 380);
  assert.equal(windowY(AREA, H, 200), 25 + 875 - 380 - 200);
  assert.equal(windowY(AREA, H, 99999), 25, 'no higher than the top of the work area');
  assert.equal(windowY(AREA, H, -50), 520, 'no lower than the bottom');
  assert.equal(windowY(AREA, H, 'junk'), 520);
  assert.equal(liftOf(AREA, H, windowY(AREA, H, 137)), 137);
  assert.equal(liftOf(AREA, H, 9999), 0);
});

test('loadPlace/savePlace round-trip, and bad files mean the bottom of the screen', () => {
  const files = new Map();
  const fs = { readFileSync: (f) => { if (!files.has(f)) throw new Error('ENOENT'); return files.get(f); }, writeFileSync: (f, t) => files.set(f, t) };
  assert.deepEqual(loadPlace(fs, 'p.json'), { x: null, lift: 0, parked: false });
  savePlace(fs, 'p.json', { x: 312.5, lift: 140, parked: true, extra: 1 });
  assert.deepEqual(loadPlace(fs, 'p.json'), { x: 312.5, lift: 140, parked: true });
  files.set('p.json', '{"x":"left","lift":-3,"parked":"yes"}');
  assert.deepEqual(loadPlace(fs, 'p.json'), { x: null, lift: 0, parked: false });
  files.set('p.json', 'nope');
  assert.deepEqual(loadPlace(fs, 'p.json'), { x: null, lift: 0, parked: false });
});
