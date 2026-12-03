// src/petBridge.js: the snapshot the page sends Ellie (pet/), and the
// connection that stays quiet when the pet is not running.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { summarize, createPetBridge, petWanted } from '../src/petBridge.js';

const dataset = {
  name: 'tiny', source: 'upload', n: 4, d: 2,
  pca: new Float32Array(8), counts: null, loadCounts: null, notes: ['Subsampled'],
  labelColumns: [{ name: 'Type', codes: Int32Array.from([0, 0, 1, 1]), categories: ['A', 'B'], colors: ['#000000', '#ffffff'] }],
  activeLabel: 0,
};

test('summarize: counts, geometry and preservation per label, and no arrays', () => {
  const s = summarize({
    dataset,
    tab: {
      id: 't-sne', label: 't-SNE', runId: 3, phase: 'done',
      options: { perplexity: 2, fancy: { nested: true } },
      frame: { type: 'frame', runId: 3, iter: 500, kl: 0.5, positions: new Float32Array(8) },
      metrics: { trustworthiness: 0.95, k: 2 },
      preservation: { values: Float32Array.from([1, 0.5, 0, 1]), mean: 0.625, k: 2 },
      positions: Float32Array.from([0, 0, 2, 0, 10, 10, 10, 12]),
      runtimeMs: 1234,
    },
    compare: [{ id: 'umap', label: 'UMAP', result: { trustworthiness: 0.9, preservation: { mean: 0.4 }, runtimeMs: 50 } }, { id: 'zifa', label: 'ZIFA', result: null }],
  });

  assert.deepEqual(s.dataset.label, { name: 'Type', categories: [{ name: 'A', count: 2 }, { name: 'B', count: 2 }] });
  assert.equal(s.dataset.hasCounts, false);
  assert.deepEqual(s.tab.options, { perplexity: 2 });
  assert.deepEqual(s.tab.frame, { iter: 500, kl: 0.5 });
  assert.equal(s.tab.trustworthiness, 0.95);
  assert.deepEqual(s.tab.preservation.byLabel, [{ name: 'A', mean: 0.75 }, { name: 'B', mean: 0.5 }]);

  const [a, b] = s.tab.clusters;
  assert.deepEqual([a.cx, a.cy, a.spread], [1, 0, 1]);
  assert.deepEqual([b.cx, b.cy, b.spread], [10, 11, 1]);
  assert.deepEqual(s.compare, [{ id: 'umap', label: 'UMAP', trustworthiness: 0.9, preservation: 0.4, runtimeMs: 50 }]);

  // Nothing per cell leaves the page.
  const json = JSON.stringify(s);
  assert.ok(json.length < 2000);
  assert.ok(!json.includes('positions'));
});

test('summarize with no data yet, and with labels switched off', () => {
  assert.deepEqual(summarize({ dataset: null, tab: null }), { dataset: null, tab: null, compare: [] });
  const s = summarize({ dataset: { ...dataset, activeLabel: -1 }, tab: { id: 'x', label: 'X', positions: new Float32Array(8) } });
  assert.equal(s.dataset.label, null);
  assert.deepEqual(s.tab.clusters, []);
});

// A stand-in WebSocket the test drives by hand.
function fakeSockets() {
  const made = [];
  class Fake {
    constructor(url) { this.url = url; this.sent = []; made.push(this); }
    send(text) { this.sent.push(JSON.parse(text)); }
  }
  return { made, Fake };
}

test('createPetBridge: sends only while open, throttles frames, retries with backoff', () => {
  const { made, Fake } = fakeSockets();
  const timers = [];
  let t = 0;
  const bridge = createPetBridge(() => ({ n: 1 }), { WebSocketImpl: Fake, enabled: true, now: () => t, setTimer: (fn, ms) => timers.push([fn, ms]) });

  bridge.notify('dataset');                          // not open yet: nothing to send to
  assert.equal(made.length, 1);
  assert.equal(made[0].url, 'ws://127.0.0.1:47213');
  made[0].onopen();
  assert.deepEqual(made[0].sent, [{ type: 'stats', reason: 'hello', snapshot: { n: 1 } }]);

  t = 5000; bridge.notify('frame');
  t = 6000; bridge.notify('frame');                  // under 3 s since the last frame: dropped
  t = 6001; bridge.notify('done');                   // anything else goes at once
  assert.deepEqual(made[0].sent.map((m) => m.reason), ['hello', 'frame', 'done']);

  made[0].onclose();                                 // the pet quit
  assert.equal(bridge.isOpen(), false);
  assert.equal(timers.at(-1)[1], 2000);
  timers.at(-1)[0]();                                // retry: a second socket, which also fails
  made[1].onclose();
  assert.equal(timers.at(-1)[1], 4000, 'the wait doubles');
});

test('createPetBridge is off in automated browsers', () => {
  const { made, Fake } = fakeSockets();
  createPetBridge(() => ({}), { WebSocketImpl: Fake, enabled: false });
  assert.equal(made.length, 0);
});

test('petWanted: only after ?ellie, remembered, ?ellie=off forgets, storage errors are fine', () => {
  const store = new Map();
  const storage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v), removeItem: (k) => store.delete(k) };
  assert.equal(petWanted({ search: '' }, storage), false);
  assert.equal(petWanted({ search: '?ellie=on' }, storage), true);
  assert.equal(petWanted({ search: '' }, storage), true);
  assert.equal(petWanted({ search: '?ellie=off' }, storage), false);
  assert.equal(petWanted({ search: '' }, storage), false);
  assert.equal(petWanted({ search: '?ellie' }, null), true);
  const broken = { getItem() { throw new Error('blocked'); }, setItem() { throw new Error('blocked'); }, removeItem() {} };
  assert.equal(petWanted({ search: '' }, broken), false);
  assert.equal(petWanted({ search: '?ellie' }, broken), true);
});
