// src/petBridge.js: the snapshot the page sends Ellie (pet/), and the
// connection that stays quiet when the pet is not running.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { summarize, createPetBridge, petWanted, wakeEllie, downloadsText, PET_LAUNCH_URL, PET_FLAG } from '../src/petBridge.js';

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

function memoryStorage() {
  const m = new Map();
  return { m, getItem: (k) => (m.has(k) ? m.get(k) : null), setItem: (k, v) => m.set(k, String(v)), removeItem: (k) => m.delete(k) };
}

test('createPetBridge: enable() starts an off bridge, wake() goes only to an open socket, retryNow() skips the wait', () => {
  const { made, Fake } = fakeSockets();
  const timers = [];
  const cleared = [];
  const bridge = createPetBridge(() => ({}), {
    WebSocketImpl: Fake, enabled: false,
    setTimer: (fn, ms) => { timers.push([fn, ms]); return timers.length; },
    clearTimer: (id) => cleared.push(id),
  });
  assert.equal(made.length, 0);
  assert.equal(bridge.wake(), false, 'nothing to wake while closed');
  bridge.enable();
  bridge.enable();                                   // twice is fine
  assert.equal(made.length, 1);
  bridge.retryNow();
  assert.equal(made.length, 1, 'no second socket while one is pending');
  made[0].onclose();                                 // Ellie not up yet: a retry is scheduled
  assert.equal(timers.length, 1);
  bridge.retryNow();                                 // ...but we know she is starting
  assert.deepEqual(cleared, [1]);
  assert.equal(made.length, 2);
  made[1].onopen();
  assert.equal(bridge.wake(), true);
  assert.deepEqual(made[1].sent.at(-1), { type: 'wake' });
});

test('wakeEllie: an Ellie already connected is woken, and the browser remembers', async () => {
  const storage = memoryStorage();
  const calls = [];
  const bridge = { enable: () => calls.push('enable'), isOpen: () => true, wake: () => calls.push('wake'), retryNow: () => {} };
  const opened = [];
  assert.equal(await wakeEllie({ bridge, storage, openUrl: (u) => opened.push(u) }), 'woken');
  assert.deepEqual(calls, ['enable', 'wake']);
  assert.deepEqual(opened, [], 'no app link when she is already here');
  assert.equal(storage.getItem(PET_FLAG), '1');
});

test('wakeEllie: opens ellie://wake, then reports launched when she connects, or missing after the wait', async () => {
  const run = (connectsAfter) => {
    let polls = 0;
    const opened = [];
    let retries = 0;
    let disabled = false;
    const bridge = { enable() {}, disable: () => { disabled = true; }, isOn: () => false, isOpen: () => connectsAfter !== null && polls > connectsAfter, wake() {}, retryNow: () => { retries += 1; } };
    const outcome = wakeEllie({
      bridge, storage: null, openUrl: (u) => opened.push(u),
      setTimer: (fn) => { polls += 1; queueMicrotask(fn); },
      waitMs: 6000, pollMs: 500,
    });
    return outcome.then((o) => ({ o, opened, retries, disabled }));
  };
  const launched = await run(3);
  assert.equal(launched.o, 'launched');
  assert.deepEqual(launched.opened, [PET_LAUNCH_URL]);
  const missing = await run(null);
  assert.equal(missing.o, 'missing');
  assert.equal(missing.disabled, true, 'a browser that never met her stops trying');
  assert.equal(missing.retries, 2, 'a fresh try every 2 s while waiting (2 s, 4 s)');
});

test('wakeEllie: a throwing openUrl or blocked storage still ends in an answer', async () => {
  const bridge = { enable() {}, isOpen: () => false, wake() {}, retryNow() {} };
  const storage = { setItem() { throw new Error('blocked'); } };
  const o = await wakeEllie({ bridge, storage, openUrl: () => { throw new Error('no handler'); }, setTimer: (fn) => queueMicrotask(fn), waitMs: 1000, pollMs: 500 });
  assert.equal(o, 'missing');
});

test('wakeEllie: missing forgets a new browser, but keeps one that already had Ellie', async () => {
  const fresh = memoryStorage();
  const bridge = { enable() {}, disable() {}, isOn: () => false, isOpen: () => false, wake() {}, retryNow() {} };
  const fast = { setTimer: (fn) => queueMicrotask(fn), waitMs: 1000, pollMs: 500, openUrl() {} };
  assert.equal(await wakeEllie({ bridge, storage: fresh, ...fast }), 'missing');
  assert.equal(fresh.getItem(PET_FLAG), null);
  const known = memoryStorage();
  known.setItem(PET_FLAG, '1');
  assert.equal(await wakeEllie({ bridge, storage: known, ...fast }), 'missing');
  assert.equal(known.getItem(PET_FLAG), '1', 'Ellie may just be off today');
});

test('createPetBridge: disable() stops the retries', () => {
  const { made, Fake } = fakeSockets();
  const timers = [];
  const cleared = [];
  const bridge = createPetBridge(() => ({}), { WebSocketImpl: Fake, enabled: true, setTimer: (fn, ms) => { timers.push(fn); return timers.length; }, clearTimer: (id) => cleared.push(id) });
  made[0].onclose();
  bridge.disable();
  assert.deepEqual(cleared, [1]);
  timers[0]();                                       // a timer that fired anyway
  assert.equal(made.length, 1);
  assert.equal(bridge.isOn(), false);
});

test('createPetBridge: settings from Ellie reach onSettings, set() sends a switch, onClose when she goes', () => {
  const { made, Fake } = fakeSockets();
  const got = [];
  let closed = 0;
  const bridge = createPetBridge(() => ({}), { WebSocketImpl: Fake, enabled: true, setTimer: () => 0, onSettings: (s) => got.push(s), onClose: () => { closed += 1; } });
  assert.equal(bridge.set('seeDownloads', true), false, 'not open yet');
  made[0].onopen();
  made[0].onmessage({ data: JSON.stringify({ type: 'hello' }) });
  made[0].onmessage({ data: 'garbage' });
  made[0].onmessage({ data: JSON.stringify({ type: 'settings', settings: { seeDownloads: true } }) });
  assert.deepEqual(got, [{ seeDownloads: true }]);
  assert.equal(bridge.set('seeDownloads', false), true);
  assert.deepEqual(made[0].sent.at(-1), { type: 'set', key: 'seeDownloads', value: false });
  made[0].onclose();
  assert.equal(closed, 1);
});

test('downloadsText: off, on with a count, and macOS saying no', () => {
  assert.match(downloadsText(null), /^Off/);
  assert.match(downloadsText({ seeDownloads: false }), /^Off/);
  assert.equal(downloadsText({ seeDownloads: true, downloads: { access: 'ok', total: 1234 } }), "On. She can see 1,234 items: names, sizes and dates, never what's inside.");
  assert.match(downloadsText({ seeDownloads: true, downloads: { access: 'ok', total: 1 } }), /1 item:/);
  assert.match(downloadsText({ seeDownloads: true, downloads: { access: 'denied' } }), /Files and Folders › Electron › Downloads/);
});
