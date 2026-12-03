// The bridge for real: a WebSocket server on 127.0.0.1, a client with an
// allowed origin and one without. Needs the pet's npm packages (ws), so it
// is skipped where they are not installed (the repository root's CI).

import { test } from 'node:test';
import assert from 'node:assert/strict';

let ws = null;
try { ws = await import('ws'); } catch { /* not installed here */ }

test('the bridge accepts the visualizer and refuses other pages', { skip: !ws && 'pet dependencies not installed (cd pet && npm install)' }, async () => {
  const { startBridge } = await import('../lib/bridge.js');
  const port = 47000 + Math.floor(Math.random() * 900);
  const received = [];
  const quiet = { warn() {} };
  const bridge = startBridge({ port, allowedOrigins: ['https://afphelps-wq.github.io'], onStats: (s, r) => received.push([s, r]), log: quiet });
  try {
    await new Promise((r) => setTimeout(r, 50));

    const good = new ws.WebSocket(`ws://127.0.0.1:${port}`, { origin: 'https://afphelps-wq.github.io' });
    const hello = await new Promise((resolve, reject) => { good.on('message', (m) => resolve(JSON.parse(m.toString()))); good.on('error', reject); });
    assert.equal(hello.type, 'hello');
    good.send(JSON.stringify({ type: 'stats', reason: 'done', snapshot: { dataset: { name: 'x' } } }));
    good.send('not json');
    await new Promise((r) => setTimeout(r, 50));
    assert.deepEqual(received, [[{ dataset: { name: 'x' } }, 'done']]);
    good.close();

    const bad = new ws.WebSocket(`ws://127.0.0.1:${port}`, { origin: 'https://evil.example' });
    const outcome = await new Promise((resolve) => { bad.on('open', () => resolve('open')); bad.on('error', () => resolve('refused')); });
    assert.equal(outcome, 'refused');
  } finally {
    bridge.close();
  }
});

test('the bridge sends settings on connect, takes only known switches of the right type, and wakes', { skip: !ws && 'pet dependencies not installed (cd pet && npm install)' }, async () => {
  const { startBridge } = await import('../lib/bridge.js');
  const port = 47000 + Math.floor(Math.random() * 900);
  const sets = [];
  let woken = 0;
  const bridge = startBridge({
    port, allowedOrigins: ['https://afphelps-wq.github.io'], onStats() {}, log: { warn() {} },
    onWake: () => { woken += 1; },
    onSet: (k, v) => sets.push([k, v]),
    getSettings: () => ({ seeDownloads: true, downloads: { access: 'ok', total: 3 } }),
  });
  try {
    await new Promise((r) => setTimeout(r, 50));
    const page = new ws.WebSocket(`ws://127.0.0.1:${port}`, { origin: 'https://afphelps-wq.github.io' });
    const got = [];
    page.on('message', (m) => got.push(JSON.parse(m.toString())));
    await new Promise((resolve, reject) => { page.on('open', resolve); page.on('error', reject); });
    await new Promise((r) => setTimeout(r, 50));
    assert.deepEqual(got.map((m) => m.type), ['hello', 'settings']);
    assert.equal(got[1].settings.downloads.total, 3);

    page.send(JSON.stringify({ type: 'set', key: 'seeDownloads', value: false }));
    page.send(JSON.stringify({ type: 'set', key: 'seeDownloads', value: 'yes' }));   // wrong type
    page.send(JSON.stringify({ type: 'set', key: 'apiKey', value: 'sk-ant-x' }));    // not settable
    page.send(JSON.stringify({ type: 'wake' }));
    await new Promise((r) => setTimeout(r, 50));
    assert.deepEqual(sets, [['seeDownloads', false]]);
    assert.equal(woken, 1);

    bridge.send({ type: 'settings', settings: { seeDownloads: false, downloads: null } });
    await new Promise((r) => setTimeout(r, 50));
    assert.equal(got.at(-1).settings.seeDownloads, false);
    page.close();
  } finally {
    bridge.close();
  }
});
