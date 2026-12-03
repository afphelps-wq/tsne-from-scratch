// Ellie and the Downloads folder: the listing she gets in chat (lib/downloads.js,
// lib/prompts.js) and the saved switch (lib/config.js).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { listDownloads } from '../lib/downloads.js';
import { describeDownloads } from '../lib/prompts.js';
import { saveConfigValue, loadConfig, DEFAULTS } from '../lib/config.js';

test('listDownloads: newest first, folders marked, hidden files left out, limit kept', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ellie-dl-'));
  try {
    fs.writeFileSync(path.join(dir, 'old.csv'), 'a,b\n');
    fs.writeFileSync(path.join(dir, 'new.h5ad'), 'x'.repeat(2048));
    fs.writeFileSync(path.join(dir, '.DS_Store'), '');
    fs.mkdirSync(path.join(dir, 'filtered_feature_bc_matrix'));
    const t = Date.now() / 1000;
    fs.utimesSync(path.join(dir, 'old.csv'), t - 86400 * 3, t - 86400 * 3);
    fs.utimesSync(path.join(dir, 'filtered_feature_bc_matrix'), t - 3600, t - 3600);
    fs.utimesSync(path.join(dir, 'new.h5ad'), t, t);

    const all = listDownloads(dir);
    assert.equal(all.access, 'ok');
    assert.equal(all.total, 3);
    assert.deepEqual(all.files.map((f) => f.name), ['new.h5ad', 'filtered_feature_bc_matrix/', 'old.csv']);
    assert.equal(all.files[0].size, 2048);
    assert.equal(all.files[1].size, null);
    assert.equal(listDownloads(dir, { limit: 1 }).files.length, 1);
    assert.equal(listDownloads(dir, { limit: 1 }).total, 3);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('listDownloads: missing folder, and a folder macOS keeps her out of', () => {
  assert.deepEqual(listDownloads('/nope/not/here'), { access: 'missing' });
  const denied = { readdirSync: () => { const e = new Error('EPERM'); e.code = 'EPERM'; throw e; } };
  assert.deepEqual(listDownloads('/Users/me/Downloads', { fsImpl: denied }), { access: 'denied' });
});

test('describeDownloads: what the chat is told in each case', () => {
  const now = 10 * 86400000;
  assert.match(describeDownloads(null), /switched off.*Ellie button/);
  assert.match(describeDownloads({ access: 'denied' }), /Files and Folders > Electron > Downloads/);
  assert.match(describeDownloads({ access: 'ok', total: 0, files: [] }), /empty/);
  const text = describeDownloads({ access: 'ok', total: 5, files: [
    { name: 'pbmc.csv', size: 3.5 * 1024 * 1024, modified: now - 5 * 60000 },
    { name: 'run/', size: null, modified: now - 3 * 86400000 },
  ] }, now);
  assert.match(text, /5 items, newest 2 shown/);
  assert.match(text, /- pbmc\.csv \(3\.5 MB\), 5 min ago/);
  assert.match(text, /- run\/, 3 days ago/);
  assert.match(text, /cannot open files/);
});

test('saveConfigValue changes one key and keeps the rest; loadConfig reads it back', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ellie-cfg-'));
  const file = path.join(dir, 'pet-config.json');
  try {
    fs.writeFileSync(file, JSON.stringify({ walkSpeed: 50 }));
    saveConfigValue(file, 'seeDownloads', false);
    const c = loadConfig(file);
    assert.equal(c.seeDownloads, false);
    assert.equal(c.walkSpeed, 50);
    assert.equal(DEFAULTS.seeDownloads, true);
    fs.writeFileSync(file, 'not json');
    saveConfigValue(file, 'seeDownloads', true);
    assert.deepEqual(JSON.parse(fs.readFileSync(file, 'utf8')), { seeDownloads: true });
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
