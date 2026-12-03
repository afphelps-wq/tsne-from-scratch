// End-to-end tests of the 3D pictures: the View choice (2D / 3D) on every
// tab, the 3D renderer (rotate, zoom, hover), and 3D on the Compare tab.
//
//   npm run e2e
//
// The page is opened with ?test, which installs a small hook
// (installTestHook in src/main.js): a 3D picture has no other way to say
// where a cell is drawn or how its camera is turned. Without ?test the hook
// does not exist. As in e2e/upload.spec.js, TensorFlow.js is answered from
// node_modules and the web fonts with an empty stylesheet, so nothing is
// fetched from the internet.

import { test, expect } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const TF_CDN = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.fesm.min.js';
const TF_LOCAL = join(ROOT, 'node_modules/@tensorflow/tfjs/dist/tf.fesm.min.js');
const NUMERIC_CSV = join(ROOT, 'test/fixtures/tiny_numeric.csv');
const META = JSON.parse(readFileSync(join(ROOT, 'data/meta.json'), 'utf8'));   // the built-in cells' labels
const RUN_TIMEOUT = 6 * 60 * 1000;

let consoleErrors = [];

test.beforeEach(async ({ context, page }) => {
  consoleErrors = [];
  page.on('console', (message) => { if (message.type() === 'error') consoleErrors.push(message.text()); });
  page.on('pageerror', (error) => consoleErrors.push(error.message));
  await context.route('https://cdn.jsdelivr.net/**', (route) => {
    if (route.request().url() !== TF_CDN) return route.abort();
    return route.fulfill({ path: TF_LOCAL, contentType: 'text/javascript', headers: { 'access-control-allow-origin': '*' } });
  });
  await context.route(/^https:\/\/fonts\.(googleapis|gstatic)\.com\//, (route) => route.fulfill({ status: 200, contentType: 'text/css', body: '' }));
});

test.afterEach(() => {
  expect(consoleErrors.filter((text) => !/favicon|Failed to load resource/.test(text))).toEqual([]);
});

/**********************************************
 *                  Helpers                   *
 **********************************************/

const status = (page) => page.locator('.status-text');
const readout = (page, label) => page.locator('.readout', { has: page.locator('dt', { hasText: new RegExp(`^${label}$`) }) }).locator('dd');
const hook = (page, name, ...args) => page.evaluate(([name, args]) => window.__cellscapeTest[name](...args), [name, args]);
const canvas = (page) => page.locator('.plot-canvas');

// Open a tab and wait for its run to end.
async function runTab(page, name) {
  await page.getByRole('tab', { name, exact: true }).click();
  await expect(status(page)).toHaveText(/^(Done|Stopped by an error)$/, { timeout: RUN_TIMEOUT });
  await expect(status(page)).toHaveText('Done');
}

// Choose 2D or 3D on the tab on screen, and wait until that run has ended.
async function view(page, label) {
  await page.locator('.choice-list').getByText(label, { exact: true }).click();
  await expect(page.locator('.choice-list').getByRole('radio', { name: label })).toBeChecked();
  await expect.poll(() => hook(page, 'plotDims'), { timeout: 30000 }).toBe(label === '3D' ? 3 : 2);
  await expect(status(page)).toHaveText('Done', { timeout: RUN_TIMEOUT });
}

// Drag across a canvas from its center by (dx, dy) pixels.
async function drag(page, locator, dx, dy = 0) {
  const box = await locator.boundingBox();
  const x = box.x + box.width / 2, y = box.y + box.height / 2;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + dx, y + dy, { steps: 10 });
  await page.mouse.up();
  await page.mouse.move(1, 1);                       // off the canvas: no hover highlight in the next picture
}

// Fewer epochs for scvis, so that its 3D run is quick: its first slider to its minimum.
async function quickScvis(page) {
  await page.locator('#slider-scvis-epochs').evaluate((input) => {
    input.value = input.min;
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });
}

/**********************************************
 *                   Tests                    *
 **********************************************/

test('1. t-SNE in 3D runs to Done with its scores; dragging turns the picture, double-click fits it again', async ({ page }) => {
  await page.goto('./?test#t-sne');
  await expect(page.locator('.choice-list').getByText('3D', { exact: true })).toBeVisible();
  await view(page, '3D');                            // at once: the 2D run that started is replaced
  await expect(readout(page, 'Iteration')).toHaveText('1000 / 1000');
  await expect(readout(page, 'Trustworthiness')).toHaveText(/^0\.\d{3} \(k = 10\)$/);
  await expect(canvas(page)).toHaveAttribute('aria-label', /^Animated 3D t-SNE plot of the cells, colored by cell type\. Drag or use the arrow keys to rotate it/);
  await expect(page.locator('.plot-hint-3d')).toBeVisible();

  const fitted = await canvas(page).screenshot();
  const yaw = (await hook(page, 'plotView')).yaw;
  await drag(page, canvas(page), 120, 40);
  expect((await hook(page, 'plotView')).yaw).not.toBe(yaw);
  expect(Buffer.compare(await canvas(page).screenshot(), fitted), 'the picture turned').not.toBe(0);

  // Zoom in, then double-click: fitted again (and following the data).
  const box = await canvas(page).boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.wheel(0, -800);
  await expect.poll(async () => (await hook(page, 'plotView')).autoFit).toBe(false);
  const zoomed = (await hook(page, 'plotView')).distance;
  await page.mouse.dblclick(box.x + box.width / 2, box.y + box.height / 2);
  await expect.poll(async () => (await hook(page, 'plotView')).autoFit).toBe(true);
  expect((await hook(page, 'plotView')).distance).toBeGreaterThan(zoomed);
});

test('2. hover in 3D names the cell drawn under the mouse', async ({ page }) => {
  await page.goto('./?test#t-sne');
  await expect(page.locator('.choice-list').getByText('3D', { exact: true })).toBeVisible();
  await view(page, '3D');
  // The cell nearest the camera: nothing can be drawn in front of it.
  const index = await hook(page, 'frontmostPoint');
  expect(index).not.toBeNull();
  const at = await hook(page, 'plotPoint', index);
  await page.mouse.move(at.x, at.y);
  await expect(page.locator('.tooltip')).toBeVisible();
  await expect(page.locator('.tooltip')).toHaveText(META.labelNames[META.labels[index]]);
  await page.mouse.move(1, 1);
  await expect(page.locator('.tooltip')).toBeHidden();
});

test('3. switching 2D -> 3D -> 2D restarts the run each time and gives each mode its own view back', async ({ page }) => {
  test.setTimeout(15 * 60 * 1000);                   // four full t-SNE runs on 2,638 cells
  await page.goto('./?test#t-sne');
  await expect(status(page)).toHaveText('Done', { timeout: RUN_TIMEOUT });
  const twoD = await readout(page, 'Trustworthiness').textContent();

  // 3D: a new run, from iteration 0.
  await page.locator('.choice-list').getByText('3D', { exact: true }).click();
  await expect(readout(page, 'Trustworthiness')).toHaveText('–');
  await expect(status(page)).toHaveText('Done', { timeout: RUN_TIMEOUT });
  expect(await hook(page, 'plotDims')).toBe(3);
  await drag(page, canvas(page), 150);
  const turned = (await hook(page, 'plotView')).yaw;

  // 2D: another run, and the 2D picture's own (fitted) view.
  await view(page, '2D');
  await expect(readout(page, 'Trustworthiness')).toHaveText(twoD);   // the same seed: the same 2D run
  expect((await hook(page, 'plotView')).yaw).toBeUndefined();        // a 2D view has no yaw
  await expect(page.locator('.plot-hint-2d')).toBeVisible();
  await expect(canvas(page)).not.toHaveAttribute('tabindex');

  // 3D again: the angle it was turned to.
  await view(page, '3D');
  expect((await hook(page, 'plotView')).yaw).toBeCloseTo(turned, 6);
});

test('4. UMAP, scvis and ZIFA each run to Done in 3D', async ({ page }) => {
  test.setTimeout(15 * 60 * 1000);                   // six runs, two of them scvis
  await page.goto('./?test#compare');
  await expect(page.locator('.dataset-name')).toHaveText('Dataset: PBMC3k (2,638 cells, built-in)');
  for (const name of ['UMAP', 'scvis', 'ZIFA']) {
    await runTab(page, name);
    if (name === 'scvis') await quickScvis(page);
    await view(page, '3D');
    await expect(readout(page, 'Trustworthiness')).toHaveText(/^0\.\d{3} \(k = 10\)$/);
    await expect(canvas(page)).toHaveAttribute('aria-label', new RegExp(`^Animated 3D ${name} plot`));
  }
});

test('5. Compare: two 3D panels with linked cameras turn together; unlinked, they do not', async ({ page }) => {
  await page.goto('./?test#umap');
  await expect(status(page)).toHaveText('Done', { timeout: RUN_TIMEOUT });
  await view(page, '3D');
  await runTab(page, 'ZIFA');
  await view(page, '3D');
  await page.getByRole('tab', { name: 'Compare' }).click();
  const panel = (id) => page.locator(`.compare-panel[aria-labelledby="compare-title-${id}"] canvas`);
  await expect(panel('umap')).toBeVisible();
  await expect(page.locator('.metrics-body tr', { hasText: 'UMAP' }).locator('td').nth(3)).toHaveText('3D');
  await expect(page.getByRole('checkbox', { name: 'Link 3D cameras' })).toBeChecked();

  const zifaBefore = (await hook(page, 'compareView', 'zifa')).yaw;
  await drag(page, panel('umap'), 120);
  const umapYaw = (await hook(page, 'compareView', 'umap')).yaw;
  expect(umapYaw).not.toBeCloseTo(zifaBefore, 3);
  expect((await hook(page, 'compareView', 'zifa')).yaw).toBeCloseTo(umapYaw, 9);

  await page.getByRole('checkbox', { name: 'Link 3D cameras' }).uncheck();
  await drag(page, panel('umap'), -200);
  expect((await hook(page, 'compareView', 'umap')).yaw).not.toBeCloseTo(umapYaw, 3);
  expect((await hook(page, 'compareView', 'zifa')).yaw).toBeCloseTo(umapYaw, 9);   // stayed where it was
});

test('6. an uploaded CSV runs in 3D', async ({ page }) => {
  await page.goto('./?test#compare');
  await page.getByRole('button', { name: 'Use your own data' }).click();
  const dialog = page.getByRole('dialog', { name: 'Use your own data' });
  await dialog.locator('.file-input').setInputFiles(NUMERIC_CSV);
  await dialog.getByRole('button', { name: 'Load dataset' }).click();
  await expect(dialog).toBeHidden({ timeout: RUN_TIMEOUT });
  await runTab(page, 't-SNE');
  await view(page, '3D');
  await expect(readout(page, 'Trustworthiness')).toHaveText(/^0\.\d{3} \(k = 10\)$/);
  await expect(page.locator('.dataset-name')).toContainText('your data');
});

test.describe('on a phone', () => {
  test.use({ viewport: { width: 375, height: 812 }, hasTouch: true });

  test('7. at 375 px nothing scrolls sideways, and a finger drag turns the 3D picture', async ({ page, context }) => {
    await page.goto('./?test#umap');
    await expect(status(page)).toHaveText('Done', { timeout: RUN_TIMEOUT });
    await view(page, '3D');
    const sideways = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(sideways).toBeLessThanOrEqual(0);
    await canvas(page).scrollIntoViewIfNeeded();
    const yaw = (await hook(page, 'plotView')).yaw;
    const box = await canvas(page).boundingBox();
    // Playwright's touchscreen only taps; a drag goes through the DevTools protocol.
    const cdp = await context.newCDPSession(page);
    const touch = (type, x, y) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x, y }] });
    await touch('touchStart', box.x + box.width / 2, box.y + box.height / 2);
    for (let i = 1; i <= 10; i++) await touch('touchMove', box.x + box.width / 2 + i * 8, box.y + box.height / 2);
    await touch('touchEnd');
    await expect.poll(async () => (await hook(page, 'plotView')).yaw).not.toBe(yaw);
  });
});

test.describe('with reduced motion', () => {
  test.use({ reducedMotion: 'reduce' });

  test('8. prefers-reduced-motion: Auto-rotate cannot be turned on, and the picture stays still', async ({ page }) => {
    await page.goto('./?test#umap');
    await expect(status(page)).toHaveText('Done', { timeout: RUN_TIMEOUT });
    await view(page, '3D');
    const box = page.locator('.auto-rotate-input');
    await expect(box).toBeVisible();
    await expect(box).toBeDisabled();
    await expect(box).not.toBeChecked();
    const yaw = (await hook(page, 'plotView')).yaw;
    await page.waitForTimeout(1500);
    expect((await hook(page, 'plotView')).yaw).toBe(yaw);
  });
});
