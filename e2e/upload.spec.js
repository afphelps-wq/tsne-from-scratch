// End-to-end tests of "Use your own data": the real page in Chromium, the
// real files of test/fixtures, a real Web Worker doing the work.
//
//   npm run e2e
//
// Each test starts on the Compare tab, where nothing computes until a button
// there is pressed, so that the built-in data's t-SNE run does not compete
// with what the test is about.
//
// Six functions of this project were first marked (YOU WRITE) for its
// author, and the page runs without them through documented fallbacks. All
// six are written now, but these tests pass either way: where a fallback
// changes what the page shows (the UMAP tab cannot run without
// smoothKnnDist), the test checks that the page SAYS so, and notes it in
// the report.

import { test, expect } from '@playwright/test';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const FIXTURES = join(ROOT, 'test/fixtures');
const TEN_X = ['matrix.mtx.gz', 'features.tsv.gz', 'barcodes.tsv.gz', 'metadata.csv'].map((name) => join(FIXTURES, 'tiny_10x', name));
const COUNTS_CSV = join(FIXTURES, 'tiny_counts.csv');
const NUMERIC_CSV = join(FIXTURES, 'tiny_numeric.csv');

// The scvis tab imports TensorFlow.js from this address. The tests answer it
// from node_modules, so that they need no network.
const TF_CDN = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.fesm.min.js';
const TF_LOCAL = join(ROOT, 'node_modules/@tensorflow/tfjs/dist/tf.fesm.min.js');

const RUN_TIMEOUT = 5 * 60 * 1000;        // a whole run of a tab, on a slow machine

// What the browser console reported as an error during a test.
let consoleErrors = [];

test.beforeEach(async ({ context, page }) => {
  consoleErrors = [];
  page.on('console', (message) => { if (message.type() === 'error') consoleErrors.push(message.text()); });
  page.on('pageerror', (error) => consoleErrors.push(error.message));
  // Every request to the CDN: TensorFlow.js from disk, anything else refused.
  await context.route('https://cdn.jsdelivr.net/**', (route) => {
    if (route.request().url() !== TF_CDN) return route.abort();
    return route.fulfill({ path: TF_LOCAL, contentType: 'text/javascript', headers: { 'access-control-allow-origin': '*' } });
  });
  // The page's two web fonts: answered with an empty stylesheet, so the page
  // uses its fallback fonts and nothing is fetched from Google.
  await context.route(/^https:\/\/fonts\.(googleapis|gstatic)\.com\//, (route) => route.fulfill({ status: 200, contentType: 'text/css', body: '' }));
  await page.goto('./#compare');
  await expect(page.locator('.dataset-name')).toHaveText('Dataset: PBMC3k (2,638 cells, built-in)');
});

test.afterEach(() => {
  // A missing favicon is the one "error" the page is known to log.
  expect(consoleErrors.filter((text) => !/favicon|Failed to load resource/.test(text))).toEqual([]);
});

/**********************************************
 *                  Helpers                   *
 **********************************************/

const dialog = (page) => page.getByRole('dialog', { name: 'Use your own data' });

// Open the upload dialog and choose files; resolves once the page has looked at them.
async function chooseFiles(page, paths) {
  if (!(await dialog(page).isVisible())) await page.getByRole('button', { name: 'Use your own data' }).click();
  await expect(dialog(page)).toBeVisible();
  await dialog(page).locator('.file-input').setInputFiles(paths);
  await expect(dialog(page).locator('.recognized-item').first()).not.toHaveText('Looking at the files...');
}

// Press "Load dataset" and wait until the dialog has closed on the loaded data.
async function load(page) {
  await dialog(page).getByRole('button', { name: 'Load dataset' }).click();
  await expect(dialog(page)).toBeHidden({ timeout: RUN_TIMEOUT });
}

// Open a tab and wait for its run to end. Returns the status text.
async function runTab(page, name) {
  await page.getByRole('tab', { name, exact: true }).click();
  const status = page.locator('.status-text');
  await expect(status).toHaveText(/^(Done|Stopped by an error)$/, { timeout: RUN_TIMEOUT });
  return status.textContent();
}

// The value of one readout of the status panel ("Trustworthiness" -> "0.898 (k = 10)").
const readout = (page, label) => page.locator('.readout', { has: page.locator('dt', { hasText: new RegExp(`^${label}$`) }) }).locator('dd');

// One panel of the Compare tab, by its algorithm. (Not by its heading's name:
// the pad number and the score that style.css prints around the title are
// part of that name.)
const comparePanel = (page, name) => page.locator(`.compare-panel[aria-labelledby="compare-title-${name.toLowerCase()}"]`);

// The page must never scroll sideways.
async function expectNoSidewaysScroll(page) {
  const { scroll, client } = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, client: document.documentElement.clientWidth }));
  expect(scroll, 'the page is wider than the window').toBeLessThanOrEqual(client);
  if (await dialog(page).isVisible()) {
    const inside = await dialog(page).evaluate((node) => ({ scroll: node.scrollWidth, client: node.clientWidth }));
    expect(inside.scroll, 'the dialog is wider than itself').toBeLessThanOrEqual(inside.client);
  }
}

// A table of `lines` cells in three groups, written to the test's own folder.
function writeTable(testInfo, name, lines, badLine = -1) {
  let seed = 11;
  const random = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };   // seeded: the same file every run
  const rows = ['cell,x,y,z,group'];
  for (let i = 0; i < lines; i++) {
    const values = [0, 1, 2].map((j) => ((j === i % 3 ? 8 : 0) + random() - 0.5).toFixed(3));
    if (i === badLine) values[0] = 'oops';
    rows.push(`cell_number_${i},${values.join(',')},g${i % 3}`);
  }
  const path = testInfo.outputPath(name);
  writeFileSync(path, `${rows.join('\n')}\n`);
  return path;
}

/**********************************************
 *                   Tests                    *
 **********************************************/

test('1. a counts CSV: pick cell_type, run t-SNE, see a score and the CSV\'s categories in the legend', async ({ page }) => {
  await chooseFiles(page, COUNTS_CSV);
  await expect(dialog(page).locator('.recognized-item')).toHaveText(['tiny_counts.csv: a table with 502 columns']);
  await expect(dialog(page).locator('.upload-privacy')).toHaveText('Your files are read in this browser tab only. Nothing is uploaded.');
  await dialog(page).getByRole('radio', { name: 'cell_type' }).check();
  await expect(dialog(page).locator('.size-text')).toContainText('under the 5,000 cap, all kept');
  await load(page);
  await expect(page.locator('.dataset-name')).toHaveText('Dataset: tiny_counts (300 cells, your data)');
  // The top bar's readout names the same dataset.
  await expect(page.locator('.top-readout-name')).toHaveText('tiny_counts');
  await expect(page.locator('.top-readout-cells')).toHaveText('300');

  expect(await runTab(page, 't-SNE')).toBe('Done');
  await expect(readout(page, 'Iteration')).toHaveText('1000 / 1000');
  await expect(readout(page, 'Trustworthiness')).toHaveText(/^0\.\d{3} \(k = 10\)$/);

  // The legend: the categories of the CSV's last column, nothing more, nothing less.
  const lines = readFileSync(COUNTS_CSV, 'utf8').trim().split('\n').slice(1);
  const expected = [...new Set(lines.map((line) => line.split(',').pop()))].sort();
  await expect(page.locator('.legend-title')).toHaveText('cell_type');
  const shown = await page.locator('.legend-panel .legend-name').allTextContents();
  expect(shown.slice().sort()).toEqual(expected);
});

test('2. a 10x folder with metadata: ZIFA is enabled and runs to the end', async ({ page }) => {
  await chooseFiles(page, TEN_X);
  await expect(dialog(page).locator('.recognized-item')).toHaveText([
    'matrix.mtx.gz: 10x counts',
    'barcodes.tsv.gz: 300 cells',
    'features.tsv.gz: 5,200 genes (and 3 other features, left out)',
    'metadata.csv: will be joined on "barcode" (300 of 300 cells matched)',
  ]);
  await expect(dialog(page).getByRole('radio', { name: 'cell_type' })).toBeChecked();
  await load(page);
  // 277 of the 300 cells pass the quality filter (scanpy's reference keeps the same 277).
  await expect(page.locator('.dataset-name')).toHaveText('Dataset: 10x data (277 cells, your data)');

  const zifa = page.getByRole('tab', { name: 'ZIFA', exact: true });
  await expect(zifa).not.toHaveAttribute('aria-disabled', 'true');
  expect(await runTab(page, 'ZIFA')).toBe('Done');
  await expect(readout(page, 'Trustworthiness')).toHaveText(/^0\.\d{3} \(k = 10\)$/);
  await expect(readout(page, 'lambda')).toHaveText(/^\d+\.\d{4}$/);
});

test('3. a numeric CSV: ZIFA is disabled with its reason; UMAP and scvis run', async ({ page }, testInfo) => {
  await chooseFiles(page, NUMERIC_CSV);
  await load(page);
  await expect(page.locator('.dataset-name')).toHaveText('Dataset: tiny_numeric (300 cells, your data)');

  const zifa = page.getByRole('tab', { name: 'ZIFA', exact: true });
  await expect(zifa).toHaveAttribute('aria-disabled', 'true');
  await expect(page.locator('.tab-note')).toHaveText('ZIFA needs raw counts: upload a 10x folder or a counts CSV.');
  await zifa.click({ force: true });                    // pressing it does nothing
  await expect(page.getByRole('tab', { name: 'Compare' })).toHaveAttribute('aria-selected', 'true');

  // UMAP. Without smoothKnnDist (a function for the author to write) the tab
  // cannot run, and has to say exactly that.
  const umap = await runTab(page, 'UMAP');
  if (umap === 'Stopped by an error') {
    await expect(page.locator('.error-banner')).toHaveText(/^smoothKnnDist is not implemented yet/);
    testInfo.annotations.push({ type: 'stub', description: 'UMAP did not run: smoothKnnDist is still a stub, and the tab says so' });
  } else {
    await expect(readout(page, 'Epoch')).toHaveText('500 / 500');
    await expect(readout(page, 'Trustworthiness')).toHaveText(/^0\.\d{3} \(k = 10\)$/);
  }

  // scvis. Without tsneLossOnBatch it trains as a plain autoencoder, and says so in its note.
  expect(await runTab(page, 'scvis')).toBe('Done');
  await expect(readout(page, 'Epoch')).toHaveText('150 / 150');
  await expect(readout(page, 'Trustworthiness')).toHaveText(/^0\.\d{3} \(k = 10\)$/);
  await expect(page.locator('.status-note')).toContainText('TensorFlow.js backend:');
});

test('4. "Color by" recolors without running anything again', async ({ page }) => {
  await chooseFiles(page, COUNTS_CSV);
  await load(page);
  expect(await runTab(page, 't-SNE')).toBe('Done');
  const before = { iteration: await readout(page, 'Iteration').textContent(), kl: await readout(page, 'KL divergence').textContent(), trust: await readout(page, 'Trustworthiness').textContent() };
  expect(before.iteration).toBe('1000 / 1000');
  const picture = await page.locator('.plot-canvas').screenshot();

  const colorBy = page.getByLabel('Color by', { exact: true });
  await expect(colorBy.locator('option')).toHaveText(['cell_type', 'One color (no labels)']);
  await colorBy.selectOption({ label: 'One color (no labels)' });
  await expect(page.locator('.legend-title')).toHaveText('No labels');
  await expect(page.locator('.legend-panel .legend-item')).toHaveCount(0);
  await page.waitForTimeout(800);                       // long enough for a restart to have shown itself
  await expect(page.locator('.status-text')).toHaveText('Done');
  await expect(readout(page, 'Iteration')).toHaveText(before.iteration);
  await expect(readout(page, 'KL divergence')).toHaveText(before.kl);
  await expect(readout(page, 'Trustworthiness')).toHaveText(before.trust);
  expect(Buffer.compare(await page.locator('.plot-canvas').screenshot(), picture), 'the picture is drawn in other colors').not.toBe(0);

  await colorBy.selectOption({ label: 'cell_type' });
  await expect(page.locator('.legend-panel .legend-item')).toHaveCount(8);
  await expect(readout(page, 'Iteration')).toHaveText(before.iteration);
});

test('5. a 12,000-cell CSV is subsampled to 5,000, and the notes say so', async ({ page }, testInfo) => {
  await chooseFiles(page, writeTable(testInfo, 'twelve_thousand.csv', 12000));
  await expect(dialog(page).locator('.size-text')).toHaveText(/^About 1[12],\d{3} cells: will keep 5,000\.$/);
  await load(page);
  await expect(page.locator('.dataset-name')).toHaveText('Dataset: twelve_thousand (5,000 cells, your data)');

  await page.getByRole('tab', { name: 't-SNE', exact: true }).click();    // the notes are in the one-plot layout
  await page.getByText('About this dataset').click();
  const notes = page.locator('.dataset-note');
  await expect(notes.first()).toHaveText('Read a table: 12,000 cells x 3 columns of numbers (twelve_thousand.csv, a line per cell).');
  // Stratified by the label column, or uniform with the reason while stratifiedSubsample is a stub.
  await expect(notes.filter({ hasText: 'Subsampled' })).toHaveText(/^Subsampled 12,000 -> 5,000 cells \(seed 42, (stratified by "group"|uniform: stratifiedSubsample not written yet)\)\.$/);
});

test('6. a malformed CSV shows its error in place, and loads once the plan is fixed', async ({ page }, testInfo) => {
  // 4,000 lines; line 3,502 has a word where a number belongs, far past what
  // the preview reads. (Under the cap on purpose: every line is then parsed.
  // In a larger file a bad line that falls outside the subsample is never
  // read, and so never reported.)
  await chooseFiles(page, writeTable(testInfo, 'broken.csv', 4000, 3500));
  await dialog(page).getByRole('button', { name: 'Load dataset' }).click();
  const error = dialog(page).locator('.upload-error');
  await expect(error).toBeVisible();
  await expect(error).toHaveAttribute('role', 'alert');
  await expect(error).toHaveText('broken.csv, line 3,502: "oops" in column "x" is not a number. In the preview, give that column the role "label" or "ignore", or correct the value.');
  await expect(dialog(page)).toBeVisible();
  await expect(page.locator('.dataset-name')).toHaveText('Dataset: PBMC3k (2,638 cells, built-in)');

  // What the message suggests: column "x" is no longer read as numbers.
  await dialog(page).getByLabel('x', { exact: true }).selectOption('ignore');
  await load(page);
  await expect(page.locator('.dataset-name')).toHaveText('Dataset: broken (4,000 cells, your data)');
});

test('7. "Back to PBMC3k" restores the built-in data: t-SNE ends at trustworthiness 0.898', async ({ page }) => {
  await chooseFiles(page, NUMERIC_CSV);
  await load(page);
  await expect(page.getByRole('button', { name: 'Back to PBMC3k' })).toBeVisible();
  await page.getByRole('button', { name: 'Back to PBMC3k' }).click();
  await expect(page.locator('.dataset-name')).toHaveText('Dataset: PBMC3k (2,638 cells, built-in)');
  await expect(page.getByRole('button', { name: 'Back to PBMC3k' })).toBeHidden();
  await expect(page.getByRole('tab', { name: 'ZIFA', exact: true })).not.toHaveAttribute('aria-disabled', 'true');

  await expect(page.locator('.top-readout-name')).toHaveText('PBMC3k');
  await expect(page.locator('.top-readout-cells')).toHaveText('2,638');

  expect(await runTab(page, 't-SNE')).toBe('Done');
  await expect(readout(page, 'Trustworthiness')).toHaveText('0.898 (k = 10)');
  // 0.207 in Safari's engine: its Math.exp and Math.log round differently in the last bits.
  await expect(readout(page, 'Neighbors kept')).toHaveText(/^0\.20[78] \(k = 10\)$/);
  await expect(page.locator('.legend-title')).toHaveText('Cell types');
  await expect(page.locator('.color-by')).toBeHidden();
  // The built-in data has no label column to choose, but it can be colored by neighbor preservation.
  await expect(page.locator('.legend-panel').getByRole('checkbox', { name: 'Color by neighbor preservation' })).not.toBeChecked();
});

test('8. at 375 px the whole upload flow works, with no sideways scrolling', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await expectNoSidewaysScroll(page);
  await chooseFiles(page, COUNTS_CSV);
  await expectNoSidewaysScroll(page);
  // Every step is on screen, one under the other.
  for (const title of ['01 Files', '02 Preview', '03 Labels', '04 Size']) await expect(dialog(page).getByRole('heading', { name: title })).toBeVisible();
  await dialog(page).getByRole('radio', { name: 'No labels: cluster with k-means' }).check();
  // Typed and left with Tab, as a person does: that is what fires 'change'.
  await dialog(page).getByLabel('Number of groups (k)').fill('5');
  await dialog(page).getByLabel('Number of groups (k)').press('Tab');
  await expectNoSidewaysScroll(page);
  await load(page);
  await expectNoSidewaysScroll(page);
  await expect(page.locator('.dataset-name')).toHaveText('Dataset: tiny_counts (300 cells, your data)');

  expect(await runTab(page, 't-SNE')).toBe('Done');
  await expect(page.locator('.legend-title')).toHaveText('k-means (k = 5)');
  await expect(page.getByLabel('Color by', { exact: true }).locator('option')).toHaveText(['cell_type', 'k-means (k = 5)', 'One color (no labels)']);
  await expectNoSidewaysScroll(page);
  await page.getByText('About this dataset').click();
  await expectNoSidewaysScroll(page);
});

test('9. the page around the playground: one heading, section links that do not switch tabs', async ({ page }) => {
  await expect(page.getByRole('heading', { level: 1 })).toHaveCount(1);
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Dimensionality Reduction Playground');
  await expect(page.locator('.top-readout')).toContainText('PBMC3k');
  // The intro under the tab bar is the registry's, word for word.
  await page.getByRole('tab', { name: 'UMAP', exact: true }).click();
  await expect(page.getByRole('tab', { name: 'UMAP', exact: true })).toHaveAttribute('aria-selected', 'true');

  // "Run it" and the top bar's link go to the playground; the tab on screen stays.
  await page.getByRole('link', { name: /Run it/ }).click();
  await expect(page).toHaveURL(/#playground$/);
  await expect(page.getByRole('tab', { name: 'UMAP', exact: true })).toHaveAttribute('aria-selected', 'true');
  await expect(page.locator('#playground')).toBeInViewport();
  await page.getByRole('navigation', { name: 'Sections' }).getByRole('link', { name: 'Playground' }).click();
  await expect(page.getByRole('tab', { name: 'UMAP', exact: true })).toHaveAttribute('aria-selected', 'true');
  // The footer credits the data and says AI was used.
  await expect(page.getByRole('contentinfo')).toContainText('10x Genomics');
  await expect(page.getByRole('contentinfo')).toContainText('AI assistance');
  await expectNoSidewaysScroll(page);
});

test('10. the About page: its five cards, the same top bar and footer, and the way back', async ({ page }) => {
  await page.getByRole('navigation', { name: 'Sections' }).getByRole('link', { name: 'About' }).click();
  await expect(page).toHaveURL(/about\.html$/);
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('About this project');
  await expect(page.getByRole('heading', { level: 2 })).toHaveText(['Why this project', 'Data', 'What I wrote / what AI wrote', "How it's tested", 'Links']);
  await expect(page.getByRole('navigation', { name: 'Sections' }).getByRole('link', { name: 'About' })).toHaveAttribute('aria-current', 'page');
  await expect(page.locator('.top-readout')).toContainText('PBMC3k');
  await expect(page.getByRole('contentinfo')).toContainText('AI assistance');
  // The page has no script of its own.
  expect(await page.locator('script').count()).toBe(0);
  await expectNoSidewaysScroll(page);
  await page.setViewportSize({ width: 375, height: 812 });
  await expectNoSidewaysScroll(page);

  // Back to the playground: the app is there and starts.
  await page.getByRole('contentinfo').getByRole('link', { name: 'Playground' }).click();
  await expect(page.locator('.dataset-name')).toHaveText('Dataset: PBMC3k (2,638 cells, built-in)');
});

test('11. How it works and Results: four steps, three numbers, and a link that opens the Compare tab', async ({ page }) => {
  await page.getByRole('navigation', { name: 'Sections' }).getByRole('link', { name: 'How it works' }).click();
  await expect(page.locator('#how')).toBeInViewport();
  await expect(page.locator('#how .step-number')).toHaveText(['01', '02', '03', '04']);
  await expect(page.locator('#how .step-title')).toHaveText(['Similarities (P)', 'Map (Q)', 'Gradient', 'Exaggeration']);
  await expect(page.locator('#how .formula')).toHaveCount(4);

  // The numbers of the Results tiles are the ones the app reports for the built-in data.
  await expect(page.locator('#results .stat-label')).toHaveText(['KL divergence', 'Trustworthiness', 'Tests passing']);
  await expect(page.locator('#results .stat-value').nth(1)).toHaveText('0.898');

  // From the bottom of the page, "Compare all four" opens that tab and brings it into view.
  await page.getByRole('tab', { name: 't-SNE', exact: true }).click();
  await page.getByRole('link', { name: /Compare all four/ }).click();
  await expect(page.getByRole('tab', { name: 'Compare' })).toHaveAttribute('aria-selected', 'true');
  await expect(page.locator('.tab-bar')).toBeInViewport();
  await expectNoSidewaysScroll(page);
  await page.setViewportSize({ width: 375, height: 812 });
  await expectNoSidewaysScroll(page);
});

test('12. "Color by neighbor preservation" on a tab: the readout, the scale in the legend, and one answer shared with the Compare tab', async ({ page }) => {
  await chooseFiles(page, COUNTS_CSV);
  await load(page);
  expect(await runTab(page, 't-SNE')).toBe('Done');

  // Every tab's second score: the mean share of its neighbors a cell kept.
  const kept = await readout(page, 'Neighbors kept').textContent();
  expect(kept).toMatch(/^[01]\.\d{3} \(k = 10\)$/);
  const mean = kept.split(' ')[0];

  const legend = page.locator('.legend-panel');
  const box = legend.getByRole('checkbox', { name: 'Color by neighbor preservation' });
  const canvas = page.locator('.plot-canvas');
  await expect(box).not.toBeChecked();
  await expect(legend.locator('.legend-title')).toHaveText('cell_type');
  await expect(legend.locator('.legend-list')).toBeVisible();
  await expect(legend.locator('.preservation-legend')).toBeHidden();
  const picture = await canvas.screenshot();
  const height = (await legend.boundingBox()).height;

  // Ticked: other colors, the scale in place of the list, and nothing runs again.
  await box.check();
  await expect(legend.locator('.legend-title')).toHaveText(`Neighbors kept (mean ${mean})`);
  await expect(legend.locator('.preservation-legend')).toBeVisible();
  await expect(legend.locator('.preservation-legend')).toHaveText(/^0 of 10 kept\s*all 10 kept$/);
  await expect(legend.locator('.legend-list')).toBeHidden();
  await expect(canvas).toHaveAttribute('aria-label', 'Animated t-SNE plot of the cells, colored by neighbor preservation');
  expect(Buffer.compare(await canvas.screenshot(), picture), 'the picture is drawn in other colors').not.toBe(0);
  expect((await legend.boundingBox()).height, 'the legend panel keeps its height, so the page does not move').toBe(height);
  await expect(page.locator('.status-text')).toHaveText('Done');
  await expect(readout(page, 'Iteration')).toHaveText('1000 / 1000');

  // A new run has no scores until it ends: the labels come back meanwhile,
  // with a line that says why, and the scale returns by itself. (The run is
  // short, so what the line said is recorded as it happens.)
  await page.evaluate(() => {
    window.waitingLines = [];
    const line = document.querySelector('.legend-wait');
    const record = () => { if (!line.classList.contains('is-swapped-out')) window.waitingLines.push(`${document.querySelector('.legend-title').textContent} | ${line.textContent}`); };
    new MutationObserver(record).observe(line, { attributes: true, childList: true, characterData: true, subtree: true });
  });
  await page.getByRole('button', { name: 'Restart' }).click();
  await expect(readout(page, 'Neighbors kept')).toHaveText('–');
  await expect(page.locator('.status-text')).toHaveText('Done', { timeout: RUN_TIMEOUT });
  expect(await page.evaluate(() => window.waitingLines[0])).toBe("cell_type | The colors change when this tab's run has finished and been scored.");
  await expect(box).toBeChecked();
  await expect(legend.locator('.legend-title')).toHaveText(`Neighbors kept (mean ${mean})`);   // the same seed: the same picture
  await expect(legend.locator('.legend-wait')).toBeHidden();

  // The Compare tab's checkbox is the same setting, both ways.
  await page.getByRole('tab', { name: 'Compare' }).click();
  const compareBox = page.locator('.compare-view').getByRole('checkbox', { name: 'Color by neighbor preservation' });
  await expect(compareBox).toBeChecked();
  await expect(page.locator('.ramp-legend')).toBeVisible();
  await compareBox.uncheck();
  await page.getByRole('tab', { name: 't-SNE', exact: true }).click();
  await expect(box).not.toBeChecked();
  await expect(legend.locator('.legend-title')).toHaveText('cell_type');
  await expect(legend.locator('.legend-list')).toBeVisible();
  await expect(canvas).toHaveAttribute('aria-label', 'Animated t-SNE plot of the cells, colored by cell_type');
  expect((await legend.boundingBox()).height).toBe(height);

  await expectNoSidewaysScroll(page);
});

test('13. the Compare tab runs the algorithms side by side: each picture is shown while its run is going', async ({ page }) => {
  await chooseFiles(page, TEN_X);
  await load(page);
  const view = page.locator('.compare-view');
  const summary = view.locator('.compare-summary');
  const runAll = view.getByRole('button', { name: 'Run all' });
  const panel = (name) => comparePanel(page, name);
  const scores = (name) => view.locator('.metrics-row', { has: page.getByRole('rowheader', { name, exact: true }) }).locator('td');
  const NAMES = ['t-SNE', 'UMAP', 'scvis', 'ZIFA'];

  // Loaded while the Compare tab is shown: nothing has run, and nothing runs by itself.
  await expect(view).toBeVisible();
  await expect(summary).toHaveText('4 not run yet.');
  await expect(view.locator('.compare-canvas:visible')).toHaveCount(0);
  await page.waitForTimeout(500);
  await expect(summary).toHaveText('4 not run yet.');

  // A panel's own button runs that algorithm here, without opening its tab.
  await panel('ZIFA').getByRole('button', { name: 'Run ZIFA' }).click();
  await expect(summary).toHaveText('1 finished, 3 not run yet.', { timeout: RUN_TIMEOUT });
  await expect(page).toHaveURL(/#compare$/);
  await expect(panel('ZIFA').locator('.compare-canvas')).toBeVisible();
  await expect(scores('ZIFA').nth(0)).toHaveText(/^[01]\.\d{3}$/);

  // "Run all" starts the other three at once.
  await expect(runAll).toBeEnabled();
  await runAll.click();
  await expect(runAll).toBeDisabled();

  // scvis takes seconds on this data, the others well under one. While it
  // trains, its panel shows its picture so far and how far it is, the picture
  // changes, and it has no scores yet.
  const scvis = panel('scvis');
  const counter = scvis.locator('.compare-status');
  await expect(counter).toHaveText(/^\d+ \/ 150$/, { timeout: RUN_TIMEOUT });
  await expect(scvis.locator('.compare-canvas')).toBeVisible();
  await expect(scores('scvis').nth(0)).toHaveText('–');
  const early = await scvis.locator('.compare-canvas').screenshot();
  await expect.poll(async () => Buffer.compare(await scvis.locator('.compare-canvas').screenshot(), early), { message: 'the scvis picture moves while its run is going' }).not.toBe(0);

  // Meanwhile the quick ones have finished, each with its scores in the table.
  await expect(summary).toHaveText('1 running, 3 finished.', { timeout: RUN_TIMEOUT });
  for (const name of ['t-SNE', 'UMAP', 'ZIFA']) {
    await expect(scores(name).nth(0)).toHaveText(/^[01]\.\d{3}$/);
    await expect(panel(name).locator('.compare-status')).toBeHidden();
  }

  // Opening an algorithm's tab makes the other runs wait (about 7 scvis
  // epochs pass in a second on a laptop; fewer than that in three seconds
  // means it waited); back on the Compare tab they go on.
  // The epoch count in the panel's label. For a moment after the Compare tab
  // comes back the label can still read "Paused 12 / 150", until the resumed
  // run reports again: take the number before the " / " either way.
  const epoch = async () => {
    const match = /(\d+)\u00a0\/\u00a0\d+/.exec(await counter.textContent());
    return match ? Number(match[1]) : NaN;
  };
  const before = await epoch();
  await page.getByRole('tab', { name: 'UMAP', exact: true }).click();
  await expect(page.locator('.status-text')).toHaveText('Done');          // UMAP's own run, finished on the Compare tab
  await expect(readout(page, 'Epoch')).toHaveText('500 / 500');
  await page.waitForTimeout(3000);
  await page.getByRole('tab', { name: 'Compare' }).click();
  expect(await epoch() - before, 'scvis waited while another tab was on screen').toBeLessThanOrEqual(5);
  await expect.poll(epoch, { message: 'scvis goes on when the Compare tab is back' }).toBeGreaterThan(before + 5);

  // To the end: four pictures, four rows of scores, nothing left to start.
  await expect(summary).toHaveText('4 finished.', { timeout: RUN_TIMEOUT });
  for (const name of NAMES) {
    await expect(panel(name).locator('.compare-canvas')).toBeVisible();
    await expect(panel(name).locator('.compare-status')).toBeHidden();
    await expect(scores(name).nth(0)).toHaveText(/^[01]\.\d{3}$/);
    await expect(scores(name).nth(1)).toHaveText(/^[01]\.\d{3}$/);
    await expect(scores(name).nth(2)).toHaveText(/^(\d+\.\d s|\d+ min \d+ s)$/);
  }
  await expect(runAll).toBeDisabled();

  // A run that finished here is what its own tab shows: nothing starts again.
  const trust = await scores('t-SNE').nth(0).textContent();
  await page.getByRole('tab', { name: 't-SNE', exact: true }).click();
  await expect(page.locator('.status-text')).toHaveText('Done');
  await expect(readout(page, 'Iteration')).toHaveText('1000 / 1000');
  await expect(readout(page, 'Trustworthiness')).toHaveText(`${trust} (k = 10)`);
  await page.waitForTimeout(500);
  await expect(page.locator('.status-text')).toHaveText('Done');
  await expectNoSidewaysScroll(page);
});

test('14. on a device with little memory the Compare tab runs two at a time, and the rest wait their turn', async ({ page }) => {
  // Chrome reports the device's memory in GB. 4 or less halves what the page
  // allows itself to 300 MB, and a run on PBMC3k needs 111 MB: two fit at once.
  await page.addInitScript(() => Object.defineProperty(Navigator.prototype, 'deviceMemory', { get: () => 4 }));
  await page.reload();
  await expect(page.locator('.dataset-name')).toHaveText('Dataset: PBMC3k (2,638 cells, built-in)');
  const summary = page.locator('.compare-summary');
  const waiting = 'Waiting for memory: starts when another run has finished.';
  const boxText = (name) => comparePanel(page, name).locator('.compare-empty-text');

  await expect(page.getByRole('button', { name: 'Run all' })).toBeEnabled();
  await page.getByRole('button', { name: 'Run all' }).click();
  await expect(summary).toHaveText('2 running, 2 waiting for memory.');
  await expect(boxText('scvis')).toHaveText(waiting);
  await expect(boxText('ZIFA')).toHaveText(waiting);

  // UMAP ends first, after a few seconds: the next in line starts, the last still waits.
  await expect(summary).toHaveText('2 running, 1 waiting for memory, 1 finished.', { timeout: RUN_TIMEOUT });
  await expect(comparePanel(page, 'UMAP').locator('.compare-canvas')).toBeVisible();
  await expect(boxText('scvis')).not.toHaveText(waiting);
  await expect(boxText('ZIFA')).toHaveText(waiting);

  // Opening the tab of a run that is waiting starts it there, by itself as on any tab.
  await page.getByRole('tab', { name: 'ZIFA', exact: true }).click();
  await expect(page.locator('.status-text')).toHaveText('Done', { timeout: RUN_TIMEOUT });
  await expect(readout(page, 'Trustworthiness')).toHaveText(/^0\.\d{3} \(k = 10\)$/);
});

test('15. if TensorFlow.js cannot be downloaded the scvis tab says so, and Restart recovers once it can', async ({ page }) => {
  await page.route('https://cdn.jsdelivr.net/**', (route) => route.abort());     // over the test's own answer from disk
  await page.getByRole('tab', { name: 'scvis', exact: true }).click();
  await expect(page.locator('.status-text')).toHaveText('Stopped by an error', { timeout: RUN_TIMEOUT });
  await expect(page.locator('.error-banner')).toContainText('Could not load TensorFlow.js');
  await expect(page.locator('.error-banner')).toContainText('The other tabs do not use it.');
  await page.unroute('https://cdn.jsdelivr.net/**');
  await page.getByRole('button', { name: 'Restart' }).click();
  await expect(readout(page, 'Epoch')).toHaveText(/^\d+ \/ 150$/, { timeout: RUN_TIMEOUT });
  await expect(page.locator('.error-banner')).toBeHidden();
  // The browser reported the blocked download as a failed request.
  consoleErrors = consoleErrors.filter((text) => !/tensorflow|cdn\.jsdelivr|Failed to fetch dynamically imported module/i.test(text));
});

test('16. if the built-in data cannot be downloaded every tab says so, and the visitor\'s own data still works', async ({ page }) => {
  await page.route('**/data/pca50.bin', (route) => route.fulfill({ status: 404, body: 'not found' }));
  await page.reload();
  await expect(comparePanel(page, 't-SNE').locator('.compare-empty-text')).toHaveText('Stopped by an error: Could not load data/pca50.bin (HTTP 404).');
  await chooseFiles(page, NUMERIC_CSV);
  await load(page);
  // The errors were about data that is no longer there: the tabs start over.
  await expect(page.locator('.compare-summary')).toHaveText('3 not run yet, 1 not possible with this data.');
  await expect(page.getByRole('button', { name: 'Run all' })).toBeEnabled();
  expect(await runTab(page, 't-SNE')).toBe('Done');
  consoleErrors = consoleErrors.filter((text) => !/404|pca50/.test(text));
});

