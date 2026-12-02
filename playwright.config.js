// Configuration of the end-to-end tests in e2e/ (run with `npm run e2e`).
//
// They drive the real page in Chromium: upload a file, wait for a tab's run,
// read what the page shows. `npm test` does not run them (it is `node --test`,
// which only picks up test/*.test.js); CI runs them as a second job.
//
// Nothing is fetched from the internet while they run: the page is served
// from this folder by e2e/serve.js, and the one outside request the page
// makes (TensorFlow.js, for the scvis tab) is answered from node_modules
// (see e2e/upload.spec.js).

import { defineConfig } from '@playwright/test';

const PORT = 4173;

export default defineConfig({
  testDir: 'e2e',
  testMatch: '**/*.spec.js',
  timeout: 6 * 60 * 1000,           // a test may wait for a whole t-SNE run on a CI machine
  expect: { timeout: 20 * 1000 },
  // One test at a time: every test runs an algorithm in a Web Worker, and
  // several at once would only take turns on the same CPU cores.
  workers: 1,
  fullyParallel: false,
  retries: 0,
  reporter: 'list',
  use: {
    baseURL: `http://127.0.0.1:${PORT}/`,
    trace: 'off',
    viewport: { width: 1280, height: 900 },
    launchOptions: {
      // To use a Chromium that is already on the machine instead of the one
      // `npx playwright install chromium` downloads: CHROMIUM_PATH=/path/to/chrome npm run e2e
      executablePath: process.env.CHROMIUM_PATH || undefined,
      // The plot is drawn with WebGL. A CI machine has no graphics card, so
      // Chromium must be allowed to draw WebGL in software there.
      args: ['--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
    },
  },
  projects: [{ name: 'chromium', use: { browserName: 'chromium' } }],
  webServer: {
    command: `node e2e/serve.js ${PORT}`,
    url: `http://127.0.0.1:${PORT}/`,
    reuseExistingServer: !process.env.CI,
    timeout: 30 * 1000,
  },
});
