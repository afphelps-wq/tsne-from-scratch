// Chrome's active tab, through AppleScript (macOS only).
//
// The first call makes macOS ask once: "Elephant Pet wants access to control
// Google Chrome". Saying no leaves the pet working, minus the browser part;
// System Settings > Privacy & Security > Automation turns it back on.
//
// Reading a page's text:
//   1. From the tab itself, which sees exactly what she sees (also pages she
//      is signed in to). Needs Chrome's View > Developer > "Allow JavaScript
//      from Apple Events" ticked; without it Chrome refuses and we fall back.
//   2. Otherwise the pet downloads the URL itself. Fine for PubMed, GEO and
//      most abstract pages; a paywalled full text comes back as the paywall.

import { execFile } from 'node:child_process';
import { htmlTitle, htmlToText } from './page.js';

function osascript(script, timeout = 4000) {
  return new Promise((resolve, reject) => {
    execFile('osascript', ['-e', script], { timeout, maxBuffer: 8 * 1024 * 1024 }, (error, stdout) => {
      if (error) reject(error); else resolve(stdout.replace(/\n$/, ''));
    });
  });
}

const SEP = '\u001f';   // between URL and title: a character neither contains

// { url, title } of the front window's active tab, or null when Chrome is not
// running, has no window, or macOS has not allowed the pet to ask.
// Checking "is running" first matters: telling a closed Chrome anything opens it.
export async function activeTab() {
  if (process.platform !== 'darwin') return null;
  const script = `
    if application "Google Chrome" is running then
      tell application "Google Chrome"
        if (count of windows) > 0 then
          return (URL of active tab of front window) & "${SEP}" & (title of active tab of front window)
        end if
      end tell
    end if
    return ""`;
  try {
    const out = await osascript(script);
    if (!out) return null;
    const [url, title] = out.split(SEP);
    return { url, title: title ?? '' };
  } catch {
    return null;
  }
}

// The visible text of the active tab, read inside Chrome, or null.
async function textFromTab(expectedUrl) {
  const script = `
    tell application "Google Chrome"
      set t to active tab of front window
      if (URL of t) is not "${expectedUrl.replace(/["\\]/g, '')}" then return ""
      return execute t javascript "document.body ? document.body.innerText : ''"
    end tell`;
  try {
    const out = await osascript(script, 6000);
    return out && out !== 'missing value' ? out : null;
  } catch {
    return null;   // most often: "Allow JavaScript from Apple Events" is off
  }
}

// The text of a page fetched by the pet itself, or null.
async function textFromFetch(url) {
  try {
    const response = await fetch(url, {
      redirect: 'follow',
      signal: AbortSignal.timeout(10000),
      headers: { 'user-agent': 'Mozilla/5.0 (Macintosh) ElephantPet/0.1', accept: 'text/html,text/plain' },
    });
    if (!response.ok) return null;
    const type = response.headers.get('content-type') ?? '';
    if (!/text\/html|text\/plain|xml/.test(type)) return null;
    const body = await response.text();
    return { text: type.includes('html') ? htmlToText(body) : body, title: type.includes('html') ? htmlTitle(body) : '' };
  } catch {
    return null;
  }
}

// { url, title, text, via } for the page in the active tab, or null.
export async function readPage(tab) {
  const inTab = await textFromTab(tab.url);
  if (inTab && inTab.trim().length > 200) return { url: tab.url, title: tab.title, text: inTab.trim(), via: 'tab' };
  const fetched = await textFromFetch(tab.url);
  if (fetched && fetched.text.length > 200) return { url: tab.url, title: tab.title || fetched.title, text: fetched.text, via: 'fetch' };
  return null;
}
