// Everything the elephant says that Claude does not write. Dry, deadpan,
// unbothered. Each moment has a few lines and one is picked at random, so
// it does not say the exact same thing every time.

export function pick(lines, random = Math.random) {
  return lines[Math.floor(random() * lines.length)];
}

export const VOICE = {
  connected: [
    'oh hey, the visualizer is open. i\'ll be down here. click me if you want an opinion.',
    'visualizer\'s up. i\'ll just be down here pretending not to look at your KL.',
    'connected. don\'t mind me, just a small elephant monitoring your embeddings.',
  ],
  noKey: [
    'i run on a claude API key and you haven\'t given me one. menu bar 🐘 > set API key. no rush. (some rush.)',
    'no API key, no hints. right now i\'m purely decorative. menu bar 🐘 > set API key.',
    'i could tell you things about your clusters, but i don\'t have an API key. menu bar 🐘 > set API key.',
  ],
  keySaved: [
    'key\'s in the keychain. we\'re in business.',
    'got it. locked in the keychain. i\'ll try not to spend it all in one place.',
    'brain installed. click me whenever.',
  ],
  badKey: [
    'that API key got rejected. revoked, expired, or a typo. menu bar 🐘 > set API key.',
    'anthropic says no to that key. happens. menu bar 🐘 > set API key and give me a working one.',
  ],
  paused: [
    'ok, eyes off chrome and downloads. i\'ll just walk.',
    'paused. not looking at anything. just a guy on a walk.',
  ],
  resumed: [
    'back on watch.',
    'watching again. act natural.',
  ],
  newData: (name, n) => pick([
    `new dataset: ${name}, ${n} cells. let's see what t-SNE does to them.`,
    `${name}, ${n} cells. fresh data. i'll watch the runs.`,
    `ok, ${name}. ${n} cells. i'm paying attention now.`,
  ]),
  capHit: (cap) => pick([
    `that's all ${cap} claude calls for today. i'm cooked. back tomorrow.`,
    `daily limit hit (${cap} calls). think of it as a rest day.`,
  ]),
  offline: [
    'can\'t reach claude right now. brain\'s buffering. try again in a sec.',
    'claude isn\'t picking up. could be the wifi, could be me. try again in a bit.',
  ],
  nothingToSay: [
    'nothing worth flagging right now. it looks fine. carry on.',
    'honestly? nothing to say. that\'s a good sign.',
    'i looked. nothing to report. back to walking.',
  ],
};

// The API key window.
export const KEY_WINDOW = {
  saved: 'saved. nom.',
  notAKey: 'that\'s not an anthropic key. those start with sk-ant-. nice try though.',
  forgotten: 'key gone. i\'m just vibes now.',
};
