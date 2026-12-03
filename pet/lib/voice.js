// Everything Ellie says that Claude does not write. Silly, but totally chill
// about it. Each moment has a few lines and one is picked at random, so she
// does not say the exact same thing every time.

export function pick(lines, random = Math.random) {
  return lines[Math.floor(random() * lines.length)];
}

export const VOICE = {
  connected: [
    'oh hey, the visualizer\'s open. i\'ll just hang out down here and judge your perplexity. lovingly.',
    'visualizer spotted. i am now a lab elephant. click me if you want to chat.',
    'connected. i see your cells. they see me. we\'re all friends now.',
  ],
  noKey: [
    'hi, i\'m ellie. i currently have no brain. menu bar 🐘 > set API key and i\'ll get one.',
    'no API key, so right now i\'m just a decorative elephant. menu bar 🐘 > set API key. i\'ll wait. i have nowhere to be.',
    'i could say smart things about your clusters but i need a claude API key first. menu bar 🐘 > set API key.',
  ],
  keySaved: [
    'brain acquired. big thinky elephant mode.',
    'got it. tucked it in the keychain like a peanut for later.',
    'ok i\'m smart now. click me whenever.',
  ],
  badKey: [
    'that API key got bounced. revoked, expired, or a typo. menu bar 🐘 > set API key.',
    'anthropic looked at that key and said nah. menu bar 🐘 > set API key.',
  ],
  paused: [
    'ok, eyes off chrome and downloads. i\'m just a guy on a walk now.',
    'paused. i see nothing. i know nothing. i am simply a stroll.',
  ],
  resumed: [
    'back on duty. ears up.',
    'watching again. act natural.',
  ],
  newData: (name, n) => pick([
    `ooh, new data: ${name}, ${n} cells. let's see what t-SNE does to them.`,
    `${name}, ${n} cells. fresh cells. i'll keep an ear on the runs.`,
    `ok ${name}, ${n} cells. hi cells.`,
  ]),
  capHit: (cap) => pick([
    `that's all ${cap} claude calls for today. my brain is doing a rest day. back tomorrow.`,
    `daily limit hit (${cap} calls). i ran my marathon. stretching now.`,
  ]),
  offline: [
    'can\'t reach claude right now. brain\'s buffering. try again in a sec.',
    'claude isn\'t picking up. could be the wifi, could be me. try again in a bit.',
  ],
  nothingToSay: [
    'nothing to flag right now. looks fine. i\'ll keep sniffing around.',
    'honestly? nothing to say. good sign. carry on.',
    'i looked. nothing weird. back to walking in circles.',
  ],
  // Told to go away. She walks off the screen after saying it.
  leaving: [
    'ok ok. i\'ll go stand behind something. menu bar 🐘 if you miss me.',
    'say less. *walks into the void*',
    'fine. i have snacks to attend to anyway. menu bar 🐘 to call me back.',
  ],
  // The See Downloads switch.
  downloadsOn: [
    'ok, i can see your downloads now. names only. i\'m not opening anything, i have no hands.',
    'downloads folder: visible. very curious about that one zip from march.',
  ],
  downloadsOff: [
    'downloads folder un-seen. i\'ve forgotten everything. elephants never forget, so this is a big deal.',
    'ok, eyes off your downloads.',
  ],
  downloadsDenied: 'macOS won\'t let me into downloads. system settings > privacy & security > files and folders > electron > downloads, then restart me.',
  // The Wake Ellie button, while she is already on screen.
  here: [
    'i\'m right here. bottom of the screen. the gray one.',
    'present. was just vibing.',
    'yep, awake. what are we looking at.',
  ],
  // Called back from the menu bar.
  back: [
    'i\'m back. did you miss me. don\'t answer that.',
    'hello again. i brought nothing.',
    'returned. refreshed. same elephant.',
  ],
  noKeyChat: [
    'i\'d love to chat but i have no brain yet. menu bar 🐘 > set API key.',
  ],
};

// Is this message her telling Ellie to go away? Checked before any Claude
// call, so it works without a key and right away.
const GO_AWAY = /^\s*(please\s+)?(go away|leave me alone|get lost|go hide|shoo|scram|buzz off|bye+|goodbye|go to sleep|not now|shut up)\b/i;
export function isGoAway(text) {
  return GO_AWAY.test(text);
}

// The API key window.
export const KEY_WINDOW = {
  saved: 'saved. nom.',
  notAKey: 'that\'s not an anthropic key. those start with sk-ant-. good try though.',
  forgotten: 'key gone. i\'m just vibes now.',
};
