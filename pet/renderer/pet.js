// The elephant: walks back and forth along the bottom of the screen, stops
// now and then, and shows what the main process tells it to say.

const elephant = document.querySelector('.elephant');
const bubble = document.querySelector('.bubble');
const bubbleText = bubble.querySelector('.bubble-text');
const bubbleActions = bubble.querySelector('.bubble-actions');
const WIDTH = 120;

let speed = 38;              // px per second (config.walkSpeed)
let x = 80;
let dir = 1;                 // 1 = right, -1 = left
let restUntil = 0;           // standing still until this time (ms)
let hovering = false;
let bubbleOpen = false;
let hideTimer = null;
let last = performance.now();

window.pet.onConfig((config) => { if (config.walkSpeed > 0) speed = config.walkSpeed; });

function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  const walking = !hovering && !bubbleOpen && now >= restUntil;
  if (walking) {
    x += dir * speed * dt;
    const max = window.innerWidth - WIDTH;
    if (x <= 0) { x = 0; dir = 1; }
    if (x >= max) { x = max; dir = -1; }
    if (Math.random() < dt / 9) restUntil = now + 1500 + Math.random() * 4000;   // a rest about every 9 s
    if (Math.random() < dt / 25) dir = -dir;                                   // and a change of mind now and then
  }
  elephant.classList.toggle('walking', walking);
  elephant.classList.toggle('facing-left', dir < 0);
  elephant.style.transform = `translateX(${x}px)`;
  if (bubbleOpen) placeBubble();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// The bubble sits above the elephant, kept inside the window, with its
// tail pointing at the elephant's head.
function placeBubble() {
  const w = bubble.offsetWidth;
  const head = x + (dir > 0 ? 92 : 28);
  const left = Math.max(8, Math.min(window.innerWidth - w - 8, head - 40));
  bubble.style.left = `${left}px`;
  bubble.style.setProperty('--tail', `${Math.max(14, Math.min(w - 28, head - left - 7))}px`);
}

function showBubble({ text, mood = 'happy', actions = [], thinking = false }) {
  bubbleText.textContent = text;
  bubbleText.classList.toggle('thinking', thinking);
  bubble.className = `bubble mood-${mood}`;
  bubbleActions.replaceChildren(...actions.map((action) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = action.label;
    button.addEventListener('click', () => { window.pet.action(action); hideBubble(); });
    return button;
  }));
  bubbleOpen = true;
  placeBubble();
  if (!thinking) {
    elephant.classList.remove('talking');
    void elephant.offsetWidth;                         // restart the trunk animation
    elephant.classList.add('talking');
  }
  clearTimeout(hideTimer);
  if (!thinking) hideTimer = setTimeout(hideUnlessHovered, actions.length ? 30000 : 15000);
}

function hideUnlessHovered() {
  if (hovering) { hideTimer = setTimeout(hideUnlessHovered, 3000); return; }
  hideBubble();
}

function hideBubble() {
  bubble.classList.add('is-hidden');
  bubbleOpen = false;
  clearTimeout(hideTimer);
}

window.pet.onSay((message) => showBubble(message));
window.pet.onThinking(() => showBubble({ text: '· · ·', thinking: true }));
bubble.querySelector('.bubble-close').addEventListener('click', hideBubble);

// The window lets clicks through except over the elephant and the bubble.
for (const el of [elephant, bubble]) {
  el.addEventListener('mouseenter', () => { hovering = true; window.pet.hover(true); });
  el.addEventListener('mouseleave', () => { hovering = false; window.pet.hover(false); });
}

elephant.addEventListener('click', () => {
  elephant.classList.remove('hop');
  void elephant.offsetWidth;
  elephant.classList.add('hop');
  window.pet.clicked();
});
