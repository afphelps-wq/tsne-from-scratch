// The elephant's body: where it is, which pose it is in, and the bubble.
//
// Poses (index.html): walk, stand, sit, trumpet, peek, sleep.
// Modes, which choose the pose:
//   walk      strolls back and forth, now and then stops to stand or sit (rest)
//   toEdge    after a minute with nothing happening, walks to a screen edge...
//   peek      ...and peeks round it, dozing, for a while
//   sleep     after five quiet minutes, curls up until something happens
//   leaving   told to go away: walks off the screen, then the window hides
//   entering  called back from the menu bar: walks in from the left
//   parked    dragged somewhere and let go: stays put, standing, sitting or
//             dozing, until "Ellie: walk around again" in the menu bar
// Dragging her (more than a few pixels) moves her; a plain click still opens
// the chat. While held she dangles a little (pose stand, class held).
// Whenever the bubble is open or the mouse is on it, it stands and listens
// (sits while thinking, trumpets for a moment on a happy answer).

const elephant = document.querySelector('.elephant');
const bubble = document.querySelector('.bubble');
const bubbleText = bubble.querySelector('.bubble-text');
const bubbleActions = bubble.querySelector('.bubble-actions');
const chatForm = bubble.querySelector('.chat');
const chatInput = bubble.querySelector('.chat-input');

const WIDTH = 170;
const PEEK_INSET = 51;                 // the peek drawing's wall is 51 px into the box (x = 60 of 200)
const PEEK_AFTER_MS = 60 * 1000;       // quiet for this long: it may wander off to peek
const SLEEP_AFTER_MS = 5 * 60 * 1000;  // quiet for this long: it curls up

let speed = 38;
let x = 80;
let dir = 1;                           // 1 = facing right, -1 = left
let mode = 'walk';
let restPose = 'stand';
let until = 0;                         // when the current rest or peek ends
let edge = -1;                         // which edge a peek is at: -1 left, 1 right
let lastActivity = performance.now();
let trumpetUntil = 0;
let thinking = false;
let hovering = false;
let bubbleOpen = false;
let chatOpen = false;
let hideTimer = null;
let last = performance.now();
let parked = false;                    // left where she was dragged to
let parkedX = 120;                     // where she walks back to after "come back"
let drag = null;                       // { id, sx, sy, x0, moved } while the mouse button is down on her
let suppressClick = false;             // the click that ends a drag is not a "talk to me"


const HELLOS = ['hm?', 'oh. hi.', 'sup', 'yeah?', 'you rang?', 'i\'m listening (sort of)'];

window.pet.onConfig((config) => {
  if (config.walkSpeed > 0) speed = config.walkSpeed;
  if (config.place && config.place.parked) {
    parked = true;
    mode = 'parked';
    if (Number.isFinite(config.place.x)) x = parkedX = clamp(config.place.x);
  }
});

function wake() {
  lastActivity = performance.now();
  if (mode === 'sleep' || mode === 'peek' || mode === 'toEdge') {
    mode = parked ? 'parked' : 'walk';
    x = clamp(x);
  }
}

function clamp(value) {
  return Math.max(0, Math.min(window.innerWidth - WIDTH, value));
}

function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  const W = window.innerWidth;
  let pose = 'walk';

  if (mode === 'gone') {
    requestAnimationFrame(frame);
    return;
  }

  if (mode === 'leaving') {
    x += dir * speed * 3 * dt;
    if (x < -WIDTH - 10 || x > W + 10) {
      mode = 'gone';
      elephant.classList.add('gone');
      window.pet.left();
    }
  } else if (mode === 'entering') {
    x += speed * 2 * dt;
    const target = parked ? clamp(parkedX) : 120;
    if (x >= target) { x = target; mode = parked ? 'parked' : 'walk'; }
  } else if (drag && drag.moved) {
    pose = 'stand';                                      // carried: no walking, a little dangle (pet.css .held)
  } else if (hovering || bubbleOpen) {
    pose = now < trumpetUntil ? 'trumpet' : thinking ? 'sit' : 'stand';
    if (mode !== 'peek') x = clamp(x);
    if (mode === 'peek') pose = 'stand', mode = 'walk', x = clamp(x);
  } else {
    const quiet = now - lastActivity;
    if (quiet > SLEEP_AFTER_MS && (mode === 'walk' || mode === 'rest' || mode === 'parked')) mode = 'sleep';

    if (mode === 'sleep') {
      pose = 'sleep';
    } else if (mode === 'peek') {
      pose = 'peek';
      if (now > until) { mode = 'walk'; x = clamp(x); dir = -edge; }
    } else if (mode === 'toEdge') {
      dir = edge;
      x += dir * speed * dt;
      const target = edge < 0 ? 0 : W - WIDTH;
      if ((edge < 0 && x <= target) || (edge > 0 && x >= target)) {
        mode = 'peek';
        until = now + 15000 + Math.random() * 25000;
        dir = edge < 0 ? 1 : -1;                         // peeking out of the edge, towards the screen
        x = edge < 0 ? -PEEK_INSET : W - (WIDTH - PEEK_INSET);
        pose = 'peek';
      }
    } else if (mode === 'parked') {
      pose = restPose;
      if (now > until) {                                 // shift her weight now and then
        restPose = Math.random() < 0.5 ? 'sit' : 'stand';
        until = now + 6000 + Math.random() * 12000;
      }
    } else if (mode === 'rest') {
      pose = restPose;
      if (now > until) mode = 'walk';
    } else {
      x += dir * speed * dt;
      if (x <= 0) { x = 0; dir = 1; }
      if (x >= W - WIDTH) { x = W - WIDTH; dir = -1; }
      if (Math.random() < dt / 9) {                      // a rest about every 9 s
        mode = 'rest';
        restPose = Math.random() < 0.5 ? 'sit' : 'stand';
        until = now + 2000 + Math.random() * 5000;
      } else if (quiet > PEEK_AFTER_MS && Math.random() < dt / 30) {
        mode = 'toEdge';
        edge = x < W / 2 ? -1 : 1;
      } else if (Math.random() < dt / 25) {
        dir = -dir;
      }
    }
  }

  elephant.className = `elephant pose-${pose}${dir < 0 ? ' facing-left' : ''}${elephant.classList.contains('talking') ? ' talking' : ''}${elephant.classList.contains('hop') ? ' hop' : ''}${drag && drag.moved ? ' held' : ''}`;
  elephant.style.transform = `translateX(${x}px)`;
  if (bubbleOpen) placeBubble();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// Above the elephant, inside the window, tail pointing at its head.
function placeBubble() {
  const w = bubble.offsetWidth;
  const head = x + (elephant.classList.contains('pose-sit') ? 85 : dir > 0 ? 125 : 45);
  const left = Math.max(8, Math.min(window.innerWidth - w - 8, head - 40));
  bubble.style.left = `${left}px`;
  bubble.style.setProperty('--tail', `${Math.max(14, Math.min(w - 28, head - left - 7))}px`);
}

function showBubble({ text, mood = 'happy', actions = [], isThinking = false }) {
  wake();
  thinking = isThinking;
  bubbleText.textContent = text;
  bubbleText.classList.toggle('thinking', isThinking);
  bubble.className = `bubble mood-${mood}${chatOpen ? ' chatting' : ''}`;
  bubbleActions.replaceChildren(...actions.map(actionButton));
  chatForm.classList.toggle('is-hidden', !chatOpen);
  bubbleOpen = true;
  placeBubble();
  bubbleText.scrollTop = 0;
  markOverflow();
  if (!isThinking) {
    if (mood === 'happy') trumpetUntil = performance.now() + 1600;
    elephant.classList.remove('talking');
    void elephant.offsetWidth;                           // restart the trunk wiggle
    elephant.classList.add('talking');
  }
  clearTimeout(hideTimer);
  if (!isThinking && !chatOpen) hideTimer = setTimeout(hideUnlessHovered, actions.length ? 30000 : 15000);
}

// A reply too long for the bubble scrolls; the fade at the bottom says there
// is more, and goes away once you have scrolled to the end.
function markOverflow() {
  const more = bubbleText.scrollHeight - bubbleText.scrollTop - bubbleText.clientHeight > 2;
  bubbleText.classList.toggle('has-more', more);
}
bubbleText.addEventListener('scroll', markOverflow);

function actionButton(action) {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = action.label;
  button.addEventListener('click', () => {
    if (action.kind === 'hint') { askHint(); return; }
    window.pet.action(action);
    hideBubble();
  });
  return button;
}

function hideUnlessHovered() {
  if (hovering) { hideTimer = setTimeout(hideUnlessHovered, 3000); return; }
  hideBubble();
}

function hideBubble() {
  bubble.classList.add('is-hidden');
  bubbleOpen = false;
  thinking = false;
  clearTimeout(hideTimer);
  if (chatOpen) {
    chatOpen = false;
    window.pet.focus(false);
  }
}

// ---- Chat ----

function openChat() {
  chatOpen = true;
  window.pet.focus(true);
  if (!bubbleOpen || thinking) {
    showBubble({ text: HELLOS[Math.floor(Math.random() * HELLOS.length)], mood: 'curious', actions: [{ label: 'hint', kind: 'hint' }] });
  } else {
    bubble.classList.add('chatting');
    chatForm.classList.remove('is-hidden');
    clearTimeout(hideTimer);
    placeBubble();
  }
  setTimeout(() => chatInput.focus(), 50);
}

function askHint() {
  window.pet.hint();
}

chatForm.addEventListener('submit', (event) => {
  event.preventDefault();
  const text = chatInput.value.trim();
  chatInput.value = '';
  if (!text || /^hint\??$/i.test(text)) askHint();
  else window.pet.chat(text);
});

chatInput.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') hideBubble();
});

// ---- From the main process ----

window.pet.onSay((message) => showBubble({ ...message, actions: chatOpen ? [...message.actions, { label: 'hint', kind: 'hint' }] : message.actions }));
window.pet.onThinking(() => showBubble({ text: '· · ·', isThinking: true, mood: 'curious' }));

window.pet.onLeave(() => {
  hideBubble();
  mode = 'leaving';
  dir = x + WIDTH / 2 < window.innerWidth / 2 ? -1 : 1;  // out by the nearer side
});

window.pet.onUnpark(() => {
  parked = false;
  if (mode === 'parked' || mode === 'sleep') mode = 'walk';
  wake();
});

window.pet.onReturn(() => {
  elephant.classList.remove('gone');
  x = -WIDTH;
  dir = 1;
  mode = 'entering';
  lastActivity = performance.now();
});

bubble.querySelector('.bubble-close').addEventListener('click', hideBubble);

// The window lets clicks through except over the elephant and the bubble.
for (const el of [elephant, bubble]) {
  el.addEventListener('mouseenter', () => { hovering = true; wake(); window.pet.hover(true); });
  // Mid-drag the mouse can slip off her for a frame; keep the window
  // catching the mouse until the button is let go.
  el.addEventListener('mouseleave', () => { hovering = false; if (!drag) window.pet.hover(false); });
}

// ---- Dragging ----
// Five pixels of movement with the button down makes it a drag. Screen
// coordinates, because the window itself moves up and down under the mouse.
const DRAG_THRESHOLD = 5;

elephant.addEventListener('pointerdown', (event) => {
  if (event.button !== 0 || mode === 'leaving' || mode === 'gone' || mode === 'entering') return;
  drag = { id: event.pointerId, sx: event.screenX, sy: event.screenY, x0: x, moved: false };
  elephant.setPointerCapture(event.pointerId);
});

elephant.addEventListener('pointermove', (event) => {
  if (!drag || event.pointerId !== drag.id) return;
  const dx = event.screenX - drag.sx;
  const dy = event.screenY - drag.sy;
  if (!drag.moved) {
    if (Math.hypot(dx, dy) < DRAG_THRESHOLD) return;
    drag.moved = true;
    drag.x0 = clamp(drag.x0);                            // a peek sits partly off-screen
    wake();
    mode = 'parked';
    window.pet.dragStart();
  }
  x = clamp(drag.x0 + dx);
  window.pet.dragMove(dy);
});

function endDrag(event) {
  if (!drag || event.pointerId !== drag.id) return;
  const moved = drag.moved;
  drag = null;
  if (moved) {
    parked = true;
    parkedX = x;
    mode = 'parked';
    restPose = 'stand';
    until = performance.now() + 4000;
    suppressClick = true;
    window.pet.dragEnd(x);
  }
  if (!hovering) window.pet.hover(false);
}
elephant.addEventListener('pointerup', endDrag);
elephant.addEventListener('pointercancel', endDrag);

elephant.addEventListener('click', () => {
  if (suppressClick) { suppressClick = false; return; }
  if (mode === 'leaving' || mode === 'gone') return;
  wake();
  elephant.classList.remove('hop');
  void elephant.offsetWidth;
  elephant.classList.add('hop');
  openChat();
});
