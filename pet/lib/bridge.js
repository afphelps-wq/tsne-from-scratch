// The local WebSocket the visualizer connects to (src/petBridge.js).
//
// Listens on 127.0.0.1 only, so nothing off this Mac can reach it, and
// accepts a connection only from the origins in config.allowedOrigins, so
// another web page open in Chrome cannot talk to the pet either.
//
// Messages from the site are JSON: { type: 'stats', reason, snapshot }, or
// { type: 'wake' } from the Wake Ellie button when she is already connected.
// { type: 'set', key, value } changes one of the switches in SETTABLE.
// The pet sends { type: 'hello' }, and { type: 'settings', settings } on
// connect and whenever a switch or what it found changes (send()).

// What the page may change, and the type each value must have.
export const SETTABLE = { seeDownloads: 'boolean' };

import { WebSocketServer } from 'ws';
import { originAllowed } from './origin.js';

// Largest message accepted: a snapshot is a few KB; a megabyte is plenty.
const MAX_PAYLOAD = 1024 * 1024;

export function startBridge({ port, allowedOrigins, onStats, onWake, onSet, getSettings, onConnect, onDisconnect, log = console }) {
  const server = new WebSocketServer({
    host: '127.0.0.1',
    port,
    maxPayload: MAX_PAYLOAD,
    verifyClient: ({ origin }) => {
      const ok = originAllowed(origin, allowedOrigins);
      if (!ok) log.warn(`Refused a connection from ${origin || 'a page with no origin'}.`);
      return ok;
    },
  });

  server.on('error', (error) => log.warn(`Bridge on port ${port}: ${error.message}`));

  server.on('connection', (socket, request) => {
    const origin = request.headers.origin;
    onConnect?.(origin);
    socket.send(JSON.stringify({ type: 'hello', pet: 'elephant', version: 2 }));
    if (getSettings) socket.send(JSON.stringify({ type: 'settings', settings: getSettings() }));
    socket.on('message', (raw) => {
      let message;
      try { message = JSON.parse(raw.toString()); } catch { return; }
      if (message?.type === 'stats' && message.snapshot && typeof message.snapshot === 'object') {
        onStats(message.snapshot, String(message.reason ?? ''));
      }
      if (message?.type === 'wake') onWake?.();
      if (message?.type === 'set' && Object.hasOwn(SETTABLE, message.key) && typeof message.value === SETTABLE[message.key]) {
        onSet?.(message.key, message.value);
      }
    });
    socket.on('close', () => onDisconnect?.(origin));
  });

  // send(message): to every connected page.
  function send(message) {
    const text = JSON.stringify(message);
    for (const client of server.clients) if (client.readyState === 1) client.send(text);
  }

  return { close: () => server.close(), clients: () => server.clients.size, send };
}
