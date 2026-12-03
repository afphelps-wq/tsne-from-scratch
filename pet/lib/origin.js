// Is a WebSocket connection from this page origin one the pet accepts?
// Exact match against config.allowedOrigins, ignoring a trailing slash.
export function originAllowed(origin, allowed) {
  return typeof origin === 'string' && allowed.includes(origin.replace(/\/$/, ''));
}
