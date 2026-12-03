// The only things Ellie's pages can ask of the main process.
const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('pet', {
  hover: (over) => ipcRenderer.send('pet:hover', Boolean(over)),
  focus: (on) => ipcRenderer.send('pet:focus', Boolean(on)),     // the chat box needs the keyboard
  hint: () => ipcRenderer.send('pet:hint'),
  chat: (text) => ipcRenderer.send('pet:chat', String(text).slice(0, 500)),
  left: () => ipcRenderer.send('pet:left'),                       // she has walked off the screen
  action: (action) => ipcRenderer.send('pet:action', action),
  onSay: (fn) => ipcRenderer.on('pet:say', (_e, message) => fn(message)),
  onThinking: (fn) => ipcRenderer.on('pet:thinking', () => fn()),
  onConfig: (fn) => ipcRenderer.on('pet:config', (_e, config) => fn(config)),
  onLeave: (fn) => ipcRenderer.on('pet:leave', () => fn()),
  onReturn: (fn) => ipcRenderer.on('pet:return', () => fn()),
  // Dragging her: the renderer moves her along the strip, the main process
  // moves the strip up and down (dy in screen pixels since the drag began).
  dragStart: () => ipcRenderer.send('pet:drag-start'),
  dragMove: (dy) => ipcRenderer.send('pet:drag-move', Number(dy) || 0),
  dragEnd: (x) => ipcRenderer.send('pet:drag-end', Number(x) || 0),
  onUnpark: (fn) => ipcRenderer.on('pet:unpark', () => fn()),
  setKey: (key) => ipcRenderer.invoke('key:set', key),
  clearKey: () => ipcRenderer.invoke('key:clear'),
});
