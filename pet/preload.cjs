// The only things the pet's pages can ask of the main process.
const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('pet', {
  hover: (over) => ipcRenderer.send('pet:hover', Boolean(over)),
  clicked: () => ipcRenderer.send('pet:clicked'),
  action: (action) => ipcRenderer.send('pet:action', action),
  onSay: (fn) => ipcRenderer.on('pet:say', (_e, message) => fn(message)),
  onThinking: (fn) => ipcRenderer.on('pet:thinking', () => fn()),
  onConfig: (fn) => ipcRenderer.on('pet:config', (_e, config) => fn(config)),
  setKey: (key) => ipcRenderer.invoke('key:set', key),
  clearKey: () => ipcRenderer.invoke('key:clear'),
});
