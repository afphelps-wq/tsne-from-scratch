// The Claude API key, encrypted with Electron's safeStorage. On macOS that
// is a key held in the login Keychain ("elephant-pet Safe Storage"), so the
// file on disk is useless without her Mac login. The key never goes to the
// visualizer or anywhere but api.anthropic.com.

import fs from 'node:fs';
import { safeStorage } from 'electron';

export function createKeystore(file) {
  return {
    has: () => fs.existsSync(file),
    get() {
      if (process.env.ANTHROPIC_API_KEY) return process.env.ANTHROPIC_API_KEY;   // handy while developing
      if (!fs.existsSync(file) || !safeStorage.isEncryptionAvailable()) return null;
      try { return safeStorage.decryptString(fs.readFileSync(file)); } catch { return null; }
    },
    set(key) {
      if (!safeStorage.isEncryptionAvailable()) throw new Error('The Keychain is not available, so the key cannot be stored safely.');
      fs.writeFileSync(file, safeStorage.encryptString(key.trim()), { mode: 0o600 });
    },
    clear() { fs.rmSync(file, { force: true }); },
  };
}
