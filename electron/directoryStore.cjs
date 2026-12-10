const fs = require('node:fs');
const path = require('node:path');

function normalizeKey(targetPath) {
  const resolved = path.resolve(targetPath);
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
}

class DirectoryStore {
  constructor(storageFilePath) {
    this.storageFilePath = storageFilePath;
    this.entries = [];
    this._load();
  }

  _load() {
    try {
      if (!fs.existsSync(this.storageFilePath)) {
        this.entries = [];
        return;
      }
      const raw = fs.readFileSync(this.storageFilePath, 'utf8');
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) {
        this.entries = [];
        return;
      }

      const seen = new Set();
      const loaded = [];
      for (const item of parsed) {
        if (!item || typeof item.path !== 'string' || !path.isAbsolute(item.path)) {
          continue;
        }
        const resolved = path.resolve(item.path);
        const key = normalizeKey(resolved);
        if (seen.has(key)) {
          continue;
        }
        seen.add(key);
        loaded.push({
          path: resolved,
          name: typeof item.name === 'string' && item.name.trim()
            ? item.name.trim()
            : path.basename(resolved) || resolved,
          addedAt: typeof item.addedAt === 'string' ? item.addedAt : new Date().toISOString(),
          lastIndexedAt: typeof item.lastIndexedAt === 'string' ? item.lastIndexedAt : null,
          lastStatus: typeof item.lastStatus === 'string' ? item.lastStatus : 'pending',
          indexedFiles: typeof item.indexedFiles === 'number' ? item.indexedFiles : null,
          lastError: typeof item.lastError === 'string' ? item.lastError : null,
        });
      }
      this.entries = loaded;
    } catch {
      this.entries = [];
    }
  }

  _save() {
    const dir = path.dirname(this.storageFilePath);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(this.storageFilePath, JSON.stringify(this.entries, null, 2), 'utf8');
  }

  list() {
    return this.entries.map((entry) => ({ ...entry }));
  }

  find(targetPath) {
    if (typeof targetPath !== 'string' || !path.isAbsolute(targetPath)) {
      return null;
    }
    const key = normalizeKey(targetPath);
    const match = this.entries.find((entry) => normalizeKey(entry.path) === key);
    return match ? { ...match } : null;
  }

  has(targetPath) {
    return this.find(targetPath) !== null;
  }

  add(targetPath, customName) {
    if (typeof targetPath !== 'string' || !path.isAbsolute(targetPath)) {
      throw new Error('Directory path must be absolute');
    }
    const resolved = path.resolve(targetPath);
    const stats = fs.statSync(resolved);
    if (!stats.isDirectory()) {
      throw new Error('Selected path is not a directory');
    }

    const key = normalizeKey(resolved);
    const existing = this.entries.find((entry) => normalizeKey(entry.path) === key);
    if (existing) {
      return { ...existing };
    }

    const entry = {
      path: resolved,
      name:
        typeof customName === 'string' && customName.trim().length > 0
          ? customName.trim()
          : path.basename(resolved) || resolved,
      addedAt: new Date().toISOString(),
      lastIndexedAt: null,
      lastStatus: 'pending',
      indexedFiles: null,
      lastError: null,
    };
    this.entries.push(entry);
    this._save();
    return { ...entry };
  }

  remove(targetPath) {
    if (typeof targetPath !== 'string' || targetPath.trim().length === 0) {
      return false;
    }
    const key = normalizeKey(targetPath);
    const prevLength = this.entries.length;
    this.entries = this.entries.filter((entry) => normalizeKey(entry.path) !== key);
    if (this.entries.length !== prevLength) {
      this._save();
      return true;
    }
    return false;
  }

  updateIndexResult(targetPath, update) {
    const key = normalizeKey(targetPath);
    const entry = this.entries.find((item) => normalizeKey(item.path) === key);
    if (!entry) {
      return null;
    }
    if (update.lastIndexedAt !== undefined) {
      entry.lastIndexedAt = update.lastIndexedAt;
    }
    if (update.lastStatus !== undefined) {
      entry.lastStatus = update.lastStatus;
    }
    if (update.indexedFiles !== undefined) {
      entry.indexedFiles = update.indexedFiles;
    }
    if (update.lastError !== undefined) {
      entry.lastError = update.lastError;
    }
    this._save();
    return { ...entry };
  }
}

module.exports = { DirectoryStore };
