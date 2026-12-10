const { EventEmitter } = require('node:events');
const { spawn } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const { app, net } = require('electron');

const DEFAULT_HOST = '127.0.0.1';
const DEFAULT_PORT = 8000;
const STARTUP_TIMEOUT_MS = 180000;
const STARTUP_POLL_INTERVAL_MS = 350;
const HEALTH_CHECK_INTERVAL_MS = 5000;
const SHUTDOWN_TIMEOUT_MS = 4000;
const MAX_LOG_LINES = 50;

function fileExists(targetPath) {
  try {
    return fs.existsSync(targetPath);
  } catch {
    return false;
  }
}

function resolveBackendRoot() {
  const candidates = [];
  if (process.env.RECALLX_BACKEND_ROOT) {
    candidates.push(path.resolve(process.env.RECALLX_BACKEND_ROOT));
  }
  if (app.isPackaged) {
    candidates.push(process.resourcesPath);
    candidates.push(app.getAppPath());
  } else {
    candidates.push(path.resolve(__dirname, '..'));
    candidates.push(app.getAppPath());
  }

  for (const candidate of candidates) {
    const entryFile = path.join(candidate, 'backend', 'app', 'main.py');
    if (fileExists(entryFile)) {
      return candidate;
    }
  }

  return app.isPackaged ? process.resourcesPath : path.resolve(__dirname, '..');
}

function resolvePythonExecutable(backendRoot) {
  if (process.env.RECALLX_PYTHON && process.env.RECALLX_PYTHON.trim().length > 0) {
    return { command: process.env.RECALLX_PYTHON.trim(), prefixArgs: [] };
  }

  const isWin = process.platform === 'win32';
  if (app.isPackaged) {
    const bundledPython = path.join(
      process.resourcesPath,
      'python-runtime',
      isWin ? 'python.exe' : path.join('bin', 'python3'),
    );
    if (fileExists(bundledPython)) {
      return { command: bundledPython, prefixArgs: [] };
    }
  }

  const venvRelPaths = isWin
    ? [path.join('.venv', 'Scripts', 'python.exe'), path.join('venv', 'Scripts', 'python.exe')]
    : [path.join('.venv', 'bin', 'python'), path.join('venv', 'bin', 'python')];

  for (const relPath of venvRelPaths) {
    const fullPath = path.join(backendRoot, relPath);
    if (fileExists(fullPath)) {
      return { command: fullPath, prefixArgs: [] };
    }
  }

  return {
    command: isWin ? 'python' : 'python3',
    prefixArgs: [],
  };
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

class BackendManager extends EventEmitter {
  constructor() {
    super();
    const parsedPort = Number.parseInt(process.env.RECALLX_BACKEND_PORT ?? `${DEFAULT_PORT}`, 10);
    this.host = DEFAULT_HOST;
    this.port = Number.isFinite(parsedPort) && parsedPort > 0 && parsedPort < 65536
      ? parsedPort
      : DEFAULT_PORT;
    this.baseUrl = `http://${this.host}:${this.port}`;

    this.child = null;
    this.ownsProcess = false;
    this.isStopping = false;
    this.startPromise = null;
    this.stopPromise = null;
    this.healthTimer = null;
    this.consecutiveHealthFailures = 0;
    this.recentLogs = [];

    this.status = {
      state: 'stopped',
      message: 'Backend has not started yet',
      error: null,
      managed: false,
      baseUrl: this.baseUrl,
      pid: null,
      indexedChunks: null,
    };
  }

  getStatus() {
    return { ...this.status };
  }

  _setStatus(patch) {
    this.status = {
      ...this.status,
      ...patch,
      baseUrl: this.baseUrl,
    };
    this.emit('status', this.getStatus());
  }

  _appendLog(chunk) {
    const lines = String(chunk)
      .split(/\r?\n/)
      .map((line) => line.trimEnd())
      .filter(Boolean);
    for (const line of lines) {
      this.recentLogs.push(line);
      if (this.recentLogs.length > MAX_LOG_LINES) {
        this.recentLogs.shift();
      }
    }
  }

  async ping() {
    try {
      const response = await net.fetch(`${this.baseUrl}/health`);
      if (!response.ok) {
        return {
          ok: false,
          status: response.status,
          error: `Backend returned HTTP ${response.status}`,
        };
      }
      const data = await response.json();
      return { ok: true, status: response.status, data };
    } catch (error) {
      return {
        ok: false,
        error: error instanceof Error ? error.message : 'Unable to reach RecallX backend',
      };
    }
  }

  _startHealthMonitor() {
    this._stopHealthMonitor();
    this.consecutiveHealthFailures = 0;

    this.healthTimer = setInterval(async () => {
      if (this.isStopping) {
        return;
      }
      const result = await this.ping();
      if (result.ok) {
        this.consecutiveHealthFailures = 0;
        const indexedChunks =
          typeof result.data?.indexed_chunks === 'number' ? result.data.indexed_chunks : null;
        if (this.status.state !== 'online' || this.status.indexedChunks !== indexedChunks) {
          this._setStatus({
            state: 'online',
            message: `Connected to RecallX backend (${this.host}:${this.port})`,
            error: null,
            indexedChunks,
          });
        }
        return;
      }

      this.consecutiveHealthFailures += 1;
      if (this.consecutiveHealthFailures >= 2 && this.status.state === 'online') {
        this._setStatus({
          state: 'error',
          message: 'Lost connection to RecallX backend',
          error: result.error ?? 'Health check failed',
        });
      }
    }, HEALTH_CHECK_INTERVAL_MS);
  }

  _stopHealthMonitor() {
    if (this.healthTimer) {
      clearInterval(this.healthTimer);
      this.healthTimer = null;
    }
  }

  async start() {
    if (this.startPromise) {
      return this.startPromise;
    }

    this.startPromise = this._startInternal().finally(() => {
      this.startPromise = null;
    });
    return this.startPromise;
  }

  async _startInternal() {
    this.isStopping = false;
    this.recentLogs = [];
    this._setStatus({
      state: 'starting',
      message: `Starting RecallX backend on ${this.host}:${this.port}...`,
      error: null,
      managed: false,
      pid: null,
    });

    // Reuse an already-running healthy RecallX backend (e.g., started manually in dev)
    const existing = await this.ping();
    if (existing.ok) {
      this.ownsProcess = false;
      this._setStatus({
        state: 'online',
        message: `Connected to existing RecallX backend (${this.host}:${this.port})`,
        error: null,
        managed: false,
        pid: null,
        indexedChunks:
          typeof existing.data?.indexed_chunks === 'number' ? existing.data.indexed_chunks : null,
      });
      this._startHealthMonitor();
      return this.getStatus();
    }

    const backendRoot = resolveBackendRoot();
    const mainPy = path.join(backendRoot, 'backend', 'app', 'main.py');
    if (!fileExists(mainPy)) {
      this._setStatus({
        state: 'error',
        message: 'RecallX backend source was not found',
        error: `Missing ${mainPy}`,
      });
      return this.getStatus();
    }

    const { command, prefixArgs } = resolvePythonExecutable(backendRoot);
    const args = [
      ...prefixArgs,
      '-m',
      'uvicorn',
      'backend.app.main:app',
      '--host',
      this.host,
      '--port',
      String(this.port),
    ];

    const env = { ...process.env };
    if (app.isPackaged) {
      const userDataDir = app.getPath('userData');
      if (!env.RECALLX_DATA_DIR) {
        env.RECALLX_DATA_DIR = path.join(userDataDir, 'data');
      }
      if (!env.HF_HOME) {
        const bundledHfCache = path.join(process.resourcesPath, 'models', 'huggingface');
        const userHfCache = path.join(app.getPath('home'), '.cache', 'huggingface');
        env.HF_HOME = fileExists(bundledHfCache) ? bundledHfCache : userHfCache;
      }
      if (!env.TORCH_HOME) {
        env.TORCH_HOME = path.join(userDataDir, 'models', 'torch');
      }
      env.PYTHONNOUSERSITE = '1';
      env.PYTHONDONTWRITEBYTECODE = '1';
    }
    if (!env.PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK) {
      env.PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = 'True';
    }
    env.PYTHONUNBUFFERED = '1';

    let spawnError = null;
    let exitedEarly = false;
    let exitCode = null;
    let exitSignal = null;

    const child = spawn(command, args, {
      cwd: backendRoot,
      env,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    });

    this.child = child;
    this.ownsProcess = true;

    child.stdout?.on('data', (data) => this._appendLog(data));
    child.stderr?.on('data', (data) => this._appendLog(data));

    child.on('error', (err) => {
      spawnError = err;
    });

    child.on('exit', (code, signal) => {
      exitedEarly = true;
      exitCode = code;
      exitSignal = signal;

      if (this.child === child) {
        this.child = null;
        this.ownsProcess = false;
      }

      if (!this.isStopping && this.status.state === 'online') {
        this._stopHealthMonitor();
        const detail = this.recentLogs.slice(-4).join(' | ');
        this._setStatus({
          state: 'error',
          message: `RecallX backend exited unexpectedly (code ${code ?? 'null'})`,
          error: detail || `Process exited with signal ${signal ?? 'none'}`,
          pid: null,
        });
      }
    });

    const deadline = Date.now() + STARTUP_TIMEOUT_MS;
    while (Date.now() < deadline) {
      if (spawnError) {
        const message =
          spawnError.code === 'ENOENT'
            ? `Python executable not found (${command})`
            : `Failed to spawn backend: ${spawnError.message}`;
        this._setStatus({
          state: 'error',
          message: 'Failed to start RecallX backend',
          error: message,
          managed: false,
          pid: null,
        });
        return this.getStatus();
      }

      if (exitedEarly) {
        const detail = this.recentLogs.slice(-5).join(' | ');
        this._setStatus({
          state: 'error',
          message: `RecallX backend exited during startup (code ${exitCode ?? 'null'})`,
          error: detail || `Exited with signal ${exitSignal ?? 'none'}`,
          managed: false,
          pid: null,
        });
        return this.getStatus();
      }

      const probe = await this.ping();
      if (probe.ok) {
        this._setStatus({
          state: 'online',
          message: `Connected to RecallX backend (${this.host}:${this.port})`,
          error: null,
          managed: true,
          pid: child.pid ?? null,
          indexedChunks:
            typeof probe.data?.indexed_chunks === 'number' ? probe.data.indexed_chunks : null,
        });
        this._startHealthMonitor();
        return this.getStatus();
      }

      await sleep(STARTUP_POLL_INTERVAL_MS);
    }

    await this.stop();
    const detail = this.recentLogs.slice(-5).join(' | ');
    this._setStatus({
      state: 'error',
      message: 'RecallX backend startup timed out',
      error: detail || `Backend did not respond on ${this.baseUrl}/health within ${STARTUP_TIMEOUT_MS / 1000}s`,
      managed: false,
      pid: null,
    });
    return this.getStatus();
  }

  async stop() {
    if (this.stopPromise) {
      return this.stopPromise;
    }

    this.stopPromise = this._stopInternal().finally(() => {
      this.stopPromise = null;
    });
    return this.stopPromise;
  }

  async _stopInternal() {
    this.isStopping = true;
    this._stopHealthMonitor();

    const child = this.child;
    if (!child || !this.ownsProcess) {
      this.child = null;
      this.ownsProcess = false;
      this._setStatus({
        state: 'stopped',
        message: 'RecallX backend stopped',
        error: null,
        managed: false,
        pid: null,
      });
      return;
    }

    const exitPromise = new Promise((resolve) => {
      if (child.exitCode !== null || child.signalCode !== null) {
        resolve();
        return;
      }
      child.once('exit', () => resolve());
    });

    if (process.platform === 'win32' && child.pid) {
      // Request graceful tree termination first without /F
      spawn('taskkill', ['/PID', String(child.pid), '/T'], {
        stdio: 'ignore',
        windowsHide: true,
      });
    } else {
      child.kill('SIGTERM');
    }

    const timedOut = await Promise.race([
      exitPromise.then(() => false),
      sleep(SHUTDOWN_TIMEOUT_MS).then(() => true),
    ]);

    if (timedOut && child.exitCode === null && child.signalCode === null) {
      if (process.platform === 'win32' && child.pid) {
        await new Promise((resolve) => {
          const killer = spawn('taskkill', ['/PID', String(child.pid), '/T', '/F'], {
            stdio: 'ignore',
            windowsHide: true,
          });
          killer.once('exit', () => resolve());
          killer.once('error', () => resolve());
          setTimeout(resolve, 2000);
        });
      } else {
        child.kill('SIGKILL');
      }
      await Promise.race([exitPromise, sleep(1500)]);
    }

    this.child = null;
    this.ownsProcess = false;
    this._setStatus({
      state: 'stopped',
      message: 'RecallX backend stopped',
      error: null,
      managed: false,
      pid: null,
    });
  }

  async restart() {
    await this.stop();
    return this.start();
  }
}

module.exports = { BackendManager };
