"""Watchdog-based filesystem monitoring with debouncing, background queue, and restart recovery."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import queue
from threading import Condition, Event, Lock, Thread
import time
from typing import Any

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from .indexing import index_directory, sync_file_change
from .keyword_store import KeywordChunkStore
from .metadata import MetadataStore
from .recovery import check_and_repair_consistency, retry_operation
from .scanner import EXCLUDED, IMAGE, SOURCE, TEXT, is_sensitive_filename
from .visual_store import VisualImageStore

_SUPPORTED_EXTENSIONS = TEXT | SOURCE | IMAGE | {".pdf", ".docx"}


def _is_candidate_path(root: Path, candidate: Path) -> bool:
    """Fast pre-filter for Watchdog events matching RecallX scanner rules."""
    try:
        relative = candidate.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return False
    if not relative.parts:
        return False
    for part in relative.parts[:-1]:
        cf = part.casefold()
        if cf.startswith(".") or cf in EXCLUDED:
            return False
    name = candidate.name.casefold()
    if name.startswith(".") or name in EXCLUDED:
        return False
    if name.startswith("~$") and name.endswith(".docx"):
        return False
    if candidate.suffix.casefold() not in _SUPPORTED_EXTENSIONS:
        return False
    if is_sensitive_filename(candidate.name):
        return False
    return True


@dataclass(frozen=True)
class _WatchTask:
    kind: str  # "file" or "reconcile"
    root: Path
    root_key: str
    path: Path | None = None

    @property
    def key(self) -> tuple[str, str]:
        if self.kind == "reconcile" or self.path is None:
            return (self.root_key, "__reconcile__")
        return (self.root_key, os.path.normcase(str(self.path.resolve())))


class _RootEventHandler(FileSystemEventHandler):
    def __init__(self, service: DirectoryWatcherService, root: Path):
        super().__init__()
        self._service = service
        self._root = root

    def on_created(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            self._service._enqueue_debounced_reconcile(self._root)
        else:
            self._service._enqueue_debounced_file(self._root, Path(event.src_path))

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._service._enqueue_debounced_file(self._root, Path(event.src_path))

    def on_deleted(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            self._service._enqueue_debounced_reconcile(self._root)
        else:
            self._service._enqueue_debounced_file(self._root, Path(event.src_path))

    def on_moved(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            self._service._enqueue_debounced_reconcile(self._root)
        else:
            self._service._enqueue_debounced_file(self._root, Path(event.src_path))
            dest_path = getattr(event, "dest_path", None)
            if dest_path:
                self._service._enqueue_debounced_file(self._root, Path(dest_path))


class DirectoryWatcherService:
    """Monitors user-authorized directories with debounced incremental indexing and restart recovery."""

    def __init__(
        self,
        catalog: MetadataStore,
        get_embedder: Callable[[], Any],
        vectors,
        *,
        keywords: KeywordChunkStore | None = None,
        get_clip: Callable[[], Any] | None = None,
        visual_store: VisualImageStore | None = None,
        debounce_seconds: float = 0.5,
        reconcile_on_start: bool = True,
    ):
        if debounce_seconds < 0:
            raise ValueError("debounce_seconds must be non-negative")
        self._catalog = catalog
        self._get_embedder = get_embedder
        self._vectors = vectors
        self._keywords = keywords or KeywordChunkStore(catalog.database)
        self._get_clip = get_clip
        self._visual_store = visual_store
        self._debounce_seconds = float(debounce_seconds)
        self._reconcile_on_start = reconcile_on_start

        self._state_lock = Lock()
        self._root_locks: dict[str, Lock] = {}
        self._watches: dict[str, tuple[Path, Any]] = {}
        self._observer: Any = None
        self._running = False

        self._cond = Condition()
        self._pending: dict[tuple[str, str], tuple[float, _WatchTask]] = {}
        self._queued_keys: set[tuple[str, str]] = set()
        self._active_count = 0
        self._queue: queue.Queue[tuple[tuple[str, str], _WatchTask] | None] = queue.Queue()
        self._stop_event = Event()
        self._dispatcher_thread: Thread | None = None
        self._worker_thread: Thread | None = None

        self._processed_events = 0
        self._errors = 0
        self._last_error: str | None = None

    def root_lock(self, root: Path | str) -> Lock:
        """Return a per-directory lock to serialize manual and background indexing runs."""
        root_key = os.path.normcase(str(Path(root).resolve()))
        with self._state_lock:
            lock = self._root_locks.get(root_key)
            if lock is None:
                lock = Lock()
                self._root_locks[root_key] = lock
            return lock

    def start(self) -> None:
        """Start Watchdog observer, debouncer, and worker, and recover authorized directories."""
        with self._state_lock:
            if self._running:
                return
            self._stop_event.clear()
            self._observer = Observer()
            self._observer.start()
            self._running = True
            self._dispatcher_thread = Thread(
                target=self._dispatcher_loop, name="RecallX-Watcher-Debouncer", daemon=True
            )
            self._worker_thread = Thread(
                target=self._worker_loop, name="RecallX-Watcher-Worker", daemon=True
            )
            self._dispatcher_thread.start()
            self._worker_thread.start()

        dirs = self._catalog.directories()
        if dirs and self._reconcile_on_start:
            try:
                check_and_repair_consistency(
                    self._catalog,
                    self._vectors,
                    keywords=self._keywords,
                    visual_store=self._visual_store,
                    repair=True,
                )
            except Exception as exc:
                self._record_error(f"Startup consistency check failed: {type(exc).__name__}: {exc}")

        for row in dirs:
            root_path = Path(row["path"])
            if root_path.is_dir():
                self.watch_directory(root_path)
                if self._reconcile_on_start:
                    if row["status"] == "indexing":
                        self._catalog.record_recovery_event(
                            "interrupted_index_recovery",
                            "queued",
                            directory_id=row["id"],
                            path=str(root_path),
                            details="Directory was left in 'indexing' state before restart",
                        )
                    self.enqueue_reconcile(root_path)
            else:
                self._record_error(f"Authorized directory unavailable on startup: {root_path}")

    def stop(self, timeout: float = 5.0) -> None:
        """Stop Watchdog observer and drain/stop background threads cleanly."""
        with self._state_lock:
            if not self._running:
                return
            self._running = False
            observer = self._observer
            self._observer = None
            dispatcher = self._dispatcher_thread
            worker = self._worker_thread
            self._dispatcher_thread = None
            self._worker_thread = None

        if observer is not None:
            observer.stop()
            observer.join(timeout=timeout)

        self._stop_event.set()
        with self._cond:
            self._pending.clear()
            self._cond.notify_all()
        self._queue.put(None)

        if dispatcher is not None:
            dispatcher.join(timeout=timeout)
        if worker is not None:
            worker.join(timeout=timeout)

    def watch_directory(self, root: Path | str) -> bool:
        """Register an authorized directory with Watchdog if it exists."""
        root_path = Path(root).resolve()
        if not root_path.is_dir():
            return False
        root_key = os.path.normcase(str(root_path))
        with self._state_lock:
            if root_key in self._watches:
                return True
            if not self._running or self._observer is None:
                self._watches[root_key] = (root_path, None)
                return True
            try:
                watch = self._observer.schedule(
                    _RootEventHandler(self, root_path),
                    str(root_path),
                    recursive=True,
                )
            except Exception as exc:
                self._record_error(f"Failed to watch {root_path}: {type(exc).__name__}: {exc}")
                return False
            self._watches[root_key] = (root_path, watch)
            return True

    def unwatch_directory(self, root: Path | str) -> None:
        root_key = os.path.normcase(str(Path(root).resolve()))
        with self._state_lock:
            entry = self._watches.pop(root_key, None)
            observer = self._observer
        if entry is not None and entry[1] is not None and observer is not None:
            try:
                observer.unschedule(entry[1])
            except Exception:
                pass

    def enqueue_reconcile(self, root: Path | str) -> None:
        """Queue an immediate full incremental reconciliation for an authorized directory."""
        root_path = Path(root).resolve()
        root_key = os.path.normcase(str(root_path))
        task = _WatchTask(kind="reconcile", root=root_path, root_key=root_key)
        self._enqueue_now(task)

    def _enqueue_debounced_file(self, root: Path, path: Path) -> None:
        if not _is_candidate_path(root, path):
            return
        root_path = root.resolve()
        root_key = os.path.normcase(str(root_path))
        task = _WatchTask(kind="file", root=root_path, root_key=root_key, path=path)
        self._schedule_debounced(task)

    def _enqueue_debounced_reconcile(self, root: Path) -> None:
        root_path = root.resolve()
        root_key = os.path.normcase(str(root_path))
        task = _WatchTask(kind="reconcile", root=root_path, root_key=root_key)
        self._schedule_debounced(task)

    def _schedule_debounced(self, task: _WatchTask) -> None:
        if self._stop_event.is_set():
            return
        deadline = time.monotonic() + self._debounce_seconds
        with self._cond:
            self._pending[task.key] = (deadline, task)
            self._cond.notify_all()

    def _enqueue_now(self, task: _WatchTask) -> None:
        if self._stop_event.is_set():
            return
        with self._cond:
            key = task.key
            self._pending.pop(key, None)
            if key not in self._queued_keys:
                self._queued_keys.add(key)
                self._queue.put((key, task))
            self._cond.notify_all()

    def _dispatcher_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._cond:
                while not self._stop_event.is_set():
                    if not self._pending:
                        self._cond.wait()
                        continue
                    now = time.monotonic()
                    ready = [k for k, (deadline, _) in self._pending.items() if deadline <= now]
                    if ready:
                        for key in ready:
                            _, task = self._pending.pop(key)
                            if key not in self._queued_keys:
                                self._queued_keys.add(key)
                                self._queue.put((key, task))
                        self._cond.notify_all()
                        break
                    next_deadline = min(deadline for deadline, _ in self._pending.values())
                    self._cond.wait(timeout=max(0.005, next_deadline - now))

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                with self._cond:
                    self._cond.notify_all()
                return
            key, task = item
            with self._cond:
                self._queued_keys.discard(key)
                self._active_count += 1
            try:
                self._process_task(task)
            except Exception as exc:
                self._record_error(f"{type(exc).__name__}: {exc}")
            finally:
                with self._cond:
                    self._active_count -= 1
                    self._cond.notify_all()
                self._queue.task_done()

    def _process_task(self, task: _WatchTask) -> None:
        lock = self.root_lock(task.root)
        with lock:
            if task.kind == "reconcile":
                if not task.root.is_dir():
                    self._record_error(f"Watched directory no longer exists: {task.root}")
                    return
                errors = 0

                def track(event) -> None:
                    nonlocal errors
                    errors = event.errors

                try:
                    embedder = self._get_embedder()
                except Exception as exc:
                    msg = f"Embedding model unavailable during recovery: {type(exc).__name__}: {exc}"
                    self._record_error(msg)
                    self._catalog.record_recovery_event(
                        "model_load_error", "deferred", path=str(task.root), details=msg
                    )
                    return

                retry_operation(
                    lambda: index_directory(
                        task.root,
                        self._catalog,
                        embedder,
                        self._vectors,
                        keywords=self._keywords,
                        clip_embedder=self._get_clip,
                        visual_store=self._visual_store,
                        on_progress=track,
                    )
                )
                with self._state_lock:
                    self._processed_events += 1
                    if errors:
                        self._errors += errors
                        self._last_error = f"{errors} file(s) failed during reconciliation of {task.root}"
                return

            if task.path is None:
                return
            try:
                embedder = self._get_embedder()
            except Exception as exc:
                msg = f"Embedding model unavailable: {type(exc).__name__}: {exc}"
                self._record_error(msg)
                self._catalog.record_recovery_event(
                    "model_load_error", "deferred", path=str(task.path), details=msg
                )
                return

            status, error = retry_operation(
                lambda: sync_file_change(
                    task.root,
                    task.path,
                    self._catalog,
                    embedder,
                    self._vectors,
                    keywords=self._keywords,
                    clip_embedder=self._get_clip,
                    visual_store=self._visual_store,
                )
            )
            with self._state_lock:
                if status != "ignored":
                    self._processed_events += 1
                if error is not None:
                    self._errors += 1
                    self._last_error = error

    def _record_error(self, message: str) -> None:
        with self._state_lock:
            self._errors += 1
            self._last_error = message

    def wait_for_idle(self, timeout: float = 10.0) -> bool:
        """Wait until debounced events, queued tasks, and active tasks have all drained."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while (
                self._pending
                or self._queued_keys
                or self._active_count > 0
                or not self._queue.empty()
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=min(0.05, remaining))
        return True

    def status(self) -> dict[str, Any]:
        """Return a snapshot of watcher state, watched roots, queue depth, and errors."""
        with self._state_lock:
            running = self._running
            watched = sorted(str(entry[0]) for entry in self._watches.values())
            processed = self._processed_events
            errors = self._errors
            last_error = self._last_error
        with self._cond:
            pending_debounce = len(self._pending)
            queued_tasks = len(self._queued_keys)
            active_tasks = self._active_count
        return {
            "running": running,
            "watched_directories": watched,
            "pending_debounce": pending_debounce,
            "queued_tasks": queued_tasks,
            "active_tasks": active_tasks,
            "processed_events": processed,
            "errors": errors,
            "last_error": last_error,
        }
