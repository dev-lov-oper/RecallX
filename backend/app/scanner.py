"""Metadata-only discovery within one explicitly selected directory."""

import os
import stat
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path


TEXT = set(".txt .md .markdown .rst".split())
SOURCE = set(
    ".py .pyi .js .jsx .mjs .cjs .ts .tsx .java .kt .kts .c .h .cc .cpp .hpp "
    ".cs .go .rs .rb .php .swift .scala .sh .bash .ps1 .sql .html .css .scss "
    ".vue .svelte .lua .r .dart".split()
)
EXCLUDED = {"node_modules", "build", "dist", "__pycache__"}
PRIVATE_NAMES = {"id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "credentials",
                 "secrets", "passwords", "private_key"}


@dataclass(frozen=True)
class ScannedFile:
    path: Path
    relative_path: Path
    kind: str
    extension: str
    size_bytes: int
    modified_ns: int


def _redirect(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


@contextmanager
def _directory(path, parent_fd=None):
    """Pin the directory while walking it, including during concurrent renames on Windows."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        # Open the directory entry itself and withhold FILE_SHARE_DELETE until done.
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        open_handle = kernel.CreateFileW
        open_handle.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        open_handle.restype = wintypes.HANDLE
        read_attributes = 0x80
        share_read_write = 0x03
        open_existing = 3
        directory_no_follow = 0x02000000 | 0x00200000  # BACKUP_SEMANTICS | OPEN_REPARSE_POINT
        handle = open_handle(str(path), read_attributes, share_read_write, None,
                             open_existing, directory_no_follow, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            info = path.lstat()
            if _redirect(info) or not stat.S_ISDIR(info.st_mode):
                raise NotADirectoryError(str(path))
            yield None
        finally:
            kernel.CloseHandle(wintypes.HANDLE(handle))
    else:
        name = path if parent_fd is None else path.name
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        try:
            yield fd
        finally:
            os.close(fd)


def scan_directory(root: Path | str) -> list[ScannedFile]:
    """Return supported files sorted by relative path. An invalid root raises an error."""
    root = Path(root)
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("Select an absolute directory path without '..' components")
    if os.name == "nt" and root.drive.startswith(("\\\\?", "\\\\.")):
        raise ValueError("Select a regular filesystem directory")
    if os.name == "nt" and any(os.path.isreserved(part) for part in root.parts[1:]):
        raise ValueError("Select a regular filesystem directory")
    if any(part.startswith(".") or part.casefold() in EXCLUDED for part in root.parts[1:]):
        raise ValueError("The selected directory is excluded from scanning")

    files = []
    with ExitStack() as stack:
        fd = None
        # Pin ancestors without enumerating them. Reject redirected ancestors as well.
        for directory in [*reversed(root.parents), root]:
            fd = stack.enter_context(_directory(directory, fd))
        if os.name == "nt" and root.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN:
            raise ValueError("The selected directory is hidden")
        _walk(root, root, fd, files)
    return sorted(files, key=lambda file: file.relative_path)


def _walk(root, directory, fd, files):
    with os.scandir(directory if fd is None else fd) as entries:
        for entry in entries:
            name = entry.name.casefold()
            if name.startswith(".") or name in EXCLUDED:
                continue
            path = directory / entry.name
            try:
                info = entry.stat(follow_symlinks=False)
                if _redirect(info) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_HIDDEN:
                    continue
                if stat.S_ISDIR(info.st_mode):
                    with _directory(path, fd) as child_fd:
                        _walk(root, path, child_fd, files)
                elif stat.S_ISREG(info.st_mode):
                    extension = path.suffix.casefold()
                    if extension not in TEXT and extension not in SOURCE:
                        continue
                    if name.split(".", 1)[0] in PRIVATE_NAMES:
                        continue
                    files.append(ScannedFile(path, path.relative_to(root),
                                             "text" if extension in TEXT else "source",
                                             extension, info.st_size, info.st_mtime_ns))
            except (PermissionError, FileNotFoundError, NotADirectoryError):
                # A descendant may disappear or become inaccessible during discovery.
                continue
