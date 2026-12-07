"""Filesystem access shared by discovery and extraction."""

import os
import stat
from contextlib import ExitStack, contextmanager
from pathlib import Path


def _redirect(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


@contextmanager
def _windows_handle(path, access):
    import ctypes
    from ctypes import wintypes

    # Open the directory entry itself and withhold FILE_SHARE_DELETE until done.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_handle = kernel.CreateFileW
    open_handle.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                            wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    open_handle.restype = wintypes.HANDLE
    share_read_write = 0x03
    open_existing = 3
    directory_no_follow = 0x02000000 | 0x00200000  # BACKUP_SEMANTICS | OPEN_REPARSE_POINT
    handle = open_handle(str(path), access, share_read_write, None,
                         open_existing, directory_no_follow, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield handle
    finally:
        kernel.CloseHandle(wintypes.HANDLE(handle))


@contextmanager
def directory_handle(path, parent_fd=None):
    """Open a directory without following redirects."""
    if os.name == "nt":
        with _windows_handle(path, 0x80):  # FILE_READ_ATTRIBUTES
            info = path.lstat()
            if _redirect(info) or not stat.S_ISDIR(info.st_mode):
                raise NotADirectoryError(str(path))
            yield None
    else:
        name = path if parent_fd is None else path.name
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        try:
            yield fd
        finally:
            os.close(fd)



def read_regular_file(path: Path, *, expected_stat: tuple[int, int] | None = None) -> bytes:
    """Read a scanner result without following links introduced after discovery."""
    with ExitStack() as stack:
        parent_fd = None
        for parent in reversed(path.parents):
            parent_fd = stack.enter_context(directory_handle(parent, parent_fd))
        if os.name == "nt":
            import msvcrt

            # Duplicate the pinned handle so the stream owns its own descriptor.
            import _winapi
            handle = stack.enter_context(_windows_handle(path, 0x80000000))  # GENERIC_READ
            info = path.lstat()
            if _redirect(info) or not stat.S_ISREG(info.st_mode):
                raise OSError("Expected a regular file")
            process = _winapi.GetCurrentProcess()
            duplicate = _winapi.DuplicateHandle(process, handle, process, 0, False,
                                                _winapi.DUPLICATE_SAME_ACCESS)
            fd = msvcrt.open_osfhandle(duplicate, os.O_RDONLY | os.O_BINARY)
        else:
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise OSError("Expected a regular file")
            if expected_stat is not None and (info.st_size, info.st_mtime_ns) != expected_stat:
                raise OSError("File changed after discovery")
            data = stream.read()
            if expected_stat is not None:
                after = os.fstat(fd)
                if (len(data), after.st_mtime_ns) != expected_stat or after.st_size != len(data):
                    raise OSError("File changed during extraction")
            return data
