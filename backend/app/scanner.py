"""Metadata-only discovery within one explicitly selected directory."""

import os
import stat
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from .filesystem import _redirect, directory_handle


TEXT = set(".txt .md .markdown .rst".split())
SOURCE = set(
    ".py .pyi .js .jsx .mjs .cjs .ts .tsx .java .kt .kts .c .h .cc .cpp .hpp "
    ".cs .go .rs .rb .php .swift .scala .sh .bash .ps1 .sql .html .css .scss "
    ".vue .svelte .lua .r .dart".split()
)
IMAGE = {".png", ".jpg", ".jpeg", ".webp"}
EXCLUDED = {"node_modules", "build", "dist", "__pycache__", "venv", "site-packages"}
PRIVATE_NAMES = {
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
    "credentials", "secrets", "secret", "passwords", "password",
    "private_key", "api_key", "apikey", "token", "tokens",
    "master_key", "htpasswd", "netrc", "shadow",
}
PRIVATE_EXTENSIONS = {
    ".pem", ".key", ".p12", ".pfx", ".kdbx", ".keystore", ".jks",
    ".ppk", ".ovpn", ".env", ".crt", ".der", ".csr", ".tfstate",
}
PRIVATE_SUFFIXES = ("_secret", "_secrets", "_credentials", "_private_key", "_apikey", "_api_key")


def is_sensitive_filename(filename: str) -> bool:
    """Return True if filename matches known secret, key, credential, or env file patterns."""
    cf = filename.casefold()
    if cf.startswith(".") or cf in EXCLUDED:
        return True
    if cf.startswith("~$") and cf.endswith(".docx"):
        return True
    if cf.endswith(".tfstate.backup") or cf.startswith(("id_rsa", "id_dsa", "id_ecdsa", "id_ed25519")):
        return True
    ext = Path(cf).suffix
    if ext in PRIVATE_EXTENSIONS:
        return True
    stem = cf.split(".", 1)[0]
    if stem in PRIVATE_NAMES or stem.endswith(PRIVATE_SUFFIXES):
        return True
    return False


@dataclass(frozen=True)
class ScannedFile:
    path: Path
    relative_path: Path
    kind: str
    extension: str
    size_bytes: int
    modified_ns: int


_WINDOWS_RESERVED_NAMES = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def _is_reserved_windows_name(part: str) -> bool:
    isreserved = getattr(os.path, "isreserved", None)
    if isreserved is not None:
        return bool(isreserved(part))
    stem = part.rstrip(" .").split(".", 1)[0].casefold()
    return stem in _WINDOWS_RESERVED_NAMES


def scan_directory(root: Path | str, *, strict: bool = False) -> list[ScannedFile]:
    """Return supported files sorted by relative path. An invalid root raises an error."""
    root = Path(root)
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("Select an absolute directory path without '..' components")
    if os.name == "nt" and root.drive.startswith(("\\\\?", "\\\\.")):
        raise ValueError("Select a regular filesystem directory")
    if os.name == "nt" and any(_is_reserved_windows_name(part) for part in root.parts[1:]):
        raise ValueError("Select a regular filesystem directory")
    if any(part.startswith(".") or part.casefold() in EXCLUDED for part in root.parts[1:]):
        raise ValueError("The selected directory is excluded from scanning")

    files = []
    with ExitStack() as stack:
        fd = None
        # Pin ancestors without enumerating them. Reject redirected ancestors as well.
        for directory in [*reversed(root.parents), root]:
            fd = stack.enter_context(directory_handle(directory, fd))
        if os.name == "nt" and root.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN:
            raise ValueError("The selected directory is hidden")
        _walk(root, root, fd, files, strict)
    return sorted(files, key=lambda file: file.relative_path)


def _walk(root, directory, fd, files, strict):
    with os.scandir(directory if fd is None else fd) as entries:
        for entry in entries:
            name = entry.name.casefold()
            if name.startswith(".") or name in EXCLUDED:
                continue
            if name.startswith("~$") and name.endswith(".docx"):
                continue
            path = directory / entry.name
            try:
                info = entry.stat(follow_symlinks=False)
                if _redirect(info) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_HIDDEN:
                    continue
                if stat.S_ISDIR(info.st_mode):
                    with directory_handle(path, fd) as child_fd:
                        _walk(root, path, child_fd, files, strict)
                elif stat.S_ISREG(info.st_mode):
                    extension = path.suffix.casefold()
                    if extension not in TEXT and extension not in SOURCE and extension not in IMAGE and extension not in (".pdf", ".docx"):
                        continue
                    if is_sensitive_filename(entry.name):
                        continue
                    kind = "source" if extension in SOURCE else "image" if extension in IMAGE else "text"
                    files.append(ScannedFile(path, path.relative_to(root),
                                             kind, extension, info.st_size, info.st_mtime_ns))
            except (PermissionError, FileNotFoundError, NotADirectoryError):
                # A descendant may disappear or become inaccessible during discovery.
                if strict:
                    raise
                continue


def scan_file(root: Path | str, path: Path | str) -> ScannedFile | None:
    """Validate and describe one regular file under root, or return None if excluded/unsupported."""
    root_path = Path(root).resolve()
    file_path = Path(path).resolve()
    try:
        relative = file_path.relative_to(root_path)
    except ValueError:
        return None
    if not relative.parts:
        return None
    for part in relative.parts[:-1]:
        cf = part.casefold()
        if cf.startswith(".") or cf in EXCLUDED:
            return None
        if os.name == "nt" and _is_reserved_windows_name(part):
            return None
    name = file_path.name.casefold()
    if name.startswith(".") or name in EXCLUDED:
        return None
    if name.startswith("~$") and name.endswith(".docx"):
        return None
    if os.name == "nt" and _is_reserved_windows_name(file_path.name):
        return None
    try:
        info = file_path.lstat()
    except OSError:
        return None
    if _redirect(info) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_HIDDEN:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    extension = file_path.suffix.casefold()
    if extension not in TEXT and extension not in SOURCE and extension not in IMAGE and extension not in (".pdf", ".docx"):
        return None
    if is_sensitive_filename(file_path.name):
        return None
    kind = "source" if extension in SOURCE else "image" if extension in IMAGE else "text"
    return ScannedFile(file_path, relative, kind, extension, info.st_size, info.st_mtime_ns)
